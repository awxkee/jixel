/*
 * // Copyright (c) Radzivon Bartoshyk 9/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

//! Greedy RD acceptance of spline candidates with the encoder's own coefficient
//! rate model on the blocks each spline touches (DCT8 proxy, real quant field).
//! Alternative parametriяations of a candidate compete; the spline side is
//! priced with an adaptive token-cost model refined over two passes.

use super::dots;
use super::fit::{Candidate, LineGroup};
use super::lines::{LineIndex, curve_samples, unit_tangents};
use super::render::{DotDraw, RenderPlan, RenderWeights, TiledSpline};
#[cfg(test)]
use super::render_spline;
use super::{
    CTX_DCT, CTX_NUM_POINTS, CTX_POINTS, NUM_SPLINE_CONTEXTS, PixelBox, Point, QUANT_ADJUST,
    QuantizedSpline, SplineSet, sample_curve, spline_tokens,
};
use crate::adaptive_quant::dirty_log2f;
use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::dct::DctInput;
use crate::encoding_context::EncodingContext;
use crate::entropy::uint_encode;
use crate::image::Image3F;
use crate::shared_sort::SharedSort;
use crate::thread_pool::ThreadPool;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

const START_POSITION_BITS: f32 = 20.0;
/// Spline bits are charged `margin` times: the DCT8 proxy is optimistic where
/// the encoder merges transforms.
const MARGIN_NEAR: (f32, f32) = (4.0, 2.0);
const MARGIN_FAR: (f32, f32) = (8.0, 1.0);
/// Below this modeled saving the section's fixed cost and the encoder's
/// decision noise outweigh the gain.
const MIN_TOTAL_GAIN_BITS: f32 = 256.0;
/// Short strokes rarely repay another full render after control point pruning.
const MIN_MEAN_WIDTH_ARC: f32 = 128.0;
/// Bound the combined trial storage of independent candidates to about 12 MiB.
/// A single larger candidate still uses the existing alternative-parallel path.
const MAX_BATCH_TILES: usize = 16_384;
const SPARSE_DOT_OVERHEAD: f32 = 4.0;
const DOT_FIRST_PASS_TEMPLATE_BITS: f32 = 12.0;
const DOT_TEMPLATE_BITS: f32 = 300.0;

fn margin(distance: f32) -> f32 {
    let t = ((distance - MARGIN_NEAR.0) / (MARGIN_FAR.0 - MARGIN_NEAR.0)).clamp(0.0, 1.0);
    MARGIN_NEAR.1 + t * (MARGIN_FAR.1 - MARGIN_NEAR.1)
}

/// Per-context symbol histograms of the spline token stream with additive smoothing.
struct CostModel {
    counts: [HashMap<u32, f32>; NUM_SPLINE_CONTEXTS],
    totals: [f32; NUM_SPLINE_CONTEXTS],
}

impl CostModel {
    fn prior(weight: f32) -> Self {
        let mut model = CostModel {
            counts: Default::default(),
            totals: [0.0; NUM_SPLINE_CONTEXTS],
        };
        model.add(CTX_DCT, 0, 60.0 * weight);
        for v in 1..24 {
            model.add(CTX_DCT, v, weight);
        }
        for v in 0..32 {
            model.add(CTX_POINTS, v, weight);
        }
        for v in 0..24 {
            model.add(CTX_NUM_POINTS, v, weight);
        }
        model
    }

    fn add(&mut self, ctx: u32, value: u32, weight: f32) {
        let (symbol, _, _) = uint_encode(value);
        *self.counts[ctx as usize].entry(symbol).or_insert(0.0) += weight;
        self.totals[ctx as usize] += weight;
    }

    fn bits(&self, ctx: u32, value: u32) -> f32 {
        let (symbol, nbits, _) = uint_encode(value);
        let count = self.counts[ctx as usize]
            .get(&symbol)
            .copied()
            .unwrap_or(0.0);
        let symbols = self.counts[ctx as usize].len() as f32 + 1.0;
        let p = (count + 0.3) / (self.totals[ctx as usize] + 0.3 * symbols);
        nbits as f32 - dirty_log2f(p)
    }

    fn spline_bits(&self, sp: &QuantizedSpline) -> f32 {
        START_POSITION_BITS
            + spline_tokens(sp)
                .iter()
                .map(|&(c, v)| self.bits(c, v))
                .sum::<f32>()
    }
}

pub(super) struct BlockModel<'a> {
    ctx: &'a EncodingContext,
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    score: fn(&Self, usize, DctInput<'_, 8, 8>, f32) -> (f32, f32),
    inv: [&'a [f32; 64]; 3],
    qm: [f32; 3],
    thresholds: [[f32; 4]; 3],
    bias: [crate::group::DequantBias; 3],
    weights: [f32; 3],
    scan: &'static [u32],
    distance: f32,
}

impl<'a> BlockModel<'a> {
    pub(super) fn new(ctx: &'a EncodingContext, distance: f32) -> Self {
        let matrices = ctx.point_chroma_hq_matrices().unwrap_or_else(|| {
            crate::quant_weights::DequantMatrices::new(distance, crate::Arbiter::Ssimulacra2, false)
        });
        let qm = [1.0, 1.0, ctx.b_qm_mul()];
        BlockModel {
            ctx,
            #[cfg(all(target_arch = "x86_64", feature = "avx"))]
            score: if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
            {
                // SAFETY: both the transform and coefficient kernel require AVX2 and FMA.
                |model, c, input, qac| unsafe { model.score_avx2(c, input, qac) }
            } else {
                Self::score_default
            },
            inv: [
                matrices.inv_matrix(0),
                matrices.inv_matrix(1),
                matrices.inv_matrix(2),
            ],
            qm,
            thresholds: std::array::from_fn(|c| {
                crate::group::quantize_ac_thresholds_scaled(c, 1, 1, distance, qm[c])
            }),
            bias: std::array::from_fn(|c| ctx.dequant_bias(c)),
            weights: ctx.channel_weights(),
            scan: crate::coeff_order::scan_pos_lut(8, 8),
            distance,
        }
    }

    // Select the transform and the fixed-size coefficient kernel together.
    // Both strided source blocks and contiguous trials use the same arithmetic.
    #[inline]
    fn input_cost(&self, c: usize, input: DctInput<'_, 8, 8>, qac: f32) -> (f32, f32) {
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            (self.score)(self, c, input, qac)
        }
        #[cfg(not(all(target_arch = "x86_64", feature = "avx")))]
        {
            self.score_default(c, input, qac)
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[target_feature(enable = "avx2,fma")]
    fn score_avx2(&self, c: usize, input: DctInput<'_, 8, 8>, qac: f32) -> (f32, f32) {
        let mut coeff = [0.0; 64];
        crate::avx::dct8x8_avx2(input, &mut coeff);
        let (sse, nonzeros, magnitude, last) =
            crate::avx::sse_and_rate_avx2_impl::<true, false, 1, 1>(
                &coeff,
                self.inv[c],
                qac * self.qm[c],
                self.bias[c],
                8,
                8,
                4,
                1,
                1,
                self.ctx.rate_log2_lut,
                &self.thresholds[c],
                self.scan,
                &mut [],
            );
        (
            sse,
            crate::inflated_cost::model_bits(nonzeros, magnitude, last, 1, 1),
        )
    }

    #[inline]
    fn score_default(&self, c: usize, input: DctInput<'_, 8, 8>, qac: f32) -> (f32, f32) {
        let mut coeff = [0.0; 64];
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        // SAFETY: NEON is baseline on AArch64. All inputs cover one 8×8 block.
        let (sse, nonzeros, magnitude, last) = unsafe {
            crate::neon::dct8x8_neon(input, &mut coeff);
            crate::neon::spline_sse_and_rate_neon(
                &coeff,
                self.inv[c],
                qac * self.qm[c],
                &self.bias[c],
                &self.thresholds[c],
                self.scan,
            )
        };
        #[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
        let (sse, nonzeros, magnitude, last) = {
            crate::wasm::dct8x8_wasm(input, &mut coeff);
            crate::wasm::sse_and_rate_wasm_impl::<true, false, true>(
                &coeff,
                self.inv[c],
                qac * self.qm[c],
                self.bias[c],
                8,
                8,
                4,
                1,
                1,
                self.ctx.rate_log2_lut,
                &self.thresholds[c],
                self.scan,
                &mut [],
            )
        };
        #[cfg(not(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128")
        )))]
        // SAFETY: the context selects a supported kernel and all slices cover the block.
        let (sse, nonzeros, magnitude, last) = unsafe {
            (self.ctx.dct8x8)(input, &mut coeff);
            (self.ctx.sse_and_rate)(
                &coeff,
                self.inv[c],
                qac * self.qm[c],
                self.bias[c],
                8,
                8,
                4,
                1,
                1,
                self.ctx.rate_log2_lut,
                &self.thresholds[c],
                self.scan,
            )
        };
        (
            sse,
            crate::inflated_cost::model_bits(nonzeros, magnitude, last, 1, 1),
        )
    }

    /// Model (distortion, bits) of one 8x8 block under the DCT8 proxy.
    fn cost(&self, img: &Image3F, bx: usize, by: usize, qac: f32) -> (f32, f32) {
        self.block_cost(img, bx, by, qac).total
    }

    #[inline]
    fn block_cost(&self, img: &Image3F, bx: usize, by: usize, qac: f32) -> DotBlockCost {
        let mut x = (0.0, 0.0);
        let (w, h) = (img.xsize(), img.ysize());
        let (mut d_total, mut r_total) = (0f32, 0f32);
        for c in 0..3 {
            let (x0, y0) = (bx * 8, by * 8);
            let (d, r) = if x0 + 8 <= w && y0 + 8 <= h {
                let input = DctInput::new(&img.plane_data(c)[y0 * w + x0..], w);
                self.input_cost(c, input, qac)
            } else {
                let mut px = [0f32; 64];
                for (y, out) in px.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let row = img.plane_row(c, (y0 + y).min(h - 1));
                    let src = &row[x0..w.min(x0 + 8)];
                    out[..src.len()].copy_from_slice(src);
                    out[src.len()..].fill(*src.last().unwrap());
                }
                self.plane_cost(c, &px, qac)
            };
            if c == 0 {
                x = (d, r);
            }
            d_total += self.weights[c] * d;
            r_total += r;
        }
        DotBlockCost {
            total: (d_total, r_total),
            x,
        }
    }

    #[inline]
    fn plane_cost(&self, c: usize, pixels: &[f32; 64], qac: f32) -> (f32, f32) {
        self.input_cost(c, DctInput::from_flat(pixels), qac)
    }

    fn pixels_cost(&self, pixels: &[[f32; 64]; 3], qac: f32) -> (f32, f32) {
        let (mut distortion, mut rate) = (0.0, 0.0);
        for (c, plane) in pixels.iter().enumerate() {
            let (d, r) = self.plane_cost(c, plane, qac);
            distortion += self.weights[c] * d;
            rate += r;
        }
        (distortion, rate)
    }
}

/// Neutral X proposals subtract zero, so their X cost is already known.
#[derive(Clone, Copy)]
struct DotBlockCost {
    total: (f32, f32),
    x: (f32, f32),
}

/// A dot's alternatives are concentric. Gather the costs of their union once,
/// refreshing blocks changed by earlier winners in the worker scoring this dot.
/// No other dot in the batch can read or change any of these blocks.
#[derive(Default)]
struct DotWindow {
    x0: usize,
    y0: usize,
    stride: usize,
    costs: Vec<DotBlockCost>,
    // All alternatives read the same residual until the batch is drawn.
    // Keep the 8x8 planes contiguous for the duration of this candidate.
    pixels: Vec<TrialBlock>,
}

impl DotWindow {
    fn fill(
        &mut self,
        image: &Image3F,
        bounds: PixelBox,
        mut cost: impl FnMut(usize, usize) -> DotBlockCost,
    ) {
        let (x0, y0, x1, y1) = bounds;
        self.x0 = x0 / 8;
        self.y0 = y0 / 8;
        self.stride = x1 / 8 + 1 - self.x0;
        let blocks_w = image.xsize().div_ceil(8);
        let count = self.stride * (y1 / 8 + 1 - self.y0);
        self.costs.clear();
        self.costs.reserve(count);
        self.pixels.clear();
        self.pixels.reserve(count);
        for by in self.y0..=y1 / 8 {
            for bx in self.x0..=x1 / 8 {
                self.costs.push(cost(bx, by));
                self.pixels
                    .push(TrialBlock::load(image, by * blocks_w + bx));
            }
        }
    }

    #[inline]
    fn source(&self, bx: usize, by: usize) -> &TrialBlock {
        &self.pixels[(by - self.y0) * self.stride + bx - self.x0]
    }

    #[inline]
    fn blocks(
        &self,
        (x0, y0, x1, y1): PixelBox,
    ) -> impl Iterator<Item = (usize, usize, DotBlockCost)> {
        (y0 / 8..y1 / 8 + 1).flat_map(move |by| {
            let row = (by - self.y0) * self.stride;
            let slice = &self.costs[row + x0 / 8 - self.x0..=row + x1 / 8 - self.x0];
            (x0 / 8..).zip(slice).map(move |(bx, &cost)| (bx, by, cost))
        })
    }
}

/// Costs for adjacent color alternatives of the same dot and residual.
/// A shared shape and clipped support give identical rendered pixels for each
/// channel with matching color, including the edge padding applied in trials.
#[derive(Default)]
struct DotCosts {
    shape: Option<(Point<i32>, i32, i32, PixelBox)>,
    blocks: Vec<[Option<(i32, f32, f32)>; 3]>,
}

impl DotCosts {
    fn clear(&mut self) {
        self.shape = None;
    }

    fn prepare(
        &mut self,
        center: Point<i32>,
        key: dots::TemplateKey,
        bounds: PixelBox,
        tiles: usize,
    ) {
        let shape = (center, key.0, key.1, bounds);
        if self.shape != Some(shape) {
            self.shape = Some(shape);
            self.blocks.clear();
            self.blocks.resize(tiles, [None; 3]);
        }
    }

    #[inline]
    fn plane_cost(
        &mut self,
        tile: usize,
        c: usize,
        color: i32,
        compute: impl FnOnce() -> (f32, f32),
    ) -> (f32, f32) {
        let slot = &mut self.blocks[tile][c];
        if let Some((cached, d, r)) = *slot
            && cached == color
        {
            return (d, r);
        }
        let (d, r) = compute();
        *slot = Some((color, d, r));
        (d, r)
    }
}

/// The intersection of a dot template and an 8x8 block.
struct DotTile<'a> {
    planes: &'a [f32],
    side: usize,
    start: usize,
    tx: usize,
    ty: usize,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

impl DotTile<'_> {
    /// Match the trial threshold on the actual rounded subtraction. A tile
    /// covered only by the faint tail can skip all three transforms.
    #[inline]
    fn touched(&self, source: &TrialBlock) -> bool {
        let area = self.side * self.side;
        for c in [1, 0, 2] {
            let threshold = if c == 0 { 1e-6 } else { 1e-5 };
            let plane = &self.planes[c * area + self.start..];
            for j in 0..self.height {
                let src = &source.pixels[c][(self.top + j) * 8 + self.left..][..self.width];
                let sub = &plane[j * self.side..][..self.width];
                if src
                    .iter()
                    .zip(sub)
                    .any(|(&v, &d)| (v - (v - d)).abs() > threshold)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Make a private copy only for a channel whose cost is still needed.
    #[inline]
    fn plane(&self, image: &Image3F, source: &TrialBlock, c: usize) -> [f32; 64] {
        let mut pixels = source.pixels[c];
        let plane = &self.planes[c * self.side * self.side + self.start..];
        for j in 0..self.height {
            let sub = &plane[j * self.side..][..self.width];
            let row = &mut pixels[(self.top + j) * 8 + self.left..][..self.width];
            for (v, &d) in row.iter_mut().zip(sub) {
                *v -= d;
            }
        }
        // Replicate the rendered edge after subtraction, even though the
        // source tile already has padding for the unmodified image.
        if self.tx + 8 > image.xsize() || self.ty + 8 > image.ysize() {
            TrialBlock::pad_plane(
                &mut pixels,
                (image.xsize() - self.tx).min(8),
                (image.ysize() - self.ty).min(8),
            );
        }
        pixels
    }
}

#[derive(Clone)]
struct TrialBlock {
    cell: usize,
    pixels: [[f32; 64]; 3],
}

#[derive(Clone, Copy)]
enum BlockCosts<'a> {
    Current(&'a [Option<(f32, f32)>]),
    Shared(&'a [OnceLock<(f32, f32)>]),
}

impl TrialBlock {
    #[inline]
    fn load_plane(
        current: &Image3F,
        c: usize,
        x0: usize,
        y0: usize,
        plane: &mut [f32; 64],
    ) -> (usize, usize) {
        let (w, h) = (current.xsize(), current.ysize());
        let (width, height) = ((w - x0).min(8), (h - y0).min(8));
        let src = &current.plane_data(c)[y0 * w + x0..];
        if width == 8 && height == 8 {
            for (y, row) in plane.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                row.copy_from_slice(&src[y * w..][..8]);
            }
        } else {
            for y in 0..height {
                plane[y * 8..][..width].copy_from_slice(&src[y * w..][..width]);
            }
        }
        (width, height)
    }

    #[inline]
    fn pad_plane(plane: &mut [f32; 64], width: usize, height: usize) {
        if width < 8 {
            for y in 0..height {
                let edge = plane[y * 8 + width - 1];
                plane[y * 8 + width..y * 8 + 8].fill(edge);
            }
        }
        for y in height..8 {
            plane.copy_within((height - 1) * 8..height * 8, y * 8);
        }
    }

    fn load(current: &Image3F, cell: usize) -> Self {
        let blocks_w = current.xsize().div_ceil(8);
        let (x0, y0) = (cell % blocks_w * 8, cell / blocks_w * 8);
        let mut pixels = [[0.0; 64]; 3];
        for (c, plane) in pixels.iter_mut().enumerate() {
            let (width, height) = Self::load_plane(current, c, x0, y0, plane);
            Self::pad_plane(plane, width, height);
        }
        Self { cell, pixels }
    }

    #[inline]
    fn delta(
        &mut self,
        model: &BlockModel,
        current: &Image3F,
        quant_field: &[f32],
        cache: BlockCosts<'_>,
        forbidden: Option<&[bool]>,
    ) -> Option<f32> {
        let (w, h) = (current.xsize(), current.ysize());
        let blocks_w = w.div_ceil(8);
        let (bx, by) = (self.cell % blocks_w, self.cell / blocks_w);
        let (x0, y0) = (bx * 8, by * 8);
        let (width, height) = ((w - x0).min(8), (h - y0).min(8));
        let touched = (0..height).any(|y| {
            let a = &current.plane_row(0, y0 + y)[x0..][..width];
            let b = &current.plane_row(1, y0 + y)[x0..][..width];
            let c = &current.plane_row(2, y0 + y)[x0..][..width];
            let [x, yy, z] = &self.pixels;
            let at = y * 8;
            a.iter()
                .zip(b)
                .zip(c)
                .zip(x[at..].iter().zip(&yy[at..]).zip(&z[at..]))
                .any(|(((&a, &b), &c), ((&x, &y), &z))| {
                    (b - y).abs() > 1e-5 || (a - x).abs() > 1e-6 || (c - z).abs() > 1e-5
                })
        });
        if !touched {
            return Some(0.0);
        }
        if forbidden.is_some_and(|mask| mask[self.cell]) {
            return None;
        }
        // Replicate the rendered edge, rather than the original edge used
        // when loading the trial. Interior blocks need no padding work.
        if width < 8 || height < 8 {
            for plane in &mut self.pixels {
                Self::pad_plane(plane, width, height);
            }
        }
        let qac = quant_field[self.cell];
        let base_cost = || model.cost(current, bx, by, qac);
        let (d0, r0) = match cache {
            BlockCosts::Current(cache) => cache
                .get(self.cell)
                .copied()
                .flatten()
                .unwrap_or_else(base_cost),
            BlockCosts::Shared(cache) => *cache[self.cell].get_or_init(base_cost),
        };
        let (d1, r1) = model.pixels_cost(&self.pixels, qac);
        Some((d1 - d0) + crate::ac_strategy::RD_LAMBDA * (r1 - r0))
    }
}

/// A trial owns only affected blocks. Coordinates and sample accumulation stay
/// identical to full-image rendering; different alternatives share no writes.
struct Trial {
    blocks: Vec<TrialBlock>,
}

impl Trial {
    fn new(current: &Image3F, plans: &[&TiledSpline]) -> Self {
        if let [plan] = plans {
            return Self {
                blocks: plan
                    .tiles
                    .iter()
                    .map(|tile| TrialBlock::load(current, tile.cell))
                    .collect(),
            };
        }
        let mut cells: Vec<_> = plans
            .iter()
            .flat_map(|p| p.tiles.iter().map(|t| t.cell))
            .collect();
        cells.shared_sort();
        cells.dedup();
        let blocks = cells
            .into_iter()
            .map(|cell| TrialBlock::load(current, cell))
            .collect();
        Self { blocks }
    }

    /// Load and draw one alternative in block order.
    fn drawn(current: &Image3F, plan: &TiledSpline) -> Self {
        Self::drawn_with(current, plan, None)
    }

    fn drawn_with(current: &Image3F, plan: &TiledSpline, weights: Option<&RenderWeights>) -> Self {
        let blocks = plan
            .tiles
            .iter()
            .map(|tile| {
                let mut block = TrialBlock::load(current, tile.cell);
                plan.draw_weighted(tile, &mut block.pixels, -1.0, weights);
                block
            })
            .collect();
        Self { blocks }
    }

    /// Merge the restored incumbent and replacement's sorted cells. Only
    /// cells outside the incumbent need to be read from the current image.
    fn replacement(current: &Image3F, restored: &Self, plan: &TiledSpline) -> Self {
        let mut cached = restored.blocks.iter().peekable();
        let mut cells = plan.tiles.iter().map(|tile| tile.cell).peekable();
        let merged = std::iter::from_fn(move || {
            match (cached.peek(), cells.peek()) {
                (Some(block), Some(&cell)) if cell <= block.cell => {
                    cells.next();
                    if cell < block.cell {
                        return Some((cell, None));
                    }
                }
                (None, _) => return cells.next().map(|cell| (cell, None)),
                _ => {}
            }
            cached.next().map(|block| (block.cell, Some(block)))
        });
        // Reserve the union size. Most replacements overlap the incumbent.
        let mut blocks = Vec::with_capacity(merged.clone().count());
        blocks.extend(merged.map(|(cell, cached)| {
            cached
                .cloned()
                .unwrap_or_else(|| TrialBlock::load(current, cell))
        }));
        Self { blocks }
    }

    fn draw(&mut self, plan: &TiledSpline, sign: f32) {
        self.draw_with(plan, sign, None);
    }

    fn draw_with(&mut self, plan: &TiledSpline, sign: f32, weights: Option<&RenderWeights>) {
        let mut blocks = self.blocks.iter_mut();
        for tile in &plan.tiles {
            let block = blocks.find(|block| block.cell == tile.cell).unwrap();
            plan.draw_weighted(tile, &mut block.pixels, sign, weights);
        }
    }

    /// `draw` with the tiles of a long curve spread over the pool. Each tile
    /// writes its own block, in the same sample order.
    fn draw_pooled(
        &mut self,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
        plan: &TiledSpline,
        sign: f32,
    ) {
        const CHUNK: usize = 16;
        if pool.num_threads() == 1 || plan.tiles.len() < 4 * CHUNK {
            return self.draw(plan, sign);
        }
        let mut blocks = self.blocks.iter_mut();
        let mut pairs: Vec<_> = plan
            .tiles
            .iter()
            .map(|tile| (tile, blocks.find(|block| block.cell == tile.cell).unwrap()))
            .collect();
        let mut chunks: Vec<_> = pairs.chunks_mut(CHUNK).collect();
        pool.steal_for_each_mut(scratch, &mut chunks, |_, chunk, _| {
            for (tile, block) in chunk.iter_mut() {
                plan.draw_tile(tile, &mut block.pixels, sign);
            }
        });
    }

    /// When proposals leave workers free, split a large replacement into
    /// contiguous block ranges. Only the final addition runs in raster order.
    #[allow(clippy::too_many_arguments)]
    fn score_replacement(
        &mut self,
        model: &BlockModel,
        scratch: &mut CoderScratch,
        current: &Image3F,
        plan: &TiledSpline,
        quant_field: &[f32],
        cache: &[OnceLock<(f32, f32)>],
        forbidden: Option<&[bool]>,
        weights: Option<&RenderWeights>,
        proposals: usize,
    ) -> Option<f32> {
        let pool = &model.ctx.thread_pool;
        let costs = BlockCosts::Shared(cache);
        if pool.num_threads() <= proposals || self.blocks.len() < 64 {
            self.draw_with(plan, -1.0, weights);
            return self.delta_with(model, current, quant_field, costs, forbidden, |_| {});
        }
        const CHUNK: usize = 12;
        let mut terms = vec![None; self.blocks.len()];
        let mut chunks: Vec<_> = self
            .blocks
            .chunks_mut(CHUNK)
            .zip(terms.chunks_mut(CHUNK))
            .collect();
        pool.steal_for_each_mut(scratch, &mut chunks, |_, (blocks, terms), _| {
            // The trial includes restored cells absent from the replacement.
            let first = plan.tiles.partition_point(|t| t.cell < blocks[0].cell);
            let mut tiles = plan.tiles[first..].iter().peekable();
            for (block, term) in blocks.iter_mut().zip(terms.iter_mut()) {
                if let Some(tile) = tiles.next_if(|tile| tile.cell == block.cell) {
                    plan.draw_weighted(tile, &mut block.pixels, -1.0, weights);
                }
                *term = block.delta(model, current, quant_field, costs, forbidden);
            }
        });
        terms
            .into_iter()
            .try_fold(0.0, |sum, term| Some(sum + term?))
    }

    fn delta(
        &mut self,
        model: &BlockModel,
        current: &Image3F,
        quant_field: &[f32],
        cache: &[Option<(f32, f32)>],
        forbidden: Option<&[bool]>,
    ) -> Option<f32> {
        self.delta_with(
            model,
            current,
            quant_field,
            BlockCosts::Current(cache),
            forbidden,
            |_| {},
        )
    }

    fn delta_with(
        &mut self,
        model: &BlockModel,
        current: &Image3F,
        quant_field: &[f32],
        cache: BlockCosts<'_>,
        forbidden: Option<&[bool]>,
        mut save: impl FnMut(f32),
    ) -> Option<f32> {
        let mut delta = 0.0;
        for block in &mut self.blocks {
            let term = block.delta(model, current, quant_field, cache, forbidden)?;
            save(term);
            delta += term;
        }
        Some(delta)
    }

    fn commit(&self, image: &mut Image3F) {
        let (w, h) = (image.xsize(), image.ysize());
        let blocks_w = w.div_ceil(8);
        for block in &self.blocks {
            let (x0, y0) = (block.cell % blocks_w * 8, block.cell / blocks_w * 8);
            let (width, height) = ((w - x0).min(8), (h - y0).min(8));
            for (c, plane) in block.pixels.iter().enumerate() {
                for y in 0..height {
                    image.plane_row_mut(c, y0 + y)[x0..x0 + width]
                        .copy_from_slice(&plane[y * 8..y * 8 + width]);
                }
            }
        }
    }
}

/// Each term belongs to one tile in the plan's raster order. Keeping the
/// individual addends lets repricing reproduce the original f32 reduction.
struct SplineScore {
    delta: f32,
    terms: Vec<f32>,
}

impl SplineScore {
    fn rescore(
        &self,
        plan: &TiledSpline,
        model: &BlockModel,
        current: &Image3F,
        quant_field: &[f32],
        cache: &[OnceLock<(f32, f32)>],
        forbidden: Option<&[bool]>,
        changed: &[bool],
    ) -> Option<f32> {
        debug_assert_eq!(self.terms.len(), plan.tiles.len());
        let mut delta = 0.0;
        for (tile, &term) in plan.tiles.iter().zip(&self.terms) {
            delta += if changed[tile.cell] {
                let mut block = TrialBlock::load(current, tile.cell);
                plan.draw_tile(tile, &mut block.pixels, -1.0);
                block.delta(
                    model,
                    current,
                    quant_field,
                    BlockCosts::Shared(cache),
                    forbidden,
                )?
            } else {
                term
            };
        }
        Some(delta)
    }
}

fn dot_tile_count((x0, y0, x1, y1): PixelBox) -> usize {
    (x1 / 8 - x0 / 8 + 1) * (y1 / 8 - y0 / 8 + 1)
}

// Preserve the individual addends, since subtracting stale costs from the
// sum would round differently. A bound can reject a whole trial before any
// tiles are visited. NaN marks those missing terms and untouched tiles.
enum DotTerms<'a> {
    None,
    Save(&'a mut [f32]),
    Reuse(&'a [f32], &'a [bool]),
}

/// Score a dot one block at a time in both passes. The winning dot can be
/// drawn directly on the residual, so no proposal needs to own a trial.
#[allow(clippy::too_many_arguments)]
fn score_dot(
    model: &BlockModel,
    current: &Image3F,
    quant_field: &[f32],
    window: &DotWindow,
    forbidden: Option<&[bool]>,
    template: &dots::DotTemplate,
    bounds: PixelBox,
    center: Point<i32>,
    costs: &mut DotCosts,
    mut terms: DotTerms<'_>,
) -> Option<f32> {
    let blocks_w = current.xsize().div_ceil(8);
    costs.prepare(center, template.key, bounds, dot_tile_count(bounds));
    let colors = [template.key.2, 0, template.key.3];
    let ox = center.x - template.radius;
    let oy = center.y - template.radius;
    let side = template.side;
    // The dense tiles have the same row-major order for every color
    // sharing this shape. The cache index is the tile ordinal.
    let mut delta = 0.0;
    for (i, (bx, by, base)) in window.blocks(bounds).enumerate() {
        let cell = by * blocks_w + bx;
        if let DotTerms::Reuse(saved, changed) = &terms
            && !changed[cell]
            && !saved[i].is_nan()
        {
            delta += saved[i];
            continue;
        }
        let (tx, ty) = (bx * 8, by * 8);
        let (left, top) = (bounds.0.max(tx), bounds.1.max(ty));
        let block = DotTile {
            planes: &template.xyb,
            side,
            start: (top as i32 - oy) as usize * side + (left as i32 - ox) as usize,
            tx,
            ty,
            left: left - tx,
            top: top - ty,
            width: (bounds.2 + 1).min(tx + 8) - left,
            height: (bounds.3 + 1).min(ty + 8) - top,
        };
        let source = window.source(bx, by);
        if !block.touched(source) {
            continue;
        }
        if forbidden.is_some_and(|mask| mask[cell]) {
            return None;
        }
        let qac = quant_field[cell];
        let (d0, r0) = base.total;
        let (mut d1, mut r1) = (0.0, 0.0);
        for (c, color) in colors.into_iter().enumerate() {
            let compute = || model.plane_cost(c, &block.plane(current, source, c), qac);
            let (d, r) = if c == 0 && color == 0 {
                base.x
            } else {
                costs.plane_cost(i, c, color, compute)
            };
            d1 += model.weights[c] * d;
            r1 += r;
        }
        let term = (d1 - d0) + crate::ac_strategy::RD_LAMBDA * (r1 - r0);
        if let DotTerms::Save(saved) = &mut terms {
            saved[i] = term;
        }
        delta += term;
    }
    Some(delta)
}

fn cache_blocks(
    model: &BlockModel,
    current: &Image3F,
    quant_field: &[f32],
    cache: &mut [Option<(f32, f32)>],
    plan: &TiledSpline,
) {
    let blocks_w = current.xsize().div_ceil(8);
    for tile in &plan.tiles {
        cache[tile.cell].get_or_insert_with(|| {
            model.cost(
                current,
                tile.cell % blocks_w,
                tile.cell / blocks_w,
                quant_field[tile.cell],
            )
        });
    }
}

#[cfg(test)]
fn block_touched(a: &Image3F, b: &Image3F, bx: usize, by: usize) -> bool {
    let (w, h) = (a.xsize(), a.ysize());
    for y in by * 8..(by * 8 + 8).min(h) {
        let (ay, ty) = (a.plane_row(1, y), b.plane_row(1, y));
        let (ax, tx) = (a.plane_row(0, y), b.plane_row(0, y));
        let (ab, tb) = (a.plane_row(2, y), b.plane_row(2, y));
        let xs = bx * 8..(bx * 8 + 8).min(w);
        if ay[xs.clone()]
            .iter()
            .zip(&ty[xs.clone()])
            .zip(ax[xs.clone()].iter().zip(&tx[xs.clone()]))
            .zip(ab[xs.clone()].iter().zip(&tb[xs]))
            .any(|(((&ay, &ty), (&ax, &tx)), (&ab, &tb))| {
                (ay - ty).abs() > 1e-5 || (ax - tx).abs() > 1e-6 || (ab - tb).abs() > 1e-5
            })
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
fn trial_cost(
    model: &BlockModel,
    current: &Image3F,
    trial: &Image3F,
    quant_field: &[f32],
    block_cache: &mut [Option<(f32, f32)>],
    b: PixelBox,
    forbidden: Option<&[bool]>,
) -> Option<f32> {
    let blocks_w = current.xsize().div_ceil(8);
    let mut delta = 0.0;
    for by in b.1 / 8..=b.3 / 8 {
        for bx in b.0 / 8..=b.2 / 8 {
            if !block_touched(current, trial, bx, by) {
                continue;
            }
            let cell = by * blocks_w + bx;
            if forbidden.is_some_and(|mask| mask[cell]) {
                return None;
            }
            let qac = quant_field[cell];
            let (d0, r0) =
                *block_cache[cell].get_or_insert_with(|| model.cost(current, bx, by, qac));
            let (d1, r1) = model.cost(trial, bx, by, qac);
            delta += (d1 - d0) + crate::ac_strategy::RD_LAMBDA * (r1 - r0);
        }
    }
    Some(delta)
}

/// Simplify accepted curves with joint thinning, single deletion and pair
/// collapse. Every proposal competes on the rendered residual and token cost;
/// color and width coefficients stay fixed, so no image fit is rebuilt.
fn prune_selected(
    model: &BlockModel,
    scratch: &mut CoderScratch,
    current: &mut Image3F,
    quant_field: &[f32],
    kept: &mut [QuantizedSpline],
    prices: &CostModel,
    forbidden: Option<&[bool]>,
) {
    let (w, h) = (current.xsize(), current.ysize());
    let blocks_w = w.div_ceil(8);
    // Cap speculation so early acceptances discard at most two trials.
    // Spare workers can render and score portions of each long curve.
    let batch_size = model.ctx.thread_pool.num_threads().min(3);
    enum Change {
        Thin(usize),
        Delete(usize),
        Merge(usize),
    }
    let mut cache = vec![OnceLock::new(); blocks_w * h.div_ceil(8)];
    let mut weights = RenderWeights::default();
    let mut cached = false;
    let mut try_points = |sp: &mut QuantizedSpline,
                          incumbent: &mut TiledSpline,
                          incumbent_bits: &mut f32,
                          restored: &mut Option<Trial>,
                          change: Change,
                          count: usize|
     -> Option<usize> {
        incumbent.bounds()?;
        // Restore the incumbent once across consecutive rejected proposals.
        // Combining planning and scoring avoids a second pool dispatch.
        let restored_trial = restored.get_or_insert_with(|| {
            let mut trial = Trial::new(current, &[incumbent]);
            // Short curves have little unchanged arc before a moved knot.
            cached = batch_size == 1
                && sp.points.len() >= 7
                && weights.prepare(std::slice::from_ref(incumbent));
            if cached {
                trial.draw_with(incumbent, 1.0, Some(&weights));
            } else {
                trial.draw_pooled(&model.ctx.thread_pool, scratch, incumbent, 1.0);
            }
            trial
        });
        let evaluate = |points: Vec<Point<i32>>, scratch: &mut CoderScratch| {
            if points.len() < 2
                || points.len() >= sp.points.len()
                || points.array_windows::<2>().any(|p| p[0] == p[1])
                || points
                    .iter()
                    .any(|p| p.x < 0 || p.y < 0 || p.x >= w as i32 || p.y >= h as i32)
            {
                return None;
            }
            let simpler = QuantizedSpline {
                points,
                dct: sp.dct,
            };
            let bits = prices.spline_bits(&simpler);
            let plan = RenderPlan::new(model.ctx, &simpler, QUANT_ADJUST, w, h).tiled();
            plan.bounds()?;
            let mut trial = Trial::replacement(current, restored_trial, &plan);
            let delta = trial.score_replacement(
                model,
                scratch,
                current,
                &plan,
                quant_field,
                &cache,
                forbidden,
                cached.then_some(&weights),
                count,
            )?;
            let extra = bits - *incumbent_bits;
            (delta + crate::ac_strategy::RD_LAMBDA * margin(model.distance) * extra < 0.0)
                .then_some((simpler, plan, bits, trial))
        };
        let trials = model
            .ctx
            .thread_pool
            .steal_map(scratch, count, |offset, scratch| {
                let points = match change {
                    Change::Thin(phase) => sp
                        .points
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i == 0 || i + 1 == sp.points.len() || i % 2 == phase)
                        .map(|(_, &point)| point)
                        .collect(),
                    Change::Delete(start) => {
                        let mut points = sp.points.clone();
                        points.remove(start + offset);
                        points
                    }
                    Change::Merge(start) => {
                        super::fit::collapse_control_pair(model.ctx, &sp.points, start + offset)?
                    }
                };
                Some(evaluate(points, scratch))
            });
        // Greedy pruning accepts the first improving proposal, not the best
        // of the batch. Later trials used stale geometry after this commit.
        for (index, trial) in trials.into_iter().enumerate() {
            // A failed pair collapse ends this sweep at that position.
            // Check for it only after giving earlier edits a chance to win.
            let Some((simpler, proposal, bits, trial)) = trial? else {
                continue;
            };
            trial.commit(current);
            for block in &trial.blocks {
                cache[block.cell] = OnceLock::new();
            }
            *sp = simpler;
            *incumbent = proposal;
            *incumbent_bits = bits;
            *restored = None;
            return Some(index);
        }
        Some(count)
    };
    for sp in kept {
        if sp.points.len() < 3 {
            continue;
        }
        let mut incumbent = RenderPlan::new(model.ctx, sp, QUANT_ADJUST, w, h).tiled();
        let mut incumbent_bits = prices.spline_bits(sp);
        let mut restored = None;
        // Deleting only one regularly spaced knot can make its double deltas
        // expensive. These proposals can cross that barrier in one decision.
        for phase in 0..2 {
            if sp.points.len() < 5 {
                break;
            }
            try_points(
                sp,
                &mut incumbent,
                &mut incumbent_bits,
                &mut restored,
                Change::Thin(phase),
                1,
            );
        }
        for merge in [false, true] {
            let mut i = 1;
            let tail = if merge { 2 } else { 1 };
            while i + tail < sp.points.len() {
                let count = batch_size.min(sp.points.len() - tail - i);
                let change = if merge {
                    Change::Merge(i)
                } else {
                    Change::Delete(i)
                };
                let Some(skipped) = try_points(
                    sp,
                    &mut incumbent,
                    &mut incumbent_bits,
                    &mut restored,
                    change,
                    count,
                ) else {
                    break;
                };
                // Resume at the accepted index, accounting for the shift
                // of the next control, or skip the whole rejected batch.
                i += skipped;
            }
        }
    }
}

fn encode_dot_dictionary(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    references: &[crate::patches::PatchReference],
) -> BitWriter {
    let mut dictionary = BitWriter::new();
    crate::lossless::write_patch_dictionary_with_pool(
        references,
        false,
        scratch,
        &mut dictionary,
        Some(&ctx.thread_pool),
    );
    dictionary
}

fn encode_dot_plan(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    plan: &dots::DotPatches,
) -> BitWriter {
    let mut atlas = BitWriter::new();
    crate::lossless::encode_modular_xyb_atlas_tree_slot(
        &plan.atlas,
        plan.width,
        plan.height,
        None,
        ctx.speed,
        &ctx.thread_pool,
        scratch,
        crate::patches::DOT_PATCH_REF_ID,
        &mut atlas,
    );
    atlas
}

/// Subtract the winning lattice templates in order within each row band.
fn draw_dots(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    image: &mut Image3F,
    dots: &[DotDraw<'_>],
) {
    const BAND_ROWS: usize = 64;
    const MIN_PARALLEL_DOTS: usize = 384;
    let (w, h) = (image.xsize(), image.ysize());
    if ctx.thread_pool.num_threads() == 1 || dots.len() < MIN_PARALLEL_DOTS {
        let mut planes = image.all_planes_mut().map(|plane| plane.as_mut_slice());
        for dot in dots {
            dot.draw_band(&mut planes, 0, w, ctx.add_scaled);
        }
        return;
    }
    let bands = image.row_bands_mut(h.div_ceil(BAND_ROWS));
    let rows = bands[0][0].len() / w;
    let mut members = vec![Vec::new(); bands.len()];
    for (k, dot) in dots.iter().enumerate() {
        let radius = dot.template.radius;
        let y0 = (dot.center.y - radius).max(0) as usize;
        let y1 = ((dot.center.y + radius) as usize).min(h - 1);
        for members in &mut members[y0 / rows..=y1 / rows] {
            members.push(k);
        }
    }
    let mut jobs: Vec<_> = bands.into_iter().zip(members).collect();
    ctx.thread_pool
        .steal_for_each_mut(scratch, &mut jobs, |band, (planes, members), _| {
            for &k in members.iter() {
                dots[k].draw_band(planes, band * rows, w, ctx.add_scaled);
            }
        });
}

/// Price the blocks covered by surviving templates in the committed residual.
/// The caller sums in raster order once the atlas and dictionary costs are known.
fn dot_residual_gains<'a>(
    model: &BlockModel,
    original: &Image3F,
    current: &Image3F,
    quant_field: &[f32],
    original_costs: &[Option<DotBlockCost>],
    dots: impl Iterator<Item = DotDraw<'a>>,
) -> Vec<Vec<f32>> {
    let ctx = model.ctx;
    let (w, h) = (current.xsize(), current.ysize());
    let scratch = &mut CoderScratch::lossless();
    let blocks_w = w.div_ceil(8);
    let mut touched = vec![false; blocks_w * h.div_ceil(8)];
    for DotDraw { center, template } in dots {
        let x0 = (center.x - template.radius) as usize;
        let y0 = (center.y - template.radius) as usize;
        for by in y0 / 8..=(y0 + template.side - 1) / 8 {
            touched[by * blocks_w..][x0 / 8..=(x0 + template.side - 1) / 8].fill(true);
        }
    }
    const COST_BAND: usize = 64;

    ctx.thread_pool
        .steal_map(scratch, touched.len().div_ceil(COST_BAND), |band, _| {
            let start = band * COST_BAND;
            touched[start..(start + COST_BAND).min(touched.len())]
                .iter()
                .enumerate()
                .filter_map(|(offset, &touches)| {
                    if !touches {
                        return None;
                    }
                    let cell = start + offset;
                    let (bx, by) = (cell % blocks_w, cell / blocks_w);
                    let (d0, r0) = original_costs
                        .get(cell)
                        .copied()
                        .flatten()
                        .map(|cost| cost.total)
                        .unwrap_or_else(|| model.cost(original, bx, by, quant_field[cell]));
                    let (d1, r1) = model.cost(current, bx, by, quant_field[cell]);
                    Some((d0 - d1) / crate::ac_strategy::RD_LAMBDA + r0 - r1)
                })
                .collect::<Vec<_>>()
        })
}

/// Charges the selected dots their real atlas and dictionary bits, shared per
/// template. Placements on unprofitable templates can reuse a paying template
/// before being removed. Rechecks the retained residual against the original
/// image and returns its net gain and final RGB atlas and dictionary encoding.
fn prune_dot_templates(
    model: &BlockModel,
    scratch: &mut CoderScratch,
    original: &Image3F,
    current: &mut Image3F,
    quant_field: &[f32],
    mut kept: Vec<dots::Dot>,
    raw: &mut [f32],
    candidates: &[dots::DotCandidate],
    kept_candidates: &[usize],
    forbidden: Option<&[bool]>,
    templates: &dots::DotTemplates,
    original_costs: &[Option<DotBlockCost>],
) -> (f32, Option<dots::DotEncoding>) {
    debug_assert_eq!(raw.len(), kept.len());
    debug_assert_eq!(kept_candidates.len(), kept.len());
    let ctx = model.ctx;
    let (w, h) = (current.xsize(), current.ysize());
    let mut ids: Vec<_> = kept.iter().map(|dot| templates.index(dot.key)).collect();
    let mut alive = vec![true; kept.len()];
    // Removal rounds price each template at the second pass's estimate; a
    // Slow atlas encode costs tens of milliseconds. The final set is encoded
    // for real, judged on those bits and carried to output.
    for round in 0..=8 {
        let idx: Vec<usize> = (0..kept.len()).filter(|&i| alive[i]).collect();
        if idx.is_empty() {
            return (0.0, None);
        }
        let groups =
            dots::group_positions(templates, idx.iter().map(|&i| (ids[i], kept[i].center)));
        let mut plan = dots::pack_dot_patches(templates, &groups, false);
        let mut atlas_bits = DOT_TEMPLATE_BITS * plan.references.len() as f32;
        // Preserve candidate order in both sums. Each template has the
        // same charge for all its placements, even when several are dropped.
        let mut gains = vec![0.0f32; groups.len()];
        let mut total = 0.0;
        for &i in &idx {
            gains[ids[i]] += raw[i];
            total += raw[i];
        }
        let per_template = atlas_bits / plan.references.len() as f32;
        let encode =
            |scratch: &mut CoderScratch| encode_dot_dictionary(ctx, scratch, &plan.references);
        let mut dictionary = None;
        let count = idx.len() as f32;
        // The raster-order prefix stream is an upper bound on the winning
        // dictionary. If even free positions lose, or the upper bound pays,
        // ordering the positions cannot change this template's fate.
        let upper = crate::lossless::patch_dictionary_bound(&plan.references, scratch) as f32;
        let charge_at =
            |id: usize, bits: f32| groups[id].len() as f32 * (bits / count) + per_template;
        let ambiguous = groups.iter().enumerate().any(|(id, group)| {
            !group.is_empty() && gains[id] >= per_template && gains[id] < charge_at(id, upper)
        });
        let pruning_bits = if ambiguous || total < atlas_bits + upper {
            dictionary
                .get_or_insert_with(|| encode(scratch))
                .bits_written() as f32
        } else {
            upper
        };
        let per_dot = pruning_bits / count;
        let charge = |id: usize| charge_at(id, pruning_bits);
        let losing: Vec<usize> = idx
            .iter()
            .copied()
            .filter(|&i| gains[ids[i]] < charge(ids[i]))
            .collect();
        let dropped = if losing.is_empty() && total < atlas_bits + pruning_bits {
            &idx
        } else {
            &losing
        };
        if dropped.is_empty() || round == 8 {
            // Zero padding can help Modular prediction, so race the trimmed
            // layout only once for the final set instead of assuming it wins.
            let trimmed = dots::pack_dot_patches(templates, &groups, true);
            // Both layouts render identically. Measure the residual once
            // while encoding the atlases and any outstanding dictionaries.
            // Only actual bit counts enter the layout race and final gain.
            let jobs = 3 + usize::from(dictionary.is_none());
            let (encodes, gains) = ctx.thread_pool.join(
                || {
                    ctx.thread_pool
                        .steal_map(scratch, jobs, |job, scratch| match job {
                            0 => encode_dot_plan(ctx, scratch, &plan),
                            1 => encode_dot_plan(ctx, scratch, &trimmed),
                            2 => encode_dot_dictionary(ctx, scratch, &trimmed.references),
                            _ => encode(scratch),
                        })
                },
                || {
                    let dots = idx.iter().map(|&i| DotDraw {
                        center: kept[i].center,
                        template: &templates.items[ids[i]],
                    });
                    dot_residual_gains(model, original, current, quant_field, original_costs, dots)
                },
            );
            let mut encodes = encodes.into_iter();
            let mut atlas = encodes.next().unwrap();
            let trimmed_atlas = encodes.next().unwrap();
            let trimmed_dictionary = encodes.next().unwrap();
            let mut dictionary = dictionary.unwrap_or_else(|| encodes.next().unwrap());
            let mut dictionary_bits = dictionary.bits_written() as f32;
            atlas_bits = atlas.bits_written() as f32;
            let trimmed_dictionary_bits = trimmed_dictionary.bits_written() as f32;
            let trimmed_bits = trimmed_atlas.bits_written() as f32;
            if trimmed_bits + trimmed_dictionary_bits < atlas_bits + dictionary_bits {
                plan = trimmed;
                atlas = trimmed_atlas;
                dictionary = trimmed_dictionary;
                atlas_bits = trimmed_bits;
                dictionary_bits = trimmed_dictionary_bits;
            }
            let mut gain = -(atlas_bits + dictionary_bits);
            for delta in gains.into_iter().flatten() {
                gain += delta;
            }
            let mut alive = alive.into_iter();
            kept.retain(|_| alive.next().unwrap());
            return (
                gain,
                Some(dots::DotEncoding {
                    dots: kept,
                    atlas: Arc::new(atlas),
                    dictionary: Arc::new(dictionary),
                    references: plan.references,
                }),
            );
        }
        let mut cache = vec![None; w.div_ceil(8) * h.div_ceil(8)];
        for &i in dropped {
            let dot = kept[i];
            let incumbent =
                RenderPlan::dot(ctx, dot.center, templates.items[ids[i]].clone(), w, h).tiled();
            // Reuse a paying template at the fitted width and brightness.
            // The original alternative order still resolves ties.
            let alternatives: Vec<_> = candidates[kept_candidates[i]]
                .alts
                .iter()
                .filter(|key| key.0 == dot.key.0 && key.1 == dot.key.1)
                .map(|&key| templates.index(key))
                .filter(|&id| !groups[id].is_empty() && gains[id] >= charge(id))
                .map(|id| {
                    let plan =
                        RenderPlan::dot(ctx, dot.center, templates.items[id].clone(), w, h).tiled();
                    (id, plan)
                })
                .collect();
            if !alternatives.is_empty() {
                cache_blocks(model, current, quant_field, &mut cache, &incumbent);
            }
            let mut restored = Trial::new(current, &[&incumbent]);
            restored.draw(&incumbent, 1.0);
            let mut best: Option<(f32, usize, Trial)> = None;
            for &(id, ref plan) in &alternatives {
                cache_blocks(model, current, quant_field, &mut cache, plan);
                let mut trial = Trial::replacement(current, &restored, plan);
                trial.draw(plan, -1.0);
                let Some(delta) = trial.delta(model, current, quant_field, &cache, forbidden)
                else {
                    continue;
                };
                let gain = raw[i] - delta / crate::ac_strategy::RD_LAMBDA;
                if gain > 0.0 && best.as_ref().is_none_or(|(best, _, _)| gain > *best) {
                    best = Some((gain, id, trial));
                }
            }
            // All replacements pay the same position price. Only a
            // positive winner inside the bound needs the exact dictionary.
            let trial = if let Some((gain, id, trial)) = best.filter(|&(gain, _, _)| {
                gain > per_dot
                    || gain
                        > dictionary
                            .get_or_insert_with(|| encode(scratch))
                            .bits_written() as f32
                            / count
            }) {
                raw[i] = gain;
                ids[i] = id;
                kept[i].key = templates.items[id].key;
                trial
            } else {
                alive[i] = false;
                restored
            };
            trial.commit(current);
            for block in &trial.blocks {
                cache[block.cell] = None;
            }
        }
    }
    unreachable!()
}

/// Width refinement starts with a constant width. Its largest possible
/// increase is one DC step plus two harmonics of amplitude sqrt(2) each.
/// Five DC steps cover that sum with more than one step of rounding slack.
/// The arc positions, sample multipliers and color channels never change.
fn width_support(ctx: &EncodingContext, sp: &QuantizedSpline, w: usize, h: usize) -> Vec<usize> {
    let mut wide = sp.clone();
    wide.dct[3][0] += 5;
    RenderPlan::new(ctx, &wide, QUANT_ADJUST, w, h)
        .tiled()
        .tiles
        .into_iter()
        .map(|tile| tile.cell)
        .collect()
}

struct WidthSearch {
    index: usize,
    curve: (Vec<super::ArcSample>, f32),
    incumbent: Option<TiledSpline>,
    restored: Option<Trial>,
    best: Option<(f32, QuantizedSpline, TiledSpline, Trial)>,
}

/// A pruned curve can leave a thin residual along its length. On long lines
/// try one wider mean before fitting the first two width harmonics. Score
/// each step with the decoder render and its token cost.
fn refine_selected_widths(
    model: &BlockModel,
    scratch: &mut CoderScratch,
    current: &mut Image3F,
    quant_field: &[f32],
    kept: &mut [QuantizedSpline],
    prices: &CostModel,
    forbidden: Option<&[bool]>,
) {
    let (w, h) = (current.xsize(), current.ysize());
    let pool = &model.ctx.thread_pool;
    let mut cache = vec![OnceLock::new(); w.div_ceil(8) * h.div_ceil(8)];
    let can_batch = pool.num_threads() > 1
        && kept.len() >= 4
        && kept.iter().all(|sp| {
            !dots::is_dot(sp)
                && (1..=12).contains(&sp.dct[3][0])
                && sp.dct[3][1..].iter().all(|&v| v == 0)
        });
    let batches = if can_batch {
        let cells = pool.steal_map(scratch, kept.len(), |i, _| {
            width_support(model.ctx, &kept[i], w, h)
        });
        schedule_tiles(kept.len(), cache.len(), |i| cells[i].iter().copied())
    } else {
        (0..kept.len()).map(|i| vec![i]).collect()
    };

    let mut states = Vec::new();
    for batch in batches {
        states.clear();
        states.extend(
            batch
                .into_iter()
                .filter(|&index| !dots::is_dot(&kept[index]))
                .map(|index| WidthSearch {
                    index,
                    curve: sample_curve(&kept[index].points),
                    incumbent: None,
                    restored: None,
                    best: None,
                }),
        );
        // Use the pool once per coefficient. A lone curve can still split a
        // large render across workers, as in the serial sweep.
        let parallel = states.len() > 1;
        let draw =
            |trial: &mut Trial, plan: &TiledSpline, sign: f32, scratch: &mut CoderScratch| {
                if parallel {
                    trial.draw(plan, sign);
                } else {
                    trial.draw_pooled(pool, scratch, plan, sign);
                }
            };
        for i in 0..=2 {
            pool.steal_for_each_mut(scratch, &mut states, |_, state, scratch| {
                let curve = &state.curve;
                if i == 0 && curve.1 < MIN_MEAN_WIDTH_ARC {
                    return;
                }
                let sp = &kept[state.index];
                let mut best = None;
                let incumbent_bits = prices.spline_bits(sp);
                let steps: &[i32] = if i == 0 { &[1] } else { &[-1, 1] };
                for &step in steps {
                    let mut proposal = sp.clone();
                    let Some(value) = proposal.dct[3][i].checked_add(step) else {
                        continue;
                    };
                    proposal.dct[3][i] = value;
                    let dc = proposal.dct[3][0] as f32;
                    let swing = std::f32::consts::SQRT_2
                        * proposal.dct[3][1..]
                            .iter()
                            .map(|x| x.unsigned_abs() as f32)
                            .sum::<f32>();
                    // Bound every arc sample, including those between DCT knots.
                    // Units are the format's quantized sigma lattice.
                    if dc - swing < 0.5 || dc + swing > 12.0 {
                        continue;
                    }
                    let plan =
                        RenderPlan::from_curve(model.ctx, &proposal, QUANT_ADJUST, w, h, curve)
                            .tiled();
                    if plan.bounds().is_none() {
                        continue;
                    }
                    let restored = state.restored.get_or_insert_with(|| {
                        let plan = state.incumbent.get_or_insert_with(|| {
                            RenderPlan::from_curve(model.ctx, sp, QUANT_ADJUST, w, h, curve).tiled()
                        });
                        let mut trial = Trial::new(current, &[plan]);
                        draw(&mut trial, plan, 1.0, scratch);
                        trial
                    });
                    let mut trial = Trial::replacement(current, restored, &plan);
                    draw(&mut trial, &plan, -1.0, scratch);
                    let Some(delta) = trial.delta_with(
                        model,
                        current,
                        quant_field,
                        BlockCosts::Shared(&cache),
                        forbidden,
                        |_| {},
                    ) else {
                        continue;
                    };
                    let bits = prices.spline_bits(&proposal) - incumbent_bits;
                    let delta =
                        delta + crate::ac_strategy::RD_LAMBDA * margin(model.distance) * bits;
                    if delta < -1e-6 && best.as_ref().is_none_or(|(d, _, _, _)| delta < *d) {
                        best = Some((delta, proposal, plan, trial));
                    }
                }
                state.best = best;
            });
            for state in &mut states {
                if let Some((_, proposal, plan, trial)) = state.best.take() {
                    trial.commit(current);
                    for block in &trial.blocks {
                        cache[block.cell] = OnceLock::new();
                    }
                    kept[state.index] = proposal;
                    state.incumbent = Some(plan);
                    state.restored = None;
                }
            }
        }
    }
}

/// The pre-test sees unrefined geometry, so it lets through splines whose
/// VarDCT saving covers only this share of their (prior-priced) bits.
const PRETEST_BITS_SHARE: f32 = 0.25;

/// RD pre-tests all read the untouched image, so fitting workers can share
/// its block costs. A block is transformed only when a trial changes it.
pub(crate) struct Pretest<'a> {
    model: BlockModel<'a>,
    xyb: &'a Image3F,
    quant_field: &'a [f32],
    prices: CostModel,
    costs: Vec<OnceLock<(f32, f32)>>,
}

impl<'a> Pretest<'a> {
    pub(crate) fn new(
        ctx: &'a EncodingContext,
        distance: f32,
        xyb: &'a Image3F,
        quant_field: &'a [f32],
    ) -> Self {
        let blocks = xyb.xsize().div_ceil(8) * xyb.ysize().div_ceil(8);
        Self {
            model: BlockModel::new(ctx, distance),
            xyb,
            quant_field,
            prices: CostModel::prior(1.0),
            costs: vec![OnceLock::new(); blocks],
        }
    }

    pub(crate) fn accepts(&self, spline: &QuantizedSpline) -> bool {
        let xyb = self.xyb;
        let plan = RenderPlan::new(
            self.model.ctx,
            spline,
            QUANT_ADJUST,
            xyb.xsize(),
            xyb.ysize(),
        )
        .tiled();
        if plan.bounds().is_none() {
            return false;
        }
        let mut delta = 0.0;
        for tile in &plan.tiles {
            let mut block = TrialBlock::load(xyb, tile.cell);
            plan.draw_tile(tile, &mut block.pixels, -1.0);
            let Some(term) = block.delta(
                &self.model,
                xyb,
                self.quant_field,
                BlockCosts::Shared(&self.costs),
                None,
            ) else {
                return false;
            };
            delta += term;
        }
        let bits = self.prices.spline_bits(spline);
        delta
            + crate::ac_strategy::RD_LAMBDA
                * PRETEST_BITS_SHARE
                * margin(self.model.distance)
                * bits
            < 0.0
    }
}

// Residual distortion and rate are nonnegative in the DCT8 proxy. Even
// removing every modeled coefficient in the affected blocks cannot save more
// than their current objective. Cached block costs make this bound cheap.
fn dot_saving_bound(bounds: PixelBox, window: &DotWindow) -> f32 {
    let mut saving = 0.0;
    for (_, _, cost) in window.blocks(bounds) {
        let (distortion, rate) = cost.total;
        saving += distortion + crate::ac_strategy::RD_LAMBDA * rate;
    }
    // Slack for accumulation and subtractive rounding in Trial::delta.
    saving + 0.001 * (1.0 + saving)
}

/// Groups whose accepted pieces already cover this share of the line are left
/// alone unless several pieces overlap on it.
const GROUP_FULL_COVERAGE: f32 = 0.9;
const GROUP_SLACK: i32 = 8;

/// Decoder curve samples of a kept line spline and its control-point box.
struct KeptCurve {
    positions: Vec<Point<f32>>,
    tangents: Vec<Point<f32>>,
    lo: Point<i32>,
    hi: Point<i32>,
}

impl KeptCurve {
    fn new(sp: &QuantizedSpline) -> Option<Self> {
        if dots::is_dot(sp) {
            return None;
        }
        let (positions, tangents) = curve_samples(&sp.points);
        if positions.len() < 2 {
            return None;
        }
        let (mut lo, mut hi) = (sp.points[0], sp.points[0]);
        for p in &sp.points {
            lo = Point::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Point::new(hi.x.max(p.x), hi.y.max(p.y));
        }
        Some(Self {
            positions,
            tangents,
            lo,
            hi,
        })
    }
}

fn has_chroma(sp: &QuantizedSpline) -> bool {
    sp.dct[0].iter().chain(&sp.dct[2]).any(|&v| v != 0)
}

/// Decides each collinear group as a unit once accepted splines lie on it:
/// keep the accepted pieces, replace them with one whole-line spline, or drop
/// them. A line coded in pieces is sharp where a piece is and blurred between,
/// and pieces overlapping along it subtract the line twice. The whole line
/// pays the pieces' own charge: it replaces a line already judged worth
/// coding. Color the pieces carry is never traded for a luma-only line.
#[allow(clippy::too_many_arguments)]
fn decide_groups(
    model: &BlockModel,
    scratch: &mut CoderScratch,
    current: &mut Image3F,
    quant_field: &[f32],
    groups: &[LineGroup],
    kept: &mut Vec<QuantizedSpline>,
    kept_price: &mut Vec<f32>,
    prices: &CostModel,
    margin: f32,
    forbidden: Option<&[bool]>,
    gain_bits: &mut f32,
) {
    let lambda = crate::ac_strategy::RD_LAMBDA;
    let (w, h) = (current.xsize(), current.ysize());
    let mut curves: Vec<Option<KeptCurve>> = kept.iter().map(KeptCurve::new).collect();
    let mut cache = vec![OnceLock::new(); w.div_ceil(8) * h.div_ceil(8)];
    let invalidate = |cache: &mut [OnceLock<(f32, f32)>], trial: &Trial| {
        for block in &trial.blocks {
            cache[block.cell] = OnceLock::new();
        }
    };
    for group in groups {
        let index = LineIndex::new(&group.points, &unit_tangents(&group.points));
        let (mut lo, mut hi) = (group.points[0], group.points[0]);
        for p in &group.points {
            lo = Point::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Point::new(hi.x.max(p.x), hi.y.max(p.y));
        }
        let (lo, hi) = (
            Point::new(lo.x as i32 - GROUP_SLACK, lo.y as i32 - GROUP_SLACK),
            Point::new(hi.x as i32 + GROUP_SLACK, hi.y as i32 + GROUP_SLACK),
        );
        let mut members: Vec<usize> = curves
            .iter()
            .enumerate()
            .filter_map(|(i, curve)| {
                let curve = curve.as_ref()?;
                (curve.hi.x >= lo.x
                    && curve.lo.x <= hi.x
                    && curve.hi.y >= lo.y
                    && curve.lo.y <= hi.y
                    && index.holds(&curve.positions, &curve.tangents))
                .then_some(i)
            })
            .collect();
        if members.is_empty() {
            continue;
        }
        // Pieces traced in a neighboring group of the same line lie on the
        // whole-line alternatives instead.
        let (mut alt_positions, mut alt_tangents) = (Vec::new(), Vec::new());
        for (i, alt) in group.alts.iter().enumerate() {
            if !group.alts[..i].iter().any(|prev| prev.points == alt.points) {
                let (positions, tangents) = curve_samples(&alt.points);
                alt_positions.extend(positions);
                alt_tangents.extend(tangents);
            }
        }
        let alt_index = LineIndex::new(&alt_positions, &alt_tangents);
        let (mut alt_lo, mut alt_hi) = (lo, hi);
        for p in group.alts.iter().flat_map(|alt| alt.points.iter()) {
            alt_lo = Point::new(
                alt_lo.x.min(p.x - GROUP_SLACK),
                alt_lo.y.min(p.y - GROUP_SLACK),
            );
            alt_hi = Point::new(
                alt_hi.x.max(p.x + GROUP_SLACK),
                alt_hi.y.max(p.y + GROUP_SLACK),
            );
        }
        for (i, curve) in curves.iter().enumerate() {
            if let Some(curve) = curve
                && !members.contains(&i)
                && curve.hi.x >= alt_lo.x
                && curve.lo.x <= alt_hi.x
                && curve.hi.y >= alt_lo.y
                && curve.lo.y <= alt_hi.y
                && alt_index.overlaps(&curve.positions, &curve.tangents)
            {
                members.push(i);
            }
        }
        members.shared_sort();
        let member_points: Vec<Point<f32>> = members
            .iter()
            .flat_map(|&i| curves[i].as_ref().unwrap().positions.iter().copied())
            .collect();
        let member_tangents: Vec<Point<f32>> = members
            .iter()
            .flat_map(|&i| curves[i].as_ref().unwrap().tangents.iter().copied())
            .collect();
        let covered = LineIndex::new(&member_points, &member_tangents);
        let coverage =
            covered.count_near(index.points(), index.tangents()) as f32 / group.points.len() as f32;
        if coverage >= GROUP_FULL_COVERAGE && members.len() < 2 {
            continue;
        }
        let member_plans: Vec<TiledSpline> = members
            .iter()
            .map(|&i| RenderPlan::new(model.ctx, &kept[i], QUANT_ADJUST, w, h).tiled())
            .collect();
        let member_refs: Vec<&TiledSpline> = member_plans.iter().collect();
        let mut restore = Trial::new(current, &member_refs);
        for plan in &member_plans {
            restore.draw(plan, 1.0);
        }
        restore.commit(current);
        invalidate(&mut cache, &restore);
        let colored = members.iter().any(|&i| has_chroma(&kept[i]));
        let mut subset = Trial::new(current, &member_refs);
        for plan in &member_plans {
            subset.draw(plan, -1.0);
        }
        let Some(d_subset) = subset.delta_with(
            model,
            current,
            quant_field,
            BlockCosts::Shared(&cache),
            forbidden,
            |_| {},
        ) else {
            subset.commit(current);
            invalidate(&mut cache, &subset);
            continue;
        };
        let j_subset = d_subset + lambda * members.iter().map(|&i| kept_price[i]).sum::<f32>();
        // Plan, draw and score each alternative in one job. Workers share
        // the cost of a residual block only if a trial actually touches it.
        let evaluations = model
            .ctx
            .thread_pool
            .steal_map(scratch, group.alts.len(), |a, _| {
                let alt = &group.alts[a];
                if colored && !has_chroma(alt) {
                    return None;
                }
                let plan = RenderPlan::new(model.ctx, alt, QUANT_ADJUST, w, h).tiled();
                plan.bounds()?;
                let mut trial = Trial::drawn(current, &plan);
                let d = trial.delta_with(
                    model,
                    current,
                    quant_field,
                    BlockCosts::Shared(&cache),
                    forbidden,
                    |_| {},
                )?;
                Some((d + lambda * margin * prices.spline_bits(alt), trial))
            });
        let mut best: Option<(f32, usize, Trial)> = None;
        for (a, evaluation) in evaluations.into_iter().enumerate() {
            if let Some((j, trial)) = evaluation
                && best.as_ref().is_none_or(|(bj, _, _)| j < *bj)
            {
                best = Some((j, a, trial));
            }
        }
        if let Some((j, a, trial)) = best.filter(|&(j, _, _)| j < j_subset && j < 0.0) {
            trial.commit(current);
            invalidate(&mut cache, &trial);
            *gain_bits += (j_subset - j) / lambda;
            let alt = group.alts[a].clone();
            kept_price.push(margin * prices.spline_bits(&alt));
            curves.push(KeptCurve::new(&alt));
            kept.push(alt);
        } else if j_subset >= 0.0 {
            *gain_bits += j_subset / lambda;
        } else {
            subset.commit(current);
            invalidate(&mut cache, &subset);
            continue;
        }
        for &i in members.iter().rev() {
            kept.remove(i);
            kept_price.remove(i);
            curves.remove(i);
        }
    }
}

/// The dot renderer visits a dense rectangle of tiles in raster order.
fn dot_blocks((x0, y0, x1, y1): PixelBox, stride: usize) -> impl Iterator<Item = usize> {
    (y0 / 8..y1 / 8 + 1).flat_map(move |by| by * stride + x0 / 8..by * stride + x1 / 8 + 1)
}

// Only the radius varies across concentric trials. Rebuild the rectangle
// from the template instead of keeping four coordinates per alternative.
struct DotAlternative {
    template: usize,
    delta: Option<f32>,
}

struct PreparedDot {
    index: usize,
    bounds: PixelBox,
    alts: Vec<DotAlternative>,
    terms: Box<[f32]>,
    first: Option<usize>,
    winner: Option<(f32, usize)>,
}

fn dot_bounds(center: Point<i32>, radius: i32, w: usize, h: usize) -> PixelBox {
    (
        (center.x - radius).max(0) as usize,
        (center.y - radius).max(0) as usize,
        ((center.x + radius) as usize).min(w - 1),
        ((center.y + radius) as usize).min(h - 1),
    )
}

impl PreparedDot {
    fn new(
        index: usize,
        candidate: &dots::DotCandidate,
        dot_templates: &dots::DotTemplates,
        w: usize,
        h: usize,
    ) -> Self {
        debug_assert!(!candidate.alts.is_empty());
        let mut radius = 0;
        let alts = candidate
            .alts
            .iter()
            .map(|&key| {
                let template = dot_templates.index(key);
                radius = radius.max(dot_templates.items[template].radius);
                DotAlternative {
                    template,
                    delta: None,
                }
            })
            .collect();
        Self {
            index,
            bounds: dot_bounds(candidate.center, radius, w, h),
            alts,
            terms: Box::default(),
            first: None,
            winner: None,
        }
    }
}

/// All alternatives of a fitted dot are concentric. Schedule by the union of
/// their block rectangles, including faint pixels and rejected alternatives.
/// Every pair that could read or write the same block keeps its greedy order.
fn schedule_dots(
    prepared: Vec<PreparedDot>,
    blocks_w: usize,
    next_free: &mut [usize],
) -> Vec<Vec<PreparedDot>> {
    let mut levels = Vec::<Vec<PreparedDot>>::new();
    for dot in prepared {
        let level = dot_blocks(dot.bounds, blocks_w)
            .map(|cell| next_free[cell])
            .max()
            .unwrap();
        for cell in dot_blocks(dot.bounds, blocks_w) {
            next_free[cell] = level + 1;
        }
        if level == levels.len() {
            levels.push(Vec::new());
        }
        levels[level].push(dot);
    }
    // Dots in a level are disjoint. Visit nearby ones together so the
    // residual and block cache stay local on large star fields.
    for level in &mut levels {
        level.shared_sort_unstable_by_key(|dot| (dot.bounds.1 / 64, dot.bounds.0));
    }
    levels
}

/// Select dots against the line residual, then charge the surviving set
/// its actual dictionary and atlas bits before committing to the image.
pub(super) fn select_dots(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    distance: f32,
    xyb: &mut Image3F,
    quant_field: &[f32],
    candidates: &[dots::DotCandidate],
    forbidden: Option<&[bool]>,
) -> Option<dots::DotEncoding> {
    let lambda = crate::ac_strategy::RD_LAMBDA;
    let model = BlockModel::new(ctx, distance);
    let (w, h) = (xyb.xsize(), xyb.ysize());
    let blocks_w = w.div_ceil(8);
    let cells = blocks_w * h.div_ceil(8);
    let pool = &ctx.thread_pool;
    let mut n_dots = [0usize; 2];
    for candidate in candidates {
        n_dots[usize::from(candidate.alts[0].0 < 0)] += 1;
    }
    // Price each polarity's positions independently. Extra dark proposals
    // must not make existing bright dots look cheaper in the first pass.
    let dot_start = n_dots.map(|n| {
        // Dense fields can amortize placements across many dots. Use the
        // density estimate alone during search. Pruning still charges the
        // encoded dictionary and atlas before committing the residual.
        let position = dirty_log2f((w * h) as f32 / n.max(1) as f32).clamp(4.0, 16.0);
        if dots::dense(n, w, h) {
            position
        } else {
            position + SPARSE_DOT_OVERHEAD
        }
    });
    let key_chunk = if pool.num_threads() > 1 { 1024 } else { 4096 };
    let keys: Vec<_> = pool
        .steal_map(scratch, candidates.len().div_ceil(key_chunk), |chunk, _| {
            let start = chunk * key_chunk;
            dots::template_keys(&candidates[start..(start + key_chunk).min(candidates.len())])
        })
        .into_iter()
        .flatten()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let dot_templates =
        dots::DotTemplates::new(ctx.thread_pool.steal_map(scratch, keys.len(), |i, _| {
            dots::DotTemplate::new(ctx.spline_kernels, keys[i])
        }));
    // All placements of a template share its price within each pass.
    let first_dot_price = dot_start.map(|bits| bits + DOT_FIRST_PASS_TEMPLATE_BITS);

    let templates = &dot_templates.items;
    let bounds_of = |index: usize, alt: &DotAlternative| {
        dot_bounds(
            candidates[index].center,
            templates[alt.template].radius,
            w,
            h,
        )
    };
    let prepared = pool.steal_map(scratch, candidates.len(), |i, _| {
        PreparedDot::new(i, &candidates[i], &dot_templates, w, h)
    });
    let mut next_free = vec![0usize; cells];
    let mut levels = schedule_dots(prepared, blocks_w, &mut next_free);
    // Every possible trial block is needed on its first visit. Price it
    // once in raster order, then reuse it on rewind and at final validation.
    let mut original_costs = vec![None; cells];
    let mut bands: Vec<_> = original_costs.chunks_mut(64).collect();
    pool.steal_for_each_mut(scratch, &mut bands, |band, costs, _| {
        for (offset, cost) in costs.iter_mut().enumerate() {
            let cell = band * 64 + offset;
            if next_free[cell] != 0 {
                *cost = Some(model.block_cost(
                    xyb,
                    cell % blocks_w,
                    cell / blocks_w,
                    quant_field[cell],
                ));
            }
        }
    });

    // Dirty tracks draws in the current pass. Changed below tracks a
    // different choice between passes, which invalidates saved deltas.
    let mut dirty = vec![false; cells];
    // A sparse frame often has candidates but no winners. Borrow the source
    // through the first successful batch, including all rejected trials.
    let mut current = std::borrow::Cow::Borrowed(&*xyb);
    let mut counts = vec![0usize; keys.len()];
    let mut total = [0usize; 2];
    let mut changed = vec![false; cells];
    let mut dot_prices: Vec<_> = keys
        .iter()
        .map(|key| first_dot_price[usize::from(key.0 < 0)])
        .collect();
    let mut draws = Vec::new();
    for pass in 0..2 {
        if pass == 1 {
            // With no first-pass placements, neither prices nor pixels
            // change. Replaying the same scores cannot admit a dot.
            if total == [0, 0] {
                return None;
            }
            if let std::borrow::Cow::Owned(owned) = &mut current {
                let mut bands = owned.row_bands_mut(h.div_ceil(64));
                let stride = bands[0][0].len();
                pool.steal_for_each_mut(scratch, &mut bands, |band, planes, _| {
                    for (c, plane) in planes.iter_mut().enumerate() {
                        plane.copy_from_slice(&xyb.plane_data(c)[band * stride..][..plane.len()]);
                    }
                });
                dirty.fill(false);
            }
            for (i, &key) in keys.iter().enumerate() {
                let dark = usize::from(key.0 < 0);
                let n = counts[i].max(1) as f32;
                let template = dirty_log2f(total[dark].max(1) as f32 / n) + DOT_TEMPLATE_BITS / n;
                dot_prices[i] = dot_start[dark] + template;
            }
        }
        for (level, batch) in levels.iter_mut().enumerate() {
            // The first level has no predecessors, so its complete scores
            // can always be reused and it needs no per-tile storage.
            let needs_update =
                |b| pass == 0 || (level != 0 && dot_blocks(b, blocks_w).any(|cell| changed[cell]));
            // Levels shrink as overlapping placements are resolved. Leave
            // enough small jobs for workers to share the last heavy trials.
            let chunk_size = if pool.num_threads() == 1 {
                8
            } else {
                (batch.len() / (8 * pool.num_threads())).clamp(1, 4)
            };
            let mut chunks: Vec<_> = batch.chunks_mut(chunk_size).collect();
            pool.steal_for_each_mut(scratch, &mut chunks, |_, chunk, _| {
                let mut costs = DotCosts::default();
                let mut window = DotWindow::default();
                for dot in chunk.iter_mut() {
                    // Cached deltas can be repriced without walking the
                    // template rectangles or indexing per-block terms.
                    if !needs_update(dot.bounds) {
                        let mut best = None;
                        for (i, a) in dot.alts.iter().enumerate() {
                            if let Some(delta) = a.delta {
                                let score = delta + lambda * dot_prices[a.template];
                                if best.is_none_or(|(previous, _)| score < previous) {
                                    best = Some((score, i));
                                }
                            }
                        }
                        dot.winner = best.filter(|&(score, _)| score < 0.0);
                        continue;
                    }
                    costs.clear();
                    window.fill(&current, dot.bounds, |bx, by| {
                        let cell = by * blocks_w + bx;
                        if dirty[cell] {
                            model.block_cost(&current, bx, by, quant_field[cell])
                        } else {
                            original_costs[cell].unwrap()
                        }
                    });
                    let candidate = &candidates[dot.index];
                    let floor = dot_start[usize::from(candidate.alts[0].0 < 0)];
                    let mut best: Option<(f32, usize)> = None;
                    if pass == 0 && level != 0 && dot_tile_count(dot.bounds) > 1 {
                        let len = dot
                            .alts
                            .iter()
                            .map(|a| dot_tile_count(bounds_of(dot.index, a)))
                            .sum();
                        dot.terms = vec![f32::NAN; len].into_boxed_slice();
                    }
                    let mut offset = 0;
                    let mut last_bounds = None;
                    let mut saving = None;
                    for (i, a) in dot.alts.iter_mut().enumerate() {
                        let bounds = bounds_of(dot.index, a);
                        let start = offset;
                        offset += dot_tile_count(bounds);
                        let bits = dot_prices[a.template];
                        // A forbidden alternative stays excluded on repricing.
                        // Keep the first score if no earlier changed choice can
                        // affect its pixels. Later alternatives lose exact ties.
                        if pass == 1 && a.delta.is_none() {
                            continue;
                        }
                        // Adjacent colors often span the same rectangle.
                        // Check it once, including the bound for both gates.
                        if last_bounds != Some(bounds) {
                            last_bounds = Some(bounds);
                            saving =
                                needs_update(bounds).then(|| dot_saving_bound(bounds, &window));
                        }
                        if let Some(saving) = saving {
                            if pass == 1
                                && let Some((score, _)) = best
                                && score < 0.0
                                && -saving + lambda * bits >= score
                            {
                                continue;
                            }
                            let price = if pass == 0 { floor } else { bits.max(floor) };
                            a.delta = if saving < lambda * price {
                                // A rejected trial can still need a full rescore
                                // later if an earlier choice changes the pixels.
                                Some(-saving)
                            } else {
                                let terms = if dot.terms.is_empty() {
                                    DotTerms::None
                                } else if pass == 0 {
                                    DotTerms::Save(&mut dot.terms[start..offset])
                                } else {
                                    DotTerms::Reuse(&dot.terms[start..offset], &changed)
                                };
                                score_dot(
                                    &model,
                                    &current,
                                    quant_field,
                                    &window,
                                    forbidden,
                                    &templates[a.template],
                                    bounds,
                                    candidate.center,
                                    &mut costs,
                                    terms,
                                )
                            };
                        }
                        let Some(delta) = a.delta else {
                            continue;
                        };
                        let score = delta + lambda * bits;
                        if best.is_none_or(|(previous, _)| score < previous) {
                            best = Some((score, i));
                        }
                    }
                    dot.winner = best.filter(|&(score, _)| score < 0.0);
                }
            });
            draws.clear();
            for dot in batch {
                let choice = dot.winner.map(|(_, i)| i);
                if pass == 0 {
                    dot.first = choice;
                    if let Some(i) = choice {
                        let template = dot.alts[i].template;
                        counts[template] += 1;
                        total[usize::from(keys[template].0 < 0)] += 1;
                    }
                } else if dot.first != choice {
                    for i in dot.first.into_iter().chain(choice) {
                        for cell in dot_blocks(bounds_of(dot.index, &dot.alts[i]), blocks_w) {
                            changed[cell] = true;
                        }
                    }
                }
                if let Some(i) = choice {
                    let a = &dot.alts[i];
                    let bounds = bounds_of(dot.index, a);
                    // No later trial can read a last visitor's pixels.
                    // Its placement still participates in the price update.
                    if pass == 0
                        && dot_blocks(bounds, blocks_w).all(|cell| next_free[cell] == level + 1)
                    {
                        continue;
                    }
                    draws.push(DotDraw {
                        center: candidates[dot.index].center,
                        template: &templates[a.template],
                    });
                    for cell in dot_blocks(bounds, blocks_w) {
                        dirty[cell] = true;
                    }
                }
            }
            if !draws.is_empty() {
                draw_dots(ctx, scratch, current.to_mut(), &draws);
            }
        }
    }
    drop(next_free);
    // Restore candidate order before summing any floating-point gains,
    // trying replacement templates, or writing the accepted splines.
    let mut selected = vec![None; candidates.len()];
    for dot in levels.into_iter().flatten() {
        if let Some((score, i)) = dot.winner {
            selected[dot.index] = Some((i, -score / lambda + dot_prices[dot.alts[i].template]));
        }
    }
    drop(dirty);
    let mut kept = Vec::new();
    let mut kept_raw = Vec::new();
    let mut kept_candidates = Vec::new();
    for (index, choice) in selected.into_iter().enumerate() {
        if let Some((i, raw)) = choice {
            kept.push(dots::Dot {
                center: candidates[index].center,
                key: candidates[index].alts[i],
            });
            kept_raw.push(raw);
            kept_candidates.push(index);
        }
    }
    if kept.is_empty() {
        return None;
    }
    let (gain_bits, dot_encoding) = prune_dot_templates(
        &model,
        scratch,
        xyb,
        current.to_mut(),
        quant_field,
        kept,
        &mut kept_raw,
        candidates,
        &kept_candidates,
        forbidden,
        &dot_templates,
        &original_costs,
    );
    let encoding = dot_encoding?;
    if gain_bits < MIN_TOTAL_GAIN_BITS {
        return None;
    }
    *xyb = current.into_owned();
    Some(encoding)
}

/// Only candidates sharing a tile can affect one another. Include every
/// alternative, including faint tails, so each tile sees exactly the greedy
/// input order. A level can be split to bound the live trial pixels.
fn schedule_splines(prepared: &[Vec<TiledSpline>], cells: usize) -> Vec<Vec<usize>> {
    schedule_tiles(prepared.len(), cells, |i| {
        prepared[i]
            .iter()
            .flat_map(|p| p.tiles.iter().map(|tile| tile.cell))
    })
}

/// Preserve input order on every shared cell. The iterator must enumerate
/// the full support of every alternative a job might draw.
fn schedule_tiles<I: Iterator<Item = usize>>(
    len: usize,
    cells: usize,
    tiles: impl Fn(usize) -> I,
) -> Vec<Vec<usize>> {
    let mut next_free = vec![0; cells];
    let mut levels = Vec::<Vec<(usize, usize)>>::new();
    for i in 0..len {
        let level = tiles(i).map(|cell| next_free[cell]).max().unwrap_or(0);
        if level == levels.len() {
            levels.push(Vec::new());
        }
        let mut size = 0;
        for cell in tiles(i) {
            next_free[cell] = level + 1;
            size += 1;
        }
        levels[level].push((i, size));
    }
    let mut batches = Vec::new();
    for level in levels {
        let mut batch = Vec::new();
        let mut size = 0;
        for (i, tiles) in level {
            if !batch.is_empty() && size + tiles > MAX_BATCH_TILES {
                batches.push(std::mem::take(&mut batch));
                size = 0;
            }
            batch.push(i);
            size += tiles;
        }
        batches.push(batch);
    }
    batches
}

/// Alternative colors on the same curve and width can share spatial weights.
fn color_groups<'a>(
    candidate: &'a Candidate,
    plans: &'a [TiledSpline],
) -> impl Iterator<Item = &'a [TiledSpline]> {
    candidate
        .alts
        .chunk_by(|a, b| a.points == b.points && a.dct[3] == b.dct[3])
        .scan(plans, |rest, alts| {
            let (group, tail) = rest.split_at(alts.len());
            *rest = tail;
            Some(group)
        })
}

/// Subtracts the accepted splines from `xyb` and returns them.
pub(super) fn rd_select(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    distance: f32,
    xyb: &mut Image3F,
    quant_field: &[f32],
    candidates: &[Candidate],
    groups: &[LineGroup],
    forbidden: Option<&[bool]>,
) -> Option<SplineSet> {
    let lambda = crate::ac_strategy::RD_LAMBDA;
    let margin = margin(distance);
    let model = BlockModel::new(ctx, distance);
    let (w, h) = (xyb.xsize(), xyb.ysize());
    let blocks_w = w.div_ceil(8);
    let line_price = |prices: &CostModel, candidate: &Candidate, alt: &QuantizedSpline| {
        margin * candidate.bits_factor * prices.spline_bits(alt)
    };
    let prepared = ctx
        .thread_pool
        .steal_map(scratch, candidates.len(), |i, _| {
            let alts = &candidates[i].alts;
            let mut plans = Vec::with_capacity(alts.len());
            for group in alts.chunk_by(|a, b| a.points == b.points) {
                if group.len() == 1 || dots::is_dot(&group[0]) {
                    plans.extend(
                        group
                            .iter()
                            .map(|alt| RenderPlan::new(ctx, alt, QUANT_ADJUST, w, h).tiled()),
                    );
                } else {
                    let curve = sample_curve(&group[0].points);
                    plans.extend(group.iter().map(|alt| {
                        RenderPlan::from_curve(ctx, alt, QUANT_ADJUST, w, h, &curve).tiled()
                    }));
                }
            }
            plans
        });
    struct Evaluation {
        score: SplineScore,
        trial: Trial,
    }
    let evaluate = |plan: &TiledSpline,
                    current: &Image3F,
                    cache: &[OnceLock<(f32, f32)>],
                    weights: Option<&RenderWeights>| {
        plan.bounds()?;
        let mut trial = Trial::drawn_with(current, plan, weights);
        let mut terms = Vec::with_capacity(plan.tiles.len());
        let delta = trial.delta_with(
            &model,
            current,
            quant_field,
            BlockCosts::Shared(cache),
            forbidden,
            |term| terms.push(term),
        )?;
        Some(Evaluation {
            score: SplineScore { delta, terms },
            trial,
        })
    };

    let mut prices = CostModel::prior(1.0);
    let mut current = xyb.clone();
    // Lazy costs avoid a separate pool dispatch and DCTs for untouched
    // tiles. The cache is invalidated only between disjoint batches.
    let mut block_cache = vec![OnceLock::new(); blocks_w * h.div_ceil(8)];
    let mut deltas: Vec<Vec<Option<SplineScore>>> =
        (0..candidates.len()).map(|_| Vec::new()).collect();
    let mut first_choices = vec![None; candidates.len()];
    let mut changed = vec![false; block_cache.len()];
    // A single worker needs only one candidate's trial buffers at a time.
    let batches = if ctx.thread_pool.num_threads() == 1 {
        (0..prepared.len()).map(|i| vec![i]).collect()
    } else {
        schedule_splines(&prepared, block_cache.len())
    };
    let mut weights = RenderWeights::default();
    for batch in &batches {
        let mut evaluations = if ctx.thread_pool.num_threads() == 1 {
            // In serial order, evaluate adjacent colors while their common
            // weights are hot. Keep distinct sample windows and RD terms.
            let i = batch[0];
            let mut results = Vec::with_capacity(prepared[i].len());
            for group in color_groups(&candidates[i], &prepared[i]) {
                let shared = (group.len() > 1 && weights.prepare(group)).then_some(&weights);
                results.extend(
                    group
                        .iter()
                        .map(|plan| evaluate(plan, &current, &block_cache, shared)),
                );
            }
            results
        } else {
            let pool = &ctx.thread_pool;
            let groups: Vec<_> = batch
                .iter()
                .flat_map(|&i| color_groups(&candidates[i], &prepared[i]))
                .collect();
            if groups.len() >= pool.num_threads() * 2 {
                // Schedule large groups first, but write into disjoint slices
                // in the original candidate and alternative order.
                let count = groups.iter().map(|g| g.len()).sum();
                let mut results = Vec::with_capacity(count);
                results.resize_with(count, || None);
                let mut rest = &mut results[..];
                let mut jobs = Vec::with_capacity(groups.len());
                for group in groups {
                    let tiles = group.iter().map(|p| p.tiles.len()).sum::<usize>();
                    let (out, tail) = rest.split_at_mut(group.len());
                    jobs.push((tiles, group, out));
                    rest = tail;
                }
                jobs.sort_unstable_by_key(|job| std::cmp::Reverse(job.0));
                pool.steal_for_each_mut(scratch, &mut jobs, |_, (_, group, out), _| {
                    let mut weights = RenderWeights::default();
                    let shared = (group.len() > 1 && weights.prepare(group)).then_some(&weights);
                    for (slot, plan) in out.iter_mut().zip(group.iter()) {
                        *slot = evaluate(plan, &current, &block_cache, shared);
                    }
                });
                results
            } else {
                // Small batches need the parallelism of individual alternatives.
                let jobs: Vec<_> = groups.into_iter().flatten().collect();
                pool.steal_map(scratch, jobs.len(), |job, _| {
                    evaluate(jobs[job], &current, &block_cache, None)
                })
            }
        }
        .into_iter();
        for &i in batch {
            let candidate = &candidates[i];
            let mut best = None;
            deltas[i].reserve(candidate.alts.len());
            for (index, alt) in candidate.alts.iter().enumerate() {
                let Some(Evaluation { score, trial }) = evaluations.next().unwrap() else {
                    deltas[i].push(None);
                    continue;
                };
                let j = score.delta + lambda * line_price(&prices, candidate, alt);
                if best.as_ref().is_none_or(|(bj, _, _)| j < *bj) {
                    best = Some((j, index, trial));
                }
                deltas[i].push(Some(score));
            }
            if let Some((_, index, trial)) = best.filter(|&(j, _, _)| j < 0.0) {
                first_choices[i] = Some(index);
                trial.commit(&mut current);
                for block in &trial.blocks {
                    block_cache[block.cell] = OnceLock::new();
                    changed[block.cell] = true;
                }
            }
        }
    }
    drop(weights);
    for c in 0..3 {
        for y in 0..h {
            current
                .plane_row_mut(c, y)
                .copy_from_slice(xyb.plane_row(c, y));
        }
    }
    // Cached costs for blocks untouched in the first pass still describe
    // the original pixels. Discard only costs that may reflect its commits.
    for (cost, modified) in block_cache.iter_mut().zip(&mut changed) {
        if *modified {
            *cost = OnceLock::new();
            *modified = false;
        }
    }
    prices = CostModel::prior(0.1);
    let first_pass = candidates
        .iter()
        .zip(&first_choices)
        .filter_map(|(candidate, &choice)| choice.map(|index| &candidate.alts[index]));
    for sp in first_pass {
        for (c, v) in spline_tokens(sp) {
            prices.add(c, v, 1.0);
        }
    }
    let mut winners = vec![None; candidates.len()];
    for batch in batches {
        // A different winner can affect later trials only in tiles of the
        // old or new plan. Even a sub-threshold pixel change must count.
        let mut jobs = Vec::new();
        for &i in &batch {
            for (index, plan) in prepared[i].iter().enumerate() {
                if deltas[i][index].is_some() && plan.tiles.iter().any(|tile| changed[tile.cell]) {
                    jobs.push((i, index));
                }
            }
        }
        if !jobs.is_empty() {
            let rescored = ctx.thread_pool.steal_map(scratch, jobs.len(), |job, _| {
                let (i, index) = jobs[job];
                deltas[i][index].as_ref().unwrap().rescore(
                    &prepared[i][index],
                    &model,
                    &current,
                    quant_field,
                    &block_cache,
                    forbidden,
                    &changed,
                )
            });
            for ((i, index), delta) in jobs.into_iter().zip(rescored) {
                let score = &mut deltas[i][index];
                if let Some(delta) = delta {
                    score.as_mut().unwrap().delta = delta;
                } else {
                    *score = None;
                }
            }
        }
        let batch_is_parallel = batch.len() > 1;
        let mut accepted_plans = Vec::new();
        for i in batch {
            let candidate = &candidates[i];
            let plans = &prepared[i];
            let first = first_choices[i];
            let mut best = None;
            for (index, (alt, score)) in candidate.alts.iter().zip(&deltas[i]).enumerate() {
                let Some(score) = score else { continue };
                let j = score.delta + lambda * line_price(&prices, candidate, alt);
                if best.is_none_or(|(bj, _)| j < bj) {
                    best = Some((j, index));
                }
            }
            let accepted = best.filter(|&(j, _)| j < 0.0);
            let choice = accepted.map(|(_, index)| index);
            if first != choice {
                for index in first.into_iter().chain(choice) {
                    for tile in &plans[index].tiles {
                        changed[tile.cell] = true;
                    }
                }
            }
            if let Some((j, index)) = accepted {
                let plan = &plans[index];
                if batch_is_parallel {
                    accepted_plans.push(plan);
                } else {
                    Trial::drawn(&current, plan).commit(&mut current);
                }
                for tile in &plan.tiles {
                    block_cache[tile.cell] = OnceLock::new();
                }
                winners[i] = Some((j, index));
            }
        }
        // Every winner in a batch writes disjoint cells. Draw them against
        // the same image, then commit in candidate order.
        if !accepted_plans.is_empty() {
            let ready = ctx
                .thread_pool
                .steal_map(scratch, accepted_plans.len(), |i, _| {
                    Trial::drawn(&current, accepted_plans[i])
                });
            for trial in ready {
                trial.commit(&mut current);
            }
        }
    }
    // Prices above and gain here must be accumulated in candidate order,
    // independent of which disjoint jobs ran first.
    let mut kept = Vec::new();
    let mut kept_candidates = Vec::new();
    let mut gain_bits = 0.0;
    for (i, winner) in winners.iter().enumerate() {
        if let Some((j, index)) = *winner {
            gain_bits -= j / lambda;
            kept_candidates.push(i);
            kept.push(candidates[i].alts[index].clone());
        }
    }
    drop(prepared);
    drop(deltas);
    drop(block_cache);
    drop(changed);
    drop(first_choices);
    if !groups.is_empty() && !kept.is_empty() {
        let mut kept_price: Vec<f32> = kept
            .iter()
            .zip(&kept_candidates)
            .map(|(sp, &i)| line_price(&prices, &candidates[i], sp))
            .collect();
        decide_groups(
            &model,
            scratch,
            &mut current,
            quant_field,
            groups,
            &mut kept,
            &mut kept_price,
            &prices,
            margin,
            forbidden,
            &mut gain_bits,
        );
    }
    if kept.is_empty() || gain_bits < MIN_TOTAL_GAIN_BITS {
        return None;
    }
    prune_selected(
        &model,
        scratch,
        &mut current,
        quant_field,
        &mut kept,
        &prices,
        forbidden,
    );
    refine_selected_widths(
        &model,
        scratch,
        &mut current,
        quant_field,
        &mut kept,
        &prices,
        forbidden,
    );
    *xyb = current;
    Some(SplineSet {
        adjust: QUANT_ADJUST,
        splines: kept,
        dot_encoding: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Speed, xyb::XybMatrix};

    #[test]
    fn dot_schedule_preserves_the_order_seen_by_every_block() {
        let ctx = EncodingContext::default();
        let (w, h) = (139usize, 91usize);
        let stride = w.div_ceil(8);
        let templates = dots::DotTemplates::new(
            [3, 9].map(|n| dots::DotTemplate::new(ctx.spline_kernels, (n, 12, 0, 0))),
        );
        let mut prepared = Vec::new();
        let mut expected = vec![Vec::new(); stride * h.div_ceil(8)];
        // Include clipped rectangles, duplicate centers, and chains of
        // dependencies created only by the wider alternative.
        for i in 0..200 {
            let p = match i % 17 {
                0 => Point::new(0, 0),
                1 => Point::new(138, 90),
                _ => Point::new((i * 37 % w) as i32, (i * 13 % h) as i32),
            };
            let candidate = dots::DotCandidate {
                center: p,
                alts: vec![(9, 12, 0, 0), (3, 12, 0, 0)],
            };
            let dot = PreparedDot::new(i, &candidate, &templates, w, h);
            for a in &dot.alts {
                let plan =
                    RenderPlan::dot(&ctx, p, templates.items[a.template].clone(), w, h).tiled();
                let bounds = dot_bounds(p, templates.items[a.template].radius, w, h);
                assert_eq!(plan.bounds(), Some(bounds));
                assert!(dot_blocks(bounds, stride).eq(plan.tiles.iter().map(|t| t.cell)));
                for tile in &plan.tiles {
                    let visits = &mut expected[tile.cell];
                    if visits.last() != Some(&i) {
                        visits.push(i);
                    }
                }
            }
            prepared.push(dot);
        }
        let mut next_free = vec![0; expected.len()];
        let levels = schedule_dots(prepared, stride, &mut next_free);
        assert!(levels.len() > 1 && levels.len() < 200);
        let mut actual = vec![Vec::new(); expected.len()];
        for level in levels {
            let mut used = vec![false; expected.len()];
            for dot in level {
                for cell in dot_blocks(dot.bounds, stride) {
                    assert!(!used[cell]);
                    used[cell] = true;
                    actual[cell].push(dot.index);
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn dot_bands_match_serial_lattice_draws() {
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            4.0,
            4,
        );
        let (w, h) = (131, 197);
        let template = Arc::new(dots::DotTemplate::new(ctx.spline_kernels, (7, 12, -2, 1)));
        let mut expected = Image3F::new(w, h);
        let mut actual = Image3F::new(w, h);
        let mut draws = Vec::new();
        for i in 0..1200 {
            let center = Point::new((i * 41 % w) as i32, (i * 17 % h) as i32);
            draws.push(DotDraw {
                center,
                template: &template,
            });
        }
        let mut scratch = CoderScratch::default();
        for dot in &draws {
            RenderPlan::dot(&ctx, dot.center, template.clone(), w, h).draw(&mut expected, -1.0);
        }
        draw_dots(&ctx, &mut scratch, &mut actual, &draws);
        for c in 0..3 {
            assert!(
                actual
                    .plane_data(c)
                    .iter()
                    .zip(expected.plane_data(c))
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn dot_pruning_uses_exact_dictionary_at_the_break_even_point() {
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            2.0,
            4,
        );
        let model = BlockModel::new(&ctx, 2.0);
        let mut scratch = CoderScratch::default();
        let key = (4, 16, 0, 0);
        let templates = dots::DotTemplates::new([dots::DotTemplate::new(ctx.spline_kernels, key)]);
        let selected: Vec<_> = (0..128)
            .map(|i| dots::Dot {
                center: Point::new(8 + ((i * 167) % 239), 8 + ((i * 47) % 113)),
                key,
            })
            .collect();
        let candidates: Vec<_> = selected
            .iter()
            .map(|d| dots::DotCandidate {
                center: d.center,
                alts: vec![key],
            })
            .collect();
        let groups = dots::group_positions(&templates, selected.iter().map(|d| (0, d.center)));
        let plan = dots::pack_dot_patches(&templates, &groups, false);
        let exact = encode_dot_dictionary(&ctx, &mut scratch, &plan.references).bits_written();
        let upper = crate::lossless::patch_dictionary_bound(&plan.references, &mut scratch);
        assert!(exact < upper);
        // A power-of-two count makes the per-dot split and sum exact.
        let threshold = DOT_TEMPLATE_BITS + exact as f32;
        let original = Image3F::new(256, 128);
        let quant = vec![8.0; 32 * 16];
        let indices: Vec<_> = (0..selected.len()).collect();
        for (gain, expected) in [
            (threshold - 1.0, false),
            (threshold, true),
            (DOT_TEMPLATE_BITS + upper as f32, true),
        ] {
            let mut raw = vec![gain / selected.len() as f32; selected.len()];
            let (_, encoding) = prune_dot_templates(
                &model,
                &mut scratch,
                &original,
                &mut original.clone(),
                &quant,
                selected.clone(),
                &mut raw,
                &candidates,
                &indices,
                None,
                &templates,
                &[],
            );
            assert_eq!(encoding.is_some(), expected, "gain {gain}");
        }
    }

    #[test]
    fn dot_template_reuse_preserves_shape_protected_blocks_and_reconstruction() {
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            2.0,
            1,
        );
        let model = BlockModel::new(&ctx, 2.0);
        let (w, h) = (192usize, 128usize);
        let shared = (4, 16, 0, 0);
        let selected: Vec<_> = (0..20)
            .map(|i| dots::Dot {
                center: Point::new(16 + 32 * (i % 5), 16 + 24 * (i / 5)),
                key: shared,
            })
            .collect();
        for (sigma, level) in [(4, 16), (5, 16), (4, 17)] {
            let mut selected = selected.clone();
            let rare = (sigma, level, 1, 0);
            let unused = (sigma, level, 2, 0);
            selected.push(dots::Dot {
                center: Point::new(176, 112),
                key: rare,
            });
            let candidates: Vec<_> = selected
                .iter()
                .enumerate()
                .map(|(i, dot)| dots::DotCandidate {
                    center: dot.center,
                    alts: if i == 20 {
                        vec![unused, shared, rare]
                    } else {
                        vec![dot.key]
                    },
                })
                .collect();
            let keys: BTreeSet<_> = candidates
                .iter()
                .flat_map(|c| c.alts.iter().copied())
                .collect();
            let templates = dots::DotTemplates::new(
                keys.into_iter()
                    .map(|key| dots::DotTemplate::new(ctx.spline_kernels, key)),
            );
            let mut original = Image3F::new(w, h);
            for sp in &selected {
                RenderPlan::dot(
                    &ctx,
                    sp.center,
                    templates.items[templates.index(sp.key)].clone(),
                    w,
                    h,
                )
                .draw(&mut original, 1.0);
            }
            let quant = vec![8.0; w.div_ceil(8) * h.div_ceil(8)];
            let mask = vec![true; quant.len()];
            for forbidden in [None, Some(mask.as_slice())] {
                let mut residual = original.clone();
                for sp in &selected {
                    RenderPlan::dot(
                        &ctx,
                        sp.center,
                        templates.items[templates.index(sp.key)].clone(),
                        w,
                        h,
                    )
                    .draw(&mut residual, -1.0);
                }
                let mut raw = vec![500.0; selected.len()];
                raw[20] = 150.0;
                let (_, encoding) = prune_dot_templates(
                    &model,
                    &mut CoderScratch::default(),
                    &original,
                    &mut residual,
                    &quant,
                    selected.clone(),
                    &mut raw,
                    &candidates,
                    &(0..selected.len()).collect::<Vec<_>>(),
                    forbidden,
                    &templates,
                    &[],
                );
                let encoding = encoding.unwrap();
                let kept = encoding.dots;
                assert_eq!(encoding.references.len(), 1);
                let mut cached = BitWriter::new();
                cached.write(3, 0b101);
                let mut fresh = cached.clone();
                cached.append_bits(&encoding.dictionary);
                crate::lossless::write_patch_dictionary(
                    &encoding.references,
                    false,
                    &mut CoderScratch::default(),
                    &mut fresh,
                );
                assert_eq!(cached.bits_written(), fresh.bits_written());
                for writer in [&mut cached, &mut fresh] {
                    writer.write(7, 0b1011011);
                    writer.zero_pad_to_byte();
                }
                assert_eq!(cached.into_bytes(), fresh.into_bytes());
                if forbidden.is_none() && sigma == 4 && level == 16 {
                    assert_eq!(kept.len(), selected.len());
                    assert_eq!(kept.last().unwrap().key, shared);
                } else {
                    assert_eq!(kept.len(), selected.len() - 1);
                    for c in 0..3 {
                        assert_eq!(
                            residual.plane_row(c, 112)[176],
                            original.plane_row(c, 112)[176]
                        );
                    }
                }
                // The committed residual must match the chosen decoder templates.
                for sp in &kept {
                    RenderPlan::dot(
                        &ctx,
                        sp.center,
                        templates.items[templates.index(sp.key)].clone(),
                        w,
                        h,
                    )
                    .draw(&mut residual, 1.0);
                }
                for c in 0..3 {
                    assert!(
                        original
                            .plane_data(c)
                            .iter()
                            .zip(residual.plane_data(c))
                            .all(|(a, b)| (a - b).abs() < 1e-6)
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_trials_match_full_render_and_rd_at_image_edges() {
        let kernels = EncodingContext::default();
        let (w, h) = (137, 91);
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            3.0,
            1,
        );
        let model = BlockModel::new(&ctx, 3.0);
        let mut current = Image3F::new(w, h);
        for c in 0..3 {
            for y in 0..h {
                for (x, value) in current.plane_row_mut(c, y).iter_mut().enumerate() {
                    *value = ((x * 19 + y * 31 + c * 7) % 83) as f32 * 0.003;
                }
            }
        }
        let mut first = QuantizedSpline {
            points: vec![Point::new(0, 1), Point::new(33, 49), Point::new(136, 89)],
            dct: [[0; 32]; 4],
        };
        first.dct[1][0] = 7;
        first.dct[2][1] = -5;
        first.dct[3][0] = 4;
        first.dct[3][2] = 1;
        let mut second = first.clone();
        second.points[1] = Point::new(74, 31);
        second.dct[0][0] = -13;
        let a = RenderPlan::new(&kernels, &first, QUANT_ADJUST, w, h).tiled();
        let b = RenderPlan::new(&kernels, &second, QUANT_ADJUST, w, h).tiled();
        let mut restored = Trial::new(&current, &[&a]);
        restored.draw(&a, 1.0);
        let mut trial = Trial::replacement(&current, &restored, &b);
        let union = Trial::new(&current, &[&a, &b]);
        assert_eq!(trial.blocks.len(), union.blocks.len());
        for (actual, original) in trial.blocks.iter().zip(&union.blocks) {
            assert_eq!(actual.cell, original.cell);
            let expected = restored
                .blocks
                .binary_search_by_key(&actual.cell, |block| block.cell)
                .map_or(original, |index| &restored.blocks[index]);
            assert_eq!(actual.pixels, expected.pixels);
        }
        trial.draw(&b, -1.0);
        let mut full = current.clone();
        render_spline(&kernels, &first, QUANT_ADJUST, &mut full, 1.0);
        render_spline(&kernels, &second, QUANT_ADJUST, &mut full, -1.0);
        let quant = vec![5.0; w.div_ceil(8) * h.div_ceil(8)];
        let mut cache = vec![None; quant.len()];
        let expected = trial_cost(
            &model,
            &current,
            &full,
            &quant,
            &mut cache,
            (0, 0, w - 1, h - 1),
            None,
        );
        assert_eq!(
            trial.delta(&model, &current, &quant, &cache, None),
            expected
        );
        let mut committed = current.clone();
        trial.commit(&mut committed);
        for c in 0..3 {
            assert!(
                full.plane_data(c)
                    .iter()
                    .zip(committed.plane_data(c))
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let forbidden = vec![true; quant.len()];
        assert!(
            trial
                .delta(&model, &current, &quant, &cache, Some(&forbidden))
                .is_none()
        );
    }

    #[test]
    fn spline_schedule_includes_every_alternative_in_tile_dependencies() {
        let ctx = EncodingContext::default();
        let plan = |y| {
            let mut sp = QuantizedSpline {
                points: vec![Point::new(1, y), Point::new(63, y + 3)],
                dct: [[0; 32]; 4],
            };
            sp.dct[1][0] = 10;
            sp.dct[3][0] = 4;
            RenderPlan::new(&ctx, &sp, QUANT_ADJUST, 64, 128).tiled()
        };
        // Only the second alternative of 1 conflicts with 3. Candidate 2
        // can be evaluated with 0 even though 1 must wait for 0.
        let plans = [
            vec![plan(4)],
            vec![plan(4), plan(56)],
            vec![plan(116)],
            vec![plan(56)],
        ];
        assert_eq!(
            schedule_splines(&plans, 8 * 16),
            [vec![0, 2], vec![1], vec![3]]
        );
    }

    #[test]
    fn spline_repricing_matches_full_trials_at_partial_and_protected_tiles() {
        let ctx = EncodingContext::default();
        let model = BlockModel::new(&ctx, 2.0);
        let (w, h) = (81usize, 53usize);
        let stride = w.div_ceil(8);
        let mut image = Image3F::new(w, h);
        let mut sp = QuantizedSpline {
            points: vec![Point::new(0, 1), Point::new(32, 45), Point::new(80, 52)],
            dct: [[0; 32]; 4],
        };
        sp.dct[0][1] = 4;
        sp.dct[1][0] = 8;
        sp.dct[3][0] = 4;
        let plan = RenderPlan::new(&ctx, &sp, QUANT_ADJUST, w, h).tiled();
        let quant = vec![7.0; stride * h.div_ceil(8)];
        let edge = quant.len() - 1;
        let mut forbidden = vec![false; quant.len()];
        forbidden[edge] = true;
        // The rightmost partial tile initially rounds away the entire splat.
        for c in 0..3 {
            for y in 48..h {
                image.plane_row_mut(c, y)[80] = 1e12;
            }
        }
        for mask in [None, Some(forbidden.as_slice())] {
            let mut terms = Vec::new();
            let mut trial = Trial::drawn(&image, &plan);
            let mut cache = vec![OnceLock::new(); quant.len()];
            let delta = trial
                .delta_with(
                    &model,
                    &image,
                    &quant,
                    BlockCosts::Shared(&cache),
                    mask,
                    |term| terms.push(term),
                )
                .unwrap();
            let score = SplineScore { delta, terms };
            let mut changed = vec![false; quant.len()];
            let mut current = image.clone();
            for cell in [0, 4 * stride + 3, edge] {
                changed[cell] = true;
                cache[cell] = OnceLock::new();
                for c in 0..3 {
                    for y in 8 * (cell / stride)..h.min(8 * (cell / stride + 1)) {
                        let x = 8 * (cell % stride);
                        current.plane_row_mut(c, y)[x..w.min(x + 8)].fill(0.17);
                    }
                }
                let expected =
                    Trial::drawn(&current, &plan).delta(&model, &current, &quant, &[], mask);
                let actual = score.rescore(&plan, &model, &current, &quant, &cache, mask, &changed);
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                assert_eq!(actual.is_none(), mask.is_some() && cell == edge);
            }
        }
    }

    #[test]
    fn width_support_covers_every_reachable_trial() {
        let ctx = EncodingContext::default();
        let (w, h) = (181, 73);
        let mut line = QuantizedSpline {
            points: vec![
                Point::new(0, 1),
                Point::new(30, 52),
                Point::new(91, 16),
                Point::new(180, 71),
            ],
            dct: [[0; 32]; 4],
        };
        for &(dc_color, ac_color) in &[(1, 0), (9, -7)] {
            line.dct[1][0] = dc_color;
            line.dct[2][5] = ac_color;
            for dc in 1..=12 {
                line.dct[3][0] = dc;
                let support = width_support(&ctx, &line, w, h);
                for mean in dc..=dc + 1 {
                    for a in -1i32..=1 {
                        for b in -1i32..=1 {
                            let swing = std::f32::consts::SQRT_2 * (a.abs() + b.abs()) as f32;
                            if (mean as f32) - swing < 0.5 || mean as f32 + swing > 12.0 {
                                continue;
                            }
                            let mut trial = line.clone();
                            trial.dct[3][..3].copy_from_slice(&[mean, a, b]);
                            let plan = RenderPlan::new(&ctx, &trial, QUANT_ADJUST, w, h).tiled();
                            assert!(
                                plan.tiles
                                    .iter()
                                    .all(|t| support.binary_search(&t.cell).is_ok()),
                                "width {dc} -> [{mean}, {a}, {b}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_refinement_matches_serial_on_overlapping_curves() {
        let (w, h) = (521usize, 131usize);
        let ctx = EncodingContext::default();
        let mut residual = Image3F::new(w, h);
        let mut narrow = Vec::new();
        for y in [2, 42, 81, 127, 45, 80] {
            let mut line = QuantizedSpline {
                points: (0..=8).map(|i| Point::new(i * 65, y + (i % 3))).collect(),
                dct: [[0; 32]; 4],
            };
            line.dct[1][0] = 15;
            line.dct[3][0] = 5;
            render_spline(&ctx, &line, QUANT_ADJUST, &mut residual, 1.0);
            line.dct[3][0] -= 1;
            render_spline(&ctx, &line, QUANT_ADJUST, &mut residual, -1.0);
            narrow.push(line);
        }
        let quant = vec![8.0; w.div_ceil(8) * h.div_ceil(8)];
        let mut protected = vec![false; quant.len()];
        protected[0] = true;
        *protected.last_mut().unwrap() = true;
        let refine = |threads| {
            let ctx = EncodingContext::new(
                Speed::Slow,
                crate::Arbiter::Ssimulacra2,
                XybMatrix::SPEC,
                3.0,
                threads,
            );
            let mut scratch = CoderScratch::default();
            let model = BlockModel::new(&ctx, 2.0);
            let mut image = residual.clone();
            let mut lines = narrow.clone();
            let prices = CostModel::prior(1.0);
            prune_selected(
                &model,
                &mut scratch,
                &mut image,
                &quant,
                &mut lines,
                &prices,
                Some(&protected),
            );
            refine_selected_widths(
                &model,
                &mut scratch,
                &mut image,
                &quant,
                &mut lines,
                &prices,
                Some(&protected),
            );
            (lines, image)
        };
        let (serial, reference) = refine(1);
        assert!(serial.iter().any(|line| line.dct[3][0] == 5));
        for threads in [2, 6] {
            let (parallel, actual) = refine(threads);
            for (a, b) in serial.iter().zip(&parallel) {
                assert_eq!(a.points, b.points);
                assert_eq!(a.dct, b.dct);
            }
            for c in 0..3 {
                assert!(
                    reference
                        .plane_data(c)
                        .iter()
                        .zip(actual.plane_data(c))
                        .all(|(&a, &b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn mean_width_trial_recovers_a_wider_line_and_respects_protected_blocks() {
        let ctx = EncodingContext::default();
        let (w, h) = (321usize, 56usize);
        let mut line = QuantizedSpline {
            points: vec![Point::new(8, 24), Point::new(310, 24)],
            dct: [[0; 32]; 4],
        };
        line.dct[1][0] = 18;
        line.dct[3][0] = 4;
        let mut narrow = line.clone();
        narrow.dct[3][0] -= 1;
        let mut residual = Image3F::new(w, h);
        render_spline(&ctx, &line, QUANT_ADJUST, &mut residual, 1.0);
        render_spline(&ctx, &narrow, QUANT_ADJUST, &mut residual, -1.0);
        let quant = vec![8.0; w.div_ceil(8) * h.div_ceil(8)];
        let forbidden = vec![true; quant.len()];
        for mask in [Some(forbidden.as_slice()), None] {
            let mut kept = [narrow.clone()];
            let mut current = residual.clone();
            refine_selected_widths(
                &BlockModel::new(&ctx, 2.0),
                &mut CoderScratch::default(),
                &mut current,
                &quant,
                &mut kept,
                &CostModel::prior(1.0),
                mask,
            );
            if mask.is_some() {
                assert_eq!(kept[0].dct, narrow.dct);
                assert_eq!(current.plane_data(1), residual.plane_data(1));
            } else {
                assert_eq!(kept[0].dct, line.dct);
                assert!(current.plane_data(1).iter().all(|x| x.abs() < 1e-5));
            }
        }
    }

    #[test]
    fn alternatives_commit_identically_with_one_or_four_workers() {
        let kernels = crate::encoding_context::EncodingContext::default();
        let (w, h) = (263, 193);
        let mut image = Image3F::new(w, h);
        let mut candidates = Vec::new();
        for i in 0..6 {
            let mut sp = QuantizedSpline {
                points: vec![
                    Point::new(4, 15 + i * 28),
                    Point::new(128, 30 + i * 24),
                    Point::new(260, 15 + i * 28),
                ],
                dct: [[0; 32]; 4],
            };
            sp.dct[1][0] = 8;
            sp.dct[3][0] = 4;
            render_spline(&kernels, &sp, QUANT_ADJUST, &mut image, 1.0);
            let mut displaced = sp.clone();
            displaced.points[1].y += 2;
            let mut wider = sp.clone();
            wider.dct[3][0] += 1;
            candidates.push(Candidate {
                alts: vec![displaced, sp, wider],
                bits_factor: 0.01,
            });
        }
        // Duplicate candidates share every affected block: evaluating candidates
        // against the original image in parallel would subtract them twice.
        candidates.push(Candidate {
            alts: candidates[0].alts.clone(),
            bits_factor: 0.01,
        });
        let quant = vec![8.0; w.div_ceil(8) * h.div_ceil(8)];
        let mut results = Vec::new();
        for (duplicates, threads) in [(false, 1), (false, 4), (true, 1), (true, 4)] {
            let repeated;
            let candidates = if duplicates {
                repeated = candidates
                    .iter()
                    .map(|candidate| Candidate {
                        alts: candidate
                            .alts
                            .iter()
                            .flat_map(|alt| [alt.clone(), alt.clone()])
                            .collect(),
                        bits_factor: candidate.bits_factor,
                    })
                    .collect::<Vec<_>>();
                &repeated
            } else {
                &candidates
            };
            let ctx = EncodingContext::new(
                Speed::Slow,
                crate::Arbiter::Ssimulacra2,
                XybMatrix::SPEC,
                3.0,
                threads,
            );
            let mut residual = image.clone();
            let selected = rd_select(
                &ctx,
                &mut CoderScratch::default(),
                3.0,
                &mut residual,
                &quant,
                candidates,
                &[],
                None,
            )
            .unwrap();
            results.push((selected, residual));
        }
        let (a, ar) = &results[0];
        assert!(a.splines.len() < candidates.len());
        for (b, br) in &results[1..] {
            assert_eq!(a.splines.len(), b.splines.len());
            for (a, b) in a.splines.iter().zip(&b.splines) {
                assert_eq!(a.points, b.points);
                assert_eq!(a.dct, b.dct);
            }
            for c in 0..3 {
                assert!(
                    ar.plane_data(c)
                        .iter()
                        .zip(br.plane_data(c))
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn repricing_does_not_accept_duplicate_lines_against_a_stale_residual() {
        let kernels = crate::encoding_context::EncodingContext::default();
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            3.0,
            1,
        );
        let model = BlockModel::new(&ctx, 3.0);
        let mut image = Image3F::new(256, 256);
        let quant = vec![8.0; 32 * 32];
        let mut candidates = Vec::new();
        let mut prices = CostModel::prior(0.1);
        for i in 0..9 {
            let mut sp = QuantizedSpline {
                points: vec![Point::new(24, 24 + i * 24), Point::new(224, 24 + i * 24)],
                dct: [[0; 32]; 4],
            };
            sp.dct[1][0] = 5;
            sp.dct[3][0] = 4;
            render_spline(&kernels, &sp, QUANT_ADJUST, &mut image, 1.0);
            if i < 8 {
                for (c, v) in spline_tokens(&sp) {
                    prices.add(c, v, 1.0);
                }
            }
            candidates.push(Candidate {
                alts: vec![sp],
                bits_factor: 0.01,
            });
        }
        let sp = candidates.last().unwrap().alts[0].clone();
        let mut trial = image.clone();
        let b = render_spline(&kernels, &sp, QUANT_ADJUST, &mut trial, -1.0).unwrap();
        let saving = -trial_cost(
            &model,
            &image,
            &trial,
            &quant,
            &mut vec![None; 32 * 32],
            b,
            None,
        )
        .unwrap()
            / (crate::ac_strategy::RD_LAMBDA * margin(3.0));
        let prior_bits = CostModel::prior(1.0).spline_bits(&sp);
        let learned_bits = prices.spline_bits(&sp);
        assert!(saving > 0.0 && learned_bits < prior_bits);
        // This line fails the first pass, but becomes affordable with the
        // learned histogram. Only the first of its two copies may be accepted.
        let factor = saving / ((prior_bits + learned_bits) * 0.5);
        candidates.last_mut().unwrap().bits_factor = factor;
        candidates.push(Candidate {
            alts: vec![sp.clone()],
            bits_factor: factor,
        });
        let selected = rd_select(
            &ctx,
            &mut CoderScratch::default(),
            3.0,
            &mut image,
            &quant,
            &candidates,
            &[],
            None,
        )
        .unwrap();
        assert_eq!(
            selected
                .splines
                .iter()
                .filter(|s| s.points == sp.points)
                .count(),
            1
        );
        for c in 0..3 {
            assert!(image.plane_data(c).iter().all(|v| v.abs() < 1e-6));
        }
    }

    #[test]
    fn dot_tile_checks_rounded_subtractions_at_each_channel_threshold() {
        // Near a threshold the rounded residual can fall on either side
        // of the cutoff, depending on the current sample.
        let mut image = Image3F::new(1, 1);
        for (c, limit) in [1e-6f32, 1e-5, 1e-5].into_iter().enumerate() {
            for current in [0.0f32, 0.5, 1.0, -0.125] {
                image.plane_row_mut(c, 0)[0] = current;
                for d in [limit.next_down(), limit, limit.next_up(), -limit] {
                    let mut planes = [0.0; 3];
                    planes[c] = d;
                    let tile = DotTile {
                        planes: &planes,
                        side: 1,
                        start: 0,
                        tx: 0,
                        ty: 0,
                        left: 0,
                        top: 0,
                        width: 1,
                        height: 1,
                    };
                    let source = TrialBlock::load(&image, 0);
                    let residual = current - d;
                    assert_eq!(tile.touched(&source), (current - residual).abs() > limit);
                    assert_eq!(tile.plane(&image, &source, c), [residual; 64]);
                }
            }
        }
    }

    #[test]
    fn dot_rescore_matches_a_fresh_trial_with_partially_changed_blocks() {
        let ctx = EncodingContext::default();
        let model = BlockModel::new(&ctx, 4.0);
        let template = Arc::new(dots::DotTemplate::new(ctx.spline_kernels, (9, 17, 2, -1)));
        let center = Point::new(8, 8);
        let mut image = Image3F::new(15, 13);
        let plan = RenderPlan::dot(&ctx, center, template.clone(), 15, 13).tiled();
        let bounds = plan.bounds().unwrap();
        let quant = [1.0, 1.5, 2.0, 2.5];
        let score = |image: &Image3F, terms: DotTerms<'_>| {
            let mut window = DotWindow::default();
            window.fill(image, bounds, |bx, by| {
                model.block_cost(image, bx, by, quant[by * 2 + bx])
            });
            score_dot(
                &model,
                image,
                &quant,
                &window,
                None,
                &template,
                bounds,
                center,
                &mut DotCosts::default(),
                terms,
            )
            .unwrap()
            .to_bits()
        };
        let mut saved = [f32::NAN; 4];
        let first = score(&image, DotTerms::Save(&mut saved));
        assert!(saved.iter().all(|v| v.is_finite()));
        let changed = [false, true, false, true];
        image.plane_row_mut(1, 7)[8] = 0.23;
        image.plane_row_mut(2, 9)[9] = -0.07;
        let expected = score(&image, DotTerms::None);
        assert_ne!(first, expected);
        assert_eq!(score(&image, DotTerms::Reuse(&saved, &changed)), expected);
        // A first-pass bound rejection leaves no terms to replay.
        saved.fill(f32::NAN);
        assert_eq!(score(&image, DotTerms::Reuse(&saved, &changed)), expected);
    }

    #[test]
    fn dot_color_alternatives_reuse_exact_plane_costs_at_partial_blocks() {
        let ctx = EncodingContext::default();
        let model = BlockModel::new(&ctx, 4.0);
        let (w, h) = (30, 27);
        let mut image = Image3F::new(w, h);
        for c in 0..3 {
            for y in 0..h {
                for (x, pixel) in image.plane_row_mut(c, y).iter_mut().enumerate() {
                    *pixel = ((x * 43 + y * 23 + c * 37) % 131) as f32 * 0.002 - 0.1;
                }
            }
        }
        let quant = [2.0; 16];
        let mut window = DotWindow::default();
        window.fill(&image, (0, 0, w - 1, h - 1), |bx, by| {
            model.block_cost(&image, bx, by, quant[by * 4 + bx])
        });
        let mut costs = DotCosts::default();
        for center in [
            Point::new(27, 25),
            Point::new(14, 12),
            Point::new(0, 0),
            Point::new(8, 7),
        ] {
            costs.clear();
            for (n, y, x, b) in [
                (4, 10, 0, 0),
                (4, 10, 2, 0),
                (4, 10, 2, 1),
                (3, 10, 0, 0),
                (9, 17, 0, 1),
                (-8, 12, 0, 0),
                (-2, 4, -3, 2),
            ] {
                let mut alt = QuantizedSpline {
                    points: vec![center],
                    dct: [[0; 32]; 4],
                };
                alt.dct[0][0] = x;
                alt.dct[1][0] = y;
                alt.dct[2][0] = b;
                alt.dct[3][0] = n;
                let plan = RenderPlan::new(&ctx, &alt, QUANT_ADJUST, w, h).tiled();
                let mut exact = Trial::drawn(&image, &plan);
                let expected = exact.delta(&model, &image, &quant, &[], None);
                let actual = score_dot(
                    &model,
                    &image,
                    &quant,
                    &window,
                    None,
                    &dots::DotTemplate::new(ctx.spline_kernels, dots::template_key(&alt)),
                    plan.bounds().unwrap(),
                    center,
                    &mut costs,
                    DotTerms::None,
                );
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));

                let mut committed = image.clone();
                exact.commit(&mut committed);
                let mut drawn = image.clone();
                plan.draw(&mut drawn, -1.0);
                for c in 0..3 {
                    assert!(
                        drawn
                            .plane_data(c)
                            .iter()
                            .zip(committed.plane_data(c))
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn blue_only_changes_respect_forbidden_blocks() {
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            3.0,
            1,
        );
        let model = BlockModel::new(&ctx, 3.0);
        let current = Image3F::new(8, 8);
        let mut trial = current.clone();
        trial.plane_row_mut(2, 4)[4] = 0.1;
        assert!(block_touched(&current, &trial, 0, 0));
        assert!(
            trial_cost(
                &model,
                &current,
                &trial,
                &[1.0],
                &mut [None],
                (0, 0, 7, 7),
                Some(&[true])
            )
            .is_none()
        );
    }

    #[test]
    fn dot_window_uses_current_costs_and_raster_order_for_nested_trials() {
        let mut window = DotWindow::default();
        let mut image = Image3F::new(64, 88);
        let mut generation = 0;
        for (bounds, inner) in [
            ((9, 23, 49, 60), (22, 31, 36, 52)),
            ((17, 32, 41, 50), (21, 36, 37, 46)),
            ((4, 0, 54, 83), (10, 4, 48, 79)),
        ] {
            generation += 1;
            let price = |cell: usize| (generation as f32, cell as f32);
            for by in 0..11 {
                for bx in 0..8 {
                    image.plane_row_mut(1, by * 8)[bx * 8] =
                        (generation * 100 + by * 8 + bx) as f32;
                }
            }
            window.fill(&image, bounds, |bx, by| DotBlockCost {
                total: price(by * 8 + bx),
                x: price(by * 8 + bx + 100),
            });
            for area in [bounds, inner] {
                let cells: Vec<_> = window
                    .blocks(area)
                    .map(|(bx, by, cost)| {
                        let cell = by * 8 + bx;
                        let source = window.source(bx, by);
                        assert_eq!(source.cell, cell);
                        assert_eq!(source.pixels[1][0], (generation * 100 + cell) as f32);
                        assert_eq!(cost.total, price(cell));
                        assert_eq!(cost.x, price(cell + 100));
                        cell
                    })
                    .collect();
                assert_eq!(cells, dot_blocks(area, 8).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn dot_bound_covers_measured_savings() {
        for distance in [1.0, 4.0] {
            let ctx = EncodingContext::new(
                Speed::Slow,
                crate::Arbiter::Ssimulacra2,
                XybMatrix::SPEC,
                distance,
                1,
            );
            let model = BlockModel::new(&ctx, distance);
            for width in [-11, -7, 4, 11] {
                let mut sp = QuantizedSpline {
                    points: vec![Point::new(23, 19)],
                    dct: [[0; 32]; 4],
                };
                sp.dct[3][0] = width;
                sp.dct[1][0] = 12;
                let plan = RenderPlan::new(&ctx, &sp, QUANT_ADJUST, 48, 40).tiled();
                let mut image = Image3F::new(48, 40);
                RenderPlan::new(&ctx, &sp, QUANT_ADJUST, 48, 40).draw(&mut image, 1.0);
                let quant = vec![3.0; 6 * 5];
                let mut cache = vec![None; quant.len()];
                let mut window = DotWindow::default();
                window.fill(&image, plan.bounds().unwrap(), |bx, by| {
                    let cost = model.block_cost(&image, bx, by, quant[by * 6 + bx]);
                    cache[by * 6 + bx] = Some(cost.total);
                    cost
                });
                let saving = dot_saving_bound(plan.bounds().unwrap(), &window);
                let mut trial = Trial::new(&image, &[&plan]);
                trial.draw(&plan, -1.0);
                let delta = trial.delta(&model, &image, &quant, &cache, None).unwrap();
                assert!(-delta <= saving, "distance={distance}, width={width}");
            }
        }
    }

    #[test]
    fn block_cost_matches_explicit_edge_replication() {
        let ctx = EncodingContext::new(
            Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            XybMatrix::SPEC,
            3.0,
            1,
        );
        let model = BlockModel::new(&ctx, 3.0);
        for (w, h) in [(1, 1), (7, 9), (17, 19), (24, 24)] {
            let mut img = Image3F::new(w, h);
            for c in 0..3 {
                for y in 0..h {
                    for (x, v) in img.plane_row_mut(c, y).iter_mut().enumerate() {
                        *v = ((x * 7 + y * 13 + c * 3) % 37) as f32 * 0.013 - 0.2;
                    }
                }
            }
            let mut padded = Image3F::new(w.next_multiple_of(8), h.next_multiple_of(8));
            for c in 0..3 {
                for y in 0..padded.ysize() {
                    for (x, v) in padded.plane_row_mut(c, y).iter_mut().enumerate() {
                        *v = img.plane_row(c, y.min(h - 1))[x.min(w - 1)];
                    }
                }
            }
            for by in 0..h.div_ceil(8) {
                for bx in 0..w.div_ceil(8) {
                    assert_eq!(
                        model.cost(&img, bx, by, 0.75),
                        model.cost(&padded, bx, by, 0.75),
                        "{w}x{h}, block ({bx}, {by})"
                    );
                    let cell = by * w.div_ceil(8) + bx;
                    let block = TrialBlock::load(&img, cell);
                    for (c, pixels) in block.pixels.iter().enumerate() {
                        let mut coeff = [0.0; 64];
                        (ctx.dct8x8)(DctInput::from_flat(pixels), &mut coeff);
                        for qac in [0.375, 0.75, 2.0] {
                            assert_eq!(
                                model.plane_cost(c, pixels, qac),
                                crate::inflated_cost::channel_rd(
                                    ctx.sse_and_rate,
                                    ctx.rate_log2_lut,
                                    crate::coeff_order::scan_pos_lut(8, 8),
                                    &coeff,
                                    model.inv[c],
                                    c,
                                    ctx.dequant_bias(c),
                                    qac,
                                    model.qm[c],
                                    model.distance,
                                    1,
                                    1,
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
}
