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
use super::render::{DotDraw, RenderPlan, TiledSpline};
#[cfg(test)]
use super::render_spline;
use super::{
    CTX_DCT, CTX_NUM_POINTS, CTX_POINTS, NUM_SPLINE_CONTEXTS, PixelBox, Point, QUANT_ADJUST,
    QuantizedSpline, SplineSet, spline_tokens,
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
/// Bound the combined trial storage of independent candidates to about 12 MiB.
/// A single larger candidate still uses the existing alternative-parallel path.
const MAX_BATCH_TILES: usize = 16_384;
const DOT_POSITION_BITS: f32 = 4.0;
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

    #[inline]
    fn coeff_cost(&self, c: usize, coeff: &[f32; 64], qac: f32) -> (f32, f32) {
        // SAFETY: coefficients, quant matrix and scan order cover one 8×8 block.
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        let (sse, nonzeros, magnitude, last) = unsafe {
            crate::neon::spline_sse_and_rate_neon(
                coeff,
                self.inv[c],
                qac * self.qm[c],
                &self.bias[c],
                &self.thresholds[c],
                self.scan,
            )
        };
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        let (sse, nonzeros, magnitude, last) = unsafe {
            (self.ctx.sse_and_rate)(
                coeff,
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
            let mut coef = [0f32; 64];
            let (x0, y0) = (bx * 8, by * 8);
            if x0 + 8 <= w && y0 + 8 <= h {
                let input = DctInput::new(&img.plane_data(c)[y0 * w + x0..], w);
                (self.ctx.dct8x8)(input, &mut coef);
            } else {
                let mut px = [0f32; 64];
                for (y, out) in px.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let row = img.plane_row(c, (y0 + y).min(h - 1));
                    let src = &row[x0..w.min(x0 + 8)];
                    out[..src.len()].copy_from_slice(src);
                    out[src.len()..].fill(*src.last().unwrap());
                }
                (self.ctx.dct8x8)(DctInput::from_flat(&px), &mut coef);
            }
            let (d, r) = self.coeff_cost(c, &coef, qac);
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

    fn plane_cost(&self, c: usize, pixels: &[f32; 64], qac: f32) -> (f32, f32) {
        let mut coef = [0.0; 64];
        (self.ctx.dct8x8)(DctInput::from_flat(pixels), &mut coef);
        self.coeff_cost(c, &coef, qac)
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
}

impl DotWindow {
    fn fill(&mut self, bounds: PixelBox, mut cost: impl FnMut(usize, usize) -> DotBlockCost) {
        let (x0, y0, x1, y1) = bounds;
        self.x0 = x0 / 8;
        self.y0 = y0 / 8;
        self.stride = x1 / 8 + 1 - self.x0;
        self.costs.clear();
        self.costs.reserve(self.stride * (y1 / 8 + 1 - self.y0));
        for by in self.y0..=y1 / 8 {
            for bx in self.x0..=x1 / 8 {
                self.costs.push(cost(bx, by));
            }
        }
    }

    #[inline]
    fn blocks(
        &self,
        (x0, y0, x1, y1): PixelBox,
    ) -> impl Iterator<Item = (usize, usize, DotBlockCost)> {
        (y0 / 8..=y1 / 8).flat_map(move |by| {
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
    /// covered only by the faint tail can skip all three block loads.
    #[inline]
    fn touched(&self, image: &Image3F) -> bool {
        let area = self.side * self.side;
        for c in [1, 0, 2] {
            let threshold = if c == 0 { 1e-6 } else { 1e-5 };
            let plane = &self.planes[c * area + self.start..];
            for j in 0..self.height {
                let src = &image.plane_row(c, self.ty + self.top + j)[self.tx + self.left..]
                    [..self.width];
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

    /// A cache hit needs neither the pixel load nor the subtraction.
    #[inline]
    fn plane(&self, image: &Image3F, c: usize) -> [f32; 64] {
        let mut pixels = [0.0; 64];
        let (width, height) = TrialBlock::load_plane(image, c, self.tx, self.ty, &mut pixels);
        let plane = &self.planes[c * self.side * self.side + self.start..];
        for j in 0..self.height {
            let sub = &plane[j * self.side..][..self.width];
            let row = &mut pixels[(self.top + j) * 8 + self.left..][..self.width];
            for (v, &d) in row.iter_mut().zip(sub) {
                *v -= d;
            }
        }
        TrialBlock::pad_plane(&mut pixels, width, height);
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
    Original(&'a [OnceLock<(f32, f32)>]),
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
    fn add_delta(
        &mut self,
        model: &BlockModel,
        current: &Image3F,
        quant_field: &[f32],
        cache: BlockCosts<'_>,
        forbidden: Option<&[bool]>,
        delta: &mut f32,
    ) -> Option<()> {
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
            return Some(());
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
            BlockCosts::Original(cache) => *cache[self.cell].get_or_init(base_cost),
        };
        let (d1, r1) = model.pixels_cost(&self.pixels, qac);
        *delta += (d1 - d0) + crate::ac_strategy::RD_LAMBDA * (r1 - r0);
        Some(())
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
        let blocks = plan
            .tiles
            .iter()
            .map(|tile| {
                let mut block = TrialBlock::load(current, tile.cell);
                plan.draw_tile(tile, &mut block.pixels, -1.0);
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
        let mut blocks = self.blocks.iter_mut();
        for tile in &plan.tiles {
            let block = blocks.find(|block| block.cell == tile.cell).unwrap();
            plan.draw_tile(tile, &mut block.pixels, sign);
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

    fn delta(
        &mut self,
        model: &BlockModel,
        current: &Image3F,
        quant_field: &[f32],
        cache: &[Option<(f32, f32)>],
        forbidden: Option<&[bool]>,
    ) -> Option<f32> {
        let mut delta = 0.0;
        for block in &mut self.blocks {
            block.add_delta(
                model,
                current,
                quant_field,
                BlockCosts::Current(cache),
                forbidden,
                &mut delta,
            )?;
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
    let ox = center.x - template.trial_radius;
    let oy = center.y - template.trial_radius;
    let side = template.trial_side;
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
            planes: &template.trial_xyb,
            side,
            start: (top as i32 - oy) as usize * side + (left as i32 - ox) as usize,
            tx,
            ty,
            left: left - tx,
            top: top - ty,
            width: (bounds.2 + 1).min(tx + 8) - left,
            height: (bounds.3 + 1).min(ty + 8) - top,
        };
        if !block.touched(current) {
            continue;
        }
        if forbidden.is_some_and(|mask| mask[cell]) {
            return None;
        }
        let qac = quant_field[cell];
        let (d0, r0) = base.total;
        let (mut d1, mut r1) = (0.0, 0.0);
        for (c, color) in colors.into_iter().enumerate() {
            let compute = || model.plane_cost(c, &block.plane(current, c), qac);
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

/// `cache_blocks` over many plans, computing the missing block costs on the
/// pool. Each cost depends on its own block only, so the cache matches.
fn cache_blocks_parallel<'p>(
    model: &BlockModel,
    scratch: &mut CoderScratch,
    current: &Image3F,
    quant_field: &[f32],
    cache: &mut [Option<(f32, f32)>],
    plans: impl Iterator<Item = &'p TiledSpline>,
) {
    const CHUNK: usize = 16;
    let pending = plans.flat_map(|plan| plan.tiles.iter().map(|tile| tile.cell));
    let blocks_w = current.xsize().div_ceil(8);
    let cost =
        |cell: usize| model.cost(current, cell % blocks_w, cell / blocks_w, quant_field[cell]);
    if model.ctx.thread_pool.num_threads() == 1 {
        for cell in pending {
            cache[cell].get_or_insert_with(|| cost(cell));
        }
        return;
    }
    let mut cells = Vec::new();
    for cell in pending {
        if cache[cell].is_none() {
            // Mark scheduled entries so overlapping alternatives only add
            // each cell once. Nothing reads the cache until the fill ends.
            cache[cell] = Some((0.0, 0.0));
            cells.push(cell);
        }
    }
    if cells.len() <= CHUNK {
        for cell in cells {
            cache[cell] = Some(cost(cell));
        }
        return;
    }
    cells.shared_sort();
    let mut jobs = Vec::with_capacity(cells.len().div_ceil(CHUNK));
    let mut start = 0;
    let mut tail = cache;
    for cells in cells.chunks(CHUNK) {
        let end = cells.last().unwrap() + 1;
        let (entries, rest) = tail.split_at_mut(end - start);
        jobs.push((start, cells, entries));
        start = end;
        tail = rest;
    }
    // The sorted ranges give each worker a disjoint mutable cache slice.
    model.ctx.thread_pool.steal_for_each_mut(
        scratch,
        &mut jobs,
        |_, (start, cells, entries), _| {
            for &cell in *cells {
                entries[cell - *start] = Some(cost(cell));
            }
        },
    );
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
    // Cap speculation at four proposals: larger batches waste too much work
    // after early acceptances. One worker retains the serial schedule.
    let batch_size = model.ctx.thread_pool.num_threads().min(4);
    let mut cache = vec![None; blocks_w * h.div_ceil(8)];
    let mut try_points = |sp: &mut QuantizedSpline,
                          incumbent: &mut TiledSpline,
                          incumbent_bits: &mut f32,
                          restored: &mut Option<Trial>,
                          points: Vec<Vec<Point<i32>>>|
     -> Option<usize> {
        let old = incumbent.bounds()?;
        let proposals = model
            .ctx
            .thread_pool
            .steal_map(scratch, points.len(), |index, _| {
                let points = &points[index];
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
                    points: points.clone(),
                    dct: sp.dct,
                };
                let bits = prices.spline_bits(&simpler);
                let plan = RenderPlan::new(model.ctx, &simpler, QUANT_ADJUST, w, h).tiled();
                plan.bounds()?;
                Some((simpler, plan, bits))
            });
        if proposals.iter().all(Option::is_none) {
            return None;
        }
        cache_blocks(model, current, quant_field, &mut cache, incumbent);
        for (_, plan, _) in proposals.iter().flatten() {
            cache_blocks(model, current, quant_field, &mut cache, plan);
        }
        // Rejected proposals leave both the image and incumbent unchanged.
        // Preserve the exact sample-by-sample addition once and share its
        // rounded pixels until an accepted proposal changes the residual.
        let restored_trial = restored.get_or_insert_with(|| {
            let mut trial = Trial::new(current, &[incumbent]);
            trial.draw_pooled(&model.ctx.thread_pool, scratch, incumbent, 1.0);
            trial
        });
        let trials = model
            .ctx
            .thread_pool
            .steal_map(scratch, proposals.len(), |i, scratch| {
                let (_, proposal, bits) = proposals[i].as_ref()?;
                let mut trial = Trial::replacement(current, restored_trial, proposal);
                trial.draw_pooled(&model.ctx.thread_pool, scratch, proposal, -1.0);
                let delta = trial.delta(model, current, quant_field, &cache, forbidden)?;
                let extra = bits - *incumbent_bits;
                (delta + crate::ac_strategy::RD_LAMBDA * margin(model.distance) * extra < 0.0)
                    .then_some(trial)
            });
        // Greedy pruning accepts the first improving proposal, not the best
        // of the batch. Later trials used stale geometry after this commit.
        for (index, (trial, proposal)) in trials.into_iter().zip(proposals).enumerate() {
            let Some(trial) = trial else { continue };
            let (simpler, proposal, bits) = proposal.unwrap();
            let new = proposal.bounds().unwrap();
            let b = (
                old.0.min(new.0),
                old.1.min(new.1),
                old.2.max(new.2),
                old.3.max(new.3),
            );
            trial.commit(current);
            *sp = simpler;
            *incumbent = proposal;
            *incumbent_bits = bits;
            *restored = None;
            for by in b.1 / 8..=b.3 / 8 {
                cache[by * blocks_w..][b.0 / 8..=b.2 / 8].fill(None);
            }
            return Some(index);
        }
        None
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
            let points = sp
                .points
                .iter()
                .enumerate()
                .filter(|&(i, _)| i == 0 || i + 1 == sp.points.len() || i % 2 == phase)
                .map(|(_, &p)| p)
                .collect();
            try_points(
                sp,
                &mut incumbent,
                &mut incumbent_bits,
                &mut restored,
                vec![points],
            );
        }
        for merge in [false, true] {
            let mut i = 1;
            while i + 1 < sp.points.len() {
                let mut proposals = Vec::with_capacity(batch_size);
                let mut stopped = false;
                for index in i..(i + batch_size).min(sp.points.len() - 1) {
                    let points = if merge {
                        let Some(points) =
                            super::fit::collapse_control_pair(model.ctx, &sp.points, index)
                        else {
                            stopped = true;
                            break;
                        };
                        points
                    } else {
                        let mut points = sp.points.clone();
                        points.remove(index);
                        points
                    };
                    proposals.push(points);
                }
                let count = proposals.len();
                if count == 0 {
                    break;
                }
                if let Some(accepted) = try_points(
                    sp,
                    &mut incumbent,
                    &mut incumbent_bits,
                    &mut restored,
                    proposals,
                ) {
                    // Earlier proposals failed; resume at the accepted index
                    // because deletion shifted the following control into it.
                    i += accepted;
                } else if stopped {
                    break;
                } else {
                    i += count;
                }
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

/// Draw the winning proposals, or replace each one with its quantized
/// template. Each row band visits dots and signs in the supplied order.
fn draw_dots(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    image: &mut Image3F,
    dots: &[DotDraw<'_>],
    replace: bool,
) {
    const BAND_ROWS: usize = 64;
    const MIN_PARALLEL_DOTS: usize = 1024;
    let (w, h) = (image.xsize(), image.ysize());
    if ctx.thread_pool.num_threads() == 1 || dots.len() < MIN_PARALLEL_DOTS {
        let mut planes = image.all_planes_mut().map(|plane| plane.as_mut_slice());
        for dot in dots {
            dot.draw_band(&mut planes, 0, w, ctx.add_scaled, replace);
        }
        return;
    }
    let bands = image.row_bands_mut(h.div_ceil(BAND_ROWS));
    let rows = bands[0][0].len() / w;
    let mut members = vec![Vec::new(); bands.len()];
    for (k, dot) in dots.iter().enumerate() {
        let mut radius = dot.template.trial_radius;
        if replace {
            radius = radius.max(dot.template.radius);
        }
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
                dots[k].draw_band(planes, band * rows, w, ctx.add_scaled, replace);
            }
        });
}

/// Replace the trials with their quantized patches and price each affected
/// block. Leave the final raster-order sum to the caller once it knows the
/// actual cost of the winning atlas and dictionary.
fn dot_residual_gains(
    model: &BlockModel,
    original: &Image3F,
    current: &mut Image3F,
    quant_field: &[f32],
    original_costs: &[Option<DotBlockCost>],
    swaps: Vec<DotDraw<'_>>,
) -> Vec<Vec<f32>> {
    let ctx = model.ctx;
    let (w, h) = (current.xsize(), current.ysize());
    let scratch = &mut CoderScratch::lossless();
    let blocks_w = w.div_ceil(8);
    let mut touched = vec![false; blocks_w * h.div_ceil(8)];
    for &DotDraw { center, template } in &swaps {
        let x0 = (center.x - template.radius) as usize;
        let y0 = (center.y - template.radius) as usize;
        for by in y0 / 8..=(y0 + template.side - 1) / 8 {
            touched[by * blocks_w..][x0 / 8..=(x0 + template.side - 1) / 8].fill(true);
        }
    }
    draw_dots(ctx, scratch, current, &swaps, true);
    drop(swaps);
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
        let mut dictionary = encode_dot_dictionary(ctx, scratch, &plan.references);
        let mut dictionary_bits = dictionary.bits_written() as f32;
        let mut atlas_bits = DOT_TEMPLATE_BITS * plan.references.len() as f32;
        // Preserve candidate order in both sums. Each template has the
        // same charge for all its placements, even when several are dropped.
        let mut gains = vec![0.0f32; groups.len()];
        let mut total = 0.0;
        for &i in &idx {
            gains[ids[i]] += raw[i];
            total += raw[i];
        }
        let per_dot = dictionary_bits / idx.len() as f32;
        let per_template = atlas_bits / plan.references.len() as f32;
        let charge = |id: usize| groups[id].len() as f32 * per_dot + per_template;
        let losing: Vec<usize> = idx
            .iter()
            .copied()
            .filter(|&i| gains[ids[i]] < charge(ids[i]))
            .collect();
        let dropped = if losing.is_empty() && total < atlas_bits + dictionary_bits {
            &idx
        } else {
            &losing
        };
        if dropped.is_empty() || round == 8 {
            // Zero padding can help Modular prediction, so race the trimmed
            // layout only once for the final set instead of assuming it wins.
            let trimmed = dots::pack_dot_patches(templates, &groups, true);
            // The retained dots render identically in either layout. Redraw
            // and measure them while the two atlases and dictionary encode.
            let (encodes, gains) = ctx.thread_pool.join(
                || {
                    ctx.thread_pool
                        .steal_map(scratch, 3, |job, scratch| match job {
                            0 => encode_dot_plan(ctx, scratch, &plan),
                            1 => encode_dot_plan(ctx, scratch, &trimmed),
                            _ => encode_dot_dictionary(ctx, scratch, &trimmed.references),
                        })
                },
                || {
                    let swaps = idx
                        .iter()
                        .map(|&i| DotDraw {
                            center: kept[i].center,
                            template: &templates.items[ids[i]],
                        })
                        .collect();
                    dot_residual_gains(model, original, current, quant_field, original_costs, swaps)
                },
            );
            let mut encodes = encodes.into_iter();
            let mut atlas = encodes.next().unwrap();
            let trimmed_atlas = encodes.next().unwrap();
            let trimmed_dictionary = encodes.next().unwrap();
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
                if gain > per_dot && best.as_ref().is_none_or(|(best, _, _)| gain > *best) {
                    best = Some((gain, id, trial));
                }
            }
            let trial = if let Some((gain, id, trial)) = best {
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

/// Refine the first two width harmonics against the current residual. Keep
/// the fitted mean width, color and geometry; every trial uses the decoder
/// render and must pay for its extra coefficients in the residual RD model.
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
    let mut cache = vec![None; w.div_ceil(8) * h.div_ceil(8)];
    for sp in kept {
        if dots::is_dot(sp) {
            continue;
        }
        let mut incumbent = RenderPlan::new(model.ctx, sp, QUANT_ADJUST, w, h).tiled();
        let mut restored = None;
        for i in 1..=2 {
            let mut best: Option<(f32, QuantizedSpline, TiledSpline, Trial)> = None;
            let incumbent_bits = prices.spline_bits(sp);
            for step in [-1, 1] {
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
                let plan = RenderPlan::new(model.ctx, &proposal, QUANT_ADJUST, w, h).tiled();
                if plan.bounds().is_none() {
                    continue;
                }
                let restored = restored.get_or_insert_with(|| {
                    cache_blocks(model, current, quant_field, &mut cache, &incumbent);
                    let mut trial = Trial::new(current, &[&incumbent]);
                    trial.draw_pooled(&model.ctx.thread_pool, scratch, &incumbent, 1.0);
                    trial
                });
                cache_blocks(model, current, quant_field, &mut cache, &plan);
                let mut trial = Trial::replacement(current, restored, &plan);
                trial.draw_pooled(&model.ctx.thread_pool, scratch, &plan, -1.0);
                let Some(delta) = trial.delta(model, current, quant_field, &cache, forbidden)
                else {
                    continue;
                };
                let bits = prices.spline_bits(&proposal) - incumbent_bits;
                let delta = delta + crate::ac_strategy::RD_LAMBDA * margin(model.distance) * bits;
                if delta < -1e-6 && best.as_ref().is_none_or(|(d, _, _, _)| delta < *d) {
                    best = Some((delta, proposal, plan, trial));
                }
            }
            if let Some((_, proposal, plan, trial)) = best {
                trial.commit(current);
                for block in &trial.blocks {
                    cache[block.cell] = None;
                }
                *sp = proposal;
                incumbent = plan;
                restored = None;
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
            if block
                .add_delta(
                    &self.model,
                    xyb,
                    self.quant_field,
                    BlockCosts::Original(&self.costs),
                    None,
                    &mut delta,
                )
                .is_none()
            {
                return false;
            }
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
    let mut cache = vec![None; w.div_ceil(8) * h.div_ceil(8)];
    let invalidate = |cache: &mut [Option<(f32, f32)>], plans: &[&TiledSpline]| {
        for plan in plans {
            for tile in &plan.tiles {
                cache[tile.cell] = None;
            }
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
        invalidate(&mut cache, &member_refs);
        let colored = members.iter().any(|&i| has_chroma(&kept[i]));
        let alt_plans = model
            .ctx
            .thread_pool
            .steal_map(scratch, group.alts.len(), |a, _| {
                let alt = &group.alts[a];
                if colored && !has_chroma(alt) {
                    return None;
                }
                let plan = RenderPlan::new(model.ctx, alt, QUANT_ADJUST, w, h).tiled();
                plan.bounds().map(|_| plan)
            });
        cache_blocks_parallel(
            model,
            scratch,
            current,
            quant_field,
            &mut cache,
            member_plans.iter().chain(alt_plans.iter().flatten()),
        );
        let mut subset = Trial::new(current, &member_refs);
        for plan in &member_plans {
            subset.draw(plan, -1.0);
        }
        let Some(d_subset) = subset.delta(model, current, quant_field, &cache, forbidden) else {
            subset.commit(current);
            invalidate(&mut cache, &member_refs);
            continue;
        };
        let j_subset = d_subset + lambda * members.iter().map(|&i| kept_price[i]).sum::<f32>();
        let (state, cached): (&Image3F, &[Option<(f32, f32)>]) = (current, &cache);
        let evaluations = model
            .ctx
            .thread_pool
            .steal_map(scratch, group.alts.len(), |a, _| {
                let plan = alt_plans[a].as_ref()?;
                let mut trial = Trial::new(state, &[plan]);
                trial.draw(plan, -1.0);
                let d = trial.delta(model, state, quant_field, cached, forbidden)?;
                Some((
                    d + lambda * margin * prices.spline_bits(&group.alts[a]),
                    trial,
                ))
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
            invalidate(&mut cache, &[alt_plans[a].as_ref().unwrap()]);
            *gain_bits += (j_subset - j) / lambda;
            let alt = group.alts[a].clone();
            kept_price.push(margin * prices.spline_bits(&alt));
            curves.push(KeptCurve::new(&alt));
            kept.push(alt);
        } else if j_subset >= 0.0 {
            *gain_bits += j_subset / lambda;
        } else {
            subset.commit(current);
            invalidate(&mut cache, &member_refs);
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

struct DotAlternative {
    bounds: PixelBox,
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

impl PreparedDot {
    fn new(
        index: usize,
        candidate: &dots::DotCandidate,
        dot_templates: &dots::DotTemplates,
        w: usize,
        h: usize,
    ) -> Self {
        debug_assert!(!candidate.alts.is_empty());
        let mut bounds = (w, h, 0, 0);
        let alts = candidate
            .alts
            .iter()
            .map(|&key| {
                let template = dot_templates.index(key);
                let radius = dot_templates.items[template].trial_radius;
                let center = candidate.center;
                let b = (
                    (center.x - radius).max(0) as usize,
                    (center.y - radius).max(0) as usize,
                    ((center.x + radius) as usize).min(w - 1),
                    ((center.y + radius) as usize).min(h - 1),
                );
                bounds = (
                    bounds.0.min(b.0),
                    bounds.1.min(b.1),
                    bounds.2.max(b.2),
                    bounds.3.max(b.3),
                );
                DotAlternative {
                    bounds: b,
                    template,
                    delta: None,
                }
            })
            .collect();
        Self {
            index,
            bounds,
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
        dirty_log2f((w * h) as f32 / n.max(1) as f32).clamp(4.0, 16.0) + DOT_POSITION_BITS
    });
    const KEY_CHUNK: usize = 4096;
    let keys: Vec<_> = ctx
        .thread_pool
        .steal_map(scratch, candidates.len().div_ceil(KEY_CHUNK), |chunk, _| {
            candidates[chunk * KEY_CHUNK..]
                .iter()
                .take(KEY_CHUNK)
                .flat_map(|c| c.alts.iter().copied())
                .collect::<BTreeSet<_>>()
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
    drop(next_free);
    // Dirty tracks draws in the current pass. Changed below tracks a
    // different choice between passes, which invalidates saved deltas.
    let mut dirty = vec![false; cells];
    let mut current = xyb.clone();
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
            let mut bands = current.row_bands_mut(h.div_ceil(64));
            let stride = bands[0][0].len();
            pool.steal_for_each_mut(scratch, &mut bands, |band, planes, _| {
                for (c, plane) in planes.iter_mut().enumerate() {
                    plane.copy_from_slice(&xyb.plane_data(c)[band * stride..][..plane.len()]);
                }
            });
            dirty.fill(false);
            if total != [0, 0] {
                for (i, &key) in keys.iter().enumerate() {
                    let dark = usize::from(key.0 < 0);
                    let n = counts[i].max(1) as f32;
                    let template =
                        dirty_log2f(total[dark].max(1) as f32 / n) + DOT_TEMPLATE_BITS / n;
                    dot_prices[i] = dot_start[dark] + template;
                }
            }
        }
        for (level, batch) in levels.iter_mut().enumerate() {
            // The first level has no predecessors, so its complete scores
            // can always be reused and it needs no per-tile storage.
            let needs_update =
                |b| pass == 0 || (level != 0 && dot_blocks(b, blocks_w).any(|cell| changed[cell]));
            let mut chunks: Vec<_> = batch.chunks_mut(8).collect();
            pool.steal_for_each_mut(scratch, &mut chunks, |_, chunk, _| {
                let mut costs = DotCosts::default();
                let mut window = DotWindow::default();
                for dot in chunk.iter_mut() {
                    costs.clear();
                    let update = needs_update(dot.bounds);
                    if update {
                        window.fill(dot.bounds, |bx, by| {
                            let cell = by * blocks_w + bx;
                            if dirty[cell] {
                                model.block_cost(&current, bx, by, quant_field[cell])
                            } else {
                                original_costs[cell].unwrap()
                            }
                        });
                    }
                    let candidate = &candidates[dot.index];
                    let floor = dot_start[usize::from(candidate.alts[0].0 < 0)];
                    let mut best: Option<(f32, usize)> = None;
                    if pass == 0 && level != 0 && dot_tile_count(dot.bounds) > 1 {
                        let len = dot.alts.iter().map(|a| dot_tile_count(a.bounds)).sum();
                        dot.terms = vec![f32::NAN; len].into_boxed_slice();
                    }
                    let mut offset = 0;
                    let mut last_bounds = None;
                    let mut saving = None;
                    for (i, a) in dot.alts.iter_mut().enumerate() {
                        let start = offset;
                        offset += dot_tile_count(a.bounds);
                        let bits = dot_prices[a.template];
                        // A forbidden alternative stays excluded on repricing.
                        // Keep the first score if no earlier changed choice can
                        // affect its pixels. Later alternatives lose exact ties.
                        if pass == 1 && a.delta.is_none() {
                            continue;
                        }
                        // Adjacent colors often span the same rectangle.
                        // Check it once, including the bound for both gates.
                        if update && last_bounds != Some(a.bounds) {
                            last_bounds = Some(a.bounds);
                            saving =
                                needs_update(a.bounds).then(|| dot_saving_bound(a.bounds, &window));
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
                                    a.bounds,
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
                        for cell in dot_blocks(dot.alts[i].bounds, blocks_w) {
                            changed[cell] = true;
                        }
                    }
                }
                if let Some(i) = choice {
                    let a = &dot.alts[i];
                    draws.push(DotDraw {
                        center: candidates[dot.index].center,
                        template: &templates[a.template],
                    });
                    for cell in dot_blocks(a.bounds, blocks_w) {
                        dirty[cell] = true;
                    }
                }
            }
            draw_dots(ctx, scratch, &mut current, &draws, false);
        }
    }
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
    let (gain_bits, dot_encoding) = prune_dot_templates(
        &model,
        scratch,
        xyb,
        &mut current,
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
    *xyb = current;
    Some(encoding)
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
            candidates[i]
                .alts
                .iter()
                .map(|alt| RenderPlan::new(model.ctx, alt, QUANT_ADJUST, w, h).tiled())
                .collect::<Vec<_>>()
        });
    struct Evaluation {
        delta: f32,
        trial: Trial,
    }
    let evaluate = |plan: &TiledSpline, current: &Image3F, cache: &[Option<(f32, f32)>]| {
        plan.bounds()?;
        let mut trial = Trial::drawn(current, plan);
        let delta = trial.delta(&model, current, quant_field, cache, forbidden)?;
        Some(Evaluation { delta, trial })
    };
    let invalidate = |cache: &mut [Option<(f32, f32)>], b: PixelBox| {
        for by in b.1 / 8..=b.3 / 8 {
            cache[by * blocks_w..][b.0 / 8..=b.2 / 8].fill(None);
        }
    };

    // Candidates commit in their original greedy order. Disjoint candidates can
    // share a residual snapshot while all their alternatives run concurrently.
    // Keep winning trials and retain preparation across repricing passes.
    let mut prices = CostModel::prior(1.0);
    let mut current = xyb.clone();
    let mut block_cache = vec![None; blocks_w * h.div_ceil(8)];
    let mut deltas: Vec<Vec<Option<f32>>> = Vec::with_capacity(candidates.len());
    let mut first_choices = Vec::with_capacity(candidates.len());
    let mut occupied = vec![false; block_cache.len()];
    let mut changed = vec![false; block_cache.len()];
    let mut next = 0;
    let mut second_pass_batches = Vec::new();
    while next < candidates.len() {
        let start = next;
        let mut batch_tiles = 0usize;
        // The first pass has fixed prices. Only candidates whose complete
        // alternative supports are disjoint may read the same residual.
        let batch = ctx.thread_pool.num_threads().max(1);
        while next < candidates.len() && next - start < batch {
            let plans = &prepared[next];
            let tiles: usize = plans.iter().map(|plan| plan.tiles.len()).sum();
            if next != start
                && (batch_tiles + tiles > MAX_BATCH_TILES
                    || plans
                        .iter()
                        .any(|plan| plan.tiles.iter().any(|tile| occupied[tile.cell])))
            {
                break;
            }
            for plan in plans {
                for tile in &plan.tiles {
                    occupied[tile.cell] = true;
                }
            }
            batch_tiles += tiles;
            next += 1;
        }
        second_pass_batches.push(start..next);
        cache_blocks_parallel(
            &model,
            scratch,
            &current,
            quant_field,
            &mut block_cache,
            prepared[start..next].iter().flatten(),
        );
        let assess = |candidate: &Candidate,
                      plans: &[TiledSpline],
                      mut evaluations: Vec<Option<Evaluation>>| {
            let mut row = vec![None; candidate.alts.len()];
            let mut best: Option<(f32, usize, PixelBox)> = None;
            for (index, evaluation) in evaluations.iter().enumerate() {
                let Some(evaluation) = evaluation else {
                    continue;
                };
                let b = plans[index].bounds().unwrap();
                let dj = evaluation.delta;
                row[index] = Some(dj);
                let alt = &candidate.alts[index];
                let bits = line_price(&prices, candidate, alt);
                let j = dj + lambda * bits;
                if best.is_none_or(|(bj, _, _)| j < bj) {
                    best = Some((j, index, b));
                }
            }
            let accepted = best.filter(|&(j, _, _)| j < 0.0);

            let chosen =
                accepted.map(|(_, index, b)| (index, b, evaluations[index].take().unwrap().trial));
            (row, chosen)
        };
        let results = if next - start == 1 {
            let plans = &prepared[start];
            let evaluations = ctx.thread_pool.steal_map(scratch, plans.len(), |i, _| {
                evaluate(&plans[i], &current, &block_cache)
            });
            vec![assess(&candidates[start], plans, evaluations)]
        } else {
            let jobs: Vec<_> = (start..next)
                .flat_map(|i| (0..prepared[i].len()).map(move |alt| (i, alt)))
                .collect();
            let mut evaluations = ctx
                .thread_pool
                .steal_map(scratch, jobs.len(), |i, _| {
                    let (candidate, alt) = jobs[i];
                    evaluate(&prepared[candidate][alt], &current, &block_cache)
                })
                .into_iter();
            (start..next)
                .map(|i| {
                    let plans = &prepared[i];
                    assess(
                        &candidates[i],
                        plans,
                        evaluations.by_ref().take(plans.len()).collect(),
                    )
                })
                .collect()
        };
        for (row, chosen) in results {
            first_choices.push(chosen.as_ref().map(|(index, _, _)| *index));
            if let Some((_, b, trial)) = chosen {
                trial.commit(&mut current);
                invalidate(&mut block_cache, b);
                for by in b.1 / 8..=b.3 / 8 {
                    changed[by * blocks_w..][b.0 / 8..=b.2 / 8].fill(true);
                }
            }
            deltas.push(row);
        }
        for plans in &prepared[start..next] {
            for plan in plans {
                for tile in &plan.tiles {
                    occupied[tile.cell] = false;
                }
            }
        }
    }
    drop(occupied);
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
            *cost = None;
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
    let mut kept = Vec::new();
    let mut kept_candidates = Vec::new();
    let mut gain_bits = 0.0;
    // Prices are fixed during repricing, and the first pass already proved
    // these complete alternative supports disjoint. Recompute them together
    // against one snapshot while keeping commits in the original greedy order.
    for batch in second_pass_batches {
        let parallel_batch = batch.len() > 1;
        let recomputations: Vec<Vec<bool>> = batch
            .clone()
            .map(|i| {
                deltas[i]
                    .iter()
                    .zip(&prepared[i])
                    .map(|(cached, plan)| {
                        cached.is_some_and(|_| {
                            let b = plan.bounds().unwrap();
                            (b.1 / 8..=b.3 / 8).any(|by| {
                                changed[by * blocks_w..][b.0 / 8..=b.2 / 8]
                                    .iter()
                                    .any(|&v| v)
                            })
                        })
                    })
                    .collect()
            })
            .collect();
        cache_blocks_parallel(
            &model,
            scratch,
            &current,
            quant_field,
            &mut block_cache,
            batch
                .clone()
                .zip(&recomputations)
                .flat_map(|(i, recompute)| {
                    prepared[i]
                        .iter()
                        .zip(recompute)
                        .filter_map(|(plan, &needed)| needed.then_some(plan))
                }),
        );
        let mut batched_evaluations = if parallel_batch {
            let jobs: Vec<_> = batch
                .clone()
                .zip(&recomputations)
                .flat_map(|(i, needed)| {
                    needed
                        .iter()
                        .enumerate()
                        .filter_map(move |(alt, &needed)| needed.then_some((i, alt)))
                })
                .collect();
            ctx.thread_pool.steal_map(scratch, jobs.len(), |job, _| {
                let (i, alt) = jobs[job];
                evaluate(&prepared[i][alt], &current, &block_cache)
            })
        } else {
            Vec::new()
        }
        .into_iter();
        for (i, recompute) in batch.zip(recomputations) {
            let candidate = &candidates[i];
            let plans = &prepared[i];
            let row = &deltas[i];
            let first = first_choices[i];
            let accepted = {
                let mut evaluations = if parallel_batch {
                    recompute
                        .iter()
                        .map(|&needed| {
                            if needed {
                                batched_evaluations.next().unwrap()
                            } else {
                                None
                            }
                        })
                        .collect()
                } else if recompute.iter().any(|&needed| needed) {
                    ctx.thread_pool.steal_map(scratch, plans.len(), |i, _| {
                        recompute[i]
                            .then(|| evaluate(&plans[i], &current, &block_cache))
                            .flatten()
                    })
                } else {
                    std::iter::repeat_with(|| None).take(plans.len()).collect()
                };
                let mut best: Option<(f32, usize, PixelBox)> = None;
                for (index, (alt, cached)) in candidate.alts.iter().zip(row).enumerate() {
                    let Some(mut dj) = *cached else { continue };
                    let b = plans[index].bounds().unwrap();
                    if recompute[index] {
                        let Some(evaluation) = &evaluations[index] else {
                            continue;
                        };
                        dj = evaluation.delta;
                    }
                    let j = dj + lambda * line_price(&prices, candidate, alt);
                    if best.is_none_or(|(bj, _, _)| j < bj) {
                        best = Some((j, index, b));
                    }
                }
                best.filter(|&(j, _, _)| j < 0.0).map(|(j, index, b)| {
                    (
                        j,
                        index,
                        b,
                        evaluations[index].take().map(|eval| eval.trial),
                    )
                })
            };
            let choice = accepted.as_ref().map(|(_, index, _, _)| *index);
            if first != choice {
                for index in first.into_iter().chain(choice) {
                    let b = plans[index].bounds().unwrap();
                    for by in b.1 / 8..=b.3 / 8 {
                        changed[by * blocks_w..][b.0 / 8..=b.2 / 8].fill(true);
                    }
                }
            }
            if let Some((j, index, b, trial)) = accepted {
                if let Some(trial) = trial {
                    trial.commit(&mut current);
                } else {
                    Trial::drawn(&current, &plans[index]).commit(&mut current);
                }
                invalidate(&mut block_cache, b);
                gain_bits -= j / lambda;
                kept_candidates.push(i);
                kept.push(candidate.alts[index].clone());
            }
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
                assert_eq!(plan.bounds(), Some(a.bounds));
                assert!(dot_blocks(a.bounds, stride).eq(plan.tiles.iter().map(|t| t.cell)));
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
    fn dot_bands_match_serial_draws_and_quantized_swaps() {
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
        let check = |a: &Image3F, b: &Image3F| {
            for c in 0..3 {
                assert!(
                    a.plane_data(c)
                        .iter()
                        .zip(b.plane_data(c))
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        };
        let mut scratch = CoderScratch::default();
        for dot in &draws {
            RenderPlan::dot(&ctx, dot.center, template.clone(), w, h).draw(&mut expected, -1.0);
        }
        draw_dots(&ctx, &mut scratch, &mut actual, &draws, false);
        check(&actual, &expected);
        for dot in &draws {
            RenderPlan::dot(&ctx, dot.center, template.clone(), w, h).draw(&mut expected, 1.0);
            RenderPlan::quantized_dot(&ctx, dot.center, template.clone(), w, h)
                .draw(&mut expected, -1.0);
        }
        draw_dots(&ctx, &mut scratch, &mut actual, &draws, true);
        check(&actual, &expected);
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
                    RenderPlan::quantized_dot(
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
                    let residual = current - d;
                    assert_eq!(tile.touched(&image), (current - residual).abs() > limit);
                    assert_eq!(tile.plane(&image, c), [residual; 64]);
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
            window.fill(bounds, |bx, by| {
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
        window.fill((0, 0, w - 1, h - 1), |bx, by| {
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
        let mut generation = 0;
        for (bounds, inner) in [
            ((9, 23, 49, 60), (22, 31, 36, 52)),
            ((17, 32, 41, 50), (21, 36, 37, 46)),
            ((4, 0, 54, 83), (10, 4, 48, 79)),
        ] {
            generation += 1;
            let price = |cell: usize| (generation as f32, cell as f32);
            window.fill(bounds, |bx, by| DotBlockCost {
                total: price(by * 8 + bx),
                x: price(by * 8 + bx + 100),
            });
            for area in [bounds, inner] {
                let cells: Vec<_> = window
                    .blocks(area)
                    .map(|(bx, by, cost)| {
                        let cell = by * 8 + bx;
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
                window.fill(plan.bounds().unwrap(), |bx, by| {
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
