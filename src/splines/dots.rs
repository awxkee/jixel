/*
 * // Copyright (c) Radzivon Bartoshyk 10/2026. All rights reserved.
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

//! Bright and dark isolated dots as signed Gaussians from a small template atlas.
//!
//! Each dot stores a center and a template key per alternative. The key
//! holds a signed sigma index (negative for dark dots), a geometric Y level,
//! and steps for the X/Y and (B-Y)/Y ratios. Selected dots become lattice
//! templates in a modular reference frame, placed with kAdd patch entries.

use super::dot_morphology::{ColumnExtremaFn, R as OPEN_RADIUS};
use super::{
    BlobWeightRow, CHANNEL_WEIGHT, LN_RENDER_CUTOFF, Point, QUANT_ADJUST, QuantizedSpline,
    SplinesContext, adjusted_quant, round_i32,
};
use crate::adaptive_quant::{dirty_log2f, fast_exp2};
use crate::coder_scratch::CoderScratch;
use crate::image::Image3F;
use crate::patches::{DOT_PATCH_REF_ID, PatchReference};
use crate::shared_sort::SharedSort;
use crate::thread_pool::ThreadPool;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const RING: isize = 4;
const FIT_AREA: usize = ((2 * RING + 1) * (2 * RING + 1)) as usize;
const BORDER: usize = 5;
const MIN_TOP_HAT: f32 = 0.025;
const MIN_DARK_TOP_HAT: f32 = 0.015;
const MIN_EXPLAINED: f32 = 0.65;
const STAR_FIELD_MIN_EXPLAINED: f32 = 0.15;
const STAR_FIELD_DENSITY: f32 = 400.0;
const FIT_WIDTHS: usize = 5;
const MAX_FIT_WIDTH: usize = 11;
const MIN_ISOLATION: f32 = 5.0;
const Y0: f32 = 0.002;
const Y_LEVELS_PER_OCTAVE: f32 = 2.0;
const X_RATIO_STEP: f32 = 0.02;
const B_RATIO_STEP: f32 = 0.25;
const MAX_RATIO_STEPS: f32 = 4.0;

pub(crate) type TemplateKey = (i32, i32, i32, i32);

/// All fitted alternatives share one center and use only the four DC values.
/// A dense field can have millions of alternatives, so keep the keys directly.
pub(super) struct DotCandidate {
    pub(super) center: Point<i32>,
    pub(super) alts: Vec<TemplateKey>,
}

const KEY_LEVELS: usize = 32;
const KEY_ROWS: usize = (MAX_FIT_WIDTH * 2 + 1) * KEY_LEVELS;
const COLORS: usize = 9 * 9;

// Use the same compact coordinates when gathering and looking up keys.
// Unusual widths, levels or chroma values stay in the ordered template list.
#[inline]
fn key_slot((n, level, x, b): TemplateKey) -> Option<(usize, usize)> {
    let width = n.wrapping_add(MAX_FIT_WIDTH as i32) as usize;
    let level = level.wrapping_add(1) as usize;
    if width <= 2 * MAX_FIT_WIDTH
        && level < KEY_LEVELS
        && (-4..=4).contains(&x)
        && (-4..=4).contains(&b)
    {
        Some((width * KEY_LEVELS + level, ((x + 4) * 9 + b + 4) as usize))
    } else {
        None
    }
}

/// Many thousands of placements typically use only a few hundred templates.
/// Each common (signed width, brightness) has 9 x 9 possible chroma pairs.
/// Deduplicate those with one bit per pair, leaving unusual keys for the
/// final ordered set so the fast path never limits the fitted parameters.
pub(super) fn template_keys(candidates: &[DotCandidate]) -> Vec<TemplateKey> {
    let mut seen = vec![0u128; KEY_ROWS];
    let mut keys = Vec::new();
    for &key in candidates.iter().flat_map(|c| &c.alts) {
        if let Some((row, color)) = key_slot(key) {
            let mask = 1u128 << color;
            let set = &mut seen[row];
            if *set & mask != 0 {
                continue;
            }
            *set |= mask;
        }
        keys.push(key);
    }
    keys
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dot {
    pub(super) center: Point<i32>,
    pub(super) key: TemplateKey,
}

const MAX_BAND_ROWS: usize = 64;

fn peak_band_rows(height: usize, threads: usize) -> usize {
    if threads == 1 {
        MAX_BAND_ROWS
    } else {
        (height - 2 * BORDER)
            .div_ceil(4 * threads)
            .clamp(16, MAX_BAND_ROWS)
    }
}

/// Elementwise min or max of the clipped `2 * OPEN_RADIUS + 1` rows around
/// each row of `out_rows`. `rows` holds image rows from `first` on.
fn column_extrema(
    kernel: ColumnExtremaFn,
    rows: &[f32],
    first: usize,
    h: usize,
    w: usize,
    out_rows: std::ops::Range<usize>,
    out: &mut Vec<f32>,
    max: bool,
) {
    out.resize(out_rows.len() * w, 0.0);
    if w == 0 {
        return;
    }
    for (k, dst) in out_rows.zip(out.chunks_exact_mut(w)) {
        let lo = k.saturating_sub(OPEN_RADIUS) - first;
        let hi = (k + OPEN_RADIUS + 1).min(h) - first;
        kernel(&rows[lo * w..hi * w], dst, max);
    }
}

/// Local maxima of the white and black Y top-hats, `Y - opening(Y)` and
/// `closing(Y) - Y`, at or above each polarity's threshold. Raster order,
/// bright before dark at a pixel. Closing swaps the two extrema in the
/// opening, so both passes can read Y directly and reuse the same buffers.
fn map_peak_bands<T: Send>(
    kernels: &SplinesContext,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    xyb: &Image3F,
    process: impl Fn(&[(f32, usize, usize)]) -> Vec<T> + Sync,
) -> Vec<T> {
    let (w, h) = (xyb.xsize(), xyb.ysize());
    let r = OPEN_RADIUS;
    let rows = peak_band_rows(h, pool.num_threads());
    pool.steal_map(scratch, (h - 2 * BORDER).div_ceil(rows), |band, _| {
        let ya = BORDER + band * rows;
        let yb = (ya + rows).min(h - BORDER);
        // Top-hat rows t0..t1 hold the 3x3 neighborhoods of the peak rows;
        // the dilation reads eroded rows e0..e1, the erosion input rows i0..i1.
        let (t0, t1) = (ya - 1, yb + 1);
        let (e0, e1) = (t0.saturating_sub(r), (t1 + r).min(h));
        let (i0, i1) = (t0.saturating_sub(2 * r), (t1 + 2 * r).min(h));
        let mut horizontal = vec![0f32; (i1 - i0) * w];
        let mut vertical = Vec::with_capacity((e1 - e0) * w);
        let mut th: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (polarity, th) in th.iter_mut().enumerate() {
            let dark = polarity != 0;
            for (y, dst) in (i0..i1).zip(horizontal.chunks_exact_mut(w)) {
                (kernels.dot_row_extrema)(xyb.plane_row(1, y), dst, dark);
            }
            column_extrema(
                kernels.dot_column_extrema,
                &horizontal,
                i0,
                h,
                w,
                e0..e1,
                &mut vertical,
                dark,
            );
            let rows = &mut horizontal[..vertical.len()];
            for (src, dst) in vertical.chunks_exact(w).zip(rows.chunks_exact_mut(w)) {
                (kernels.dot_row_extrema)(src, dst, !dark);
            }
            column_extrema(
                kernels.dot_column_extrema,
                rows,
                e0,
                h,
                w,
                t0..t1,
                th,
                !dark,
            );
            for (y, row) in (t0..t1).zip(th.chunks_exact_mut(w)) {
                for (o, &v) in row.iter_mut().zip(xyb.plane_row(1, y)) {
                    let contrast = if dark { *o - v } else { v - *o };
                    *o = contrast.max(0.0);
                }
            }
        }
        let mut peaks = Vec::new();
        // Separate the fixed comparisons from the variable-length output so
        // the compiler can vectorize neighboring pixels. Each bit is one
        // polarity. The first pixel wins ties in a flat maximum.
        let mut mask = vec![0u8; w - 2 * BORDER];
        for y in ya..yb {
            let at = (y - t0) * w;
            mask.fill(0);
            for (polarity, t) in th.iter().enumerate() {
                let threshold = if polarity == 0 {
                    MIN_TOP_HAT
                } else {
                    MIN_DARK_TOP_HAT
                };
                let above = &t[at - w..at];
                let row = &t[at..at + w];
                let below = &t[at + w..at + 2 * w];
                for (x, bits) in (BORDER..w - BORDER).zip(&mut mask) {
                    let v = row[x];
                    let peak = (v >= threshold)
                        & (v > above[x - 1])
                        & (v > above[x])
                        & (v > above[x + 1])
                        & (v > row[x - 1])
                        & (v >= row[x + 1])
                        & (v >= below[x - 1])
                        & (v >= below[x])
                        & (v >= below[x + 1]);
                    *bits |= u8::from(peak) << polarity;
                }
            }
            for (x, &bits) in (BORDER..).zip(&mask) {
                if bits & 1 != 0 {
                    peaks.push((th[0][at + x], x, y));
                }
                if bits & 2 != 0 {
                    peaks.push((-th[1][at + x], x, y));
                }
            }
        }
        process(&peaks)
    })
    .into_iter()
    .flatten()
    .collect()
}

// The signed integer ordering used by f32::total_cmp. Flipping the low
// bits of negative values is its own inverse, including for -0 and NaNs.
fn flip_negative(bits: i32) -> i32 {
    bits ^ ((bits >> 31) & i32::MAX)
}

fn gradient_median(values: [f32; 9]) -> f32 {
    fn middle(a: i32, b: i32, c: i32) -> i32 {
        a.max(b).min(c.max(a.min(b)))
    }
    let k = values.map(|v| flip_negative(v.to_bits() as i32));
    // After sorting each column, the middle value is the median of the
    // largest minimum, the middle of the middles and the smallest maximum.
    let [a, b, c] = std::array::from_fn(|i| {
        let (x, y, z) = (k[i], k[i + 3], k[i + 6]);
        [x.min(y).min(z), middle(x, y, z), x.max(y).max(z)]
    });
    let m = middle(
        a[0].max(b[0]).max(c[0]),
        middle(a[1], b[1], c[1]),
        a[2].min(b[2]).min(c[2]),
    );
    f32::from_bits(flip_negative(m) as u32)
}

/// Upper median of the 32 samples on the perimeter. Fixed compare-exchange
/// stages avoid data-dependent partitioning for every peak and channel.
fn ring_median(values: &[f32; 32]) -> f32 {
    #[inline(always)]
    fn stage<const HALF: usize>(keys: &mut [i32; 32], reverse: bool) {
        for group in keys.chunks_exact_mut(2 * HALF) {
            let (lo, hi) = group.split_at_mut(HALF);
            for i in 0..HALF {
                let j = if reverse { HALF - 1 - i } else { i };
                let (a, b) = (lo[i], hi[j]);
                lo[i] = a.min(b);
                hi[j] = a.max(b);
            }
        }
    }
    let mut keys = values.map(|v| flip_negative(v.to_bits() as i32));
    // Bitonic merges of pairs of ascending runs, up to two sorted halves.
    stage::<1>(&mut keys, false);
    stage::<2>(&mut keys, true);
    stage::<1>(&mut keys, false);
    stage::<4>(&mut keys, true);
    stage::<2>(&mut keys, false);
    stage::<1>(&mut keys, false);
    stage::<8>(&mut keys, true);
    stage::<4>(&mut keys, false);
    stage::<2>(&mut keys, false);
    stage::<1>(&mut keys, false);
    // The final merge needs only the smallest element of the upper half.
    let m = (0..16).map(|i| keys[i].max(keys[31 - i])).min().unwrap();
    f32::from_bits(flip_negative(m) as u32)
}

fn sigma_step() -> f32 {
    CHANNEL_WEIGHT[3] / adjusted_quant(QUANT_ADJUST)
}

fn quantized_y(level: i32) -> f32 {
    let exponent = level as f32 / Y_LEVELS_PER_OCTAVE;
    let scale = if (-126.0..=127.0).contains(&exponent) {
        fast_exp2(exponent)
    } else {
        exponent.exp2()
    };
    Y0 * scale
}

fn template_params(key: TemplateKey) -> ([f32; 3], f32) {
    let (n, level, xc, bc) = key;
    let y = quantized_y(level) * n.signum() as f32;
    let x = y * xc as f32 * X_RATIO_STEP;
    let b = y * (1.0 + bc as f32 * B_RATIO_STEP);
    ([x, y, b], n.abs() as f32 * sigma_step())
}

pub(crate) fn is_dot(sp: &QuantizedSpline) -> bool {
    sp.points.len() == 1
}

/// Render reach, the spline renderer's rule.
pub(crate) fn dot_reach(color: [f32; 3], sigma: f32) -> f32 {
    let max_color = color.iter().fold(0.01f32, |m, c| m.max(c.abs()));
    (-2.0 * sigma * sigma * (LN_RENDER_CUTOFF - dirty_log2f(max_color) * std::f32::consts::LN_2))
        .sqrt()
}

pub(crate) fn template_key(sp: &QuantizedSpline) -> TemplateKey {
    (sp.dct[3][0], sp.dct[1][0], sp.dct[0][0], sp.dct[2][0])
}

struct FitKernel {
    weights: Vec<f32>,
    energy: f32,
}

type FitKernelKey = (i32, isize, i32, i32, Option<(i32, i32)>);

// A rounded centroid usually falls in the 3x3 neighborhood of the peak.
// Index the common 9x9 kernels directly. The fallback is also local to one
// band and preserves origin-dependent rounding beyond 2^24.
#[derive(Default)]
struct FitKernels {
    full: [[Option<FitKernel>; MAX_FIT_WIDTH]; 9],
    other: HashMap<FitKernelKey, FitKernel>,
}

// Keep the template keys and compactness decisions until the density and
// shared colors are known.
// Each full spline would otherwise allocate a point and 128 coefficients.
#[derive(Default)]
struct DotFit {
    center: Point<i32>,
    widths: [(TemplateKey, bool); FIT_WIDTHS],
    len: usize,
}

impl DotFit {
    fn widths(&self) -> &[(TemplateKey, bool)] {
        &self.widths[..self.len]
    }

    fn bright(&self) -> bool {
        let ((n, ..), _) = self.widths[0];
        n > 0
    }
}

/// Fit the sigma lattice widths around `n0` by projecting the Y contrast.
#[allow(clippy::too_many_arguments)]
fn dot_alts(
    kernels: &SplinesContext,
    cx: f32,
    cy: f32,
    n0: i32,
    luma: &[f32],
    chroma: &mut [[f32; FIT_AREA]; 2],
    init_chroma: impl FnOnce(&mut [[f32; FIT_AREA]; 2]),
    x: i32,
    y: i32,
    r: isize,
    polarity: f32,
    min_explained: f32,
    cache: &mut FitKernels,
) -> DotFit {
    let side = (2 * r + 1) as usize;
    let (px, py) = (cx.round() as i32, cy.round() as i32);
    let mut fit = DotFit {
        center: Point::new(px, py),
        ..DotFit::default()
    };
    let energy: f32 = luma.iter().map(|v| v * v).sum();
    let mut init_chroma = Some(init_chroma);
    // Nearby stars and background texture inflate the second moment.
    // Include narrower cores while retaining the original upper width.
    let widest = n0 + 1;
    let narrowest = (widest + 1 - FIT_WIDTHS as i32).max(1);
    let origin = ((x as i64).abs() + r as i64 >= 1 << 24 || (y as i64).abs() + r as i64 >= 1 << 24)
        .then_some((x, y));
    let (dx, dy) = (x - px, y - py);
    let mut full = (origin.is_none() && r == RING && dx.abs() <= 1 && dy.abs() <= 1)
        .then(|| &mut cache.full[((dy + 1) * 3 + dx + 1) as usize]);
    for n in narrowest..=widest {
        let build = || {
            let sigma = n as f32 * sigma_step();
            let mut row = BlobWeightRow {
                center: px as f32,
                step: 1.0,
                dy: 0.0,
                inv_sigma: 1.0 / sigma,
                amp: 0.25 * sigma,
            };
            let mut weights = vec![0f32; side * side];
            for (dy, out) in (-r..=r).zip(weights.chunks_exact_mut(side)) {
                row.dy = (y as isize + dy) as f32 - py as f32;
                (kernels.blob_weight_row)(row, x - r as i32, out);
            }
            let energy = weights.iter().map(|v| v * v).sum();
            FitKernel { weights, energy }
        };
        let kernel = if let Some(row) = &mut full {
            row[n as usize - 1].get_or_insert_with(build)
        } else {
            cache
                .other
                .entry((n, r, dx, dy, origin))
                .or_insert_with(build)
        };
        let ff = kernel.energy;
        if ff <= 0.0 {
            continue;
        }
        let proj = |t: &[f32]| {
            t.iter()
                .zip(&kernel.weights)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                / ff
        };
        let cyv = proj(luma);
        // Reject edges and texture before paying for chroma and template RD.
        let explained = cyv * cyv * ff;
        if explained < min_explained * energy {
            continue;
        }
        if cyv * polarity < Y0 {
            continue;
        }
        if let Some(init) = init_chroma.take() {
            init(chroma);
        }
        let [x, b] = &*chroma;
        let (cxv, cbv) = (proj(&x[..side * side]), proj(&b[..side * side]));
        let level = (Y_LEVELS_PER_OCTAVE * dirty_log2f(cyv.abs() / Y0)).round() as i32;
        let yq = quantized_y(level) * polarity;
        let xc = (cxv / yq / X_RATIO_STEP)
            .round()
            .clamp(-MAX_RATIO_STEPS, MAX_RATIO_STEPS) as i32;
        let bc = ((cbv / yq - 1.0) / B_RATIO_STEP)
            .round()
            .clamp(-MAX_RATIO_STEPS, MAX_RATIO_STEPS) as i32;
        let key = (n * polarity as i32, level, xc, bc);
        fit.widths[fit.len] = (key, explained / energy >= MIN_EXPLAINED);
        fit.len += 1;
    }
    fit
}

pub(super) fn dense(count: usize, w: usize, h: usize) -> bool {
    count as f32 * 1e6 >= STAR_FIELD_DENSITY * (w * h) as f32
}

/// Isolated extrema of the signed Y top-hat, strongest contrast first.
pub(super) fn dot_candidates(
    kernels: &SplinesContext,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    xyb: &Image3F,
) -> Vec<DotCandidate> {
    let (w, h) = (xyb.xsize(), xyb.ysize());
    if w <= 2 * BORDER || h <= 2 * BORDER {
        return Vec::new();
    }
    // Fit while the worker still has the source band in cache. Only
    // successful fits and their contrast keys survive the band.
    let mut fitted = map_peak_bands(kernels, pool, scratch, xyb, |peaks| {
        fit_peaks(kernels, xyb, peaks)
    });
    // Star fields keep loosely fitted bright dots: neighbors and nebulae
    // share a star's fit window. Elsewhere, such dots are non-Gaussian blobs
    // the block model over-prices, and only compact fits compete.
    let compact_bright = fitted
        .iter()
        .filter(|(_, fit)| fit.bright() && fit.widths().iter().any(|&(_, compact)| compact))
        .count();
    if !dense(compact_bright, w, h) {
        fitted.retain_mut(|(_, fit)| {
            if fit.bright() {
                let mut kept = 0;
                for i in 0..fit.len {
                    if fit.widths[i].1 {
                        fit.widths[kept] = fit.widths[i];
                        kept += 1;
                    }
                }
                fit.len = kept;
            }
            fit.len > 0
        });
    }
    // Bands are collected in raster order. Sorting by descending contrast
    // and fit index therefore preserves the original peak tie-break.
    let mut order: Vec<_> = fitted
        .iter()
        .enumerate()
        .map(|(i, &(strength, _))| (!strength, i))
        .collect();
    order.sort_unstable();
    finish_alts(pool, scratch, &fitted, &order, w, h)
}

pub(crate) type DotContrastFn = fn(&[f32], usize, &mut [f32], usize, f32, [f32; 2]);

/// Pair the source rows of a square patch with its packed destination rows.
pub(crate) fn contrast_patch_rows<'a>(
    src: &'a [f32],
    stride: usize,
    dst: &'a mut [f32],
    side: usize,
) -> impl Iterator<Item = (&'a [f32], &'a mut [f32])> {
    assert!((1..=2 * RING as usize + 1).contains(&side) && side % 2 == 1);
    assert!(stride >= side);
    let src = &src[..(side - 1) * stride + side];
    let dst = &mut dst[..side * side];
    // The last source row only needs to contain the patch width.
    src.chunks(stride)
        .map(move |row| &row[..side])
        .zip(dst.chunks_exact_mut(side))
}

pub(super) fn dot_contrast_scalar(
    src: &[f32],
    stride: usize,
    dst: &mut [f32],
    side: usize,
    bg: f32,
    [sx, sy]: [f32; 2],
) {
    let r = (side / 2) as i32;
    for (y, (src, dst)) in contrast_patch_rows(src, stride, dst, side).enumerate() {
        let vertical = sy * (y as i32 - r) as f32;
        for (x, (&pixel, value)) in src.iter().zip(dst).enumerate() {
            *value = pixel - bg - sx * (x as i32 - r) as f32 - vertical;
        }
    }
}

/// Fits dot alternatives to `peaks`, skipping peaks in busy surroundings.
/// Returns the absolute peak strength bits and fit for each surviving peak.
fn fit_peaks(
    kernels: &SplinesContext,
    xyb: &Image3F,
    peaks: &[(f32, usize, usize)],
) -> Vec<(u32, DotFit)> {
    let mut out = Vec::new();
    let mut ring = [0.0; 8 * RING as usize];
    let mut cache = FitKernels::default();
    let mut luma = [0.0; FIT_AREA];
    let mut chroma = [[0.0; FIT_AREA]; 2];
    let fill_contrast = kernels.dot_contrast;
    let stride = xyb.xsize();
    for &(peak, x, y) in peaks {
        let polarity = peak.signum();
        let (xi, yi) = (x as isize, y as isize);
        let px = |c: usize, dx: isize, dy: isize| {
            xyb.plane_row(c, (yi + dy) as usize)[(xi + dx) as usize]
        };
        let background = |c: usize, ring: &mut [f32; 32]| {
            let mut slope = [0f32; 2];
            if polarity < 0.0 {
                // Opposite ring differences estimate the illumination slope
                // robustly; an isolated mark on the ring cannot set the plane.
                let mut gradients = [0f32; (2 * RING + 1) as usize];
                for (i, k) in (-RING..=RING).enumerate() {
                    gradients[i] = (px(c, RING, k) - px(c, -RING, k)) / (2 * RING) as f32;
                }
                slope[0] = gradient_median(gradients);
                for (i, k) in (-RING..=RING).enumerate() {
                    gradients[i] = (px(c, k, RING) - px(c, k, -RING)) / (2 * RING) as f32;
                }
                slope[1] = gradient_median(gradients);
            }
            let detrended =
                |dx: isize, dy: isize| px(c, dx, dy) - slope[0] * dx as f32 - slope[1] * dy as f32;
            for (i, k) in (-RING..=RING).enumerate() {
                ring[i] = detrended(k, -RING);
                ring[9 + i] = detrended(k, RING);
            }
            for (i, k) in (1 - RING..RING).enumerate() {
                ring[18 + i] = detrended(-RING, k);
                ring[25 + i] = detrended(RING, k);
            }
            (ring_median(ring), slope)
        };
        let luma_bg = background(1, &mut ring);
        // The scaled median absolute deviation passes exactly when more than
        // half of the ring's deviations pass.
        let passing = ring
            .iter()
            .filter(|&&v| peak.abs() >= MIN_ISOLATION * ((v - luma_bg.0).abs() * 1.4826 + 1e-4))
            .count();
        if passing <= ring.len() / 2 {
            continue;
        }
        let contrast = |c: usize, (bg, slope): (f32, [f32; 2]), dx: isize, dy: isize| {
            px(c, dx, dy) - bg - slope[0] * dx as f32 - slope[1] * dy as f32
        };
        // Centroid and spread of the Y contrast.
        let (mut sw, mut sx, mut sy) = (0f32, 0f32, 0f32);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let v = (polarity * contrast(1, luma_bg, dx, dy)).max(0.0);
                sw += v;
                sx += v * dx as f32;
                sy += v * dy as f32;
            }
        }
        if sw <= 0.0 {
            continue;
        }
        let (cx, cy) = (x as f32 + sx / sw, y as f32 + sy / sw);
        let (mut vw, mut vr) = (0f32, 0f32);
        for dy in -2..=2 {
            for dx in -2..=2 {
                let v = (polarity * contrast(1, luma_bg, dx, dy)).max(0.0);
                let (rx, ry) = (xi as f32 + dx as f32 - cx, yi as f32 + dy as f32 - cy);
                vw += v;
                vr += v * (rx * rx + ry * ry);
            }
        }
        let var = (vr / vw.max(1e-9) * 0.5 - 1.0 / 12.0).max(0.04);
        let n0 = (var.sqrt() / sigma_step())
            .round()
            .clamp(1.0, (MAX_FIT_WIDTH - 1) as f32) as i32;
        let r = ((3.0 * (n0 + 1) as f32 * sigma_step() + 1.5).ceil() as isize).min(RING);
        let side = (2 * r + 1) as usize;
        let start = (y - r as usize) * stride + x - r as usize;
        let target = |c, (bg, slope), values: &mut [f32; FIT_AREA]| {
            fill_contrast(&xyb.plane_data(c)[start..], stride, values, side, bg, slope);
        };
        target(1, luma_bg, &mut luma);
        let fit = dot_alts(
            kernels,
            cx,
            cy,
            n0,
            &luma[..side * side],
            &mut chroma,
            |chroma| {
                for (c, values) in [0, 2].into_iter().zip(chroma) {
                    target(c, background(c, &mut ring), values);
                }
            },
            x as i32,
            y as i32,
            r,
            polarity,
            if polarity > 0.0 {
                STAR_FIELD_MIN_EXPLAINED
            } else {
                MIN_EXPLAINED
            },
            &mut cache,
        );
        if fit.len > 0 {
            out.push((peak.abs().to_bits(), fit));
        }
    }
    out
}

/// Gray and the most common fitted color are the most likely to be shared.
/// Offer those colors at every fitted width.
fn finish_alts(
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    fitted: &[(u32, DotFit)],
    order: &[(u32, usize)],
    w: usize,
    h: usize,
) -> Vec<DotCandidate> {
    let mut counts = BTreeMap::new();
    let mut totals = [0usize; 2];
    for (_, fit) in fitted {
        totals[usize::from(!fit.bright())] += 1;
        let ((n, _, x, b), _) = fit.widths[fit.len / 2];
        *counts.entry((n < 0, x, b)).or_insert(0usize) += 1;
    }
    // Chroma ratios of dark spots can differ from highlights on the same
    // image. Share each polarity's most common fitted color separately.
    let common: [_; 2] = std::array::from_fn(|dark| {
        counts
            .iter()
            .filter(|&(&(polarity, _, _), _)| polarity == (dark != 0))
            .max_by_key(|&(&(_, x, b), &n)| (n, std::cmp::Reverse((x, b))))
            .map_or((0, 0), |(&(_, x, b), _)| (x, b))
    });
    let expand = totals.map(|count| dense(count, w, h));
    let chunk_size = if pool.num_threads() > 1 { 128 } else { 512 };
    pool.steal_map(scratch, fitted.len().div_ceil(chunk_size), |chunk, _| {
        let mut out = Vec::new();
        for &(_, i) in order[chunk * chunk_size..].iter().take(chunk_size) {
            let fit = &fitted[i].1;
            let polarity = usize::from(!fit.bright());
            let common = common[polarity];
            let shared: &[(i32, i32)] = if common == (0, 0) {
                &[(0, 0)]
            } else {
                &[common, (0, 0)]
            };
            // The least-squares amplitude need not leave the cheapest AC
            // residual. In dense fields also price its two neighbors, but
            // only in colors likely to reuse an atlas entry.
            let offsets: &[i32] = if expand[polarity] { &[0, -1, 1] } else { &[0] };
            let mut alts = Vec::with_capacity(fit.len * (shared.len() * offsets.len() + 1));
            for &((n, level, xc, bc), _) in fit.widths() {
                let mut push = |level, (x, b)| {
                    let (color, sigma) = template_params((n, level, x, b));
                    let r = dot_reach(color, sigma).ceil() as i32;
                    let p = fit.center;
                    if p.x < r || p.y < r || (p.x + r) as usize >= w || (p.y + r) as usize >= h {
                        return;
                    }
                    alts.push((n, level, x, b));
                };
                if !shared.contains(&(xc, bc)) {
                    push(level, (xc, bc));
                }
                for &offset in offsets {
                    for &color in shared {
                        push(level + offset, color);
                    }
                }
            }
            if !alts.is_empty() {
                out.push(DotCandidate {
                    center: fit.center,
                    alts,
                });
            }
        }
        out
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Dot templates on the default LF dequant lattice and their placements.
pub(crate) struct DotPatches {
    /// Y, X, B-Y lattice channels of the atlas.
    pub(crate) atlas: [Vec<i32>; 3],
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(super) references: Vec<PatchReference>,
}

impl DotPatches {
    pub(crate) fn references(&self) -> Vec<PatchReference> {
        self.references.clone()
    }
}

/// The atlas and every rate-distortion trial share the same rounded samples.
/// Store only their nonzero support, with the padded extent for atlas packing.
pub(super) struct DotTemplate {
    pub(super) key: TemplateKey,
    pub(super) radius: i32,
    pub(super) atlas_radius: i32,
    pub(super) side: usize,
    /// Three contiguous planes in a single allocation for each representation.
    pub(super) lattice: Vec<i32>,
    pub(super) xyb: Vec<f32>,
}

impl DotTemplate {
    pub(super) fn new(kernels: &SplinesContext, key: TemplateKey) -> Self {
        let (color, sigma) = template_params(key);
        let reach = dot_reach(color, sigma);
        let atlas_radius = reach.ceil() as i32;
        let side = (2 * atlas_radius + 1) as usize;
        let area = side * side;
        const INLINE_SIDE: usize = 25;
        let mut inline = [0i32; 3 * INLINE_SIDE * INLINE_SIDE];
        let mut inline_weights = [0.0; INLINE_SIDE];
        let mut heap;
        let mut heap_weights;
        let (planes, weights) = if side <= INLINE_SIDE {
            (&mut inline[..3 * area], &mut inline_weights[..side])
        } else {
            heap = vec![0i32; 3 * area];
            heap_weights = vec![0.0; side];
            (&mut heap[..], &mut heap_weights[..])
        };
        let mut weight_row = BlobWeightRow {
            center: 0.0,
            step: 1.0,
            dy: 0.0,
            inv_sigma: 1.0 / sigma,
            amp: 0.25 * sigma,
        };
        let mut radius = 0;
        let (y_plane, xb_planes) = planes.split_at_mut(area);
        let (x_plane, by_plane) = xb_planes.split_at_mut(area);
        for (j, ((y_row, x_row), by_row)) in y_plane
            .chunks_exact_mut(side)
            .zip(x_plane.chunks_exact_mut(side))
            .zip(by_plane.chunks_exact_mut(side))
            .enumerate()
        {
            let dy = j as i32 - atlas_radius;
            weight_row.dy = dy as f32;
            (kernels.blob_weight_row)(weight_row, -atlas_radius, weights);
            for (i, (((y, x), by), &wgt)) in y_row
                .iter_mut()
                .zip(x_row)
                .zip(by_row)
                .zip(&*weights)
                .enumerate()
            {
                let yi = round_i32(color[1] * wgt * 512.0);
                let xi = round_i32(color[0] * wgt * 4096.0);
                let byi = round_i32(color[2] * wgt * 256.0) - yi;
                *y = yi;
                *x = xi;
                *by = byi;
                if yi != 0 || xi != 0 || byi != 0 {
                    let dx = i as i32 - atlas_radius;
                    radius = radius.max(dx.abs().max(dy.abs()));
                }
            }
        }
        let trimmed_side = (2 * radius + 1) as usize;
        let trimmed_area = trimmed_side * trimmed_side;
        let offset = (atlas_radius - radius) as usize;
        let mut lattice = Vec::with_capacity(3 * trimmed_area);
        for plane in planes.chunks_exact(area) {
            for row in plane.chunks_exact(side).skip(offset).take(trimmed_side) {
                lattice.extend_from_slice(&row[offset..][..trimmed_side]);
            }
        }
        const INV_X_SCALE: f32 = 1.0 / 4096.0;
        const INV_Y_SCALE: f32 = 1.0 / 512.0;
        const INV_B_SCALE: f32 = 1.0 / 256.0;
        let (y_plane, xb_planes) = lattice.split_at(trimmed_area);
        let (x_plane, by_plane) = xb_planes.split_at(trimmed_area);
        let mut xyb = Vec::with_capacity(3 * trimmed_area);
        xyb.extend(x_plane.iter().map(|&v| v as f32 * INV_X_SCALE));
        xyb.extend(y_plane.iter().map(|&v| v as f32 * INV_Y_SCALE));
        xyb.extend(
            by_plane
                .iter()
                .zip(y_plane)
                .map(|(&b, &y)| (b + y) as f32 * INV_B_SCALE),
        );
        Self {
            key,
            radius,
            atlas_radius,
            side: trimmed_side,
            lattice,
            xyb,
        }
    }
}

/// Dense template indices follow key order so atlas packing never depends
/// on the order of a hash table or completion of parallel fits.
pub(super) struct DotTemplates {
    pub(super) items: Vec<Arc<DotTemplate>>,
    rows: Vec<usize>,
    indices: Vec<[usize; COLORS]>,
}

impl DotTemplates {
    pub(super) fn new(templates: impl IntoIterator<Item = DotTemplate>) -> Self {
        let items: Vec<_> = templates.into_iter().map(Arc::new).collect();
        debug_assert!(items.windows(2).all(|p| p[0].key < p[1].key));
        // Allocate a color table only for widths and levels actually fitted.
        let mut rows = vec![usize::MAX; KEY_ROWS];
        let mut indices = Vec::new();
        for (i, t) in items.iter().enumerate() {
            if let Some((row, color)) = key_slot(t.key) {
                if rows[row] == usize::MAX {
                    rows[row] = indices.len();
                    indices.push([usize::MAX; COLORS]);
                }
                indices[rows[row]][color] = i;
            }
        }
        Self {
            items,
            rows,
            indices,
        }
    }

    #[inline]
    pub(super) fn index(&self, key: TemplateKey) -> usize {
        if let Some((row, color)) = key_slot(key) {
            self.indices[self.rows[row]][color]
        } else {
            self.items.binary_search_by_key(&key, |t| t.key).unwrap()
        }
    }
}

/// Encoded dot atlas and its matching dictionary, priced without alpha.
#[derive(Clone)]
pub(crate) struct DotEncoding {
    /// Alpha frames repack the original padded layout with a zero alpha plane.
    pub(crate) dots: Vec<Dot>,
    pub(crate) atlas: Arc<crate::bit_writer::BitWriter>,
    pub(crate) dictionary: Arc<crate::bit_writer::BitWriter>,
    pub(crate) references: Vec<PatchReference>,
}

impl std::fmt::Debug for DotEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DotEncoding")
            .field("atlas_bits", &self.atlas.bits_written())
            .field("templates", &self.references.len())
            .finish()
    }
}

/// Groups dots by template and shelf-packs the atlas.
pub(crate) fn build_dot_patches(kernels: &SplinesContext, dots: &[Dot]) -> DotPatches {
    let keys: std::collections::BTreeSet<_> = dots.iter().map(|dot| dot.key).collect();
    let templates = DotTemplates::new(keys.into_iter().map(|key| DotTemplate::new(kernels, key)));
    let groups = group_positions(
        &templates,
        dots.iter()
            .map(|dot| (templates.index(dot.key), dot.center)),
    );
    pack_dot_patches(&templates, &groups, false)
}

/// Sort centers just once. Shifting a whole group by its atlas radius
/// preserves raster order for both the padded and trimmed dictionaries.
pub(super) fn group_positions(
    templates: &DotTemplates,
    dots: impl IntoIterator<Item = (usize, Point<i32>)>,
) -> Vec<Vec<(usize, usize)>> {
    let mut groups = vec![Vec::new(); templates.items.len()];
    for (index, p) in dots {
        groups[index].push((p.x as usize, p.y as usize));
    }
    for positions in &mut groups {
        positions.shared_sort_unstable_by_key(|&(x, y)| (y, x));
    }
    groups
}

pub(super) fn pack_dot_patches(
    templates: &DotTemplates,
    groups: &[Vec<(usize, usize)>],
    trim: bool,
) -> DotPatches {
    let templates: Vec<_> = templates
        .items
        .iter()
        .zip(groups)
        .filter(|(_, positions)| !positions.is_empty())
        .map(|(template, centers)| {
            let radius = if trim {
                template.radius
            } else {
                template.atlas_radius
            } as usize;
            let side = 2 * radius + 1;
            let positions = centers
                .iter()
                .map(|&(x, y)| (x - radius, y - radius))
                .collect();
            (side, template, positions)
        })
        .collect();
    let area: usize = templates.iter().map(|t| t.0 * t.0).sum();
    let max_side = templates.iter().map(|t| t.0).max().unwrap_or(1);
    let width = (((area as f64).sqrt() * 1.5) as usize).clamp(max_side.max(16), 1024);
    let mut slots = Vec::with_capacity(templates.len());
    let (mut ax, mut ay, mut shelf) = (0usize, 0usize, 0usize);
    for t in &templates {
        if ax + t.0 > width {
            ax = 0;
            ay += shelf;
            shelf = 0;
        }
        slots.push((ax, ay));
        ax += t.0;
        shelf = shelf.max(t.0);
    }
    let height = (ay + shelf).max(1);
    let mut atlas = [
        vec![0i32; width * height],
        vec![0i32; width * height],
        vec![0i32; width * height],
    ];
    let mut references = Vec::with_capacity(templates.len());
    for ((side, template, positions), (sx, sy)) in templates.into_iter().zip(slots) {
        let padding = (side - template.side) / 2;
        for (dst, src) in atlas
            .iter_mut()
            .zip(template.lattice.chunks_exact(template.side * template.side))
        {
            for j in 0..template.side {
                dst[(sy + padding + j) * width + sx + padding..][..template.side]
                    .copy_from_slice(&src[j * template.side..][..template.side]);
            }
        }
        references.push(PatchReference {
            atlas_x: sx,
            atlas_y: sy,
            width: side,
            height: side,
            ref_frame: DOT_PATCH_REF_ID,
            alpha_only: false,
            add: true,
            mul: false,
            positions,
        });
    }
    DotPatches {
        atlas,
        width,
        height,
        references,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::splines::dot_morphology::{column_scalar, row_scalar};

    #[test]
    fn contrast_matches_scalar_at_every_patch_width() {
        let contrast = SplinesContext::get().dot_contrast;
        for side in (1..=2 * RING as usize + 1).step_by(2) {
            for stride in [side, side + 3] {
                let src: Vec<_> = (0..(side - 1) * stride + side)
                    .map(|i| (i % 17) as f32 * 0.037 - 0.11)
                    .collect();
                let mut expected = vec![-0.0f32; side * side + 1];
                let mut actual = expected.clone();
                let slope = [0.041, -0.019];
                dot_contrast_scalar(&src, stride, &mut expected, side, 0.17, slope);
                contrast(&src, stride, &mut actual, side, 0.17, slope);
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "side={side}, stride={stride}"
                );
            }
        }
    }

    #[test]
    fn template_key_filter_keeps_every_color_and_outlier() {
        use std::collections::BTreeSet;

        let mut alts = Vec::new();
        for n in [-11, -1, 1, 11] {
            for level in [-1, 0, 30] {
                for x in -4..=4 {
                    for b in -4..=4 {
                        alts.push((n, level, x, b));
                    }
                }
            }
        }
        let common = alts.len();
        alts.extend_from_within(..);
        alts.extend([(12, 1, 0, 0), (1, 31, 0, 0), (1, 2, -5, 5)]);
        let expected: BTreeSet<_> = alts.iter().copied().collect();
        let keys = template_keys(&[DotCandidate {
            center: Point::new(16, 16),
            alts,
        }]);
        assert_eq!(keys.len(), common + 3);
        assert_eq!(keys.into_iter().collect::<BTreeSet<_>>(), expected);
        let templates = DotTemplates::new(
            expected
                .iter()
                .map(|&key| DotTemplate::new(SplinesContext::get(), key)),
        );
        for (i, key) in expected.into_iter().enumerate() {
            assert_eq!(templates.index(key), i);
        }
    }

    #[test]
    fn fitting_cache_preserves_large_coordinate_rounding() {
        let kernels = SplinesContext::get();
        let r = 4isize;
        let side = (2 * r + 1) as usize;
        let mut targets: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
        for dy in -r..=r {
            for dx in -r..=r {
                let value = -0.1 * (-0.5 * (dx * dx + dy * dy) as f32 / 0.81).exp();
                for t in &mut targets {
                    t.push(value);
                }
            }
        }
        assert_eq!(targets[1].len(), side * side);
        let mut cache = FitKernels::default();
        for x in [32, 16_777_216, crate::encode_image::MAX_DIMENSION - 32, 40] {
            let fit = |cache: &mut FitKernels| {
                dot_alts(
                    kernels,
                    x as f32,
                    32.0,
                    4,
                    &targets[1],
                    &mut [[0.0; FIT_AREA]; 2],
                    |[x, b]| {
                        x.copy_from_slice(&targets[0]);
                        b.copy_from_slice(&targets[2]);
                    },
                    x as i32,
                    32,
                    r,
                    -1.0,
                    MIN_EXPLAINED,
                    cache,
                )
                .widths()
                .iter()
                .map(|&(key, _)| key)
                .collect::<Vec<_>>()
            };
            assert_eq!(fit(&mut cache), fit(&mut FitKernels::default()), "x={x}");
        }
    }

    const SIGNALING_NAN: f32 = f32::from_bits(0x7f80_0001);

    #[test]
    fn fixed_medians_match_total_order() {
        let mut state = 12345u32;
        for case in 0..4096 {
            let mut ring = std::array::from_fn(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                match case % 4 {
                    0 => f32::from_bits(state),
                    1 => extrema_sample(state as usize % 19),
                    2 => {
                        if state & 0x8000 != 0 {
                            -0.0
                        } else {
                            0.0
                        }
                    }
                    _ => (i.wrapping_add(case) % 32) as f32,
                }
            });
            let mut gradients = *ring.first_chunk::<9>().unwrap();
            let bg = ring_median(&ring);
            let slope = gradient_median(gradients);
            ring.sort_unstable_by(f32::total_cmp);
            gradients.sort_unstable_by(f32::total_cmp);
            assert_eq!(bg.to_bits(), ring[16].to_bits());
            assert_eq!(slope.to_bits(), gradients[4].to_bits());
        }
    }

    fn extrema_sample(i: usize) -> f32 {
        match i % 19 {
            0 | 4 => SIGNALING_NAN,
            1 | 7 => f32::NAN,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            5 => -0.0,
            6 => 0.0,
            _ => (i * 73 % 97) as f32 - 48.0,
        }
    }

    #[test]
    fn row_extrema_match_scalar_windows_at_borders_and_tails() {
        let selected = SplinesContext::get().dot_row_extrema;
        for w in (0..=40).chain([63, 64, 65, 95, 96, 97]) {
            let finite: Vec<_> = (0..w).map(|i| (i * 73 % 97) as f32 - 48.0).collect();
            let mixed: Vec<_> = (0..w).map(extrema_sample).collect();
            let nan: Vec<_> = (0..w)
                .map(|i| if i % 2 == 0 { SIGNALING_NAN } else { f32::NAN })
                .collect();
            for max in [false, true] {
                let pick = if max { f32::max } else { f32::min };
                let fill = if max {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                };
                for (case, src) in [finite.as_slice(), &mixed, &nan].into_iter().enumerate() {
                    for (kernel, f) in [row_scalar, selected].into_iter().enumerate() {
                        let mut out = vec![f32::NAN; w];
                        f(src, &mut out, max);
                        for (x, &actual) in out.iter().enumerate() {
                            let from = x.saturating_sub(OPEN_RADIUS);
                            let to = (x + OPEN_RADIUS + 1).min(w);
                            let expected = src[from..to].iter().copied().reduce(pick).unwrap();
                            let expected = if x < OPEN_RADIUS || x + OPEN_RADIUS >= w {
                                pick(fill, expected)
                            } else {
                                expected
                            };
                            assert!(
                                actual == expected || (actual.is_nan() && expected.is_nan()),
                                "w={w} x={x} max={max} case={case} kernel={kernel}: {actual} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn column_extrema_match_scalar_windows_in_clipped_bands() {
        let selected = SplinesContext::get().dot_column_extrema;
        for w in (1..=33).chain([63, 64, 65, 127, 128, 129]) {
            for h in [1, 2, 3, 6, 7, 8, 9, 17] {
                let rows: Vec<_> = (0..w * h)
                    .map(|i| {
                        let (y, x) = (i / w, i % w);
                        match x % 17 {
                            0 => SIGNALING_NAN,
                            1 => (x * 73 + y * 37) as f32,
                            _ => extrema_sample(x + y * 73),
                        }
                    })
                    .collect();
                let bands = [0..h, h.saturating_sub(2)..h, h / 2..(h / 2 + 1)];
                for band in bands {
                    let first = band.start.saturating_sub(OPEN_RADIUS);
                    let last = (band.end + OPEN_RADIUS).min(h);
                    let src = &rows[first * w..last * w];
                    for max in [false, true] {
                        let pick = if max { f32::max } else { f32::min };
                        for (kernel, f) in [column_scalar, selected].into_iter().enumerate() {
                            let mut out = vec![f32::NAN; (h + 1) * w];
                            column_extrema(f, src, first, h, w, band.clone(), &mut out, max);
                            assert_eq!(out.len(), band.len() * w);
                            for (i, &actual) in out.iter().enumerate() {
                                let (y, x) = (band.start + i / w, i % w);
                                let expected = (y.saturating_sub(OPEN_RADIUS)
                                    ..(y + OPEN_RADIUS + 1).min(h))
                                    .map(|r| rows[r * w + x])
                                    .reduce(pick)
                                    .unwrap();
                                assert!(
                                    actual == expected || (actual.is_nan() && expected.is_nan()),
                                    "w={w} h={h} x={x} y={y} max={max} band={band:?} kernel={kernel}: {actual} != {expected}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn top_hat_ties_and_polarities_across_bands() {
        let (w, h) = (47, 143);
        let mut image = Image3F::new(w, h);
        for y in 0..h {
            image.plane_row_mut(1, y).fill(0.5);
        }
        // Two adjacent rows straddle the first band boundary. All three
        // plateaus include a tie with an earlier neighbor.
        let y = BORDER + peak_band_rows(h, 4) - 1;
        for row in y..=y + 1 {
            image.plane_row_mut(1, row)[5..7].fill(0.75);
            image.plane_row_mut(1, row)[21..23].fill(0.375);
        }
        image.plane_row_mut(1, y)[41] = 0.25;
        image.plane_row_mut(1, y + 1)[40] = 0.25;
        let peaks = map_peak_bands(
            SplinesContext::get(),
            &ThreadPool::new(4),
            &mut CoderScratch::default(),
            &image,
            |peaks| peaks.to_vec(),
        );
        assert_eq!(peaks, [(0.25, 5, y), (-0.125, 21, y), (-0.25, 41, y)]);
    }

    #[test]
    fn star_field_preserves_widths_and_raster_ties_across_chunks() {
        let (cols, rows) = (41, 32);
        let mut image = Image3F::new(16 * cols, 16 * rows);
        let centers: Vec<_> = (0..cols * rows)
            .map(|i| Point::new((16 * (i % cols) + 8) as i32, (16 * (i / cols) + 8) as i32))
            .collect();
        assert!(centers.len() > 512);
        for center in &centers {
            for dy in -4..=4 {
                for dx in -4..=4 {
                    let d2 = (dx * dx + dy * dy) as f32;
                    let value = 0.15 * (-0.5 * d2 / 0.64).exp();
                    for c in [1, 2] {
                        image.plane_row_mut(c, (center.y + dy) as usize)
                            [(center.x + dx) as usize] = value;
                    }
                }
            }
        }
        let mut expected = None;
        for threads in [1, 4] {
            let candidates = dot_candidates(
                SplinesContext::get(),
                &ThreadPool::new(threads),
                &mut CoderScratch::default(),
                &image,
            );
            assert_eq!(candidates.len(), centers.len());
            for (candidate, center) in candidates.iter().zip(&centers) {
                let keys = &candidate.alts;
                assert_eq!(keys.len(), 4 * 3);
                for group in keys.chunks_exact(3) {
                    let (n, level, x, b) = group[0];
                    assert_eq!(group[1], (n, level - 1, x, b));
                    assert_eq!(group[2], (n, level + 1, x, b));
                }
                assert_eq!(keys, expected.get_or_insert_with(|| keys.clone()));
                assert_eq!(candidate.center, *center);
            }
        }
    }

    #[test]
    fn neighboring_levels_are_shared_and_density_is_per_polarity() {
        // On an 80x80 image, three bright dots pass the density threshold.
        // A lone dark dot still gets only its fitted brightness.
        let fitted: Vec<_> = [(4, 17, 2, 1), (4, 17, 1, 0), (4, 17, 1, 0), (-4, 17, 0, 0)]
            .into_iter()
            .enumerate()
            .map(|(i, key)| {
                let mut fit = DotFit {
                    center: Point::new(10 + 20 * i as i32, 40),
                    len: 1,
                    ..DotFit::default()
                };
                fit.widths[0] = (key, true);
                (i as u32, fit)
            })
            .collect();
        let candidates = finish_alts(
            &ThreadPool::new(1),
            &mut CoderScratch::default(),
            &fitted,
            &[(0, 0), (0, 1), (0, 2), (0, 3)],
            80,
            80,
        );
        assert_eq!(
            candidates[0].alts,
            [
                (4, 17, 2, 1),
                (4, 17, 1, 0),
                (4, 17, 0, 0),
                (4, 16, 1, 0),
                (4, 16, 0, 0),
                (4, 18, 1, 0),
                (4, 18, 0, 0),
            ]
        );
        assert_eq!(candidates[1].alts, candidates[0].alts[1..]);
        assert_eq!(candidates[3].alts, [(-4, 17, 0, 0)]);
    }

    #[test]
    fn compact_candidates_are_symmetric_and_thread_deterministic() {
        let make = |polarity: f32, w: usize| {
            let h = 64;
            let mut image = Image3F::new(w, h);
            for c in 0..3 {
                for y in 0..h {
                    image.plane_row_mut(c, y).fill(0.5);
                }
            }
            for (cx, cy) in [(16, 16), (40, 24), (64, 48)] {
                for y in cy - 4..=cy + 4 {
                    for x in cx - 4..=cx + 4 {
                        let d2 = (x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2);
                        let v = polarity * 0.15 * (-0.5 * d2 / 0.64).exp();
                        for c in [1, 2] {
                            image.plane_row_mut(c, y)[x] += v;
                        }
                    }
                }
            }
            image
        };
        let detect = |image: &Image3F, threads| {
            dot_candidates(
                SplinesContext::get(),
                &ThreadPool::new(threads),
                &mut CoderScratch::default(),
                image,
            )
            .into_iter()
            .flat_map(|c| c.alts.into_iter().map(move |key| (c.center, key)))
            .collect::<Vec<_>>()
        };
        let normalize = |dots: Vec<(Point<i32>, TemplateKey)>| {
            dots.into_iter()
                .map(|(p, (n, y, x, b))| (p, (n.abs(), y, x, b)))
                .collect::<Vec<_>>()
        };
        for w in [128, 80] {
            let mut bright = detect(&make(1.0, w), 1);
            let dark = detect(&make(-1.0, w), 1);
            assert!(!dark.is_empty());
            assert_eq!(bright, detect(&make(1.0, w), 4));
            assert_eq!(dark, detect(&make(-1.0, w), 4));
            assert!(bright.iter().all(|(_, key)| key.0 > 0));
            assert!(dark.iter().all(|(_, key)| key.0 < 0));
            // The narrowest core explains less than 65% of this profile.
            // Only a dense bright field admits it under the looser cutoff.
            let loose = bright.iter().filter(|(_, key)| key.0 == 1).count();
            assert_eq!(loose, if w == 80 { 3 * 3 } else { 0 });
            bright.retain(|(_, key)| key.0 != 1);
            assert_eq!(normalize(bright), normalize(dark));
        }
    }

    #[test]
    fn signed_templates_have_opposite_lattice_pixels_and_equal_support() {
        let kernels = SplinesContext::get();
        for sigma in [1, 4, 10] {
            for level in [3, 10, 17] {
                let bright = DotTemplate::new(kernels, (sigma, level, -3, 2));
                let dark = DotTemplate::new(kernels, (-sigma, level, -3, 2));
                assert_eq!(bright.radius, dark.radius);
                assert_eq!(bright.atlas_radius, dark.atlas_radius);
                assert_eq!(bright.side, dark.side);
                assert_eq!(
                    bright.lattice,
                    dark.lattice.iter().map(|&v| -v).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn quantized_y_matches_exp2_including_extreme_levels() {
        for level in -300..=300 {
            let expected = Y0 * (level as f32 / Y_LEVELS_PER_OCTAVE).exp2();
            assert_eq!(quantized_y(level).to_bits(), expected.to_bits(), "{level}");
        }
    }

    #[test]
    fn atlas_layout_preserves_added_pixels() {
        let kernels = SplinesContext::get();
        let dots: Vec<_> = [(16, 17), (42, 22), (31, 47), (57, 53)]
            .into_iter()
            .enumerate()
            .map(|(i, (x, y))| Dot {
                center: Point::new(x, y),
                key: (5 + (i % 2) as i32, 12, -2, 1),
            })
            .collect();
        let keys: std::collections::BTreeSet<_> = dots.iter().map(|dot| dot.key).collect();
        let templates =
            DotTemplates::new(keys.into_iter().map(|key| DotTemplate::new(kernels, key)));
        let groups = group_positions(
            &templates,
            dots.iter()
                .map(|dot| (templates.index(dot.key), dot.center)),
        );
        let decode = |plan: &DotPatches| {
            let mut pixels = vec![[0i32; 3]; 80 * 80];
            for reference in plan.references() {
                for (x, y) in reference.positions {
                    for j in 0..reference.height {
                        for i in 0..reference.width {
                            let src = (reference.atlas_y + j) * plan.width + reference.atlas_x + i;
                            for c in 0..3 {
                                pixels[(y + j) * 80 + x + i][c] += plan.atlas[c][src];
                            }
                        }
                    }
                }
            }
            pixels
        };
        let expected = decode(&build_dot_patches(kernels, &dots));
        for trim in [false, true] {
            let plan = pack_dot_patches(&templates, &groups, trim);
            assert_eq!(decode(&plan), expected);
        }
    }
}
