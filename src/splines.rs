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

//! JPEG XL splines for the lossy VarDCT path (experimental, opt-in through
//! `EncodeConfig::with_splines`).
//!
//! Thin curvilinear structures are detected on the XYB luma plane, fitted with
//! the format's spline model, judged against the encoder's own rate model and,
//! when they pay, subtracted from the image before VarDCT. The decoder adds
//! them back after gaborish, EPF and patches, so what they carry never meets
//! the DCT quantizer or the smoothing filters.

mod detect;
mod dot_morphology;
pub(crate) mod dots;
mod edge_detect;
mod edge_fit;
pub(crate) mod edge_model;
mod edge_select;
mod extend;
mod filter;
mod fit;
#[cfg(target_arch = "aarch64")]
#[path = "neon/spline_fit.rs"]
mod fit_neon;
mod geometry;
mod lines;
#[cfg(target_arch = "aarch64")]
#[path = "neon/splines.rs"]
mod neon;
mod render;
mod select;
#[cfg(target_arch = "aarch64")]
#[path = "neon/spline_curve.rs"]
mod spline_curve_neon;
mod transform;
mod trig;

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", feature = "avx"),
    all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
))]
pub(crate) use detect::{ALONG_PENALTY, MAX_SUBPIXEL_OFFSET, RidgeRow, ridge_row_scalar};
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", feature = "avx"),
    all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
))]
pub(crate) use filter::{FilterBounds, vertical_row_scalar_tail};
pub(crate) use fit::FitScratch;
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", feature = "avx"),
    all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
))]
pub(crate) use geometry::Segments;
#[cfg(any(
    all(target_arch = "aarch64", any(feature = "neon", test)),
    all(target_arch = "x86_64", feature = "avx"),
    all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"),
    all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
))]
pub(crate) use render::Sample;

use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::encoding_context::EncodingContext;
use crate::entropy::{
    Token, optimize_entropy_code_ac, pack_signed, write_ans_tokens, write_entropy_code, write_token,
};
use crate::image::Image3F;
use crate::path_order;
use crate::simd::scaled_add::{AddScaledFn, selected_add_scaled_fn};
use crate::util::fast_hypot;
use std::sync::OnceLock;

pub(crate) type FitRows<const M: usize> = [[f64; fit::MAX_COEFFS]; M];
pub(crate) type FitMatrix = FitRows<{ fit::MAX_COEFFS }>;
pub(crate) type FitTargets = FitRows<3>;
type FitAccumulateFn = fn(&mut FitMatrix, &mut FitTargets, &mut [f64; 3], &[f64], [f32; 3]);
type FitScoreFn = fn(&FitMatrix, &[f64], &[f64]) -> (f64, f64);

/// Spline kernels selected once for the process and shared by every encoder.
pub(crate) struct SplinesContext {
    ridge_row: detect::RidgeRowFn,
    segment_distance: geometry::SegmentDistanceFn,
    #[cfg(test)]
    render_row: render::RenderRowFn,
    render_tile: render::RenderTileFn,
    fill_weights: fn(&render::Sample, usize, usize, usize, &mut [f32]),
    render_cached_tile: render::CachedTileFn,
    continuous_idct: transform::ContinuousIdctFn,
    dot_contrast: dots::DotContrastFn,
    dot_row_extrema: dot_morphology::RowExtremaFn,
    dot_column_extrema: dot_morphology::ColumnExtremaFn,
    /// Fitting and dot templates use fused erf on NEON and AVX2+FMA.
    /// SIMD128 and scalar paths retain separate multiply and add rounding.
    blob_weight_row: fn(BlobWeightRow, i32, &mut [f32]),
    add_scaled_fma_f32: AddScaledFn,
    filter_vertical_row: filter::FilterVerticalRowFn,
    #[cfg(test)]
    fit_add_scaled: fn(&mut [f64], &[f64], f64),
    fit_accumulate: FitAccumulateFn,
    fit_batch: fn(&mut fit::FitSystem, &fit::FitBatch),
    fit_sub_dot: fn(f64, &[f64], &[f64]) -> f64,
    fit_score: FitScoreFn,
    #[cfg(test)]
    cos: fn(f32) -> f32,
    sin_cos: fn(f32) -> (f32, f32),
    atan2: fn(f32, f32) -> f32,
}

impl SplinesContext {
    pub(crate) fn get() -> &'static Self {
        static KERNELS: OnceLock<SplinesContext> = OnceLock::new();
        KERNELS.get_or_init(Self::resolve)
    }

    fn resolve() -> Self {
        let kernels = Self {
            ridge_row: detect::ridge_row_scalar,
            segment_distance: geometry::segment_distance_scalar,
            #[cfg(test)]
            render_row: render::Sample::scalar_row,
            render_tile: render::Sample::scalar_tile,
            fill_weights: render::Sample::fill_weights,
            render_cached_tile: render::Sample::scalar_cached_tile,
            continuous_idct: transform::continuous_idct_scalar,
            dot_contrast: dots::dot_contrast_scalar,
            dot_row_extrema: dot_morphology::row_scalar,
            dot_column_extrema: dot_morphology::column_scalar,
            blob_weight_row: BlobWeightRow::fill_scalar,
            add_scaled_fma_f32: selected_add_scaled_fn(),
            filter_vertical_row: filter::vertical_row_scalar,
            #[cfg(test)]
            fit_add_scaled: fit::add_scaled_scalar,
            fit_accumulate: fit::accumulate_fit_scalar,
            fit_batch: fit::accumulate_batch_scalar,
            fit_sub_dot: fit::sub_dot_scalar,
            fit_score: fit::fit_score_scalar,
            #[cfg(test)]
            cos: trig::cos_scalar,
            sin_cos: trig::sin_cos_scalar,
            atan2: trig::atan2_scalar,
        };

        #[cfg(target_arch = "aarch64")]
        let kernels = Self {
            // SAFETY: NEON is part of the supported AArch64 target baseline.
            ridge_row: |s, derivatives, out| unsafe {
                neon::spline_ridge_row_neon(s, derivatives, out)
            },
            segment_distance: |p, blocks| unsafe { neon::spline_distance_neon(p, blocks) },
            #[cfg(test)]
            render_row: |sample, dy, x, rows, amp| unsafe {
                neon::spline_render_row_neon(sample, dy, x, rows, amp)
            },
            #[cfg(feature = "neon")]
            render_tile: |sample, tx, ty, bounds, pixels, sign| unsafe {
                neon::spline_render_tile_neon(sample, tx, ty, bounds, pixels, sign)
            },
            #[cfg(feature = "neon")]
            fill_weights: |s, x, y, stride, out| unsafe {
                neon::fill_weights(s, x, y, stride, out)
            },
            #[cfg(feature = "neon")]
            render_cached_tile: |s, tx, ty, bounds, pixels, sign, weights| unsafe {
                neon::render_tile(s, tx, ty, bounds, pixels, sign, Some(weights))
            },
            continuous_idct: |dct, t| unsafe { neon::continuous_idct_neon(dct, t) },
            dot_contrast: |src, stride, dst, side, bg, slope| unsafe {
                neon::dot_contrast_neon(src, stride, dst, side, bg, slope)
            },
            #[cfg(feature = "neon")]
            dot_row_extrema: |src, dst, max| unsafe { dot_morphology::neon::row(src, dst, max) },
            #[cfg(feature = "neon")]
            dot_column_extrema: |src, dst, max| unsafe {
                dot_morphology::neon::column(src, dst, max)
            },
            blob_weight_row: |row, x, out| unsafe { neon::blob_weight_row_neon(row, x, out) },
            add_scaled_fma_f32: |dst, src, scale| unsafe {
                crate::simd::neon_add_scaled::add_scaled_fma_neon(dst, src, scale)
            },
            filter_vertical_row: |src, w, bounds, taps, dst| unsafe {
                neon::vertical_row_neon(src, w, bounds, taps, dst)
            },
            #[cfg(test)]
            fit_add_scaled: |dst, src, scale| unsafe { fit_neon::add_scaled_neon(dst, src, scale) },
            fit_accumulate: |ata, atb, btb, row, target| unsafe {
                fit_neon::accumulate_fit_neon(ata, atb, btb, row, target)
            },
            fit_batch: fit::accumulate_batch_neon,
            fit_sub_dot: |acc, left, right| unsafe { fit_neon::sub_dot_neon(acc, left, right) },
            fit_score: |ata, rhs, sol| unsafe { fit_neon::fit_score_neon(ata, rhs, sol) },
            ..kernels
        };

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let avx_fma = std::arch::is_x86_feature_detected!("avx")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let kernels = if avx_fma {
            // SAFETY: these callbacks require AVX and FMA.
            Self {
                #[cfg(test)]
                cos: |x| unsafe { trig::cos_fma(x) },
                sin_cos: |x| unsafe { trig::sin_cos_fma(x) },
                atan2: |y, x| unsafe { trig::atan2_fma(y, x) },
                ..kernels
            }
        } else {
            kernels
        };

        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        let kernels = if std::arch::is_x86_feature_detected!("sse2") {
            Self {
                // SAFETY: SSE2 support was checked above.
                render_tile: |sample, tx, ty, bounds, pixels, sign| unsafe {
                    crate::sse::spline_render_tile_sse2(sample, tx, ty, bounds, pixels, sign)
                },
                dot_row_extrema: |src, dst, max| unsafe { dot_morphology::sse::row(src, dst, max) },
                dot_column_extrema: |src, dst, max| unsafe {
                    dot_morphology::sse::column(src, dst, max)
                },
                ..kernels
            }
        } else {
            kernels
        };

        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        let kernels = if avx2 {
            Self {
                // SAFETY: these kernels only require AVX2.
                #[cfg(test)]
                render_row: |sample, dy, x, rows, amp| unsafe {
                    crate::avx::spline_render_row_avx2(sample, dy, x, rows, amp)
                },
                render_tile: |sample, tx, ty, bounds, pixels, sign| unsafe {
                    crate::avx::spline_render_tile_avx2(sample, tx, ty, bounds, pixels, sign, None)
                },
                fill_weights: |s, x, y, stride, out| unsafe {
                    crate::avx::fill_weights_avx2(s, x, y, stride, out)
                },
                render_cached_tile: |s, tx, ty, bounds, pixels, sign, weights| unsafe {
                    crate::avx::spline_render_tile_avx2(
                        s,
                        tx,
                        ty,
                        bounds,
                        pixels,
                        sign,
                        Some(weights),
                    )
                },
                filter_vertical_row: |src, w, bounds, taps, dst| unsafe {
                    crate::avx::vertical_row_avx2(src, w, bounds, taps, dst)
                },
                dot_contrast: |src, stride, dst, side, bg, slope| unsafe {
                    crate::avx::dot_contrast_avx2(src, stride, dst, side, bg, slope)
                },
                dot_row_extrema: |src, dst, max| unsafe { dot_morphology::avx::row(src, dst, max) },
                dot_column_extrema: |src, dst, max| unsafe {
                    dot_morphology::avx::column(src, dst, max)
                },
                ..kernels
            }
        } else {
            kernels
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if avx_fma && avx2 {
            use crate::avx;
            // SAFETY: these callbacks require AVX2 and FMA.
            return Self {
                ridge_row: |s, derivatives, out| unsafe {
                    avx::spline_ridge_row_avx2(s, derivatives, out)
                },
                segment_distance: |p, blocks| unsafe { avx::spline_distance_avx2(p, blocks) },
                continuous_idct: |dct, t| unsafe { avx::continuous_idct_avx2(dct, t) },
                blob_weight_row: |row, x, out| unsafe { avx::blob_weight_row_avx2(row, x, out) },
                add_scaled_fma_f32: |dst, src, scale| unsafe {
                    crate::simd::avx::add_scaled_fma_avx2(dst, src, scale)
                },
                #[cfg(test)]
                fit_add_scaled: |dst, src, scale| unsafe {
                    avx::add_scaled_f64_avx2(dst, src, scale)
                },
                fit_accumulate: |ata, atb, btb, row, target| unsafe {
                    avx::accumulate_fit_avx2(ata, atb, btb, row, target)
                },
                fit_batch: |system, batch| unsafe { fit::accumulate_batch_avx2(system, batch) },
                fit_sub_dot: |acc, left, right| unsafe { avx::sub_dot_avx2(acc, left, right) },
                fit_score: |ata, rhs, sol| unsafe { avx::fit_score_avx2(ata, rhs, sol) },
                ..kernels
            };
        }

        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                return Self {
                    continuous_idct: |dct, t| unsafe { crate::sse::continuous_idct_sse41(dct, t) },
                    ..kernels
                };
            }
            if std::arch::is_x86_feature_detected!("sse2") {
                return Self {
                    continuous_idct: |dct, t| unsafe { crate::sse::continuous_idct_sse2(dct, t) },
                    ..kernels
                };
            }
        }

        #[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
        let kernels = Self {
            continuous_idct: crate::wasm::continuous_idct_wasm,
            dot_contrast: crate::wasm::dot_contrast_wasm,
            filter_vertical_row: crate::wasm::vertical_row_wasm,
            segment_distance: crate::wasm::spline_distance_wasm,
            ridge_row: crate::wasm::spline_ridge_row_wasm,
            render_tile: |s, tx, ty, bounds, pixels, sign| {
                crate::wasm::spline_render_tile_wasm(s, tx, ty, bounds, pixels, sign, None)
            },
            fill_weights: crate::wasm::fill_weights_wasm,
            render_cached_tile: |s, tx, ty, bounds, pixels, sign, weights| {
                crate::wasm::spline_render_tile_wasm(s, tx, ty, bounds, pixels, sign, Some(weights))
            },
            blob_weight_row: crate::wasm::blob_weight_row_wasm,
            #[cfg(test)]
            fit_add_scaled: crate::wasm::add_scaled_f64_wasm,
            fit_accumulate: |ata, atb, btb, row, target| {
                fit::accumulate_fit_with(
                    ata,
                    atb,
                    btb,
                    row,
                    target,
                    crate::wasm::add_scaled_f64_wasm,
                )
            },
            fit_batch: fit::accumulate_batch_wasm,
            fit_sub_dot: crate::wasm::sub_dot_wasm,
            fit_score: crate::wasm::fit_score_wasm,
            dot_row_extrema: dot_morphology::wasm::row,
            dot_column_extrema: dot_morphology::wasm::column,
            ..kernels
        };
        kernels
    }
}

/// X, Y, B, sigma.
static CHANNEL_WEIGHT: [f32; 4] = [0.0042, 0.075, 0.07, 0.3333];
const Y_TO_X: f32 = 0.0;
const Y_TO_B: f32 = 1.0;

/// Natural log of the Gaussian render cutoff `10^-5`.
/// `ln((1/10)^5) = 5 * ln(1/10) = -5 * ln(10)`.
const LN_RENDER_CUTOFF: f32 = -5.0 * std::f32::consts::LN_10;

/// Frame-global `quantization_adjustment`: the sigma lattice step is
/// `0.3333 / (1 + adjust / 8)`.
pub(crate) const QUANT_ADJUST: i32 = 4;

const CTX_QUANT_ADJUST: u32 = 0;
const CTX_START_POS: u32 = 1;
const CTX_NUM_SPLINES: u32 = 2;
const CTX_NUM_POINTS: u32 = 3;
const CTX_POINTS: u32 = 4;
const CTX_DCT: u32 = 5;
const NUM_SPLINE_CONTEXTS: usize = 6;

const MIN_DIM: usize = 64;
const MAX_DISTANCE: f32 = 16.0;
const PALETTE_LIKE_COLORS: usize = 32;

/// A spline control point or sampled position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Point<T> {
    pub(crate) x: T,
    pub(crate) y: T,
}

impl<T> Point<T> {
    fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

impl Point<i32> {
    fn as_f32(self) -> Point<f32> {
        Point::new(self.x as f32, self.y as f32)
    }
}

/// Prepare ties-away rounding for a truncating float-to-integer cast.
#[inline]
fn biased_for_rounding(value: f32) -> f32 {
    // Adding half would round the float immediately below 0.5 up to 1.0;
    // at 2^23 and above, f32 values are already integral.
    if value.abs() < 0.5 || value.abs() >= 8_388_608.0 {
        value
    } else {
        value + 0.5f32.copysign(value)
    }
}

#[inline]
fn round_i32(value: f32) -> i32 {
    // Baseline x86 lowers round() to a libm call. Other targets can use a
    // native rounding conversion (for example, FCVTAS on AArch64).
    if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
        biased_for_rounding(value) as i32
    } else {
        value.round() as i32
    }
}

#[inline]
fn round_isize(value: f32) -> isize {
    biased_for_rounding(value) as isize
}

#[derive(Clone, Debug)]
pub(crate) struct QuantizedSpline {
    pub(crate) points: Vec<Point<i32>>,
    /// X, Y, B, sigma.
    pub(crate) dct: [[i32; 32]; 4],
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SplineSet {
    pub(crate) adjust: i32,
    pub(crate) splines: Vec<QuantizedSpline>,
    pub(crate) dot_encoding: Option<dots::DotEncoding>,
}

#[inline]
pub(crate) fn adjusted_quant(adjust: i32) -> f32 {
    if adjust >= 0 {
        1.0 + 0.125 * adjust as f32
    } else {
        1.0 / (1.0 - 0.125 * adjust as f32)
    }
}

#[inline]
pub(crate) fn fast_erf(x: f32) -> f32 {
    let a = x.abs();
    let d1 = a * 7.77394369e-02 + 2.05260015e-04;
    let d2 = d1 * a + 2.32120216e-01;
    let d3 = d2 * a + 2.77820801e-01;
    let d4 = d3 * a + 1.0;
    let d5 = d4 * d4;
    let inv = 1.0 / d5;
    let r = 1.0 - inv * inv;
    if x <= 0.0 { -r } else { r }
}

pub(crate) const SPAN_STEPS: [f32; 16] = [
    0.0, 0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.5625, 0.625, 0.6875, 0.75,
    0.8125, 0.875, 0.9375,
];

pub(crate) fn catmull_rom(control: &[Point<f32>]) -> Vec<Point<f32>> {
    catmull_rom_spans(control, 0..control.len() - 1)
}

/// Samples only these spans, retaining the surrounding controls for their tangents.
fn catmull_rom_spans(control: &[Point<f32>], spans: std::ops::Range<usize>) -> Vec<Point<f32>> {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        return catmull_rom_spans_with(
            // SAFETY: AVX2 support was checked above.
            |q, d, t, out| unsafe { crate::avx::sample_span_avx2(q, d, t, out) },
            control,
            spans,
        );
    }
    #[cfg(target_arch = "aarch64")]
    let sample_span = |q: &[Point<f32>; 4], d, t, out: &mut Vec<Point<f32>>| {
        // SAFETY: NEON is part of the supported AArch64 target baseline.
        unsafe { spline_curve_neon::sample_span_neon(q, d, t, out) }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm"))]
    let sample_span = crate::wasm::sample_span_wasm;
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
    )))]
    let sample_span = sample_span_scalar;
    catmull_rom_spans_with(sample_span, control, spans)
}

fn catmull_rom_spans_with(
    sample_span: impl Fn(&[Point<f32>; 4], [f32; 3], [f32; 4], &mut Vec<Point<f32>>),
    control: &[Point<f32>],
    spans: std::ops::Range<usize>,
) -> Vec<Point<f32>> {
    if control.len() == 1 {
        return vec![control[0]];
    }
    let n = control.len();
    // A local edit often samples only a few spans of a much longer
    // spline. Form the two extrapolated endpoints only when needed.
    let extrapolate =
        |a: Point<f32>, b: Point<f32>| Point::new(a.x + (a.x - b.x), a.y + (a.y - b.y));
    let mut out = Vec::with_capacity(spans.len() * SPAN_STEPS.len() + 1);
    let length = |a: Point<f32>, b: Point<f32>| fast_hypot(b.x - a.x, b.y - a.y).sqrt();
    let mut d = [0f32; 3];
    for i in spans.clone() {
        let a = control[i];
        let b = control[i + 1];
        let left = if i == 0 {
            extrapolate(a, b)
        } else {
            control[i - 1]
        };
        let right = if i + 2 == n {
            extrapolate(b, a)
        } else {
            control[i + 2]
        };
        if i == spans.start {
            d[0] = length(left, a);
            d[1] = length(a, b);
        } else {
            d[0] = d[1];
            d[1] = d[2];
        }
        d[2] = length(b, right);
        let mut t = [0f32; 4];
        for k in 0..3 {
            t[k + 1] = t[k] + d[k];
        }
        out.push(a);
        sample_span(&[left, a, b, right], d, t, &mut out);
    }
    out.push(control[spans.end]);
    out
}

#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
    ))
))]
fn sample_span_scalar(q: &[Point<f32>; 4], d: [f32; 3], t: [f32; 4], out: &mut Vec<Point<f32>>) {
    let delta: [Point<f32>; 3] =
        std::array::from_fn(|k| Point::new(q[k + 1].x - q[k].x, q[k + 1].y - q[k].y));
    let adjacent = [d[0] + d[1], d[1] + d[2]];
    for &step in &SPAN_STEPS[1..] {
        let tt = d[0] + step * d[1];
        let f = (tt - t[1]) / d[1];
        let a: [Point<f32>; 3] = std::array::from_fn(|k| {
            let f = if k == 1 { f } else { (tt - t[k]) / d[k] };
            Point::new(q[k].x + f * delta[k].x, q[k].y + f * delta[k].y)
        });
        let b: [Point<f32>; 2] = std::array::from_fn(|k| {
            let f = (tt - t[k]) / adjacent[k];
            Point::new(
                a[k].x + f * (a[k + 1].x - a[k].x),
                a[k].y + f * (a[k + 1].y - a[k].y),
            )
        });
        out.push(Point::new(
            b[0].x + f * (b[1].x - b[0].x),
            b[0].y + f * (b[1].y - b[0].y),
        ));
    }
}

/// One arc sample: position and intensity multiplier.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ArcSample {
    pub(crate) position: Point<f32>,
    pub(crate) multiplier: f32,
}

fn equally_spaced(points: &[Point<f32>]) -> Vec<ArcSample> {
    let mut out = Vec::new();
    let mut current = points[0];
    out.push(ArcSample {
        position: current,
        multiplier: 1.0,
    });
    let mut next = 0usize;
    while next < points.len() {
        let mut previous = current;
        let mut from_prev = 0f32;
        loop {
            if next == points.len() {
                out.push(ArcSample {
                    position: previous,
                    multiplier: from_prev,
                });
                return out;
            }
            let nx = points[next];
            let to_next = fast_hypot(nx.x - previous.x, nx.y - previous.y);
            if from_prev + to_next >= 1.0 {
                let f = (1.0 - from_prev) / to_next;
                current = Point::new(
                    previous.x + f * (nx.x - previous.x),
                    previous.y + f * (nx.y - previous.y),
                );
                out.push(ArcSample {
                    position: current,
                    multiplier: 1.0,
                });
                break;
            }
            from_prev += to_next;
            previous = nx;
            next += 1;
        }
    }
    out
}

/// The decoder's 1 px arc-length samples of the curve through `points`, their
/// intensity multipliers, and the arc length.
pub(crate) fn sample_curve(points: &[Point<i32>]) -> (Vec<ArcSample>, f32) {
    let control: Vec<Point<f32>> = points.iter().map(|&p| p.as_f32()).collect();
    let samples = equally_spaced(&catmull_rom(&control));
    let arc = (samples.len() as f32 - 2.0) + samples.last().unwrap().multiplier;
    (samples, arc)
}

/// Per-unit-color weight of an arc sample with `amp = 0.25 * sigma * mult`.
#[inline]
pub(crate) fn blob_weight(dx: f32, dy: f32, inv_sigma: f32, amp: f32) -> f32 {
    let dist = (dx * dx + dy * dy).sqrt();
    let e = fast_erf((dist * 0.5 + 0.353_553_39) * inv_sigma)
        - fast_erf((dist * 0.5 - 0.353_553_39) * inv_sigma);
    amp * e * e
}

/// A horizontal batch with `dx = (x as f32 - center) * step`.
#[derive(Clone, Copy)]
pub(crate) struct BlobWeightRow {
    pub(crate) center: f32,
    pub(crate) step: f32,
    pub(crate) dy: f32,
    pub(crate) inv_sigma: f32,
    pub(crate) amp: f32,
}

impl BlobWeightRow {
    pub(crate) fn fill_scalar(self, x0: i32, weights: &mut [f32]) {
        for (x, out) in (x0..).zip(weights) {
            let dx = (x as f32 - self.center) * self.step;
            *out = blob_weight(dx, self.dy, self.inv_sigma, self.amp);
        }
    }
}

/// Half-open pixel window `(x0, x1, y0, y1)` of an arc sample with the given reach.
#[inline]
pub(crate) fn blob_window(
    cx: f32,
    cy: f32,
    reach: f32,
    w: usize,
    h: usize,
) -> (usize, usize, usize, usize) {
    let x0 = (round_i32(cx - reach).max(0) as usize).min(w);
    let x1 = (round_i32(cx + reach) as isize + 1).clamp(0, w as isize) as usize;
    let y0 = (round_i32(cy - reach).max(0) as usize).min(h);
    let y1 = (round_i32(cy + reach) as isize + 1).clamp(0, h as isize) as usize;
    (x0, x1, y0, y1)
}

/// Inclusive pixel box `(x0, y0, x1, y1)`.
pub(crate) type PixelBox = (usize, usize, usize, usize);

/// Adds `sign` times the decoder's render of one spline; returns the touched box.
#[cfg(test)]
pub(crate) fn render_spline(
    ctx: &EncodingContext,
    sp: &QuantizedSpline,
    adjust: i32,
    xyb: &mut Image3F,
    sign: f32,
) -> Option<PixelBox> {
    let plan = render::RenderPlan::new(ctx, sp, adjust, xyb.xsize(), xyb.ysize());
    plan.draw(xyb, sign);
    plan.bounds
}

pub(crate) fn spline_tokens(sp: &QuantizedSpline) -> Vec<(u32, u32)> {
    let mut t = vec![(CTX_NUM_POINTS, (sp.points.len() - 1) as u32)];
    let Point {
        x: mut px,
        y: mut py,
    } = sp.points[0];
    let (mut pdx, mut pdy) = (0i32, 0i32);
    for &Point { x, y } in &sp.points[1..] {
        let (dx, dy) = (x - px, y - py);
        t.push((CTX_POINTS, pack_signed(dx - pdx)));
        t.push((CTX_POINTS, pack_signed(dy - pdy)));
        (pdx, pdy, px, py) = (dx, dy, x, y);
    }
    t.extend(
        sp.dct
            .as_flattened()
            .iter()
            .map(|&v| (CTX_DCT, pack_signed(v))),
    );
    t
}

/// Greedy nearest-neighbor chain over the starting points. They are coded as
/// deltas from the previous spline and rendering is additive, so order is free.
fn coding_order(splines: &[QuantizedSpline]) -> Vec<&QuantizedSpline> {
    let mut left: Vec<&QuantizedSpline> = splines.iter().collect();
    let mut order = Vec::with_capacity(left.len());
    let mut at = Point::new(0, 0);
    while !left.is_empty() {
        let (k, _) = left
            .iter()
            .enumerate()
            .min_by_key(|(_, sp)| {
                let (dx, dy) = (sp.points[0].x - at.x, sp.points[0].y - at.y);
                let bits = |v: i32| (1 + v.unsigned_abs()).ilog2();
                (bits(dx) + bits(dy), dx.abs() + dy.abs())
            })
            .unwrap();
        let sp = left.swap_remove(k);
        at = sp.points[0];
        order.push(sp);
    }
    order
}

/// Start positions priced as the section codes them (the first absolute, then
/// deltas, all in one context), ordered as the cheapest open path from `chain`.
fn priced_order<'a>(chain: &[&'a QuantizedSpline]) -> Vec<&'a QuantizedSpline> {
    let points: Vec<path_order::Pos> = chain
        .iter()
        .map(|sp| (sp.points[0].x, sp.points[0].y))
        .collect();
    let given = vec![(0..points.len()).collect()];
    let order = path_order::order_sets(&[points], &[true], given, true, None);
    order[0].iter().map(|&i| chain[i]).collect()
}

fn spline_section_tokens(set: &SplineSet, splines: &[&QuantizedSpline]) -> Vec<Token> {
    let mut tokens = Vec::new();
    tokens.push(Token::new(CTX_NUM_SPLINES, (splines.len() - 1) as u32));
    let (mut lx, mut ly) = (0i32, 0i32);
    for (i, sp) in splines.iter().enumerate() {
        let Point { x, y } = sp.points[0];
        if i == 0 {
            tokens.push(Token::new(CTX_START_POS, x as u32));
            tokens.push(Token::new(CTX_START_POS, y as u32));
        } else {
            tokens.push(Token::new(CTX_START_POS, pack_signed(x - lx)));
            tokens.push(Token::new(CTX_START_POS, pack_signed(y - ly)));
        }
        (lx, ly) = (x, y);
    }
    tokens.push(Token::new(CTX_QUANT_ADJUST, pack_signed(set.adjust)));
    for sp in splines {
        tokens.extend(spline_tokens(sp).into_iter().map(|(c, v)| Token::new(c, v)));
    }
    tokens
}

fn encode_spline_section(tokens: &[Token], scratch: &mut CoderScratch) -> BitWriter {
    let mut w = BitWriter::new();
    let code = optimize_entropy_code_ac(tokens, NUM_SPLINE_CONTEXTS, &mut scratch.huffman_pool);
    let code_ref = code.as_ref();
    w.write(1, 0); // no LZ77
    write_entropy_code(&code_ref, &mut scratch.huffman_pool, &mut w);
    if code_ref.use_prefix_code {
        for &token in tokens {
            write_token(token, &code_ref, &mut w);
        }
    } else {
        write_ans_tokens(
            tokens,
            code_ref.context_map,
            code_ref.ans_symbols,
            code_ref.ans_reverse_maps,
            code_ref.hybrid_uint_configs,
            &mut w,
        );
    }
    w
}

/// LfGlobal spline section (after the patch dictionary, before the DC scales).
pub(crate) fn write_splines(set: &SplineSet, scratch: &mut CoderScratch, w: &mut BitWriter) {
    let chain = coding_order(&set.splines);
    let mut best = encode_spline_section(&spline_section_tokens(set, &chain), scratch);
    let priced = priced_order(&chain);
    if priced
        .iter()
        .zip(&chain)
        .any(|(a, b)| !std::ptr::eq(*a, *b))
    {
        let candidate = encode_spline_section(&spline_section_tokens(set, &priced), scratch);
        if candidate.bits_written() < best.bits_written() {
            best = candidate;
        }
    }
    w.append(&best);
}

/// Add edge detail only after the native transform layout is available.
/// A rejected trial restores the source exactly and returns no replacement set.
pub(crate) use edge_select::{
    DEFAULT_ON_SIDE_COST_MARGIN as DEFAULT_ON_EDGE_SIDE_MARGIN, EdgeView,
    SIDE_COST_MARGIN as EDGE_SIDE_MARGIN, select_edges,
};

/// The decoder adds this luma layer after filtering the VarDCT base. Render
/// sparse 8x8 tiles to avoid allocating a second three-channel image.
pub(crate) fn additive_y(
    ctx: &EncodingContext,
    set: &SplineSet,
    width: usize,
    height: usize,
) -> Vec<f32> {
    let mut layer = vec![0.0; width * height];
    let blocks_w = width.div_ceil(8);
    for spline in &set.splines {
        let plan = render::RenderPlan::new(ctx, spline, set.adjust, width, height).tiled();
        for tile in &plan.tiles {
            let mut pixels = [[0.0; 64]; 3];
            plan.draw_tile(tile, &mut pixels, 1.0);
            let x0 = tile.cell % blocks_w * 8;
            let y0 = tile.cell / blocks_w * 8;
            let n = (width - x0).min(8);
            for y in 0..(height - y0).min(8) {
                for x in 0..n {
                    layer[(y0 + y) * width + x0 + x] += pixels[1][y * 8 + x];
                }
            }
        }
    }
    layer
}

/// Few distinct colors: bilevel / palette art whose hard aliased strokes the
/// spline profile cannot match.
fn palette_like(xyb: &Image3F) -> bool {
    let mut seen: Vec<[i32; 3]> = Vec::with_capacity(PALETTE_LIKE_COLORS + 1);
    for y in (0..xyb.ysize()).step_by(3) {
        let rows = [
            xyb.plane_row(0, y),
            xyb.plane_row(1, y),
            xyb.plane_row(2, y),
        ];
        for ((&x, &y), &b) in rows[0].iter().zip(rows[1]).zip(rows[2]).step_by(3) {
            let key = [
                round_i32(x * 4096.0),
                round_i32(y * 256.0),
                round_i32(b * 256.0),
            ];
            if !seen.contains(&key) {
                seen.push(key);
                if seen.len() > PALETTE_LIKE_COLORS {
                    return false;
                }
            }
        }
    }
    true
}

/// Fitted spline candidates of one image, ready for RD selection.
pub(crate) struct SplineCandidates {
    lines: Vec<fit::Candidate>,
    groups: Vec<fit::LineGroup>,
    dots: Vec<dots::DotCandidate>,
}

impl SplineCandidates {
    /// Whether a candidate line passes through a marked 8x8 block.
    /// A single-point dot has no segments for the tile ordering test.
    pub(crate) fn touches(&self, blocks: &[bool], blocks_w: usize) -> bool {
        self.lines.iter().any(|candidate| {
            candidate.alts.first().is_some_and(|alt| {
                alt.points.array_windows::<2>().any(|[a, b]| {
                    let (a, b) = (a.as_f32(), b.as_f32());
                    let steps = ((b.x - a.x).abs().max((b.y - a.y).abs()) / 4.0).ceil() as usize;
                    (0..=steps).any(|k| {
                        let t = k as f32 / steps.max(1) as f32;
                        let x = (a.x + t * (b.x - a.x)) as usize / 8;
                        let y = (a.y + t * (b.y - a.y)) as usize / 8;
                        blocks.get(y * blocks_w + x).is_some_and(|&v| v)
                    })
                })
            })
        })
    }
}

/// Detects curvilinear structures (splines) and isolated bright/dark dots in
/// `xyb` and fits candidates to them.
pub(crate) fn find_candidates(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    distance: f32,
    xyb: &Image3F,
    quant_field: &[f32],
) -> Option<SplineCandidates> {
    if xyb.xsize() < MIN_DIM || xyb.ysize() < MIN_DIM || distance > MAX_DISTANCE {
        return None;
    }
    if palette_like(xyb) {
        return None;
    }
    let mut candidates = Vec::new();
    let mut groups = Vec::new();
    if ctx.splines {
        let chains = lines::split_corners(detect::detect_chains(ctx, scratch, xyb));
        if !chains.is_empty() {
            let extensions = extend::find_extensions(ctx, scratch, xyb, &chains);
            let long_lines = lines::find_long_lines(ctx.spline_kernels, &chains);
            (candidates, groups) = fit::fit_candidates(
                ctx,
                scratch,
                distance,
                xyb,
                quant_field,
                &chains,
                &extensions,
                &long_lines,
            );
        }
    }
    let dots = if ctx.dots {
        dots::dot_candidates(ctx.spline_kernels, &ctx.thread_pool, scratch, xyb)
    } else {
        Vec::new()
    };
    (!candidates.is_empty() || !dots.is_empty()).then_some(SplineCandidates {
        lines: candidates,
        groups,
        dots,
    })
}

/// RD-selects candidates against `image` and subtracts the accepted splines
/// from it. `quant_field` is the effective AC quant (`scale * q`) per 8x8
/// block; splines touching a `forbidden` block are skipped (patch rectangles:
/// the decoder draws splines on top of the replaced patch pixels).
pub(crate) fn select_splines(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    distance: f32,
    image: &mut Image3F,
    quant_field: &[f32],
    candidates: &SplineCandidates,
    forbidden: Option<&[bool]>,
) -> Option<SplineSet> {
    // Lines first, exactly as without dots: dots see the line residual, and
    // dropping every dot leaves the line-only result untouched.
    let SplineCandidates {
        lines,
        groups,
        dots,
    } = candidates;
    let mut set = if lines.is_empty() {
        None
    } else {
        select::rd_select(
            ctx,
            scratch,
            distance,
            image,
            quant_field,
            lines,
            groups,
            forbidden,
        )
    };
    if !dots.is_empty()
        && let Some(encoding) =
            select::select_dots(ctx, scratch, distance, image, quant_field, dots, forbidden)
    {
        set.get_or_insert_with(|| SplineSet {
            adjust: QUANT_ADJUST,
            ..SplineSet::default()
        })
        .dot_encoding = Some(encoding);
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_scaled_add_kernels_cover_unaligned_rows_and_tails() {
        let ctx = EncodingContext::default();
        let kernels = SplinesContext::get();
        #[cfg(not(all(target_arch = "x86_64", feature = "avx")))]
        let fused = cfg!(target_arch = "aarch64");
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        let fused = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        let scale = 0.91f32;
        let src: [f32; 67] = std::array::from_fn(|i| (i as f32 - 17.0) * 0.071);
        let dst: [f32; 66] = std::array::from_fn(|i| (i as f32 - 23.0) * 0.083);
        for len in 0..=64 {
            for (add, fused) in [(ctx.add_scaled, false), (kernels.add_scaled_fma_f32, fused)] {
                let mut actual = dst;
                let mut expected = dst;
                add(&mut actual[1..1 + len], &src[2..], scale);
                for (out, &value) in expected[1..1 + len].iter_mut().zip(&src[2..]) {
                    *out = if fused {
                        scale.mul_add(value, *out)
                    } else {
                        *out + scale * value
                    };
                }
                assert_eq!(
                    actual.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "len={len}, fused={fused}"
                );
            }
        }
    }

    #[test]
    fn blob_weight_rows_preserve_coordinates_and_tail_values() {
        let fill = SplinesContext::get().blob_weight_row;
        for (x0, center, step) in [
            (-11, 0.0, 1.0),
            (0, 0.0, 1.0 / 32.0),
            (16_777_213, 16_777_219.0, 1.0),
            (
                crate::encode_image::MAX_DIMENSION as i32 - 111,
                (crate::encode_image::MAX_DIMENSION - 128) as f32,
                1.0,
            ),
        ] {
            for inv_sigma in [0.29, 1.4, 4.5] {
                let row = BlobWeightRow {
                    center,
                    step,
                    dy: -0.75,
                    inv_sigma,
                    amp: 0.25 / inv_sigma,
                };
                let mut scalar = [0.0; 32];
                let mut full = [0.0; 32];
                row.fill_scalar(x0, &mut scalar);
                fill(row, x0, &mut full);
                for (i, (&actual, expected)) in full.iter().zip(scalar).enumerate() {
                    // Fused Horner steps can shift either erf result by a few ulps.
                    assert!(
                        (actual - expected).abs() <= 2e-6 * row.amp,
                        "x0={x0}, lane={i}, inv_sigma={inv_sigma}: {actual} vs {expected}"
                    );
                }
                for len in 0..full.len() {
                    let mut partial = [f32::NAN; 32];
                    fill(row, x0, &mut partial[..len]);
                    assert_eq!(partial[..len], full[..len], "x0={x0}, len={len}");
                    assert!(partial[len..].iter().all(|x| x.is_nan()));
                }
            }
        }
    }

    #[test]
    fn candidates_touch_only_the_blocks_they_pass_through() {
        let line = QuantizedSpline {
            points: vec![Point::new(4, 4), Point::new(60, 4)],
            dct: [[0; 32]; 4],
        };
        let candidates = SplineCandidates {
            lines: vec![fit::Candidate {
                alts: vec![line],
                bits_factor: 1.0,
            }],
            groups: Vec::new(),
            dots: vec![dots::DotCandidate {
                center: Point::new(28, 12),
                alts: vec![(3, 14, 0, 0)],
            }],
        };
        // 8 x 2 blocks: the line runs through the whole top row
        let mut blocks = vec![false; 16];
        assert!(!candidates.touches(&blocks, 8));
        blocks[8 + 3] = true;
        assert!(!candidates.touches(&blocks, 8));
        blocks[5] = true;
        assert!(candidates.touches(&blocks, 8));
    }

    #[test]
    fn selected_catmull_rom_matches_scalar_points_and_arc() {
        for control in [
            [
                Point::new(2.0, 7.0),
                Point::new(11.0, 19.0),
                Point::new(25.0, 4.0),
                Point::new(33.0, 18.0),
            ],
            [
                Point::new(16_777_216.0, 16_777_216.0),
                Point::new(16_777_228.0, 16_777_226.0),
                Point::new(16_777_232.0, 16_777_218.0),
                Point::new(16_777_246.0, 16_777_220.0),
            ],
            [
                Point::new(2.0, 7.0),
                Point::new(11.0, 19.0),
                Point::new(11.0, 19.0),
                Point::new(33.0, 18.0),
            ],
        ] {
            let selected = catmull_rom(&control);
            let scalar = catmull_rom_spans_with(sample_span_scalar, &control, 0..3);
            let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            let same_point = |a: Point<f32>, b: Point<f32>| same(a.x, b.x) && same(a.y, b.y);
            assert_eq!(selected.len(), scalar.len());
            assert!(
                selected
                    .iter()
                    .zip(&scalar)
                    .all(|(&a, &b)| same_point(a, b))
            );
            // A local trial starts with a fresh set of knot distances.
            // Include both ends, interior spans and a single-point range.
            for start in 0..control.len() {
                for end in start..control.len() {
                    let part = catmull_rom_spans(&control, start..end);
                    let expected = &selected[start * SPAN_STEPS.len()..=end * SPAN_STEPS.len()];
                    assert_eq!(part.len(), expected.len());
                    assert!(part.iter().zip(expected).all(|(&a, &b)| same_point(a, b)));
                }
            }
            // The arc walker requires positions where adding a one-pixel step can progress.
            if control[0].x < 1e6 {
                let selected = equally_spaced(&selected);
                let scalar = equally_spaced(&scalar);
                assert_eq!(selected.len(), scalar.len());
                assert!(selected.iter().zip(&scalar).all(|(a, b)| {
                    same_point(a.position, b.position) && same(a.multiplier, b.multiplier)
                }));
            }
        }
    }

    #[test]
    fn local_catmull_rom_spans_match_the_full_curve() {
        let control = [
            Point::new(2.0, 7.0),
            Point::new(11.0, 19.0),
            Point::new(25.0, 4.0),
            Point::new(33.0, 18.0),
            Point::new(48.0, 11.0),
            Point::new(63.0, 23.0),
        ];
        let full = catmull_rom(&control);
        for start in 0..control.len() {
            for end in start..control.len() {
                assert_eq!(
                    catmull_rom_spans(&control, start..end),
                    full[start * SPAN_STEPS.len()..=end * SPAN_STEPS.len()],
                    "spans {start}..{end}",
                );
            }
        }
        assert_eq!(catmull_rom(&control[..1]), control[..1]);
    }

    #[test]
    fn signed_coordinates_round_at_half_and_integer_precision_boundaries() {
        for value in [
            0.5f32.next_down(),
            0.5,
            0.5f32.next_up(),
            1.5,
            8_388_607.5,
            8_388_609.0,
            2_147_483_648.0,
            9_223_372_036_854_775_808.0,
            0.0,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NAN,
        ] {
            for value in [value, -value] {
                for value in [value.next_down(), value, value.next_up()] {
                    assert_eq!(round_i32(value), value.round() as i32);
                    assert_eq!(round_isize(value), value.round() as isize);
                }
            }
        }
    }

    #[test]
    fn blob_window_preserves_clipping_and_signed_half_ties() {
        for cx in [-32.0f32, -1.5, -0.5, 0.0, 0.5, 15.5, 31.5, 48.0] {
            for cy in [-16.0f32, -0.5, 0.0, 0.5, 7.5, 15.5, 24.0] {
                for reach in [0.0, 0.5, 1.0, 2.75, 16.0] {
                    let reference = (
                        ((cx - reach).round() as isize).clamp(0, 32) as usize,
                        ((cx + reach).round() as isize + 1).clamp(0, 32) as usize,
                        ((cy - reach).round() as isize).clamp(0, 16) as usize,
                        ((cy + reach).round() as isize + 1).clamp(0, 16) as usize,
                    );
                    assert_eq!(blob_window(cx, cy, reach, 32, 16), reference);
                }
            }
        }
    }
}
