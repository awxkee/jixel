/*
 * // Copyright (c) Radzivon Bartoshyk 5/2026. All rights reserved.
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
#![allow(clippy::excessive_precision)]

use crate::ac_context::{
    fine_block_context, fine_non_zero_context, fine_zero_density_contexts_offset,
    zero_density_context, zero_density_context_8x8,
};
use crate::dc_group_data::{
    AcStrategyImage, DcGroupData, STRATEGY_AFV0, STRATEGY_AFV1, STRATEGY_AFV2, STRATEGY_AFV3,
    STRATEGY_DCT, STRATEGY_DCT2X2, STRATEGY_DCT4X4, STRATEGY_DCT4X8, STRATEGY_DCT8X4,
    STRATEGY_DCT8X16, STRATEGY_DCT8X32, STRATEGY_DCT16X8, STRATEGY_DCT16X16, STRATEGY_DCT16X32,
    STRATEGY_DCT32X8, STRATEGY_DCT32X16, STRATEGY_DCT32X32, STRATEGY_DCT32X64, STRATEGY_DCT64X32,
    STRATEGY_DCT64X64, STRATEGY_IDENTITY,
};
#[cfg(feature = "extraslow")]
use crate::dc_group_data::{STRATEGY_DCT64X128, STRATEGY_DCT128X64, STRATEGY_DCT128X128};
use crate::dct::{DctInput, dc_from_dct8x16, dc_from_dct16x8, dc_from_dct16x16, fmla};
use crate::encoding_context::EncodingContext;
use crate::entropy::{FrozenTokenPrices, Token, pack_signed};
use crate::image::{Image3B, Image3F, Image3S, Rect};
use crate::inflated_cost::Footprint;
use crate::quant_weights::INV_DC_QUANT;
use crate::util::{HeapMatrix, heap_array, round_i32};
use std::sync::OnceLock;

mod trellis;

use trellis::{
    RESTORE_FEW_COLORS_PENALTY, RESTORE_FEW_COLORS_PER_BLOCK, RdoqScratch, RdoqSearch, TrellisTail,
    few_colors, rdoq_block,
};
pub(crate) use trellis::{chroma_rdoq_weight, rdoq_channel_weights, rdoq_lambda};

const K_GROUP_DIM_IN_BLOCKS: usize = 32;

// The 128 family is placed only by ExtraSlow's closed loop. Keep ordinary
// encodes' per-worker buffers sized for the largest enabled transform.
pub(crate) const MAX_BLOCK_COEFFICIENTS: usize = if cfg!(feature = "extraslow") {
    128 * 128
} else {
    64 * 64
};

#[inline]
/// A memo channel's stored levels of the transform at block (`bx`, `lby`).
fn copy_cached_levels(
    m: &AcBlockCache,
    c: usize,
    lby: usize,
    bx: usize,
    cov_x: usize,
    cov_y: usize,
    out: &mut [i32],
) {
    let len = cov_x * 64;
    for j in 0..cov_y {
        let slot = ((lby + j) * m.xsize_blocks + bx) * 64;
        out[j * len..(j + 1) * len].copy_from_slice(&m.quantized[c][slot..slot + len]);
    }
}

pub(crate) fn predict_from_top_and_left(
    row_top: Option<&[u8]>,
    row: &[u8],
    x: usize,
    default_val: u8,
) -> u8 {
    if x == 0 {
        match row_top {
            Some(t) => t[x],
            None => default_val,
        }
    } else if row_top.is_none() {
        row[x - 1]
    } else {
        (row_top.unwrap()[x] as u16 + row[x - 1] as u16).div_ceil(2) as u8
    }
}

/// Number of non-zero coefficients in an 8×8 quantized block, excluding the
/// DC position (k=0). Returns the count for use as nzeros token.
#[inline]
fn num_nonzero_except_dc(block: &[i32; 64]) -> i32 {
    // Include DC in the reduction so it covers whole SIMD vectors.
    count_nonzero(block) - i32::from(block[0] != 0)
}

#[inline]
fn count_nonzero(block: &[i32]) -> i32 {
    block.iter().map(|&v| i32::from(v != 0)).sum()
}

/// The LLF rectangle spans the first cx entries of the first cy rows.
/// Count the full contiguous block, then subtract just those entries.
#[inline]
pub(crate) fn num_nonzero_except_llf(block: &[i32], cx: usize, cy: usize) -> i32 {
    if cx == 1 && cy == 1 {
        return num_nonzero_except_dc(block.first_chunk().unwrap());
    }
    let count = count_nonzero(&block[..cx * cy * 64]);
    subtract_llf(count, block, cx, cy)
}

#[inline]
fn subtract_llf(mut count: i32, block: &[i32], cx: usize, cy: usize) -> i32 {
    let stride = cx * 8;
    for y in 0..cy {
        count -= count_nonzero(&block[y * stride..][..cx]);
    }
    count
}

/// Generalized AC quantization for an `xsize × ysize` (in 8x8 blocks) region.
/// `xsize=1, ysize=1` reproduces the 8×8 path. The block buffer has
/// `xsize*ysize*64` floats in row-major order with row stride `xsize*8`.
///
/// Thresholds mirror libjxl-tiny: per-quadrant in the 8×8 case; biased lower
/// for multi-block; for the 1×N or N×1 case the second half of the columns
/// (or rows for ysize=1, xsize=1 special) uses the second threshold pair.
pub(crate) type QuantizeBlockAcFn = fn(
    block_in: &[f32],
    c: usize,
    qm: &[f32],
    quant: i32,
    scale: f32,
    qm_multiplier: f32,
    distance: f32,
    xsize: usize,
    ysize: usize,
    block_out: &mut [i32],
);

pub(crate) type QuantizeDcFn = fn(input: &[f32], scale: f32, output: &mut [i16]);
pub(crate) type QuantizeDcCflFn =
    fn(input: &[f32], y_quant: &[i16], scale: f32, cfl: f32, output: &mut [i16]);
pub(crate) type QuantizeDcI32Fn = fn(input: &[f32], scale: f32, output: &mut [i32]);
pub(crate) type QuantizeDcCflI32Fn =
    fn(input: &[f32], y_quant: &[i32], scale: f32, cfl: f32, output: &mut [i32]);

#[derive(Clone, Copy)]
pub(crate) struct QuantizeDcMethods {
    pub(crate) quantize: QuantizeDcFn,
    pub(crate) quantize_cfl: QuantizeDcCflFn,
    pub(crate) quantize_i32: QuantizeDcI32Fn,
    pub(crate) quantize_cfl_i32: QuantizeDcCflI32Fn,
}

/// The DC values of one channel's coefficient block, one per covered 8x8
/// block in `iy * cov_x + ix` order. Single-block transforms carry their DC in
/// `coeffs[0]`; larger ones derive it from the lowest frequencies.
pub(crate) fn dc_from_coefficients(
    ctx: &EncodingContext,
    raw_strategy: u8,
    coeffs: &[f32],
    dc: &mut [f32],
) {
    match raw_strategy {
        STRATEGY_DCT
        | STRATEGY_IDENTITY
        | STRATEGY_DCT2X2
        | STRATEGY_DCT4X4
        | STRATEGY_DCT4X8
        | STRATEGY_DCT8X4
        | STRATEGY_AFV0..=STRATEGY_AFV3 => dc[0] = coeffs[0],
        STRATEGY_DCT16X8 => dc_from_dct16x8(
            coeffs.first_chunk::<128>().unwrap(),
            dc.first_chunk_mut::<2>().unwrap(),
        ),
        STRATEGY_DCT8X16 => dc_from_dct8x16(
            coeffs.first_chunk::<128>().unwrap(),
            dc.first_chunk_mut::<2>().unwrap(),
        ),
        // [TL, TR, BL, BR], the [iy][ix] grid.
        STRATEGY_DCT16X16 => dc_from_dct16x16(
            coeffs.first_chunk::<256>().unwrap(),
            dc.first_chunk_mut::<4>().unwrap(),
        ),
        STRATEGY_DCT32X32 => (ctx.dc_from_dct32x32)(
            coeffs.first_chunk::<1024>().unwrap(),
            dc.first_chunk_mut::<16>().unwrap(),
        ),
        STRATEGY_DCT64X64 => (ctx.dc_from_dct64x64)(
            coeffs.first_chunk::<4096>().unwrap(),
            dc.first_chunk_mut::<64>().unwrap(),
        ),
        STRATEGY_DCT64X32 => (ctx.dc_from_dct64x32)(
            coeffs.first_chunk::<2048>().unwrap(),
            dc.first_chunk_mut::<32>().unwrap(),
        ),
        STRATEGY_DCT32X64 => (ctx.dc_from_dct32x64)(
            coeffs.first_chunk::<2048>().unwrap(),
            dc.first_chunk_mut::<32>().unwrap(),
        ),
        // 4 rows x 2 columns (cov_x = 2, cov_y = 4).
        STRATEGY_DCT32X16 => (ctx.dc_from_dct32x16)(
            coeffs.first_chunk::<512>().unwrap(),
            dc.first_chunk_mut::<8>().unwrap(),
        ),
        // 2 rows x 4 columns (cov_x = 4, cov_y = 2).
        STRATEGY_DCT16X32 => (ctx.dc_from_dct16x32)(
            coeffs.first_chunk::<512>().unwrap(),
            dc.first_chunk_mut::<8>().unwrap(),
        ),
        // Four values along the long axis, a 4x1 column or a 1x4 row.
        STRATEGY_DCT32X8 | STRATEGY_DCT8X32 => (ctx.dc_from_dct8x32)(
            coeffs.first_chunk::<256>().unwrap(),
            dc.first_chunk_mut::<4>().unwrap(),
        ),
        #[cfg(feature = "extraslow")]
        STRATEGY_DCT128X128 => (ctx.dc_from_dct128x128)(
            coeffs.first_chunk::<16384>().unwrap(),
            dc.first_chunk_mut::<256>().unwrap(),
        ),
        #[cfg(feature = "extraslow")]
        STRATEGY_DCT128X64 => (ctx.dc_from_dct128x64)(
            coeffs.first_chunk::<8192>().unwrap(),
            dc.first_chunk_mut::<128>().unwrap(),
        ),
        #[cfg(feature = "extraslow")]
        STRATEGY_DCT64X128 => (ctx.dc_from_dct64x128)(
            coeffs.first_chunk::<8192>().unwrap(),
            dc.first_chunk_mut::<128>().unwrap(),
        ),
        _ => unreachable!("invalid raw strategy {raw_strategy}"),
    }
}

/// Wide levels used by DC-step pricing and the plain modular lattice. Keep
/// Rust's ties-away rounding and saturating float-to-integer conversion.
#[allow(dead_code)]
pub(crate) fn quantize_dc_i32_scalar(input: &[f32], scale: f32, output: &mut [i32]) {
    debug_assert_eq!(input.len(), output.len());
    for (&value, target) in input.iter().zip(output) {
        *target = round_i32(value * scale);
    }
}

#[allow(dead_code)]
pub(crate) fn quantize_dc_cfl_i32_scalar(
    input: &[f32],
    y_quant: &[i32],
    scale: f32,
    cfl: f32,
    output: &mut [i32],
) {
    debug_assert_eq!(input.len(), y_quant.len());
    debug_assert_eq!(input.len(), output.len());
    for ((&value, &yq), target) in input.iter().zip(y_quant).zip(output) {
        *target = round_i32(fmla(value, scale, -(yq as f32) * cfl));
    }
}

#[allow(dead_code)]
pub(crate) fn quantize_dc_scalar(input: &[f32], scale: f32, output: &mut [i16]) {
    debug_assert_eq!(input.len(), output.len());
    for (&value, target) in input.iter().zip(output) {
        *target = (value * scale).round() as i16;
    }
}

#[allow(dead_code)]
pub(crate) fn quantize_dc_cfl_scalar(
    input: &[f32],
    y_quant: &[i16],
    scale: f32,
    cfl: f32,
    output: &mut [i16],
) {
    debug_assert_eq!(input.len(), y_quant.len());
    debug_assert_eq!(input.len(), output.len());
    for ((&value, &yq), target) in input.iter().zip(y_quant).zip(output) {
        *target = fmla(value, scale, -(yq as f32) * cfl).round() as i16;
    }
}

static QUANTIZE_DC_METHODS: OnceLock<QuantizeDcMethods> = OnceLock::new();

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm"))]
fn select_quantize_dc_methods() -> QuantizeDcMethods {
    QuantizeDcMethods {
        quantize: crate::wasm::quantize_dc_wasm,
        quantize_cfl: crate::wasm::quantize_dc_cfl_wasm,
        quantize_i32: crate::wasm::quantize_dc_i32_wasm,
        quantize_cfl_i32: crate::wasm::quantize_dc_cfl_i32_wasm,
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
fn select_quantize_dc_methods() -> QuantizeDcMethods {
    QuantizeDcMethods {
        quantize: |input, scale, output| unsafe {
            crate::neon::quantize_dc_neon(input, scale, output)
        },
        quantize_cfl: |input, y_quant, scale, cfl, output| unsafe {
            crate::neon::quantize_dc_cfl_neon(input, y_quant, scale, cfl, output)
        },
        quantize_i32: |input, scale, output| unsafe {
            crate::neon::quantize_dc_i32_neon(input, scale, output)
        },
        quantize_cfl_i32: |input, y_quant, scale, cfl, output| unsafe {
            crate::neon::quantize_dc_cfl_i32_neon(input, y_quant, scale, cfl, output)
        },
    }
}

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm"),
    all(target_arch = "aarch64", feature = "neon")
)))]
fn select_quantize_dc_methods() -> QuantizeDcMethods {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return QuantizeDcMethods {
            quantize: |input, scale, output| unsafe {
                crate::avx::quantize_dc_avx2(input, scale, output)
            },
            quantize_cfl: |input, y_quant, scale, cfl, output| unsafe {
                crate::avx::quantize_dc_cfl_avx2(input, y_quant, scale, cfl, output)
            },
            quantize_i32: |input, scale, output| unsafe {
                crate::avx::quantize_dc_i32_avx2(input, scale, output)
            },
            quantize_cfl_i32: |input, y_quant, scale, cfl, output| unsafe {
                crate::avx::quantize_dc_cfl_i32_avx2(input, y_quant, scale, cfl, output)
            },
        };
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    if is_x86_feature_detected!("sse4.1") {
        return QuantizeDcMethods {
            quantize: |input, scale, output| unsafe {
                crate::sse::quantize_dc_sse41(input, scale, output)
            },
            quantize_cfl: |input, y_quant, scale, cfl, output| unsafe {
                crate::sse::quantize_dc_cfl_sse41(input, y_quant, scale, cfl, output)
            },
            quantize_i32: |input, scale, output| unsafe {
                crate::sse::quantize_dc_i32_sse41(input, scale, output)
            },
            quantize_cfl_i32: |input, y_quant, scale, cfl, output| unsafe {
                crate::sse::quantize_dc_cfl_i32_sse41(input, y_quant, scale, cfl, output)
            },
        };
    }

    QuantizeDcMethods {
        quantize: quantize_dc_scalar,
        quantize_cfl: quantize_dc_cfl_scalar,
        quantize_i32: quantize_dc_i32_scalar,
        quantize_cfl_i32: quantize_dc_cfl_i32_scalar,
    }
}

pub(crate) fn selected_quantize_dc_methods() -> QuantizeDcMethods {
    *QUANTIZE_DC_METHODS.get_or_init(select_quantize_dc_methods)
}

static QUANTIZE_BLOCK_AC_METHOD: OnceLock<QuantizeBlockAcFn> = OnceLock::new();

#[inline]
pub(crate) fn quantize_ac_thresholds(
    c: usize,
    xsize: usize,
    ysize: usize,
    distance: f32,
) -> [f32; 4] {
    quantize_ac_thresholds_scaled(c, xsize, ysize, distance, 1.0)
}

const X_THRESHOLD_EXTRA: f32 = 0.08;
const X_FIRST_THRESHOLD_WINDOW: f32 = 0.5;
static X_DEADZONE_WINDOW: [f32; 4] = [0.5, 0.75, 1.5, 2.0];

#[inline]
fn x_deadzone_window(distance: f32) -> f32 {
    let [a, b, c, d] = X_DEADZONE_WINDOW;
    let up = ((distance - a) / (b - a)).clamp(0.0, 1.0);
    let down = ((d - distance) / (d - c)).clamp(0.0, 1.0);
    up.min(down)
}

/// Quantization zero thresholds for the effective per-channel precision.
/// Frames which already spend bits on finer B precision preserve near-one
/// high-frequency B levels instead of applying the ordinary 0.75 deadzone.
/// This only changes the constants loaded by the existing scalar/SIMD loop.
#[inline]
pub(crate) fn quantize_ac_thresholds_scaled(
    c: usize,
    xsize: usize,
    ysize: usize,
    distance: f32,
    qm_multiplier: f32,
) -> [f32; 4] {
    let mut normal = [0.58f32, 0.635, 0.66, 0.7];
    if c == 0 {
        let w = x_deadzone_window(distance);
        normal[0] += w * (X_FIRST_THRESHOLD_WINDOW - normal[0]);
        for t in &mut normal[1..] {
            *t += (1.0 - w) * X_THRESHOLD_EXTRA;
        }
    }
    if c == 2 {
        let b_hf_threshold = if qm_multiplier > 1.0 { 0.65 } else { 0.75 };
        for t in &mut normal[1..] {
            *t = b_hf_threshold;
        }
    }
    if xsize > 1 || ysize > 1 {
        // The area clamp was never calibrated past 32px
        let delta =
            (0.003_f32 * xsize as f32 * ysize as f32).clamp(0.0, if c > 0 { 0.08 } else { 0.12 });
        for t in &mut normal {
            *t -= delta;
        }
    }
    let high_quality = match c {
        1 => [0.50, 0.51, 0.52, 0.54],
        0 | 2 => normal,
        _ => unreachable!("invalid channel {c}"),
    };
    let t = ((distance - 0.1) / 0.9).clamp(0.0, 1.0);
    std::array::from_fn(|i| high_quality[i] + t * (normal[i] - high_quality[i]))
}

#[inline]
pub(crate) fn quantize_ac_q_scaled(quant: i32, scale: f32, qm_multiplier: f32) -> f32 {
    scale * quant as f32 * qm_multiplier
}

fn select_quantize_block_ac_fn() -> QuantizeBlockAcFn {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm"))]
    {
        crate::wasm::quantize_block_ac_wasm
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        |block_in, c, qm, quant, scale, qm_multiplier, distance, xsize, ysize, block_out| unsafe {
            crate::neon::quantize_block_ac_neon(
                block_in,
                c,
                qm,
                quant,
                scale,
                qm_multiplier,
                distance,
                xsize,
                ysize,
                block_out,
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if is_x86_feature_detected!("avx2") {
            return |block_in,
                    c,
                    qm,
                    quant,
                    scale,
                    qm_multiplier,
                    distance,
                    xsize,
                    ysize,
                    block_out| unsafe {
                crate::avx::quantize_block_ac_avx2(
                    block_in,
                    c,
                    qm,
                    quant,
                    scale,
                    qm_multiplier,
                    distance,
                    xsize,
                    ysize,
                    block_out,
                );
            };
        }
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if is_x86_feature_detected!("sse4.1") {
            return |block_in,
                    c,
                    qm,
                    quant,
                    scale,
                    qm_multiplier,
                    distance,
                    xsize,
                    ysize,
                    block_out| unsafe {
                crate::sse::quantize_block_ac_sse41(
                    block_in,
                    c,
                    qm,
                    quant,
                    scale,
                    qm_multiplier,
                    distance,
                    xsize,
                    ysize,
                    block_out,
                );
            };
        }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm")
    )))]
    {
        quantize_block_ac_scalar
    }
}

#[inline]
pub(crate) fn selected_quantize_block_ac_fn() -> QuantizeBlockAcFn {
    *QUANTIZE_BLOCK_AC_METHOD.get_or_init(select_quantize_block_ac_fn)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_block_ac_scalar(
    block_in: &[f32],
    c: usize,
    qm: &[f32],
    quant: i32,
    scale: f32,
    qm_multiplier: f32,
    distance: f32,
    xsize: usize,
    ysize: usize,
    block_out: &mut [i32],
) {
    let thr = quantize_ac_thresholds_scaled(c, xsize, ysize, distance, qm_multiplier);
    let q_scaled = quantize_ac_q_scaled(quant, scale, qm_multiplier);
    let width = xsize * 8;
    let height = ysize * 8;
    // The quant matrix, input, and output must all be sized for this transform.
    // A mismatch here means the caller selected the wrong matrix for the
    // strategy (e.g. handing the 64-entry DCT8 matrix to a DCT16X8/DCT16X16
    // block). Fail with a clear message rather than an opaque index panic.
    debug_assert_eq!(
        qm.len(),
        width * height,
        "quant matrix size {} != transform size {}x{}={} (wrong matrix for strategy?)",
        qm.len(),
        width,
        height,
        width * height
    );
    debug_assert!(block_in.len() >= width * height, "block_in too small");
    debug_assert!(block_out.len() >= width * height, "block_out too small");
    let n = width * height;
    let qm = &qm[..n];
    let block_in = &block_in[..n];
    let block_out = &mut block_out[..n];
    let half = width / 2;
    for (y, ((qm_row, in_row), out_row)) in qm
        .chunks_exact(width)
        .zip(block_in.chunks_exact(width))
        .zip(block_out.chunks_exact_mut(width))
        .take(height)
        .enumerate()
    {
        let yfix = if y >= height / 2 { 2 } else { 0 };
        let thr_lo = thr[yfix];
        let thr_hi = thr[yfix + 1];
        for (x, ((&qmv, &inv), out)) in qm_row
            .iter()
            .zip(in_row.iter())
            .zip(out_row.iter_mut())
            .enumerate()
        {
            let threshold = if x >= half { thr_hi } else { thr_lo };
            let q = qmv * q_scaled;
            let val = q * inv;
            *out = if val.abs() >= threshold {
                val.round() as i32
            } else {
                0
            };
        }
    }
}

/// libjxl `kDefaultQuantBias` (X, Y, B, numerator): what an `all_default`
/// CustomTransformData signals.
pub(crate) static DEFAULT_QUANT_BIASES: [f32; 4] = [
    1.0 - 0.05465007330715401,
    1.0 - 0.07005449891748593,
    1.0 - 0.049935103337343655,
    0.145,
];

/// The explicit CustomTransformData biases written with a non-default opsin
/// matrix (as f16): X/Y keep the defaults, B's ±1 reconstructs a full step.
pub(crate) static EXPLICIT_QUANT_BIASES: [f32; 4] =
    [1.0 - 0.054_650_075, 1.0 - 0.070_054_5, 1.0, 0.145];

/// The decoder's dequantization of one channel's integer AC levels.
/// Pass only the constants and one pointer through the scoring kernels.
/// The first 16 entries also serve the SIMD dequantization lookups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DequantBias {
    pub(crate) one: f32,
    pub(crate) numerator: f32,
    /// Reconstructed magnitudes including the special levels 0 and 1.
    pub(crate) small_levels: &'static [f32; LEVELS],
}

const LEVELS: usize = 64;
/// One 64-byte NEON lookup or two 8-lane AVX2 permutes.
pub(crate) const SMALL_LEVELS: usize = 16;
const _: () = assert!(SMALL_LEVELS <= LEVELS);

const fn dequant_levels(biases: [f32; 4]) -> [[f32; LEVELS]; 3] {
    let mut tables = [[0.0; LEVELS]; 3];
    let mut c = 0;
    while c < 3 {
        tables[c][1] = biases[c];
        let mut q = 2;
        while q < LEVELS {
            tables[c][q] = q as f32 - biases[3] / q as f32;
            q += 1;
        }
        c += 1;
    }
    tables
}

impl DequantBias {
    pub(crate) const DEFAULT: [DequantBias; 3] = {
        static TABLES: [[f32; LEVELS]; 3] = dequant_levels(DEFAULT_QUANT_BIASES);
        Self::from_tables(DEFAULT_QUANT_BIASES, &TABLES)
    };

    const fn from_tables(biases: [f32; 4], tables: &'static [[f32; LEVELS]; 3]) -> [Self; 3] {
        let mut out = [Self {
            one: biases[0],
            numerator: biases[3],
            small_levels: &tables[0],
        }; 3];
        let mut c = 1;
        while c < 3 {
            out[c].one = biases[c];
            out[c].small_levels = &tables[c];
            c += 1;
        }
        out
    }

    /// Per-channel biases the decoder applies: the defaults, or the explicit
    /// bundle after its f16 round trip.
    pub(crate) fn channels(explicit: bool) -> [DequantBias; 3] {
        if !explicit {
            return Self::DEFAULT;
        }
        static EXPLICIT: std::sync::LazyLock<([f32; 4], [[f32; LEVELS]; 3])> =
            std::sync::LazyLock::new(|| {
                let f16 = |v: f32| crate::util::f16_bits_to_f32(crate::util::f32_to_f16_bits(v));
                let biases = EXPLICIT_QUANT_BIASES.map(f16);
                (biases, dequant_levels(biases))
            });
        Self::from_tables(EXPLICIT.0, &EXPLICIT.1)
    }

    /// [`Self::level`] for a float-valued (but integer) level, as produced by
    /// the encoder-side quantizers before conversion to `i32`.
    #[inline]
    pub(crate) fn level_f32(self, quant: f32) -> f32 {
        let aq = quant.abs();
        if aq < 1.125 {
            if quant == 0.0 {
                0.0
            } else {
                self.one.copysign(quant)
            }
        } else {
            let a = aq as usize;
            if a < LEVELS && a as f32 == aq {
                self.small_levels[a].copysign(quant)
            } else {
                quant - self.numerator / quant
            }
        }
    }

    #[inline]
    pub(crate) fn level(self, quant: i32) -> f32 {
        let a = quant.unsigned_abs();
        let q = quant as f32;
        if (a as usize) < LEVELS {
            self.small_levels[a as usize].copysign(q)
        } else {
            q - self.numerator / q
        }
    }
}

/// Reconstruct the quantized luma coefficients for chroma prediction.
/// The LLF rectangle is cleared separately after reconstruction capture.
type DequantizeYFn = unsafe fn(&[i32], &[f32], DequantBias, f32, &mut [f32]);

fn select_dequantize_y() -> DequantizeYFn {
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        return crate::neon::dequantize_y_neon;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "wasm"))]
    {
        return crate::wasm::dequantize_y_wasm;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return crate::avx::dequantize_y_avx2;
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    if is_x86_feature_detected!("sse4.1") {
        return crate::sse::dequantize_y_sse41;
    }
    #[allow(unreachable_code)]
    dequantize_y_scalar
}

fn dequantize_y_scalar(
    levels: &[i32],
    matrix: &[f32],
    bias: DequantBias,
    inv_qac: f32,
    dst: &mut [f32],
) {
    for (out, (&q, &dq)) in dst.iter_mut().zip(levels.iter().zip(matrix)) {
        *out = bias.level(q) * dq * inv_qac;
    }
}

/// Reconstruction capture: the
/// group-local plane, the pixel row offset of the current stripe in it, and
/// optional pass-0 token start indices for the closed-loop quant field.
pub(crate) type ReconCapture<'a> = (
    &'a mut crate::image::Image3F,
    usize,
    Option<&'a mut Vec<(u16, u16, u32)>>,
);

/// Per-block memo of one AC group for the closed-loop quant field: a block's
/// quantized coefficients, DC levels and reconstruction are a function of its
/// field value and of the nonzero-count contexts predicted from its
/// neighbors, so a re-encode after a one-tile change recomputes only the
/// blocks whose key changed and tokenizes the rest from the memo.
pub(crate) struct AcBlockCache {
    xsize_blocks: usize,
    /// Per channel and first block: the key its stored channel was computed
    /// under. Y: field value and Y nonzero context; X/B: field value, own and
    /// Y contexts (CfL reads the dequantized Y) and the channel's qm scale.
    keys: [Vec<u32>; 3],
    quantized: [Vec<i32>; 3],
    dc: Image3S,
    /// Unquantized DC per cell and channel (the chroma saturation test reads it).
    dc_f: [Vec<f32>; 3],
    recon: Image3F,
    /// Token streams per block and channel (single-pass frames): one arena per
    /// output stream, `spans[(block * 3 + c) * streams + s]` = (start, len),
    /// and the shifted nonzero count for every covered cell and channel.
    tokens: Vec<Vec<Token>>,
    spans: Vec<(u32, u32)>,
    /// Sum of live span lengths per stream, including hidden cells.
    live_tokens: Vec<usize>,
    nz_shift: Vec<[u8; 3]>,
    /// Evaluation counter and, per block cell, the evaluation that last
    /// recomputed it: an evaluation synced at `s` needs the cells with
    /// `cell_gen > s`.
    pub(crate) epoch: u32,
    /// Upper bound on each row's cell generations. A restore can reduce
    /// cell generations, so retaining the old bound remains conservative.
    row_gen: [u32; K_GROUP_DIM_IN_BLOCKS],
    cell_gen: Vec<u32>,
    /// Frozen-price bits of each first block's first stream, per channel.
    bits: Vec<[f32; 3]>,
    /// Per first block and channel, the trellis's last row, keyed by the
    /// memo key it was computed under. A tail is only read while that key is
    /// still the channel's stored key, so restores and invalidations (which
    /// rewrite keys) retire it without being snapshotted.
    tails: Vec<[TrellisTail; 3]>,
    /// During consecutive layout trials the field and scales stay fixed
    /// outside the replaced sites. Store the price for the next visit
    /// to a clean row, including channels just computed on a miss.
    trial_rows: [Option<f64>; K_GROUP_DIM_IN_BLOCKS],
    /// Trial evaluation: a cached channel adds its bits to `trial_bits`
    /// instead of copying its tokens (the group's token streams are partial).
    pub(crate) trial: bool,
    pub(crate) trial_bits: f64,
}

impl AcBlockCache {
    pub(crate) fn new(
        xsize_blocks: usize,
        ysize_blocks: usize,
        xsize: usize,
        ysize: usize,
    ) -> Self {
        let n = xsize_blocks * ysize_blocks;
        Self {
            xsize_blocks,
            keys: std::array::from_fn(|_| vec![u32::MAX; n]),
            quantized: std::array::from_fn(|_| vec![0; n * 64]),
            dc: Image3S::new(xsize_blocks, ysize_blocks),
            dc_f: std::array::from_fn(|_| vec![0.0; n]),
            recon: Image3F::new(xsize, ysize),
            tokens: Vec::new(),
            spans: Vec::new(),
            live_tokens: Vec::new(),
            nz_shift: vec![[0; 3]; n],
            epoch: 0,
            cell_gen: vec![0; n],
            row_gen: [0; K_GROUP_DIM_IN_BLOCKS],
            bits: vec![[f32::NAN; 3]; n],
            tails: vec![[TrellisTail::default(); 3]; n],
            trial_rows: [None; K_GROUP_DIM_IN_BLOCKS],
            trial: false,
            trial_bits: 0.0,
        }
    }

    /// The first pass keeps its context map across evaluations. Raster
    /// order makes both neighbors current, including on partial hits.
    #[inline]
    fn predict(&self, bx: usize, by: usize) -> [u8; 3] {
        let i = by * self.xsize_blocks + bx;
        match (bx, by) {
            (0, 0) => [32; 3],
            (0, _) => self.nz_shift[i - self.xsize_blocks],
            (_, 0) => self.nz_shift[i - 1],
            _ => {
                let left = self.nz_shift[i - 1];
                let top = self.nz_shift[i - self.xsize_blocks];
                std::array::from_fn(|c| (u16::from(left[c]) + u16::from(top[c])).div_ceil(2) as u8)
            }
        }
    }

    /// A change reaches the right neighbor in every covered row and the
    /// top predictors on the following row. Further misses propagate it.
    fn dirty_rows(&mut self, y: usize, h: usize) {
        self.trial_rows[y..(y + h + 1).min(K_GROUP_DIM_IN_BLOCKS)].fill(None);
    }

    #[cfg(feature = "extraslow")]
    /// Forget the blocks of a group-local block region (its transform layout
    /// changed, which the keys do not carry).
    pub(crate) fn invalidate(&mut self, x: usize, y: usize, w: usize, h: usize) {
        self.dirty_rows(y, h);
        for row in y..y + h {
            for key in &mut self.keys {
                key[row * self.xsize_blocks + x..row * self.xsize_blocks + x + w].fill(u32::MAX);
            }
            self.tails[row * self.xsize_blocks + x..row * self.xsize_blocks + x + w]
                .fill([TrellisTail::default(); 3]);
        }
    }

    fn set_span(&mut self, stream: usize, i: usize, span: (u32, u32)) {
        let old = std::mem::replace(&mut self.spans[i], span);
        self.live_tokens[stream] = self.live_tokens[stream] - old.1 as usize + span.1 as usize;
    }

    #[cfg(feature = "extraslow")]
    /// Reclaim superseded token versions between trials, when no snapshot
    /// holds arena offsets. Keep every referenced span, including cells hidden
    /// by a larger transform: restoring a layout can make those cells live again.
    pub(crate) fn compact_tokens(&mut self) {
        let streams = self.tokens.len();
        for (s, arena) in self.tokens.iter_mut().enumerate() {
            let live = self.live_tokens[s];
            // Amortize the copy over at least one whole live set of discarded
            // tokens. Tiny streams do not justify repeated allocations.
            if arena.len() <= live.saturating_mul(2).max(4096) {
                continue;
            }
            let mut compact = Vec::with_capacity(live);
            for (start, len) in self.spans[s..].iter_mut().step_by(streams) {
                let old_start = *start as usize;
                *start = compact.len() as u32;
                compact.extend_from_slice(&arena[old_start..old_start + *len as usize]);
            }
            *arena = compact;
        }
    }

    #[cfg(feature = "extraslow")]
    /// Everything the memo holds for the cells of a group-local block region,
    /// so a trial layout there can be undone without re-encoding. Between the
    /// snapshot and its restore/discard, arenas must stay append-only.
    pub(crate) fn snapshot(&self, x: usize, y: usize, w: usize, h: usize) -> MemoSnapshot {
        let streams = if self.keys[0].is_empty() {
            0
        } else {
            self.spans.len() / (self.keys[0].len() * 3)
        };
        let (pw, ph) = (self.recon.xsize(), self.recon.ysize());
        let pixel_x = (x * 8).min(pw)..((x + w) * 8).min(pw);
        let pixel_y = (y * 8).min(ph)..((y + h) * 8).min(ph);
        let cells = w * h;
        let mut snap = MemoSnapshot {
            rect: (x, y, w, h),
            streams,
            keys: Vec::with_capacity(3 * cells),
            quantized: Vec::with_capacity(3 * cells * 64),
            dc: Vec::with_capacity(3 * cells),
            dc_f: Vec::with_capacity(3 * cells),
            spans: Vec::with_capacity(3 * cells * streams),
            nz_shift: Vec::with_capacity(cells),
            cell_gen: Vec::with_capacity(cells),
            bits: Vec::with_capacity(cells),
            recon: Vec::with_capacity(3 * pixel_x.len() * pixel_y.len()),
        };
        for row in y..y + h {
            let cells = row * self.xsize_blocks + x..row * self.xsize_blocks + x + w;
            for c in 0..3 {
                snap.keys.extend_from_slice(&self.keys[c][cells.clone()]);
                snap.quantized
                    .extend_from_slice(&self.quantized[c][cells.start * 64..cells.end * 64]);
                snap.dc
                    .extend_from_slice(&self.dc.plane_row(c, row)[x..x + w]);
                snap.dc_f.extend_from_slice(&self.dc_f[c][cells.clone()]);
            }
            if streams > 0 {
                snap.spans.extend_from_slice(
                    &self.spans[cells.start * 3 * streams..cells.end * 3 * streams],
                );
            }
            snap.nz_shift
                .extend_from_slice(&self.nz_shift[cells.clone()]);
            snap.cell_gen
                .extend_from_slice(&self.cell_gen[cells.clone()]);
            snap.bits.extend_from_slice(&self.bits[cells]);
        }
        for c in 0..3 {
            for py in pixel_y.clone() {
                snap.recon
                    .extend_from_slice(&self.recon.plane_row(c, py)[pixel_x.clone()]);
            }
        }
        snap
    }

    #[cfg(feature = "extraslow")]
    /// Undo a layout trial for the saved region. The caller must restore
    /// the corresponding pixels and sync point in the trial evaluation too.
    pub(crate) fn restore(&mut self, snap: &MemoSnapshot) {
        let (x, y, w, h) = snap.rect;
        self.dirty_rows(y, h);
        let streams = if self.keys[0].is_empty() {
            0
        } else {
            self.spans.len() / (self.keys[0].len() * 3)
        };
        let (pw, ph) = (self.recon.xsize(), self.recon.ysize());
        let (mut k, mut q, mut sp, mut n) = (0, 0, 0, 0);
        for row in y..y + h {
            let cells = row * self.xsize_blocks + x..row * self.xsize_blocks + x + w;
            // Tails are not snapshotted: the restored levels may predate them.
            self.tails[cells.clone()].fill([TrellisTail::default(); 3]);
            for c in 0..3 {
                self.keys[c][cells.clone()].copy_from_slice(&snap.keys[k..k + w]);
                self.quantized[c][cells.start * 64..cells.end * 64]
                    .copy_from_slice(&snap.quantized[q..q + w * 64]);
                self.dc.plane_row_mut(c, row)[x..x + w].copy_from_slice(&snap.dc[k..k + w]);
                self.dc_f[c][cells.clone()].copy_from_slice(&snap.dc_f[k..k + w]);
                k += w;
                q += w * 64;
            }
            if streams > 0 && streams == snap.streams {
                let len = w * 3 * streams;
                let start = cells.start * 3 * streams;
                for (i, &span) in snap.spans[sp..sp + len].iter().enumerate() {
                    self.set_span(i % streams, start + i, span);
                }
                sp += len;
            } else if streams > 0 {
                // The span table was (re)allocated after the snapshot.
                for key in &mut self.keys {
                    key[cells.clone()].fill(u32::MAX);
                }
            }
            self.nz_shift[cells.clone()].copy_from_slice(&snap.nz_shift[n..n + w]);
            self.bits[cells.clone()].copy_from_slice(&snap.bits[n..n + w]);
            // The caller also rolls back the trial's sync point. Restore
            // each cell's age so later trials only compare unsynced pixels.
            self.cell_gen[cells].copy_from_slice(&snap.cell_gen[n..n + w]);
            n += w;
        }
        let mut r = 0;
        for c in 0..3 {
            for py in (y * 8).min(ph)..((y + h) * 8).min(ph) {
                let row =
                    &mut self.recon.plane_row_mut(c, py)[(x * 8).min(pw)..((x + w) * 8).min(pw)];
                let len = row.len();
                row.copy_from_slice(&snap.recon[r..r + len]);
                r += len;
            }
        }
    }

    /// The memo's reconstruction of the group; the capture target of every
    /// evaluation that uses the memo.
    pub(crate) fn recon_mut(&mut self) -> &mut Image3F {
        &mut self.recon
    }

    #[cfg(feature = "extraslow")]
    /// Copy into `dst` (offset `x0`, `y0`) the cells recomputed after
    /// evaluation `synced` whose pixels differ from it; returns their pixel
    /// bounding box in `dst` coordinates. Cells recomputed to the values
    /// `dst` already holds (a rejected move re-encoded back) are skipped, so
    /// the box covers the change itself and not every cell touched since.
    pub(crate) fn sync_into(
        &self,
        synced: u32,
        dst: &mut Image3F,
        x0: usize,
        y0: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let (mut rx0, mut ry0, mut rx1, mut ry1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        let (w, h) = (self.recon.xsize(), self.recon.ysize());
        for (by, row) in self.cell_gen.chunks(self.xsize_blocks.max(1)).enumerate() {
            if self.row_gen[by] <= synced {
                continue;
            }
            for (bx, &g) in row.iter().enumerate() {
                if g <= synced {
                    continue;
                }
                let (cx0, cy0) = (bx * 8, by * 8);
                let (cx1, cy1) = ((cx0 + 8).min(w), (cy0 + 8).min(h));
                if cx0 >= cx1 || cy0 >= cy1 {
                    continue;
                }
                let differs = (0..3).any(|c| {
                    (cy0..cy1).any(|y| {
                        self.recon.plane_row(c, y)[cx0..cx1]
                            != dst.plane_row(c, y0 + y)[x0 + cx0..x0 + cx1]
                    })
                });
                if !differs {
                    continue;
                }
                for c in 0..3 {
                    for y in cy0..cy1 {
                        dst.plane_row_mut(c, y0 + y)[x0 + cx0..x0 + cx1]
                            .copy_from_slice(&self.recon.plane_row(c, y)[cx0..cx1]);
                    }
                }
                rx0 = rx0.min(x0 + cx0);
                ry0 = ry0.min(y0 + cy0);
                rx1 = rx1.max(x0 + cx1);
                ry1 = ry1.max(y0 + cy1);
            }
        }
        (rx1 > 0).then_some((rx0, ry0, rx1, ry1))
    }
}

#[cfg(feature = "extraslow")]
/// See [`AcBlockCache::snapshot`].
pub(crate) struct MemoSnapshot {
    rect: (usize, usize, usize, usize),
    streams: usize,
    keys: Vec<u32>,
    quantized: Vec<i32>,
    dc: Vec<i16>,
    dc_f: Vec<f32>,
    spans: Vec<(u32, u32)>,
    nz_shift: Vec<[u8; 3]>,
    cell_gen: Vec<u32>,
    bits: Vec<[f32; 3]>,
    recon: Vec<f32>,
}

#[derive(Default)]
struct ReconScratch {
    err: Vec<f32>,
    pix: Vec<f32>,
}

impl ReconScratch {
    fn block(&mut self, size: usize) -> (&mut [f32], &mut [f32]) {
        if self.err.len() < size {
            self.err.resize(size, 0.0);
            self.pix.resize(size, 0.0);
        }
        (&mut self.err[..size], &mut self.pix[..size])
    }
}

/// Add an inverse-transformed error over the visible portion of its footprint.
#[inline]
fn capture_reconstruction(
    source: &crate::image::Plane<f32>,
    target: &mut crate::image::Plane<f32>,
    footprint: Footprint,
    (x, y): (usize, usize),
    error: &[f32],
) {
    let width = footprint
        .width
        .min(source.xsize().saturating_sub(footprint.x))
        .min(target.xsize().saturating_sub(x));
    let height = footprint
        .height
        .min(source.ysize().saturating_sub(footprint.y))
        .min(target.ysize().saturating_sub(y));
    if width == 0 {
        return;
    }
    for (row, delta) in error.chunks_exact(footprint.width).take(height).enumerate() {
        let src = &source.row(footprint.y + row)[footprint.x..footprint.x + width];
        let dst = &mut target.row_mut(y + row)[x..x + width];
        for ((out, &sample), &change) in dst.iter_mut().zip(src).zip(delta) {
            *out = sample + change;
        }
    }
}

#[cfg(feature = "extraslow")]
pub(crate) type PolisherSlot = Option<Box<crate::coef_polish::CoefPolisher>>;
#[cfg(not(feature = "extraslow"))]
pub(crate) type PolisherSlot = Option<Box<()>>;

pub(crate) struct AcGroupScratch {
    /// Study: decoder-feedback coefficient polish, set by the closed loop's
    /// serial polish pass.
    pub(crate) polisher: PolisherSlot,
    coeffs: HeapMatrix<f32, 3, MAX_BLOCK_COEFFICIENTS>,
    quantized: HeapMatrix<i32, 3, MAX_BLOCK_COEFFICIENTS>,
    /// Saved luma coefficients for RDOQ or reconstruction capture.
    source_y: Option<Box<[f32]>>,
    /// Materialized pass coefficients, needed only when the full block cannot be used.
    block: Option<Box<[i32]>>,
    rdoq: Option<RdoqScratch>,
    /// Edge-replicated pixels of a footprint that crosses the image edge.
    gather: Box<[f32; MAX_BLOCK_COEFFICIENTS]>,
    /// Distinct source colors, reused across RDOQ blocks and groups.
    few_color_keys: Vec<u64>,
    /// Y coefficient error and its pixel-domain image for the recon capture.
    recon: Option<Box<ReconScratch>>,
    clip: Option<Box<crate::clip_continuation::ClipScratch>>,
    /// Allocated only for deferred CfL. At most 32 × 8 DCT8 blocks per worker.
    dct8_stripe: Vec<crate::color_correlation::Dct8Block>,
}

impl AcGroupScratch {
    /// The coefficient planes and edge gather buffer, for forward transforms
    /// taken outside the writer.
    pub(crate) fn transform_buffers(
        &mut self,
    ) -> (
        &mut [[f32; MAX_BLOCK_COEFFICIENTS]; 3],
        &mut [f32; MAX_BLOCK_COEFFICIENTS],
    ) {
        (&mut self.coeffs, &mut self.gather)
    }
}

impl Default for AcGroupScratch {
    fn default() -> Self {
        Self {
            polisher: None,
            coeffs: HeapMatrix::new(0.0),
            quantized: HeapMatrix::new(0),
            source_y: None,
            block: None,
            rdoq: None,
            gather: heap_array(0.0),
            few_color_keys: Vec::new(),
            clip: None,
            dct8_stripe: Vec::new(),
            recon: None,
        }
    }
}

/// Unrounded Y and B DC of an AC group.
#[derive(Clone)]
pub(crate) struct SourceDc {
    pub(crate) y: crate::image::Plane<f32>,
    pub(crate) b: crate::image::Plane<f32>,
    pub(crate) x: crate::image::Plane<f32>,
}

/// The part of quantized coefficient `c` that pass `pass` transmits. Each
/// pass sends the remainder rounded toward zero (libjxl's split), so a small
/// coefficient stays zero in the earlier passes instead of landing in every
/// pass with opposite signs; the decoder sums `sent << shift` over passes.
#[inline]
fn pass_coefficient(c: i32, coeff_shifts: &[u32], pass: usize) -> i32 {
    let mut remaining = c;
    let mut sent = 0;
    for &shift in &coeff_shifts[..=pass] {
        sent = remaining.signum() * (remaining.abs() >> shift);
        remaining -= sent << shift;
    }
    sent
}

#[inline]
fn quantize_one_dc_cfl(_ctx: &EncodingContext, input: f32, y: i16, scale: f32, cfl: f32) -> i16 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        fmla(input, scale, -(y as f32) * cfl).round() as i16
    }
    // On x86 the selected kernel determines whether the correction
    // uses a fused multiply-add (AVX2) or separate operations (SSE).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mut dst = [0];
        (_ctx.quantize_dc_cfl)(&[input], &[y], scale, cfl, &mut dst);
        dst[0]
    }
}

#[inline]
fn write_fixed_channel<'a>(
    plan: &crate::ac_context::AcCtxPlan,
    block: &[i32; 64],
    scan: impl FnOnce() -> &'a [u32],
    predicted: u8,
    fine: u32,
    out: &mut Vec<Token>,
) -> u8 {
    let nzeros = num_nonzero_except_dc(block);
    let (count, offset) = plan.token_contexts(u32::from(predicted), fine);
    out.push(Token::new(count, nzeros as u32));
    if nzeros != 0 {
        write_ac_tokens(block, scan(), 1, 0, nzeros, offset, out);
    }
    nzeros as u8
}

/// Stripe-invariant parameters for quantizing the three channels of an
/// 8×8 block together. The SIMD kernels keep reconstructed luma in registers
/// until both chroma residuals have used it.
#[cfg_attr(
    not(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            feature = "sse",
            not(target_feature = "fma")
        )
    )),
    allow(dead_code)
)]
pub(crate) struct Dct8Quantizer<'a> {
    pub(crate) inv: [&'a [f32; 64]; 3],
    pub(crate) matrix: &'a [f32; 64],
    pub(crate) bias: DequantBias,
    pub(crate) thresholds: [[f32; 4]; 3],
    pub(crate) multipliers: [f32; 3],
}

/// Return the AC nonzero counts along with the levels. All 8×8 thresholds
/// are at least half a step, so every lane passing the threshold rounds
/// to a nonzero integer. SIMD kernels can accumulate the keep masks.
type QuantizeDct8Fn =
    unsafe fn(&Dct8Quantizer<'_>, &[[f32; 64]; 3], f32, [f32; 3], &mut [[i32; 64]; 3]) -> [u8; 3];

fn select_quantize_dct8() -> Option<QuantizeDct8Fn> {
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    return Some(crate::neon::quantize_dct8_neon);
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return Some(crate::avx::quantize_dct8_avx2);
    }
    // SSE4.1 uses the unfused scalar CfL path unless FMA is a build feature.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        feature = "sse",
        not(target_feature = "fma")
    ))]
    if is_x86_feature_detected!("sse4.1") {
        return Some(crate::sse::quantize_dct8_sse41);
    }
    #[allow(unreachable_code)]
    None
}

/// Process and tokenize one stripe of an AC group, pushing tokens into `out`.
/// Callers buffer tokens across all AC groups, build an adaptive entropy code
/// from the aggregate distribution, then emit them in `encode_frame`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_ac_group(
    ctx: &EncodingContext,
    scratch: &mut AcGroupScratch,
    opsin: &Image3F,
    opsin_origin: (usize, usize),
    group_brect: Rect,
    scale: f32,
    scale_dc: f32,
    dc_step: [f32; 3],
    distance: f32,
    x_qm_scale: u32,
    dc_data: &DcGroupData,
    ytob_dc: i32,
    quant_dc: &mut Image3S,
    mut source_dc: Option<&mut SourceDc>,
    qorigin_x: usize,
    qorigin_y: usize,
    num_nzeros: &mut [Image3B],
    coeff_shifts: &[u32],
    rdoq_prices: Option<&FrozenTokenPrices>,
    coeff_orders: &crate::coeff_order::CoeffOrders,
    alternative_orders: &[crate::coeff_order::CoeffOrders],
    mut order_stats: Option<&mut crate::coeff_order::OrderStats>,
    measure_chroma_distortion: bool,
    qf_threshold: u32,
    mut recon_y: Option<ReconCapture<'_>>,
    mut memo: Option<&mut AcBlockCache>,
    fixed: Option<&crate::ac_context::AcCtxPlan>,
    mut stripe_slopes: Option<&mut [(i8, i8)]>,
    out: &mut [Vec<Token>],
) -> f32 {
    debug_assert!(fixed.is_none() || memo.is_none());
    let (out, alternative_out) = out.split_at_mut(coeff_shifts.len());
    debug_assert_eq!(alternative_out.len(), alternative_orders.len());
    debug_assert!(alternative_out.is_empty() || coeff_shifts.len() == 1);
    let matrices = ctx.matrices();
    let dequantize_y = select_dequantize_y();
    let xsize_blocks = group_brect.xsize;
    let ysize_blocks = group_brect.ysize;

    let inv_factor = [
        INV_DC_QUANT[0] / dc_step[0] * scale_dc,
        INV_DC_QUANT[1] / dc_step[1] * scale_dc,
        INV_DC_QUANT[2] / dc_step[2] * scale_dc,
    ];
    // `base_correlation_b` (= 1) plus the frame's signaled `ytob_dc / 84`,
    // converted from dequantized XYB into stored-B-DC units. Folded into the
    // quantizer below so the slope costs no extra rounding error.
    let cfl_factor_b = crate::color_correlation::dc_cfl_factor(dc_step, ytob_dc, ctx.cfl_frame());
    let x_qm_mul = 1.25f32.powf(x_qm_scale as f32 - 2.0);

    let nzeros_by0 = group_brect.y0 % K_GROUP_DIM_IN_BLOCKS;
    let mut chroma_distortion = 0.0f32;
    let cfl_factor_x = crate::color_correlation::dc_cfl_factor_x(dc_step, ctx.cfl_base_x());

    // All the big per-block buffers live in the worker scratch: re-creating them
    // per group cost ~130 KB of zeroing. The pass buffer is written over
    // `..size` before it is read, so it can also carry storage across groups.
    let AcGroupScratch {
        polisher,
        coeffs,
        quantized,
        source_y,
        block: pblock,
        rdoq,
        gather,
        few_color_keys,
        recon: recon_scratch,
        clip: clip_scratch,
        dct8_stripe,
    } = scratch;
    if let Some(slopes) = stripe_slopes.as_deref_mut() {
        debug_assert!(memo.is_none());
        crate::color_correlation::fill_cmap_stripe(
            ctx,
            opsin,
            opsin_origin,
            xsize_blocks,
            ysize_blocks,
            distance,
            dct8_stripe,
            slopes,
        );
    }
    #[cfg(not(feature = "extraslow"))]
    let _ = polisher;

    // Each transform overwrites its covered prefix. Keep the DC buffers
    // across blocks so even an 8×8 block only writes one value per plane.
    const MAX_DC: usize = MAX_BLOCK_COEFFICIENTS / 64;
    let mut dc_vals = [[0.0f32; MAX_DC]; 3];
    let mut y_dc_q = [0i16; MAX_DC];
    let mut chroma_dc_q = [0i16; MAX_DC];

    // Reuse this small vector across channels and blocks. Only memo misses
    // need the offsets; ordinary encodes never read them.
    let mut stream_starts = Vec::new();
    let streams = out.len() + alternative_out.len();
    let token_memo = coeff_shifts.len() == 1 && order_stats.is_none();
    // A fixed plan with one natural scan needs no per-channel pass loop,
    // order statistics, alternatives, or cached transform state.
    let simple = fixed.filter(|_| {
        coeff_shifts == [0]
            && coeff_orders.used_mask == 0
            && order_stats.is_none()
            && alternative_out.is_empty()
            && memo.is_none()
    });
    let trial = memo
        .as_deref()
        .is_some_and(|m| m.trial && token_memo && m.spans.len() == m.keys[0].len() * streams * 3);
    if !trial && let Some(m) = memo.as_deref_mut() {
        m.trial_rows.fill(None);
    }
    // UltraFast keeps complete 8×8 transforms from slope fitting. Use
    // the general walk below for progressive passes and reconstruction.
    if let (Some(plan), Some(slopes)) = (simple, stripe_slopes.as_deref())
        && plan.qf_threshold.is_none()
        && rdoq_prices.is_none()
        && recon_y.is_none()
        && !measure_chroma_distortion
    {
        // The slope fit intentionally skips partial blocks. Gather just
        // their replicated borders after the fit, leaving slopes unchanged.
        let full_w = opsin.xsize().saturating_sub(opsin_origin.0) / 8;
        let full_h = opsin.ysize().saturating_sub(opsin_origin.1) / 8;
        if full_w < xsize_blocks || full_h < ysize_blocks {
            for by in 0..ysize_blocks {
                let first = if by < full_h { full_w } else { 0 };
                for bx in first..xsize_blocks {
                    let edge = Footprint::of_strategy(
                        opsin,
                        opsin_origin.0 + bx * 8,
                        opsin_origin.1 + by * 8,
                        STRATEGY_DCT,
                    );
                    for (c, dst) in dct8_stripe[by * xsize_blocks + bx].iter_mut().enumerate() {
                        let (input, stride) = edge.pixels(opsin.plane(c), &mut gather[..]);
                        (ctx.dct8x8)(DctInput::new(input, stride), dst);
                    }
                }
            }
        }
        let mut levels = [[0; 64]; 3];
        let qm = [0, 1, 2].map(|c| matrices.inv_matrix(c));
        let qm_mul = [x_qm_mul, 1.0, ctx.b_qm_mul()];
        let kernel = select_quantize_dct8();
        let quantizer = Dct8Quantizer {
            inv: qm,
            matrix: matrices.matrix(1),
            bias: ctx.dequant_bias(1),
            thresholds: [0, 1, 2]
                .map(|c| quantize_ac_thresholds_scaled(c, 1, 1, distance, qm_mul[c])),
            multipliers: qm_mul,
        };
        let cfl = ctx.cfl_frame();
        // Every block is a DCT8 and the plan has no quantizer split.
        let dct8_fine =
            [0, 1, 2].map(|c| fine_block_context(c, STRATEGY_DCT as u8, false));
        let nz = &mut num_nzeros[0];
        let out = &mut out[0];
        for by in 0..ysize_blocks {
            let lby = group_brect.y0 + by - qorigin_y;
            let qrow = &dc_data.raw_quant_field.row(group_brect.y0 + by)[group_brect.x0..];
            let ny = nzeros_by0 + by;
            for (bx, &q) in qrow[..xsize_blocks].iter().enumerate() {
                let lbx = group_brect.x0 + bx - qorigin_x;
                let quant = i32::from(q);
                let block = &mut dct8_stripe[by * xsize_blocks + bx];
                let [x, y, b] = block;
                if let Some(source) = source_dc.as_mut() {
                    source.x.row_mut(lby)[lbx] = x[0];
                    source.y.row_mut(lby)[lbx] = y[0];
                    source.b.row_mut(lby)[lbx] = b[0];
                }
                let qy = (y[0] * inv_factor[1]).round() as i16;
                quant_dc.plane_row_mut(1, lby)[lbx] = qy;
                quant_dc.plane_row_mut(0, lby)[lbx] = if cfl_factor_x == 0.0 {
                    (x[0] * inv_factor[0]).round() as i16
                } else {
                    quantize_one_dc_cfl(ctx, x[0], qy, inv_factor[0], cfl_factor_x)
                };
                quant_dc.plane_row_mut(2, lby)[lbx] =
                    quantize_one_dc_cfl(ctx, b[0], qy, inv_factor[2], cfl_factor_b);
                let (sx, sb) = slopes[bx / 8];
                let factors = [
                    crate::color_correlation::y_to_x_ratio(cfl, sx),
                    0.,
                    crate::color_correlation::y_to_b_ratio(cfl, sb),
                ];
                let counts = if let Some(run) = kernel {
                    // SAFETY: the stripe selected a supported SIMD kernel.
                    unsafe {
                        run(
                            &quantizer,
                            block,
                            scale * quant as f32,
                            factors,
                            &mut levels,
                        )
                    }
                } else {
                    let quantize = |c: usize, data: &[f32; 64], out: &mut [i32; 64]| {
                        (ctx.quantize_block_ac)(
                            data, c, qm[c], quant, scale, qm_mul[c], distance, 1, 1, out,
                        );
                    };
                    quantize(1, y, &mut levels[1]);
                    // SAFETY: the selector checked the kernel's target features.
                    unsafe {
                        dequantize_y(
                            &levels[1],
                            matrices.matrix(1),
                            ctx.dequant_bias(1),
                            1.0 / (scale * quant as f32),
                            y,
                        );
                    }
                    y[0] = 0.0;
                    (ctx.apply_cfl)(x, y, b, factors);
                    quantize(0, x, &mut levels[0]);
                    quantize(2, b, &mut levels[2]);
                    levels
                        .each_ref()
                        .map(|block| num_nonzero_except_dc(block) as u8)
                };
                for c in [1, 0, 2] {
                    let top = (ny != 0).then(|| nz.plane_row(c, ny - 1));
                    let predicted = predict_from_top_and_left(top, nz.plane_row(c, ny), bx, 32);
                    // The block context ignores the quantizer. With natural
                    // order the scan is identical for all three channels.
                    let count = counts[c];
                    nz.plane_row_mut(c, ny)[bx] = count;
                    let (context, offset) = plan.token_contexts(u32::from(predicted), dct8_fine[c]);
                    out.push(Token::new(context, u32::from(count)));
                    if count != 0 {
                        write_ac_tokens(
                            &levels[c],
                            &crate::ac_context::K_COEFF_ORDER_8X8,
                            1,
                            0,
                            i32::from(count),
                            offset,
                            out,
                        );
                    }
                }
            }
        }
        return 0.0;
    }
    for by in 0..ysize_blocks {
        let nz_by = nzeros_by0 + by;
        let global_by = group_brect.y0 + by;
        let lby = global_by - qorigin_y;
        if trial
            && let Some(m) = memo.as_deref_mut()
            && let Some(bits) = m.trial_rows[lby]
        {
            // Frozen prices are integers or 12 - log2(freq) in f32,
            // plus integer extra bits. Thus each is a multiple of 2^-21
            // (either the log or the difference is >= 4), as are the
            // rounded channel totals. A group has <= 3 * 256^2 tokens
            // of < 64 bits each. Even in these units the total fits in
            // 53 bits, so grouping the f64 additions by row is exact.
            m.trial_bits += bits;
            continue;
        }
        let mut row_bits = 0.0;

        for bx in 0..xsize_blocks {
            let global_bx = group_brect.x0 + bx;

            // Skip non-first blocks of multi-block transforms.
            if !dc_data.ac_strategy.is_first_block(global_bx, global_by) {
                continue;
            }
            if !trial && let Some((_, _, Some(starts))) = recon_y.as_mut() {
                starts.push((global_bx as u16, global_by as u16, out[0].len() as u32));
            }

            let raw_strategy = dc_data.ac_strategy.raw_strategy(global_bx, global_by);
            let cov_x = AcStrategyImage::covered_blocks_x_of(raw_strategy);
            let cov_y = AcStrategyImage::covered_blocks_y_of(raw_strategy);
            // libjxl-tiny normalizes: cx >= cy. For DCT16X8 (1×2) and DCT8X16
            // (2×1), both end up as cx=2, cy=1, matching the 8×16 storage.
            let (cx, cy) = if cov_y > cov_x {
                (cov_y, cov_x)
            } else {
                (cov_x, cov_y)
            };
            let size = cx * cy * 64;
            let quant_ac = dc_data.raw_quant_field.row(global_by)[global_bx] as i32;

            // ---- Block memo ----
            // Per channel: a block's channel is a function of the field value,
            // the nonzero contexts predicted from its neighbors, Y's context
            // for the CfL residuals and the channel's qm scale.
            let predicted_ctx: [u8; 3] = if let Some(m) = memo.as_deref() {
                m.predict(bx, lby)
            } else {
                std::array::from_fn(|c| {
                    let nzero_map = &num_nzeros[0];
                    let row_top = (nz_by != 0).then(|| nzero_map.plane_row(c, nz_by - 1));
                    predict_from_top_and_left(row_top, nzero_map.plane_row(c, nz_by), bx, 32)
                })
            };
            let memo_keys: [u32; 3] = [
                quant_ac as u32
                    | u32::from(predicted_ctx[0]) << 8
                    | u32::from(predicted_ctx[1]) << 16
                    | x_qm_scale << 24,
                quant_ac as u32 | u32::from(predicted_ctx[1]) << 8,
                quant_ac as u32
                    | u32::from(predicted_ctx[2]) << 8
                    | u32::from(predicted_ctx[1]) << 16
                    | ctx.b_qm_scale() << 24,
            ];
            let bi = lby * memo.as_deref().map_or(0, |m| m.xsize_blocks) + bx;
            // Token streams are memoized for single-pass frames (the key
            // carries the first pass's contexts) and never while tallying
            // orders. The capture image is the memo's own reconstruction, so
            // a hit copies no pixels.
            let tokens_cached = token_memo
                && memo
                    .as_deref()
                    .is_some_and(|m| m.spans.len() == m.keys[0].len() * streams * 3);
            let hit: [bool; 3] = std::array::from_fn(|c| {
                memo.as_deref()
                    .is_some_and(|m| m.keys[c][bi] == memo_keys[c])
            });
            // The greedy pass already maintains the final AC count as
            // it changes levels. Reuse it when coding the full block.
            let mut greedy_counts = [None; 3];
            let memo_hit = hit.iter().all(|&h| h);
            // A trial needs only the price of an unchanged transform. Add
            // each channel separately in token order, just as for partial hits.
            if memo_hit
                && tokens_cached
                && let Some(m) = memo.as_deref_mut()
                && m.trial
                && m.bits[bi].iter().all(|v| v.is_finite())
            {
                for c in [1, 0, 2] {
                    let bits = f64::from(m.bits[bi][c]);
                    m.trial_bits += bits;
                    row_bits += bits;
                }
                continue;
            }
            debug_assert!(memo.is_none() || !measure_chroma_distortion);
            if !tokens_cached && let Some(m) = memo.as_deref() {
                for c in 0..3 {
                    if hit[c] {
                        copy_cached_levels(m, c, lby, bx, cov_x, cov_y, &mut quantized[c]);
                    }
                }
            }
            if !memo_hit {
                // A missed channel whose field and qm scale match its stored key
                // differs only in the predicted nonzero contexts, which the
                // trellis reads at its last step alone: its stored tail re-picks.
                // Chroma also needs Y's levels unchanged (CfL reads them).
                let cached_tail: [Option<TrellisTail>; 3] = std::array::from_fn(|c| {
                    let m = memo.as_deref()?;
                    let stored = m.keys[c][bi];
                    let tail = m.tails[bi][c];
                    let same_inputs = stored & 0xff == memo_keys[c] & 0xff
                        && (c == 1 || stored >> 24 == memo_keys[c] >> 24);
                    (!hit[c] && stored != u32::MAX && tail.key == stored && same_inputs)
                        .then_some(tail)
                });
                let mut new_tails = [TrellisTail::default(); 3];
                // Channels whose re-picked levels equal the stored ones: their
                // reconstruction in the memo's capture image is already current.
                let mut reused = [false; 3];
                let mut y_levels_kept = hit[1];
                // ---- Forward DCT for all 3 channels ----
                let footprint = Footprint::of_strategy(
                    opsin,
                    opsin_origin.0 + bx * 8,
                    opsin_origin.1 + by * 8,
                    raw_strategy,
                );
                debug_assert_eq!((footprint.width, footprint.height), (cov_x * 8, cov_y * 8));
                // Padding is never shown, so RDOQ charges coefficient error by
                // the footprint's visible area.
                let visible = footprint.visible_fraction();
                let restore_penalty = if rdoq_prices.is_some() {
                    let x0 = opsin_origin.0 + bx * 8;
                    let y0 = opsin_origin.1 + by * 8;
                    let x1 = (x0 + cov_x * 8).min(opsin.xsize());
                    let y1 = (y0 + cov_y * 8).min(opsin.ysize());
                    let limit = RESTORE_FEW_COLORS_PER_BLOCK * cov_x * cov_y;
                    if few_colors(opsin, x0, y0, x1, y1, limit, few_color_keys) {
                        RESTORE_FEW_COLORS_PENALTY
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };
                let (inv_qm_y, qm_y): (&[f32], &[f32]) = match raw_strategy {
                STRATEGY_DCT => (&matrices.inv_matrix(1)[..], &matrices.matrix(1)[..]),
                STRATEGY_IDENTITY => (
                    &matrices.inv_matrix_identity(1)[..],
                    &matrices.matrix_identity(1)[..],
                ),
                STRATEGY_DCT2X2 => (
                    &matrices.inv_matrix_dct2x2(1)[..],
                    &matrices.matrix_dct2x2(1)[..],
                ),
                STRATEGY_DCT4X4 => (&matrices.inv_matrix_4x4(1)[..], &matrices.matrix_4x4(1)[..]),
                STRATEGY_DCT4X8 | STRATEGY_DCT8X4 => {
                    (&matrices.inv_matrix_4x8(1)[..], &matrices.matrix_4x8(1)[..])
                }
                STRATEGY_AFV0..=STRATEGY_AFV3 => {
                    (&matrices.inv_matrix_afv(1)[..], &matrices.matrix_afv(1)[..])
                }
                STRATEGY_DCT16X16 => (&matrices.inv_matrix_16x16(1)[..], &matrices.matrix_16x16(1)[..]),
                STRATEGY_DCT32X32 => (&matrices.inv_matrix_32x32(1)[..], &matrices.matrix_32x32(1)[..]),
                STRATEGY_DCT64X64 => (&matrices.inv_matrix_64x64(1)[..], &matrices.matrix_64x64(1)[..]),
                #[cfg(feature = "extraslow")]
                STRATEGY_DCT128X128 | STRATEGY_DCT128X64 | STRATEGY_DCT64X128 => (
                    matrices.inv_matrix_128(raw_strategy, 1),
                    matrices.matrix_128(raw_strategy, 1),
                ),
                STRATEGY_DCT64X32 | STRATEGY_DCT32X64 => {
                    (&matrices.inv_matrix_64x32(1)[..], &matrices.matrix_64x32(1)[..])
                }
                STRATEGY_DCT32X16 | STRATEGY_DCT16X32 => {
                    (&matrices.inv_matrix_32x16(1)[..], &matrices.matrix_32x16(1)[..])
                }
                STRATEGY_DCT32X8 | STRATEGY_DCT8X32 => {
                    (&matrices.inv_matrix_8x32(1)[..], &matrices.matrix_8x32(1)[..])
                }
                _ /* 16X8/8X16 */ => (&matrices.inv_matrix_16x8(1)[..], &matrices.matrix_16x8(1)[..]),
            };
                // Saturated pixels get a free target beyond the clip limit;
                // the shift rides on Y and B, so either one recomputing needs it.
                let clip_shift = ctx.speed.effort().clip_continuation && (!hit[1] || !hit[2]) && {
                    let (input, stride) = footprint.pixels(opsin.plane(1), &mut gather[..]);
                    crate::clip_continuation::continue_saturated(
                        ctx,
                        raw_strategy,
                        cx,
                        cy,
                        inv_qm_y,
                        qm_y,
                        quant_ac,
                        scale,
                        distance,
                        input,
                        stride,
                        clip_scratch.get_or_insert_with(Default::default),
                    )
                };
                // The regression omits partial blocks. Keep gathering those
                // from the source so their padded pixels remain identical.
                let cached = (stripe_slopes.is_some() && footprint.is_full())
                    .then(|| &dct8_stripe[by * xsize_blocks + bx]);
                for c in 0..3 {
                    if hit[c] {
                        continue;
                    }
                    if let Some(block) = cached {
                        debug_assert_eq!(raw_strategy, STRATEGY_DCT);
                        debug_assert!(!clip_shift);
                        coeffs[c][..64].copy_from_slice(&block[c]);
                        continue;
                    }
                    let (input, stride) = footprint.pixels(opsin.plane(c), &mut gather[..]);
                    let (input, stride) = if clip_shift && c != 0 {
                        let (pw, ph) = crate::inflated_cost::strategy_pixel_dims(raw_strategy);
                        (
                            crate::clip_continuation::shifted_input(
                                clip_scratch.as_mut().expect("shift computed"),
                                input,
                                stride,
                                pw,
                                ph,
                            ),
                            pw,
                        )
                    } else {
                        (input, stride)
                    };
                    match raw_strategy {
                        STRATEGY_DCT => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                            if stride >= 1024 && bx.is_multiple_of(4) && bx + 4 < xsize_blocks {
                                crate::dct::prefetch_dct8_rows(input, stride, 32);
                            }
                            (ctx.dct8x8)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_IDENTITY => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.identity8x8)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT2X2 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.dct2x2_8x8)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT16X8 => {
                            let dst: &mut [f32; 128] = coeffs[c].first_chunk_mut::<128>().unwrap();
                            (ctx.dct16x8)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT8X16 => {
                            let dst: &mut [f32; 128] = coeffs[c].first_chunk_mut::<128>().unwrap();
                            (ctx.dct8x16)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT16X16 => {
                            let dst: &mut [f32; 256] = coeffs[c].first_chunk_mut::<256>().unwrap();
                            (ctx.dct16x16)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT32X32 => {
                            let dst: &mut [f32; 1024] =
                                coeffs[c].first_chunk_mut::<1024>().unwrap();
                            (ctx.dct32x32)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT64X64 => {
                            let dst: &mut [f32; 4096] =
                                coeffs[c].first_chunk_mut::<4096>().unwrap();
                            (ctx.dct64x64)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT64X32 => {
                            let dst: &mut [f32; 2048] =
                                coeffs[c].first_chunk_mut::<2048>().unwrap();
                            (ctx.dct64x32)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT32X64 => {
                            let dst: &mut [f32; 2048] =
                                coeffs[c].first_chunk_mut::<2048>().unwrap();
                            (ctx.dct32x64)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT4X4 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.dct4x4)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT4X8 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.dct4x8)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT8X4 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.dct8x4)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT32X16 => {
                            let dst: &mut [f32; 512] = coeffs[c].first_chunk_mut::<512>().unwrap();
                            (ctx.dct32x16)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT16X32 => {
                            let dst: &mut [f32; 512] = coeffs[c].first_chunk_mut::<512>().unwrap();
                            (ctx.dct16x32)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT32X8 => {
                            let dst: &mut [f32; 256] = coeffs[c].first_chunk_mut::<256>().unwrap();
                            (ctx.dct32x8)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_DCT8X32 => {
                            let dst: &mut [f32; 256] = coeffs[c].first_chunk_mut::<256>().unwrap();
                            (ctx.dct8x32)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_AFV0 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.afv0)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_AFV1 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.afv1)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_AFV2 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.afv2)(DctInput::new(input, stride), dst);
                        }
                        STRATEGY_AFV3 => {
                            let dst: &mut [f32; 64] = coeffs[c].first_chunk_mut::<64>().unwrap();
                            (ctx.afv3)(DctInput::new(input, stride), dst);
                        }
                        #[cfg(feature = "extraslow")]
                        STRATEGY_DCT128X128 => {
                            let dst = coeffs[c].first_chunk_mut::<16384>().unwrap();
                            (ctx.dct128x128)(DctInput::new(input, stride), dst);
                        }
                        #[cfg(feature = "extraslow")]
                        STRATEGY_DCT128X64 => {
                            let dst = coeffs[c].first_chunk_mut::<8192>().unwrap();
                            (ctx.dct128x64)(DctInput::new(input, stride), dst);
                        }
                        #[cfg(feature = "extraslow")]
                        STRATEGY_DCT64X128 => {
                            let dst = coeffs[c].first_chunk_mut::<8192>().unwrap();
                            (ctx.dct64x128)(DctInput::new(input, stride), dst);
                        }
                        _ => unreachable!("invalid raw strategy {}", raw_strategy),
                    }
                }

                // Extract each channel's DC once. The AC CfL subtraction
                // below clears Y's LLF rectangle first, leaving the only
                // X/B coefficients used by dc_from_coefficients unchanged.
                for c in 0..3 {
                    if !hit[c] {
                        dc_from_coefficients(ctx, raw_strategy, &coeffs[c], &mut dc_vals[c]);
                    }
                }

                // DC for storage (per covered block, using pre-swap cov_x/cov_y).
                let covered_dc = cov_x * cov_y;
                let lbx = global_bx - qorigin_x;
                if let Some(m) = memo.as_deref().filter(|_| hit[1]) {
                    for iy in 0..cov_y {
                        y_dc_q[iy * cov_x..(iy + 1) * cov_x]
                            .copy_from_slice(&m.dc.plane_row(1, lby + iy)[bx..bx + cov_x]);
                    }
                } else if covered_dc == 1 {
                    y_dc_q[0] = (dc_vals[1][0] * inv_factor[1]).round() as i16;
                } else {
                    (ctx.quantize_dc)(
                        &dc_vals[1][..covered_dc],
                        inv_factor[1],
                        &mut y_dc_q[..covered_dc],
                    );
                }
                // With a memo, source_dc is filled from the completed cache
                // below, including channels whose transforms were skipped.
                if memo.is_none()
                    && let Some(source) = source_dc.as_mut()
                {
                    for (plane, dc) in [
                        (&mut source.x, &dc_vals[0]),
                        (&mut source.y, &dc_vals[1]),
                        (&mut source.b, &dc_vals[2]),
                    ] {
                        if covered_dc == 1 {
                            plane.row_mut(lby)[lbx] = dc[0];
                            continue;
                        }
                        for iy in 0..cov_y {
                            plane.row_mut(lby + iy)[lbx..lbx + cov_x]
                                .copy_from_slice(&dc[iy * cov_x..(iy + 1) * cov_x]);
                        }
                    }
                }
                if covered_dc == 1 {
                    quant_dc.plane_row_mut(1, lby)[lbx] = y_dc_q[0];
                } else {
                    for iy in 0..cov_y {
                        let quant_target =
                            &mut quant_dc.plane_row_mut(1, lby + iy)[lbx..lbx + cov_x];
                        let row_start = iy * cov_x;
                        quant_target.copy_from_slice(&y_dc_q[row_start..row_start + cov_x]);
                    }
                }
                // Keep the Y transform intact through RDOQ. CfL only needs
                // the dequantization of the final levels.
                // Matrix selection: DCT8 uses 8×8 weights, DCT16X8/8X16 share the
                // 128-float 16×8 weights, DCT16X16 uses the 256-float 16×16 weights.
                if let Some(m) = memo.as_deref().filter(|_| hit[1]) {
                    // The levels are skipped above when the tokens are cached too.
                    if tokens_cached {
                        for j in 0..cov_y {
                            let slot = ((lby + j) * m.xsize_blocks + bx) * 64;
                            let len = cov_x * 64;
                            let k = j * len;
                            quantized[1][k..k + len]
                                .copy_from_slice(&m.quantized[1][slot..slot + len]);
                        }
                    }
                } else {
                    if recon_y.is_some() {
                        match source_y {
                            Some(saved) if saved.len() >= size => {
                                saved[..size].copy_from_slice(&coeffs[1][..size]);
                            }
                            _ => *source_y = Some(coeffs[1][..size].into()),
                        }
                    }
                    (ctx.quantize_block_ac)(
                        &coeffs[1][..size],
                        1,
                        inv_qm_y,
                        quant_ac,
                        scale,
                        1.0,
                        distance,
                        cx,
                        cy,
                        &mut quantized[1][..size],
                    );
                    if let Some(prices) = rdoq_prices {
                        let strategy_code = dc_data.ac_strategy.strategy_code(global_bx, global_by);
                        let predicted = predicted_ctx[1];
                        let qf_hi = quant_ac as u32 > qf_threshold;
                        let lambda =
                            rdoq_lambda(ctx.arbiter, quant_ac as f32 / qf_threshold.max(1) as f32)
                                / visible;
                        let inputs = memo.as_ref().map_or(0, |_| {
                            TrellisTail::inputs(
                                raw_strategy,
                                quantize_ac_q_scaled(quant_ac, scale, 1.0),
                                lambda,
                                restore_penalty,
                                distance,
                                &quantized[1][..size],
                            )
                        });
                        if let Some(tail) = cached_tail[1].filter(|t| {
                            t.same_pick(inputs, prices, 1, strategy_code, qf_hi, predicted, lambda)
                        }) && let Some(m) = memo.as_deref()
                        {
                            copy_cached_levels(m, 1, lby, bx, cov_x, cov_y, &mut quantized[1]);
                            new_tails[1] = tail;
                            y_levels_kept = true;
                            reused[1] = true;
                        } else {
                            greedy_counts[1] = rdoq_block(
                                rdoq_channel_weights(ctx.coding)[1],
                                prices,
                                coeff_orders.scan_for(strategy_code, 1),
                                &coeffs[1][..size],
                                inv_qm_y,
                                quantize_ac_q_scaled(quant_ac, scale, 1.0),
                                &mut quantized[1][..size],
                                raw_strategy,
                                strategy_code,
                                1,
                                ctx.dequant_bias(1),
                                predicted,
                                cx,
                                cy,
                                distance,
                                qf_hi,
                                lambda,
                                restore_penalty,
                                RdoqSearch::of(ctx.speed.effort()),
                                rdoq.get_or_insert_with(RdoqScratch::default),
                                memo.is_some().then_some(&mut new_tails[1]),
                            );
                            new_tails[1].inputs = inputs;
                        }
                    }
                }
                let inv_qac = 1.0 / (scale * quant_ac as f32);
                let bias_y = ctx.dequant_bias(1);
                // SAFETY: the selector checked the kernel's target features.
                unsafe {
                    dequantize_y(
                        &quantized[1][..size],
                        &qm_y[..size],
                        bias_y,
                        inv_qac,
                        &mut coeffs[1][..size],
                    );
                }
                // ---- Luma reconstruction capture (closed-loop quant field) ----
                // Source plus the inverse-transformed Y quantization error, the
                // rerank's reconstruction model; the cx*cy lowest frequencies ride
                // on the DC path and are excluded.
                if !hit[1]
                    && !reused[1]
                    && let Some((recon, y_off, _)) = recon_y.as_mut()
                {
                    let (recon_err, recon_pix) =
                        recon_scratch.get_or_insert_with(Box::default).block(size);
                    let source_y = source_y.as_ref().expect("luma saved for reconstruction");
                    for ((e, &q), &src) in recon_err
                        .iter_mut()
                        .zip(&coeffs[1][..size])
                        .zip(&source_y[..size])
                    {
                        *e = q - src;
                    }
                    let wc = cx * 8;
                    for row in recon_err[..cy * wc].chunks_exact_mut(wc) {
                        row[..cx].fill(0.0);
                    }
                    crate::inflated_cost::reconstruct_error(
                        ctx.idct,
                        raw_strategy,
                        recon_err,
                        recon_pix,
                    );
                    capture_reconstruction(
                        opsin.plane(1),
                        recon.plane_mut(1),
                        footprint,
                        (bx * 8, *y_off + by * 8),
                        recon_pix,
                    );
                }

                // ---- Per-tile CfL factors ----
                let tx = global_bx / 8;
                let ty = global_by / 8;
                let (cmap_x, cmap_b) = match &stripe_slopes {
                    Some(slopes) => slopes[bx / 8],
                    None => (dc_data.ytox_map.row(ty)[tx], dc_data.ytob_map.row(ty)[tx]),
                };
                // y_to_x = 0 + cmap_x / 84;  y_to_b = 1 + cmap_b / 84.
                let x_factor = crate::color_correlation::y_to_x_ratio(ctx.cfl_frame(), cmap_x);
                let b_factor = crate::color_correlation::y_to_b_ratio(ctx.cfl_frame(), cmap_b);

                // ---- Apply CfL: X -= x_factor·Y, B -= b_factor·Y on every coefficient ----
                // The decoder reverses CfL in coefficient space (DequantLane) using the
                // dequantized Y AC coefficients, whose cx*cy LLF positions are zero at
                // that point — they are filled from the DC plane (LowestFrequenciesFromDC)
                // only afterwards. So the encoder must subtract using a Y whose LLF
                // positions are likewise zero; otherwise the AC-quantized LLF energy of Y
                // would change the X/B coefficients used to extract DC above.
                {
                    let wc = cx * 8;
                    for row in coeffs[1][..cy * wc].chunks_exact_mut(wc) {
                        row[..cx].fill(0.0);
                    }
                }
                {
                    let [c0, c1, c2] = &mut **coeffs;
                    (ctx.apply_cfl)(
                        &mut c0[..size],
                        &c1[..size],
                        &mut c2[..size],
                        [x_factor, 0.0, b_factor],
                    );
                }

                // A single-block transform writes one value directly, with
                // the same ties-away rounding and saturation as the row kernels.
                let mut store_chroma_dc = |c: usize, cfl: Option<f32>| {
                    let input = &dc_vals[c][..covered_dc];
                    let scale = inv_factor[c];
                    let dst = if cov_y == 1 {
                        &mut quant_dc.plane_row_mut(c, lby)[lbx..lbx + cov_x]
                    } else {
                        &mut chroma_dc_q[..covered_dc]
                    };
                    match cfl {
                        None if covered_dc == 1 => dst[0] = (input[0] * scale).round() as i16,
                        None => (ctx.quantize_dc)(input, scale, dst),
                        Some(k) if covered_dc == 1 => {
                            dst[0] = quantize_one_dc_cfl(ctx, input[0], y_dc_q[0], scale, k);
                        }
                        Some(k) => {
                            (ctx.quantize_dc_cfl)(input, &y_dc_q[..covered_dc], scale, k, dst)
                        }
                    }
                    if cov_y == 1 {
                        return;
                    }
                    for iy in 0..cov_y {
                        let row = &mut quant_dc.plane_row_mut(c, lby + iy)[lbx..lbx + cov_x];
                        row.copy_from_slice(&chroma_dc_q[iy * cov_x..(iy + 1) * cov_x]);
                    }
                };
                // ---- X channel: write DC, quantize AC ----
                let inv_qm_x: &[f32] = match raw_strategy {
                    STRATEGY_DCT => &matrices.inv_matrix(0)[..],
                    STRATEGY_IDENTITY => &matrices.inv_matrix_identity(0)[..],
                    STRATEGY_DCT2X2 => &matrices.inv_matrix_dct2x2(0)[..],
                    STRATEGY_DCT4X4 => &matrices.inv_matrix_4x4(0)[..],
                    STRATEGY_DCT4X8 | STRATEGY_DCT8X4 => &matrices.inv_matrix_4x8(0)[..],
                    STRATEGY_AFV0..=STRATEGY_AFV3 => &matrices.inv_matrix_afv(0)[..],
                    STRATEGY_DCT16X16 => &matrices.inv_matrix_16x16(0)[..],
                    STRATEGY_DCT32X32 => &matrices.inv_matrix_32x32(0)[..],
                    STRATEGY_DCT64X64 => &matrices.inv_matrix_64x64(0)[..],
                    #[cfg(feature = "extraslow")]
                    STRATEGY_DCT128X128 | STRATEGY_DCT128X64 | STRATEGY_DCT64X128 => {
                        matrices.inv_matrix_128(raw_strategy, 0)
                    }
                    STRATEGY_DCT64X32 | STRATEGY_DCT32X64 => &matrices.inv_matrix_64x32(0)[..],
                    STRATEGY_DCT32X16 | STRATEGY_DCT16X32 => &matrices.inv_matrix_32x16(0)[..],
                    STRATEGY_DCT32X8 | STRATEGY_DCT8X32 => &matrices.inv_matrix_8x32(0)[..],
                    _ => &matrices.inv_matrix_16x8(0)[..],
                };
                if !hit[0] {
                    store_chroma_dc(0, (cfl_factor_x != 0.0).then_some(cfl_factor_x));
                    (ctx.quantize_block_ac)(
                        &coeffs[0][..size],
                        0,
                        inv_qm_x,
                        quant_ac,
                        scale,
                        x_qm_mul,
                        distance,
                        cx,
                        cy,
                        &mut quantized[0][..size],
                    );
                    // Chroma RDOQ (review §8): the trellis is channel-generic — the
                    // CfL residuals are the source, contexts/prices/orders are
                    // channel-specific, and unlike Y the input coefficients are not
                    // overwritten afterwards. Runs at every distance with the
                    // transform's calibrated weights and the distance-scheduled X/B
                    // multiplier (`chroma_rdoq_weight`).
                    if let Some(prices) = rdoq_prices {
                        let strategy_code = dc_data.ac_strategy.strategy_code(global_bx, global_by);
                        let predicted = predicted_ctx[0];
                        let qf_hi = quant_ac as u32 > qf_threshold;
                        let lambda =
                            rdoq_lambda(ctx.arbiter, quant_ac as f32 / qf_threshold.max(1) as f32)
                                / visible;
                        let inputs = memo.as_ref().map_or(0, |_| {
                            TrellisTail::inputs(
                                raw_strategy,
                                quantize_ac_q_scaled(quant_ac, scale, x_qm_mul),
                                lambda,
                                restore_penalty,
                                distance,
                                &quantized[0][..size],
                            )
                        });
                        if let Some(tail) = cached_tail[0].filter(|t| {
                            y_levels_kept
                                && t.same_pick(
                                    inputs,
                                    prices,
                                    0,
                                    strategy_code,
                                    qf_hi,
                                    predicted,
                                    lambda,
                                )
                        }) && let Some(m) = memo.as_deref()
                        {
                            copy_cached_levels(m, 0, lby, bx, cov_x, cov_y, &mut quantized[0]);
                            new_tails[0] = tail;
                            reused[0] = true;
                        } else {
                            greedy_counts[0] = rdoq_block(
                                rdoq_channel_weights(ctx.coding)[0],
                                prices,
                                coeff_orders.scan_for(strategy_code, 0),
                                &coeffs[0][..size],
                                inv_qm_x,
                                quantize_ac_q_scaled(quant_ac, scale, x_qm_mul),
                                &mut quantized[0][..size],
                                raw_strategy,
                                strategy_code,
                                0,
                                ctx.dequant_bias(0),
                                predicted,
                                cx,
                                cy,
                                distance,
                                qf_hi,
                                lambda,
                                restore_penalty,
                                RdoqSearch::of(ctx.speed.effort()),
                                rdoq.get_or_insert_with(RdoqScratch::default),
                                memo.is_some().then_some(&mut new_tails[0]),
                            );
                            new_tails[0].inputs = inputs;
                        }
                    }
                }
                // Every transform spans a power-of-two number of blocks, so a
                // coefficient index splits into (row, column) by shift and mask.
                let row_stride = cx * 8;
                debug_assert!(row_stride.is_power_of_two());
                let row_shift = row_stride.trailing_zeros();
                let column_mask = row_stride - 1;

                // ---- B channel: write CfL'd DC, quantize AC ----
                let inv_qm_b: &[f32] = match raw_strategy {
                    STRATEGY_DCT => &matrices.inv_matrix(2)[..],
                    STRATEGY_IDENTITY => &matrices.inv_matrix_identity(2)[..],
                    STRATEGY_DCT2X2 => &matrices.inv_matrix_dct2x2(2)[..],
                    STRATEGY_DCT4X4 => &matrices.inv_matrix_4x4(2)[..],
                    STRATEGY_DCT4X8 | STRATEGY_DCT8X4 => &matrices.inv_matrix_4x8(2)[..],
                    STRATEGY_AFV0..=STRATEGY_AFV3 => &matrices.inv_matrix_afv(2)[..],
                    STRATEGY_DCT16X16 => &matrices.inv_matrix_16x16(2)[..],
                    STRATEGY_DCT32X32 => &matrices.inv_matrix_32x32(2)[..],
                    STRATEGY_DCT64X64 => &matrices.inv_matrix_64x64(2)[..],
                    #[cfg(feature = "extraslow")]
                    STRATEGY_DCT128X128 | STRATEGY_DCT128X64 | STRATEGY_DCT64X128 => {
                        matrices.inv_matrix_128(raw_strategy, 2)
                    }
                    STRATEGY_DCT64X32 | STRATEGY_DCT32X64 => &matrices.inv_matrix_64x32(2)[..],
                    STRATEGY_DCT32X16 | STRATEGY_DCT16X32 => &matrices.inv_matrix_32x16(2)[..],
                    STRATEGY_DCT32X8 | STRATEGY_DCT8X32 => &matrices.inv_matrix_8x32(2)[..],
                    _ => &matrices.inv_matrix_16x8(2)[..],
                };
                if !hit[2] {
                    store_chroma_dc(2, Some(cfl_factor_b));
                    (ctx.quantize_block_ac)(
                        &coeffs[2][..size],
                        2,
                        inv_qm_b,
                        quant_ac,
                        scale,
                        ctx.b_qm_mul(),
                        distance,
                        cx,
                        cy,
                        &mut quantized[2][..size],
                    );
                    if let Some(prices) = rdoq_prices {
                        let strategy_code = dc_data.ac_strategy.strategy_code(global_bx, global_by);
                        let predicted = predicted_ctx[2];
                        let qf_hi = quant_ac as u32 > qf_threshold;
                        let lambda =
                            rdoq_lambda(ctx.arbiter, quant_ac as f32 / qf_threshold.max(1) as f32)
                                / visible;
                        let inputs = memo.as_ref().map_or(0, |_| {
                            TrellisTail::inputs(
                                raw_strategy,
                                quantize_ac_q_scaled(quant_ac, scale, ctx.b_qm_mul()),
                                lambda,
                                restore_penalty,
                                distance,
                                &quantized[2][..size],
                            )
                        });
                        if let Some(tail) = cached_tail[2].filter(|t| {
                            y_levels_kept
                                && t.same_pick(
                                    inputs,
                                    prices,
                                    2,
                                    strategy_code,
                                    qf_hi,
                                    predicted,
                                    lambda,
                                )
                        }) && let Some(m) = memo.as_deref()
                        {
                            copy_cached_levels(m, 2, lby, bx, cov_x, cov_y, &mut quantized[2]);
                            new_tails[2] = tail;
                            reused[2] = true;
                        } else {
                            greedy_counts[2] = rdoq_block(
                                rdoq_channel_weights(ctx.coding)[2],
                                prices,
                                coeff_orders.scan_for(strategy_code, 2),
                                &coeffs[2][..size],
                                inv_qm_b,
                                quantize_ac_q_scaled(quant_ac, scale, ctx.b_qm_mul()),
                                &mut quantized[2][..size],
                                raw_strategy,
                                strategy_code,
                                2,
                                ctx.dequant_bias(2),
                                predicted,
                                cx,
                                cy,
                                distance,
                                qf_hi,
                                lambda,
                                restore_penalty,
                                RdoqSearch::of(ctx.speed.effort()),
                                rdoq.get_or_insert_with(RdoqScratch::default),
                                memo.is_some().then_some(&mut new_tails[2]),
                            );
                            new_tails[2].inputs = inputs;
                        }
                    }
                }
                if measure_chroma_distortion && !hit[0] {
                    let q_scaled_x = quantize_ac_q_scaled(quant_ac, scale, x_qm_mul);
                    let bias_x = ctx.dequant_bias(0);
                    for i in 0..size {
                        let v = i >> row_shift;
                        let u = i & column_mask;
                        if v < cy && u < cx {
                            continue;
                        }
                        let ideal = coeffs[0][i] * inv_qm_x[i] * q_scaled_x;
                        let error = ideal - bias_x.level(quantized[0][i]);
                        chroma_distortion += ctx.channel_weight(0) * error * error;
                    }
                }
                if measure_chroma_distortion && !hit[2] {
                    let q_scaled_b = quantize_ac_q_scaled(quant_ac, scale, ctx.b_qm_mul());
                    let bias_b = ctx.dequant_bias(2);
                    for i in 0..size {
                        let v = i >> row_shift;
                        let u = i & column_mask;
                        if v < cy && u < cx {
                            continue;
                        }
                        let ideal = coeffs[2][i] * inv_qm_b[i] * q_scaled_b;
                        let error = ideal - bias_b.level(quantized[2][i]);
                        chroma_distortion =
                            fmla(ctx.channel_weight(2), error * error, chroma_distortion);
                    }
                }
                // ---- Chroma reconstruction capture (closed-loop quant field) ----
                // CfL was applied against the dequantized Y, so the decoder's chroma
                // error is the residual's own quantization error.
                if let Some((recon, y_off, _)) = recon_y.as_mut() {
                    let (recon_err, recon_pix) =
                        recon_scratch.get_or_insert_with(Box::default).block(size);
                    let y_off = *y_off;
                    let q_x = quantize_ac_q_scaled(quant_ac, scale, x_qm_mul);
                    let q_b = quantize_ac_q_scaled(quant_ac, scale, ctx.b_qm_mul());
                    for (c, q_scaled) in [(0usize, q_x), (2, q_b)] {
                        if hit[c] || reused[c] {
                            continue;
                        }
                        let bias = ctx.dequant_bias(c);
                        // Dequantize through the forward matrix: no division.
                        let qm = matrices.matrix_of(raw_strategy, c);
                        let inv_q_scaled = 1.0 / q_scaled;
                        for i in 0..size {
                            let (v, u) = (i >> row_shift, i & column_mask);
                            recon_err[i] = if v < cy && u < cx {
                                0.0
                            } else {
                                bias.level(quantized[c][i]) * (qm[i] * inv_q_scaled) - coeffs[c][i]
                            };
                        }
                        crate::inflated_cost::reconstruct_error(
                            ctx.idct,
                            raw_strategy,
                            recon_err,
                            recon_pix,
                        );
                        capture_reconstruction(
                            opsin.plane(c),
                            recon.plane_mut(c),
                            footprint,
                            (bx * 8, y_off + by * 8),
                            recon_pix,
                        );
                    }
                }
                if let Some(m) = memo.as_deref_mut() {
                    if trial {
                        m.dirty_rows(lby, cov_y);
                    }
                    let epoch = m.epoch;
                    for j in 0..cov_y {
                        let row = (lby + j) * m.xsize_blocks;
                        m.cell_gen[row + bx..row + bx + cov_x].fill(epoch);
                        m.row_gen[lby + j] = epoch;
                    }
                    for c in 0..3 {
                        if hit[c] {
                            continue;
                        }
                        m.keys[c][bi] = memo_keys[c];
                        let mut tail = new_tails[c];
                        if tail.key != u32::MAX {
                            tail.key = memo_keys[c];
                        }
                        m.tails[bi][c] = tail;
                        for j in 0..cov_y {
                            let row = (lby + j) * m.xsize_blocks;
                            m.dc_f[c][row + bx..row + bx + cov_x]
                                .copy_from_slice(&dc_vals[c][j * cov_x..(j + 1) * cov_x]);
                            let slot = (row + bx) * 64;
                            let len = cov_x * 64;
                            let k = j * len;
                            m.quantized[c][slot..slot + len]
                                .copy_from_slice(&quantized[c][k..k + len]);
                            let src = &quant_dc.plane_row(c, lby + j)[bx..bx + cov_x];
                            m.dc.plane_row_mut(c, lby + j)[bx..bx + cov_x].copy_from_slice(src);
                        }
                    }
                }
                // ---- Study: decoder-feedback coefficient polish ----
                #[cfg(feature = "extraslow")]
                if let (Some(p), Some(prices), Some((plane, y_off, _))) = (
                    polisher.as_deref_mut().filter(|p| p.is_current()),
                    rdoq_prices,
                    recon_y.as_mut(),
                ) {
                    let strategy_code = dc_data.ac_strategy.strategy_code(global_bx, global_by);
                    let qf_hi = quant_ac as u32 > qf_threshold;
                    let weights = rdoq_channel_weights(ctx.coding);
                    let cw = chroma_rdoq_weight(distance);
                    macro_rules! channel {
                        ($c:expr, $source:expr, $inv_qm:expr, $q_scaled:expr) => {{
                            let c: usize = $c;
                            let block_ctx = fine_block_context(c, strategy_code, qf_hi);
                            crate::coef_polish::PolishChannel {
                                source: $source,
                                inv_qm: $inv_qm,
                                q_scaled: $q_scaled,
                                bias: ctx.dequant_bias(c),
                                weight: weights[c] * if c == 1 { 1.0 } else { cw },
                                scan: coeff_orders.scan_for(strategy_code, c),
                                histo_offset: fine_zero_density_contexts_offset(block_ctx),
                                nzero_ctx: fine_non_zero_context(
                                    predicted_ctx[c] as u32,
                                    block_ctx,
                                ),
                            }
                        }};
                    }
                    let (pw, ph) = crate::inflated_cost::strategy_pixel_dims(raw_strategy);
                    let source_y = source_y.as_ref().expect("luma saved for polish");
                    let block = crate::coef_polish::PolishBlock {
                        raw_strategy,
                        cx,
                        cy,
                        size,
                        px0: opsin_origin.0 + bx * 8,
                        py0: opsin_origin.1 + by * 8,
                        pw,
                        ph,
                        lambda: rdoq_lambda(
                            ctx.arbiter,
                            quant_ac as f32 / qf_threshold.max(1) as f32,
                        ) / visible,
                        channels: [
                            channel!(
                                0,
                                &coeffs[0][..size],
                                inv_qm_x,
                                quantize_ac_q_scaled(quant_ac, scale, x_qm_mul)
                            ),
                            channel!(
                                1,
                                &source_y[..size],
                                inv_qm_y,
                                quantize_ac_q_scaled(quant_ac, scale, 1.0)
                            ),
                            channel!(
                                2,
                                &coeffs[2][..size],
                                inv_qm_b,
                                quantize_ac_q_scaled(quant_ac, scale, ctx.b_qm_mul())
                            ),
                        ],
                        cfl: [x_factor, 1.0, b_factor],
                    };
                    let [q0, q1, q2] = &mut **quantized;
                    greedy_counts = [None; 3];
                    p.polish(
                        ctx,
                        prices,
                        &block,
                        &mut [&mut q0[..size], &mut q1[..size], &mut q2[..size]],
                        (&mut **plane, bx * 8, *y_off + by * 8),
                    );
                }
            }
            // ---- Tokenize in order Y, X, B ----
            if let Some(m) = memo.as_deref_mut()
                && token_memo
                && m.spans.len() != m.keys[0].len() * streams * 3
            {
                m.spans = vec![(0, 0); m.keys[0].len() * streams * 3];
                m.tokens = vec![Vec::new(); streams];
                m.live_tokens = vec![0; streams];
            }
            let strategy_code = dc_data.ac_strategy.strategy_code(global_bx, global_by);
            let covered_blocks = cx * cy;
            if covered_blocks == 1
                && let Some(plan) = simple
            {
                let out = &mut out[0];
                for c in [1, 0, 2] {
                    let block = quantized[c].first_chunk::<64>().unwrap();
                    let fine = fine_block_context(c, strategy_code, quant_ac as u32 > qf_threshold);
                    num_nzeros[0].plane_row_mut(c, nz_by)[bx] = write_fixed_channel(
                        plan,
                        block,
                        || coeff_orders.scan_for(strategy_code, c),
                        predicted_ctx[c],
                        fine,
                        out,
                    );
                }
                continue;
            }
            // log2(covered_blocks): 0/1/2/4 for 1/2/4/16 covered blocks.
            let log2_covered_blocks = match covered_blocks {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                16 => 4,
                32 => 5,
                64 => 6,
                128 => 7,
                256 => 8,
                _ => unreachable!("invalid covered_blocks {}", covered_blocks),
            };
            for &c in &[1usize, 0, 2] {
                // A cached channel already has its context cells in the memo.
                if tokens_cached
                    && hit[c]
                    && let Some(m) = memo.as_deref_mut()
                {
                    if m.trial && m.bits[bi][c].is_finite() {
                        m.trial_bits += f64::from(m.bits[bi][c]);
                        continue;
                    }
                    for s in 0..streams {
                        let (start, len) = m.spans[(bi * 3 + c) * streams + s];
                        let (start, len) = (start as usize, len as usize);
                        let dst = if s < out.len() {
                            &mut out[s]
                        } else {
                            &mut alternative_out[s - out.len()]
                        };
                        dst.extend_from_slice(&m.tokens[s][start..start + len]);
                    }
                    continue;
                }
                if token_memo && memo.is_some() {
                    stream_starts.clear();
                    stream_starts.extend(
                        out.iter()
                            .map(Vec::len)
                            .chain(alternative_out.iter().map(Vec::len)),
                    );
                }
                let full_block = &quantized[c][..size];

                for pass in 0..coeff_shifts.len() {
                    // Materialize the coefficients pass `pass` transmits. With
                    // decreasing per-pass shifts ending at 0, the decoder sums
                    // (sent_p << shift_p) over passes to recover `full_block`
                    // (jxl-vardct hf_coeff.rs:185,191).
                    let block = if pass == 0 && coeff_shifts[0] == 0 {
                        full_block
                    } else {
                        if pblock.as_ref().is_none_or(|block| block.len() < size) {
                            *pblock = Some(vec![0; size].into_boxed_slice());
                        }
                        let pblock = pblock.as_deref_mut().expect("pass buffer");
                        for k in 0..size {
                            pblock[k] = pass_coefficient(full_block[k], coeff_shifts, pass);
                        }
                        &pblock[..size]
                    };
                    let out = &mut out[pass];

                    // First-pass order statistics include every raw position.
                    // The coded count excludes the LLF rectangle.
                    let nzeros = if pass == 0
                        && let Some(stats) = order_stats.as_deref_mut()
                        && let Some(slot) = crate::coeff_order::order_slot_of(strategy_code)
                    {
                        // The first channel allocates the slot and counts this block once.
                        if c == 1 {
                            stats.tally_block(slot);
                        }
                        let total = stats.tally_nonzeros(slot, c, block);
                        subtract_llf(total, block, cx, cy)
                    } else if pass == 0
                        && coeff_shifts[0] == 0
                        && let Some(count) = greedy_counts[c]
                    {
                        debug_assert_eq!(count, num_nonzero_except_llf(block, cx, cy));
                        count
                    } else {
                        num_nonzero_except_llf(block, cx, cy)
                    };

                    // libjxl-tiny: NumNonZeroExceptLLF stores `(nzeros + covered_blocks - 1) >> log2_covered_blocks`
                    // to all covered cells in num_nzeros.
                    let shifted =
                        ((nzeros as usize + covered_blocks - 1) >> log2_covered_blocks) as u8;
                    if pass == 0
                        && let Some(m) = memo.as_deref_mut()
                    {
                        for iy in 0..cov_y {
                            let start = bi + iy * m.xsize_blocks;
                            for counts in &mut m.nz_shift[start..start + cov_x] {
                                counts[c] = shifted;
                            }
                        }
                    } else {
                        for iy in 0..cov_y {
                            num_nzeros[pass].plane_row_mut(c, nz_by + iy)[bx..bx + cov_x]
                                .fill(shifted);
                        }
                    }

                    // Pass zero already read both neighbors for the memo key.
                    let predicted = if pass == 0 {
                        predicted_ctx[c]
                    } else {
                        let num_nzeros = &num_nzeros[pass];
                        let row_top = (nz_by != 0).then(|| num_nzeros.plane_row(c, nz_by - 1));
                        predict_from_top_and_left(row_top, num_nzeros.plane_row(c, nz_by), bx, 32)
                    };

                    let block_ctx =
                        fine_block_context(c, strategy_code, quant_ac as u32 > qf_threshold);
                    let (nzero_ctx, histo_offset) = if let Some(plan) = fixed {
                        plan.token_contexts(predicted as u32, block_ctx)
                    } else {
                        (
                            fine_non_zero_context(predicted as u32, block_ctx),
                            fine_zero_density_contexts_offset(block_ctx),
                        )
                    };

                    let token_start = out.len();
                    let count_token = Token::new(nzero_ctx, nzeros as u32);
                    out.push(count_token);

                    // A zero count ends the stream for every order.
                    if nzeros == 0 {
                        for other in alternative_out.iter_mut() {
                            other.push(count_token);
                        }
                        continue;
                    }

                    let scan = coeff_orders.scan_for(strategy_code, c);
                    write_ac_tokens(
                        block,
                        scan,
                        covered_blocks,
                        log2_covered_blocks,
                        nzeros,
                        histo_offset,
                        out,
                    );
                    for (other, orders) in alternative_out.iter_mut().zip(alternative_orders) {
                        let other_scan = orders.scan_for(strategy_code, c);
                        if other_scan == scan {
                            other.extend_from_slice(&out[token_start..]);
                        } else {
                            other.push(count_token);
                            write_ac_tokens(
                                block,
                                other_scan,
                                covered_blocks,
                                log2_covered_blocks,
                                nzeros,
                                histo_offset,
                                other,
                            );
                        }
                    }
                }
                if token_memo && let Some(m) = memo.as_deref_mut() {
                    for s in 0..streams {
                        let src = if s < out.len() {
                            &out[s]
                        } else {
                            &alternative_out[s - out.len()]
                        };
                        let new_tokens = &src[stream_starts[s]..];
                        if s == 0 {
                            m.bits[bi][c] = rdoq_prices.map_or(f32::NAN, |p| {
                                new_tokens.iter().map(|&k| p.token_bits(k)).sum()
                            });
                            let bits = f64::from(m.bits[bi][c]);
                            debug_assert!(
                                !bits.is_finite() || (bits * (1 << 21) as f64).fract() == 0.0
                            );
                        }
                        let span = (m.tokens[s].len() as u32, new_tokens.len() as u32);
                        m.set_span(s, (bi * 3 + c) * streams + s, span);
                        m.tokens[s].extend_from_slice(new_tokens);
                    }
                }
            }
            if trial && let Some(m) = memo.as_deref() {
                for c in [1, 0, 2] {
                    row_bits += f64::from(m.bits[bi][c]);
                }
            }
        }
        if trial && let Some(m) = memo.as_deref_mut() {
            m.trial_rows[lby] = row_bits.is_finite().then_some(row_bits);
        }
    }
    // Misses have filled the memo, including the DC of transforms spanning
    // multiple stripes. Publish the completed group in contiguous planes.
    if let Some(m) = memo
        && group_brect.y0 + ysize_blocks == qorigin_y + m.dc.ysize()
    {
        for c in 0..3 {
            quant_dc
                .plane_mut(c)
                .as_mut_slice()
                .copy_from_slice(m.dc.plane_data(c));
        }
        if let Some(source) = source_dc {
            for (plane, values) in [&mut source.x, &mut source.y, &mut source.b]
                .into_iter()
                .zip(&m.dc_f)
            {
                plane.as_mut_slice().copy_from_slice(values);
            }
        }
    }
    chroma_distortion
}

#[inline]
fn write_ac_tokens(
    block: &[i32],
    scan: &[impl Copy + Into<u32>],
    covered_blocks: usize,
    log2_covered_blocks: usize,
    nzeros: i32,
    histo_offset: u32,
    out: &mut Vec<Token>,
) {
    walk_ac_tokens(
        block,
        scan,
        covered_blocks,
        log2_covered_blocks,
        nzeros as usize,
        |ctx, value| out.push(Token::new(histo_offset + ctx as u32, value)),
    );
}

/// Emit the AC part of a nonempty channel in coding order. Shared by
/// the real writer and the learned transform-rate model.
#[inline]
pub(crate) fn walk_ac_tokens(
    block: &[i32],
    scan: &[impl Copy + Into<u32>],
    covered_blocks: usize,
    log2_covered_blocks: usize,
    mut remaining: usize,
    mut emit: impl FnMut(usize, u32),
) {
    debug_assert!(remaining > 0);
    let mut prev = usize::from(remaining <= block.len() / 16);
    for (k, &raw) in scan[..block.len()].iter().enumerate().skip(covered_blocks) {
        let coef = block[raw.into() as usize];
        let ctx = if covered_blocks == 1 {
            zero_density_context_8x8(remaining, k, prev)
        } else {
            zero_density_context(remaining, k, covered_blocks, log2_covered_blocks, prev)
        };
        emit(ctx, pack_signed(coef));
        prev = usize::from(coef != 0);
        remaining -= prev;
        if remaining == 0 {
            break;
        }
    }
    debug_assert_eq!(remaining, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn fused_dct8_matches_separate_quantization_and_cfl() {
        let Some(run) = super::select_quantize_dct8() else {
            return;
        };
        let quantize = super::selected_quantize_block_ac_fn();
        let dequantize = super::select_dequantize_y();
        let predict = crate::ac_strategy::selected_apply_cfl_fn();
        let inv: [[f32; 64]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|i| 0.25 + ((i + 3 * c) % 11) as f32 / 4.));
        let matrix = inv[1].map(|w| 1. / w);
        for explicit in [false, true] {
            let bias = super::DequantBias::channels(explicit)[1];
            for distance in [0.1, 0.625, 1., 1.75, 3.] {
                for multipliers in [[1., 1., 1.], [1.25, 1., 1.5625]] {
                    let p = super::Dct8Quantizer {
                        inv: inv.each_ref(),
                        matrix: &matrix,
                        bias,
                        thresholds: [0, 1, 2].map(|c| {
                            super::quantize_ac_thresholds_scaled(c, 1, 1, distance, multipliers[c])
                        }),
                        multipliers,
                    };
                    for (scale, q) in [(1., 1), (0.021, 9), (0.37, 211)] {
                        let factors = [-0.75, 0., 0.9375];
                        let mut input: [[f32; 64]; 3] = std::array::from_fn(|c| {
                            std::array::from_fn(|i| {
                                let value = [
                                    0.,
                                    0.5,
                                    1.5,
                                    15.5,
                                    16.,
                                    257.25,
                                    p.thresholds[c][2 * (i / 32) + (i / 4) % 2],
                                ][(i + c) % 7];
                                let sign = if i % 3 == 1 { -1. } else { 1. };
                                sign * value / (inv[c][i] * (scale * q as f32 * multipliers[c]))
                            })
                        });
                        input[1][0] = 15.;
                        let mut actual = [[i32::MIN; 64]; 3];
                        let mut expected = [[0; 64]; 3];
                        let [x, y, b] = &mut input;
                        let source = [*x, *y, *b];
                        quantize(
                            y,
                            1,
                            &inv[1],
                            q,
                            scale,
                            1.,
                            distance,
                            1,
                            1,
                            &mut expected[1],
                        );
                        // SAFETY: both selectors checked the CPU features.
                        unsafe {
                            let counts = run(&p, &source, scale * q as f32, factors, &mut actual);
                            assert_eq!(
                                counts,
                                actual
                                    .each_ref()
                                    .map(|q| super::num_nonzero_except_dc(q) as u8)
                            );
                            dequantize(&expected[1], &matrix, bias, 1. / (scale * q as f32), y);
                        }
                        y[0] = 0.;
                        predict(x, y, b, factors);
                        for c in [0, 2] {
                            quantize(
                                &input[c],
                                c,
                                &inv[c],
                                q,
                                scale,
                                multipliers[c],
                                distance,
                                1,
                                1,
                                &mut expected[c],
                            );
                        }
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_single_pass_matches_order_statistics_walk() {
        for (pad_x, pad_y) in [(0, 0), (0, 7), (3, 0), (5, 4)] {
            check_single_pass(pad_x, pad_y);
        }
    }

    fn check_single_pass(pad_x: usize, pad_y: usize) {
        use crate::ac_context::AcCtxPlan;
        use crate::coeff_order::{CoeffOrders, OrderStats};
        use crate::dc_group_data::{DcGroupData, STRATEGY_DCT4X4, STRATEGY_DCT16X16};
        use crate::encoding_context::EncodingContext;
        use crate::image::{Image3B, Image3F, Image3S, Rect};

        let (bw, bh) = (6, 4);
        let mut image = Image3F::new(8 * bw - pad_x, 8 * bh - pad_y);
        for c in 0..3 {
            for y in 0..image.ysize() {
                for (x, v) in image.plane_row_mut(c, y).iter_mut().enumerate() {
                    if x >= 8 {
                        *v = ((x * (y + 1) * (c + 3)) % 37) as f32 / 64.;
                    }
                }
            }
        }
        let orders = CoeffOrders::natural();
        for speed in [crate::Speed::UltraFast, crate::Speed::Fastest] {
            let ctx = EncodingContext::new(
                speed,
                crate::Arbiter::Ssimulacra2,
                crate::xyb::XybMatrix::SPEC,
                2.,
                1,
            );
            let mut dc = DcGroupData::new(bw, bh).unwrap();
            dc.raw_quant_field.as_mut_slice().fill(10);
            for groups in [1, 64] {
                let plan = AcCtxPlan::fixed(speed.effort().square_merges, groups);
                if speed == crate::Speed::Fastest {
                    dc.ac_strategy.set_first(2, 0, STRATEGY_DCT16X16);
                    dc.ac_strategy.set_first(4, 2, STRATEGY_DCT4X4);
                }
                // Asking for order statistics forces the general token walk.
                let run = |stats| {
                    let mut nz = [Image3B::new(32, 32)];
                    let mut tokens = [Vec::new()];
                    let mut quant_dc = Image3S::new(bw, bh);
                    let mut slopes = [(0, 0); 1];
                    let defer = crate::color_correlation::defer_cmap(&ctx);
                    super::write_ac_group(
                        &ctx,
                        &mut super::AcGroupScratch::default(),
                        &image,
                        (0, 0),
                        Rect::new(0, 0, bw, bh),
                        1.,
                        1.,
                        [1.; 3],
                        2.,
                        2,
                        &dc,
                        0,
                        &mut quant_dc,
                        None,
                        0,
                        0,
                        &mut nz,
                        &[0],
                        None,
                        &orders,
                        &[],
                        stats,
                        false,
                        8,
                        None,
                        None,
                        Some(&plan),
                        defer.then_some(&mut slopes[..]),
                        &mut tokens,
                    );
                    let stream = tokens[0]
                        .iter()
                        .map(|t| (t.context, t.value))
                        .collect::<Vec<_>>();
                    assert!(stream.len() > bw * bh * 3);
                    (
                        stream,
                        [0, 1, 2].map(|c| nz[0].plane_data(c).to_vec()),
                        [0, 1, 2].map(|c| quant_dc.plane_data(c).to_vec()),
                        slopes,
                    )
                };
                assert_eq!(run(None), run(Some(&mut OrderStats::new())));
            }
        }
    }

    #[test]
    fn count_ac_only_excludes_the_llf_rectangle() {
        for (cx, cy) in [(1, 1), (2, 1), (2, 2), (4, 2), (4, 4), (8, 4), (8, 8)] {
            let size = cx * cy * 64;
            let stride = cx * 8;
            for period in [1, 3, 11, size + 1] {
                let block: Vec<i32> = (0..size)
                    .map(|k| if k % period == 0 { i32::MIN } else { 0 })
                    .collect();
                let expected = (0..size)
                    .filter(|&k| (k / stride >= cy || k % stride >= cx) && block[k] != 0)
                    .count() as i32;
                assert_eq!(super::num_nonzero_except_llf(&block, cx, cy), expected);
                if size == 64 {
                    assert_eq!(
                        super::num_nonzero_except_dc(block.first_chunk().unwrap()),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn ac_cfl_preserves_chroma_dc_for_every_transform_shape() {
        use super::*;

        let ctx = EncodingContext::default();
        for strategy in [
            STRATEGY_DCT,
            STRATEGY_DCT16X8,
            STRATEGY_DCT8X16,
            STRATEGY_DCT16X16,
            STRATEGY_DCT8X32,
            STRATEGY_DCT32X8,
            STRATEGY_DCT16X32,
            STRATEGY_DCT32X16,
            STRATEGY_DCT32X32,
            STRATEGY_DCT64X32,
            STRATEGY_DCT32X64,
            STRATEGY_DCT64X64,
        ] {
            let w = AcStrategyImage::covered_blocks_x_of(strategy);
            let h = AcStrategyImage::covered_blocks_y_of(strategy);
            let (cx, cy) = (w.max(h), w.min(h));
            let mut y = vec![1.0; w * h * 64];
            for row in y.chunks_exact_mut(cx * 8).take(cy) {
                row[..cx].fill(0.0);
            }
            let mut x: Vec<_> = (0..y.len()).map(|i| (i % 97) as f32 - 41.0).collect();
            let mut b = x.clone();
            let mut expected = vec![f32::NAN; w * h];
            dc_from_coefficients(&ctx, strategy, &x, &mut expected);
            (ctx.apply_cfl)(&mut x, &y, &mut b, [-0.375, 0.0, 1.125]);
            for plane in [&x, &b] {
                let mut after = vec![f32::NAN; w * h];
                dc_from_coefficients(&ctx, strategy, plane, &mut after);
                assert_eq!(after, expected, "strategy {strategy}");
            }
        }
    }

    #[test]
    fn capture_clips_source_and_target_at_independent_origins() {
        use crate::image::Plane;
        use crate::inflated_cost::Footprint;

        let mut source = Plane::<f32>::new(11, 10);
        for (i, value) in source.as_mut_slice().iter_mut().enumerate() {
            *value = (i as f32 - 31.0) / 7.0;
        }
        let mut target = Plane::new_fill(12, 11, -0.0f32);
        let footprint = Footprint::new(16, 16, 8, 8, 8, 8);
        let error: Vec<_> = (0..64).map(|i| i as f32 / -11.0).collect();
        super::capture_reconstruction(&source, &mut target, footprint, (10, 5), &error);
        super::capture_reconstruction(&source, &mut target, footprint, (13, 5), &error);

        for y in 0..11 {
            for x in 0..12 {
                let expected = if (5..7).contains(&y) && x >= 10 {
                    source.row(8 + y - 5)[8 + x - 10] + error[(y - 5) * 8 + x - 10]
                } else {
                    -0.0
                };
                assert_eq!(target.row(y)[x].to_bits(), expected.to_bits());
            }
        }
    }

    /// The SIMD dequantizer must reproduce the scalar levels bit for bit.
    #[test]
    fn luma_dequantization_matches_scalar_bits() {
        let special = [
            0,
            1,
            -1,
            2,
            -3,
            15,
            -16,
            255,
            -256,
            257,
            -32768,
            1 << 24,
            i32::MAX,
            i32::MIN,
        ];
        let levels: [i32; 256] = std::array::from_fn(|i| special[i % special.len()]);
        let matrix: [f32; 256] = std::array::from_fn(|i| 0.013 * (i + 1) as f32);
        let kernel = super::select_dequantize_y();
        for explicit in [true, false] {
            for bias in super::DequantBias::channels(explicit) {
                for scale in [0.013, 1.0, 7.3] {
                    let mut expected = [0.; 256];
                    let mut actual = [f32::NAN; 256];
                    super::dequantize_y_scalar(&levels, &matrix, bias, scale, &mut expected);
                    // SAFETY: the selector checked the kernel's target features.
                    unsafe {
                        kernel(&levels, &matrix, bias, scale, &mut actual);
                    }
                    assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn dequant_bias_tables_match_the_division() {
        use super::DequantBias;
        use std::hint::black_box;
        for explicit in [false, true] {
            for bias in DequantBias::channels(explicit) {
                let numerator = black_box(bias.numerator);
                for quant in -300i32..=300 {
                    let want = match quant.unsigned_abs() {
                        0 => 0.0,
                        1 => bias.one.copysign(quant as f32),
                        _ => quant as f32 - numerator / black_box(quant as f32),
                    };
                    assert_eq!(bias.level(quant).to_bits(), want.to_bits(), "q = {quant}");
                    let level = bias.level_f32(quant as f32);
                    assert_eq!(level.to_bits(), want.to_bits(), "q = {quant} (f32)");
                }
                for quant in [2.5f32, -7.25, 63.5, 1.5, -1.75, 1e9] {
                    let want = quant - numerator / black_box(quant);
                    assert_eq!(
                        bias.level_f32(quant).to_bits(),
                        want.to_bits(),
                        "q = {quant}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "extraslow")]
    #[test]
    fn layout_rollback_restores_cell_ages_without_hiding_pending_changes() {
        use super::AcBlockCache;
        use crate::image::Image3F;

        let mut memo = AcBlockCache::new(3, 2, 23, 13);
        let mut dst = Image3F::new(23, 13);
        // The incumbent is synced to epoch 1. A change from epoch 2 is
        // still outstanding when the trial snapshots the right two columns.
        memo.epoch = 2;
        memo.cell_gen.fill(1);
        memo.cell_gen[5] = 2;
        memo.recon.plane_row_mut(1, 12)[22] = 0.25;
        let before = memo.snapshot(1, 0, 2, 2);
        memo.epoch += 1;
        memo.cell_gen.fill(3);
        memo.row_gen[..2].fill(3);
        memo.recon.plane_row_mut(1, 12)[22] = 0.5;
        memo.recon.plane_row_mut(0, 1)[0] = 1.0;
        memo.restore(&before);

        assert_eq!(memo.cell_gen, [3, 1, 1, 3, 1, 2]);
        assert_eq!(memo.sync_into(1, &mut dst, 0, 0), Some((0, 0, 23, 13)));
        assert_eq!(dst.plane_row(1, 12)[22], 0.25);
        assert_eq!(dst.plane_row(0, 1)[0], 1.0);
    }

    #[cfg(feature = "extraslow")]
    #[test]
    fn block_memo_compaction_preserves_all_streams_and_snapshot_rollback() {
        use super::AcBlockCache;
        use crate::entropy::Token;

        let mut memo = AcBlockCache::new(2, 2, 16, 16);
        memo.tokens = vec![Vec::new(); 3];
        memo.live_tokens = vec![0; 3];
        memo.spans = vec![(0, 0); 4 * 3 * 3];
        let write = |memo: &mut AcBlockCache, cell: usize, version: u32| {
            for c in 0..3 {
                for s in 0..3 {
                    let arena = &mut memo.tokens[s];
                    let start = arena.len() as u32;
                    // Include empty spans and different lengths across streams.
                    let len = (cell + c + s) * (47 + version as usize % 11);
                    arena.extend(
                        (0..len)
                            .map(|i| Token::new((cell * 3 + c) as u32, version * 1000 + i as u32)),
                    );
                    memo.set_span(s, (cell * 3 + c) * 3 + s, (start, len as u32));
                }
            }
        };
        let read = |memo: &AcBlockCache| -> Vec<Vec<(u32, u32)>> {
            memo.spans
                .iter()
                .enumerate()
                .map(|(i, &(start, len))| {
                    memo.tokens[i % 3][start as usize..(start + len) as usize]
                        .iter()
                        .map(|t| (t.context, t.value))
                        .collect()
                })
                .collect()
        };
        for version in 0..80 {
            write(&mut memo, version as usize % 4, version);
            let expected = read(&memo);
            memo.compact_tokens();
            assert_eq!(read(&memo), expected);
            for s in 0..3 {
                let live: usize = memo.spans[s..]
                    .iter()
                    .step_by(3)
                    .map(|&(_, len)| len as usize)
                    .sum();
                assert_eq!(live, memo.live_tokens[s]);
                assert!(memo.tokens[s].len() <= (2 * live).max(4096));
            }
        }
        // Snapshot offsets must remain valid until restore, even though the
        // trial appends replacements both inside and outside the saved region.
        let before = read(&memo);
        let snapshot = memo.snapshot(1, 0, 1, 1);
        write(&mut memo, 1, 100);
        write(&mut memo, 2, 101);
        let changed = read(&memo);
        memo.restore(&snapshot);
        drop(snapshot);
        memo.compact_tokens();
        let restored = read(&memo);
        assert_eq!(&restored[9..18], &before[9..18]);
        assert_eq!(&restored[18..27], &changed[18..27]);
        for s in 0..3 {
            let live: usize = restored[s..].iter().step_by(3).map(Vec::len).sum();
            assert_eq!(memo.live_tokens[s], live);
        }

        // An entirely dead stream releases its old arena too.
        memo.spans.fill((0, 0));
        memo.live_tokens.fill(0);
        for arena in &mut memo.tokens {
            arena.resize(8192, Token::new(0, 0));
        }
        memo.compact_tokens();
        assert!(memo.tokens.iter().all(|arena| arena.capacity() == 0));
        AcBlockCache::new(0, 0, 0, 0).compact_tokens();
    }

    /// A warm block memo must reproduce a fresh evaluation of the same
    /// candidate: tokens, quantized DC and the unrounded source DC, on full
    /// hits and when only B misses (a B matrix-scale change keeps Y cached).
    #[cfg(feature = "extraslow")]
    #[test]
    fn block_memo_matches_fresh_evaluation_on_partial_and_full_hits() {
        use super::{AcBlockCache, AcGroupScratch, SourceDc, write_ac_group};
        use crate::coeff_order::CoeffOrders;
        use crate::dc_group_data::DcGroupData;
        use crate::encoding_context::EncodingContext;
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};
        use crate::image::{Image3B, Image3F, Image3S, Plane, Rect};
        use crate::xyb::rgb_to_xyb_pixel_f32;

        let ctx = EncodingContext::new(
            crate::Speed::Slow,
            crate::Arbiter::Ssimulacra2,
            crate::xyb::XybMatrix::SPEC,
            2.0,
            1,
        );
        assert!(ctx.speed.effort().clip_continuation);
        // Black/white edges at a different column in every 8x8 block.
        let (w, h) = (56, 40);
        let black = rgb_to_xyb_pixel_f32(&ctx.xyb, 0.0, 0.0, 0.0);
        let white = rgb_to_xyb_pixel_f32(&ctx.xyb, 1.0, 1.0, 1.0);
        let mut image = Image3F::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let edge = (x / 8 + y / 8) % 7 + 1;
                let (vx, vy, vb) = if x % 8 < edge { black } else { white };
                image.plane_row_mut(0, y)[x] = vx;
                image.plane_row_mut(1, y)[x] = vy;
                image.plane_row_mut(2, y)[x] = vb;
            }
        }
        let (bw, bh) = (w / 8, h / 8);
        let orders = CoeffOrders::natural();
        let samples: Vec<_> = (0..4096).map(|i| Token::new(i % 2, i % 17)).collect();
        let mut code = build_entropy_code_no_cluster(&samples, 2, &mut Vec::new());
        // Use fractional ANS prices so row reuse has to reproduce more
        // than just the integer lengths of a prefix code.
        let mut histograms = [
            crate::entropy::Histogram::new(),
            crate::entropy::Histogram::new(),
        ];
        for t in &samples {
            histograms[t.context as usize].add(t.value);
        }
        code.ans_histograms = crate::entropy::build_ans_code_parts(&histograms, false).0;
        code.use_prefix_code = false;
        code.context_map = (0..crate::ac_context::K_NUM_FINE_AC_CONTEXTS)
            .map(|i| (i % 2) as u8)
            .collect();
        let prices = FrozenTokenPrices::new(&code);
        let run = |dc: &DcGroupData, b_scale: u32, memo: Option<&mut AcBlockCache>| {
            ctx.set_b_qm_scale(b_scale);
            let mut scratch = AcGroupScratch::default();
            let mut quant_dc = Image3S::new(bw, bh);
            let mut source = SourceDc {
                y: Plane::new(bw, bh),
                b: Plane::new(bw, bh),
                x: Plane::new(bw, bh),
            };
            let mut nzeros = vec![Image3B::new(32, 32)];
            let mut tokens = vec![Vec::new()];
            let mut starts = Vec::new();
            let mut memo = memo;
            let mut recon = match memo.as_deref_mut() {
                Some(m) => std::mem::replace(m.recon_mut(), Image3F::new(0, 0)),
                None => Image3F::new(w, h),
            };
            write_ac_group(
                &ctx,
                &mut scratch,
                &image,
                (0, 0),
                Rect::new(0, 0, bw, bh),
                1.0,
                1.0,
                [1.0; 3],
                2.0,
                2,
                dc,
                0,
                &mut quant_dc,
                Some(&mut source),
                0,
                0,
                &mut nzeros,
                &[0],
                Some(&prices),
                &orders,
                &[],
                None,
                false,
                8,
                Some((&mut recon, 0, Some(&mut starts))),
                memo.as_deref_mut(),
                None,
                None,
                &mut tokens,
            );
            if let Some(m) = memo {
                *m.recon_mut() = recon;
            }
            let bits =
                |p: &Plane<f32>| p.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            (
                tokens[0]
                    .iter()
                    .map(|t| (t.context, t.value))
                    .collect::<Vec<_>>(),
                [0, 1, 2].map(|c| quant_dc.plane_data(c).to_vec()),
                [bits(&source.x), bits(&source.y), bits(&source.b)],
            )
        };
        for qf in [6u8, 10, 16] {
            let mut dc = DcGroupData::new(bw, bh).unwrap();
            dc.raw_quant_field.as_mut_slice().fill(qf);
            dc.ac_strategy
                .set_first(0, 0, crate::dc_group_data::STRATEGY_DCT16X16);
            let mut memo = AcBlockCache::new(bw, bh, w, h);
            let warm = run(&dc, 6, Some(&mut memo));
            assert_eq!(warm, run(&dc, 6, None), "cold memo, qf {qf}");
            for b_scale in [7, 7] {
                let fresh = run(&dc, b_scale, None);
                assert_eq!(
                    run(&dc, b_scale, Some(&mut memo)),
                    fresh,
                    "qf {qf} b {b_scale}"
                );
            }
            // A fully cached trial emits no tokens. It must still propagate
            // the context across every covered cell and publish the same DC.
            let full = run(&dc, 7, None);
            let mut price = 0.0;
            for (x, y, _) in dc.ac_strategy.iter_first_blocks() {
                for c in [1, 0, 2] {
                    price += f64::from(memo.bits[y * bw + x][c]);
                }
            }
            memo.trial = true;
            let trial = run(&dc, 7, Some(&mut memo));
            assert!(trial.0.is_empty());
            assert_eq!(trial.1, full.1);
            assert_eq!(trial.2, full.2);
            assert_eq!(memo.trial_bits.to_bits(), price.to_bits());
            assert_ne!(price.fract(), 0.0);
            memo.trial_bits = 0.0;
            assert_eq!(run(&dc, 7, Some(&mut memo)), trial);
            assert_eq!(memo.trial_bits.to_bits(), price.to_bits());

            // Split a 16x16, then undo it. Compare both trials to a memo
            // that checks every key, including the rows below the edit.
            let mut control = AcBlockCache::new(bw, bh, w, h);
            run(&dc, 7, Some(&mut control));
            control.trial = true;
            let saved = memo.snapshot(0, 0, 2, 2);
            let control_saved = control.snapshot(0, 0, 2, 2);
            let layout = dc.ac_strategy.save_region(0, 0, 2, 2);
            for y in 0..2 {
                for x in 0..2 {
                    dc.ac_strategy
                        .set_first(x, y, crate::dc_group_data::STRATEGY_DCT);
                }
            }
            memo.invalidate(0, 0, 2, 2);
            control.invalidate(0, 0, 2, 2);
            let compare =
                |dc: &DcGroupData, memo: &mut AcBlockCache, control: &mut AcBlockCache| {
                    assert!(memo.trial_rows[..3].iter().all(Option::is_none));
                    assert!(memo.trial_rows[3..bh].iter().all(Option::is_some));
                    control.trial_rows.fill(None);
                    control.trial_bits = 0.0;
                    memo.trial_bits = 0.0;
                    assert_eq!(run(dc, 7, Some(memo)), run(dc, 7, Some(control)));
                    assert_eq!(memo.trial_bits.to_bits(), control.trial_bits.to_bits());
                    assert_eq!(memo.nz_shift, control.nz_shift);
                };
            compare(&dc, &mut memo, &mut control);
            dc.ac_strategy.restore_region(0, 0, 2, &layout);
            memo.restore(&saved);
            control.restore(&control_saved);
            compare(&dc, &mut memo, &mut control);
            memo.trial = false;
            assert_eq!(run(&dc, 7, Some(&mut memo)), full);
        }
    }

    #[test]
    fn pass_split_sums_back_and_rounds_toward_zero() {
        for shifts in [&[1, 0][..], &[2, 0], &[3, 0], &[2, 1, 0], &[3, 2, 1, 0]] {
            for c in -40..=40 {
                let sent: Vec<i32> = (0..shifts.len())
                    .map(|p| super::pass_coefficient(c, shifts, p))
                    .collect();
                let sum: i32 = sent.iter().zip(shifts).map(|(&v, &s)| v << s).sum();
                assert_eq!(sum, c, "{shifts:?} {c}");
                assert!(sent.iter().all(|&v| v == 0 || v.signum() == c.signum()));
                assert_eq!(sent[0], c.signum() * (c.abs() >> shifts[0]));
            }
        }
    }

    use super::{
        QuantizeDcMethods, quantize_dc_cfl_scalar, quantize_dc_scalar, selected_quantize_dc_methods,
    };

    fn check_dc_quantizers(methods: QuantizeDcMethods) {
        let input = [
            f32::NEG_INFINITY,
            -40_000.5,
            -32_768.5,
            -3.5,
            -2.5,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            2.5,
            3.5,
            32_767.0,
            32_767.5,
            40_000.5,
            f32::INFINITY,
            f32::NAN,
            11.25,
        ];
        let y_quant = [
            -31i16, -29, -23, -19, -17, -13, -11, -7, -5, -3, 2, 4, 8, 10, 14, 16, 20, 22, 26,
        ];
        let input: Vec<f32> = (0..260).map(|i| input[i % input.len()]).collect();
        let y_quant: Vec<i16> = (0..260).map(|i| y_quant[i % y_quant.len()]).collect();

        for len in (0..=33).chain([63, 64, 65, 127, 128, 129, 257]) {
            for offset in [0, 1, 3] {
                let input = &input[offset..offset + len];
                let y_quant = &y_quant[offset..offset + len];
                for scale in [0.0, 0.5, 1.0, -1.25] {
                    let mut want = vec![0x1234i16; len + offset + 2];
                    let mut got = want.clone();
                    quantize_dc_scalar(input, scale, &mut want[offset..offset + len]);
                    (methods.quantize)(input, scale, &mut got[offset..offset + len]);
                    assert_eq!(
                        got, want,
                        "plain DC length {len}, offset={offset}, scale={scale}"
                    );

                    for cfl in [0.0, 0.5, -0.75] {
                        quantize_dc_cfl_scalar(
                            input,
                            y_quant,
                            scale,
                            cfl,
                            &mut want[offset..offset + len],
                        );
                        (methods.quantize_cfl)(
                            input,
                            y_quant,
                            scale,
                            cfl,
                            &mut got[offset..offset + len],
                        );
                        assert_eq!(
                            got, want,
                            "CfL DC length {len}, offset={offset}, scale={scale}, cfl={cfl}"
                        );
                    }
                }
            }
        }

        check_dc_i32_quantizers(methods);
    }

    fn check_dc_i32_quantizers(methods: QuantizeDcMethods) {
        let special = [
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            -0.0,
            0.0,
            -0.5,
            0.5,
            -1.5,
            1.5,
            -2.5,
            2.5,
            f32::from_bits(0.5f32.to_bits() - 1),
            f32::from_bits(0.5f32.to_bits() + 1),
            -f32::from_bits(0.5f32.to_bits() - 1),
            -f32::from_bits(0.5f32.to_bits() + 1),
            -65_535.5,
            65_535.5,
            f32::from_bits(2_147_483_648.0f32.to_bits() - 1),
            2_147_483_648.0,
            -2_147_483_648.0,
            -4_294_967_296.0,
        ];
        let input: Vec<f32> = (0..257)
            .map(|i| {
                if i % 3 == 0 {
                    special[i / 3 % special.len()]
                } else {
                    f32::from_bits(0x3b00_0000 + (i as u32 * 7919) % 0x1000_0000)
                        * if i % 2 == 0 { 1.0 } else { -1.0 }
                }
            })
            .collect();
        let y_quant: Vec<i32> = (0..257)
            .map(|i| match i % 7 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => (i * 7919) - 900_000,
            })
            .collect();
        for len in (0..=33).chain([63, 64, 65, 127, 128, 129, 257]) {
            for scale in [0.0, -0.0, 0.5, 1.0, -1.25, 1.137, 65535.0] {
                let mut want = vec![0x1234_5678i32; len + 2];
                let mut got = want.clone();
                super::quantize_dc_i32_scalar(&input[..len], scale, &mut want[1..=len]);
                (methods.quantize_i32)(&input[..len], scale, &mut got[1..=len]);
                assert_eq!(got, want, "wide DC length {len}, scale={scale}");
                for cfl in [0.0, -0.0, 0.5, -0.75, 0.137] {
                    super::quantize_dc_cfl_i32_scalar(
                        &input[..len],
                        &y_quant[..len],
                        scale,
                        cfl,
                        &mut want[1..=len],
                    );
                    (methods.quantize_cfl_i32)(
                        &input[..len],
                        &y_quant[..len],
                        scale,
                        cfl,
                        &mut got[1..=len],
                    );
                    assert_eq!(got, want, "wide CfL length {len}, scale={scale}, cfl={cfl}");
                }
            }
        }
    }

    #[test]
    fn selected_dc_quantizers_match_scalar() {
        check_dc_quantizers(selected_quantize_dc_methods());
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[test]
    fn avx2_dc_quantizers_match_scalar() {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            check_dc_quantizers(QuantizeDcMethods {
                quantize: |input, scale, output| unsafe {
                    crate::avx::quantize_dc_avx2(input, scale, output)
                },
                quantize_cfl: |input, y_quant, scale, cfl, output| unsafe {
                    crate::avx::quantize_dc_cfl_avx2(input, y_quant, scale, cfl, output)
                },
                quantize_i32: |input, scale, output| unsafe {
                    crate::avx::quantize_dc_i32_avx2(input, scale, output)
                },
                quantize_cfl_i32: |input, y_quant, scale, cfl, output| unsafe {
                    crate::avx::quantize_dc_cfl_i32_avx2(input, y_quant, scale, cfl, output)
                },
            });
        }
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    #[test]
    fn sse41_dc_quantizers_match_scalar() {
        if std::is_x86_feature_detected!("sse4.1") {
            check_dc_quantizers(QuantizeDcMethods {
                quantize: |input, scale, output| unsafe {
                    crate::sse::quantize_dc_sse41(input, scale, output)
                },
                quantize_cfl: |input, y_quant, scale, cfl, output| unsafe {
                    crate::sse::quantize_dc_cfl_sse41(input, y_quant, scale, cfl, output)
                },
                quantize_i32: |input, scale, output| unsafe {
                    crate::sse::quantize_dc_i32_sse41(input, scale, output)
                },
                quantize_cfl_i32: |input, y_quant, scale, cfl, output| unsafe {
                    crate::sse::quantize_dc_cfl_i32_sse41(input, y_quant, scale, cfl, output)
                },
            });
        }
    }
}
