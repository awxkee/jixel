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

use super::ac_strategy::neon_log2p1_f32;
use crate::image::Image3F;
use crate::inflated_cost::{
    LumaPhase, RateLog2Lut, ReconCost, ReconDistInput, ReconErrorKernels, ReconKernels,
    recon_chroma_phase_with_kernels, recon_dist_and_rate_with_kernels,
    recon_luma_phase_with_kernels, validate_ssim_inputs,
};
use std::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
fn clamp01_f32x4(value: float32x4_t) -> float32x4_t {
    vminq_f32(vmaxq_f32(value, vdupq_n_f32(0.0)), vdupq_n_f32(1.0))
}

#[inline]
#[target_feature(enable = "neon")]
fn xyb_to_oklab_f32x4(
    matrix: &crate::xyb::XybMatrix,
    x: float32x4_t,
    y: float32x4_t,
    b: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t) {
    let cube = |value: float32x4_t| {
        let value = vsubq_f32(value, vdupq_n_f32(crate::xyb::NEG_BIAS_CBRT));
        vsubq_f32(
            vmulq_f32(vmulq_f32(value, value), value),
            vdupq_n_f32(crate::xyb::OPSIN_BIAS),
        )
    };
    let mixed0 = cube(vaddq_f32(y, x));
    let mixed1 = cube(vsubq_f32(y, x));
    let mixed2 = cube(b);
    let inverse_row = |offset: usize| {
        let mut value = vmulq_n_f32(mixed2, matrix.inv[offset + 2]);
        value = vfmaq_n_f32(value, mixed1, matrix.inv[offset + 1]);
        vfmaq_n_f32(value, mixed0, matrix.inv[offset])
    };
    let r = inverse_row(0);
    let g = inverse_row(3);
    let b = inverse_row(6);
    let zero = vdupq_n_f32(0.0);
    let rgb_row = |cr: f32, cg: f32, cb: f32| {
        let mut value = vmulq_n_f32(b, cb);
        value = vfmaq_n_f32(value, g, cg);
        vmaxq_f32(vfmaq_n_f32(value, r, cr), zero)
    };
    let l = rgb_row(0.412_221_46, 0.536_332_55, 0.051_445_995);
    let m = rgb_row(0.211_903_5, 0.680_699_5, 0.107_396_96);
    let s = rgb_row(0.088_302_46, 0.281_718_85, 0.629_978_7);
    let (l, m, s) = super::xyb::vcbrtq_fast3_positive_f32(l, m, s);
    let lab_row = |cl: f32, cm: f32, cs: f32| {
        let mut value = vmulq_n_f32(s, cs);
        value = vfmaq_n_f32(value, m, cm);
        vfmaq_n_f32(value, l, cl)
    };
    (
        lab_row(0.210_454_26, 0.793_617_8, -0.004_072_047),
        lab_row(1.977_998_5, -2.428_592_2, 0.450_593_7),
        lab_row(0.025_904_037, 0.782_771_77, -0.808_675_77),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn shifted_right_f32x4(value: float32x4_t) -> float32x4_t {
    let shifted = vextq_f32::<1>(value, value);
    vsetq_lane_f32::<3>(vgetq_lane_f32::<3>(value), shifted)
}

/// # Safety
/// The caller must ensure NEON is available and the input slices cover the block.
#[target_feature(enable = "neon")]
pub(crate) fn rgb_hue_chroma_edge_loss_neon(
    opsin: &Image3F,
    px: usize,
    py: usize,
    width: usize,
    height: usize,
    spatial_error: [&[f32]; 3],
    matrix: &crate::xyb::XybMatrix,
) -> f32 {
    if width == 0 || height == 0 {
        return 0.0;
    }
    let Some(end_x) = px.checked_add(width) else {
        return crate::inflated_cost::rgb_hue_chroma_edge_loss_scalar(
            opsin,
            px,
            py,
            width,
            height,
            spatial_error,
            matrix,
        );
    };
    let Some(end_y) = py.checked_add(height) else {
        return crate::inflated_cost::rgb_hue_chroma_edge_loss_scalar(
            opsin,
            px,
            py,
            width,
            height,
            spatial_error,
            matrix,
        );
    };
    if end_x > opsin.xsize() || end_y > opsin.ysize() || !width.is_multiple_of(4) {
        return crate::inflated_cost::rgb_hue_chroma_edge_loss_scalar(
            opsin,
            px,
            py,
            width,
            height,
            spatial_error,
            matrix,
        );
    }

    let zero = vdupq_n_f32(0.0);
    let mut sum = zero;
    for y in 0..height {
        let rows = [
            opsin.plane_row(0, py + y),
            opsin.plane_row(1, py + y),
            opsin.plane_row(2, py + y),
        ];
        let below = if y + 1 < height {
            [
                opsin.plane_row(0, py + y + 1),
                opsin.plane_row(1, py + y + 1),
                opsin.plane_row(2, py + y + 1),
            ]
        } else {
            rows
        };
        let error_offset = y * width;
        for x in (0..width).step_by(4) {
            let p = px + x;
            let sx = unsafe { vld1q_f32(rows[0].as_ptr().add(p)) };
            let sy = unsafe { vld1q_f32(rows[1].as_ptr().add(p)) };
            let sb = unsafe { vld1q_f32(rows[2].as_ptr().add(p)) };
            let (rx, ry, rb) = if x + 4 < width {
                (
                    unsafe { vld1q_f32(rows[0].as_ptr().add(p + 1)) },
                    unsafe { vld1q_f32(rows[1].as_ptr().add(p + 1)) },
                    unsafe { vld1q_f32(rows[2].as_ptr().add(p + 1)) },
                )
            } else {
                (
                    shifted_right_f32x4(sx),
                    shifted_right_f32x4(sy),
                    shifted_right_f32x4(sb),
                )
            };
            let bx = unsafe { vld1q_f32(below[0].as_ptr().add(p)) };
            let by = unsafe { vld1q_f32(below[1].as_ptr().add(p)) };
            let bb = unsafe { vld1q_f32(below[2].as_ptr().add(p)) };
            let cb = vsubq_f32(sb, sy);
            let horizontal = vaddq_f32(
                vabsq_f32(vsubq_f32(rx, sx)),
                vabsq_f32(vsubq_f32(vsubq_f32(rb, ry), cb)),
            );
            let vertical = vaddq_f32(
                vabsq_f32(vsubq_f32(bx, sx)),
                vabsq_f32(vsubq_f32(vsubq_f32(bb, by), cb)),
            );
            let edge_risk = clamp01_f32x4(vmulq_n_f32(
                vsubq_f32(vmaxq_f32(horizontal, vertical), vdupq_n_f32(0.006)),
                1.0 / 0.030,
            ));
            let e = error_offset + x;
            let ex = unsafe { vld1q_f32(spatial_error[0].as_ptr().add(e)) };
            let ey = unsafe { vld1q_f32(spatial_error[1].as_ptr().add(e)) };
            let eb = unsafe { vld1q_f32(spatial_error[2].as_ptr().add(e)) };
            let (source_l, source_a, source_b) = xyb_to_oklab_f32x4(matrix, sx, sy, sb);
            let (recon_l, recon_a, recon_b) = xyb_to_oklab_f32x4(
                matrix,
                vsubq_f32(sx, ex),
                vsubq_f32(sy, ey),
                vsubq_f32(sb, eb),
            );
            let _ = recon_l;
            let source_chroma =
                vsqrtq_f32(vfmaq_f32(vmulq_f32(source_b, source_b), source_a, source_a));
            let radial_error = vdivq_f32(
                vfmaq_f32(
                    vmulq_f32(source_b, vsubq_f32(source_b, recon_b)),
                    source_a,
                    vsubq_f32(source_a, recon_a),
                ),
                vmaxq_f32(source_chroma, vdupq_n_f32(1e-4)),
            );
            let brightness_risk = clamp01_f32x4(vmulq_n_f32(
                vsubq_f32(
                    vsubq_f32(source_l, vdupq_n_f32(0.35)),
                    vminq_f32(source_b, zero),
                ),
                1.0 / 0.40,
            ));
            let chroma_risk = clamp01_f32x4(vmulq_n_f32(
                vsubq_f32(source_chroma, vdupq_n_f32(0.03)),
                1.0 / 0.12,
            ));
            let risk = vmulq_f32(vmulq_f32(edge_risk, brightness_risk), chroma_risk);
            let desaturation = vmaxq_f32(radial_error, zero);
            let perpendicular = vdivq_f32(
                vsubq_f32(vmulq_f32(source_a, recon_b), vmulq_f32(source_b, recon_a)),
                vaddq_f32(source_chroma, vdupq_n_f32(1e-4)),
            );
            let penalty = vfmaq_n_f32(
                vmulq_f32(desaturation, desaturation),
                vmulq_f32(perpendicular, perpendicular),
                0.75,
            );
            sum = vfmaq_f32(sum, risk, penalty);
        }
    }
    vaddvq_f32(sum)
}

#[inline]
#[target_feature(enable = "neon")]
fn combine_error_x4(spatial: &[f32; 4], luma: &[f32; 4], factor: f32, combined: &mut [f32; 4]) {
    let spatial = unsafe { vld1q_f32(spatial.as_ptr()) };
    let luma = unsafe { vld1q_f32(luma.as_ptr()) };
    let value = vfmaq_n_f32(spatial, luma, factor);
    unsafe { vst1q_f32(combined.as_mut_ptr(), value) };
}

/// # Safety
/// The caller must ensure NEON is available.
#[target_feature(enable = "neon")]
pub(crate) fn combine_error_neon(spatial: &[f32], luma: &[f32], factor: f32, combined: &mut [f32]) {
    debug_assert_eq!(spatial.len(), luma.len());
    debug_assert_eq!(spatial.len(), combined.len());
    let (spatial16, spatial_tail) = spatial.as_chunks::<16>();
    let (luma16, luma_tail) = luma.as_chunks::<16>();
    let (combined16, combined_tail) = combined.as_chunks_mut::<16>();

    for ((spatial, luma), combined) in spatial16.iter().zip(luma16).zip(combined16) {
        let [s0, s1, s2, s3] = spatial.as_chunks::<4>().0 else {
            unreachable!()
        };
        let [l0, l1, l2, l3] = luma.as_chunks::<4>().0 else {
            unreachable!()
        };
        let [c0, c1, c2, c3] = combined.as_chunks_mut::<4>().0 else {
            unreachable!()
        };
        combine_error_x4(s0, l0, factor, c0);
        combine_error_x4(s1, l1, factor, c1);
        combine_error_x4(s2, l2, factor, c2);
        combine_error_x4(s3, l3, factor, c3);
    }

    let (spatial4, spatial_remainder) = spatial_tail.as_chunks::<4>();
    let (luma4, luma_remainder) = luma_tail.as_chunks::<4>();
    let (combined4, combined_remainder) = combined_tail.as_chunks_mut::<4>();
    for ((spatial, luma), combined) in spatial4.iter().zip(luma4).zip(combined4) {
        combine_error_x4(spatial, luma, factor, combined);
    }
    if !spatial_remainder.is_empty() {
        let mut spatial = [0.0; 4];
        let mut luma = [0.0; 4];
        let mut combined = [0.0; 4];
        spatial[..spatial_remainder.len()].copy_from_slice(spatial_remainder);
        luma[..luma_remainder.len()].copy_from_slice(luma_remainder);
        combine_error_x4(&spatial, &luma, factor, &mut combined);
        combined_remainder.copy_from_slice(&combined[..combined_remainder.len()]);
    }
}

/// # Safety
/// AArch64 NEON must be available. All slice bounds are validated before loads.
#[target_feature(enable = "neon")]
pub(crate) fn recon_dist_and_rate_neon(
    scratch: &mut [[f32; 4096]; 8],
    input: &ReconDistInput<'_>,
    error: &ReconErrorKernels,
) -> ReconCost {
    recon_dist_and_rate_neon_impl::<true>(scratch, input, error)
}

/// Luma phase of `recon_dist_and_rate_neon`.
#[target_feature(enable = "neon")]
pub(crate) fn recon_luma_phase_neon(
    scratch: &mut [[f32; 4096]; 8],
    input: &ReconDistInput<'_>,
    error: &ReconErrorKernels,
) -> LumaPhase {
    recon_luma_phase_with_kernels(scratch, input, &neon_kernels::<true>(input, error))
}

/// Chroma phase of `recon_dist_and_rate_neon`.
#[target_feature(enable = "neon")]
pub(crate) fn recon_chroma_phase_neon(
    scratch: &mut [[f32; 4096]; 8],
    input: &ReconDistInput<'_>,
    error: &ReconErrorKernels,
    luma: LumaPhase,
) -> ReconCost {
    recon_chroma_phase_with_kernels(scratch, input, &neon_kernels::<true>(input, error), luma)
}

fn neon_kernels<'a, const BIASED: bool>(
    input: &ReconDistInput<'_>,
    error: &'a ReconErrorKernels,
) -> ReconKernels<'a> {
    ReconKernels {
        quantize: if input.quantization.mode == crate::inflated_cost::ReconMode::Fixed {
            match (input.transform.blocks_x, input.transform.blocks_y) {
                (1, 1) => recon_quantize_neon::<BIASED, true, 1, 1>,
                (2, 1) => recon_quantize_neon::<BIASED, true, 2, 1>,
                (2, 2) => recon_quantize_neon::<BIASED, true, 2, 2>,
                (4, 4) => recon_quantize_neon::<BIASED, true, 4, 4>,
                _ => recon_quantize_neon::<BIASED, true, 0, 0>,
            }
        } else {
            recon_quantize_neon::<BIASED, false, 0, 0>
        },
        ssim: ssim_deficit_neon::<true>,
        error,
    }
}

#[target_feature(enable = "neon")]
fn recon_dist_and_rate_neon_impl<const BIASED: bool>(
    scratch: &mut [[f32; 4096]; 8],
    input: &ReconDistInput<'_>,
    error: &ReconErrorKernels,
) -> ReconCost {
    recon_dist_and_rate_with_kernels(scratch, input, &neon_kernels::<BIASED>(input, error))
}

/// The biased, rate-free coefficient error of `recon_quantize_scalar`, bit
/// for bit (the coefficient model's luma error before rebasing CfL).
pub(crate) const RECON_QUANTIZE_ERROR_NEON: crate::inflated_cost::ReconQuantizeFn =
    recon_quantize_neon::<true, false, 0, 0>;

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn recon_quantize_neon<
    const BIASED: bool,
    const COMPUTE_RATE: bool,
    const X: usize,
    const Y: usize,
>(
    coeff: &[f32],
    inv: &[f32],
    matrix: &[f32],
    quant_scale: f32,
    bias: crate::group::DequantBias,
    thresholds: &[f32; 4],
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    coeff_error: &mut [f32],
    _rate_log2_lut: &RateLog2Lut,
    scan_pos: &[u32],
    levels: &mut [i32],
) -> f32 {
    use super::ac_strategy::{SmallLevelIndex, SmallLevelTables};
    let (width, height, half, cx, cy) = if X == 0 {
        (width, height, half, cx, cy)
    } else {
        (8 * X, 8 * Y, 4 * X, X, Y)
    };
    let n = width
        .checked_mul(height)
        .expect("coefficient size overflow");
    // Two vectors per step on the rate path; `half` is a vector boundary.
    assert!(width.is_multiple_of(8) && half.is_multiple_of(4));
    assert!(levels.is_empty() || (!COMPUTE_RATE && levels.len() >= n));
    assert!(coeff.len() >= n && inv.len() >= n && matrix.len() >= n && coeff_error.len() >= n);
    assert!(!COMPUTE_RATE || scan_pos.len() >= n);
    let scale = vdupq_n_f32(quant_scale);
    let inv_scale = vdupq_n_f32(1.0 / quant_scale);
    let zero = vdupq_n_f32(0.0);
    let all = vdupq_n_u32(u32::MAX);
    let lanes = unsafe { vld1q_u32([0, 1, 2, 3].as_ptr()) };
    let mut nonzero_acc = vdupq_n_u32(0);
    let mut magnitude_bits = vdupq_n_f32(0.0);
    let mut scan_acc = vdupq_n_u32(0);
    if !COMPUTE_RATE {
        // Without the rate there is nothing to skip: the branch-free
        // one-vector loop is the fastest shape for this path.
        for (y, (((coeff_row, inv_row), matrix_row), error_row)) in coeff
            .chunks_exact(width)
            .zip(inv.chunks_exact(width))
            .zip(matrix.chunks_exact(width))
            .zip(coeff_error.chunks_exact_mut(width))
            .take(height)
            .enumerate()
        {
            let yfix = if y >= height / 2 { 2 } else { 0 };
            for (chunk_x, (((coeff4, inv4), matrix4), error4)) in coeff_row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(inv_row.as_chunks::<4>().0.iter())
                .zip(matrix_row.as_chunks::<4>().0.iter())
                .zip(error_row.as_chunks_mut::<4>().0.iter_mut())
                .enumerate()
            {
                let x = chunk_x * 4;
                let threshold = vdupq_n_f32(if x >= half {
                    thresholds[yfix + 1]
                } else {
                    thresholds[yfix]
                });
                let coeff_v = unsafe { vld1q_f32(coeff4.as_ptr()) };
                let inv_v = unsafe { vld1q_f32(inv4.as_ptr()) };
                let denominator = vmulq_f32(inv_v, scale);
                let scaled = vmulq_f32(denominator, coeff_v);
                let keep = vcgeq_f32(vabsq_f32(scaled), threshold);
                // Ties-away rounding, matching the real quantizer (vcvtaq/fast_round).
                let quantized = vreinterpretq_f32_u32(vandq_u32(
                    vreinterpretq_u32_f32(vrndaq_f32(scaled)),
                    keep,
                ));
                let dequantized = if BIASED {
                    super::ac_strategy::neon_dequantized_level_f32(quantized, bias)
                } else {
                    quantized
                };
                // Back to the coefficient domain by the forward matrix (no division).
                let matrix_v = unsafe { vld1q_f32(matrix4.as_ptr()) };
                let error = vmulq_f32(
                    vsubq_f32(scaled, dequantized),
                    vmulq_f32(matrix_v, inv_scale),
                );
                let active = if y < cy && x < cx {
                    vcgeq_u32(
                        vaddq_u32(vdupq_n_u32(x as u32), lanes),
                        vdupq_n_u32(cx as u32),
                    )
                } else {
                    all
                };
                if !levels.is_empty() {
                    // SAFETY: levels spans at least width * height entries.
                    // This complete vector lies within row y, like the error store.
                    unsafe {
                        vst1q_s32(
                            levels.as_mut_ptr().add(y * width + x),
                            vcvtq_s32_f32(vbslq_f32(active, quantized, zero)),
                        );
                    }
                }
                unsafe { vst1q_f32(error4.as_mut_ptr(), vbslq_f32(active, error, zero)) };
            }
        }
        return 0.0;
    }
    // Walk complete groups of eight in the original order. The common
    // dimensions make the quadrant and low-frequency masks constant.
    let split = width * (height / 2);
    let llf_end = width * cy.min(height);
    let mut next_x = 0;
    // A magnitude contributes a nonzero integer iff it meets both
    // the deadzone and half a step, since ties round away from zero.
    let nonzero_thresholds = thresholds.map(|t| if t < 0.5 { 0.5 } else { t });
    let tables = SmallLevelTables::new(&bias);
    for (i, (((coeff8, inv8), matrix8), error8)) in coeff[..n]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(inv[..n].as_chunks::<8>().0)
        .zip(matrix[..n].as_chunks::<8>().0)
        .zip(coeff_error[..n].as_chunks_mut::<8>().0)
        .enumerate()
    {
        let offset = i * 8;
        let x = if X == 0 { next_x } else { offset % width };
        next_x = if x + 8 == width { 0 } else { x + 8 };
        let yfix = if offset >= split { 2 } else { 0 };
        let llf_row = offset < llf_end;

        let quadrant0 = yfix + usize::from(x >= half);
        let quadrant1 = yfix + usize::from(x + 4 >= half);
        let thr0 = vdupq_n_f32(nonzero_thresholds[quadrant0]);
        let thr1 = vdupq_n_f32(nonzero_thresholds[quadrant1]);
        let c0 = unsafe { vld1q_f32(coeff8.as_ptr()) };
        let c1 = unsafe { vld1q_f32(coeff8.as_ptr().add(4)) };
        let i0 = unsafe { vld1q_f32(inv8.as_ptr()) };
        let i1 = unsafe { vld1q_f32(inv8.as_ptr().add(4)) };
        let scaled0 = vmulq_f32(vmulq_f32(i0, scale), c0);
        let scaled1 = vmulq_f32(vmulq_f32(i1, scale), c1);
        let (active0, active1) = if llf_row && x < cx {
            let cxv = vdupq_n_u32(cx as u32);
            let lane_x = vaddq_u32(vdupq_n_u32(x as u32), lanes);
            (
                vcgeq_u32(lane_x, cxv),
                vcgeq_u32(vaddq_u32(lane_x, vdupq_n_u32(4)), cxv),
            )
        } else {
            (all, all)
        };
        let rate0 = vandq_u32(vcageq_f32(scaled0, thr0), active0);
        let rate1 = vandq_u32(vcageq_f32(scaled1, thr1), active1);
        // Unbiased reconstruction must preserve a rounded -0.0 when
        // the deadzone includes zero. Biased reconstruction maps it to +0.0.
        let (keep0, keep1) = if BIASED {
            (rate0, rate1)
        } else {
            (
                vandq_u32(
                    vcgeq_f32(vabsq_f32(scaled0), vdupq_n_f32(thresholds[quadrant0])),
                    active0,
                ),
                vandq_u32(
                    vcgeq_f32(vabsq_f32(scaled1), vdupq_n_f32(thresholds[quadrant1])),
                    active1,
                ),
            )
        };
        let m0 = unsafe { vld1q_f32(matrix8.as_ptr()) };
        let m1 = unsafe { vld1q_f32(matrix8.as_ptr().add(4)) };
        // An empty pair has only its reconstruction error. In a
        // comparison mask each set lane is -1, so a horizontal sum
        // of up to four lanes is zero only when all lanes are clear.
        let (e0, e1) = if vaddvq_u32(vorrq_u32(keep0, keep1)) != 0 {
            let q0 = vbslq_f32(keep0, vrndaq_f32(scaled0), zero);
            let q1 = vbslq_f32(keep1, vrndaq_f32(scaled1), zero);
            let absq0 = vabsq_f32(q0);
            let absq1 = vabsq_f32(q1);
            let (dq0, dq1, lg0, lg1) = if vaddvq_u32(vcgeq_f32(
                vmaxq_f32(absq0, absq1),
                vdupq_n_f32(crate::group::SMALL_LEVELS as f32),
            )) != 0
            {
                super::ac_strategy::large_levels::<BIASED, false>(q0, q1, &bias)
            } else {
                let lk0 = SmallLevelIndex::new(absq0);
                let lk1 = SmallLevelIndex::new(absq1);
                (
                    if BIASED {
                        tables.dequantized(lk0, q0)
                    } else {
                        q0
                    },
                    if BIASED {
                        tables.dequantized(lk1, q1)
                    } else {
                        q1
                    },
                    tables.log2p1(lk0),
                    tables.log2p1(lk1),
                )
            };
            // Lane-local sums in the one-vector order, reduced once.
            nonzero_acc = vsubq_u32(nonzero_acc, rate0);
            nonzero_acc = vsubq_u32(nonzero_acc, rate1);
            magnitude_bits = vaddq_f32(magnitude_bits, lg0);
            magnitude_bits = vaddq_f32(magnitude_bits, lg1);
            // SAFETY: each chunk spans eight elements, and the length
            // check above covers the same range in scan_pos.
            let sv = unsafe { scan_pos.as_ptr().add(offset) };
            let sv0 = unsafe { vld1q_u32(sv) };
            let sv1 = unsafe { vld1q_u32(sv.add(4)) };
            scan_acc = vmaxq_u32(scan_acc, vandq_u32(sv0, rate0));
            scan_acc = vmaxq_u32(scan_acc, vandq_u32(sv1, rate1));
            (vsubq_f32(scaled0, dq0), vsubq_f32(scaled1, dq1))
        } else {
            (scaled0, scaled1)
        };
        // Back to the coefficient domain by the forward matrix (no division).
        let error0 = vmulq_f32(e0, vmulq_f32(m0, inv_scale));
        let error1 = vmulq_f32(e1, vmulq_f32(m1, inv_scale));
        unsafe { vst1q_f32(error8.as_mut_ptr(), vbslq_f32(active0, error0, zero)) };
        unsafe { vst1q_f32(error8.as_mut_ptr().add(4), vbslq_f32(active1, error1, zero)) };
    }
    let nonzero = vaddvq_u32(nonzero_acc) as usize;
    let header = vgetq_lane_f32::<0>(neon_log2p1_f32(vsetq_lane_f32::<0>(
        nonzero as f32,
        vdupq_n_f32(0.0),
    )));
    nonzero as f32 * 1.6
        + vaddvq_f32(magnitude_bits)
        + 0.4 * header
        + crate::inflated_cost::R_ZERO
            * crate::inflated_cost::visited_zeros(nonzero, vmaxvq_u32(scan_acc), cx, cy)
}

/// # Safety
/// AArch64 NEON must be available. Dimensions and slice lengths are validated.
#[target_feature(enable = "neon")]
pub(crate) fn ssim_deficit_neon<const FROM_ERROR: bool>(
    orig: &[f32],
    stride: usize,
    recon: &[f32],
    width: usize,
    height: usize,
) -> f32 {
    if width.is_multiple_of(16) {
        return ssim_windows::<FROM_ERROR, 2>(orig, stride, recon, width, height);
    }
    ssim_windows::<FROM_ERROR, 1>(orig, stride, recon, width, height)
}

// Interleave two independent windows to overlap the mean and variance
// dependency chains. Keep each window's lane sums and the final raster
// reduction in the same order. Odd window counts use the single path.
#[target_feature(enable = "neon")]
fn ssim_windows<const FROM_ERROR: bool, const N: usize>(
    orig: &[f32],
    stride: usize,
    recon: &[f32],
    width: usize,
    height: usize,
) -> f32 {
    validate_ssim_inputs(orig, stride, recon, width, height);
    assert!(width.is_multiple_of(8 * N));
    const C1: f32 = 1e-4;
    const C2: f32 = 9e-4;
    const INV_64: f32 = 1.0 / 64.0;
    let mut deficit = 0.0f32;
    for wy in 0..height / 8 {
        for wx in 0..width / (8 * N) {
            let (x0, y0) = (wx * (N * 8), wy * 8);

            let mut base_o = [0.; N];
            let mut base_r = [0.; N];
            let zero = [vdupq_n_f32(0.); N];
            let mut base_ov = zero;
            let mut base_rv = zero;
            for w in 0..N {
                let x0 = x0 + w * 8;
                let base_index = y0 * width + x0;
                base_o[w] = orig[y0 * stride + x0];
                base_r[w] = if FROM_ERROR {
                    base_o[w] - recon[base_index]
                } else {
                    recon[base_index]
                };
                base_ov[w] = vdupq_n_f32(base_o[w]);
                base_rv[w] = vdupq_n_f32(base_r[w]);
            }
            let mut sum_o = zero;
            let mut sum_r = zero;
            for row in 0..8 {
                for w in 0..N {
                    let x0 = x0 + w * 8;
                    let y = y0 + row;
                    let i = y * stride + x0;
                    let j = y * width + x0;
                    // SAFETY: validate_ssim_inputs covers all eight samples on
                    // every row in this window, including the last source row.
                    let orig8 = unsafe { &*orig.as_ptr().add(i).cast::<[f32; 8]>() };
                    let recon8 = unsafe { &*recon.as_ptr().add(j).cast::<[f32; 8]>() };
                    for (orig4, recon4) in orig8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(recon8.as_chunks::<4>().0)
                    {
                        let original = unsafe { vld1q_f32(orig4.as_ptr()) };
                        let other = unsafe { vld1q_f32(recon4.as_ptr()) };
                        let decoded = if FROM_ERROR {
                            vsubq_f32(original, other)
                        } else {
                            other
                        };
                        sum_o[w] = vaddq_f32(sum_o[w], vsubq_f32(original, base_ov[w]));
                        sum_r[w] = vaddq_f32(sum_r[w], vsubq_f32(decoded, base_rv[w]));
                    }
                }
            }
            let mut mean_o = [0.; N];
            let mut mean_r = [0.; N];
            let mut mean_ov = zero;
            let mut mean_rv = zero;
            for w in 0..N {
                mean_o[w] = f32::mul_add(vaddvq_f32(sum_o[w]), INV_64, base_o[w]);
                mean_r[w] = f32::mul_add(vaddvq_f32(sum_r[w]), INV_64, base_r[w]);
                mean_ov[w] = vdupq_n_f32(mean_o[w]);
                mean_rv[w] = vdupq_n_f32(mean_r[w]);
            }
            let mut var_o = zero;
            let mut var_r = zero;
            let mut cov = zero;
            for row in 0..8 {
                for w in 0..N {
                    let x0 = x0 + w * 8;
                    let y = y0 + row;
                    let i = y * stride + x0;
                    let j = y * width + x0;
                    // SAFETY: validate_ssim_inputs covers all eight samples on
                    // every row in this window, including the last source row.
                    let orig8 = unsafe { &*orig.as_ptr().add(i).cast::<[f32; 8]>() };
                    let recon8 = unsafe { &*recon.as_ptr().add(j).cast::<[f32; 8]>() };
                    for (orig4, recon4) in orig8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(recon8.as_chunks::<4>().0)
                    {
                        let original = unsafe { vld1q_f32(orig4.as_ptr()) };
                        let other = unsafe { vld1q_f32(recon4.as_ptr()) };
                        let decoded = if FROM_ERROR {
                            vsubq_f32(original, other)
                        } else {
                            other
                        };
                        let o = vsubq_f32(original, mean_ov[w]);
                        let r = vsubq_f32(decoded, mean_rv[w]);
                        var_o[w] = vfmaq_f32(var_o[w], o, o);
                        var_r[w] = vfmaq_f32(var_r[w], r, r);
                        cov[w] = vfmaq_f32(cov[w], o, r);
                    }
                }
            }
            for w in 0..N {
                let vo = vaddvq_f32(var_o[w]) * INV_64;
                let vr = vaddvq_f32(var_r[w]) * INV_64;
                let covariance = vaddvq_f32(cov[w]) * INV_64;
                let luminance = (2.0 * mean_o[w] * mean_r[w] + C1)
                    / (mean_o[w] * mean_o[w] + mean_r[w] * mean_r[w] + C1);
                let structure = (2.0 * covariance + C2) / (vo + vr + C2);
                deficit += (1.0 - luminance * structure) * 64.0;
            }
        }
    }
    deficit
}

#[cfg(test)]
mod tests {
    use super::{
        combine_error_neon, recon_dist_and_rate_neon_impl, rgb_hue_chroma_edge_loss_neon,
        ssim_deficit_neon,
    };
    use crate::dc_group_data::{
        STRATEGY_DCT, STRATEGY_DCT8X16, STRATEGY_DCT16X8, STRATEGY_DCT16X16, STRATEGY_DCT16X32,
        STRATEGY_DCT32X16, STRATEGY_DCT32X32,
    };
    use crate::image::Image3F;
    use crate::inflated_cost::{
        ReconDistInput, ReconErrorKernels, ReconQuantization, ReconScoring, ReconSource,
        ReconTransform, rate_log2_lut, recon_dist_and_rate_scalar, ssim_deficit_scalar,
    };

    #[test]
    fn fixed_rate_geometry_preserves_levels_and_rate() {
        use super::recon_quantize_neon;
        use crate::inflated_cost::{ReconQuantizeFn, recon_quantize_scalar};
        let kernels: [(usize, usize, ReconQuantizeFn); 4] = [
            (1, 1, recon_quantize_neon::<true, true, 1, 1>),
            (2, 1, recon_quantize_neon::<true, true, 2, 1>),
            (2, 2, recon_quantize_neon::<true, true, 2, 2>),
            (4, 4, recon_quantize_neon::<true, true, 4, 4>),
        ];
        let samples = [
            0.0, -0.0, 0.49999997, 0.5, -0.5, 0.625, 1.5, -2.5, 15.49, -15.5, 16.0, 509.5,
        ];
        for (cx, cy, specialized) in kernels {
            let (w, h) = (cx * 8, cy * 8);
            let scan = crate::coeff_order::scan_pos_lut(w, h);
            let ones = vec![1.0; w * h];
            for shift in 0..samples.len() {
                let coeff: Vec<_> = (0..w * h)
                    .map(|i| {
                        if i / 8 % 3 == 1 {
                            -0.0
                        } else {
                            samples[(i + shift) % samples.len()]
                        }
                    })
                    .collect();
                let score = |kernel: ReconQuantizeFn| {
                    let mut errors = vec![f32::NAN; w * h];
                    // SAFETY: NEON is available and all arrays span the selected geometry.
                    let rate = unsafe {
                        kernel(
                            &coeff,
                            &ones,
                            &ones,
                            1.0,
                            crate::group::DequantBias::DEFAULT[shift % 3],
                            &[0.0, 0.49, 0.5, 0.625],
                            w,
                            h,
                            w / 2,
                            cx,
                            cy,
                            &mut errors,
                            rate_log2_lut(),
                            scan,
                            &mut [],
                        )
                    };
                    (
                        rate.to_bits(),
                        errors.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    )
                };
                let actual = score(specialized);
                assert_eq!(actual, score(recon_quantize_neon::<true, true, 0, 0>));
                assert_eq!(actual.1, score(recon_quantize_scalar::<true, false>).1);
                assert_eq!(
                    score(recon_quantize_neon::<false, true, 0, 0>).1,
                    score(recon_quantize_scalar::<false, false>).1
                );
            }
        }
    }

    #[test]
    fn paired_windows_match_single_window_sums() {
        let width = 32;
        let stride = 37;
        let height = 16;
        let orig: Vec<_> = (0..stride * height)
            .map(|v| ((v * 103) % 197) as f32 / 177.)
            .collect();
        let other: Vec<_> = (0..width * height)
            .map(|v| ((v * 47) % 233) as f32 / 333.)
            .collect();
        // SAFETY: NEON is available on AArch64.
        unsafe {
            assert_eq!(
                super::ssim_windows::<true, 1>(&orig, stride, &other, width, height).to_bits(),
                ssim_deficit_neon::<true>(&orig, stride, &other, width, height).to_bits(),
            );
            assert_eq!(
                super::ssim_windows::<false, 1>(&orig, stride, &other, width, height).to_bits(),
                ssim_deficit_neon::<false>(&orig, stride, &other, width, height).to_bits(),
            );
        }
    }

    #[test]
    fn strided_ssim_matches_reconstruction() {
        crate::inflated_cost::check_strided_ssim(
            ssim_deficit_neon::<true>,
            ssim_deficit_neon::<false>,
        );
    }

    #[test]
    fn ssim_neon_matches_scalar() {
        let mut state = 91u32;
        for (width, height) in [(8, 8), (16, 8), (8, 16), (16, 16), (32, 32)] {
            let n = width * height;
            let mut orig = vec![0.0f32; n];
            let mut recon = vec![0.0f32; n];
            for i in 0..n {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                orig[i] = (state >> 8) as f32 / (1u32 << 24) as f32;
                recon[i] = orig[i] + ((i % 13) as f32 - 6.0) * 0.0007;
            }
            let scalar = ssim_deficit_scalar(&orig, &recon, width, height);
            let simd = unsafe { ssim_deficit_neon::<false>(&orig, width, &recon, width, height) };
            let tolerance = 2e-4f32.max(scalar.abs() * 2e-5);
            assert!(
                (simd - scalar).abs() <= tolerance,
                "{width}x{height}: simd={simd} scalar={scalar}"
            );
        }
    }

    #[test]
    fn recon_neon_matches_scalar_for_all_standard_transforms() {
        let mut image = Image3F::new(40, 40);
        for c in 0..3 {
            for y in 0..40 {
                for x in 0..40 {
                    image.plane_mut(c).row_mut(y)[x] =
                        0.15 * c as f32 + 0.003 * x as f32 + 0.002 * y as f32;
                }
            }
        }
        let mut coeffs = [[0.0f32; 4096]; 3];
        let mut state = 17u32;
        for channel in &mut coeffs {
            for value in channel {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *value = ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0;
            }
        }
        let inv_storage = [vec![1.0f32; 4096], vec![0.9f32; 4096], vec![1.1f32; 4096]];
        let forward_storage = inv_storage
            .clone()
            .map(|m| m.iter().map(|v| 1.0 / v).collect::<Vec<f32>>());
        let idct = crate::dct::IdctMethods::scalar();
        for (strategy, cx, cy) in [
            (STRATEGY_DCT, 1, 1),
            (STRATEGY_DCT8X16, 2, 1),
            (STRATEGY_DCT16X8, 2, 1),
            (STRATEGY_DCT16X16, 2, 2),
            (STRATEGY_DCT16X32, 4, 2),
            (STRATEGY_DCT32X16, 4, 2),
            (STRATEGY_DCT32X32, 4, 4),
            (crate::dc_group_data::STRATEGY_DCT64X64, 8, 8),
            (crate::dc_group_data::STRATEGY_DCT64X32, 8, 4),
            (crate::dc_group_data::STRATEGY_DCT32X64, 8, 4),
        ] {
            let inv = [
                &inv_storage[0][..],
                &inv_storage[1][..],
                &inv_storage[2][..],
            ];
            let forward = [
                &forward_storage[0][..],
                &forward_storage[1][..],
                &forward_storage[2][..],
            ];
            let input = ReconDistInput {
                idct: &idct,
                quantization: ReconQuantization {
                    mode: crate::inflated_cost::ReconMode::Fixed,
                    rate_log2_lut: rate_log2_lut(),
                    coeffs: [&coeffs[0], &coeffs[1], &coeffs[2]],
                    inverse_matrices: inv,
                    matrices: forward,
                    qac: 7.0,
                    qm_mult_x: 1.2,
                    qm_mult_b: 1.6,
                    distance: 1.5,
                    dequant_bias: crate::group::DequantBias::DEFAULT,
                },
                transform: ReconTransform {
                    blocks_x: cx,
                    blocks_y: cy,
                    strategy,
                },
                source: ReconSource {
                    opsin: &image,
                    x: 3,
                    y: 5,
                },
                scoring: ReconScoring {
                    factor_x: 0.15,
                    factor_b: -0.1,
                    channel_weights: crate::inflated_cost::CHANNEL_WEIGHT,
                    xyb_matrix: crate::xyb::XybMatrix::SPEC,
                    rgb_hue_alpha: 0.0,
                    keep_spatial_errors: false,
                },
            };
            for biased in [false, true] {
                let mut scalar_scratch = [[0.0f32; 4096]; 8];
                let scalar = if biased {
                    recon_dist_and_rate_scalar::<true>(&mut scalar_scratch, &input)
                } else {
                    recon_dist_and_rate_scalar::<false>(&mut scalar_scratch, &input)
                };
                let error_kernels = ReconErrorKernels {
                    combine: |spatial, luma, factor, combined| unsafe {
                        combine_error_neon(spatial, luma, factor, combined)
                    },
                    rgb_hue_chroma_edge_loss: rgb_hue_chroma_edge_loss_neon,
                };
                let mut simd_scratch = [[0.0f32; 4096]; 8];
                let simd = unsafe {
                    if biased {
                        recon_dist_and_rate_neon_impl::<true>(
                            &mut simd_scratch,
                            &input,
                            &error_kernels,
                        )
                    } else {
                        recon_dist_and_rate_neon_impl::<false>(
                            &mut simd_scratch,
                            &input,
                            &error_kernels,
                        )
                    }
                };
                // A 64x64 accumulates four times as many terms as the former
                // largest footprint, with different scalar/SIMD sum ordering.
                let relative_rate_tolerance = if cx * cy > 16 { 6e-6 } else { 3e-6 };
                let rate_tolerance = 2e-4f32.max(scalar.rate.abs() * relative_rate_tolerance);
                assert!(
                    (simd.rate - scalar.rate).abs() <= rate_tolerance,
                    "strategy {strategy} biased={biased} rate: simd={} scalar={}",
                    simd.rate,
                    scalar.rate
                );
                let tolerance = 5e-4f32.max(scalar.distortion.abs() * 3e-5);
                assert!(
                    (simd.distortion - scalar.distortion).abs() <= tolerance,
                    "strategy {strategy} biased={biased}: simd={simd:?} scalar={scalar:?}"
                );
            }
        }
    }

    #[test]
    fn ssim_neon_rejects_short_slices_before_loading() {
        let result = std::panic::catch_unwind(|| unsafe {
            ssim_deficit_neon::<false>(&[0.0; 63], 8, &[0.0; 64], 8, 8)
        });
        assert!(result.is_err());
    }
}
