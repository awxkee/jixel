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

//! Distance-dependent quantization and decoder filter parameters.

use crate::dct::fmla;
use crate::image::Image3F;

#[derive(Clone, Copy)]
pub(crate) struct DistanceParams {
    pub(crate) distance: f32,
    pub(crate) global_scale: i32,
    pub(crate) quant_dc: i32,
    pub(crate) scale: f32,
    pub(crate) scale_dc: f32,
    pub(crate) x_qm_scale: u32,
    pub(crate) epf_iters: u32,
    pub(crate) epf_pass0_scale: Option<f32>,
    pub(crate) epf_quant_mul: Option<f32>,
    pub(crate) gab_enabled: bool,
    /// Multipliers of the default DC steps of X, Y and B.
    pub(crate) dc_step: [f32; 3],
}

impl DistanceParams {
    /// With masking disabled the pixel-dependent term in the quant field
    /// has zero weight. Only use a constant when SIMD and scalar tails
    /// agree on the final integer, including fused multiply-add rounding.
    pub(super) fn flat_quant_code(&self) -> Option<u8> {
        if crate::adaptive_quant::aq_dampen(self.distance) != 0.0 {
            return None;
        }
        let scale = crate::adaptive_quant::K_AC_QUANT / self.distance;
        let base = crate::adaptive_quant::aq_base_level(self.distance) * scale;
        let inv_scale = 1.0 / self.scale;
        let code = (base * inv_scale + 0.5) as i32;
        (code == base.mul_add(inv_scale, 0.5) as i32).then_some(code.clamp(1, 255) as u8)
    }
}

pub(crate) const X_QM_REFINE_MAX_DISTANCE: f32 = 0.299;
const DC_REFINE_PEAK: f32 = 1.35;
const DC_REFINE_HOLD: f32 = 3.0;
const DC_REFINE_RELEASE: f32 = 5.0;

#[inline]
fn dc_refinement(distance: f32) -> f32 {
    if distance <= DC_REFINE_HOLD {
        DC_REFINE_PEAK
    } else if distance >= DC_REFINE_RELEASE {
        1.0
    } else {
        const RECIP_REFINE: f32 = 1.0 / (DC_REFINE_RELEASE - DC_REFINE_HOLD);
        let t = (distance - DC_REFINE_HOLD) * RECIP_REFINE;
        fmla(1.0 - DC_REFINE_PEAK, t, DC_REFINE_PEAK)
    }
}

const DCEPF_VLQ_D0: f32 = 8.0;
const DCEPF_VLQ_D1: f32 = 15.0;
const VLQ_DC_MUL: f32 = 0.7;

#[inline]
fn dcepf_vlq_t(distance: f32) -> f32 {
    ((distance - DCEPF_VLQ_D0) / (DCEPF_VLQ_D1 - DCEPF_VLQ_D0)).clamp(0.0, 1.0)
}

fn quant_dc(distance: f32) -> f32 {
    let refine = dc_refinement(distance);
    let vlq = fmla(dcepf_vlq_t(distance), VLQ_DC_MUL - 1.0, 1.0);
    let k_dc_quant_pow = 0.57f32;
    let k_dc_quant = 1.12f32;
    let k_dc_mul = 2.9f32;
    let effective = k_dc_mul * (distance / k_dc_mul).powf(k_dc_quant_pow);
    let effective = f32::clamp(effective, 0.5 * distance, distance);
    (k_dc_quant / effective).min(50.0) * refine * vlq
}

pub(crate) fn compute_distance_params(distance: f32) -> DistanceParams {
    const K_GLOBAL_SCALE_DENOM: i32 = 1 << 16;
    const K_AC_QUANT: f32 = 0.8;
    // Keep the integer quant field away from the very coarse 2/3/4 range. The
    // corresponding reduction in global scale preserves the effective AC
    // quantizer while giving AQ enough integer resolution to vary smoothly.
    const K_QUANT_FIELD_TARGET: f32 = 10.0;

    let qdc_fine = quant_dc(distance);
    let coarsen = luma_dc_coarsening(distance);
    let qdc = qdc_fine / coarsen;
    let scale = K_GLOBAL_SCALE_DENOM as f32 * K_AC_QUANT / (distance * K_QUANT_FIELD_TARGET);
    // AC and DC are signaled independently. Capping the AC scale by qdc made
    // it freeze once quant_dc() reached its high-distance cap, producing a
    // rate/quality plateau followed by a cliff when the cap finally released.
    let global_scale = i32::clamp(scale.round() as i32, 1, 1 << 15);
    let scale_f = global_scale as f32 / K_GLOBAL_SCALE_DENOM as f32;
    let qd = ((qdc / scale_f) + 0.5) as i32;
    let qd = i32::clamp(qd, 1, 1 << 16);
    let scale_dc = qd as f32 * scale_f;

    let mut x_qm_scale: u32 = 2;
    if distance >= 1.25 {
        x_qm_scale += 1;
    }
    if distance > 9.0 {
        x_qm_scale += 1;
    }
    if distance < X_QM_REFINE_MAX_DISTANCE {
        x_qm_scale += 1;
    }
    static EPF_THRESHOLDS: [f32; 2] = [0.7, 1.5];
    let mut epf_iters: u32 = 0;
    for t in EPF_THRESHOLDS {
        if distance >= t {
            epf_iters += 1;
        }
    }
    let epf_pass0_scale = epf_pass0_scale(distance);
    if epf_pass0_scale.is_some() || dcepf_vlq_t(distance) >= 0.5 {
        epf_iters = 3;
    }
    let gab_enabled = false; // measured net-negative for rate-matched SSIMU2

    DistanceParams {
        distance,
        global_scale,
        quant_dc: qd,
        scale: scale_f,
        scale_dc,
        x_qm_scale,
        epf_iters,
        epf_pass0_scale,
        epf_quant_mul: None,
        gab_enabled,
        dc_step: {
            // Chroma DC steps are relative to the luma step; keep them absolute.
            let [x, y, b] = chroma_dc_steps(qdc_fine);
            crate::color_correlation::signaled_dc_steps([x / coarsen, y, b / coarsen])
        },
    }
}

/// Luma DC step multiplier: held at its peak on the inner band and tapered
/// linearly to 1 across the outer edges.
const LUMA_DC_COARSEN: f32 = 1.15;
const LUMA_DC_COARSEN_BAND: [f32; 4] = [1.25, 1.75, 4.25, 5.0];

#[inline]
fn luma_dc_coarsening(distance: f32) -> f32 {
    let [a, b, c, e] = LUMA_DC_COARSEN_BAND;
    let t = if distance <= a || distance >= e {
        0.0
    } else if distance < b {
        (distance - a) / (b - a)
    } else if distance <= c {
        1.0
    } else {
        (e - distance) / (e - c)
    };
    fmla(t, LUMA_DC_COARSEN - 1.0, 1.0)
}

/// Multiplier of the default X DC step. The spec's X DC quantizer is far
/// finer than the X AC band it sits under; twice the step buys back 1-2% of
/// the file at better SSIMULACRA2, butteraugli and cvvdp alike.
const X_DC_STEP: f32 = 2.0;

/// Distance from which the chroma DC steps grow slower than the luma DC step.
const CHROMA_DC_GROWTH_DISTANCE: f32 = 3.5;
/// Exponents of the X and B DC step growth relative to the luma DC step's.
static CHROMA_DC_GROWTH: [f32; 2] = [0.75, 0.5];

/// DC step multipliers for X, Y and B at the luma DC quantizer `qdc`.
///
/// Past `CHROMA_DC_GROWTH_DISTANCE` the chroma steps follow only a power of
/// the luma step's growth: a flat, nearly neutral region otherwise sits
/// between two chroma DC levels, and every block rounds the same way into a
/// visible hue shift.
fn chroma_dc_steps(qdc: f32) -> [f32; 3] {
    let growth = (quant_dc(CHROMA_DC_GROWTH_DISTANCE) / qdc).max(1.0);
    [
        X_DC_STEP * growth.powf(CHROMA_DC_GROWTH[0] - 1.0),
        1.0,
        growth.powf(CHROMA_DC_GROWTH[1] - 1.0),
    ]
}

const EPF_PASS0_START_D: f32 = 2.5;
const EPF_PASS0_SCALE: f32 = 3.6;
const EPF_PASS0_SPEC_SCALE: f32 = 0.9;

fn epf_pass0_scale(distance: f32) -> Option<f32> {
    if distance < EPF_PASS0_START_D {
        return None;
    }
    let t = dcepf_vlq_t(distance);
    if t >= 0.5 {
        return None;
    }
    Some(fmla(
        2.0 * t,
        EPF_PASS0_SPEC_SCALE - EPF_PASS0_SCALE,
        EPF_PASS0_SCALE,
    ))
}

const SCREEN_CONTENT_EPF_MAX_DISTANCE: f32 = 5.0;

pub(crate) fn epf_sharpness_id(distance: f32, screen_content: bool) -> i32 {
    let t = dcepf_vlq_t(distance);
    if t >= 0.75 {
        return 1;
    } else if t >= 0.5 {
        return 2;
    } else if t >= 0.25 {
        return 3;
    }
    // Hard edges beside flat fills ring visibly; up to d=5 the strongest
    // filter wins both SSIMULACRA2 and butteraugli there at identical bytes.
    if distance < 1.4 || (screen_content && distance < SCREEN_CONTENT_EPF_MAX_DISTANCE) {
        7
    } else if distance < 1.75 {
        6
    } else if distance < 3.5 {
        5
    } else {
        4
    }
}

/// Pre-invert Gaborish so the decoder's forward pass reproduces `xyb`.
pub(crate) fn gaborize(xyb: &mut Image3F, distp: &DistanceParams) {
    if distp.gab_enabled {
        crate::gaborish::gaborish_inverse(xyb, 0.990_851_1);
    }
}

/// Largest stored DC level kept clear of the `i16` limit, with room for the
/// chroma-from-luma terms and the finer DC-step candidates.
const DC_LEVEL_LIMIT: f32 = 16_000.0;

/// Non-XYB planes hold the image's own samples, which float input may take far
/// past [0, 1]. Coarsen a plane's DC step only as far as its stored levels
/// need to stay representable.
pub(crate) fn dc_steps_in_range(base: [f32; 3], scale_dc: f32, coded: &Image3F) -> [f32; 3] {
    let peak = (0..3)
        .flat_map(|c| coded.plane_data(c).iter())
        .fold(0.0f32, |m, &v| m.max(v.abs()));
    let steps = std::array::from_fn(|c| {
        let level = peak * crate::quant_weights::INV_DC_QUANT[c] * scale_dc / base[c];
        if level > DC_LEVEL_LIMIT {
            base[c] * level / DC_LEVEL_LIMIT
        } else {
            base[c]
        }
    });
    crate::color_correlation::signaled_dc_steps(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_steps_match_the_signaled_dequantizer_before_quantization() {
        assert_eq!(
            crate::color_correlation::signaled_dc_steps([1.0; 3]),
            [1.0; 3]
        );
        let check = |steps: [f32; 3]| {
            let wire = crate::color_correlation::dc_step_wire(steps).unwrap();
            for c in 0..3 {
                let decoded = crate::util::f16_bits_to_f32(wire[c])
                    / (crate::quant_weights::DC_QUANT[c] * 128.0);
                assert_eq!(steps[c], decoded, "channel {c}");
            }
            assert_eq!(crate::color_correlation::signaled_dc_steps(steps), steps);
        };
        // The luma-coarsening band and the high-distance chroma growth both
        // produce values that cannot be represented directly in the header.
        for distance in [1.4, 2.0, 4.5, 6.0, 11.0, 25.0] {
            check(compute_distance_params(distance).dc_step);
        }
        let mut coded = Image3F::new(8, 8);
        assert_eq!(dc_steps_in_range([1.0; 3], 1.0, &coded), [1.0; 3]);
        for c in 0..3 {
            coded.plane_mut(c).as_mut_slice().fill(1.234_567);
        }
        check(dc_steps_in_range([1.0; 3], 100.0, &coded));
    }
}
