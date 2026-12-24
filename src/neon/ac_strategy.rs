/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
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
use std::arch::aarch64::*;

/// NEON implementation of `sse_and_rate_scalar`.
///
/// # Safety
/// Caller must ensure `neon` is available (checked via [`supported`]); on
/// AArch64 NEON is part of the baseline ISA. All slice accesses are
/// bounds-validated against `width*height`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) fn sse_and_rate_neon<const BIASED: bool>(
    coeff: &[f32],
    inv_matrix: &[f32],
    q_scaled: f32,
    bias: crate::group::DequantBias,
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    _rate_log2_lut: &crate::inflated_cost::RateLog2Lut,
    thr: &[f32; 4],
    scan_pos: &[u32],
) -> (f32, usize, f32, u32) {
    let score = match (width, height, half, cx, cy) {
        (8, 8, 4, 1, 1) => sse_and_rate_neon_impl::<BIASED, false, 1, 1>,
        (16, 8, 8, 2, 1) => sse_and_rate_neon_impl::<BIASED, false, 2, 1>,
        (16, 16, 8, 2, 2) => sse_and_rate_neon_impl::<BIASED, false, 2, 2>,
        (32, 32, 16, 4, 4) => sse_and_rate_neon_impl::<BIASED, false, 4, 4>,
        _ => sse_and_rate_neon_impl::<BIASED, false, 0, 0>,
    };
    score(
        coeff,
        inv_matrix,
        q_scaled,
        bias,
        width,
        height,
        half,
        cx,
        cy,
        _rate_log2_lut,
        thr,
        scan_pos,
        &mut [],
    )
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) fn sse_and_rate_neon_impl<
    const BIASED: bool,
    const SAVE_LEVELS: bool,
    const X: usize,
    const Y: usize,
>(
    coeff: &[f32],
    inv_matrix: &[f32],
    q_scaled: f32,
    bias: crate::group::DequantBias,
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    _rate_log2_lut: &crate::inflated_cost::RateLog2Lut,
    thr: &[f32; 4],
    scan_pos: &[u32],
    levels: &mut [i32],
) -> (f32, usize, f32, u32) {
    // Specialize the threshold and LLF geometry of the four common
    // coefficient scores. Zero selects the general path for other
    // shapes and the level-saving quantizer.
    let (width, height, half, cx, cy) = if X == 0 {
        (width, height, half, cx, cy)
    } else {
        (8 * X, 8 * Y, 4 * X, X, Y)
    };
    let n = width
        .checked_mul(height)
        .expect("coefficient size overflow");
    assert!(coeff.len() >= n && inv_matrix.len() >= n);
    assert!(if SAVE_LEVELS {
        levels.len() >= n
    } else {
        scan_pos.len() >= n
    });
    // Two vectors per step; `half` is a vector boundary.
    assert!(width.is_multiple_of(8) && half.is_multiple_of(4));

    // Ties round away from zero. A coefficient survives only when it
    // meets both the deadzone threshold and the half step.
    let thr = thr.map(|t| if t < 0.5 { 0.5 } else { t });
    let tables = SmallLevelTables::new(&bias);
    let qs = vdupq_n_f32(q_scaled);
    let mut sse_acc = vdupq_n_f32(0.0);
    let mut nz_acc = vdupq_n_u32(0);
    let mut mag_acc = vdupq_n_f32(0.0);
    let mut scan_acc = vdupq_n_u32(0);
    let zero = vdupq_n_f32(0.0);
    let lane_ids = unsafe { vld1q_u32([0u32, 1, 2, 3].as_ptr()) };

    // Every row consists of complete chunks. Walk the block in one
    // pass, preserving the reduction order. The flat offset selects
    // the row half and LLF rows, while x wraps at each row boundary.
    // SAFETY: each chunk spans 8 elements at its offset. The length
    // checks above cover the same range in scan_pos or levels.
    let split = width * (height / 2);
    let llf_end = width * cy.min(height);
    let mut next_x = 0usize;
    for (i, (coeff, inv_matrix)) in coeff[..n]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(inv_matrix[..n].as_chunks::<8>().0)
        .enumerate()
    {
        let offset = i * 8;
        let x = if X == 0 { next_x } else { offset % width };
        let yfix = if offset >= split { 2 } else { 0 };
        let thr0 = vdupq_n_f32(thr[yfix + usize::from(x >= half)]);
        let thr1 = vdupq_n_f32(thr[yfix + usize::from(x + 4 >= half)]);

        let c0 = unsafe { vld1q_f32(coeff.as_ptr()) };
        let c1 = unsafe { vld1q_f32(coeff.as_ptr().add(4)) };
        let m0 = unsafe { vld1q_f32(inv_matrix.as_ptr()) };
        let m1 = unsafe { vld1q_f32(inv_matrix.as_ptr().add(4)) };

        let mut a0 = vmulq_f32(vmulq_f32(m0, qs), c0);
        let mut a1 = vmulq_f32(vmulq_f32(m1, qs), c1);
        // The LLF rectangle contributes neither rate nor distortion.
        if offset < llf_end && x < cx {
            let cxv = vdupq_n_u32(cx as u32);
            let lane_x = vaddq_u32(vdupq_n_u32(x as u32), lane_ids);
            a0 = vbslq_f32(vcgeq_u32(lane_x, cxv), a0, zero);
            a1 = vbslq_f32(vcgeq_u32(vaddq_u32(lane_x, vdupq_n_u32(4)), cxv), a1, zero);
        }
        // Thresholds were clamped to at least half a step.
        let rate0 = vcageq_f32(a0, thr0);
        let rate1 = vcageq_f32(a1, thr1);

        // Comparison lanes are 0 or -1. At most four contribute to
        // the sum, so even a wrapping sum is zero only for an empty mask.
        // Empty pairs only need their squared error and zero levels.
        let mut levels0 = vdupq_n_s32(0);
        let mut levels1 = vdupq_n_s32(0);
        let (d0, d1) = if vaddvq_u32(vorrq_u32(rate0, rate1)) != 0 {
            nz_acc = vsubq_u32(vsubq_u32(nz_acc, rate0), rate1);
            let q0 = vbslq_f32(rate0, vrndaq_f32(a0), zero);
            let q1 = vbslq_f32(rate1, vrndaq_f32(a1), zero);
            if SAVE_LEVELS {
                levels0 = vcvtq_s32_f32(q0);
                levels1 = vcvtq_s32_f32(q1);
            }
            let absq0 = vabsq_f32(q0);
            let absq1 = vabsq_f32(q1);
            let (dq0, dq1, lg0, lg1) = if vaddvq_u32(vcgeq_f32(
                vmaxq_f32(absq0, absq1),
                vdupq_n_f32(crate::group::SMALL_LEVELS as f32),
            )) != 0
            {
                large_levels::<BIASED, SAVE_LEVELS>(q0, q1, &bias)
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
            if !SAVE_LEVELS {
                // Same lane order as one vector at a time, so the sums
                // round identically.
                mag_acc = vaddq_f32(mag_acc, lg0);
                mag_acc = vaddq_f32(mag_acc, lg1);
                // Scan position of the nonzeros (LLF slots are never
                // nonzero here, so masked-to-zero lanes are neutral).
                let sv = unsafe { scan_pos.as_ptr().add(offset) };
                let sv0 = unsafe { vld1q_u32(sv) };
                let sv1 = unsafe { vld1q_u32(sv.add(4)) };
                scan_acc = vmaxq_u32(scan_acc, vandq_u32(sv0, rate0));
                scan_acc = vmaxq_u32(scan_acc, vandq_u32(sv1, rate1));
            }
            (vsubq_f32(a0, dq0), vsubq_f32(a1, dq1))
        } else {
            (a0, a1)
        };
        sse_acc = vaddq_f32(sse_acc, vmulq_f32(d0, d0));
        sse_acc = vaddq_f32(sse_acc, vmulq_f32(d1, d1));

        if SAVE_LEVELS {
            let out = unsafe { levels.as_mut_ptr().add(offset) };
            unsafe { vst1q_s32(out, levels0) };
            unsafe { vst1q_s32(out.add(4), levels1) };
        }
        next_x = if x + 8 == width { 0 } else { x + 8 };
    }
    (
        vaddvq_f32(sse_acc),
        vaddvq_u32(nz_acc) as usize,
        vaddvq_f32(mag_acc),
        vmaxvq_u32(scan_acc),
    )
}

// Large levels are rare. Keep the division and logarithm, including
// their constants, out of the specialized loops. The small tables are
// generated with the same arithmetic for every other lane in the pair.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) fn large_levels<const BIASED: bool, const SAVE_LEVELS: bool>(
    q0: float32x4_t,
    q1: float32x4_t,
    bias: &crate::group::DequantBias,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    let dq = |q| {
        if BIASED {
            neon_dequantized_level_f32(q, *bias)
        } else {
            q
        }
    };
    let log = |q| {
        if SAVE_LEVELS {
            vdupq_n_f32(0.0)
        } else {
            neon_log2p1_f32(vabsq_f32(q))
        }
    };
    (dq(q0), dq(q1), log(q0), log(q1))
}

/// Spline trials price a single DCT8 plane and ignore only DC. Ties
/// round away from zero, so lanes with |a| >= max(threshold, 0.5)
/// are exactly the nonzero levels. Skip rounding, lookup and counting
/// for the many rows that contribute only squared error. Preserve the
/// generic kernel's lane order and separate multiply and add operations.
#[cfg(feature = "splines")]
#[target_feature(enable = "neon")]
pub(crate) fn spline_sse_and_rate_neon(
    coeff: &[f32; 64],
    inv_matrix: &[f32; 64],
    q_scaled: f32,
    bias: &crate::group::DequantBias,
    thr: &[f32; 4],
    scan_pos: &[u32],
) -> (f32, usize, f32, u32) {
    assert!(scan_pos.len() >= 64);
    let thresholds = thr.map(|t| vmaxq_f32(vdupq_n_f32(t), vdupq_n_f32(0.5)));
    let mut sse_acc = vdupq_n_f32(0.0);
    let mut nz_acc = vdupq_n_u32(0);
    let mut mag_acc = vdupq_n_f32(0.0);
    let mut scan_acc = vdupq_n_u32(0);
    for y in 0..8 {
        let i = y * 8;
        let thr0 = thresholds[(y / 4) * 2];
        let thr1 = thresholds[(y / 4) * 2 + 1];
        // SAFETY: each row has two four-lane vectors in both arrays.
        let scaled = |i| unsafe {
            vmulq_f32(
                vmulq_n_f32(vld1q_f32(inv_matrix.as_ptr().add(i)), q_scaled),
                vld1q_f32(coeff.as_ptr().add(i)),
            )
        };
        let mut a0 = scaled(i);
        let a1 = scaled(i + 4);
        if y == 0 {
            a0 = vsetq_lane_f32::<0>(0.0, a0);
        }
        let rate0 = vcgeq_f32(vabsq_f32(a0), thr0);
        let rate1 = vcgeq_f32(vabsq_f32(a1), thr1);
        let (d0, d1) = if vmaxvq_u32(vorrq_u32(rate0, rate1)) != 0 {
            let q0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vrndaq_f32(a0)), rate0));
            let q1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vrndaq_f32(a1)), rate1));
            let tables = SmallLevelTables::new(bias);
            let lk0 = SmallLevelIndex::new(vabsq_f32(q0));
            let lk1 = SmallLevelIndex::new(vabsq_f32(q1));
            let mut dq0 = tables.dequantized(lk0, q0);
            let mut dq1 = tables.dequantized(lk1, q1);
            let mut lg0 = tables.log2p1(lk0);
            let mut lg1 = tables.log2p1(lk1);
            if vmaxvq_u32(vorrq_u32(lk0.big, lk1.big)) != 0 {
                dq0 = vbslq_f32(lk0.big, neon_dequantized_level_f32(q0, *bias), dq0);
                dq1 = vbslq_f32(lk1.big, neon_dequantized_level_f32(q1, *bias), dq1);
                lg0 = vbslq_f32(lk0.big, neon_log2p1_f32(vabsq_f32(q0)), lg0);
                lg1 = vbslq_f32(lk1.big, neon_log2p1_f32(vabsq_f32(q1)), lg1);
            }
            mag_acc = vaddq_f32(vaddq_f32(mag_acc, lg0), lg1);
            // SAFETY: scan_pos covers 64 entries and i is at most 56.
            let sv0 = unsafe { vld1q_u32(scan_pos.as_ptr().add(i)) };
            let sv1 = unsafe { vld1q_u32(scan_pos.as_ptr().add(i + 4)) };
            scan_acc = vmaxq_u32(scan_acc, vandq_u32(sv0, rate0));
            scan_acc = vmaxq_u32(scan_acc, vandq_u32(sv1, rate1));
            // A set comparison lane is all ones.
            nz_acc = vsubq_u32(vsubq_u32(nz_acc, rate0), rate1);
            (vsubq_f32(a0, dq0), vsubq_f32(a1, dq1))
        } else {
            (a0, a1)
        };
        sse_acc = vaddq_f32(sse_acc, vmulq_f32(d0, d0));
        sse_acc = vaddq_f32(sse_acc, vmulq_f32(d1, d1));
    }
    (
        vaddvq_f32(sse_acc),
        vaddvq_u32(nz_acc) as usize,
        vaddvq_f32(mag_acc),
        vmaxvq_u32(scan_acc),
    )
}

/// `log2(1 + k)` for `k < SMALL_LEVELS` as [`neon_log2p1_f32`] evaluates it,
/// so the table path is bit-identical with the polynomial path.
static LOG2P1_SMALL: std::sync::LazyLock<[f32; crate::group::SMALL_LEVELS]> =
    std::sync::LazyLock::new(|| {
        std::array::from_fn(|k| unsafe {
            vgetq_lane_f32::<0>(neon_log2p1_f32(vdupq_n_f32(k as f32)))
        })
    });

/// Byte indices of four integer levels into a 16-entry `f32` table.
/// Out-of-range lanes read zero. Spline scoring also needs their mask.
#[derive(Clone, Copy)]
pub(crate) struct SmallLevelIndex {
    bytes: uint8x16_t,
    #[cfg(feature = "splines")]
    pub(crate) big: uint32x4_t,
}

impl SmallLevelIndex {
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn new(absq: float32x4_t) -> Self {
        const _: () = assert!(crate::group::SMALL_LEVELS == 16);
        let sixteen = vdupq_n_u32(16);
        // Integer-valued floats convert exactly; huge ones saturate past 16.
        let k = vminq_u32(vcvtq_u32_f32(absq), sixteen);
        // Lane k reads bytes 4k..4k+3: replicate 4k and add the byte offsets.
        let bytes = vorrq_u32(
            vmulq_u32(k, vdupq_n_u32(0x0404_0404)),
            vdupq_n_u32(0x0302_0100),
        );
        Self {
            bytes: vreinterpretq_u8_u32(bytes),
            #[cfg(feature = "splines")]
            big: vceqq_u32(k, sixteen),
        }
    }
}

/// The 16-entry dequantization and rate tables of one channel, loaded into
/// registers for `vqtbl4q_u8` gathers.
#[derive(Clone, Copy)]
pub(crate) struct SmallLevelTables {
    dequant: uint8x16x4_t,
    log2p1: uint8x16x4_t,
}

impl SmallLevelTables {
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn new(bias: &crate::group::DequantBias) -> Self {
        Self {
            dequant: unsafe { vld1q_u8_x4(bias.small_levels.as_ptr().cast()) },
            log2p1: unsafe { vld1q_u8_x4(LOG2P1_SMALL.as_ptr().cast()) },
        }
    }

    /// [`neon_dequantized_level_f32`] of `q` for lanes below 16 (zero above).
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn dequantized(self, index: SmallLevelIndex, q: float32x4_t) -> float32x4_t {
        let magnitude = vreinterpretq_u32_u8(vqtbl4q_u8(self.dequant, index.bytes));
        let sign = vandq_u32(vreinterpretq_u32_f32(q), vdupq_n_u32(0x8000_0000));
        vreinterpretq_f32_u32(vorrq_u32(magnitude, sign))
    }

    /// [`neon_log2p1_f32`] of `|q|` for lanes below 16 (zero above).
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn log2p1(self, index: SmallLevelIndex) -> float32x4_t {
        vreinterpretq_f32_u8(vqtbl4q_u8(self.log2p1, index.bytes))
    }
}

/// NEON counterpart of `DequantBias::level_f32`: the decoder's biased
/// dequant of an integer-valued float level (0 -> 0, +-1 -> +-bias.one,
/// q -> q - bias.numerator/q)
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn neon_dequantized_level_f32(
    q: float32x4_t,
    bias: crate::group::DequantBias,
) -> float32x4_t {
    let absq = vabsq_f32(q);
    // q - 0.145/q (q == 0 lanes produce non-finite values, masked out below).
    let big = vsubq_f32(q, vdivq_f32(vdupq_n_f32(bias.numerator), q));
    let sign = vandq_u32(vreinterpretq_u32_f32(q), vdupq_n_u32(0x8000_0000));
    let one = vreinterpretq_f32_u32(vorrq_u32(
        sign,
        vreinterpretq_u32_f32(vdupq_n_f32(bias.one)),
    ));
    let use_big = vcgeq_f32(absq, vdupq_n_f32(1.125));
    let dq = vbslq_f32(use_big, big, one);
    let nz = vcgtq_f32(absq, vdupq_n_f32(0.0));
    vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(dq), nz))
}

#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn neon_log2p1_f32(x: float32x4_t) -> float32x4_t {
    // y = 1 + x
    let y = vaddq_f32(x, vdupq_n_f32(1.0));

    // Decompose y = m * 2^e, m in [1, 2).
    let bits = vreinterpretq_u32_f32(y);

    let exp_u = vshrq_n_u32::<23>(bits);
    let exp_i = vsubq_s32(vreinterpretq_s32_u32(exp_u), vdupq_n_s32(127));
    let e = vcvtq_f32_s32(exp_i);

    let mant_bits = vorrq_u32(
        vandq_u32(bits, vdupq_n_u32(0x007f_ffff)),
        vdupq_n_u32(0x3f80_0000),
    );
    let m = vreinterpretq_f32_u32(mant_bits);

    let t = vsubq_f32(m, vdupq_n_f32(1.0));

    // Generated by tools/log2p1.sollya.
    let c0 = vdupq_n_f32(1.4426934719085693359375);
    let c1 = vdupq_n_f32(-0.721179187297821044921875);
    let c2 = vdupq_n_f32(0.477900087833404541015625);
    let c3 = vdupq_n_f32(-0.340080082416534423828125);
    let c4 = vdupq_n_f32(0.21719777584075927734375);
    let c5 = vdupq_n_f32(-9.749893844127655029296875e-2);
    let c6 = vdupq_n_f32(2.096841670572757720947265625e-2);

    let mut p = c6;
    p = vfmaq_f32(c5, t, p);
    p = vfmaq_f32(c4, t, p);
    p = vfmaq_f32(c3, t, p);
    p = vfmaq_f32(c2, t, p);
    p = vfmaq_f32(c1, t, p);
    p = vfmaq_f32(c0, t, p);

    vfmaq_f32(e, t, p)
}

#[cfg(test)]
mod tests {
    use super::sse_and_rate_neon;

    #[cfg(feature = "splines")]
    #[test]
    fn spline_plane_score_matches_general_kernel_bit_for_bit() {
        let scan = crate::coeff_order::scan_pos_lut(8, 8);
        let lut = crate::inflated_cost::rate_log2_lut();
        let samples = [
            0.0, -0.0, 0.49999997, 0.5, -0.5, 0.58, -0.75, 1.5, -2.5, 15.49, -15.5, 16.0, 31.0,
            -509.5,
        ];
        for bias in crate::group::DequantBias::DEFAULT {
            for thr in [[0.58, 0.635, 0.66, 0.7], [0.1, 0.5, 0.51, 0.75]] {
                for offset in 0..64 {
                    let mut coeff = [0.0; 64];
                    coeff[0] = 1234.5;
                    for (i, &value) in samples.iter().enumerate() {
                        coeff[(offset + i) % 64] = value;
                    }
                    for q in [0.0001, 0.13, 1.0, 8.0] {
                        let inv = [1.0; 64];
                        // SAFETY: the two kernels use NEON and all 64 entries of this DCT8 plane.
                        let (a, b) = unsafe {
                            (
                                sse_and_rate_neon::<true>(
                                    &coeff, &inv, q, bias, 8, 8, 4, 1, 1, lut, &thr, scan,
                                ),
                                super::spline_sse_and_rate_neon(&coeff, &inv, q, &bias, &thr, scan),
                            )
                        };
                        let bits =
                            |(d, n, m, s): (f32, usize, f32, u32)| (d.to_bits(), n, m.to_bits(), s);
                        assert_eq!(bits(a), bits(b));
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference(
        coeff: &[f32],
        inv: &[f32],
        qs: f32,
        bias: crate::group::DequantBias,
        w: usize,
        h: usize,
        half: usize,
        cx: usize,
        cy: usize,
        thr: &[f32; 4],
        scan_pos: &[u32],
        biased: bool,
    ) -> (f32, usize, f32, u32) {
        let (mut sse, mut nzeros, mut mag_bits) = (0.0f32, 0usize, 0.0f32);
        let mut max_scan = 0u32;
        for y in 0..h {
            let yfix = if y >= h / 2 { 2 } else { 0 };
            for x in 0..w {
                if x < cx && y < cy {
                    continue;
                }
                let i = y * w + x;
                let threshold = if x >= half { thr[yfix + 1] } else { thr[yfix] };
                let a = inv[i] * qs * coeff[i];
                let q = if a.abs() >= threshold { a.round() } else { 0.0 };
                let d = if biased { a - bias.level_f32(q) } else { a - q };
                sse += d * d;
                if q != 0.0 {
                    nzeros += 1;
                    mag_bits += (1.0 + q.abs()).log2();
                    max_scan = max_scan.max(scan_pos[i]);
                }
            }
        }
        (sse, nzeros, mag_bits, max_scan)
    }

    #[test]
    fn test_sse_and_rate_neon_vs_reference() {
        let mut state = 0x5e5e_a11d_0f00_d00du64;
        let mut random = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32 as f32 / u32::MAX as f32
        };

        for &(w, h, half, cx, cy) in &[
            (8usize, 8usize, 4usize, 1usize, 1usize),
            (16, 8, 8, 2, 1),
            (8, 16, 4, 1, 2),
            (16, 16, 8, 2, 2),
            (32, 32, 16, 4, 4),
        ] {
            for case in 0..100 {
                let n = w * h;
                // Alternate sparse and dense inputs so the all-zero-vector
                // fast path and the logarithm path are both exercised.
                let coeff_scale = if case % 2 == 0 { 0.2 } else { 200.0 };
                let coeff: Vec<f32> = (0..n).map(|_| (random() - 0.5) * coeff_scale).collect();
                let inv: Vec<f32> = (0..n).map(|_| 0.001 + random() * 0.5).collect();
                let qs = 0.5 + random() * 3.0;
                let bias = crate::group::DequantBias::DEFAULT[case % 3];
                let thr = [
                    random() * 0.6,
                    random() * 0.6,
                    random() * 0.6,
                    random() * 0.6,
                ];
                let scan_pos = crate::coeff_order::scan_pos_lut(w, h);
                for biased in [false, true] {
                    let expected = reference(
                        &coeff, &inv, qs, bias, w, h, half, cx, cy, &thr, scan_pos, biased,
                    );
                    let kernel = if biased {
                        sse_and_rate_neon::<true>
                    } else {
                        sse_and_rate_neon::<false>
                    };
                    let actual = unsafe {
                        kernel(
                            &coeff,
                            &inv,
                            qs,
                            bias,
                            w,
                            h,
                            half,
                            cx,
                            cy,
                            crate::inflated_cost::rate_log2_lut(),
                            &thr,
                            scan_pos,
                        )
                    };

                    assert_eq!(actual.1, expected.1, "nzeros mismatch for {w}x{h}");
                    assert_eq!(actual.3, expected.3, "max-scan mismatch for {w}x{h}");
                    let sse_rel = (actual.0 - expected.0).abs() / expected.0.abs().max(1.0);
                    let mag_rel = (actual.2 - expected.2).abs() / expected.2.abs().max(1.0);
                    assert!(
                        sse_rel < 1e-4,
                        "SSE relative error {sse_rel} for {w}x{h} biased={biased}"
                    );
                    assert!(
                        mag_rel < 1e-5,
                        "magnitude-rate relative error {mag_rel} for {w}x{h} biased={biased}"
                    );
                }
            }
        }
    }
}
