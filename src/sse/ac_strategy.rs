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

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "sse4.1")]
pub(crate) fn hsum(v: __m128) -> f32 {
    let shuf = _mm_movehdup_ps(v); // [1,1,3,3]
    let sums = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums)
}

/// SSE4.1 implementation of `sse_and_rate_scalar`.
///
/// # Safety
/// Caller must ensure `sse4.1` is available. All slice accesses are
/// bounds-validated against `width*height`.
#[inline]
#[target_feature(enable = "sse4.1")]
pub(super) fn sse_dequantized_level_f32(q: __m128, bias: crate::group::DequantBias) -> __m128 {
    let sign_mask = _mm_set1_ps(-0.0);
    let absq = _mm_andnot_ps(sign_mask, q);
    // q - 0.145/q (q == 0 lanes produce non-finite values, masked out below).
    let big = _mm_sub_ps(q, _mm_div_ps(_mm_set1_ps(bias.numerator), q));
    let sign = _mm_and_ps(sign_mask, q);
    let one = _mm_or_ps(sign, _mm_set1_ps(bias.one));
    let use_big = _mm_cmpge_ps(absq, _mm_set1_ps(1.125));
    let dq = _mm_blendv_ps(one, big, use_big);
    let nz = _mm_cmpgt_ps(absq, _mm_setzero_ps());
    _mm_and_ps(dq, nz)
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse4.1")]
pub(crate) fn sse_and_rate_sse<const BIASED: bool>(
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
        (8, 8, 4, 1, 1) => sse_and_rate_sse_impl::<BIASED, false, 1, 1>,
        (16, 8, 8, 2, 1) => sse_and_rate_sse_impl::<BIASED, false, 2, 1>,
        (16, 16, 8, 2, 2) => sse_and_rate_sse_impl::<BIASED, false, 2, 2>,
        (32, 32, 16, 4, 4) => sse_and_rate_sse_impl::<BIASED, false, 4, 4>,
        _ => sse_and_rate_sse_impl::<BIASED, false, 0, 0>,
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
#[target_feature(enable = "sse4.1")]
pub(crate) fn sse_and_rate_sse_impl<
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
    assert!(width.is_multiple_of(4) && half.is_multiple_of(4));

    // With ties away from zero a level is nonzero exactly when it
    // clears both the quantizer threshold and the half step. Test this
    // before rounding so empty vectors need only their squared error.
    let thr = thr.map(|t| if t < 0.5 { 0.5 } else { t });
    let qs = _mm_set1_ps(q_scaled);
    let mut sse_acc = _mm_setzero_ps();
    let mut mag_acc = _mm_setzero_ps();
    let mut nonzero_acc = _mm_setzero_si128();
    let mut scan_acc = _mm_setzero_si128();

    let sign_mask = _mm_set1_ps(-0.0);

    let lane_ids = _mm_setr_epi32(0, 1, 2, 3);
    let izero = _mm_setzero_si128();
    let all_active_i = _mm_cmpeq_epi32(izero, izero);

    // Every row consists of complete chunks. Walk the block in one
    // pass, preserving the reduction order. The flat offset selects
    // the row half and LLF rows, while x wraps at each row boundary.
    // SAFETY: each chunk spans 4 elements at its offset. The length
    // checks above cover the same range in scan_pos or levels.
    let split = width * (height / 2);
    let llf_end = width * cy.min(height);
    let mut next_x = 0usize;
    for (i, (coeff4, inv4)) in coeff[..n]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(inv_matrix[..n].as_chunks::<4>().0)
        .enumerate()
    {
        let offset = i * 4;
        let x = if X == 0 { next_x } else { offset % width };
        let yfix = if offset >= split { 2 } else { 0 };
        let thr_lo = thr[yfix];
        let thr_hi = thr[yfix + 1];
        let threshold = if x >= half { thr_hi } else { thr_lo };
        let thrv = _mm_set1_ps(threshold);

        let cv = unsafe { _mm_loadu_ps(coeff4.as_ptr()) };
        let mv = unsafe { _mm_loadu_ps(inv4.as_ptr()) };

        // a = inv_matrix * q_scaled * coeff
        let a = _mm_mul_ps(_mm_mul_ps(mv, qs), cv);
        let absa = _mm_andnot_ps(sign_mask, a);

        let active_i = if offset < llf_end && x < cx {
            let lane_x = _mm_add_epi32(_mm_set1_epi32(x as i32), lane_ids);
            let cxv = _mm_set1_epi32(cx as i32);

            // llf = cx > lane_x  <=> lane_x < cx
            let llf = _mm_cmpgt_epi32(cxv, lane_x);

            // active = !llf
            _mm_andnot_si128(llf, all_active_i)
        } else {
            all_active_i
        };

        let active = _mm_castsi128_ps(active_i);

        let nz = _mm_cmpge_ps(absa, thrv);
        let rate_mask = _mm_and_ps(nz, active);
        let mut quantized = izero;
        let d = if _mm_movemask_ps(rate_mask) != 0 {
            nonzero_acc = _mm_sub_epi32(nonzero_acc, _mm_castps_si128(rate_mask));
            let q = _mm_and_ps(super::inflated_cost::round_ties_away(a), rate_mask);
            if SAVE_LEVELS {
                quantized = _mm_cvttps_epi32(q);
            } else {
                let ratev = sse_log2p1_f32(_mm_andnot_ps(sign_mask, q));
                mag_acc = _mm_add_ps(mag_acc, _mm_and_ps(ratev, rate_mask));
                let sv = unsafe { _mm_loadu_si128(scan_pos.as_ptr().add(offset).cast()) };
                scan_acc = _mm_max_epu32(scan_acc, _mm_and_si128(sv, _mm_castps_si128(rate_mask)));
            }
            if BIASED {
                _mm_sub_ps(a, sse_dequantized_level_f32(q, bias))
            } else {
                _mm_sub_ps(a, q)
            }
        } else {
            a
        };
        let d2 = _mm_mul_ps(d, d);
        sse_acc = _mm_add_ps(sse_acc, _mm_and_ps(d2, active));

        if SAVE_LEVELS {
            unsafe { _mm_storeu_si128(levels.as_mut_ptr().add(offset).cast(), quantized) };
        }
        next_x = if x + 4 == width { 0 } else { x + 4 };
    }

    let nonzero = _mm_hadd_epi32(nonzero_acc, nonzero_acc);
    let nonzero = _mm_hadd_epi32(nonzero, nonzero);
    let nzeros = _mm_cvtsi128_si32(nonzero) as usize;

    (hsum(sse_acc), nzeros, hsum(mag_acc), hmax_u32(scan_acc))
}

#[inline]
pub(crate) const fn _mm_shuffle(z: u32, y: u32, x: u32, w: u32) -> i32 {
    ((z << 6) | (y << 4) | (x << 2) | w) as i32
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn hmax_u32(v: __m128i) -> u32 {
    // swap the two 64-bit halves: [a,b,c,d] -> [c,d,a,b]
    let t1 = _mm_shuffle_epi32::<{ _mm_shuffle(1, 0, 3, 2) }>(v);
    let m1 = _mm_max_epu32(v, t1);

    // swap adjacent 32-bit lanes: [x,y,x,y] -> [y,x,y,x]
    let t2 = _mm_shuffle_epi32::<{ _mm_shuffle(2, 3, 0, 1) }>(m1);
    let m2 = _mm_max_epu32(m1, t2);

    _mm_cvtsi128_si32(m2) as u32
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub(super) fn sse_log2p1_f32(x: __m128) -> __m128 {
    // y = 1 + x
    let y = _mm_add_ps(x, _mm_set1_ps(1.0));

    // Decompose y = m * 2^e, m in [1, 2).
    let bits = _mm_castps_si128(y);

    let exp_u = _mm_srli_epi32(bits, 23);
    let exp_i = _mm_sub_epi32(exp_u, _mm_set1_epi32(127));
    let e = _mm_cvtepi32_ps(exp_i);

    let mant_bits = _mm_or_si128(
        _mm_and_si128(bits, _mm_set1_epi32(0x007f_ffff)),
        _mm_set1_epi32(0x3f80_0000),
    );
    let m = _mm_castsi128_ps(mant_bits);

    let t = _mm_sub_ps(m, _mm_set1_ps(1.0));

    // Generated by tools/log2p1.sollya.
    let c0 = _mm_set1_ps(1.4426934719085693359375);
    let c1 = _mm_set1_ps(-0.721179187297821044921875);
    let c2 = _mm_set1_ps(0.477900087833404541015625);
    let c3 = _mm_set1_ps(-0.340080082416534423828125);
    let c4 = _mm_set1_ps(0.21719777584075927734375);
    let c5 = _mm_set1_ps(-9.749893844127655029296875e-2);
    let c6 = _mm_set1_ps(2.096841670572757720947265625e-2);

    let mut p = c6;
    p = _mm_add_ps(c5, _mm_mul_ps(t, p));
    p = _mm_add_ps(c4, _mm_mul_ps(t, p));
    p = _mm_add_ps(c3, _mm_mul_ps(t, p));
    p = _mm_add_ps(c2, _mm_mul_ps(t, p));
    p = _mm_add_ps(c1, _mm_mul_ps(t, p));
    p = _mm_add_ps(c0, _mm_mul_ps(t, p));

    let log2_m = _mm_mul_ps(t, p);

    _mm_add_ps(e, log2_m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sse_and_rate_sse_vs_reference() {
        if !std::is_x86_feature_detected!("sse4.1") {
            return;
        }
        crate::inflated_cost::assert_sse_and_rate_matches_reference(
            sse_and_rate_sse::<false>,
            false,
        );
        crate::inflated_cost::assert_sse_and_rate_matches_reference(sse_and_rate_sse::<true>, true);
    }
}
