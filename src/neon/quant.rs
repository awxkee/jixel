/*
 * // Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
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

#[target_feature(enable = "neon")]
pub(crate) fn dequantize_y_neon(
    levels: &[i32],
    matrix: &[f32],
    bias: crate::group::DequantBias,
    inv_qac: f32,
    dst: &mut [f32],
) {
    debug_assert_eq!(levels.len(), matrix.len());
    debug_assert_eq!(levels.len(), dst.len());
    debug_assert!(levels.len().is_multiple_of(4));
    let scale = vdupq_n_f32(inv_qac);
    for ((q, m), out) in levels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(matrix.as_chunks::<4>().0)
        .zip(dst.as_chunks_mut::<4>().0)
    {
        // SAFETY: each chunk holds one complete vector, accessed unaligned.
        unsafe {
            let qf = vcvtq_f32_s32(vld1q_s32(q.as_ptr()));
            let level = super::ac_strategy::neon_dequantized_level_f32(qf, bias);
            let value = vmulq_f32(vmulq_f32(level, vld1q_f32(m.as_ptr())), scale);
            vst1q_f32(out.as_mut_ptr(), value);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn quantize_dct8_neon(
    p: &crate::group::Dct8Quantizer<'_>,
    block: &[[f32; 64]; 3],
    qac: f32,
    factors: [f32; 3],
    out: &mut [[i32; 64]; 3],
) -> [u8; 3] {
    // The DCT8 thresholds are at least half a step. Every kept coefficient
    // rounds away from zero, so count the masks before storing the levels.
    debug_assert!(p.thresholds.iter().flatten().all(|&t| t >= 0.5));
    let mut counts = [vdupq_n_u32(0); 3];
    let qs = p.multipliers.map(|m| vdupq_n_f32(qac * m));
    let inv = vdupq_n_f32(1. / qac);
    for band in 0..2 {
        let thresholds = p
            .thresholds
            .map(|t| [vdupq_n_f32(t[2 * band]), vdupq_n_f32(t[2 * band + 1])]);
        for row in 0..4 {
            for half in 0..2 {
                let i = band * 8 + row * 2 + half;
                let j = i * 4;
                // SAFETY: every offset addresses a full vector within a 64-element array.
                unsafe {
                    let mut quantize = |c: usize, v| {
                        let w = vmulq_f32(vld1q_f32(p.inv[c][j..].as_ptr()), qs[c]);
                        let val = vmulq_f32(w, v);
                        let keep = vcageq_f32(val, thresholds[c][half]);
                        counts[c] = vsubq_u32(counts[c], keep);
                        vbslq_s32(keep, vcvtaq_s32_f32(val), vdupq_n_s32(0))
                    };
                    let y = quantize(1, vld1q_f32(block[1][j..].as_ptr()));
                    vst1q_s32(out[1][j..].as_mut_ptr(), y);
                    let level =
                        super::ac_strategy::neon_dequantized_level_f32(vcvtq_f32_s32(y), p.bias);
                    let rec = vmulq_f32(vmulq_f32(level, vld1q_f32(p.matrix[j..].as_ptr())), inv);
                    let rec = if i == 0 {
                        vsetq_lane_f32::<0>(0., rec)
                    } else {
                        rec
                    };
                    for c in [0, 2] {
                        let input = vld1q_f32(block[c][j..].as_ptr());
                        let residual = vfmaq_n_f32(input, rec, -factors[c]);
                        vst1q_s32(out[c][j..].as_mut_ptr(), quantize(c, residual));
                    }
                }
            }
        }
    }
    [0, 1, 2].map(|c| vaddvq_u32(counts[c]) as u8 - u8::from(out[c][0] != 0))
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) fn quantize_block_ac_neon(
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
    let width = xsize * 8;
    let height = ysize * 8;
    let n = width * height;

    debug_assert_eq!(qm.len(), n);
    debug_assert!(block_in.len() >= n, "block_in too small");
    debug_assert!(block_out.len() >= n, "block_out too small");
    debug_assert!(width.is_multiple_of(4));

    let qm = &qm[..n];
    let block_in = &block_in[..n];
    let block_out = &mut block_out[..n];

    let thr = crate::group::quantize_ac_thresholds_scaled(c, xsize, ysize, distance, qm_multiplier);
    let q_scaled = crate::group::quantize_ac_q_scaled(quant, scale, qm_multiplier);

    let half = width / 2;
    let qs = vdupq_n_f32(q_scaled);
    let zero = vdupq_n_s32(0);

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

        for (x0, ((qm4, in4), out4)) in qm_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(in_row.as_chunks::<4>().0.iter())
            .zip(out_row.as_chunks_mut::<4>().0.iter_mut())
            .enumerate()
        {
            let x = x0 * 4;
            let threshold = if x >= half { thr_hi } else { thr_lo };
            let qmv = unsafe { vld1q_f32(qm4.as_ptr()) };
            let inv = unsafe { vld1q_f32(in4.as_ptr()) };
            let val = vmulq_f32(vmulq_f32(qmv, qs), inv);
            let keep = vcgeq_f32(vabsq_f32(val), vdupq_n_f32(threshold));
            let q = vcvtaq_s32_f32(val);
            let q = vbslq_s32(keep, q, zero);
            unsafe { vst1q_s32(out4.as_mut_ptr(), q) };
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_i16x4(output: &mut [i16; 4], value: int32x4_t) {
    unsafe { vst1_s16(output.as_mut_ptr(), vqmovn_s32(value)) };
}

#[inline]
#[target_feature(enable = "neon")]
fn store_i16x8(output: &mut [[i16; 4]; 2], value0: int32x4_t, value1: int32x4_t) {
    let packed = vcombine_s16(vqmovn_s32(value0), vqmovn_s32(value1));
    unsafe { vst1q_s16(output.as_mut_ptr().cast(), packed) };
}

#[target_feature(enable = "neon")]
pub(crate) fn quantize_dc_neon(input: &[f32], scale: f32, output: &mut [i16]) {
    debug_assert_eq!(input.len(), output.len());
    let (input4, input_tail) = input.as_chunks::<4>();
    let (output4, output_tail) = output.as_chunks_mut::<4>();
    let scale = vdupq_n_f32(scale);

    let (input_pairs, input_single) = input4.as_chunks::<2>();
    let (output_pairs, output_single) = output4.as_chunks_mut::<2>();
    for ([source0, source1], target) in input_pairs.iter().zip(output_pairs) {
        let value0 = unsafe { vld1q_f32(source0.as_ptr()) };
        let value1 = unsafe { vld1q_f32(source1.as_ptr()) };
        let value0 = vcvtaq_s32_f32(vmulq_f32(value0, scale));
        let value1 = vcvtaq_s32_f32(vmulq_f32(value1, scale));
        store_i16x8(target, value0, value1);
    }
    for (source, target) in input_single.iter().zip(output_single) {
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        store_i16x4(target, vcvtaq_s32_f32(vmulq_f32(value, scale)));
    }

    if !input_tail.is_empty() {
        let mut source = [0.0; 4];
        source[..input_tail.len()].copy_from_slice(input_tail);
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let mut target = [0i16; 4];
        store_i16x4(&mut target, vcvtaq_s32_f32(vmulq_f32(value, scale)));
        output_tail.copy_from_slice(&target[..input_tail.len()]);
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn quantize_dc_cfl_neon(
    input: &[f32],
    y_quant: &[i16],
    scale: f32,
    cfl: f32,
    output: &mut [i16],
) {
    debug_assert_eq!(input.len(), y_quant.len());
    debug_assert_eq!(input.len(), output.len());
    let (input4, input_tail) = input.as_chunks::<4>();
    let (y4, y_tail) = y_quant.as_chunks::<4>();
    let (output4, output_tail) = output.as_chunks_mut::<4>();
    let negative_cfl = vdupq_n_f32(-cfl);

    let (input_pairs, input_single) = input4.as_chunks::<2>();
    let (y_pairs, y_single) = y4.as_chunks::<2>();
    let (output_pairs, output_single) = output4.as_chunks_mut::<2>();
    for (([source0, source1], [y0, y1]), target) in
        input_pairs.iter().zip(y_pairs).zip(output_pairs)
    {
        let value0 = unsafe { vld1q_f32(source0.as_ptr()) };
        let value1 = unsafe { vld1q_f32(source1.as_ptr()) };
        let y0 = unsafe { vld1_s16(y0.as_ptr()) };
        let y1 = unsafe { vld1_s16(y1.as_ptr()) };
        let correction0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(y0)), negative_cfl);
        let value0 = vcvtaq_s32_f32(vfmaq_n_f32(correction0, value0, scale));
        let correction1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(y1)), negative_cfl);
        let value1 = vcvtaq_s32_f32(vfmaq_n_f32(correction1, value1, scale));
        store_i16x8(target, value0, value1);
    }
    for ((source, y), target) in input_single.iter().zip(y_single).zip(output_single) {
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let y = unsafe { vld1_s16(y.as_ptr()) };
        let correction = vmulq_f32(vcvtq_f32_s32(vmovl_s16(y)), negative_cfl);
        let value = vfmaq_n_f32(correction, value, scale);
        store_i16x4(target, vcvtaq_s32_f32(value));
    }

    if !input_tail.is_empty() {
        let mut source = [0.0; 4];
        source[..input_tail.len()].copy_from_slice(input_tail);
        let mut y = [0i16; 4];
        y[..y_tail.len()].copy_from_slice(y_tail);
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let y = unsafe { vld1_s16(y.as_ptr()) };
        let correction = vmulq_f32(vcvtq_f32_s32(vmovl_s16(y)), negative_cfl);
        let value = vfmaq_n_f32(correction, value, scale);
        let mut target = [0i16; 4];
        store_i16x4(&mut target, vcvtaq_s32_f32(value));
        output_tail.copy_from_slice(&target[..input_tail.len()]);
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn quantize_dc_i32_neon(input: &[f32], scale: f32, output: &mut [i32]) {
    debug_assert_eq!(input.len(), output.len());
    let (input_chunks, input_tail) = input.as_chunks::<4>();
    let (output_chunks, output_tail) = output.as_chunks_mut::<4>();
    let scale = vdupq_n_f32(scale);
    let (input_pairs, input_single) = input_chunks.as_chunks::<2>();
    let (output_pairs, output_single) = output_chunks.as_chunks_mut::<2>();
    for ([source0, source1], [target0, target1]) in input_pairs.iter().zip(output_pairs) {
        let value0 = unsafe { vld1q_f32(source0.as_ptr()) };
        let value1 = unsafe { vld1q_f32(source1.as_ptr()) };
        let value0 = vcvtaq_s32_f32(vmulq_f32(value0, scale));
        let value1 = vcvtaq_s32_f32(vmulq_f32(value1, scale));
        unsafe { vst1q_s32(target0.as_mut_ptr(), value0) };
        unsafe { vst1q_s32(target1.as_mut_ptr(), value1) };
    }
    for (source, target) in input_single.iter().zip(output_single) {
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let value = vcvtaq_s32_f32(vmulq_f32(value, scale));
        unsafe { vst1q_s32(target.as_mut_ptr(), value) };
    }
    if !input_tail.is_empty() {
        let mut source = [0.0; 4];
        source[..input_tail.len()].copy_from_slice(input_tail);
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let value = vcvtaq_s32_f32(vmulq_f32(value, scale));
        let mut target = [0i32; 4];
        unsafe { vst1q_s32(target.as_mut_ptr(), value) };
        output_tail.copy_from_slice(&target[..input_tail.len()]);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn quantize_dc_cfl_i32_value_x4(
    input: float32x4_t,
    y_quant: int32x4_t,
    scale: float32x4_t,
    negative_cfl: float32x4_t,
) -> int32x4_t {
    let correction = vmulq_f32(vcvtq_f32_s32(y_quant), negative_cfl);
    let value = vfmaq_f32(correction, input, scale);
    vcvtaq_s32_f32(value)
}

#[target_feature(enable = "neon")]
pub(crate) fn quantize_dc_cfl_i32_neon(
    input: &[f32],
    y_quant: &[i32],
    scale: f32,
    cfl: f32,
    output: &mut [i32],
) {
    debug_assert_eq!(input.len(), y_quant.len());
    debug_assert_eq!(input.len(), output.len());
    let (input_chunks, input_tail) = input.as_chunks::<4>();
    let (y_chunks, y_tail) = y_quant.as_chunks::<4>();
    let (output_chunks, output_tail) = output.as_chunks_mut::<4>();
    let scale = vdupq_n_f32(scale);
    let negative_cfl = vdupq_n_f32(-cfl);
    let (input_pairs, input_single) = input_chunks.as_chunks::<2>();
    let (y_pairs, y_single) = y_chunks.as_chunks::<2>();
    let (output_pairs, output_single) = output_chunks.as_chunks_mut::<2>();
    for (([source0, source1], [y0, y1]), [target0, target1]) in
        input_pairs.iter().zip(y_pairs).zip(output_pairs)
    {
        let value0 = unsafe { vld1q_f32(source0.as_ptr()) };
        let value1 = unsafe { vld1q_f32(source1.as_ptr()) };
        let y0 = unsafe { vld1q_s32(y0.as_ptr()) };
        let y1 = unsafe { vld1q_s32(y1.as_ptr()) };
        let value0 = quantize_dc_cfl_i32_value_x4(value0, y0, scale, negative_cfl);
        let value1 = quantize_dc_cfl_i32_value_x4(value1, y1, scale, negative_cfl);
        unsafe { vst1q_s32(target0.as_mut_ptr(), value0) };
        unsafe { vst1q_s32(target1.as_mut_ptr(), value1) };
    }
    for ((source, y), target) in input_single.iter().zip(y_single).zip(output_single) {
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let y = unsafe { vld1q_s32(y.as_ptr()) };
        let value = quantize_dc_cfl_i32_value_x4(value, y, scale, negative_cfl);
        unsafe { vst1q_s32(target.as_mut_ptr(), value) };
    }
    if !input_tail.is_empty() {
        let mut source = [0.0; 4];
        source[..input_tail.len()].copy_from_slice(input_tail);
        let mut y = [0i32; 4];
        y[..y_tail.len()].copy_from_slice(y_tail);
        let value = unsafe { vld1q_f32(source.as_ptr()) };
        let y = unsafe { vld1q_s32(y.as_ptr()) };
        let value = quantize_dc_cfl_i32_value_x4(value, y, scale, negative_cfl);
        let mut target = [0i32; 4];
        unsafe { vst1q_s32(target.as_mut_ptr(), value) };
        output_tail.copy_from_slice(&target[..input_tail.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::quantize_block_ac_neon;
    use crate::group::quantize_block_ac_scalar;

    fn rng_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }

    #[test]
    fn quantize_block_ac_neon_matches_scalar() {
        let mut state = 0x5eed_1234_u64;
        for &(xsize, ysize) in &[
            (1usize, 1usize),
            (1, 2),
            (2, 1),
            (2, 2),
            (2, 4),
            (4, 2),
            (4, 4),
        ] {
            let n = xsize * 8 * ysize * 8;
            for c in 0..3 {
                for &distance in &[0.05f32, 0.5, 1.0, 2.5, 6.0] {
                    for &quant in &[1i32, 7, 64, 255] {
                        let block: Vec<f32> = (0..n)
                            .map(|i| {
                                let v = rng_f32(&mut state);
                                // Mix in magnitudes near the deadzone edge.
                                if i % 5 == 0 { v * 0.02 } else { v * 40.0 }
                            })
                            .collect();
                        let qm: Vec<f32> = (0..n)
                            .map(|_| 0.05 + rng_f32(&mut state).abs() * 2.0)
                            .collect();
                        let mut want = vec![0i32; n];
                        let mut got = vec![0i32; n];
                        quantize_block_ac_scalar(
                            &block, c, &qm, quant, 0.7, 1.25, distance, xsize, ysize, &mut want,
                        );
                        unsafe {
                            quantize_block_ac_neon(
                                &block, c, &qm, quant, 0.7, 1.25, distance, xsize, ysize, &mut got,
                            )
                        };
                        assert_eq!(
                            want, got,
                            "mismatch at {xsize}x{ysize} c={c} d={distance} quant={quant}"
                        );
                    }
                }
            }
        }
    }
}
