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

use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(crate) fn luma_row_neon(rgb: &[[u8; 3]], out: &mut [u8]) {
    let rgb = &rgb[..out.len()];
    let block = |pixels: &[[u8; 3]; 16], dst: &mut [u8; 16]| {
        // SAFETY: The input and output arrays hold exactly 16 pixels.
        let uint8x16x3_t(r, g, b) = unsafe { vld3q_u8(pixels.as_ptr().cast()) };
        let part = |r, g, b| {
            let rg = vmlal_u8(vmull_u8(r, vdup_n_u8(77)), g, vdup_n_u8(150));
            // Compute blue independently and round as we add and narrow.
            vraddhn_u16(rg, vmull_u8(b, vdup_n_u8(29)))
        };
        let lo = part(vget_low_u8(r), vget_low_u8(g), vget_low_u8(b));
        let hi = part(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b));
        unsafe { vst1q_u8(dst.as_mut_ptr(), vcombine_u8(lo, hi)) };
    };
    let (blocks, tail) = rgb.as_chunks::<16>();
    let (full, rem) = out.as_chunks_mut::<16>();
    for (pixels, dst) in blocks.iter().zip(full) {
        block(pixels, dst);
    }
    if tail.len() <= 2 {
        crate::ink_layer::luma_row_scalar(tail, rem);
    } else if let (Some(pixels), Some(dst)) = (rgb.last_chunk(), out.last_chunk_mut()) {
        // Recompute the last 16 pixels to finish a longer tail in one
        // vector. The input and output slices end at the same pixel.
        block(pixels, dst);
    } else {
        crate::ink_layer::luma_row_scalar(rgb, out);
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn ridge_row_neon(
    rgb: &[[u8; 3]],
    luma: &[u8],
    w: usize,
    h: usize,
    y: usize,
    out: &mut [u8],
) -> usize {
    use crate::ink_layer::{
        FEATURE_RADIUS as R, THIN_DEV, ridge_pixel, ridge_positions, ridge_row_scalar,
    };
    assert!(rgb.len() >= w * h && luma.len() >= w * h && out.len() >= w && y < h);
    // The first interior sample must have the checkerboard parity of this row.
    let start = if y % 2 == R % 2 { R } else { R + 1 };
    let len = w.saturating_sub(start + R) / 16 * 16;
    if len == 0 {
        return ridge_row_scalar(rgb, luma, w, h, y, out);
    }
    // All five taps advance together. Check their spans once, including
    // the reflected vertical rows, then work on complete blocks.
    let tap = |at: usize| {
        (
            rgb[at..at + len].as_chunks::<16>().0,
            luma[at..at + len].as_chunks::<16>().0,
        )
    };
    let [p, left, right, above, below] = ridge_positions(start, y, w, h);
    let p = tap(p);
    let (left, right) = (tap(left), tap(right));
    let (above, below) = (tap(above), tap(below));
    // Widen the even bytes of a 16-pixel load to eight signed lanes.
    let even = |v| {
        let pairs = vreinterpretq_u16_u8(v);
        vreinterpretq_s16_u16(if cfg!(target_endian = "little") {
            vandq_u16(pairs, vdupq_n_u16(255))
        } else {
            vshrq_n_u16::<8>(pairs)
        })
    };
    // SAFETY: Each array covers a complete unaligned load.
    let lum = |block: &[u8; 16]| unsafe { vld1q_u8(block.as_ptr()) };
    let color = |block: &[[u8; 3]; 16]| {
        let uint8x16x3_t(r, g, b) = unsafe { vld3q_u8(block.as_ptr().cast()) };
        [even(r), even(g), even(b)]
    };
    // Reuse the center's R-G and B-G across all four neighbors.
    // Each difference is in [-255, 255], so deviations fit in 16 bits.
    let chroma = |[r, g, b]: [int16x8_t; 3]| [vsubq_s16(r, g), vsubq_s16(b, g)];
    let dev = |[r, b]: [int16x8_t; 2], neighbor| {
        let [nr, nb] = chroma(neighbor);
        vmaxq_s16(vabdq_s16(r, nr), vabdq_s16(b, nb))
    };
    let limit = vdupq_n_u8(THIN_DEV as u8);
    let sampled = vzip1q_u8(vdupq_n_u8(255), vdupq_n_u8(0));
    let ones = vzip1q_u8(vdupq_n_u8(1), vdupq_n_u8(0));
    let mut counts = vdupq_n_u64(0);
    for (i, dst) in out[start..start + len]
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .enumerate()
    {
        let center = chroma(color(&p.0[i]));
        let light = lum(&p.1[i]);
        // Saturating the bounds is exact for strict comparisons with bytes.
        let lower = vqsubq_u8(light, limit);
        let upper = vqaddq_u8(light, limit);
        let mut mask = vdupq_n_u8(0);
        for (a, b) in [(left, right), (above, below)] {
            let (la, lb) = (lum(&a.1[i]), lum(&b.1[i]));
            let high = vcltq_u8(vmaxq_u8(la, lb), lower);
            let low = vcgtq_u8(vminq_u8(la, lb), upper);
            mask = vorrq_u8(mask, vorrq_u8(high, low));

            let (first, second) = (color(&a.0[i]), color(&b.0[i]));
            let diff = |i: usize| vabdq_s16(first[i], second[i]);
            let near = vcltq_s16(
                vmaxq_s16(diff(0), vmaxq_s16(diff(1), diff(2))),
                vdupq_n_s16(16),
            );
            let both = vminq_s16(dev(center, first), dev(center, second));
            let far = vcgtq_s16(both, vdupq_n_s16(THIN_DEV as i16));
            mask = vorrq_u8(mask, vreinterpretq_u8_u16(vandq_u16(near, far)));
        }
        // The chroma mask covers both bytes in each lane. Only the
        // even bytes correspond to samples in the luma mask.
        let flags = vandq_u8(mask, ones);
        counts = vpadalq_u32(counts, vpaddlq_u16(vpaddlq_u8(flags)));
        // SAFETY: dst is a full 16-byte chunk. Preserve unsampled bytes.
        unsafe {
            let old = vld1q_u8(dst.as_ptr());
            vst1q_u8(dst.as_mut_ptr(), vbslq_u8(sampled, flags, old));
        }
    }
    let mut count = vaddvq_u64(counts) as usize;
    for x in (y & 1..start).step_by(2).chain((start + len..w).step_by(2)) {
        out[x] = ridge_pixel(rgb, luma, ridge_positions(x, y, w, h));
        count += usize::from(out[x]);
    }
    count
}
