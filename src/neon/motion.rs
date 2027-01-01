/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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

use crate::encode_image::motion::{Pixel, RowStats, blur_luma, motion_row_stats_scalar};
use std::arch::aarch64::*;

// Horizontal and vertical luma differences and exact RGB matches of a row
// against its left and upper neighbors (see `motion_row_stats_scalar`),
// sixteen pixels a step; the scalar kernel takes the tail.

#[target_feature(enable = "neon")]
pub(crate) fn motion_row_stats_neon(above: &[Pixel], row: &[Pixel]) -> RowStats {
    let load = |pixels: &[Pixel; 16]| {
        // SAFETY: The block contains exactly 48 bytes.
        let uint8x16x3_t(r, g, b) = unsafe { vld3q_u8(pixels.as_ptr().cast()) };
        [r, g, b]
    };
    let luma = |[r, g, b]: [uint8x16_t; 3]| {
        let half = |r, g, b| {
            let rg = vmlal_u8(vmull_u8(r, vdup_n_u8(77)), g, vdup_n_u8(150));
            vaddhn_u16(rg, vmull_u8(b, vdup_n_u8(29)))
        };
        vcombine_u8(
            half(vget_low_u8(r), vget_low_u8(g), vget_low_u8(b)),
            half(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b)),
        )
    };
    let mut prev = row[0].map(|c| vdupq_n_u8(c));
    let mut west = vdupq_n_u8(blur_luma(&row[0]) as u8);
    // At most 255 blocks, hence a byte per match counter and a word
    // per luma difference accumulator suffice without intermediate sums.
    let mut dx = [vdupq_n_u16(0); 2];
    let mut dy = dx;
    let mut same_x = vdupq_n_u8(0);
    let mut same_y = same_x;
    let blocks = row[1..].as_chunks::<16>().0;
    assert!(blocks.len() <= 255 && row.len() == above.len());
    for (pixels, top) in blocks.iter().zip(above[1..].as_chunks::<16>().0) {
        let rgb = load(pixels);
        let up = load(top);
        let y = luma(rgb);
        let diff = |acc: &mut [uint16x8_t; 2], other| {
            acc[0] = vabal_u8(acc[0], vget_low_u8(y), vget_low_u8(other));
            acc[1] = vabal_high_u8(acc[1], y, other);
        };
        diff(&mut dx, vextq_u8::<15>(west, y));
        diff(&mut dy, luma(up));
        let matches = |other: [uint8x16_t; 3]| {
            let eq = |i: usize| vceqq_u8(rgb[i], other[i]);
            vandq_u8(eq(0), vandq_u8(eq(1), eq(2)))
        };
        let left = std::array::from_fn(|i| vextq_u8::<15>(prev[i], rgb[i]));
        same_x = vsubq_u8(same_x, matches(left));
        same_y = vsubq_u8(same_y, matches(up));
        prev = rgb;
        west = y;
    }
    let end = blocks.len() * 16;
    let (x, y, e) = motion_row_stats_scalar(&above[end..], &row[end..]);
    (
        x + vaddlvq_u16(dx[0]) + vaddlvq_u16(dx[1]),
        y + vaddlvq_u16(dy[0]) + vaddlvq_u16(dy[1]),
        e + vaddlvq_u16(vpaddlq_u8(same_x)) + vaddlvq_u16(vpaddlq_u8(same_y)),
    )
}
