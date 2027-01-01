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
use crate::simd::sse::deinterleave_rgb8;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// Horizontal and vertical luma differences and exact RGB matches of a row
// against its left and upper neighbors (see `motion_row_stats_scalar`),
// sixteen pixels a step; the scalar kernel takes the tail. Inlined into the
// AVX2 entry, which compiles the same body with VEX encoding.

#[inline]
#[target_feature(enable = "sse4.1")]
pub(crate) fn motion_row_stats_sse41(above: &[Pixel], row: &[Pixel]) -> RowStats {
    let luma = |[r, g, b]: [__m128i; 3]| {
        // Split the green weight so neither signed pair sum can saturate.
        let half = |rg, gb| {
            let rg = _mm_maddubs_epi16(rg, _mm_set1_epi16(77 | (51 << 8)));
            let gb = _mm_maddubs_epi16(gb, _mm_set1_epi16(99 | (29 << 8)));
            _mm_srli_epi16::<8>(_mm_add_epi16(rg, gb))
        };
        _mm_packus_epi16(
            half(_mm_unpacklo_epi8(r, g), _mm_unpacklo_epi8(g, b)),
            half(_mm_unpackhi_epi8(r, g), _mm_unpackhi_epi8(g, b)),
        )
    };
    let mut prev = row[0].map(|c| _mm_set1_epi8(c as i8));
    let mut west = _mm_set1_epi8(blur_luma(&row[0]) as i8);
    let zero = _mm_setzero_si128();
    let (mut dx, mut dy, mut equal) = (zero, zero, zero);
    let blocks = row[1..].as_chunks::<16>().0;
    assert_eq!(row.len(), above.len());
    for (pixels, top) in blocks.iter().zip(above[1..].as_chunks::<16>().0) {
        let rgb = deinterleave_rgb8(pixels);
        let up = deinterleave_rgb8(top);
        let y = luma(rgb);
        dx = _mm_add_epi64(dx, _mm_sad_epu8(y, _mm_alignr_epi8::<15>(y, west)));
        dy = _mm_add_epi64(dy, _mm_sad_epu8(y, luma(up)));
        let matches = |other: [__m128i; 3]| {
            let eq = |i: usize| _mm_cmpeq_epi8(rgb[i], other[i]);
            _mm_and_si128(eq(0), _mm_and_si128(eq(1), eq(2)))
        };
        let left = std::array::from_fn(|i| _mm_alignr_epi8::<15>(rgb[i], prev[i]));
        let count = _mm_sub_epi8(zero, _mm_add_epi8(matches(left), matches(up)));
        equal = _mm_add_epi64(equal, _mm_sad_epu8(count, zero));
        prev = rgb;
        west = y;
    }
    let sum = |v| (_mm_cvtsi128_si32(v) + _mm_extract_epi32::<2>(v)) as u32;
    let end = blocks.len() * 16;
    let (x, y, e) = motion_row_stats_scalar(&above[end..], &row[end..]);
    (x + sum(dx), y + sum(dy), e + sum(equal))
}
