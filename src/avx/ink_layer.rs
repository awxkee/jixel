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

use std::arch::x86_64::*;

#[cfg(feature = "sse")]
use crate::sse::ridge_row_sse41;
// The AVX backend also builds with the SSE backend disabled.
#[cfg(not(feature = "sse"))]
#[path = "../sse/ink_layer.rs"]
mod sse_ink_layer;
#[cfg(not(feature = "sse"))]
use sse_ink_layer::ridge_row_sse41;

#[target_feature(enable = "avx2")]
pub(crate) fn luma_row_avx2(rgb: &[[u8; 3]], out: &mut [u8]) {
    assert!(rgb.len() >= out.len());
    let end = out.len() / 16 * 16;
    // Shuffle RGB to RGGB. Splitting 150 into 51 + 99 makes both
    // unsigned-byte × signed-byte dot products fit in a signed word:
    // (77 + 51) * 255 = (99 + 29) * 255 = 32640, so maddubs never clips.
    let weights = _mm256_set1_epi32(i32::from_le_bytes([77, 51, 99, 29]));
    let first = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11,
    ));
    let last = _mm256_add_epi8(first, _mm256_set1_epi8(4));
    let pairs = |v, mask| _mm256_maddubs_epi16(_mm256_shuffle_epi8(v, mask), weights);
    for (pixels, dst) in rgb[..end]
        .as_chunks::<16>()
        .0
        .iter()
        .zip(out[..end].as_chunks_mut::<16>().0)
    {
        // Each 128-bit lane handles eight pixels. Overlapping loads at
        // offsets 0 and 8 cover exactly the 24 bytes of that lane.
        let src = pixels.as_flattened();
        let load = |i: usize| unsafe { _mm_loadu_si128(src[i..i + 16].as_ptr().cast()) };
        let a = _mm256_set_m128i(load(24), load(0));
        let b = _mm256_set_m128i(load(32), load(8));
        // The non-saturating add produces unsigned sums up to 65280.
        let sum = _mm256_hadd_epi16(pairs(a, first), pairs(b, last));
        let y = _mm256_srli_epi16::<8>(_mm256_add_epi16(sum, _mm256_set1_epi16(128)));
        let y = _mm_packus_epi16(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y));
        // SAFETY: dst is a complete 16-byte chunk.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), y) };
    }
    crate::ink_layer::luma_row_scalar(&rgb[end..], &mut out[end..]);
}

#[target_feature(enable = "avx2")]
pub(crate) fn ridge_row_avx2(
    rgb: &[[u8; 3]],
    luma: &[u8],
    w: usize,
    h: usize,
    y: usize,
    out: &mut [u8],
) -> usize {
    // Eight 16-bit lanes cover the same 16 pixels on both x86 backends.
    ridge_row_sse41(rgb, luma, w, h, y, out)
}
