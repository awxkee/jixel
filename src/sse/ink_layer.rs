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

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(feature = "sse")]
#[target_feature(enable = "sse4.1")]
pub(crate) fn luma_row_sse41(rgb: &[[u8; 3]], out: &mut [u8]) {
    assert!(rgb.len() >= out.len());
    let end = out.len() / 16 * 16;
    for (x, pixels) in rgb[..end].as_chunks::<16>().0.iter().enumerate() {
        let x = x * 16;
        let channels = crate::simd::sse::deinterleave_rgb8(pixels);
        let zero = _mm_setzero_si128();
        let half = |hi: bool| {
            let [r, g, b] = channels.map(|v| {
                if hi {
                    _mm_unpackhi_epi8(v, zero)
                } else {
                    _mm_unpacklo_epi8(v, zero)
                }
            });
            let y = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_mullo_epi16(r, _mm_set1_epi16(77)),
                    _mm_mullo_epi16(g, _mm_set1_epi16(150)),
                ),
                _mm_add_epi16(_mm_mullo_epi16(b, _mm_set1_epi16(29)), _mm_set1_epi16(128)),
            );
            _mm_srli_epi16::<8>(y)
        };
        let y = _mm_packus_epi16(half(false), half(true));

        unsafe {
            _mm_storeu_si128(out.as_mut_ptr().add(x).cast(), y);
        }
    }
    crate::ink_layer::luma_row_scalar(&rgb[end..], &mut out[end..]);
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub(crate) fn ridge_row_sse41(
    rgb: &[[u8; 3]],
    luma: &[u8],
    w: usize,
    h: usize,
    y: usize,
    out: &mut [u8],
) -> usize {
    use crate::ink_layer::{FEATURE_RADIUS as R, THIN_DEV, ridge_pixel, ridge_positions};
    assert!(rgb.len() >= w * h && luma.len() >= w * h && out.len() >= w && y < h);
    let mut x = y & 1;
    let mut count = 0;
    while x < R.min(w) {
        out[x] = ridge_pixel(rgb, luma, ridge_positions(x, y, w, h));
        count += usize::from(out[x]);
        x += 2;
    }
    let limit = _mm_set1_epi16(THIN_DEV as i16);
    // Each low byte is one of the eight samples, already at a 16-bit stride.
    let even = |v| _mm_and_si128(v, _mm_set1_epi16(255));
    // Each unaligned load covers exactly 16 pixels of the checked slice.
    let lum = |at: usize| even(unsafe { _mm_loadu_si128(luma[at..at + 16].as_ptr().cast()) });
    let color = |at: usize| {
        let pixels = rgb[at..].first_chunk::<16>().unwrap();
        crate::simd::sse::deinterleave_rgb8(pixels).map(even)
    };
    // Channel differences are at most 255 in magnitude, chroma differences 510.
    let chroma = |a: [__m128i; 3], b: [__m128i; 3]| {
        let dg = _mm_sub_epi16(a[1], b[1]);
        let dr = _mm_sub_epi16(a[0], b[0]);
        let db = _mm_sub_epi16(a[2], b[2]);
        let diff = |x| _mm_abs_epi16(_mm_sub_epi16(x, dg));
        _mm_cmpgt_epi16(_mm_max_epi16(diff(dr), diff(db)), limit)
    };
    // The outermost horizontal tap must fit a full load. Vertical taps
    // use the same reflected rows as the scalar path for all eight lanes.
    while x + 16 + R <= w {
        let [p, left, right, above, below] = ridge_positions(x, y, w, h);
        let center = color(p);
        let light = lum(p);
        let mut mask = _mm_setzero_si128();
        for (a, b) in [(left, right), (above, below)] {
            let (la, lb) = (lum(a), lum(b));
            let high = _mm_cmpgt_epi16(_mm_sub_epi16(light, _mm_max_epi16(la, lb)), limit);
            let low = _mm_cmpgt_epi16(_mm_sub_epi16(_mm_min_epi16(la, lb), light), limit);
            mask = _mm_or_si128(mask, _mm_or_si128(high, low));

            let first = color(a);
            let first_chroma = chroma(center, first);
            if _mm_testz_si128(first_chroma, first_chroma) != 0 {
                continue;
            }
            let second = color(b);
            let diff = |i: usize| _mm_abs_epi16(_mm_sub_epi16(first[i], second[i]));
            let near = _mm_cmpgt_epi16(
                _mm_set1_epi16(16),
                _mm_max_epi16(diff(0), _mm_max_epi16(diff(1), diff(2))),
            );
            let both = _mm_and_si128(first_chroma, chroma(center, second));
            mask = _mm_or_si128(mask, _mm_and_si128(near, both));
        }
        count += (_mm_movemask_epi8(mask).count_ones() / 2) as usize;
        let dst = out[x..x + 16].as_mut_ptr().cast();
        // Keep the eight unsampled bytes untouched.
        unsafe {
            let old = _mm_loadu_si128(dst);
            _mm_storeu_si128(
                dst,
                _mm_or_si128(
                    _mm_andnot_si128(_mm_set1_epi16(255), old),
                    _mm_srli_epi16::<15>(mask),
                ),
            );
        }
        x += 16;
    }
    for x in (x..w).step_by(2) {
        out[x] = ridge_pixel(rgb, luma, ridge_positions(x, y, w, h));
        count += usize::from(out[x]);
    }
    count
}
