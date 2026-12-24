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
use crate::gray_scan::gray_scalar;
use std::arch::x86_64::*;

// Every kernel reports whether R, G and B are equal in every pixel of an
// interleaved run. A vector XORed with the same samples one sample later
// holds each sample against its successor: R^G and G^B of a pixel, then a
// lane across two pixels (RGB) or two that involve alpha (RGBA), which the
// final mask drops. The differences accumulate over the run and are tested
// once at its end; every load stays within the run, and the scalar kernel
// takes the tail.

#[target_feature(enable = "avx2")]
pub(crate) fn gray_rgb8_avx2(row: &[u8]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = _mm256_setzero_si256();
        // 32 lanes complete eleven pixels: lanes 30 and 31 are the last one's.
        while i + 33 <= n {
            let x = _mm256_loadu_si256(row.as_ptr().add(i).cast());
            let y = _mm256_loadu_si256(row.as_ptr().add(i + 1).cast());
            differ = _mm256_or_si256(differ, _mm256_xor_si256(x, y));
            i += 33;
        }
        #[rustfmt::skip]
        let within = _mm256_setr_epi8(
            -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1,
            -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1,
        );
        if _mm256_testz_si256(differ, within) == 0 {
            return false;
        }
    }
    gray_scalar::<u8, 3>(&row[i..])
}

#[target_feature(enable = "avx2")]
pub(crate) fn gray_rgba8_avx2(row: &[u8]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = _mm256_setzero_si256();
        while i + 32 <= n {
            let x = _mm256_loadu_si256(row.as_ptr().add(i).cast());
            differ = _mm256_or_si256(differ, _mm256_xor_si256(x, _mm256_srli_epi32::<8>(x)));
            i += 32;
        }
        if _mm256_testz_si256(differ, _mm256_set1_epi32(0xffff)) == 0 {
            return false;
        }
    }
    gray_scalar::<u8, 4>(&row[i..])
}

#[target_feature(enable = "avx2")]
pub(crate) fn gray_rgb16_avx2(row: &[u16]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = _mm256_setzero_si256();
        // 16 lanes complete five pixels: the sixth lacks its G^B.
        while i + 17 <= n {
            let x = _mm256_loadu_si256(row.as_ptr().add(i).cast());
            let y = _mm256_loadu_si256(row.as_ptr().add(i + 1).cast());
            differ = _mm256_or_si256(differ, _mm256_xor_si256(x, y));
            i += 15;
        }
        #[rustfmt::skip]
        let within = _mm256_setr_epi16(
            -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1,
        );
        if _mm256_testz_si256(differ, within) == 0 {
            return false;
        }
    }
    gray_scalar::<u16, 3>(&row[i..])
}

#[target_feature(enable = "avx2")]
pub(crate) fn gray_rgba16_avx2(row: &[u16]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = _mm256_setzero_si256();
        while i + 16 <= n {
            let x = _mm256_loadu_si256(row.as_ptr().add(i).cast());
            differ = _mm256_or_si256(differ, _mm256_xor_si256(x, _mm256_srli_epi64::<16>(x)));
            i += 16;
        }
        if _mm256_testz_si256(differ, _mm256_set1_epi64x(0xffff_ffff)) == 0 {
            return false;
        }
    }
    gray_scalar::<u16, 4>(&row[i..])
}
