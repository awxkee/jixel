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
use std::arch::wasm32::*;

// Every kernel reports whether R, G and B are equal in every pixel of an
// interleaved run. A vector XORed with the same samples one sample later
// holds each sample against its successor: R^G and G^B of a pixel, then a
// lane across two pixels (RGB) or two that involve alpha (RGBA), which the
// final mask drops. The differences accumulate over the run and are tested
// once at its end; every load stays within the run, and the scalar kernel
// takes the tail.

pub(crate) fn gray_rgb8_wasm(row: &[u8]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = u8x16_splat(0);
        // 16 lanes complete five pixels: the sixth lacks its G^B.
        while i + 17 <= n {
            let x = v128_load(row.as_ptr().add(i).cast());
            let y = v128_load(row.as_ptr().add(i + 1).cast());
            differ = v128_or(differ, v128_xor(x, y));
            i += 15;
        }
        let within = i8x16(-1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1);
        if v128_any_true(v128_and(differ, within)) {
            return false;
        }
    }
    gray_scalar::<u8, 3>(&row[i..])
}

pub(crate) fn gray_rgba8_wasm(row: &[u8]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = u8x16_splat(0);
        while i + 16 <= n {
            let x = v128_load(row.as_ptr().add(i).cast());
            differ = v128_or(differ, v128_xor(x, u32x4_shr(x, 8)));
            i += 16;
        }
        if v128_any_true(v128_and(differ, u32x4_splat(0xffff))) {
            return false;
        }
    }
    gray_scalar::<u8, 4>(&row[i..])
}

pub(crate) fn gray_rgb16_wasm(row: &[u16]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = u8x16_splat(0);
        // 8 lanes complete three pixels: lanes 6 and 7 are the third one's.
        while i + 9 <= n {
            let x = v128_load(row.as_ptr().add(i).cast());
            let y = v128_load(row.as_ptr().add(i + 1).cast());
            differ = v128_or(differ, v128_xor(x, y));
            i += 9;
        }
        let within = i16x8(-1, -1, 0, -1, -1, 0, -1, -1);
        if v128_any_true(v128_and(differ, within)) {
            return false;
        }
    }
    gray_scalar::<u16, 3>(&row[i..])
}

pub(crate) fn gray_rgba16_wasm(row: &[u16]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = u8x16_splat(0);
        while i + 8 <= n {
            let x = v128_load(row.as_ptr().add(i).cast());
            differ = v128_or(differ, v128_xor(x, u64x2_shr(x, 16)));
            i += 8;
        }
        if v128_any_true(v128_and(differ, u64x2_splat(0xffff_ffff))) {
            return false;
        }
    }
    gray_scalar::<u16, 4>(&row[i..])
}
