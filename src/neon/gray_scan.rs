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
use std::arch::aarch64::*;

// Every kernel reports whether R, G and B are equal in every pixel of an
// interleaved run. The deinterleaving loads split the channels, the channel
// differences accumulate over the run and are tested once at its end; every
// load stays within the run, and the scalar kernel takes the tail.

#[target_feature(enable = "neon")]
pub(crate) fn gray_rgb8_neon(row: &[u8]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = vdupq_n_u8(0);
        while i + 48 <= n {
            let px = vld3q_u8(row.as_ptr().add(i));
            differ = vorrq_u8(differ, vorrq_u8(veorq_u8(px.0, px.1), veorq_u8(px.1, px.2)));
            i += 48;
        }
        if vmaxvq_u8(differ) != 0 {
            return false;
        }
    }
    gray_scalar::<u8, 3>(&row[i..])
}

#[target_feature(enable = "neon")]
pub(crate) fn gray_rgba8_neon(row: &[u8]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        // A pixel is one 32-bit lane: XORed with itself one sample down, its
        // low half holds R^G and G^B, the high half involves alpha.
        let (mut differ0, mut differ1) = (vdupq_n_u32(0), vdupq_n_u32(0));
        while i + 32 <= n {
            let x0 = vreinterpretq_u32_u8(vld1q_u8(row.as_ptr().add(i)));
            let x1 = vreinterpretq_u32_u8(vld1q_u8(row.as_ptr().add(i + 16)));
            differ0 = vorrq_u32(differ0, veorq_u32(x0, vshrq_n_u32::<8>(x0)));
            differ1 = vorrq_u32(differ1, veorq_u32(x1, vshrq_n_u32::<8>(x1)));
            i += 32;
        }
        let differ = vmovn_u32(vorrq_u32(differ0, differ1));
        if vmaxv_u16(differ) != 0 {
            return false;
        }
    }
    gray_scalar::<u8, 4>(&row[i..])
}

#[target_feature(enable = "neon")]
pub(crate) fn gray_rgb16_neon(row: &[u16]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = vdupq_n_u16(0);
        while i + 24 <= n {
            let px = vld3q_u16(row.as_ptr().add(i));
            differ = vorrq_u16(
                differ,
                vorrq_u16(veorq_u16(px.0, px.1), veorq_u16(px.1, px.2)),
            );
            i += 24;
        }
        if vmaxvq_u16(differ) != 0 {
            return false;
        }
    }
    gray_scalar::<u16, 3>(&row[i..])
}

#[target_feature(enable = "neon")]
pub(crate) fn gray_rgba16_neon(row: &[u16]) -> bool {
    let (mut i, n) = (0, row.len());
    unsafe {
        let mut differ = vdupq_n_u16(0);
        while i + 32 <= n {
            let px = vld4q_u16(row.as_ptr().add(i));
            differ = vorrq_u16(
                differ,
                vorrq_u16(veorq_u16(px.0, px.1), veorq_u16(px.1, px.2)),
            );
            i += 32;
        }
        if vmaxvq_u16(differ) != 0 {
            return false;
        }
    }
    gray_scalar::<u16, 4>(&row[i..])
}
