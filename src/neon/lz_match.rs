/*
 * // Copyright (c) Radzivon Bartoshyk 9/2026. All rights reserved.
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
use crate::entropy::{CompactToken, Token};
use crate::lz_match::{match_len_compact_scalar, match_len_scalar};
use std::arch::aarch64::*;

// Token is repr(C), two u32 fields, without padding. Every vector load below
// stays within both source slices. The sources may overlap: they are read-only.
#[target_feature(enable = "neon")]
pub(crate) fn match_len_neon(a: &[Token], b: &[Token]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    unsafe {
        // Lanes 0/2 are contexts, 1/3 values: only values must match.
        let ignore_contexts = vld1q_u32([u32::MAX, 0, u32::MAX, 0].as_ptr());
        while i + 2 <= n {
            let x = vld1q_u32(a.as_ptr().add(i).cast());
            let y = vld1q_u32(b.as_ptr().add(i).cast());
            // One 16-bit field per lane, set where a value differs: the
            // first set field names the token (lane 1 or 3), with no scalar
            // pass over the vector again.
            let differ = vmvnq_u32(vorrq_u32(vceqq_u32(x, y), ignore_contexts));
            let fields = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(differ)));
            if fields != 0 {
                return i + fields.trailing_zeros() as usize / 32;
            }
            i += 2;
        }
    }
    i + match_len_scalar(&a[i..n], &b[i..n])
}

// CompactToken is one u32 without padding. Every vector load below
// stays within both source slices. The sources may overlap: they are read-only.
#[target_feature(enable = "neon")]
pub(crate) fn match_len_compact_neon(a: &[CompactToken], b: &[CompactToken]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    unsafe {
        let value_mask = vdupq_n_u32(CompactToken::MAX_VALUE);
        while i + 4 <= n {
            let x = vld1q_u32(a.as_ptr().add(i).cast());
            let y = vld1q_u32(b.as_ptr().add(i).cast());
            let diff = vandq_u32(veorq_u32(x, y), value_mask);
            // One 16-bit field per token, set where its value differs.
            let fields = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(vtstq_u32(diff, diff))));
            if fields != 0 {
                return i + fields.trailing_zeros() as usize / 16;
            }
            i += 4;
        }
    }
    i + match_len_compact_scalar(&a[i..n], &b[i..n])
}
