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
use crate::dct::{WC4, WC8};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "sse4.1")]
pub(super) fn transpose_4x4(rows: &mut [__m128; 4]) {
    let t0 = _mm_unpacklo_ps(rows[0], rows[1]);
    let t1 = _mm_unpackhi_ps(rows[0], rows[1]);
    let t2 = _mm_unpacklo_ps(rows[2], rows[3]);
    let t3 = _mm_unpackhi_ps(rows[2], rows[3]);
    rows[0] = _mm_movelh_ps(t0, t2);
    rows[1] = _mm_movehl_ps(t2, t0);
    rows[2] = _mm_movelh_ps(t1, t3);
    rows[3] = _mm_movehl_ps(t3, t1);
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub(super) fn dct1d_4(c: &mut [__m128; 4]) {
    let s0 = _mm_add_ps(c[0], c[3]);
    let s1 = _mm_add_ps(c[1], c[2]);
    let d2 = _mm_mul_ps(_mm_sub_ps(c[0], c[3]), _mm_set1_ps(WC4[0]));
    let d3 = _mm_mul_ps(_mm_sub_ps(c[1], c[2]), _mm_set1_ps(WC4[1]));
    let osum = _mm_add_ps(d2, d3);
    let odiff = _mm_sub_ps(d2, d3);
    c[0] = _mm_add_ps(s0, s1);
    c[1] = _mm_add_ps(
        _mm_mul_ps(osum, _mm_set1_ps(std::f32::consts::SQRT_2)),
        odiff,
    );
    c[2] = _mm_sub_ps(s0, s1);
    c[3] = odiff;
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub(super) fn dct1d_8(c: &mut [__m128; 8]) {
    let mut even = [
        _mm_add_ps(c[0], c[7]),
        _mm_add_ps(c[1], c[6]),
        _mm_add_ps(c[2], c[5]),
        _mm_add_ps(c[3], c[4]),
    ];
    let mut odd = [
        _mm_mul_ps(_mm_sub_ps(c[0], c[7]), _mm_set1_ps(WC8[0])),
        _mm_mul_ps(_mm_sub_ps(c[1], c[6]), _mm_set1_ps(WC8[1])),
        _mm_mul_ps(_mm_sub_ps(c[2], c[5]), _mm_set1_ps(WC8[2])),
        _mm_mul_ps(_mm_sub_ps(c[3], c[4]), _mm_set1_ps(WC8[3])),
    ];
    dct1d_4(&mut even);
    dct1d_4(&mut odd);
    odd[0] = _mm_add_ps(
        _mm_mul_ps(odd[0], _mm_set1_ps(std::f32::consts::SQRT_2)),
        odd[1],
    );
    odd[1] = _mm_add_ps(odd[1], odd[2]);
    odd[2] = _mm_add_ps(odd[2], odd[3]);
    for i in 0..4 {
        c[2 * i] = even[i];
        c[2 * i + 1] = odd[i];
    }
}

// The scalar recursion uses separate multiply and add unless the whole
// build enables FMA. In that case leave the FMA-capable dispatch intact.
#[cfg(not(target_feature = "fma"))]
pub(super) mod strips {
    use super::*;
    use crate::dct::DctInput;

    // Match the scalar 8×8 pass order. Transform four rows in parallel,
    // then four horizontal frequencies at a time across all eight rows.
    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct8x8_sse41(input: DctInput<'_, 8, 8>, output: &mut [f32; 64]) {
        let mut rows = [[_mm_setzero_ps(); 8]; 2];
        for y in 0..2 {
            let mut c = [_mm_setzero_ps(); 8];
            for (x, tile) in c.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                // SAFETY: each 8-element row contains two 4-lane tiles.
                *tile = std::array::from_fn(|i| unsafe {
                    _mm_loadu_ps(input.row(4 * y + i)[4 * x..].as_ptr())
                });
                transpose_4x4(tile);
            }
            dct1d_8(&mut c);
            for (row, &group) in rows.iter_mut().zip(c.as_chunks::<4>().0) {
                let mut tile = group;
                transpose_4x4(&mut tile);
                row[4 * y..4 * y + 4].copy_from_slice(&tile);
            }
        }
        let scale = _mm_set1_ps(1.0 / 64.0);
        for (mut c, out) in rows.into_iter().zip(output.as_chunks_mut::<32>().0) {
            dct1d_8(&mut c);
            for (t, &group) in c.as_chunks::<4>().0.iter().enumerate() {
                let mut tile = group;
                transpose_4x4(&mut tile);
                for (dst, v) in out.as_chunks_mut::<8>().0.iter_mut().zip(tile) {
                    // SAFETY: t is the index of one of two 4-lane tiles.
                    unsafe { _mm_storeu_ps(dst[4 * t..].as_mut_ptr(), _mm_mul_ps(v, scale)) };
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn split<const N: usize, const HALF: usize>(
        load: impl Fn(usize) -> __m128,
        weights: &[f32; HALF],
        dct: impl Fn(&mut [__m128; HALF]),
    ) -> [__m128; N] {
        const { assert!(N == 2 * HALF) };
        let mut even = [_mm_setzero_ps(); HALF];
        let mut odd = [_mm_setzero_ps(); HALF];
        for i in 0..HALF {
            let lo = load(i);
            let hi = load(N - 1 - i);
            even[i] = _mm_add_ps(lo, hi);
            odd[i] = _mm_mul_ps(_mm_sub_ps(lo, hi), _mm_set1_ps(weights[i]));
        }
        dct(&mut even);
        dct(&mut odd);
        odd[0] = _mm_add_ps(
            _mm_mul_ps(odd[0], _mm_set1_ps(std::f32::consts::SQRT_2)),
            odd[1],
        );
        for i in 1..HALF - 1 {
            odd[i] = _mm_add_ps(odd[i], odd[i + 1]);
        }
        let mut c = [_mm_setzero_ps(); N];
        for i in 0..HALF {
            c[2 * i] = even[i];
            c[2 * i + 1] = odd[i];
        }
        c
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn dct32_strip(load: impl Fn(usize) -> __m128) -> [__m128; 32] {
        split(load, &crate::dct::WC32, |c| *c = dct16_strip(|i| c[i]))
    }

    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct32x32_sse41(input: DctInput<'_, 32, 32>, output: &mut [f32; 1024]) {
        // Transpose 4x4 tiles so the second pass loads four frequencies
        // together. DctInput validates the full width of each row.
        let mut scratch = [[_mm_setzero_ps(); 32]; 8];
        for strip in 0..8 {
            let c = dct32_strip(|i| unsafe { _mm_loadu_ps(input.row(i)[4 * strip..].as_ptr()) });
            for (row, &group) in scratch.iter_mut().zip(c.as_chunks::<4>().0) {
                let mut tile = group;
                transpose_4x4(&mut tile);
                row[4 * strip..4 * strip + 4].copy_from_slice(&tile);
            }
        }
        let scale = _mm_set1_ps(1.0 / 1024.0);
        for (t, row) in scratch.iter().enumerate() {
            let c = dct32_strip(|i| row[i]);
            for (chunk, v) in output.as_chunks_mut::<32>().0.iter_mut().zip(c) {
                // SAFETY: t < 8, and each chunk holds 32 coefficients.
                unsafe { _mm_storeu_ps(chunk[4 * t..].as_mut_ptr(), _mm_mul_ps(v, scale)) };
            }
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn dct16_strip(load: impl Fn(usize) -> __m128) -> [__m128; 16] {
        split(load, &crate::dct::WC16, |c| dct1d_8(c))
    }

    // Work along the longer axis first for both orientations. Both store the
    // 16-point frequencies contiguously, as does the scalar implementation.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn first_pass_16<const W: usize, const H: usize, const SHORT: usize>(
        input: DctInput<'_, W, H>,
    ) -> [[__m128; SHORT]; 4] {
        const {
            assert!((W == 16 && H == SHORT) || (H == 16 && W == SHORT));
            assert!(SHORT == 8 || SHORT == 16)
        };
        let mut scratch = [[_mm_setzero_ps(); SHORT]; 4];
        // With two or four fixed offsets LLVM can see that the strips
        // overwrite every scratch lane and eliminate the initial zero fill.
        let mut transform_strip = |x: usize| {
            let c = if H == 16 {
                dct16_strip(|i| unsafe { _mm_loadu_ps(input.row(i)[x..].as_ptr()) })
            } else {
                // Four adjacent rows become one SIMD strip of 16 samples.
                let mut cols = [_mm_setzero_ps(); 16];
                for (t, tile) in cols.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *tile = std::array::from_fn(|i| unsafe {
                        _mm_loadu_ps(input.row(x + i)[4 * t..].as_ptr())
                    });
                    transpose_4x4(tile);
                }
                dct16_strip(|i| cols[i])
            };
            for (row, &group) in scratch.iter_mut().zip(c.as_chunks::<4>().0) {
                let mut tile = group;
                transpose_4x4(&mut tile);
                row[x..x + 4].copy_from_slice(&tile);
            }
        };
        transform_strip(0);
        transform_strip(4);
        if SHORT == 16 {
            transform_strip(8);
            transform_strip(12);
        }
        scratch
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn store<const N: usize>(out: &mut [f32], t: usize, values: [__m128; N]) {
        assert!(t < 4);
        let scale = _mm_set1_ps(1.0 / ((N * 16) as f32));
        for (chunk, v) in out.as_chunks_mut::<16>().0.iter_mut().zip(values) {
            // SAFETY: t is the index of one of four 4-lane strips.
            unsafe { _mm_storeu_ps(chunk[t * 4..].as_mut_ptr(), _mm_mul_ps(v, scale)) };
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn finish_8(mut values: [__m128; 8], t: usize, out: &mut [f32]) {
        dct1d_8(&mut values);
        store(out, t, values);
    }

    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct8x16_sse41(input: DctInput<'_, 16, 8>, output: &mut [f32; 128]) {
        for (t, row) in first_pass_16(input).into_iter().enumerate() {
            finish_8(row, t, output);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct16x8_sse41(input: DctInput<'_, 8, 16>, output: &mut [f32; 128]) {
        for (t, row) in first_pass_16(input).into_iter().enumerate() {
            finish_8(row, t, output);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct16x16_sse41(input: DctInput<'_, 16, 16>, output: &mut [f32; 256]) {
        for (t, row) in first_pass_16::<16, 16, 16>(input).into_iter().enumerate() {
            store(output, t, dct16_strip(|i| row[i]));
        }
    }

    /// Each eight-column strip supplies a rectangle and both adjacent squares.
    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct16_row_sse41(input: DctInput<'_, 64, 16>, output: &mut [f32; 2816]) {
        let mut prev = [[_mm_setzero_ps(); 8]; 4];
        let (pairs, squares) = output.split_at_mut(1024);
        for (x, pair) in pairs.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let cols: [[__m128; 16]; 2] = std::array::from_fn(|s| {
                // SAFETY: x selects eight pixels and s selects a four-pixel half.
                dct16_strip(|i| unsafe { _mm_loadu_ps(input.row(i)[x * 8 + s * 4..].as_ptr()) })
            });
            for (q, left) in prev.iter_mut().enumerate() {
                let mut right = [_mm_setzero_ps(); 8];
                for (part, src) in right.as_chunks_mut::<4>().0.iter_mut().zip(&cols) {
                    *part = src.as_chunks::<4>().0[q];
                    transpose_4x4(part);
                }
                finish_8(right, q, pair);
                if x != 0 {
                    let c = dct16_strip(|i| if i < 8 { left[i] } else { right[i - 8] });
                    store(&mut squares.as_chunks_mut::<256>().0[x - 1], q, c);
                }
                *left = right;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(crate) fn dct16_pair_sse41(input: DctInput<'_, 16, 16>, output: &mut [f32; 512]) {
        for (t, row) in first_pass_16::<16, 16, 16>(input).into_iter().enumerate() {
            store(&mut output[..256], t, dct16_strip(|i| row[i]));
            for (&half, dst) in row
                .as_chunks::<8>()
                .0
                .iter()
                .zip(output[256..].as_chunks_mut::<128>().0)
            {
                finish_8(half, t, dst);
            }
        }
    }
}
