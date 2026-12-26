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
//! Separable 19-tap blur for the X DC step search.

const TAPS: usize = 19;
type Kernel = [f32; TAPS];

pub(crate) struct Filter {
    pub(crate) horizontal: fn(&[f32], &Kernel, &mut [f32]),
    pub(crate) vertical_energy: fn(&[f32], &Kernel, usize) -> f64,
}

/// Choose once per DC plane. The last vector may overlap an earlier one,
/// so each row must contain at least one whole block.
#[allow(unused_variables)]
pub(crate) fn select(width: usize) -> Filter {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if width >= avx::BLOCK && is_x86_feature_detected!("avx2") {
        return avx::FILTER;
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
    if width >= sse::BLOCK && is_x86_feature_detected!("sse4.1") {
        return sse::FILTER;
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    if width >= neon::BLOCK {
        return neon::FILTER;
    }
    #[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
    if width >= wasm::BLOCK {
        return wasm::FILTER;
    }
    Filter {
        horizontal,
        vertical_energy,
    }
}

fn horizontal(src: &[f32], kernel: &Kernel, dst: &mut [f32]) {
    for (out, window) in dst.iter_mut().zip(src.windows(kernel.len())) {
        *out = kernel
            .iter()
            .zip(window)
            .fold(0.0, |sum, (&tap, &v)| sum + tap * v);
    }
}

fn vertical_energy(src: &[f32], kernel: &Kernel, width: usize) -> f64 {
    let n = src.len() - (kernel.len() - 1) * width;
    let mut energy = 0.0;
    // Bound scratch space and vectorize across outputs before reducing.
    let mut values = [0.0; 128];
    for i in (0..n).step_by(values.len()) {
        let len = values.len().min(n - i);
        let rows: [_; TAPS] = std::array::from_fn(|j| &src[i + j * width..][..len]);
        for (x, out) in values[..len].iter_mut().enumerate() {
            *out = kernel
                .iter()
                .zip(&rows)
                .fold(0.0, |sum, (&tap, row)| sum + tap * row[x]);
        }
        for &v in &values[..len] {
            let v = f64::from(v);
            energy += v * v;
        }
    }
    energy
}

#[allow(unused_macros)]
macro_rules! blur {
    ($module:ident, $feature:literal, $lanes:literal, $vectors:literal) => {
        mod $module {
            use super::{Filter, Kernel};
            use crate::simd::$module::f32 as v;

            pub(super) const BLOCK: usize = $lanes * $vectors;
            // WASM enables SIMD for the entire build, so these calls are safe there.
            #[cfg_attr(target_arch = "wasm32", allow(unused_unsafe))]
            pub(super) const FILTER: Filter = Filter {
                // SAFETY: select checks the target feature for both functions.
                horizontal: |src, kernel, dst| unsafe { horizontal(src, kernel, dst) },
                vertical_energy: |src, kernel, w| unsafe { vertical_energy(src, kernel, w) },
            };

            // One output per lane. Successive taps advance by one sample
            // horizontally and by one row vertically.
            #[inline]
            #[target_feature(enable = $feature)]
            fn block(src: &[f32], kernel: &Kernel, stride: usize) -> [f32; BLOCK] {
                assert!(src.len() >= BLOCK && stride <= (src.len() - BLOCK) / (kernel.len() - 1));
                let mut sums = [v::splat(0.0); $vectors];
                let mut out = [0.0; BLOCK];
                // SAFETY: The last tap has a full block left. Each vector
                // accesses a disjoint group of lanes within that block.
                unsafe {
                    for (j, &tap) in kernel.iter().enumerate() {
                        let row = src.as_ptr().add(j * stride);
                        let weight = v::splat(tap);
                        for (i, sum) in sums.iter_mut().enumerate() {
                            // Keep the tap order and separate multiply/add rounding.
                            *sum = v::add(*sum, v::mul(weight, v::load(row.add(i * $lanes))));
                        }
                    }
                    for (i, sum) in sums.into_iter().enumerate() {
                        v::store(out.as_mut_ptr().add(i * $lanes), sum);
                    }
                }
                out
            }

            #[target_feature(enable = $feature)]
            fn horizontal(src: &[f32], kernel: &Kernel, dst: &mut [f32]) {
                // Overlap the last store for a partial block.
                let mut i = 0;
                loop {
                    dst[i..i + BLOCK].copy_from_slice(&block(&src[i..], kernel, 1));
                    if i + BLOCK == dst.len() {
                        break;
                    }
                    i = (i + BLOCK).min(dst.len() - BLOCK);
                }
            }

            #[target_feature(enable = $feature)]
            fn vertical_energy(src: &[f32], kernel: &Kernel, width: usize) -> f64 {
                let n = src.len() - (kernel.len() - 1) * width;
                let mut energy = 0.0;
                // Keep the f64 reduction in raster order across blocks.
                let mut x = 0;
                while x + BLOCK <= n {
                    for value in block(&src[x..], kernel, width) {
                        let v = f64::from(value);
                        energy += v * v;
                    }
                    x += BLOCK;
                }
                // Overlap the final load but count each sample exactly once.
                if x < n {
                    let tail = block(&src[n - BLOCK..], kernel, width);
                    for &value in &tail[BLOCK - (n - x)..] {
                        let v = f64::from(value);
                        energy += v * v;
                    }
                }
                energy
            }
        }
    };
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
blur!(neon, "neon", 4, 2);
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
blur!(avx, "avx2", 8, 3);
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
blur!(sse, "sse4.1", 4, 3);
#[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
blur!(wasm, "simd128", 4, 3);
