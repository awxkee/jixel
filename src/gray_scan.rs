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
//! Whether interleaved RGB or RGBA samples hold a gray image: R, G and B
//! equal in every pixel. One pass over the input in whole rows, stopping at
//! the first row with a colored pixel, so a color image costs about one row.

/// Reports whether every pixel of one interleaved run has R, G and B equal.
pub(crate) type GrayKernel<T> = fn(&[T]) -> bool;

pub(crate) trait GraySample: Copy + 'static {
    /// The kernel of this sample type for 3 (RGB) or 4 (RGBA) channels.
    fn gray_kernel(channels: usize) -> GrayKernel<Self>;
}

/// Samples per kernel call when rows are shorter: narrow images scan a few
/// rows at once instead of paying a call for each.
const MIN_RUN_SAMPLES: usize = 1024;

/// Whether every pixel of `input` (`channels` interleaved samples each,
/// rows of `width` pixels) has R, G and B equal. Alpha is not looked at.
pub(crate) fn is_gray<T: GraySample>(input: &[T], width: usize, channels: usize) -> bool {
    let row = width * channels;
    if row == 0 {
        return true;
    }
    let kernel = T::gray_kernel(channels);
    input
        .chunks(row * MIN_RUN_SAMPLES.div_ceil(row))
        .all(kernel)
}

impl GraySample for u8 {
    #[allow(unreachable_code)]
    fn gray_kernel(channels: usize) -> GrayKernel<u8> {
        let rgba = channels == 4;
        debug_assert!(rgba || channels == 3);
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        return if rgba {
            |row| unsafe { crate::neon::gray_rgba8_neon(row) }
        } else {
            |row| unsafe { crate::neon::gray_rgb8_neon(row) }
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            return if rgba {
                |row| unsafe { crate::avx::gray_rgba8_avx2(row) }
            } else {
                |row| unsafe { crate::avx::gray_rgb8_avx2(row) }
            };
        }
        #[cfg(all(target_arch = "x86_64", feature = "sse"))]
        return if rgba {
            |row| unsafe { crate::sse::gray_rgba8_sse2(row) }
        } else {
            |row| unsafe { crate::sse::gray_rgb8_sse2(row) }
        };
        #[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
        return if rgba {
            crate::wasm::gray_rgba8_wasm
        } else {
            crate::wasm::gray_rgb8_wasm
        };
        if rgba {
            gray_scalar::<u8, 4>
        } else {
            gray_scalar::<u8, 3>
        }
    }
}

impl GraySample for u16 {
    #[allow(unreachable_code)]
    fn gray_kernel(channels: usize) -> GrayKernel<u16> {
        let rgba = channels == 4;
        debug_assert!(rgba || channels == 3);
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        return if rgba {
            |row| unsafe { crate::neon::gray_rgba16_neon(row) }
        } else {
            |row| unsafe { crate::neon::gray_rgb16_neon(row) }
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            return if rgba {
                |row| unsafe { crate::avx::gray_rgba16_avx2(row) }
            } else {
                |row| unsafe { crate::avx::gray_rgb16_avx2(row) }
            };
        }
        #[cfg(all(target_arch = "x86_64", feature = "sse"))]
        return if rgba {
            |row| unsafe { crate::sse::gray_rgba16_sse2(row) }
        } else {
            |row| unsafe { crate::sse::gray_rgb16_sse2(row) }
        };
        #[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
        return if rgba {
            crate::wasm::gray_rgba16_wasm
        } else {
            crate::wasm::gray_rgb16_wasm
        };
        if rgba {
            gray_scalar::<u16, 4>
        } else {
            gray_scalar::<u16, 3>
        }
    }
}

/// The reference kernel, and the tail of every vector one. No early exit
/// inside the run: the differences accumulate, which compilers vectorize.
#[inline]
pub(crate) fn gray_scalar<T, const CHANNELS: usize>(row: &[T]) -> bool
where
    T: Copy + Default + PartialEq + std::ops::BitXor<Output = T> + std::ops::BitOr<Output = T>,
{
    let differ = row
        .as_chunks::<CHANNELS>()
        .0
        .iter()
        .fold(T::default(), |differ, px| {
            differ | (px[0] ^ px[1]) | (px[1] ^ px[2])
        });
    differ == T::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gray runs of every length around the vector sizes, at every start
    /// offset the loads can see, then one sample changed at a time: color
    /// samples must be caught wherever they sit, alpha never is.
    fn check<T: GraySample>(
        kernel: GrayKernel<T>,
        channels: usize,
        level: impl Fn(usize) -> T,
        flip: impl Fn(T) -> T,
    ) {
        for pixels in 0..80 {
            let gray: Vec<T> = (0..pixels)
                .flat_map(|i| (0..channels).map(move |c| (i, c)))
                .map(|(i, c)| level(if c < 3 { i } else { i + 101 }))
                .collect();
            for start in 0..pixels.min(5) {
                assert!(
                    kernel(&gray[start * channels..]),
                    "{pixels} px from {start}"
                );
            }
            for at in 0..gray.len() {
                let mut one = gray.clone();
                one[at] = flip(one[at]);
                let alpha = at % channels == 3;
                assert_eq!(kernel(&one), alpha, "{pixels} px, sample {at}");
                assert_eq!(is_gray(&one, 1, channels), alpha);
            }
        }
    }

    fn check_both<const CHANNELS: usize>(narrow: GrayKernel<u8>, wide: GrayKernel<u16>) {
        for bit in [0, 7] {
            check(narrow, CHANNELS, |i| (i * 37) as u8, |v| v ^ (1 << bit));
        }
        for bit in [0, 8, 15] {
            check(wide, CHANNELS, |i| (i * 4099) as u16, |v| v ^ (1 << bit));
        }
    }

    #[test]
    fn kernels_catch_one_colored_sample_anywhere() {
        check_both::<3>(u8::gray_kernel(3), u16::gray_kernel(3));
        check_both::<4>(u8::gray_kernel(4), u16::gray_kernel(4));
        check_both::<3>(gray_scalar::<u8, 3>, gray_scalar::<u16, 3>);
        check_both::<4>(gray_scalar::<u8, 4>, gray_scalar::<u16, 4>);
    }

    /// The SSE2 kernels, which the AVX2 ones shadow where both exist.
    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "sse"))]
    fn sse2_kernels_catch_one_colored_sample_anywhere() {
        check_both::<3>(
            |row| unsafe { crate::sse::gray_rgb8_sse2(row) },
            |row| unsafe { crate::sse::gray_rgb16_sse2(row) },
        );
        check_both::<4>(
            |row| unsafe { crate::sse::gray_rgba8_sse2(row) },
            |row| unsafe { crate::sse::gray_rgba16_sse2(row) },
        );
    }

    #[test]
    fn scan_matches_the_reference_on_rows() {
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for (width, height) in [(1, 1), (1, 700), (7, 13), (129, 9), (640, 5), (2049, 3)] {
            for channels in [3usize, 4] {
                let mut image = vec![0u8; width * height * channels];
                for px in image.chunks_exact_mut(channels) {
                    let v = next();
                    px[..3].fill(v as u8);
                    if channels == 4 {
                        px[3] = (v >> 8) as u8;
                    }
                }
                let wide: Vec<u16> = image.iter().map(|&v| u16::from(v) * 257).collect();
                assert!(is_gray(&image, width, channels));
                assert!(is_gray(&wide, width, channels));
                for _ in 0..32 {
                    let at = next() as usize % (width * height) * channels + next() as usize % 3;
                    let (mut a, mut b) = (image.clone(), wide.clone());
                    a[at] ^= 0x10;
                    b[at] ^= 0x100;
                    assert!(!is_gray(&a, width, channels));
                    assert!(!is_gray(&b, width, channels));
                }
            }
        }
        assert!(is_gray::<u8>(&[], 0, 3));
    }
}
