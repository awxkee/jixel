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

//! Motion-blur detection for the shallow XYB Modular profile.
use super::{
    CodingTransform, EncodeConfig, EncodeError, LossyModular, Speed, checked_buffer_size,
    encode_image_selected,
};

/// Vertical over horizontal luma difference from which a photo counts as
/// horizontally blurred (ln ratio >= 0.5).
const BLUR_MIN_ANISOTROPY: f64 = 1.6487;
/// Largest share of exactly equal neighbours. Panning shots with smooth
/// backgrounds reach 0.34; flat art with a directional pattern 0.56-0.99.
const BLUR_MAX_EQUAL_SHARE: f64 = 0.35;
/// Least slope of ln gradient energy over five 2x scales: the picture is
/// soft, not merely striped. Striped sharp scenes (stairs, plank walls,
/// facades) sit at -0.1 to 0.25 and lost up to 67 %; panning shots at
/// 0.37-0.75.
const BLUR_MIN_SCALE_SLOPE: f64 = 0.35;
/// Shallow-profile distance over the requested one. The medians at equal
/// SSIMULACRA2 and Butteraugli over 17 directionally blurred photos are
/// 1.05, 1.02, 1.00 and 0.86 at d 1, 1.5, 2 and 3; at those, 15 of 68 files
/// came out worse on both metrics by a hair (2 % of distance separates
/// them). These are 2-4 % finer, where none of the 68 did.
const BLUR_DISTANCE_MAP: [(f32, f32); 4] = [(1.0, 1.029), (1.5, 1.0), (2.0, 0.96), (3.0, 0.84)];
/// The same for an oblique pan, which the axis map left 3-16 % larger at
/// much higher scores. On the two photos it rests on, the file matches the
/// default's size at 1.10 / 1.03 / 1.04 / 1.00 / 0.99 / 0.95 (one) and
/// 1.06 / 1.02 / 1.03 / 1.04 / 1.04 / 0.97 (the other), and the first of
/// SSIMULACRA2, Butteraugli and CVVDP to fall below the default does so at
/// 1.16 / 1.07 / 1.08 / 1.11 / 1.08 / 1.02 and 1.07 / 1.03 / 1.04 / 1.06 /
/// 1.02 / 0.97. These sit 1 % under the lower of each pair.
const BLUR_OBLIQUE_DISTANCE_MAP: [(f32, f32); 6] = [
    (1.0, 1.06),
    (1.25, 1.025),
    (1.5, 1.03),
    (2.0, 1.04),
    (2.5, 1.007),
    (3.0, 0.96),
];

pub(crate) type Pixel = [u8; 3];

#[inline]
pub(crate) fn blur_luma(p: &Pixel) -> i32 {
    (77 * i32::from(p[0]) + 150 * i32::from(p[1]) + 29 * i32::from(p[2])) >> 8
}

// Horizontal and vertical luma differences, then exact RGB matches.
// Each call covers at most 4095 cells. Only the frame totals need u64.
pub(crate) type RowStats = (u32, u32, u32);
type RowFn = fn(&[Pixel], &[Pixel]) -> RowStats;

pub(crate) fn motion_row_stats_scalar(above: &[Pixel], row: &[Pixel]) -> RowStats {
    let (mut dx, mut dy, mut equal) = (0, 0, 0);
    let mut left = &row[0];
    let mut west = blur_luma(left);
    for (p, north) in row[1..].iter().zip(&above[1..]) {
        let y = blur_luma(p);
        dx += y.abs_diff(west);
        dy += y.abs_diff(blur_luma(north));
        equal += u32::from(p == left) + u32::from(p == north);
        left = p;
        west = y;
    }
    (dx, dy, equal)
}

#[allow(unreachable_code)]
fn select_row() -> RowFn {
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    return |a, b| unsafe { crate::neon::motion_row_stats_neon(a, b) };
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::is_x86_feature_detected!("avx2") {
        return |a, b| unsafe { crate::avx::motion_row_stats_avx2(a, b) };
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
    if std::is_x86_feature_detected!("sse4.1") {
        return |a, b| unsafe { crate::sse::motion_row_stats_sse41(a, b) };
    }
    motion_row_stats_scalar
}

/// A tilted pan can spread motion over both image axes. Compare the two
/// diagonals of the same cells. Both quiet areas and strong edges must occur.
fn oblique_pan(luma: &[u8], width: usize) -> bool {
    let (mut down, mut up, mut quiet, mut edges) = (0u32, 0u32, 0u32, 0u32);
    let rows = luma.chunks_exact(2 * width);
    let cells = (rows.len() * (width - 1)) as u32;
    // Fewer than 2^23 cells of at most 255 each.
    for pair in rows {
        let (above, below) = pair.split_at(width);
        for x in 1..width {
            let (p, w, n) = (below[x], below[x - 1], above[x]);
            down += u32::from(p.abs_diff(above[x - 1]));
            up += u32::from(w.abs_diff(n));
            let activity = p.abs_diff(w).max(p.abs_diff(n));
            quiet += u32::from(activity <= 1);
            edges += u32::from(activity >= 16);
        }
    }
    down != up
        && 4 * u64::from(down.max(up)) >= 5 * u64::from(down.min(up))
        && 8 * quiet >= 3 * cells
        && 24 * edges >= cells
}

// Each level averages 2x2 cells. At level s the squared f32 differences
// are multiples of 1/16^s. Even for s=4, summing a plane in those units
// takes fewer than 50 bits. Independent f64 lanes therefore sum exactly.
fn squares(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = [0.0f64; 4];
    let (a, ar) = a.as_chunks::<4>();
    let (b, br) = b.as_chunks::<4>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..4 {
            let d = a[i] - b[i];
            acc[i] += f64::from(d * d);
        }
    }
    acc.into_iter().sum::<f64>()
        + ar.iter()
            .zip(br)
            .map(|(a, b)| f64::from((a - b) * (a - b)))
            .sum::<f64>()
}

fn scale_slope(luma: &[u8], width: usize, height: usize) -> f64 {
    let energy = |ex: f64, ey: f64, w: usize, h: usize| {
        let e = ex / (h * (w - 1)) as f64 + ey / ((h - 1) * w) as f64;
        (e + 1e-6).ln()
    };
    // Full-resolution differences are integers. A row sum fits in u32.
    let sum = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| {
                let d = u32::from(a.abs_diff(b));
                d * d
            })
            .sum::<u32>()
    };
    let mut ex = 0u64;
    let mut ey = 0u64;
    for row in luma.chunks_exact(width) {
        ex += u64::from(sum(&row[1..], row));
    }
    for (a, b) in luma[width..]
        .chunks_exact(width)
        .zip(luma.chunks_exact(width))
    {
        ey += u64::from(sum(a, b));
    }
    let mut slope = -2.0 * energy(ex as f64, ey as f64, width, height) / 10.0;
    let (mut w, mut h) = (width / 2, height / 2);
    let mut plane = Vec::with_capacity(w * h);
    for rows in luma.chunks_exact(width * 2) {
        let (a, b) = rows.split_at(width);
        plane.extend(a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0).map(
            |(&[a, b], &[c, d])| {
                f32::from(u16::from(a) + u16::from(b) + u16::from(c) + u16::from(d)) * 0.25
            },
        ));
    }
    for scale in 1..=4 {
        // The middle scale has zero weight in the fitted slope.
        if scale != 2 {
            let mut ex = 0.0;
            let mut ey = 0.0;
            for (i, row) in plane[..w * h].chunks_exact(w).enumerate() {
                ex += squares(&row[1..], &row[..w - 1]);
                if i > 0 {
                    ey += squares(row, &plane[(i - 1) * w..i * w]);
                }
            }
            slope += (scale as f64 - 2.0) * energy(ex, ey, w, h) / 10.0;
        }
        if scale == 4 {
            break;
        }
        let (w2, h2) = (w / 2, h / 2);
        for y in 0..h2 {
            for x in 0..w2 {
                let a = 2 * y * w + 2 * x;
                let b = a + w;
                plane[y * w2 + x] = (plane[a] + plane[a + 1] + plane[b] + plane[b + 1]) * 0.25;
            }
        }
        (w, h) = (w2, h2);
    }
    slope
}

/// A panning shot can use shallow XYB Modular in place of VarDCT.
/// The original axis test selected 35 photos (23 held out), 6.5 %
/// smaller at equal SSIMULACRA2 and 4.9 % at equal Butteraugli (worst
/// +4.7 %). The oblique fallback keeps the same distance mapping.
pub(super) fn directional_blur_frame(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Option<Result<Vec<u8>, EncodeError>> {
    if config.lossless
        || config.speed != Speed::Medium
        || config.lossy_modular != LossyModular::Off
        || config.coding_transform != CodingTransform::Xyb
        || config.progressive
        || config.progressive_dc
        || config.near_lossless != 0
        || config.icc_profile.is_some()
        || config.gray
        // Below d 1 two of 17 photos still came out worse on both metrics.
        || !(1.0..=3.0).contains(&config.distance)
        || !(64..=4096).contains(&width)
        || !(64..=4096).contains(&height)
        || !checked_buffer_size::<u8>(width, height, 3).is_ok_and(|size| size == input.len())
    {
        return None;
    }

    let row_stats = select_row();
    let rgb = input.as_chunks::<3>().0;
    let pairs = (2 * (height / 2) * (width - 1)) as u64;
    let max_equal = (BLUR_MAX_EQUAL_SHARE * pairs as f64) as u64;
    let (mut dx, mut dy, mut equal) = (0u64, 0u64, 0u64);
    for rows in rgb.chunks_exact(2 * width) {
        let (above, row) = rows.split_at(width);
        let (x, y, e) = row_stats(above, row);
        dx += u64::from(x);
        dy += u64::from(y);
        equal += u64::from(e);
        // Counts can only increase. Flat art need not finish the scan.
        if equal > max_equal {
            return None;
        }
    }
    let oblique = (dy as f64) < BLUR_MIN_ANISOTROPY * dx as f64;
    if oblique {
        // Check diagonals only on a weaker horizontal pan with smooth
        // areas. Below d2 the borderline cases lost CVVDP on resampled
        // photos, so require 1/4 equal neighbors there instead of 1/8.
        let divisor = if config.distance < 2.0 { 4 } else { 8 };
        if 4 * dy < 5 * dx || divisor * equal < pairs {
            return None;
        }
    }

    let luma: Vec<_> = rgb.iter().map(|p| blur_luma(p) as u8).collect();
    if (oblique && !oblique_pan(&luma, width))
        || scale_slope(&luma, width, height) < BLUR_MIN_SCALE_SLOPE
    {
        return None;
    }
    let d = config.distance;
    let map: &[(f32, f32)] = if oblique {
        &BLUR_OBLIQUE_DISTANCE_MAP
    } else {
        &BLUR_DISTANCE_MAP
    };
    let i = map
        .iter()
        .rposition(|&(at, _)| at <= d)
        .unwrap_or(0)
        .min(map.len() - 2);
    let ((d0, k0), (d1, k1)) = (map[i], map[i + 1]);
    let t = ((d.ln() - d0.ln()) / (d1.ln() - d0.ln())).clamp(0.0, 1.0);
    let mut blurred = config.clone();
    blurred.lossy_modular = LossyModular::Force;
    blurred.modular_motion = true;
    blurred.distance = d * (k0 + t * (k1 - k0));
    Some(encode_image_selected(input, width, height, &blurred))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_stats_match_scalar_for_partial_blocks_and_counter_limits() {
        let selected = select_row();
        let mut state = 51u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let mut a = [[0; 3]; 4096];
        let mut b = a;
        for i in 0..a.len() {
            a[i] = [next(), next(), next()];
            b[i] = match i % 5 {
                0 => a[i],
                1 => b[i - 1],
                2 => [255; 3],
                _ => [next(), next(), next()],
            };
        }
        for n in (1..=129).chain(4079..=4096) {
            assert_eq!(
                selected(&a[..n], &b[..n]),
                motion_row_stats_scalar(&a[..n], &b[..n])
            );
        }
        assert_eq!(
            selected(&[[255; 3]; 4096], &[[0; 3]; 4096]),
            (0, 4095 * 255, 4095)
        );
        assert_eq!(selected(&[[1; 3]; 4096], &[[1; 3]; 4096]), (0, 0, 8190));
    }

    #[test]
    fn slope_matches_the_five_level_float_pyramid() {
        for (w, h) in [(64, 64), (95, 131), (347, 193)] {
            let luma: Vec<u8> = (0..w * h).map(|i| (i * 29 + (i / w) * 71) as u8).collect();
            let mut plane: Vec<_> = luma.iter().copied().map(f32::from).collect();
            let (mut width, mut height) = (w, h);
            let mut expected = 0.0;
            for level in 0..5 {
                let sq = |a: f32, b: f32| f64::from((a - b) * (a - b));
                let (mut ex, mut ey) = (0.0, 0.0);
                for (i, &v) in plane.iter().enumerate() {
                    if i % width != 0 {
                        ex += sq(v, plane[i - 1]);
                    }
                    if i >= width {
                        ey += sq(v, plane[i - width]);
                    }
                }
                let energy =
                    ex / ((width - 1) * height) as f64 + ey / (width * (height - 1)) as f64;
                expected += (level as f64 - 2.0) * (energy + 1e-6).ln() / 10.0;
                let mut next = Vec::new();
                for y in 0..height / 2 {
                    for x in 0..width / 2 {
                        let j = 2 * (y * width + x);
                        next.push(
                            (plane[j] + plane[j + 1] + plane[j + width] + plane[j + width + 1])
                                / 4.0,
                        );
                    }
                }
                plane = next;
                width /= 2;
                height /= 2;
            }
            assert_eq!(scale_slope(&luma, w, h).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn oblique_pan_needs_both_a_quiet_background_and_detail() {
        let (w, h) = (129, 97);
        let render = |mirrored: bool, background: bool, detail: bool| {
            let mut input = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let pos = if mirrored { w - 1 - x } else { x };
                    let high = (pos + 2 * y) % 6 < 3;
                    let value = if (background && y < h / 2) || !high {
                        40
                    } else if detail {
                        200
                    } else {
                        44
                    };
                    input.push(value);
                }
            }
            input
        };
        for mirrored in [false, true] {
            let pan = render(mirrored, true, true);
            assert!(oblique_pan(&pan, w));
            assert!(!oblique_pan(&render(mirrored, true, false), w));
            assert!(!oblique_pan(&render(mirrored, false, true), w));
        }
    }
}
