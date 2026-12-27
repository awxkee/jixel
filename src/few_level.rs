/*
 * // Copyright (c) Radzivon Bartoshyk 11/2026. All rights reserved.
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

//! Lossy coding of few-level gray line art: manga pages and ink drawings
//! whose pixels are black, white and the anti-aliased edges between them.
//!
//! Such a page is quantized to a handful of gray levels and handed to the
//! lossless coder.

use crate::shared_sort::SharedSort;

/// Gray values this close to black or white count as the page's ink and
/// paper; the rest is "mid" gray.
const END_MARGIN: u8 = 24;
/// Ink and paper proper: within this of black or white.
const PURE_MARGIN: u8 = 8;

/// A page takes the few-level path when at most this share of its pixels is
/// smooth tone: mid gray whose 5x5 neighborhood spans less than
/// [`SMOOTH_RANGE`] levels. Line art measures 0.000-0.039, shaded pages and
/// scans 0.043-0.38.
const MAX_SMOOTH_SHARE: f64 = 0.04;
const SMOOTH_RANGE: u8 = 48;
/// ...and at most this share lies between pure and mid gray, where JPEG
/// ringing and scanner noise sit; a quantizer would keep that noise as
/// texture (a JPEG-sourced page: 0.19, twice the VarDCT bytes).
const MAX_DIRTY_SHARE: f64 = 0.1;
/// ...and at least this share is pure ink or paper.
const MIN_PURE_SHARE: f64 = 0.4;

/// The smooth-tone share is measured on every `SAMPLE_STEP`-th pixel of
/// every `SAMPLE_STEP`-th row.
const SAMPLE_STEP: usize = 3;

fn level_count(distance: f32) -> usize {
    ((20.0 / distance).round() as usize).clamp(MIN_LEVELS, 64)
}

const MIN_LEVELS: usize = 6;

/// A page with at most this many gray levels is already a few-level page
/// and is coded exactly: it is distribution-format manga, whose levels
/// carry its screens.
const EXACT_MAX_LEVELS: usize = 16;

/// Whether `gray` is few-level line art (see the module doc).
fn is_line_art(gray: &[u8], width: usize, height: usize, histogram: &[usize; 256]) -> bool {
    if width < 8 || height < 8 {
        return false;
    }
    let total = gray.len() as f64;
    let share = |levels: std::ops::RangeInclusive<usize>| {
        histogram[levels].iter().sum::<usize>() as f64 / total
    };
    let (pure, end) = (usize::from(PURE_MARGIN), usize::from(END_MARGIN));
    let pure_share = share(0..=pure) + share(255 - pure..=255);
    let dirty_share = share(pure + 1..=end) + share(255 - end..=255 - pure - 1);
    if pure_share < MIN_PURE_SHARE || dirty_share > MAX_DIRTY_SHARE {
        return false;
    }
    let is_mid = |value: u8| value > END_MARGIN && value < 255 - END_MARGIN;
    let (mut samples, mut smooth) = (0usize, 0usize);
    for y in (2..height - 2).step_by(SAMPLE_STEP) {
        for x in (2..width - 2).step_by(SAMPLE_STEP) {
            samples += 1;
            if !is_mid(gray[y * width + x]) {
                continue;
            }
            let (mut low, mut high) = (255u8, 0u8);
            for row in gray[(y - 2) * width..(y + 3) * width].chunks_exact(width) {
                for &value in &row[x - 2..x + 3] {
                    low = low.min(value);
                    high = high.max(value);
                }
            }
            smooth += usize::from(high - low < SMOOTH_RANGE);
        }
    }
    samples > 0 && (smooth as f64) <= MAX_SMOOTH_SHARE * samples as f64
}

/// The `count` levels that minimize the squared error of the histogram
/// (Lloyd-Max), with the darkest and lightest present values kept; as a
/// value-to-level table.
fn level_table(histogram: &[usize; 256], count: usize) -> [u8; 256] {
    let low = histogram.iter().position(|&n| n != 0).unwrap_or(0);
    let high = histogram.iter().rposition(|&n| n != 0).unwrap_or(255);
    let mut levels: Vec<f64> = (0..count)
        .map(|i| low as f64 + (high - low) as f64 * i as f64 / (count - 1) as f64)
        .collect();
    for _ in 0..30 {
        // Each inner level moves to the mean of the values nearest to it.
        for i in 1..count - 1 {
            let from = ((levels[i - 1] + levels[i]) / 2.0).floor() as usize + 1;
            let to = ((levels[i] + levels[i + 1]) / 2.0).floor() as usize;
            let (mut weight, mut sum) = (0f64, 0f64);
            for value in from..=to.min(255) {
                weight += histogram[value] as f64;
                sum += histogram[value] as f64 * value as f64;
            }
            if weight > 0.0 {
                levels[i] = sum / weight;
            }
        }
    }
    let levels: Vec<i32> = levels.iter().map(|&level| level.round() as i32).collect();
    std::array::from_fn(|value| {
        let nearest = levels
            .iter()
            .min_by_key(|&&level| (level - value as i32).abs())
            .copied()
            .unwrap_or(value as i32);
        nearest as u8
    })
}

/// `gray` quantized for the few-level path at `distance`: `None` when the
/// page is not line art. A page that already has no more levels than the
/// distance keeps comes back unchanged, to be coded exactly.
pub(crate) fn quantize(gray: &[u8], width: usize, height: usize, distance: f32) -> Option<Vec<u8>> {
    debug_assert_eq!(gray.len(), width * height);
    let mut histogram = [0usize; 256];
    for &value in gray {
        histogram[usize::from(value)] += 1;
    }
    if !is_line_art(gray, width, height, &histogram) {
        return None;
    }
    let count = level_count(distance);
    if histogram.iter().filter(|&&n| n != 0).count() <= count.max(EXACT_MAX_LEVELS) {
        return Some(gray.to_vec());
    }
    let table = level_table(&histogram, count);
    Some(
        gray.iter()
            .map(|&value| table[usize::from(value)])
            .collect(),
    )
}

/// A page takes the shaded path when at least this share of its sampled
/// 3x3 neighborhoods is one mid-gray value throughout: digital art with
/// flat fills.
const MIN_FLAT_SHARE: f64 = 0.05;
/// Mid gray for [`MIN_FLAT_SHARE`]: darker and lighter fills are ink and
/// paper.
const FLAT_RANGE: std::ops::RangeInclusive<u8> = 25..=230;
/// A flat value covering more than one pixel in this many keeps its exact
/// level in the finer grids.
const FILL_PIXELS: usize = 5000;
/// The shaded quantizer works at this share of the distance.
const SHADED_DISTANCE_SHARE: f32 = 0.75;
/// 3x3 ranges under these take the finest and the middle grid.
const QUIET_RANGE: u8 = 24;
const SOFT_RANGE: u8 = 56;

/// Whether `gray` holds enough flat mid-gray fills for [`quantize_shaded`].
fn has_flat_fills(gray: &[u8], width: usize, height: usize) -> bool {
    if width < 64 || height < 64 {
        return false;
    }
    let (mut samples, mut flat) = (0usize, 0usize);
    for y in (1..height - 1).step_by(SAMPLE_STEP) {
        for x in (1..width - 1).step_by(SAMPLE_STEP) {
            samples += 1;
            let value = gray[y * width + x];
            if FLAT_RANGE.contains(&value)
                && (y - 1..=y + 1)
                    .all(|row| gray[row * width + x - 1..=row * width + x + 1] == [value; 3])
            {
                flat += 1;
            }
        }
    }
    flat as f64 >= MIN_FLAT_SHARE * samples as f64
}

/// Lossy coding of shaded gray art (flat fills, soft shading, inked edges):
/// `gray` quantized for the lossless coder with a precision that follows
/// each pixel's 3x3 range. Quiet neighborhoods keep the finest grid, where
/// banding would show; soft ones a grid of half as many levels; edges and
/// texture an eighth, as the few-level path gives line art. The values of
/// large flat fills join the two finer grids, so a fill stays one exact
/// level. Every sample stays on its side of mid gray, and black and white
/// stay. `None` when the page has too few flat fills.
pub(crate) fn quantize_shaded(
    gray: &[u8],
    width: usize,
    height: usize,
    distance: f32,
) -> Option<Vec<u8>> {
    debug_assert_eq!(gray.len(), width * height);
    if !has_flat_fills(gray, width, height) {
        return None;
    }
    // The range of each sample's 3x3 neighborhood, and the pixels of each
    // value whose neighborhood is that value alone.
    let mut range = vec![0u8; gray.len()];
    let mut flat = [0usize; 256];
    for y in 0..height {
        let rows = y.saturating_sub(1)..=(y + 1).min(height - 1);
        for x in 0..width {
            let value = gray[y * width + x];
            if value == 0 || value == 255 {
                continue;
            }
            let (mut low, mut high) = (value, value);
            for row in rows.clone() {
                for &near in
                    &gray[row * width + x.saturating_sub(1)..=row * width + (x + 1).min(width - 1)]
                {
                    low = low.min(near);
                    high = high.max(near);
                }
            }
            range[y * width + x] = high - low;
            flat[usize::from(value)] += usize::from(high == low);
        }
    }
    let step = (7.0 / (distance * SHADED_DISTANCE_SHARE))
        .round()
        .clamp(2.0, 64.0) as usize;
    let mut fills = vec![0u8, 255];
    fills.extend((1..255u8).filter(|&value| flat[usize::from(value)] * FILL_PIXELS > gray.len()));
    let table = |levels: usize, keep_fills: bool| -> [u8; 256] {
        let mut grid: Vec<u8> = (0..levels)
            .map(|i| ((i * 255 + (levels - 1) / 2) / (levels - 1)) as u8)
            .collect();
        if keep_fills {
            // A grid level next to a fill would split the fill's edges
            // between two near values.
            grid.retain(|&level| {
                fills
                    .iter()
                    .all(|&fill| usize::from(fill.abs_diff(level)) * levels > 128)
            });
            grid.extend_from_slice(&fills);
            grid.shared_sort();
        }
        std::array::from_fn(|value| {
            let value = value as u8;
            grid.iter()
                .copied()
                .filter(|&level| (level < 128) == (value < 128))
                .min_by_key(|&level| level.abs_diff(value))
                .unwrap_or(value)
        })
    };
    let (busy, soft, quiet) = (
        table(2 * step, false),
        table(8 * step, true),
        table(16 * step, true),
    );
    Some(
        gray.iter()
            .zip(&range)
            .map(|(&value, &range)| {
                let table = if range < QUIET_RANGE {
                    &quiet
                } else if range < SOFT_RANGE {
                    &soft
                } else {
                    &busy
                };
                table[usize::from(value)]
            })
            .collect(),
    )
}

/// The shaded page is coded only while [`difference_bytes`] of it is within
/// this many times the lossy file it races. Over 132 encodes of 33 pages
/// (four distances, `Slow`) the 21 wins measured up to 5.0: under 5.0 lie 20
/// of them and 63 pages to code, under 4.0 17 of them and 38 pages. At
/// `Medium`, where the second encode costs as much as the lossy one, all 13
/// wins are under 3.8.
pub(crate) fn shaded_max_difference_share(slow: bool) -> f64 {
    if slow { 5.0 } else { 4.0 }
}

/// Bytes of the horizontal differences of `page` under one histogram of
/// their values: a quick stand-in for its lossless size, which runs several
/// times below it.
pub(crate) fn difference_bytes(page: &[u8], width: usize) -> f64 {
    let mut counts = [0usize; 511];
    for row in page.chunks_exact(width) {
        for pair in row.windows(2) {
            counts[255 + usize::from(pair[1]) - usize::from(pair[0])] += 1;
        }
    }
    let total = counts.iter().sum::<usize>() as f64;
    let bits: f64 = counts
        .iter()
        .filter(|&&count| count != 0)
        .map(|&count| count as f64 * (total / count as f64).log2())
        .sum();
    bits / 8.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_sort::SharedSort;

    /// Black strokes on white whose edges ramp through `steps` gray levels.
    fn line_art(width: usize, height: usize, steps: usize) -> Vec<u8> {
        (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                // The ramp level varies along the stroke, as sub-pixel
                // positions do.
                let ramp = |phase: usize| (255 * (1 + (y + phase) % steps) / (steps + 1)) as u8;
                match (x + y / 3) % 24 {
                    0..=5 => 0,
                    6 => ramp(0),
                    23 => ramp(steps / 2),
                    _ => 255,
                }
            })
            .collect()
    }

    fn levels_of(page: &[u8]) -> Vec<u8> {
        let mut levels = page.to_vec();
        levels.shared_sort();
        levels.dedup();
        levels
    }

    #[test]
    fn shaded_art_keeps_fills_and_sides_and_coarsens_edges() {
        let (w, h) = (96usize, 96usize);
        // Two flat fills, a soft ramp between them and a noisy strip.
        let page: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                match x {
                    0..=39 => 137,
                    40..=55 => (137 + (x - 39) * 4) as u8,
                    56..=79 => 201,
                    _ => ((x * 37 + y * 91) % 256) as u8,
                }
            })
            .collect();
        let out = quantize_shaded(&page, w, h, 1.2).unwrap();
        for (i, (&value, &coded)) in page.iter().zip(&out).enumerate() {
            assert_eq!(coded < 128, value < 128, "{i}");
            if value == 0 || value == 255 {
                assert_eq!(coded, value);
            }
            // The fills keep their value, and the ramp its fine steps.
            if i % w < 39 || (57..79).contains(&(i % w)) {
                assert_eq!(coded, value);
            } else if (41..55).contains(&(i % w)) {
                assert!(coded.abs_diff(value) <= 2);
            } else {
                assert!(coded.abs_diff(value) <= 9);
            }
        }
        // The noisy strip folds onto the coarse grid.
        let mut busy: Vec<u8> = out
            .chunks_exact(w)
            .flat_map(|row| &row[82..95])
            .copied()
            .collect();
        busy.shared_sort();
        busy.dedup();
        assert!(busy.len() <= 16 + 2, "{}", busy.len());
        // Coarser with the distance, exact near zero distance.
        let far = quantize_shaded(&page, w, h, 4.0).unwrap();
        assert!(levels_of(&far).len() < levels_of(&out).len());
        // Differences under one histogram: a flat page costs nothing, a
        // page of two equally likely differences one bit a sample.
        assert_eq!(difference_bytes(&[7; 64], 8), 0.0);
        let halves: Vec<u8> = (0..64).map(|i| (i % 8 / 2 % 2 * 9 + i % 2) as u8).collect();
        let (differences, bytes) = (56.0, difference_bytes(&halves, 8));
        assert!(bytes > 0.0 && bytes <= differences * 3.0 / 8.0);
        // A page without flat mid-gray fills is left to the other paths.
        let ramp: Vec<u8> = (0..w * h).map(|i| (i % w * 255 / (w - 1)) as u8).collect();
        assert!(quantize_shaded(&ramp, w, h, 1.2).is_none());
        let ink: Vec<u8> = (0..w * h)
            .map(|i| if i % 9 < 2 { 0 } else { 255 })
            .collect();
        assert!(quantize_shaded(&ink, w, h, 1.2).is_none());
        assert!(quantize_shaded(&page[..32 * 32], 32, 32, 1.2).is_none());
    }

    #[test]
    fn line_art_is_quantized_and_tone_is_left_alone() {
        let (w, h) = (96, 96);
        // A page of few levels is kept exactly at any distance.
        let few = line_art(w, h, 5);
        assert_eq!(levels_of(&few).len(), 7);
        assert_eq!(quantize(&few, w, h, 5.0).unwrap(), few);
        // Forty edge levels fold onto the distance's count, ends kept.
        let page = line_art(w, h, 40);
        assert_eq!(levels_of(&page).len(), 42);
        for (distance, count) in [(1.2, 17), (2.0, 10), (5.0, 6)] {
            let levels = levels_of(&quantize(&page, w, h, distance).unwrap());
            assert!(
                levels.len() <= count && levels.len() >= count - 1,
                "{distance}"
            );
            assert_eq!((levels[0], levels[levels.len() - 1]), (0, 255));
        }
        assert_eq!(quantize(&page, w, h, 0.3).unwrap(), page);

        // A smooth ramp is tone, and a page of faint noise around white is
        // a dirty scan.
        let ramp: Vec<u8> = (0..w * h).map(|i| (i % w * 255 / (w - 1)) as u8).collect();
        assert!(quantize(&ramp, w, h, 2.0).is_none());
        let dirty: Vec<u8> = (0..w * h)
            .map(|i| {
                if i % 7 == 0 {
                    0
                } else {
                    236 + (i % 3) as u8 * 4
                }
            })
            .collect();
        assert!(quantize(&dirty, w, h, 2.0).is_none());
        assert_eq!(
            (level_count(0.6), level_count(2.0), level_count(100.0)),
            (33, 10, 6)
        );
    }
}
