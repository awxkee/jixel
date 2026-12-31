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

//! Flat-color art as a small palette for the lossless coder.
//!
//! Outlined cartoons and flat illustrations are a few fill colors, faintly
//! noisy, with antialiased edges between them. The DCT spends a block of
//! coefficients on every such edge. Here every pixel close to a fill takes
//! the fill, and every other pixel the nearest point of a lattice as wide
//! as the tolerance. The frame is then a few hundred colors that the
//! lossless coder's palette and trees code in a fraction of the lossy
//! file, with the edges intact.
//!
//! The edge pixels are a hundredth of such a frame and most of its colors.
//! Naming them as mixes of the two fills around them keeps more colors
//! than the lattice does, for the same picture.

mod expand;
pub(crate) use expand::candidate as extended_candidate;

use crate::Speed;
use crate::entropy::f_log2;
use crate::shared_sort::SharedSort;
use std::collections::HashMap;

/// The tolerance of a palette per unit of distance: the largest distance
/// (per channel, in 8-bit levels) between a pixel and the color that
/// replaces it. At this slope the palette file of flat art is the smaller
/// and the better picture of the two next to the lossy file of the same
/// distance; below a twelfth of a unit the frame is coded as it is. Past
/// [`MAX_TOLERANCE`] a palette loses more of the picture than of the file,
/// and soon whole fills.
const TOLERANCE_PER_DISTANCE: f32 = 12.0;
const MAX_TOLERANCE: f32 = 24.0;

/// Fills kept, and the share of the frame a color and its neighbors within
/// the tolerance must hold to be one.
const MAX_FILLS: usize = 64;
const MIN_FILL_SHARE: f64 = 0.0005;
/// Colors examined as fills, most frequent first.
const FILL_CANDIDATES: usize = 4096;
/// A frame with more colors than this is not flat art: outlined cartoons
/// and flat illustrations have 700 to 18 000, mixed pages and soft-shaded
/// art 34 000 and up.
const MAX_COLORS: usize = 1 << 15;
/// Share of the frame within [`DETECT_TOLERANCE`] of a fill for the frame
/// to be flat art: 0.87 to 0.99 on such art, under 0.6 on photos and
/// gradients, 0.7 to 0.85 on soft-shaded art. A wider tolerance tells
/// nothing: 64 fills eight levels wide cover most of a photo.
const DETECT_TOLERANCE: u8 = 2;
const MIN_FLAT_SHARE: f64 = 0.86;

#[inline]
fn key(p: [u8; 3]) -> u32 {
    u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2])
}

#[inline]
fn apart(a: [u8; 3], b: [u8; 3]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

/// A color can be within tolerance of at most 64 fills. Intersect the
/// channel masks to get exactly those fills, in their original order.
struct Fills {
    colors: Vec<[u8; 3]>,
    near: [[u64; 256]; 3],
}

impl Fills {
    fn new() -> Self {
        const { assert!(MAX_FILLS <= u64::BITS as usize) };
        Self {
            colors: Vec::new(),
            near: [[0; 256]; 3],
        }
    }

    fn add(&mut self, color: [u8; 3], tolerance: u8) {
        let bit = 1u64 << self.colors.len();
        self.colors.push(color);
        for (channel, v) in self.near.iter_mut().zip(color) {
            let lo = v.saturating_sub(tolerance);
            let hi = v.saturating_add(tolerance);
            for mask in &mut channel[lo as usize..=hi as usize] {
                *mask |= bit;
            }
        }
    }

    #[inline]
    fn matches(&self, [r, g, b]: [u8; 3]) -> u64 {
        self.near[0][r as usize] & self.near[1][g as usize] & self.near[2][b as usize]
    }

    fn nearest(&self, color: [u8; 3]) -> Option<[u8; 3]> {
        let mut mask = self.matches(color);
        if mask == 0 {
            return None;
        }
        let mut best = self.colors[mask.trailing_zeros() as usize];
        mask &= mask - 1;
        while mask != 0 {
            let other = self.colors[mask.trailing_zeros() as usize];
            if apart(other, color) < apart(best, color) {
                best = other;
            }
            mask &= mask - 1;
        }
        Some(best)
    }
}

const END: u16 = u16::MAX;
struct Color {
    rgb: [u8; 3],
    count: u32,
    next: u16,
}

/// Keep a stable index for each distinct color across tolerance trials.
/// Every bucket compares the full RGB value, including on a collision.
struct Colors {
    heads: Vec<u16>,
    entries: Vec<Color>,
    ranked: Vec<u16>,
    pixels: usize,
}

impl Colors {
    #[inline]
    fn bucket(&self, color: [u8; 3]) -> usize {
        let k = key(color);
        // With 16 bucket bits the low two bytes are a permutation for
        // each red value, so a chain holds at most 256 distinct colors.
        ((k ^ (k >> 16).wrapping_mul(0x9e37)) as usize) & (self.heads.len() - 1)
    }

    #[inline]
    fn index(&self, color: [u8; 3]) -> Option<usize> {
        let mut i = self.heads[self.bucket(color)];
        while i != END {
            let entry = &self.entries[i as usize];
            if entry.rgb == color {
                return Some(i as usize);
            }
            i = entry.next;
        }
        None
    }

    /// `None` when the frame has more than [`MAX_COLORS`] colors.
    fn new(pixels: &[[u8; 3]]) -> Option<Self> {
        const { assert!(MAX_COLORS < END as usize) };
        let buckets = pixels.len().min(1 << 16).next_power_of_two();
        let mut colors = Self {
            heads: vec![END; buckets],
            entries: Vec::new(),
            ranked: Vec::new(),
            pixels: pixels.len(),
        };
        for run in pixels.chunk_by(|a, b| a == b) {
            let rgb = run[0];
            if let Some(i) = colors.index(rgb) {
                colors.entries[i].count += run.len() as u32;
            } else {
                let i = colors.entries.len();
                if i == MAX_COLORS {
                    return None;
                }
                let bucket = colors.bucket(rgb);
                let next = std::mem::replace(&mut colors.heads[bucket], i as u16);
                colors.entries.push(Color {
                    rgb,
                    count: run.len() as u32,
                    next,
                });
            }
        }
        colors.ranked = (0..colors.entries.len() as u16).collect();
        // Only the first FILL_CANDIDATES can participate in a fill.
        // RGB breaks every frequency tie, even across the cutoff.
        let key = |&i: &u16| {
            let e = &colors.entries[i as usize];
            (std::cmp::Reverse(e.count), e.rgb)
        };
        if colors.ranked.len() > FILL_CANDIDATES {
            colors
                .ranked
                .select_nth_unstable_by_key(FILL_CANDIDATES, key);
            colors.ranked.truncate(FILL_CANDIDATES);
        }
        colors.ranked.shared_sort_unstable_by_key(key);
        Some(colors)
    }

    /// The fills at `tolerance`: frequent colors no closer than it to each
    /// other, each holding [`MIN_FILL_SHARE`] of the frame with the
    /// candidates around it.
    fn fills(&self, tolerance: u8) -> Fills {
        let candidates = &self.ranked;
        let floor = MIN_FILL_SHARE * self.pixels as f64;
        // Bin into at most 32 cells per channel. Only visit cells
        // intersecting the tolerance box, then test the exact distance.
        let side = (usize::from(tolerance) + 1).max(8);
        let dim = 256usize.div_ceil(side);
        let cell = |[r, g, b]: [u8; 3]| {
            ((r as usize / side) * dim + g as usize / side) * dim + b as usize / side
        };
        let mut heads = vec![END; dim * dim * dim];
        let mut next = Vec::with_capacity(candidates.len());
        for (rank, &i) in candidates.iter().enumerate() {
            let slot = cell(self.entries[i as usize].rgb);
            next.push(std::mem::replace(&mut heads[slot], rank as u16));
        }
        let mut fills = Fills::new();
        'candidate: for &i in candidates {
            if fills.colors.len() == MAX_FILLS {
                break;
            }
            let color = self.entries[i as usize].rgb;
            if fills.matches(color) != 0 {
                continue;
            }
            if f64::from(self.entries[i as usize].count) >= floor {
                fills.add(color, tolerance);
                continue;
            }
            let range = |v: u8| {
                v.saturating_sub(tolerance) as usize / side
                    ..=v.saturating_add(tolerance) as usize / side
            };
            let mut held = 0u64;
            for r in range(color[0]) {
                for g in range(color[1]) {
                    for b in range(color[2]) {
                        let mut at = heads[(r * dim + g) * dim + b];
                        while at != END {
                            let e = &self.entries[candidates[at as usize] as usize];
                            if apart(e.rgb, color) <= tolerance {
                                held += u64::from(e.count);
                                if held as f64 >= floor {
                                    fills.add(color, tolerance);
                                    continue 'candidate;
                                }
                            }
                            at = next[at as usize];
                        }
                    }
                }
            }
        }
        fills
    }

    /// Two-color and gray line art have their own exact paths. Keep the
    /// detection fills so a page mask can reuse them.
    fn palette_fills(&self) -> Option<Fills> {
        if self.entries.len() <= 2
            || self.entries.iter().all(|e| {
                let [r, g, b] = e.rgb;
                r == g && g == b
            })
        {
            return None;
        }
        let fills = self.fills(DETECT_TOLERANCE);
        if fills.colors.len() < 2 {
            return None;
        }
        let flat: u64 = self
            .entries
            .iter()
            .filter(|e| fills.matches(e.rgb) != 0)
            .map(|e| u64::from(e.count))
            .sum();
        (flat as f64 >= MIN_FLAT_SHARE * self.pixels as f64).then_some(fills)
    }

    /// The frame with every pixel within `tolerance` of a fill replaced by
    /// it, and every other pixel by the nearest point of a lattice of that
    /// spacing.
    fn quantize(&self, pixels: &[[u8; 3]], tolerance: u8) -> Vec<[u8; 3]> {
        let fills = self.fills(tolerance);
        let step = u16::from(tolerance) + 1;
        let mapped: Vec<_> = self
            .entries
            .iter()
            .map(|e| {
                fills.nearest(e.rgb).unwrap_or_else(|| {
                    e.rgb
                        .map(|v| ((u16::from(v) + step / 2) / step * step).min(255) as u8)
                })
            })
            .collect();
        let mut out = Vec::with_capacity(pixels.len());
        for run in pixels.chunk_by(|a, b| a == b) {
            let index = self.index(run[0]).expect("colors of this frame");
            out.resize(out.len() + run.len(), mapped[index]);
        }
        out
    }
}

/// How far the quantized frame moved whole areas of the original: the 99th
/// percentile of the mean error of 8x8 blocks and the largest mean error
/// of a 16x16 block (the larger channel of each, in 8-bit levels).
///
/// Snapping the noise of a fill leaves a block's mean where it was. Two
/// fills merged, or shading cut into bands, move it by many levels, and
/// that is what shows: over 84 quantized frames of flat art the first
/// number ranks them as SSIMULACRA2 does (rank correlation 0.91), and the
/// second catches the merge of a small fill the first is blind to (1.6
/// before, 17 after, on under 1 % of the blocks).
fn area_error(
    original: &[[u8; 3]],
    quantized: &[[u8; 3]],
    width: usize,
    height: usize,
) -> (f32, f32) {
    // Accumulate signed differences only once. Four complete 8x8
    // blocks give a 16x16 sum exactly, before taking any absolute values.
    let columns = width / 8;
    let rows = height / 8;
    let mut sums = vec![[0i32; 3]; columns];
    let mut coarse = vec![[0i32; 3]; columns / 2];
    let mut fine = Vec::with_capacity(columns * rows);
    let mut largest = 0i32;
    for block_row in 0..rows {
        sums.fill([0; 3]);
        for y in block_row * 8..(block_row + 1) * 8 {
            let row = y * width..y * width + columns * 8;
            let pixels = original[row.clone()]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(quantized[row].as_chunks::<8>().0);
            for (sum, (a, b)) in sums.iter_mut().zip(pixels) {
                for (p, q) in a.iter().zip(b) {
                    for c in 0..3 {
                        sum[c] += i32::from(q[c]) - i32::from(p[c]);
                    }
                }
            }
        }
        fine.extend(
            sums.iter()
                .map(|s| s[0].abs().max(s[1].abs()).max(s[2].abs()) as f32 / 64.),
        );
        for (sum, pair) in coarse.iter_mut().zip(sums.as_chunks::<2>().0) {
            for c in 0..3 {
                sum[c] += pair[0][c] + pair[1][c];
                if block_row % 2 == 1 {
                    largest = largest.max(sum[c].abs());
                    sum[c] = 0;
                }
            }
        }
    }
    let frequent = if fine.is_empty() {
        0.0
    } else {
        let at = (fine.len() * 99 / 100).min(fine.len() - 1);
        *fine.select_nth_unstable_by(at, f32::total_cmp).1
    };
    (frequent, largest as f32 / 256.)
}

pub(crate) fn detail_error(
    original: &[[u8; 3]],
    quantized: &[[u8; 3]],
    width: usize,
    height: usize,
) -> f32 {
    const SIDE: usize = 8;
    let luma = |p: &[u8; 3]| {
        (77 * i32::from(p[0]) + 150 * i32::from(p[1]) + 29 * i32::from(p[2])) as f32 / 256.0
    };
    let (columns, rows) = (width / SIDE, height / SIDE);
    // Per block: the sums of the luma, its square and the squared error.
    let mut sums = vec![[0.0f32; 3]; columns];
    let mut total = 0.0f64;
    for block_row in 0..rows {
        sums.fill([0.0; 3]);
        for y in block_row * SIDE..(block_row + 1) * SIDE {
            let row = y * width..y * width + columns * SIDE;
            for (sum, (a, b)) in sums.iter_mut().zip(
                original[row.clone()]
                    .as_chunks::<SIDE>()
                    .0
                    .iter()
                    .zip(quantized[row].as_chunks::<SIDE>().0),
            ) {
                for (p, q) in a.iter().zip(b) {
                    let (value, error) = (luma(p), luma(q) - luma(p));
                    sum[0] += value;
                    sum[1] += value * value;
                    sum[2] += error * error;
                }
            }
        }
        total += sums
            .iter()
            .map(|&[sum, squares, errors]| {
                let n = (SIDE * SIDE) as f32;
                let spread = (squares / n - (sum / n) * (sum / n)).max(0.0).sqrt();
                f64::from((errors / n).sqrt() / (spread + DETAIL_GROUND)).powi(4)
            })
            .sum::<f64>();
    }
    if columns * rows == 0 {
        return 0.0;
    }
    (total / (columns * rows) as f64).powf(0.25) as f32
}

/// The luma spread, in 8-bit levels, a flat block counts as having in
/// [`detail_error`].
const DETAIL_GROUND: f32 = 8.0;

/// How far a palette may move whole areas at `distance` (see
/// [`area_error`]): the frequent and the largest block error. The byte
/// budget picks the palette; these keep it from the tolerances where fills
/// merge. They follow what SSIMULACRA2 allowed as `9 + 4 * distance` on the
/// frames the measure was fitted on.
fn area_limits(distance: f32) -> (f32, f32) {
    ((1.5 + 4.0 * distance) / 3.0, 3.0 + 3.0 * distance)
}

/// What the lossless coder at `Medium` makes of a palette frame, in bytes,
/// from one pass over it: the entropy of where each pixel's color comes
/// from (the pixel to the left, above, above left, above right, or none of
/// them) under which of those four agree, and the entropy of the colors
/// that come from none. The weights are fitted to the Medium files of 13
/// frames at every tolerance; those came out 0.62 to 1.36 times the
/// estimate, and within one frame they follow it more closely than they
/// follow the frame's `Fast` files, which cost fifty times as much.
pub(crate) fn estimated_bytes(frame: &[[u8; 3]], width: usize) -> f64 {
    const SOURCES: usize = 5;
    let mut counts = [[0u32; SOURCES]; 16];
    let mut fresh: HashMap<u32, u32> = HashMap::new();
    for (above, row) in frame
        .chunks_exact(width)
        .zip(frame.chunks_exact(width).skip(1))
    {
        for x in 1..width.saturating_sub(1) {
            let (pixel, left, up) = (row[x], row[x - 1], above[x]);
            let (up_left, up_right) = (above[x - 1], above[x + 1]);
            let context = usize::from(left == up)
                | usize::from(up == up_left) << 1
                | usize::from(up == up_right) << 2
                | usize::from(x >= 2 && row[x - 2] == left) << 3;
            let source = if pixel == left {
                0
            } else if pixel == up {
                1
            } else if pixel == up_left {
                2
            } else if pixel == up_right {
                3
            } else {
                *fresh.entry(key(pixel)).or_insert(0) += 1;
                4
            };
            counts[context][source] += 1;
        }
    }
    let bits = |counts: &mut dyn Iterator<Item = u32>| -> f64 {
        let (mut total, mut sum) = (0.0f64, 0.0f64);
        for count in counts.filter(|&count| count > 0) {
            let count = f64::from(count);
            total += count;
            sum += count * f_log2(count);
        }
        if total > 0.0 {
            total * f_log2(total) - sum
        } else {
            0.0
        }
    };
    let sources: f64 = counts
        .iter()
        .map(|context| bits(&mut context.iter().copied()))
        .sum();
    (SOURCE_WEIGHT * sources + FRESH_WEIGHT * bits(&mut fresh.values().copied())) / 8.0
}

const SOURCE_WEIGHT: f64 = 0.5;
const FRESH_WEIGHT: f64 = 1.0;

/// An estimate this many times over the lossy file gives the frame up
/// without coding it. The estimate runs high on art of few colors, where
/// files fit up to a third over it; at `Medium`, where a file to check
/// costs as much as the lossy encode did, the bound is closer to that.
const ESTIMATE_MAX: f64 = 1.65;
const ESTIMATE_MAX_MEDIUM: f64 = 1.4;

/// The middle crop that stands for a large frame in the early exit, and
/// how far the whole frame's predicted Medium file may exceed the lossy
/// one before the frame is given up.
const PROBE_SIDE: usize = 768;
const PROBE_SLACK: f64 = 1.15;

/// A slower tier's file is at least this share of the `Medium` one.
const SLOW_SHARE: f64 = 0.85;

/// Which of `pixels` sit within a few levels of one of the fill colors of
/// `page`, a part of them. `None` when the page is not flat art.
pub(crate) fn fill_mask(page: &[[u8; 3]], pixels: &[[u8; 3]]) -> Option<Vec<bool>> {
    let colors = Colors::new(page)?;
    let fills = colors.palette_fills()?;
    // A pixel outside the page may be close to a fill without being
    // a page color. Such a pixel was absent from the original map.
    let mut mask = Vec::with_capacity(pixels.len());
    for run in pixels.chunk_by(|a, b| a == b) {
        mask.resize(
            mask.len() + run.len(),
            fills.matches(run[0]) != 0 && colors.index(run[0]).is_some(),
        );
    }
    Some(mask)
}

/// The frame as the palette of `distance` holds it: quantized at
/// [`TOLERANCE_PER_DISTANCE`] times `distance`, or at the widest tolerance
/// below that within the [`area_limits`], down to the frame itself. `None`
/// for a frame that is not flat art.
pub(crate) fn palette_frame(
    pixels: &[[u8; 3]],
    width: usize,
    height: usize,
    distance: f32,
) -> Option<std::borrow::Cow<'_, [[u8; 3]]>> {
    let colors = Colors::new(pixels)?;
    colors.palette_fills()?;
    // The widest tolerance up to the distance's own within the limits: the
    // error of whole areas grows with the tolerance, steeply once two
    // fills merge. No tolerance at all is the frame itself.
    let (frequent_limit, largest_limit) = area_limits(distance);
    let within = |tolerance: u8| {
        let quantized = colors.quantize(pixels, tolerance);
        let (frequent, largest) = area_error(pixels, &quantized, width, height);
        (frequent <= frequent_limit && largest <= largest_limit).then_some(quantized)
    };
    let target = (TOLERANCE_PER_DISTANCE * distance).min(MAX_TOLERANCE) as u8;
    let mut quantized = (target > 0).then(|| within(target)).flatten();
    if quantized.is_none() {
        let (mut low, mut high) = (0, target);
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            match within(middle) {
                Some(frame) => (low, quantized) = (middle, Some(frame)),
                None => high = middle,
            }
        }
    }
    Some(match quantized {
        Some(frame) => std::borrow::Cow::Owned(frame),
        None => std::borrow::Cow::Borrowed(pixels),
    })
}

/// The palette file of a flat-art frame, when it is no larger than the
/// frame's `lossy` file of that many bytes; `None` for any other frame.
///
/// The distance sets the palette: its tolerance is
/// [`TOLERANCE_PER_DISTANCE`] times `distance`, or the widest below that
/// within the [`area_limits`], so that the file and the picture follow the
/// distance as the lossy ones do, down to the frame itself at the smallest
/// distances. On such art that palette is the better picture of the two
/// at fewer bytes, until its fills would merge; past that the palette stays
/// as it is and the lossy file takes over once it is the smaller.
///
/// `code` is the lossless coder of a frame, or of the part of it at the
/// given origin, at a given speed. [`estimated_bytes`]
/// gives up the frames that are far from fitting before any is coded.
/// `side` gives what the file carries beyond the frame (an alpha channel),
/// in estimated bytes, asked only of flat art; a crop carries its share of
/// it by area. `estimate_max`, when given, gives the frame up at a lower
/// ratio of estimate to `lossy` than the speed's own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search<E>(
    pixels: &[[u8; 3]],
    width: usize,
    height: usize,
    distance: f32,
    lossy: usize,
    side: impl FnOnce() -> f64,
    estimate_max: Option<f64>,
    speed: Speed,
    mut code: impl FnMut(&[[u8; 3]], (usize, usize), usize, usize, Speed) -> Result<Vec<u8>, E>,
) -> Result<Option<Vec<u8>>, E> {
    let Some(frame) = palette_frame(pixels, width, height, distance) else {
        return Ok(None);
    };
    let frame = &*frame;
    let side = side();
    // A screenshot or a page of text is flat too, and its lossless frame
    // larger than the lossy one at any tolerance.
    let estimate = estimated_bytes(frame, width) + side;
    let give_up = if speed == Speed::Medium {
        ESTIMATE_MAX_MEDIUM
    } else {
        ESTIMATE_MAX
    };
    let give_up = estimate_max.map_or(give_up, |max| give_up.min(max));
    if estimate > lossy as f64 * give_up {
        return Ok(None);
    }
    let (crop_w, crop_h) = (width.min(PROBE_SIDE), height.min(PROBE_SIDE));
    if estimate > lossy as f64 && 2 * crop_w * crop_h <= width * height {
        // What Medium makes of the estimate, measured on the middle of a
        // large frame: a Medium file of the whole of a screenshot costs as
        // much as its lossy encode.
        let (x0, y0) = ((width - crop_w) / 2, (height - crop_h) / 2);
        let crop: Vec<[u8; 3]> = (y0..y0 + crop_h)
            .flat_map(|y| frame[y * width + x0..][..crop_w].iter().copied())
            .collect();
        let medium = code(&crop, (x0, y0), crop_w, crop_h, Speed::Medium)?.len();
        let crop_side = side * (crop_w * crop_h) as f64 / (width * height) as f64;
        let ratio = medium as f64 / (estimated_bytes(&crop, crop_w) + crop_side).max(1.0);
        if estimate * ratio > lossy as f64 * PROBE_SLACK {
            return Ok(None);
        }
    }
    // A slower tier's file costs several Medium ones: where the estimate
    // leaves the outcome open, a Medium file decides first.
    let mut coded = None;
    if speed > Speed::Medium && estimate > lossy as f64 * SLOW_SHARE {
        let medium = code(frame, (0, 0), width, height, Speed::Medium)?;
        if medium.len() as f64 * SLOW_SHARE > lossy as f64 {
            return Ok(None);
        }
        coded = Some(medium);
    }
    let last = code(frame, (0, 0), width, height, speed)?;
    let coded = match coded {
        Some(medium) if medium.len() < last.len() => medium,
        _ => last,
    };
    Ok((coded.len() <= lossy).then_some(coded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_candidates_match_full_sort_across_frequency_ties() {
        let mut pixels = Vec::new();
        for i in (0..FILL_CANDIDATES + 513).rev() {
            let color = [0, (i >> 8) as u8, i as u8];
            pixels.push(color);
            if i % 3 == 0 {
                pixels.push(color);
            }
        }
        let colors = Colors::new(&pixels).unwrap();
        let mut all: Vec<_> = (0..colors.entries.len() as u16).collect();
        all.sort_unstable_by_key(|&i| {
            let e = &colors.entries[i as usize];
            (std::cmp::Reverse(e.count), e.rgb)
        });
        assert_eq!(colors.ranked, all[..FILL_CANDIDATES]);
    }

    #[test]
    fn medium_palette_collisions_order_and_limit() {
        let a = [0, 0, 0];
        let b = [1, 0x9e, 0x37];
        let colors = Colors::new(&[b, a, b, a, b, [0, 0, 1], [0, 0, 1]]).unwrap();
        assert_eq!(colors.bucket(a), colors.bucket(b));
        assert_eq!(colors.fills(0).colors, [b, a, [0, 0, 1]]);
        let pixels: Vec<_> = (0..=MAX_COLORS)
            .map(|i| [0, (i >> 8) as u8, i as u8])
            .collect();
        assert!(Colors::new(&pixels[..MAX_COLORS]).is_some());
        assert!(Colors::new(&pixels).is_none());
    }

    #[test]
    fn medium_palette_masks_preserve_distance_ties_and_page_membership() {
        for tolerance in [0, 1, 2, 24] {
            let mut fills = Fills::new();
            for i in 0..MAX_FILLS as u8 {
                fills.add([i * 4, 0, 255], tolerance);
            }
            for r in 0..=255 {
                for color in [[r, 0, 255], [r, 2, 254], [r, 24, 230]] {
                    let expected = fills
                        .colors
                        .iter()
                        .copied()
                        .min_by_key(|&f| apart(f, color))
                        .filter(|&f| apart(f, color) <= tolerance);
                    assert_eq!(fills.nearest(color), expected);
                }
            }
        }
        let page = [[10; 3], [20; 3], [0, 5, 3]];
        assert_eq!(
            fill_mask(&page, &[[10; 3], [10, 11, 10]]),
            Some(vec![true, false])
        );
    }

    #[test]
    fn medium_palette_neighbor_counts_cross_cells() {
        let mut page = vec![[255; 3]; 3000];
        page.extend([[7; 3], [9; 3], [16; 3]]);
        // At least two pixels are needed. The pair crosses a bin boundary.
        let colors = Colors::new(&page).unwrap();
        assert_eq!(colors.fills(2).colors, [[255; 3], [7; 3]]);
        assert_eq!(colors.fills(1).colors, [[255; 3]]);
    }

    #[test]
    fn medium_palette_coarse_error_combines_signed_blocks() {
        let mut pixels = [[255; 3]; 17 * 17];
        for row in pixels.as_chunks_mut::<17>().0.iter_mut().take(16) {
            row[..8].fill([96; 3]);
            row[8..16].fill([106; 3]);
        }
        assert_eq!(area_error(&[[100; 3]; 17 * 17], &pixels, 17, 17), (6., 1.));
    }
}
