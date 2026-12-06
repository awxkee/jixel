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

//! Per-channel level compaction.
//!
//! A channel that uses only some of the levels of its range (8-bit data
//! stretched by a levels or curves edit, 7-bit or 12-bit data in a wider
//! container) pays for the unused ones on every sample: the residual
//! between two used levels spans the gap between them. A Palette transform
//! over that one channel replaces each sample by the rank of its level, and
//! the palette, the ascending list of used levels, costs a few bits per
//! level. The ranks are an image like any other: the color transform, the
//! predictors and the learned tree run on them unchanged.

use super::rct::row_kernels::forward_ycocg_in_place;
use super::rct::selected_rct_row_fn;
use crate::entropy::f_log2;
use crate::image::Image3Si;

/// Samples are histogrammed over `0..LEVEL_TABLE`; a frame with a sample
/// outside (a patched residual, an XYB lattice) is left alone.
const LEVEL_TABLE: usize = 1 << 16;

/// Pixels processed at once so the intermediate RGB samples stay in cache.
const RGB_BLOCK: usize = 256;

/// Rows between the ones of the first, sampled histogram. A level missing
/// from it may be in the image, so it only tells which frames deserve the
/// complete one.
const SAMPLE_ROW_STEP: usize = 8;

/// A channel is compacted when its ranks are estimated to cost at least
/// this many bits per sample less than its levels.
const MIN_GAIN_BITS: f64 = 0.03;

/// Frames below this many pixels keep their levels: the palettes would be a
/// visible share of such a file.
const MIN_PIXELS: usize = 1 << 14;

/// A channel's palette holds at most one level per this many pixels.
const MIN_PIXELS_PER_LEVEL: usize = 16;

/// One channel's palette.
pub(crate) struct LevelPalette {
    /// The color channel whose samples became ranks.
    pub(crate) channel: usize,
    /// The levels the channel uses, ascending: the rank of a level is its
    /// position here.
    pub(crate) levels: Vec<i32>,
}

/// A frame with the levels of one or more color channels compacted.
pub(crate) struct LevelCompaction {
    /// The frame's planes over the ranks: YCoCg of the remapped RGB, or the
    /// remapped gray plane.
    pub(crate) planes: Image3Si,
    /// The palettes in the order their transforms are signaled, ascending
    /// by channel.
    pub(crate) palettes: Vec<LevelPalette>,
}

impl LevelCompaction {
    /// The compaction of `planes` (YCoCg, or one gray plane), or `None`
    /// when no channel has gaps worth a palette.
    pub(crate) fn detect(
        planes: &Image3Si,
        num_color: usize,
        xsize: usize,
        ysize: usize,
    ) -> Option<Self> {
        let pixels = xsize * ysize;
        if (num_color != 1 && num_color != 3) || pixels < MIN_PIXELS {
            return None;
        }
        let sampled = histograms(planes, num_color, xsize, SAMPLE_ROW_STEP)?;
        if !sampled
            .as_chunks::<LEVEL_TABLE>()
            .0
            .iter()
            .any(|counts| level_gain(counts).1 >= MIN_GAIN_BITS)
        {
            return None;
        }
        let complete = histograms(planes, num_color, xsize, 1)?;
        let palettes: Vec<LevelPalette> = complete
            .as_chunks::<LEVEL_TABLE>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(channel, counts)| {
                let (levels, gain) = level_gain(counts);
                (gain >= MIN_GAIN_BITS && levels * MIN_PIXELS_PER_LEVEL <= pixels).then(|| {
                    LevelPalette {
                        channel,
                        levels: counts
                            .iter()
                            .enumerate()
                            .filter(|&(_, &count)| count > 0)
                            .map(|(level, _)| level as i32)
                            .collect(),
                    }
                })
            })
            .collect();
        if palettes.is_empty() {
            return None;
        }
        let planes = remap(planes, num_color, xsize, ysize, &palettes)?;
        Some(Self { planes, palettes })
    }

    /// Estimated bits of the palettes: each level codes its step from the
    /// one before.
    pub(crate) fn palette_bits(&self) -> f64 {
        self.palettes
            .iter()
            .map(|palette| {
                let first = 3.0 + 2.0 * f64::from(palette.levels[0] + 1).log2();
                palette.levels.windows(2).fold(first, |bits, pair| {
                    bits + 3.0 + 2.0 * f64::from(pair[1] - pair[0]).log2()
                })
            })
            .sum()
    }
}

/// Level counts of every color channel over each `row_step`-th row, one
/// `LEVEL_TABLE` after the other, or `None` when a sample lies outside the
/// table. Color planes are YCoCg and count their RGB.
fn histograms(
    planes: &Image3Si,
    num_color: usize,
    xsize: usize,
    row_step: usize,
) -> Option<Vec<u32>> {
    let mut counts = vec![0u32; num_color * LEVEL_TABLE];
    let rows = |c: usize| planes.plane_data(c).chunks_exact(xsize).step_by(row_step);
    if num_color == 1 {
        for row in rows(0) {
            for &v in row {
                *counts.get_mut(v as u32 as usize)? += 1;
            }
        }
        return Some(counts);
    }
    let (channel_counts, _) = counts.as_chunks_mut::<LEVEL_TABLE>();
    let to_rgb = selected_rct_row_fn();
    let mut rgb = [[0; RGB_BLOCK]; 3];
    for ((y_row, co_row), cg_row) in rows(0).zip(rows(1)).zip(rows(2)) {
        for start in (0..xsize).step_by(RGB_BLOCK) {
            let range = start..(start + RGB_BLOCK).min(xsize);
            let len = range.len();
            // RCT type 0 reconstructs untransformed RGB.
            to_rgb(
                [y_row, co_row, cg_row].map(|p| &p[range.clone()]),
                0,
                rgb.each_mut().map(|p| &mut p[..len]),
            );
            for (samples, counts) in rgb.iter().zip(&mut *channel_counts) {
                for &v in &samples[..len] {
                    *counts.get_mut(v as u32 as usize)? += 1;
                }
            }
        }
    }
    Some(counts)
}

/// The used levels of a channel and the bits per sample their ranks save:
/// the logarithm of the spacing of the used levels around each sample's
/// level (the mean of the gaps to the used levels below and above it). A
/// channel with gaps where few samples lie gains little whatever share of
/// its range is unused, and one with gaps under its densest levels gains
/// although most of the range is in use.
fn level_gain(counts: &[u32]) -> (usize, f64) {
    let used: Vec<(usize, u32)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count > 0)
        .map(|(level, &count)| (level, count))
        .collect();
    if used.len() < 2 {
        return (used.len(), 0.0);
    }
    let last = used.len() - 1;
    let (mut bits, mut total) = (0.0f64, 0u64);
    for (i, &(level, count)) in used.iter().enumerate() {
        let below = if i > 0 {
            level - used[i - 1].0
        } else {
            used[1].0 - level
        };
        let above = if i < last {
            used[i + 1].0 - level
        } else {
            below
        };
        let spacing = (below + above) as f64 / 2.0;
        bits += f64::from(count) * f_log2(spacing);
        total += u64::from(count);
    }
    (used.len(), bits / total as f64)
}

/// `planes` with the samples of every palette's channel replaced by ranks.
fn remap(
    planes: &Image3Si,
    num_color: usize,
    xsize: usize,
    ysize: usize,
    palettes: &[LevelPalette],
) -> Option<Image3Si> {
    let mut ranks: [Option<Vec<u16>>; 3] = [None, None, None];
    for palette in palettes {
        let mut table = vec![0u16; LEVEL_TABLE];
        for (rank, &level) in palette.levels.iter().enumerate() {
            table[level as usize] = rank as u16;
        }
        ranks[palette.channel] = Some(table);
    }
    if num_color == 1 {
        let table = ranks[0].as_ref()?;
        let mut out = Image3Si::try_new_per_plane([(xsize, ysize), (0, 0), (0, 0)]).ok()?;
        for (dst, &v) in out
            .plane_mut(0)
            .as_mut_slice()
            .iter_mut()
            .zip(planes.plane_data(0))
        {
            *dst = i32::from(table[v as usize]);
        }
        return Some(out);
    }

    let mut out = Image3Si::try_new(xsize, ysize).ok()?;
    let [red, green, blue] = out.all_planes_mut().map(|plane| plane.as_mut_slice());
    let src = [0, 1, 2].map(|c| planes.plane_data(c));
    let to_rgb = selected_rct_row_fn();
    let pixels = xsize * ysize;
    for start in (0..pixels).step_by(RGB_BLOCK) {
        let range = start..(start + RGB_BLOCK).min(pixels);
        let mut rgb = [
            &mut red[range.clone()],
            &mut green[range.clone()],
            &mut blue[range.clone()],
        ];
        to_rgb(
            src.map(|p| &p[range.clone()]),
            0,
            rgb.each_mut().map(|p| &mut **p),
        );
        for (samples, table) in rgb.iter_mut().zip(&ranks) {
            if let Some(table) = table {
                for v in samples.iter_mut() {
                    *v = i32::from(table[*v as usize]);
                }
            }
        }
        forward_ycocg_in_place(rgb);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::ma_source::rgb_ma_source;
    use crate::lossless::rct::{forward_ycocg, inverse_ycocg};

    /// A noisy 256 x 128 ramp whose levels are `map` of 0..=170.
    fn ramp(map: impl Fn(i32) -> i32) -> Vec<i32> {
        let mut state = 0x9e37_79b9u32;
        (0..256 * 128)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let base = (i % 256) * 150 / 255;
                map(base + (state >> 28) as i32)
            })
            .collect()
    }

    fn gray(plane: Vec<i32>) -> Image3Si {
        let mut image = Image3Si::try_new_per_plane([(256, 128), (0, 0), (0, 0)]).unwrap();
        image.plane_mut(0).as_mut_slice().copy_from_slice(&plane);
        image
    }

    #[test]
    fn dense_levels_are_left_alone() {
        let image = gray(ramp(|v| v));
        assert!(LevelCompaction::detect(&image, 1, 256, 128).is_none());
    }

    #[test]
    fn stretched_gray_levels_become_ranks() {
        let plane = ramp(|v| v * 3 / 2);
        let image = gray(plane.clone());
        let compaction = LevelCompaction::detect(&image, 1, 256, 128).expect("comb histogram");
        assert_eq!(compaction.palettes.len(), 1);
        let levels = &compaction.palettes[0].levels;
        assert!(levels.windows(2).all(|pair| pair[0] < pair[1]));
        let ranks = compaction.planes.plane_data(0);
        assert_eq!(*ranks.iter().max().unwrap() as usize, levels.len() - 1);
        for (&rank, &level) in ranks.iter().zip(&plane) {
            assert_eq!(levels[rank as usize], level);
        }
    }

    #[test]
    fn color_channels_compact_on_their_own() {
        // The extra column and odd height exercise partial RGB blocks.
        let (width, height) = (257, 127);
        let pixels = width * height;
        // Red is stretched, green dense, blue holds every other level.
        let (red, green, blue) = (ramp(|v| v * 3 / 2), ramp(|v| v), ramp(|v| v * 2));
        let mut planes: [Vec<i32>; 3] = std::array::from_fn(|_| Vec::new());
        for ((&r, &g), &b) in red.iter().zip(&green).zip(&blue).take(pixels) {
            let (y, co, cg) = forward_ycocg(r, g, b);
            planes[0].push(y);
            planes[1].push(co);
            planes[2].push(cg);
        }
        let image = Image3Si::from_plane_data(width, height, planes);
        let compaction =
            LevelCompaction::detect(&image, 3, width, height).expect("comb histograms");
        let channels: Vec<usize> = compaction.palettes.iter().map(|p| p.channel).collect();
        assert_eq!(channels, [0, 2]);
        let out = &compaction.planes;
        for i in 0..pixels {
            let (r, g, b) = inverse_ycocg(
                out.plane_data(0)[i],
                out.plane_data(1)[i],
                out.plane_data(2)[i],
            );
            assert_eq!(compaction.palettes[0].levels[r as usize], red[i]);
            assert_eq!(g, green[i]);
            assert_eq!(compaction.palettes[1].levels[b as usize], blue[i]);
        }
    }

    #[test]
    fn source_opens_with_the_palettes_latest_first() {
        let (red, green, blue) = (ramp(|v| v * 3 / 2), ramp(|v| v), ramp(|v| v * 2));
        let mut planes: [Vec<i32>; 3] = std::array::from_fn(|_| Vec::new());
        for ((&r, &g), &b) in red.iter().zip(&green).zip(&blue) {
            let (y, co, cg) = forward_ycocg(r, g, b);
            planes[0].push(y);
            planes[1].push(co);
            planes[2].push(cg);
        }
        let image = Image3Si::from_plane_data(256, 128, planes);
        let compaction = LevelCompaction::detect(&image, 3, 256, 128).expect("comb histograms");
        let (red_levels, blue_levels) = (
            compaction.palettes[0].levels.len(),
            compaction.palettes[1].levels.len(),
        );
        let source = rgb_ma_source(&compaction.planes, None, 256, 6, None, 3, Some(&compaction));
        // Blue's palette finds red's meta-channel ahead of the three colors.
        assert_eq!(
            source.level_palettes,
            [(0, red_levels as u32), (3, blue_levels as u32)]
        );
        let shape: Vec<(usize, usize, bool)> = source
            .channels
            .iter()
            .map(|ch| (ch.w, ch.h, ch.meta))
            .collect();
        assert_eq!(
            shape,
            [
                (blue_levels, 1, true),
                (red_levels, 1, true),
                (256, 128, false),
                (256, 128, false),
                (256, 128, false),
            ]
        );
        // Palettes refer to palettes and planes to planes, as the decoder's
        // shift comparison has it.
        let placement = source.placement(crate::lossless::GroupLayout::DEFAULT, true);
        assert!(source.ref_planes(&placement, &placement[1], 0, 0).len() <= 1);
        assert_eq!(source.ref_planes(&placement, &placement[2], 0, 0).len(), 0);
        assert_eq!(source.ref_planes(&placement, &placement[4], 0, 0).len(), 2);
        // Three transforms: two palettes, then the RCT from channel 2.
        let mut w = crate::bit_writer::BitWriter::new();
        source.write_transforms(&mut w);
        let mut expected = crate::bit_writer::BitWriter::new();
        expected.write(2, 0b10);
        expected.write(4, 1);
        crate::lossless::palette::write_palette_transform_entry(
            0,
            1,
            red_levels as u32,
            &mut expected,
        );
        crate::lossless::palette::write_palette_transform_entry(
            3,
            1,
            blue_levels as u32,
            &mut expected,
        );
        crate::lossless::rct::write_rct_transform(2, 6, &mut expected);
        assert_eq!(w.bits_written(), expected.bits_written());
    }

    #[test]
    fn samples_outside_the_table_decline() {
        let mut plane = ramp(|v| v * 2);
        plane[77] = -3;
        assert!(LevelCompaction::detect(&gray(plane), 1, 256, 128).is_none());
    }

    #[test]
    fn complete_color_histogram_rejects_out_of_range_levels() {
        let (width, height) = (256, 128);
        let pixels = width * height;
        let mut planes = [ramp(|v| v * 2), vec![0; pixels], vec![0; pixels]];
        // Put the out-of-range green sample in a row the sampled pass skips.
        let (y, co, cg) = forward_ycocg(2, LEVEL_TABLE as i32, 4);
        for (plane, sample) in planes.iter_mut().zip([y, co, cg]) {
            plane[width + 8] = sample;
        }
        let image = Image3Si::from_plane_data(width, height, planes);
        assert!(histograms(&image, 3, width, SAMPLE_ROW_STEP).is_some());
        assert!(LevelCompaction::detect(&image, 3, width, height).is_none());
    }
}
