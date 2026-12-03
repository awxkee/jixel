// Copyright (c) the JPEG XL Project Authors. All rights reserved.
// Copyright (c) Radzivon Bartoshyk 2026. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! Invisible-color fill adapted from libjxl's `SimplifyInvisible` in
//! `lib/jxl/enc_frame.cc`, followed by flattening every fully invisible 8x8
//! block to its mean. Applied to unpadded color planes, never to alpha.

use crate::encode_image::AlphaPlane;
use crate::image::Image3F;
use std::cell::Cell;

pub(crate) fn fill_invisible(image: &mut Image3F, alpha: &AlphaPlane) {
    debug_assert_eq!(alpha.len(), image.xsize() * image.ysize());
    match alpha {
        AlphaPlane::U8(data) => fill_with_alpha(image, data, f32::from),
        AlphaPlane::U16 { data, .. } => fill_with_alpha(image, data, f32::from),
        AlphaPlane::F32(data) => fill_with_alpha(image, data, |a| f32::from_bits(a as u32)),
    }
}

fn fill_with_alpha<T: Copy>(image: &mut Image3F, alpha: &[T], opacity: impl Fn(T) -> f32) {
    let width = image.xsize();
    if width == 0 || alpha.iter().all(|&a| opacity(a) != 0.0) {
        return;
    }
    // Keep libjxl's in-place, top-to-bottom / left-to-right traversal: the
    // filled left and upper-right samples propagate color into empty regions.
    for c in 0..3 {
        // Cell lets neighbor iterators share references while pixels are
        // updated in place, without allocation or unsafe code.
        let pixels = Cell::from_mut(image.plane_mut(c).as_mut_slice()).as_slice_of_cells();
        let mut rows = pixels
            .chunks_exact(width)
            .zip(alpha.chunks_exact(width))
            .peekable();
        let mut previous = None;
        while let Some(row) = rows.next() {
            // Reuse the current row for missing neighbors; the const flags
            // remove their contributions and vertical edge checks from the loop.
            match (previous, rows.peek().copied()) {
                (Some(up), Some(down)) => fill_row::<_, true, true>(row, up, down, &opacity),
                (Some(up), None) => fill_row::<_, true, false>(row, up, row, &opacity),
                (None, Some(down)) => fill_row::<_, false, true>(row, row, down, &opacity),
                (None, None) => fill_row::<_, false, false>(row, row, row, &opacity),
            }
            previous = Some(row);
        }
    }
    flatten_empty_blocks(image, alpha, &opacity);
}

/// Side of the square blocks [`flatten_empty_blocks`] works on: the VarDCT
/// block size, on the same grid (frames start at sample 0).
const FLAT_BLOCK: usize = 8;

/// Flattens every block whose samples are all invisible: a block next to a
/// visible one to its own mean, and each connected area of the others to
/// the mean of the whole area.
///
/// The smear carries foreground detail into the transparent area, most of
/// all into the blocks next to the silhouette, and alpha AQ leaves alpha-0
/// blocks at full quality on purpose.
fn flatten_empty_blocks<T: Copy>(image: &mut Image3F, alpha: &[T], opacity: &impl Fn(T) -> f32) {
    let width = image.xsize();
    let height = image.ysize();
    let blocks_x = width.div_ceil(FLAT_BLOCK);
    let blocks_y = height.div_ceil(FLAT_BLOCK);
    let mut empty = vec![true; blocks_x * blocks_y];
    for (y, row) in alpha.chunks_exact(width).enumerate() {
        let flags = &mut empty[(y / FLAT_BLOCK) * blocks_x..][..blocks_x];
        for (flag, samples) in flags.iter_mut().zip(row.chunks(FLAT_BLOCK)) {
            if *flag {
                *flag = samples.iter().all(|&a| opacity(a) == 0.0);
            }
        }
    }
    if !empty.contains(&true) {
        return;
    }
    let (area_of, areas) = inner_areas(&empty, blocks_x, blocks_y);
    let blocks = empty.len();
    let mut sums = vec![0.0f64; blocks];
    let mut counts = vec![0usize; blocks];
    let mut area_sums = vec![0.0f64; areas];
    let mut area_counts = vec![0usize; areas];
    let mut values = vec![0.0f32; blocks];
    for c in 0..3 {
        let plane = image.plane_mut(c).as_mut_slice();
        sums.fill(0.0);
        counts.fill(0);
        for (y, row) in plane.chunks_exact(width).enumerate() {
            let at = (y / FLAT_BLOCK) * blocks_x;
            for (b, samples) in (at..at + blocks_x).zip(row.chunks(FLAT_BLOCK)) {
                if empty[b] {
                    sums[b] += samples.iter().map(|&v| f64::from(v)).sum::<f64>();
                    counts[b] += samples.len();
                }
            }
        }
        area_sums.fill(0.0);
        area_counts.fill(0);
        for (b, &area) in area_of.iter().enumerate() {
            if area != NO_AREA {
                area_sums[area as usize] += sums[b];
                area_counts[area as usize] += counts[b];
            }
        }
        for (b, value) in values.iter_mut().enumerate() {
            let (sum, count) = match area_of[b] {
                NO_AREA => (sums[b], counts[b]),
                area => (area_sums[area as usize], area_counts[area as usize]),
            };
            *value = (sum / count.max(1) as f64) as f32;
        }
        for (y, row) in plane.chunks_exact_mut(width).enumerate() {
            let at = (y / FLAT_BLOCK) * blocks_x;
            for (b, samples) in (at..at + blocks_x).zip(row.chunks_mut(FLAT_BLOCK)) {
                if empty[b] {
                    samples.fill(values[b]);
                }
            }
        }
    }
}

/// Area of a block that is not inside one.
const NO_AREA: u32 = u32::MAX;

/// The connected areas (4-neighbors) of the empty blocks whose eight
/// neighbors are empty too, as an area per block ([`NO_AREA`] for the
/// rest), and how many there are.
fn inner_areas(empty: &[bool], blocks_x: usize, blocks_y: usize) -> (Vec<u32>, usize) {
    let all_empty = |xs: std::ops::Range<usize>, ys: std::ops::Range<usize>| {
        ys.into_iter().all(|y| {
            empty[y * blocks_x + xs.start..y * blocks_x + xs.end]
                .iter()
                .all(|&e| e)
        })
    };
    let mut area_of: Vec<u32> = (0..empty.len())
        .map(|b| {
            let (x, y) = (b % blocks_x, b / blocks_x);
            let inner = all_empty(
                x.saturating_sub(1)..(x + 2).min(blocks_x),
                y.saturating_sub(1)..(y + 2).min(blocks_y),
            );
            // Unlabeled inner blocks are marked one below NO_AREA.
            if inner { NO_AREA - 1 } else { NO_AREA }
        })
        .collect();
    let mut areas = 0u32;
    let mut stack = Vec::new();
    for start in 0..area_of.len() {
        if area_of[start] != NO_AREA - 1 {
            continue;
        }
        area_of[start] = areas;
        stack.push(start);
        while let Some(b) = stack.pop() {
            let (x, y) = (b % blocks_x, b / blocks_x);
            let around = [
                (x > 0).then(|| b - 1),
                (x + 1 < blocks_x).then(|| b + 1),
                (y > 0).then(|| b - blocks_x),
                (y + 1 < blocks_y).then(|| b + blocks_x),
            ];
            for next in around.into_iter().flatten() {
                if area_of[next] == NO_AREA - 1 {
                    area_of[next] = areas;
                    stack.push(next);
                }
            }
        }
        areas += 1;
    }
    (area_of, areas as usize)
}

#[inline]
fn fill_row<'a, T: Copy, const UP: bool, const DOWN: bool>(
    row: (&'a [Cell<f32>], &[T]),
    up: (&'a [Cell<f32>], &[T]),
    down: (&'a [Cell<f32>], &[T]),
    opacity: &impl Fn(T) -> f32,
) {
    let mut samples = row
        .0
        .iter()
        .zip(row.1.iter().copied())
        .zip(up.0.iter().zip(up.1.iter().copied()))
        .zip(down.0.iter().zip(down.1.iter().copied()))
        .map(|((pixel, up), down)| [pixel, up, down]);
    let Some(mut current) = samples.next() else {
        return;
    };
    let mut left: Option<(&'a Cell<f32>, bool)> = None;
    let mut fill = |[(pixel, a), (up, up_a), (down, down_a)]: [(&'a Cell<f32>, T); 3],
                    right: Option<[(&'a Cell<f32>, T); 3]>| {
        let a = opacity(a);
        if a == 0.0 {
            let mut sum = 0.0;
            let mut weight = 0.0;
            if let Some((value, visible)) = left {
                sum += value.get();
                weight += 1.0;
                if visible {
                    sum += value.get();
                    weight += 1.0;
                }
            }
            if let Some([right, up_right, down_right]) = right {
                let (right, right_a) = right;
                let (up_right, up_right_a) = up_right;
                let (down_right, down_right_a) = down_right;
                if UP {
                    sum += up_right.get();
                    weight += 1.0;
                }
                if opacity(right_a) > 0.0 {
                    sum += 2.0 * right.get();
                    weight += 2.0;
                }
                if UP && opacity(up_right_a) > 0.0 {
                    sum += 2.0 * up_right.get();
                    weight += 2.0;
                }
                if DOWN && opacity(down_right_a) > 0.0 {
                    sum += 2.0 * down_right.get();
                    weight += 2.0;
                }
            }
            if UP && opacity(up_a) > 0.0 {
                sum += 2.0 * up.get();
                weight += 2.0;
            }
            if DOWN && opacity(down_a) > 0.0 {
                sum += 2.0 * down.get();
                weight += 2.0;
            }
            pixel.set(if weight > 1.0 { sum / weight } else { sum });
        }
        left = Some((pixel, a > 0.0));
    };
    // Every iteration has a right neighbor; handle the last pixel separately.
    for right in samples {
        fill(current, Some(right));
        current = right;
    }
    fill(current, None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: usize, height: usize, values: &[f32]) -> Image3F {
        let mut image = Image3F::new(width, height);
        for c in 0..3 {
            image.plane_mut(c).as_mut_slice().copy_from_slice(values);
        }
        image
    }

    #[test]
    fn fills_only_zero_alpha_and_propagates_in_scan_order() {
        // The lower-middle pixel gives the upper-right neighbor weight 3
        // and its visible left neighbor weight 2. The last pixel then uses
        // the already-filled left neighbor (weight 1) and the top (weight 2).
        let mut image = image(3, 2, &[2.0, 99.0, 4.0, 6.0, 99.0, 99.0]);
        let alpha = AlphaPlane::U8(vec![255, 0, 1, 128, 0, 0]);
        fill_invisible(&mut image, &alpha);
        for c in 0..3 {
            let expected = [2.0, 3.0, 4.0, 6.0, 4.8, 4.266_667];
            for (&got, want) in image.plane_data(c).iter().zip(expected) {
                assert!((got - want).abs() < 1e-6, "{got} != {want}");
            }
        }
        assert_eq!(alpha.get_i32(4), 0);
        assert_eq!(alpha.get_i32(3), 128);
    }

    #[test]
    fn fully_invisible_blocks_flatten_to_their_mean() {
        // 10x9: blocks are 8x8, 2x8, 8x1 and 2x1. Only the bottom-right one
        // has a visible sample, so it alone keeps its gradient.
        let (width, height) = (10, 9);
        let values: Vec<f32> = (0..width * height)
            .map(|i| ((i % width) + 10 * (i / width)) as f32)
            .collect();
        let mut image = image(width, height, &values);
        let mut alpha = vec![0u8; width * height];
        alpha[width * height - 1] = 255;
        flatten_empty_blocks(&mut image, &alpha, &|a: u8| f32::from(a));
        let mean = |x0: usize, x1: usize, y0: usize, y1: usize| {
            let sum: usize = (y0..y1)
                .flat_map(|y| (x0..x1).map(move |x| x + 10 * y))
                .sum();
            sum as f32 / ((x1 - x0) * (y1 - y0)) as f32
        };
        for c in 0..3 {
            let plane = image.plane_data(c);
            for y in 0..height {
                for x in 0..width {
                    let want = match (x < 8, y < 8) {
                        (true, true) => mean(0, 8, 0, 8),
                        (false, true) => mean(8, 10, 0, 8),
                        (true, false) => mean(0, 8, 8, 9),
                        (false, false) => values[y * width + x],
                    };
                    assert!((plane[y * width + x] - want).abs() < 1e-4, "({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn inner_invisible_blocks_share_their_area_mean() {
        // 4x3 blocks of 8x8, one visible sample in the bottom-right block:
        // its three empty neighbours keep their own means, the other eight
        // empty blocks form one area with one mean.
        let (width, height) = (32, 24);
        let values: Vec<f32> = (0..width * height)
            .map(|i| ((i % width) + 3 * (i / width)) as f32)
            .collect();
        let mut image = image(width, height, &values);
        let mut alpha = vec![0u8; width * height];
        alpha[width * height - 1] = 255;
        flatten_empty_blocks(&mut image, &alpha, &|a: u8| f32::from(a));
        let block = |x: usize, y: usize| (x / 8, y / 8);
        let ring = [(2, 1), (3, 1), (2, 2)];
        let mean_of = |inside: &dyn Fn((usize, usize)) -> bool| {
            let picked: Vec<f32> = (0..width * height)
                .filter(|&i| inside(block(i % width, i / width)))
                .map(|i| values[i])
                .collect();
            picked.iter().sum::<f32>() / picked.len() as f32
        };
        let inner = mean_of(&|b| b != (3, 2) && !ring.contains(&b));
        for c in 0..3 {
            let plane = image.plane_data(c);
            for y in 0..height {
                for x in 0..width {
                    let b = block(x, y);
                    let want = if b == (3, 2) {
                        values[y * width + x]
                    } else if ring.contains(&b) {
                        mean_of(&|o| o == b)
                    } else {
                        inner
                    };
                    assert!((plane[y * width + x] - want).abs() < 1e-3, "({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn single_rows_columns_and_fully_transparent_images() {
        for (width, height, alpha, source, expected) in [
            (0, 0, vec![], vec![], vec![]),
            (0, 3, vec![], vec![], vec![]),
            (3, 0, vec![], vec![], vec![]),
            (1, 1, vec![0], vec![99.0], vec![0.0]),
            (3, 1, vec![0, 1, 0], vec![99.0, 2.0, 99.0], vec![2.0; 3]),
            (1, 3, vec![0, 1, 0], vec![99.0, 2.0, 99.0], vec![2.0; 3]),
            (2, 2, vec![0; 4], vec![99.0; 4], vec![0.0; 4]),
        ] {
            let mut image = image(width, height, &source);
            fill_invisible(&mut image, &AlphaPlane::U8(alpha));
            for c in 0..3 {
                assert_eq!(image.plane_data(c), expected);
            }
        }
    }

    #[test]
    fn float_alpha_distinguishes_zero_from_positive_opacity() {
        let mut image = image(3, 2, &[10.0, 20.0, 99.0, 40.0, 99.0, 60.0]);
        let alpha = AlphaPlane::F32(
            [-0.5f32, f32::NAN, -0.0, f32::INFINITY, 0.0, 0.25]
                .map(|a| a.to_bits() as i32)
                .to_vec(),
        );
        fill_invisible(&mut image, &alpha);
        // Negative and NaN alpha stay untouched and contribute no visible
        // weight. Negative zero fills, and infinity counts as positive opacity.
        let expected = [
            10.0,
            20.0,
            140.0 / 3.0,
            40.0,
            (80.0 + 140.0 / 3.0 + 120.0) / 5.0,
            60.0,
        ];
        for c in 0..3 {
            assert_eq!(image.plane_data(c), expected);
        }
    }

    #[test]
    fn high_depth_and_float_alpha_use_opacity_not_storage_bits() {
        let mut reference = image(3, 1, &[99.0, 2.0, 99.0]);
        fill_invisible(&mut reference, &AlphaPlane::U8(vec![0, 1, 0]));
        for alpha in [
            AlphaPlane::U16 {
                data: vec![0, 1, 0],
                bits: 16,
            },
            AlphaPlane::F32([0.0f32, 0.5, -0.0].map(|v| v.to_bits() as i32).to_vec()),
        ] {
            let mut image = image(3, 1, &[99.0, 2.0, 99.0]);
            fill_invisible(&mut image, &alpha);
            for c in 0..3 {
                assert_eq!(image.plane_data(c), reference.plane_data(c));
            }
        }
    }
}
