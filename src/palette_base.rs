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

//! Photos on a page of flat art.
//!
//! The palette of [`crate::mix_palette`] takes a frame that is flat art as
//! a whole. A page of flat art with photographs on it is not, and the lossy
//! frame then spends most of its bytes on the art. Here the photographs are
//! boxed, the page with the boxes painted over goes to the palette as a
//! frame that is never shown, and the lossy frame codes the photographs and
//! copies every rectangle between them from that page.

use crate::crop_frames::CropBox;
use crate::shared_sort::SharedSort;
use std::collections::HashMap;

/// Side of the tiles the photographs are found on. A multiple of the DCT
/// block, so a box edge is a block edge.
const TILE: usize = 16;
/// A tile of a photograph holds at least this many colors.
const RICH_COLORS: usize = 64;
/// Smallest photograph, in tiles, and its shorter side.
const MIN_TILES: usize = 16;
const MIN_SIDE: usize = 3;
/// A tile of the page has at least this share of its pixels on a fill
/// color; under it the tile is shading, which a palette cuts into bands.
const MIN_FILL_SHARE: f64 = 0.5;
/// Share of a box's tiles, and of each of its outer rows and columns of
/// tiles, that are not the page's.
const MIN_PHOTO_SHARE: f64 = 0.5;
/// Shaded tiles left on the page, as a share of all tiles, past which the
/// page is not one for a palette.
const MAX_SHADED_SHARE: f64 = 0.002;
/// Boxes per page: photographs, and spots of shading.
const MAX_PHOTOS: usize = 24;
/// Outside a photograph its border pixels repeat this far, so that the
/// lossy frame's filters see the photograph continue past its edge.
const EDGE_REACH: usize = 8;
/// Past the repeated border the ground fades to the photograph's mean over
/// this many pixels.
const EDGE_FADE: usize = 24;

fn key(p: [u8; 3]) -> u32 {
    u32::from_be_bytes([0, p[0], p[1], p[2]])
}

#[derive(Clone, Copy, PartialEq)]
enum Tile {
    /// Fills and the edges between them.
    Page,
    /// [`RICH_COLORS`] colors or more: a photograph, or dense text.
    Rich,
    /// Few colors, most of them off the fills: a soft shadow, a ramp.
    Shaded,
}

/// The tiles of the frame (row-major, `tw` wide). `on_fill` marks the
/// pixels on a fill color; without it no tile is shaded.
fn tiles(
    pixels: &[[u8; 3]],
    on_fill: Option<&[bool]>,
    width: usize,
    height: usize,
) -> (Vec<Tile>, usize, usize) {
    let (tw, th) = (width.div_ceil(TILE), height.div_ceil(TILE));
    let mut kinds = vec![Tile::Page; tw * th];
    // Only the first 64 distinct colors matter. Use the spare high
    // byte of each RGB key to identify the current tile, so the larger
    // table only needs to be cleared when the byte wraps.
    const SLOTS: usize = 1024;
    const { assert!(SLOTS.is_power_of_two() && SLOTS >= RICH_COLORS) };
    let mut keys = [0u32; SLOTS];
    let mut tag = 0u32;
    let mut next_tag = |keys: &mut [u32; SLOTS]| {
        tag = tag.wrapping_add(1 << 24);
        if tag == 0 {
            keys.fill(0);
            tag = 1 << 24;
        }
        tag
    };
    let slot_of = |color: u32| (color.wrapping_mul(0x9e37_79b9) >> (32 - SLOTS.ilog2())) as usize;
    for (ty, row) in kinds.chunks_exact_mut(tw).enumerate() {
        let rows = ty * TILE..((ty + 1) * TILE).min(height);
        'tiles: for (tx, tile) in row.iter_mut().enumerate() {
            let columns = tx * TILE..((tx + 1) * TILE).min(width);
            // An adjacent repeated row contributes no new colors. Fill
            // coverage below still includes every repeated pixel.
            let tile_rows = || {
                rows.clone().filter_map(|y| {
                    let row = &pixels[y * width..][columns.clone()];
                    (y == rows.start || row != &pixels[(y - 1) * width..][columns.clone()])
                        .then_some(row)
                })
            };

            // Occupied slots are a lower bound on distinct colors. Each
            // first occurrence changes its slot, so changes give an upper
            // bound even when colliding colors evict one another.
            let tag = next_tag(&mut keys);
            let (mut lower, mut upper) = (0, 0);
            for row in tile_rows() {
                for &pixel in row {
                    let color = key(pixel) | tag;
                    let old = std::mem::replace(&mut keys[slot_of(color)], color);
                    lower += usize::from(old >> 24 != tag >> 24);
                    upper += usize::from(old != color);
                }
                if lower >= RICH_COLORS {
                    *tile = Tile::Rich;
                    continue 'tiles;
                }
            }
            // Only ambiguous tiles need an exact count with linear probing.
            if upper >= RICH_COLORS {
                let tag = next_tag(&mut keys);
                let mut distinct = 0;
                for row in tile_rows() {
                    for &pixel in row {
                        let color = key(pixel) | tag;
                        let mut slot = slot_of(color);
                        while keys[slot] != color {
                            if keys[slot] >> 24 != tag >> 24 {
                                keys[slot] = color;
                                distinct += 1;
                                if distinct == RICH_COLORS {
                                    *tile = Tile::Rich;
                                    continue 'tiles;
                                }
                                break;
                            }
                            slot = (slot + 1) & (SLOTS - 1);
                        }
                    }
                }
            }
            if let Some(on_fill) = on_fill {
                let filled: usize = rows
                    .clone()
                    .map(|y| {
                        on_fill[y * width..][columns.clone()]
                            .iter()
                            .filter(|&&f| f)
                            .count()
                    })
                    .sum();
                let size = rows.len() * columns.len();
                if (filled as f64) < MIN_FILL_SHARE * size as f64 {
                    *tile = Tile::Shaded;
                }
            }
        }
    }
    (kinds, tw, th)
}

/// `tiles` grown (`grow`) or shrunk by one tile in every direction; tiles
/// outside the frame count as unset. The 3x3 square is a row of three
/// then a column of three.
fn morph(tiles: &[bool], tw: usize, th: usize, grow: bool) -> Vec<bool> {
    let op = |a: bool, b: bool| if grow { a | b } else { a & b };
    let mut rows = vec![false; tiles.len()];
    for (src, dst) in tiles.chunks_exact(tw).zip(rows.chunks_exact_mut(tw)) {
        for (x, out) in dst.iter_mut().enumerate() {
            let left = x > 0 && src[x - 1];
            let right = x + 1 < tw && src[x + 1];
            *out = op(op(left, src[x]), right);
        }
    }
    let unset = vec![false; tw];
    let row = |y: usize| &rows[y * tw..][..tw];
    let mut out = vec![false; tiles.len()];
    for (y, dst) in out.chunks_exact_mut(tw).enumerate() {
        let up = if y > 0 { row(y - 1) } else { &unset };
        let down = if y + 1 < th { row(y + 1) } else { &unset };
        for (((out, &u), &m), &d) in dst.iter_mut().zip(up).zip(row(y)).zip(down) {
            *out = op(op(u, m), d);
        }
    }
    out
}

/// The photographs of a page: the bounding boxes of connected tiles that
/// are not the page's, largest first, none overlapping a larger one.
/// `on_fill` marks the pixels on a fill color, once the fills are known.
/// `None` for a page that keeps shading outside the boxes.
pub(crate) fn plan(
    pixels: &[[u8; 3]],
    on_fill: Option<&[bool]>,
    width: usize,
    height: usize,
) -> Option<Vec<CropBox>> {
    let (kinds, tw, th) = tiles(pixels, on_fill, width, height);
    let off_page: Vec<bool> = kinds.iter().map(|&k| k != Tile::Page).collect();
    // Close one-tile gaps: a photograph has flat tiles of its own.
    let closed = morph(&morph(&off_page, tw, th, true), tw, th, false);
    let mut open: Vec<bool> = closed
        .iter()
        .zip(&off_page)
        .map(|(&c, &o)| c || o)
        .collect();
    let count = |x: std::ops::Range<usize>, y: std::ops::Range<usize>| {
        y.flat_map(|y| &off_page[y * tw + x.start..y * tw + x.end])
            .filter(|&&o| o)
            .count()
    };
    let mut found = Vec::new();
    let mut stack = Vec::new();
    for start in 0..open.len() {
        if !open[start] {
            continue;
        }
        open[start] = false;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1) = (tw, th, 0, 0);
        while let Some(tile) = stack.pop() {
            let (x, y) = (tile % tw, tile / tw);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            let around = [
                (x > 0).then(|| tile - 1),
                (x + 1 < tw).then(|| tile + 1),
                (y > 0).then(|| tile - tw),
                (y + 1 < th).then(|| tile + tw),
            ];
            for next in around.into_iter().flatten() {
                if std::mem::take(&mut open[next]) {
                    stack.push(next);
                }
            }
        }
        // Text beside a photograph hangs on to it by a few rich tiles: an
        // outer row or column that is mostly the page's goes back to it.
        loop {
            let (w, h) = (x1 - x0, y1 - y0);
            if w == 0 || h == 0 {
                break;
            }
            let thin = |n: usize, of: usize| (n as f64) < MIN_PHOTO_SHARE * of as f64;
            if thin(count(x0..x1, y0..y0 + 1), w) {
                y0 += 1;
            } else if thin(count(x0..x1, y1 - 1..y1), w) {
                y1 -= 1;
            } else if thin(count(x0..x0 + 1, y0..y1), h) {
                x0 += 1;
            } else if thin(count(x1 - 1..x1, y0..y1), h) {
                x1 -= 1;
            } else {
                break;
            }
        }
        let area = (x1 - x0) * (y1 - y0);
        // A spot of shading is boxed at any size: left on the page, the
        // palette cuts it into bands. Small rich spots are text.
        let shaded = (y0..y1)
            .flat_map(|y| &kinds[y * tw + x0..y * tw + x1])
            .any(|&kind| kind == Tile::Shaded);
        if (shaded || (area >= MIN_TILES && (x1 - x0).min(y1 - y0) >= MIN_SIDE))
            && count(x0..x1, y0..y1) as f64 >= MIN_PHOTO_SHARE * area as f64
        {
            found.push((area, [x0, y0, x1, y1]));
        }
    }
    found.sort_unstable_by(|a, b| b.cmp(a));
    let mut kept: Vec<[usize; 4]> = Vec::new();
    for (_, b) in found {
        let clear = kept
            .iter()
            .all(|k| b[2] <= k[0] || b[0] >= k[2] || b[3] <= k[1] || b[1] >= k[3]);
        if clear && kept.len() < MAX_PHOTOS {
            kept.push(b);
        }
    }
    let shaded = kinds
        .iter()
        .enumerate()
        .filter(|&(i, &kind)| {
            let (x, y) = (i % tw, i / tw);
            kind == Tile::Shaded
                && !kept
                    .iter()
                    .any(|k| (k[0]..k[2]).contains(&x) && (k[1]..k[3]).contains(&y))
        })
        .count();
    if shaded as f64 > MAX_SHADED_SHARE * kinds.len() as f64 {
        return None;
    }
    Some(
        kept.into_iter()
            .map(|[x0, y0, x1, y1]| CropBox {
                x0: x0 * TILE,
                y0: y0 * TILE,
                width: (x1 * TILE).min(width) - x0 * TILE,
                height: (y1 * TILE).min(height) - y0 * TILE,
            })
            .collect(),
    )
}

/// Pixels of the page outside every box, in reading order.
pub(crate) fn outside(pixels: &[[u8; 3]], width: usize, boxes: &[CropBox]) -> Vec<[u8; 3]> {
    let height = pixels.len() / width;
    rectangles(width, height, boxes)
        .into_iter()
        .flat_map(|r| {
            pixels[r.y0 * width..]
                .chunks_exact(width)
                .take(r.height)
                .flat_map(move |row| &row[r.x0..r.x0 + r.width])
        })
        .copied()
        .collect()
}

/// The page with every box painted in the most common color around it.
pub(crate) fn page(pixels: &[[u8; 3]], width: usize, boxes: &[CropBox]) -> Vec<[u8; 3]> {
    let height = pixels.len() / width;
    let mut page = pixels.to_vec();
    for b in boxes {
        let (x1, y1) = (b.x0 + b.width, b.y0 + b.height);
        let mut counts = HashMap::<[u8; 3], usize>::new();
        let rows = [b.y0.checked_sub(1), (y1 < height).then_some(y1)];
        for y in rows.into_iter().flatten() {
            for &p in &pixels[y * width + b.x0..y * width + x1] {
                *counts.entry(p).or_default() += 1;
            }
        }
        let columns = [b.x0.checked_sub(1), (x1 < width).then_some(x1)];
        for x in columns.into_iter().flatten() {
            for y in b.y0..y1 {
                *counts.entry(pixels[y * width + x]).or_default() += 1;
            }
        }
        let Some(color) = counts
            .into_iter()
            .max_by_key(|&(c, n)| (n, c))
            .map(|(c, _)| c)
        else {
            continue;
        };
        for row in page.chunks_exact_mut(width).skip(b.y0).take(b.height) {
            row[b.x0..x1].fill(color);
        }
    }
    page
}

/// The rectangles between the boxes: together with them they tile the
/// frame.
pub(crate) fn rectangles(width: usize, height: usize, boxes: &[CropBox]) -> Vec<CropBox> {
    let mut edges: Vec<usize> = boxes
        .iter()
        .flat_map(|b| [b.y0, b.y0 + b.height])
        .chain([0, height])
        .collect();
    edges.shared_sort();
    edges.dedup();
    let mut done: Vec<CropBox> = Vec::new();
    // Rectangles of the band above that the next band may extend.
    let mut growing: Vec<CropBox> = Vec::new();
    for band in edges.windows(2) {
        let (y0, y1) = (band[0], band[1]);
        let mut across: Vec<(usize, usize)> = boxes
            .iter()
            .filter(|b| b.y0 <= y0 && y1 <= b.y0 + b.height)
            .map(|b| (b.x0, b.x0 + b.width))
            .collect();
        across.shared_sort();
        let starts = std::iter::once(0).chain(across.iter().map(|&(_, x1)| x1));
        let ends = across.iter().map(|&(x0, _)| x0).chain([width]);
        let mut next = Vec::new();
        for (x0, x1) in starts.zip(ends).filter(|(x0, x1)| x0 < x1) {
            let above = growing
                .iter()
                .position(|r| r.x0 == x0 && r.width == x1 - x0 && r.y0 + r.height == y0);
            let mut rectangle = match above {
                Some(i) => growing.swap_remove(i),
                None => CropBox {
                    x0,
                    y0,
                    width: x1 - x0,
                    height: 0,
                },
            };
            rectangle.height += y1 - y0;
            next.push(rectangle);
        }
        done.append(&mut growing);
        growing = next;
    }
    done.append(&mut growing);
    done
}

/// The frame the lossy coder takes: the photographs, and around each its
/// border repeated and faded to its mean color. The rectangles between
/// them are copied over this ground and never shown.
pub(crate) fn photographs(pixels: &[[u8; 3]], width: usize, boxes: &[CropBox]) -> Vec<[u8; 3]> {
    let means: Vec<[f32; 3]> = boxes
        .iter()
        .map(|b| {
            let mut sum = [0u64; 3];
            for row in pixels.chunks_exact(width).skip(b.y0).take(b.height) {
                for p in &row[b.x0..b.x0 + b.width] {
                    for (s, &v) in sum.iter_mut().zip(p) {
                        *s += u64::from(v);
                    }
                }
            }
            sum.map(|s| s as f32 / (b.width * b.height) as f32)
        })
        .collect();
    let mut out = pixels.to_vec();
    for (y, row) in out.chunks_exact_mut(width).enumerate() {
        // Each box's nearest row and this row's distance from it.
        let rows: Vec<(usize, usize)> = boxes
            .iter()
            .map(|b| {
                let nearest = y.clamp(b.y0, b.y0 + b.height - 1);
                (nearest, y.abs_diff(nearest))
            })
            .collect();
        for (x, pixel) in row.iter_mut().enumerate() {
            let mut best = (usize::MAX, 0, 0, 0);
            for (i, (b, &(row, dy))) in boxes.iter().zip(&rows).enumerate() {
                let column = x.clamp(b.x0, b.x0 + b.width - 1);
                let far = dy.max(x.abs_diff(column));
                if far < best.0 {
                    best = (far, i, column, row);
                }
            }
            let (far, i, column, row) = best;
            if far == 0 {
                continue;
            }
            let edge = pixels[row * width + column];
            let fade = (far.saturating_sub(EDGE_REACH) as f32 / EDGE_FADE as f32).min(1.0);
            *pixel = std::array::from_fn(|c| {
                (f32::from(edge[c]) * (1.0 - fade) + means[i][c] * fade).round() as u8
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(i: usize) -> [u8; 3] {
        let v = (i as u32).wrapping_mul(2654435761);
        [(v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8]
    }

    #[test]
    fn tile_tags_restart_before_reusing_the_first_tag() {
        // Each tile consumes one or two tags. Reusing a tag without
        // clearing stale keys could hide colors in a repeated pattern.
        let width = TILE * 256;
        let pixels: Vec<_> = (0..width * TILE)
            .map(|i| noise((i % TILE + i / width * TILE) % RICH_COLORS))
            .collect();
        let (kinds, _, _) = tiles(&pixels, None, width, TILE);
        assert!(kinds.iter().all(|&k| k == Tile::Rich));
    }

    #[test]
    fn tile_threshold_matches_sorted_colors() {
        // The first tile contains 63 or 64 distinct colors, the second
        // is clipped. Force collisions, including wraparound, and cover
        // the fill threshold exactly and one pixel below it.
        let mut colors = vec![[255; 3]];
        for v in 0..0xff_ffffu32 {
            if (v | (1 << 24)).wrapping_mul(0x9e37_79b9) >> 22 == 1023 {
                colors.push([(v >> 16) as u8, (v >> 8) as u8, v as u8]);
                if colors.len() == RICH_COLORS {
                    break;
                }
            }
        }
        // Alternate two colliding colors. Every pixel changes its slot,
        // but even after a full tile the distinct count is just two.
        let repeated: Vec<_> = (0..TILE * TILE)
            .map(|i| colors[1 + (i + i / TILE) % 2])
            .collect();
        assert!(tiles(&repeated, None, TILE, TILE).0 == [Tile::Page]);

        let width = TILE + 5;
        for n in [1, RICH_COLORS - 1, RICH_COLORS] {
            let pixels: Vec<_> = (0..TILE)
                .flat_map(|y| (0..width).map(move |x| (y * TILE + x) % n))
                .map(|i| colors[i])
                .collect();
            for filled in [0, TILE * TILE / 2 - 1, TILE * TILE / 2] {
                let mask: Vec<_> = (0..pixels.len())
                    .map(|i| (i / width) * TILE + i % width < filled)
                    .collect();
                for on_fill in [None, Some(mask.as_slice())] {
                    let (kinds, tw, th) = tiles(&pixels, on_fill, width, TILE);
                    assert_eq!((tw, th), (2, 1));
                    for (tx, &kind) in kinds.iter().enumerate() {
                        let mut keys = Vec::new();
                        let mut fills = 0;
                        for y in 0..TILE {
                            for x in tx * TILE..((tx + 1) * TILE).min(width) {
                                let i = y * width + x;
                                keys.push(pixels[i]);
                                fills += usize::from(on_fill.is_none_or(|m| m[i]));
                            }
                        }
                        let size = keys.len();
                        keys.sort_unstable();
                        keys.dedup();
                        let expected = if keys.len() >= RICH_COLORS {
                            Tile::Rich
                        } else if (fills as f64) < MIN_FILL_SHARE * size as f64 {
                            Tile::Shaded
                        } else {
                            Tile::Page
                        };
                        assert!(kind == expected, "tile {tx}, colors {n}, filled {filled}");
                    }
                }
            }
        }
    }

    #[test]
    fn morph_matches_the_square_neighborhood() {
        let mut seed = 0x9e37_79b9_u32;
        for (tw, th) in [(1, 1), (1, 7), (9, 1), (13, 11)] {
            let tiles: Vec<bool> = (0..tw * th)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed % 3 == 0
                })
                .collect();
            for grow in [true, false] {
                let expected: Vec<bool> = (0..th as isize)
                    .flat_map(|y| (0..tw as isize).map(move |x| (x, y)))
                    .map(|(x, y)| {
                        let mut around = (-1..=1)
                            .flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
                            .map(|(x, y)| {
                                x >= 0
                                    && y >= 0
                                    && (x as usize) < tw
                                    && (y as usize) < th
                                    && tiles[y as usize * tw + x as usize]
                            });
                        if grow {
                            around.any(|t| t)
                        } else {
                            around.all(|t| t)
                        }
                    })
                    .collect();
                assert_eq!(
                    morph(&tiles, tw, th, grow),
                    expected,
                    "{tw}x{th} grow {grow}"
                );
            }
        }
    }

    #[test]
    fn a_photograph_on_a_flat_page_is_boxed() {
        let (width, height) = (320, 240);
        let mut pixels = vec![[200, 30, 30]; width * height];
        for y in 64..160 {
            for x in 96..224 {
                pixels[y * width + x] = noise(y * width + x);
            }
        }
        let on_fill: Vec<bool> = pixels.iter().map(|&p| p == [200, 30, 30]).collect();
        let boxes = plan(&pixels, Some(&on_fill), width, height).expect("no shading on the page");
        assert_eq!(
            boxes,
            [CropBox {
                x0: 96,
                y0: 64,
                width: 128,
                height: 96
            }]
        );
        assert!(
            page(&pixels, width, &boxes)
                .iter()
                .all(|&p| p == [200, 30, 30])
        );
        let ground = photographs(&pixels, width, &boxes);
        assert_eq!(ground[100 * width + 100], pixels[100 * width + 100]);
        assert_eq!(ground[100 * width + 90], pixels[100 * width + 96]);
    }

    #[test]
    fn rectangles_and_boxes_tile_the_frame() {
        let (width, height) = (200, 150);
        let boxes = [
            CropBox {
                x0: 16,
                y0: 16,
                width: 64,
                height: 48,
            },
            CropBox {
                x0: 112,
                y0: 32,
                width: 88,
                height: 64,
            },
            CropBox {
                x0: 0,
                y0: 112,
                width: 48,
                height: 38,
            },
        ];
        let mut covered = vec![0u8; width * height];
        for r in rectangles(width, height, &boxes).iter().chain(&boxes) {
            for row in covered.chunks_exact_mut(width).skip(r.y0).take(r.height) {
                for c in &mut row[r.x0..r.x0 + r.width] {
                    *c += 1;
                }
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
    }
}
