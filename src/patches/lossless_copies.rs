/*
 * // Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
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

//! Large exact copies for lossless frames: a rectangle that appears twice,
//! far apart (a tiled or side-by-side image, a duplicated panel), is coded
//! once on a reference-only frame and placed at both positions by kReplace
//! patches. LZ77 cannot reach such a copy: its distance is past a group, and
//! the tile plan of [`super::find_lossless_patches`] keeps only tiles seen
//! three times or more.
//!
//! Grid tiles are hashed into a table; a rolling hash of every tile-sized
//! window then finds each grid tile's copies at any offset. Offsets that
//! many tiles agree on are grown into pixel-exact rectangles.

use super::{ContentHashMap, LosslessPatches, PATCH_REF_ID, PatchReference};
use crate::image::Image3Si;

/// Side of the hashed tiles.
const TILE: usize = 16;
/// A grid tile with more copies than this is a repeating texture or UI
/// pattern, which LZ77 and the tile plan already serve.
const MAX_TILE_COPIES: usize = 2;
/// Fewest agreeing grid tiles that make an offset worth growing.
const MIN_VOTES: usize = 16;
/// Smallest copied rectangle kept, in pixels.
const MIN_COPY_PIXELS: usize = 128 * 128;
/// Copies kept per image.
const MAX_COPIES: usize = 8;
/// A grid tile needs this many pixels that differ from their left neighbor:
/// flat fills match each other everywhere and cost little anyway.
const MIN_BUSY_PIXELS: usize = TILE * TILE / 4;
/// Candidate pairs examined at most (bounds memory on periodic content).
const MAX_CANDIDATES: usize = 1 << 20;
/// Bits of the hash prefilter in front of the table.
const FILTER_BITS: u32 = 22;

const ROW_MUL: u64 = 0x9e37_79b9_7f4a_7c15;
const COL_MUL: u64 = 0xc2b2_ae3d_27d4_eb4f;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn overlaps(&self, o: &Rect) -> bool {
        self.x < o.x + o.w && o.x < self.x + self.w && self.y < o.y + o.h && o.y < self.y + self.h
    }
}

/// A rectangle at `a` whose pixels repeat at `a + (dx, dy)`.
#[derive(Clone, Copy, Debug)]
struct Copy2 {
    a: Rect,
    dx: isize,
    dy: isize,
}

impl Copy2 {
    fn b(&self) -> Rect {
        Rect {
            x: (self.a.x as isize + self.dx) as usize,
            y: (self.a.y as isize + self.dy) as usize,
            ..self.a
        }
    }
}

#[inline]
fn pixel_key(linear: &Image3Si, x: usize, y: usize) -> u64 {
    let r = linear.plane_row(0, y)[x] as u32 as u64;
    let g = linear.plane_row(1, y)[x] as u32 as u64;
    let b = linear.plane_row(2, y)[x] as u32 as u64;
    let k = r ^ g.rotate_left(21) ^ b.rotate_left(42);
    (k ^ (k >> 31)).wrapping_mul(0xff51_afd7_ed55_8ccd) | 1
}

fn pow(base: u64, e: usize) -> u64 {
    (0..e).fold(1u64, |acc, _| acc.wrapping_mul(base))
}

/// Calls `f(x, y, hash)` for every TILE x TILE window in raster order. The
/// hash of a window depends on its pixels only, not on its position.
fn for_each_window_hash(linear: &Image3Si, mut f: impl FnMut(usize, usize, u64)) {
    let (w, h) = (linear.xsize(), linear.ysize());
    let nx = w - TILE + 1;
    let row_out = pow(ROW_MUL, TILE);
    let col_out = pow(COL_MUL, TILE);
    // Row hashes of the last TILE rows (ring) and the column sums over them.
    let mut ring = vec![0u64; nx * TILE];
    let mut col = vec![0u64; nx];
    let mut keys = vec![0u64; w];
    for y in 0..h {
        for (x, k) in keys.iter_mut().enumerate() {
            *k = pixel_key(linear, x, y);
        }
        let slot = (y % TILE) * nx;
        let mut rh = 0u64;
        for x in 0..w {
            rh = rh.wrapping_mul(ROW_MUL).wrapping_add(keys[x]);
            if x >= TILE {
                rh = rh.wrapping_sub(keys[x - TILE].wrapping_mul(row_out));
            }
            if x + 1 >= TILE {
                let wx = x + 1 - TILE;
                let old = ring[slot + wx];
                let mut c = col[wx].wrapping_mul(COL_MUL).wrapping_add(rh);
                if y >= TILE {
                    c = c.wrapping_sub(old.wrapping_mul(col_out));
                }
                col[wx] = c;
                ring[slot + wx] = rh;
            }
        }
        if y + 1 >= TILE {
            let wy = y + 1 - TILE;
            for (wx, &c) in col.iter().enumerate() {
                f(wx, wy, c);
            }
        }
    }
}

fn tile_busy(linear: &Image3Si, x0: usize, y0: usize) -> bool {
    let mut busy = 0;
    for c in 0..3 {
        for y in y0..y0 + TILE {
            let row = &linear.plane_row(c, y)[x0..x0 + TILE];
            busy += row.windows(2).filter(|p| p[0] != p[1]).count();
        }
    }
    busy >= MIN_BUSY_PIXELS
}

fn rows_equal(
    linear: &Image3Si,
    ax: usize,
    ay: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
) -> bool {
    (0..3).all(|c| {
        (0..h).all(|dy| {
            linear.plane_row(c, ay + dy)[ax..ax + w] == linear.plane_row(c, by + dy)[bx..bx + w]
        })
    })
}

/// Largest all-true rectangle of a `cols` x `rows` mask, in mask cells.
fn largest_rect(mask: &[bool], cols: usize, rows: usize) -> Option<Rect> {
    let mut heights = vec![0usize; cols];
    let mut best: Option<(usize, Rect)> = None;
    let mut stack: Vec<usize> = Vec::with_capacity(cols + 1);
    for r in 0..rows {
        for c in 0..cols {
            heights[c] = if mask[r * cols + c] {
                heights[c] + 1
            } else {
                0
            };
        }
        stack.clear();
        for c in 0..=cols {
            let hc = if c < cols { heights[c] } else { 0 };
            while let Some(&top) = stack.last() {
                if heights[top] < hc {
                    break;
                }
                stack.pop();
                let height = heights[top];
                let left = stack.last().map_or(0, |&l| l + 1);
                let width = c - left;
                let area = width * height;
                if height > 0 && best.is_none_or(|(a, _)| area > a) {
                    best = Some((
                        area,
                        Rect {
                            x: left,
                            y: r + 1 - height,
                            w: width,
                            h: height,
                        },
                    ));
                }
            }
            stack.push(c);
        }
    }
    best.map(|(_, rect)| rect)
}

/// Grows `copy` pixel by pixel while the next row or column of both
/// rectangles still matches, then keeps the two apart.
fn grow(linear: &Image3Si, copy: &mut Copy2) {
    let (w, h) = (linear.xsize() as isize, linear.ysize() as isize);
    let (dx, dy) = (copy.dx, copy.dy);
    // The span of `a.x` (and `a.x + a.w`) that keeps both rectangles inside.
    let x_lo = 0.max(-dx) as usize;
    let x_hi = w.min(w - dx) as usize;
    let y_lo = 0.max(-dy) as usize;
    let y_hi = h.min(h - dy) as usize;
    let bx = |x: usize| (x as isize + dx) as usize;
    let by = |y: usize| (y as isize + dy) as usize;
    loop {
        let a = copy.a;
        let mut grew = false;
        if a.x > x_lo && rows_equal(linear, a.x - 1, a.y, bx(a.x - 1), by(a.y), 1, a.h) {
            copy.a.x -= 1;
            copy.a.w += 1;
            grew = true;
        }
        let a = copy.a;
        if a.x + a.w < x_hi && rows_equal(linear, a.x + a.w, a.y, bx(a.x + a.w), by(a.y), 1, a.h) {
            copy.a.w += 1;
            grew = true;
        }
        let a = copy.a;
        if a.y > y_lo && rows_equal(linear, a.x, a.y - 1, bx(a.x), by(a.y - 1), a.w, 1) {
            copy.a.y -= 1;
            copy.a.h += 1;
            grew = true;
        }
        let a = copy.a;
        if a.y + a.h < y_hi && rows_equal(linear, a.x, a.y + a.h, bx(a.x), by(a.y + a.h), a.w, 1) {
            copy.a.h += 1;
            grew = true;
        }
        if !grew {
            break;
        }
    }
    // Overlapping halves (a copy shifted by less than its size) are cut
    // along the shift's longer axis.
    let a = copy.a;
    if (dx.unsigned_abs()) < a.w && (dy.unsigned_abs()) < a.h {
        if dx.unsigned_abs() >= dy.unsigned_abs() {
            copy.a.w = dx.unsigned_abs();
        } else {
            copy.a.h = dy.unsigned_abs();
        }
    }
}

/// Rough coding cost of rows `y0..y1`, columns `x0..x1` (every other row):
/// log-magnitude of the clamped-gradient residual of each channel.
fn residual_cost(linear: &Image3Si, x0: usize, x1: usize, y0: usize, y1: usize) -> f64 {
    let mut cost = 0u64;
    for c in 0..3 {
        for y in (y0.max(1)..y1).step_by(2) {
            let row = linear.plane_row(c, y);
            let up = linear.plane_row(c, y - 1);
            for x in x0.max(1)..x1 {
                let (w, n, nw) = (row[x - 1], up[x], up[x - 1]);
                let pred = (w + n - nw).clamp(w.min(n), w.max(n));
                cost += u64::from(32 - (row[x] - pred).unsigned_abs().leading_zeros());
            }
        }
    }
    cost as f64
}

/// The copies' share of the image's rough coding cost: what the patched
/// pair saves, before the cost of the cut edges and the atlas frame.
pub(crate) fn copy_share(linear: &Image3Si, plan: &LosslessPatches) -> f64 {
    let (w, h) = (linear.xsize(), linear.ysize());
    let total = residual_cost(linear, 0, w, 0, h);
    if total <= 0.0 {
        return 0.0;
    }
    let copied: f64 = plan
        .references
        .iter()
        .map(|r| {
            let (x, y) = r.positions[1];
            residual_cost(linear, x, x + r.width, y, y + r.height)
        })
        .sum();
    copied / total
}

pub(crate) fn find_lossless_copies(linear: &Image3Si) -> Option<LosslessPatches> {
    let (w, h) = (linear.xsize(), linear.ysize());
    if w < 2 * TILE || h < TILE || w * h < 2 * MIN_COPY_PIXELS {
        return None;
    }
    let (gx, gy) = (w / TILE, h / TILE);

    // Grid tiles by hash; busy ones only.
    let mut grid: ContentHashMap<(u32, usize)> = ContentHashMap::default();
    let mut filter = vec![0u64; 1 << (FILTER_BITS - 6)];
    let mask = (1u64 << FILTER_BITS) - 1;
    for_each_window_hash(linear, |x, y, hash| {
        if x % TILE != 0 || y % TILE != 0 || x / TILE >= gx || y / TILE >= gy {
            return;
        }
        if !tile_busy(linear, x, y) {
            return;
        }
        let idx = (y / TILE) * gx + x / TILE;
        grid.entry(hash).or_insert((idx as u32, 0)).1 += 1;
        let bit = hash & mask;
        filter[(bit >> 6) as usize] |= 1 << (bit & 63);
    });
    // Grid tiles seen more often are a texture, served elsewhere.
    grid.retain(|_, (_, n)| *n <= MAX_TILE_COPIES);
    let grid: ContentHashMap<u32> = grid.into_iter().map(|(h, (idx, _))| (h, idx)).collect();
    if grid.is_empty() {
        return None;
    }

    // Every window matching a grid tile, at an offset that keeps the two
    // tiles apart.
    let mut candidates: Vec<(u32, i32, i32)> = Vec::new();
    let mut copies_of = vec![0u8; gx * gy];
    for_each_window_hash(linear, |x, y, hash| {
        let bit = hash & mask;
        if filter[(bit >> 6) as usize] & (1 << (bit & 63)) == 0
            || candidates.len() >= MAX_CANDIDATES
        {
            return;
        }
        let Some(&idx) = grid.get(&hash) else {
            return;
        };
        let (tx, ty) = ((idx as usize % gx) * TILE, (idx as usize / gx) * TILE);
        let (dx, dy) = (x as i32 - tx as i32, y as i32 - ty as i32);
        if dx.unsigned_abs() < TILE as u32 && dy.unsigned_abs() < TILE as u32 {
            return;
        }
        if !rows_equal(linear, tx, ty, x, y, TILE, TILE) {
            return;
        }
        let n = &mut copies_of[idx as usize];
        *n = n.saturating_add(1);
        candidates.push((idx, dx, dy));
    });

    let mut votes: ContentHashMap<Vec<u32>> = ContentHashMap::default();
    for &(idx, dx, dy) in &candidates {
        if (copies_of[idx as usize] as usize) <= MAX_TILE_COPIES {
            let key = ((dx as u32 as u64) << 32) | dy as u32 as u64;
            votes.entry(key).or_default().push(idx);
        }
    }
    drop(candidates);
    let mut offsets: Vec<(u64, Vec<u32>)> = votes
        .into_iter()
        .filter(|(_, v)| v.len() >= MIN_VOTES)
        .collect();
    // Most votes first; ties by offset for determinism.
    offsets.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));

    let mut copies: Vec<Copy2> = Vec::new();
    let mut cell = vec![false; gx * gy];
    for (key, tiles) in offsets {
        if copies.len() >= MAX_COPIES {
            break;
        }
        let dx = (key >> 32) as u32 as i32 as isize;
        let dy = key as u32 as i32 as isize;
        cell.fill(false);
        for &idx in &tiles {
            cell[idx as usize] = true;
        }
        let Some(r) = largest_rect(&cell, gx, gy) else {
            continue;
        };
        let mut copy = Copy2 {
            a: Rect {
                x: r.x * TILE,
                y: r.y * TILE,
                w: r.w * TILE,
                h: r.h * TILE,
            },
            dx,
            dy,
        };
        grow(linear, &mut copy);
        if (copy.dy, copy.dx) < (0, 0) {
            copy = Copy2 {
                a: copy.b(),
                dx: -copy.dx,
                dy: -copy.dy,
            };
        }
        if copy.a.w * copy.a.h < MIN_COPY_PIXELS {
            continue;
        }
        let (a, b) = (copy.a, copy.b());
        if copies.iter().any(|c| {
            let (ca, cb) = (c.a, c.b());
            a.overlaps(&ca) || a.overlaps(&cb) || b.overlaps(&ca) || b.overlaps(&cb)
        }) {
            continue;
        }
        copies.push(copy);
    }
    if copies.is_empty() {
        return None;
    }

    // One atlas column of crops, widest first.
    copies.sort_by(|p, q| {
        q.a.w
            .cmp(&p.a.w)
            .then(q.a.h.cmp(&p.a.h))
            .then(p.a.y.cmp(&q.a.y))
            .then(p.a.x.cmp(&q.a.x))
    });
    let atlas_w = copies.iter().map(|c| c.a.w).max()?;
    let atlas_h: usize = copies.iter().map(|c| c.a.h).sum();
    let mut atlas = Image3Si::new(atlas_w, atlas_h);
    let mut base = linear.clone();
    let mut references = Vec::with_capacity(copies.len());
    let mut atlas_y = 0;
    for copy in &copies {
        let (a, b) = (copy.a, copy.b());
        for c in 0..3 {
            for dy in 0..a.h {
                atlas.plane_row_mut(c, atlas_y + dy)[..a.w]
                    .copy_from_slice(&linear.plane_row(c, a.y + dy)[a.x..a.x + a.w]);
            }
            for r in [a, b] {
                for dy in 0..r.h {
                    base.plane_row_mut(c, r.y + dy)[r.x..r.x + r.w].fill(0);
                }
            }
        }
        references.push(PatchReference {
            width: a.w,
            height: a.h,
            atlas_x: 0,
            atlas_y,
            ref_frame: PATCH_REF_ID,
            alpha_only: false,
            add: false,
            mul: false,
            positions: vec![(a.x, a.y), (b.x, b.y)],
        });
        atlas_y += a.h;
    }
    Some(LosslessPatches {
        atlas,
        base,
        references,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(w: usize, h: usize, seed: u64) -> Image3Si {
        let mut img = Image3Si::new(w, h);
        let mut s = seed;
        for c in 0..3 {
            for y in 0..h {
                for v in img.plane_row_mut(c, y) {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *v = (s >> 56) as i32;
                }
            }
        }
        img
    }

    #[test]
    fn window_hash_is_position_free() {
        let img = noise(70, 50, 3);
        let mut hashes = ContentHashMap::<(usize, usize)>::default();
        let mut collisions = 0;
        for_each_window_hash(&img, |x, y, h| {
            if hashes.insert(h, (x, y)).is_some() {
                collisions += 1;
            }
        });
        assert_eq!(collisions, 0);
        let mut copy = noise(70, 50, 3);
        // Window at (5, 7) copied to (40, 30).
        for c in 0..3 {
            for dy in 0..TILE {
                let src = img.plane_row(c, 7 + dy)[5..5 + TILE].to_vec();
                copy.plane_row_mut(c, 30 + dy)[40..40 + TILE].copy_from_slice(&src);
            }
        }
        let (mut a, mut b) = (0, 0);
        for_each_window_hash(&copy, |x, y, h| {
            if (x, y) == (5, 7) {
                a = h;
            }
            if (x, y) == (40, 30) {
                b = h;
            }
        });
        assert_eq!(a, b);
    }

    #[test]
    fn finds_unaligned_far_copy() {
        let (w, h) = (700, 300);
        let mut img = noise(w, h, 11);
        // A 250 x 200 block at (13, 37) repeated at (13 + 421, 37 + 5).
        let (ax, ay, bw, bh, dx, dy) = (13, 37, 250, 200, 421, 5);
        for c in 0..3 {
            for y in 0..bh {
                let src = img.plane_row(c, ay + y)[ax..ax + bw].to_vec();
                img.plane_row_mut(c, ay + dy + y)[ax + dx..ax + dx + bw].copy_from_slice(&src);
            }
        }
        let plan = find_lossless_copies(&img).expect("copy");
        assert_eq!(plan.references.len(), 1);
        let r = &plan.references[0];
        assert_eq!((r.width, r.height), (bw, bh));
        assert_eq!(r.positions, vec![(ax, ay), (ax + dx, ay + dy)]);
        // Atlas + base with both placements restore the image.
        let mut rebuilt = plan.base.clone();
        for &(px, py) in &r.positions {
            for c in 0..3 {
                for y in 0..r.height {
                    let src = plan.atlas.plane_row(c, r.atlas_y + y)
                        [r.atlas_x..r.atlas_x + r.width]
                        .to_vec();
                    rebuilt.plane_row_mut(c, py + y)[px..px + r.width].copy_from_slice(&src);
                }
            }
        }
        for c in 0..3 {
            assert_eq!(rebuilt.plane_data(c), img.plane_data(c));
        }
    }

    #[test]
    fn no_copy_in_noise() {
        assert!(find_lossless_copies(&noise(400, 400, 5)).is_none());
    }
}
