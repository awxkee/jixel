/*
 * // Copyright (c) Radzivon Bartoshyk 5/2026. All rights reserved.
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

//! A banded global palette: the image is cut into horizontal or vertical
//! bands and every band takes palette entries of its own, a color used in
//! two bands being listed once for each.
//!
//! Flat art in strata (a sky over hills over ground) shares few colors
//! between the strata. Under one palette the colors of all of them
//! interleave in the index order, so a step between two neighboring colors
//! of a band is a different index distance at every place; with the bands'
//! entries contiguous it is the same few steps, and the tree needs fewer
//! leaves to name them. Coding the bands as frames of their own palettes
//! brought 7 to 9 % on three such illustrations; the banded palette keeps
//! 2.7 to 5.4 % of that in one frame, at the decode cost of the plain
//! palette. Of 102 illustrations, comics and screenshots at Slow it changed
//! five, all smaller (two screenshots by 1.3 % and 0.1 %), for 1.5 % more
//! encode work over the set and 13 to 33 % on the five.

use super::global::{GLOBAL_PALETTE_MAX_COLORS, GlobalPalette, estimate_index_plane_cost};
use crate::coder_scratch::CoderScratch;
use crate::entropy::f_log2;
use crate::thread_pool::ThreadPool;

/// Bands are cut on a grid of this many pixels.
const STRIP: usize = 16;

/// A band is at least this many strips.
const MIN_STRIPS: usize = 4;

/// Most bands of an image.
const MAX_BANDS: usize = 8;

/// A palette of fewer colors has nothing to separate.
const MIN_COLORS: usize = 64;

/// What one palette entry is charged against the index image, in bits: its
/// three or four samples and its share of the tree's thresholds.
const ENTRY_BITS: f64 = 12.0;

/// The bands' entries together exceed the palette's colors by at most one
/// in this many.
const MAX_SHARED_DEN: usize = 4;

/// The banded index image's estimate, entries included, must undercut the
/// plain one's by this share.
const MIN_GAIN: f64 = 0.001;

/// Per-strip statistics of an index image along one axis.
struct Strips {
    /// One bitset of `words` words per strip: the indices it holds.
    sets: Vec<u64>,
    words: usize,
    /// Pixels of the strip that differ from the one to the left or above.
    edges: Vec<u64>,
}

impl Strips {
    fn new(length: usize, nb_colors: usize) -> Self {
        let strips = length.div_ceil(STRIP);
        let words = nb_colors.div_ceil(64);
        Self {
            sets: vec![0; strips * words],
            words,
            edges: vec![0; strips],
        }
    }

    fn len(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    fn mark(&mut self, strip: usize, index: u16) {
        self.sets[strip * self.words + usize::from(index >> 6)] |= 1 << (index & 63);
    }

    /// Entries are ordered by band, then by the original palette index.
    /// The strip sets already contain every color used in a band.
    fn entries(
        &self,
        cuts: &[usize],
        colors: usize,
        limit: usize,
    ) -> Option<(Vec<u16>, Vec<usize>)> {
        let mut entry = vec![0; (cuts.len() + 1) * colors];
        let mut sources = Vec::with_capacity(limit);
        let mut used = vec![0u64; self.words];
        let mut start = 0;
        for (map, end) in entry
            .chunks_exact_mut(colors)
            .zip(cuts.iter().map(|cut| cut / STRIP).chain([self.len()]))
        {
            used.fill(0);
            for strip in self.sets[start * self.words..end * self.words].chunks_exact(self.words) {
                for (bits, word) in used.iter_mut().zip(strip) {
                    *bits |= *word;
                }
            }
            for (i, mut bits) in used.iter().copied().enumerate() {
                if sources.len() + bits.count_ones() as usize > limit {
                    return None;
                }
                while bits != 0 {
                    let color = i * 64 + bits.trailing_zeros() as usize;
                    map[color] = sources.len() as u16;
                    sources.push(color);
                    bits &= bits - 1;
                }
            }
            start = end;
        }
        Some((entry, sources))
    }

    /// The cheapest cut of the strips into two to `MAX_BANDS` bands, one cut
    /// list (pixel positions) per band count. A band is priced as its edge
    /// pixels times the bits that name one of its colors plus `ENTRY_BITS`
    /// per color: enough to place the cuts, while how many of them pay is
    /// left to the index-plane estimate.
    fn cuts(&self) -> Vec<Vec<usize>> {
        let n = self.len();
        if n < 2 * MIN_STRIPS {
            return Vec::new();
        }
        // All paths to i are final when we start a band there. Extend
        // every possible band count together, in ascending start order
        // so that equal costs retain the earliest cut.
        // best[end][k] stores (price, last start) for k + 1 bands.
        let mut best = vec![[(f64::INFINITY, 0usize); MAX_BANDS]; n + 1];
        let mut set = vec![0u64; self.words];
        for i in std::iter::once(0).chain(MIN_STRIPS..=n - MIN_STRIPS) {
            set.fill(0);
            let mut edges = 0u64;
            let mut count = 0u32;
            let mut log = 1.0;
            let prev = best[i];
            let max_cuts = (i / MIN_STRIPS).min(MAX_BANDS - 1);
            for (offset, strip) in self.sets[i * self.words..]
                .chunks_exact(self.words)
                .enumerate()
            {
                let end = i + offset + 1;
                edges += self.edges[end - 1];
                let mut used = 0;
                for (acc, &word) in set.iter_mut().zip(strip) {
                    *acc |= word;
                    used += acc.count_ones();
                }
                if offset + 1 < MIN_STRIPS {
                    continue;
                }
                if used != count {
                    count = used;
                    log = f_log2(f64::from(count.max(2)));
                }
                let cost = edges as f64 * log + ENTRY_BITS * f64::from(count);
                if i == 0 {
                    best[end][0] = (cost, 0);
                } else {
                    for (next, &(prefix, _)) in best[end][1..=max_cuts].iter_mut().zip(&prev) {
                        let total = prefix + cost;
                        if total < next.0 {
                            *next = (total, i);
                        }
                    }
                }
            }
        }
        (1..MAX_BANDS.min(n / MIN_STRIPS))
            .map(|bands| {
                let mut cuts = Vec::with_capacity(bands);
                let mut end = n;
                for k in (1..=bands).rev() {
                    end = best[end][k].1;
                    cuts.push(end * STRIP);
                }
                cuts.reverse();
                cuts
            })
            .collect()
    }
}

impl GlobalPalette {
    /// The banded form of this palette (see the module), when the index
    /// image cuts into bands that share few colors: the bands' entries
    /// follow each other, each band's in this palette's order.
    pub(in crate::lossless) fn banded(
        &self,
        xsize: usize,
        ysize: usize,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Option<GlobalPalette> {
        let nb_colors = self.nb_colors;
        if self.value_order
            || self.tentative
            || !(MIN_COLORS..=GLOBAL_PALETTE_MAX_COLORS).contains(&nb_colors)
            || xsize.max(ysize) < 2 * MIN_STRIPS * STRIP
        {
            return None;
        }
        let mut rows = Strips::new(ysize, nb_colors);
        let mut columns = Strips::new(xsize, nb_colors);
        for (y, row) in self.indices.chunks_exact(xsize).enumerate() {
            // Missing neighbors on the first row and column contribute no edge.
            let above = &self.indices[y.saturating_sub(1) * xsize..][..xsize];
            let strip = y / STRIP;
            let mut left = row[0];
            let mut row_edges = 0;
            for (x, (chunk, top)) in row.chunks(STRIP).zip(above.chunks(STRIP)).enumerate() {
                let first = chunk[0];
                rows.mark(strip, first);
                columns.mark(x, first);
                let mut edges = u64::from(first != left || first != top[0]);
                left = first;
                // Flat interiors need just the mark and edge at the boundary.
                if chunk != [first; STRIP] || top != chunk {
                    for (&index, &up) in chunk[1..].iter().zip(&top[1..]) {
                        if index != left {
                            rows.mark(strip, index);
                            columns.mark(x, index);
                        }
                        edges += u64::from(index != left || index != up);
                        left = index;
                    }
                }
                row_edges += edges;
                columns.edges[x] += edges;
            }
            rows.edges[strip] += row_edges;
        }
        // Bands that share most of their colors are no strata: the cut
        // would only lengthen the palette.
        let max_entries = (nb_colors + nb_colors / MAX_SHARED_DEN).min(GLOBAL_PALETTE_MAX_COLORS);
        // Walk contiguous spans, with a single map lookup per pixel.
        let remap = |vertical: bool, cuts: &[usize], entry: &[u16], indices: &mut Vec<u16>| {
            indices.clear();
            indices.reserve(self.indices.len());
            let stride = if vertical { 1 } else { xsize };
            let chunk = if vertical { xsize } else { self.indices.len() };
            for src in self.indices.chunks_exact(chunk) {
                let mut start = 0;
                for (map, end) in entry
                    .chunks_exact(nb_colors)
                    .zip(cuts.iter().map(|cut| cut * stride).chain([chunk]))
                {
                    indices.extend(src[start..end].iter().map(|&v| map[usize::from(v)]));
                    start = end;
                }
            }
        };
        let mut order = Vec::new();
        let mut price = |indices: &[u16], entries: usize| {
            order.extend(order.len() as i32..entries as i32);
            f64::from(estimate_index_plane_cost(
                indices,
                xsize,
                ysize,
                &order[..entries],
                pool,
                scratch,
            )) + ENTRY_BITS * entries as f64
        };
        // The order search scored exactly this image before applying its
        // winning permutation. The band search works in that final order.
        let whole = self.index_cost.map_or_else(
            || price(&self.indices, nb_colors),
            |cost| f64::from(cost) + ENTRY_BITS * nb_colors as f64,
        );
        let mut indices = Vec::new();
        let mut best_indices = Vec::new();
        let mut best_sources = Vec::new();
        let mut best_bits = f64::INFINITY;
        for (vertical, strips) in [(false, &rows), (true, &columns)] {
            // More bands are tried while they pay: twice no better than the
            // axis' best so far ends it.
            let mut least = whole;
            let mut misses = 0;
            for cuts in strips.cuts() {
                let Some((entry, sources)) = strips.entries(&cuts, nb_colors, max_entries) else {
                    break;
                };
                remap(vertical, &cuts, &entry, &mut indices);
                let bits = price(&indices, sources.len());
                if bits < least {
                    least = bits;
                    misses = 0;
                } else {
                    misses += 1;
                }
                if bits < best_bits {
                    best_bits = bits;
                    best_sources = sources;
                    std::mem::swap(&mut indices, &mut best_indices);
                }
                if misses == 2 {
                    break;
                }
            }
        }
        if best_bits >= whole * (1.0 - MIN_GAIN) {
            return None;
        }
        let entries = best_sources.len();
        let mut palette = vec![0i32; self.num_c * entries];
        for c in 0..self.num_c {
            for (to, &from) in best_sources.iter().enumerate() {
                palette[c * entries + to] = self.palette[c * nb_colors + from];
            }
        }
        Some(GlobalPalette {
            palette,
            indices: best_indices,
            nb_colors: entries,
            index_cost: None,
            num_c: self.num_c,
            tentative: false,
            value_order: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A palette of gray levels and the index image `index(x, y)`.
    fn palette_of(
        nb_colors: usize,
        (w, h): (usize, usize),
        index: impl Fn(usize, usize) -> usize,
    ) -> GlobalPalette {
        let mut palette = vec![0i32; 3 * nb_colors];
        for c in 0..3 {
            for i in 0..nb_colors {
                palette[c * nb_colors + i] = i as i32 + c as i32;
            }
        }
        GlobalPalette {
            palette,
            indices: (0..w * h).map(|i| index(i % w, i / w) as u16).collect(),
            nb_colors,
            index_cost: None,
            num_c: 3,
            tentative: false,
            value_order: false,
        }
    }

    /// The colors of the two strata, drawn alternately at irregular runs
    /// from one palette order.
    fn strata(nb_colors: usize) -> [Vec<usize>; 2] {
        let mut sides = [Vec::new(), Vec::new()];
        let mut state = 0x9e37_79b9u32;
        for i in 0..nb_colors {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            sides[(state >> 16) as usize & 1].push(i);
        }
        sides
    }

    fn assert_same_colors(plain: &GlobalPalette, banded: &GlobalPalette) {
        assert_eq!(plain.indices.len(), banded.indices.len());
        for (&a, &b) in plain.indices.iter().zip(&banded.indices) {
            for c in 0..3 {
                assert_eq!(
                    plain.palette[c * plain.nb_colors + usize::from(a)],
                    banded.palette[c * banded.nb_colors + usize::from(b)]
                );
            }
        }
    }

    #[test]
    fn tied_bands_choose_the_earliest_legal_cuts() {
        let mut strips = Strips::new((MAX_BANDS * MIN_STRIPS + 3) * STRIP, 65);
        for i in 0..strips.len() {
            strips.mark(i, 64);
            strips.edges[i] = 1;
        }
        let plans = strips.cuts();
        assert_eq!(plans.len(), MAX_BANDS - 1);
        for (n, cuts) in plans.iter().enumerate() {
            assert!(
                cuts.iter()
                    .copied()
                    .eq((1..=n + 1).map(|i| i * MIN_STRIPS * STRIP))
            );
        }
    }

    #[test]
    fn band_entries_keep_color_order_and_count_shared_colors_twice() {
        let mut strips = Strips::new(9 * STRIP - 1, 129);
        for (strip, color) in [(0, 128), (1, 63), (3, 0), (4, 64), (6, 63), (8, 127)] {
            strips.mark(strip, color);
        }
        let cuts = [4 * STRIP];
        assert!(strips.entries(&cuts, 129, 5).is_none());
        let (map, sources) = strips.entries(&cuts, 129, 6).unwrap();
        assert_eq!(sources, [0, 63, 128, 63, 64, 127]);
        assert_eq!([map[63], map[129 + 63], map[129 + 127]], [1, 3, 5]);
    }

    #[test]
    fn strata_take_contiguous_entries_along_either_axis() {
        let pool = ThreadPool::new_lossless(1);
        let mut scratch = CoderScratch::lossless();
        let nb_colors = 200;
        let [first, second] = strata(nb_colors);
        for vertical in [false, true] {
            let (w, h) = if vertical { (224, 150) } else { (150, 224) };
            let plain = palette_of(nb_colors, (w, h), |x, y| {
                let (along, across) = if vertical { (x, y) } else { (y, x) };
                if along < 112 {
                    first[(across / 3 + along) % first.len()]
                } else {
                    second[(across / 5 + 2 * along) % second.len()]
                }
            });
            let banded = plain.banded(w, h, &pool, &mut scratch).expect("two strata");
            assert_eq!(banded.nb_colors, nb_colors);
            assert_same_colors(&plain, &banded);
            for (i, &index) in banded.indices.iter().enumerate() {
                let along = if vertical { i % w } else { i / w };
                assert_eq!(usize::from(index) < first.len(), along < 112);
            }
        }
    }

    #[test]
    fn colors_shared_by_every_band_keep_the_plain_palette() {
        let pool = ThreadPool::new_lossless(1);
        let mut scratch = CoderScratch::lossless();
        let plain = palette_of(200, (150, 224), |x, y| (x / 3 + y) % 200);
        assert!(plain.banded(150, 224, &pool, &mut scratch).is_none());
        // Too few colors, and a gray plane's levels in value order.
        let few = palette_of(40, (150, 224), |x, y| (x / 3 + y) % 40);
        assert!(few.banded(150, 224, &pool, &mut scratch).is_none());
        let [first, second] = strata(200);
        let mut levels = palette_of(200, (150, 224), |x, y| {
            if y < 112 {
                first[(x / 3 + y) % first.len()]
            } else {
                second[(x / 5 + 2 * y) % second.len()]
            }
        });
        levels.value_order = true;
        assert!(levels.banded(150, 224, &pool, &mut scratch).is_none());
    }
}
