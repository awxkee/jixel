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
//! Share prefix tables between sampled RGB8 gradient contexts. Only the
//! initial search sees grouped symbols. Price and write the full alphabet.
use super::{Histogram, LITERALS, MIN_SYMBOL, build_huffman_codes};
use crate::entropy::{HuffmanNode, ResidualShape, histogram_add};
use std::cmp::Reverse;
use std::ops::Range;

// A row run of 8..256 encodes lengths 4..252.
pub(super) const RUNS: Range<usize> = MIN_SYMBOL as usize + 4..MIN_SYMBOL as usize + 20;
pub(super) const LIMIT: usize = 64;

pub(super) fn add_prior(hist: &mut [Histogram]) {
    // Sampling can miss any symbol, including all the samples in an edge
    // group. Give each reachable symbol 1/8 sample per table, once pooled.
    for h in hist {
        prior(h, LITERALS);
    }
}

pub(super) fn prior(h: &mut Histogram, literals: usize) {
    for v in &mut h.counts[..literals] {
        *v = *v * 8 + 1;
    }
    for v in &mut h.counts[RUNS] {
        *v = *v * 8 + 1;
    }
    h.total_count = h.counts.iter().sum();
}

// Train on one histogram per static band or one per candidate bucket,
// never on both. They describe the same sampled symbols.
pub(super) fn fit<'a>(
    hist: impl Iterator<Item = &'a Histogram>,
    threshold: f32,
) -> (Vec<u8>, Vec<Histogram>) {
    let mut order: Vec<_> = hist.enumerate().collect();
    let mut map = vec![LIMIT as u8; order.len()];
    order.retain(|(_, h)| h.total_count != 0);
    order.sort_by_key(|(_, h)| Reverse(h.total_count));
    let mut tables: Vec<Histogram> = Vec::with_capacity(LIMIT.min(order.len()));
    let mut centers: Vec<ResidualShape> = Vec::with_capacity(tables.capacity());
    let describe = |h: &Histogram| ResidualShape::new(h, MIN_SYMBOL as usize);
    for (i, h) in order {
        let shape = describe(h);
        let mut best = 0;
        let mut loss = f32::INFINITY;
        for (j, center) in centers.iter().enumerate() {
            let cost = shape.merge_cost(center, h.total_count, tables[j].total_count);
            if cost < loss {
                best = j;
                loss = cost;
            }
        }
        if loss > threshold && tables.len() < LIMIT {
            map[i] = tables.len() as u8;
            tables.push(h.clone());
            centers.push(shape);
        } else {
            map[i] = best as u8;
            histogram_add(&mut tables[best], h);
            centers[best] = describe(&tables[best]);
        }
    }

    (map, tables)
}

pub(super) fn pool(hist: &mut Vec<Histogram>) -> Vec<u8> {
    let (map, tables) = fit(hist.iter(), 14.0);
    compact(hist, map, &tables)
}

pub(super) fn compact(
    hist: &mut Vec<Histogram>,
    mut map: Vec<u8>,
    tables: &[Histogram],
) -> Vec<u8> {
    // Number used tables in leaf order. Unsampled leaves share a neutral
    // prior-only table and the caller appends the separate distance code.
    hist.clear();
    let mut remap = [u8::MAX; LIMIT + 1];
    for id in &mut map {
        let j = usize::from(*id);
        if remap[j] == u8::MAX {
            remap[j] = hist.len() as u8;
            hist.push(if j == LIMIT {
                Histogram::new()
            } else {
                tables[j].clone()
            });
        }
        *id = remap[j];
    }
    map
}

// Fast samples four times as many rows as Fastest. Use a higher threshold
// before refining the choices with actual Huffman lengths. Transposing the
// codes lets one nonzero count update the prices for every family at once.
pub(super) struct Prices {
    depths: Vec<[u32; LIMIT]>,
    pub(super) count: usize,
}

impl Prices {
    pub(super) fn new<'a>(
        hist: impl Iterator<Item = &'a Histogram>,
        scratch: &mut Vec<HuffmanNode>,
    ) -> Self {
        let (_, mut tables) = fit(hist, 20.0);
        add_prior(&mut tables);
        let codes = build_huffman_codes(&tables, scratch);
        Self::from_depths(codes.iter().map(|c| c.depths.as_slice()))
    }

    pub(super) fn from_depths<'a>(codes: impl ExactSizeIterator<Item = &'a [u8]>) -> Self {
        let count = codes.len();
        let mut depths = vec![[0; LIMIT]; RUNS.end];
        for (j, code) in codes.enumerate() {
            for (row, &depth) in depths.iter_mut().zip(code) {
                row[j] = u32::from(depth);
            }
        }
        Self { depths, count }
    }

    // A band of 128×128 groups contains at most 2048 samples per group.
    // Even a 2^30 pixel frame padded on both axes fits in 2^18 groups.
    // At 256 bands and 15 bits per symbol the dot products fit in u32.
    // A Fastest grid cell covers at most one plane sampled every 32
    // rows. Even at 16 bits per sample this fits for MAX_POOLED_PIXELS.
    pub(super) fn bits(&self, h: &Histogram) -> [u32; LIMIT] {
        let mut costs = [0; LIMIT];
        if h.total_count != 0 {
            for (&n, depths) in h.counts.iter().zip(&self.depths) {
                if n != 0 {
                    for (cost, &depth) in costs.iter_mut().zip(depths) {
                        *cost += n * depth;
                    }
                }
            }
        }
        costs
    }

    pub(super) fn best(&self, h: &Histogram) -> (u32, u8) {
        if h.total_count == 0 {
            return (0, LIMIT as u8);
        }
        self.bits(h)[..self.count]
            .iter()
            .enumerate()
            .map(|(i, &bits)| (bits, i as u8))
            .min()
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assign(hist: &mut Vec<Histogram>, refine: bool) -> Vec<u8> {
        if !refine {
            return pool(hist);
        }
        let prices = Prices::new(hist.iter(), &mut Vec::new());
        let mut tables = vec![Histogram::new(); prices.count];
        let mut map = Vec::new();
        for h in hist.iter() {
            let (_, id) = prices.best(h);
            map.push(id);
            if h.total_count != 0 {
                histogram_add(&mut tables[id as usize], h);
            }
        }
        compact(hist, map, &tables)
    }

    #[test]
    fn unsampled_leaves_share_a_prior_and_every_symbol_is_writable() {
        for refine in [false, true] {
            let mut h = vec![Histogram::new(); 5];
            for (index, symbol, count) in [(1, 0, 100), (2, 39, 200), (4, 0, 300)] {
                h[index].counts[symbol] = count;
                h[index].total_count = count;
            }
            let map = assign(&mut h, refine);
            assert_eq!(map, [0, 1, 2, 0, 1]);
            assert_eq!(h.len(), 3);
            add_prior(&mut h);
            assert_eq!(h[0].total_count, 56);
            assert_eq!(h[1].counts[0], 400 * 8 + 1);
            assert_eq!(h[2].counts[39], 200 * 8 + 1);
            for code in build_huffman_codes(&h, &mut Vec::new()) {
                for x in 0..=1020 {
                    assert_ne!(code.depths[crate::entropy::uint_encode(x).0 as usize], 0);
                }
                for n in 4..=252 {
                    let s = MIN_SYMBOL + crate::lossless::lz77::lz77_length_encode(n).0;
                    assert_ne!(code.depths[s as usize], 0);
                }
            }
        }
    }

    #[test]
    fn many_contexts_keep_all_literal_and_run_counts() {
        let mut input = vec![Histogram::new(); 800];
        for (i, h) in input.iter_mut().enumerate().skip(1) {
            h.counts[i % 24] = 512;
            h.counts[24 + (i / 24) % 16] = 256;
            h.counts[RUNS.start + i % RUNS.len()] = 32;
            h.total_count = 800;
        }
        for refine in [false, true] {
            let mut tables = input.clone();
            let map = assign(&mut tables, refine);
            assert_eq!(map.len(), input.len());
            assert!(tables.len() <= LIMIT + 1);
            if !refine {
                assert_eq!(tables.len(), LIMIT + 1);
            }
            let mut expected = vec![Histogram::new(); tables.len()];
            for (h, &id) in input.iter().zip(&map) {
                histogram_add(&mut expected[usize::from(id)], h);
            }
            for (a, b) in tables.iter().zip(&expected) {
                assert_eq!(a.total_count, b.total_count);
                assert_eq!(a.counts, b.counts);
            }
        }
    }
}
