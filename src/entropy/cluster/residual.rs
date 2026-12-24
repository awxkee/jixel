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

use super::{Histogram, histogram_add, histogram_sub, merge_final_ans_clusters};
use crate::entropy::ans::{AnsCostScratch, fast_ans_population_cost_scratch};

const FAMILIES: usize = 192;
const CANDIDATES: usize = 6;

/// Square roots of grouped symbol probabilities. Squared distance between
/// these vectors is proportional to squared Hellinger distance.
#[derive(Clone, Copy)]
pub(crate) struct Shape([i16; 32]);

impl Shape {
    pub(crate) fn new(h: &Histogram, min_symbol: usize) -> Self {
        // Default HybridUint (4,2,0) preserves the peak and both signs up
        // to magnitude seven. Keep the first 24 symbols, then group the
        // tail by magnitude octave. Lengths have their own bin.
        let mut bins = [0u32; 32];
        bins[..24].copy_from_slice(&h.counts[..24]);
        for (bin, counts) in bins[24..30]
            .iter_mut()
            .zip(h.counts[24..48].as_chunks::<4>().0)
        {
            *bin = counts.iter().sum();
        }
        bins[30] = h.counts[48..min_symbol].iter().sum();
        bins[31] = h.counts[min_symbol..].iter().sum();
        let scale = (1 << 28) as f32 / h.total_count.max(1) as f32;
        Self(bins.map(|count| (count as f32 * scale).sqrt() as i16))
    }

    #[inline]
    fn distance(&self, other: &Self) -> i32 {
        // Each nonnegative vector has norm about 2^14, so the sum fits i32.
        self.0
            .iter()
            .zip(other.0)
            .map(|(&a, b)| {
                let d = i32::from(a) - i32::from(b);
                d * d
            })
            .sum()
    }

    /// Estimated loss of sharing a table, in sample units. Give a rare
    /// context less influence than a well-sampled one of the same shape.
    #[inline]
    pub(crate) fn merge_cost(&self, other: &Self, n: u32, m: u32) -> f32 {
        let (n, m) = (n as f32, m as f32);
        self.distance(other) as f32 * (n * m / (n + m)) / (1 << 28) as f32
    }

    // Costs and counts follow moves immediately. Keep the search centers
    // fixed for one pass, discarding any table emptied during that pass.
    fn nearest(
        &self,
        centers: &[Self],
        tables: &[Histogram],
        skip: usize,
    ) -> impl Iterator<Item = usize> {
        let mut list = [(i32::MAX, usize::MAX); CANDIDATES];
        for (id, center) in centers.iter().enumerate() {
            if id == skip || tables[id].total_count == 0 {
                continue;
            }
            let distance = self.distance(center);
            let mut pos = CANDIDATES - 1;
            if distance >= list[pos].0 {
                continue;
            }
            while pos > 0 && distance < list[pos - 1].0 {
                list[pos] = list[pos - 1];
                pos -= 1;
            }
            list[pos] = (distance, id);
        }
        list.into_iter()
            .map(|(_, id)| id)
            .take_while(|&id| id != usize::MAX)
    }
}

/// Learn representatives from the current image. Weight the distance to a
/// seed by n*m/(n+m) so a rare outlier has little leverage on a large table.
fn representatives(
    input: &[Histogram],
    active: &[usize],
    shapes: &[Shape],
    limit: usize,
) -> Vec<Histogram> {
    let mut tables = Vec::with_capacity(limit);
    let mut loss = vec![f32::INFINITY; input.len()];
    let mut seed = *active
        .iter()
        .max_by_key(|&&i| input[i].total_count)
        .unwrap();
    while tables.len() < limit {
        tables.push(input[seed].clone());
        let m = input[seed].total_count as f32;
        let mut next = seed;
        let mut worst = 0.0;
        for &i in active {
            if loss[i] == 0.0 {
                continue;
            }
            let n = input[i].total_count as f32;
            let distance = shapes[i].distance(&shapes[seed]) as f32;
            loss[i] = loss[i].min(distance * (n * m / (n + m)));
            if loss[i] > worst {
                worst = loss[i];
                next = i;
            }
        }
        if worst == 0.0 {
            break;
        }
        seed = next;
    }
    tables
}

fn price(h: &Histogram, scratch: &mut AnsCostScratch) -> f64 {
    if h.total_count == 0 {
        0.0
    } else {
        fast_ans_population_cost_scratch(&h.counts, 1, scratch)
    }
}

/// Initial clustering for large learned lossless trees. Only the shortlist
/// uses grouped counts. Price and emit the original, full-resolution bins.
/// The last input row is the distance context, frozen by reassignment.
pub(crate) fn cluster_residuals(
    histograms: &mut [Histogram],
    context_map: &mut [u8],
    max_clusters: usize,
    min_symbol: usize,
) -> Option<usize> {
    // The generic clusterer is cheap for small trees. Very sharp spikes
    // (e.g. text on a constant background) benefit from its full search.
    const MIN_ROWS: usize = 512;
    if histograms.len() <= MIN_ROWS
        || max_clusters < 2
        || !(48..=crate::entropy::ALPHABET_SIZE).contains(&min_symbol)
    {
        return None;
    }
    let (distance, input) = histograms.split_last().unwrap();
    let mut active = Vec::with_capacity(input.len());
    let mut total = 0u64;
    let mut zeros = 0u64;
    for (i, h) in input.iter().enumerate() {
        if h.total_count != 0 {
            active.push(i);
            total += u64::from(h.total_count);
            zeros += u64::from(h.counts[0]);
        }
    }
    if active.len() < MIN_ROWS || zeros * 8 >= total * 7 {
        return None;
    }

    let describe = |h: &Histogram| Shape::new(h, min_symbol);
    let shapes: Vec<_> = input.iter().map(describe).collect();
    let mut tables = representatives(input, &active, &shapes, FAMILIES.min(max_clusters - 1));
    let k = tables.len();
    let mut scratch = AnsCostScratch::new();
    let mut costs: Vec<_> = tables.iter().map(|h| price(h, &mut scratch)).collect();
    let (distance_id, map) = context_map[..histograms.len()].split_last_mut().unwrap();
    map.fill(0);
    // Assign against representatives, then make one relocation pass against
    // the fitted distributions. Break equal-cost moves in favor of staying.
    for refine in [false, true] {
        let centers: Vec<_> = tables.iter().map(describe).collect();
        for &i in &active {
            let h = &input[i];
            let old = if refine { map[i] as usize } else { usize::MAX };
            let mut best = old;
            let mut best_cost = 0.0;
            let mut without = Histogram::new();
            let mut without_cost = 0.0;
            let mut target = f64::INFINITY;
            if refine {
                without = tables[old].clone();
                histogram_sub(&mut without, h);
                without_cost = price(&without, &mut scratch);
                target = costs[old] - without_cost - 0.01;
            }
            for c in shapes[i].nearest(&centers, &tables, old) {
                let mut merged = tables[c].clone();
                histogram_add(&mut merged, h);
                let cost = price(&merged, &mut scratch);
                let delta = cost - costs[c];
                if delta < target {
                    best = c;
                    best_cost = cost;
                    target = delta;
                }
            }
            if best != old {
                if refine {
                    tables[old] = without;
                    costs[old] = without_cost;
                    histogram_add(&mut tables[best], h);
                    costs[best] = best_cost;
                }
                map[i] = best as u8;
            }
        }
        if !refine {
            tables.fill(Histogram::new());
            for &i in &active {
                histogram_add(&mut tables[map[i] as usize], &input[i]);
            }
            for (h, cost) in tables.iter().zip(&mut costs) {
                *cost = price(h, &mut scratch);
            }
        }
    }

    // Charge the same table overhead as the generic clusterer.
    let mut members = vec![0; k];
    merge_final_ans_clusters(
        &mut tables,
        &mut costs,
        map,
        &mut members,
        false,
        |counts| fast_ans_population_cost_scratch(counts, 1, &mut scratch),
    );
    let mut remap = vec![u8::MAX; k];
    let mut out = Vec::with_capacity(k + 1);
    for (id, h) in map.iter_mut().zip(input) {
        if h.total_count == 0 {
            *id = 0;
            continue;
        }
        let c = *id as usize;
        if remap[c] == u8::MAX {
            remap[c] = out.len() as u8;
            out.push(tables[c].clone());
        }
        *id = remap[c];
    }
    // Even an unused distance context must not freeze a residual family.
    *distance_id = out.len() as u8;
    out.push(distance.clone());
    histograms[..out.len()].clone_from_slice(&out);
    Some(out.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_tables_keep_every_symbol_and_isolate_distances() {
        let mut input = vec![Histogram::new(); 620];
        for (i, h) in input[..619].iter_mut().enumerate() {
            if i % 11 == 0 {
                continue;
            }
            for _ in 0..32 {
                h.add(0);
                h.add(if i % 2 == 0 { 1 } else { 2 });
            }
            h.add((i % 48) as u32);
            h.add(49);
            h.add(88);
        }
        input[619].add(3);
        for budget in [2, 8, 255] {
            let mut tables = input.clone();
            let mut map = vec![u8::MAX; input.len()];
            let used = cluster_residuals(&mut tables, &mut map, budget, 88).unwrap();
            assert!((2..=budget).contains(&used));
            let distance = map[619];
            assert!(!map[..619].contains(&distance));
            if budget > 2 {
                assert_ne!(map[1], map[2]);
            }
            let mut rebuilt = vec![Histogram::new(); used];
            let mut seen = vec![false; used];
            let mut next = 0;
            for (h, id) in input.iter().zip(map) {
                let id = id as usize;
                if !seen[id] {
                    assert_eq!(id, next);
                    next += 1;
                    seen[id] = true;
                }
                histogram_add(&mut rebuilt[id], h);
            }
            assert_eq!(next, used);
            for (expected, actual) in rebuilt.iter().zip(&tables) {
                assert_eq!(expected.total_count, actual.total_count);
                assert_eq!(expected.counts, actual.counts);
            }
        }
    }

    #[test]
    fn residual_fallback_leaves_the_input_intact() {
        for (n, populated, zeros, budget) in [
            (511, 511, 0, 255),
            (600, 450, 0, 255),
            (600, 600, 7, 255),
            (600, 600, 0, 1),
        ] {
            let mut rows = vec![Histogram::new(); n + 1];
            for h in &mut rows[..populated] {
                h.counts[0] = zeros;
                h.counts[1] = 8 - zeros;
                h.total_count = 8;
            }
            let saved = rows.clone();
            let mut map = vec![u8::MAX; n + 1];
            assert_eq!(cluster_residuals(&mut rows, &mut map, budget, 64), None);
            assert!(map.iter().all(|&id| id == u8::MAX));
            for (actual, expected) in rows.iter().zip(saved) {
                assert_eq!(actual.total_count, expected.total_count);
                assert_eq!(actual.counts, expected.counts);
            }
        }
    }
}
