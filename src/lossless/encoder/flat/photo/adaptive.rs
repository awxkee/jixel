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
//! Use the unclamped gradient (property 9) only where a conditional
//! model most reduces the estimated cost of the residuals. The decoder
//! can prune all other group/plane combinations to a single leaf.
use super::families::{self, LIMIT, Prices};
use super::{Choice, FlatCoder, Histogram, Mode, RESIDUAL_BITS, Sample, pack_signed, rows, scan};
use crate::entropy::{HuffmanNode, histogram_add};

// Thresholds for the first plane and the two usually signed planes.
const FIRST: [i32; BUCKETS - 1] = [
    -16, -4, -1, 0, 1, 3, 7, 15, 23, 31, 47, 63, 79, 95, 111, 127, 143, 159, 175, 191, 207, 223,
    231, 239, 247, 251, 253, 254, 255, 259, 271,
];
const CHROMA: [i32; BUCKETS - 1] = [
    -129, -97, -65, -49, -33, -25, -17, -13, -9, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12,
    16, 24, 32, 48, 64, 96, 128, 192,
];
const fn lut(cuts: [i32; BUCKETS - 1]) -> [u32; 1536] {
    let mut lut = [0; 1536];
    let mut i = 0;
    let mut j = 0;
    while i < lut.len() {
        if j < cuts.len() && i as i32 - 768 > cuts[j] {
            j += 1;
        }
        lut[i] = (j as u32) << RESIDUAL_BITS;
        i += 1;
    }
    lut
}
static FIRST_TABLE: [u32; 1536] = lut(FIRST);
static CHROMA_TABLE: [u32; 1536] = lut(CHROMA);

pub(super) fn cuts(c: usize) -> &'static [i32; BUCKETS - 1] {
    if c == 0 { &FIRST } else { &CHROMA }
}

// Each of W, N and NW is in [-255, 255]. A bias of 768 covers their
// unclamped sum and difference, even on the signed color planes.
fn table(c: usize) -> &'static [u32; 1536] {
    if c == 0 { &FIRST_TABLE } else { &CHROMA_TABLE }
}

pub(super) fn gradient_row(cur: &[i32], north: Option<&[i32]>, dst: &mut [u32], c: usize) {
    let lut = table(c);
    let cx = |i: i32| lut[(768 + i) as usize];
    let Some(north) = north else {
        dst[0] = cx(0) | pack_signed(cur[0]);
        for (d, &[w, x]) in dst[1..].iter_mut().zip(cur.array_windows::<2>()) {
            *d = cx(w) | pack_signed(x - w)
        }
        return;
    };
    dst[0] = cx(north[0]) | pack_signed(cur[0] - north[0]);
    for ((d, &[w, x]), &[nw, n]) in dst[1..]
        .iter_mut()
        .zip(cur.array_windows::<2>())
        .zip(north.array_windows::<2>())
    {
        let s = w + n - nw;
        *d = cx(s) | pack_signed(x - s.clamp(w.min(n), w.max(n)));
    }
}

// Screen bands with coarse magnitude bins and pairs of gradient buckets.
// Only the shortlist needs separate row histograms for all 32 buckets.
type Counts = [u32; 10];
fn cost(hist: &Counts) -> f64 {
    let n = hist.iter().sum::<u32>();
    if n < 2 {
        return 0.0;
    }
    let phi = |n: u32| n as f64 * (n as f64).log2();
    // Correct the downward bias of the sampled entropy by roughly
    // (occupied bins - 1) / (2 ln 2) bits.
    let mut v = phi(n) - 0.72;
    for &a in hist {
        if a > 0 {
            v += 0.72 - phi(a)
        }
    }
    v
}

pub(super) const BUCKETS: usize = 32;

pub(super) fn select(
    flat: &FlatCoder,
    span: usize,
    hist: &mut Vec<Histogram>,
    pool: &super::ThreadPool,
    scratch: &mut Vec<HuffmanNode>,
) -> (Vec<Choice>, Vec<u8>) {
    let size = hist.len() / 3;
    let grid = flat.grid;
    let stride = flat.frame.xsize;
    let groups = |index: usize| {
        let start = index % size * span;
        start..(start + span).min(grid.num_groups())
    };
    let mut options: Vec<_> = pool
        .map(hist.len(), |index| {
            let c = index / size;
            let plane = flat.planes.plane_data(c);
            let lut = table(c);
            let mut common = Counts::default();
            let mut split = [Counts::default(); BUCKETS / 2];
            let mut n = 0;
            let mut pixels = 0;
            for i in groups(index) {
                let (x, y, w, h) = grid.rect(i);
                pixels += w * h;
                // Estimate the conditional distribution with one row in 32.
                for base in (0..h).step_by(32) {
                    let dy = base + 1 + (i * 13 + base / 32 * 7) % 31;
                    if dy >= h {
                        continue;
                    }
                    let at = (y + dy) * stride + x;
                    let north = &plane[at - stride..][..w];
                    let cur = &plane[at..][..w];
                    for (&[west, value], &[nw, north]) in
                        cur.array_windows::<2>().zip(north.array_windows::<2>())
                    {
                        let raw = west + north - nw;
                        let r = pack_signed(value - raw.clamp(west.min(north), west.max(north)));
                        let sym = (32 - r.leading_zeros()).min(9) as usize;
                        common[sym] += 1;
                        let bucket = lut[(raw + 768) as usize] >> (RESIDUAL_BITS + 1);
                        split[bucket as usize][sym] += 1;
                        n += 1;
                    }
                }
            }
            if n < 128 {
                return None;
            }
            // Rank by estimated bits saved per sample after charging a
            // small allowance for the additional tree and map entries.
            let gain = (cost(&common) - split.iter().map(cost).sum::<f64>()) / n as f64
                - (split.len() * 16) as f64 / pixels as f64;
            (gain > 0.02).then_some((gain, index, pixels))
        })
        .into_iter()
        .flatten()
        .collect();

    // Refit twice the allowed area using exactly the same rows, HybridUint
    // symbols and run decisions as the static samples. The sum of a band's
    // buckets is its static histogram, so raw extra bits cancel in the price.
    let mut budget = 3 * stride * flat.frame.ysize / 20;
    let mut shortlist = 2 * budget;
    options.sort_by(|a, b| b.0.total_cmp(&a.0));
    options.retain(|&(_, _, pixels)| {
        if pixels > shortlist {
            return false;
        }
        shortlist -= pixels;
        true
    });
    let splits = pool.map(options.len(), |i| {
        let index = options[i].1;
        let mut buckets = vec![Histogram::new(); BUCKETS];
        let mut sample = Sample::<false>(&mut buckets);
        for group in groups(index) {
            rows(
                flat,
                grid,
                group,
                index / size,
                Mode::Property9,
                true,
                |buf| scan(buf, &mut sample),
            );
        }
        buckets
    });

    // Keep training order independent of scheduling and the preliminary rank.
    let mut training: Vec<_> = hist.iter().map(std::slice::from_ref).collect();
    for (&(_, index, _), buckets) in options.iter().zip(&splits) {
        training[index] = buckets;
    }
    let prices = Prices::new(training.into_iter().flatten(), scratch);
    let common: Vec<_> = hist.iter().map(|h| prices.best(h)).collect();
    let plans = pool.map(options.len(), |i| plan(&splits[i], &prices));

    // Charge edge groups by actual area. Avoid spending the decoder's 5%
    // budget on marginal splits (under 0.02 bits per pixel at 1/8 sampling).
    let mut ranked = Vec::with_capacity(options.len());
    for (i, &(_, index, pixels)) in options.iter().enumerate() {
        let saved = common[index].0.saturating_sub(plans[i].0);
        let gain = f64::from(saved) * 8.0 / pixels as f64;
        if gain > 0.02 {
            ranked.push((gain, i));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut winners = vec![None; hist.len()];
    for (_, i) in ranked {
        let (_, index, pixels) = options[i];
        if pixels <= budget {
            winners[index] = Some(i);
            budget -= pixels;
        }
    }

    // Refit only on winning counts. Each sampled symbol contributes once.
    let mut tables = vec![Histogram::new(); prices.count];
    let mut choices = Vec::with_capacity(hist.len());
    let mut map = Vec::with_capacity(hist.len());
    for (index, h) in hist.iter().enumerate() {
        let base = map.len();
        let mode = if let Some(i) = winners[index] {
            for (bucket, &id) in splits[i].iter().zip(&plans[i].1) {
                histogram_add(&mut tables[id as usize], bucket);
            }
            map.extend_from_slice(&plans[i].1);
            Mode::Property9
        } else {
            let id = common[index].1;
            if h.total_count != 0 {
                histogram_add(&mut tables[id as usize], h);
            }
            map.push(id);
            Mode::Static
        };
        choices.push(Choice { mode, base });
    }
    (choices, families::compact(hist, map, &tables))
}

// Find the cheapest contiguous ranges of property 9 for this band. Each
// additional boundary costs seven sampled bits for tree and map overhead
// and sampling uncertainty. Continuing the same family wins ties.
fn plan(buckets: &[Histogram], prices: &Prices) -> (u32, [u8; BUCKETS]) {
    const SWITCH: u32 = 7;
    let mut previous = [[0u8; LIMIT]; BUCKETS];
    let mut costs = [0; LIMIT];
    let mut best = (0, 0);
    for (h, links) in buckets.iter().zip(&mut previous) {
        let bits = prices.bits(h);
        let mut next = (u32::MAX, 0);
        for j in 0..prices.count {
            let (prior, from) = if costs[j] <= best.0 + SWITCH {
                (costs[j], j as u8)
            } else {
                (best.0 + SWITCH, best.1)
            };
            links[j] = from;
            costs[j] = prior + bits[j];
            next = next.min((costs[j], j as u8));
        }
        best = next;
    }
    let mut ids = [0; BUCKETS];
    let mut id = best.1;
    for (dest, links) in ids.iter_mut().zip(&previous).rev() {
        *dest = id;
        id = links[id as usize];
    }
    (best.0, ids)
}

#[cfg(test)]
mod tests {
    use super::super::RESIDUAL_MASK;
    use super::*;

    #[test]
    fn penalized_splits_match_exhaustive_family_assignments() {
        // Distinct literal and run families, with unsampled gaps and one
        // weak outlier that would require two extra boundaries to isolate.
        let mut training = [Histogram::new(), Histogram::new()];
        let run = super::super::MIN_SYMBOL as usize + 4;
        for (h, symbol) in training.iter_mut().zip([0, run]) {
            h.counts[symbol] = 2000;
            h.total_count = 2000;
        }
        let prices = Prices::new(training.iter(), &mut Vec::new());
        assert_eq!(prices.count, 2);
        let mut buckets = vec![Histogram::new(); BUCKETS];
        for (i, symbol, n) in [
            (0, 0, 80),
            (1, run, 1),
            (2, 0, 80),
            (4, run, 120),
            (5, 0, 90),
        ] {
            buckets[i].counts[symbol] = n;
            buckets[i].total_count = n;
        }
        let score = |ids: &[u8]| {
            let payload: u32 = buckets
                .iter()
                .zip(ids)
                .map(|(h, &id)| prices.bits(h)[id as usize])
                .sum();
            payload + 7 * ids.windows(2).filter(|w| w[0] != w[1]).count() as u32
        };
        let expected = (0u32..64)
            .map(|mask| {
                let ids: [u8; 6] = std::array::from_fn(|i| ((mask >> i) & 1) as u8);
                score(&ids)
            })
            .min()
            .unwrap();
        let (cost, ids) = plan(&buckets, &prices);
        assert_eq!(cost, expected);
        assert_eq!(score(&ids), expected);
        assert_eq!(ids[0], ids[1]);
        assert_ne!(ids[2], ids[4]);
        assert!(ids[5..].iter().all(|&id| id == ids[5]));
    }

    #[test]
    fn unclamped_context_and_clamped_residual_agree_at_group_edges() {
        for c in 0..3 {
            let bucket = |x| cuts(c).partition_point(|&v| x > v) as u32;
            for x in -765..=765 {
                assert_eq!(table(c)[(768 + x) as usize] >> RESIDUAL_BITS, bucket(x));
            }
            let mut dst = [0; 2];
            gradient_row(&[255, -255], None, &mut dst, c);
            assert_eq!(dst[0] >> RESIDUAL_BITS, bucket(0));
            assert_eq!(dst[1] >> RESIDUAL_BITS, bucket(255));
            for sign in [-1, 1] {
                let v = sign * 255;
                gradient_row(&[v, -v], Some(&[-v, v]), &mut dst, c);
                assert_eq!(dst[0] >> RESIDUAL_BITS, bucket(-v));
                assert_eq!(dst[1] >> RESIDUAL_BITS, bucket(3 * v));
                assert_eq!(dst[1] & RESIDUAL_MASK, pack_signed(-2 * v));
            }
        }
    }
}
