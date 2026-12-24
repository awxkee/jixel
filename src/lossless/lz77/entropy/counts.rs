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

//! Raw distributions used before and after learned-tree clustering.
use super::{
    Histogram, HybridUintConfig, LzTokenSource, ThreadPool, WIDE_TABLE_ENTRIES, lz_tokens,
    lz77_length_encode, uint_encode_with_config,
};
use crate::entropy::{HybridUintSamples, LzSamples};
use std::collections::HashMap;

const DENSE: usize = 256;
const LENGTHS: usize = 48;

pub(super) struct ContextCounts {
    pub(super) values: Vec<Vec<(u32, u32)>>,
    pub(super) lengths: Vec<Vec<(u32, u32)>>,
    parts: Vec<Vec<usize>>,
}

fn nonzero(row: &[u32]) -> Vec<(u32, u32)> {
    row.iter()
        .enumerate()
        .filter(|&(_, &n)| n != 0)
        .map(|(v, &n)| (v as u32, n))
        .collect()
}

// Sampling needs exactly the same contiguous ranges as the initial count,
// including the empty global stream of a frame with group-local data.
fn chunks<R: Send, T: Sync>(
    streams: &[&[T]],
    pool: Option<&ThreadPool>,
    f: impl Fn(usize, &[&[T]]) -> R + Sync,
) -> Vec<R> {
    let Some(pool) = pool.filter(|p| p.num_threads() > 1 && streams.len() > 1) else {
        return vec![f(0, streams)];
    };
    let len = streams.len().div_ceil(pool.num_threads());
    pool.map(streams.len().div_ceil(len), |i| {
        let start = i * len;
        f(i, &streams[start..(start + len).min(streams.len())])
    })
}

impl ContextCounts {
    // Generic callers only need the contexts that can move. For a full
    // rebuild also count distances in the last (frozen) raw context.
    pub(super) fn gather<const REUSE: bool, T: LzTokenSource>(
        streams: &[&[T]],
        contexts: usize,
        pool: Option<&ThreadPool>,
    ) -> Self {
        let chunks = chunks(streams, pool, |_, part| {
            let mut dense = vec![[0u32; DENSE]; contexts];
            let mut lengths = vec![[0u32; LENGTHS]; contexts];
            let mut sparse: HashMap<u64, u32> = HashMap::new();
            for stream in part {
                for tok in lz_tokens(stream) {
                    let context = tok.context as usize;
                    let (context, value) = if tok.is_lz77() {
                        lengths[context][lz77_length_encode(tok.value).0 as usize] += 1;
                        if !REUSE {
                            continue;
                        }
                        (contexts - 1, tok.distance)
                    } else {
                        (context, tok.value)
                    };
                    if (value as usize) < DENSE {
                        dense[context][value as usize] += 1;
                    } else {
                        *sparse
                            .entry((context as u64) << 32 | u64::from(value))
                            .or_default() += 1;
                    }
                }
            }
            // Each token contributes one HybridUint value (literal or
            // distance). Lengths and implicit tails do not advance its phase.
            let mut totals = Vec::new();
            if REUSE {
                totals = dense
                    .iter()
                    .map(|row| row.iter().sum::<u32>() as usize)
                    .collect();
                for (&key, &n) in &sparse {
                    totals[(key >> 32) as usize] += n as usize;
                }
            }
            (dense, lengths, sparse, totals)
        });
        let mut chunks = chunks.into_iter();
        let (mut dense, mut lengths, mut sparse, totals) = chunks.next().unwrap();
        let mut parts = vec![totals];
        for (d, l, s, totals) in chunks {
            parts.push(totals);
            for (a, b) in dense.as_flattened_mut().iter_mut().zip(d.as_flattened()) {
                *a += b;
            }
            for (a, b) in lengths.as_flattened_mut().iter_mut().zip(l.as_flattened()) {
                *a += b;
            }
            for (key, count) in s {
                *sparse.entry(key).or_default() += count;
            }
        }
        let mut values: Vec<_> = dense.iter().map(|row| nonzero(row)).collect();
        drop(dense);
        if !sparse.is_empty() {
            for (key, count) in sparse {
                values[(key >> 32) as usize].push((key as u32, count));
            }
            for row in &mut values {
                let end = row.partition_point(|&(v, _)| v < DENSE as u32);
                row[end..].sort_unstable();
            }
        }
        // Most contexts have no matches. Keep only populated lengths
        // for the repeated projections during configuration search.
        let lengths = lengths.iter().map(|row| nonzero(row)).collect();
        Self {
            values,
            lengths,
            parts,
        }
    }

    // Accumulate a single context into either alphabet. The last context
    // represents copy distances, which are exempt from the literal ceiling
    // even if the cluster also contains ordinary residuals.
    #[inline]
    pub(super) fn project(
        &self,
        context: usize,
        config: HybridUintConfig,
        min: u32,
        counts: &mut [u32],
    ) -> (u64, u32, bool) {
        let (mut raw, mut total, mut valid) = (0u64, 0u32, true);
        for &(length, n) in &self.lengths[context] {
            counts[(min + length) as usize] += n;
            total += n;
        }
        for &(value, n) in &self.values[context] {
            total += n;
            let (symbol, bits, _) = uint_encode_with_config(value, config);
            if symbol < min || context + 1 == self.values.len() {
                counts[symbol as usize] += n;
                raw += u64::from(bits) * u64::from(n);
            } else {
                valid = false;
            }
        }
        (raw, total, valid)
    }

    // Reprojection relies on DEFAULT being a valid fallback for every
    // literal. If it collides with a length, preserve the token-based search
    // which can still choose another configuration before writing.
    pub(super) fn initial(&self, histograms: &mut [Histogram], min: u32) -> bool {
        histograms.fill(Histogram::new());
        for (ctx, h) in histograms.iter_mut().enumerate() {
            let (_, total, valid) =
                self.project(ctx, HybridUintConfig::DEFAULT, min, &mut h.counts);
            if !valid {
                return false;
            }
            h.total_count = total;
        }
        true
    }

    // Offsets per contiguous worker chunk bound scratch by workers ×
    // contexts. Carry the phase through every stream inside the chunk.
    pub(super) fn samples<T: LzTokenSource>(
        &self,
        streams: &[&[T]],
        map: &[u8],
        clusters: usize,
        full_counts: bool,
        pool: Option<&ThreadPool>,
    ) -> (LzSamples, Vec<u32>) {
        let mut maxima = vec![0; clusters];
        for (&id, row) in map.iter().zip(&self.values) {
            if let Some(&(value, _)) = row.last() {
                maxima[id as usize] = maxima[id as usize].max(value);
            }
        }
        let mut running = vec![0; clusters];
        let mut starts = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            starts.push(running.clone());
            for (&id, &count) in map.iter().zip(part) {
                running[id as usize] += count;
            }
        }
        let mut strides = HybridUintSamples::strides_for(&running);
        // A large family can still have very few distinct values. Avoid
        // replaying its streams when even the unmerged sparse lists fit in
        // the usual sample budget. The first DENSE values combine in place.
        if full_counts && strides.iter().any(|&s| s > 1) {
            let mut bounds = vec![DENSE; clusters];
            for (&id, row) in map.iter().zip(&self.values) {
                if strides[id as usize] > 1 {
                    bounds[id as usize] +=
                        row.len() - row.partition_point(|&(v, _)| v < DENSE as u32);
                }
            }
            for (stride, bound) in strides.iter_mut().zip(bounds) {
                if bound <= 65_536 {
                    *stride = 1;
                }
            }
        }
        let dist = map[map.len() - 1] as usize;
        // Fully sampled clusters need no token traversal. For larger
        // ones the chosen ordinals depend on the original stream order.
        let mut dense = vec![[0u32; DENSE]; clusters];
        let mut sparse = vec![Vec::new(); clusters];
        for (&id, row) in map.iter().zip(&self.values) {
            let id = id as usize;
            if strides[id] == 1 {
                for &(v, n) in row {
                    if (v as usize) < DENSE {
                        dense[id][v as usize] += n;
                    } else {
                        sparse[id].push((v, n));
                    }
                }
            }
        }
        if strides.iter().any(|&s| s > 1) {
            // A stride of one is already counted above. Use a countdown
            // longer than the entire input for these clusters.
            let partial = chunks(streams, pool, |i, part| {
                let mut remaining: Vec<_> = starts[i]
                    .iter()
                    .zip(&strides)
                    .map(|(&n, &s)| if s == 1 { usize::MAX } else { (s - n % s) % s })
                    .collect();
                let mut local = vec![[0u32; DENSE]; clusters];
                let mut outliers = Vec::new();
                for stream in part {
                    for t in lz_tokens(stream) {
                        let (id, value) = if t.is_lz77() {
                            (dist, t.distance)
                        } else {
                            (map[t.context as usize] as usize, t.value)
                        };
                        if remaining[id] == 0 {
                            if (value as usize) < DENSE {
                                local[id][value as usize] += 1;
                            } else {
                                outliers.push((id, value));
                            }
                            remaining[id] = strides[id] - 1;
                        } else {
                            remaining[id] -= 1;
                        }
                    }
                }
                (local, outliers)
            });
            for (local, outliers) in partial {
                for (a, b) in dense
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(local.as_flattened())
                {
                    *a += b;
                }
                for (id, v) in outliers {
                    sparse[id].push((v, 1));
                }
            }
        }
        let values = dense
            .iter()
            .zip(sparse)
            .map(|(row, mut high)| {
                let mut out: Vec<_> = nonzero(row);
                if !high.is_empty() {
                    high.sort_unstable();
                    high.dedup_by(|a, b| {
                        if a.0 == b.0 {
                            b.1 += a.1;
                            true
                        } else {
                            false
                        }
                    });
                    out.extend(high);
                }
                out
            })
            .collect();
        (LzSamples::Counts { values, strides }, maxima)
    }

    // Use the accepted mapping (or the original mapping on rollback).
    // A rejected configuration invalidates all contributions to the table,
    // including those of its other member contexts. Reproject at most once.
    pub(super) fn rebuild(
        &self,
        map: &[u8],
        min: u32,
        tails: &[(u32, u32)],
        configs: &mut [HybridUintConfig],
        hist: &mut [Histogram],
        wide: Option<&mut Vec<[u32; WIDE_TABLE_ENTRIES]>>,
    ) {
        let narrow = wide.is_none();
        let mut rows: Vec<&mut [u32]> = if let Some(wide) = wide {
            wide.resize(configs.len(), [0; WIDE_TABLE_ENTRIES]);
            wide.iter_mut().map(|row| row.as_mut_slice()).collect()
        } else {
            hist.iter_mut().map(|h| h.counts.as_mut_slice()).collect()
        };
        loop {
            for row in &mut rows {
                row.fill(0);
            }
            let mut complete = true;
            for (ctx, &id) in map.iter().enumerate() {
                let j = id as usize;
                let (_, _, valid) = self.project(ctx, configs[j], min, rows[j]);
                if !valid {
                    assert_ne!(configs[j], HybridUintConfig::DEFAULT);
                    configs[j] = HybridUintConfig::DEFAULT;
                    complete = false;
                }
            }
            if complete {
                break;
            }
        }
        for &(ctx, n) in tails {
            rows[map[ctx as usize] as usize][0] += n;
        }
        if narrow {
            for h in hist {
                h.total_count = h.counts.iter().sum();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        LzToken, count_wide_histograms, lz_add_histograms, ordered_samples, rebuild_lz_histograms,
    };
    use super::*;

    #[test]
    fn sampled_counts_preserve_ordinals_across_uneven_streams() {
        // Two raw contexts share a stride-three cluster, one cluster is
        // empty and the distance cluster shares a stride of two with literals.
        let mut tokens: Vec<_> = (0..240_031)
            .map(|i| match i % 10 {
                0..=5 => LzToken::pixel(i % 2, i % 43),
                6 => LzToken::pixel(1, 500 + i % 21),
                7 => LzToken::lz77(0, i % 800, 150 + i % 173),
                _ => LzToken::pixel(2, i % 300),
            })
            .collect();

        tokens[1] = LzToken::pixel(0, 2_000);
        let streams = [
            &tokens[..0],
            &tokens[..1],
            &tokens[1..67201],
            &tokens[67201..67201],
            &tokens[67201..195007],
            &tokens[195007..],
        ];
        let map = [0, 0, 1, 1, 1];
        let mut expected = vec![Vec::new(); 3];
        for &t in &tokens {
            let (j, v) = if t.is_lz77() {
                (1, t.distance)
            } else {
                (map[t.context as usize] as usize, t.value)
            };
            expected[j].push(v);
        }
        let count: Vec<_> = expected.iter().map(Vec::len).collect();
        let stride = HybridUintSamples::strides_for(&count);
        let max: Vec<_> = expected
            .iter()
            .map(|v| v.iter().max().copied().unwrap_or_default())
            .collect();
        for (row, &s) in expected.iter_mut().zip(&stride) {
            *row = row.iter().step_by(s).copied().collect();
            row.sort_unstable();
        }
        let four = ThreadPool::new_lossless(4);
        for pool in [None, Some(&four)] {
            let raw = ContextCounts::gather::<true, _>(&streams, map.len(), pool);
            let (samples, maxima) = raw.samples(&streams, &map, 3, false, pool);
            assert_eq!(maxima, max);
            let (ordered, _) = ordered_samples(&streams, pool, &map, 3);
            check_search(&ordered, &samples, &maxima, pool);
            let LzSamples::Counts { values, strides } = samples else {
                unreachable!()
            };
            assert_eq!(strides, stride);
            for (row, e) in values.iter().zip(&expected) {
                let actual: Vec<_> = row
                    .iter()
                    .flat_map(|&(v, n)| std::iter::repeat_n(v, n as usize))
                    .collect();
                assert_eq!(actual, *e);
            }
        }
    }

    fn check_search(
        ordered: &LzSamples,
        counted: &LzSamples,
        maxima: &[u32],
        pool: Option<&ThreadPool>,
    ) {
        let incumbent = ordered.select(false, 64, pool);
        assert_eq!(counted.select(false, 64, pool), incumbent);
        let price = |samples: &LzSamples| {
            let mut scratch = crate::coder_scratch::CoderScratch::lossless();
            (
                samples.select_free::<128, 2>(&incumbent, maxima, [64, 84], pool, &mut scratch),
                samples.select_free::<256, 1>(&incumbent, maxima, [192], pool, &mut scratch),
            )
        };
        assert_eq!(price(ordered), price(counted));
    }

    #[test]
    fn full_families_skip_replay_but_bound_sparse_work() {
        let mut tokens = vec![LzToken::pixel(0, 0); 70_001];
        tokens[1] = LzToken::pixel(1, 513);
        tokens[3] = LzToken::pixel(0, 513);
        let map = [0, 0, 1, 2];
        let mut streams = vec![tokens.as_slice()];
        let raw = ContextCounts::gather::<true, _>(&streams, map.len(), None);
        let (LzSamples::Counts { values, strides }, _) =
            raw.samples::<LzToken>(&[], &map, 3, true, None)
        else {
            unreachable!()
        };
        assert_eq!(strides, [1, 1, 1]);
        assert_eq!(values[0], [(0, 69_999), (513, 2)]);

        let high: Vec<_> = (0..70_001).map(|v| LzToken::pixel(2, v + 256)).collect();
        streams.push(&high);
        let raw = ContextCounts::gather::<true, _>(&streams, map.len(), None);
        let (LzSamples::Counts { values, strides }, max) =
            raw.samples(&streams, &map, 3, true, None)
        else {
            unreachable!()
        };
        assert_eq!(strides, [1, 2, 1]);
        assert_eq!(max, [513, 70_256, 0]);
        assert_eq!(values[0], [(0, 69_999), (513, 2)]);
        assert_eq!(values[1].len(), 35_001);
        assert_eq!(values[1][1], (258, 1));
    }

    #[test]
    fn fully_sampled_clusters_need_no_token_reread() {
        let tokens: Vec<_> = (0..8000)
            .map(|i| match i % 4 {
                0 => LzToken::lz77(2, 40, 300 + i % 23),
                1 => LzToken::pixel(0, 1000 + i % 31),
                2 => LzToken::pixel(1, 1000 + i % 31),
                _ => LzToken::pixel(2, i % 47),
            })
            .collect();
        let streams = [tokens.as_slice()];
        let map = [0, 0, 1, 2];
        let raw = ContextCounts::gather::<true, _>(&streams, map.len(), None);
        let (ordered, maxima) = ordered_samples(&streams, None, &map, 3);
        let (counted, actual) = raw.samples::<LzToken>(&[], &map, 3, false, None);
        assert_eq!(actual, maxima);
        check_search(&ordered, &counted, &maxima, None);
    }

    #[test]
    fn initial_default_collision_disables_reuse_only_for_literals() {
        let mut histograms = vec![Histogram::new(); 2];
        for (token, expected) in [
            (LzToken::pixel(0, 65_535), true),
            (LzToken::pixel(0, 65_536), false),
            (LzToken::lz77(0, 12, 65_536), true),
        ] {
            let raw = ContextCounts::gather::<true, _>(&[&[token]], 2, None);
            assert_eq!(raw.initial(&mut histograms, 64), expected);
            assert!(raw.initial(&mut histograms, 84));
        }
    }

    #[test]
    fn projected_histograms_match_token_recounts() {
        let tokens = [
            LzToken::pixel(0, 31),
            LzToken::lz77(0, 20, 150),
            LzToken::pixel(1, 5),
            LzToken::pixel(2, 32768),
            LzToken::pixel(3, 2),
            LzToken::lz77(1, 900, 301),
            LzToken::pixel(0, 261),
        ];
        let streams = [&tokens[..3], &tokens[3..]];
        let map = [0, 1, 1, 2, 1];
        let tails = [(3, 7)];
        let good = HybridUintConfig {
            split_exponent: 3,
            msb_in_token: 1,
            lsb_in_token: 1,
        };
        let bad = HybridUintConfig {
            split_exponent: 6,
            msb_in_token: 4,
            lsb_in_token: 0,
        };
        let pool = ThreadPool::new_lossless(2);
        let raw = ContextCounts::gather::<true, _>(&streams, map.len(), Some(&pool));
        let check = |a: &[Histogram], b: &[Histogram]| {
            for (a, b) in a.iter().zip(b) {
                assert_eq!(a.total_count, b.total_count);
                assert_eq!(a.counts, b.counts);
            }
        };
        for min in [64, 84, 88, 192] {
            let mut a = vec![Histogram::new(); map.len()];
            let mut b = a.clone();
            if min < 128 {
                lz_add_histograms(tokens, &mut a, min, 4);
                assert!(raw.initial(&mut b, min));
                check(&a, &b);
            }
            let mut x = [good, bad, HybridUintConfig::DEFAULT];
            let mut y = x;
            a.truncate(3);
            b.truncate(3);
            if min == 192 {
                let expected = count_wide_histograms(&streams, &map, min, &tails, None, &mut x);
                let mut wide = Vec::new();
                raw.rebuild(&map, min, &tails, &mut y, &mut b, Some(&mut wide));
                assert_eq!(expected, wide);
            } else {
                rebuild_lz_histograms(&streams, &map, min, &tails, None, &mut x, &mut a, true);
                raw.rebuild(&map, min, &tails, &mut y, &mut b, None);
                check(&a, &b);
            }
            assert_eq!(x, y);
        }
    }
}
