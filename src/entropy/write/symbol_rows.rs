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

//! Final coded AC only. The integer classifier retains every bit used to
//! select a symbol or determine its extra-bit count under the candidate set.
//! Original ordered tokens still supply the raw bits and rANS states.
use super::*;

// All candidate splits are at most 6. Above 63, every candidate needs
// only the exponent, the next two high bits and the low bit. The middle
// bits go to the raw payload and never affect the symbol or its width.
const BINS: usize = 64 + (32 - 6) * 8;

#[inline]
fn bin(value: u32) -> usize {
    if value < 64 {
        return value as usize;
    }
    let e = 31 - value.leading_zeros();
    let top = (value >> (e - 2)) & 3;
    (64 + 8 * (e - 6) + 2 * top + (value & 1)) as usize
}

fn representative(b: usize) -> u32 {
    if b < 64 {
        return b as u32;
    }
    let e = 6 + (b - 64) / 8;
    ((4 + ((b as u32 >> 1) & 3)) << (e - 2)) | (b as u32 & 1)
}

// Small residuals directly indexed, with overflow rows only for those
// contexts where the cut is exceeded. No retained (context,value) pairs.
struct Population {
    head: Vec<[u32; 16]>,
    tail: Vec<Option<Box<[u32; BINS - 16]>>>,
}

impl Population {
    fn count(streams: &[TokenSlice<'_>], n: usize) -> Self {
        let mut head = vec![[0u32; 16]; n];
        let mut tail: Vec<Option<Box<[u32; BINS - 16]>>> = vec![None; n];
        for stream in streams {
            stream.iter().for_each(|t| {
                let i = t.context as usize;
                if t.value < 16 {
                    head[i][t.value as usize] += 1;
                } else {
                    tail[i].get_or_insert_with(|| Box::new([0; BINS - 16]))[bin(t.value) - 16] += 1;
                }
            });
        }
        Self { head, tail }
    }
}

pub(super) struct SymbolRows {
    offsets: Vec<usize>,
    bins: Vec<(usize, u32)>,
}

impl SymbolRows {
    fn count(
        streams: &[TokenSlice<'_>],
        n: usize,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Self {
        let population = if let Some(parts) = parallel_token_parts(streams, Some(pool))
            .filter(|_| streams.iter().map(|s| s.len()).sum::<usize>() >= 512 * 1024)
        {
            let lanes = pool.num_threads().min(4);
            let chunk = parts.len().div_ceil(lanes);
            let mut partial = pool
                .steal_map(scratch, parts.len().div_ceil(chunk), |i, _| {
                    let group = &parts[i * chunk..((i + 1) * chunk).min(parts.len())];
                    let sub: Vec<_> = group.iter().flatten().copied().collect();
                    Population::count(&sub, n)
                })
                .into_iter();
            let mut sum = partial.next().unwrap();
            for local in partial {
                for (target, add) in sum.head.iter_mut().zip(local.head) {
                    for j in 0..16 {
                        target[j] += add[j];
                    }
                }
                for (target, add) in sum.tail.iter_mut().zip(local.tail) {
                    if let Some(add) = add {
                        if let Some(row) = target {
                            for j in 0..BINS - 16 {
                                row[j] += add[j];
                            }
                        } else {
                            *target = Some(add);
                        }
                    }
                }
            }
            sum
        } else {
            Population::count(streams, n)
        };
        let mut offsets = Vec::with_capacity(n + 1);
        let mut bins = Vec::with_capacity(n);
        for (head, tail) in population.head.iter().zip(&population.tail) {
            offsets.push(bins.len());
            for (b, &count) in head.iter().enumerate() {
                if count != 0 {
                    bins.push((b, count));
                }
            }
            if let Some(tail) = tail {
                for (b, &count) in tail.iter().enumerate() {
                    if count != 0 {
                        bins.push((b + 16, count));
                    }
                }
            }
        }
        offsets.push(bins.len());
        Self { offsets, bins }
    }

    fn rows(&self) -> impl Iterator<Item = &[(usize, u32)]> {
        self.offsets.windows(2).map(|w| &self.bins[w[0]..w[1]])
    }

    pub(super) fn projected(&self, config: HybridUintConfig) -> ContextRows {
        let table: [usize; BINS] = core::array::from_fn(|b| {
            (uint_encode_with_config(representative(b), config).0 as usize).min(ALPHABET_SIZE - 1)
        });
        let mut offsets = Vec::with_capacity(self.offsets.len());
        let mut counts = Vec::with_capacity(self.bins.len());
        for row in self.rows() {
            let offset = counts.len();
            offsets.push(offset);
            if row.is_empty() {
                continue;
            }
            let width = row.iter().map(|&(b, _)| table[b] + 1).max().unwrap();
            counts.resize(offset + width, 0);
            for &(b, c) in row {
                counts[offset + table[b]] += c;
            }
        }
        offsets.push(counts.len());
        ContextRows { offsets, counts }
    }

    fn cluster_rows(&self, map: &[u8], n: usize) -> Vec<[u32; BINS]> {
        let mut clusters = vec![[0; BINS]; n];
        for (row, &cl) in self.rows().zip(map) {
            let counts = &mut clusters[cl as usize];
            for &(b, c) in row {
                counts[b] += c;
            }
        }
        clusters
    }

    fn project_into(&self, contexts: &mut [Histogram], map: &[u8], configs: &[HybridUintConfig]) {
        for (i, (row, h)) in self.rows().zip(contexts).enumerate() {
            if row.is_empty() {
                continue;
            }
            let cfg = configs[map[i] as usize];
            if cfg == HybridUintConfig::DEFAULT {
                continue;
            }
            h.counts.fill(0);
            for &(b, c) in row {
                let sym = uint_encode_with_config(representative(b), cfg).0 as usize;
                h.counts[sym] += c;
            }
        }
    }
}

type Projection = (HybridUintConfig, [(usize, u32); BINS]);

fn configurations() -> &'static [Projection] {
    static CONFIGS: std::sync::OnceLock<Vec<Projection>> = std::sync::OnceLock::new();
    CONFIGS.get_or_init(|| {
        let mut configs = HYBRID_CANDIDATES.to_vec();
        for split_exponent in 0..=6 {
            for msb_in_token in 0..=2 {
                for lsb_in_token in 0..=1 {
                    if msb_in_token + lsb_in_token <= split_exponent {
                        let cfg = HybridUintConfig {
                            split_exponent,
                            msb_in_token,
                            lsb_in_token,
                        };
                        if !configs.contains(&cfg) {
                            configs.push(cfg);
                        }
                    }
                }
            }
        }
        configs
            .into_iter()
            .map(|cfg| {
                (
                    cfg,
                    core::array::from_fn(|b| {
                        let (sym, nbits, _) = uint_encode_with_config(representative(b), cfg);
                        (sym as usize, nbits)
                    }),
                )
            })
            .collect()
    })
}

fn select_standard(
    row: &[u32; BINS],
    scratch: &mut HybridAnsSelectorScratch,
    ratio: f64,
) -> HybridUintConfig {
    scratch.reset();
    let total = row.iter().map(|&v| v as u64).sum();
    if total == 0 {
        return HybridUintConfig::DEFAULT;
    }
    scratch.totals.fill(total);
    for (b, &n) in row.iter().enumerate() {
        if n == 0 {
            continue;
        }
        for (i, (_, projection)) in configurations()[..NUM_HYBRID_CANDIDATES].iter().enumerate() {
            let (sym, bits) = projection[b];
            if sym >= ALPHABET_SIZE {
                scratch.valid[i] = false;
            } else {
                scratch.counts[i][sym] += n;
                scratch.extra_bits[i] += u64::from(bits) * u64::from(n);
            }
        }
    }
    select_hybrid_from_counts(1, ratio, scratch)
}

// Search more integer configurations on each cluster's final population.
// Screen by a fast cost and retain the incumbent's actual stored table.
// Since the map stays fixed this only adds serialized config, table,
// normalized model cost, and the exact count of uncompressed payload bits.
fn refine_final_configs(
    code: &mut OwnedEntropyCode,
    rows: &SymbolRows,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) {
    if code.use_prefix_code {
        return;
    }
    let clusters = rows.cluster_rows(&code.context_map, code.hybrid_uint_configs.len());
    let picks = pool.steal_map(scratch, clusters.len(), |i, _| {
        let occupied: Vec<_> = clusters[i]
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, n)| n != 0)
            .collect();
        let incumbent = code.hybrid_uint_configs[i];
        let score = |h: &Histogram, table: &AnsHistogram, extra: u64, cfg| {
            super::super::ans::ans_data_bits(&h.counts, &table.freqs)
                + super::super::ans::ans_table_bits(table)
                + extra as f64
                + hybrid_uint_config_bits(cfg, 3) as f64
        };
        let mut best = f64::INFINITY;
        let mut candidate = None;
        let mut lowest = f64::INFINITY;
        'config: for &(cfg, ref table) in configurations() {
            let mut hist = Histogram::new();
            let mut extra = 0u64;
            for &(b, n) in &occupied {
                let (s, bits) = table[b];
                if s >= ALPHABET_SIZE {
                    continue 'config;
                }
                hist.counts[s] += n;
                hist.total_count += n;
                extra += u64::from(n) * u64::from(bits);
            }
            if cfg == incumbent {
                best = score(&hist, &code.ans_histograms[i], extra, cfg);
            } else {
                let proxy = hybrid_ans_candidate_cost(&hist.counts, extra, 1, cfg, true);
                if proxy < lowest {
                    lowest = proxy;
                    candidate = Some((cfg, hist, extra));
                }
            }
        }
        let (cfg, h, extra) = candidate?;
        let base = optimize_ans_histogram(&h.counts);
        let table = refine_ans_histogram_precision(&h.counts, &base).unwrap_or(base);
        let bits = score(&h, &table, extra, cfg);
        (bits < best - 0.01).then_some((cfg, h, table))
    });
    for (i, pick) in picks.into_iter().enumerate() {
        if let Some((cfg, h, table)) = pick {
            code.hybrid_uint_configs[i] = cfg;
            code.ans_symbols[i] = build_symbol_info(
                &table.freqs,
                &mut code.ans_reverse_maps
                    [i * ANS_TAB_SIZE as usize..(i + 1) * ANS_TAB_SIZE as usize],
            );
            code.ans_histograms[i] = table;
            normalize_counts_into(
                &h.counts,
                &mut code.ans_pricing_freqs[i * ALPHABET_SIZE..(i + 1) * ALPHABET_SIZE],
            );
            code.prefix_codes[i] = build_huffman_code(&h, &mut scratch.huffman_pool);
        }
    }
}

// Cluster the default-symbol histograms, then project each cluster into
// the chosen HybridUint model. Both populations come from the same rows,
// so this needs neither a sample pass nor a coefficient-stream recount.
fn clustered_ans_rows(
    rows: &SymbolRows,
    contexts: &[Histogram],
    streams: &[TokenSlice<'_>],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    iters: usize,
    ratio: f64,
) -> Option<(OwnedEntropyCode, Vec<Histogram>)> {
    let nonempty = contexts.iter().filter(|h| h.total_count != 0);
    let mut hist: Vec<_> = nonempty.cloned().collect();
    if hist.len() <= 1 {
        return None;
    }
    let mut assignment = vec![0u8; hist.len()];
    let n = super::super::cluster::cluster_histograms_ans(
        &mut hist,
        &mut assignment,
        Some(pool),
        true,
        super::super::cluster::CLUSTERS_LIMIT,
        iters,
    );
    hist.truncate(n);
    let mut map = vec![0; contexts.len()];
    for ((i, _), cl) in contexts
        .iter()
        .enumerate()
        .filter(|(_, h)| h.total_count != 0)
        .zip(assignment)
    {
        map[i] = cl;
    }
    let mut configs = Vec::with_capacity(n);
    let mut selector = HybridAnsSelectorScratch::default();
    for (h, row) in hist.iter_mut().zip(rows.cluster_rows(&map, n)) {
        let config = select_standard(&row, &mut selector, ratio);
        let index = HYBRID_CANDIDATES.iter().position(|&c| c == config).unwrap();
        h.counts = selector.counts[index];
        h.total_count = h.counts.iter().sum();
        configs.push(config);
    }
    let mut code =
        entropy_code_from_histograms(&hist, map, configs, contexts.len(), false, pool, scratch);
    fill_unused_contexts(&mut code, streams, scratch, Some(contexts));
    Some((code, hist))
}

/// Final AC reuses the same population for the prefix/ANS comparison,
/// map smoothing and per-cluster integer config selection. The caller
/// limits the bundle to u32::MAX tokens so every reduction fits.
pub(crate) fn finalize_hybrid_ac(
    streams: &[TokenSlice<'_>],
    n: usize,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    refinement: AnsRefinement,
    seed: Option<&OwnedEntropyCode>,
) -> OwnedEntropyCode {
    let rows = SymbolRows::count(streams, n, pool, scratch);
    let mut contexts = vec![Histogram::new(); n];
    for (row, h) in rows.rows().zip(&mut contexts) {
        for &(b, c) in row {
            h.counts[uint_encode(representative(b)).0 as usize] += c;
            h.total_count += c;
        }
    }
    let (iters, ratio) = match refinement {
        AnsRefinement::Slow => (6, 1.0),
        AnsRefinement::Fast { recluster: true } => (2, 0.995),
        _ => (0, 0.995),
    };
    let other = if iters != 0 {
        clustered_ans_rows(&rows, &contexts, streams, pool, scratch, iters, ratio)
    } else {
        None
    };
    // Slow may have already compared two block-context plans. Reuse the
    // winning map in that case, but choose integer models on the full rows.
    let (map, mut clustered) = if let Some(seed) = seed {
        (
            seed.context_map.clone(),
            vec![Histogram::new(); seed.hybrid_uint_configs.len()],
        )
    } else {
        let mut map = Vec::new();
        let clustered = super::super::cluster::cluster_histograms_with_pool(
            matches!(refinement, AnsRefinement::Fast { recluster: false })
                && streams.iter().map(|s| s.len() as u64).sum::<u64>() >= 16_384,
            &contexts,
            &mut map,
            &mut scratch.huffman_pool,
            false,
            super::super::cluster::CLUSTERS_LIMIT,
            Some(pool),
        );
        (map, clustered)
    };
    let mut configs = vec![HybridUintConfig::DEFAULT; clustered.len()];
    {
        let population = rows.cluster_rows(&map, clustered.len());
        let mut selector = HybridAnsSelectorScratch::default();
        for (cfg, row) in configs.iter_mut().zip(&population) {
            *cfg = select_standard(row, &mut selector, ratio);
        }
        rows.project_into(&mut contexts, &map, &configs);
        clustered.fill(Histogram::new());
        for (&cl, h) in map.iter().zip(&contexts) {
            if h.total_count == 0 {
                continue;
            }
            let dst = &mut clustered[cl as usize];
            dst.total_count += h.total_count;
            for (v, &a) in dst.counts.iter_mut().zip(&h.counts) {
                *v += a;
            }
        }
    }
    let prefix = entropy_code_from_histograms(&clustered, map, configs, n, true, pool, scratch);
    let depths: Vec<_> = prefix.prefix_codes.iter().map(|c| c.depths).collect();
    let selected: Vec<_> = clustered
        .iter()
        .map(|h| optimize_ans_histogram(&h.counts))
        .collect();
    let mut code = if choose_use_prefix_code(&clustered, &selected, &depths) {
        prefix
    } else {
        let ans = build_ans_storage_from_selected(&clustered, selected, Some(pool));
        let mut code = OwnedEntropyCode {
            context_map: prefix.context_map.clone(),
            prefix_codes: prefix.prefix_codes.clone(),
            hybrid_uint_configs: prefix.hybrid_uint_configs.clone(),
            orig_context_map: None,
            orig_num_contexts: n,
            use_prefix_code: false,
            ans_histograms: ans.histograms,
            ans_pricing_freqs: ans.pricing_freqs,
            ans_symbols: ans.symbols,
            ans_reverse_maps: ans.reverse_maps,
        };
        let mut counts = refine_counted_clusters(
            &mut code,
            streams,
            &contexts,
            clustered.clone(),
            pool,
            scratch,
        );
        if let Some((alternative, hist)) = other {
            let bits = coded_bits(
                &alternative,
                streams,
                &mut scratch.huffman_pool,
                Some(pool),
                &hist,
            );
            if bits
                < coded_bits(
                    &code,
                    streams,
                    &mut scratch.huffman_pool,
                    Some(pool),
                    &counts,
                )
            {
                code = alternative;
                counts = hist;
            }
        }
        refine_counted_precision(&mut code, &counts, pool, scratch);
        let prefix_bits = coded_bits(
            &prefix,
            streams,
            &mut scratch.huffman_pool,
            Some(pool),
            &clustered,
        );
        let ans_bits = coded_bits(
            &code,
            streams,
            &mut scratch.huffman_pool,
            Some(pool),
            &counts,
        );
        if prefix_bits < ans_bits { prefix } else { code }
    };
    smooth_context_map_with_counts(&mut code, streams, pool, scratch, None, Some(&rows));
    refine_final_configs(&mut code, &rows, pool, scratch);
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projections_preserve_symbols_and_extra_lengths() {
        assert_eq!(configurations().len(), 33);
        let mut seed = 1u32;
        for v in (0..1 << 18)
            .chain((0..200_000).map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed
            }))
            .chain([u32::MAX, 1 << 31])
        {
            for (cfg, table) in configurations() {
                let (s, bits, _) = uint_encode_with_config(v, *cfg);
                assert_eq!(table[bin(v)], (s as usize, bits));
            }
        }
    }

    #[test]
    fn wide_and_sparse_streams_keep_every_symbol_representable() {
        // Empty pass, inactive contexts and a single populated symbol.
        let serial = ThreadPool::new(1);
        let mut scratch = CoderScratch::default();
        let empty = TokenSlice::Wide(&[]);
        let code = finalize_hybrid_ac(
            &[empty],
            13,
            &serial,
            &mut scratch,
            AnsRefinement::Slow,
            None,
        );
        assert_eq!(code.context_map.len(), 13);
        let one = [Token::new(12, u32::MAX)];
        let code = finalize_hybrid_ac(
            &[TokenSlice::Wide(&one)],
            13,
            &serial,
            &mut scratch,
            AnsRefinement::Slow,
            None,
        );
        let cl = code.context_map[12] as usize;
        assert!(
            uint_encode_with_config(u32::MAX, code.hybrid_uint_configs[cl]).0
                < ALPHABET_SIZE as u32
        );

        // Cross the parallel threshold. Most values are tiny, with a wide
        // value at the end of one heavily populated context and another
        // context containing every bin. The sparse contexts have gaps.
        let mut tokens = vec![Token::new(2, 0); (512 << 10) + 37];
        for (i, t) in tokens.iter_mut().enumerate() {
            if i % 7 == 1 {
                *t = Token::new(8, ((i / 7) % 15) as u32);
            }
            if i % 11 == 3 {
                *t = Token::new(6, ((i / 11) % 64) as u32);
            }
        }
        for (b, t) in tokens[..BINS].iter_mut().enumerate() {
            *t = Token::new(11, representative(b));
        }
        *tokens.last_mut().unwrap() = Token::new(2, u32::MAX);
        let streams = [
            TokenSlice::Wide(&tokens[..65_537]),
            empty,
            TokenSlice::Wide(&tokens[65_537..]),
        ];
        let parallel = ThreadPool::new(4);
        let a = SymbolRows::count(&streams, 13, &serial, &mut scratch);
        let b = SymbolRows::count(&streams, 13, &parallel, &mut scratch);
        assert_eq!(a.bins, b.bins);
        assert_eq!(a.offsets, b.offsets);
        for &(cfg, _) in configurations() {
            let projected = a.projected(cfg);
            let mut raw = [[0u32; ALPHABET_SIZE]; 13];
            for t in &tokens {
                let s = (uint_encode_with_config(t.value, cfg).0 as usize).min(ALPHABET_SIZE - 1);
                raw[t.context as usize][s] += 1;
            }
            for (ctx, counts) in raw.iter().enumerate() {
                let width = counts.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
                assert_eq!(projected.row(ctx), &counts[..width]);
            }
        }
        for refinement in [
            AnsRefinement::Fast { recluster: false },
            AnsRefinement::Fast { recluster: true },
            AnsRefinement::Slow,
        ] {
            let mut serial_header = BitWriter::new();
            for pool in [&serial, &parallel] {
                let code = finalize_hybrid_ac(&streams, 13, pool, &mut scratch, refinement, None);
                for t in &tokens {
                    let cl = code.context_map[t.context as usize] as usize;
                    let s =
                        uint_encode_with_config(t.value, code.hybrid_uint_configs[cl]).0 as usize;
                    assert!(s < ALPHABET_SIZE);
                    if code.use_prefix_code {
                        let prefix = &code.prefix_codes[cl];
                        assert!(prefix.single_symbol || prefix.depths[s] != 0);
                    } else {
                        assert!(code.ans_histograms[cl].freqs[s] > 0);
                    }
                }
                let mut header = BitWriter::new();
                write_entropy_code(&code.as_ref(), &mut scratch.huffman_pool, &mut header);
                if pool.num_threads() == 1 {
                    serial_header = header;
                } else {
                    assert_eq!(header.bits_written(), serial_header.bits_written());
                }
            }
        }
    }
}
