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

use super::ans::{
    ANS_TAB_SIZE, AnsEncSymbolInfo, AnsHistogram, PreparedAnsCode, WIDE_TABLE_ENTRIES,
    build_symbol_info, build_symbol_info_wide, choose_use_prefix_code, encode_histogram,
    fast_ans_population_cost, normalize_counts_into, optimize_ans_histogram,
    refine_ans_histogram_precision,
};
use super::cluster::cluster_histograms;
use super::entropy_code::{EntropyCode, OwnedEntropyCode};
use super::histogram::Histogram;
use super::huffman_tree::{HuffmanNode, create_huffman_tree};
use super::prefix_code::{ALPHABET_SIZE, PrefixCode, convert_bit_depths_to_symbols};
use super::token::{HybridUintConfig, Token, uint_encode, uint_encode_with_config};
use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::entropy::{TokenSlice, f_log2};
use crate::lz77_ac::{LZ77_MIN_LENGTH, LZ77_MIN_SYMBOL, lz77_length_encode};
use crate::shared_sort::SharedSort;
use crate::thread_pool::ThreadPool;

mod symbol_rows;
pub(crate) use symbol_rows::finalize_hybrid_ac;

pub(crate) const ANS_ENABLED: bool = true;

#[allow(unused)]
pub(crate) const ANS_LOG_ALPHA_SIZE: u32 = 7;

/// `log_alpha_size` of a wide lossless code (`WIDE_TABLE_ENTRIES` symbols).
pub(crate) const WIDE_LOG_ALPHA_SIZE: u32 = 8;

/// Bits of a configuration's split exponent, `ceil_log2(log_alpha_size + 1)`:
/// 3 for the usual ANS code, 4 for a wide one.
fn uint_config_split_width(log_alpha: u32) -> usize {
    if log_alpha == WIDE_LOG_ALPHA_SIZE {
        4
    } else {
        3
    }
}

/// ANS fields accumulated while building an entropy code. The prefix-only
/// default owns no table storage.
struct AnsCodeStorage {
    use_prefix_code: bool,
    histograms: Vec<AnsHistogram>,
    pricing_freqs: Vec<u16>,
    symbols: Vec<Vec<AnsEncSymbolInfo>>,
    reverse_maps: Vec<u16>,
}

impl Default for AnsCodeStorage {
    fn default() -> Self {
        Self {
            use_prefix_code: true,
            histograms: Vec::new(),
            pricing_freqs: Vec::new(),
            symbols: Vec::new(),
            reverse_maps: Vec::new(),
        }
    }
}

/// Hot-path token writer. Matches libjxl-tiny's inline WriteToken.
#[inline]
pub(crate) fn write_token(t: Token, code: &EntropyCode, w: &mut BitWriter) {
    let cluster = code.context_map[t.context as usize] as usize;
    let (tok, nbits, bits) = uint_encode_with_config(t.value, code.hybrid_uint_configs[cluster]);
    let pc = &code.prefix_codes[cluster];
    if pc.single_symbol {
        // Single-symbol prefix code: the codeword is zero-length (JXL encodes
        // such a context with no bits, and the decoder reads the symbol without
        // consuming any). Emit only the extra-bits payload.
        w.write(nbits as usize, bits as u64);
        return;
    }
    let d = pc.depths[tok as usize] as usize;
    let data = (pc.bits[tok as usize] as u64) | ((bits as u64) << d);
    w.write(d + nbits as usize, data);
}

static HYBRID_CANDIDATES: [HybridUintConfig; 12] = [
    HybridUintConfig {
        split_exponent: 0,
        msb_in_token: 0,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 1,
        msb_in_token: 0,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 2,
        msb_in_token: 0,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 3,
        msb_in_token: 0,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 1,
        lsb_in_token: 0,
    },
    HybridUintConfig::DEFAULT,
    HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 1,
        lsb_in_token: 1,
    },
    HybridUintConfig {
        split_exponent: 5,
        msb_in_token: 0,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 5,
        msb_in_token: 1,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 5,
        msb_in_token: 2,
        lsb_in_token: 0,
    },
    HybridUintConfig {
        split_exponent: 6,
        msb_in_token: 1,
        lsb_in_token: 0,
    },
];

const NUM_HYBRID_CANDIDATES: usize = HYBRID_CANDIDATES.len();
const DEFAULT_HYBRID_INDEX: usize = 6;

/// Values below this bound symbolize through a per-candidate table. Every
/// candidate keeps such values inside the 128-symbol alphabet.
const HYBRID_SMALL_VALUES: usize = 256;

/// `[candidate][value] = (symbol, extra bits)` for small values.
fn hybrid_small_value_table() -> &'static [[[u8; 2]; HYBRID_SMALL_VALUES]; NUM_HYBRID_CANDIDATES] {
    static TABLE: std::sync::OnceLock<
        Box<[[[u8; 2]; HYBRID_SMALL_VALUES]; NUM_HYBRID_CANDIDATES]>,
    > = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        Box::new(core::array::from_fn(|candidate| {
            core::array::from_fn(|value| {
                let (symbol, nbits, _) =
                    uint_encode_with_config(value as u32, HYBRID_CANDIDATES[candidate]);
                debug_assert!((symbol as usize) < ALPHABET_SIZE);
                [symbol as u8, nbits as u8]
            })
        }))
    })
}

/// Symbolize the sampled values under every candidate in one pass. A
/// candidate whose alphabet overflows is invalid; its partial counts are
/// never priced.
fn count_hybrid_frequencies(
    values: impl Iterator<Item = (u32, u32)>,
    scratch: &mut HybridAnsSelectorScratch,
) {
    let table = hybrid_small_value_table();
    let mut total = 0u64;
    // Small values (nearly all of them) are histogrammed once and folded
    // into every candidate afterwards: integer counts, so the same totals
    // as symbolizing each value under each candidate.
    let mut small = [0u32; HYBRID_SMALL_VALUES];
    for (value, n) in values {
        total += u64::from(n);
        if (value as usize) < HYBRID_SMALL_VALUES {
            small[value as usize] += n;
        } else {
            for (candidate, ((counts, extra_bits), valid)) in HYBRID_CANDIDATES.iter().zip(
                scratch
                    .counts
                    .iter_mut()
                    .zip(&mut scratch.extra_bits)
                    .zip(&mut scratch.valid),
            ) {
                let (symbol, nbits, _) = uint_encode_with_config(value, *candidate);
                if symbol as usize >= ALPHABET_SIZE {
                    *valid = false;
                } else {
                    counts[symbol as usize] += n;
                    *extra_bits += u64::from(nbits) * u64::from(n);
                }
            }
        }
    }
    for (candidate, (counts, extra_bits)) in table
        .iter()
        .zip(scratch.counts.iter_mut().zip(&mut scratch.extra_bits))
    {
        for (&[symbol, nbits], &n) in candidate.iter().zip(&small) {
            if n != 0 {
                counts[symbol as usize] += n;
                *extra_bits += u64::from(nbits) * u64::from(n);
            }
        }
    }
    scratch.totals.fill(total);
}

struct HybridAnsSelectorScratch {
    counts: Box<[[u32; ALPHABET_SIZE]]>,
    extra_bits: [u64; NUM_HYBRID_CANDIDATES],
    totals: [u64; NUM_HYBRID_CANDIDATES],
    valid: [bool; NUM_HYBRID_CANDIDATES],
    proxy_costs: [f64; NUM_HYBRID_CANDIDATES],
}

impl Default for HybridAnsSelectorScratch {
    fn default() -> Self {
        Self {
            counts: vec![[0; ALPHABET_SIZE]; NUM_HYBRID_CANDIDATES].into_boxed_slice(),
            extra_bits: [0; NUM_HYBRID_CANDIDATES],
            totals: [0; NUM_HYBRID_CANDIDATES],
            valid: [true; NUM_HYBRID_CANDIDATES],
            proxy_costs: [f64::INFINITY; NUM_HYBRID_CANDIDATES],
        }
    }
}

impl HybridAnsSelectorScratch {
    fn reset(&mut self) {
        for counts in &mut self.counts {
            counts.fill(0);
        }
        self.extra_bits.fill(0);
        self.totals.fill(0);
        self.valid.fill(true);
        self.proxy_costs.fill(f64::INFINITY);
    }
}

fn select_hybrid_config_ans_sampled(
    values: &[u32],
    sample_stride: usize,
    stride: usize,
    acceptance_ratio: f64,
    scratch: &mut HybridAnsSelectorScratch,
) -> HybridUintConfig {
    if values.is_empty() {
        return HybridUintConfig::DEFAULT;
    }
    scratch.reset();
    count_hybrid_frequencies(
        values.iter().step_by(sample_stride).map(|&v| (v, 1)),
        scratch,
    );
    select_hybrid_from_counts(stride, acceptance_ratio, scratch)
}

fn select_hybrid_from_counts(
    stride: usize,
    acceptance_ratio: f64,
    scratch: &mut HybridAnsSelectorScratch,
) -> HybridUintConfig {
    for (candidate_index, &config) in HYBRID_CANDIDATES.iter().enumerate() {
        if !scratch.valid[candidate_index] || scratch.totals[candidate_index] == 0 {
            continue;
        }
        let total = scratch.totals[candidate_index];
        let mut proxy_cost = scratch.extra_bits[candidate_index] as f64;
        let mut used = 0usize;
        for &count in &scratch.counts[candidate_index] {
            if count != 0 {
                used += 1;
                proxy_cost += count as f64 * f_log2(total as f64 / count as f64);
            }
        }
        scratch.proxy_costs[candidate_index] = proxy_cost * stride as f64
            + (8 * used + 15) as f64
            + hybrid_uint_config_bits(config, 3) as f64;
    }

    // Shannon cost only nominates the strongest non-default finalist. The
    // winner and the preset's acceptance margin below use actual normalized
    // ANS data and exact table bits for both finalist and default.
    let proxy_best = (0..NUM_HYBRID_CANDIDATES)
        .filter(|&i| i != DEFAULT_HYBRID_INDEX && scratch.valid[i])
        .min_by(|&a, &b| {
            scratch.proxy_costs[a]
                .total_cmp(&scratch.proxy_costs[b])
                .then_with(|| a.cmp(&b))
        })
        .unwrap_or(DEFAULT_HYBRID_INDEX);
    if proxy_best == DEFAULT_HYBRID_INDEX {
        return HybridUintConfig::DEFAULT;
    }

    let mut best = HybridUintConfig::DEFAULT;
    let mut best_cost = f64::INFINITY;
    let mut default_cost = f64::INFINITY;
    for candidate_index in [DEFAULT_HYBRID_INDEX, proxy_best] {
        if !scratch.valid[candidate_index] {
            continue;
        }
        let config = HYBRID_CANDIDATES[candidate_index];
        let counts = &scratch.counts[candidate_index];
        let extra = scratch.extra_bits[candidate_index];
        let cost = hybrid_ans_candidate_cost(counts, extra, stride, config, true);
        if candidate_index == DEFAULT_HYBRID_INDEX {
            default_cost = cost;
        }
        if cost < best_cost {
            best_cost = cost;
            best = config;
        }
    }
    if best_cost >= default_cost * acceptance_ratio {
        HybridUintConfig::DEFAULT
    } else {
        best
    }
}

/// Retains exactly the old per-cluster sampling ordinals, bounded to 65536
/// values per cluster. The original stride still scales the estimated cost.
pub(crate) struct HybridUintSamples {
    values: Vec<Vec<u32>>,
    strides: Vec<usize>,
    remaining: Vec<usize>,
}

impl HybridUintSamples {
    pub(crate) fn new(counts: &[usize]) -> Self {
        let strides: Vec<_> = counts.iter().map(|&n| n.div_ceil(65_536).max(1)).collect();
        let values = counts
            .iter()
            .zip(&strides)
            .map(|(&n, &stride)| Vec::with_capacity(n.div_ceil(stride)))
            .collect();
        Self {
            values,
            strides,
            remaining: vec![0; counts.len()],
        }
    }

    /// Samples gathered elsewhere with the same per-cluster ordinal rule
    /// (`ordinal % stride == 0`), e.g. by several streams in parallel.
    pub(crate) fn from_parts(values: Vec<Vec<u32>>, strides: Vec<usize>) -> Self {
        let remaining = vec![0; values.len()];
        Self {
            values,
            strides,
            remaining,
        }
    }

    pub(crate) fn strides_for(counts: &[usize]) -> Vec<usize> {
        counts.iter().map(|&n| n.div_ceil(65_536).max(1)).collect()
    }

    #[inline]
    pub(crate) fn push(&mut self, cluster: usize, value: u32) {
        if self.remaining[cluster] == 0 {
            self.values[cluster].push(value);
            self.remaining[cluster] = self.strides[cluster] - 1;
        } else {
            self.remaining[cluster] -= 1;
        }
    }

    pub(crate) fn select(&self) -> Vec<HybridUintConfig> {
        self.select_with_acceptance(0.995)
    }

    /// ExtraSlow: compare every candidate with the same fully searched
    /// tables used by the final writer, including the integer-config header.
    /// The ordinary selector's incumbent participates in this search too.
    pub(crate) fn select_exhaustive(&self, min_symbol: u32) -> Vec<HybridUintConfig> {
        let mut scratch = HybridAnsSelectorScratch::default();
        self.values
            .iter()
            .zip(&self.strides)
            .map(|(values, &stride)| {
                select_exhaustive_config(values, stride, min_symbol, &mut scratch)
            })
            .collect()
    }

    pub(crate) fn select_exhaustive_with_pool(
        &self,
        min_symbol: u32,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Vec<HybridUintConfig> {
        let n = self.values.len();
        if n < 4 || pool.num_threads() <= 1 {
            return self.select_exhaustive(min_symbol);
        }
        let chunk = n.div_ceil(pool.num_threads() * 4);
        pool.steal_map(scratch, n.div_ceil(chunk), |part, _| {
            let begin = part * chunk;
            let end = (begin + chunk).min(n);
            let mut selector = HybridAnsSelectorScratch::default();
            (begin..end)
                .map(|i| {
                    select_exhaustive_config(
                        &self.values[i],
                        self.strides[i],
                        min_symbol,
                        &mut selector,
                    )
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    }

    /// Search the remaining legal integer configurations on a bounded probe.
    /// Four proxy finalists and the incumbent receive the full table search;
    /// the caller then verifies the complete bundle on the original tokens.
    fn select_expanded_with_pool(
        &self,
        incumbents: &[HybridUintConfig],
        maxima: &[u32],
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Vec<HybridUintConfig> {
        pool.steal_map(scratch, self.values.len(), |i, _| {
            select_expanded_config(&self.values[i], self.strides[i], incumbents[i], maxima[i])
        })
    }

    fn select_with_acceptance(&self, acceptance_ratio: f64) -> Vec<HybridUintConfig> {
        let mut scratch = HybridAnsSelectorScratch::default();
        self.values
            .iter()
            .zip(&self.strides)
            .map(|(values, &stride)| {
                select_hybrid_config_ans_sampled(values, 1, stride, acceptance_ratio, &mut scratch)
            })
            .collect()
    }

    pub(crate) fn select_with_pool(
        &self,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
        acceptance_ratio: f64,
    ) -> Vec<HybridUintConfig> {
        let n = self.values.len();
        if n == 0 {
            return Vec::new();
        }
        let chunk = n.div_ceil(pool.num_threads() * 4);
        pool.steal_map(scratch, n.div_ceil(chunk), |part, _| {
            let begin = part * chunk;
            let end = (begin + chunk).min(n);
            let mut selector = HybridAnsSelectorScratch::default();
            (begin..end)
                .map(|i| {
                    select_hybrid_config_ans_sampled(
                        &self.values[i],
                        1,
                        self.strides[i],
                        acceptance_ratio,
                        &mut selector,
                    )
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    }
}

/// LZ streams with reusable residual statistics can keep sampled values
/// as frequencies for both the initial and the free configuration search.
pub(crate) enum LzSamples {
    Tokens(HybridUintSamples),
    Counts {
        values: Vec<Vec<(u32, u32)>>,
        strides: Vec<usize>,
    },
}

impl LzSamples {
    pub(crate) fn select(
        &self,
        thorough: bool,
        min_symbol: u32,
        pool: Option<&ThreadPool>,
    ) -> Vec<HybridUintConfig> {
        let (values, strides) = match self {
            Self::Tokens(samples) => {
                return match (thorough, pool) {
                    (true, Some(p)) => samples.select_exhaustive_with_pool(
                        min_symbol,
                        p,
                        &mut CoderScratch::lossless(),
                    ),
                    (true, None) => samples.select_exhaustive(min_symbol),
                    (false, Some(p)) => {
                        samples.select_with_pool(p, &mut CoderScratch::lossless(), 0.995)
                    }
                    (false, None) => samples.select(),
                };
            }
            Self::Counts { values, strides } => (values, strides),
        };
        debug_assert!(!thorough);
        let chunk = values
            .len()
            .div_ceil(pool.map_or(1, ThreadPool::num_threads) * 4)
            .max(1);
        let pick = |part: usize| {
            let mut scratch = HybridAnsSelectorScratch::default();
            let begin = part * chunk;
            (begin..(begin + chunk).min(values.len()))
                .map(|i| {
                    if values[i].is_empty() {
                        return HybridUintConfig::DEFAULT;
                    }
                    scratch.reset();
                    count_hybrid_frequencies(values[i].iter().copied(), &mut scratch);
                    select_hybrid_from_counts(strides[i], 0.995, &mut scratch)
                })
                .collect::<Vec<_>>()
        };
        let parts = values.len().div_ceil(chunk);
        match pool {
            Some(p) => p.map(parts, pick).into_iter().flatten().collect(),
            None => (0..parts).flat_map(pick).collect(),
        }
    }

    /// Search each literal limit on the same alphabet, with a separate
    /// summed cost per limit. The maxima cover even the unsampled tokens.
    pub(crate) fn select_free<const N: usize, const LIMITS: usize>(
        &self,
        incumbents: &[HybridUintConfig],
        maxima: &[u32],
        limits: [u32; LIMITS],
        pool: Option<&ThreadPool>,
        scratch: &mut CoderScratch,
    ) -> [(Vec<HybridUintConfig>, f64); LIMITS] {
        let one = |i: usize| match self {
            Self::Tokens(samples) => select_free_config::<N, LIMITS>(
                &samples.values[i],
                samples.strides[i],
                incumbents[i],
                maxima[i],
                limits,
            ),
            Self::Counts { values, strides } => {
                if values[i].is_empty() {
                    [(incumbents[i], 0.0); LIMITS]
                } else {
                    select_free_config_counted_of::<N, LIMITS>(
                        &values[i],
                        strides[i],
                        incumbents[i],
                        maxima[i],
                        limits,
                    )
                }
            }
        };
        let picked: Vec<_> = match pool {
            Some(pool) if pool.num_threads() > 1 && incumbents.len() >= 4 => {
                pool.steal_map(scratch, incumbents.len(), |i, _| one(i))
            }
            _ => (0..incumbents.len()).map(one).collect(),
        };
        std::array::from_fn(|i| {
            let bits = picked.iter().map(|row| row[i].1).sum();
            (picked.iter().map(|row| row[i].0).collect(), bits)
        })
    }
}

fn select_exhaustive_config(
    values: &[u32],
    stride: usize,
    min_symbol: u32,
    scratch: &mut HybridAnsSelectorScratch,
) -> HybridUintConfig {
    if values.is_empty() {
        return HybridUintConfig::DEFAULT;
    }
    let incumbent = select_hybrid_config_ans_sampled(values, 1, stride, 0.995, scratch);
    let cost = |i: usize| {
        let counts: [u32; ALPHABET_SIZE] =
            std::array::from_fn(|symbol| scratch.counts[i][symbol].saturating_mul(stride as u32));
        let base = optimize_ans_histogram(&counts);
        let table = refine_ans_histogram_precision(&counts, &base).unwrap_or(base);
        super::ans::ans_data_bits(&counts, &table.freqs)
            + super::ans::ans_table_bits(&table)
            + (scratch.extra_bits[i] as f64 * stride as f64)
            + hybrid_uint_config_bits(HYBRID_CANDIDATES[i], 3) as f64
    };
    let mut best = incumbent;
    let incumbent_index = HYBRID_CANDIDATES
        .iter()
        .position(|&c| c == incumbent)
        .unwrap();
    let valid = |i: usize| {
        scratch.valid[i]
            && scratch.counts[i][min_symbol.min(ALPHABET_SIZE as u32) as usize..]
                .iter()
                .all(|&c| c == 0)
    };
    let mut best_cost = if valid(incumbent_index) {
        cost(incumbent_index)
    } else {
        f64::INFINITY
    };
    for (i, &config) in HYBRID_CANDIDATES.iter().enumerate() {
        // The incumbent was priced above; repeating its deterministic table
        // search cannot improve on itself or on an intervening winner.
        if i == incumbent_index || !valid(i) {
            continue;
        }
        let candidate_cost = cost(i);
        if candidate_cost < best_cost {
            best = config;
            best_cost = candidate_cost;
        }
    }
    best
}

/// Price one fitted lossless ANS table, including its integer representation.
/// As in the free search, the payload uses normalized symbol probabilities.
/// Raw bits and the serialized table and configuration lengths are exact.
pub(crate) fn fitted_ans_cost(counts: &[u32], raw: u64, config: HybridUintConfig) -> f64 {
    let base = optimize_ans_histogram(counts);
    let table = refine_ans_histogram_precision(counts, &base).unwrap_or(base);
    super::ans::ans_data_bits(counts, &table.freqs)
        + super::ans::ans_table_bits(&table)
        + raw as f64
        + hybrid_uint_config_bits(
            config,
            uint_config_split_width(counts.len().trailing_zeros()),
        ) as f64
}

/// Exact-priced candidates of [`select_free_config`] beyond the incumbent.
/// Ranked by the fast ANS cost, the first three hold the winner: pricing all
/// of them changed five screenshots and illustrations by under 0.02 %.
const FREE_CONFIG_FINALISTS: usize = 3;

/// For each limit, the cheapest `(split, msb, lsb)` configuration of one
/// cluster whose symbols stay below the first LZ77 symbol, or
/// `incumbent` when none codes smaller. The fixed candidate list stops at two
/// token bits beyond the exponent; palette indices and other streams whose
/// large values take a few exact levels want three or four, which moves their
/// payload from raw bits into the histogram. Candidates are ranked by the
/// fast ANS cost over the cluster's distinct sampled values (plain entropy
/// mis-ranks near-deterministic clusters), the best few priced with the
/// writer's tables.
fn select_free_config<const N: usize, const LIMITS: usize>(
    values: &[u32],
    stride: usize,
    incumbent: HybridUintConfig,
    max_value: u32,
    limits: [u32; LIMITS],
) -> [(HybridUintConfig, f64); LIMITS] {
    if values.is_empty() {
        return [(incumbent, 0.0); LIMITS];
    }
    // Distinct values with their counts: every candidate then costs one pass
    // over these, not over the samples.
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mut distinct: Vec<(u32, u32)> = Vec::new();
    for &value in &sorted {
        match distinct.last_mut() {
            Some((last, count)) if *last == value => *count += 1,
            _ => distinct.push((value, 1)),
        }
    }
    select_free_config_counted_of::<N, LIMITS>(&distinct, stride, incumbent, max_value, limits)
}

/// [`select_free_config`] over a cluster's distinct values and their counts.
pub(crate) fn select_free_config_counted(
    distinct: &[(u32, u32)],
    incumbent: HybridUintConfig,
    max_value: u32,
    limit: u32,
    wide: bool,
) -> HybridUintConfig {
    if distinct.is_empty() {
        return incumbent;
    }
    if wide {
        select_free_config_counted_of::<WIDE_TABLE_ENTRIES, 1>(
            distinct,
            1,
            incumbent,
            max_value,
            [limit],
        )[0]
        .0
    } else {
        select_free_config_counted_of::<ALPHABET_SIZE, 1>(
            distinct,
            1,
            incumbent,
            max_value,
            [limit],
        )[0]
        .0
    }
}

fn select_free_config_counted_of<const N: usize, const LIMITS: usize>(
    distinct: &[(u32, u32)],
    stride: usize,
    incumbent: HybridUintConfig,
    max_value: u32,
    limits: [u32; LIMITS],
) -> [(HybridUintConfig, f64); LIMITS] {
    let log_alpha = N.trailing_zeros() as u8;
    let configs = (0..=log_alpha).flat_map(|split| {
        (0..=split).flat_map(move |msb| {
            (0..=split - msb).map(move |lsb| HybridUintConfig {
                split_exponent: split,
                msb_in_token: msb,
                lsb_in_token: lsb,
            })
        })
    });
    let split_width = uint_config_split_width(N.trailing_zeros());
    let limit = limits.iter().copied().max().unwrap_or(0).min(N as u32);
    let histogram_of = |config: HybridUintConfig| {
        let mut counts = [0u32; N];
        let mut extra = 0u64;
        for &(value, count) in distinct {
            let (symbol, bits, _) = uint_encode_with_config(value, config);
            counts[symbol as usize] += count;
            extra += u64::from(bits) * u64::from(count);
        }
        (counts, extra)
    };
    let mut candidates = Vec::new();
    for config in configs {
        if config == incumbent {
            continue;
        }
        let bound =
            uint_encode_with_config(max_value, config).0 | ((1u32 << config.lsb_in_token) - 1);
        if bound >= limit {
            continue;
        }
        let (counts, extra) = histogram_of(config);
        // The exact comparison below runs only for the finalists.
        let proxy = hybrid_ans_candidate_cost(&counts, extra, stride, config, false);
        candidates.push((proxy, config, bound));
    }
    // Stable proxy ties follow the split/msb/lsb enumeration order.
    candidates.shared_sort_by(|a, b| a.0.total_cmp(&b.0));
    let cost = |config: HybridUintConfig| {
        let (counts, extra) = histogram_of(config);
        let counts = counts.map(|c| c.saturating_mul(stride as u32));
        let base = optimize_ans_histogram(&counts);
        let table = refine_ans_histogram_precision(&counts, &base).unwrap_or(base);
        super::ans::ans_data_bits(&counts, &table.freqs)
            + super::ans::ans_table_bits(&table)
            + extra as f64 * stride as f64
            + hybrid_uint_config_bits(config, split_width) as f64
    };
    // The limit only filters candidates. Filtering the shared stable order
    // gives each limit its original finalists, including ties. Price a
    // finalist once even when it appears in both lists.
    let mut best = [(incumbent, cost(incumbent)); LIMITS];
    let mut remaining = [FREE_CONFIG_FINALISTS; LIMITS];
    for (_, config, bound) in candidates {
        let mut price = None;
        for i in 0..LIMITS {
            if remaining[i] != 0 && bound < limits[i] {
                remaining[i] -= 1;
                let bits = *price.get_or_insert_with(|| cost(config));
                if bits < best[i].1 {
                    best[i] = (config, bits);
                }
            }
        }
        if remaining == [0; LIMITS] {
            break;
        }
    }
    best
}

fn select_expanded_config(
    values: &[u32],
    stride: usize,
    incumbent: HybridUintConfig,
    max_value: u32,
) -> HybridUintConfig {
    if values.is_empty() {
        return incumbent;
    }
    let probe_stride = values.len().div_ceil(1024).max(1);
    let scale = stride * probe_stride;
    let mut candidates = Vec::new();
    for split in 0..=7 {
        for msb in 0..=split {
            for lsb in 0..=split - msb {
                let config = HybridUintConfig {
                    split_exponent: split,
                    msb_in_token: msb,
                    lsb_in_token: lsb,
                };
                let bound = uint_encode_with_config(max_value, config).0 | ((1u32 << lsb) - 1);
                if bound as usize >= ALPHABET_SIZE {
                    continue;
                }
                let mut counts = [0u32; ALPHABET_SIZE];
                let mut extra = 0u64;
                let mut total = 0u32;
                for &value in values.iter().step_by(probe_stride) {
                    let (symbol, bits, _) = uint_encode_with_config(value, config);
                    counts[symbol as usize] += 1;
                    extra += bits as u64;
                    total += 1;
                }
                let mut proxy = extra as f64;
                let mut used = 0;
                for &count in &counts {
                    if count != 0 {
                        used += 1;
                        proxy += count as f64 * f_log2(total as f64 / count as f64);
                    }
                }
                proxy = proxy * scale as f64
                    + (8 * used + 15) as f64
                    + hybrid_uint_config_bits(config, 3) as f64;
                candidates.push((proxy, config, counts, extra));
            }
        }
    }
    // Stable proxy ties follow the split/msb/lsb enumeration order.
    candidates.shared_sort_by(|a, b| a.0.total_cmp(&b.0));
    let cost = |candidate: &(f64, HybridUintConfig, [u32; ALPHABET_SIZE], u64)| {
        let counts = candidate.2.map(|c| c.saturating_mul(scale as u32));
        let base = optimize_ans_histogram(&counts);
        let table = refine_ans_histogram_precision(&counts, &base).unwrap_or(base);
        super::ans::ans_data_bits(&counts, &table.freqs)
            + super::ans::ans_table_bits(&table)
            + candidate.3 as f64 * scale as f64
            + hybrid_uint_config_bits(candidate.1, 3) as f64
    };
    let mut best = incumbent;
    let mut best_cost = candidates
        .iter()
        .find(|c| c.1 == incumbent)
        .map_or(f64::INFINITY, cost);
    for candidate in candidates.iter().take(4) {
        if candidate.1 == incumbent {
            continue;
        }
        let bits = cost(candidate);
        if bits < best_cost {
            best = candidate.1;
            best_cost = bits;
        }
    }
    best
}

fn hybrid_ans_candidate_cost(
    counts: &[u32],
    extra_bits: u64,
    stride: usize,
    config: HybridUintConfig,
    coarse: bool,
) -> f64 {
    extra_bits as f64 * stride as f64
        + fast_ans_population_cost(counts, stride, coarse)
        + hybrid_uint_config_bits(config, 3) as f64
}

#[inline]
fn hybrid_uint_config_bits(config: HybridUintConfig, split_width: usize) -> usize {
    let split = config.split_exponent as u32;
    let msb = config.msb_in_token as u32;
    let msb_width = if split == 0 {
        0
    } else {
        32 - split.leading_zeros()
    };
    let remaining = split - msb;
    let lsb_width = if remaining == 0 {
        0
    } else {
        32 - remaining.leading_zeros()
    };
    split_width + msb_width as usize + lsb_width as usize
}

fn build_histograms<'a>(
    tokens: impl Into<TokenSlice<'a>>,
    context_map: Option<&[u8]>,
    histograms: &mut [Histogram],
) {
    build_histograms_with(tokens, context_map, HybridUintConfig::DEFAULT, histograms);
}

fn build_histograms_with<'a>(
    tokens: impl Into<TokenSlice<'a>>,
    context_map: Option<&[u8]>,
    config: HybridUintConfig,
    histograms: &mut [Histogram],
) {
    tokens.into().iter().for_each(|t| {
        let (tok, _, _) = uint_encode_with_config(t.value, config);
        let context = match context_map {
            Some(m) => m[t.context as usize] as usize,
            None => t.context as usize,
        };
        histograms[context].add(tok);
    });
}

/// Contiguous, balanced token ranges for order-independent counting. Only
/// slice headers are copied; ANS coding still uses the original stream bounds.
fn parallel_token_parts<'a>(
    streams: &[TokenSlice<'a>],
    pool: Option<&ThreadPool>,
) -> Option<Vec<Vec<TokenSlice<'a>>>> {
    let threads = pool?.num_threads();
    let total: usize = streams.iter().map(|tokens| tokens.len()).sum();
    let parts = (total / 65_536).min(threads * 2);
    if threads <= 1 || parts <= 1 {
        return None;
    }
    let target = total.div_ceil(parts);
    let mut out = Vec::with_capacity(parts);
    let mut current = Vec::new();
    let mut remaining = target;
    for &tokens in streams {
        let mut tokens = tokens;
        while !tokens.is_empty() {
            let take = remaining.min(tokens.len());
            let (head, tail) = tokens.split_at(take);
            current.push(head);
            tokens = tail;
            remaining -= take;
            if remaining == 0 {
                out.push(std::mem::take(&mut current));
                remaining = target;
            }
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    Some(out)
}

struct CompactContextPopulations {
    widths: Vec<u8>,
    offsets: Vec<usize>,
    counts: Vec<u32>,
}

impl CompactContextPopulations {
    fn for_each(self, mut emit: impl FnMut(usize, Histogram)) {
        for (context, &width) in self.widths.iter().enumerate() {
            if width == 0 {
                continue;
            }
            let counts = &self.counts[self.offsets[context]..self.offsets[context + 1]];
            let mut histogram = Histogram::new();
            histogram.counts[..counts.len()].copy_from_slice(counts);
            histogram.total_count = counts.iter().sum();
            emit(context, histogram);
        }
    }
}

/// Count original contexts without replicating their mostly empty 128-bin
/// histograms on every worker. First find each context's active alphabet, then
/// count into packed rows. Only integer counts are reduced, in input order.
fn parallel_context_populations(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    pool: Option<&ThreadPool>,
    scratch: &mut CoderScratch,
    symbol: impl Fn(&Token) -> u32 + Sync,
) -> Option<CompactContextPopulations> {
    let parts = parallel_token_parts(streams, pool)?;
    let pool = pool.unwrap();
    let alphabets = pool.steal_map(scratch, parts.len(), |i, _| {
        let mut widths = vec![0u8; num_contexts];
        for tokens in &parts[i] {
            tokens.iter().for_each(|token| {
                let symbol = symbol(&token);
                assert!((symbol as usize) < ALPHABET_SIZE);
                let width = &mut widths[token.context as usize];
                *width = (*width).max(symbol as u8 + 1);
            });
        }
        widths
    });
    let mut widths = vec![0u8; num_contexts];
    for local in alphabets {
        for (width, local) in widths.iter_mut().zip(local) {
            *width = (*width).max(local);
        }
    }
    let mut offset = 0;
    let offsets: Vec<_> = std::iter::once(0)
        .chain(widths.iter().map(|&width| {
            offset += usize::from(width);
            offset
        }))
        .collect();
    let num_bins = offsets[num_contexts];
    // Bound all replicated count buffers together, including dense inputs.
    const COUNT_SCRATCH_BYTES: usize = 8 * 1024 * 1024;
    let bytes = num_bins * size_of::<u32>();
    let max_parts = COUNT_SCRATCH_BYTES / bytes.max(1);
    if max_parts == 0 {
        return None;
    }
    let group_size = parts.len().div_ceil(max_parts.min(parts.len()));
    let partial = pool.steal_map(scratch, parts.len().div_ceil(group_size), |i, _| {
        let mut counts = vec![0u32; num_bins];
        let start = i * group_size;
        let end = (start + group_size).min(parts.len());
        for part in &parts[start..end] {
            for tokens in part {
                tokens.iter().for_each(|token| {
                    counts[offsets[token.context as usize] + symbol(&token) as usize] += 1;
                });
            }
        }
        counts
    });
    let mut partial = partial.into_iter();
    let mut counts = partial.next().unwrap();
    for local in partial {
        for (count, added) in counts.iter_mut().zip(local) {
            *count += added;
        }
    }
    Some(CompactContextPopulations {
        widths,
        offsets,
        counts,
    })
}

fn clustered_histograms(
    streams: &[TokenSlice<'_>],
    context_map: &[u8],
    configs: &[HybridUintConfig],
    pool: Option<&ThreadPool>,
    scratch: &mut CoderScratch,
) -> Vec<Histogram> {
    // Most AC residuals are small. Count them by value first so even
    // a mixed bundle only needs one HybridUint conversion per occupied bin.
    const SMALL: usize = 64;
    let count = |streams: &[TokenSlice<'_>]| {
        let mut histograms = vec![Histogram::new(); configs.len()];
        // For sparse or very short streams, even scanning the extra
        // bins would take more iterations than symbolizing the tokens.
        if streams.iter().map(|s| s.len()).sum::<usize>() < SMALL * configs.len() {
            for tokens in streams {
                tokens.iter().for_each(|token| {
                    let cluster = context_map[token.context as usize] as usize;
                    histograms[cluster]
                        .add(uint_encode_with_config(token.value, configs[cluster]).0);
                });
            }
            return histograms;
        }
        let mut small = vec![[0u32; SMALL]; configs.len()];
        for tokens in streams {
            tokens.iter().for_each(|token| {
                let cluster = context_map[token.context as usize] as usize;
                if (token.value as usize) < SMALL {
                    small[cluster][token.value as usize] += 1;
                } else {
                    histograms[cluster]
                        .add(uint_encode_with_config(token.value, configs[cluster]).0);
                }
            });
        }
        for ((hist, row), &config) in histograms.iter_mut().zip(&small).zip(configs) {
            for (value, &count) in row.iter().enumerate() {
                if count != 0 {
                    let symbol = uint_encode_with_config(value as u32, config).0;
                    hist.counts[symbol as usize] += count;
                    hist.total_count += count;
                }
            }
        }
        histograms
    };
    let Some(parts) = parallel_token_parts(streams, pool) else {
        return count(streams);
    };
    let partial = pool
        .unwrap()
        .steal_map(scratch, parts.len(), |i, _| count(&parts[i]));
    let mut histograms = vec![Histogram::new(); configs.len()];
    for local in partial {
        for (dst, src) in histograms.iter_mut().zip(local) {
            for (count, added) in dst.counts.iter_mut().zip(src.counts) {
                *count += added;
            }
            dst.total_count += src.total_count;
        }
    }
    histograms
}

fn gather_hybrid_samples<const TRACK_MAX: bool>(
    streams: &[TokenSlice<'_>],
    context_map: &[u8],
    counts: &[usize],
    pool: Option<&ThreadPool>,
    scratch: &mut CoderScratch,
) -> (HybridUintSamples, Vec<u32>) {
    let mut samples = HybridUintSamples::new(counts);
    let mut max_values = vec![0u32; counts.len()];
    let gather =
        |streams: &[TokenSlice<'_>], samples: &mut HybridUintSamples, max_values: &mut [u32]| {
            for tokens in streams {
                tokens.iter().for_each(|token| {
                    let cluster = context_map[token.context as usize] as usize;
                    samples.push(cluster, token.value);
                    if TRACK_MAX {
                        max_values[cluster] = max_values[cluster].max(token.value);
                    }
                });
            }
        };
    let Some(parts) = parallel_token_parts(streams, pool) else {
        gather(streams, &mut samples, &mut max_values);
        return (samples, max_values);
    };
    let pool = pool.unwrap();
    let part_counts = pool.steal_map(scratch, parts.len(), |i, _| {
        let mut counts = vec![0usize; counts.len()];
        for tokens in &parts[i] {
            tokens.iter().for_each(|token| {
                counts[context_map[token.context as usize] as usize] += 1;
            });
        }
        counts
    });
    // Prefix counts recover exactly the serial per-cluster sample ordinals,
    // including when a partition starts halfway through a sampling stride.
    let mut running = vec![0usize; counts.len()];
    let starts: Vec<Vec<usize>> = part_counts
        .iter()
        .map(|local| {
            running
                .iter_mut()
                .zip(local)
                .zip(&samples.strides)
                .map(|((total, &count), &stride)| {
                    let remaining = (stride - *total % stride) % stride;
                    *total += count;
                    remaining
                })
                .collect()
        })
        .collect();
    debug_assert_eq!(running, counts);
    let partial = pool.steal_map(scratch, parts.len(), |i, _| {
        let mut local = HybridUintSamples {
            values: part_counts[i]
                .iter()
                .zip(&samples.strides)
                .map(|(&n, &stride)| Vec::with_capacity(n.div_ceil(stride)))
                .collect(),
            strides: samples.strides.clone(),
            remaining: starts[i].clone(),
        };
        let mut maxima = vec![0u32; counts.len()];
        gather(&parts[i], &mut local, &mut maxima);
        (local.values, maxima)
    });
    for (local, maxima) in partial {
        for (dst, values) in samples.values.iter_mut().zip(local) {
            dst.extend(values);
        }
        if TRACK_MAX {
            for (dst, value) in max_values.iter_mut().zip(maxima) {
                *dst = (*dst).max(value);
            }
        }
    }
    (samples, max_values)
}

pub(crate) fn build_huffman_codes(
    histograms: &[Histogram],
    huffman_pool: &mut Vec<HuffmanNode>,
) -> Vec<PrefixCode> {
    histograms
        .iter()
        .map(|histogram| build_huffman_code(histogram, huffman_pool))
        .collect()
}

pub(crate) fn build_huffman_codes_into(
    histograms: &[Histogram],
    out: &mut [PrefixCode],
    huffman_pool: &mut Vec<HuffmanNode>,
) {
    assert!(out.len() >= histograms.len());
    for (histogram, output) in histograms.iter().zip(out.iter_mut()) {
        *output = build_huffman_code(histogram, huffman_pool);
    }
}

fn build_huffman_code(histogram: &Histogram, huffman_pool: &mut Vec<HuffmanNode>) -> PrefixCode {
    let counts: [u32; ALPHABET_SIZE] = histogram.counts;
    let mut length = ALPHABET_SIZE;
    while length > 0 && counts[length - 1] == 0 {
        length -= 1;
    }
    let mut depths = [0u8; ALPHABET_SIZE];
    if length > 0 {
        create_huffman_tree(&counts[..length], 15, &mut depths[..length], huffman_pool);
    }
    let mut bits = [0u16; ALPHABET_SIZE];
    convert_bit_depths_to_symbols(&depths, &mut bits);
    let mut prefix = PrefixCode {
        depths,
        bits,
        single_symbol: false,
    };
    prefix.update_single_symbol();
    prefix
}

/// Build a prefix-codes-only EntropyCode given a fixed context_map and the
/// number of contexts (= number of prefix codes). Used when the context map
/// is known up front (e.g. the static AC code).
pub(crate) fn optimize_prefix_codes(
    tokens: &[Token],
    context_map: Vec<u8>,
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> OwnedEntropyCode {
    let mut histograms = vec![Histogram::new(); num_contexts];
    build_histograms(tokens, Some(&context_map), &mut histograms);
    let prefix_codes = build_huffman_codes(&histograms, huffman_pool);
    let ans = AnsCodeStorage::default();
    OwnedEntropyCode {
        context_map,
        prefix_codes,
        hybrid_uint_configs: vec![HybridUintConfig::DEFAULT; num_contexts],
        orig_context_map: None,
        orig_num_contexts: 0,
        use_prefix_code: ans.use_prefix_code,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    }
}

pub(crate) fn optimize_entropy_code(
    tokens: &[Token],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> OwnedEntropyCode {
    let mut histograms = vec![Histogram::new(); num_contexts];
    build_histograms(tokens, None, &mut histograms);
    let mut context_map: Vec<u8> = Vec::new();
    cluster_histograms(&mut histograms, &mut context_map, huffman_pool);
    let prefix_codes = build_huffman_codes(&histograms, huffman_pool);
    let ans = AnsCodeStorage::default();
    OwnedEntropyCode {
        context_map,
        prefix_codes,
        hybrid_uint_configs: vec![HybridUintConfig::DEFAULT; histograms.len()],
        orig_context_map: None,
        orig_num_contexts: num_contexts,
        use_prefix_code: ans.use_prefix_code,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    }
}

/// AC-plain entropy code: identical to optimize_entropy_code, but when
/// ANS_ENABLED it may select rANS for the (clustered) histograms. Used ONLY for
/// the plain AC token bundle, whose header (write_ac_global) and token site
/// (enc_frame) both branch on use_prefix_code. No other bundle calls this, so
/// the gate cannot desynchronize a header from its token stream elsewhere.
#[cfg(any(feature = "splines", test))]
pub(crate) fn optimize_entropy_code_ac(
    tokens: &[Token],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> OwnedEntropyCode {
    optimize_entropy_code_ac_streams(
        std::iter::once(tokens),
        num_contexts,
        huffman_pool,
        true,
        crate::Speed::Fast,
        None,
    )
}

/// `select_configs = false` keeps every cluster on `HybridUintConfig::DEFAULT`.
/// The provisional price build MUST pass false: config-aware prices nudge RDOQ
/// by single tokens, which can push the (prefix-model) clustering off a
/// knife-edge merge worth hundreds of bytes (kodim20 d=7.5: +9.9%). With
/// default prices the coefficient stream is identical to the pre-selection
/// encoder, and selection then only recodes the final streams on the same
/// clusters — which cannot lose.
pub(crate) fn optimize_entropy_code_ac_streams<'a, I>(
    streams: I,
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    select_configs: bool,
    speed: crate::Speed,
    pool: Option<&ThreadPool>,
) -> OwnedEntropyCode
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    optimize_entropy_code_ac_streams_impl(
        streams,
        num_contexts,
        huffman_pool,
        select_configs,
        AcClustering::prefix(speed),
        if speed.effort().huc_strict {
            1.0
        } else {
            0.995
        },
        pool,
    )
}

/// Reuse the default symbol counts for the static and learned DC trees.
/// A missing price asks the caller to use the ordered token walk.
/// `counted` supplies the number of leading streams already counted
/// during predictor selection and their per-context symbol counts.
pub(crate) fn optimize_dc_streams<'a>(
    streams: impl Iterator<Item = &'a [Token]>,
    num_contexts: usize,
    counted: Option<(usize, Vec<Histogram>)>,
    huffman_pool: &mut Vec<HuffmanNode>,
    speed: crate::Speed,
    pool: &ThreadPool,
) -> (OwnedEntropyCode, Option<u64>) {
    if speed.effort().huc_select {
        let code = optimize_entropy_code_ac_streams(
            streams,
            num_contexts,
            huffman_pool,
            true,
            speed,
            Some(pool),
        );
        return (code, None);
    }
    let streams: Vec<_> = streams.map(TokenSlice::from).collect();
    let contexts = if let Some((n, mut histograms)) = counted {
        debug_assert_eq!(histograms.len(), num_contexts);
        for tokens in &streams[n..] {
            build_histograms(tokens, None, &mut histograms);
        }
        histograms
    } else {
        default_context_histograms(&streams, num_contexts, Some(pool))
    };
    // The contexts of a small bundle are the leaves the DC tree chose.
    // Prefix-cost clustering merges most of them (11 leaves into one
    // histogram on a Kodak photo, 21 % more symbol bits), and these tiers
    // refine the code without clustering it again.
    let clustering = if num_contexts <= SEPARATE_CONTEXTS_LIMIT {
        AcClustering::Separate
    } else {
        AcClustering::prefix(speed)
    };
    let (code, counts) = ac_code_from_counts(
        &streams,
        std::borrow::Cow::Owned(contexts),
        huffman_pool,
        false,
        clustering,
        0.995,
        Some(pool),
        false,
    );
    // Default ANS symbols cost at most 41 bits including the raw suffix.
    // Each f32 ANS price (12 - log2(freq)) is a multiple of 2^-21:
    // either the log or the result is at least 4. With at most 2^26
    // tokens plus states (32 bits each), products and partial sums
    // fit in the 53-bit f64 significand in either traversal order.
    let terms = streams.iter().map(|s| s.len() as u64 + 1).sum::<u64>();
    let bits = (terms <= 1 << 26).then(|| counted_payload_bits(&code, &counts, streams.len()));
    (code, bits)
}

/// Most histograms of a DC code built from counts alone.
const COUNTED_DC_CLUSTERS: usize = 64;

/// A DC code from the symbol counts of each context under the default
/// integer config, plus the metadata tokens: merges under the ANS cost
/// model, with no relocation passes and no token replays. Contexts without tokens share the
/// first histogram.
pub(crate) fn counted_dc_code<'a>(
    mut counts: Vec<Histogram>,
    metadata: impl Iterator<Item = &'a [Token]>,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> OwnedEntropyCode {
    let num_contexts = counts.len();
    for tokens in metadata {
        build_histograms(tokens, None, &mut counts);
    }
    let mut dense = vec![usize::MAX; num_contexts];
    let mut histograms = Vec::new();
    for (context, histogram) in counts.into_iter().enumerate() {
        if histogram.total_count != 0 {
            dense[context] = histograms.len();
            histograms.push(histogram);
        }
    }
    if histograms.is_empty() {
        histograms.push(Histogram::new());
    }
    let mut assignment = vec![0u8; histograms.len()];
    let clusters = if histograms.len() > 1 {
        super::cluster::cluster_histograms_ans(
            &mut histograms,
            &mut assignment,
            Some(pool),
            true,
            COUNTED_DC_CLUSTERS,
            // Relocation passes after the merges save 0.03 % of a file for
            // 2-4 % of an UltraFast encode.
            0,
        )
    } else {
        1
    };
    histograms.truncate(clusters);
    let context_map = dense
        .iter()
        .map(|&index| {
            if index == usize::MAX {
                0
            } else {
                assignment[index]
            }
        })
        .collect();
    entropy_code_from_histograms(
        &histograms,
        context_map,
        vec![HybridUintConfig::DEFAULT; clusters],
        num_contexts,
        false,
        pool,
        scratch,
    )
}

/// JPEG-recompression bundles: as `optimize_entropy_code_ac_streams` at Fast,
/// but single-symbol contexts (a grayscale JPEG's all-zero chroma) are kept
/// out of the prefix-cost seeding.
pub(crate) fn optimize_entropy_code_jpeg_ac_streams<'a, I>(
    streams: I,
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    select_configs: bool,
    pool: Option<&ThreadPool>,
) -> OwnedEntropyCode
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    optimize_entropy_code_ac_streams_impl(
        streams,
        num_contexts,
        huffman_pool,
        select_configs,
        AcClustering::Prefix {
            final_ac: false,
            isolate_single_symbol: true,
            max_clusters: super::cluster::CLUSTERS_LIMIT,
        },
        0.995,
        pool,
    )
}

/// An rANS bundle for streams short enough that the histogram headers weigh
/// as much as the payload: the contexts are clustered straight on the rANS
/// model, which prices each cluster's serialized table, where the prefix-cost
/// clustering keeps a dozen tables a few thousand tokens cannot pay for.
/// `max_clusters` bounds the seeding, whose cost is one merge price per
/// context and seed. `None` when fewer than two contexts are in use.
pub(crate) fn optimize_entropy_code_small_streams<'a, I>(
    streams: I,
    num_contexts: usize,
    max_clusters: usize,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<OwnedEntropyCode>
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    let streams: Vec<TokenSlice<'_>> = streams.into_iter().map(Into::into).collect();
    let (histograms, context_map, hybrid_uint_configs) = propose_ans_reclustering(
        &streams,
        num_contexts,
        thread_pool,
        scratch,
        AnsRefinement::Fast { recluster: true },
        max_clusters.clamp(1, super::cluster::CLUSTERS_LIMIT),
    )?;
    let ans = build_ans_storage(&histograms, Some(thread_pool));
    Some(OwnedEntropyCode {
        context_map,
        prefix_codes: build_huffman_codes(&histograms, &mut scratch.huffman_pool),
        hybrid_uint_configs,
        orig_context_map: None,
        orig_num_contexts: num_contexts,
        use_prefix_code: false,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    })
}

pub(crate) fn optimize_entropy_code_ac_streams_fast<'a, I>(
    streams: I,
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    select_configs: bool,
    pool: Option<&ThreadPool>,
) -> OwnedEntropyCode
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    optimize_entropy_code_ac_streams_impl(
        streams,
        num_contexts,
        huffman_pool,
        select_configs,
        AcClustering::Coarse,
        0.995,
        pool,
    )
}

const ANS_CLUSTER_PROXY_SYMBOL_BITS: f64 = 6.0;
const ANS_CLUSTER_PROXY_BASE_BITS: f64 = 12.0;
const MAX_ANS_RELOCATION_CONTEXTS: usize = 4096;
const XLOG2X_TABLE_SIZE: u32 = 1 << 16;

#[inline]
fn xlog2x(value: u32) -> f64 {
    value as f64 * f_log2(value as f64)
}

pub(crate) fn xlog2x_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Box<[f64]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        [0.0, 0.0]
            .into_iter()
            .chain((2..XLOG2X_TABLE_SIZE).map(xlog2x))
            .collect()
    })
}

/// The same population is tested against every destination. Find its last
/// occupied symbol once so sparse AC contexts never scan the empty tail.
fn population_width(moved: &Histogram) -> usize {
    moved
        .counts
        .iter()
        .rposition(|&v| v != 0)
        .map_or(0, |i| i + 1)
}

/// For one context move, the source and every moved count are
/// constant across destinations. Store the source prices separately to
/// retain the original f64 subtraction order for each target.
struct MovePrices {
    table: &'static [f64],
    source: (f64, f64),
    empty: bool,
    total: u32,
    symbols: Vec<MoveBin>,
}

struct MoveBin {
    // Cost difference for every destination missing this symbol.
    absent_delta: f64,
    original: f64,
    reduced: f64,
    count: u32,
    symbol: u8,
    empty: bool,
}

impl MovePrices {
    fn new() -> Self {
        Self {
            table: xlog2x_table(),
            source: (0.0, 0.0),
            empty: false,
            total: 0,
            symbols: Vec::new(),
        }
    }
    #[inline]
    fn cost(&self, v: u32) -> f64 {
        self.table
            .get(v as usize)
            .copied()
            .unwrap_or_else(|| xlog2x(v))
    }
    fn prepare(&mut self, source: &Histogram, moved: &Histogram) {
        self.total = moved.total_count;
        let after = source.total_count - moved.total_count;
        self.source = (self.cost(after), self.cost(source.total_count));
        self.empty = after == 0;
        self.symbols.clear();
        for (i, &count) in moved.counts[..population_width(moved)].iter().enumerate() {
            if count == 0 {
                continue;
            }
            let n = source.counts[i];
            const { assert!(ALPHABET_SIZE <= 256) };
            let reduced = self.cost(n - count);
            let original = self.cost(n);
            self.symbols.push(MoveBin {
                absent_delta: reduced + self.cost(count) - original - self.cost(0),
                symbol: i as u8,
                count,
                reduced,
                original,
                empty: n == count,
            });
        }
    }
    fn delta(&self, target: &Histogram) -> f64 {
        let after = target.total_count + self.total;
        let mut delta =
            self.source.0 + self.cost(after) - self.source.1 - self.cost(target.total_count);
        if self.empty {
            delta -= ANS_CLUSTER_PROXY_BASE_BITS;
        }
        if target.total_count == 0 && after != 0 {
            delta += ANS_CLUSTER_PROXY_BASE_BITS;
        }
        for &MoveBin {
            absent_delta,
            symbol,
            count,
            reduced,
            original,
            empty,
        } in &self.symbols
        {
            let n = target.counts[usize::from(symbol)];
            delta -= if n == 0 {
                absent_delta
            } else {
                reduced + self.cost(n + count) - original - self.cost(n)
            };
            if empty {
                delta -= ANS_CLUSTER_PROXY_SYMBOL_BITS;
            }
            if n == 0 {
                delta += ANS_CLUSTER_PROXY_SYMBOL_BITS;
            }
        }
        delta
    }
}

fn move_histogram(source: &mut Histogram, target: &mut Histogram, moved: &Histogram) {
    for ((source_count, target_count), &moved_count) in source
        .counts
        .iter_mut()
        .zip(target.counts.iter_mut())
        .zip(moved.counts.iter())
    {
        debug_assert!(moved_count <= *source_count);
        *source_count -= moved_count;
        *target_count += moved_count;
    }
    source.total_count -= moved.total_count;
    target.total_count += moved.total_count;
}

fn two_histograms_mut(
    histograms: &mut [Histogram],
    first: usize,
    second: usize,
) -> (&mut Histogram, &mut Histogram) {
    debug_assert_ne!(first, second);
    if first < second {
        let (left, right) = histograms.split_at_mut(second);
        (&mut left[first], &mut right[0])
    } else {
        let (left, right) = histograms.split_at_mut(first);
        (&mut right[0], &mut left[second])
    }
}

fn compact_ans_clusters(
    histograms: &mut Vec<Histogram>,
    context_map: &mut [u8],
    configs: &mut Vec<HybridUintConfig>,
) {
    let mut remap = vec![u8::MAX; histograms.len()];
    let mut compact_histograms = Vec::with_capacity(histograms.len());
    let mut compact_configs = Vec::with_capacity(configs.len());
    for (old, histogram) in histograms.iter().enumerate() {
        if histogram.total_count != 0 {
            remap[old] = compact_histograms.len() as u8;
            compact_histograms.push(histogram.clone());
            compact_configs.push(configs[old]);
        }
    }
    debug_assert!(!compact_histograms.is_empty());
    for cluster in context_map {
        let mapped = remap[*cluster as usize];
        debug_assert_ne!(mapped, u8::MAX);
        *cluster = mapped;
    }
    *histograms = compact_histograms;
    *configs = compact_configs;
}

/// Build one bounded ANS-aware candidate: at most one original-context
/// relocation and one whole-cluster merge. Moves are restricted to equal
/// HybridUint configurations, so histogram addition is exact and no candidate
/// requires retokenizing all values under a different representation.
/// Populated contexts from which the relocation search runs on the pool.
const RELOCATION_PARALLEL_MIN_CONTEXTS: usize = 64;

fn propose_ans_cluster_refinement(
    histograms: &[Histogram],
    context_histograms: &[Histogram],
    context_map: &[u8],
    configs: &[HybridUintConfig],
    pool: Option<&ThreadPool>,
) -> Option<AnsClusterProposal> {
    if histograms.len() <= 1 {
        return None;
    }

    let mut populated_contexts: Vec<usize> = context_histograms
        .iter()
        .enumerate()
        .filter_map(|(context, histogram)| (histogram.total_count != 0).then_some(context))
        .collect();
    if populated_contexts.len() > MAX_ANS_RELOCATION_CONTEXTS {
        populated_contexts.shared_sort_unstable_by_key(|&context| {
            std::cmp::Reverse(context_histograms[context].total_count)
        });
        populated_contexts.truncate(MAX_ANS_RELOCATION_CONTEXTS);
    }

    // Each context's best target (the first of its minimum), then the first
    // context of the overall minimum: the serial scan's answer, with the
    // per-context scans spread over the pool.
    let best_target = |context: usize| -> Option<(usize, usize, usize, f64)> {
        let source = context_map[context] as usize;
        let moved = &context_histograms[context];
        // Emptying a cluster also requires deciding where its tokenless
        // contexts go. Whole-cluster merging handles that case cleanly.
        if moved.total_count == histograms[source].total_count {
            return None;
        }
        let mut best = None;
        let mut best_delta = -0.25f64;
        let mut prices = MovePrices::new();
        prices.prepare(&histograms[source], moved);
        for target in 0..histograms.len() {
            if target == source || configs[target] != configs[source] {
                continue;
            }
            let delta = prices.delta(&histograms[target]);
            if delta < best_delta {
                best_delta = delta;
                best = Some((context, source, target, delta));
            }
        }
        best
    };
    let per_context: Vec<Option<(usize, usize, usize, f64)>> = match pool.filter(|pool| {
        pool.num_threads() > 1 && populated_contexts.len() >= RELOCATION_PARALLEL_MIN_CONTEXTS
    }) {
        Some(pool) => {
            let contexts = &populated_contexts;
            pool.map(contexts.len(), |i| best_target(contexts[i]))
        }
        None => populated_contexts
            .iter()
            .map(|&context| best_target(context))
            .collect(),
    };
    let mut best_relocation = None;
    let mut best_delta = -0.25f64;
    for (context, source, target, delta) in per_context.into_iter().flatten() {
        if delta < best_delta {
            best_delta = delta;
            best_relocation = Some((context, source, target));
        }
    }

    let mut candidate_histograms = histograms.to_vec();
    let mut candidate_map = context_map.to_vec();
    let mut candidate_configs = configs.to_vec();
    let mut changed = false;
    if let Some((context, source, target)) = best_relocation {
        let moved = &context_histograms[context];
        let (source_histogram, target_histogram) =
            two_histograms_mut(&mut candidate_histograms, source, target);
        move_histogram(source_histogram, target_histogram, moved);
        candidate_map[context] = target as u8;
        changed = true;
    }

    // Likewise per source cluster: its first best merge target, then the
    // first source of the overall minimum.
    let best_merge_of = |source: usize| -> Option<(usize, f64)> {
        let mut best = None;
        let mut best_delta = -0.25f64;
        let mut prices = MovePrices::new();
        prices.prepare(&candidate_histograms[source], &candidate_histograms[source]);
        for target in 0..source {
            if candidate_configs[target] != candidate_configs[source] {
                continue;
            }
            let delta = prices.delta(&candidate_histograms[target]);
            if delta < best_delta {
                best_delta = delta;
                best = Some((target, delta));
            }
        }
        best
    };
    let per_source: Vec<Option<(usize, f64)>> =
        match pool.filter(|pool| pool.num_threads() > 1 && candidate_histograms.len() >= 32) {
            Some(pool) => pool.map(candidate_histograms.len(), best_merge_of),
            None => (0..candidate_histograms.len()).map(best_merge_of).collect(),
        };
    let mut best_merge = None;
    let mut best_delta = -0.25f64;
    for (source, merge) in per_source.into_iter().enumerate() {
        if let Some((target, delta)) = merge
            && delta < best_delta
        {
            best_delta = delta;
            best_merge = Some((source, target));
        }
    }
    if let Some((source, target)) = best_merge {
        let moved = candidate_histograms[source].clone();
        let (source_histogram, target_histogram) =
            two_histograms_mut(&mut candidate_histograms, source, target);
        move_histogram(source_histogram, target_histogram, &moved);
        for cluster in &mut candidate_map {
            if *cluster as usize == source {
                *cluster = target as u8;
            }
        }
        changed = true;
    }

    if !changed {
        return None;
    }
    compact_ans_clusters(
        &mut candidate_histograms,
        &mut candidate_map,
        &mut candidate_configs,
    );
    Some((candidate_histograms, candidate_map, candidate_configs))
}

/// Histograms from which the symbol tables are built on the pool (each
/// table is a function of its own histogram alone).
const ANS_STORAGE_PARALLEL_MIN_HISTOGRAMS: usize = 16;

fn build_ans_storage_from_selected(
    histograms: &[Histogram],
    selected_histograms: Vec<AnsHistogram>,
    pool: Option<&ThreadPool>,
) -> AnsCodeStorage {
    let n = histograms.len();
    let mut pricing_freqs = vec![0u16; n * ALPHABET_SIZE];
    let mut reverse_maps = vec![0u16; n * ANS_TAB_SIZE as usize];
    let symbols = match pool
        .filter(|pool| pool.num_threads() > 1 && n >= ANS_STORAGE_PARALLEL_MIN_HISTOGRAMS)
    {
        Some(pool) => {
            let mut items: Vec<(&mut [u16], &mut [u16], Vec<AnsEncSymbolInfo>)> = pricing_freqs
                .chunks_mut(ALPHABET_SIZE)
                .zip(reverse_maps.chunks_mut(ANS_TAB_SIZE as usize))
                .map(|(pricing, reverse)| (pricing, reverse, Vec::new()))
                .collect();
            let selected = &selected_histograms;
            pool.for_each_mut(&mut items, |i, (pricing, reverse, symbols)| {
                normalize_counts_into(&histograms[i].counts, pricing);
                *symbols = build_symbol_info(&selected[i].freqs, reverse);
            });
            items.into_iter().map(|(_, _, symbols)| symbols).collect()
        }
        None => {
            let (pricing_tables, remainder) = pricing_freqs.as_chunks_mut::<ALPHABET_SIZE>();
            debug_assert!(remainder.is_empty());
            for (source, pricing) in histograms.iter().zip(pricing_tables) {
                normalize_counts_into(&source.counts, pricing);
            }
            selected_histograms
                .iter()
                .zip(reverse_maps.chunks_mut(ANS_TAB_SIZE as usize))
                .map(|(histogram, reverse)| build_symbol_info(&histogram.freqs, reverse))
                .collect()
        }
    };
    AnsCodeStorage {
        use_prefix_code: false,
        histograms: selected_histograms,
        pricing_freqs,
        symbols,
        reverse_maps,
    }
}

/// ANS tables for externally managed (already clustered) histograms:
/// (normalized histograms, per-cluster symbol info, packed reverse maps).
/// Final tables for a bundle whose histograms are already settled. With
/// `refine_precision` every table also gets the broader shift search that the
/// lossy path runs in `refine_ans_precisions`; the lossless path has no later
/// refinement stage and no RDO prices that the table choice could feed back
/// into, so it takes the searched tables directly.
pub(crate) fn build_ans_code_parts(
    histograms: &[Histogram],
    refine_precision: bool,
) -> (Vec<AnsHistogram>, Vec<Vec<AnsEncSymbolInfo>>, Vec<u16>) {
    let selected_histograms: Vec<_> = histograms
        .iter()
        .map(|histogram| {
            let base = optimize_ans_histogram(&histogram.counts);
            if refine_precision {
                refine_ans_histogram_precision(&histogram.counts, &base).unwrap_or(base)
            } else {
                base
            }
        })
        .collect();
    // The lossless caller uses the selected encoding tables directly.
    let (symbols, reverse_maps) = build_ans_symbol_tables(&selected_histograms);
    (selected_histograms, symbols, reverse_maps)
}

/// Build encoder lookups from tables already normalized and priced.
pub(crate) fn build_ans_symbol_tables(
    histograms: &[AnsHistogram],
) -> (Vec<Vec<AnsEncSymbolInfo>>, Vec<u16>) {
    let mut reverse_maps = vec![0; histograms.len() * ANS_TAB_SIZE as usize];
    let symbols = histograms
        .iter()
        .zip(reverse_maps.chunks_mut(ANS_TAB_SIZE as usize))
        .map(|(histogram, reverse)| build_symbol_info(&histogram.freqs, reverse))
        .collect();
    (symbols, reverse_maps)
}

/// `build_ans_code_parts` for a wide code: tables of `WIDE_TABLE_ENTRIES`
/// symbols with the precision search, coded under `WIDE_LOG_ALPHA_SIZE`.
pub(crate) fn build_wide_ans_code_parts(
    counts: &[[u32; WIDE_TABLE_ENTRIES]],
) -> (Vec<AnsHistogram>, Vec<Vec<AnsEncSymbolInfo>>, Vec<u16>) {
    let histograms: Vec<AnsHistogram> = counts
        .iter()
        .map(|counts| {
            let base = optimize_ans_histogram(counts);
            refine_ans_histogram_precision(counts, &base).unwrap_or(base)
        })
        .collect();
    let mut reverse_maps = vec![0u16; counts.len() * ANS_TAB_SIZE as usize];
    let symbols = histograms
        .iter()
        .zip(reverse_maps.chunks_mut(ANS_TAB_SIZE as usize))
        .map(|(histogram, reverse)| build_symbol_info_wide(&histogram.freqs, reverse))
        .collect();
    (histograms, symbols, reverse_maps)
}

fn build_ans_storage(histograms: &[Histogram], pool: Option<&ThreadPool>) -> AnsCodeStorage {
    let selected_histograms = histograms
        .iter()
        .map(|histogram| optimize_ans_histogram(&histogram.counts))
        .collect();
    build_ans_storage_from_selected(histograms, selected_histograms, pool)
}

struct AnsBundleRef<'a> {
    context_map: &'a [u8],
    configs: &'a [HybridUintConfig],
    histograms: &'a [AnsHistogram],
    symbols: &'a [Vec<AnsEncSymbolInfo>],
    reverse_maps: &'a [u16],
}

impl AnsBundleRef<'_> {
    fn entropy_code(&self, num_contexts: usize) -> EntropyCode<'_> {
        EntropyCode {
            context_map: self.context_map,
            num_contexts,
            prefix_codes: &[],
            hybrid_uint_configs: self.configs,
            num_prefix_codes: 0,
            orig_context_map: None,
            orig_num_contexts: num_contexts,
            use_prefix_code: false,
            ans_histograms: self.histograms,
            ans_symbols: self.symbols,
            ans_reverse_maps: self.reverse_maps,
            lz_min_symbol: 0,
            ans_log_alpha: ANS_LOG_ALPHA_SIZE,
        }
    }

    fn token_code(&self) -> PreparedAnsCode<'_> {
        PreparedAnsCode::new(
            self.context_map,
            self.symbols,
            self.reverse_maps,
            self.configs,
        )
    }
}

#[cfg(test)]
fn exact_ans_bundle_bits_pair(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    first: &AnsBundleRef<'_>,
    second: &AnsBundleRef<'_>,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (usize, usize) {
    let mut first_header = BitWriter::new();
    write_entropy_code(
        &first.entropy_code(num_contexts),
        &mut scratch.huffman_pool,
        &mut first_header,
    );
    let mut second_header = BitWriter::new();
    write_entropy_code(
        &second.entropy_code(num_contexts),
        &mut scratch.huffman_pool,
        &mut second_header,
    );
    let first_tokens = first.token_code();
    let second_tokens = second.token_code();
    let (first_data, second_data) =
        exact_ans_stream_bits_pair(streams, first_tokens, second_tokens, thread_pool, scratch);
    (
        first_header.bits_written() + first_data,
        second_header.bits_written() + second_data,
    )
}

/// Exact bits of one bundle: its header as written plus every stream's
/// ANS payload. `exact_ans_bundle_bits_pair` on one bundle, for a candidate
/// whose incumbent's bits are already known.
fn exact_ans_bundle_bits(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    bundle: &AnsBundleRef<'_>,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> usize {
    let mut header = BitWriter::new();
    write_entropy_code(
        &bundle.entropy_code(num_contexts),
        &mut scratch.huffman_pool,
        &mut header,
    );
    let mut code = bundle.token_code();
    const MIN_PARALLEL_TOKENS: usize = 16_384;
    let total_tokens: usize = streams.iter().map(|stream| stream.len()).sum();
    code.prepare_counts(total_tokens);
    // Keep similar stream lengths together so that little work remains
    // after the shortest stream ends. Single-threaded counts overlap three
    // state chains. Keep pairs for parallel counts to retain task granularity.
    let mut order = streams.to_vec();
    order.sort_unstable_by_key(|s| core::cmp::Reverse(s.len()));
    let data: usize =
        if thread_pool.num_threads() <= 1 || order.len() <= 1 || total_tokens < MIN_PARALLEL_TOKENS
        {
            order
                .chunks(3)
                .map(|group| super::ans::ans_streams_bits_under(group, &code))
                .sum()
        } else {
            thread_pool
                .steal_map(scratch, order.len().div_ceil(2), |i, _scratch| {
                    let group = &order[i * 2..(i * 2 + 2).min(order.len())];
                    super::ans::ans_streams_bits_under(group, &code)
                })
                .into_iter()
                .sum()
        };
    header.bits_written() + data
}

/// Exact bit count and raw symbol populations of the current ANS bundle.
/// Only an accepted proposal replaces the counts. Its cluster order and
/// integer configurations must travel with it through the precision search.
#[derive(Default)]
struct AnsIncumbent {
    bits: Option<usize>,
    counts: Option<Vec<Histogram>>,
}

#[cfg(test)]
fn exact_ans_stream_bits_pair(
    streams: &[TokenSlice<'_>],
    first: PreparedAnsCode<'_>,
    second: PreparedAnsCode<'_>,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (usize, usize) {
    let sequential = |streams: &[TokenSlice<'_>]| {
        streams.iter().fold((0usize, 0usize), |acc, tokens| {
            let bits = super::ans::ans_tokens_bits_pair(tokens, &first, &second);
            (acc.0 + bits.0, acc.1 + bits.1)
        })
    };

    const MIN_PARALLEL_TOKENS: usize = 16_384;
    let total_tokens: usize = streams.iter().map(|stream| stream.len()).sum();
    let num_lanes = thread_pool.num_threads().min(streams.len());
    if num_lanes <= 1 || total_tokens < MIN_PARALLEL_TOKENS {
        return sequential(streams);
    }

    // Each stream owns an ANS state. Schedule those independently so groups
    // with many tokens do not strand workers assigned a lighter fixed chunk.
    thread_pool
        .steal_map(scratch, streams.len(), |i, _scratch| {
            super::ans::ans_tokens_bits_pair(streams[i], &first, &second)
        })
        .into_iter()
        .fold((0usize, 0usize), |acc, bits| {
            (acc.0 + bits.0, acc.1 + bits.1)
        })
}

fn refine_ans_clusters_once(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    incumbent: &mut AnsIncumbent,
) -> bool {
    if code.use_prefix_code || code.hybrid_uint_configs.len() <= 1 {
        return false;
    }
    let mut histograms = vec![Histogram::new(); code.hybrid_uint_configs.len()];
    let mut context_histograms = vec![Histogram::new(); code.context_map.len()];
    if let Some(populations) = parallel_context_populations(
        streams,
        code.context_map.len(),
        Some(thread_pool),
        scratch,
        |token| {
            uint_encode_with_config(
                token.value,
                code.hybrid_uint_configs[code.context_map[token.context as usize] as usize],
            )
            .0
        },
    ) {
        populations.for_each(|context, histogram| {
            let cluster = code.context_map[context] as usize;
            let target = &mut histograms[cluster];
            for (count, &added) in target.counts.iter_mut().zip(&histogram.counts) {
                *count += added;
            }
            target.total_count += histogram.total_count;
            context_histograms[context] = histogram;
        });
    } else {
        for tokens in streams {
            tokens.iter().for_each(|token| {
                let context = token.context as usize;
                let cluster = code.context_map[context] as usize;
                let (symbol, _, _) =
                    uint_encode_with_config(token.value, code.hybrid_uint_configs[cluster]);
                histograms[cluster].add(symbol);
                context_histograms[context].add(symbol);
            });
        }
    }
    let proposal = propose_ans_cluster_refinement(
        &histograms,
        &context_histograms,
        &code.context_map,
        &code.hybrid_uint_configs,
        Some(thread_pool),
    );
    let Some((candidate_histograms, candidate_map, candidate_configs)) = proposal else {
        return false;
    };
    accept_ans_cluster_proposal(
        code,
        streams,
        (candidate_histograms, candidate_map, candidate_configs),
        thread_pool,
        scratch,
        incumbent,
    )
}

type AnsClusterProposal = (Vec<Histogram>, Vec<u8>, Vec<HybridUintConfig>);

fn accept_ans_cluster_proposal(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    (candidate_histograms, candidate_map, candidate_configs): AnsClusterProposal,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    incumbent: &mut AnsIncumbent,
) -> bool {
    accept_ans_cluster_proposal_precise(
        code,
        streams,
        (candidate_histograms, candidate_map, candidate_configs),
        thread_pool,
        scratch,
        false,
        incumbent,
    )
}

fn accept_ans_cluster_proposal_precise(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    (candidate_histograms, candidate_map, candidate_configs): AnsClusterProposal,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    refine_precision: bool,
    incumbent: &mut AnsIncumbent,
) -> bool {
    let candidate_ans = if refine_precision {
        let selected = candidate_histograms
            .iter()
            .map(|h| {
                let base = optimize_ans_histogram(&h.counts);
                refine_ans_histogram_precision(&h.counts, &base).unwrap_or(base)
            })
            .collect();
        build_ans_storage_from_selected(&candidate_histograms, selected, Some(thread_pool))
    } else {
        build_ans_storage(&candidate_histograms, Some(thread_pool))
    };
    let original = AnsBundleRef {
        context_map: &code.context_map,
        configs: &code.hybrid_uint_configs,
        histograms: &code.ans_histograms,
        symbols: &code.ans_symbols,
        reverse_maps: &code.ans_reverse_maps,
    };
    let candidate = AnsBundleRef {
        context_map: &candidate_map,
        configs: &candidate_configs,
        histograms: &candidate_ans.histograms,
        symbols: &candidate_ans.symbols,
        reverse_maps: &candidate_ans.reverse_maps,
    };
    let original_bits = match incumbent.bits {
        Some(bits) => bits,
        None => exact_ans_bundle_bits(
            streams,
            code.orig_num_contexts,
            &original,
            thread_pool,
            scratch,
        ),
    };
    let candidate_bits = exact_ans_bundle_bits(
        streams,
        code.orig_num_contexts,
        &candidate,
        thread_pool,
        scratch,
    );
    if candidate_bits >= original_bits {
        incumbent.bits = Some(original_bits);
        return false;
    }
    incumbent.bits = Some(candidate_bits);

    code.context_map = candidate_map;
    code.prefix_codes = build_huffman_codes(&candidate_histograms, &mut scratch.huffman_pool);
    incumbent.counts = Some(candidate_histograms);
    code.hybrid_uint_configs = candidate_configs;
    code.ans_histograms = candidate_ans.histograms;
    code.ans_pricing_freqs = candidate_ans.pricing_freqs;
    code.ans_symbols = candidate_ans.symbols;
    code.ans_reverse_maps = candidate_ans.reverse_maps;
    true
}

#[derive(Clone, Copy)]
pub(crate) enum AnsRefinement {
    Slow,
    ExtraSlow,
    Fast {
        recluster: bool,
    },
    /// `Fast` without reclustering or the race against the prefix-coded twin.
    FastNoRace,
}

impl AnsRefinement {
    pub(crate) fn slow_for_speed(speed: crate::Speed) -> Self {
        if speed.effort().ans_exhaustive() {
            Self::ExtraSlow
        } else {
            Self::Slow
        }
    }
}

/// Refine only the final entropy bundle, after the caller has frozen RDO
/// prices and tokens. Higher-level frame selection can still compare the
/// resulting sizes. Retain the existing Slow refinement as an
/// incumbent, then test either independent ANS clustering (which can split
/// collapsed clusters) or a bounded batch of same-configuration moves.
#[cfg(test)]
pub(crate) fn refine_ans_clusters<'a, I>(
    code: &mut OwnedEntropyCode,
    streams: I,
    refinement: AnsRefinement,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> bool
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    if code.use_prefix_code {
        return false;
    }
    let streams: Vec<TokenSlice<'_>> = streams.into_iter().map(Into::into).collect();
    refine_ans_bundle(code, &streams, refinement, thread_pool, scratch, None, None).0
}

/// `refine_ans_clusters`, then race the refined bundle against prefix codes
/// on the clustering it started from: a bundle's mode is only final once its
/// rANS side is.
pub(crate) fn refine_entropy_bundle<'a, I>(
    code: &mut OwnedEntropyCode,
    streams: I,
    refinement: AnsRefinement,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> bool
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    if code.use_prefix_code {
        return false;
    }
    let streams: Vec<TokenSlice<'_>> = streams.into_iter().map(Into::into).collect();
    refine_bundle_with_counts(code, &streams, refinement, thread_pool, scratch, None)
}

/// A freshly recounted code already has the prefix tables, cluster
/// populations and per-context counts for exactly these streams.
fn refine_bundle_with_counts(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    refinement: AnsRefinement,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    recounted: Option<(Vec<Histogram>, &[Histogram])>,
) -> bool {
    let (counts, contexts) = recounted.unzip();
    if matches!(refinement, AnsRefinement::FastNoRace) {
        return refine_ans_bundle(
            code,
            streams,
            AnsRefinement::Fast { recluster: false },
            thread_pool,
            scratch,
            counts,
            contexts,
        )
        .0;
    }
    let (prefix, prefix_counts) = if let Some(counts) = counts {
        (prefix_from_tables(code, code.prefix_codes.clone()), counts)
    } else {
        prefix_alternative(code, streams, Some(thread_pool), scratch)
    };
    let prefix_bits = coded_bits(
        &prefix,
        streams,
        &mut scratch.huffman_pool,
        Some(thread_pool),
        &prefix_counts,
    );
    let (changed, counts) = refine_ans_bundle(
        code,
        streams,
        refinement,
        thread_pool,
        scratch,
        Some(prefix_counts),
        contexts,
    );
    if prefix_bits
        < coded_bits(
            code,
            streams,
            &mut scratch.huffman_pool,
            Some(thread_pool),
            &counts,
        )
    {
        *code = prefix;
        return true;
    }
    changed
}

/// `code` for other tokens: the same context map, hybrid-uint configs and
/// coding mode, followed by the requested final refinement.
/// `None` when a token no longer fits its cluster's config (the configs
/// were chosen on the old tokens' value range).
pub(crate) fn recount_entropy_code<'a, I>(
    code: &OwnedEntropyCode,
    streams: I,
    refinement: AnsRefinement,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<OwnedEntropyCode>
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    let streams: Vec<TokenSlice<'_>> = streams.into_iter().map(Into::into).collect();
    // Replaced DC tokens can exceed the old hybrid alphabet. A symbol
    // without its low token bits is monotone in the input value. Checking
    // its entire low-bit range here is therefore equivalent to checking
    // the maximum value per cluster, and also yields the counts for all
    // same-configuration moves without another token walk.
    let mut contexts = vec![Histogram::new(); code.context_map.len()];
    for stream in &streams {
        for token in stream.iter() {
            let context = token.context as usize;
            let config = code.hybrid_uint_configs[code.context_map[context] as usize];
            let symbol = uint_encode_with_config(token.value, config).0;
            if (symbol | ((1u32 << config.lsb_in_token) - 1)) as usize >= ALPHABET_SIZE {
                return None;
            }
            contexts[context].add(symbol);
        }
    }
    let histograms = sum_context_counts(code, &contexts);
    let mut recounted = entropy_code_from_histograms(
        &histograms,
        code.context_map.clone(),
        code.hybrid_uint_configs.clone(),
        code.orig_num_contexts,
        code.use_prefix_code,
        pool,
        scratch,
    );
    recounted.orig_context_map = code.orig_context_map.clone();
    if !recounted.use_prefix_code {
        refine_bundle_with_counts(
            &mut recounted,
            &streams,
            refinement,
            pool,
            scratch,
            Some((histograms, &contexts)),
        );
    }
    Some(recounted)
}

/// Count-based AC comparisons read the selected distributions and header,
/// but never the symbol lookup or reverse maps. Build those only after
/// the final precision search.
fn counted_ans_candidate(
    histograms: &[Histogram],
    context_map: Vec<u8>,
    hybrid_uint_configs: Vec<HybridUintConfig>,
) -> OwnedEntropyCode {
    OwnedEntropyCode {
        orig_num_contexts: context_map.len(),
        context_map,
        hybrid_uint_configs,
        orig_context_map: None,
        use_prefix_code: false,
        ans_histograms: histograms
            .iter()
            .map(|h| optimize_ans_histogram(&h.counts))
            .collect(),
        prefix_codes: Vec::new(),
        ans_pricing_freqs: Vec::new(),
        ans_symbols: Vec::new(),
        ans_reverse_maps: Vec::new(),
    }
}

/// Tables for already clustered histograms, in the given coding mode.
fn entropy_code_from_histograms(
    histograms: &[Histogram],
    context_map: Vec<u8>,
    hybrid_uint_configs: Vec<HybridUintConfig>,
    orig_num_contexts: usize,
    use_prefix_code: bool,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> OwnedEntropyCode {
    let prefix_codes = build_huffman_codes(histograms, &mut scratch.huffman_pool);
    let ans = if use_prefix_code {
        AnsCodeStorage {
            use_prefix_code: true,
            ..AnsCodeStorage::default()
        }
    } else {
        let selected = histograms
            .iter()
            .map(|h| optimize_ans_histogram(&h.counts))
            .collect();
        build_ans_storage_from_selected(histograms, selected, Some(pool))
    };
    OwnedEntropyCode {
        context_map,
        prefix_codes,
        hybrid_uint_configs,
        orig_context_map: None,
        orig_num_contexts,
        use_prefix_code: ans.use_prefix_code,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    }
}

/// The prefix-coded twin of a bundle: its context map and hybrid-uint
/// configs, with Huffman codes built from the streams' tokens.
fn prefix_alternative(
    code: &OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    pool: Option<&ThreadPool>,
    scratch: &mut CoderScratch,
) -> (OwnedEntropyCode, Vec<Histogram>) {
    let histograms = clustered_histograms(
        streams,
        &code.context_map,
        &code.hybrid_uint_configs,
        pool,
        scratch,
    );
    let tables = build_huffman_codes(&histograms, &mut scratch.huffman_pool);
    (prefix_from_tables(code, tables), histograms)
}

fn prefix_from_tables(code: &OwnedEntropyCode, prefix_codes: Vec<PrefixCode>) -> OwnedEntropyCode {
    OwnedEntropyCode {
        context_map: code.context_map.clone(),
        prefix_codes,
        hybrid_uint_configs: code.hybrid_uint_configs.clone(),
        orig_context_map: code.orig_context_map.clone(),
        orig_num_contexts: code.orig_num_contexts,
        use_prefix_code: true,
        ans_histograms: Vec::new(),
        ans_pricing_freqs: Vec::new(),
        ans_symbols: Vec::new(),
        ans_reverse_maps: Vec::new(),
    }
}

/// The bundle's entropy-code header as written, plus its streams' payload:
/// exact for prefix codes, modeled for rANS with each stream's state.
fn coded_bits(
    code: &OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    huffman_pool: &mut Vec<HuffmanNode>,
    thread_pool: Option<&ThreadPool>,
    counts: &[Histogram],
) -> u64 {
    let mut header = BitWriter::new();
    write_entropy_code(&code.as_ref(), huffman_pool, &mut header);
    let payload = if !counts.is_empty()
        && streams.iter().map(|s| s.len() as u64).sum::<u64>() <= u64::from(u32::MAX)
    {
        counted_payload_bits(code, counts, streams.len())
    } else {
        super::estimate_ac_plain_bits_pooled(streams, code, thread_pool)
    };
    header.bits_written() as u64 + payload
}

/// Preserve the pooled race's f32 log prices, cluster/symbol addition
/// order and single final addition of the integer extra-bit total.
fn counted_payload_bits(code: &OwnedEntropyCode, counts: &[Histogram], streams: usize) -> u64 {
    if code.use_prefix_code {
        // Every term is integral and the total is below 2^53.
        return histogram_payload_bits(code, counts) as u64;
    }
    let mut extra = 0u64;
    let bits = super::estimate::ans_symbol_bits(code, streams, |cluster, symbol| {
        let n = u64::from(counts[cluster].counts[symbol]);
        if n != 0 {
            extra += n * u64::from(hybrid_symbol_extra_bits(
                symbol as u32,
                code.hybrid_uint_configs[cluster],
            ));
        }
        n
    });
    (bits + extra as f64) as u64
}

fn refine_ans_bundle(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    refinement: AnsRefinement,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    initial_counts: Option<Vec<Histogram>>,
    initial_contexts: Option<&[Histogram]>,
) -> (bool, Vec<Histogram>) {
    let exhaustive =
        cfg!(any(feature = "extraslow", test)) && matches!(refinement, AnsRefinement::ExtraSlow);
    let refinement = if exhaustive {
        AnsRefinement::Slow
    } else {
        refinement
    };
    // Slow already had this refinement. Preserve it as the incumbent; Fast
    // did not, so it can go straight to the stronger candidate.
    // The incumbent's exact bits carry from one acceptance step to the next
    // (each step either keeps the incumbent or makes its candidate the new
    // one), so every step prices only its candidate.
    let mut incumbent = AnsIncumbent {
        counts: initial_counts,
        ..Default::default()
    };
    let counts_fit = streams.iter().map(|s| s.len() as u64).sum::<u64>() <= u64::from(u32::MAX);
    let mut changed = matches!(refinement, AnsRefinement::Slow)
        && refine_ans_clusters_once(code, streams, thread_pool, scratch, &mut incumbent);
    let recluster = !matches!(refinement, AnsRefinement::Fast { recluster: false });
    // Batch moves and merges only cross identical HybridUint configs. Keep
    // per-context symbols until precision and map filling have used them,
    // whether the exact ANS test accepts the batch or keeps the incumbent.
    let counted;
    let mut batch_counts = None;
    let proposal = if recluster {
        propose_ans_reclustering(
            streams,
            code.context_map.len(),
            thread_pool,
            scratch,
            refinement,
            super::cluster::CLUSTERS_LIMIT,
        )
    } else if code.hybrid_uint_configs.len() <= 1 {
        None
    } else {
        let contexts = if let Some(contexts) = initial_contexts {
            contexts
        } else {
            counted = batch_context_counts(code, streams);
            counted.as_slice()
        };
        let counts = sum_context_counts(code, contexts);
        let proposal = propose_ans_cluster_batch(code, contexts, counts);
        // Only infer presence from a u32 total when no context can wrap.
        // Larger bundles keep the original precision and presence scans.
        if counts_fit {
            batch_counts = Some(contexts);
        }
        proposal
    };
    if let Some(proposal) = proposal {
        changed |= accept_ans_cluster_proposal(
            code,
            streams,
            proposal,
            thread_pool,
            scratch,
            &mut incumbent,
        );
    }
    // Preserve the recount for inputs large enough for u32 totals to wrap.
    if !counts_fit {
        incumbent.counts = None;
    }
    // Precision changes do not feed back into clustering or provisional RDO
    // prices, so every refinement can take the full shift search on its final
    // tables: the clustering steps above build them with only the
    // full-precision, flat and shift 0/6 probes.
    // Precision only changes the tables. Filling unused contexts cannot
    // change a token's cluster, so the counts also price the prefix race.
    let (precision_changed, mut counts) = refine_ans_precisions(
        code,
        streams,
        thread_pool,
        scratch,
        &mut incumbent,
        batch_counts,
    );
    changed |= precision_changed;
    changed |= fill_unused_contexts(code, streams, scratch, batch_counts);
    if exhaustive {
        // Exhaustive refinement may change the integer configurations.
        counts.clear();
        changed |=
            refine_ans_entropy_exhaustive(code, streams.iter().copied(), thread_pool, scratch);
    }
    (changed, counts)
}

/// ExtraSlow's additional search on an already finalized Slow bundle. DC tree
/// candidates keep their ordinary budgets; only the winning tree spends this
/// budget, avoiding repeated searches over discarded representations.
pub(crate) fn refine_ans_entropy_exhaustive<'a, I>(
    code: &mut OwnedEntropyCode,
    streams: I,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> bool
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    // Final AC/DC writers share this entry point. The effort gate alone
    // cannot remove its search machinery across codegen units.
    if !cfg!(any(feature = "extraslow", test)) {
        return false;
    }
    if code.use_prefix_code {
        return false;
    }
    let streams: Vec<TokenSlice<'_>> = streams.into_iter().map(Into::into).collect();
    let mut changed = refine_ans_integer_configs(code, &streams, pool, scratch);
    changed |= refine_ans_expanded_configs(code, &streams, pool, scratch);
    changed |= fill_unused_contexts(code, &streams, scratch, None);
    changed
}

/// Recode frozen tokens on the incumbent context map. Exact header and ANS
/// state costs retain the Slow bundle whenever sampling nominated a loser.
fn refine_ans_integer_configs(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> bool {
    let histograms = clustered_histograms(
        streams,
        &code.context_map,
        &code.hybrid_uint_configs,
        Some(pool),
        scratch,
    );
    let counts: Vec<usize> = histograms.iter().map(|h| h.total_count as usize).collect();
    let (samples, maxima) =
        gather_hybrid_samples::<true>(streams, &code.context_map, &counts, Some(pool), scratch);
    let mut configs = samples.select_exhaustive_with_pool(ALPHABET_SIZE as u32, pool, scratch);
    for (i, (&max, config)) in maxima.iter().zip(&mut configs).enumerate() {
        let bound = uint_encode_with_config(max, *config).0 | ((1u32 << config.lsb_in_token) - 1);
        if bound as usize >= ALPHABET_SIZE {
            *config = code.hybrid_uint_configs[i];
        }
    }
    if configs == code.hybrid_uint_configs {
        return false;
    }
    let histograms =
        clustered_histograms(streams, &code.context_map, &configs, Some(pool), scratch);
    accept_ans_cluster_proposal_precise(
        code,
        streams,
        (histograms, code.context_map.clone(), configs),
        pool,
        scratch,
        true,
        &mut AnsIncumbent::default(),
    )
}

fn refine_ans_expanded_configs(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> bool {
    let histograms = clustered_histograms(
        streams,
        &code.context_map,
        &code.hybrid_uint_configs,
        Some(pool),
        scratch,
    );
    let counts: Vec<usize> = histograms.iter().map(|h| h.total_count as usize).collect();
    let (samples, maxima) =
        gather_hybrid_samples::<true>(streams, &code.context_map, &counts, Some(pool), scratch);
    let configs =
        samples.select_expanded_with_pool(&code.hybrid_uint_configs, &maxima, pool, scratch);
    if configs == code.hybrid_uint_configs {
        return false;
    }
    let histograms =
        clustered_histograms(streams, &code.context_map, &configs, Some(pool), scratch);
    accept_ans_cluster_proposal_precise(
        code,
        streams,
        (histograms, code.context_map.clone(), configs),
        pool,
        scratch,
        true,
        &mut AnsIncumbent::default(),
    )
}

/// Contexts without tokens still occupy signaled context-map entries. The
/// clusterers leave them at cluster 0, which interrupts the runs the map's
/// run-length coder feeds on; repeating the preceding entry instead costs no
/// payload bits. Adopted only when the serialized map actually shrinks.
fn fill_unused_contexts(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    scratch: &mut CoderScratch,
    contexts: Option<&[Histogram]>,
) -> bool {
    if code.orig_context_map.is_some() || code.context_map.len() <= 1 {
        return false;
    }
    let used = if let Some(contexts) = contexts {
        contexts.iter().map(|h| h.total_count != 0).collect()
    } else {
        let mut used = vec![false; code.context_map.len()];
        for tokens in streams {
            tokens.iter().for_each(|token| {
                used[token.context as usize] = true;
            });
        }
        used
    };
    if used.iter().all(|&u| u) {
        return false;
    }
    let mut filled = code.context_map.clone();
    let mut previous = 0u8;
    for (entry, &used) in filled.iter_mut().zip(&used) {
        if used {
            previous = *entry;
        } else {
            *entry = previous;
        }
    }
    let map_bits = |map: &[u8], scratch: &mut CoderScratch| {
        let mut probe = code.as_ref();
        probe.context_map = map;
        let mut w = BitWriter::new();
        write_context_map(&probe, &mut scratch.huffman_pool, &mut w);
        w.bits_written()
    };
    if map_bits(&filled, scratch) >= map_bits(&code.context_map, scratch) {
        return false;
    }
    code.context_map = filled;
    true
}

/// Raw bits that follow a hybrid-uint token of `symbol` under `config`.
fn hybrid_symbol_extra_bits(symbol: u32, config: HybridUintConfig) -> u32 {
    let split = 1u32 << config.split_exponent;
    if symbol < split {
        return 0;
    }
    let in_token = u32::from(config.msb_in_token + config.lsb_in_token);
    u32::from(config.split_exponent) + ((symbol - split) >> in_token) - in_token
}

/// Per-context symbol counts under one hybrid-uint config, each context's
/// row as wide as its largest symbol.
struct ContextRows {
    offsets: Vec<usize>,
    counts: Vec<u32>,
}

impl ContextRows {
    fn from_histograms(contexts: &[Histogram]) -> Self {
        let mut offsets = Vec::with_capacity(contexts.len() + 1);
        let mut counts = Vec::new();
        offsets.push(0);
        for h in contexts {
            if h.total_count != 0 {
                counts.extend_from_slice(&h.counts[..population_width(h)]);
            }
            offsets.push(counts.len());
        }
        Self { offsets, counts }
    }

    /// One table per config. A value the config cannot put in the alphabet
    /// lands on the last symbol, which `saturated` then reports.
    fn count(
        streams: &[TokenSlice<'_>],
        num_contexts: usize,
        configs: &[HybridUintConfig],
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Vec<Self> {
        let symbol = |value: u32, config: HybridUintConfig| {
            uint_encode_with_config(value, config)
                .0
                .min(ALPHABET_SIZE as u32 - 1)
        };
        // Long streams on several threads: packed rows counted on the pool,
        // one config at a time.
        let pooled: Option<Vec<Self>> = configs
            .iter()
            .map(|&config| {
                parallel_context_populations(streams, num_contexts, Some(pool), scratch, |t| {
                    symbol(t.value, config)
                })
                .map(|counted| Self {
                    offsets: counted.offsets,
                    counts: counted.counts,
                })
            })
            .collect();
        if let Some(rows) = pooled {
            return rows;
        }

        // Otherwise one pass for every config: nearly all values are small,
        // so count those by value and keep the few others aside.
        const DIRECT_VALUES: usize = 64;
        let mut slots = vec![u32::MAX; num_contexts];
        let mut direct: Vec<u32> = Vec::new();
        let mut large: Vec<(u32, u32)> = Vec::new();
        for tokens in streams {
            tokens.iter().for_each(|token| {
                if (token.value as usize) < DIRECT_VALUES {
                    let slot = &mut slots[token.context as usize];
                    if *slot == u32::MAX {
                        *slot = (direct.len() / DIRECT_VALUES) as u32;
                        direct.resize(direct.len() + DIRECT_VALUES, 0);
                    }
                    direct[*slot as usize * DIRECT_VALUES + token.value as usize] += 1;
                } else {
                    large.push((token.context, token.value));
                }
            });
        }
        configs
            .iter()
            .map(|&config| {
                let symbols: [u8; DIRECT_VALUES] =
                    core::array::from_fn(|value| symbol(value as u32, config) as u8);
                let mut widths = vec![0u8; num_contexts];
                for (width, &slot) in widths.iter_mut().zip(&slots) {
                    if slot != u32::MAX {
                        let values = &direct[slot as usize * DIRECT_VALUES..][..DIRECT_VALUES];
                        *width = values
                            .iter()
                            .zip(&symbols)
                            .filter(|(count, _)| **count != 0)
                            .map(|(_, &symbol)| symbol + 1)
                            .max()
                            .unwrap_or(0);
                    }
                }
                for &(context, value) in &large {
                    let width = &mut widths[context as usize];
                    *width = (*width).max(symbol(value, config) as u8 + 1);
                }
                let mut offset = 0usize;
                let offsets: Vec<usize> = std::iter::once(0)
                    .chain(widths.iter().map(|&width| {
                        offset += usize::from(width);
                        offset
                    }))
                    .collect();
                let mut counts = vec![0u32; offset];
                for (context, &slot) in slots.iter().enumerate() {
                    if slot != u32::MAX {
                        let values = &direct[slot as usize * DIRECT_VALUES..][..DIRECT_VALUES];
                        let row = &mut counts[offsets[context]..offsets[context + 1]];
                        for (&count, &symbol) in values.iter().zip(&symbols) {
                            if count != 0 {
                                row[usize::from(symbol)] += count;
                            }
                        }
                    }
                }
                for &(context, value) in &large {
                    counts[offsets[context as usize] + symbol(value, config) as usize] += 1;
                }
                Self { offsets, counts }
            })
            .collect()
    }

    #[inline]
    fn row(&self, context: usize) -> &[u32] {
        &self.counts[self.offsets[context]..self.offsets[context + 1]]
    }

    /// The context may hold values past this config's alphabet.
    #[inline]
    fn saturated(&self, context: usize) -> bool {
        self.offsets[context + 1] - self.offsets[context] == ALPHABET_SIZE
    }
}

/// Cluster histograms of `map`, each cluster summed from its contexts' rows
/// under its own config.
fn histograms_from_rows(
    map: &[u8],
    used: &[usize],
    group_of: &[usize],
    rows: &[ContextRows],
) -> Vec<Histogram> {
    let mut histograms = vec![Histogram::new(); group_of.len()];
    for &context in used {
        let cluster = map[context];
        let histogram = &mut histograms[cluster as usize];
        for (count, &added) in histogram
            .counts
            .iter_mut()
            .zip(rows[group_of[cluster as usize]].row(context))
        {
            *count += added;
            histogram.total_count += added;
        }
    }
    histograms
}

/// Payload bits of the tokens behind `histograms` under `code`'s tables.
fn histogram_payload_bits(code: &OwnedEntropyCode, histograms: &[Histogram]) -> f64 {
    let mut bits = 0.0f64;
    for (cluster, histogram) in histograms.iter().enumerate() {
        let config = code.hybrid_uint_configs[cluster];
        for (symbol, &count) in histogram.counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let coded = if code.use_prefix_code {
                let prefix = &code.prefix_codes[cluster];
                if prefix.single_symbol {
                    0.0
                } else {
                    f64::from(prefix.depths[symbol])
                }
            } else {
                match code.ans_histograms[cluster].freqs.get(symbol) {
                    Some(&f) if f != 0 => super::ANS_LOG_TAB_SIZE as f64 - f_log2(f64::from(f)),
                    _ => super::ANS_LOG_TAB_SIZE as f64,
                }
            };
            let extra = hybrid_symbol_extra_bits(symbol as u32, config);
            bits += f64::from(count) * (coded + f64::from(extra));
        }
    }
    bits
}

/// With a shared HybridUint config, each context has one symbol row
/// for all clusters. Transpose eight price rows at a time and accumulate
/// across clusters, keeping the original symbol and addition order.
fn price_shared_rows(
    rows: &ContextRows,
    used: &[usize],
    width: usize,
    prices: &[[f32; ALPHABET_SIZE]],
    cost: &mut [f32],
) {
    let mut table = [[0.0f32; 8]; ALPHABET_SIZE];
    for (chunk, group) in prices.chunks(8).enumerate() {
        for (lane, price) in group.iter().enumerate() {
            for (dst, &bits) in table[..width].iter_mut().zip(price) {
                dst[lane] = bits;
            }
        }
        for (row_cost, &context) in cost.chunks_exact_mut(prices.len()).zip(used) {
            let mut sums = [-0.0f32; 8];
            for (&count, values) in rows.row(context).iter().zip(&table) {
                for lane in 0..8 {
                    sums[lane] += count as f32 * values[lane];
                }
            }
            row_cost[chunk * 8..][..group.len()].copy_from_slice(&sums[..group.len()]);
        }
    }
}

/// The context map is signaled in context order with run-length coding, so
/// every context that sits in another cluster than its predecessor costs map
/// bits. On a short stream those bits outweigh what the separate cluster
/// saves: a 64 px frame spends 1700 bits on the map of 3000 tokens. Re-assign
/// the contexts by a shortest path over (context, cluster), the payload
/// priced on the clusters' counts and each run break at the map's cost per
/// run; tokenless contexts ride along for free. The result is adopted only
/// when the serialized header plus the priced payload shrinks.
///
/// The tokens are only read to build the per-context counts under each
/// distinct hybrid-uint config; everything after works on those, at the same
/// cost on any stream length.
pub(crate) fn smooth_context_map<'a, I>(
    code: &mut OwnedEntropyCode,
    streams: I,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> bool
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    let streams: Vec<_> = streams.into_iter().map(Into::into).collect();
    smooth_context_map_with_counts(code, &streams, pool, scratch, None, None).is_some()
}

fn smooth_context_map_with_counts(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    initial: Option<&[Histogram]>,
    neutral: Option<&symbol_rows::SymbolRows>,
) -> Option<Vec<Histogram>> {
    /// The shortest path is linear in the clusters and so is its price table.
    const MAX_CLUSTERS: usize = 64;
    const ROUNDS: usize = 3;
    let num_contexts = code.context_map.len();
    if code.orig_context_map.is_some()
        || num_contexts <= 1
        || !(2..=MAX_CLUSTERS).contains(&code.hybrid_uint_configs.len())
    {
        return None;
    }
    let breaks = |map: &[u8]| map.windows(2).filter(|w| w[0] != w[1]).count();
    if breaks(&code.context_map) < code.hybrid_uint_configs.len() {
        return None;
    }
    let mut group_configs: Vec<HybridUintConfig> = Vec::new();
    for &config in &code.hybrid_uint_configs {
        if !group_configs.contains(&config) {
            group_configs.push(config);
        }
    }
    let rows = if let Some(initial) = initial {
        debug_assert_eq!(group_configs, [HybridUintConfig::DEFAULT]);
        vec![ContextRows::from_histograms(initial)]
    } else if let Some(rows) = neutral {
        group_configs
            .iter()
            .map(|&cfg| rows.projected(cfg))
            .collect()
    } else {
        ContextRows::count(streams, num_contexts, &group_configs, pool, scratch)
    };
    let used: Vec<usize> = (0..num_contexts)
        .filter(|&context| !rows[0].row(context).is_empty())
        .collect();
    if used.is_empty() {
        return None;
    }

    let num_clusters = code.hybrid_uint_configs.len();
    let group_of: Vec<usize> = code
        .hybrid_uint_configs
        .iter()
        .map(|config| group_configs.iter().position(|g| g == config).unwrap())
        .collect();
    // The map's own cost per run: its entries cost about one literal and one
    // run length each, whichever coding the writer ends up choosing.
    let run_bits = {
        let runs = run_length_symbols(&code.context_map);
        (run_length_cost(&runs) as f32 / (1 + breaks(&code.context_map)) as f32).clamp(2.0, 24.0)
    };

    // Assignment and prices settle in a few alternations; the tables are
    // only built for the maps that get serialized.
    let mut map = code.context_map.clone();
    let mut first: Option<Vec<u8>> = None;
    // A context can move to any cluster in the same configuration.
    // Bound prices by the widest source row for that configuration,
    // including symbols the destination has not seen yet.
    let widths: Vec<_> = rows
        .iter()
        .map(|r| r.offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0))
        .collect();
    let mut prices = vec![[0.0f32; ALPHABET_SIZE]; num_clusters];
    let mut cost = vec![0.0f32; used.len() * num_clusters];
    let mut from = vec![0u8; used.len() * num_clusters];
    for round in 0..ROUNDS {
        let histograms = histograms_from_rows(&map, &used, &group_of, &rows);
        // A symbol the cluster has never seen is priced as a count of one
        // half; a cluster the rounds have emptied stays empty.
        for (cluster, h) in histograms.iter().enumerate() {
            let config = code.hybrid_uint_configs[cluster];
            let prices = &mut prices[cluster][..widths[group_of[cluster]]];
            if h.total_count == 0 {
                prices.fill(f32::INFINITY);
                continue;
            }
            let total = f_log2(f64::from(h.total_count));
            for (symbol, price) in prices.iter_mut().enumerate() {
                let count = h.counts[symbol];
                let coded = total
                    - if count == 0 {
                        -1.0
                    } else {
                        f_log2(f64::from(count))
                    };
                *price =
                    (coded + f64::from(hybrid_symbol_extra_bits(symbol as u32, config))) as f32;
            }
        }
        if rows.len() == 1 && widths[0] < ALPHABET_SIZE && num_clusters >= 8 {
            price_shared_rows(&rows[0], &used, widths[0], &prices, &mut cost);
        } else {
            for (row_cost, &context) in cost.chunks_exact_mut(num_clusters).zip(&used) {
                let own = map[context] as usize;
                for (cluster, ((c, price), &group)) in
                    row_cost.iter_mut().zip(&prices).zip(&group_of).enumerate()
                {
                    // A context that may overflow a config stays out of it.
                    *c = if rows[group].saturated(context) && cluster != own {
                        f32::INFINITY
                    } else {
                        rows[group]
                            .row(context)
                            .iter()
                            .zip(price)
                            .map(|(&count, &bits)| count as f32 * bits)
                            .sum()
                    };
                }
            }
        }

        // Tokenless contexts cost nothing in any cluster, so the path runs
        // over the populated ones and each gap continues the run before it.
        let mut dp = vec![0.0f32; num_clusters];
        for (step, (back, row_cost)) in from
            .chunks_exact_mut(num_clusters)
            .zip(cost.chunks_exact(num_clusters))
            .enumerate()
        {
            let (best, best_cost) = dp
                .iter()
                .copied()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            for (cluster, ((d, b), c)) in dp.iter_mut().zip(back).zip(row_cost).enumerate() {
                if step != 0 && best_cost + run_bits < *d {
                    *d = best_cost + run_bits;
                    *b = best as u8;
                } else {
                    *b = cluster as u8;
                }
                *d += c;
            }
        }
        let mut cluster = dp
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        let mut next = vec![0u8; num_contexts];
        let mut end = num_contexts;
        for (step, &context) in used.iter().enumerate().rev() {
            let start = if step == 0 { 0 } else { context };
            next[start..end].fill(cluster as u8);
            end = start;
            cluster = from[step * num_clusters + cluster] as usize;
        }
        if next == map {
            break;
        }
        map = next;
        if round == 0 {
            first = Some(map.clone());
        }
    }
    if map == code.context_map {
        return None;
    }

    let header_bits = |code: &OwnedEntropyCode, scratch: &mut CoderScratch| {
        let mut w = BitWriter::new();
        write_entropy_code(&code.as_ref(), &mut scratch.huffman_pool, &mut w);
        w.bits_written() as f64
    };
    let old_bits = header_bits(code, scratch)
        + histogram_payload_bits(
            code,
            &histograms_from_rows(&code.context_map, &used, &group_of, &rows),
        );
    // Convergence after the first change leaves only one map to try.
    let first = first.filter(|initial| *initial != map);
    for mut map in [Some(map), first].into_iter().flatten() {
        // Clusters left without contexts drop out.
        let mut configs = code.hybrid_uint_configs.clone();
        let mut counted = histograms_from_rows(&map, &used, &group_of, &rows);
        if counted.iter().any(|h| h.total_count == 0) {
            compact_ans_clusters(&mut counted, &mut map, &mut configs);
        }
        let candidate = if initial.is_some() && !code.use_prefix_code {
            counted_ans_candidate(&counted, map, configs)
        } else {
            entropy_code_from_histograms(
                &counted,
                map,
                configs,
                code.orig_num_contexts,
                code.use_prefix_code,
                pool,
                scratch,
            )
        };
        let new_bits =
            header_bits(&candidate, scratch) + histogram_payload_bits(&candidate, &counted);
        if new_bits + 1.0 < old_bits {
            *code = candidate;
            return Some(counted);
        }
    }
    None
}

fn refine_ans_precisions(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    incumbent: &mut AnsIncumbent,
    contexts: Option<&[Histogram]>,
) -> (bool, Vec<Histogram>) {
    if code.use_prefix_code || code.ans_histograms.is_empty() {
        return (false, Vec::new());
    }
    let histograms = if let Some(counts) = incumbent.counts.take() {
        counts
    } else if let Some(contexts) = contexts {
        sum_context_counts(code, contexts)
    } else {
        clustered_histograms(
            streams,
            &code.context_map,
            &code.hybrid_uint_configs,
            Some(thread_pool),
            scratch,
        )
    };
    let proposals = thread_pool.steal_map(scratch, histograms.len(), |i, _| {
        refine_ans_histogram_precision(&histograms[i].counts, &code.ans_histograms[i])
    });
    if proposals.iter().all(Option::is_none) {
        return (false, histograms);
    }
    let selected = proposals
        .into_iter()
        .zip(&code.ans_histograms)
        .map(|(proposal, incumbent)| proposal.unwrap_or_else(|| incumbent.clone()))
        .collect();
    let candidate_ans = build_ans_storage_from_selected(&histograms, selected, Some(thread_pool));
    let original = AnsBundleRef {
        context_map: &code.context_map,
        configs: &code.hybrid_uint_configs,
        histograms: &code.ans_histograms,
        symbols: &code.ans_symbols,
        reverse_maps: &code.ans_reverse_maps,
    };
    let candidate = AnsBundleRef {
        context_map: &code.context_map,
        configs: &code.hybrid_uint_configs,
        histograms: &candidate_ans.histograms,
        symbols: &candidate_ans.symbols,
        reverse_maps: &candidate_ans.reverse_maps,
    };
    // The histogram model nominates tables; actual ANS states decide whether
    // the complete entropy bundle improves on the already reclustered code.
    let original_bits = match incumbent.bits {
        Some(bits) => bits,
        None => exact_ans_bundle_bits(
            streams,
            code.orig_num_contexts,
            &original,
            thread_pool,
            scratch,
        ),
    };
    let candidate_bits = exact_ans_bundle_bits(
        streams,
        code.orig_num_contexts,
        &candidate,
        thread_pool,
        scratch,
    );
    if candidate_bits >= original_bits {
        incumbent.bits = Some(original_bits);
        return (false, histograms);
    }
    incumbent.bits = Some(candidate_bits);
    code.ans_histograms = candidate_ans.histograms;
    code.ans_symbols = candidate_ans.symbols;
    code.ans_reverse_maps = candidate_ans.reverse_maps;
    (true, histograms)
}

/// Empty contexts must remain in the signaled map, but need not participate
/// in the cluster search. Build dense populations without allocating a full
/// 128-bin histogram for every unused AC context.
fn propose_ans_reclustering(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    thread_pool: &ThreadPool,
    scratch: &mut CoderScratch,
    refinement: AnsRefinement,
    max_clusters: usize,
) -> Option<AnsClusterProposal> {
    let mut dense = vec![usize::MAX; num_contexts];
    let mut histograms = Vec::new();
    if let Some(populations) =
        parallel_context_populations(streams, num_contexts, Some(thread_pool), scratch, |token| {
            uint_encode(token.value).0
        })
    {
        populations.for_each(|context, histogram| {
            dense[context] = histograms.len();
            histograms.push(histogram);
        });
    } else {
        for tokens in streams {
            tokens.iter().for_each(|token| {
                dense[token.context as usize] = 0;
            });
        }
        for index in &mut dense {
            if *index != usize::MAX {
                *index = histograms.len();
                histograms.push(Histogram::new());
            }
        }
        if histograms.len() <= 1 {
            return None;
        }
        for tokens in streams {
            tokens.iter().for_each(|token| {
                histograms[dense[token.context as usize]].add(uint_encode(token.value).0);
            });
        }
    }
    if histograms.len() <= 1 {
        return None;
    }
    let mut assignment = vec![0u8; histograms.len()];
    let n = super::cluster::cluster_histograms_ans(
        &mut histograms,
        &mut assignment,
        Some(thread_pool),
        true,
        max_clusters,
        match refinement {
            AnsRefinement::Slow => 6,
            _ => 2,
        },
    );
    histograms.truncate(n);
    let context_map: Vec<u8> = dense
        .iter()
        .map(|&index| {
            if index == usize::MAX {
                0
            } else {
                assignment[index]
            }
        })
        .collect();
    let counts: Vec<usize> = histograms.iter().map(|h| h.total_count as usize).collect();
    let (samples, max_values) =
        gather_hybrid_samples::<true>(streams, &context_map, &counts, Some(thread_pool), scratch);
    let mut configs = samples.select_with_pool(
        thread_pool,
        scratch,
        if matches!(refinement, AnsRefinement::Slow) {
            1.0
        } else {
            0.995
        },
    );
    // Sampling may miss a rare large value. Check a conservative upper bound
    // for every selected configuration before rebuilding fixed-size tables.
    for (config, &max_value) in configs.iter_mut().zip(&max_values) {
        let max_symbol =
            uint_encode_with_config(max_value, *config).0 | ((1u32 << config.lsb_in_token) - 1);
        if max_symbol as usize >= ALPHABET_SIZE {
            *config = HybridUintConfig::DEFAULT;
        }
    }
    if configs.iter().any(|&c| c != HybridUintConfig::DEFAULT) {
        histograms =
            clustered_histograms(streams, &context_map, &configs, Some(thread_pool), scratch);
    }
    Some((histograms, context_map, configs))
}

fn batch_context_counts(code: &OwnedEntropyCode, streams: &[TokenSlice<'_>]) -> Vec<Histogram> {
    let mut contexts = vec![Histogram::new(); code.context_map.len()];
    if code
        .hybrid_uint_configs
        .iter()
        .all(|&c| c == HybridUintConfig::DEFAULT)
    {
        for tokens in streams {
            build_histograms(tokens, None, &mut contexts);
        }
    } else {
        for tokens in streams {
            tokens.iter().for_each(|token| {
                let context = token.context as usize;
                let cluster = code.context_map[context] as usize;
                let symbol =
                    uint_encode_with_config(token.value, code.hybrid_uint_configs[cluster]).0;
                contexts[context].add(symbol);
            });
        }
    }
    contexts
}

fn sum_context_counts(code: &OwnedEntropyCode, contexts: &[Histogram]) -> Vec<Histogram> {
    debug_assert_eq!(contexts.len(), code.context_map.len());
    let mut histograms = vec![Histogram::new(); code.hybrid_uint_configs.len()];
    for (context, &cluster) in contexts.iter().zip(&code.context_map) {
        let dst = &mut histograms[cluster as usize];
        for (count, &added) in dst.counts.iter_mut().zip(&context.counts) {
            *count += added;
        }
        dst.total_count += context.total_count;
    }
    histograms
}

fn propose_ans_cluster_batch(
    code: &OwnedEntropyCode,
    contexts: &[Histogram],
    mut histograms: Vec<Histogram>,
) -> Option<AnsClusterProposal> {
    let mut map = code.context_map.clone();
    let mut configs = code.hybrid_uint_configs.clone();
    // Pack descending frequency and ascending context ID so integer sorting
    // preserves the existing order without a separate histogram comparator.
    // Only u32 token context IDs can populate these nonempty histograms.
    let mut order: Vec<u64> = contexts
        .iter()
        .enumerate()
        .filter(|(_, h)| h.total_count != 0)
        .map(|(i, h)| (u64::from(u32::MAX - h.total_count) << 32) | i as u64)
        .collect();
    order.sort_unstable();
    order.truncate(MAX_ANS_RELOCATION_CONTEXTS);
    let mut changed = false;
    let mut prices = MovePrices::new();
    for key in order {
        let context = (key as u32) as usize;
        let source = map[context] as usize;
        let moved = &contexts[context];
        // Whole-cluster merging below also remaps tokenless contexts.
        if moved.total_count == histograms[source].total_count {
            continue;
        }
        let mut best = source;
        let mut best_delta = -0.25;
        prices.prepare(&histograms[source], moved);
        for target in 0..histograms.len() {
            if target == source || configs[target] != configs[source] {
                continue;
            }
            let delta = prices.delta(&histograms[target]);
            if delta < best_delta {
                best_delta = delta;
                best = target;
            }
        }
        if best != source {
            let (a, b) = two_histograms_mut(&mut histograms, source, best);
            move_histogram(a, b, moved);
            map[context] = best as u8;
            changed = true;
        }
    }
    for _ in 0..4 {
        let mut best = None;
        let mut best_delta = -0.25;
        for source in 0..histograms.len() {
            prices.prepare(&histograms[source], &histograms[source]);
            for target in 0..source {
                if configs[source] != configs[target]
                    || histograms[source].total_count == 0
                    || histograms[target].total_count == 0
                {
                    continue;
                }
                let delta = prices.delta(&histograms[target]);
                if delta < best_delta {
                    best_delta = delta;
                    best = Some((source, target));
                }
            }
        }
        let Some((source, target)) = best else { break };
        let moved = histograms[source].clone();
        let (a, b) = two_histograms_mut(&mut histograms, source, target);
        move_histogram(a, b, &moved);
        for cluster in &mut map {
            if *cluster as usize == source {
                *cluster = target as u8;
            }
        }
        changed = true;
    }
    if !changed {
        return None;
    }
    compact_ans_clusters(&mut histograms, &mut map, &mut configs);
    Some((histograms, map, configs))
}

/// Most contexts a bundle may have for `AcClustering::Separate`.
const SEPARATE_CONTEXTS_LIMIT: usize = 64;

#[derive(Clone, Copy)]
enum AcClustering {
    /// Fixed coarse buckets, no distance search.
    Coarse,
    /// Every populated context keeps its own histogram. For bundles of at
    /// most `SEPARATE_CONTEXTS_LIMIT` contexts.
    Separate,
    /// UltraFast has a single DCT8 block context. The population chooses
    /// the granularity of the initial grouping.
    Dct8(u64),
    /// UltraFast's luma and chroma DCT8 block contexts, likewise.
    Dct8LumaChroma(u64),
    Prefix {
        final_ac: bool,
        isolate_single_symbol: bool,
        max_clusters: usize,
    },
}

impl AcClustering {
    fn prefix(speed: crate::Speed) -> Self {
        AcClustering::Prefix {
            final_ac: false,
            isolate_single_symbol: false,
            max_clusters: if speed.effort().wide_clustering {
                super::cluster::CLUSTERS_LIMIT
            } else {
                super::cluster::FAST_CLUSTERS_LIMIT
            },
        }
    }
}

fn optimize_entropy_code_ac_streams_impl<'a, I>(
    streams: I,
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    select_configs: bool,
    clustering: AcClustering,
    hybrid_acceptance: f64,
    pool: Option<&ThreadPool>,
) -> OwnedEntropyCode
where
    I: IntoIterator,
    I::Item: Into<TokenSlice<'a>>,
{
    // Collected so the tokens can be walked twice: once to cluster under the
    // default config, once to rebuild histograms under the selected per-cluster
    // configs. Only the slice headers are copied.
    let streams: Vec<TokenSlice<'_>> = streams.into_iter().map(Into::into).collect();
    optimize_entropy_code_ac_slices(
        &streams,
        num_contexts,
        huffman_pool,
        select_configs,
        clustering,
        hybrid_acceptance,
        pool,
    )
    .0
}

// Iterator adapters only collect slice references; share the entropy setup.
fn optimize_entropy_code_ac_slices(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    select_configs: bool,
    clustering: AcClustering,
    hybrid_acceptance: f64,
    pool: Option<&ThreadPool>,
) -> (OwnedEntropyCode, Vec<Histogram>) {
    let histograms = default_context_histograms(streams, num_contexts, pool);
    ac_code_from_counts(
        streams,
        std::borrow::Cow::Owned(histograms),
        huffman_pool,
        select_configs,
        clustering,
        hybrid_acceptance,
        pool,
        false,
    )
}

/// The batch only moves contexts between clusters with the same integer
/// config. Raw bits and the number of ANS states stay fixed. Price the
/// serialized headers and normalized counts, omitting the state-dependent
/// rounding to 16-bit words. This avoids a reverse traversal per trial.
fn refine_counted_clusters(
    code: &mut OwnedEntropyCode,
    streams: &[TokenSlice<'_>],
    contexts: &[Histogram],
    mut counts: Vec<Histogram>,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Vec<Histogram> {
    if code.hybrid_uint_configs.len() > 1
        && let Some((proposal, map, configs)) =
            propose_ans_cluster_batch(code, contexts, counts.clone())
    {
        let candidate = counted_ans_candidate(&proposal, map, configs);
        let mut cost = |code: &OwnedEntropyCode, histograms: &[Histogram]| {
            coded_bits(
                code,
                streams,
                &mut scratch.huffman_pool,
                Some(pool),
                histograms,
            )
        };
        if cost(&candidate, &proposal) < cost(code, &counts) {
            *code = candidate;
            counts = proposal;
        }
    }
    fill_unused_contexts(code, streams, scratch, Some(contexts));
    counts
}

fn refine_counted_precision(
    code: &mut OwnedEntropyCode,
    counts: &[Histogram],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) {
    let proposals = pool.steal_map(scratch, counts.len(), |i, _| {
        refine_ans_histogram_precision(&counts[i].counts, &code.ans_histograms[i])
    });
    let changed = proposals.iter().any(Option::is_some);
    for (table, proposal) in code.ans_histograms.iter_mut().zip(proposals) {
        if let Some(better) = proposal {
            *table = better;
        }
    }
    if code.ans_symbols.is_empty() {
        let ans = build_ans_storage_from_selected(
            counts,
            std::mem::take(&mut code.ans_histograms),
            Some(pool),
        );
        code.ans_histograms = ans.histograms;
        code.ans_symbols = ans.symbols;
        code.ans_reverse_maps = ans.reverse_maps;
        code.ans_pricing_freqs = ans.pricing_freqs;
        if code.prefix_codes.is_empty() {
            code.prefix_codes = build_huffman_codes(counts, &mut scratch.huffman_pool);
        }
    } else if changed {
        (code.ans_symbols, code.ans_reverse_maps) = build_ans_symbol_tables(&code.ans_histograms);
    }
}

const DCT8_CONTEXTS: usize =
    crate::ac_context::K_NON_ZERO_BUCKETS + crate::ac_context::K_ZERO_DENSITY_CONTEXT_COUNT;

/// Initial DCT8 grouping, trained by merging the two context histograms
/// with the smallest increase in coding cost. Short streams pay more for
/// signaling tables, so continue merging for smaller token populations.
/// The per-image histograms, moves and context-map smoothing remain adaptive.
fn dct8_seed(tokens: u64) -> [u8; DCT8_CONTEXTS] {
    static FINE: [u8; DCT8_CONTEXTS] = [
        0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 7, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 12, 12, 12, 13, 13, 13,
        13, 13, 13, 13, 13, 0, 0, 0, 0, 0, 0, 14, 15, 16, 17, 18, 19, 18, 14, 14, 17, 18, 20, 18,
        20, 18, 19, 21, 22, 21, 17, 23, 24, 19, 20, 19, 21, 21, 22, 18, 24, 23, 24, 23, 22, 25, 22,
        23, 24, 19, 23, 23, 22, 16, 24, 19, 26, 23, 17, 19, 24, 21, 20, 19, 17, 21, 19, 18, 18, 27,
        15, 14, 0, 28, 28, 29, 23, 30, 27, 30, 29, 29, 23, 31, 18, 25, 19, 27, 25, 25, 22, 25, 23,
        18, 19, 27, 19, 27, 25, 25, 17, 16, 23, 18, 23, 18, 32, 33, 17, 18, 19, 27, 34, 25, 17, 25,
        19, 27, 23, 25, 23, 25, 21, 18, 18, 27, 21, 18, 27, 30, 14, 30, 15, 15, 0, 35, 35, 35, 21,
        36, 30, 29, 36, 37, 21, 36, 27, 31, 18, 30, 38, 31, 22, 33, 21, 30, 18, 30, 18, 30, 33, 31,
        26, 36, 18, 30, 18, 30, 32, 38, 23, 30, 27, 30, 25, 31, 26, 25, 27, 39, 21, 25, 21, 30, 18,
        30, 30, 39, 18, 30, 39, 39, 15, 28, 2, 15, 40, 0, 41, 42, 25, 37, 29, 43, 42, 42, 25, 37,
        29, 44, 29, 44, 33, 37, 26, 33, 30, 44, 39, 44, 39, 44, 33, 37, 21, 36, 30, 44, 30, 29, 32,
        38, 25, 29, 39, 44, 31, 29, 21, 31, 39, 44, 25, 16, 25, 29, 30, 29, 39, 44, 30, 29, 28, 43,
        2, 2, 45, 0, 40, 45, 29, 42, 46, 47, 40, 40, 29, 42, 43, 46, 43, 46, 37, 37, 25, 36, 29,
        43, 43, 46, 43, 46, 37, 35, 25, 37, 44, 43, 44, 43, 25, 31, 16, 44, 43, 46, 29, 44, 25, 16,
        44, 46, 16, 44, 16, 43, 44, 43, 46, 47, 28, 43, 46, 47, 48, 0, 45, 48, 35, 40, 49, 50, 45,
        48, 43, 40, 47, 49, 47, 49, 35, 51, 16, 37, 43, 47, 47, 49, 47, 49, 51, 51, 29, 35, 46, 47,
        46, 47, 31, 29, 44, 46, 47, 49, 43, 46, 16, 44, 46, 49, 43, 46, 44, 46, 46, 47, 47, 4, 15,
        2, 52, 0, 48, 52, 49, 48, 53, 54, 48, 54, 49, 48, 53, 53, 50, 53, 49, 50, 43, 51, 49, 50,
        50, 53, 50, 53, 50, 50, 46, 49, 49, 50, 50, 50, 43, 46, 47, 49, 50, 53, 49, 49, 46, 46, 49,
        53, 47, 49, 46, 46, 0, 5, 55, 0, 52, 55, 54, 54, 54, 52, 52, 52, 54, 54, 54, 54, 54, 54,
        53, 54, 49, 50, 53, 54, 54, 54, 54, 54, 54, 54, 53, 50, 54, 54, 54, 54, 49, 4, 50, 54, 2,
        54, 0, 5, 0, 5, 0, 0,
    ];
    static TO_24: [u8; 56] = [
        0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 9, 13, 13, 13, 12, 14, 14, 15, 12,
        9, 2, 16, 11, 11, 17, 18, 15, 19, 18, 19, 15, 16, 20, 20, 19, 21, 2, 20, 21, 3, 22, 3, 22,
        20, 23, 22, 23, 23,
    ];
    static TO_32: [u8; 56] = [
        0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 10, 10, 11, 12, 13, 14, 15, 16, 16, 17, 18, 19, 19,
        20, 14, 11, 2, 21, 13, 13, 22, 23, 24, 25, 23, 25, 24, 21, 26, 26, 25, 27, 2, 26, 27, 3,
        28, 3, 29, 26, 30, 29, 31, 30,
    ];
    static TO_40: [u8; 56] = [
        0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20,
        21, 15, 12, 2, 22, 23, 14, 24, 25, 26, 27, 25, 28, 26, 22, 29, 30, 31, 32, 33, 30, 32, 34,
        35, 36, 37, 29, 38, 37, 39, 38,
    ];
    let remap = match tokens {
        0..=98_304 => &TO_24,
        98_305..=262_144 => &TO_32,
        262_145..=524_288 => &TO_40,
        _ => return FINE,
    };
    FINE.map(|cluster| remap[cluster as usize])
}

/// Initial grouping for UltraFast's luma and chroma DCT8 block contexts
/// (`AcCtxPlan::dct8_luma_chroma`), trained like `dct8_seed` on that layout.
/// Building the code costs time in proportion to its histograms, so shorter
/// streams start from the nested 48 and 24 groupings.
fn dct8_luma_chroma_seed(tokens: u64) -> [u8; 2 * DCT8_CONTEXTS] {
    #[rustfmt::skip]
    static FINE: [u8; 2 * DCT8_CONTEXTS] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 9, 8, 10, 9, 10, 9, 11, 10, 12, 12, 13, 12, 14, 12,
        15, 15, 15, 15, 16, 15, 16, 15, 17, 15, 17, 15, 17, 15, 17, 18, 19, 46, 20, 20, 20, 20, 20, 20,
        21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
        22, 22, 22, 22, 23, 40, 24, 25, 26, 25, 27, 22, 28, 29, 26, 30, 26, 29, 30, 31, 32, 33, 28, 31,
        26, 29, 26, 30, 30, 31, 32, 31, 28, 30, 26, 30, 34, 33, 24, 35, 26, 30, 28, 35, 32, 31, 28, 30,
        28, 35, 24, 30, 28, 35, 26, 30, 28, 35, 26, 30, 36, 25, 37, 23, 23, 38, 38, 39, 33, 40, 29, 41,
        42, 43, 33, 40, 29, 22, 29, 22, 44, 44, 34, 45, 35, 22, 29, 22, 29, 22, 44, 44, 34, 44, 35, 22,
        30, 25, 46, 45, 28, 25, 29, 22, 33, 31, 34, 31, 35, 22, 33, 31, 28, 25, 35, 25, 30, 22, 35, 25,
        29, 22, 27, 41, 47, 47, 47, 48, 48, 48, 25, 39, 41, 38, 49, 49, 31, 43, 22, 42, 41, 42, 50, 43,
        24, 45, 25, 43, 22, 42, 22, 41, 45, 50, 24, 45, 25, 41, 22, 40, 46, 45, 33, 40, 22, 41, 31, 44,
        24, 44, 25, 41, 31, 44, 33, 40, 31, 22, 22, 41, 25, 40, 41, 43, 47, 47, 7, 7, 51, 51, 51, 51,
        43, 48, 52, 53, 48, 54, 44, 49, 38, 55, 38, 55, 39, 49, 33, 50, 40, 49, 42, 52, 42, 52, 50, 39,
        33, 50, 40, 38, 43, 38, 33, 45, 44, 43, 42, 38, 44, 43, 33, 45, 41, 38, 44, 43, 44, 43, 40, 43,
        42, 52, 43, 38, 47, 52, 7, 7, 56, 56, 57, 56, 49, 51, 53, 58, 51, 58, 43, 48, 53, 59, 53, 59,
        49, 48, 44, 39, 38, 53, 55, 53, 52, 53, 39, 48, 44, 39, 38, 55, 52, 55, 45, 43, 43, 49, 52, 55,
        43, 49, 44, 43, 38, 55, 43, 49, 43, 49, 38, 49, 55, 53, 52, 55, 8, 8, 60, 60, 56, 60, 53, 57,
        58, 56, 58, 56, 49, 51, 59, 58, 59, 58, 53, 51, 43, 48, 53, 59, 59, 58, 53, 59, 48, 54, 43, 48,
        55, 59, 53, 59, 50, 49, 49, 53, 53, 59, 49, 55, 43, 49, 53, 59, 55, 53, 49, 53, 53, 59, 8, 8,
        7, 7, 61, 61, 60, 61, 56, 60, 56, 60, 56, 60, 59, 56, 56, 56, 18, 56, 58, 56, 53, 58, 58, 18,
        18, 18, 18, 18, 58, 58, 55, 59, 58, 18, 18, 18, 48, 59, 59, 18, 18, 18, 59, 58, 52, 54, 18, 18,
        18, 18, 53, 59, 18, 18, 62, 62, 61, 62, 60, 61, 61, 61, 61, 61, 56, 60, 60, 61, 61, 61, 60, 61,
        56, 60, 56, 60, 60, 61, 56, 60, 56, 60, 18, 18, 56, 60, 60, 61, 56, 18, 60, 60, 61, 61, 60, 60,
        18, 18, 18, 18, 18, 63, 37, 27, 28, 36, 36, 29, 63, 63, 28, 26, 26, 36, 36, 63, 36, 36, 32, 28,
        28, 26, 36, 36, 36, 36, 24, 28, 32, 26, 28, 26, 36, 26, 24, 33, 24, 24, 36, 28, 32, 24, 32, 28,
        32, 28, 28, 28, 28, 35, 32, 24, 28, 28, 28, 28, 28, 24, 26, 35, 63, 63, 63, 23, 47, 47, 26, 29,
        63, 27, 27, 27, 28, 29, 36, 27, 63, 27, 29, 29, 34, 31, 36, 30, 63, 63, 36, 29, 24, 33, 32, 35,
        28, 29, 36, 30, 33, 44, 28, 26, 26, 26, 32, 28, 32, 28, 24, 26, 35, 31, 28, 30, 24, 24, 28, 33,
        35, 31, 26, 35, 63, 29, 37, 37, 37, 47, 47, 52, 29, 41, 23, 47, 41, 47, 28, 29, 29, 47, 27, 47,
        41, 41, 33, 44, 29, 22, 27, 27, 30, 29, 34, 33, 32, 31, 28, 22, 29, 22, 44, 40, 30, 31, 30, 30,
        34, 33, 32, 24, 24, 26, 31, 25, 35, 25, 24, 28, 35, 31, 25, 25, 30, 30, 37, 63, 47, 32, 53, 53,
        49, 59, 47, 38, 47, 52, 50, 49, 33, 41, 22, 47, 47, 47, 52, 52, 44, 43, 41, 47, 23, 23, 25, 25,
        34, 33, 32, 31, 35, 40, 41, 41, 50, 49, 40, 40, 29, 25, 32, 24, 32, 34, 33, 35, 40, 40, 25, 40,
        28, 26, 22, 22, 29, 29, 63, 63, 47, 47, 51, 51, 49, 58, 55, 55, 52, 49, 44, 39, 33, 40, 22, 38,
        47, 47, 59, 53, 52, 55, 52, 47, 47, 41, 25, 31, 34, 24, 32, 35, 35, 29, 47, 42, 49, 49, 42, 42,
        41, 22, 24, 28, 32, 34, 31, 29, 42, 42, 41, 41, 35, 63, 27, 23, 63, 2, 2, 48, 48, 48, 55, 51,
        53, 59, 52, 38, 29, 44, 35, 44, 22, 41, 7, 47, 18, 59, 53, 53, 7, 52, 47, 47, 29, 29, 24, 24,
        32, 24, 29, 22, 47, 47, 52, 52, 42, 42, 47, 47, 28, 28, 24, 24, 22, 22, 47, 42, 2, 22, 32, 47,
        7, 7, 7, 41, 41, 41, 55, 55, 8, 8, 47, 47, 63, 29, 36, 36, 47, 47, 47, 7, 18, 18, 8, 8,
        7, 7, 47, 47, 47, 41, 36, 24, 34, 32, 23, 47, 47, 7, 18, 7, 33, 33, 18, 18, 18, 18, 18, 18,
        18, 18, 47, 47, 47, 47, 47, 47, 47, 47, 18, 18, 18, 7, 7, 32, 32, 32, 47, 47, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7,
    ];
    #[rustfmt::skip]
    static TO_24: [u8; 64] = [
        0, 1, 2, 3, 4, 5, 4, 4, 6, 6, 6, 7, 7, 8, 8, 9, 9, 10, 11, 10, 10, 10, 12, 13,
        14, 15, 16, 13, 17, 15, 15, 15, 0, 16, 14, 16, 15, 13, 5, 18, 12, 12, 5, 18, 19, 19, 14, 5,
        20, 20, 18, 21, 20, 22, 22, 20, 11, 21, 21, 22, 23, 23, 23, 15,
    ];
    #[rustfmt::skip]
    static TO_48: [u8; 64] = [
        0, 1, 2, 3, 4, 5, 6, 4, 7, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 18, 19, 20,
        21, 22, 23, 20, 24, 25, 26, 26, 27, 28, 21, 23, 29, 30, 31, 32, 33, 34, 35, 32, 36, 36, 21, 5,
        37, 38, 39, 40, 41, 42, 42, 41, 43, 44, 44, 45, 46, 47, 47, 25,
    ];
    let remap = match tokens {
        0..=262_144 => &TO_24,
        262_145..=700_000 => &TO_48,
        _ => return FINE,
    };
    FINE.map(|cluster| remap[cluster as usize])
}

/// Without hybrid selection or a context-plan race the initial symbol
/// counts are also the counts for every refinement and smoothing step.
pub(crate) fn finalize_default_ac(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    speed: crate::Speed,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> OwnedEntropyCode {
    let contexts = default_context_histograms(streams, num_contexts, Some(pool));
    let tokens = streams.iter().map(|s| s.len() as u64).sum::<u64>();
    let clustering = if speed.effort().ac_prefix_clustering {
        let mut clustering = AcClustering::prefix(speed);
        if let AcClustering::Prefix { final_ac, .. } = &mut clustering {
            *final_ac = speed == crate::Speed::Fastest && tokens >= 16_384;
        }
        clustering
    } else if speed == crate::Speed::UltraFast
        && num_contexts == DCT8_CONTEXTS
        && tokens <= u64::from(u32::MAX)
    {
        AcClustering::Dct8(tokens)
    } else if speed == crate::Speed::UltraFast
        && num_contexts == 2 * DCT8_CONTEXTS
        && tokens <= u64::from(u32::MAX)
    {
        AcClustering::Dct8LumaChroma(tokens)
    } else {
        AcClustering::Coarse
    };
    let cached = (tokens <= u64::from(u32::MAX)).then_some(contexts.as_slice());
    let (mut code, counts) = ac_code_from_counts(
        streams,
        std::borrow::Cow::Borrowed(&contexts),
        &mut scratch.huffman_pool,
        false,
        clustering,
        0.995,
        Some(pool),
        cached.is_some(),
    );
    // Keep the ordinary scans when the total could overflow a u32 count.
    if !code.use_prefix_code {
        if let Some(contexts) = cached {
            let mut counts =
                refine_counted_clusters(&mut code, streams, contexts, counts, pool, scratch);
            // Smoothing can replace the tables. Fit precision to the settled map.
            if let Some(smoothed) =
                smooth_context_map_with_counts(&mut code, streams, pool, scratch, cached, None)
            {
                counts = smoothed;
            }
            refine_counted_precision(&mut code, &counts, pool, scratch);
            return code;
        }
        refine_ans_bundle(
            &mut code,
            streams,
            AnsRefinement::Fast { recluster: false },
            pool,
            scratch,
            None,
            None,
        );
    }
    smooth_context_map_with_counts(&mut code, streams, pool, scratch, cached, None);
    code
}

fn default_context_histograms(
    streams: &[TokenSlice<'_>],
    num_contexts: usize,
    pool: Option<&ThreadPool>,
) -> Vec<Histogram> {
    let mut histograms = vec![Histogram::new(); num_contexts];
    if let Some(populations) = parallel_context_populations(
        streams,
        num_contexts,
        pool,
        &mut CoderScratch::lossless(),
        |token| uint_encode(token.value).0,
    ) {
        populations.for_each(|context, histogram| histograms[context] = histogram);
    } else {
        for tokens in streams {
            build_histograms(tokens, None, &mut histograms);
        }
    }
    histograms
}

fn ac_code_from_counts(
    streams: &[TokenSlice<'_>],
    contexts: std::borrow::Cow<'_, [Histogram]>,
    huffman_pool: &mut Vec<HuffmanNode>,
    select_configs: bool,
    clustering: AcClustering,
    hybrid_acceptance: f64,
    pool: Option<&ThreadPool>,
    defer_ans: bool,
) -> (OwnedEntropyCode, Vec<Histogram>) {
    let num_contexts = contexts.len();
    let mut histograms;
    let mut context_map: Vec<u8> = Vec::new();
    if let AcClustering::Prefix {
        final_ac,
        isolate_single_symbol,
        max_clusters,
    } = clustering
    {
        histograms = super::cluster::cluster_histograms_with_pool(
            final_ac,
            &contexts,
            &mut context_map,
            huffman_pool,
            isolate_single_symbol,
            max_clusters,
            pool,
        );
    } else {
        const COARSE_CLUSTERS: usize = 64;
        const { assert!(SEPARATE_CONTEXTS_LIMIT <= COARSE_CLUSTERS) };
        const NZ_CONTEXTS: usize = crate::ac_context::K_NON_ZERO_BUCKETS;
        let separate = matches!(clustering, AcClustering::Separate);
        debug_assert!(!separate || num_contexts <= SEPARATE_CONTEXTS_LIMIT);
        let mut coarse = vec![Histogram::new(); COARSE_CLUSTERS];
        let mut coarse_map = vec![0usize; num_contexts];
        let seed = match clustering {
            AcClustering::Dct8(tokens) => Some(dct8_seed(tokens).to_vec()),
            AcClustering::Dct8LumaChroma(tokens) => Some(dct8_luma_chroma_seed(tokens).to_vec()),
            _ => None,
        };
        for (context, histogram) in contexts.iter().enumerate() {
            let bucket = if separate {
                context
            } else if let Some(seed) = &seed {
                seed[context] as usize
            } else if context < NZ_CONTEXTS {
                context * (COARSE_CLUSTERS / 2) / NZ_CONTEXTS
            } else {
                let z_contexts = num_contexts - NZ_CONTEXTS;
                COARSE_CLUSTERS / 2
                    + (context - NZ_CONTEXTS) * (COARSE_CLUSTERS / 2) / z_contexts.max(1)
            };
            coarse_map[context] = bucket.min(COARSE_CLUSTERS - 1);
            let dst = &mut coarse[coarse_map[context]];
            for (out, &count) in dst.counts.iter_mut().zip(histogram.counts.iter()) {
                *out += count;
            }
            dst.total_count += histogram.total_count;
        }
        let mut dense = [u8::MAX; COARSE_CLUSTERS];
        histograms = Vec::with_capacity(COARSE_CLUSTERS);
        for (bucket, histogram) in coarse.into_iter().enumerate() {
            if histogram.total_count != 0 {
                dense[bucket] = histograms.len() as u8;
                histograms.push(histogram);
            }
        }
        if histograms.is_empty() {
            histograms.push(Histogram::new());
        }
        context_map.extend(coarse_map.into_iter().map(|bucket| {
            if dense[bucket] != u8::MAX {
                dense[bucket]
            } else {
                0
            }
        }));
    }

    drop(contexts);

    // Second walk: pick each final cluster's HybridUint config from its actual
    // token values (DEFAULT is among the candidates, so this can only move
    // where the selector's cost model says it pays), then rebuild the symbol
    // histograms under the selected configs so the prefix/rANS tables match
    // what the writer will emit.
    let num_clusters = histograms.len();
    let hybrid_uint_configs = if select_configs {
        // Every AC token contributes one symbol to these clustered counts.
        let counts: Vec<_> = histograms.iter().map(|h| h.total_count as usize).collect();
        let (samples, _) = gather_hybrid_samples::<false>(
            streams,
            &context_map,
            &counts,
            pool,
            &mut CoderScratch::lossless(),
        );
        if let Some(pool) = pool {
            samples.select_with_pool(pool, &mut CoderScratch::lossless(), hybrid_acceptance)
        } else {
            samples.select_with_acceptance(hybrid_acceptance)
        }
    } else {
        vec![HybridUintConfig::DEFAULT; num_clusters]
    };
    if hybrid_uint_configs
        .iter()
        .any(|&c| c != HybridUintConfig::DEFAULT)
    {
        histograms = clustered_histograms(
            streams,
            &context_map,
            &hybrid_uint_configs,
            pool,
            &mut CoderScratch::lossless(),
        );
    }

    let prefix_codes = build_huffman_codes(&histograms, huffman_pool);

    let mut ans = AnsCodeStorage::default();
    if ANS_ENABLED {
        let depths: Vec<[u8; ALPHABET_SIZE]> = prefix_codes.iter().map(|c| c.depths).collect();
        let selected_histograms: Vec<AnsHistogram> = histograms
            .iter()
            .map(|h| optimize_ans_histogram(&h.counts))
            .collect();
        ans.use_prefix_code = choose_use_prefix_code(&histograms, &selected_histograms, &depths);
        if !ans.use_prefix_code {
            if defer_ans {
                ans.histograms = selected_histograms;
            } else {
                ans = build_ans_storage_from_selected(&histograms, selected_histograms, pool);
            }
        }
    }

    let code = OwnedEntropyCode {
        context_map,
        prefix_codes,
        hybrid_uint_configs,
        orig_context_map: None,
        orig_num_contexts: num_contexts,
        use_prefix_code: ans.use_prefix_code,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    };
    (code, histograms)
}

pub(crate) fn build_entropy_code_no_cluster(
    tokens: &[Token],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> OwnedEntropyCode {
    let mut histograms = vec![Histogram::new(); num_contexts];
    build_histograms(tokens, None, &mut histograms);
    let context_map: Vec<u8> = (0..num_contexts as u8).collect();
    let prefix_codes = build_huffman_codes(&histograms, huffman_pool);
    let ans = AnsCodeStorage::default();
    OwnedEntropyCode {
        context_map,
        prefix_codes,
        hybrid_uint_configs: vec![HybridUintConfig::DEFAULT; num_contexts],
        orig_context_map: None,
        orig_num_contexts: num_contexts,
        use_prefix_code: ans.use_prefix_code,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    }
}

// ---------------------------------------------------------------------------
// Brotli-style Huffman-tree serialization.
// ---------------------------------------------------------------------------

const NUM_CODE_LENGTH_CODES: usize = 18;

static STORAGE_ORDER: [u8; NUM_CODE_LENGTH_CODES] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

static HUFFMAN_BIT_LENGTH_HUFFMAN_CODE_SYMBOLS: [u8; 6] = [0, 7, 3, 2, 1, 15];
static HUFFMAN_BIT_LENGTH_HUFFMAN_CODE_BITLENS: [u8; 6] = [2, 4, 3, 2, 2, 4];

fn store_huffman_tree_of_huffman_tree_to_bitmask(
    num_codes: i32,
    code_length_bitdepth: &[u8; NUM_CODE_LENGTH_CODES],
    w: &mut BitWriter,
) {
    let mut codes_to_store = NUM_CODE_LENGTH_CODES;
    if num_codes > 1 {
        while codes_to_store > 0 {
            if code_length_bitdepth[STORAGE_ORDER[codes_to_store - 1] as usize] != 0 {
                break;
            }
            codes_to_store -= 1;
        }
    }
    let mut skip_some = 0usize;
    if code_length_bitdepth[STORAGE_ORDER[0] as usize] == 0
        && code_length_bitdepth[STORAGE_ORDER[1] as usize] == 0
    {
        skip_some = 2;
        if code_length_bitdepth[STORAGE_ORDER[2] as usize] == 0 {
            skip_some = 3;
        }
    }
    w.write(2, skip_some as u64);
    for i in skip_some..codes_to_store {
        let l = code_length_bitdepth[STORAGE_ORDER[i] as usize] as usize;
        w.write(
            HUFFMAN_BIT_LENGTH_HUFFMAN_CODE_BITLENS[l] as usize,
            HUFFMAN_BIT_LENGTH_HUFFMAN_CODE_SYMBOLS[l] as u64,
        );
    }
}

fn store_huffman_tree_to_bitmask(
    huffman_tree: &[u8],
    huffman_tree_extra: &[u8],
    code_length_bitdepth: &[u8; NUM_CODE_LENGTH_CODES],
    code_length_bitdepth_symbols: &[u16; NUM_CODE_LENGTH_CODES],
    w: &mut BitWriter,
) {
    for i in 0..huffman_tree.len() {
        let ix = huffman_tree[i] as usize;
        w.write(
            code_length_bitdepth[ix] as usize,
            code_length_bitdepth_symbols[ix] as u64,
        );
        match ix {
            16 => w.write(2, huffman_tree_extra[i] as u64),
            17 => w.write(3, huffman_tree_extra[i] as u64),
            _ => {}
        }
    }
}

fn store_simple_huffman_tree(
    depths: &[u8],
    symbols: &mut [usize; 4],
    num_symbols: usize,
    max_bits: usize,
    w: &mut BitWriter,
) {
    w.write(2, 1);
    w.write(2, (num_symbols - 1) as u64);
    for i in 0..num_symbols {
        for j in (i + 1)..num_symbols {
            if depths[symbols[j]] < depths[symbols[i]] {
                symbols.swap(i, j);
            }
        }
    }
    match num_symbols {
        2 => {
            w.write(max_bits, symbols[0] as u64);
            w.write(max_bits, symbols[1] as u64);
        }
        3 => {
            w.write(max_bits, symbols[0] as u64);
            w.write(max_bits, symbols[1] as u64);
            w.write(max_bits, symbols[2] as u64);
        }
        4 => {
            w.write(max_bits, symbols[0] as u64);
            w.write(max_bits, symbols[1] as u64);
            w.write(max_bits, symbols[2] as u64);
            w.write(max_bits, symbols[3] as u64);
            w.write(1, if depths[symbols[0]] == 1 { 1 } else { 0 });
        }
        _ => unreachable!(),
    }
}

fn reverse(v: &mut [u8], start: usize, end: usize) {
    if end == 0 {
        return;
    }
    let mut s = start;
    let mut e = end - 1;
    while s < e {
        v.swap(s, e);
        s += 1;
        e -= 1;
    }
}

fn write_huffman_tree_repetitions(
    previous_value: u8,
    value: u8,
    mut repetitions: usize,
    tree_size: &mut usize,
    tree: &mut Vec<u8>,
    extra: &mut Vec<u8>,
) {
    debug_assert!(repetitions > 0);
    if previous_value != value {
        tree.push(value);
        extra.push(0);
        *tree_size += 1;
        repetitions -= 1;
    }
    if repetitions == 7 {
        tree.push(value);
        extra.push(0);
        *tree_size += 1;
        repetitions -= 1;
    }
    if repetitions < 3 {
        tree.resize(tree.len() + repetitions, value);
        extra.resize(extra.len() + repetitions, 0);
        *tree_size += repetitions;
    } else {
        repetitions -= 3;
        let start = *tree_size;
        loop {
            tree.push(16);
            extra.push((repetitions & 0x3) as u8);
            *tree_size += 1;
            repetitions >>= 2;
            if repetitions == 0 {
                break;
            }
            repetitions -= 1;
        }
        let end = *tree_size;
        reverse(tree, start, end);
        reverse(extra, start, end);
    }
}

fn write_huffman_tree_repetitions_zeros(
    mut repetitions: usize,
    tree_size: &mut usize,
    tree: &mut Vec<u8>,
    extra: &mut Vec<u8>,
) {
    if repetitions == 11 {
        tree.push(0);
        extra.push(0);
        *tree_size += 1;
        repetitions -= 1;
    }
    if repetitions < 3 {
        tree.resize(tree.len() + repetitions, 0);
        extra.resize(extra.len() + repetitions, 0);
        *tree_size += repetitions;
    } else {
        repetitions -= 3;
        let start = *tree_size;
        loop {
            tree.push(17);
            extra.push((repetitions & 0x7) as u8);
            *tree_size += 1;
            repetitions >>= 3;
            if repetitions == 0 {
                break;
            }
            repetitions -= 1;
        }
        let end = *tree_size;
        reverse(tree, start, end);
        reverse(extra, start, end);
    }
}

fn decide_over_rle_use(depth: &[u8]) -> (bool, bool) {
    let length = depth.len();
    let mut total_reps_zero = 0usize;
    let mut total_reps_nz = 0usize;
    let mut count_reps_zero = 1usize;
    let mut count_reps_nz = 1usize;
    let mut i = 0;
    while i < length {
        let value = depth[i];
        let mut reps = 1;
        let mut k = i + 1;
        while k < length && depth[k] == value {
            reps += 1;
            k += 1;
        }
        if reps >= 3 && value == 0 {
            total_reps_zero += reps;
            count_reps_zero += 1;
        }
        if reps >= 4 && value != 0 {
            total_reps_nz += reps;
            count_reps_nz += 1;
        }
        i += reps;
    }
    (
        total_reps_nz > count_reps_nz * 2,
        total_reps_zero > count_reps_zero * 2,
    )
}

fn write_huffman_tree(depth: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut new_length = depth.len();
    for i in 0..depth.len() {
        if depth[depth.len() - i - 1] == 0 {
            new_length -= 1;
        } else {
            break;
        }
    }
    let mut tree: Vec<u8> = Vec::new();
    let mut extra: Vec<u8> = Vec::new();
    let mut tree_size = 0usize;
    let (use_rle_nz, use_rle_zero) = if depth.len() > 50 {
        let (_nz, zero) = decide_over_rle_use(&depth[..new_length]);
        // NOTE: the non-zero run-length path (code 16) is disabled pending a
        // round-trip fix; it desynchronizes djxl on dense float histograms even
        // though the emitter matches libjxl. The zero path (code 17) is proven.
        (false, zero)
    } else {
        (false, false)
    };
    let mut previous_value: u8 = 8;
    let mut i = 0;
    while i < new_length {
        let value = depth[i];
        let mut reps = 1;
        if (value != 0 && use_rle_nz) || (value == 0 && use_rle_zero) {
            let mut k = i + 1;
            while k < new_length && depth[k] == value {
                reps += 1;
                k += 1;
            }
        }
        if value == 0 {
            write_huffman_tree_repetitions_zeros(reps, &mut tree_size, &mut tree, &mut extra);
        } else {
            write_huffman_tree_repetitions(
                previous_value,
                value,
                reps,
                &mut tree_size,
                &mut tree,
                &mut extra,
            );
            previous_value = value;
        }
        i += reps;
    }
    (tree, extra)
}

fn store_huffman_tree(depths: &[u8], huffman_pool: &mut Vec<HuffmanNode>, w: &mut BitWriter) {
    let (huffman_tree, huffman_tree_extra) = write_huffman_tree(depths);
    let mut histo = [0u32; NUM_CODE_LENGTH_CODES];
    for &t in &huffman_tree {
        histo[t as usize] += 1;
    }

    let mut num_codes = 0;
    let mut code_one: i32 = 0;
    for (i, &hist) in histo.iter().enumerate() {
        if hist != 0 {
            if num_codes == 0 {
                code_one = i as i32;
                num_codes = 1;
            } else if num_codes == 1 {
                num_codes = 2;
                break;
            }
        }
    }

    let mut code_length_bitdepth = [0u8; NUM_CODE_LENGTH_CODES];
    let mut code_length_bitdepth_symbols = [0u16; NUM_CODE_LENGTH_CODES];
    create_huffman_tree(&histo, 5, &mut code_length_bitdepth, huffman_pool);
    convert_bit_depths_to_symbols(&code_length_bitdepth, &mut code_length_bitdepth_symbols);

    store_huffman_tree_of_huffman_tree_to_bitmask(num_codes, &code_length_bitdepth, w);

    if num_codes == 1 {
        code_length_bitdepth[code_one as usize] = 0;
    }
    store_huffman_tree_to_bitmask(
        &huffman_tree,
        &huffman_tree_extra,
        &code_length_bitdepth,
        &code_length_bitdepth_symbols,
        w,
    );
}

fn store_var_len_u16(n: u32, w: &mut BitWriter) {
    debug_assert!(n <= 65535);
    if n == 0 {
        w.write(1, 0);
    } else {
        w.write(1, 1);
        let nbits = 31 - n.leading_zeros();
        w.write(4, nbits as u64);
        w.write(nbits as usize, (n - (1u32 << nbits)) as u64);
    }
}

fn write_prefix_code_single(
    code: &PrefixCode,
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    let mut count = 0usize;
    let mut s4: [usize; 4] = [0; 4];
    let mut length = 0usize;
    for i in 0..ALPHABET_SIZE {
        if code.depths[i] != 0 {
            if count < 4 {
                s4[count] = i;
            }
            count += 1;
            length = i + 1;
        }
    }
    let mut max_bits = 0usize;
    let mut t = length.saturating_sub(1);
    while t != 0 {
        t >>= 1;
        max_bits += 1;
    }

    if count <= 1 {
        w.write(4, 1);
        w.write(max_bits, s4[0] as u64);
        return;
    }
    if count <= 4 {
        store_simple_huffman_tree(&code.depths, &mut s4, count, max_bits, w);
    } else {
        store_huffman_tree(&code.depths[..length], huffman_pool, w);
    }
}

/// One prefix code in Brotli's format (which JPEG XL's prefix codes share) for
/// a fixed alphabet whose simple-code symbols take `alphabet_bits` bits.
/// `depths` covers the whole alphabet; a single used symbol gets depth 0.
pub(crate) fn write_brotli_prefix_code(
    depths: &[u8],
    alphabet_bits: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    let mut s4 = [0usize; 4];
    let mut count = 0usize;
    let mut length = 0usize;
    for (i, &d) in depths.iter().enumerate() {
        if d != 0 {
            if count < 4 {
                s4[count] = i;
            }
            count += 1;
            length = i + 1;
        }
    }
    match count {
        0 | 1 => {
            w.write(4, 1); // simple code, one symbol
            w.write(alphabet_bits, s4[0] as u64);
        }
        2..=4 => store_simple_huffman_tree(depths, &mut s4, count, alphabet_bits, w),
        _ => store_huffman_tree(&depths[..length], huffman_pool, w),
    }
}

/// Write a vector of prefix codes (per WritePrefixCodes in libjxl-tiny).
/// Serialize one `HybridUintConfig`.
///
/// `split_width` is `ceil_log2(log_alpha_size + 1)`: 4 bits for the prefix path
/// (`log_alpha_size = 15`) and 3 for the ANS path (`ANS_LOG_ALPHA_SIZE = 7`).
/// The `msb`/`lsb` field widths then depend on the split exponent itself, which
/// is why a config cannot simply be written as a fixed 8-bit blob.
fn write_uint_config(config: HybridUintConfig, split_width: usize, w: &mut BitWriter) {
    let split = config.split_exponent as u32;
    let msb = config.msb_in_token as u32;
    let lsb = config.lsb_in_token as u32;
    w.write(split_width, split as u64);
    let msb_width = if split == 0 {
        0
    } else {
        32 - split.leading_zeros()
    };
    w.write(msb_width as usize, msb as u64);
    let remaining = split - msb;
    let lsb_width = if remaining == 0 {
        0
    } else {
        32 - remaining.leading_zeros()
    };
    w.write(lsb_width as usize, lsb as u64);
}

pub(crate) fn write_prefix_codes(
    codes: &[PrefixCode],
    configs: &[HybridUintConfig],
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    w.write(1, 1); // use_prefix_code
    debug_assert_eq!(codes.len(), configs.len());
    for &config in configs {
        write_uint_config(config, 4, w);
    }
    // num_symbol per code.
    for code in codes.iter() {
        let mut num_symbol = 1usize;
        for i in 0..ALPHABET_SIZE {
            if code.depths[i] != 0 {
                num_symbol = i + 1;
            }
        }
        store_var_len_u16((num_symbol - 1) as u32, w);
    }
    // The actual prefix codes.
    for code in codes.iter() {
        let mut num_symbol = 1usize;
        for i in 0..ALPHABET_SIZE {
            if code.depths[i] != 0 {
                num_symbol = i + 1;
            }
        }
        if num_symbol > 1 {
            write_prefix_code_single(code, huffman_pool, w);
        }
    }
}

// Long runs are common in the fixed AC context layout.
#[inline]
fn run_length(symbols: &[u8]) -> usize {
    let value = symbols[0];
    if symbols.get(1) != Some(&value) {
        return 1;
    }
    let mut n = 2;
    while symbols[n..].first_chunk::<8>() == Some(&[value; 8]) {
        n += 8;
    }
    while symbols.get(n) == Some(&value) {
        n += 1;
    }
    n
}

/// Move-to-front transform of a context map, libjxl `MoveToFrontTransform`.
/// Long runs of one cluster become runs of symbol 0, which the prefix code then
/// codes in a fraction of a bit — the difference between ~0.66 bits and ~0.15
/// bits per entry on a map with thousands of contexts.
fn move_to_front_transform(map: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let Some(&max_value) = map.iter().max() else {
        return;
    };
    let mut mtf: Vec<u8> = (0..=max_value).collect();
    let mut pos = 0;
    while pos < map.len() {
        let value = map[pos];
        let index = mtf.iter().position(|&v| v == value).unwrap();
        out.push(index as u8);
        for i in (1..=index).rev() {
            mtf[i] = mtf[i - 1];
        }
        mtf[0] = value;
        pos += 1;
        // Repetitions are zeros after moving the first symbol.
        if map.get(pos) == Some(&value) {
            pos += run_length(&map[pos..]);
            out.resize(pos, 0);
        }
    }
}

/// Order-0 cost in bits of coding `symbols` with an optimal prefix code,
/// including a rough allowance for describing the code itself. Only used to
/// choose between the raw and MTF orderings, so relative accuracy is enough.
fn context_map_cost(symbols: &[u8]) -> f64 {
    let mut counts = [0u32; 256];
    for &s in symbols {
        counts[s as usize] += 1;
    }
    let total = symbols.len() as f64;
    let mut bits = 0.0;
    let mut used = 0.0;
    for &c in counts.iter() {
        if c != 0 {
            let p = c as f64 / total;
            bits += -(c as f64) * f_log2(p);
            used += 1.0;
        }
    }
    // A prefix code spends at least one bit per symbol; ~8 bits describe each
    // used symbol's code length.
    bits.max(total) + used * 8.0
}

/// Emit a context map, following libjxl `EncodeContextMap`: an all-zero map is
/// signaled as "simple, 0 bits per entry"; otherwise the entries are coded with
/// a prefix code, optionally after a move-to-front transform.
pub(crate) fn write_context_map(
    code: &EntropyCode,
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    let num_contexts = if code.orig_context_map.is_some() {
        code.orig_num_contexts
    } else {
        code.num_contexts
    };
    if num_contexts == 0 {
        return;
    }

    let max = *code.context_map.iter().max().unwrap_or(&0);
    if max == 0 {
        w.write(3, 1);
        return;
    }

    // The entries in signaled order.
    let ordered;
    let entries = match code.orig_context_map {
        Some(orig) => {
            ordered = orig[..code.orig_num_contexts]
                .iter()
                .map(|&context| code.context_map[context as usize])
                .collect::<Vec<_>>();
            &ordered[..]
        }
        None => code.context_map,
    };

    let mut mtf = Vec::with_capacity(entries.len());
    move_to_front_transform(entries, &mut mtf);

    // Four candidate encodings: {raw, MTF} x {plain, run-length}. MTF turns runs
    // of one cluster into runs of symbol 0, but it also *breaks* the periodic
    // repeats that run-length coding feeds on, so the two are not additive and
    // the pair has to be chosen jointly. Measured on real AC maps: plain 546 B,
    // MTF 546 B, MTF+RLE 463 B, raw+RLE 437 B.
    let raw_runs = run_length_symbols(entries);
    let mtf_runs = run_length_symbols(&mtf);

    // The order-0 estimates only rank the candidates; the pick is by exact
    // serialized size. Both estimates carry the prefix-code floor of one bit
    // per coded symbol, which a Shannon sum ignores: a 7425-entry map with two
    // clusters estimated ~145 bits for the plain coding and actually cost
    // 7449, where run-length coding takes ~240.
    static VARIANTS: [(bool, bool); 4] =
        [(false, false), (true, false), (false, true), (true, true)];
    let raw_cost = run_length_cost(&raw_runs);
    let mtf_cost = run_length_cost(&mtf_runs);
    // Each plain estimate costs at least one bit per entry. Neither
    // plain variant can reach the runner-up cutoff on a long, sparse map.
    let has_runs = raw_runs.len() < entries.len() || mtf_runs.len() < entries.len();
    const RUNNER_UP_RATIO: f64 = 1.2;
    let small = entries.len() <= 256;
    let skip_plain =
        !small && has_runs && RUNNER_UP_RATIO * raw_cost.min(mtf_cost) < entries.len() as f64;
    let estimates = if skip_plain {
        [f64::INFINITY, f64::INFINITY, raw_cost, mtf_cost]
    } else {
        [
            context_map_cost(entries),
            context_map_cost(&mtf),
            raw_cost,
            mtf_cost,
        ]
    };
    // Without a single run the run-length codings only add the LZ77 header
    // (and would recurse into this function for their two-context map).
    let mut order: Vec<usize> = if has_runs {
        vec![0, 1, 2, 3]
    } else {
        vec![0, 1]
    };
    order.shared_sort_by(|&a, &b| estimates[a].total_cmp(&estimates[b]).then(a.cmp(&b)));
    // Small maps are cheap enough to serialize every way; large ones try the
    // runner-up only when the estimates are close.
    let mut best: Option<BitWriter> = None;
    for (rank, &i) in order.iter().enumerate() {
        if !small
            && (rank >= 2 || (rank == 1 && estimates[i] > RUNNER_UP_RATIO * estimates[order[0]]))
        {
            break;
        }
        let (use_mtf, use_lz77) = VARIANTS[i];
        let mut probe = BitWriter::new();
        write_context_map_body(
            entries,
            &mtf,
            &raw_runs,
            &mtf_runs,
            use_mtf,
            use_lz77,
            huffman_pool,
            &mut probe,
        );
        if best
            .as_ref()
            .is_none_or(|b| probe.bits_written() < b.bits_written())
        {
            best = Some(probe);
        }
    }
    let best = best.expect("at least one context-map candidate");
    // Fixed-width "simple" map: is_simple=1, bits_per_entry (2 bits), entries.
    if max <= 7 {
        let bits_per_entry = (32 - u32::from(max).leading_zeros()) as usize;
        if 3 + entries.len() * bits_per_entry < best.bits_written() {
            w.write(1, 1);
            w.write(2, bits_per_entry as u64);
            for &e in entries {
                w.write(bits_per_entry, u64::from(e));
            }
            return;
        }
    }
    w.append_bits(&best);
}

#[allow(clippy::too_many_arguments)]
fn write_context_map_body(
    entries: &[u8],
    mtf: &[u8],
    raw_runs: &[RunSymbol],
    mtf_runs: &[RunSymbol],
    use_mtf: bool,
    use_lz77: bool,
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    let symbols: &[u8] = if use_mtf { mtf } else { entries };

    // is_simple = 0, use_mtf, then the histogram bundle's lz77_enabled bit.
    w.write(1, 0);
    w.write(1, u64::from(use_mtf));
    if !use_lz77 {
        w.write(1, 0);
        let tokens: Vec<Token> = symbols.iter().map(|&v| Token::new(0, v as u32)).collect();
        let ctxmap_code = optimize_prefix_codes(&tokens, vec![0u8], 1, huffman_pool);
        let ctxmap_ref = ctxmap_code.as_ref();
        write_prefix_codes(
            &ctxmap_code.prefix_codes,
            &ctxmap_code.hybrid_uint_configs,
            huffman_pool,
            w,
        );
        for t in &tokens {
            write_token(*t, &ctxmap_ref, w);
        }
        return;
    }

    // Run-length coded: literals on context 0, back-reference lengths on
    // context 0 as `LZ77_MIN_SYMBOL + length_token`, one distance symbol per
    // reference on context 1. Distance value 0 decodes as distance 1 (the
    // decoder computes `distance + 1 - num_special_distances`, and this stream
    // has no special distances), i.e. exactly a run.
    let runs = if use_mtf { mtf_runs } else { raw_runs };
    // The histograms are built by hand: an LZ77 length symbol enters the
    // alphabet directly, whereas `build_histograms` would push it through
    // `uint_encode` and leave the prefix code without a codeword for it.
    let mut histograms = vec![Histogram::new(); 2];
    for r in runs {
        match *r {
            RunSymbol::Literal(v) => {
                let (sym, _, _) = uint_encode(u32::from(v));
                histograms[0].add(sym);
            }
            RunSymbol::Copy { length_value } => {
                let (len_tok, _, _) = lz77_length_encode(length_value);
                histograms[0].add(LZ77_MIN_SYMBOL + len_tok);
                let (dsym, _, _) = uint_encode(CTXMAP_LZ77_DISTANCE);
                histograms[1].add(dsym);
            }
        }
    }
    let mut lz_context_map: Vec<u8> = Vec::new();
    cluster_histograms(&mut histograms, &mut lz_context_map, huffman_pool);
    let prefix_codes = build_huffman_codes(&histograms, huffman_pool);
    let code = OwnedEntropyCode {
        context_map: lz_context_map,
        prefix_codes,
        hybrid_uint_configs: vec![HybridUintConfig::DEFAULT; histograms.len()],
        orig_context_map: None,
        orig_num_contexts: 2,
        use_prefix_code: true,
        ans_histograms: Vec::new(),
        ans_pricing_freqs: Vec::new(),
        ans_symbols: Vec::new(),
        ans_reverse_maps: Vec::new(),
    };

    w.write(1, 1); // lz77 enabled
    // min_symbol = 64: U32 selector 3 + 15 bits of (64 - 8).
    w.write(2, 0b11);
    w.write(15, u64::from(LZ77_MIN_SYMBOL - 8));
    w.write(2, 0b00); // min_length = 3
    // length_uint_config under log_alpha_size 8: split_exp = 4, msb = 0, lsb = 0.
    w.write(4, 4);
    w.write(3, 0);
    w.write(3, 0);
    // Two contexts, so the bundle carries its own (nested) context map.
    write_entropy_code(&code.as_ref(), huffman_pool, w);

    let code_ref = code.as_ref();
    for r in runs {
        match *r {
            RunSymbol::Literal(v) => write_token(Token::new(0, u32::from(v)), &code_ref, w),
            RunSymbol::Copy { length_value } => {
                let (len_tok, len_nbits, len_bits) = lz77_length_encode(length_value);
                let sym = LZ77_MIN_SYMBOL + len_tok;
                let cluster = code_ref.context_map[0] as usize;
                let pc = &code_ref.prefix_codes[cluster];
                if pc.single_symbol {
                    w.write(len_nbits as usize, u64::from(len_bits));
                } else {
                    let d = pc.depths[sym as usize] as usize;
                    debug_assert!(d > 0, "context-map LZ77 length symbol {sym} unrepresented");
                    let data = u64::from(pc.bits[sym as usize]) | (u64::from(len_bits) << d);
                    w.write(d + len_nbits as usize, data);
                }
                write_token(Token::new(1, CTXMAP_LZ77_DISTANCE), &code_ref, w);
            }
        }
    }
}

/// Distance value for a run back-reference. The decoder reconstructs
/// `distance + 1` when the stream has no special-distance table, so 0 means
/// "copy from the immediately preceding symbol".
const CTXMAP_LZ77_DISTANCE: u32 = 0;

#[derive(Clone, Copy)]
enum RunSymbol {
    Literal(u8),
    Copy { length_value: u32 },
}

/// Split a symbol stream into literals and run back-references, mirroring the
/// AC path's distance-1 LZ77. A run of `n` equal symbols becomes one literal
/// plus a copy of `n - 1` when that clears `LZ77_MIN_LENGTH`.
fn run_length_symbols(symbols: &[u8]) -> Vec<RunSymbol> {
    let mut out: Vec<RunSymbol> = Vec::with_capacity(symbols.len());
    let mut i = 0usize;
    while i < symbols.len() {
        let len = run_length(&symbols[i..]);
        out.push(RunSymbol::Literal(symbols[i]));
        let extra = (len - 1) as u32;
        if extra >= LZ77_MIN_LENGTH {
            out.push(RunSymbol::Copy {
                length_value: extra - LZ77_MIN_LENGTH,
            });
        } else {
            out.resize(out.len() + extra as usize, RunSymbol::Literal(symbols[i]));
        }
        i += len;
    }
    out
}

/// Order-0 cost of a run-length symbol stream, on the same footing as
/// [`context_map_cost`] so the four candidates are comparable.
fn run_length_cost(runs: &[RunSymbol]) -> f64 {
    let mut counts = [0u32; 512];
    let mut extra_bits = 0.0;
    let mut distances = 0u32;
    for r in runs {
        match *r {
            RunSymbol::Literal(v) => counts[v as usize] += 1,
            RunSymbol::Copy { length_value } => {
                let (len_tok, len_nbits, _) = lz77_length_encode(length_value);
                counts[(LZ77_MIN_SYMBOL + len_tok) as usize] += 1;
                extra_bits += f64::from(len_nbits);
                distances += 1;
            }
        }
    }
    let total: u32 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let mut bits = 0.0;
    let mut used = 0.0;
    for &c in counts.iter() {
        if c != 0 {
            let p = f64::from(c) / f64::from(total);
            bits += -f64::from(c) * f_log2(p);
            used += 1.0;
        }
    }
    // The distance context costs one symbol per reference plus its own code, and
    // a second context makes the bundle carry a nested context map. The literal
    // and length symbols share one prefix code: at least one bit each.
    bits.max(f64::from(total)) + extra_bits + used * 8.0 + f64::from(distances) + 24.0
}

/// WriteContextMap + the per-bundle code parameters (prefix codes or ANS).
pub(crate) fn write_entropy_code(
    code: &EntropyCode,
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    write_context_map(code, huffman_pool, w);
    if code.use_prefix_code {
        write_prefix_codes(code.prefix_codes, code.hybrid_uint_configs, huffman_pool, w);
    } else {
        write_ans_params(code, w);
    }
}

fn write_ans_params(code: &EntropyCode, w: &mut BitWriter) {
    w.write(1, 0); // use_prefix_code = 0
    let log_alpha = code.ans_log_alpha;
    debug_assert!(log_alpha == ANS_LOG_ALPHA_SIZE || log_alpha == WIDE_LOG_ALPHA_SIZE);
    w.write(2, (log_alpha - 5) as u64); // log_alpha_size: 7, or 8 for a wide code
    let split_width = uint_config_split_width(log_alpha);
    // Per-histogram hybrid-uint config. This used to hardcode (4, 2, 0), which
    // silently contradicted `hybrid_uint_configs` the moment anything but the
    // default was selected — the header would advertise one configuration while
    // the tokens used another.
    debug_assert_eq!(code.hybrid_uint_configs.len(), code.ans_histograms.len());
    for &config in code
        .hybrid_uint_configs
        .iter()
        .take(code.ans_histograms.len())
    {
        write_uint_config(config, split_width, w);
    }
    // The normalized distributions, in clustered-histogram order.
    for histogram in code.ans_histograms.iter() {
        encode_histogram(histogram, log_alpha, w);
    }
}

#[cfg(test)]
mod mode_choice_tests {
    use super::*;

    fn built(streams: &[Vec<Token>]) -> OwnedEntropyCode {
        optimize_entropy_code_ac_streams(
            streams.iter().map(Vec::as_slice),
            1,
            &mut Vec::new(),
            false,
            crate::Speed::Slow,
            None,
        )
    }

    #[test]
    fn plain_estimate_charges_no_codeword_for_a_single_symbol_code() {
        let streams = [vec![Token::new(0, 0); 10_000]];
        let slices = [TokenSlice::from(streams[0].as_slice())];
        let (code, _) = prefix_alternative(
            &built(&streams),
            &slices,
            None,
            &mut CoderScratch::lossless(),
        );
        let mut w = BitWriter::new();
        streams[0]
            .iter()
            .for_each(|&t| write_token(t, &code.as_ref(), &mut w));
        assert_eq!(w.bits_written(), 0);
        assert_eq!(
            crate::entropy::estimate_ac_plain_bits(streams.iter().map(Vec::as_slice), &code),
            0
        );
    }
}

#[cfg(test)]
mod ans_refinement_tests {
    use super::*;

    #[test]
    fn default_dc_prices_match_ordered_token_walk() {
        // Validate the binary precision bound for every possible ANS frequency.
        for freq in 1..=ANS_TAB_SIZE {
            let price = super::super::ANS_LOG_TAB_SIZE as f32
                - crate::adaptive_quant::dirty_log2f(freq as f32);
            assert_eq!((price * (1 << 21) as f32).fract(), 0.);
        }
        let pool = ThreadPool::new_lossless(1);
        let tokens: Vec<_> = (0..32768u32)
            .map(|i| {
                let v = match i % 37 {
                    0 => u32::MAX,
                    1..=5 => i.wrapping_mul(369_273),
                    _ => 0,
                };
                Token::new(i % 17, v)
            })
            .collect();
        for speed in [crate::Speed::UltraFast, crate::Speed::Fastest] {
            for len in [1, 51, tokens.len()] {
                let pieces = || tokens[..len].chunks(4091).chain([&tokens[..0]]);
                let (code, cost) =
                    optimize_dc_streams(pieces(), 20, None, &mut Vec::new(), speed, &pool);
                let first = pieces().next().unwrap();
                let counts = default_context_histograms(&[first.into()], 20, None);
                let (cached, cached_cost) = optimize_dc_streams(
                    pieces(),
                    20,
                    Some((1, counts)),
                    &mut Vec::new(),
                    speed,
                    &pool,
                );
                assert_eq!(cached.context_map, code.context_map);
                assert_eq!(cached_cost, cost);
                assert_eq!(cached.use_prefix_code, code.use_prefix_code);
                assert_eq!(
                    cost,
                    Some(crate::entropy::estimate_ac_plain_bits(pieces(), &code))
                );
            }
        }
    }

    #[test]
    fn dct8_seed_counts_and_nesting_at_boundaries() {
        let mut previous = dct8_seed(0);
        for (start, end, clusters) in [
            (0, 98_304, 24),
            (98_305, 262_144, 32),
            (262_145, 524_288, 40),
            (524_289, u64::from(u32::MAX), 56),
        ] {
            let seed = dct8_seed(start);
            assert_eq!(seed, dct8_seed(end));
            assert_eq!(
                seed.len(),
                crate::ac_context::AcCtxPlan::dct8_only().num_ac_contexts()
            );
            let mut parent = vec![None; clusters];
            for (cluster, coarse) in seed.into_iter().zip(previous) {
                let slot = &mut parent[usize::from(cluster)];
                assert_eq!(*slot.get_or_insert(coarse), coarse);
            }
            assert!(parent.iter().all(Option::is_some));
            previous = seed;
        }
    }

    #[test]
    fn dct8_luma_chroma_seed_counts_and_nesting_at_boundaries() {
        let mut previous = dct8_luma_chroma_seed(0);
        for (start, end, clusters) in [
            (0, 262_144, 24),
            (262_145, 700_000, 48),
            (700_001, u64::from(u32::MAX), 64),
        ] {
            let seed = dct8_luma_chroma_seed(start);
            assert_eq!(seed, dct8_luma_chroma_seed(end));
            assert_eq!(
                seed.len(),
                crate::ac_context::AcCtxPlan::dct8_luma_chroma().num_ac_contexts()
            );
            let mut parent = vec![None; clusters];
            for (cluster, coarse) in seed.into_iter().zip(previous) {
                let slot = &mut parent[usize::from(cluster)];
                assert_eq!(*slot.get_or_insert(coarse), coarse);
            }
            assert!(parent.iter().all(Option::is_some));
            previous = seed;
        }
    }

    #[test]
    fn default_ac_tables_match_final_context_populations() {
        let mut scratch = CoderScratch::lossless();
        let pool = ThreadPool::new_lossless(1);
        let tokens: Vec<_> = (0..100_000u32)
            .map(|i| {
                // Skewed frequencies, unused contexts and values needing extra bits.
                let value = match i % 11 {
                    0 => i % 8192,
                    1..=4 => i % 3,
                    _ => 0,
                };
                Token::new(i % 473, value)
            })
            .collect();
        let streams: Vec<_> = tokens.chunks(16_384).map(TokenSlice::from).collect();
        let code = finalize_default_ac(&streams, 495, crate::Speed::UltraFast, &pool, &mut scratch);
        assert!(!code.use_prefix_code);
        let counts = clustered_histograms(
            &streams,
            &code.context_map,
            &code.hybrid_uint_configs,
            None,
            &mut scratch,
        );
        // Rebuild from the original token stream under the accepted map. Any
        // stale pre-smoothing population or reverse lookup changes this result.
        let (expected, _, reverse) = build_ans_code_parts(&counts, true);
        assert_eq!(code.ans_histograms.len(), expected.len());
        for (actual, table) in code.ans_histograms.iter().zip(expected) {
            assert_eq!(actual.freqs, table.freqs);
        }
        assert_eq!(code.ans_reverse_maps, reverse);
    }

    #[test]
    fn joint_literal_limits_match_separate_searches() {
        let incumbent = HybridUintConfig::DEFAULT;
        for (values, max) in [
            (vec![], 0),
            (vec![0; 128], 0),
            ((0..63).collect(), 63),
            ([0, 1, 64, 83, 600, 601, 730, 2900].repeat(32), 2900),
            // Unsampled maximum still constrains both searches.
            ([0, 1, 9, 17, 94].repeat(20), 65535),
        ] {
            for stride in [1, 5] {
                let limits = [64, 84];
                let joint =
                    select_free_config::<ALPHABET_SIZE, 2>(&values, stride, incumbent, max, limits);
                for (limit, (config, cost)) in limits.into_iter().zip(joint) {
                    let [(expected, bits)] = select_free_config::<ALPHABET_SIZE, 1>(
                        &values,
                        stride,
                        incumbent,
                        max,
                        [limit],
                    );
                    assert_eq!(config, expected);
                    assert_eq!(cost.to_bits(), bits.to_bits());
                }
            }
        }
    }

    #[test]
    fn free_config_keeps_literals_under_the_limit_and_never_costs_more() {
        // A cluster of a few exact large values next to many zeros: the
        // default configuration sends ten payload bits per large value.
        let mut values = vec![0u32; 4000];
        for (i, value) in values.iter_mut().enumerate() {
            if i % 5 == 0 {
                *value = [600, 601, 730, 2900][i / 5 % 4];
            }
        }
        let max = 2900;
        let search = |config, limit| {
            select_free_config::<ALPHABET_SIZE, 1>(&values, 1, config, max, [limit])[0]
        };
        let cost_of = |config| search(config, 0).1;
        let default_cost = cost_of(HybridUintConfig::DEFAULT);
        for limit in [64, 84] {
            let (config, cost) = search(HybridUintConfig::DEFAULT, limit);
            assert!(cost <= default_cost, "{limit}: {cost} > {default_cost}");
            assert_ne!(config, HybridUintConfig::DEFAULT, "{limit}");
            for &value in &values {
                assert!(uint_encode_with_config(value, config).0 < limit, "{limit}");
            }
            // The returned cost is the configuration's own.
            assert_eq!(cost, cost_of(config));
        }
        // No candidate fits under a limit the default itself exceeds.
        assert_eq!(
            search(HybridUintConfig::DEFAULT, 8).0,
            HybridUintConfig::DEFAULT
        );
    }

    fn code_for(
        tokens: &[Token],
        map: Vec<u8>,
        configs: Vec<HybridUintConfig>,
    ) -> OwnedEntropyCode {
        let mut histograms = vec![Histogram::new(); configs.len()];
        for token in tokens {
            let h = map[token.context as usize] as usize;
            histograms[h].add(uint_encode_with_config(token.value, configs[h]).0);
        }
        let ans = build_ans_storage(&histograms, None);
        OwnedEntropyCode {
            orig_num_contexts: map.len(),
            context_map: map,
            prefix_codes: build_huffman_codes(&histograms, &mut Vec::new()),
            hybrid_uint_configs: configs,
            orig_context_map: None,
            use_prefix_code: false,
            ans_histograms: ans.histograms,
            ans_pricing_freqs: ans.pricing_freqs,
            ans_symbols: ans.symbols,
            ans_reverse_maps: ans.reverse_maps,
        }
    }

    fn bundle(code: &OwnedEntropyCode) -> AnsBundleRef<'_> {
        AnsBundleRef {
            context_map: &code.context_map,
            configs: &code.hybrid_uint_configs,
            histograms: &code.ans_histograms,
            symbols: &code.ans_symbols,
            reverse_maps: &code.ans_reverse_maps,
        }
    }

    fn serialized(code: &OwnedEntropyCode, streams: &[TokenSlice<'_>]) -> (usize, Vec<u8>) {
        let mut writer = BitWriter::new();
        write_entropy_code(&code.as_ref(), &mut Vec::new(), &mut writer);
        for tokens in streams {
            super::super::ans::write_ans_tokens(
                tokens,
                &code.context_map,
                &code.ans_symbols,
                &code.ans_reverse_maps,
                &code.hybrid_uint_configs,
                &mut writer,
            );
        }
        let bits = writer.bits_written();
        writer.zero_pad_to_byte();
        (bits, writer.into_bytes())
    }

    #[test]
    fn exact_comparison_handles_different_integer_configs_and_maps() {
        let tokens: Vec<_> = (0..20_000)
            .map(|i| Token::new(i % 3, (i * 73 + i / 11) % 4096))
            .collect();
        let first = code_for(&tokens, vec![0, 1, 0], vec![HybridUintConfig::DEFAULT; 2]);
        let second = code_for(
            &tokens,
            vec![1, 0, 2],
            vec![
                HYBRID_CANDIDATES[0],
                HYBRID_CANDIDATES[7],
                HYBRID_CANDIDATES[11],
            ],
        );
        // An uneven large first stream followed by small streams exercises
        // work stealing; every boundary still starts a distinct ANS state.
        let split = tokens.len() / 2;
        let mut streams: Vec<TokenSlice<'_>> = std::iter::once(&tokens[..split])
            .chain(tokens[split..].chunks(997))
            .map(TokenSlice::from)
            .collect();
        streams.push(TokenSlice::Wide(&[]));
        let expected = (
            serialized(&first, &streams).0,
            serialized(&second, &streams).0,
        );
        for threads in [1, 4, 12] {
            assert_eq!(
                exact_ans_bundle_bits_pair(
                    &streams,
                    3,
                    &bundle(&first),
                    &bundle(&second),
                    &ThreadPool::new_lossless(threads),
                    &mut CoderScratch::lossless(),
                ),
                expected
            );
        }
    }

    #[test]
    fn empty_and_single_context_bundles_are_rate_safe() {
        let pool = ThreadPool::new_lossless(1);
        let mut scratch = CoderScratch::lossless();
        for tokens in [vec![], vec![Token::new(2, 3); 1000]] {
            let streams = [TokenSlice::from(tokens.as_slice())];
            let mut code = code_for(&tokens, vec![0; 7], vec![HybridUintConfig::DEFAULT]);
            let before = serialized(&code, &streams);
            for refinement in [
                AnsRefinement::Fast { recluster: false },
                AnsRefinement::Slow,
            ] {
                assert!(!refine_ans_clusters(
                    &mut code,
                    streams,
                    refinement,
                    &pool,
                    &mut scratch
                ));
                assert_eq!(serialized(&code, &streams), before);
            }
            // ExtraSlow may reduce the integer-config header even for a
            // single-symbol distribution; the complete bundle must not grow.
            refine_ans_clusters(
                &mut code,
                streams,
                AnsRefinement::ExtraSlow,
                &pool,
                &mut scratch,
            );
            assert!(serialized(&code, &streams).0 <= before.0);
        }
    }

    #[test]
    fn shared_row_prices_preserve_symbol_order() {
        let mut counts = vec![Histogram::new(); 7];
        for (h, width) in counts
            .iter_mut()
            .zip([0, 1, 2, 7, 16, 31, ALPHABET_SIZE - 1])
        {
            for i in (0..width).rev().step_by(2) {
                h.counts[i] = (i * 13 + 1) as u32;
                h.total_count += h.counts[i];
            }
        }
        let rows = ContextRows::from_histograms(&counts);
        let used = [1, 2, 3, 4, 5, 6];
        for n in [8, 9, 15, 16, 33, 63, 64] {
            let mut prices: Vec<[f32; ALPHABET_SIZE]> = (0..n)
                .map(|c| core::array::from_fn(|i| ((i * 7 + c) % 21) as f32 / 13.0))
                .collect();
            // A cluster emptied by an earlier iteration costs infinity.
            prices[4].fill(f32::INFINITY);
            let mut cost = vec![0.0; n * used.len()];
            price_shared_rows(&rows, &used, ALPHABET_SIZE - 1, &prices, &mut cost);
            for (actual, &context) in cost.chunks_exact(n).zip(&used) {
                for (&bits, price) in actual.iter().zip(&prices) {
                    let expected = rows
                        .row(context)
                        .iter()
                        .zip(price)
                        .map(|(&count, &price)| count as f32 * price)
                        .sum::<f32>();
                    assert_eq!(bits.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn prepared_move_prices_preserve_each_delta() {
        let mut prices = MovePrices::new();
        let log = |n| if n == 0 { 0.0 } else { xlog2x(n) };
        for total in [1u32, 17, 65535, 65536, 100_003] {
            let mut moved = Histogram::new();
            moved.counts[0] = total;
            moved.counts[7] = 1;
            moved.counts[ALPHABET_SIZE - 1] = 3;
            moved.total_count = total + 4;
            for whole in [true, false] {
                let mut source = moved.clone();
                if !whole {
                    source.add(0);
                    source.add(3);
                }
                for populated in [true, false] {
                    let mut target = Histogram::new();
                    if populated {
                        target.add(7);
                        target.add(3);
                    }
                    prices.prepare(&source, &moved);
                    let mut delta = log(source.total_count - moved.total_count)
                        + log(target.total_count + moved.total_count)
                        - log(source.total_count)
                        - log(target.total_count);
                    if whole {
                        delta -= ANS_CLUSTER_PROXY_BASE_BITS;
                    }
                    if !populated {
                        delta += ANS_CLUSTER_PROXY_BASE_BITS;
                    }
                    for ((n, t), m) in source
                        .counts
                        .into_iter()
                        .zip(target.counts)
                        .zip(moved.counts)
                    {
                        if m == 0 {
                            continue;
                        }
                        delta -= log(n - m) + log(t + m) - log(n) - log(t);
                        if n == m {
                            delta -= ANS_CLUSTER_PROXY_SYMBOL_BITS;
                        }
                        if t == 0 {
                            delta += ANS_CLUSTER_PROXY_SYMBOL_BITS;
                        }
                    }
                    assert_eq!(prices.delta(&target).to_bits(), delta.to_bits());
                }
            }
        }
    }

    #[test]
    fn clustered_counts_match_individual_symbols() {
        let configs = HYBRID_CANDIDATES;
        let map: Vec<_> = (0..2 * configs.len())
            .map(|i| (i % configs.len()) as u8)
            .collect();
        let tokens: Vec<_> = (0..256)
            .flat_map(|v| (0..map.len()).map(move |c| Token::new(c as u32, v)))
            .collect();
        let mut scratch = CoderScratch::lossless();
        // Exercise both sides of the batching threshold, including values
        // 63 and 64 that can encode to the same symbol as adjacent values.
        for len in [0, 64 * configs.len() - 1, 64 * configs.len(), tokens.len()] {
            let streams: Vec<_> = tokens[..len].chunks(103).map(TokenSlice::from).collect();
            let mut expected = vec![Histogram::new(); configs.len()];
            for t in &tokens[..len] {
                let cluster = map[t.context as usize] as usize;
                expected[cluster].add(uint_encode_with_config(t.value, configs[cluster]).0);
            }
            let counts = clustered_histograms(&streams, &map, &configs, None, &mut scratch);
            assert_eq!(counts.len(), expected.len());
            for (actual, want) in counts.iter().zip(expected) {
                assert_eq!(actual.total_count, want.total_count);
                assert_eq!(actual.counts, want.counts);
            }
        }
    }

    #[test]
    fn replacement_dc_counts_match_separate_recount_and_refinement() {
        let mut scratch = CoderScratch::lossless();
        let pool = ThreadPool::new_lossless(if cfg!(target_family = "wasm") { 1 } else { 2 });
        let configs = vec![
            HybridUintConfig::DEFAULT,
            HybridUintConfig {
                split_exponent: 3,
                msb_in_token: 1,
                lsb_in_token: 2,
            },
        ];
        let tokens: Vec<_> = (0..8192)
            .map(|i| Token::new(i % 4, (i * 17) % 123))
            .collect();
        let streams: Vec<_> = tokens.chunks(999).map(TokenSlice::from).collect();
        let map = vec![0, 1, 1, 0, 0];
        let counted = clustered_histograms(&streams, &map, &configs, None, &mut scratch);
        let mut code = code_for(&tokens, map, configs);
        for prefix in [false, true] {
            code.use_prefix_code = prefix;
            for mode in [
                AnsRefinement::Fast { recluster: false },
                AnsRefinement::FastNoRace,
                AnsRefinement::Slow,
            ] {
                let mut reference = entropy_code_from_histograms(
                    &counted,
                    code.context_map.clone(),
                    code.hybrid_uint_configs.clone(),
                    code.orig_num_contexts,
                    prefix,
                    &pool,
                    &mut scratch,
                );
                refine_entropy_bundle(
                    &mut reference,
                    streams.iter().copied(),
                    mode,
                    &pool,
                    &mut scratch,
                );
                let actual =
                    recount_entropy_code(&code, streams.iter().copied(), mode, &pool, &mut scratch)
                        .unwrap();
                let header = |c: &OwnedEntropyCode| {
                    let mut w = BitWriter::new();
                    write_entropy_code(&c.as_ref(), &mut Vec::new(), &mut w);
                    let len = w.bits_written();
                    w.zero_pad_to_byte();
                    (len, w.into_bytes())
                };
                assert_eq!(header(&actual), header(&reference));
                assert_eq!(actual.ans_reverse_maps, reference.ans_reverse_maps);
                assert_eq!(actual.ans_pricing_freqs, reference.ans_pricing_freqs);
            }
        }
        // The old hybrid configuration cannot encode this residual.
        let oversized = [Token::new(1, 1 << 24)];
        assert!(
            recount_entropy_code(
                &code,
                [&oversized[..]],
                AnsRefinement::Slow,
                &pool,
                &mut scratch
            )
            .is_none()
        );
    }

    #[test]
    fn refinement_counts_follow_the_winning_map() {
        let mut scratch = CoderScratch::lossless();
        let pool = ThreadPool::new_lossless(1);
        let tokens: Vec<_> = (0..8192).map(|i| Token::new(i % 4, i % 4 * 100)).collect();
        let streams: Vec<_> = tokens.chunks(999).map(TokenSlice::from).collect();
        for refinement in [AnsRefinement::Fast { recluster: true }, AnsRefinement::Slow] {
            let mut code = code_for(&tokens, vec![0; 4], vec![HybridUintConfig::DEFAULT]);
            // First split a mixed cluster, then run the search again on
            // that winner, where the same proposal cannot beat itself.
            for round in 0..2 {
                let initial = clustered_histograms(
                    &streams,
                    &code.context_map,
                    &code.hybrid_uint_configs,
                    None,
                    &mut scratch,
                );
                let (changed, counts) = refine_ans_bundle(
                    &mut code,
                    &streams,
                    refinement,
                    &pool,
                    &mut scratch,
                    Some(initial),
                    None,
                );
                assert_eq!(changed, round == 0);
                assert!(code.hybrid_uint_configs.len() > 1);
                let expected = clustered_histograms(
                    &streams,
                    &code.context_map,
                    &code.hybrid_uint_configs,
                    None,
                    &mut scratch,
                );
                assert_eq!(counts.len(), expected.len());
                for (actual, want) in counts.iter().zip(expected) {
                    assert_eq!(actual.total_count, want.total_count);
                    assert_eq!(actual.counts, want.counts);
                }
            }
        }
    }

    #[test]
    fn reused_counts_match_token_scans() {
        let mut scratch = CoderScratch::lossless();
        let tokens: Vec<_> = (0..140_000u32)
            .map(|i| {
                let value = if i % 3 == 0 {
                    7
                } else {
                    i.wrapping_mul(349_933) % 16385
                };
                Token::new(i % 3, value)
            })
            .collect();
        let mut streams: Vec<_> = tokens.chunks(19411).map(TokenSlice::from).collect();
        streams.push(TokenSlice::from(&tokens[..0]));
        let alt = HybridUintConfig {
            split_exponent: 3,
            msb_in_token: 1,
            lsb_in_token: 1,
        };
        for threads in [1, 4] {
            let pool = ThreadPool::new_lossless(threads);
            let contexts = default_context_histograms(&streams, 6, Some(&pool));
            let cached = ContextRows::from_histograms(&contexts);
            let scanned = ContextRows::count(
                &streams,
                6,
                &[HybridUintConfig::DEFAULT],
                &pool,
                &mut scratch,
            );
            assert_eq!(cached.offsets, scanned[0].offsets);
            assert_eq!(cached.counts, scanned[0].counts);
            for config in [alt, HybridUintConfig::DEFAULT] {
                let code = code_for(
                    &tokens,
                    vec![0, 1, 2, 1, 0, 0],
                    vec![HybridUintConfig::DEFAULT, config, config],
                );
                let (prefix, counts) =
                    prefix_alternative(&code, &streams, Some(&pool), &mut scratch);
                for candidate in [&prefix, &code] {
                    assert_eq!(
                        counted_payload_bits(candidate, &counts, streams.len()),
                        crate::entropy::estimate_ac_plain_bits_pooled(
                            &streams,
                            candidate,
                            Some(&pool)
                        )
                    );
                }
            }
        }
    }

    #[test]
    fn batch_context_counts_survive_moves_and_cluster_compaction() {
        let alt = HybridUintConfig {
            split_exponent: 3,
            msb_in_token: 1,
            lsb_in_token: 0,
        };
        let tokens: Vec<_> = (0..400)
            .map(|i| Token::new(i % 4, if i % 5 == 0 { 0 } else { i * 9 }))
            .collect();
        let streams: Vec<TokenSlice<'_>> = tokens.chunks(17).map(TokenSlice::from).collect();
        for other in [HybridUintConfig::DEFAULT, alt] {
            let mut code = code_for(
                &tokens,
                vec![0, 1, 2, 0, 1],
                vec![HybridUintConfig::DEFAULT, other, HybridUintConfig::DEFAULT],
            );
            let contexts = batch_context_counts(&code, &streams);
            for compact in [false, true] {
                if compact {
                    code.context_map = vec![1, 0, 1, 1, 0];
                    code.hybrid_uint_configs = vec![other, HybridUintConfig::DEFAULT];
                }
                let expected = clustered_histograms(
                    &streams,
                    &code.context_map,
                    &code.hybrid_uint_configs,
                    None,
                    &mut CoderScratch::lossless(),
                );
                let actual = sum_context_counts(&code, &contexts);
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert_eq!(a.counts, b.counts);
                    assert_eq!(a.total_count, b.total_count);
                }
            }
        }
    }

    #[test]
    fn precision_refinement_reduces_wire_cost_without_changing_token_mapping() {
        let mut accepted = 0;
        for scale in [100, 1000, 10_000] {
            let mut tokens = Vec::new();
            for value in 0..64 {
                for _ in 0..(scale / (value + 1)) {
                    tokens.push(Token::new(value % 3, value));
                }
            }
            let streams: Vec<TokenSlice<'_>> = tokens.chunks(997).map(TokenSlice::from).collect();
            let initial = code_for(&tokens, vec![0, 1, 2], vec![HybridUintConfig::DEFAULT; 3]);
            let before = serialized(&initial, &streams);
            let mut expected = None;
            for threads in [1, 4] {
                let mut code = code_for(&tokens, vec![0, 1, 2], vec![HybridUintConfig::DEFAULT; 3]);
                let (changed, _) = refine_ans_precisions(
                    &mut code,
                    &streams,
                    &ThreadPool::new_lossless(threads),
                    &mut CoderScratch::lossless(),
                    &mut AnsIncumbent::default(),
                    None,
                );
                let after = serialized(&code, &streams);
                if changed {
                    assert!(after.0 < before.0);
                    accepted += 1;
                } else {
                    assert_eq!(after, before);
                }
                assert_eq!(code.context_map, initial.context_map);
                assert_eq!(code.hybrid_uint_configs, initial.hybrid_uint_configs);
                assert_eq!(code.ans_pricing_freqs, initial.ans_pricing_freqs);
                if let Some(expected) = &expected {
                    assert_eq!(&after, expected);
                } else {
                    expected = Some(after);
                }
            }
        }
        assert!(accepted > 0);
    }
}

#[cfg(test)]
mod context_map_tests {
    use super::*;
    use crate::lz77_ac::{LZ77_MIN_LENGTH, lz77_length_encode};

    /// Decode a run-length stream the way the JXL reader does: a copy of
    /// `length` symbols from distance 1, i.e. repeat the previous symbol.
    fn decode(runs: &[RunSymbol]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for r in runs {
            match *r {
                RunSymbol::Literal(v) => out.push(v),
                RunSymbol::Copy { length_value } => {
                    let length = length_value + LZ77_MIN_LENGTH;
                    let last = *out.last().expect("copy with empty history");
                    out.resize(out.len() + length as usize, last);
                }
            }
        }
        out
    }

    /// The run splitter and the decoder's copy semantics have to agree exactly;
    /// an off-by-one in the length offset silently corrupts the context map,
    /// which then mis-assigns every histogram in the frame.
    #[test]
    fn run_length_round_trips() {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7],
            vec![1, 1, 1],
            vec![1, 1, 1, 1],
            vec![0; 40],
            vec![3, 3, 3, 3, 9, 9, 1, 2, 3, 4, 4, 4, 4, 4, 4],
            (0..200u32).map(|i| (i % 5) as u8).collect(),
            (0..200u32).map(|i| if i < 100 { 2 } else { 0 }).collect(),
        ];
        for case in cases {
            let runs = run_length_symbols(&case);
            assert_eq!(decode(&runs), case, "round trip failed for {case:?}");
        }
    }

    /// Every length symbol the encoder can emit must survive the hybrid-uint
    /// split it is written with.
    #[test]
    fn run_lengths_encode_within_the_alphabet() {
        let long: Vec<u8> = vec![4; 5000];
        for r in run_length_symbols(&long) {
            if let RunSymbol::Copy { length_value } = r {
                let (tok, nbits, bits) = lz77_length_encode(length_value);
                assert!(tok < 64, "length token {tok} escapes the alphabet");
                assert!(nbits <= 32);
                if nbits < 32 {
                    assert!(bits >> nbits == 0, "extra bits overflow the field");
                }
            }
        }
    }

    #[test]
    fn repeated_map_entries_match_individual_moves() {
        let map: Vec<_> = (1..=130)
            .flat_map(|i| std::iter::repeat_n((i % 17) as u8, i))
            .collect();
        let mut table: Vec<u8> = (0..17).collect();
        let mut encoded = Vec::new();
        move_to_front_transform(&map, &mut encoded);
        assert_eq!(encoded.len(), map.len());
        for (&value, &index) in map.iter().zip(&encoded) {
            assert_eq!(table.remove(index as usize), value);
            table.insert(0, value);
        }
        assert_eq!(decode(&run_length_symbols(&encoded)), encoded);
        assert_eq!(decode(&run_length_symbols(&map)), map);
    }

    #[test]
    fn move_to_front_is_a_permutation_preserving_transform() {
        let src: Vec<u8> = vec![3, 3, 1, 0, 0, 2, 3, 1, 1, 1, 4];
        let mut mtf = Vec::new();
        move_to_front_transform(&src, &mut mtf);
        assert_eq!(mtf.len(), src.len());
        // Invert it: the same table walk, reading indices back to values.
        let max = *src.iter().max().unwrap();
        let mut table: Vec<u8> = (0..=max).collect();
        let back: Vec<u8> = mtf
            .iter()
            .map(|&i| {
                let v = table[i as usize];
                table.remove(i as usize);
                table.insert(0, v);
                v
            })
            .collect();
        assert_eq!(back, src);
    }

    #[test]
    fn config_bit_cost_matches_serializer() {
        for config in HYBRID_CANDIDATES {
            for split_width in [3, 4] {
                let mut writer = BitWriter::new();
                write_uint_config(config, split_width, &mut writer);
                assert_eq!(
                    writer.bits_written(),
                    hybrid_uint_config_bits(config, split_width)
                );
            }
        }
    }
}

#[cfg(test)]
mod sampled_hybrid_tests {
    use super::*;

    #[test]
    fn packed_context_populations_handle_full_alphabets_with_limited_scratch() {
        // Two MiB of bins per partition: eight initial work items must be
        // grouped into four count buffers to respect the eight MiB budget.
        let contexts = 4096;
        let tokens: Vec<_> = (0..contexts * ALPHABET_SIZE)
            .map(|i| {
                Token::new(
                    (contexts - 1 - i / ALPHABET_SIZE) as u32,
                    (i % ALPHABET_SIZE) as u32,
                )
            })
            .collect();
        let pool = ThreadPool::new_lossless(12);
        let populations = parallel_context_populations(
            &[TokenSlice::from(&tokens)],
            contexts,
            Some(&pool),
            &mut CoderScratch::lossless(),
            |token| token.value,
        )
        .unwrap();
        assert_eq!(populations.counts.len(), contexts * ALPHABET_SIZE);
        let mut visited = 0;
        populations.for_each(|context, histogram| {
            assert_eq!(context, visited);
            assert_eq!(histogram.counts, [1; ALPHABET_SIZE]);
            assert_eq!(histogram.total_count, ALPHABET_SIZE as u32);
            visited += 1;
        });
        assert_eq!(visited, contexts);
    }

    #[test]
    fn lossless_hybrid_search_minimizes_final_ans_cost_without_length_collisions() {
        // Empty clusters, single symbols, skewed residuals, and large values
        // that disqualify configs sharing the LZ77 length alphabet.
        let values: Vec<Vec<u32>> = std::iter::once(Vec::new())
            .chain((0..24).map(|shape| {
                (0..2048)
                    .map(|i| {
                        if shape == 0 {
                            0
                        } else if i % (shape + 1) == 0 {
                            ((i * 731) % (1 << (shape % 14))) as u32
                        } else {
                            (i % (shape + 1)) as u32
                        }
                    })
                    .collect()
            }))
            .collect();
        for stride in [1, 17] {
            let samples = HybridUintSamples::from_parts(values.clone(), vec![stride; values.len()]);
            let selected = samples.select_exhaustive(64);
            for (values, config) in values.iter().zip(selected) {
                if values.is_empty() {
                    assert_eq!(config, HybridUintConfig::DEFAULT);
                    continue;
                }
                let cost = |config| {
                    let mut counts = [0u32; ALPHABET_SIZE];
                    let mut extra = 0u64;
                    for &value in values {
                        let (symbol, bits, _) = uint_encode_with_config(value, config);
                        if symbol >= 64 {
                            return f64::INFINITY;
                        }
                        counts[symbol as usize] += stride as u32;
                        extra += bits as u64 * stride as u64;
                    }
                    let base = optimize_ans_histogram(&counts);
                    let table = refine_ans_histogram_precision(&counts, &base).unwrap_or(base);
                    super::super::ans::ans_data_bits(&counts, &table.freqs)
                        + super::super::ans::ans_table_bits(&table)
                        + extra as f64
                        + hybrid_uint_config_bits(config, 3) as f64
                };
                let chosen = cost(config);
                assert!(chosen.is_finite());
                for candidate in HYBRID_CANDIDATES {
                    assert!(
                        chosen <= cost(candidate) + 1e-6,
                        "{config:?} vs {candidate:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn expanded_hybrid_search_checks_unsampled_maximum() {
        // The bounded probe sees only small residuals. A large outlier outside
        // the sample must still rule out configs exceeding the ANS alphabet.
        let values: Vec<_> = (0..8192).map(|i| i % 7).collect();
        let maximum = u32::MAX;
        let selected = select_expanded_config(&values, 17, HybridUintConfig::DEFAULT, maximum);
        assert!(selected.msb_in_token + selected.lsb_in_token <= selected.split_exponent);
        for value in values.into_iter().chain([maximum]) {
            assert!(uint_encode_with_config(value, selected).0 < ALPHABET_SIZE as u32);
        }
        assert_eq!(select_expanded_config(&[], 1, selected, maximum), selected,);
    }
}

/// `tokens` under `code` as the decoder reads a standalone stream: the
/// `no_lz77` bit, the code and the tokens in the code's mode.
fn serialize_token_stream(
    tokens: &[Token],
    code: &OwnedEntropyCode,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> BitWriter {
    let mut w = BitWriter::new();
    let code = code.as_ref();
    w.write(1, 0); // no LZ77
    write_entropy_code(&code, huffman_pool, &mut w);
    if code.use_prefix_code {
        for &t in tokens {
            write_token(t, &code, &mut w);
        }
    } else {
        super::ans::write_ans_tokens(
            tokens,
            code.context_map,
            code.ans_symbols,
            code.ans_reverse_maps,
            code.hybrid_uint_configs,
            &mut w,
        );
    }
    w
}

/// `code` with its clusters and hybrid-uint configs in the other coding
/// mode (prefix codes for a rANS code, rANS tables for a prefix code),
/// recounted on `tokens`.
fn flipped_mode_code(
    tokens: &[Token],
    code: &OwnedEntropyCode,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> OwnedEntropyCode {
    let configs = &code.hybrid_uint_configs;
    let mut histograms = vec![Histogram::new(); configs.len()];
    for t in tokens {
        let cluster = code.context_map[t.context as usize] as usize;
        histograms[cluster].add(uint_encode_with_config(t.value, configs[cluster]).0);
    }
    let ans = if code.use_prefix_code {
        let selected: Vec<AnsHistogram> = histograms
            .iter()
            .map(|h| optimize_ans_histogram(&h.counts))
            .collect();
        build_ans_storage_from_selected(&histograms, selected, None)
    } else {
        AnsCodeStorage::default()
    };
    OwnedEntropyCode {
        context_map: code.context_map.clone(),
        prefix_codes: if code.use_prefix_code {
            code.prefix_codes.clone()
        } else {
            build_huffman_codes(&histograms, huffman_pool)
        },
        hybrid_uint_configs: configs.clone(),
        orig_context_map: code.orig_context_map.clone(),
        orig_num_contexts: code.orig_num_contexts,
        use_prefix_code: !code.use_prefix_code,
        ans_histograms: ans.histograms,
        ans_pricing_freqs: ans.pricing_freqs,
        ans_symbols: ans.symbols,
        ans_reverse_maps: ans.reverse_maps,
    }
}

/// The default prefix stream always participates in the exact size race.
pub(crate) fn prefix_token_stream(
    tokens: &[Token],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> BitWriter {
    let prefix = optimize_entropy_code(tokens, num_contexts, huffman_pool);
    serialize_token_stream(tokens, &prefix, huffman_pool)
}

/// A standalone token stream with its own entropy code — a context tree, a
/// coefficient order, a patch dictionary — serialized (the `no_lz77` bit,
/// the code, the tokens) as the smallest by exact bits of the clustered
/// prefix code on the default hybrid-uint config (the incumbent), the AC
/// builder's config-selected code in the mode its cost model picks, and
/// that code in the other mode. On the DC trees (200–3000 tokens) the
/// selected configs save 2–3 % of the tree, rANS wins a fifth of them;
/// lossless MA trees (up to 4095 leaves) −3..−7 %, nearly all from the
/// configs on prefix codes; rANS on the default config never pays.
pub(crate) fn raced_token_stream(
    tokens: &[Token],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
) -> BitWriter {
    let mut best = prefix_token_stream(tokens, num_contexts, huffman_pool);
    let selected = optimize_entropy_code_ac_streams(
        std::iter::once(tokens),
        num_contexts,
        huffman_pool,
        true,
        crate::Speed::Slow,
        None,
    );
    let flipped = flipped_mode_code(tokens, &selected, huffman_pool);
    for code in [&selected, &flipped] {
        let candidate = serialize_token_stream(tokens, code, huffman_pool);
        if candidate.bits_written() < best.bits_written() {
            best = candidate;
        }
    }
    best
}

/// `raced_token_stream` appended to `w`.
pub(crate) fn write_raced_token_stream(
    tokens: &[Token],
    num_contexts: usize,
    huffman_pool: &mut Vec<HuffmanNode>,
    w: &mut BitWriter,
) {
    w.append_bits(&raced_token_stream(tokens, num_contexts, huffman_pool));
}
