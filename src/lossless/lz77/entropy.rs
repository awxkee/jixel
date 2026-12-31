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

//! LZ77 histogram estimates and entropy-code construction.

use super::{
    ConstantTail, LZ77_DIST_VALUE, LZ77_MIN_LENGTH, LZ77_MIN_SYMBOL, LiteralToken, LzToken,
    LzTokenSource, lz_tokens, lz77_length_encode, starts_copy,
};
use crate::adaptive_quant::dirty_log2f;
use crate::coder_scratch::{CoderScratch, LZ77_MAX_CONTEXTS, LzEntropyScratch};
use crate::entropy::{
    ALPHABET_SIZE, EntropyCode, Histogram, HybridUintConfig, PrefixCode, Token, WIDE_TABLE_ENTRIES,
    build_huffman_codes_into, cluster_histograms_fixed, f_log2, uint_encode,
    uint_encode_with_config,
};
use crate::thread_pool::ThreadPool;
use std::sync::atomic::{AtomicUsize, Ordering};

mod counts;
use counts::ContextCounts;

// Retain a worker's high-water capacity without geometric over-allocation
// when a later tree needs more contexts.
fn grow_entropy_scratch<T: Clone>(values: &mut Vec<T>, len: usize, value: T) {
    if values.len() < len {
        values.reserve_exact(len - values.len());
        values.resize(len, value);
    }
}

pub(super) fn estimate_payload_bits<I>(
    tokens: I,
    distance_context: u32,
    scratch: &mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> u64
where
    I: Iterator<Item = LzToken>,
{
    let num_contexts = distance_context as usize + 1;
    assert!(num_contexts <= LZ77_MAX_CONTEXTS);
    grow_entropy_scratch(&mut scratch.histograms, num_contexts, Histogram::new());
    grow_entropy_scratch(&mut scratch.prefix_codes, num_contexts, PrefixCode::zero());
    let histograms = &mut scratch.histograms[..num_contexts];
    histograms.fill(Histogram::new());
    let mut bits = lz_add_histograms(tokens, histograms, LZ77_MIN_SYMBOL, distance_context);
    let codes = &mut scratch.prefix_codes[..num_contexts];
    build_huffman_codes_into(histograms, codes, huffman_pool);
    // Every occurrence of a symbol has the same depth. Price each histogram
    // directly instead of symbolizing the whole stream again.
    for (histogram, code) in histograms.iter().zip(codes) {
        if histogram.total_count != 0 {
            bits += histogram
                .counts
                .iter()
                .zip(&code.depths)
                .map(|(&count, &depth)| u64::from(count) * u64::from(depth))
                .sum::<u64>();
        }
    }
    bits
}

/// First LZ77 symbol a refined code may move to: the largest that keeps
/// every length symbol (at most 43 above it) inside the 128-symbol alphabet.
/// Twenty more literal symbols let a cluster of large residuals keep three or
/// four token bits beyond the exponent: an 800x600 game capture codes 2.1 %
/// smaller than at 64, a 3.9K-color illustration 0.6 %, the other 16 images
/// of the check within 0.1 %.
const LZ77_RAISED_MIN_SYMBOL: u32 = 84;

/// First LZ77 symbol of a wide (256-symbol) code: 192 literal symbols, and
/// room for every length symbol above them.
const LZ77_WIDE_MIN_SYMBOL: u32 = 192;

/// A wide code must lead the narrow one's sampled estimate by this factor.
const LZ77_WIDE_MARGIN: f64 = 0.998;

/// The clusters' 256-symbol counts under `configs`, for a wide code whose
/// first LZ77 symbol is `min_symbol`. A cluster holding a literal at or above
/// that symbol returns to the default configuration (valid under any
/// `min_symbol` the callers pass) and everything is counted again.
fn count_wide_histograms<T: LzTokenSource>(
    streams: &[&[T]],
    context_map: &[u8],
    min_symbol: u32,
    tail_counts: &[(u32, u32)],
    pool: Option<&ThreadPool>,
    configs: &mut [HybridUintConfig],
) -> Vec<[u32; WIDE_TABLE_ENTRIES]> {
    let distance_cluster = context_map[context_map.len() - 1] as usize;
    loop {
        let configs_ref: &[HybridUintConfig] = configs;
        let (mut counts, valid) = parallel_streams(
            streams,
            pool,
            || {
                (
                    vec![[0u32; WIDE_TABLE_ENTRIES]; configs_ref.len()],
                    vec![true; configs_ref.len()],
                )
            },
            |(acc, valid), toks| {
                for tok in lz_tokens(toks) {
                    let cluster = context_map[tok.context as usize] as usize;
                    if tok.is_lz77() {
                        let (length, _, _) = lz77_length_encode(tok.value);
                        acc[cluster][(min_symbol + length) as usize] += 1;
                        let (symbol, _, _) =
                            uint_encode_with_config(tok.distance, configs_ref[distance_cluster]);
                        acc[distance_cluster][symbol as usize] += 1;
                    } else {
                        let (symbol, _, _) =
                            uint_encode_with_config(tok.value, configs_ref[cluster]);
                        if symbol < min_symbol {
                            acc[cluster][symbol as usize] += 1;
                        } else {
                            valid[cluster] = false;
                        }
                    }
                }
            },
            |(acc, valid), (part, part_valid)| {
                for (a, b) in acc.iter_mut().zip(&part) {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                }
                for (a, b) in valid.iter_mut().zip(part_valid) {
                    *a &= b;
                }
            },
        );
        if valid.iter().all(|&kept| kept) {
            for &(context, count) in tail_counts {
                counts[context_map[context as usize] as usize][0] += count;
            }
            return counts;
        }
        for (config, kept) in configs.iter_mut().zip(valid) {
            if !kept {
                debug_assert_ne!(*config, HybridUintConfig::DEFAULT);
                *config = HybridUintConfig::DEFAULT;
            }
        }
    }
}

/// Accumulate per raw context before clustering and return the extra bits.
#[inline]
fn lz_add_histograms<I>(
    toks: I,
    histograms: &mut [Histogram],
    min_symbol: u32,
    distance_context: u32,
) -> u64
where
    I: IntoIterator<Item = LzToken>,
{
    let mut bits = 0;
    for t in toks {
        if t.is_lz77() {
            let (len_tok, length_bits, _) = lz77_length_encode(t.value);
            histograms[t.context as usize].add(min_symbol + len_tok);

            let (symbol, distance_bits, _) = uint_encode(t.distance);
            histograms[distance_context as usize].add(symbol);
            bits += u64::from(length_bits + distance_bits);
        } else {
            let (sym, literal_bits, _) = uint_encode(t.value);
            histograms[t.context as usize].add(sym);
            bits += u64::from(literal_bits);
        }
    }
    bits
}

/// Materialize literals for paths that own LZ tokens. Learned-tree candidates
/// can instead use the original Token storage through LzTokenSource.
pub(crate) fn lz77_literals(tokens: &[Token]) -> Vec<LzToken> {
    tokens
        .iter()
        .map(|t| LzToken::pixel(t.context, t.value))
        .collect()
}

pub(crate) fn build_lz_pixel_code<'tokens, 'scratch, I>(
    thorough: bool,
    streams: I,
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch>
where
    I: Iterator<Item = &'tokens [LzToken]> + Clone,
{
    build_lz_pixel_code_opts(
        thorough,
        streams,
        nb_chans,
        min_symbol,
        refined,
        false,
        scratch,
        huffman_pool,
    )
}

/// `ans_cluster` switches context clustering to the exact-ANS cost model —
/// required when contexts are finely split per-pixel (MA-tree contexts), where
/// the prefix-depth cost model cannot tell sub-bit histograms apart and
/// collapses the clustering.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_lz_pixel_code_opts<'tokens, 'scratch, I>(
    thorough: bool,
    streams: I,
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    ans_cluster: bool,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch>
where
    I: Iterator<Item = &'tokens [LzToken]> + Clone,
{
    build_lz_pixel_code_threads(
        thorough,
        streams,
        nb_chans,
        min_symbol,
        refined,
        ans_cluster,
        None,
        scratch,
        huffman_pool,
    )
}

/// [`build_lz_pixel_code_opts`] that always codes with ANS, refined or not.
/// Streams of mostly-zero residuals under per-pixel contexts need it: a
/// prefix code spends at least one bit on every token. `refined` still adds
/// the hybrid-uint selection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_lz_pixel_code_ans<'tokens, 'scratch, T, I>(
    thorough: bool,
    streams: I,
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    ans_cluster: bool,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch>
where
    T: LzTokenSource + 'tokens,
    I: Iterator<Item = &'tokens [T]> + Clone,
{
    let streams: Vec<&'tokens [T]> = streams.collect();
    build_lz_pixel_code_slices(
        thorough,
        &streams,
        &[],
        nb_chans,
        min_symbol,
        refined,
        ClusterModel::generic(ans_cluster),
        true,
        None,
        scratch,
        huffman_pool,
    )
}

/// Split `streams` into contiguous pool-sized chunks and reduce a per-chunk
/// accumulator. Keep chunk boundaries and merge order stable: coded-bit
/// estimates use floating-point sums, while histogram/count passes use integers.
fn parallel_streams<R: Send, T: LzTokenSource>(
    streams: &[&[T]],
    pool: Option<&ThreadPool>,
    init: impl Fn() -> R + Sync,
    accumulate: impl Fn(&mut R, &[T]) + Sync,
    merge: impl FnMut(&mut R, R),
) -> R {
    let threads = pool
        .map_or(1, ThreadPool::num_threads)
        .min(streams.len().max(1));
    if threads <= 1 {
        let mut acc = init();
        for toks in streams {
            accumulate(&mut acc, toks);
        }
        return acc;
    }
    let chunk = streams.len().div_ceil(threads);
    let parts = pool
        .expect("parallel stream pool")
        .map(streams.len().div_ceil(chunk), |ci| {
            let begin = ci * chunk;
            let part = &streams[begin..(begin + chunk).min(streams.len())];
            let mut acc = init();
            for toks in part {
                accumulate(&mut acc, toks);
            }
            acc
        });
    let mut parts = parts.into_iter();
    let mut acc = parts.next().expect("at least one chunk");
    let mut merge = merge;
    for part in parts {
        merge(&mut acc, part);
    }
    acc
}

/// Integer histogram reductions use at most one accumulator per pool lane.
/// Claim streams dynamically: equal-size groups can have very different run
/// counts. Only integer counts are merged, so scheduling cannot affect costs.
fn pooled_streams<R: Send, S: Sync + ?Sized>(
    streams: &[&S],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    init: impl Fn() -> R + Sync,
    accumulate: impl Fn(&mut R, &S) + Sync,
    mut merge: impl FnMut(&mut R, R),
) -> R {
    let lanes = pool.num_threads().min(streams.len()).max(1);
    if lanes == 1 {
        let mut acc = init();
        for tokens in streams {
            accumulate(&mut acc, tokens);
        }
        return acc;
    }
    let next_stream = AtomicUsize::new(0);
    let parts = pool.steal_map(scratch, lanes, |_, _scratch| {
        let mut acc = init();
        while let Some(tokens) = streams.get(next_stream.fetch_add(1, Ordering::Relaxed)) {
            accumulate(&mut acc, tokens);
        }
        acc
    });
    let mut parts = parts.into_iter();
    let mut acc = parts.next().expect("at least one stream lane");
    for part in parts {
        merge(&mut acc, part);
    }
    acc
}

/// A priced parse can use the same per-context counts as the literal estimate.
pub(in crate::lossless) struct StreamEstimates {
    pub(in crate::lossless) literal_bits: f64,
    pub(in crate::lossless) run_bits: f64,
    pub(in crate::lossless) literal_counts: Vec<Histogram>,
}

/// `estimate_literal_and_run_bits` for one stream on the calling thread.
pub(in crate::lossless) fn estimate_literal_and_run_bits_single<T: LiteralToken>(
    tokens: &[T],
    num_contexts: usize,
    min_symbol: u32,
) -> StreamEstimates {
    let distance_context = num_contexts - 1;
    let mut literal = vec![Histogram::new(); num_contexts];
    let mut runs = vec![Histogram::new(); num_contexts];
    let (mut literal_bits, mut run_bits) = (0u64, 0u64);
    accumulate_literal_and_run_bits(
        tokens,
        distance_context,
        min_symbol,
        &mut literal,
        &mut runs,
        &mut literal_bits,
        &mut run_bits,
    );
    StreamEstimates {
        literal_bits: histogram_bits(&literal, literal_bits),
        run_bits: histogram_bits(&runs, run_bits),
        literal_counts: literal,
    }
}

/// The estimate charges each length to the run's initial context. The
/// writer uses the first copied pixel's context, which can differ.
fn accumulate_literal_and_run_bits<T: LiteralToken>(
    tokens: &[T],
    distance_context: usize,
    min_symbol: u32,
    literal: &mut [Histogram],
    runs: &mut [Histogram],
    literal_bits: &mut u64,
    run_bits: &mut u64,
) {
    const MIN: usize = LZ77_MIN_LENGTH as usize;
    let mut rest = tokens;
    while let Some((&head, tail)) = rest.split_first() {
        let token = head.as_token();
        let (symbol, nbits, _) = uint_encode(token.value);
        let context = token.context as usize;
        literal[context].add(symbol);
        runs[context].add(symbol);
        *literal_bits += u64::from(nbits);
        *run_bits += u64::from(nbits);
        rest = tail;
        // Short repeats are literals in both estimates. Only measure a
        // run after its first four values establish that it makes a copy.
        if tail.len() < MIN || !starts_copy(head, tail[0], tail[1], tail[2]) {
            continue;
        }
        let mut copied = MIN;
        while copied < tail.len() && head.same(tail[copied]) {
            copied += 1;
        }
        for member in &tail[..copied] {
            literal[member.as_token().context as usize].add(symbol);
        }
        let (length, length_bits, _) = lz77_length_encode(copied as u32 - LZ77_MIN_LENGTH);
        runs[context].add(min_symbol + length);
        let (distance, distance_bits, _) = uint_encode(LZ77_DIST_VALUE);
        runs[distance_context].add(distance);
        *literal_bits += u64::from(nbits) * copied as u64;
        *run_bits += u64::from(length_bits + distance_bits);
        rest = &tail[copied..];
    }
}

/// Exact order-0 estimates for both variants without storing the run stream.
/// Repeated literal symbols contribute their counts and extra bits in bulk;
/// floating-point entropy is evaluated only after integer histogram merging.
pub(in crate::lossless) fn estimate_literal_and_run_bits<T: LiteralToken>(
    streams: &[&[T]],
    num_contexts: usize,
    min_symbol: u32,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> StreamEstimates {
    let distance_context = num_contexts - 1;
    let (literal, runs, literal_bits, run_bits) = pooled_streams(
        streams,
        pool,
        scratch,
        || {
            (
                vec![Histogram::new(); num_contexts],
                vec![Histogram::new(); num_contexts],
                0u64,
                0u64,
            )
        },
        |(literal, runs, literal_bits, run_bits), tokens| {
            accumulate_literal_and_run_bits(
                tokens,
                distance_context,
                min_symbol,
                literal,
                runs,
                literal_bits,
                run_bits,
            );
        },
        |acc, part| {
            merge_histograms(&mut acc.0, &part.0);
            merge_histograms(&mut acc.1, &part.1);
            acc.2 += part.2;
            acc.3 += part.3;
        },
    );
    StreamEstimates {
        literal_bits: histogram_bits(&literal, literal_bits),
        run_bits: histogram_bits(&runs, run_bits),
        literal_counts: literal,
    }
}

/// Order-0 estimate of `streams` under their raw contexts (no clustering):
/// per-context token entropy plus raw bits. Consistent across stream
/// variants of the same frame, which is all the literal-vs-LZ77 choice needs.
pub(in crate::lossless) fn estimate_streams_bits<T: LzTokenSource>(
    streams: &[&[T]],
    num_contexts: usize,
    min_symbol: u32,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> f64 {
    let (hists, raw_bits) = pooled_streams(
        streams,
        pool,
        scratch,
        || (vec![Histogram::new(); num_contexts], 0u64),
        |acc, toks| add_estimate_tokens(acc, lz_tokens(toks), num_contexts, min_symbol),
        |acc, part| {
            merge_histograms(&mut acc.0, &part.0);
            acc.1 += part.1;
        },
    );
    histogram_bits(&hists, raw_bits)
}

/// `estimate_streams_bits` over streams of which some were parsed and the
/// rest stay literal (`None`: the literal stream of the same index), so no
/// literal stream is copied into LZ77 tokens to be estimated.
pub(in crate::lossless) fn estimate_parsed_streams_bits<T: LzTokenSource>(
    parsed: &[Option<Vec<LzToken>>],
    literal: &[&[T]],
    num_contexts: usize,
    min_symbol: u32,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> f64 {
    let indices: Vec<usize> = (0..parsed.len()).collect();
    let streams: Vec<&usize> = indices.iter().collect();
    let (hists, raw_bits) = pooled_streams(
        &streams,
        pool,
        scratch,
        || (vec![Histogram::new(); num_contexts], 0u64),
        |acc, &k| match &parsed[k] {
            Some(tokens) => {
                add_estimate_tokens(acc, tokens.iter().copied(), num_contexts, min_symbol)
            }
            None => add_estimate_tokens(acc, lz_tokens(literal[k]), num_contexts, min_symbol),
        },
        |acc, part| {
            merge_histograms(&mut acc.0, &part.0);
            acc.1 += part.1;
        },
    );
    histogram_bits(&hists, raw_bits)
}

#[inline]
fn add_estimate_tokens(
    acc: &mut (Vec<Histogram>, u64),
    tokens: impl Iterator<Item = LzToken>,
    num_contexts: usize,
    min_symbol: u32,
) {
    let distance_context = num_contexts - 1;
    for t in tokens {
        if t.is_lz77() {
            let (len_tok, nb, _) = lz77_length_encode(t.value);
            acc.0[t.context as usize].add(min_symbol + len_tok);
            let (sym, dnb, _) = uint_encode(t.distance);
            acc.0[distance_context].add(sym);
            acc.1 += nb as u64 + dnb as u64;
        } else {
            let (sym, nb, _) = uint_encode(t.value);
            acc.0[t.context as usize].add(sym);
            acc.1 += nb as u64;
        }
    }
}

fn histogram_bits(hists: &[Histogram], raw_bits: u64) -> f64 {
    let mut bits = raw_bits as f64;
    for h in hists {
        let total = h.total_count as f64;
        if total == 0.0 {
            continue;
        }
        for &c in &h.counts {
            if c != 0 {
                bits += c as f64 * f_log2(total / c as f64);
            }
        }
    }
    bits
}

/// Bits `streams` would take under `code`, from its ANS probabilities
/// (prefix depths when the bundle is a prefix code) plus raw bits. Within
/// ~0.5% of the written size, and cheap enough to decide which of several
/// stream variants to write.
pub(in crate::lossless) fn estimate_coded_bits<T: LzTokenSource>(
    streams: &[&[T]],
    distance_context: u32,
    code: &EntropyCode<'_>,
    min_symbol: u32,
    pool: Option<&ThreadPool>,
) -> f64 {
    let min_symbol = code.lz_min_symbol.max(min_symbol);
    let num_clusters = code.num_prefix_codes;
    let mut sym_cost: Vec<Vec<f32>> = Vec::with_capacity(num_clusters);
    for cluster in 0..num_clusters {
        if code.use_prefix_code {
            sym_cost.push(
                code.prefix_codes[cluster]
                    .depths
                    .iter()
                    .map(|&d| d as f32)
                    .collect(),
            );
        } else {
            let freqs = &code.ans_histograms[cluster].freqs;
            sym_cost.push(
                freqs
                    .iter()
                    .map(|&f| {
                        if f == 0 {
                            crate::entropy::ANS_LOG_TAB_SIZE as f32
                        } else {
                            crate::entropy::ANS_LOG_TAB_SIZE as f32 - dirty_log2f(f as f32)
                        }
                    })
                    .collect(),
            );
        }
    }
    let sym_cost = &sym_cost;
    let context_map = code.context_map;
    let configs = code.hybrid_uint_configs;
    let dist_cluster = context_map[distance_context as usize] as usize;
    parallel_streams(
        streams,
        pool,
        || 0.0f64,
        |acc, toks| {
            let mut bits = 0.0f64;
            for t in lz_tokens(toks) {
                let cluster = context_map[t.context as usize] as usize;
                if t.is_lz77() {
                    let (len_tok, nb, _) = lz77_length_encode(t.value);
                    bits += sym_cost[cluster][(min_symbol + len_tok) as usize] as f64 + nb as f64;
                    let (sym, dnb, _) =
                        crate::entropy::uint_encode_with_config(t.distance, configs[dist_cluster]);
                    bits += sym_cost[dist_cluster][sym as usize] as f64 + dnb as f64;
                } else {
                    let (sym, nb, _) =
                        crate::entropy::uint_encode_with_config(t.value, configs[cluster]);
                    bits += sym_cost[cluster][sym as usize] as f64 + nb as f64;
                }
            }
            *acc += bits;
        },
        |acc, part| *acc += part,
    )
}

/// Map streams on the shared pool, preserving stream order.
fn map_streams<R: Send, T: LzTokenSource>(
    streams: &[&[T]],
    pool: Option<&ThreadPool>,
    f: impl Fn(&[T]) -> R + Sync,
) -> Vec<R> {
    map_streams_indexed(streams, pool, |_, toks| f(toks))
}

fn map_streams_indexed<R: Send, T: LzTokenSource>(
    streams: &[&[T]],
    pool: Option<&ThreadPool>,
    f: impl Fn(usize, &[T]) -> R + Sync,
) -> Vec<R> {
    let threads = pool
        .map_or(1, ThreadPool::num_threads)
        .min(streams.len().max(1));
    if threads <= 1 {
        return streams.iter().enumerate().map(|(i, t)| f(i, t)).collect();
    }
    let chunk = streams.len().div_ceil(threads);
    pool.expect("parallel stream pool")
        .map(streams.len().div_ceil(chunk), |ci| {
            let begin = ci * chunk;
            let part = &streams[begin..(begin + chunk).min(streams.len())];
            part.iter()
                .enumerate()
                .map(|(k, t)| f(begin + k, t))
                .collect::<Vec<R>>()
        })
        .into_iter()
        .flatten()
        .collect()
}

// The generic and exhaustive paths retain their ordered samples.
fn ordered_samples<T: LzTokenSource>(
    streams: &[&[T]],
    pool: Option<&ThreadPool>,
    context_map_ref: &[u8],
    num_clusters: usize,
) -> (crate::entropy::LzSamples, Vec<u32>) {
    let distance_cluster = context_map_ref[context_map_ref.len() - 1] as usize;
    let mut offsets = map_streams(streams, pool, |toks| {
        let mut c = vec![0usize; num_clusters];
        for tok in lz_tokens(toks) {
            let cluster = if tok.is_lz77() {
                distance_cluster
            } else {
                context_map_ref[tok.context as usize] as usize
            };
            c[cluster] += 1;
        }
        c
    });
    // Counts provide both stream-local ordinals and cluster totals; no
    // separate full-token pass is needed to select the sampling strides.
    let mut running = vec![0usize; num_clusters];
    for counts in &mut offsets {
        for (total, count) in running.iter_mut().zip(counts) {
            let offset = *total;
            *total += *count;
            *count = offset;
        }
    }
    let strides = crate::entropy::HybridUintSamples::strides_for(&running);
    let offsets = &offsets;
    let strides_ref = &strides;
    let per_stream_values: Vec<(Vec<Vec<u32>>, Vec<u32>)> =
        map_streams_indexed(streams, pool, |s, toks| {
            let mut remaining: Vec<_> = offsets[s]
                .iter()
                .zip(strides_ref)
                .map(|(&offset, &stride)| {
                    let phase = offset % stride;
                    if phase == 0 { 0 } else { stride - phase }
                })
                .collect();
            let mut local: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
            let mut maxima = vec![0u32; num_clusters];
            for tok in lz_tokens(toks) {
                let (cluster, value) = if tok.is_lz77() {
                    (distance_cluster, tok.distance)
                } else {
                    (context_map_ref[tok.context as usize] as usize, tok.value)
                };
                maxima[cluster] = maxima[cluster].max(value);
                if remaining[cluster] == 0 {
                    local[cluster].push(value);
                    remaining[cluster] = strides_ref[cluster] - 1;
                } else {
                    remaining[cluster] -= 1;
                }
            }
            (local, maxima)
        });
    let mut values: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
    let mut maxima = vec![0u32; num_clusters];
    for (local, local_maxima) in per_stream_values {
        for (dst, src) in values.iter_mut().zip(local) {
            dst.extend(src);
        }
        for (dst, src) in maxima.iter_mut().zip(local_maxima) {
            *dst = (*dst).max(src);
        }
    }
    (
        crate::entropy::LzSamples::Tokens(crate::entropy::HybridUintSamples::from_parts(
            values, strides,
        )),
        maxima,
    )
}

fn merge_histograms(into: &mut [Histogram], from: &[Histogram]) {
    for (a, b) in into.iter_mut().zip(from) {
        for (x, y) in a.counts.iter_mut().zip(&b.counts) {
            *x += y;
        }
        a.total_count += b.total_count;
    }
}

/// `build_lz_pixel_code_opts` with parallel token passes and shared encoder
/// workers for ANS clustering. Chunk boundaries and merge order remain fixed;
/// the order-dependent hybrid-uint sampling stays sequential.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossless) fn build_lz_pixel_code_threads<
    'tokens,
    'scratch,
    I,
    T: LzTokenSource + 'tokens,
>(
    thorough: bool,
    streams: I,
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    ans_cluster: bool,
    pool: Option<&ThreadPool>,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch>
where
    I: Iterator<Item = &'tokens [T]> + Clone,
{
    let streams: Vec<&'tokens [T]> = streams.collect();
    build_lz_pixel_code_slices(
        thorough,
        &streams,
        &[],
        nb_chans,
        min_symbol,
        refined,
        ClusterModel::generic(ans_cluster),
        false,
        pool,
        scratch,
        huffman_pool,
    )
}

/// `build_lz_pixel_code_threads` for streams that each end in a constant
/// tail (`tails[k]` follows `streams[k]`; `ConstantTail::NONE` for none).
#[allow(clippy::too_many_arguments)]
pub(in crate::lossless) fn build_lz_pixel_code_tails<
    'tokens,
    'scratch,
    T: LzTokenSource + 'tokens,
>(
    thorough: bool,
    streams: &[&'tokens [T]],
    tails: &[ConstantTail],
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    ans_cluster: bool,
    pool: Option<&ThreadPool>,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch> {
    build_lz_pixel_code_tails_with(
        thorough,
        streams,
        tails,
        nb_chans,
        min_symbol,
        refined,
        ans_cluster,
        false,
        pool,
        scratch,
        huffman_pool,
    )
}

/// [`build_lz_pixel_code_tails`] that codes with ANS when `ans` is set,
/// refined or not.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossless) fn build_lz_pixel_code_tails_with<
    'tokens,
    'scratch,
    T: LzTokenSource + 'tokens,
>(
    thorough: bool,
    streams: &[&'tokens [T]],
    tails: &[ConstantTail],
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    ans_cluster: bool,
    ans: bool,
    pool: Option<&ThreadPool>,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch> {
    debug_assert_eq!(streams.len(), tails.len());
    build_lz_pixel_code_slices(
        thorough,
        streams,
        tails,
        nb_chans,
        min_symbol,
        refined,
        ClusterModel::generic(ans_cluster),
        ans,
        pool,
        scratch,
        huffman_pool,
    )
}

/// The single-section and shared global trees use the same entropy policy.
/// Keep the generic search for quantized planes, layer frames and other speeds.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossless) fn build_learned_pixel_code<'scratch, T: LzTokenSource>(
    settings: crate::lossless::LosslessSettings,
    streams: &[&[T]],
    tails: &[ConstantTail],
    nb_chans: usize,
    min_symbol: u32,
    pool: &ThreadPool,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch> {
    use crate::Speed::{Medium, MediumSlow, Slow};
    debug_assert_eq!(streams.len(), tails.len());
    let model = if matches!(settings.speed, Medium | MediumSlow | Slow)
        && !settings.lossy_layer
        && !settings.near_lossless
    {
        ClusterModel::Residual
    } else {
        ClusterModel::Ans
    };
    build_lz_pixel_code_slices(
        settings.speed.effort().lz_exhaustive_entropy(),
        streams,
        tails,
        nb_chans,
        min_symbol,
        true,
        model,
        false,
        Some(pool),
        scratch,
        huffman_pool,
    )
}

/// The Fast run/literal stream's counts before clustering. The RGB policy
/// retains them while trying rANS, so either decision can reuse the counts.
pub(in crate::lossless) struct FastPrefix {
    histograms: Vec<Histogram>,
    extra_bits: usize,
    min_symbol: u32,
    pub(in crate::lossless) token_count: usize,
}

impl FastPrefix {
    /// Count the literals shared by both parses once. Each copy contributes
    /// extra literals to one histogram and a length and distance to the other.
    pub(in crate::lossless) fn count_rgb(
        channels: &[Vec<Token>],
        distance_context: u32,
        min_symbol: u32,
    ) -> (Self, Self) {
        let distance = distance_context as usize;
        let mut shared = vec![Histogram::new(); distance + 1];
        let mut literal = vec![Histogram::new(); distance + 1];
        let mut runs = vec![Histogram::new(); distance + 1];
        let (mut shared_bits, mut literal_bits, mut run_bits) = (0u64, 0u64, 0u64);
        const MIN: usize = LZ77_MIN_LENGTH as usize;
        let (dist, dist_bits, _) = uint_encode(LZ77_DIST_VALUE);
        for channel in channels {
            let mut first = 0;
            let mut i = 0;
            while i + MIN < channel.len() {
                // One literal and MIN copied values must agree. A mismatch
                // rules out every start through the earlier position.
                let value = channel[i + MIN].value;
                let mut start = i + MIN;
                while start > i && channel[start - 1].value == value {
                    start -= 1;
                }
                if start > i {
                    i = start;
                    continue;
                }
                let mut end = i + MIN + 1;
                while end < channel.len() && channel[end].value == value {
                    end += 1;
                }
                shared_bits += lz_add_histograms(
                    lz_tokens(&channel[first..=i]),
                    &mut shared,
                    min_symbol,
                    distance_context,
                );
                // Equal values can span contexts. Each copied literal uses
                // its own context, and the first copied one owns the length.
                let copied = &channel[i + 1..end];
                let (symbol, nbits, _) = uint_encode(value);
                for token in copied {
                    literal[token.context as usize].add(symbol);
                }
                let (length, length_bits, _) =
                    lz77_length_encode(copied.len() as u32 - LZ77_MIN_LENGTH);
                runs[copied[0].context as usize].add(min_symbol + length);
                runs[distance].add(dist);
                literal_bits += u64::from(nbits) * copied.len() as u64;
                run_bits += u64::from(length_bits + dist_bits);
                first = end;
                i = end;
            }
            shared_bits += lz_add_histograms(
                lz_tokens(&channel[first..]),
                &mut shared,
                min_symbol,
                distance_context,
            );
        }
        merge_histograms(&mut literal, &shared);
        merge_histograms(&mut runs, &shared);
        // The distance symbol accompanies a copy and is not a separate token.
        let run_count = runs[..distance]
            .iter()
            .map(|hist| hist.total_count as usize)
            .sum();
        (
            Self {
                histograms: runs,
                extra_bits: (shared_bits + run_bits) as usize,
                min_symbol,
                token_count: run_count,
            },
            Self {
                histograms: literal,
                extra_bits: (shared_bits + literal_bits) as usize,
                min_symbol,
                token_count: channels.iter().map(Vec::len).sum(),
            },
        )
    }

    #[cfg(test)]
    pub(in crate::lossless) fn count(
        tokens: impl Iterator<Item = LzToken>,
        distance_context: u32,
        min_symbol: u32,
    ) -> Self {
        let mut histograms = vec![Histogram::new(); distance_context as usize + 1];
        let mut token_count = 0;
        let extra_bits = lz_add_histograms(
            tokens.inspect(|_| token_count += 1),
            &mut histograms,
            min_symbol,
            distance_context,
        ) as usize;
        Self {
            histograms,
            extra_bits,
            min_symbol,
            token_count,
        }
    }

    /// The stock code shares prefix trees among contexts and limits their
    /// depth. Each context's own unrestricted Huffman tree can only cost
    /// less. The fixed HybridUint extra bits are the same in either case.
    pub(in crate::lossless) fn payload_lower_bound(&self) -> usize {
        self.extra_bits
            + self
                .histograms
                .iter()
                .map(huffman_merge_bits)
                .sum::<usize>()
    }

    /// The Fast RGB run stream has no constant tail or config search. Its
    /// unclustered counts are exactly the ones gathered by the prefix trial.
    pub(in crate::lossless) fn build_ans<'scratch>(
        mut self,
        scratch: &'scratch mut LzEntropyScratch,
        huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    ) -> EntropyCode<'scratch> {
        Self::ans_from_counts(&mut self.histograms, self.min_symbol, scratch, huffman_pool)
    }

    /// Fixed HybridUint counts. Literal-only callers omit the distance
    /// histogram and pass zero for the first LZ symbol.
    pub(in crate::lossless) fn ans_from_counts<'scratch>(
        histograms: &mut [Histogram],
        min_symbol: u32,
        scratch: &'scratch mut LzEntropyScratch,
        huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    ) -> EntropyCode<'scratch> {
        let context_map = &mut scratch.context_map[..histograms.len()];
        let num_clusters = crate::entropy::cluster_histograms_ans(
            histograms,
            context_map,
            None,
            false,
            crate::entropy::ANS_CLUSTERS_LIMIT,
            2,
        );
        let configs = &mut scratch.configs[..num_clusters];
        configs.fill(HybridUintConfig::DEFAULT);
        finish_lz_entropy(
            &histograms[..num_clusters],
            None,
            &mut scratch.prefix_codes,
            context_map,
            configs,
            &mut scratch.ans,
            huffman_pool,
            true,
            min_symbol,
        )
    }

    pub(in crate::lossless) fn build<'scratch>(
        mut self,
        scratch: &'scratch mut LzEntropyScratch,
        huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    ) -> (EntropyCode<'scratch>, usize) {
        let num_contexts = self.histograms.len();
        let context_map = &mut scratch.context_map[..num_contexts];
        let num_clusters = cluster_histograms_fixed(
            &mut self.histograms,
            context_map,
            false,
            crate::entropy::CLUSTERS_LIMIT,
            &mut scratch.clustering,
            huffman_pool,
        );
        let configs = &mut scratch.configs[..num_clusters];
        configs.fill(HybridUintConfig::DEFAULT);
        let histograms = &self.histograms[..num_clusters];
        let code = finish_lz_entropy(
            histograms,
            None,
            &mut scratch.prefix_codes,
            context_map,
            configs,
            &mut scratch.ans,
            huffman_pool,
            false,
            self.min_symbol,
        );
        let payload_bits = self.extra_bits
            + histograms
                .iter()
                .zip(code.prefix_codes)
                .map(|(histogram, prefix)| {
                    histogram
                        .counts
                        .iter()
                        .zip(&prefix.depths)
                        .map(|(&count, &depth)| count as usize * usize::from(depth))
                        .sum::<usize>()
                })
                .sum::<usize>();
        (code, payload_bits)
    }
}

/// Sum the weights of the internal nodes without constructing codewords.
fn huffman_merge_bits(histogram: &Histogram) -> usize {
    let mut weights = [0u32; 2 * ALPHABET_SIZE];
    let mut leaves = 0;
    for count in histogram.counts.iter().copied().filter(|&count| count != 0) {
        weights[leaves] = count;
        leaves += 1;
    }
    if leaves < 2 {
        return 0;
    }
    weights[..leaves].sort_unstable();
    let mut leaf = 0;
    let mut merged = leaves;
    let mut pop_min = |weights: &[u32], tail| {
        if leaf < leaves && (merged == tail || weights[leaf] <= weights[merged]) {
            let weight = weights[leaf];
            leaf += 1;
            weight
        } else {
            let weight = weights[merged];
            merged += 1;
            weight
        }
    };
    let mut bits = 0;
    for tail in leaves..2 * leaves - 1 {
        let weight = pop_min(&weights, tail) + pop_min(&weights, tail);
        weights[tail] = weight;
        bits += weight as usize;
    }
    bits
}

/// The tails' contexts and symbol-0 counts, one entry per distinct context.
fn tail_counts(tails: &[ConstantTail]) -> Vec<(u32, u32)> {
    let mut counts: Vec<(u32, u32)> = Vec::new();
    for tail in tails.iter().filter(|tail| tail.count > 0) {
        let count = u32::try_from(tail.count).expect("constant tail count");
        match counts
            .iter_mut()
            .find(|(context, _)| *context == tail.context)
        {
            Some((_, total)) => *total += count,
            None => counts.push((tail.context, count)),
        }
    }
    counts
}

/// Renumber clusters in order of first use over the context ids (the
/// clusterer's convention) after a cluster was appended out of order.
fn compact_clusters_first_use(
    context_map: &mut [u8],
    histograms: &mut [Histogram],
    num_clusters: usize,
) -> usize {
    let mut remap = vec![u8::MAX; num_clusters];
    let mut next = 0u8;
    for entry in context_map.iter_mut() {
        let old = *entry as usize;
        if remap[old] == u8::MAX {
            remap[old] = next;
            next += 1;
        }
        *entry = remap[old];
    }
    let old_hists: Vec<Histogram> = histograms[..num_clusters].to_vec();
    for (old, hist) in old_hists.into_iter().enumerate() {
        if remap[old] != u8::MAX {
            histograms[remap[old] as usize] = hist;
        }
    }
    next as usize
}

/// Relocation passes of [`reassign_contexts`] per round.
const REASSIGN_PASSES: usize = 4;

/// Times per round [`reassign_contexts`] opens new clusters once its moves
/// settle, at most `SEED_BATCH` each time, one per cluster it takes a
/// context from. The clusterer priced a cluster's table on default tokens;
/// under the chosen configurations tables are cheaper and more clusters pay.
const REASSIGN_SEEDINGS: usize = 4;
const SEED_BATCH: usize = 16;

/// Table bits a seeded cluster is charged beyond its symbols.
const SEED_CLUSTER_BITS: f64 = 30.0;

/// [`reassign_contexts`] keeps its moves when their entropy estimate saves at
/// least this share of the stream.
const REASSIGN_MIN_GAIN: f64 = 0.0005;

const SYMBOL_HEADER_BITS: f64 = 6.0;

/// Each context already has a sparse symbol row for every integer
/// configuration used in this image. Rank the alternatives by entropy plus
/// the relocation search's support charge, then pay for ANS normalization
/// only on the incumbent and the best alternative. The context map, length
/// extra bits and total population stay fixed during this comparison.
fn refit_family(
    configs: &[HybridUintConfig],
    current: usize,
    wide: bool,
    phi: impl Fn(u64) -> f64,
    project: impl Fn(usize, &mut [u32; WIDE_TABLE_ENTRIES]) -> Option<u64>,
) -> Option<(usize, [u32; WIDE_TABLE_ENTRIES])> {
    let width = if wide {
        WIDE_TABLE_ENTRIES
    } else {
        ALPHABET_SIZE
    };
    let mut best = f64::INFINITY;
    let mut candidate = None;
    for i in 0..configs.len() {
        if i == current {
            continue;
        }
        let mut row = [0; WIDE_TABLE_ENTRIES];
        let Some(raw) = project(i, &mut row) else {
            continue;
        };
        // phi(total) is the same for all configurations.
        let mut score = raw as f64;
        for &n in &row[..width] {
            if n != 0 {
                score += SYMBOL_HEADER_BITS - phi(u64::from(n));
            }
        }
        if score < best {
            candidate = Some((i, row, raw));
            best = score;
        }
    }
    let (i, row, raw) = candidate?;
    let mut old = [0; WIDE_TABLE_ENTRIES];
    let old_raw = project(current, &mut old)?;
    let price = crate::entropy::fitted_ans_cost;
    (price(&row[..width], raw, configs[i]) < price(&old[..width], old_raw, configs[current]))
        .then_some((i, row))
}

/// The clusters were formed on default-configuration tokens, before each got
/// its own integer configuration. Move every context to the cluster that
/// codes it smallest under those configurations (entropy of the symbols plus
/// the raw bits), open clusters for the contexts that code smaller alone, and
/// for each further round fit the configurations to the new members and move
/// again. `configs` holds `used` clusters and room for the new ones. The
/// contexts of constant tails and the distance cluster stay as they are.
/// Returns the new cluster count, or
/// `None` when the map is left unchanged. The result does not depend on the
/// thread count.
#[allow(clippy::too_many_arguments)]
fn reassign_contexts(
    population: &ContextCounts,
    context_map: &mut [u8],
    configs: &mut [HybridUintConfig],
    used: usize,
    lz_min_symbol: u32,
    wide: bool,
    rounds: usize,
    joint: bool,
    frozen_contexts: &[u32],
    pool: Option<&ThreadPool>,
) -> Option<usize> {
    let literals = &population.values;
    let num_contexts = context_map.len();
    let num_clusters = configs.len();
    let mut active = used;
    let distance_context = num_contexts - 1;
    let mut frozen = vec![false; num_clusters];
    frozen[context_map[distance_context] as usize] = true;
    for &context in frozen_contexts {
        frozen[context_map[context as usize] as usize] = true;
    }
    // For a context of size n and destination of size m, the join cost is
    // the context's standalone bits, new symbol headers and a mixing cost
    // n D(P || M) + m D(Q || M), where M is the merged distribution.
    // P and Q are the normalized symbol histograms. Grouping symbols by
    // their low bits can only reduce the divergences.
    // D(P || M) >= log2(e) * ||sqrt(P) - sqrt(M)||². Minimizing the two
    // squared distances over a common vector gives the lower bound
    // log2(e) * ||sqrt(P) - sqrt(Q)||² / (1/n + 1/m).
    // Keep the full symbol set for the exact header charge.
    const BINS: usize = 32;
    const SCALE: f64 = 32768.0;
    #[derive(Clone, Copy, Default)]
    struct Shape {
        support: [u64; WIDE_TABLE_ENTRIES.div_ceil(64)],
        root: [u16; BINS],
        inv: f64,
    }
    #[derive(Default)]
    struct ShapeCounts {
        support: [u64; WIDE_TABLE_ENTRIES.div_ceil(64)],
        bins: [f64; BINS],
    }
    impl ShapeCounts {
        #[inline]
        fn add(&mut self, symbol: usize, count: u32) {
            self.support[symbol >> 6] |= 1 << (symbol & 63);
            let bin = symbol % BINS;
            self.bins[bin] += count as f64;
        }
        #[inline]
        fn normalize(self, total: u64) -> Shape {
            let inv = 1.0 / total.max(1) as f64;
            // Round up. A larger dot product can only weaken the bound.
            Shape {
                support: self.support,
                root: self.bins.map(|n| 1 + ((n * inv).sqrt() * SCALE) as u16),
                inv,
            }
        }
    }
    impl Shape {
        #[inline]
        fn missing(&self, other: &Self) -> u32 {
            (0..self.support.len())
                .map(|i| (self.support[i] & !other.support[i]).count_ones())
                .sum()
        }
        #[inline]
        fn gap(&self, other: &Self) -> f64 {
            // Each rounded vector has norm at most SCALE + sqrt(BINS),
            // so even the largest dot product fits in u32.
            let dot: u32 = self
                .root
                .iter()
                .zip(&other.root)
                .map(|(&a, &b)| u32::from(a) * u32::from(b))
                .sum();
            2.0 * (1.0 - f64::from(dot) / (SCALE * SCALE)) * std::f64::consts::LOG2_E
        }
    }
    struct Coded {
        shape: Shape,
        floor: f64,
        symbols: Vec<(u16, u32)>,
        raw: u64,
        total: u32,
        valid: bool,
    }
    // `c * log2(c)`: a cluster's entropy bits are `phi(total) - sum phi(count)`.
    const PHI_TABLE: usize = 1 << 16;
    static PHI: std::sync::OnceLock<Box<[f64]>> = std::sync::OnceLock::new();
    let table = PHI.get_or_init(|| {
        (0..PHI_TABLE)
            .map(|c| {
                if c == 0 {
                    0.0
                } else {
                    c as f64 * (c as f64).log2()
                }
            })
            .collect()
    });
    let phi = |c: u64| match table.get(c as usize) {
        Some(&value) => value,
        None => c as f64 * (c as f64).log2(),
    };
    // A symbol entering or leaving a histogram moves its header.
    let original_map = context_map.to_vec();
    let original_configs = configs.to_vec();
    const CHUNK: usize = 32;
    let chunks = num_contexts.div_ceil(CHUNK);
    // A proposal also remembers the winning cost of the previous pass.
    // No matrix of all context/cluster pairs is needed.
    let mut proposals = vec![[(0u8, 0.0f64); CHUNK]; chunks];
    let mut dirty = vec![true; num_clusters];
    // Read each destination's bound and configuration together in the
    // proposal scan. Only surviving candidates need the full counts.
    #[derive(Clone, Copy)]
    struct Target {
        shape: Shape,
        id: usize,
        config: usize,
        total: u64,
    }
    let mut changed = Vec::with_capacity(num_clusters);
    let mut targets = Vec::with_capacity(num_clusters);
    let mut best_seeds = Vec::new();
    let mut seeds = Vec::new();
    let mut seedings = REASSIGN_SEEDINGS;
    let (mut gain_sum, mut start_bits) = (0.0f64, 0.0f64);
    let mut moved = false;
    let mut coded: Vec<Vec<Coded>> = (0..num_contexts).map(|_| Vec::new()).collect();
    let mut previous_configs = Vec::new();
    for round in 0..rounds {
        // Distinct configurations among the clusters.
        let mut distinct: Vec<HybridUintConfig> = Vec::new();
        let mut config_id: Vec<usize> = configs
            .iter()
            .enumerate()
            .map(|(cluster, c)| {
                if cluster >= active {
                    return 0;
                }
                match distinct.iter().position(|d| d == c) {
                    Some(i) => i,
                    None => {
                        distinct.push(*c);
                        distinct.len() - 1
                    }
                }
            })
            .collect();
        // Refit changes cluster membership and may reorder configurations.
        // A context's projection depends only on its original population and
        // the configuration. Plan the same swap-removals for every row so
        // the new order (including seed and refit ties) stays unchanged.
        let reuse: Vec<_> = distinct
            .iter()
            .map(|config| {
                let i = previous_configs.iter().position(|c| c == config)?;
                previous_configs.swap_remove(i);
                Some(i)
            })
            .collect();
        let code_context = |context: usize, row: &mut Vec<Coded>| {
            if frozen[context_map[context] as usize] {
                return;
            }
            let mut old = std::mem::take(row);
            *row = distinct
                .iter()
                .zip(&reuse)
                .map(|(&config, &slot)| {
                    if let Some(i) = slot {
                        return old.swap_remove(i);
                    }
                    let mut counts = [0u32; WIDE_TABLE_ENTRIES];
                    let (raw, total, valid) =
                        population.project(context, config, lz_min_symbol, &mut counts);
                    let mut shape = ShapeCounts::default();
                    let mut floor = phi(u64::from(total)) + raw as f64;
                    // Only literals below the LZ boundary and the context's
                    // populated lengths can occur. Distances are frozen.
                    let lengths = &population.lengths[context];
                    let end =
                        lz_min_symbol as usize + lengths.last().map_or(0, |&(s, _)| s as usize + 1);
                    let capacity = (literals[context].len() + lengths.len()).min(end);
                    let mut symbols = Vec::with_capacity(capacity);
                    for (s, &c) in counts[..end].iter().enumerate() {
                        if c != 0 {
                            shape.add(s, c);
                            floor -= phi(u64::from(c));
                            symbols.push((s as u16, c));
                        }
                    }
                    let shape = shape.normalize(u64::from(total));
                    Coded {
                        shape,
                        floor,
                        symbols,
                        raw,
                        total,
                        valid,
                    }
                })
                .collect()
        };
        match pool {
            Some(pool) if pool.num_threads() > 1 && chunks > 1 => {
                let mut blocks: Vec<_> = coded.chunks_mut(CHUNK).collect();
                pool.for_each_mut(&mut blocks, |chunk, rows| {
                    for (i, row) in rows.iter_mut().enumerate() {
                        code_context(chunk * CHUNK + i, row);
                    }
                });
            }
            _ => {
                for (context, row) in coded.iter_mut().enumerate() {
                    code_context(context, row);
                }
            }
        }
        let mut counts = vec![[0u32; WIDE_TABLE_ENTRIES]; num_clusters];
        let mut totals = vec![0u64; num_clusters];
        let mut raw_bits = 0u64;
        for context in 0..num_contexts {
            let cluster = context_map[context] as usize;
            if frozen[cluster] {
                continue;
            }
            let own = &coded[context][config_id[cluster]];
            for &(symbol, count) in &own.symbols {
                counts[cluster][symbol as usize] += count;
            }
            totals[cluster] += u64::from(own.total);
            raw_bits += own.raw;
        }
        if round == 0 {
            start_bits = raw_bits as f64;
            for cluster in 0..num_clusters {
                start_bits += phi(totals[cluster]);
                for &c in &counts[cluster] {
                    start_bits -= phi(u64::from(c));
                }
            }
        }
        // Bits saved by taking the context out of its cluster.
        let leave_bits = |own: &Coded, counts: &[u32; WIDE_TABLE_ENTRIES], total: u64| {
            let n = u64::from(own.total);
            let mut leave = phi(total) - phi(total - n) + own.raw as f64;
            for &(symbol, count) in &own.symbols {
                let c = u64::from(counts[symbol as usize]);
                leave -= phi(c) - phi(c - u64::from(count));
                if c == u64::from(count) {
                    leave += SYMBOL_HEADER_BITS;
                }
            }
            leave
        };
        // Bits added by putting it into another.
        let join_bits = |other: &Coded, counts: &[u32; WIDE_TABLE_ENTRIES], total: u64| {
            let n = u64::from(other.total);
            let mut join = phi(total + n) - phi(total) + other.raw as f64;
            for &(symbol, count) in &other.symbols {
                let c = u64::from(counts[symbol as usize]);
                join -= phi(c + u64::from(count)) - phi(c);
                if c == 0 {
                    join += SYMBOL_HEADER_BITS;
                }
            }
            join
        };
        let mut shapes = vec![Shape::default(); num_clusters];
        // A new set of fitted configurations invalidates every proposal.
        dirty.fill(true);

        let mut round_moved = false;
        let mut seed_costs = Vec::new();
        // Unlike the proposal cache, the refit tracks membership changes
        // across several passes. Frozen clusters never enter this set.
        let mut touched = vec![false; num_clusters];
        let refresh = |map: &[u8],
                       touched: &mut [bool],
                       dirty: &mut [bool],
                       config_id: &mut [usize],
                       configs: &mut [HybridUintConfig],
                       counts: &mut [[u32; WIDE_TABLE_ENTRIES]]| {
            if !joint || distinct.len() < 2 || !touched.contains(&true) {
                return;
            }
            let mut members = vec![Vec::new(); num_clusters];
            for (i, &id) in map.iter().enumerate() {
                if touched[id as usize] {
                    members[id as usize].push(i);
                }
            }
            let fit = |j: usize| {
                let group = &members[j];
                if group.is_empty() {
                    return None;
                }
                refit_family(&distinct, config_id[j], wide, phi, |k, row| {
                    let mut raw = 0;
                    for &i in group {
                        let h = &coded[i][k];
                        if !h.valid {
                            return None;
                        }
                        raw += h.raw;
                        for &(symbol, n) in &h.symbols {
                            row[symbol as usize] += n;
                        }
                    }
                    Some(raw)
                })
            };
            let updates: Vec<_> = match pool {
                Some(p) if p.num_threads() > 1 => p.map(num_clusters, fit),
                _ => (0..num_clusters).map(fit).collect(),
            };
            for (j, update) in updates.into_iter().enumerate() {
                if let Some((k, row)) = update {
                    config_id[j] = k;
                    configs[j] = distinct[k];
                    counts[j] = row;
                    // Recompute incoming and outgoing costs on the next pass.
                    dirty[j] = true;
                }
            }
            touched.fill(false);
        };
        loop {
            for _ in 0..REASSIGN_PASSES {
                // Every context's best move against this pass's starting state,
                // then applied in order, each rechecked against the live one.
                targets.clear();
                changed.clear();
                for to in 0..active {
                    if frozen[to] || totals[to] == 0 {
                        continue;
                    }
                    // Unchanged destinations retain their normalized histograms.
                    if dirty[to] {
                        let mut shape = ShapeCounts::default();
                        for (s, &c) in counts[to].iter().enumerate() {
                            if c != 0 {
                                shape.add(s, c);
                            }
                        }
                        shapes[to] = shape.normalize(totals[to]);
                    }
                    let t = Target {
                        shape: shapes[to],
                        id: to,
                        config: config_id[to],
                        total: totals[to],
                    };
                    targets.push(t);
                    if dirty[to] {
                        changed.push(t);
                    }
                }
                let map_ref: &[u8] = context_map;
                let propose = |chunk: usize, destinations: &mut [(u8, f64); CHUNK]| {
                    let start = chunk * CHUNK;
                    let contexts = &map_ref[start..(start + CHUNK).min(num_contexts)];
                    for (offset, (&from, (destination, cost))) in
                        contexts.iter().zip(destinations).enumerate()
                    {
                        let from = from as usize;
                        if frozen[from] {
                            *destination = from as u8;
                            continue;
                        }
                        let codes = &coded[start + offset];
                        let own = &codes[config_id[from]];
                        if own.total == 0 {
                            *destination = from as u8;
                            continue;
                        }
                        // If the winning cluster did not change, no other
                        // unchanged cluster can beat it. A move dirties both
                        // endpoints, including the former source which is
                        // now eligible as a destination.
                        let search = if dirty[*destination as usize] {
                            *destination = from as u8;
                            // Even a stale winner bounds every unchanged
                            // destination from below. If staying is now at
                            // least as cheap, only changed clusters can win.
                            // The first pass of a round marks all as changed.
                            let previous = *cost;
                            *cost = leave_bits(own, &counts[from], totals[from]);
                            if *cost <= previous {
                                &changed
                            } else {
                                &targets
                            }
                        } else {
                            if dirty[from] {
                                let leave = leave_bits(own, &counts[from], totals[from]);
                                if leave <= *cost {
                                    *destination = from as u8;
                                    *cost = leave;
                                }
                            }
                            &changed
                        };
                        for entry in search {
                            let to = entry.id;
                            if to == from {
                                continue;
                            }
                            let other = &codes[entry.config];
                            if !other.valid {
                                continue;
                            }
                            let target = &entry.shape;
                            let floor = other.floor
                                + SYMBOL_HEADER_BITS * f64::from(other.shape.missing(target));
                            // Compare after scaling by 1/n + 1/m to avoid division.
                            // Leave close calls to join_bits, including numerical
                            // ties from subtracting large c*log2(c) values.
                            let guard = 1e-8 * (entry.total + u64::from(other.total)) as f64 + 1e-6;
                            let slack = (*cost - floor) + guard;
                            if other.shape.gap(target) > slack * (target.inv + other.shape.inv) {
                                debug_assert!(join_bits(other, &counts[to], entry.total) > *cost);
                                continue;
                            }
                            let join = join_bits(other, &counts[to], entry.total);
                            // The full search prefers staying, then the lowest
                            // cluster id when two destinations tie.
                            if join < *cost
                                || (join == *cost
                                    && from != *destination as usize
                                    && to < *destination as usize)
                            {
                                *cost = join;
                                *destination = to as u8;
                            }
                        }
                    }
                };
                match pool {
                    Some(pool) => pool.for_each_mut(&mut proposals, propose),
                    None => {
                        for (chunk, destinations) in proposals.iter_mut().enumerate() {
                            propose(chunk, destinations);
                        }
                    }
                }
                dirty.fill(false);
                let mut pass_moved = false;
                for (context, (&(to, _), entry)) in proposals
                    .as_flattened()
                    .iter()
                    .zip(&mut *context_map)
                    .enumerate()
                {
                    let (from, to) = (*entry as usize, to as usize);
                    if to == from || totals[to] == 0 {
                        continue;
                    }
                    let own = &coded[context][config_id[from]];
                    let other = &coded[context][config_id[to]];
                    let leave = leave_bits(own, &counts[from], totals[from]);
                    let join = join_bits(other, &counts[to], totals[to]);
                    if join >= leave {
                        continue;
                    }
                    gain_sum += leave - join;
                    for &(symbol, count) in &own.symbols {
                        counts[from][symbol as usize] -= count;
                    }
                    totals[from] -= u64::from(own.total);
                    for &(symbol, count) in &other.symbols {
                        counts[to][symbol as usize] += count;
                    }
                    totals[to] += u64::from(other.total);
                    *entry = to as u8;
                    touched[from] = true;
                    touched[to] = true;
                    dirty[from] = true;
                    dirty[to] = true;
                    pass_moved = true;
                }
                if !pass_moved {
                    break;
                }
                round_moved = true;
            }
            if seedings == 0 || active >= num_clusters {
                break;
            }
            seedings -= 1;
            // Seed new clusters: contexts that code smaller alone, table included.
            seed_costs.resize(num_contexts, None);
            best_seeds.resize(active, None);
            best_seeds.fill(None);
            for (context, (&from, cost)) in context_map.iter().zip(&mut seed_costs).enumerate() {
                let from = from as usize;
                if frozen[from] {
                    continue;
                }
                let own = &coded[context][config_id[from]];
                if own.total == 0 || totals[from] == u64::from(own.total) {
                    continue;
                }
                let leave = leave_bits(own, &counts[from], totals[from]);
                // A context on its own has the same cost throughout the round.
                let (alone_bits, id) = *cost.get_or_insert_with(|| {
                    let mut best = (f64::INFINITY, 0usize);
                    for (id, alone) in coded[context].iter().enumerate() {
                        if !alone.valid {
                            continue;
                        }
                        let mut bits =
                            phi(u64::from(alone.total)) + alone.raw as f64 + SEED_CLUSTER_BITS;
                        for &(_, count) in &alone.symbols {
                            bits += SYMBOL_HEADER_BITS - phi(u64::from(count));
                        }
                        if bits < best.0 {
                            best = (bits, id);
                        }
                    }
                    best
                });
                if leave > alone_bits {
                    let benefit = leave - alone_bits;
                    // Only the first seed from a source cluster can be applied.
                    // Keep the earlier context on a benefit tie.
                    if best_seeds[from].is_none_or(|(previous, _, _)| benefit > previous) {
                        best_seeds[from] = Some((benefit, context, id));
                    }
                }
            }
            seeds.clear();
            seeds.extend(best_seeds.iter().flatten().copied());
            if seeds.is_empty() {
                break;
            }
            seeds.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(benefit, context, id) in seeds.iter().take(SEED_BATCH.min(num_clusters - active))
            {
                let from = context_map[context] as usize;
                let own = &coded[context][config_id[from]];
                for &(symbol, count) in &own.symbols {
                    counts[from][symbol as usize] -= count;
                }
                totals[from] -= u64::from(own.total);
                let to = active;
                active += 1;
                configs[to] = distinct[id];
                config_id[to] = id;
                frozen[to] = false;
                let alone = &coded[context][id];
                for &(symbol, count) in &alone.symbols {
                    counts[to][symbol as usize] += count;
                }
                totals[to] += u64::from(alone.total);
                context_map[context] = to as u8;
                touched[from] = true;
                touched[to] = true;
                dirty[from] = true;
                dirty[to] = true;
                gain_sum += benefit;
            }
            round_moved = true;
            // Let the first new tables compete under their fitted configs.
            if seedings == REASSIGN_SEEDINGS - 1 {
                refresh(
                    context_map,
                    &mut touched,
                    &mut dirty,
                    &mut config_id,
                    configs,
                    &mut counts,
                );
            }
        }
        refresh(
            context_map,
            &mut touched,
            &mut dirty,
            &mut config_id,
            configs,
            &mut counts,
        );
        moved |= round_moved;
        if !round_moved || round + 1 == rounds {
            break;
        }
        // Fit each cluster's configuration to its new members.
        previous_configs = distinct;
        let mut members = vec![Vec::new(); active];
        for (context, &cluster) in context_map.iter().enumerate() {
            let cluster = cluster as usize;
            if !frozen[cluster] {
                members[cluster].push(context);
            }
        }
        let mut values = Vec::new();
        for (config, contexts) in configs.iter_mut().zip(members) {
            values.clear();
            for context in contexts {
                values.extend_from_slice(&literals[context]);
            }
            if values.is_empty() {
                continue;
            }
            values.sort_unstable();
            values.dedup_by(|next, previous| {
                if next.0 == previous.0 {
                    previous.1 += next.1;
                    true
                } else {
                    false
                }
            });
            let max = values.last().map_or(0, |&(value, _)| value);
            *config = crate::entropy::select_free_config_counted(
                &values,
                *config,
                max,
                lz_min_symbol,
                wide,
            );
        }
    }
    if !moved || gain_sum < REASSIGN_MIN_GAIN * start_bits {
        context_map.copy_from_slice(&original_map);
        configs.copy_from_slice(&original_configs);
        return None;
    }
    // Renumber in order of first use, dropping emptied clusters.
    let mut remap = vec![u8::MAX; num_clusters];
    let mut kept: Vec<HybridUintConfig> = Vec::new();
    for entry in context_map.iter_mut() {
        let old = *entry as usize;
        if remap[old] == u8::MAX {
            remap[old] = kept.len() as u8;
            kept.push(configs[old]);
        }
        *entry = remap[old];
    }
    configs[..kept.len()].copy_from_slice(&kept);
    Some(kept.len())
}

fn rebuild_lz_histograms<T: LzTokenSource>(
    streams: &[&[T]],
    context_map: &[u8],
    min_symbol: u32,
    tail_counts: &[(u32, u32)],
    pool: Option<&ThreadPool>,
    configs: &mut [HybridUintConfig],
    histograms: &mut [Histogram],
    all: bool,
) {
    // `all`: `min_symbol` is not the one the histograms were counted with,
    // so every cluster's length symbols move.
    let rebuild: Vec<_> = configs
        .iter()
        .map(|&config| all || config != HybridUintConfig::DEFAULT)
        .collect();
    if !rebuild.contains(&true) {
        return;
    }

    // Keep the clustered default populations until a replacement is both
    // complete and valid. Validate literals while counting their new symbols.
    let distance_cluster = context_map[context_map.len() - 1] as usize;
    let configs_ref: &[HybridUintConfig] = configs;
    let (new_histograms, valid) = parallel_streams(
        streams,
        pool,
        || (vec![Histogram::new(); configs_ref.len()], rebuild.clone()),
        |(acc, valid), toks| {
            for tok in lz_tokens(toks) {
                let cluster = context_map[tok.context as usize] as usize;
                if tok.is_lz77() {
                    if valid[cluster] {
                        let (length, _, _) = lz77_length_encode(tok.value);
                        acc[cluster].add(min_symbol + length);
                    }
                    if valid[distance_cluster] {
                        let (symbol, _, _) =
                            uint_encode_with_config(tok.distance, configs_ref[distance_cluster]);
                        acc[distance_cluster].add(symbol);
                    }
                } else if valid[cluster] {
                    let (symbol, _, _) = uint_encode_with_config(tok.value, configs_ref[cluster]);
                    if symbol < min_symbol {
                        acc[cluster].add(symbol);
                    } else {
                        valid[cluster] = false;
                    }
                }
            }
        },
        |(acc, valid), (part, part_valid)| {
            merge_histograms(acc, &part);
            for (a, b) in valid.iter_mut().zip(part_valid) {
                *a &= b;
            }
        },
    );

    for (cluster, hist) in new_histograms.into_iter().enumerate() {
        if valid[cluster] {
            histograms[cluster] = hist;
        } else {
            configs[cluster] = HybridUintConfig::DEFAULT;
        }
    }
    for &(context, count) in tail_counts {
        let cluster = context_map[context as usize] as usize;
        if valid[cluster] {
            histograms[cluster].counts[0] += count;
            histograms[cluster].total_count += count;
        }
    }
    // A cluster sent back to the default configuration still holds the
    // histogram of the old `min_symbol`: count it again. The default is
    // valid under any `min_symbol` the callers pass.
    if all
        && rebuild
            .iter()
            .zip(&valid)
            .any(|(&wanted, &kept)| wanted && !kept)
    {
        rebuild_lz_histograms(
            streams,
            context_map,
            min_symbol,
            tail_counts,
            pool,
            configs,
            histograms,
            true,
        );
    }
}

// Only learned lossless trees opt into the residual classifier. Other ANS
// clients, including lossy modular, keep their original clustering model.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ClusterModel {
    Prefix,
    Ans,
    Residual,
}

impl ClusterModel {
    fn generic(ans: bool) -> Self {
        if ans { Self::Ans } else { Self::Prefix }
    }
}

// Share entropy setup across iterator adapters while retaining specialized
// token passes for each token representation.
#[allow(clippy::too_many_arguments)]
fn build_lz_pixel_code_slices<'scratch, T: LzTokenSource>(
    thorough: bool,
    streams: &[&[T]],
    tails: &[ConstantTail],
    nb_chans: usize,
    min_symbol: u32,
    refined: bool,
    model: ClusterModel,
    ans: bool,
    pool: Option<&ThreadPool>,
    scratch: &'scratch mut LzEntropyScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
) -> EntropyCode<'scratch> {
    let thorough = cfg!(any(feature = "extraslow", test)) && thorough;
    let distance_context = nb_chans as u32;
    let num_contexts = nb_chans + 1;
    assert!(num_contexts <= LZ77_MAX_CONTEXTS);
    let use_ans = refined || ans;
    let LzEntropyScratch {
        histograms,
        prefix_codes,
        context_map,
        configs,
        clustering,
        ans,
    } = scratch;
    grow_entropy_scratch(histograms, num_contexts, Histogram::new());
    let histograms = &mut histograms[..num_contexts];
    // Learned lossless trees need raw counts for reassignment anyway.
    // Count once before clustering and project the same data after it.
    let reuse = (model == ClusterModel::Residual && refined && !thorough)
        .then(|| ContextCounts::gather::<true, _>(streams, num_contexts, pool))
        .filter(|raw| raw.initial(histograms, min_symbol));
    if reuse.is_none() {
        let summed = parallel_streams(
            streams,
            pool,
            || vec![Histogram::new(); num_contexts],
            |acc, toks| {
                lz_add_histograms(lz_tokens(toks), acc, min_symbol, distance_context);
            },
            |acc, part| merge_histograms(acc, &part),
        );
        histograms.clone_from_slice(&summed);
    }

    // A constant tail's context is clustered alone: its stored tokens (if
    // any) plus the tail form a histogram the clusterer never sees, appended
    // as its own cluster afterwards. Sharing a cluster would cost the tail
    // bits in the other contexts' symbols and the decoder its constant fill.
    let tail_counts = tail_counts(tails);
    let pinned: Vec<(u32, Histogram)> = tail_counts
        .iter()
        .map(|&(context, count)| {
            let mut hist = std::mem::take(&mut histograms[context as usize]);
            hist.counts[0] += count;
            hist.total_count += count;
            (context, hist)
        })
        .collect();

    // The clusterer leaves the pinned contexts' clusters free.
    let cluster_limit = if model != ClusterModel::Prefix {
        crate::entropy::ANS_CLUSTERS_LIMIT
    } else {
        crate::entropy::CLUSTERS_LIMIT
    };
    let max_clusters = cluster_limit - pinned.len();
    let mut joint = false;
    let mut num_clusters = if model == ClusterModel::Residual
        && let Some(count) = crate::entropy::cluster_residuals(
            histograms,
            &mut context_map[..num_contexts],
            max_clusters,
            min_symbol as usize,
        ) {
        joint = reuse.is_some();
        count
    } else if model != ClusterModel::Prefix {
        crate::entropy::cluster_histograms_ans(
            histograms,
            &mut context_map[..num_contexts],
            pool,
            false,
            max_clusters,
            if thorough { 6 } else { 2 },
        )
    } else {
        cluster_histograms_fixed(
            histograms,
            &mut context_map[..num_contexts],
            refined,
            max_clusters,
            clustering,
            huffman_pool,
        )
    };
    if !pinned.is_empty() {
        for (context, hist) in pinned {
            assert!(
                num_clusters < histograms.len(),
                "a cluster slot for the constant tail"
            );
            histograms[num_clusters] = hist;
            context_map[context as usize] = num_clusters as u8;
            num_clusters += 1;
        }
        num_clusters =
            compact_clusters_first_use(&mut context_map[..num_contexts], histograms, num_clusters);
    }
    // `reassign_contexts` may add clusters: keep the whole scratch.
    let histograms = &mut histograms[..];
    let configs: &mut [HybridUintConfig] = &mut configs[..];
    let mut lz_min_symbol = min_symbol;
    // The clusters' 256-symbol counts when the code is a wide one.
    let mut wide_counts: Option<Vec<[u32; WIDE_TABLE_ENTRIES]>> = None;

    if refined {
        let context_map_ref: &[u8] = &context_map[..num_contexts];
        {
            let (samples, maxima) = if let Some(raw) = &reuse {
                raw.samples(streams, context_map_ref, num_clusters, joint, pool)
            } else {
                ordered_samples(streams, pool, context_map_ref, num_clusters)
            };
            configs[..num_clusters].copy_from_slice(&samples.select(thorough, min_symbol, pool));
            // Any configuration whose literals stay below the first LZ77
            // symbol, beyond the fixed list searched above; then the same
            // with that symbol raised, kept when it codes smaller.
            // Last, a wide code: 256 symbols with the first LZ77 symbol at
            // 192, for one more header bit per cluster.
            let incumbents = &configs[..num_clusters];
            let [(mut best, mut best_bits), (raised, raised_bits)] = samples
                .select_free::<ALPHABET_SIZE, 2>(
                    incumbents,
                    &maxima,
                    [min_symbol, LZ77_RAISED_MIN_SYMBOL.max(min_symbol)],
                    pool,
                    &mut CoderScratch::lossless(),
                );
            if LZ77_RAISED_MIN_SYMBOL > min_symbol && raised_bits < best_bits {
                (best, best_bits) = (raised, raised_bits);
                lz_min_symbol = LZ77_RAISED_MIN_SYMBOL;
            }
            // Only a code the raised symbol already helped is short of
            // literal symbols.
            if LZ77_WIDE_MIN_SYMBOL > min_symbol && lz_min_symbol != min_symbol {
                let [(wide, wide_bits)] = samples.select_free::<WIDE_TABLE_ENTRIES, 1>(
                    incumbents,
                    &maxima,
                    [LZ77_WIDE_MIN_SYMBOL],
                    pool,
                    &mut CoderScratch::lossless(),
                );
                if wide_bits < best_bits * LZ77_WIDE_MARGIN {
                    best = wide;
                    lz_min_symbol = LZ77_WIDE_MIN_SYMBOL;
                    wide_counts = Some(Vec::new());
                }
            }
            configs[..num_clusters].copy_from_slice(&best);
        }
        let mut regrouped = false;
        {
            let frozen: Vec<u32> = tail_counts.iter().map(|&(context, _)| context).collect();
            let temporary;
            let raw = if let Some(raw) = &reuse {
                raw
            } else {
                temporary = ContextCounts::gather::<false, _>(streams, num_contexts, pool);
                &temporary
            };
            if let Some(count) = reassign_contexts(
                raw,
                &mut context_map[..num_contexts],
                &mut configs[..histograms.len().min(crate::entropy::ANS_CLUSTERS_LIMIT)],
                num_clusters,
                lz_min_symbol,
                wide_counts.is_some(),
                if thorough { 2 } else { 1 },
                joint,
                &frozen,
                pool,
            ) {
                num_clusters = count;
                regrouped = true;
            }
        }
        let context_map_ref: &[u8] = &context_map[..num_contexts];
        let configs = &mut configs[..num_clusters];
        if let Some(raw) = &reuse {
            raw.rebuild(
                context_map_ref,
                lz_min_symbol,
                &tail_counts,
                configs,
                &mut histograms[..num_clusters],
                wide_counts.as_mut(),
            );
        } else if wide_counts.is_some() {
            wide_counts = Some(count_wide_histograms(
                streams,
                context_map_ref,
                lz_min_symbol,
                &tail_counts,
                pool,
                configs,
            ));
        } else {
            rebuild_lz_histograms(
                streams,
                context_map_ref,
                lz_min_symbol,
                &tail_counts,
                pool,
                configs,
                &mut histograms[..num_clusters],
                regrouped || lz_min_symbol != min_symbol,
            );
        }
    } else {
        configs.fill(crate::entropy::HybridUintConfig::DEFAULT);
    }

    finish_lz_entropy(
        &histograms[..num_clusters],
        wide_counts.as_deref(),
        prefix_codes,
        &context_map[..num_contexts],
        &configs[..num_clusters],
        ans,
        huffman_pool,
        use_ans,
        lz_min_symbol,
    )
}

// Code construction no longer depends on the input token representation.
fn finish_lz_entropy<'a>(
    histograms: &[Histogram],
    wide_counts: Option<&[[u32; WIDE_TABLE_ENTRIES]]>,
    prefix_codes: &'a mut Vec<PrefixCode>,
    context_map: &'a [u8],
    configs: &'a [crate::entropy::HybridUintConfig],
    ans: &'a mut crate::coder_scratch::LzAnsScratch,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    use_ans: bool,
    lz_min_symbol: u32,
) -> EntropyCode<'a> {
    let num_contexts = context_map.len();
    let num_clusters = histograms.len();
    grow_entropy_scratch(prefix_codes, num_clusters, PrefixCode::zero());
    let prefix_codes = &mut prefix_codes[..num_clusters];
    if use_ans {
        prefix_codes.fill(PrefixCode::zero());
    } else {
        build_huffman_codes_into(histograms, prefix_codes, huffman_pool);

        // Apply the single-symbol patch (mirrors build_pixel_code) per cluster so
        // that contexts with one unique symbol still emit a parseable code.
        for pc in prefix_codes.iter_mut() {
            let mut nonzero = 0;
            let mut idx = 0;
            for (i, &d) in pc.depths.iter().enumerate() {
                if d != 0 {
                    nonzero += 1;
                    idx = i;
                    if nonzero > 1 {
                        break;
                    }
                }
            }
            if nonzero == 1 {
                if idx == 0 {
                    pc.depths[idx] = 0;
                    pc.bits[idx] = 0;
                } else {
                    pc.depths[0] = 1;
                    pc.bits[0] = 0;
                    pc.depths[idx] = 1;
                    pc.bits[idx] = 1;
                }
            }
        }
    }
    if use_ans {
        let (hists, symbols, reverse_maps) = match wide_counts {
            Some(counts) => crate::entropy::build_wide_ans_code_parts(counts),
            None => crate::entropy::build_ans_code_parts(histograms, true),
        };
        ans.histograms = hists;
        ans.symbols = symbols;
        ans.reverse_maps = reverse_maps;
    } else {
        ans.histograms.clear();
        ans.symbols.clear();
        ans.reverse_maps.clear();
    }
    EntropyCode {
        context_map: &context_map[..num_contexts],
        num_contexts,
        prefix_codes,
        hybrid_uint_configs: configs,
        num_prefix_codes: num_clusters,
        orig_context_map: None,
        orig_num_contexts: num_contexts,
        use_prefix_code: !use_ans,
        ans_histograms: &ans.histograms,
        ans_symbols: &ans.symbols,
        ans_reverse_maps: &ans.reverse_maps,
        lz_min_symbol,
        ans_log_alpha: if wide_counts.is_some() {
            crate::entropy::WIDE_LOG_ALPHA_SIZE
        } else {
            crate::entropy::ANS_LOG_ALPHA_SIZE
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_families_reserve_the_constant_tail_and_empty_distance() {
        let mut tokens = Vec::new();
        for context in 0..512 {
            for _ in 0..16 {
                tokens.push(LzToken::pixel(context, context % 4));
            }
        }
        let mut scratch = CoderScratch::lossless();
        let settings = crate::lossless::LosslessSettings::rgb8(
            crate::Speed::Medium,
            crate::DecodingSpeed::Slow,
        );
        let code = build_learned_pixel_code(
            settings,
            &[tokens.as_slice()],
            &[ConstantTail {
                context: 512,
                count: 1024,
            }],
            513,
            64,
            &ThreadPool::new_lossless(1),
            &mut scratch.lz_entropy,
            &mut scratch.huffman_pool,
        );
        let tail = code.context_map[512];
        let distance = code.context_map[513];
        assert_ne!(tail, distance);
        assert!(
            code.context_map[..512]
                .iter()
                .all(|&id| id != tail && id != distance)
        );
        assert_eq!(
            code.ans_symbols[tail as usize][0].freq as u32,
            crate::entropy::ANS_TAB_SIZE
        );
    }

    #[test]
    fn refit_preserves_lengths_and_rejects_colliding_configs() {
        let signed = HybridUintConfig {
            lsb_in_token: 1,
            ..HybridUintConfig::DEFAULT
        };
        let colliding = HybridUintConfig {
            split_exponent: 7,
            msb_in_token: 6,
            lsb_in_token: 1,
        };
        let configs = [HybridUintConfig::DEFAULT, signed, colliding];
        let mut tokens = vec![LzToken::pixel(0, 16); 2048];
        tokens.push(LzToken::pixel(0, 1020));
        tokens.push(LzToken::lz77(0, 20, 1));
        let raw = ContextCounts::gather::<true, _>(&[&tokens], 2, None);
        for (wide, min) in [(false, 64), (true, 192)] {
            let phi = |v: u64| v as f64 * (v as f64).log2();
            let project = |i: usize, row: &mut [u32; WIDE_TABLE_ENTRIES]| {
                let (extra, _, valid) = raw.project(0, configs[i], min, row);
                valid.then_some(extra)
            };
            assert!(project(2, &mut [0; WIDE_TABLE_ENTRIES]).is_none());
            let (id, row) = refit_family(&configs, 0, wide, phi, project).unwrap();
            assert_eq!(id, 1);
            assert_eq!(row[(min + lz77_length_encode(20).0) as usize], 1);
            assert_eq!(row[16], 2048);
            assert_eq!(row.iter().sum::<u32>() as usize, tokens.len());
            assert!(refit_family(&configs, 1, wide, phi, project).is_none());
        }
    }

    #[test]
    fn moved_contexts_refit_without_changing_pinned_tables() {
        // The first cluster loses its zero population. Its remaining
        // literals all have the same sign, so use the low-bit config.
        let mut tokens = Vec::new();
        for (ctx, v) in [(0, 0), (1, 16), (2, 0), (3, 16)] {
            tokens.extend(std::iter::repeat_n(LzToken::pixel(ctx, v), 1024));
        }
        let raw = ContextCounts::gather::<true, _>(&[&tokens], 5, None);
        let sign = HybridUintConfig {
            lsb_in_token: 1,
            ..HybridUintConfig::DEFAULT
        };
        for joint in [false, true] {
            let mut map = [0, 0, 1, 2, 3];
            let mut configs = [HybridUintConfig::DEFAULT; 4];
            configs[3] = sign;
            assert_eq!(
                reassign_contexts(
                    &raw,
                    &mut map,
                    &mut configs,
                    4,
                    64,
                    false,
                    1,
                    joint,
                    &[3],
                    None
                ),
                Some(4)
            );
            assert_eq!(map, [0, 1, 0, 2, 3]);
            assert_eq!(
                configs[1],
                if joint {
                    sign
                } else {
                    HybridUintConfig::DEFAULT
                }
            );
            assert_eq!(configs[2], HybridUintConfig::DEFAULT);
            assert_eq!(configs[3], sign);
        }
    }

    #[test]
    fn reassignment_reuses_projections_in_refitted_order() {
        // Refit moves the zero-split configuration from third to first,
        // introduces a new configuration and retains the distance config.
        // Reusing projections by their old positions changes the final map.
        let mut tokens = Vec::new();
        for (ctx, (value, count)) in [(2, 64), (1, 64), (2, 128), (18, 128), (0, 32)]
            .into_iter()
            .enumerate()
        {
            tokens.extend(std::iter::repeat_n(
                LzToken::pixel(ctx as u32, value),
                count,
            ));
        }
        let raw = ContextCounts::gather::<false, _>(&[&tokens], 6, None);
        let config = |split_exponent, msb_in_token| HybridUintConfig {
            split_exponent,
            msb_in_token,
            lsb_in_token: 0,
        };
        let mut configs = [config(2, 0), config(4, 2), config(0, 0), config(4, 2)];
        let mut map = [0, 0, 1, 1, 2, 3];
        let kept = reassign_contexts(
            &raw,
            &mut map,
            &mut configs,
            4,
            LZ77_MIN_SYMBOL,
            false,
            2,
            false,
            &[],
            None,
        );
        assert_eq!(kept, Some(4));
        assert_eq!(map, [0, 1, 0, 0, 2, 3]);
        assert_eq!(
            configs,
            [config(4, 4), config(0, 0), config(0, 0), config(4, 2)]
        );
    }

    #[test]
    fn reassignment_preserves_destination_ties_after_pruning() {
        // Context 0 can join either of two clusters for exactly the same
        // price. Choose cluster 1, then keep it on the next pass when
        // leaving and joining cluster 2 have equal costs.
        let mut tokens = Vec::new();
        for (context, value, count) in [
            (0, 0, 16),
            (1, 1, 256),
            (2, 0, 224),
            (2, 2, 32),
            (3, 0, 224),
            (3, 3, 32),
            (4, 1, 256),
        ] {
            tokens.extend((0..count).map(|_| LzToken::pixel(context, value)));
        }
        let mut map = [0, 0, 1, 2, 3, 4];
        let mut configs = [HybridUintConfig::DEFAULT; 5];
        let raw = ContextCounts::gather::<false, _>(&[tokens.as_slice()], map.len(), None);
        let kept = reassign_contexts(
            &raw,
            &mut map,
            &mut configs,
            5,
            LZ77_MIN_SYMBOL,
            false,
            1,
            false,
            &[],
            None,
        );
        // The emptied source disappears when clusters are renumbered.
        assert_eq!(kept, Some(4));
        assert_eq!(map, [0, 1, 0, 2, 1, 3]);
    }

    #[test]
    fn rgb_run_counts_match_the_parser_at_every_short_run_boundary() {
        use super::super::run_tokens_in_channels;

        // Include overlapping candidate runs, different contexts within a
        // copy, empty channels and equal values across channel boundaries.
        for pattern in 0u32..1024 {
            let tokens: Vec<_> = (0..10)
                .map(|i| Token::new(i % 3, if pattern & (1 << i) == 0 { 0 } else { 511 }))
                .collect();
            let channels = [tokens.clone(), Vec::new(), tokens];
            let (actual, _) = FastPrefix::count_rgb(&channels, 3, 64);
            let expected = FastPrefix::count(run_tokens_in_channels(&channels), 3, 64);
            assert_eq!(actual.token_count, expected.token_count);
            assert_eq!(actual.extra_bits, expected.extra_bits);
            for (a, b) in actual.histograms.iter().zip(&expected.histograms) {
                assert_eq!(a.counts, b.counts, "pattern {pattern:010b}");
                assert_eq!(a.total_count, b.total_count);
            }
        }
    }

    #[test]
    fn fast_rgb_reuses_the_run_histogram_for_ans() {
        use super::super::{
            lz77_compress_runs_channels, run_tokens_in_channels, write_literal_ans_chunks,
            write_lz_section,
        };
        use crate::bit_writer::BitWriter;
        use crate::entropy::write_entropy_code;

        for run in [0, 3, 4, 20] {
            let channels: Vec<Vec<_>> = (0..3)
                .map(|c| {
                    (0..2048)
                        .map(|i| Token::new((i + c) % 5, if i < run { 0 } else { i % 509 }))
                        .collect()
                })
                .collect();
            let tokens = lz77_compress_runs_channels(channels.clone());
            let mut scratch = CoderScratch::lossless();
            let reference = build_lz_pixel_code_ans(
                false,
                std::iter::once(tokens.as_slice()),
                5,
                64,
                false,
                true,
                &mut scratch.lz_entropy,
                &mut scratch.huffman_pool,
            );
            let mut expected = BitWriter::new();
            write_entropy_code(&reference, &mut scratch.huffman_pool, &mut expected);
            write_lz_section(&tokens, 5, &reference, 64, &mut expected);

            let (prefix, literal) = FastPrefix::count_rgb(&channels, 5, 64);
            let check = |a: &FastPrefix, b: FastPrefix| {
                assert_eq!(a.token_count, b.token_count);
                assert_eq!(a.extra_bits, b.extra_bits);
                for (x, y) in a.histograms.iter().zip(b.histograms) {
                    assert_eq!(x.counts, y.counts);
                    assert_eq!(x.total_count, y.total_count);
                }
            };
            check(
                &prefix,
                FastPrefix::count(run_tokens_in_channels(&channels), 5, 64),
            );
            check(
                &literal,
                FastPrefix::count(
                    channels
                        .iter()
                        .flatten()
                        .map(|t| LzToken::pixel(t.context, t.value)),
                    5,
                    64,
                ),
            );
            assert_eq!(prefix.token_count, tokens.len());
            let code = prefix.build_ans(&mut scratch.lz_entropy, &mut scratch.huffman_pool);
            let mut actual = BitWriter::new();
            write_entropy_code(&code, &mut scratch.huffman_pool, &mut actual);
            if tokens.len() == 3 * 2048 {
                let chunks: Vec<_> = channels.iter().map(Vec::as_slice).collect();
                write_literal_ans_chunks(&chunks, &code, &mut actual);
            } else {
                write_lz_section(&tokens, 5, &code, 64, &mut actual);
            }
            assert_eq!(expected.bits_written(), actual.bits_written());
            expected.zero_pad_to_byte();
            actual.zero_pad_to_byte();
            assert_eq!(expected.into_bytes(), actual.into_bytes());
        }
    }

    #[test]
    fn refined_histograms_keep_default_clusters_when_a_literal_is_invalid() {
        let first = [
            LzToken::pixel(0, 31),
            LzToken::lz77(0, 20, 150),
            LzToken::pixel(1, 12),
            LzToken::pixel(2, 3),
        ];
        let second = [LzToken::pixel(1, 64), LzToken::pixel(0, 60)];
        let streams = [first.as_slice(), second.as_slice()];
        let mut defaults = vec![Histogram::new(); 4];
        lz_add_histograms(first.into_iter().chain(second), &mut defaults, 64, 3);
        let distance = defaults.pop().unwrap();
        merge_histograms(&mut defaults[1..2], &[distance]);
        let tails = [(0, 5), (2, 7)];
        for (context, count) in tails {
            defaults[context as usize].counts[0] += count;
            defaults[context as usize].total_count += count;
        }
        let accepted = HybridUintConfig {
            split_exponent: 5,
            msb_in_token: 0,
            lsb_in_token: 0,
        };
        let rejected = HybridUintConfig {
            split_exponent: 6,
            msb_in_token: 1,
            lsb_in_token: 0,
        };
        let pool = ThreadPool::new_lossless(2);
        for pool in [None, Some(&pool)] {
            let mut histograms = defaults.clone();
            let mut configs = [accepted, rejected, HybridUintConfig::DEFAULT];
            rebuild_lz_histograms(
                &streams,
                &[0, 1, 2, 1],
                64,
                &tails,
                pool,
                &mut configs,
                &mut histograms,
                false,
            );
            assert_eq!(
                configs,
                [
                    accepted,
                    HybridUintConfig::DEFAULT,
                    HybridUintConfig::DEFAULT
                ],
            );
            let mut expected = Histogram::new();
            expected.counts[0] = 5;
            expected.total_count = 5;
            for symbol in [31, 32, 80] {
                expected.add(symbol);
            }
            assert_eq!(histograms[0].counts, expected.counts);
            assert_eq!(histograms[0].total_count, expected.total_count);
            for cluster in [1, 2] {
                assert_eq!(histograms[cluster].counts, defaults[cluster].counts);
                assert_eq!(
                    histograms[cluster].total_count,
                    defaults[cluster].total_count
                );
            }
        }
    }
    #[test]
    fn a_raised_min_symbol_recounts_every_cluster() {
        // Three token bits beyond the exponent put 1200 at symbol 65: over
        // the default first LZ77 symbol, under the raised one.
        let wide = HybridUintConfig {
            split_exponent: 4,
            msb_in_token: 3,
            lsb_in_token: 0,
        };
        assert_eq!(crate::entropy::uint_encode_with_config(1200, wide).0, 65);
        let tokens = [
            LzToken::pixel(0, 1200),
            LzToken::lz77(0, 20, 150),
            LzToken::pixel(1, 5),
            LzToken::lz77(1, 3, 1),
        ];
        let streams = [tokens.as_slice()];
        let mut defaults = vec![Histogram::new(); 3];
        lz_add_histograms(tokens, &mut defaults, 64, 2);
        let length_20 = lz77_length_encode(20).0;
        let length_3 = lz77_length_encode(3).0;
        assert_eq!(defaults[1].counts[(64 + length_3) as usize], 1);

        // At the default symbol the wide cluster falls back and nothing moves.
        let mut histograms = defaults.clone();
        let mut configs = [wide, HybridUintConfig::DEFAULT, HybridUintConfig::DEFAULT];
        rebuild_lz_histograms(
            &streams,
            &[0, 1, 2],
            64,
            &[],
            None,
            &mut configs,
            &mut histograms,
            false,
        );
        assert_eq!(configs[0], HybridUintConfig::DEFAULT);
        assert_eq!(histograms[0].counts, defaults[0].counts);

        // Raised: the wide literal is kept, and the lengths of both clusters,
        // the default-configured one included, sit above the new symbol.
        let mut histograms = defaults.clone();
        let mut configs = [wide, HybridUintConfig::DEFAULT, HybridUintConfig::DEFAULT];
        rebuild_lz_histograms(
            &streams,
            &[0, 1, 2],
            LZ77_RAISED_MIN_SYMBOL,
            &[],
            None,
            &mut configs,
            &mut histograms,
            true,
        );
        assert_eq!(configs[0], wide);
        let mut first = Histogram::new();
        first.add(65);
        first.add(LZ77_RAISED_MIN_SYMBOL + length_20);
        assert_eq!(histograms[0].counts, first.counts);
        let mut second = Histogram::new();
        second.add(5);
        second.add(LZ77_RAISED_MIN_SYMBOL + length_3);
        assert_eq!(histograms[1].counts, second.counts);
        assert_eq!(histograms[2].counts, defaults[2].counts);
    }

    #[test]
    fn wide_counts_hold_symbols_past_127_and_fall_back_together() {
        // Four token bits beyond the exponent: 3000 is symbol 135.
        let wide = HybridUintConfig {
            split_exponent: 4,
            msb_in_token: 4,
            lsb_in_token: 0,
        };
        assert_eq!(crate::entropy::uint_encode_with_config(3000, wide).0, 135);
        // Eight token bits put a 21-bit value past the first LZ77 symbol.
        let overflowing = HybridUintConfig {
            split_exponent: 8,
            msb_in_token: 8,
            lsb_in_token: 0,
        };
        let big = 1 << 20;
        assert!(
            crate::entropy::uint_encode_with_config(big, overflowing).0 >= LZ77_WIDE_MIN_SYMBOL
        );
        let tokens = [
            LzToken::pixel(0, 3000),
            LzToken::lz77(0, 20, 150),
            LzToken::pixel(1, big),
            LzToken::pixel(1, 5),
        ];
        let streams = [tokens.as_slice()];
        let pool = ThreadPool::new_lossless(2);
        for pool in [None, Some(&pool)] {
            let mut configs = [wide, overflowing, HybridUintConfig::DEFAULT];
            let counts = count_wide_histograms(
                &streams,
                &[0, 1, 2],
                LZ77_WIDE_MIN_SYMBOL,
                &[(1, 7)],
                pool,
                &mut configs,
            );
            assert_eq!(
                configs,
                [wide, HybridUintConfig::DEFAULT, HybridUintConfig::DEFAULT]
            );
            let mut first = [0u32; WIDE_TABLE_ENTRIES];
            first[135] = 1;
            first[(LZ77_WIDE_MIN_SYMBOL + lz77_length_encode(20).0) as usize] = 1;
            assert_eq!(counts[0], first);
            // The second cluster is counted under the default, tail included.
            let mut second = [0u32; WIDE_TABLE_ENTRIES];
            second[0] = 7;
            second[5] += 1;
            second[uint_encode(big).0 as usize] += 1;
            assert_eq!(counts[1], second);
            let mut distance = [0u32; WIDE_TABLE_ENTRIES];
            distance[uint_encode(150).0 as usize] = 1;
            assert_eq!(counts[2], distance);
        }
        let longest = lz77_length_encode(u32::MAX).0;
        assert!(LZ77_WIDE_MIN_SYMBOL + longest < WIDE_TABLE_ENTRIES as u32);
    }

    #[test]
    fn every_length_symbol_fits_above_the_raised_min_symbol() {
        let longest = lz77_length_encode(u32::MAX).0;
        assert!(LZ77_RAISED_MIN_SYMBOL + longest < crate::entropy::ALPHABET_SIZE as u32);
    }
}
