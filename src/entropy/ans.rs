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

// rANS entropy coding for JXL. Every format-bearing routine below was
// transcribed from libjxl (ans_common.{h,cc}, ans_params.h, enc_ans.{h,cc},
// dec_ans.{h,cc}) — not reconstructed from memory — and validated by
// round-tripping against a decoder also transcribed from libjxl:
//   * histogram normalization + encoding: randomized round-trips
//     (1-, 2-, and >=3-symbol/general cases).  [hist_selftest.rs]
//   * alias table + reverse_map + put_symbol + token stream: 8000 randomized
//     round-trips, and the libjxl final-state check (state == ANS_SIGNATURE<<16
//     after decode) passes every trial.  [ans_full_selftest.rs]
//
// Run the djxl pixel-identity oracle before trusting format-bearing changes end
// to end.

use super::TokenSlice;
use super::histogram::Histogram;
use super::token::Token;
use crate::bit_writer::BitWriter;
use crate::entropy::dlog2::{f_fmla, f_log2};
#[cfg(not(target_arch = "aarch64"))]
use crate::fast_divide::DividerU64;
use std::sync::OnceLock;

pub(crate) const ANS_LOG_TAB_SIZE: u32 = 12;
pub(crate) const ANS_TAB_SIZE: u32 = 1 << ANS_LOG_TAB_SIZE; // 4096
pub(crate) const ANS_SIGNATURE: u32 = 0x13;

/// A normalized ANS distribution together with the representation selected for
/// its bitstream header. Method 0 is flat, method 1 is the lowest precision,
/// and methods 2..=12 use progressively more count precision. Small trees use
/// their dedicated representation regardless of `method`.
#[derive(Clone)]
pub(crate) struct AnsHistogram {
    pub(crate) freqs: Vec<u16>,
    method: u8,
    omit_pos: u8,
    cost: f64,
}

// Alias-table geometry for the 128-symbol alphabet (log_alpha_size = 7).
const LOG_ALPHA_SIZE: usize = 7;
const TABLE_ENTRIES: usize = 1 << LOG_ALPHA_SIZE; // 128

/// Symbols of a wide code (`log_alpha_size = 8`), the largest the format has.
/// Only the lossless pixel streams build one, after clustering; every
/// histogram pass before that stays at `TABLE_ENTRIES`.
pub(crate) const WIDE_TABLE_ENTRIES: usize = 256;

pub(crate) fn normalize_counts(counts: &[u32], freqs: &mut Vec<u16>) {
    let n = counts.len();
    if freqs.len() != n {
        freqs.resize(n, 0);
    }
    normalize_counts_into(counts, freqs);
}

/// Keep the first maximum on ties. Separating the value reduction from the
/// position search avoids vectorizing a wide index alongside every count.
#[inline]
fn first_maximum(freqs: &[u16]) -> (usize, u16) {
    let maximum = freqs.iter().copied().max().unwrap_or(0);
    let position = freqs.iter().position(|&freq| freq == maximum).unwrap_or(0);
    (position, maximum)
}

pub(crate) fn normalize_counts_into(counts: &[u32], freqs: &mut [u16]) {
    normalize_counts_first_maximum(counts, freqs);
}

/// Normalize and return the position of the first maximum frequency, which
/// the deficit branch already knows without another scan.
pub(crate) fn normalize_counts_first_maximum(counts: &[u32], freqs: &mut [u16]) -> usize {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    normalize_counts_with_total(counts, freqs, total)
}

fn normalize_counts_with_total(counts: &[u32], freqs: &mut [u16], total: u64) -> usize {
    debug_assert_eq!(counts.len(), freqs.len());
    if total == 0 {
        freqs.fill(0);
        return 0;
    }
    let table = ANS_TAB_SIZE as i64;
    let mut sum = 0i64;
    // With T <= 2^24, rounding 2^60 / T up adds less than
    // T / 2^48 <= 1 / T to count * 4096 / T. Even the closest
    // noninteger quotient cannot cross the next integer. The product
    // is at most 2^60 + T. AVX2 lacks packed 64-bit multiplication.
    let (mut mi, mut mf) = if !cfg!(target_feature = "avx2") && total <= 1 << 24 {
        let mut maximum = 0u16;
        const SHIFT: u32 = 60 - ANS_LOG_TAB_SIZE;
        let scale = (1u64 << 60).div_ceil(total);
        for (freq, &count) in freqs.iter_mut().zip(counts) {
            let normalized = ((u64::from(count) * scale) >> SHIFT) as u16;
            *freq = normalized.max(u16::from(count != 0));
            sum += i64::from(*freq);
            maximum = maximum.max(*freq);
        }
        let index = freqs.iter().position(|&freq| freq == maximum).unwrap();
        (index, maximum)
    } else {
        // AArch64's hardware divide wins over reciprocal setup for these short
        // histograms; other targets reuse the precomputed 64-bit divisor.
        #[cfg(target_arch = "aarch64")]
        let divider = total;
        #[cfg(not(target_arch = "aarch64"))]
        let divider = DividerU64::new(total);
        // A positive count below twice one normalized unit always produces 1
        // after the minimum-frequency clamp. The shifted threshold avoids
        // overflowing even when the total count is large.
        let unit_limit = (total - 1) >> (ANS_LOG_TAB_SIZE - 1);
        for (freq, &count) in freqs.iter_mut().zip(counts.iter()) {
            *freq = if u64::from(count) <= unit_limit {
                u16::from(count != 0)
            } else {
                (u64::from(count) * u64::from(ANS_TAB_SIZE) / divider) as u16
            };
            sum += i64::from(*freq);
        }
        first_maximum(freqs)
    };
    while sum > table && mf > 1 {
        // A minimum frequency of one can leave many units to remove.
        // Until the next tie, every unit comes from the same maximum.
        // For a small surplus the extra scan costs more than it saves.
        let surplus = sum - table;
        let take = if surplus > 2 {
            let runner_up = freqs[..mi]
                .iter()
                .chain(&freqs[mi + 1..])
                .copied()
                .max()
                .unwrap_or(1)
                .max(1);
            // At a tie remove just one from the first maximum.
            surplus.min(i64::from((mf - runner_up).max(1)))
        } else {
            1
        };
        freqs[mi] -= take as u16;
        sum -= take;
        (mi, mf) = first_maximum(freqs);
    }
    // Adding a deficit to the first maximum keeps it first.
    if sum < table {
        freqs[mi] += (table - sum) as u16;
    }
    mi
}

/// Length of the populated alphabet prefix, scanning eight counts at a time
/// since most of the 128-entry table is usually empty.
pub(crate) fn populated_alphabet_size(counts: &[u32]) -> usize {
    let (chunks, tail) = counts.as_chunks::<8>();
    if let Some(i) = tail.iter().rposition(|&c| c != 0) {
        return chunks.len() * 8 + i + 1;
    }
    for (k, chunk) in chunks.iter().enumerate().rev() {
        if chunk.iter().fold(0u32, |acc, &c| acc | c) != 0 {
            let i = chunk.iter().rposition(|&c| c != 0).unwrap_or(0);
            return k * 8 + i + 1;
        }
    }
    0
}

#[derive(Clone, Copy)]
struct AllowedCount {
    count: u16,
    step_log: u8,
    delta_log: f64,
}

struct AllowedCounts {
    descending: Vec<AllowedCount>,
    index: Box<[u16; ANS_TAB_SIZE as usize]>,
}

static ALLOWED_COUNTS: OnceLock<[AllowedCounts; ANS_LOG_TAB_SIZE as usize]> = OnceLock::new();
static COUNT_LOG2: OnceLock<Box<[f64]>> = OnceLock::new();

fn count_log2() -> &'static [f64] {
    COUNT_LOG2.get_or_init(|| {
        (0..=ANS_TAB_SIZE)
            .map(|v| if v == 0 { 0.0 } else { f_log2(v as f64) })
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

fn allowed_counts() -> &'static [AllowedCounts; ANS_LOG_TAB_SIZE as usize] {
    ALLOWED_COUNTS.get_or_init(|| {
        let logs = count_log2();
        core::array::from_fn(|shift| {
            let mut descending = Vec::with_capacity(ANS_TAB_SIZE as usize);
            let mut index = Box::new([0u16; ANS_TAB_SIZE as usize]);
            let mut last = u16::MAX;
            for i in (0..ANS_TAB_SIZE as u16).rev() {
                let step_log = if i == 0 {
                    0
                } else {
                    let log = floor_log2(i as u32) as i32;
                    (log - get_pop_count_precision(log, shift as i32)) as u8
                };
                let current = i & !((1u16 << step_log) - 1);
                if current == last {
                    // All counts rounded down to the same representable
                    // value share the same entry.
                    index[i as usize] = (descending.len() - 1) as u16;
                    continue;
                }
                last = current;
                let slot = descending.len();
                index[i as usize] = slot as u16;
                if current == 0 {
                    descending.push(AllowedCount {
                        count: 0,
                        step_log: 0,
                        delta_log: f64::INFINITY,
                    });
                } else {
                    let previous = descending.last().map_or(current, |v| v.count);
                    descending.push(AllowedCount {
                        count: current,
                        step_log: if slot == 0 {
                            0
                        } else {
                            floor_log2((previous - current) as u32) as u8
                        },
                        delta_log: if slot == 0 {
                            0.0
                        } else {
                            logs[previous as usize] - logs[current as usize]
                        },
                    });
                }
            }
            AllowedCounts { descending, index }
        })
    })
}

/// `1 / 2^k`, exact, for the rebalance scores' step normalization.
static STEP_RECIPROCAL: [f64; ANS_LOG_TAB_SIZE as usize] = {
    let mut table = [0.0; ANS_LOG_TAB_SIZE as usize];
    let mut k = 0;
    while k < table.len() {
        table[k] = 1.0 / (1u32 << k) as f64;
        k += 1;
    }
    table
};

#[derive(Clone, Copy)]
struct AdjustableBin {
    source_count: u32,
    count_index: usize,
    bin_index: usize,
}

/// The initial rounded frequencies and the first maximum are common
/// to all precision probes. A nonzero target at or below one always
/// contributes exactly one and is never adjustable.
struct Rebalance {
    omit_pos: usize,
    max_source: u32,
    fixed: Vec<u16>,
    rest: i32,
    /// Fixed starting targets, indexed by rounded frequency in `allowed.index`.
    targets: Vec<AdjustableBin>,
    /// Mutable per-probe bins, indexed in `allowed.descending`.
    bins: Vec<AdjustableBin>,
}

impl Rebalance {
    fn new(counts: &[u32], alphabet_size: usize) -> Self {
        // Only histograms with at least three populated symbols reach
        // this search. The omitted maximum necessarily has target > 1.
        let counts_len = counts.len();
        let counts = &counts[..alphabet_size];
        let total: u64 = counts.iter().map(|&v| v as u64).sum();
        let norm = ANS_TAB_SIZE as f64 / total as f64;
        let mut omit_pos = 0;
        let mut max_source = 0;
        let mut fixed = vec![0; counts_len];
        let mut rest = ANS_TAB_SIZE as i32;
        let mut targets = Vec::with_capacity(alphabet_size);
        for (i, &source) in counts.iter().enumerate() {
            if source > max_source {
                max_source = source;
                omit_pos = i;
            }
            let target = source as f64 * norm;
            if target > 1.0 {
                targets.push(AdjustableBin {
                    source_count: source,
                    count_index: target.round().min(4095.0) as usize,
                    bin_index: i,
                });
            } else if source != 0 {
                fixed[i] = 1;
                rest -= 1;
            }
        }
        targets.retain(|b| b.bin_index != omit_pos);
        Self {
            omit_pos,
            max_source,
            fixed,
            rest,
            bins: Vec::with_capacity(targets.len()),
            targets,
        }
    }

    /// Normalize to a distribution representable with `shift` precision.
    /// The first largest bin absorbs the remainder while the others move
    /// greedily among representable counts.
    fn probe(&mut self, shift: usize) -> Option<AnsHistogram> {
        let allowed = &allowed_counts()[shift];
        let logs = count_log2();
        let mut omit_pos = self.omit_pos;
        let max_source = self.max_source;
        let mut rest = self.rest;
        let bins = &mut self.bins;
        bins.clear();
        for &target in &self.targets {
            let count_index = allowed.index[target.count_index] as usize;
            rest -= i32::from(allowed.descending[count_index].count);
            bins.push(AdjustableBin {
                count_index,
                ..target
            });
        }
        let mut freqs = self.fixed.clone();
        if !bins.is_empty() {
            let max_step_log = allowed.descending[1].step_log as usize;
            loop {
                let mut balance_inc = [0.0f64; ANS_LOG_TAB_SIZE as usize - 1];
                let mut balance_dec = [0.0f64; ANS_LOG_TAB_SIZE as usize - 1];
                for log in 0..=max_step_log {
                    let delta = 1i32 << log;
                    if rest >= ANS_TAB_SIZE as i32 {
                        balance_inc[log] = 0.0;
                        balance_dec[log] = 0.0;
                    } else if rest > 1 {
                        balance_inc[log] = if rest > delta {
                            max_source as f64
                                * (logs[rest as usize] - logs[(rest - delta) as usize])
                        } else {
                            f64::INFINITY
                        };
                        balance_dec[log] = if rest + delta < ANS_TAB_SIZE as i32 {
                            max_source as f64
                                * (logs[(rest + delta) as usize] - logs[rest as usize])
                        } else {
                            f64::INFINITY
                        };
                    } else {
                        balance_inc[log] = f64::INFINITY;
                        balance_dec[log] = f64::INFINITY;
                    }
                }

                // Division by a power of two is exact, so multiplying by its
                // reciprocal gives bit-identical scores.
                let inc_delta = |b: &AdjustableBin| {
                    let a = allowed.descending[b.count_index];
                    (b.source_count as f64 * a.delta_log - balance_inc[a.step_log as usize])
                        * STEP_RECIPROCAL[a.step_log as usize]
                };
                let dec_delta = |b: &AdjustableBin| {
                    let a = allowed.descending[b.count_index + 1];
                    (b.source_count as f64 * a.delta_log - balance_dec[a.step_log as usize])
                        * STEP_RECIPROCAL[a.step_log as usize]
                };

                // Only strict improvements can move a bin. Prefer the last
                // equal increase and the first equal decrease, as before.
                let (mut best_inc, mut best_inc_delta) = (0, 0.0);
                for (i, bin) in bins.iter().enumerate() {
                    let delta = inc_delta(bin);
                    if delta >= best_inc_delta {
                        (best_inc, best_inc_delta) = (i, delta);
                    }
                }
                if best_inc_delta > 0.0 {
                    let step = allowed.descending[bins[best_inc].count_index].step_log;
                    bins[best_inc].count_index -= 1;
                    rest -= 1i32 << step;
                    continue;
                }

                // A decrease from one has infinite cost. If rest <= 1 the
                // balance cost is infinite too. Comparing against zero with
                // `<` rejects that NaN regardless of its sign, so a populated
                // symbol can never be reduced to zero.
                let (mut best_dec, mut best_dec_delta) = (0, 0.0);
                for (i, bin) in bins.iter().enumerate() {
                    let delta = dec_delta(bin);
                    if delta < best_dec_delta {
                        (best_dec, best_dec_delta) = (i, delta);
                    }
                }
                if best_dec_delta >= 0.0 {
                    break;
                }
                bins[best_dec].count_index += 1;
                let step = allowed.descending[bins[best_dec].count_index].step_log;
                rest += 1i32 << step;
            }
            for bin in bins {
                freqs[bin.bin_index] = allowed.descending[bin.count_index].count;
            }
            for i in 0..omit_pos {
                if freqs[i] >= 2048 {
                    freqs[omit_pos] = freqs[i];
                    omit_pos = i;
                    break;
                }
            }
        }
        if !(1..ANS_TAB_SIZE as i32).contains(&rest) {
            return None;
        }
        freqs[omit_pos] = rest as u16;
        Some(AnsHistogram {
            freqs,
            method: (shift + 1) as u8,
            omit_pos: omit_pos as u8,
            cost: 0.0,
        })
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct AliasEntry {
    cutoff: u32,
    right_value: u32,
    offsets1: u32,
}

/// The decoder's alias table of an `N`-symbol alphabet (`N` = 128 or 256):
/// `N` buckets of `ANS_TAB_SIZE / N` slots.
#[cfg(test)]
fn init_alias_table<const N: usize>(distribution_in: &[u16]) -> [AliasEntry; N] {
    let range = ANS_TAB_SIZE;
    let entry_size = ANS_TAB_SIZE / N as u32;
    let mut dist: Vec<u32> = distribution_in.iter().map(|&x| x as u32).collect();
    while dist.last() == Some(&0) {
        dist.pop();
    }
    if dist.is_empty() {
        dist.push(range);
    }
    let mut a = [AliasEntry::default(); N];

    if let Some(sym) = dist.iter().position(|&v| v == ANS_TAB_SIZE) {
        for i in 0..N {
            a[i].right_value = sym as u32;
            a[i].cutoff = 0;
            a[i].offsets1 = entry_size * i as u32;
        }
        return a;
    }

    let mut underfull: Vec<u32> = Vec::with_capacity(N);
    let mut overfull: Vec<u32> = Vec::with_capacity(N);
    let mut cutoffs = [0u32; N];
    for (i, (&dist, cutoff)) in dist.iter().zip(cutoffs.iter_mut()).enumerate() {
        *cutoff = dist;
        if *cutoff > entry_size {
            overfull.push(i as u32);
        } else if *cutoff < entry_size {
            underfull.push(i as u32);
        }
    }
    for (i, cutoff) in (dist.len()..N).zip(cutoffs[dist.len()..N].iter_mut()) {
        *cutoff = 0;
        underfull.push(i as u32);
    }
    while let Some(over) = overfull.pop() {
        let under = underfull.pop().expect("alias: underfull stack empty");
        let under_by = entry_size - cutoffs[under as usize];
        cutoffs[over as usize] -= under_by;
        a[under as usize].right_value = over;
        a[under as usize].offsets1 = cutoffs[over as usize];
        if cutoffs[over as usize] < entry_size {
            underfull.push(over);
        } else if cutoffs[over as usize] > entry_size {
            overfull.push(over);
        }
    }
    for (i, (&cutoff, a)) in cutoffs[..N].iter().zip(a[..N].iter_mut()).enumerate() {
        if cutoff == entry_size {
            a.right_value = i as u32;
            a.offsets1 = 0;
            a.cutoff = 0;
        } else {
            a.offsets1 -= cutoff;
            a.cutoff = cutoff;
        }
    }
    a
}

#[cfg(test)]
struct AliasSymbol {
    value: usize,
    offset: usize,
}

#[inline]
#[cfg(test)]
fn alias_lookup<const N: usize>(a: &[AliasEntry; N], value: u32) -> AliasSymbol {
    let entry_size = ANS_TAB_SIZE / N as u32;
    let i = (value / entry_size) as usize;
    let pos = value & (entry_size - 1);
    let greater = pos >= a[i].cutoff;
    let offsets1_or_0 = if greater { a[i].offsets1 } else { 0 };
    AliasSymbol {
        value: if greater {
            a[i].right_value as usize
        } else {
            i
        },
        offset: (offsets1_or_0 + pos) as usize,
    }
}

/// Per-symbol encoder info. `reverse_offset` selects this symbol's range in the
/// histogram's flat reverse map (the inverse of the alias lookup).
#[derive(Clone, Copy)]
pub(crate) struct AnsEncSymbolInfo {
    pub(crate) freq: u16,
    reverse_offset: u16,
    /// `ceil(2^STATE_DIV_SHIFT / freq)`; see `state_div_magic`.
    magic: u64,
}

/// Shift of the branchless state division in `AnsCoder::put_symbol`.
const STATE_DIV_SHIFT: u32 = 44;

/// Reciprocal for an exact `n / d` on every coder state `n < d << 20`.
///
/// With `M = ceil(2^44 / d) = (2^44 + e) / d`, `0 <= e < d`:
/// `n * M / 2^44 = n / d + n * e / (d * 2^44)`. For `d < 2^12` and
/// `n < d * 2^20`, `n * e < d^2 * 2^20 < 2^44`, so the error term is below
/// `1 / d` and cannot carry `n / d` across an integer, and
/// `n * M < 2^64 - 2^44 / d + d * 2^20 <= 2^64` cannot overflow. `put_symbol`
/// guarantees the bound: a state at or above `d << 20` renormalizes to below
/// `2^16`. A full-table symbol (`d = 4096`) never divides; zero is never coded.
const fn state_div_magic(freq: u16) -> u64 {
    if freq == 0 || freq as u32 >= ANS_TAB_SIZE {
        0
    } else {
        (1u64 << STATE_DIV_SHIFT).div_ceil(freq as u64)
    }
}

/// Invert the alias ranges for `freqs` and derive per-symbol encoder info.
/// `freqs` must sum to ANS_TAB_SIZE and `reverse_map` must have exactly that
/// many entries. The caller owns the storage so tables for every histogram can
/// share one allocation without placing an 8 KiB temporary on the stack.
pub(crate) fn build_symbol_info(freqs: &[u16], reverse_map: &mut [u16]) -> Vec<AnsEncSymbolInfo> {
    build_symbol_info_of::<TABLE_ENTRIES>(freqs, reverse_map)
}

/// `build_symbol_info` for a wide code's `WIDE_TABLE_ENTRIES` symbols.
pub(crate) fn build_symbol_info_wide(
    freqs: &[u16],
    reverse_map: &mut [u16],
) -> Vec<AnsEncSymbolInfo> {
    build_symbol_info_of::<WIDE_TABLE_ENTRIES>(freqs, reverse_map)
}

fn build_symbol_info_of<const N: usize>(
    freqs: &[u16],
    reverse_map: &mut [u16],
) -> Vec<AnsEncSymbolInfo> {
    assert_eq!(reverse_map.len(), ANS_TAB_SIZE as usize);
    debug_assert!(freqs.len() <= N);
    let mut reverse_offset = 0u16;
    let symbols: Vec<AnsEncSymbolInfo> = freqs
        .iter()
        .map(|&freq| {
            let info = AnsEncSymbolInfo {
                freq,
                reverse_offset,
                magic: state_div_magic(freq),
            };
            reverse_offset += freq;
            info
        })
        .collect();
    // A cluster that received no tokens has an all-zero table; its symbols
    // are never coded, so the empty table is harmless.
    debug_assert!(
        u32::from(reverse_offset) == ANS_TAB_SIZE || freqs.iter().all(|&f| f == 0),
        "frequencies sum to {reverse_offset}, expected {ANS_TAB_SIZE}"
    );

    if reverse_offset == 0 {
        reverse_map.fill(0);
        return symbols;
    }

    // Invert each alias range as it is assigned. The full-table symbol
    // has an identity mapping, regardless of the symbol's own bucket.
    static SLOTS: [u16; ANS_TAB_SIZE as usize] = {
        let mut slots = [0; ANS_TAB_SIZE as usize];
        let mut i = 0;
        while i < slots.len() {
            slots[i] = i as u16;
            i += 1;
        }
        slots
    };
    if freqs.contains(&(ANS_TAB_SIZE as u16)) {
        reverse_map.copy_from_slice(&SLOTS);
        return symbols;
    }
    const { assert!(N <= 256) }
    let bucket = ANS_TAB_SIZE as usize / N;
    let mut left = [0u16; N];
    left[..freqs.len()].copy_from_slice(freqs);
    // The two stacks of bucket indices grow from opposite ends. Match
    // the decoder's LIFO order, including implicit zero-frequency buckets.
    let mut stack = [0u8; N];
    let mut under = 0;
    let mut over = N;
    for (i, &n) in left.iter().enumerate() {
        if (n as usize) < bucket {
            stack[under] = i as u8;
            under += 1;
        } else if n as usize > bucket {
            over -= 1;
            stack[over] = i as u8;
        }
    }
    // Each receiver consumes the last n offsets of the top donor. A
    // donor that is still overfull stays on top, exactly as if popped
    // and pushed back. The stack sizes can only decrease in total.
    while over < N {
        debug_assert!(under > 0 && under <= over);
        let donor = stack[over] as usize;
        under -= 1;
        let receiver = stack[under] as usize;
        let start = left[receiver] as usize;
        let n = bucket - start;
        let remaining = left[donor] as usize - n;
        left[donor] = remaining as u16;
        let offset = symbols[donor].reverse_offset as usize + remaining;
        let end = (receiver + 1) * bucket;
        reverse_map[offset..offset + n].copy_from_slice(&SLOTS[end - n..end]);
        if remaining <= bucket {
            over += 1;
            if remaining < bucket {
                stack[under] = donor as u8;
                under += 1;
            }
        }
    }
    debug_assert_eq!(under, 0);
    // What remains in a symbol's own bucket starts at offset zero.
    for (i, (symbol, &n)) in symbols.iter().zip(&left).enumerate() {
        if n != 0 {
            let start = symbol.reverse_offset as usize;
            let n = n as usize;
            reverse_map[start..start + n].copy_from_slice(&SLOTS[i * bucket..i * bucket + n]);
        }
    }
    symbols
}

pub(crate) struct AnsCoder {
    state: u32,
}
impl AnsCoder {
    pub(crate) fn new() -> Self {
        Self {
            state: ANS_SIGNATURE << 16,
        }
    }
    #[inline]
    pub(crate) fn put_symbol(
        &mut self,
        info: &AnsEncSymbolInfo,
        reverse_map: &[u16],
    ) -> Option<u16> {
        let freq = info.freq as u32;
        debug_assert!(freq > 0, "ANS symbol with zero frequency");
        // A single-symbol table has an identity reverse map. Its frequency
        // is too large to renormalize a u32 state, and q * 4096 + rem is
        // exactly the input state, so neither the state nor the stream moves.
        if freq == ANS_TAB_SIZE {
            return None;
        }
        let reverse_offset = info.reverse_offset as usize;
        debug_assert!(reverse_offset + freq as usize <= reverse_map.len());

        let mut state = self.state;
        let mut emitted = None;
        if state >= freq << (32 - ANS_LOG_TAB_SIZE) {
            emitted = Some((state & 0xffff) as u16);
            state >>= 16;
        }

        // One multiply instead of the shift / add-marker / plain branches of
        // a 32-bit magic: those depend on the symbol and mispredict on this
        // serial chain. Exact by `state_div_magic` since `state < freq << 20`.
        debug_assert!(state < freq << (32 - ANS_LOG_TAB_SIZE) || state < 1 << 16);
        let q = ((u64::from(state) * info.magic) >> STATE_DIV_SHIFT) as u32;
        // Add the offset while computing the quotient. With freq < 4096
        // the normalized state is below 4095 << 20 and the offset is at
        // most 4095, so the biased state still fits in u32.
        let slot = (state + reverse_offset as u32) - q * freq;
        debug_assert_eq!(q, state / freq);
        debug_assert_eq!(slot, reverse_offset as u32 + state % freq);
        let mapped = reverse_map[slot as usize] as u32;
        self.state = (q << ANS_LOG_TAB_SIZE) + mapped;
        emitted
    }
    #[inline]
    pub(crate) fn state(&self) -> u32 {
        self.state
    }
}

/// The symbol slice and reverse map are always indexed by the same
/// histogram. Pair them once and share the rows across all stream groups.
struct AnsRow<'a> {
    symbols: &'a [AnsEncSymbolInfo],
    reverse: &'a [u16; ANS_TAB_SIZE as usize],
}

pub(crate) struct PreparedAnsCode<'a> {
    context_map: &'a [u8],
    rows: Vec<AnsRow<'a>>,
    hybrid_uint_configs: &'a [super::token::HybridUintConfig],
    all_default: bool,
    // Exact counting only needs the symbol and raw bit length. DC trials
    // repeatedly visit small values with mixed integer configurations.
    small_counts: Vec<[u16; SMALL_COUNT_VALUES]>,
}

const SMALL_COUNT_VALUES: usize = 32;

impl<'a> PreparedAnsCode<'a> {
    pub(crate) fn new(
        context_map: &'a [u8],
        symbols: &'a [Vec<AnsEncSymbolInfo>],
        reverse_maps: &'a [u16],
        hybrid_uint_configs: &'a [super::token::HybridUintConfig],
    ) -> Self {
        debug_assert_eq!(reverse_maps.len(), symbols.len() * ANS_TAB_SIZE as usize);
        let rows = symbols
            .iter()
            .zip(reverse_maps.as_chunks::<{ ANS_TAB_SIZE as usize }>().0)
            .map(|(symbols, reverse)| AnsRow { symbols, reverse })
            .collect();
        let all_default = hybrid_uint_configs
            .iter()
            .all(|&c| c == super::token::HybridUintConfig::DEFAULT);
        Self {
            context_map,
            rows,
            hybrid_uint_configs,
            all_default,
            small_counts: Vec::new(),
        }
    }

    pub(crate) fn prepare_counts(&mut self, tokens: usize) {
        if self.all_default || tokens / SMALL_COUNT_VALUES < self.rows.len() {
            return;
        }
        self.small_counts = self
            .hybrid_uint_configs
            .iter()
            .map(|&config| {
                std::array::from_fn(|v| {
                    let (symbol, nbits, _) =
                        super::token::uint_encode_with_config(v as u32, config);
                    // A hybrid integer symbol never exceeds its input, and
                    // the extra length cannot exceed the input bit width.
                    debug_assert!(symbol <= u8::MAX as u32 && nbits <= u8::MAX as u32);
                    u16::from_le_bytes([symbol as u8, nbits as u8])
                })
            })
            .collect();
    }

    #[inline(always)]
    fn encode_uint<const DEFAULT: bool>(&self, hist: usize, value: u32) -> (u32, u32, u32) {
        if DEFAULT {
            super::token::uint_encode(value)
        } else {
            super::token::uint_encode_with_config(value, self.hybrid_uint_configs[hist])
        }
    }

    #[inline(always)]
    fn encode<const DEFAULT: bool>(
        &self,
        t: Token,
        coder: &mut AnsCoder,
    ) -> (Option<u16>, u32, u32) {
        let hist = self.context_map[t.context as usize] as usize;
        let (sym, nbits, bits) = self.encode_uint::<DEFAULT>(hist, t.value);
        let row = &self.rows[hist];
        let word = coder.put_symbol(&row.symbols[sym as usize], row.reverse);
        (word, nbits, bits)
    }
}

/// A token emits at most one 16-bit renormalization word and 31 raw
/// bits. Pack each nonempty emission with its length in the high byte.
struct ReversedAnsStream {
    coder: AnsCoder,
    emitted: Vec<u64>,
    used: usize,
}

impl ReversedAnsStream {
    fn new(len: usize) -> Self {
        Self {
            coder: AnsCoder::new(),
            emitted: vec![0; len],
            used: 0,
        }
    }

    #[inline(always)]
    fn push<const DEFAULT: bool>(&mut self, t: Token, code: &PreparedAnsCode<'_>) {
        let (word, nbits, bits) = code.encode::<DEFAULT>(t, &mut self.coder);
        self.emit(word, nbits, bits);
    }

    #[inline(always)]
    fn emit(&mut self, word: Option<u16>, nbits: u32, bits: u32) {
        // Bits are written low first. The word precedes this token's raw bits.
        // Each token can occupy at most one slot. Store even for an
        // empty emission, then let the next token reuse that slot.
        let shift = u32::from(word.is_some()) * 16;
        let len = shift + nbits;
        self.emitted[self.used] =
            (u64::from(len) << 56) | (u64::from(bits) << shift) | u64::from(word.unwrap_or(0));
        self.used += usize::from(len != 0);
    }

    fn write(&self, w: &mut BitWriter) {
        w.write(32, self.coder.state() as u64);
        for &packed in self.emitted[..self.used].iter().rev() {
            w.write((packed >> 56) as usize, packed & ((1 << 56) - 1));
        }
    }
}

pub(crate) fn write_ans_tokens<'a>(
    tokens: impl Into<TokenSlice<'a>>,
    context_map: &[u8],
    symbol_info: &[Vec<AnsEncSymbolInfo>],
    reverse_maps: &[u16],
    hybrid_uint_configs: &[super::token::HybridUintConfig],
    w: &mut BitWriter,
) {
    let tokens = tokens.into();
    // A single stream can borrow the original tables directly.
    let mut stream = ReversedAnsStream::new(tokens.len());
    let tables = reverse_maps.as_chunks::<{ ANS_TAB_SIZE as usize }>().0;
    for t in tokens.iter().rev() {
        let hist = context_map[t.context as usize] as usize;
        let (sym, nbits, bits) =
            super::token::uint_encode_with_config(t.value, hybrid_uint_configs[hist]);
        let word = stream
            .coder
            .put_symbol(&symbol_info[hist][sym as usize], &tables[hist]);
        stream.emit(word, nbits, bits);
    }
    stream.write(w);
}

/// Overlap independent rANS chains for groups under the same code.
/// Each lane still emits its own stream in its original token order.
pub(crate) fn write_ans_group<const N: usize>(
    tokens: [TokenSlice<'_>; N],
    code: &PreparedAnsCode<'_>,
    writers: [&mut BitWriter; N],
) {
    let mut streams = tokens.map(|t| ReversedAnsStream::new(t.len()));
    let shared = tokens.iter().map(|t| t.len()).min().unwrap();
    // The fastest tiers have packed AC tokens and the same default
    // integer config throughout. Dispatch once for the shared suffix.
    if tokens.iter().all(|t| matches!(t, TokenSlice::Packed(_))) && code.all_default {
        let parts = tokens.map(|s| {
            let TokenSlice::Packed(row) = s else {
                unreachable!()
            };
            row.split_at(row.len() - shared)
        });
        for k in (0..shared).rev() {
            for lane in 0..N {
                streams[lane].push::<true>(parts[lane].1[k].unpack(), code);
            }
        }
        for (stream, (head, _)) in streams.iter_mut().zip(parts) {
            for t in head.iter().rev() {
                stream.push::<true>(t.unpack(), code);
            }
        }
    } else {
        let mut lanes = tokens.map(|t| t.iter().rev());
        for _ in 0..shared {
            for lane in 0..N {
                let token = lanes[lane].next().unwrap();
                streams[lane].push::<false>(token, code);
            }
        }
        for (stream, rest) in streams.iter_mut().zip(lanes) {
            rest.for_each(|t| stream.push::<false>(t, code));
        }
    }
    for (stream, w) in streams.iter().zip(writers) {
        stream.write(w);
    }
}

#[cfg(test)]
pub(crate) fn ans_tokens_bits<'a>(
    tokens: impl Into<TokenSlice<'a>>,
    context_map: &[u8],
    symbol_info: &[Vec<AnsEncSymbolInfo>],
    reverse_maps: &[u16],
    hybrid_uint_configs: &[super::token::HybridUintConfig],
) -> usize {
    let tokens = tokens.into();
    let mut coder = AnsCoder::new();
    let mut bits = 32usize;
    tokens.iter().rev().for_each(|t| {
        let hist = context_map[t.context as usize] as usize;
        let (sym, nbits, _) =
            super::token::uint_encode_with_config(t.value, hybrid_uint_configs[hist]);
        let reverse_start = hist * ANS_TAB_SIZE as usize;
        let reverse_map = &reverse_maps[reverse_start..reverse_start + ANS_TAB_SIZE as usize];
        if coder
            .put_symbol(&symbol_info[hist][sym as usize], reverse_map)
            .is_some()
        {
            bits += 16;
        }
        bits += nbits as usize;
    });
    bits
}

/// One token of a reversed ANS traversal: renormalization word and extra bits.
#[inline(always)]
fn count_token<const DEFAULT: bool>(
    coder: &mut AnsCoder,
    bits: &mut usize,
    token: Token,
    code: &PreparedAnsCode<'_>,
) {
    let hist = code.context_map[token.context as usize] as usize;
    let (symbol, nbits) =
        if !DEFAULT && token.value < SMALL_COUNT_VALUES as u32 && !code.small_counts.is_empty() {
            let [symbol, nbits] = code.small_counts[hist][token.value as usize].to_le_bytes();
            (symbol as usize, nbits as usize)
        } else {
            let (symbol, nbits, _) = code.encode_uint::<DEFAULT>(hist, token.value);
            (symbol as usize, nbits as usize)
        };
    let row = &code.rows[hist];
    let word = coder.put_symbol(&row.symbols[symbol], row.reverse);
    if word.is_some() {
        *bits += 16;
    }
    *bits += nbits;
}

/// Exact bits of one ANS stream under `code`: its 32-bit state plus every
/// token's extra bits and renormalization words.
pub(crate) fn ans_tokens_bits_under<'a>(
    tokens: impl Into<TokenSlice<'a>>,
    code: &PreparedAnsCode<'_>,
) -> usize {
    let tokens = tokens.into();
    let mut coder = AnsCoder::new();
    let mut bits = 32usize;
    tokens
        .iter()
        .rev()
        .for_each(|token| count_token::<false>(&mut coder, &mut bits, token, code));
    bits
}

/// Sum of `ans_tokens_bits_under` over up to three streams.
///
/// Each stream is one serial chain (renormalize, divide, reverse-map load,
/// next state), so a single stream leaves the core waiting on latency.
/// Stepping independent streams in lockstep overlaps their chains; every
/// stream still sees exactly its own token order and state.
pub(crate) fn ans_streams_bits_under(
    streams: &[TokenSlice<'_>],
    code: &PreparedAnsCode<'_>,
) -> usize {
    if let [stream] = streams {
        return ans_tokens_bits_under(*stream, code);
    }
    let default = code.all_default;
    match streams {
        [] => 0,
        &[a, b] if default => count_interleaved::<true, 2>([a, b], code),
        &[a, b] => count_interleaved::<false, 2>([a, b], code),
        &[a, b, c] if default => count_interleaved::<true, 3>([a, b, c], code),
        &[a, b, c] => count_interleaved::<false, 3>([a, b, c], code),
        _ => unreachable!("expected at most three ANS streams"),
    }
}

fn count_interleaved<const DEFAULT: bool, const N: usize>(
    streams: [TokenSlice<'_>; N],
    code: &PreparedAnsCode<'_>,
) -> usize {
    let mut coders: [AnsCoder; N] = core::array::from_fn(|_| AnsCoder::new());
    let mut bits = [32usize; N];
    let shared = streams.iter().map(|s| s.len()).min().unwrap();
    // Ordinary AC streams are packed. Select their representation once
    // for the shared suffix, then resume each iterator at its own prefix.
    let mut lanes = if streams.iter().all(|s| matches!(s, TokenSlice::Packed(_))) {
        let parts = streams.map(|stream| {
            let TokenSlice::Packed(tokens) = stream else {
                unreachable!()
            };
            tokens.split_at(tokens.len() - shared)
        });
        for k in (0..shared).rev() {
            for lane in 0..N {
                let token = parts[lane].1[k].unpack();
                count_token::<DEFAULT>(&mut coders[lane], &mut bits[lane], token, code);
            }
        }
        parts.map(|(head, _)| TokenSlice::Packed(head).iter().rev())
    } else {
        let mut lanes = streams.map(|s| s.iter().rev());

        for _ in 0..shared {
            for lane in 0..N {
                let token = lanes[lane].next().unwrap();
                count_token::<DEFAULT>(&mut coders[lane], &mut bits[lane], token, code);
            }
        }
        lanes
    };
    // The bundle sorts longest first. Keep the two longer state chains
    // overlapped after the shortest ends. For unsorted inputs the scalar
    // loop below still consumes whatever is left in each lane.
    if N == 3 {
        for _ in 0..lanes[0].len().min(lanes[1].len()) {
            let first = lanes[0].next().unwrap();
            let second = lanes[1].next().unwrap();
            count_token::<DEFAULT>(&mut coders[0], &mut bits[0], first, code);
            count_token::<DEFAULT>(&mut coders[1], &mut bits[1], second, code);
        }
    }
    for (lane, rest) in lanes.iter_mut().enumerate() {
        rest.for_each(|token| {
            count_token::<DEFAULT>(&mut coders[lane], &mut bits[lane], token, code)
        });
    }
    bits.iter().sum()
}

/// Count two ANS streams in one traversal, sharing symbolization when their
/// configurations agree. Reclustering may choose different configurations,
/// so each state must use its own symbol and extra-bit count in that case.
#[cfg(test)]
pub(crate) fn ans_tokens_bits_pair<'a>(
    tokens: impl Into<TokenSlice<'a>>,
    first: &PreparedAnsCode<'_>,
    second: &PreparedAnsCode<'_>,
) -> (usize, usize) {
    let tokens = tokens.into();
    let mut first_coder = AnsCoder::new();
    let mut second_coder = AnsCoder::new();
    let mut first_bits = 32usize;
    let mut second_bits = 32usize;
    tokens.iter().rev().for_each(|token| {
        let context = token.context as usize;
        let first_hist = first.context_map[context] as usize;
        let second_hist = second.context_map[context] as usize;
        let first_config = first.hybrid_uint_configs[first_hist];
        let (symbol, nbits, _) = super::token::uint_encode_with_config(token.value, first_config);
        let second_config = second.hybrid_uint_configs[second_hist];
        let (second_symbol, second_nbits, _) = if first_config == second_config {
            (symbol, nbits, 0)
        } else {
            super::token::uint_encode_with_config(token.value, second_config)
        };

        let row = &first.rows[first_hist];
        if first_coder
            .put_symbol(&row.symbols[symbol as usize], row.reverse)
            .is_some()
        {
            first_bits += 16;
        }
        let row = &second.rows[second_hist];
        if second_coder
            .put_symbol(&row.symbols[second_symbol as usize], row.reverse)
            .is_some()
        {
            second_bits += 16;
        }
        first_bits += nbits as usize;
        second_bits += second_nbits as usize;
    });
    (first_bits, second_bits)
}

#[inline]
fn floor_log2(x: u32) -> u32 {
    31 - x.leading_zeros()
} // x > 0

#[inline]
fn get_pop_count_precision(logcount: i32, shift: i32) -> i32 {
    let r = logcount.min(shift - ((ANS_LOG_TAB_SIZE as i32 - logcount) >> 1));
    if r < 0 { 0 } else { r }
}

pub(crate) trait HistogramWriter {
    fn write(&mut self, n_bits: usize, bits: u64);
}

impl HistogramWriter for BitWriter {
    #[inline]
    fn write(&mut self, n_bits: usize, bits: u64) {
        BitWriter::write(self, n_bits, bits);
    }
}

#[cfg(test)]
#[derive(Default)]
struct HistogramBitCounter(usize);

#[cfg(test)]
impl HistogramWriter for HistogramBitCounter {
    #[inline]
    fn write(&mut self, n_bits: usize, _bits: u64) {
        self.0 += n_bits;
    }
}

fn store_varlen_u8<W: HistogramWriter>(n: u32, w: &mut W) {
    if n == 0 {
        w.write(1, 0);
    } else {
        w.write(1, 1);
        let nbits = floor_log2(n);
        w.write(3, nbits as u64);
        w.write(nbits as usize, (n - (1 << nbits)) as u64);
    }
}

static K_BIT_WIDTH_LENGTHS: [u8; 14] = [5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 6, 7, 7];
static K_BIT_WIDTH_SYMBOLS: [u8; 14] = [17, 11, 15, 3, 9, 7, 4, 2, 5, 6, 0, 33, 1, 65];

/// Serialize one selected normalized histogram. `_log_alpha_size` is accepted
/// for API symmetry; the body trims to the true alphabet size.
pub(crate) fn encode_histogram<W: HistogramWriter>(
    histogram: &AnsHistogram,
    _log_alpha_size: u32,
    w: &mut W,
) {
    let freqs = &histogram.freqs;
    let mut alphabet_size = freqs.len();
    while alphabet_size > 0 && freqs[alphabet_size - 1] == 0 {
        alphabet_size -= 1;
    }
    debug_assert!(alphabet_size <= WIDE_TABLE_ENTRIES);
    if histogram.method == 0 {
        w.write(1, 0); // non-small
        w.write(1, 1); // uniform
        debug_assert!(alphabet_size > 0);
        store_varlen_u8((alphabet_size - 1) as u32, w);
        return;
    }
    let mut symbols = [0usize; 2];
    let mut num_symbols = 0usize;
    for (i, &freq) in freqs[..alphabet_size].iter().enumerate() {
        if freq != 0 {
            if num_symbols < symbols.len() {
                symbols[num_symbols] = i;
            }
            num_symbols += 1;
        }
    }

    if num_symbols <= 2 {
        w.write(1, 1); // small-tree marker
        if num_symbols == 0 {
            w.write(1, 0);
            store_varlen_u8(0, w);
        } else {
            w.write(1, (num_symbols - 1) as u64);
            for &s in &symbols[..num_symbols] {
                store_varlen_u8(s as u32, w);
            }
        }
        if num_symbols == 2 {
            w.write(ANS_LOG_TAB_SIZE as usize, freqs[symbols[0]] as u64);
        }
        return;
    }

    // General tree.
    w.write(1, 0); // non-small
    w.write(1, 0); // non-flat
    let method = histogram.method as u32;
    let upper_bound_log = floor_log2(ANS_LOG_TAB_SIZE + 1); // 3
    let log = floor_log2(method); // 3
    w.write(log as usize, ((1u32 << log) - 1) as u64);
    if log != upper_bound_log {
        w.write(1, 0);
    }
    w.write(log as usize, (((1u32 << log) - 1) & method) as u64);

    store_varlen_u8((alphabet_size - 3) as u32, w);

    let omit_pos = histogram.omit_pos as usize;
    debug_assert!(omit_pos < alphabet_size);

    let mut bit_width = [0u8; WIDE_TABLE_ENTRIES];
    let mut omit_width: i32 = 10;
    for (i, (bit_width, &count)) in bit_width
        .iter_mut()
        .zip(freqs[..alphabet_size].iter())
        .enumerate()
    {
        if i != omit_pos && count > 0 {
            *bit_width = (floor_log2(count as u32) + 1) as u8;
            let cand = *bit_width as i32 + if i < omit_pos { 1 } else { 0 };
            if cand > omit_width {
                omit_width = cand;
            }
        }
    }
    bit_width[omit_pos] = omit_width as u8;

    // Runs are split around the omitted count because it may use an artificial
    // bit width. Only runs of five or more save space with the static code.
    const MIN_REPS: usize = 5;
    const RLE_SYMBOL: usize = ANS_LOG_TAB_SIZE as usize + 1;
    // A wide table can hold one run of all 256 counts.
    let mut same = [0u16; WIDE_TABLE_ENTRIES];
    let mut last = 0usize;
    for i in 1..=alphabet_size {
        if i == alphabet_size || i == omit_pos || i == omit_pos + 1 || freqs[i] != freqs[last] {
            same[last] = (i - last) as u16;
            last = i;
        }
    }

    let mut i = 0usize;
    while i < alphabet_size {
        let bw = bit_width[i] as usize;
        w.write(
            K_BIT_WIDTH_LENGTHS[bw] as usize,
            K_BIT_WIDTH_SYMBOLS[bw] as u64,
        );
        let run = same[i] as usize;
        if run >= MIN_REPS {
            w.write(
                K_BIT_WIDTH_LENGTHS[RLE_SYMBOL] as usize,
                K_BIT_WIDTH_SYMBOLS[RLE_SYMBOL] as u64,
            );
            store_varlen_u8((run - MIN_REPS) as u32, w);
            i += run;
        } else {
            i += 1;
        }
    }

    // Mantissa bits.
    let shift: i32 = (method - 1) as i32;
    if shift != 0 {
        let mut i = 0usize;
        while i < alphabet_size {
            let bit_width = bit_width[i];
            let count = freqs[i] as i32;
            if bit_width > 1 && i != omit_pos {
                let code = bit_width as i32 - 1;
                let bitcount = get_pop_count_precision(code, shift);
                let drop_bits = code - bitcount;
                debug_assert_eq!(count & ((1 << drop_bits) - 1), 0);
                w.write(
                    bitcount as usize,
                    ((count >> drop_bits) - (1 << bitcount)) as u64,
                );
            }
            let run = same[i] as usize;
            i += if run >= MIN_REPS { run } else { 1 };
        }
    }
}

fn flat_frequencies(freqs: &mut [u16]) {
    let base = ANS_TAB_SIZE as usize / freqs.len();
    let remainder = ANS_TAB_SIZE as usize % freqs.len();
    freqs[..remainder].fill((base + 1) as u16);
    freqs[remainder..].fill(base as u16);
}

fn flat_histogram(len: usize, storage_len: usize) -> AnsHistogram {
    let mut freqs = vec![0u16; storage_len];
    flat_frequencies(&mut freqs[..len]);
    AnsHistogram {
        freqs,
        method: 0,
        omit_pos: 0,
        cost: 0.0,
    }
}

/// A newly normalized table ends at the last source symbol. Use the
/// populated part for both scans, retaining the full table for coding.
fn active_histogram_cost(counts: &[u32], histogram: &AnsHistogram) -> f64 {
    let freqs = &histogram.freqs[..counts.len()];
    debug_assert!(freqs.last().is_some_and(|&f| f != 0));
    debug_assert!(histogram.freqs[counts.len()..].iter().all(|&f| f == 0));
    ans_data_bits(counts, freqs)
        + histogram_header_bits(freqs, histogram.omit_pos as usize, histogram.method) as f64
}

fn histogram_cost(counts: &[u32], histogram: &AnsHistogram) -> f64 {
    ans_data_bits(counts, &histogram.freqs) + ans_table_bits(histogram)
}

/// Reusable buffers for `fast_ans_population_cost_scratch`: the clusterers
/// evaluate hundreds of thousands of candidate merges per frame, and the
/// per-call `Vec` allocations of the plain version dominated their time.
pub(crate) struct AnsCostScratch {
    freqs: [u16; TABLE_ENTRIES],
}

impl AnsCostScratch {
    pub(crate) fn new() -> Self {
        Self {
            freqs: [0; TABLE_ENTRIES],
        }
    }
}

/// During seeding and each refinement snapshot, one histogram participates
/// in many merges. Its populated prefix and total are invariant for that
/// snapshot. Borrow the counts so a move cannot leave stale metadata.
pub(super) struct AnsPopulation<'a> {
    counts: &'a [u32; TABLE_ENTRIES],
    len: usize,
    total: u64,
}

impl<'a> AnsPopulation<'a> {
    pub(super) fn new(h: &'a Histogram) -> Self {
        let len = populated_alphabet_size(&h.counts);
        Self {
            counts: &h.counts,
            len,
            total: h.counts[..len].iter().map(|&c| u64::from(c)).sum(),
        }
    }

    pub(super) fn merge_cost(&self, other: &Self, scratch: &mut AnsCostScratch) -> f64 {
        let merged: [u32; TABLE_ENTRIES] =
            std::array::from_fn(|i| self.counts[i] + other.counts[i]);
        let total = self.total + other.total;
        // The longer prefix stays populated unless an addition wraps.
        if total > u64::from(u32::MAX) {
            return fast_ans_population_cost_scratch(&merged, 1, scratch);
        }
        population_cost(&merged[..self.len.max(other.len)], total, 1, scratch)
    }
}

struct FlatPopulationCost {
    symbol_bits: Box<[f64]>,
    table_bits: f64,
}

fn flat_population_costs() -> &'static [FlatPopulationCost] {
    static COSTS: OnceLock<Box<[FlatPopulationCost]>> = OnceLock::new();
    COSTS.get_or_init(|| {
        let logs = count_log2();
        (1..=TABLE_ENTRIES)
            .map(|len| {
                let flat = flat_histogram(len, len);
                FlatPopulationCost {
                    symbol_bits: flat
                        .freqs
                        .iter()
                        .map(|&freq| ANS_LOG_TAB_SIZE as f64 - logs[freq as usize])
                        .collect(),
                    table_bits: ans_table_bits(&flat),
                }
            })
            .collect()
    })
}

/// Clustering cost of `counts`: the cheaper of the flat table and the
/// `COARSE_SHIFT` table, header included. Written tables mostly land at low
/// precisions (`refine_ans_precisions`), so pricing merges with a
/// full-precision header (as `fast_ans_population_cost` does) overcharged
/// every cluster; the full-precision table is priced only when the coarse
/// one cannot represent the counts.
pub(crate) fn fast_ans_population_cost_scratch(
    counts: &[u32],
    data_scale: usize,
    scratch: &mut AnsCostScratch,
) -> f64 {
    debug_assert_eq!(counts.len(), TABLE_ENTRIES);
    let alphabet_size = populated_alphabet_size(counts);
    let counts = &counts[..alphabet_size];
    let total = counts.iter().map(|&c| u64::from(c)).sum();
    population_cost(counts, total, data_scale, scratch)
}

fn population_cost(
    counts: &[u32],
    total: u64,
    data_scale: usize,
    scratch: &mut AnsCostScratch,
) -> f64 {
    let alphabet_size = counts.len();
    if alphabet_size == 0 {
        return 3.0;
    }
    // Normalization preserves zero counts. Keep the reusable buffers at the
    // active alphabet length so cost/table scans do not revisit zero tails.
    let freqs = &mut scratch.freqs[..alphabet_size];
    let omit_pos = normalize_counts_with_total(counts, freqs, total);
    // The flat distribution depends only on alphabet length: its symbol
    // prices and serialized table size are cached.
    let flat = &flat_population_costs()[alphabet_size - 1];
    let (flat_bits, coarse) = coarse_scan(counts, freqs, omit_pos, &flat.symbol_bits, |_, _| {});
    let flat_cost = flat_bits * data_scale as f64 + flat.table_bits;
    if let Some(coarse) = coarse {
        return flat_cost.min(coarse.data_bits * data_scale as f64 + coarse.header_bits as f64);
    }
    let logs = count_log2();
    let mut precise_bits = 0.0;
    for (&count, &freq) in counts.iter().zip(freqs.iter()) {
        if count != 0 {
            precise_bits = f_fmla(
                count as f64,
                ANS_LOG_TAB_SIZE as f64 - logs[freq.max(1) as usize],
                precise_bits,
            );
        }
    }
    flat_cost
        .min(precise_bits * data_scale as f64 + histogram_header_bits(freqs, omit_pos, 12) as f64)
}

/// Precision of the coarse table that `fast_ans_population_cost_scratch`
/// prices. Of shifts 0..=10 this one alone captured the clustering gain of
/// pricing every merge with its exact written table.
const COARSE_SHIFT: i32 = 3;

/// Per normalized count: its nearest `COARSE_SHIFT` value and that value's
/// width code plus mantissa bits, and its payload price in bits.
struct CoarseEntry {
    price: f64,
    value: u16,
    entry_bits: u8,
}

fn coarse_entries() -> &'static [CoarseEntry] {
    static TABLE: OnceLock<Box<[CoarseEntry]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        // The omitted frequency is a maximum. Every other frequency
        // is at most half the table, including a tie for first place.
        let logs = count_log2();
        (0..=ANS_TAB_SIZE / 2)
            .map(|f| {
                let value = if f <= 1 {
                    f
                } else {
                    let log = floor_log2(f) as i32;
                    let drop = log - get_pop_count_precision(log, COARSE_SHIFT);
                    let step = 1u32 << drop;
                    (((f + step / 2) >> drop) << drop).min(ANS_TAB_SIZE - 1)
                };
                let width = (u32::BITS - value.leading_zeros()) as usize;
                let mantissa = if width > 1 {
                    get_pop_count_precision(width as i32 - 1, COARSE_SHIFT) as usize
                } else {
                    0
                };
                CoarseEntry {
                    price: ANS_LOG_TAB_SIZE as f64 - logs[value as usize],
                    value: value as u16,
                    entry_bits: (K_BIT_WIDTH_LENGTHS[width] as usize + mantissa) as u8,
                }
            })
            .collect()
    })
}

/// The `COARSE_SHIFT` table of a count set, priced without a rebalance.
struct CoarseScan {
    /// Exactly the bits the serializer writes for the table's header
    /// (`coarse_cost_matches_serialized_bits`).
    header_bits: usize,
    /// Data bits under the table as rounded: a slight overestimate of what
    /// the written table's rebalance reaches.
    data_bits: f64,
}

/// Header bits of a run of `run` equal table entries costing `entry` bits.
#[inline(always)]
fn run_header_bits(entry: usize, run: usize) -> usize {
    if run >= 5 {
        entry + K_BIT_WIDTH_LENGTHS[ANS_LOG_TAB_SIZE as usize + 1] as usize + varlen_bits(run - 5)
    } else {
        run * entry
    }
}

#[inline(always)]
fn varlen_bits(v: usize) -> usize {
    if v == 0 {
        1
    } else {
        4 + floor_log2(v as u32) as usize
    }
}

// Keep both payload sums in symbol order across the two sides. Only the
// run length and maximum rounded frequency restart at the omitted symbol.
#[derive(Default)]
struct CoarseTotals {
    flat_bits: f64,
    data_bits: f64,
    header_bits: usize,
    sum: u32,
    used: usize,
}

impl CoarseTotals {
    #[inline(always)]
    fn scan(
        &mut self,
        range: std::ops::Range<usize>,
        counts: &[u32],
        freqs: &[u16],
        flat_prices: &[f64],
        entries: &[CoarseEntry],
        emit: &mut impl FnMut(usize, u16),
    ) -> u16 {
        let mut maximum = 0u16;
        let (mut previous, mut run) = (0u16, 0usize);
        let mut i = range.start;
        while i < range.end {
            let count = counts[i] as f64;
            let freq = freqs[i];
            let entry = &entries[freq as usize];
            let value = entry.value;
            emit(i, value);
            self.used += usize::from(freq != 0);
            self.sum += u32::from(value);
            maximum = maximum.max(value);
            // Both prices are finite even at a zero count.
            self.flat_bits = f_fmla(count, flat_prices[i], self.flat_bits);
            self.data_bits = f_fmla(count, entry.price, self.data_bits);

            // Short runs cost one literal per entry. At five repetitions
            // switch to the run code, then charge only changes in its length.
            run = if value == previous { run + 1 } else { 1 };
            previous = value;
            let bits = usize::from(entry.entry_bits);
            i += 1;
            if run < 5 {
                self.header_bits += bits;
            } else if value == 0 {
                // Normalization preserves zeros. The rest of this run adds
                // no data bits, and its header can be charged in one step.
                while i < range.end && freqs[i] == 0 {
                    emit(i, 0);
                    i += 1;
                    run += 1;
                }
                self.header_bits -= 4 * bits;
                self.header_bits += run_header_bits(bits, run);
                run = 0;
            } else {
                self.header_bits += run_header_bits(bits, run);
                self.header_bits -= run_header_bits(bits, run - 1);
            }
        }
        maximum
    }
}

/// One pass over the normalized `freqs` of `counts`, returning the data bits
/// under `flat_prices` and the `COARSE_SHIFT` table: every count but the
/// omitted one rounds to its nearest representable value, which `emit`
/// receives, and the omitted bin takes the remainder. Header runs split
/// around the omitted bin as the serializer's do. No coarse table for fewer
/// than three symbols or counts the rounding cannot represent.
#[inline(always)]
fn coarse_scan(
    counts: &[u32],
    freqs: &[u16],
    omit_pos: usize,
    flat_prices: &[f64],
    mut emit: impl FnMut(usize, u16),
) -> (f64, Option<CoarseScan>) {
    let n = freqs.len();
    assert!(counts.len() == n && flat_prices.len() >= n && omit_pos < n);
    let entries = coarse_entries();
    let mut totals = CoarseTotals {
        used: usize::from(freqs[omit_pos] != 0),
        ..Default::default()
    };
    let before = totals.scan(0..omit_pos, counts, freqs, flat_prices, entries, &mut emit);
    // The flat price of the omitted symbol still belongs between the two sides.
    totals.flat_bits = f_fmla(
        counts[omit_pos] as f64,
        flat_prices[omit_pos],
        totals.flat_bits,
    );
    let after = totals.scan(
        omit_pos + 1..n,
        counts,
        freqs,
        flat_prices,
        entries,
        &mut emit,
    );
    if totals.used < 3 || totals.sum >= ANS_TAB_SIZE || before >= 2048 {
        return (totals.flat_bits, None);
    }
    let width = |f: u16| (u16::BITS - f.leading_zeros()) as usize;
    let header = totals.header_bits
        + method_prefix_bits(COARSE_SHIFT as u32 + 1)
        + varlen_bits(n - 3)
        + K_BIT_WIDTH_LENGTHS[10.max(width(before) + 1).max(width(after))] as usize;
    let omitted = (ANS_TAB_SIZE - totals.sum) as u16;
    let data = f_fmla(
        counts[omit_pos] as f64,
        ANS_LOG_TAB_SIZE as f64 - count_log2()[omitted as usize],
        totals.data_bits,
    );
    let coarse = CoarseScan {
        header_bits: header,
        data_bits: data,
    };
    (totals.flat_bits, Some(coarse))
}

/// The rounded `COARSE_SHIFT` table and its header bits (for tests).
#[cfg(test)]
fn coarse_table(freqs: &[u16], omit_pos: usize) -> Option<([u16; WIDE_TABLE_ENTRIES], usize)> {
    let mut grid = [0u16; WIDE_TABLE_ENTRIES];
    let zeros = vec![0u32; freqs.len()];
    let prices = vec![0.0; freqs.len()];
    let scan = coarse_scan(&zeros, freqs, omit_pos, &prices, |i, v| grid[i] = v).1?;
    grid[omit_pos] = (ANS_TAB_SIZE - grid.iter().map(|&v| u32::from(v)).sum::<u32>()) as u16;
    Some((grid, scan.header_bits))
}

/// Bits of a general table's flags and method field for `method`.
fn method_prefix_bits(method: u32) -> usize {
    let log = floor_log2(method) as usize;
    2 + 2 * log + usize::from(log != 3)
}

/// Cost of `counts` under the better of the full-precision and flat tables;
/// `coarse` also prices the `COARSE_SHIFT` table, as clustering does
/// (`fast_ans_population_cost_scratch`), at one more pass.
pub(crate) fn fast_ans_population_cost(counts: &[u32], data_scale: usize, coarse: bool) -> f64 {
    let n = populated_alphabet_size(counts);
    if n == 0 {
        return 3.0;
    }
    // Both distributions end at the last occupied symbol. The proxy
    // needs only their prices, so reuse one active prefix for both.
    let counts = &counts[..n];
    let mut storage = [0u16; WIDE_TABLE_ENTRIES];
    let freqs = &mut storage[..n];
    let omit_pos = normalize_counts_first_maximum(counts, freqs);
    let mut best = ans_data_bits(counts, freqs) * data_scale as f64
        + histogram_header_bits(freqs, omit_pos, 12) as f64;
    if coarse {
        static NO_PRICES: [f64; WIDE_TABLE_ENTRIES] = [0.0; WIDE_TABLE_ENTRIES];
        if let (_, Some(c)) = coarse_scan(counts, freqs, omit_pos, &NO_PRICES[..n], |_, _| {}) {
            best = best.min(c.data_bits * data_scale as f64 + c.header_bits as f64);
        }
    }
    flat_frequencies(freqs);
    best.min(
        ans_data_bits(counts, freqs) * data_scale as f64
            + histogram_header_bits(freqs, 0, 0) as f64,
    )
}

/// Select the flat, small, or count-precision representation minimizing the
/// exact serialized header bits plus the modeled ANS payload bits.
pub(crate) fn optimize_ans_histogram(counts: &[u32]) -> AnsHistogram {
    let alphabet_size = populated_alphabet_size(counts);
    if alphabet_size == 0 {
        return AnsHistogram {
            freqs: vec![0; counts.len()],
            method: 1,
            omit_pos: 0,
            cost: 3.0,
        };
    }

    let mut best = flat_histogram(alphabet_size, counts.len());
    let mut best_cost = active_histogram_cost(&counts[..alphabet_size], &best);
    best.cost = best_cost;
    let num_symbols = counts[..alphabet_size].iter().filter(|&&v| v != 0).count();
    if num_symbols == 1 {
        let symbol = counts[..alphabet_size]
            .iter()
            .position(|&v| v != 0)
            .unwrap();
        let mut freqs = vec![0; counts.len()];
        freqs[symbol] = ANS_TAB_SIZE as u16;
        let mut histogram = AnsHistogram {
            freqs,
            method: 1,
            omit_pos: symbol as u8,
            cost: 0.0,
        };
        histogram.cost = active_histogram_cost(&counts[..alphabet_size], &histogram);
        return histogram;
    }

    // Small trees always store their one free population count at full
    // precision, so trying lower shifts would only change payload cost.
    if num_symbols == 2 {
        let mut freqs = Vec::new();
        normalize_counts(counts, &mut freqs);
        let omit_pos = freqs
            .iter()
            .enumerate()
            .max_by_key(|&(_, f)| f)
            .map_or(0, |(i, _)| i);
        let precise = AnsHistogram {
            freqs,
            method: 12,
            omit_pos: omit_pos as u8,
            cost: 0.0,
        };
        let precise_cost = active_histogram_cost(&counts[..alphabet_size], &precise);
        if precise_cost < best_cost {
            let mut precise = precise;
            precise.cost = precise_cost;
            return precise;
        }
        return best;
    }

    // Full precision needs no constrained rebalance; retain the existing fast
    // normalization and additionally test libjxl's minimum/midpoint probes.
    let mut precise_freqs = Vec::new();
    normalize_counts(counts, &mut precise_freqs);
    let (precise_omit, _) = first_maximum(&precise_freqs[..alphabet_size]);
    let precise = AnsHistogram {
        freqs: precise_freqs,
        method: 12,
        omit_pos: precise_omit as u8,
        cost: 0.0,
    };
    let precise_cost = active_histogram_cost(&counts[..alphabet_size], &precise);
    if precise_cost < best_cost {
        best = precise;
        best_cost = precise_cost;
        best.cost = best_cost;
    }

    // These are the remaining libjxl fast-strategy probes. Together with the
    // exact full-precision table above they capture the useful header/data
    // trade-off without making tiny images pay for twelve greedy rebalances.
    let mut rebalance = Rebalance::new(counts, alphabet_size);
    for shift in [0usize, ANS_LOG_TAB_SIZE as usize / 2] {
        if let Some(candidate) = rebalance.probe(shift) {
            let cost = active_histogram_cost(&counts[..alphabet_size], &candidate);
            if cost < best_cost {
                best = candidate;
                best_cost = cost;
                best.cost = best_cost;
            }
        }
    }
    best
}

/// Extend the normal optimizer's precision search on a final histogram.
/// Its flat/small forms and shifts 0 and 6 are already in the incumbent.
/// Shift 11 also tests constrained full-precision normalization, which can
/// improve on the normal optimizer's faster full-precision normalization.
pub(crate) fn refine_ans_histogram_precision(
    counts: &[u32],
    incumbent: &AnsHistogram,
) -> Option<AnsHistogram> {
    let alphabet_size = populated_alphabet_size(counts);
    if counts[..alphabet_size].iter().filter(|&&c| c != 0).count() < 3 {
        return None;
    }
    let mut best = None;
    let mut best_cost = histogram_cost(counts, incumbent);
    let mut rebalance = Rebalance::new(counts, alphabet_size);
    for shift in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11] {
        if let Some(mut candidate) = rebalance.probe(shift) {
            let cost = active_histogram_cost(&counts[..alphabet_size], &candidate);
            if cost < best_cost {
                candidate.cost = cost;
                best = Some(candidate);
                best_cost = cost;
            }
        }
    }
    best
}

pub(crate) fn ans_data_bits(counts: &[u32], freqs: &[u16]) -> f64 {
    let mut bits = 0.0f64;
    let logs = count_log2();
    for (&freqs, &count) in freqs.iter().zip(counts.iter()) {
        if count == 0 {
            continue;
        }
        let f = freqs.max(1) as usize;
        bits = f_fmla(count as f64, ANS_LOG_TAB_SIZE as f64 - logs[f], bits);
    }
    bits
}

pub(crate) fn huffman_data_bits(counts: &[u32], depths: &[u8]) -> f64 {
    let mut bits = 0.0f64;
    for (&count, &depth) in counts.iter().zip(depths[..counts.len()].iter()) {
        bits = f_fmla(count as f64, depth as f64, bits);
    }
    bits
}

/// Count the width codes and mantissas in each run together, without
/// constructing the serializer's width and run arrays. The caller trims
/// the alphabet to its last nonzero frequency.
fn histogram_header_bits(freqs: &[u16], omit_pos: usize, method: u8) -> usize {
    if method == 0 {
        return 2 + varlen_bits(freqs.len() - 1);
    }
    fn width(freq: u16) -> usize {
        (u16::BITS - freq.leading_zeros()) as usize
    }
    // Runs cannot cross the omitted count, whose width may be artificial.
    fn run_bits(freq: u16, run: usize, shift: i32) -> usize {
        let width = width(freq);
        let log = width.saturating_sub(1) as i32;
        let bits =
            K_BIT_WIDTH_LENGTHS[width] as usize + get_pop_count_precision(log, shift) as usize;
        run_header_bits(bits, run)
    }

    let mut symbols = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &freq)| (freq != 0).then_some(i));
    let Some(first) = symbols.next() else {
        return 3;
    };
    let Some(second) = symbols.next() else {
        return 2 + varlen_bits(first);
    };
    if symbols.next().is_none() {
        return 2 + varlen_bits(first) + varlen_bits(second) + ANS_LOG_TAB_SIZE as usize;
    }

    fn side_bits(freqs: &[u16], shift: i32) -> (usize, u16) {
        let Some((&first, rest)) = freqs.split_first() else {
            return (0, 0);
        };
        let mut bits = 0;
        let mut max_freq = 0;
        let mut run_freq = first;
        let mut run = 1;
        for &freq in rest {
            if freq == run_freq {
                run += 1;
            } else {
                bits += run_bits(run_freq, run, shift);
                max_freq = max_freq.max(run_freq);
                run_freq = freq;
                run = 1;
            }
        }
        (
            bits + run_bits(run_freq, run, shift),
            max_freq.max(run_freq),
        )
    }

    let (before, rest) = freqs.split_at(omit_pos.min(freqs.len()));
    let shift = i32::from(method) - 1;
    let (before_bits, before) = side_bits(before, shift);
    let (after_bits, after) = side_bits(rest.get(1..).unwrap_or_default(), shift);
    let omit_width = 10.max(width(before) + 1).max(width(after));
    method_prefix_bits(u32::from(method))
        + varlen_bits(freqs.len() - 3)
        + K_BIT_WIDTH_LENGTHS[omit_width] as usize
        + before_bits
        + after_bits
}

pub(crate) fn ans_table_bits(histogram: &AnsHistogram) -> f64 {
    let size = histogram
        .freqs
        .iter()
        .rposition(|&f| f != 0)
        .map_or(0, |i| i + 1);
    histogram_header_bits(
        &histogram.freqs[..size],
        histogram.omit_pos as usize,
        histogram.method,
    ) as f64
}

pub(crate) fn huffman_tree_bits_estimate(depths: &[u8]) -> f64 {
    let used = depths.iter().filter(|&&d| d != 0).count();
    f_fmla(used as f64, 4.0, 8.0)
}

/// Decide prefix vs rANS for a clustered-histogram bundle. true => prefix.
/// Picks the smaller total encoding (data + table); tie -> prefix (faster).
pub(crate) fn choose_use_prefix_code(
    histograms: &[Histogram],
    ans_histograms: &[AnsHistogram],
    huffman_depths: &[[u8; super::prefix_code::ALPHABET_SIZE]],
) -> bool {
    let mut ans_total = 0.0f64;
    let mut huff_total = 0.0f64;
    for ((h, histogram), depths) in histograms
        .iter()
        .zip(ans_histograms)
        .zip(huffman_depths.iter())
    {
        ans_total += histogram.cost;
        huff_total += huffman_data_bits(&h.counts, depths) + huffman_tree_bits_estimate(depths);
    }
    huff_total <= ans_total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_merge_prices_match_materialized_histograms() {
        let mut scratch = AnsCostScratch::new();
        let mut cases = vec![Histogram::new()];
        for (symbol, count) in [
            (0, 1),
            (7, 33),
            (8, 11),
            (63, 4096),
            (96, 1 << 24),
            (127, 7),
        ] {
            let mut h = Histogram::new();
            h.counts[symbol] = count;
            h.total_count = count;
            cases.push(h);
        }
        let mut sparse = Histogram::new();
        for symbol in [0, 1, 3, 27, 28, 107] {
            sparse.add(symbol);
        }
        cases.push(sparse);
        for a in &cases {
            for b in &cases {
                let merged: [u32; TABLE_ENTRIES] =
                    std::array::from_fn(|i| a.counts[i] + b.counts[i]);
                let expected = fast_ans_population_cost_scratch(&merged, 1, &mut scratch);
                let actual = AnsPopulation::new(a).merge_cost(&AnsPopulation::new(b), &mut scratch);
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn population_prices_match_full_tables() {
        for len in [TABLE_ENTRIES, WIDE_TABLE_ENTRIES] {
            for n in [0, 1, 2, 3, 7, 8, 9, 31, len / 2, len - 1, len] {
                let mut counts = vec![0; len];
                for (i, count) in counts[..n].iter_mut().enumerate() {
                    *count = (i * 109 % 17) as u32;
                }
                if n > 0 {
                    counts[n - 1] = 10_000;
                }
                let mut freqs = Vec::new();
                normalize_counts(&counts, &mut freqs);
                let omit = first_maximum(&freqs).0;
                let precise = AnsHistogram {
                    freqs,
                    method: 12,
                    omit_pos: omit as u8,
                    cost: 0.0,
                };
                for scale in [1, 17] {
                    let price = |h: &AnsHistogram| {
                        ans_data_bits(&counts, &h.freqs) * scale as f64 + ans_table_bits(h)
                    };
                    let mut best = price(&precise);
                    if n > 0 {
                        best = best.min(price(&flat_histogram(n, len)));
                    }
                    assert_eq!(
                        fast_ans_population_cost(&counts, scale, false).to_bits(),
                        best.to_bits()
                    );
                    if n > 0
                        && let (_, Some(c)) = coarse_scan(
                            &counts[..n],
                            &precise.freqs[..n],
                            omit,
                            &[0.0; WIDE_TABLE_ENTRIES],
                            |_, _| {},
                        )
                    {
                        best = best.min(c.data_bits * scale as f64 + c.header_bits as f64);
                    }
                    assert_eq!(
                        fast_ans_population_cost(&counts, scale, true).to_bits(),
                        best.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn rounded_counts_use_the_same_precision_mask() {
        for (shift, allowed) in allowed_counts().iter().enumerate() {
            assert_eq!(allowed.descending[allowed.index[0] as usize].count, 0);
            for count in 1..ANS_TAB_SIZE {
                let log = floor_log2(count) as i32;
                let step = log - get_pop_count_precision(log, shift as i32);
                let expected = count & !((1 << step) - 1);
                let index = allowed.index[count as usize] as usize;
                assert_eq!(u32::from(allowed.descending[index].count), expected);
            }
        }
    }

    #[test]
    fn all_header_prices_match_writer_with_zero_tails_and_repeated_counts() {
        let mut methods = [false; 13];
        for n in [3, 4, 5, 6, 8, 13, 33, 63, 127, 128, 191, 256] {
            for pattern in 0..4 {
                let mut counts = [0u32; WIDE_TABLE_ENTRIES];
                for (i, c) in counts[..n].iter_mut().enumerate() {
                    *c = match pattern {
                        0 => 1,
                        1 => 1 + (i / 5) as u32,
                        2 => u32::from(i % 7 == 0),
                        _ => (i * 113 % 127) as u32,
                    };
                }
                counts[n - 1] += 1;
                let mut check = |h: AnsHistogram| {
                    let mut w = BitWriter::new();
                    encode_histogram(&h, 8, &mut w);
                    methods[h.method as usize] = true;
                    assert_eq!(ans_table_bits(&h), w.bits_written() as f64);
                    assert_eq!(
                        active_histogram_cost(&counts[..n], &h),
                        ans_data_bits(&counts, &h.freqs) + w.bits_written() as f64
                    );
                };
                check(flat_histogram(n, counts.len()));
                if counts.iter().filter(|&&c| c != 0).count() >= 3 {
                    let mut rebalance = Rebalance::new(&counts, n);
                    for shift in 0..ANS_LOG_TAB_SIZE as usize {
                        if let Some(h) = rebalance.probe(shift) {
                            check(h);
                        }
                    }
                }
            }
        }
        assert!(methods.into_iter().all(|tested| tested));
    }

    #[test]
    fn precise_table_cost_matches_serialized_bits() {
        let mut state = 0xc39e_729bu32;
        let check = |freqs: Vec<u16>, omit_pos: usize| {
            let histogram = AnsHistogram {
                freqs,
                method: 12,
                omit_pos: omit_pos as u8,
                cost: 0.0,
            };
            let mut writer = BitWriter::new();
            encode_histogram(&histogram, LOG_ALPHA_SIZE as u32, &mut writer);
            assert_eq!(
                ans_table_bits(&histogram) as usize,
                writer.bits_written(),
                "freqs={:?}, omit_pos={omit_pos}",
                histogram.freqs
            );
        };
        for case in 0..2_000 {
            let len = (case * 73) % (TABLE_ENTRIES + 1);
            let mut counts = [0; TABLE_ENTRIES];
            for (i, count) in counts[..len].iter_mut().enumerate() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *count = match case % 4 {
                    0 => 1,
                    1 => u32::from(i % 7 == 0) * (state % 10_000),
                    2 => u32::from(i == 0 || i + 1 == len),
                    _ => state % 10_000,
                };
            }
            let mut freqs = Vec::new();
            normalize_counts(&counts, &mut freqs);
            let (omit, _) = first_maximum(&freqs);
            check(freqs.clone(), omit);
            freqs.truncate(len);
            check(freqs, omit);
        }
        // Exercise the four/five-count RLE boundary, long zero/equal runs,
        // and runs split by the omitted population at either end or inside.
        for run in [4, 5, 6, 63, 126] {
            for repeated in [0, 1, 16] {
                let mut freqs = vec![repeated; run];
                freqs.extend([2, ANS_TAB_SIZE as u16 - repeated * run as u16 - 2]);
                for omit in [0, run / 2, freqs.len() - 1] {
                    check(freqs.clone(), omit);
                }
            }
        }
    }

    fn assert_flat_reverse_map(freqs: &[u16]) {
        let alias = init_alias_table::<TABLE_ENTRIES>(freqs);
        let mut reverse_map = vec![0u16; ANS_TAB_SIZE as usize];
        let info = build_symbol_info(freqs, &mut reverse_map);
        let mut legacy: Vec<Vec<u16>> = freqs
            .iter()
            .map(|&freq| vec![0u16; freq as usize])
            .collect();
        for slot in 0..ANS_TAB_SIZE {
            let decoded = alias_lookup(&alias, slot);
            legacy[decoded.value][decoded.offset] = slot as u16;
        }
        assert_eq!(reverse_map.len(), ANS_TAB_SIZE as usize);
        assert_eq!(info.len(), freqs.len());

        let mut expected_offset = 0usize;
        for (symbol, (&freq, symbol_info)) in freqs.iter().zip(&info).enumerate() {
            assert_eq!(symbol_info.freq, freq);
            assert_eq!(symbol_info.reverse_offset as usize, expected_offset);
            assert_eq!(
                &reverse_map[expected_offset..expected_offset + freq as usize],
                legacy[symbol]
            );
            for remainder in 0..freq as usize {
                let slot = reverse_map[expected_offset + remainder] as u32;
                let decoded = alias_lookup(&alias, slot);
                assert_eq!(decoded.value, symbol);
                assert_eq!(decoded.offset, remainder);
            }
            expected_offset += freq as usize;
        }
        assert_eq!(expected_offset, ANS_TAB_SIZE as usize);
    }

    #[test]
    fn flat_reverse_map_inverts_alias_lookup() {
        // Keep symbol metadata small: the 4096-entry reverse table belongs to
        // the shared flat storage, never in a per-symbol or stack-local object.
        assert!(core::mem::size_of::<AnsEncSymbolInfo>() <= 16);

        let mut single = [0u16; TABLE_ENTRIES];
        single[37] = ANS_TAB_SIZE as u16;
        assert_flat_reverse_map(&single);

        let counts: [u32; TABLE_ENTRIES] =
            core::array::from_fn(|symbol| ((symbol * 29 + symbol * symbol * 7 + 11) % 251) as u32);
        let mut normalized = Vec::new();
        normalize_counts(&counts, &mut normalized);
        assert_flat_reverse_map(&normalized);

        assert_flat_reverse_map(&[1, 0, 32, ANS_TAB_SIZE as u16 - 33]);
    }

    #[test]
    fn sparse_alias_ranges_match_decoder_slots() {
        // Start with all buckets full. Move most of each selected
        // bucket to the next, forcing donors to become receivers.
        let bucket = (ANS_TAB_SIZE as usize / TABLE_ENTRIES) as u16;
        for stride in [1, 2, 3, 5, 13, TABLE_ENTRIES] {
            let mut freqs = [bucket; TABLE_ENTRIES];
            for i in (0..TABLE_ENTRIES - 1).step_by(stride) {
                let moved = freqs[i] - (i % 3) as u16;
                freqs[i] -= moved;
                freqs[i + 1] += moved;
            }
            assert_flat_reverse_map(&freqs);
        }
        assert_flat_reverse_map(&[bucket; TABLE_ENTRIES]);
    }

    #[test]
    fn empty_ans_table_clears_reused_reverse_map() {
        let mut reverse_map = vec![u16::MAX; ANS_TAB_SIZE as usize];
        let info = build_symbol_info(&[0, 0], &mut reverse_map);
        assert_eq!(info.len(), 2);
        assert!(reverse_map.iter().all(|&slot| slot == 0));
    }

    #[test]
    fn wide_reverse_map_inverts_the_256_bucket_alias_lookup() {
        // Symbols above 127 and a table with 16-slot buckets.
        let counts: [u32; WIDE_TABLE_ENTRIES] =
            core::array::from_fn(|symbol| ((symbol * 29 + symbol * symbol * 7 + 11) % 251) as u32);
        let mut freqs = Vec::new();
        normalize_counts(&counts, &mut freqs);
        assert!(freqs[200] != 0);
        for freqs in [freqs, {
            let mut single = vec![0u16; WIDE_TABLE_ENTRIES];
            single[201] = ANS_TAB_SIZE as u16;
            single
        }] {
            let mut reverse_map = vec![0u16; ANS_TAB_SIZE as usize];
            let info = build_symbol_info_wide(&freqs, &mut reverse_map);
            let alias = init_alias_table::<WIDE_TABLE_ENTRIES>(&freqs);
            let mut start = 0usize;
            for (symbol, info) in info.iter().enumerate() {
                for offset in 0..info.freq as usize {
                    let found = alias_lookup(&alias, u32::from(reverse_map[start + offset]));
                    assert_eq!((found.value, found.offset), (symbol, offset));
                }
                start += info.freq as usize;
            }
            assert_eq!(start, ANS_TAB_SIZE as usize);
        }
    }

    #[test]
    fn a_run_of_all_256_counts_is_written_as_counted() {
        // 256 equal counts in the general form: one run longer than a byte.
        let histogram = AnsHistogram {
            freqs: vec![16; WIDE_TABLE_ENTRIES],
            method: 12,
            omit_pos: 0,
            cost: 0.0,
        };
        let mut counter = HistogramBitCounter::default();
        encode_histogram(&histogram, 8, &mut counter);
        assert_eq!(counter.0, histogram_header_bits(&histogram.freqs, 0, 12));
    }

    #[test]
    fn single_symbol_leaves_every_state_unchanged() {
        for symbol in [0, 37, TABLE_ENTRIES - 1] {
            let mut freqs = [0u16; TABLE_ENTRIES];
            freqs[symbol] = ANS_TAB_SIZE as u16;
            let mut reverse_map = vec![0u16; ANS_TAB_SIZE as usize];
            let info = build_symbol_info(&freqs, &mut reverse_map);
            assert!(
                reverse_map
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| i == v as usize)
            );
            for state in [0, 1, 65_535, 65_536, 0x13ab_0000, u32::MAX] {
                let mut coder = AnsCoder { state };
                assert_eq!(coder.put_symbol(&info[symbol], &reverse_map), None);
                assert_eq!(coder.state(), state);
            }
        }
    }

    #[test]
    fn rebalance_preserves_ties() {
        // The first maximum absorbs the remainder. Equally profitable
        // increments go to the last eligible bin first.
        let mut search = Rebalance::new(&[1, 1, 1, 1, 1], 5);
        for (shift, expected) in [
            (0, [1024, 512, 512, 1024, 1024]),
            (3, [896, 768, 768, 768, 896]),
            (4, [832, 768, 832, 832, 832]),
        ] {
            let histogram = search.probe(shift).unwrap();
            assert_eq!(histogram.omit_pos, 0);
            assert_eq!(histogram.freqs, expected);
        }
    }

    #[test]
    fn rebalance_keeps_populated_bins_when_rounded_counts_overflow() {
        // Rounding leaves a negative remainder. The first bin reaches
        // one while more counts still need to be taken from other bins.
        let mut counts = [34; 123];
        counts[0] = 2;
        let h = Rebalance::new(&counts, counts.len()).probe(8).unwrap();
        assert_eq!(h.omit_pos, 1);
        assert!(h.freqs.iter().all(|&v| v > 0));
        assert_eq!(
            h.freqs.iter().copied().map(u32::from).sum::<u32>(),
            ANS_TAB_SIZE
        );
    }

    #[test]
    fn optimized_histograms_are_valid_and_representable() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for case in 0..150 {
            let len = case % TABLE_ENTRIES + 1;
            let mut counts = vec![0u32; TABLE_ENTRIES];
            for count in &mut counts[..len] {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *count = ((state >> 33) as u32) % 10_000;
            }
            // Keep the ANS builder's non-empty precondition while still
            // exercising sparse and long equal-count runs.
            counts[case % len] = counts[case % len].max(1);
            let histogram = optimize_ans_histogram(&counts);
            let refined = refine_ans_histogram_precision(&counts, &histogram);
            if let Some(refined) = &refined {
                assert!(histogram_cost(&counts, refined) < histogram_cost(&counts, &histogram));
            }
            for histogram in std::iter::once(histogram).chain(refined) {
                assert_eq!(
                    histogram.freqs.iter().map(|&v| v as u32).sum::<u32>(),
                    ANS_TAB_SIZE
                );
                assert!(histogram.method <= 12);
                if histogram.method == 0 {
                    let expected = flat_histogram(len, counts.len());
                    assert_eq!(histogram.freqs, expected.freqs);
                    continue;
                }
                for (i, (&source, &freq)) in counts.iter().zip(&histogram.freqs).enumerate() {
                    assert_eq!(source == 0, freq == 0);
                    if freq != 0 && i != histogram.omit_pos as usize {
                        let log = floor_log2(freq as u32) as i32;
                        let precision = get_pop_count_precision(log, histogram.method as i32 - 1);
                        let dropped = log - precision;
                        assert_eq!(freq & ((1u16 << dropped) - 1), 0);
                    }
                }
                let mut writer = BitWriter::new();
                encode_histogram(&histogram, LOG_ALPHA_SIZE as u32, &mut writer);
                assert!(writer.bits_written() != 0);
            }
        }
    }

    #[test]
    fn normalization_surplus_matches_unit_steps() {
        // A dominant bin, a lead that disappears partway through and
        // initial ties at different indices in the histogram.
        for pair in [[900_000u32, 1], [101_000, 100_000], [100_000, 100_000]] {
            for pos in [0, 13, 126] {
                let mut counts = [1u32; 128];
                counts[pos..pos + 2].copy_from_slice(&pair);
                let total = counts.iter().sum::<u32>();
                let mut expected = counts.map(|c| {
                    (u64::from(c) * u64::from(ANS_TAB_SIZE) / u64::from(total)).max(1) as u16
                });
                let sum: u32 = expected.iter().map(|&v| u32::from(v)).sum();
                assert!(sum > ANS_TAB_SIZE + 2);
                for _ in ANS_TAB_SIZE..sum {
                    let (index, _) = first_maximum(&expected);
                    expected[index] -= 1;
                }
                let mut actual = [0; 128];
                let omit = normalize_counts_first_maximum(&counts, &mut actual);
                assert_eq!(actual, expected);
                assert_eq!(omit, first_maximum(&expected).0);
            }
        }
    }

    #[test]
    fn coarse_prices_preserve_omitted_symbol_order() {
        // Two equal counts exercise the largest non-omitted frequency.
        // The other cases place the maximum before, inside and after runs.
        for counts in [
            [7, 0, 0, 0, 0, 0, 0, 7],
            [901, 13, 37, 5, 5, 5, 5, 5],
            [29, 31, 901, 5, 5, 5, 5, 5],
            [13, 0, 0, 0, 0, 0, 37, 901],
        ] {
            let mut freqs = [0u16; 8];
            let omit = normalize_counts_first_maximum(&counts, &mut freqs);
            let flat = &flat_population_costs()[counts.len() - 1].symbol_bits;
            let mut grid = [0u16; 8];
            let (flat_bits, coarse) = coarse_scan(&counts, &freqs, omit, flat, |i, f| grid[i] = f);
            let expected = counts
                .iter()
                .zip(flat)
                .fold(0.0, |bits, (&n, &price)| f_fmla(n as f64, price, bits));
            assert_eq!(flat_bits.to_bits(), expected.to_bits());
            if freqs[7] == ANS_TAB_SIZE as u16 / 2 && freqs[0] == freqs[7] {
                assert_eq!(grid[7], freqs[7]);
                assert!(coarse.is_none());
                continue;
            }
            grid[omit] = ANS_TAB_SIZE as u16 - grid.iter().sum::<u16>();
            let expected =
                (0..counts.len())
                    .filter(|&i| i != omit)
                    .chain([omit])
                    .fold(0.0, |bits, i| {
                        let price = ANS_LOG_TAB_SIZE as f64 - count_log2()[grid[i] as usize];
                        f_fmla(counts[i] as f64, price, bits)
                    });
            assert_eq!(coarse.unwrap().data_bits.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn coarse_runs_stop_at_the_omitted_symbol() {
        // Literal, first RLE and variable-length transitions on either side.
        for n in [4, 5, 6, 7, 8, 9, 13, 21, 37, 69] {
            for omit in [0, 4, n, n + 4] {
                let mut freqs = vec![8; n + 5];
                freqs[omit] = ANS_TAB_SIZE as u16 - 8 * (n as u16 + 4);
                let (grid, header) = coarse_table(&freqs, omit).unwrap();
                let table = AnsHistogram {
                    freqs: grid[..freqs.len()].to_vec(),
                    method: COARSE_SHIFT as u8 + 1,
                    omit_pos: omit as u8,
                    cost: 0.0,
                };
                let mut counter = HistogramBitCounter::default();
                encode_histogram(&table, LOG_ALPHA_SIZE as u32, &mut counter);
                assert_eq!(header, counter.0, "run={n} omit={omit}");
            }
        }
    }

    #[test]
    fn coarse_zero_runs_match_serialized_header() {
        for gap in [4, 5, 6, 7, 9, 13, 21, 37, 62] {
            let omit = gap + 1;
            let mut freqs = vec![0; 2 * gap + 3];
            freqs[0] = 8;
            freqs[omit] = ANS_TAB_SIZE as u16 - 24;
            freqs[2 * gap + 2] = 16;
            let (grid, header) = coarse_table(&freqs, omit).unwrap();
            assert_eq!(&grid[..freqs.len()], &freqs);
            let table = AnsHistogram {
                freqs,
                method: COARSE_SHIFT as u8 + 1,
                omit_pos: omit as u8,
                cost: 0.0,
            };
            let mut counter = HistogramBitCounter::default();
            encode_histogram(&table, LOG_ALPHA_SIZE as u32, &mut counter);
            assert_eq!(header, counter.0, "gap={gap}");
        }
    }

    #[test]
    fn coarse_cost_matches_serialized_bits() {
        let mut x = 0x2545_f491u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut checked = 0;
        for trial in 0..4000 {
            let n = 3 + (next() % 126) as usize;
            let mut counts = vec![0u32; TABLE_ENTRIES];
            for count in &mut counts[..n] {
                // Mix sparse, skewed and flat-ish histograms.
                *count = match trial % 3 {
                    0 => next() % 4,
                    1 => (next() % 1000).pow(2) / 997,
                    _ => 50 + next() % 20,
                };
            }
            let alphabet = populated_alphabet_size(&counts);
            if alphabet < 3 {
                continue;
            }
            let mut freqs = vec![0u16; alphabet];
            let omit = normalize_counts_first_maximum(&counts[..alphabet], &mut freqs);
            let Some((grid, header)) = coarse_table(&freqs, omit) else {
                continue;
            };
            let table = AnsHistogram {
                freqs: grid[..alphabet].to_vec(),
                method: COARSE_SHIFT as u8 + 1,
                omit_pos: omit as u8,
                cost: 0.0,
            };
            let mut counter = HistogramBitCounter::default();
            encode_histogram(&table, LOG_ALPHA_SIZE as u32, &mut counter);
            assert_eq!(header, counter.0, "trial {trial}");
            assert_eq!(
                table.freqs.iter().map(|&f| u32::from(f)).sum::<u32>(),
                ANS_TAB_SIZE
            );
            checked += 1;
        }
        assert!(checked > 1000);
    }

    #[test]
    fn state_division_is_exact_on_the_coder_range() {
        // Every frequency, on the numerators where an error would show first:
        // each side of the largest multiples of `d` below the `d << 20` bound,
        // the small renormalized states, and a spread in between.
        for d in 1..ANS_TAB_SIZE {
            let magic = state_div_magic(d as u16);
            let limit = d << (32 - ANS_LOG_TAB_SIZE);
            let check = |n: u32| {
                let q = ((u64::from(n) * magic) >> STATE_DIV_SHIFT) as u32;
                assert_eq!((q, n - q * d), (n / d, n % d), "n={n}, d={d}");
            };
            for k in 0..64u32 {
                check(limit - 1 - k);
                let multiple = (limit / d - 1 - k) * d;
                check(multiple);
                check(multiple - 1);
                check(k);
                check((1 << 16) - 1 - k);
            }
            let mut x = 0x9e37_79b9u32 ^ d;
            for _ in 0..256 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                check(x % limit);
            }
        }
    }

    #[test]
    fn reversed_emissions_keep_full_width_raw_bits_after_renormalization() {
        use crate::entropy::token::HybridUintConfig;
        let config = HybridUintConfig {
            split_exponent: 0,
            msb_in_token: 0,
            lsb_in_token: 0,
        };
        let mut freqs = [0; TABLE_ENTRIES];
        freqs[0] = (ANS_TAB_SIZE - 1) as u16;
        freqs[32] = 1;
        let mut reverse = vec![0; ANS_TAB_SIZE as usize];
        let symbols = [build_symbol_info(&freqs, &mut reverse)];
        let mut coder = AnsCoder::new();
        let word = coder.put_symbol(&symbols[0][32], &reverse).unwrap();
        assert!(coder.put_symbol(&symbols[0][0], &reverse).is_none());
        let mut expected = BitWriter::new();
        expected.write(32, u64::from(coder.state()));
        expected.write(16, u64::from(word));
        expected.write(31, (1 << 31) - 1);

        let mut actual = BitWriter::new();
        write_ans_tokens(
            &[Token::new(0, 0), Token::new(0, u32::MAX)],
            &[0],
            &symbols,
            &reverse,
            &[config],
            &mut actual,
        );
        assert_eq!(actual.bits_written(), expected.bits_written());
        actual.zero_pad_to_byte();
        expected.zero_pad_to_byte();
        assert_eq!(actual.into_bytes(), expected.into_bytes());
    }

    #[test]
    fn grouped_ans_preserves_mixed_configs_and_wide_values() {
        use crate::entropy::token::HybridUintConfig;

        let configs = [
            HybridUintConfig::DEFAULT,
            HybridUintConfig {
                split_exponent: 0,
                msb_in_token: 0,
                lsb_in_token: 0,
            },
        ];
        let context_map = [1, 0, 1];
        let mut reverse = vec![0; 2 * ANS_TAB_SIZE as usize];
        let mut freqs = [1; TABLE_ENTRIES];
        freqs[0] += ANS_TAB_SIZE as u16 - TABLE_ENTRIES as u16;
        let (left, right) = reverse.split_at_mut(ANS_TAB_SIZE as usize);
        let first = build_symbol_info(&freqs, left);
        freqs.swap(0, 32);
        let symbols = [first, build_symbol_info(&freqs, right)];
        let mut code = PreparedAnsCode::new(&context_map, &symbols, &reverse, &configs);
        let tokens = [
            Token::new(0, u32::MAX),
            Token::new(1, 31),
            Token::new(2, 7),
            Token::new(1, 0),
        ];
        let streams = [4, 1, 3].map(|n| TokenSlice::from(&tokens[..n]));
        let mut writers = streams.map(|_| BitWriter::new());
        write_ans_group(streams, &code, writers.each_mut());
        let mut total = 0;
        for (stream, mut actual) in streams.into_iter().zip(writers) {
            let mut expected = BitWriter::new();
            write_ans_tokens(
                stream,
                &context_map,
                &symbols,
                &reverse,
                &configs,
                &mut expected,
            );
            total += expected.bits_written();
            assert_eq!(actual.bits_written(), expected.bits_written());
            actual.zero_pad_to_byte();
            expected.zero_pad_to_byte();
            assert_eq!(actual.into_bytes(), expected.into_bytes());
        }
        assert_eq!(ans_streams_bits_under(&streams, &code), total);
        // Compare every cached value and the first few fallback values
        // against the ordinary count, including mixed integer configs.
        let values = (0..3)
            .flat_map(|c| (0..SMALL_COUNT_VALUES as u32 + 3).map(move |v| Token::new(c, v)))
            .collect::<Vec<_>>();
        let wide = TokenSlice::from(values.as_slice());
        let packed = crate::entropy::AcTokens::from(values.clone());
        let mixed = [wide, packed.as_slice()];
        let expected = ans_streams_bits_under(&mixed, &code);
        code.prepare_counts(values.len() * 2);
        assert_eq!(code.small_counts.len(), configs.len());
        assert_eq!(ans_streams_bits_under(&mixed, &code), expected);
        assert_eq!(ans_streams_bits_under(&streams, &code), total);
    }

    #[test]
    fn token_bit_counter_matches_writer_exactly() {
        use crate::entropy::token::{HybridUintConfig, uint_encode_with_config};

        let tokens: Vec<Token> = (0..5000)
            .map(|i| Token::new((i % 3 == 0) as u32, (i * 37 % 911) as u32))
            .collect();
        let context_map = [0u8, 1u8];
        let configs = [HybridUintConfig::DEFAULT; 2];
        let mut counts = [[0u32; TABLE_ENTRIES]; 2];
        for token in &tokens {
            let histogram = context_map[token.context as usize] as usize;
            let (symbol, _, _) = uint_encode_with_config(token.value, configs[histogram]);
            counts[histogram][symbol as usize] += 1;
        }
        let histograms: Vec<AnsHistogram> = counts
            .iter()
            .map(|counts| optimize_ans_histogram(counts))
            .collect();
        let mut reverse_maps = vec![0u16; histograms.len() * ANS_TAB_SIZE as usize];
        let symbols: Vec<Vec<AnsEncSymbolInfo>> = histograms
            .iter()
            .enumerate()
            .map(|(index, histogram)| {
                let start = index * ANS_TAB_SIZE as usize;
                build_symbol_info(
                    &histogram.freqs,
                    &mut reverse_maps[start..start + ANS_TAB_SIZE as usize],
                )
            })
            .collect();

        let mut writer = BitWriter::new();
        write_ans_tokens(
            &tokens,
            &context_map,
            &symbols,
            &reverse_maps,
            &configs,
            &mut writer,
        );
        assert_eq!(
            ans_tokens_bits(&tokens, &context_map, &symbols, &reverse_maps, &configs),
            writer.bits_written()
        );
        let code = PreparedAnsCode::new(&context_map, &symbols, &reverse_maps, &configs);
        assert_eq!(
            ans_tokens_bits_pair(&tokens, &code, &code),
            (writer.bits_written(), writer.bits_written())
        );
        // Interleaved lanes count each stream exactly as it would alone,
        // including unequal lengths and an empty stream.
        let slices: Vec<TokenSlice<'_>> = [5000usize, 4999, 1234, 0, 1, 3001, 2]
            .iter()
            .map(|&n| TokenSlice::from(&tokens[..n]))
            .collect();
        let alone: usize = slices
            .iter()
            .map(|s| ans_tokens_bits_under(*s, &code))
            .sum();
        for lanes in [2, 3] {
            let grouped: usize = slices
                .chunks(lanes)
                .map(|group| ans_streams_bits_under(group, &code))
                .sum();
            assert_eq!(grouped, alone);
        }
        // Exercise all three positions of the shortest lane, including
        // mixed packed/wide storage and both an empty and a nonempty tail.
        let packed = crate::entropy::AcTokens::from(tokens[73..3171].to_vec());
        for n in [0, 21] {
            let mut group = [slices[0], packed.as_slice(), TokenSlice::from(&tokens[..n])];
            let expected: usize = group.iter().map(|&s| ans_tokens_bits_under(s, &code)).sum();
            for _ in 0..3 {
                assert_eq!(ans_streams_bits_under(&group, &code), expected);
                group.rotate_left(1);
            }
        }
        // Entirely packed groups take a separate shared-suffix loop.
        let all = packed.as_slice();
        for short in [0, 1, 1234, all.len()] {
            let mut group = [all, all.slice(0..short), all.slice(1..all.len())];
            for _ in 0..3 {
                for n in [2, 3] {
                    let streams = &group[..n];
                    let expected: usize = streams
                        .iter()
                        .map(|&s| ans_tokens_bits_under(s, &code))
                        .sum();
                    assert_eq!(ans_streams_bits_under(streams, &code), expected);
                }
                group.rotate_left(1);
            }
        }
        // The paired writer emits each stream exactly as the single writer.
        let finish = |mut w: BitWriter| {
            let bits = w.bits_written();
            w.zero_pad_to_byte();
            (bits, w.into_bytes())
        };
        let single = |s: TokenSlice<'_>| {
            let mut w = BitWriter::new();
            write_ans_tokens(s, &context_map, &symbols, &reverse_maps, &configs, &mut w);
            finish(w)
        };
        for (first, second) in [(5000usize, 4999usize), (17, 3001), (0, 9), (1234, 1234)] {
            let pair = [first, second].map(|n| TokenSlice::from(&tokens[..n]));
            let mut writers = pair.map(|_| BitWriter::new());
            write_ans_group(pair, &code, writers.each_mut());
            assert_eq!(writers.map(finish), pair.map(single));
        }
        for short in [0, 1, 1234, all.len()] {
            for third in [all.slice(1..all.len()), slices[0]] {
                let mut group = [all, all.slice(0..short), third];
                for _ in 0..3 {
                    let mut writers = group.map(|_| BitWriter::new());
                    write_ans_group(group, &code, writers.each_mut());
                    assert_eq!(writers.map(finish), group.map(single));
                    let pair = [group[0], group[1]];
                    let mut writers = pair.map(|_| BitWriter::new());
                    write_ans_group(pair, &code, writers.each_mut());
                    assert_eq!(writers.map(finish), pair.map(single));
                    group.rotate_left(1);
                }
            }
        }

        let merged_counts: [u32; TABLE_ENTRIES] =
            core::array::from_fn(|symbol| counts[0][symbol] + counts[1][symbol]);
        let merged_histogram = optimize_ans_histogram(&merged_counts);
        let mut merged_reverse_map = vec![0u16; ANS_TAB_SIZE as usize];
        let merged_symbols = vec![build_symbol_info(
            &merged_histogram.freqs,
            &mut merged_reverse_map,
        )];
        let merged_context_map = [0u8, 0u8];
        let merged_configs = [HybridUintConfig::DEFAULT];
        let merged_code = PreparedAnsCode::new(
            &merged_context_map,
            &merged_symbols,
            &merged_reverse_map,
            &merged_configs,
        );
        let mut merged_writer = BitWriter::new();
        write_ans_tokens(
            &tokens,
            &merged_context_map,
            &merged_symbols,
            &merged_reverse_map,
            &merged_configs,
            &mut merged_writer,
        );
        assert_eq!(
            ans_tokens_bits_pair(&tokens, &code, &merged_code),
            (writer.bits_written(), merged_writer.bits_written())
        );
    }
}
