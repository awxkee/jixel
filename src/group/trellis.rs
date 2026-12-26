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
//! AC coefficient trellis (RDOQ): a Viterbi pass over each block's scan that
//! re-picks quantized levels against the frozen token prices.

use super::DequantBias;
use crate::Arbiter;
use crate::ac_context::{
    fine_block_context, fine_non_zero_context, fine_zero_density_contexts_offset,
    zero_density_context, zero_density_context_8x8,
};
use crate::entropy::{FrozenTokenPrices, Token, pack_signed};
use crate::image::Image3F;
use crate::util::FastRound;
#[cfg(test)]
use crate::util::heap_array;

const RDOQ_MAX_STRIDE: usize = 2 * (256 + 1);

#[inline]
pub(crate) fn rdoq_channel_weights(coding: crate::CodingTransform) -> [f32; 3] {
    // The YCbCr weights improve rendered RD for both RGB and CMYK input.
    // RGB and adaptive XYB regress slightly with their reconstruction weights,
    // so keep the trellis's existing calibration for those transforms.
    match coding {
        crate::CodingTransform::YCbCr => coding.channel_weights(),
        crate::CodingTransform::Xyb | crate::CodingTransform::Rgb => {
            crate::inflated_cost::CHANNEL_WEIGHT
        }
    }
}

const RDOQ_MAX_CHOICES: usize = 64 * RDOQ_MAX_STRIDE;
const RDOQ_MAX_NZERO_DELTA: usize = 6;
const RDOQ_BAND_STRIDE: usize = 2 * (2 * RDOQ_MAX_NZERO_DELTA + 2);

#[inline]
fn rdoq_keep_only(ideal: f32, rounded: i32) -> bool {
    ideal.abs() > 2.5 && (ideal - rounded as f32).abs() < 0.25
}

/// Levels the trellis may pick for one coefficient. Without `restore` a level
/// only keeps, steps toward zero or drops, so a coefficient the deadzone
/// removed stays removed.
#[inline]
fn rdoq_candidates(ideal: f32, current: i32, restore: bool) -> ([i32; 5], usize) {
    if !restore {
        let toward_zero = current - current.signum();
        return match (current, toward_zero) {
            (0, _) => ([0; 5], 1),
            (_, 0) => ([current, 0, 0, 0, 0], 2),
            _ => ([current, toward_zero, 0, 0, 0], 3),
        };
    }
    let rounded = ideal.fast_round() as i32;
    if rdoq_keep_only(ideal, rounded) {
        return ([current; 5], 1);
    }
    // Most deadzone zeros also round to zero. In that case
    // deduplication of [current, 0, rounded, rounded - 1, rounded + 1]
    // always leaves these three candidates, in this order.
    if current == 0 && rounded == 0 {
        return ([0, -1, 1, 0, 0], 3);
    }
    let proposed = [
        current,
        0,
        rounded,
        rounded.saturating_sub(1),
        rounded.saturating_add(1),
    ];
    let mut candidates = [current; 5];
    let mut len = 0;
    for level in proposed {
        if !candidates[..len].contains(&level) {
            candidates[len] = level;
            len += 1;
        }
    }
    (candidates, len)
}

#[inline]
fn rdoq_distortion_weight(window_index: usize, window_len: usize, distance: f32) -> f32 {
    if distance <= 2.0 {
        return 1.0;
    }
    let scan_position = window_index as f32 / window_len.max(1) as f32;
    let strength = (distance - 2.0).clamp(0.0, 1.0);
    1.0 + strength * (1.0 - scan_position).powi(2)
}

/// With no nonzeros in the fixed suffix, trailing zeros beyond the restore
/// prefix have just one path. Neither predecessor flag pays a token. Keep
/// adding each distortion in scan-reverse order: dropping this common cost
/// or reassociating it can change a later f32 tie. Those levels already have
/// their final value, so they need neither choice storage nor backtracking.
#[allow(clippy::too_many_arguments)]
fn fold_trailing_zeros(
    scan: &[u32],
    block: &[i32],
    source: &[f32],
    inv_qm: &[f32],
    q_scaled: f32,
    weight: f32,
    distance: f32,
    base_window_len: usize,
    restore_len: usize,
) -> (usize, f32) {
    let mut len = scan.len();
    let mut tail = 0.0;
    let flat = weight * rdoq_distortion_weight(base_window_len, base_window_len, distance);
    // Beyond the base window the weight is constant. At distance <= 2
    // it is constant throughout the window. Test four levels together,
    // then accumulate in the original order to preserve every f32 tie.
    let flat_start = if distance <= 2.0 {
        restore_len
    } else {
        restore_len.max(base_window_len)
    };
    while len.saturating_sub(flat_start) >= 4 {
        let mut indices = [0; 4];
        let mut nonzero = 0;
        for (j, idx) in indices.iter_mut().enumerate() {
            *idx = scan[len - 1 - j] as usize;
            nonzero |= block[*idx];
        }
        if nonzero != 0 {
            break;
        }
        for idx in indices {
            let ideal = source[idx] * inv_qm[idx] * q_scaled;
            tail += flat * ideal.powi(2);
        }
        len -= 4;
    }
    // Finish a partial group and any position-dependent weights.
    while len > restore_len {
        let i = len - 1;
        let idx = scan[i] as usize;
        if block[idx] != 0 {
            break;
        }
        let ideal = source[idx] * inv_qm[idx] * q_scaled;
        let w = if i >= base_window_len {
            flat
        } else {
            weight * rdoq_distortion_weight(i, base_window_len, distance)
        };
        tail += w * ideal.powi(2);
        len = i;
    }
    if tail.is_finite() {
        (len, tail)
    } else {
        // Leave unreachable states to the normal search.
        (scan.len(), 0.0)
    }
}

#[inline]
pub(crate) fn rdoq_lambda(arbiter: Arbiter, qf_ratio: f32) -> f32 {
    crate::ac_strategy::RD_LAMBDA * 0.25 * arbiter.tuning().rdoq_lambda * qf_ratio.clamp(0.5, 2.0)
}

#[inline(always)]
fn update_rdoq_state_pair(
    distortion: f32,
    token_cost: [f32; 2],
    tail: f32,
    candidate: u8,
    current: &mut [f32; 2],
    choices: &mut [u8; 2],
) {
    #[cfg(all(target_arch = "aarch64", feature = "neon", target_feature = "neon"))]
    let mask = {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled for this target. Each load/store accesses
        // exactly the two f32 elements of its array; no alignment is required.
        unsafe {
            let cost = vadd_f32(
                vadd_f32(vdup_n_f32(distortion), vld1_f32(token_cost.as_ptr())),
                vdup_n_f32(tail),
            );
            let old = vld1_f32(current.as_ptr());
            let better = vclt_f32(cost, old);
            vst1_f32(current.as_mut_ptr(), vbsl_f32(better, cost, old));
            // Narrow the two all-zero/all-one comparison lanes to the two
            // choice bytes, keeping exactly the same mask as the cost update.
            let mask16 = vmovn_u32(vcombine_u32(better, better));
            let mask8 = vmovn_u16(vcombine_u16(mask16, mask16));
            vget_lane_u16::<0>(vreinterpret_u16_u8(mask8))
        }
    };
    #[cfg(all(target_feature = "sse2", any(feature = "sse", feature = "avx")))]
    let mask = {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is enabled. Each load and store covers exactly two
        // floats and needs no alignment. Only the two low lanes are used.
        unsafe {
            let token = _mm_castsi128_ps(_mm_loadl_epi64(token_cost.as_ptr().cast()));
            let cost = _mm_add_ps(
                _mm_add_ps(_mm_set1_ps(distortion), token),
                _mm_set1_ps(tail),
            );
            let old = _mm_castsi128_ps(_mm_loadl_epi64(current.as_ptr().cast()));
            let better = _mm_cmplt_ps(cost, old);
            // MINPS retains its second operand on ties and unordered inputs.
            _mm_storel_epi64(
                current.as_mut_ptr().cast(),
                _mm_castps_si128(_mm_min_ps(cost, old)),
            );
            // Duplicating each comparison yields eight sign bits per choice.
            _mm_movemask_epi8(_mm_castps_si128(_mm_unpacklo_ps(better, better))) as u16
        }
    };
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon", target_feature = "neon"),
        all(target_feature = "sse2", any(feature = "sse", feature = "avx")),
    ))]
    {
        let old_choice = u16::from_ne_bytes(*choices);
        let new_choice = u16::from_ne_bytes([candidate; 2]);
        *choices = ((new_choice & mask) | (old_choice & !mask)).to_ne_bytes();
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", feature = "neon", target_feature = "neon"),
        all(target_feature = "sse2", any(feature = "sse", feature = "avx")),
    )))]
    for prev in 0..2 {
        let cost = distortion + token_cost[prev] + tail;
        if cost < current[prev] {
            current[prev] = cost;
            choices[prev] = candidate;
        }
    }
}

/// Trellis window over the scan, and the prefix of it whose levels may be
/// restored; past that prefix a level only keeps, steps toward zero or drops.
fn rdoq_window_len(covered_blocks: usize) -> (usize, usize) {
    if covered_blocks == 1 {
        (63, 20)
    } else {
        (
            (64 * covered_blocks).min(1024),
            (24 * covered_blocks).min(256),
        )
    }
}

/// A block whose source has at most this many distinct colors per 8x8 is
/// graphic: flat fills with hard edges, where a coefficient the deadzone
/// zeroed reads as a stray blip once restored.
pub(super) const RESTORE_FEW_COLORS_PER_BLOCK: usize = 24;
/// Rate multiplier a restore must beat in such a block.
pub(super) const RESTORE_FEW_COLORS_PENALTY: f32 = 2.0;

/// Whether the source pixels of `[x0, x1) x [y0, y1)` hold at most `limit`
/// distinct XYB colors (quantized to 1/1024).
pub(super) fn few_colors(
    opsin: &Image3F,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    limit: usize,
    seen: &mut Vec<u64>,
) -> bool {
    let key_at = |rows: &[&[f32]; 3], x: usize| {
        rows.iter().fold(0u64, |k, r| {
            (k << 21) | (((r[x] * 1024.0) + 0.5) as i64 as u64 & 0x1f_ffff)
        })
    };
    // `seen` is an open-addressing set of the keys met so far (63-bit keys,
    // so all-ones marks an empty slot), sized for `limit + 1` distinct keys
    // at half load; the scan stops at the first key past the limit.
    const EMPTY: u64 = u64::MAX;
    let capacity = (2 * (limit + 1)).next_power_of_two().max(16);
    let shift = 64 - capacity.trailing_zeros();
    let mask = capacity - 1;
    seen.clear();
    seen.resize(capacity, EMPTY);
    let mut distinct = 0usize;
    let few = 'scan: {
        for y in y0..y1 {
            let rows = [
                opsin.plane_row(0, y),
                opsin.plane_row(1, y),
                opsin.plane_row(2, y),
            ];
            for x in x0..x1 {
                let key = key_at(&rows, x);
                let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
                loop {
                    let held = seen[slot];
                    if held == key {
                        break;
                    }
                    if held == EMPTY {
                        if distinct == limit {
                            break 'scan false;
                        }
                        seen[slot] = key;
                        distinct += 1;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        true
    };
    // The table is rebuilt per call; leave the scratch empty.
    seen.clear();
    few
}

/// How `rdoq_block` searches a block's levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RdoqSearch {
    /// One backward pass of per-coefficient choices.
    Greedy,
    /// The `RDOQ_BEAM_WIDTH` cheapest backward paths by remaining count.
    Beam,
    /// The count-banded trellis.
    Trellis,
}

impl RdoqSearch {
    pub(crate) fn of(effort: &crate::effort::Effort) -> Self {
        if effort.rdoq_trellis {
            Self::Trellis
        } else if effort.rdoq_beam {
            Self::Beam
        } else {
            Self::Greedy
        }
    }
}

/// Paths the beam keeps per coefficient.
const RDOQ_BEAM_WIDTH: usize = 3;

/// The banded trellis's last step: the cost of each reachable nonzero count
/// before its count token, and the count it picked. Every row above it is
/// independent of the nonzero context predicted from the neighbors, so the
/// same block, field and prices under another context only re-pick the count;
/// the same count backtracks to the same levels.
#[derive(Clone, Copy)]
pub(super) struct TrellisTail {
    /// Caller's key of the inputs the tail was computed from; `u32::MAX`
    /// when there is none (another search, or a skipped block).
    pub(super) key: u32,
    /// Fingerprint of the trellis inputs besides the context
    /// ([`TrellisTail::inputs`]).
    pub(super) inputs: u64,
    first: u16,
    len: u8,
    best: u16,
    tails: [f32; RDOQ_BAND_STRIDE / 2],
}

impl Default for TrellisTail {
    fn default() -> Self {
        Self {
            key: u32::MAX,
            inputs: 0,
            first: 0,
            len: 0,
            best: 0,
            tails: [f32::INFINITY; RDOQ_BAND_STRIDE / 2],
        }
    }
}

impl TrellisTail {
    /// Fingerprint of a block's trellis inputs that the caller's key does not
    /// carry: transform, quantizer scale, lambda, restore penalty, distance
    /// and the levels entering the trellis. A tail re-picks only under equal
    /// inputs.
    pub(super) fn inputs(
        raw_strategy: u8,
        q_scaled: f32,
        lambda: f32,
        restore_penalty: f32,
        distance: f32,
        levels: &[i32],
    ) -> u64 {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(K).rotate_left(29);
        let mut h = mix(0, u64::from(raw_strategy) | (levels.len() as u64) << 8);
        h = mix(
            h,
            u64::from(q_scaled.to_bits()) | u64::from(lambda.to_bits()) << 32,
        );
        h = mix(
            h,
            u64::from(restore_penalty.to_bits()) | u64::from(distance.to_bits()) << 32,
        );
        for pair in levels.chunks(2) {
            let v = pair
                .iter()
                .fold(0u64, |v, &q| v << 32 | u64::from(q as u32));
            h = mix(h, v);
        }
        h
    }

    /// Whether `rdoq_block` with context `predicted` would backtrack from the
    /// same count, i.e. leave exactly the levels it left for this tail.
    pub(super) fn same_pick(
        &self,
        inputs: u64,
        prices: &FrozenTokenPrices,
        c: usize,
        strategy_code: u8,
        qf_hi: bool,
        predicted: u8,
        lambda: f32,
    ) -> bool {
        if self.key == u32::MAX || self.inputs != inputs {
            return false;
        }
        let block_ctx = fine_block_context(c, strategy_code, qf_hi);
        let nzero_ctx = fine_non_zero_context(predicted as u32, block_ctx);
        // The banded trellis's final loop, over the stored row.
        let mut best_remaining = 0;
        let mut best_cost = f32::INFINITY;
        for (i, &tail) in self.tails[..usize::from(self.len)].iter().enumerate() {
            let remaining = usize::from(self.first) + i;
            if !tail.is_finite() {
                continue;
            }
            let cost = tail + lambda * prices.token_bits(Token::new(nzero_ctx, remaining as u32));
            if cost < best_cost {
                best_cost = cost;
                best_remaining = remaining;
            }
        }
        best_remaining == usize::from(self.best)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rdoq_block(
    channel_weight: f32,
    prices: &FrozenTokenPrices,
    scan: &[u32],
    source: &[f32],
    inv_qm: &[f32],
    q_scaled: f32,
    block: &mut [i32],
    raw_strategy: u8,
    strategy_code: u8,
    c: usize,
    bias: DequantBias,
    predicted: u8,
    cx: usize,
    cy: usize,
    distance: f32,
    qf_hi: bool,
    lambda: f32,
    restore_penalty: f32,
    search: RdoqSearch,
    scratch: &mut RdoqScratch,
    tail: Option<&mut TrellisTail>,
) -> Option<i32> {
    let mut tail = tail;
    if let Some(t) = tail.as_deref_mut() {
        *t = TrellisTail::default();
    }
    let covered_blocks = cx * cy;
    let (window_cap, restore_len) = rdoq_window_len(covered_blocks);
    if search == RdoqSearch::Beam {
        let choices = scratch.choices(window_cap * (2 * RDOQ_BEAM_WIDTH));
        rdoq_block_beam::<true>(
            channel_weight,
            window_cap,
            restore_len,
            prices,
            scan,
            source,
            inv_qm,
            q_scaled,
            block,
            strategy_code,
            c,
            bias,
            predicted,
            cx,
            cy,
            distance,
            qf_hi,
            lambda,
            restore_penalty,
            choices,
        );
        return None;
    }
    if search == RdoqSearch::Greedy {
        return Some(rdoq_block_greedy(
            channel_weight,
            window_cap,
            restore_len,
            prices,
            scan,
            source,
            inv_qm,
            q_scaled,
            block,
            strategy_code,
            c,
            bias,
            predicted,
            cx,
            cy,
            distance,
            qf_hi,
            lambda,
            restore_penalty,
        ));
    }
    // The 128 family always takes the banded trellis: the full DP grows with
    // a block's nonzero count, thousands of states over 16384 coefficients.
    let legacy_limit = window_cap <= 64 && !crate::dc_group_data::is_128_strategy(raw_strategy);
    let (choices, costs) = scratch.trellis(window_cap);
    // Factor level selection over shared count contexts. Specialize the
    // single-block path so its context arithmetic folds to the 8x8 case;
    // retain the unfactored DP below as a bit-exact test oracle.
    macro_rules! refine {
        ($factored:literal, $single_block:literal) => {
            rdoq_block_banded::<$factored, $single_block>(
                channel_weight,
                window_cap,
                restore_len,
                legacy_limit,
                prices,
                scan,
                source,
                inv_qm,
                q_scaled,
                block,
                strategy_code,
                c,
                bias,
                predicted,
                cx,
                cy,
                distance,
                qf_hi,
                lambda,
                restore_penalty,
                choices,
                costs,
                tail,
            )
        };
    }
    if covered_blocks == 1 {
        refine!(true, true);
    } else {
        refine!(true, false);
    }
    None
}

/// One backward pass of per-coefficient choices: each window coefficient,
/// last to first, takes its cheapest candidate given the levels already
/// chosen behind it, so its remaining-nonzero context is exact. A nonzero
/// that would end the block also pays the zero run it codes in front of it.
/// The predecessor flag and the count token use the incoming levels in front.
#[allow(clippy::too_many_arguments)]
fn rdoq_block_greedy(
    channel_weight: f32,
    window_cap: usize,
    restore_len: usize,
    prices: &FrozenTokenPrices,
    scan: &[u32],
    source: &[f32],
    inv_qm: &[f32],
    q_scaled: f32,
    block: &mut [i32],
    strategy_code: u8,
    c: usize,
    bias: DequantBias,
    predicted: u8,
    cx: usize,
    cy: usize,
    distance: f32,
    qf_hi: bool,
    lambda: f32,
    restore_penalty: f32,
) -> i32 {
    let covered_blocks = cx * cy;
    let size = block.len();
    let available = size
        .checked_sub(covered_blocks)
        .expect("LLF positions fit in the block");
    let mut window_len = window_cap.min(available);
    let base_window_len = (24 * covered_blocks).min(64).min(available);
    let block_ctx = fine_block_context(c, strategy_code, qf_hi);
    let histo_offset = fine_zero_density_contexts_offset(block_ctx);
    let log2_covered_blocks = covered_blocks.trailing_zeros() as usize;
    let context = |remaining: usize, k: usize, prev: usize| -> u32 {
        histo_offset
            + zero_density_context(remaining, k, covered_blocks, log2_covered_blocks, prev) as u32
    };
    let nzero_ctx = fine_non_zero_context(predicted as u32, block_ctx);
    let nonzero_at = |block: &[i32], k: usize| block[scan[k] as usize] != 0;
    // The first coefficient's predecessor flag follows the block's count.
    let initial_prev = |count: usize| usize::from(count <= size / 16);
    let channel_scale = if c == 1 {
        1.0
    } else {
        chroma_rdoq_weight(distance)
    };
    let mut total = super::num_nonzero_except_llf(block, cx, cy) as usize;
    // A trailing zero is never restored in the greedy pass.
    if total == 0 {
        return 0;
    }
    // The scan starts with LLF, so subtracting nonzeros in the window
    // from the AC count gives the count in the fixed suffix. Once the
    // last nonzero is found, the backward pass would skip every position
    // after it. Sparse blocks only need to visit this short prefix.
    let mut remaining_after = total;
    for j in 0..window_len {
        remaining_after -= usize::from(nonzero_at(block, covered_blocks + j));
        if remaining_after == 0 {
            window_len = j + 1;
            break;
        }
    }
    let count_cost = |n: usize| lambda * prices.token_bits(Token::new(nzero_ctx, n as u32));
    let mut current_count_cost = count_cost(total);
    for window_index in (0..window_len).rev() {
        let k = covered_blocks + window_index;
        let idx = scan[k] as usize;
        let current = block[idx];
        // A zero outside the restore window has no alternative. A
        // trailing zero is skipped even when restoration is allowed.
        if current == 0 && (window_index >= restore_len || remaining_after == 0) {
            continue;
        }
        let ideal = source[idx] * inv_qm[idx] * q_scaled;
        let restore = window_index < restore_len;
        let rounded = ideal.fast_round() as i32;
        let original_nz = usize::from(current != 0);
        if restore && rdoq_keep_only(ideal, rounded) {
            remaining_after += original_nz;
            continue;
        }
        let distortion_weight = channel_weight
            * channel_scale
            * rdoq_distortion_weight(window_index.min(base_window_len), base_window_len, distance);
        let others = total - original_nz;
        let previous_nonzero = if k == covered_blocks {
            0 // The first coefficient derives this flag from each candidate's count.
        } else {
            usize::from(nonzero_at(block, k - 1))
        };
        // Ending the block here codes the zeros back to the previous nonzero.
        let run_bits = if remaining_after == 0 {
            let mut start = k;
            while start > covered_blocks && !nonzero_at(block, start - 1) {
                start -= 1;
            }
            (start..k)
                .map(|j| {
                    let prev = if j > start {
                        0
                    } else if j > covered_blocks {
                        1
                    } else {
                        initial_prev(others + 1)
                    };
                    prices.token_bits(Token::new(context(1, j, prev), 0))
                })
                .sum::<f32>()
        } else {
            0.0
        };
        // There are only two possible counts and one of them already
        // has a known price. Preserve the original addition order.
        let count_costs = if current == 0 {
            [current_count_cost, count_cost(others + 1)]
        } else {
            [count_cost(others), current_count_cost]
        };
        let nz_prev = if k == covered_blocks {
            initial_prev(others + 1)
        } else {
            previous_nonzero
        };
        let nz_ctx = context(remaining_after + 1, k, nz_prev);
        // This zero is inside the restore prefix and has a nonzero
        // suffix, so there is no preceding zero run to price. For
        // candidates [0, -1, 1], selecting zero leaves both counts
        // and the carried price unchanged. Only commit a restoration.
        if current == 0 && rounded == 0 {
            let prev = if k == covered_blocks {
                initial_prev(others)
            } else {
                previous_nonzero
            };
            let zero_ctx = context(remaining_after, k, prev);
            let zero = distortion_weight * ideal.powi(2)
                + lambda * prices.token_bits(Token::new(zero_ctx, 0))
                + count_costs[0];
            let rate = lambda * restore_penalty;
            let minus = distortion_weight * (ideal + bias.one).powi(2)
                + rate * prices.token_bits(Token::new(nz_ctx, pack_signed(-1)))
                + count_costs[1];
            let plus = distortion_weight * (ideal - bias.one).powi(2)
                + rate * prices.token_bits(Token::new(nz_ctx, pack_signed(1)))
                + count_costs[1];
            // Strict comparisons after adding count prices keep the
            // first candidate on ties. A NaN never lowers the minimum.
            let best = zero.min(f32::INFINITY);
            let first = if minus < best { -1 } else { 0 };
            let pick = if plus < minus.min(best) { 1 } else { first };
            if pick != 0 {
                block[idx] = pick;
                total += 1;
                remaining_after += 1;
                current_count_cost = count_costs[1];
            }
            continue;
        }
        let nz_rate = if current == 0 {
            lambda * restore_penalty
        } else {
            lambda
        };
        let mut best = (f32::INFINITY, current);
        let zero_cost = || {
            let bits = if remaining_after != 0 {
                let prev = if k == covered_blocks {
                    initial_prev(others)
                } else {
                    previous_nonzero
                };
                prices.token_bits(Token::new(context(remaining_after, k, prev), 0))
            } else {
                0.0
            };
            distortion_weight * ideal.powi(2) + lambda * bits + count_costs[0]
        };
        let mut consider = |level: i32, cost: f32| {
            if cost < best.0 {
                best = (cost, level);
            }
        };
        let nz_cost = |level: i32, recon: f32| {
            let bits = prices.token_bits(Token::new(nz_ctx, pack_signed(level))) + run_bits;
            distortion_weight * (ideal - recon).powi(2) + nz_rate * bits + count_costs[1]
        };
        // Keep the original candidate order for unit levels.
        if current.unsigned_abs() == 1 && (!restore || rounded == current) {
            consider(current, nz_cost(current, bias.one.copysign(current as f32)));
            consider(0, zero_cost());
            if restore {
                let twice = 2 * current;
                consider(twice, nz_cost(twice, bias.level(twice)));
            }
        } else {
            let (candidates, candidate_count) = rdoq_candidates(ideal, current, restore);
            for &level in &candidates[..candidate_count] {
                let cost = if level == 0 {
                    zero_cost()
                } else {
                    nz_cost(level, bias.level(level))
                };
                consider(level, cost);
            }
        }
        block[idx] = best.1;
        let nonzero = usize::from(best.1 != 0);
        current_count_cost = count_costs[nonzero];
        total = others + nonzero;
        remaining_after += nonzero;
    }
    total as i32
}

/// The first K slots of a stable sort by the cheaper predecessor. Keep
/// insertion order untouched when every count survives. The beam has three
/// slots, so a fixed chain of min/max operations can keep them in registers.
#[inline]
fn beam_order(costs: &[[f32; 2]]) -> [usize; RDOQ_BEAM_WIDTH] {
    if costs.len() <= RDOQ_BEAM_WIDTH {
        return std::array::from_fn(|i| i);
    }
    debug_assert!(costs.len() <= 2 * RDOQ_BEAM_WIDTH);
    let mut best = [u64::MAX; RDOQ_BEAM_WIDTH];
    for (slot, &[a, b]) in costs.iter().enumerate() {
        // Map f32::total_cmp to unsigned order (invert all negative bits,
        // toggle the sign bit for positives). Earlier slots win ties.
        let bits = a.min(b).to_bits();
        let ordered = if bits >> 31 != 0 {
            !bits
        } else {
            bits ^ (1 << 31)
        };
        let mut key = (u64::from(ordered) << 8) | slot as u64;
        for entry in &mut best {
            let old = *entry;
            *entry = old.min(key);
            key = old.max(key);
        }
    }
    best.map(|key| (key & 0xff) as usize)
}

/// The beam holds distinct counts. Its zero and nonzero transitions
/// from count r reach [r, r + 1], so only opposite transitions from
/// adjacent counts can coincide. Allocate slots in first-visit order,
/// as the stable cost ranking uses that order to break ties.
#[inline]
fn beam_slots(
    [a, b, c]: [usize; RDOQ_BEAM_WIDTH],
    paths: usize,
) -> ([[usize; 2]; RDOQ_BEAM_WIDTH], usize) {
    debug_assert!((1..=3).contains(&paths));
    let b0 = if b == a + 1 { 1 } else { 2 };
    let b1 = if b + 1 == a { 0 } else { b0 + 1 };
    let after_b = 4 - usize::from(a.abs_diff(b) == 1);
    let c0 = if c == a + 1 {
        1
    } else if c == b + 1 {
        b1
    } else {
        after_b
    };
    let after_c0 = after_b + usize::from(c0 == after_b);
    let c1 = if c + 1 == a {
        0
    } else if c + 1 == b {
        b0
    } else {
        after_c0
    };
    let counts = match paths {
        1 => 2,
        2 => after_b,
        _ => after_c0 + usize::from(c1 == after_c0),
    };
    ([[0, 1], [b0, b1], [c0, c1]], counts)
}

/// Backward beam over the remaining-nonzero count. The future of a path
/// depends on nothing else, so paths reaching one count merge exactly; each
/// keeps its cost for both values of the predecessor flag of its earliest
/// coefficient, as the trellis rows do, and the `K` cheapest counts survive.
/// `back` holds one choice per position, path and predecessor flag: the
/// parent path above the candidate index.
#[allow(clippy::too_many_arguments)]
fn rdoq_block_beam<const DIRECT: bool>(
    channel_weight: f32,
    window_cap: usize,
    restore_len: usize,
    prices: &FrozenTokenPrices,
    scan: &[u32],
    source: &[f32],
    inv_qm: &[f32],
    q_scaled: f32,
    block: &mut [i32],
    strategy_code: u8,
    c: usize,
    bias: DequantBias,
    predicted: u8,
    cx: usize,
    cy: usize,
    distance: f32,
    qf_hi: bool,
    lambda: f32,
    restore_penalty: f32,
    back: &mut [u8],
) {
    const K: usize = RDOQ_BEAM_WIDTH;
    const { assert!(K <= 8) };
    let covered_blocks = cx * cy;
    let size = block.len();
    let available = size
        .checked_sub(covered_blocks)
        .expect("LLF positions fit in the block");
    let window_len = window_cap.min(available);
    assert!(
        window_len <= back.len() / (2 * K),
        "RDOQ window exceeds choice storage"
    );
    let search_end = covered_blocks + window_len;
    let base_window_len = (24 * covered_blocks).min(64).min(available);
    let block_ctx = fine_block_context(c, strategy_code, qf_hi);
    let histo_offset = fine_zero_density_contexts_offset(block_ctx);
    let log2_covered_blocks = covered_blocks.trailing_zeros() as usize;
    let context = |remaining: usize, k: usize, prev: usize| -> u32 {
        histo_offset
            + if covered_blocks == 1 {
                zero_density_context_8x8(remaining, k, prev) as u32
            } else {
                zero_density_context(remaining, k, covered_blocks, log2_covered_blocks, prev) as u32
            }
    };
    let channel_scale = if c == 1 {
        1.0
    } else {
        chroma_rdoq_weight(distance)
    };

    // The fixed suffix, priced for both predecessor flags as in the trellis.
    let suffix_nzeros = (search_end..size)
        .filter(|&k| block[scan[k] as usize] != 0)
        .count();
    let mut suffix_cost = [0.0f32; 2];
    for (initial_prev, target) in suffix_cost.iter_mut().enumerate() {
        let mut remaining = suffix_nzeros;
        let mut prev = initial_prev;
        let mut k = search_end;
        while k < size && remaining != 0 {
            let coef = block[scan[k] as usize];
            *target += lambda
                * prices.token_bits(Token::new(context(remaining, k, prev), pack_signed(coef)));
            prev = usize::from(coef != 0);
            remaining -= usize::from(coef != 0);
            k += 1;
        }
    }

    let mut active_len = window_len;
    if suffix_nzeros == 0 {
        let (len, cost) = fold_trailing_zeros(
            &scan[covered_blocks..search_end],
            block,
            source,
            inv_qm,
            q_scaled,
            channel_weight * channel_scale,
            distance,
            base_window_len,
            restore_len,
        );
        active_len = len;
        suffix_cost = [cost; 2];
    }
    let mut path_remaining = [0usize; K];
    let mut path_cost = [[f32::INFINITY; 2]; K];
    path_remaining[0] = suffix_nzeros;
    path_cost[0] = suffix_cost;
    let mut paths = 1;
    for window_index in (0..active_len).rev() {
        let k = covered_blocks + window_index;
        let idx = scan[k] as usize;
        let current = block[idx];
        let ideal = source[idx] * inv_qm[idx] * q_scaled;
        let distortion_weight = channel_weight
            * channel_scale
            * rdoq_distortion_weight(window_index.min(base_window_len), base_window_len, distance);

        // Inside the restore window a zero rounding to zero has candidates
        // [0, -1, 1]. The strict half-step test skips building that list.
        // For counts [0, 1, 2], work by destination so each count needs
        // only one density context for both unit levels and its zero.
        if DIRECT
            && paths == K
            && path_remaining == [0, 1, 2]
            && window_index < restore_len
            && current == 0
            && ideal.abs() < 0.5
        {
            let rate = lambda * restore_penalty;
            let zero = distortion_weight * ideal.powi(2);
            let minus = distortion_weight * (ideal + bias.one).powi(2);
            let plus = distortion_weight * (ideal - bias.one).powi(2);
            let mut costs = [[f32::INFINITY; 2]; K + 1];
            let mut choices = [[0u8; 2]; K + 1];
            // Count zero has only one predecessor and pays no token.
            costs[0] = [zero + 0.0 + path_cost[0][0]; 2];
            for i in 1..=K {
                // Units from path i-1 arrive before path i's zero. Keep
                // that order so the original first choice wins ties.
                let parent = ((i - 1) as u8) << 4;
                let ctx = context(i, k, 0);
                let occupied = path_cost[i - 1][1];
                let bits = prices
                    .token_bits_pair(ctx, pack_signed(-1))
                    .map(|v| rate * v);
                update_rdoq_state_pair(
                    minus,
                    bits,
                    occupied,
                    parent | 1,
                    &mut costs[i],
                    &mut choices[i],
                );
                let bits = prices
                    .token_bits_pair(ctx, pack_signed(1))
                    .map(|v| rate * v);
                update_rdoq_state_pair(
                    plus,
                    bits,
                    occupied,
                    parent | 2,
                    &mut costs[i],
                    &mut choices[i],
                );
                if i < K {
                    let bits = prices.token_bits_pair(ctx, 0).map(|v| lambda * v);
                    update_rdoq_state_pair(
                        zero,
                        bits,
                        path_cost[i][0],
                        (i as u8) << 4,
                        &mut costs[i],
                        &mut choices[i],
                    );
                }
            }
            // The stable ranking usually leaves both paths and counts
            // in place. Compare with the same total order as beam_order.
            // If a slot moves, let the general search handle this row
            // from the original, still untouched frontier.
            // NaN and +infinity cannot win a strict update. A -infinity
            // would win the ranking, so require a finite first cost too.
            let best = costs.map(|[x, y]| x.min(y));
            if best[0].is_finite()
                & best[0].total_cmp(&best[1]).is_le()
                & best[1].total_cmp(&best[2]).is_le()
                & best[2].total_cmp(&best[3]).is_le()
            {
                path_cost.copy_from_slice(&costs[..K]);
                back[window_index * (2 * K)..][..2 * K]
                    .copy_from_slice(choices[..K].as_flattened());
                continue;
            }
        }
        let (candidates, candidate_count) =
            rdoq_candidates(ideal, current, window_index < restore_len);
        if candidate_count == 1 {
            // Every path extends by the same level: counts stay distinct and
            // no path is dropped.
            let level = candidates[0];
            let nonzero = usize::from(level != 0);
            let rate = if current == 0 && level != 0 {
                lambda * restore_penalty
            } else {
                lambda
            };
            let distortion = distortion_weight * (ideal - bias.level(level)).powi(2);
            for (path, (remaining, cost)) in path_remaining[..paths]
                .iter_mut()
                .zip(&mut path_cost)
                .enumerate()
            {
                let tail = cost[nonzero];
                *remaining += nonzero;
                let token_cost = if *remaining == 0 {
                    [0.0; 2]
                } else {
                    prices
                        .token_bits_pair(context(*remaining, k, 0), pack_signed(level))
                        .map(|bits| rate * bits)
                };
                *cost = token_cost.map(|token| distortion + token + tail);
                let row = (window_index * K + path) * 2;
                back[row..row + 2].fill((path as u8) << 4);
            }
            continue;
        }
        // Every multi-level list has one zero. Its transition uses a
        // different tail and destination than the nonzeros. Partition once,
        // preserving the order of the nonzero candidates for exact ties.
        let mut zero_index = 0;
        let zero_distortion = distortion_weight * ideal.powi(2);
        let mut nonzeros = [(0u32, 0.0f32, 0u8); 4];
        let mut nz = 0;
        for (candidate, &level) in candidates[..candidate_count].iter().enumerate() {
            if level == 0 {
                zero_index = candidate as u8;
            } else {
                let distortion = distortion_weight * (ideal - bias.level(level)).powi(2);
                nonzeros[nz] = (pack_signed(level), distortion, candidate as u8);
                nz += 1;
            }
        }
        debug_assert_eq!(nz + 1, candidate_count);
        let rate = if current == 0 {
            lambda * restore_penalty
        } else {
            lambda
        };
        // A path's count plus one candidate's nonzero: at most 2K counts.
        let mut count_of = [0usize; 2 * K];
        let mut cost_of = [[f32::INFINITY; 2]; 2 * K];
        let mut choice_of = [[0u8; 2]; 2 * K];
        let (destinations, counts) = beam_slots(path_remaining, paths);
        for (path, (&remaining_after, tail_pair)) in
            path_remaining[..paths].iter().zip(&path_cost).enumerate()
        {
            // The destinations of a zero and of a nonzero level.
            let slots = destinations[path];
            count_of[slots[0]] = remaining_after;
            count_of[slots[1]] = remaining_after + 1;
            let parent = (path as u8) << 4;
            if tail_pair[0].is_finite() {
                let token_cost = if remaining_after == 0 {
                    [0.0; 2]
                } else {
                    prices
                        .token_bits_pair(context(remaining_after, k, 0), 0)
                        .map(|bits| lambda * bits)
                };
                update_rdoq_state_pair(
                    zero_distortion,
                    token_cost,
                    tail_pair[0],
                    parent | zero_index,
                    &mut cost_of[slots[0]],
                    &mut choice_of[slots[0]],
                );
            }
            if tail_pair[1].is_finite() {
                let ctx = context(remaining_after + 1, k, 0);
                let mut cost = cost_of[slots[1]];
                let mut choice = choice_of[slots[1]];
                for &(value, distortion, candidate) in &nonzeros[..nz] {
                    let token_cost = prices.token_bits_pair(ctx, value).map(|bits| rate * bits);
                    update_rdoq_state_pair(
                        distortion,
                        token_cost,
                        tail_pair[1],
                        parent | candidate,
                        &mut cost,
                        &mut choice,
                    );
                }
                cost_of[slots[1]] = cost;
                choice_of[slots[1]] = choice;
            }
        }
        let order = beam_order(&cost_of[..counts]);
        paths = counts.min(K);
        for (path, &slot) in order[..paths].iter().enumerate() {
            path_remaining[path] = count_of[slot];
            path_cost[path] = cost_of[slot];
            let row = (window_index * K + path) * 2;
            back[row..row + 2].copy_from_slice(&choice_of[slot]);
        }
    }

    let initial_prev = |remaining: usize| usize::from(remaining <= size / 16);
    let nzero_ctx = fine_non_zero_context(predicted as u32, block_ctx);
    let mut best = (f32::INFINITY, usize::MAX);
    for (path, (&remaining, cost)) in path_remaining[..paths].iter().zip(&path_cost).enumerate() {
        let tail = cost[initial_prev(remaining)];
        if !tail.is_finite() {
            continue;
        }
        let cost = tail + lambda * prices.token_bits(Token::new(nzero_ctx, remaining as u32));
        if cost < best.0 {
            best = (cost, path);
        }
    }
    if best.1 == usize::MAX {
        return;
    }
    let mut path = best.1;
    let mut prev = initial_prev(path_remaining[path]);
    for window_index in 0..active_len {
        let k = covered_blocks + window_index;
        let idx = scan[k] as usize;
        let choice = back[(window_index * K + path) * 2 + prev];
        let candidate = usize::from(choice & 15);
        // Candidate zero is always the original level, even inside the
        // restore window. Rebuild the list only for an actual change.
        if candidate != 0 {
            let ideal = source[idx] * inv_qm[idx] * q_scaled;
            let (candidates, count) =
                rdoq_candidates(ideal, block[idx], window_index < restore_len);
            debug_assert!(candidate < count);
            block[idx] = candidates[candidate];
        }
        prev = usize::from(block[idx] != 0);
        path = usize::from(choice >> 4);
    }
}

#[allow(clippy::too_many_arguments)]
fn rdoq_block_banded<const FACTORED: bool, const SINGLE_BLOCK: bool>(
    channel_weight: f32,
    window_cap: usize,
    restore_len: usize,
    legacy_limit: bool,
    prices: &FrozenTokenPrices,
    scan: &[u32],
    source: &[f32],
    inv_qm: &[f32],
    q_scaled: f32,
    block: &mut [i32],
    strategy_code: u8,
    c: usize,
    bias: DequantBias,
    predicted: u8,
    cx: usize,
    cy: usize,
    distance: f32,
    qf_hi: bool,
    lambda: f32,
    restore_penalty: f32,
    choices: &mut [u8],
    costs: &mut [[f32; RDOQ_BAND_STRIDE]; 2],
    tail: Option<&mut TrellisTail>,
) {
    const MAX_NZERO_DELTA: usize = RDOQ_MAX_NZERO_DELTA;
    const BAND_STRIDE: usize = RDOQ_BAND_STRIDE;
    debug_assert!(!SINGLE_BLOCK || cx * cy == 1);
    let covered_blocks = if SINGLE_BLOCK { 1 } else { cx * cy };
    let available = block
        .len()
        .checked_sub(covered_blocks)
        .expect("LLF positions fit in the block");
    let window_len = window_cap.min(available);
    // Division avoids overflowing the capacity check. It also proves every
    // window_index * BAND_STRIDE + pair offset below fits in choices.
    assert!(
        window_len <= choices.len() / BAND_STRIDE,
        "RDOQ window exceeds choice storage"
    );
    let search_end = covered_blocks + window_len;
    let base_window_len = (24 * covered_blocks).min(64).min(available);

    let block_ctx = fine_block_context(c, strategy_code, qf_hi);
    let histo_offset = fine_zero_density_contexts_offset(block_ctx);
    let log2_covered_blocks = covered_blocks.trailing_zeros() as usize;
    let context = |remaining: usize, k: usize, prev: usize| -> u32 {
        histo_offset
            + if covered_blocks == 1 {
                zero_density_context_8x8(remaining, k, prev) as u32
            } else {
                zero_density_context(remaining, k, covered_blocks, log2_covered_blocks, prev) as u32
            }
    };

    // The suffix is fixed. Price it twice, once for each possible nonzero state
    // immediately before the suffix.
    let suffix_nzeros = (search_end..block.len())
        .filter(|&k| block[scan[k] as usize] != 0)
        .count();
    let mut suffix_cost = [0.0f32; 2];
    for (initial_prev, target) in suffix_cost.iter_mut().enumerate() {
        let mut remaining = suffix_nzeros;
        let mut prev = initial_prev;
        let mut k = search_end;
        while k < block.len() && remaining != 0 {
            let coef = block[scan[k] as usize];
            *target += lambda
                * prices.token_bits(Token::new(context(remaining, k, prev), pack_signed(coef)));
            prev = usize::from(coef != 0);
            remaining -= usize::from(coef != 0);
            k += 1;
        }
    }

    let max_nzeros = suffix_nzeros + window_len;
    // Keep the old dense-block skip for unchanged presets/windows. Expanded
    // windows store a local count band and can also refine dense suffixes.
    let legacy_stride = (max_nzeros + 1) * 2;
    if legacy_limit
        && (legacy_stride > RDOQ_MAX_STRIDE || window_len * legacy_stride > RDOQ_MAX_CHOICES)
    {
        return;
    }
    let weight = channel_weight
        * if c == 1 {
            1.0
        } else {
            chroma_rdoq_weight(distance)
        };
    // Keep the original window length for the band bounds. The folded
    // rows have exactly one reachable count, zero.
    let mut active_len = window_len;
    if FACTORED && suffix_nzeros == 0 {
        let (len, cost) = fold_trailing_zeros(
            &scan[covered_blocks..search_end],
            block,
            source,
            inv_qm,
            q_scaled,
            weight,
            distance,
            base_window_len,
            restore_len,
        );
        active_len = len;
        suffix_cost = [cost; 2];
    }
    // Only +/- MAX_NZERO_DELTA around the original count is reachable at
    // each row. Store that band rather than every suffix nonzero count.
    let stride = BAND_STRIDE;
    let [next_buf, current_buf] = costs;
    let mut next = &mut next_buf[..stride];
    let mut current_cost = &mut current_buf[..stride];
    next[0] = suffix_cost[0];
    next[1] = suffix_cost[1];
    let mut next_min = suffix_nzeros;
    let mut next_max = suffix_nzeros;
    // Only the active interval of each row can be read. A finite state always
    // writes its choice, and backtracking only follows finite states, so the
    // inactive costs and the choice table do not need a per-block clear.
    //
    // Scratch-index invariant: after p coefficients, their original nonzero
    // count a satisfies 0 <= a <= p. The next destination interval is
    // [suffix + max(a - 6, 0), suffix + min(a + 6, p) + 1], possibly clipped
    // at max_nzeros. Its width is at most 14 pairs = BAND_STRIDE floats.
    // The initial row has one pair; swapping rows preserves this bound.

    let mut original_after_nzeros = 0usize;
    for window_index in (0..active_len).rev() {
        let k = covered_blocks + window_index;
        let idx = scan[k] as usize;
        let ideal = source[idx] * inv_qm[idx] * q_scaled;
        let distortion_weight = weight
            * rdoq_distortion_weight(window_index.min(base_window_len), base_window_len, distance);
        let (candidates, candidate_count) =
            rdoq_candidates(ideal, block[idx], window_index < restore_len);
        // Distortion against the decoder's dequantization of each candidate.
        let mut candidate_distortion = [0.0f32; 5];
        for (d, &level) in candidate_distortion[..candidate_count]
            .iter_mut()
            .zip(candidates.iter())
        {
            *d = distortion_weight * (ideal - bias.level(level)).powi(2);
        }
        let processed_after = window_len - 1 - window_index;
        debug_assert!(original_after_nzeros <= processed_after);
        let min_remaining = suffix_nzeros + original_after_nzeros.saturating_sub(MAX_NZERO_DELTA);
        let max_remaining =
            suffix_nzeros + (original_after_nzeros + MAX_NZERO_DELTA).min(processed_after);
        // A candidate adds either zero or one nonzero. Clear precisely the
        // destination interval, and intersect the source interval with the
        // preceding row before reading it (scratch outside it can be stale).
        let current_min = min_remaining;
        let current_max = (max_remaining + 1).min(max_nzeros);
        debug_assert!(current_min <= current_max);
        debug_assert!(current_max - current_min < BAND_STRIDE / 2);
        debug_assert!(next_max - next_min < BAND_STRIDE / 2);
        if !FACTORED {
            current_cost[..(current_max - current_min + 1) * 2].fill(f32::INFINITY);
            for next_remaining in min_remaining.max(next_min)..=max_remaining.min(next_max) {
                for (candidate_index, &level) in candidates[..candidate_count].iter().enumerate() {
                    let nonzero = usize::from(level != 0);
                    let remaining = next_remaining + nonzero;
                    if remaining > max_nzeros {
                        continue;
                    }
                    let tail = next[(next_remaining - next_min) * 2 + nonzero];
                    if !tail.is_finite() {
                        continue;
                    }
                    let distortion = candidate_distortion[candidate_index];
                    let token_cost = if remaining == 0 {
                        [0.0; 2]
                    } else {
                        let bits =
                            prices.token_bits_pair(context(remaining, k, 0), pack_signed(level));
                        // Restoring a deadzone-zeroed coefficient pays the block's
                        // penalty.
                        let rate = if block[idx] == 0 && level != 0 {
                            lambda * restore_penalty
                        } else {
                            lambda
                        };
                        [rate * bits[0], rate * bits[1]]
                    };
                    let state = (remaining - current_min) * 2;
                    update_rdoq_state_pair(
                        distortion,
                        token_cost,
                        tail,
                        candidate_index as u8,
                        (&mut current_cost[state..state + 2]).try_into().unwrap(),
                        (&mut choices
                            [window_index * stride + state..window_index * stride + state + 2])
                            .try_into()
                            .unwrap(),
                    );
                }
            }
        } else if candidate_count == 1 {
            // The sole level has one predecessor per exact count. Preserve
            // (distortion + token cost) + tail, but skip level selection and
            // zero/nonzero comparisons. Every reachable path has choice
            // zero, so fill the whole row once instead of per-lane stores.
            choices[window_index * stride..(window_index + 1) * stride].fill(0);
            let level = candidates[0];
            let nonzero = usize::from(level != 0);
            let value = pack_signed(level);
            let rate = if block[idx] == 0 && level != 0 {
                lambda * restore_penalty
            } else {
                lambda
            };
            let mut cached_context = u32::MAX;
            let mut local_cost = [0.0; 2];
            // SAFETY: the destination interval spans at most 14 pairs, so
            // this prefix of the BAND_STRIDE-float row is in bounds.
            unsafe { current_cost.get_unchecked_mut(..(current_max - current_min + 1) * 2) }
                .fill(f32::INFINITY);
            for next_remaining in min_remaining.max(next_min)..=max_remaining.min(next_max) {
                let remaining = next_remaining + nonzero;
                if remaining > max_nzeros {
                    continue;
                }
                // SAFETY: next_remaining lies in [next_min, next_max], whose
                // pair offset the row invariant bounds by 13.
                let tail =
                    unsafe { *next.get_unchecked((next_remaining - next_min) * 2 + nonzero) };
                if !tail.is_finite() {
                    continue;
                }
                let ctx = if remaining == 0 {
                    u32::MAX - 1
                } else {
                    context(remaining, k, 0)
                };
                if ctx != cached_context {
                    cached_context = ctx;
                    let token_cost = if remaining == 0 {
                        [0.0; 2]
                    } else {
                        prices.token_bits_pair(ctx, value).map(|bits| rate * bits)
                    };
                    local_cost = token_cost.map(|cost| candidate_distortion[0] + cost);
                }
                let state = (remaining - current_min) * 2;
                for prev in 0..2 {
                    // min maps an unordered cost to the original infinity.
                    let cost = (local_cost[prev] + tail).min(f32::INFINITY);
                    current_cost[state + prev] = cost;
                }
            }
        } else {
            // Nonzero levels share a tail state. Choose their local minimum
            // once per count context, then compare zero/nonzero transitions
            // for each exact count; counts in one bucket cannot be merged.
            let source_min = min_remaining.max(next_min);
            let source_max = max_remaining.min(next_max);
            let unit_pair = candidate_count == 3 && candidates[..3] == [0, -1, 1];
            let zero_candidate = candidates[..candidate_count].iter().position(|&q| q == 0);
            let mut cached_context = u32::MAX;
            let mut local_cost = [[f32::INFINITY; 2]; 5];
            let mut zero_local_cost = [f32::INFINITY; 2];
            let mut nz_cost = [f32::INFINITY; 2];
            let mut nz_before = [f32::INFINITY; 2];
            let mut nz_choice = [u8::MAX; 2];
            for remaining in current_min..=current_max {
                let zero_tail = if zero_candidate.is_some()
                    && remaining >= source_min
                    && remaining <= source_max
                {
                    // SAFETY: the source interval is intersected with
                    // [next_min, next_max]. The row invariant bounds its
                    // pair offset by 13, hence this float offset by 26.
                    unsafe { *next.get_unchecked((remaining - next_min) * 2) }
                } else {
                    f32::INFINITY
                };
                let nz_tail = if remaining > source_min && remaining - 1 <= source_max {
                    // SAFETY: these guards put remaining - 1 in the same
                    // source interval; its second float has offset <= 27.
                    unsafe { *next.get_unchecked((remaining - 1 - next_min) * 2 + 1) }
                } else {
                    f32::INFINITY
                };
                let state = (remaining - current_min) * 2;
                // SAFETY: remaining traverses the destination interval, so
                // its pair offset is <= 13 and state + 2 <= BAND_STRIDE.
                let current_pair: &mut [f32; 2] = unsafe {
                    current_cost
                        .get_unchecked_mut(state..state + 2)
                        .try_into()
                        .unwrap()
                };
                if !zero_tail.is_finite() && !nz_tail.is_finite() {
                    // Every reachable pair below is overwritten. Only an
                    // unreachable pair needs clearing; scratch is reused.
                    *current_pair = [f32::INFINITY; 2];
                    continue;
                }
                let ctx = if remaining == 0 {
                    u32::MAX - 1
                } else {
                    context(remaining, k, 0)
                };
                let row = window_index * stride + state;
                // SAFETY: window_index < window_len and state + 2 <= stride.
                // The capacity check proves row + 2 <= choices.len(), with
                // no overflowing multiplication. This pair is disjoint
                // from current_pair: they borrow separate input arrays.
                let choice_pair: &mut [u8; 2] =
                    unsafe { choices.get_unchecked_mut(row..row + 2).try_into().unwrap() };
                if unit_pair {
                    // A deadzone zero that rounds to zero offers exactly
                    // [0, -1, +1]. Price all three together and compare with
                    // tails attached, preserving the source order -1, +1, 0
                    // even when adding the tail rounds distinct costs equal.
                    if ctx != cached_context {
                        cached_context = ctx;
                        if remaining == 0 {
                            zero_local_cost = [candidate_distortion[0] + 0.0; 2];
                        } else {
                            let rate = lambda * restore_penalty;
                            zero_local_cost = prices
                                .token_bits_pair(ctx, 0)
                                .map(|b| candidate_distortion[0] + lambda * b);
                            local_cost[1] = prices
                                .token_bits_pair(ctx, pack_signed(-1))
                                .map(|b| candidate_distortion[1] + rate * b);
                            local_cost[2] = prices
                                .token_bits_pair(ctx, pack_signed(1))
                                .map(|b| candidate_distortion[2] + rate * b);
                        }
                    }
                    for prev in 0..2 {
                        let minus = (local_cost[1][prev] + nz_tail).min(f32::INFINITY);
                        let plus = local_cost[2][prev] + nz_tail;
                        let zero = zero_local_cost[prev] + zero_tail;
                        let (nz, choice) = if plus < minus { (plus, 2) } else { (minus, 1) };
                        let (cost, pick) = if zero < nz { (zero, 0) } else { (nz, choice) };
                        current_pair[prev] = cost;
                        choice_pair[prev] = pick;
                    }
                    continue;
                }
                if ctx != cached_context {
                    cached_context = ctx;
                    nz_cost = [f32::INFINITY; 2];
                    nz_before = [f32::INFINITY; 2];
                    nz_choice = [u8::MAX; 2];
                    for (candidate_index, ((&level, &distortion), local)) in candidates
                        [..candidate_count]
                        .iter()
                        .zip(&candidate_distortion)
                        .zip(&mut local_cost)
                        .enumerate()
                    {
                        let token_cost = if remaining == 0 {
                            [0.0; 2]
                        } else {
                            let bits = prices.token_bits_pair(ctx, pack_signed(level));
                            let rate = if block[idx] == 0 && level != 0 {
                                lambda * restore_penalty
                            } else {
                                lambda
                            };
                            [rate * bits[0], rate * bits[1]]
                        };
                        for prev in 0..2 {
                            let cost = distortion + token_cost[prev];
                            local[prev] = cost;
                            if level == 0 {
                                // Save the zero pair for this cached context,
                                // avoiding a dynamic local_cost[zero] lookup.
                                zero_local_cost[prev] = cost;
                            } else if cost < nz_cost[prev] {
                                nz_before[prev] = nz_cost[prev];
                                nz_cost[prev] = cost;
                                nz_choice[prev] = candidate_index as u8;
                            }
                        }
                    }
                }
                for prev in 0..2 {
                    // The original source-ascending loop sees nonzero edges before
                    // the zero edge into this destination, regardless of level order.
                    let mut cost = if nz_tail.is_finite() {
                        nz_cost[prev] + nz_tail
                    } else {
                        f32::INFINITY
                    };
                    let mut choice = nz_choice[prev];
                    // Adding a large common tail can round distinct local costs to
                    // the same f32. Recover the earliest original candidate only
                    // when the cheapest earlier candidate can tie the winner.
                    if cost.is_finite() && nz_before[prev] + nz_tail == cost {
                        for (i, (&level, local)) in candidates[..candidate_count]
                            .iter()
                            .zip(&local_cost)
                            .enumerate()
                            .take(choice as usize)
                        {
                            if level != 0 && local[prev] + nz_tail == cost {
                                choice = i as u8;
                                break;
                            }
                        }
                    }
                    if zero_tail.is_finite() {
                        let zero = zero_candidate.unwrap();
                        let zero_cost = zero_local_cost[prev] + zero_tail;
                        if zero_cost < cost {
                            cost = zero_cost;
                            choice = zero as u8;
                        }
                    }
                    current_pair[prev] = cost;
                    if cost.is_finite() {
                        choice_pair[prev] = choice;
                    }
                }
            }
        }
        std::mem::swap(&mut current_cost, &mut next);
        next_min = current_min;
        next_max = current_max;
        original_after_nzeros += usize::from(block[idx] != 0);
    }

    let nzero_ctx = fine_non_zero_context(predicted as u32, block_ctx);
    let mut best_remaining = 0;
    let mut best_cost = f32::INFINITY;
    for remaining in next_min..=next_max {
        let initial_prev = usize::from(remaining <= block.len() / 16);
        let tail = next[(remaining - next_min) * 2 + initial_prev];
        if !tail.is_finite() {
            continue;
        }
        let cost = tail + lambda * prices.token_bits(Token::new(nzero_ctx, remaining as u32));
        if cost < best_cost {
            best_cost = cost;
            best_remaining = remaining;
        }
    }
    if let Some(out) = tail {
        // The row the loop above read: each count's tail at its initial prev.
        let len = next_max - next_min + 1;
        debug_assert!(len <= out.tails.len());
        for (i, slot) in out.tails[..len].iter_mut().enumerate() {
            let remaining = next_min + i;
            *slot = next[i * 2 + usize::from(remaining <= block.len() / 16)];
        }
        out.first = next_min as u16;
        out.len = len as u8;
        out.best = best_remaining as u16;
        // Valid until the caller keys it.
        out.key = 0;
    }

    let mut remaining = best_remaining;
    let mut prev = usize::from(remaining <= block.len() / 16);
    let mut original_remaining = original_after_nzeros;
    for window_index in 0..active_len {
        let k = covered_blocks + window_index;
        let idx = scan[k] as usize;
        original_remaining -= usize::from(block[idx] != 0);
        let row_min = suffix_nzeros + original_remaining.saturating_sub(MAX_NZERO_DELTA);
        let choice = choices[window_index * stride + (remaining - row_min) * 2 + prev] as usize;
        // As in the beam, index 0 always keeps the original level.
        if choice != 0 {
            let ideal = source[idx] * inv_qm[idx] * q_scaled;
            let (candidates, candidate_count) =
                rdoq_candidates(ideal, block[idx], window_index < restore_len);
            debug_assert!(choice < candidate_count);
            block[idx] = candidates[choice];
        }
        let nonzero = usize::from(block[idx] != 0);
        remaining -= nonzero;
        prev = nonzero;
    }
}

const CHROMA_RDOQ_WEIGHT_HQ: f32 = 2.0;
const CHROMA_RDOQ_WEIGHT_D0: f32 = 2.25;
const CHROMA_RDOQ_WEIGHT_D1: f32 = 4.0;

/// Chroma trellis distortion-weight multiplier at `distance`.
#[inline]
pub(crate) fn chroma_rdoq_weight(distance: f32) -> f32 {
    let t = ((distance - CHROMA_RDOQ_WEIGHT_D0) / (CHROMA_RDOQ_WEIGHT_D1 - CHROMA_RDOQ_WEIGHT_D0))
        .clamp(0.0, 1.0);
    CHROMA_RDOQ_WEIGHT_HQ + t * (1.0 - CHROMA_RDOQ_WEIGHT_HQ)
}

#[derive(Default)]
pub(super) struct RdoqScratch {
    // One choice row per scan position, sized for the largest active search.
    pub(super) choices: Box<[u8]>,
    // Only the banded trellis reads these alternating cost rows.
    pub(super) costs: Option<Box<[[f32; RDOQ_BAND_STRIDE]; 2]>>,
}

impl RdoqScratch {
    fn choices(&mut self, len: usize) -> &mut [u8] {
        grow_choices(&mut self.choices, len);
        &mut self.choices[..len]
    }

    fn trellis(&mut self, window_len: usize) -> (&mut [u8], &mut [[f32; RDOQ_BAND_STRIDE]; 2]) {
        let len = window_len * RDOQ_BAND_STRIDE;
        grow_choices(&mut self.choices, len);
        let costs = self
            .costs
            .get_or_insert_with(|| Box::new([[f32::INFINITY; RDOQ_BAND_STRIDE]; 2]));
        (&mut self.choices[..len], costs)
    }
}

fn grow_choices(choices: &mut Box<[u8]>, len: usize) {
    if choices.len() < len {
        *choices = vec![u8::MAX; len].into_boxed_slice();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn paired_updates_keep_the_first_choice_on_ties() {
        let prices = [0.0, -0.0, 1.0, -3.0, f32::INFINITY, f32::NAN];
        for a in prices {
            for b in prices {
                for mut current in [[0.0, -0.0], [1.0, -1.0], [f32::NAN, f32::INFINITY]] {
                    let mut choices = [0x21, 0x12];
                    let mut expected = current;
                    let mut winners = choices;
                    for (i, token) in [a, b].into_iter().enumerate() {
                        let cost = 0.0 + token + 0.0;
                        if cost < current[i] {
                            expected[i] = cost;
                            winners[i] = 0x34;
                        }
                    }
                    super::update_rdoq_state_pair(
                        0.0,
                        [a, b],
                        0.0,
                        0x34,
                        &mut current,
                        &mut choices,
                    );
                    assert_eq!(current.map(f32::to_bits), expected.map(f32::to_bits));
                    assert_eq!(choices, winners);
                }
            }
        }
    }

    #[test]
    fn multi_level_rows_have_exactly_one_zero() {
        for restore in [false, true] {
            for current in [i32::MIN, -9, -2, -1, 0, 1, 2, 9, i32::MAX] {
                for ideal in [-1e10, -3.0, -2.7, -1.0, -0.5, 0.0, 0.5, 1.0, 2.7, 3.0, 1e10] {
                    let (levels, len) = super::rdoq_candidates(ideal, current, restore);
                    assert_eq!(levels[0], current);
                    if len > 1 {
                        assert_eq!(levels[..len].iter().filter(|&&v| v == 0).count(), 1);
                    }
                }
            }
        }
    }

    #[test]
    fn beam_slots_match_first_visit_order() {
        for a in 0..8 {
            for b in 0..8 {
                for c in 0..8 {
                    let counts = [a, b, c];
                    for paths in 1..=3 {
                        // Inactive slots can hold any stale count.
                        if (paths >= 2 && a == b) || (paths == 3 && (a == c || b == c)) {
                            continue;
                        }
                        let (slots, len) = super::beam_slots(counts, paths);
                        let mut seen = Vec::new();
                        for path in 0..paths {
                            for nz in 0..2 {
                                let r = counts[path] + nz;
                                let expected =
                                    seen.iter().position(|&old| old == r).unwrap_or_else(|| {
                                        seen.push(r);
                                        seen.len() - 1
                                    });
                                assert_eq!(slots[path][nz], expected);
                            }
                        }
                        assert_eq!(len, seen.len());
                    }
                }
            }
        }
    }

    #[test]
    fn beam_zero_rows_match_general_costs_and_ties() {
        use crate::ac_context::K_NUM_FINE_AC_CONTEXTS;
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};
        let mut code = build_entropy_code_no_cluster(&[Token::new(0, 0)], 1, &mut Vec::new());
        code.context_map = vec![0; K_NUM_FINE_AC_CONTEXTS];
        let prices = FrozenTokenPrices::new(&code);
        let orders = crate::coeff_order::CoeffOrders::natural();
        let scan = orders.scan_for(0, 1);
        let bias = super::DequantBias::DEFAULT[1];
        for (weight, lambda) in [(0., 0.), (1., 0.), (1., 0.01)] {
            for last in [0, 3, 9, 12, 19, 31] {
                let mut incoming = [0; 64];
                let mut source = [0.; 64];
                for (i, &idx) in scan.iter().enumerate().take(21).skip(1) {
                    source[idx as usize] = if last == 9 {
                        let near = 0.5f32.next_down();
                        [near, -near, 0.5, -0.5, 0.5f32.next_up()][i % 5]
                    } else {
                        [0.0, 0.49, -0.49][i % 3]
                    };
                }
                if last != 0 {
                    let idx = scan[last] as usize;
                    incoming[idx] = 1;
                    source[idx] = 1.;
                }
                macro_rules! run {
                    ($direct:literal) => {{
                        let mut levels = incoming;
                        let mut back = [u8::MAX; 63 * 6];
                        super::rdoq_block_beam::<$direct>(
                            weight,
                            63,
                            20,
                            &prices,
                            scan,
                            &source,
                            &[1.; 64],
                            1.,
                            &mut levels,
                            0,
                            1,
                            bias,
                            32,
                            1,
                            1,
                            2.,
                            false,
                            lambda,
                            1.,
                            &mut back,
                        );
                        (levels, back)
                    }};
                }
                assert_eq!(run!(true), run!(false));
            }
        }
    }

    #[test]
    fn beam_order_matches_stable_ranking() {
        use super::{RDOQ_BEAM_WIDTH as K, beam_order};

        // Cover every ordering of a small alphabet, including ties,
        // signed zero, unreachable counts and rows with room for all paths.
        let values = [f32::INFINITY, 1.0, -0.0, 0.0, -0.5];
        for n in 1..=2 * K {
            let mut costs = [[f32::INFINITY; 2]; 2 * K];
            for mut code in 0..values.len().pow(n as u32) {
                for (i, pair) in costs[..n].iter_mut().enumerate() {
                    pair[i & 1] = values[code % values.len()];
                    code /= values.len();
                }
                let mut slots: [usize; 2 * K] = std::array::from_fn(|i| i);
                if n > K {
                    let key = |i: usize| costs[i][0].min(costs[i][1]);
                    slots[..n].sort_by(|&a, &b| key(a).total_cmp(&key(b)));
                }
                assert_eq!(beam_order(&costs[..n]), slots[..K]);
            }
        }
    }

    #[test]
    fn grouped_zero_tail_preserves_scan_order_and_weight_transition() {
        let scan: Vec<u32> = (0..64).map(|i| i * 13 % 64).collect();
        let source: Vec<_> = (0..64)
            .map(|i| ((i * 37 % 103) as f32 - 51.0) * 0.009)
            .collect();
        let inv_qm = [1.11; 64];
        for distance in [0.5f32, 2.0, 2.0001, 2.75, 4.0] {
            for len in 20..=64 {
                for stop in 20..=len {
                    let mut block = [0; 64];
                    if stop > 20 {
                        block[scan[stop - 1] as usize] = -1;
                    }
                    let mut expected = 0.0f32;
                    for i in (stop..len).rev() {
                        let idx = scan[i] as usize;
                        let ideal = source[idx] * inv_qm[idx] * 1.09;
                        let pos = i.min(24) as f32 / 24.0;
                        let weight =
                            0.83 * (1.0 + (distance - 2.0).clamp(0.0, 1.0) * (1.0 - pos).powi(2));
                        expected += weight * ideal.powi(2);
                    }
                    let (n, cost) = super::fold_trailing_zeros(
                        &scan[..len],
                        &block,
                        &source,
                        &inv_qm,
                        1.09,
                        0.83,
                        distance,
                        24,
                        20,
                    );
                    assert_eq!((n, cost.to_bits()), (stop, expected.to_bits()));
                }
            }
        }
    }

    #[test]
    fn folded_trailing_zeros_match_full_trellis() {
        use crate::dc_group_data::{STRATEGY_CODE_LUT, STRATEGY_DCT, STRATEGY_DCT16X8};
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};

        let tokens = [Token::new(0, 0), Token::new(0, 1), Token::new(0, 2)];
        let mut code = build_entropy_code_no_cluster(&tokens, 1, &mut Vec::new());
        code.context_map = vec![0; crate::ac_context::K_NUM_FINE_AC_CONTEXTS];
        let prices = FrozenTokenPrices::new(&code);
        let orders = crate::coeff_order::CoeffOrders::natural();
        for (raw, cx) in [(STRATEGY_DCT, 1), (STRATEGY_DCT16X8, 2)] {
            let strategy = STRATEGY_CODE_LUT[raw as usize];
            let scan = orders.scan_for(strategy, 2);
            let size = 64 * cx;
            let (cap, restore) = super::rdoq_window_len(cx);
            let source: Vec<_> = (0..size)
                .map(|i| ((i * 37 % 103) as f32 - 51.0) * 0.009)
                .collect();
            let inv_qm = vec![1.11; size];
            // Include the restore boundary, a partial zero run, and a
            // nonzero outside a shortened window that must charge tokens.
            for (window, last) in [
                (cap, 0),
                (cap, cx + restore),
                (cap, size - 2),
                (cap / 2, size - 1),
                (cap, size - 1),
            ] {
                let run = |factored: bool| {
                    let refine = if !factored {
                        super::rdoq_block_banded::<false, false>
                    } else if cx == 1 {
                        super::rdoq_block_banded::<true, true>
                    } else {
                        super::rdoq_block_banded::<true, false>
                    };
                    let mut block = vec![0; size];
                    block[scan[last] as usize] = -1;
                    // Drive the band past its zero lower bound and include
                    // both forced zeros and multi-level transitions.
                    if window == cap && last == size - 1 {
                        for &index in scan[cx..last].iter().step_by(3) {
                            block[index as usize] = 2;
                        }
                    }
                    let mut choices = vec![u8::MAX; cap * super::RDOQ_BAND_STRIDE];
                    let mut costs = [[f32::NAN; super::RDOQ_BAND_STRIDE]; 2];
                    let mut tail = super::TrellisTail::default();
                    refine(
                        0.83,
                        window,
                        restore,
                        false,
                        &prices,
                        scan,
                        &source,
                        &inv_qm,
                        1.09,
                        &mut block,
                        strategy,
                        2,
                        super::DequantBias::DEFAULT[2],
                        32,
                        cx,
                        1,
                        2.8,
                        false,
                        0.017,
                        2.0,
                        &mut choices,
                        &mut costs,
                        Some(&mut tail),
                    );
                    (
                        block,
                        tail.first,
                        tail.len,
                        tail.best,
                        tail.tails.map(f32::to_bits),
                    )
                };
                assert_eq!(run(true), run(false), "shape {cx}x1, last {last}");
            }
        }
    }

    #[test]
    fn unit_levels_break_ties_after_adding_the_suffix() {
        use crate::dc_group_data::{STRATEGY_CODE_LUT, STRATEGY_DCT};
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};

        let tokens = [Token::new(0, 0), Token::new(0, 1), Token::new(0, 2)];
        let mut code = build_entropy_code_no_cluster(&tokens, 1, &mut Vec::new());
        code.context_map = vec![0; crate::ac_context::K_NUM_FINE_AC_CONTEXTS];
        let prices = FrozenTokenPrices::new(&code);
        let orders = crate::coeff_order::CoeffOrders::natural();
        let strategy = STRATEGY_CODE_LUT[STRATEGY_DCT as usize];
        let scan = orders.scan_for(strategy, 1);
        // +1 is locally cheaper. A sufficiently costly forced zero makes
        // both totals round to the same float, so the earlier -1 must win.
        for (suffix, expected) in [(0.0, 2), (100_000.0, 1)] {
            let mut source = [0.0; 64];
            source[scan[1] as usize] = 0.2;
            source[scan[2] as usize] = suffix;
            for refine in [
                super::rdoq_block_banded::<false, false>,
                super::rdoq_block_banded::<true, true>,
            ] {
                let mut choices = [u8::MAX; 2 * super::RDOQ_BAND_STRIDE];
                refine(
                    1.0,
                    2,
                    1,
                    false,
                    &prices,
                    scan,
                    &source,
                    &[1.0; 64],
                    1.0,
                    &mut [0; 64],
                    strategy,
                    1,
                    super::DequantBias::DEFAULT[1],
                    32,
                    1,
                    1,
                    2.0,
                    false,
                    0.0,
                    1.0,
                    &mut choices,
                    &mut [[f32::NAN; super::RDOQ_BAND_STRIDE]; 2],
                    None,
                );
                // At count one, both predecessor flags have the same tie.
                assert_eq!(&choices[2..4], &[expected; 2]);
            }
        }
    }

    #[test]
    fn greedy_unit_levels_keep_scan_order_and_ties() {
        use crate::ac_context::K_NUM_FINE_AC_CONTEXTS;
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};

        let mut code = build_entropy_code_no_cluster(&[Token::new(0, 0)], 1, &mut Vec::new());
        code.context_map = vec![0; K_NUM_FINE_AC_CONTEXTS];
        let prices = FrozenTokenPrices::new(&code);
        let orders = crate::coeff_order::CoeffOrders::natural();
        let scan = orders.scan_for(0, 1);
        let bias = super::DequantBias::DEFAULT[1];
        for sign in [-1, 1] {
            let mut source = [0.; 64];
            let mut incoming = [0; 64];
            let [first, second, last, trailing] = std::array::from_fn(|i| scan[i + 1] as usize);
            incoming[first] = sign;
            incoming[last] = -sign;
            source[first] = 1.49 * sign as f32;
            source[second] = -0.49 * sign as f32;
            source[last] = -(sign as f32);
            source[trailing] = 0.49;
            for weight in [0., 1.] {
                let mut block = incoming;
                let count = super::rdoq_block_greedy(
                    weight, 63, 20, &prices, scan, &source, &[1.; 64], 1., &mut block, 0, 1, bias,
                    32, 1, 1, 2., false, 0., 1.,
                );
                let mut expected = incoming;
                // At zero weight every candidate ties. Otherwise the first
                // moves to magnitude two and the interior zero is restored.
                // The trailing zero is never eligible for restoration.
                if weight != 0. {
                    expected[first] = 2 * sign;
                    expected[second] = -sign;
                }
                assert_eq!(block, expected);
                assert_eq!(count, super::super::num_nonzero_except_llf(&expected, 1, 1));
            }
        }
    }

    #[test]
    fn greedy_first_coefficient_prices_its_candidate_count_predecessor() {
        use crate::ac_context::{
            K_NUM_FINE_AC_CONTEXTS, fine_block_context, fine_zero_density_contexts_offset,
            zero_density_context, zero_density_context_8x8,
        };
        use crate::dc_group_data::{STRATEGY_CODE_LUT, STRATEGY_DCT, STRATEGY_DCT16X8};
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};

        let orders = crate::coeff_order::CoeffOrders::natural();
        for (raw, cx) in [(STRATEGY_DCT, 1), (STRATEGY_DCT16X8, 2)] {
            let size = cx * 64;
            let threshold = size / 16;
            let strategy = STRATEGY_CODE_LUT[raw as usize];
            let scan = orders.scan_for(strategy, 1);
            let block_ctx = fine_block_context(1, strategy, false);
            let offset = fine_zero_density_contexts_offset(block_ctx);
            let context = |remaining, prev| {
                offset
                    + if cx == 1 {
                        zero_density_context_8x8(remaining, cx, prev) as u32
                    } else {
                        zero_density_context(remaining, cx, cx, cx.trailing_zeros() as usize, prev)
                            as u32
                    }
            };
            let tokens = [Token::new(0, 0), Token::new(1, 0)];
            let mut code = build_entropy_code_no_cluster(&tokens, 2, &mut Vec::new());
            // Keep/count tokens cost 15 bits. Only the first zero's true
            // predecessor context costs one: dropping takes count 5 -> 4
            // (or 9 -> 8 for the rectangle), changing its initial flag.
            for prefix in &mut code.prefix_codes {
                prefix.depths.fill(15);
                prefix.single_symbol = false;
            }
            code.prefix_codes[1].depths[0] = 1;
            code.context_map = vec![0; K_NUM_FINE_AC_CONTEXTS];
            code.context_map[context(threshold, 1) as usize] = 1;
            let prices = FrozenTokenPrices::new(&code);
            assert_eq!(prices.token_bits(Token::new(context(threshold, 0), 0)), 15.);
            assert_eq!(prices.token_bits(Token::new(context(threshold, 1), 0)), 1.);
            for sign in [-1, 1] {
                let mut source = vec![0.; size];
                let mut block = vec![0; size];
                let first = scan[cx] as usize;
                source[first] = sign as f32 * 0.6;
                block[first] = sign;
                for &raw in &scan[cx + 1..cx + 1 + threshold] {
                    source[raw as usize] = 3.;
                    block[raw as usize] = 3;
                }
                let mut expected = block.clone();
                expected[first] = 0;
                // Search only the first coefficient; suffix levels stay fixed.
                super::rdoq_block_greedy(
                    1.,
                    1,
                    1,
                    &prices,
                    scan,
                    &source,
                    &vec![1.; size],
                    1.,
                    &mut block,
                    strategy,
                    1,
                    super::DequantBias::DEFAULT[1],
                    32,
                    cx,
                    1,
                    2.,
                    false,
                    0.03,
                    1.,
                );
                assert_eq!(block, expected, "shape {cx}x1, sign {sign}");
            }
        }
    }

    #[test]
    fn rdoq_scratch_index_model_is_bounded() {
        let delta = super::RDOQ_MAX_NZERO_DELTA;
        let stride = super::RDOQ_BAND_STRIDE;
        let window = super::RDOQ_MAX_CHOICES / stride;
        // Exhaust every (processed, original nonzeros, last original level)
        // combination up to the largest window admitted by the entry check.
        // A second suffix tests arithmetic at the i32 slice-length limit.
        for suffix in [0, isize::MAX as usize / size_of::<i32>() - window] {
            for processed in 0..window {
                for original in 0..=processed {
                    let min = suffix + original.saturating_sub(delta);
                    let max = suffix + (original + delta).min(processed);
                    let current_max = (max + 1).min(suffix + window);
                    assert!(current_max >= min);
                    assert!(current_max - min < stride / 2);
                    for last in 0..=1 {
                        let (next_min, next_max) = if processed == 0 {
                            if last != 0 {
                                continue;
                            }
                            (suffix, suffix)
                        } else {
                            let Some(previous) = original.checked_sub(last) else {
                                continue;
                            };
                            if previous >= processed {
                                continue;
                            }
                            (
                                suffix + previous.saturating_sub(delta),
                                suffix + (previous + delta).min(processed - 1) + 1,
                            )
                        };
                        assert!(next_max - next_min < stride / 2);
                        let source_min = min.max(next_min);
                        let source_max = max.min(next_max);
                        for remaining in min..=current_max {
                            if remaining >= source_min && remaining <= source_max {
                                assert!((remaining - next_min) * 2 < stride);
                            }
                            if remaining > source_min && remaining - 1 <= source_max {
                                assert!((remaining - 1 - next_min) * 2 + 1 < stride);
                            }
                            let state = (remaining - min) * 2;
                            assert!(state + 2 <= stride);
                            let row = (window - 1 - processed) * stride + state;
                            assert!(row + 2 <= super::RDOQ_MAX_CHOICES);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rdoq_scratch_memory_safety() {
        use crate::dc_group_data::{STRATEGY_CODE_LUT, STRATEGY_DCT, STRATEGY_DCT16X8};
        use crate::entropy::{FrozenTokenPrices, Token, build_entropy_code_no_cluster};
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let tokens = [Token::new(0, 0), Token::new(0, 1), Token::new(0, 2)];
        let mut code = build_entropy_code_no_cluster(&tokens, 1, &mut Vec::new());
        code.context_map = vec![0; crate::ac_context::K_NUM_FINE_AC_CONTEXTS];
        let prices = FrozenTokenPrices::new(&code);
        let orders = crate::coeff_order::CoeffOrders::natural();
        let run = |cap: usize, cx: usize, source: &[f32], scan: &[u32], block: &mut [i32]| {
            let mut choices = super::heap_array::<_, { super::RDOQ_MAX_CHOICES }>(0xA5);
            let mut costs = Box::new([[f32::NAN; super::RDOQ_BAND_STRIDE]; 2]);
            let inv_qm = vec![1.; block.len()];
            let refine = if cx == 1 {
                super::rdoq_block_banded::<true, true>
            } else {
                super::rdoq_block_banded::<true, false>
            };
            let raw = if cx == 1 {
                STRATEGY_DCT
            } else {
                STRATEGY_DCT16X8
            };
            refine(
                1.,
                cap,
                20,
                false,
                &prices,
                scan,
                source,
                &inv_qm,
                1.,
                block,
                STRATEGY_CODE_LUT[raw as usize],
                1,
                super::DequantBias::DEFAULT[1],
                32,
                cx,
                1,
                2.,
                false,
                0.1,
                2.,
                choices.as_mut_slice(),
                &mut costs,
                None,
            );
        };
        // Small enough for Miri, but spans both row kernels, the full
        // fourteen-state band, finite/unreachable paths and fixed suffixes.
        for (raw, cx) in [(STRATEGY_DCT, 1), (STRATEGY_DCT16X8, 2)] {
            let scan = orders.scan_for(STRATEGY_CODE_LUT[raw as usize], 1);
            for dense in [false, true] {
                let source: Vec<f32> = (0..cx * 64)
                    .map(|i| if dense && i % 3 != 0 { 1.25 } else { 0. })
                    .collect();
                let initial: Vec<i32> = source.iter().map(|v| v.round() as i32).collect();
                for cap in [0, 1, 20, usize::MAX] {
                    run(cap, cx, &source, scan, &mut initial.clone());
                }
            }
        }
        // Reject malformed dimensions and oversized tables before any
        // unchecked access, including a cap that would overflow addition.
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                run(usize::MAX, 2, &[], &[], &mut [0]);
            }))
            .is_err()
        );
        let too_long = super::RDOQ_MAX_CHOICES / super::RDOQ_BAND_STRIDE + 2;
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                run(usize::MAX, 1, &[], &[], &mut vec![0; too_long]);
            }))
            .is_err()
        );
        // A non-finite search need not select a predecessor. Even finite
        // inputs can overflow every cost, so backtracking remains checked.
        for value in [f32::NAN, f32::MAX] {
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    let scan = orders.scan_for(STRATEGY_CODE_LUT[STRATEGY_DCT as usize], 1);
                    run(20, 1, &[value; 64], scan, &mut [0; 64]);
                }))
                .is_err()
            );
        }
    }

    #[test]
    fn few_colors_counts_distinct_source_colors() {
        use crate::image::Image3F;
        let mut xyb = Image3F::new(16, 8);
        // Left 8x8: two flat halves (2 colors). Right 8x8: a ramp.
        for c in 0..3 {
            for y in 0..8 {
                let row = xyb.plane_row_mut(c, y);
                for x in 0..8 {
                    row[x] = if x < 4 { 0.1 } else { 0.5 };
                    row[8 + x] = (y * 8 + x) as f32 * 0.01;
                }
            }
        }
        // Room for the table a limit of 64 colors builds (2 × 65 → 256
        // slots), so every call below reuses the storage.
        let mut seen = vec![u64::MAX; 256];
        let storage = seen.as_ptr();
        assert!(super::few_colors(&xyb, 0, 0, 8, 8, 24, &mut seen));
        assert!(super::few_colors(&xyb, 0, 0, 8, 8, 2, &mut seen));
        assert!(!super::few_colors(&xyb, 0, 0, 8, 8, 1, &mut seen));
        assert!(!super::few_colors(&xyb, 8, 0, 16, 8, 24, &mut seen));
        assert!(super::few_colors(&xyb, 8, 0, 16, 8, 64, &mut seen));
        assert!(!super::few_colors(&xyb, 0, 0, 8, 8, 0, &mut seen));
        assert!(super::few_colors(&xyb, 0, 0, 0, 0, 0, &mut seen));
        assert!(seen.is_empty());
        assert_eq!(seen.as_ptr(), storage, "color storage should be reused");
    }
}
