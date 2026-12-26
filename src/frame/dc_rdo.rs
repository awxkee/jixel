/*
 * // Copyright (c) Radzivon Bartoshyk 10/2026. All rights reserved.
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
//! Predictor-aware chroma DC rounding on the existing quantization lattice.

#![forbid(unsafe_code)]

use super::dc_tokens::{
    DC_PREDICTOR_WEIGHTED, DcPlanePrice, DcPredictorChoice, K_GRAD_RANGE_MAX, K_GRAD_RANGE_MID,
    K_GRAD_RANGE_MIN, choose_dc_predictors_from_counts, collect_dc_tokens_with_gradient,
};
use super::quantization::DistanceParams;
use crate::coder_scratch::DcPredictorScratch;
use crate::color_correlation::{CflFrame, dc_cfl_factor, dc_cfl_factor_x};
use crate::dc_group_data::DcGroupData;
use crate::dc_ops::BdcCompensation;
use crate::dct::fmla;
use crate::encoding_context::EncodingContext;
use crate::entropy::{ALPHABET_SIZE, Token, f_log2, pack_signed, uint_encode};
use crate::quant_weights::INV_DC_QUANT;
use crate::static_entropy_codes::{K_GRADIENT_CONTEXT_LUT, K_NUM_DC_CONTEXTS};
use crate::util::{EncodeError, try_vec};
use crate::weighted_predictor::{WpParams, WpPrediction, WpState, WpUpdate};

/// Rate penalty in squared DC-step units per bit, ramped linearly between
/// the two distances.
static DC_RDO_LAMBDA: [f32; 2] = [0.04, 0.15];
static DC_RDO_LAMBDA_DISTANCE: [f32; 2] = [1.0, 2.0];
/// X rounds toward its prediction more readily than B.
const DC_RDO_X_LAMBDA_SCALE: f32 = 1.5;
/// Luma is rounded under the written tree only (`refine_dc_rounding_learned`;
/// it has no slack under the static prices) and more cautiously than chroma.
const DC_RDO_LUMA_LAMBDA_SCALE: f32 = 0.5;
/// Bound the error of a newly chosen level, retaining larger incumbent errors.
const DC_RDO_MAX_ERROR: f32 = 1.0;
/// Require enough estimated payload gain to absorb small coding-model changes.
const DC_RDO_MIN_GAIN_BITS: f64 = 8.0;

struct Prices {
    bits: Vec<[f32; ALPHABET_SIZE]>,
}

impl Prices {
    fn new(
        groups: &[DcGroupData],
        scratch: &mut DcPredictorScratch,
        pool: &crate::thread_pool::ThreadPool,
    ) -> Result<(Self, DcPredictorChoice, [DcPlanePrice; 2]), EncodeError> {
        // Keep per-channel counts for both predictors while choosing the
        // frame's predictor from their pooled counts. Groups are tokenized
        // independently and their counts summed, so token streams are
        // dropped per group instead of retaining the entire frame.
        struct GroupCounts {
            /// Per predictor and context, as `DcPredictorScratch` keeps them.
            pooled: Vec<[u32; ALPHABET_SIZE]>,
            extra: Vec<u64>,
            /// Per predictor, channel and context.
            counts: Vec<[u32; ALPHABET_SIZE]>,
            raw_bits: [u64; 3],
        }
        let per_group = pool.map(groups.len(), |g| {
            let dc = &groups[g];
            let mut group = GroupCounts {
                pooled: vec![[0u32; ALPHABET_SIZE]; 2 * K_NUM_DC_CONTEXTS],
                extra: vec![0u64; 2 * K_NUM_DC_CONTEXTS],
                counts: vec![[0u32; ALPHABET_SIZE]; 6 * K_NUM_DC_CONTEXTS],
                raw_bits: [0u64; 3],
            };
            let (wp, grad) = collect_dc_tokens_with_gradient(
                dc,
                &DC_PREDICTOR_WEIGHTED,
                &mut Vec::new(),
                false,
                true,
                WpParams::DEFAULT,
            );
            let mut offset = 0;
            for (mchan, c) in [1, 0, 2].into_iter().enumerate() {
                let end = offset + dc.quant_dc.plane(c).as_slice().len();
                for (candidate, tokens) in [&wp[offset..end], &grad[offset..end]]
                    .into_iter()
                    .enumerate()
                {
                    for token in tokens {
                        let context = token.context as usize;
                        let (symbol, extra, _) = uint_encode(token.value);
                        let slot = candidate * K_NUM_DC_CONTEXTS + context;
                        group.pooled[slot][symbol as usize] += 1;
                        group.extra[slot] += u64::from(extra);
                        if candidate == 0 {
                            group.raw_bits[mchan] += u64::from(extra);
                        }
                        group.counts[(candidate * 3 + mchan) * K_NUM_DC_CONTEXTS + context]
                            [symbol as usize] += 1;
                    }
                }
                offset = end;
            }
            group
        });
        let mut counts = try_vec![[0u32; ALPHABET_SIZE]; 6 * K_NUM_DC_CONTEXTS]?;
        scratch.counts.as_flattened_mut().fill(0);
        scratch.extra.fill(0);
        let mut raw_bits = [0u64; 3];
        for group in &per_group {
            for (sum, &count) in scratch
                .counts
                .as_flattened_mut()
                .iter_mut()
                .zip(group.pooled.as_flattened())
            {
                *sum += count;
            }
            for (sum, &extra) in scratch.extra.iter_mut().zip(&group.extra) {
                *sum += extra;
            }
            for (sum, &count) in counts
                .as_flattened_mut()
                .iter_mut()
                .zip(group.counts.as_flattened())
            {
                *sum += count;
            }
            for (sum, &bits) in raw_bits.iter_mut().zip(&group.raw_bits) {
                *sum += bits;
            }
        }
        let predictors = choose_dc_predictors_from_counts(scratch);
        let mut bits = try_vec![[0.0; ALPHABET_SIZE]; 3 * K_NUM_DC_CONTEXTS]?;
        for (slot, bits) in bits.iter_mut().enumerate() {
            let context = slot % K_NUM_DC_CONTEXTS;
            let candidate = usize::from(predictors[context]);
            let counts = &counts[candidate * 3 * K_NUM_DC_CONTEXTS + slot];
            // A half-count keeps newly visited contexts and symbols finite.
            let total =
                counts.iter().map(|&n| f64::from(n)).sum::<f64>() + 0.5 * ALPHABET_SIZE as f64;
            for (&count, bits) in counts.iter().zip(bits) {
                *bits = f_log2(total / (f64::from(count) + 0.5)) as f32;
            }
        }
        // The pooled baseline prices use the same weighted tokens. Retain
        // these small histograms instead of walking both chroma planes again.
        let base_prices = std::array::from_fn(|i| {
            let mchan = i + 1;
            DcPlanePrice {
                counts: counts[mchan * K_NUM_DC_CONTEXTS..(mchan + 1) * K_NUM_DC_CONTEXTS].to_vec(),
                raw_bits: raw_bits[mchan],
            }
        });
        Ok((Self { bits }, predictors, base_prices))
    }
}

/// Prices are frozen before changing the planes. Final tree learning and
/// entropy coding still run on the chosen levels, including any predictor
/// flips. The frozen static contexts are only a quantization rate estimate.
pub(super) fn refine_dc_rounding(
    groups: &mut [DcGroupData],
    distp: &DistanceParams,
    ytob_dc: i32,
    cfl: CflFrame,
    compensate_b: bool,
    scratch: &mut DcPredictorScratch,
    pool: &crate::thread_pool::ThreadPool,
) -> Result<(), EncodeError> {
    if groups
        .iter()
        .any(|dc| dc.source_dc_y.is_none() || dc.source_dc_x.is_none() || dc.source_dc_b.is_none())
    {
        return Ok(());
    }
    let (prices, predictors, base_prices) = Prices::new(groups, scratch, pool)?;
    let inv: [f32; 3] =
        std::array::from_fn(|c| INV_DC_QUANT[c] * distp.scale_dc / distp.dc_step[c]);
    let factors = [
        dc_cfl_factor_x(distp.dc_step, cfl.base_x),
        0.0,
        dc_cfl_factor(distp.dc_step, ytob_dc, cfl),
    ];
    let compensation = BdcCompensation::new(distp);
    let [d0, d1] = DC_RDO_LAMBDA_DISTANCE;
    let t = ((distp.distance - d0) / (d1 - d0)).clamp(0.0, 1.0);
    let lambda = DC_RDO_LAMBDA[0] + (DC_RDO_LAMBDA[1] - DC_RDO_LAMBDA[0]) * t;
    // Preserve luma: changing it also changes both chroma reconstruction
    // targets. The chroma planes are independent under the final Y and each
    // group starts its own predictor state, so every plane of every group is
    // refined as its own job; each plane is then accepted as a whole from
    // its jobs' prices and errors, summed in group order.
    let channels = [
        (1usize, 0usize, lambda * DC_RDO_X_LAMBDA_SCALE),
        (2, 2, lambda),
    ];
    let group_sizes: Vec<usize> = groups
        .iter()
        .map(|dc| dc.quant_dc.plane(0).as_slice().len())
        .collect();
    let total: usize = group_sizes.iter().sum();
    let mut previous = try_vec![0i16; 2 * total]?;
    let mut targets = try_vec![0.0f32; 2 * total]?;
    let mut base_error = [0.0f64; 2];
    for (ci, &(_, c, _)) in channels.iter().enumerate() {
        let mut offset = ci * total;
        for (dc, &len) in groups.iter().zip(&group_sizes) {
            let previous = &mut previous[offset..offset + len];
            let targets = &mut targets[offset..offset + len];
            offset += len;
            previous.copy_from_slice(dc.quant_dc.plane(c).as_slice());
            let source = match c {
                0 => dc.source_dc_x.as_ref().unwrap(),
                1 => dc.source_dc_y.as_ref().unwrap(),
                _ => dc.source_dc_b.as_ref().unwrap(),
            };
            for (((target, &source), &yq), &sy) in targets
                .iter_mut()
                .zip(source.as_slice())
                .zip(dc.quant_dc.plane(1).as_slice())
                .zip(dc.source_dc_y.as_ref().unwrap().as_slice())
            {
                *target = fmla(source, inv[c], -f32::from(yq) * factors[c]);
                if c == 2 && compensate_b {
                    *target = compensation.adjust(*target, sy, yq);
                }
            }
            base_error[ci] += targets
                .iter()
                .zip(previous.iter())
                .map(|(&t, &q)| f64::from(t - f32::from(q)).powi(2))
                .sum::<f64>();
        }
    }
    struct Job<'a> {
        levels: &'a mut [i16],
        targets: &'a [f32],
        w: usize,
        h: usize,
        mchan: usize,
        lambda: f32,
        price: DcPlanePrice,
    }
    let mut jobs = Vec::with_capacity(2 * groups.len());
    let mut offset = 0;
    for (dc, &len) in groups.iter_mut().zip(&group_sizes) {
        let (w, h) = (dc.quant_dc.xsize(), dc.quant_dc.ysize());
        let [x_plane, _, b_plane] = dc.quant_dc.all_planes_mut();
        for (ci, (plane, &(mchan, _, lambda))) in
            [x_plane, b_plane].into_iter().zip(&channels).enumerate()
        {
            let start = ci * total + offset;
            jobs.push(Job {
                levels: plane.as_mut_slice(),
                targets: &targets[start..start + len],
                w,
                h,
                mchan,
                lambda,
                price: DcPlanePrice::default(),
            });
        }
        offset += len;
    }
    pool.for_each_mut(&mut jobs, |_, job| {
        let Job {
            levels,
            targets,
            w,
            h,
            mchan,
            lambda,
            price,
        } = job;
        refine_channel_with_scratch(
            levels,
            targets,
            *w,
            *h,
            *mchan,
            &predictors,
            &prices,
            *lambda,
            &mut RoundingScratch::new(),
            |_, weighted| price.add_token(weighted),
        );
    });
    let mut candidate_price = DcPlanePrice::default();
    for (ci, (&(_, _, lambda), base_price)) in channels.iter().zip(base_prices).enumerate() {
        candidate_price.clear();
        let mut candidate_error = 0.0f64;
        for job in jobs.iter().skip(ci).step_by(2) {
            candidate_price.merge(&job.price);
            candidate_error += job
                .targets
                .iter()
                .zip(job.levels.iter())
                .map(|(&t, &q)| f64::from(t - f32::from(q)).powi(2))
                .sum::<f64>();
        }
        // Local choices change later predictions. Reprice the complete plane
        // with pooled histograms before keeping any of its changes, including
        // its distortion under the same source targets and quantization step.
        let (base_bits, candidate_bits) = (base_price.bits(), candidate_price.bits());
        let lambda = f64::from(lambda);
        if candidate_bits + DC_RDO_MIN_GAIN_BITS >= base_bits
            || candidate_error + lambda * candidate_bits >= base_error[ci] + lambda * base_bits
        {
            let mut offset = ci * total;
            for job in jobs.iter_mut().skip(ci).step_by(2) {
                let len = job.levels.len();
                job.levels.copy_from_slice(&previous[offset..offset + len]);
                offset += len;
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn dc_rounding_bounds<const NATIVE_ROUND: bool>(target: f32) -> [i64; 2] {
    if NATIVE_ROUND {
        [target.floor() as i64, target.ceil() as i64]
    } else {
        dc_bounds_from_truncation(target)
    }
}

#[inline]
fn dc_bounds_from_truncation(target: f32) -> [i64; 2] {
    // Every candidate is clamped to i16 below. Clamp before converting so a
    // single i32 truncation suffices, including targets outside the DC range.
    // Baseline x86 can do this without floorf/ceilf or SSE4.1.
    let bounded = target.clamp(f32::from(i16::MIN), f32::from(i16::MAX));
    let truncated = bounded as i32;
    let back = truncated as f32;
    [
        i64::from(truncated - i32::from(bounded < back)),
        i64::from(truncated + i32::from(bounded > back)),
    ]
}

/// Full predictor state is needed only for the last two trellis columns.
#[derive(Clone, Copy)]
struct TrellisNode {
    level: i16,
    back: u16,
    cost: f32,
    update: WpUpdate,
}

/// Older columns keep the chosen level and predecessor for traceback, and
/// the winning transition's model values and predictor record, so the row
/// commits without predicting its chosen path again.
#[derive(Clone, Copy)]
struct TrellisStep {
    level: i16,
    back: u16,
    context: u32,
    bits: f32,
    prediction: i64,
    weighted: i64,
    update: WpUpdate,
}

/// One surviving path's prediction into the current block.
#[derive(Clone, Copy)]
struct TrellisPrediction {
    prediction: i64,
    weighted: i64,
    context: u32,
    wp: WpPrediction,
    path_cost: f32,
}

struct RoundingScratch {
    wp: WpState,
    base: Vec<[u32; 4]>,
    older: Vec<TrellisNode>,
    previous: Vec<TrellisNode>,
    column: Vec<TrellisNode>,
    history: Vec<TrellisStep>,
    starts: Vec<usize>,
    path: Vec<usize>,
    predictions: Vec<TrellisPrediction>,
}

impl RoundingScratch {
    fn new() -> Self {
        Self {
            wp: WpState::new(0),
            base: Vec::new(),
            older: Vec::new(),
            previous: Vec::new(),
            column: Vec::new(),
            history: Vec::new(),
            starts: Vec::new(),
            path: Vec::new(),
            predictions: Vec::new(),
        }
    }
}

/// Trace the cheapest finished path of a row back through `history`, writing
/// its levels and leaving each column's step index in `path`.
fn trace_row(
    levels: &mut [i16],
    previous: &[TrellisNode],
    history: &[TrellisStep],
    starts: &[usize],
    path: &mut Vec<usize>,
) {
    let w = starts.len();
    path.clear();
    path.resize(w, 0);
    let mut best = previous
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.cost.total_cmp(&b.cost))
        .unwrap()
        .0;
    for ((level, path_index), &start) in levels[..w].iter_mut().zip(path).zip(starts).rev() {
        let index = start + best;
        let step = &history[index];
        *level = step.level;
        *path_index = index;
        best = usize::from(step.back);
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn refine_channel(
    levels: &mut [i16],
    targets: &[f32],
    w: usize,
    h: usize,
    mchan: usize,
    predictors: &DcPredictorChoice,
    prices: &Prices,
    lambda: f32,
    mut emit: impl FnMut(Token),
) {
    refine_channel_with_scratch(
        levels,
        targets,
        w,
        h,
        mchan,
        predictors,
        prices,
        lambda,
        &mut RoundingScratch::new(),
        |selected, _| emit(selected),
    );
}

/// Row-wise Viterbi over each block's candidate levels: its level, the
/// target's floor and ceiling, its neighbors and the prediction, within
/// `DC_RDO_MAX_ERROR` of the target. A block's choice is the west neighbor
/// and weighted-predictor history of the next block's prediction, so every
/// survivor carries the predictor record its path wrote and each transition
/// is priced under its own path. Rows below see the finished row.
#[allow(clippy::too_many_arguments)]
fn refine_channel_with_scratch(
    levels: &mut [i16],
    targets: &[f32],
    w: usize,
    h: usize,
    mchan: usize,
    predictors: &DcPredictorChoice,
    prices: &Prices,
    lambda: f32,
    scratch: &mut RoundingScratch,
    mut emit: impl FnMut(Token, Token),
) {
    const NATIVE_ROUND: bool =
        !cfg!(any(target_arch = "x86", target_arch = "x86_64")) || cfg!(target_feature = "sse4.1");
    if w == 0 || h == 0 {
        return;
    }
    let RoundingScratch {
        wp,
        base,
        older,
        previous,
        column,
        history,
        starts,
        path,
        predictions,
    } = scratch;
    wp.reset(w, WpParams::DEFAULT);
    let channel_bits = &prices.bits[mchan * K_NUM_DC_CONTEXTS..(mchan + 1) * K_NUM_DC_CONTEXTS];
    for y in 0..h {
        wp.save_row_base(y, base);
        history.clear();
        starts.clear();
        older.clear();
        previous.clear();
        for x in 0..w {
            let i = y * w + x;
            let get = |x: usize, y: usize| i64::from(levels[y * w + x]);
            let target = targets[i];
            let current = i64::from(levels[i]);
            let max_error = (target - current as f32).abs().max(DC_RDO_MAX_ERROR);
            // A target off the level range keeps its level at no cost, so
            // its distortion cannot overflow and freeze the rest of the row.
            let forced = !target.is_finite() || max_error > 2.0 * f32::from(i16::MAX);
            starts.push(history.len());
            column.clear();
            let push = |nodes: &mut Vec<TrellisNode>, level: i64| {
                let level = level.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
                if (forced && !nodes.is_empty())
                    || (target - f32::from(level)).abs() > max_error
                    || nodes.iter().any(|n| n.level == level)
                {
                    return;
                }
                nodes.push(TrellisNode {
                    level,
                    cost: f32::INFINITY,
                    back: 0,
                    update: WpUpdate::default(),
                });
            };
            push(column, current);
            if target.is_finite() {
                let [floor, ceil] = dc_rounding_bounds::<NATIVE_ROUND>(target);
                for candidate in [floor, ceil, current - 1, current + 1] {
                    push(column, candidate);
                }
            }
            // Predict once per surviving path into this block. Keep the
            // original candidate and predecessor order, including exact ties.
            predictions.clear();
            for s in 0..previous.len().max(1) {
                let (west_value, path_cost) = if x > 0 {
                    let node = previous[s];
                    let west2 = (x > 1).then(|| older[usize::from(node.back)].update);
                    wp.stage_path(x, y, base, Some(node.update), west2);
                    (i64::from(node.level), node.cost)
                } else {
                    (0, 0.0)
                };
                let north = if y > 0 { get(x, y - 1) } else { west_value };
                let west = if x == 0 { north } else { west_value };
                let ne = if y > 0 {
                    get((x + 1).min(w - 1), y - 1)
                } else {
                    west
                };
                let nw = if y > 0 && x > 0 {
                    get(x - 1, y - 1)
                } else {
                    north
                };
                let nn = if y > 1 { get(x, y - 2) } else { north };
                let weighted = wp.predict(x, y, north, west, ne, nw, nn);
                let prop = (K_GRAD_RANGE_MID + wp.wp_prop).clamp(K_GRAD_RANGE_MIN, K_GRAD_RANGE_MAX)
                    as usize;
                let context = K_GRADIENT_CONTEXT_LUT[prop] as usize;
                let prediction = if predictors[context] {
                    (north + west - nw).clamp(north.min(west), north.max(west))
                } else {
                    weighted
                };
                if target.is_finite() {
                    push(column, prediction);
                }
                predictions.push(TrellisPrediction {
                    prediction,
                    weighted,
                    context: context as u32,
                    wp: wp.last_prediction(),
                    path_cost,
                });
            }
            for node in column.iter_mut() {
                let error = if forced {
                    0.0
                } else {
                    target - f32::from(node.level)
                };
                let distortion = error * error;
                let mut winning_prediction = None;
                for (back, p) in predictions.iter().enumerate() {
                    let (symbol, extra, _) =
                        uint_encode(pack_signed((i64::from(node.level) - p.prediction) as i32));
                    let cost = p.path_cost
                        + distortion
                        + lambda
                            * (channel_bits[p.context as usize][symbol as usize] + extra as f32);
                    if cost < node.cost {
                        node.cost = cost;
                        node.back = back as u16;
                        winning_prediction = Some(back);
                    }
                }
                // Only the winner needs an update; losing transitions never
                // contribute predictor state to a later column. Every
                // transition has a finite cost, so a winner always exists.
                let winner = predictions[winning_prediction.unwrap_or_default()];
                node.update = WpState::update_for(winner.wp, i64::from(node.level));
                history.push(TrellisStep {
                    level: node.level,
                    back: node.back,
                    context: winner.context,
                    bits: 0.0,
                    prediction: winner.prediction,
                    weighted: winner.weighted,
                    update: node.update,
                });
            }
            std::mem::swap(older, previous);
            std::mem::swap(previous, column);
        }
        trace_row(&mut levels[y * w..][..w], previous, history, starts, path);
        // Commit the row as the real predictor would: each chosen step was
        // predicted over its own path's state, which is the sequential state
        // of the chosen row, so its record and tokens are what the DC coder
        // sees for the rows below.
        wp.restore_row_base(y, base);
        for (x, &step) in path.iter().enumerate() {
            let step = history[step];
            let level = i64::from(step.level);
            emit(
                Token::new(step.context, pack_signed((level - step.prediction) as i32)),
                Token::new(step.context, pack_signed((level - step.weighted) as i32)),
            );
            wp.install_update(step.update, x, y);
        }
    }
}

/// Rate price of the X DC step choice, in squared low-passed default-step
/// error per bit.
const X_DC_STEP_LAMBDA: f64 = 0.02;
/// Spread, in DC blocks, of the low-pass the X DC step choice measures error
/// through.
const X_DC_STEP_SIGMA: usize = 3;
const X_DC_STEP_TAPS: usize = 6 * X_DC_STEP_SIGMA + 1;
/// Finest X DC step multiplier the choice considers.
const X_DC_STEP_FINEST: f32 = 0.5;
/// X DC step multipliers are searched this far apart.
const X_DC_STEP_SPACING: f32 = 0.02;

/// Choose a finer X DC step for the frame when its rate-distortion cost
/// beats the default's, and re-quantize X from its source under it.
///
/// A smooth, nearly neutral region holds one X value. Where that value sits
/// between two levels every block rounds the same way: the plane costs no
/// bits and the whole region shifts hue. Squared error per block cannot tell
/// that shift from rounding noise in texture, which the eye masks, so the
/// error plane is low-passed first, as chroma vision is: noise averages out,
/// a shared offset does not. Returns the frame's DC steps.
pub(super) fn choose_x_dc_step(
    ctx: &EncodingContext,
    groups: &mut [DcGroupData],
    distp: &DistanceParams,
    cfl: CflFrame,
    scratch: &mut crate::coder_scratch::CoderScratch,
) -> [f32; 3] {
    let mut dc_step = distp.dc_step;
    if groups.is_empty() || groups.iter().any(|dc| dc.source_dc_x.is_none()) {
        return dc_step;
    }
    let dc_error = crate::dc_ops::selected_dc_error_row_fn();
    let quantize = ctx.quantize_dc_cfl;
    let base = dc_step[0];
    let kernel = x_dc_kernel();
    let parameters = |m: f32| {
        let mut step = dc_step;
        step[0] = base * m;
        let scale = INV_DC_QUANT[0] / step[0] * distp.scale_dc;
        (scale, dc_cfl_factor_x(step, cfl.base_x))
    };
    let cost = |m: f32, groups: &[DcGroupData]| -> f64 {
        let mut price = DcPlanePrice::default();
        let (mut levels, mut errors, mut blurred) = (Vec::new(), Vec::new(), Vec::new());
        let (scale, factor) = parameters(m);
        let mut distortion = 0.0f64;
        for dc in groups {
            let source = dc.source_dc_x.as_ref().unwrap();
            let (w, h) = (source.xsize(), source.ysize());
            levels.resize(w * h, 0i16);
            errors.resize(w * h, 0.0f32);
            for y in 0..h {
                let luma = dc.quant_dc.plane_row(1, y);
                let row = &mut levels[y * w..][..w];
                quantize(source.row(y), luma, scale, factor, row);
                dc_error(
                    source.row(y),
                    luma,
                    row,
                    scale,
                    factor,
                    m,
                    &mut errors[y * w..][..w],
                );
            }
            distortion += lowpass_energy(&errors, w, h, &kernel, &mut blurred);
            price.add(&levels, w, h, w);
        }
        distortion + X_DC_STEP_LAMBDA * price.bits()
    };
    let candidates = ((1.0 - X_DC_STEP_FINEST) / X_DC_STEP_SPACING).round() as usize;
    let multipliers: Vec<f32> = std::iter::once(1.0)
        .chain((1..=candidates).map(|k| {
            let multiplier = 1.0 - X_DC_STEP_SPACING * k as f32;
            crate::color_correlation::signaled_dc_step(0, base * multiplier) / base
        }))
        .collect();
    // Candidates are priced independently, then picked in order.
    let shared: &[DcGroupData] = groups;
    let costs = ctx
        .thread_pool
        .steal_map(scratch, multipliers.len(), |i, _| {
            cost(multipliers[i], shared)
        });
    let mut best = (costs[0], 1.0f32);
    for (&m, &candidate) in multipliers.iter().zip(&costs).skip(1) {
        if candidate < best.0 {
            best = (candidate, m);
        }
    }
    if best.1 != 1.0 {
        // The search already priced the winner. Only its quantized
        // levels are needed, so write them directly into the X plane.
        let (scale, factor) = parameters(best.1);
        for dc in groups {
            let source = dc.source_dc_x.as_ref().unwrap();
            for row in 0..source.ysize() {
                let [x, y, _] = dc.quant_dc.all_plane_rows_mut(row);
                quantize(source.row(row), y, scale, factor, x);
            }
        }
        dc_step[0] = base * best.1;
    }
    dc_step
}

/// Normalized Gaussian taps out to three standard deviations on each side.
fn x_dc_kernel() -> [f32; X_DC_STEP_TAPS] {
    let sigma = X_DC_STEP_SIGMA as f32;
    let mut taps = std::array::from_fn(|j| {
        let i = j as i32 - (X_DC_STEP_TAPS / 2) as i32;
        (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()
    });
    let sum: f32 = taps.iter().sum();
    for tap in &mut taps {
        *tap /= sum;
    }
    taps
}

/// Index `i` reflected into `0..n`, edge samples repeated.
#[inline]
fn mirror(mut i: isize, n: usize) -> usize {
    let n = n as isize;
    loop {
        if i < 0 {
            i = -i - 1;
        } else if i >= n {
            i = 2 * n - i - 1;
        } else {
            return i as usize;
        }
        if n == 1 {
            return 0;
        }
    }
}

/// Energy of a `w`×`h` plane after a separable blur by `kernel`.
fn lowpass_energy(
    plane: &[f32],
    w: usize,
    h: usize,
    kernel: &[f32; X_DC_STEP_TAPS],
    tmp: &mut Vec<f32>,
) -> f64 {
    let n = w * h;
    if n == 0 {
        tmp.clear();
        return 0.0;
    }
    let filter = crate::simd::dc_blur::select(w);
    let r = kernel.len() / 2;
    // Mirror whole rows once. Each vertical tap can then read a contiguous
    // span across row boundaries, even when the width is not a SIMD multiple.
    let border = r * w;
    tmp.resize(n + 2 * border + w + 2 * r, 0.0);
    let (full, padded) = tmp.split_at_mut(n + 2 * border);
    let (top, rest) = full.split_at_mut(border);
    let (horizontal, bottom) = rest.split_at_mut(n);
    for (src, dst) in plane[..n]
        .chunks_exact(w)
        .zip(horizontal.chunks_exact_mut(w))
    {
        padded[r..r + w].copy_from_slice(src);
        for i in 0..r {
            let edge = mirror(i as isize, w);
            padded[r - 1 - i] = src[edge];
            padded[r + w + i] = src[w - 1 - edge];
        }
        (filter.horizontal)(padded, kernel, dst);
    }
    for i in 0..r {
        let edge = mirror(i as isize, h);
        let first = edge * w;
        let last = (h - 1 - edge) * w;
        top[(r - 1 - i) * w..][..w].copy_from_slice(&horizontal[first..][..w]);
        bottom[i * w..][..w].copy_from_slice(&horizontal[last..][..w]);
    }
    (filter.vertical_energy)(full, kernel, w)
}

/// The rate model of a chroma DC plane under the frame's written DC tree:
/// contexts and leaf predictors from the MA tree, symbol costs from the
/// clustered histograms of its code.
pub(super) struct LearnedDcRates<'a> {
    pub(super) tree: &'a crate::ma_tree::LearnedTree,
    pub(super) leaf_ctx: &'a [u32],
    pub(super) offsets: &'a [i32],
    pub(super) code: &'a crate::entropy::OwnedEntropyCode,
    pub(super) wp_params: WpParams,
}

impl LearnedDcRates<'_> {
    fn plane_lookup(&self, channel: i32, stream: i32) -> crate::lossless::MaLookup {
        // Fold the fixed channel and stream, keeping the original node id
        // for both offsets and leaf contexts. The DC tree has at most 512
        // leaves, so its node indices fit the lookup's context slots.
        let nodes: Vec<u32> = (0..self.tree.nodes.len() as u32).collect();
        crate::lossless::MaLookup::new(self.tree, &nodes, channel as u32, stream)
    }
}

pub(crate) struct LearnedCost {
    /// Bits per symbol per cluster.
    tables: Vec<Vec<f32>>,
    /// Complete prices including hybrid extra bits for residuals −32..31.
    small: Vec<[f32; 64]>,
}

impl LearnedCost {
    pub(crate) fn new(code: &crate::entropy::OwnedEntropyCode) -> Option<Self> {
        if code.use_prefix_code {
            return None;
        }
        let log_tab = f64::from(crate::entropy::ANS_LOG_TAB_SIZE);
        Some(Self {
            small: Vec::new(),
            tables: code
                .ans_histograms
                .iter()
                .map(|h| {
                    h.freqs
                        .iter()
                        .map(|&f| {
                            if f == 0 {
                                log_tab as f32
                            } else {
                                (log_tab - f_log2(f64::from(f))) as f32
                            }
                        })
                        .collect()
                })
                .collect(),
        })
    }

    fn for_refinement(code: &crate::entropy::OwnedEntropyCode) -> Option<Self> {
        let mut cost = Self::new(code)?;
        cost.small = (0..code.context_map.len())
            .map(|ctx| std::array::from_fn(|i| cost.bits(code, ctx as u32, i as i64 - 32)))
            .collect();
        Some(cost)
    }

    #[inline]
    fn residual_bits(
        &self,
        code: &crate::entropy::OwnedEntropyCode,
        ctx: u32,
        residual: i64,
    ) -> f32 {
        if (-32..32).contains(&residual) {
            self.small[ctx as usize][(residual + 32) as usize]
        } else {
            self.bits(code, ctx, residual)
        }
    }

    /// Price the existing stream in the same raster order as the predictor walk.
    fn token_bits(&self, code: &crate::entropy::OwnedEntropyCode, tokens: &[Token]) -> f64 {
        tokens
            .iter()
            .map(|t| {
                let residual = (t.value >> 1) as i32 ^ -((t.value & 1) as i32);
                f64::from(self.residual_bits(code, t.context, i64::from(residual)))
            })
            .sum()
    }

    /// Bits of `residual` in the cluster of context `ctx`.
    #[inline]
    fn bits(&self, code: &crate::entropy::OwnedEntropyCode, ctx: u32, residual: i64) -> f32 {
        let cl = code.context_map[ctx as usize] as usize;
        let (sym, nbits, _) = crate::entropy::uint_encode_with_config(
            pack_signed(residual as i32),
            code.hybrid_uint_configs[cl],
        );
        let table = &self.tables[cl];
        table[(sym as usize).min(table.len() - 1)] + nbits as f32
    }
}

/// A previously coded plane of the same size, as the decoder's reference
/// properties see it.
pub(super) struct RefPlane<'a> {
    pub(super) pixels: &'a [i32],
    pub(super) width: usize,
}

/// The decoder's reference-plane properties of a pixel (`walk_channel_ma`'s
/// rules), which depend on the previously coded planes only; they stay in
/// `props` while [`learned_props`] fills the rest for each path.
#[inline]
fn learned_ref_props(
    x: usize,
    y: usize,
    refs: &[RefPlane<'_>],
    props: &mut [i32; crate::ma_tree::NUM_MA_PROPS],
) {
    for (r, out) in refs.iter().zip(props[16..].as_chunks_mut::<4>().0) {
        let row = &r.pixels[y * r.width..];
        let v = i64::from(row[x]);
        let rl = if x > 0 { i64::from(row[x - 1]) } else { 0 };
        let (rt, rtl) = if y > 0 {
            let up = &r.pixels[(y - 1) * r.width..];
            (
                i64::from(up[x]),
                if x > 0 { i64::from(up[x - 1]) } else { rl },
            )
        } else {
            (rl, rl)
        };
        let g = (rl + rt - rtl).clamp(rl.min(rt), rl.max(rt));
        let d = v - g;
        *out = [v.abs() as i32, v as i32, d.abs() as i32, d as i32];
    }
}

/// The decoder's property vector of a pixel (`walk_channel_ma`'s rules)
/// from its path-dependent west values and the finished rows above, plus
/// the predictor neighbors. `west`/`west_west` are the levels at x−1 and
/// x−2 (0 where absent), `above(x)` / `above2(x)` the rows y−1 / y−2. The
/// reference-plane properties are [`learned_ref_props`]'s.
#[allow(clippy::too_many_arguments)]
#[inline]
fn learned_props(
    chan: i32,
    stream: i32,
    x: usize,
    y: usize,
    w: usize,
    above: &dyn Fn(usize) -> i64,
    above2: &dyn Fn(usize) -> i64,
    west: i64,
    west_west: i64,
    wp_prop: i64,
    props: &mut [i32; crate::ma_tree::NUM_MA_PROPS],
) -> crate::lossless::PredictorNeighbors {
    let north = if y > 0 { above(x) } else { west };
    let left = if x > 0 { west } else { north };
    let top_left = if x > 0 && y > 0 { above(x - 1) } else { left };
    let top_right = if x + 1 < w && y > 0 {
        above(x + 1)
    } else {
        north
    };
    let top_top = if y > 1 { above2(x) } else { north };
    let left_left = if x > 1 { west_west } else { left };
    let top_right_right = if x + 2 < w && y > 0 {
        above(x + 2)
    } else {
        top_right
    };
    let local_gradient = left + north - top_left;
    // The previous pixel's local gradient (0 at the row start).
    let previous_local_gradient = if x == 0 {
        0
    } else {
        let px = x - 1;
        let p_west = west_west;
        let p_north = if y > 0 { above(px) } else { p_west };
        let p_left = if px > 0 { p_west } else { p_north };
        let p_top_left = if px > 0 && y > 0 {
            above(px - 1)
        } else {
            p_left
        };
        p_left + p_north - p_top_left
    };
    props[0] = chan;
    props[1] = stream;
    props[2] = y as i32;
    props[3] = x as i32;
    props[4] = north.abs() as i32;
    props[5] = left.abs() as i32;
    props[6] = north as i32;
    props[7] = left as i32;
    props[8] = (left - previous_local_gradient) as i32;
    props[9] = local_gradient as i32;
    props[10] = (left - top_left) as i32;
    props[11] = (top_left - north) as i32;
    props[12] = (north - top_right) as i32;
    props[13] = (north - top_top) as i32;
    props[14] = (left - left_left) as i32;
    props[15] = wp_prop as i32;
    crate::lossless::PredictorNeighbors {
        left,
        top: north,
        top_left,
        top_right,
        left_left,
        top_top,
        top_right_right,
    }
}

/// `refine_dc_rounding` priced by the written DC tree instead of the
/// frozen static contexts, luma included. Keep the accepted channels' tokens
/// in Modular order alongside the final levels. Returns whether any plane changed.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_dc_rounding_learned(
    groups: &mut [DcGroupData],
    distp: &DistanceParams,
    ytob_dc: i32,
    cfl: CflFrame,
    compensate_b: bool,
    rates: &LearnedDcRates<'_>,
    streams: &mut [Vec<Token>],
    pool: &crate::thread_pool::ThreadPool,
) -> Result<bool, EncodeError> {
    if groups
        .iter()
        .any(|dc| dc.source_dc_y.is_none() || dc.source_dc_x.is_none() || dc.source_dc_b.is_none())
    {
        return Ok(false);
    }
    let Some(cost) = LearnedCost::for_refinement(rates.code) else {
        return Ok(false);
    };
    let inv: [f32; 3] =
        std::array::from_fn(|c| INV_DC_QUANT[c] * distp.scale_dc / distp.dc_step[c]);
    let factors = [
        dc_cfl_factor_x(distp.dc_step, cfl.base_x),
        0.0,
        dc_cfl_factor(distp.dc_step, ytob_dc, cfl),
    ];
    let compensation = BdcCompensation::new(distp);
    let [d0, d1] = DC_RDO_LAMBDA_DISTANCE;
    let t = ((distp.distance - d0) / (d1 - d0)).clamp(0.0, 1.0);
    let lambda = DC_RDO_LAMBDA[0] + (DC_RDO_LAMBDA[1] - DC_RDO_LAMBDA[0]) * t;
    let group_sizes: Vec<usize> = groups
        .iter()
        .map(|dc| dc.quant_dc.plane(0).as_slice().len())
        .collect();
    let total: usize = group_sizes.iter().sum();
    let mut previous = try_vec![0i16; total]?;
    let mut targets = try_vec![0.0f32; total]?;
    assert_eq!(streams.len(), groups.len());
    let mut candidates = try_vec![Token::new(0, 0); total]?;
    // Expand each reference once, after its final levels are known.
    let mut planes = vec![[Vec::new(), Vec::new()]; groups.len()];
    let mut changed = false;
    // Modular channel order Y, X, B: X references Y, B references X and Y.
    // Luma first, so the chroma targets below see the moved Y. Within a
    // plane, each group's base price and its refinement are independent
    // jobs; the plane is accepted as a whole from their results, summed in
    // group order.
    for (mchan, c, lambda) in [
        (0usize, 1usize, lambda * DC_RDO_LUMA_LAMBDA_SCALE),
        (1, 0, lambda * DC_RDO_X_LAMBDA_SCALE),
        (2, 2, lambda),
    ] {
        let mut base_error = 0.0f64;
        let mut offset = 0;
        for ((dc, &len), refs) in groups.iter().zip(&group_sizes).zip(&mut planes) {
            let previous = &mut previous[offset..offset + len];
            let targets = &mut targets[offset..offset + len];
            offset += len;
            previous.copy_from_slice(dc.quant_dc.plane(c).as_slice());
            let source = match c {
                0 => dc.source_dc_x.as_ref().unwrap(),
                1 => dc.source_dc_y.as_ref().unwrap(),
                _ => dc.source_dc_b.as_ref().unwrap(),
            };
            for (((target, &source), &yq), &sy) in targets
                .iter_mut()
                .zip(source.as_slice())
                .zip(dc.quant_dc.plane(1).as_slice())
                .zip(dc.source_dc_y.as_ref().unwrap().as_slice())
            {
                *target = fmla(source, inv[c], -f32::from(yq) * factors[c]);
                if c == 2 && compensate_b {
                    *target = compensation.adjust(*target, sy, yq);
                }
            }
            base_error += targets
                .iter()
                .zip(previous.iter())
                .map(|(&t, &q)| f64::from(t - f32::from(q)).powi(2))
                .sum::<f64>();
            // X reads Y, then B reads X and the same Y.
            if mchan != 0 {
                let reference = 2 - mchan;
                refs[reference].extend(
                    dc.quant_dc
                        .plane(reference)
                        .as_slice()
                        .iter()
                        .map(|&v| i32::from(v)),
                );
            }
        }
        let ref_planes: Vec<Vec<RefPlane<'_>>> = groups
            .iter()
            .zip(&planes)
            .map(|(dc, [x_plane, y_plane])| {
                let width = dc.quant_dc.xsize();
                let x_plane = RefPlane {
                    pixels: x_plane,
                    width,
                };
                let y_plane = RefPlane {
                    pixels: y_plane,
                    width,
                };
                match c {
                    1 => Vec::new(),
                    0 => vec![y_plane],
                    _ => vec![x_plane, y_plane],
                }
            })
            .collect();
        struct Job<'a> {
            /// Price the plane as it is (`levels` is its copy) instead of
            /// refining it.
            base: bool,
            levels: &'a mut [i16],
            targets: &'a [f32],
            w: usize,
            h: usize,
            stream: i32,
            refs: &'a [RefPlane<'a>],
            tokens: &'a mut [Token],
            bits: f64,
        }
        let mut jobs = Vec::with_capacity(2 * groups.len());
        let mut remaining = candidates.as_mut_slice();
        let mut rest: &mut [i16] = &mut previous;
        let mut offset = 0;
        for (group, (((dc, &len), refs), stream_tokens)) in groups
            .iter_mut()
            .zip(&group_sizes)
            .zip(&ref_planes)
            .zip(streams.iter_mut())
            .enumerate()
        {
            let (w, h) = (dc.quant_dc.xsize(), dc.quant_dc.ysize());
            let (previous, tail) = rest.split_at_mut(len);
            rest = tail;
            let targets = &targets[offset..offset + len];
            offset += len;
            let stream = 1 + group as i32;
            // Source-backed XYB has one token per DC cell in each channel.
            let existing = &mut stream_tokens[mchan * len..][..len];
            let (candidate, tail) = remaining.split_at_mut(len);
            remaining = tail;
            for (base, levels, tokens) in [
                (true, previous, existing),
                (false, dc.quant_dc.plane_mut(c).as_mut_slice(), candidate),
            ] {
                jobs.push(Job {
                    base,
                    tokens,
                    levels,
                    targets,
                    w,
                    h,
                    stream,
                    refs,
                    bits: 0.0,
                });
            }
        }
        pool.for_each_mut(&mut jobs, |_, job| {
            let chan = mchan as i32;
            // Until a preceding channel changes, the existing tokens use
            // exactly these levels, reference properties and predictors.
            job.bits = if job.base && !changed {
                cost.token_bits(rates.code, job.tokens)
            } else if job.base {
                learned_plane_bits(
                    job.levels, job.w, job.h, chan, job.stream, job.refs, rates, &cost, job.tokens,
                )
            } else {
                refine_channel_learned(
                    job.levels,
                    job.targets,
                    job.w,
                    job.h,
                    chan,
                    job.stream,
                    job.refs,
                    rates,
                    &cost,
                    lambda,
                    &mut RoundingScratch::new(),
                    job.tokens,
                )
            };
        });
        let (mut base_bits, mut candidate_bits, mut candidate_error) = (0.0f64, 0.0f64, 0.0f64);
        for [base, refined] in jobs.as_chunks::<2>().0 {
            base_bits += base.bits;
            candidate_bits += refined.bits;
            candidate_error += refined
                .targets
                .iter()
                .zip(refined.levels.iter())
                .map(|(&t, &q)| f64::from(t - f32::from(q)).powi(2))
                .sum::<f64>();
        }
        let lambda = f64::from(lambda);
        if candidate_bits + DC_RDO_MIN_GAIN_BITS >= base_bits
            || candidate_error + lambda * candidate_bits >= base_error + lambda * base_bits
        {
            // Keep the freshly priced base tokens. An earlier channel may
            // have changed the reference properties even for a rejected plane.
            for [base, refined] in jobs.as_chunks_mut::<2>().0 {
                refined.levels.copy_from_slice(base.levels);
            }
        } else {
            for [base, refined] in jobs.as_chunks_mut::<2>().0 {
                base.tokens.copy_from_slice(refined.tokens);
            }
            changed = true;
        }
    }
    Ok(changed)
}

/// Bits of the cells `cols` of row `y` of a plane under the learned model,
/// continuing from `wp` (the predictor state in front of the first cell).
/// `on_cell` receives each cell's bits.
#[cfg(feature = "extraslow")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn learned_row_bits(
    levels: &[i16],
    w: usize,
    chan: i32,
    stream: i32,
    refs: &[RefPlane<'_>],
    rates: &LearnedDcRates<'_>,
    cost: &LearnedCost,
    wp: &mut WpState,
    y: usize,
    cols: std::ops::Range<usize>,
    mut on_cell: impl FnMut(usize, f32),
) {
    let mut props = [0i32; crate::ma_tree::NUM_MA_PROPS];
    let above = |x: usize| i64::from(levels[(y - 1) * w + x]);
    let above2 = |x: usize| i64::from(levels[(y - 2) * w + x]);
    for x in cols {
        let west = if x > 0 {
            i64::from(levels[y * w + x - 1])
        } else {
            0
        };
        let west_west = if x > 1 {
            i64::from(levels[y * w + x - 2])
        } else {
            0
        };
        let north = if y > 0 { above(x) } else { west };
        let left = if x > 0 { west } else { north };
        let ne = if x + 1 < w && y > 0 {
            above(x + 1)
        } else {
            north
        };
        let nw = if x > 0 && y > 0 { above(x - 1) } else { left };
        let nn = if y > 1 { above2(x) } else { north };
        let wp_pred = wp.predict(x, y, north, left, ne, nw, nn);
        learned_ref_props(x, y, refs, &mut props);
        let n = learned_props(
            chan, stream, x, y, w, &above, &above2, west, west_west, wp.wp_prop, &mut props,
        );
        let (node, pred) = rates.tree.lookup(&props);
        let prediction = crate::lossless::predictor_value(pred, n, wp_pred)
            + i64::from(rates.offsets[node as usize]);
        let level = i64::from(levels[y * w + x]);
        on_cell(
            x,
            cost.bits(
                rates.code,
                rates.leaf_ctx[node as usize],
                level - prediction,
            ),
        );
        wp.update(level, x, y);
    }
}

/// Bits of a plane under the learned model, walked as the decoder does.
#[allow(clippy::too_many_arguments)]
fn learned_plane_bits(
    levels: &[i16],
    w: usize,
    h: usize,
    chan: i32,
    stream: i32,
    refs: &[RefPlane<'_>],
    rates: &LearnedDcRates<'_>,
    cost: &LearnedCost,
    tokens: &mut [Token],
) -> f64 {
    let mut wp = WpState::new(w);
    wp.reset(w, rates.wp_params);
    let tree = rates.plane_lookup(chan, stream);
    let mut props = [0i32; crate::ma_tree::NUM_MA_PROPS];
    let mut bits = 0.0f64;
    for y in 0..h {
        let above = |x: usize| i64::from(levels[(y - 1) * w + x]);
        let above2 = |x: usize| i64::from(levels[(y - 2) * w + x]);
        for x in 0..w {
            let west = if x > 0 {
                i64::from(levels[y * w + x - 1])
            } else {
                0
            };
            let west_west = if x > 1 {
                i64::from(levels[y * w + x - 2])
            } else {
                0
            };
            // The WP prediction and its error property come first, as in
            // the decoder (the property is of the prediction, before the
            // update).
            let north = if y > 0 { above(x) } else { west };
            let left = if x > 0 { west } else { north };
            let ne = if x + 1 < w && y > 0 {
                above(x + 1)
            } else {
                north
            };
            let nw = if x > 0 && y > 0 { above(x - 1) } else { left };
            let nn = if y > 1 { above2(x) } else { north };
            let wp_pred = wp.predict(x, y, north, left, ne, nw, nn);
            learned_ref_props(x, y, refs, &mut props);
            let n = learned_props(
                chan, stream, x, y, w, &above, &above2, west, west_west, wp.wp_prop, &mut props,
            );
            let (node, pred) = tree.lookup(&props);
            let prediction = crate::lossless::predictor_value(pred, n, wp_pred)
                + i64::from(rates.offsets[node as usize]);
            let level = i64::from(levels[y * w + x]);
            let context = rates.leaf_ctx[node as usize];
            let residual = level - prediction;
            bits += f64::from(cost.residual_bits(rates.code, context, residual));
            tokens[y * w + x] = Token::new(context, pack_signed(residual as i32));
            wp.update(level, x, y);
        }
    }
    bits
}

/// `refine_channel_with_scratch` under the learned model. Returns the bits
/// of the finished plane under it.
#[allow(clippy::too_many_arguments)]
fn refine_channel_learned(
    levels: &mut [i16],
    targets: &[f32],
    w: usize,
    h: usize,
    chan: i32,
    stream: i32,
    refs: &[RefPlane<'_>],
    rates: &LearnedDcRates<'_>,
    cost: &LearnedCost,
    lambda: f32,
    scratch: &mut RoundingScratch,
    tokens: &mut [Token],
) -> f64 {
    const NATIVE_ROUND: bool =
        !cfg!(any(target_arch = "x86", target_arch = "x86_64")) || cfg!(target_feature = "sse4.1");
    if w == 0 || h == 0 {
        return 0.0;
    }
    let RoundingScratch {
        wp,
        base,
        older,
        previous,
        column,
        history,
        starts,
        path,
        predictions,
    } = scratch;
    wp.reset(w, rates.wp_params);
    let tree = rates.plane_lookup(chan, stream);
    let mut props = [0i32; crate::ma_tree::NUM_MA_PROPS];
    let mut total_bits = 0.0f64;
    for y in 0..h {
        wp.save_row_base(y, base);
        history.clear();
        starts.clear();
        older.clear();
        previous.clear();
        for x in 0..w {
            let i = y * w + x;
            let above = |x: usize| i64::from(levels[(y - 1) * w + x]);
            let above2 = |x: usize| i64::from(levels[(y - 2) * w + x]);
            let target = targets[i];
            let current = i64::from(levels[i]);
            let max_error = (target - current as f32).abs().max(DC_RDO_MAX_ERROR);
            let forced = !target.is_finite() || max_error > 2.0 * f32::from(i16::MAX);
            starts.push(history.len());
            column.clear();
            let push = |nodes: &mut Vec<TrellisNode>, level: i64| {
                let level = level.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
                if (forced && !nodes.is_empty())
                    || (target - f32::from(level)).abs() > max_error
                    || nodes.iter().any(|n| n.level == level)
                {
                    return;
                }
                nodes.push(TrellisNode {
                    level,
                    cost: f32::INFINITY,
                    back: 0,
                    update: WpUpdate::default(),
                });
            };
            // Within half a step, only the current integer and its two
            // neighbors can pass the error test. Keep the floor/ceiling
            // order even for a tiny positive target that admits both.
            const { assert!(DC_RDO_MAX_ERROR == 1.0) };
            let nearby = (target - current as f32).abs() <= 0.5;
            push(column, current);
            if nearby {
                let first = if target > current as f32 { 1 } else { -1 };
                push(column, current + first);
                push(column, current - first);
            } else if target.is_finite() {
                let [floor, ceil] = dc_rounding_bounds::<NATIVE_ROUND>(target);
                for candidate in [floor, ceil, current - 1, current + 1] {
                    push(column, candidate);
                }
            }
            predictions.clear();
            learned_ref_props(x, y, refs, &mut props);
            for s in 0..previous.len().max(1) {
                let (west, west_west, path_cost) = if x > 0 {
                    let node = previous[s];
                    let older_node = (x > 1).then(|| older[usize::from(node.back)]);
                    wp.stage_path(x, y, base, Some(node.update), older_node.map(|n| n.update));
                    (
                        i64::from(node.level),
                        older_node.map_or(0, |n| i64::from(n.level)),
                        node.cost,
                    )
                } else {
                    (0, 0, 0.0)
                };
                let north = if y > 0 { above(x) } else { west };
                let left = if x > 0 { west } else { north };
                let ne = if x + 1 < w && y > 0 {
                    above(x + 1)
                } else {
                    north
                };
                let nw = if x > 0 && y > 0 { above(x - 1) } else { left };
                let nn = if y > 1 { above2(x) } else { north };
                let wp_pred = wp.predict(x, y, north, left, ne, nw, nn);
                let n = learned_props(
                    chan, stream, x, y, w, &above, &above2, west, west_west, wp.wp_prop, &mut props,
                );
                let (node, pred) = tree.lookup(&props);
                let prediction = crate::lossless::predictor_value(pred, n, wp_pred)
                    + i64::from(rates.offsets[node as usize]);
                if !nearby && target.is_finite() {
                    push(column, prediction);
                }
                predictions.push(TrellisPrediction {
                    prediction,
                    weighted: wp_pred,
                    context: rates.leaf_ctx[node as usize],
                    wp: wp.last_prediction(),
                    path_cost,
                });
            }
            for node in column.iter_mut() {
                let error = if forced {
                    0.0
                } else {
                    target - f32::from(node.level)
                };
                let distortion = error * error;
                let mut winning_prediction = None;
                let mut winning_bits = 0.0;
                for (back, p) in predictions.iter().enumerate() {
                    let bits = cost.residual_bits(
                        rates.code,
                        p.context,
                        i64::from(node.level) - p.prediction,
                    );
                    let c = p.path_cost + distortion + lambda * bits;
                    if c < node.cost {
                        node.cost = c;
                        node.back = back as u16;
                        winning_prediction = Some(back);
                        winning_bits = bits;
                    }
                }
                // Every transition has a finite cost, so a winner always exists.
                let winner = predictions[winning_prediction.unwrap_or_default()];
                node.update = WpState::update_for(winner.wp, i64::from(node.level));
                history.push(TrellisStep {
                    level: node.level,
                    back: node.back,
                    context: winner.context,
                    bits: winning_bits,
                    prediction: winner.prediction,
                    weighted: winner.weighted,
                    update: node.update,
                });
            }
            std::mem::swap(older, previous);
            std::mem::swap(previous, column);
        }
        trace_row(&mut levels[y * w..][..w], previous, history, starts, path);
        // Commit the row as the real predictor and model would (see
        // `refine_channel_with_scratch`).
        wp.restore_row_base(y, base);
        for (x, &step) in path.iter().enumerate() {
            let step = history[step];
            total_bits += f64::from(step.bits);
            // The trace already records the winning leaf and prediction,
            // including its offset. No second predictor walk is needed.
            let residual = i64::from(step.level) - step.prediction;
            tokens[y * w + x] = Token::new(step.context, pack_signed(residual as i32));
            wp.install_update(step.update, x, y);
        }
    }
    total_bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_dc_residual_prices_match_hybrid_codes() {
        use crate::entropy::{
            Histogram, HybridUintConfig, build_ans_code_parts, build_entropy_code_no_cluster,
        };

        let mut code = build_entropy_code_no_cluster(&[Token::new(0, 0)], 1, &mut Vec::new());
        let mut hist = Histogram::new();
        for symbol in 0..40 {
            for _ in symbol..40 {
                hist.add(symbol);
            }
        }
        code.ans_histograms = build_ans_code_parts(&[hist], false).0;
        code.use_prefix_code = false;
        code.context_map = vec![0, 0];
        for config in [
            HybridUintConfig::DEFAULT,
            HybridUintConfig {
                split_exponent: 3,
                msb_in_token: 1,
                lsb_in_token: 1,
            },
        ] {
            code.hybrid_uint_configs[0] = config;
            let cost = LearnedCost::for_refinement(&code).unwrap();
            for residual in -65..=65 {
                assert_eq!(
                    cost.residual_bits(&code, 1, residual).to_bits(),
                    cost.bits(&code, 1, residual).to_bits(),
                );
            }
        }
    }

    fn prices() -> Prices {
        let mut bits = vec![[5.0; ALPHABET_SIZE]; 3 * K_NUM_DC_CONTEXTS];
        for row in &mut bits {
            row[0] = 0.0;
        }
        Prices { bits }
    }

    #[test]
    fn truncated_bounds_match_clamped_floor_and_ceil() {
        let check = |target: f32| {
            let clamp = |v: i64| v.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
            assert_eq!(
                dc_bounds_from_truncation(target),
                [clamp(target.floor() as i64), clamp(target.ceil() as i64)],
                "target={target:?}, bits={:08x}",
                target.to_bits(),
            );
        };
        for integer in -32770..=32770 {
            for fraction in [-0.75, -0.25, 0.0, 0.25, 0.75] {
                check(integer as f32 + fraction);
            }
        }
        for value in [
            f32::MIN,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(1),
            -f32::from_bits(1),
            -0.0,
            i64::MIN as f32,
            i64::MAX as f32,
        ] {
            check(value);
        }
        let mut state = 0x85eb_ca6bu32;
        for _ in 0..100_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            check(f32::from_bits(state));
        }
    }

    #[test]
    fn chosen_residuals_match_the_dc_tokenizer_at_every_edge() {
        for w in [1, 2, 3, 17] {
            for h in [1, 2, 4] {
                for predictors in [DC_PREDICTOR_WEIGHTED, std::array::from_fn(|i| i % 2 == 0)] {
                    let mut levels: Vec<i16> = (0..w * h)
                        .map(|i| ((i * 19 + i / w * 7) % 101) as i16 - 50)
                        .collect();
                    let targets: Vec<f32> = levels
                        .iter()
                        .enumerate()
                        .map(|(i, &q)| f32::from(q) + [-0.49, 0.45, -0.6, 0.2, 0.55][i % 5])
                        .collect();
                    let mut tokens = Vec::new();
                    refine_channel(
                        &mut levels,
                        &targets,
                        w,
                        h,
                        0,
                        &predictors,
                        &prices(),
                        0.04,
                        |t| tokens.push(t),
                    );
                    let mut expected = Vec::new();
                    super::super::dc_tokens::walk_dc_channel(
                        &levels,
                        w,
                        h,
                        w,
                        0,
                        &predictors,
                        &mut Vec::new(),
                        false,
                        false,
                        WpParams::DEFAULT,
                        &mut expected,
                        &mut Vec::new(),
                    );
                    assert_eq!(tokens.len(), expected.len());
                    for (a, b) in tokens.iter().zip(&expected) {
                        assert_eq!((a.context, a.value), (b.context, b.value), "w={w}, h={h}");
                    }
                }
            }
        }
    }

    #[test]
    fn rounding_handles_saturated_and_nonfinite_targets() {
        let mut levels = [i16::MAX, i16::MIN, 42, -7];
        refine_channel(
            &mut levels,
            &[1e20, -1e20, f32::NAN, f32::INFINITY],
            2,
            2,
            0,
            &DC_PREDICTOR_WEIGHTED,
            &prices(),
            0.04,
            |_| {},
        );
        assert_eq!(levels, [i16::MAX, i16::MIN, 42, -7]);
    }

    #[test]
    fn missing_sources_leave_every_group_unchanged() {
        let mut groups = [DcGroupData::new(3, 2).unwrap()];
        groups[0].quant_dc.plane_mut(1).as_mut_slice().fill(123);
        refine_dc_rounding(
            &mut groups,
            &super::super::quantization::compute_distance_params(4.0),
            0,
            CflFrame::XYB,
            false,
            &mut DcPredictorScratch::default(),
            &crate::thread_pool::ThreadPool::new(2),
        )
        .unwrap();
        assert!(
            groups[0]
                .quant_dc
                .plane(1)
                .as_slice()
                .iter()
                .all(|&q| q == 123)
        );
    }

    #[test]
    fn constant_chroma_keeps_its_levels_without_a_rate_gain() {
        use crate::image::Plane;
        let params = super::super::quantization::compute_distance_params(4.0);
        let mut dc = DcGroupData::new(16, 8).unwrap();
        dc.quant_dc.plane_mut(0).as_mut_slice().fill(10);
        dc.source_dc_x = Some(Plane::new_fill(
            16,
            8,
            10.75 * params.dc_step[0] / (INV_DC_QUANT[0] * params.scale_dc),
        ));
        dc.source_dc_y = Some(Plane::new(16, 8));
        dc.source_dc_b = Some(Plane::new(16, 8));
        let mut groups = [dc];
        refine_dc_rounding(
            &mut groups,
            &params,
            0,
            CflFrame::XYB,
            false,
            &mut DcPredictorScratch::default(),
            &crate::thread_pool::ThreadPool::new(2),
        )
        .unwrap();
        assert!(
            groups[0]
                .quant_dc
                .plane(0)
                .as_slice()
                .iter()
                .all(|&q| q == 10)
        );
        assert!(
            groups[0]
                .quant_dc
                .plane(1)
                .as_slice()
                .iter()
                .all(|&q| q == 0)
        );
    }

    fn x_step_fixture(params: &DistanceParams, x_of: impl Fn(usize, usize) -> f32) -> DcGroupData {
        use crate::image::Plane;
        let (w, h) = (32, 32);
        let mut dc = DcGroupData::new(w, h).unwrap();
        let unit = params.dc_step[0] / (INV_DC_QUANT[0] * params.scale_dc);
        let mut source = Plane::new(w, h);
        for y in 0..h {
            for x in 0..w {
                source.row_mut(y)[x] = x_of(x, y) * unit;
            }
        }
        dc.source_dc_x = Some(source);
        dc
    }

    #[test]
    fn x_step_needs_every_source() {
        let ctx = EncodingContext::default();
        let params = super::super::quantization::compute_distance_params(7.0);
        let mut groups = [
            x_step_fixture(&params, |_, _| 3.4),
            DcGroupData::new(4, 4).unwrap(),
        ];
        let step = choose_x_dc_step(
            &ctx,
            &mut groups,
            &params,
            CflFrame::XYB,
            &mut Default::default(),
        );
        assert_eq!(step, params.dc_step);
        assert!(
            groups[0]
                .quant_dc
                .plane(0)
                .as_slice()
                .iter()
                .all(|&q| q == 0)
        );
    }

    #[test]
    fn dc_blur_preserves_tap_and_energy_order() {
        let kernel = x_dc_kernel();
        let radius = (kernel.len() / 2) as isize;
        let mut tmp = Vec::new();
        for (w, h) in [
            (1, 7),
            (7, 1),
            (8, 3),
            (9, 4),
            (11, 5),
            (12, 1),
            (13, 19),
            (23, 11),
            (24, 5),
            (25, 13),
            (64, 27),
            (97, 33),
            (255, 19),
            (256, 23),
        ] {
            let src: Vec<f32> = (0..w * h)
                .map(|i| ((i * 7853 % 173) as f32 - 86.0) / 173.0)
                .collect();
            let mut horizontal = vec![0.0f32; w * h];
            let mut vertical = vec![0.0f32; w * h];
            for (j, &tap) in kernel.iter().enumerate() {
                let offset = j as isize - radius;
                for (i, v) in horizontal.iter_mut().enumerate() {
                    *v += tap * src[i / w * w + mirror((i % w) as isize + offset, w)];
                }
            }
            for (j, &tap) in kernel.iter().enumerate() {
                let offset = j as isize - radius;
                for (i, v) in vertical.iter_mut().enumerate() {
                    *v += tap * horizontal[mirror((i / w) as isize + offset, h) * w + i % w];
                }
            }
            let expected = vertical.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            let actual = lowpass_energy(&src, w, h, &kernel, &mut tmp);
            let start = radius as usize * w;
            assert_eq!(tmp[start..start + w * h], horizontal);
            assert_eq!(actual.to_bits(), expected.to_bits(), "{w}x{h}");
        }
    }

    #[test]
    fn lowpass_keeps_offsets_and_averages_out_alternation() {
        let kernel = x_dc_kernel();
        assert!((kernel.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let (w, h) = (24, 20);
        let mut tmp = Vec::new();
        let flat = vec![0.5f32; w * h];
        let energy = lowpass_energy(&flat, w, h, &kernel, &mut tmp);
        assert!((energy - 0.25 * (w * h) as f64).abs() < 1e-3);
        let checker: Vec<f32> = (0..w * h)
            .map(|i| if (i % w + i / w) % 2 == 0 { 0.5 } else { -0.5 })
            .collect();
        assert!(lowpass_energy(&checker, w, h, &kernel, &mut tmp) < 1e-3 * energy);
        // A single row or column mirrors onto itself.
        assert!((lowpass_energy(&[0.5; 7], 7, 1, &kernel, &mut tmp) - 1.75).abs() < 1e-4);
        assert!((lowpass_energy(&[0.5; 7], 1, 7, &kernel, &mut tmp) - 1.75).abs() < 1e-4);
    }
}
