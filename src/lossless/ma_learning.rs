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

//! Learned-tree training, pruning, offsets, and layout ranking.

use super::GroupLayout;
use super::context::PROP_WP;
use super::ma_sampling::{
    MaRefPlane, SampleWindow, ma_channel_sample_count, sample_channel_window,
};
use super::ma_source::{
    CoarseLearn, DENSE_NO_WP_MAX_COST, LearnedCandidate, MA_COARSE_MAX_LEAVES,
    MA_COARSE_TARGET_SAMPLES, MA_DEEPEN_MIN_LEAVES, MA_DEEPEN_MIN_SAVINGS, MA_DENSE_SAMPLING,
    MA_FINAL_SPLIT_COST_BITS, MA_FINE_CANDIDATES, MA_LITE_CANDIDATES, MA_LITE_MAX_LEAVES,
    MA_LITE_SAMPLING, MA_MIN_NODE_SAMPLES, MA_NO_WP_CHANNELS, MA_PRUNE_LEAF_BITS,
    MA_PRUNE_MIN_NODE_SAMPLES, MA_PRUNE_SPLIT_COST_BITS, MA_SHARED_MAX_BITS_PER_VALUE,
    MA_SHARED_MIN_NODE_SAMPLES, MA_SHARED_NEW_TABLE_BITS, MA_SHARED_OWN_BITS,
    MA_LOOKAHEAD_CANDIDATES, MA_MAX_LEAVES, MA_SHARED_SPLIT_COST_BITS, MA_SHARED_TABLES, MA_SIDE_PREDS, MA_SPLIT_COST_BITS,
    MA_WIDE_SIDE_PREDS, MaSource, MaTransform, ac_stream_id, with_ma_pixels,
};
use super::tree::emit_learned_tree;
use crate::coder_scratch::CoderScratch;
use crate::ma_tree::{
    LeafRanges, LearnedTree, MaLearnParams, MaNode, MaSamples, NUM_MA_PREDS, NUM_STORED_PROPS,
    SharedTables, deepen_ma_tree, learn_ma_tree, learn_ma_tree_in_place, learn_ma_tree_indexed,
};
use crate::thread_pool::ThreadPool;
use crate::weighted_predictor::WpParams;

/// Largest |offset| a leaf may carry. The learner keeps hybrid-uint symbols,
/// which are exact packed residuals only below the split (symbols < 16 =
/// residuals −8..=7); larger symbols carry their sign in raw bits the sample
/// does not keep, so they only count towards the zero fraction.
const MA_LEAF_OFFSET_LIMIT: i32 = 8;

const MA_LEAF_EXACT_SYMBOLS: u32 = 16;

/// Leaves with fewer routed samples keep offset 0.
const MA_LEAF_OFFSET_MIN_SAMPLES: u32 = 16;

/// No offsets at all when more than this share of residuals is exactly zero:
/// such content (screenshots, fractals, flat graphics) has no predictor bias
/// to cancel.
const MA_LEAF_OFFSET_MAX_ZERO_FRACTION: f64 = 0.9;

fn unpack_signed(token: u32) -> i32 {
    if token & 1 == 1 {
        -(((token + 1) >> 1) as i32)
    } else {
        (token >> 1) as i32
    }
}

/// Per-context predictor offsets: the median residual of each leaf's chosen
/// predictor over the samples the finished tree routes to it. Shifting a
/// leaf's residuals does not change its own entropy, but it centers the
/// distribution, which lets ANS clustering merge leaves by shape rather than
/// by bias and keeps small residuals inside the hybrid-uint's exact symbols.
pub(super) fn leaf_offsets(
    tree: &LearnedTree,
    leaf_ctx: &[u32],
    num_ctx: u32,
    samples: &MaSamples,
    step: usize,
    ranges: Option<&LeafRanges>,
) -> Vec<i32> {
    const BINS: usize = 2 * MA_LEAF_OFFSET_LIMIT as usize + 1;
    debug_assert_eq!(samples.len(), samples.tok.len());
    let mut hist = vec![[0u32; BINS]; num_ctx as usize];
    let mut count = |node: usize, symbol: u8| {
        let symbol = u32::from(symbol);
        if symbol < MA_LEAF_EXACT_SYMBOLS {
            let r = unpack_signed(symbol);
            hist[leaf_ctx[node] as usize][(r + MA_LEAF_OFFSET_LIMIT) as usize] += 1;
        }
    };
    // Deepening leaves the samples partitioned by leaf. Keep the sampling
    // phase relative to the entire array, even when a leaf starts off phase.
    if let Some(ranges) = ranges
        && u32::try_from(samples.len()).is_ok()
    {
        for (node, leaf) in tree.nodes.iter().enumerate() {
            if let MaNode::Leaf { pred, .. } = *leaf {
                let rows = ranges.rows(node);
                for i in (rows.start.next_multiple_of(step)..rows.end).step_by(step) {
                    count(node, samples.tok[i][pred as usize]);
                }
            }
        }
    } else {
        crate::ma_tree::with_ma_properties!(&samples.props, |rows| {
            for (props, tok) in rows.iter().zip(&samples.tok).step_by(step) {
                let (node, pred) = tree.lookup(props);
                count(node as usize, tok[pred as usize]);
            }
        });
    }
    let routed = samples.len().div_ceil(step);
    let zeros: u64 = hist
        .iter()
        .map(|h| h[MA_LEAF_OFFSET_LIMIT as usize] as u64)
        .sum();
    if zeros as f64 > MA_LEAF_OFFSET_MAX_ZERO_FRACTION * routed as f64 {
        return vec![0; num_ctx as usize];
    }
    hist.iter()
        .map(|h| {
            let total: u32 = h.iter().sum();
            if total < MA_LEAF_OFFSET_MIN_SAMPLES {
                return 0;
            }
            let half = total.div_ceil(2);
            let mut acc = 0u32;
            for (bin, &c) in h.iter().enumerate() {
                acc += c;
                if acc >= half {
                    return bin as i32 - MA_LEAF_OFFSET_LIMIT;
                }
            }
            0
        })
        .collect()
}

/// Flat planes (`MaSource::flat_planes`) are sampled at this many
/// times the stride: enough samples for the tree to route them to their own
/// leaf (unsampled, their zero residuals fell into the alpha and luma leaves.
const FLAT_PLANE_STRIDE_MUL: usize = 8;

/// Sampling stride for tree learning; odd to avoid column aliasing.
fn ma_sample_stride(total_px: usize, target_samples: usize, full_sample_limit: usize) -> usize {
    let mut stride = total_px.div_ceil(target_samples).max(1);
    if stride == 1 && total_px > full_sample_limit {
        stride = 3;
    }
    if stride > 1 && stride.is_multiple_of(2) {
        stride += 1;
    }
    stride
}

/// Header overhead model for a learned tree: tree tokens plus the extra
/// per-context histogram / context-map cost (conservative; clustering merges
/// most of it). Returns the candidate only when it beats the flat estimate.
/// `samples` is `Some` only for candidates that may be written: routing every
/// sample through the tree for the offsets is not worth doing for the
/// ranking stage's throwaway candidates.
pub(super) fn gate_ma_tree(
    tree: LearnedTree,
    sample_scale: f64,
    samples: Option<&MaSamples>,
    leaf_price: Option<f64>,
) -> Option<LearnedCandidate> {
    let mut cand = finish_ma_candidate(tree, sample_scale, leaf_price);
    if cand.est_real.partial_cmp(&cand.flat_real) != Some(std::cmp::Ordering::Less) {
        return None;
    }
    // Rejected trees do not need the sample-routing pass.
    if let Some(samples) = samples {
        cand.set_leaf_offsets(samples, 4);
    }
    Some(cand)
}

/// Every split has two children and every leaf emits one context. The
/// grow-then-prune price is known before materializing the token stream.
fn pruned_estimate(tree: &LearnedTree, scale: f64, price: f64) -> f64 {
    let contexts = tree.nodes.len().div_ceil(2);
    tree.est_bits * scale + (contexts as f64 * price + contexts.min(128) as f64 * 200.0)
}

/// The writable candidate of a learned tree, whatever its estimate: tree
/// tokens, context ids and leaf offsets. `leaf_price` is the all-in bits
/// per context of a grow-then-prune tree (`ma_leaf_price`), `None` for a
/// best-first tree.
pub(super) fn finish_ma_candidate(
    tree: LearnedTree,
    sample_scale: f64,
    leaf_price: Option<f64>,
) -> LearnedCandidate {
    let (tree_tokens, leaf_ctx, num_ctx) = emit_learned_tree(&tree);
    // Contexts are clustered into at most 128 histograms before coding, so
    // the header grows with the context map (a few bits per context) and
    // the cluster count, not with every context. Charging 200 bits per
    // context had a 4095-leaf tree fail its gate on a grainy photo and hand
    // the frame to the 32-leaf coarse tree (+6%).
    let clusters_bits = (num_ctx.min(128) as f64) * 200.0;
    let est_real = match leaf_price {
        // A pruned tree kept every leaf against this price (its tree tokens,
        // context-map entry and clustering loss together); the best-first
        // formula's ~78 bits per leaf had 1100-leaf trees whose frames coded
        // 2-3% smaller fail the palette gate.
        Some(price) => {
            debug_assert_eq!(tree.nodes.len().div_ceil(2), num_ctx as usize);
            pruned_estimate(&tree, sample_scale, price)
        }
        None => {
            let overhead = tree_tokens.len() as f64 * 10.0 + clusters_bits + num_ctx as f64 * 8.0;
            tree.est_bits * sample_scale + overhead
        }
    };
    let flat_real = tree.flat_bits * sample_scale;
    let mut leaf_offset = vec![0; num_ctx as usize];
    for (node, &ctx) in tree.nodes.iter().zip(&leaf_ctx) {
        if let MaNode::Leaf { offset, .. } = *node
            && ctx != u32::MAX
        {
            leaf_offset[ctx as usize] = offset;
        }
    }
    let estimated_savings = 1.0 - tree.est_bits / tree.flat_bits.max(f64::MIN_POSITIVE);
    LearnedCandidate {
        tree,
        tree_tokens,
        leaf_ctx,
        leaf_offset,
        num_ctx,
        est_real,
        flat_real,
        estimated_savings,
        constant_ctx: None,
        raced: None,
        continued: false,
    }
}

/// Parameters of a final learn: `MA_FINAL_SPLIT_COST_BITS`.
fn ma_learn_params_final(
    min_symbol: u32,
    max_leaves: usize,
    max_candidates: usize,
    split_scale: f64,
    use_wp: bool,
    modal_offsets: bool,
) -> MaLearnParams {
    let mut params = ma_learn_params(
        min_symbol,
        max_leaves,
        max_candidates,
        split_scale,
        use_wp,
        modal_offsets,
    );
    params.split_cost_bits = MA_FINAL_SPLIT_COST_BITS / split_scale as f32;
    params
}

pub(super) fn ma_learn_params(
    min_symbol: u32,
    max_leaves: usize,
    max_candidates: usize,
    split_scale: f64,
    use_wp: bool,
    modal_offsets: bool,
) -> MaLearnParams {
    MaLearnParams {
        alphabet: min_symbol as usize,
        max_leaves,
        split_cost_bits: MA_SPLIT_COST_BITS / split_scale as f32,
        min_node: MA_MIN_NODE_SAMPLES,
        allow_wp: use_wp,
        allowed_preds: u16::MAX,
        flat_preds: crate::lossless::predictor::FLAT_PREDICTOR_MASK,
        side_preds: MA_SIDE_PREDS,
        max_candidates,
        modal_offsets,
        // Palette index sources keep the flat cost: their splits sit on
        // small index values already, and the lower base overgrows them.
        threshold_cost: !modal_offsets,
        lookahead: 0,
        prune_leaf_bits: 0.0,
        channel_first: true,
        no_wp_channels: MA_NO_WP_CHANNELS,
        index_first_depth: 0,
        shared_tables: None,
        fine_candidates: MA_FINE_CANDIDATES,
    }
}

/// `MaSource::value_tree`: Zero-predictor leaves without offsets. Applied
/// after `with_ma_prune`, whose growth settings stay.
pub(super) fn with_value_tree(mut params: MaLearnParams, value_tree: bool) -> MaLearnParams {
    if value_tree {
        params.allowed_preds = 1 << crate::ma_tree::PRED_ZERO;
        params.modal_offsets = false;
        params.allow_wp = false;
    }
    params
}

/// `MaSource::index_first_depth`.
pub(super) fn with_index_first(mut params: MaLearnParams, depth: u16) -> MaLearnParams {
    params.index_first_depth = depth;
    params
}

/// A final learn of a palette index source (`modal_offsets`) grows then
/// prunes (`MaLearnParams::prune_leaf_bits`); RCT sources keep best-first
/// growth.
pub(super) fn with_ma_prune(mut params: MaLearnParams, split_scale: f64) -> MaLearnParams {
    if params.modal_offsets {
        params.split_cost_bits = MA_PRUNE_SPLIT_COST_BITS / split_scale as f32;
        params.min_node = MA_PRUNE_MIN_NODE_SAMPLES;
        params.prune_leaf_bits = MA_PRUNE_LEAF_BITS / split_scale as f32;
    }
    params
}

/// `finish_ma_candidate`'s per-context price of a tree learned with
/// `params`: a pruned tree's own leaf cost (image domain), else `None`.
pub(super) fn ma_leaf_price(params: &MaLearnParams, split_scale: f64) -> Option<f64> {
    (params.prune_leaf_bits > 0.0).then_some(params.prune_leaf_bits as f64 * split_scale)
}

fn learn_ma_coarse(
    source: &MaSource<'_>,
    mut samples: MaSamples,
    total_samples: usize,
    stride: usize,
    min_symbol: u32,
    use_wp: bool,
    mode: LearnMode,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<CoarseLearn> {
    let max_leaves = match mode {
        LearnMode::Full | LearnMode::CompareWp => source.max_leaves(),
        _ => MA_COARSE_MAX_LEAVES,
    };
    let max_candidates = source.max_candidates();
    let leaf_offsets = matches!(source.transform, MaTransform::Rct(_));
    let value_tree = source.value_tree;
    let index_first_depth = source.index_first_depth();
    if samples.len() < 4 * MA_MIN_NODE_SAMPLES {
        return None;
    }
    if total_samples <= MA_COARSE_TARGET_SAMPLES {
        let best_first = || {
            with_index_first(
                with_value_tree(
                    ma_learn_params(
                        min_symbol,
                        max_leaves,
                        max_candidates,
                        stride as f64,
                        use_wp,
                        !leaf_offsets,
                    ),
                    value_tree,
                ),
                index_first_depth,
            )
        };
        let mut params = with_value_tree(with_ma_prune(best_first(), stride as f64), value_tree);
        let pruned = params.prune_leaf_bits > 0.0;
        // A source sampled in full here has no final learn and takes that
        // learn's split cost. Its tree goes to the frame race without the
        // gate, whose overhead model is for trees of large frames: a 32 px
        // photo's 9 contexts were priced at 2400 bits and cost 460, which
        // left the frame to a fixed tree 4 % larger.
        let whole = !pruned && stride == 1;
        if whole {
            params.split_cost_bits = MA_FINAL_SPLIT_COST_BITS;
        }
        let leaf_price = ma_leaf_price(&params, stride as f64);
        let tree = learn_ma_tree(&samples, params, pool, scratch);
        if whole {
            if tree.est_bits.partial_cmp(&tree.flat_bits) != Some(std::cmp::Ordering::Less) {
                return None;
            }
            let mut candidate = finish_ma_candidate(tree, 1.0, leaf_price);
            if leaf_offsets {
                candidate.set_leaf_offsets(&samples, 4);
            }
            return Some(CoarseLearn {
                samples,
                total_samples,
                stride,
                max_candidates,
                leaf_offsets,
                value_tree,
                index_first_depth,
                candidate,
                deepen: false,
            });
        }
        let candidate = match gate_ma_tree(
            tree,
            stride as f64,
            leaf_offsets.then_some(&samples),
            leaf_price,
        ) {
            Some(candidate) => candidate,
            // A pruned tree can keep more contexts than the gate's overhead
            // allows a small source (a glyph atlas: 158 contexts priced at
            // 58.5 K bits against 57.7 K flat), which would hand the source
            // to the fixed trees at three times the size; the best-first
            // tree stands in.
            None if pruned => gate_ma_tree(
                learn_ma_tree(&samples, best_first(), pool, scratch),
                stride as f64,
                leaf_offsets.then_some(&samples),
                None,
            )?,
            None => return None,
        };
        return Some(CoarseLearn {
            samples,
            total_samples,
            stride,
            max_candidates,
            leaf_offsets,
            value_tree,
            index_first_depth,
            candidate,
            deepen: false,
        });
    }
    let coarse_scale = stride as f64 * total_samples as f64 / MA_COARSE_TARGET_SAMPLES as f64;
    let params = with_index_first(
        with_value_tree(
            ma_learn_params(
                min_symbol,
                MA_COARSE_MAX_LEAVES,
                max_candidates,
                coarse_scale,
                use_wp,
                !leaf_offsets,
            ),
            value_tree,
        ),
        index_first_depth,
    );
    let coarse_tree = if samples.len() == total_samples {
        let indices = samples.evenly_sampled_indices(MA_COARSE_TARGET_SAMPLES);
        learn_ma_tree_indexed(&samples, indices, params, pool, scratch)
    } else if matches!(mode, LearnMode::CompareWp) && use_wp {
        // The second trial needs the selected rows in their original order.
        learn_ma_tree(&samples, params, pool, scratch)
    } else {
        // The compact ranking materialized precisely this selection.
        // A later deepening takes fresh rows, so partition these in place.
        debug_assert_eq!(samples.len(), MA_COARSE_TARGET_SAMPLES);
        learn_ma_tree_in_place(&mut samples, params, pool, scratch)
    };
    let candidate = gate_ma_tree(coarse_tree, coarse_scale, None, None)?;
    let coarse_leaves = candidate.tree.nodes.len().div_ceil(2);
    let coarse_savings = 1.0 - candidate.est_real / candidate.flat_real;
    let deepen = coarse_leaves >= MA_DEEPEN_MIN_LEAVES && coarse_savings >= MA_DEEPEN_MIN_SAVINGS;
    Some(CoarseLearn {
        samples,
        total_samples,
        stride,
        max_candidates,
        leaf_offsets,
        value_tree,
        index_first_depth,
        candidate,
        deepen,
    })
}

/// Share of the flat estimate a deep tree must save, before its header, to
/// be raced on coded size when the header model fails it.
const MA_RACE_MIN_SAVINGS: f64 = 0.05;

/// Second stage: re-score the coarse tree on the full probe and keep growing
/// it, falling back to the coarse tree when the deep one fails its gate (and
/// carrying the deep one along when it is worth racing).
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_ma_learn(
    speed: crate::Speed,
    coarse: CoarseLearn,
    min_symbol: u32,
    use_wp: bool,
    max_leaves: usize,
    continuation_cap: Option<f64>,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> LearnedCandidate {
    if !coarse.deepen {
        return coarse.candidate;
    }
    let mut params = with_value_tree(
        with_ma_prune(
            ma_learn_params_final(
                min_symbol,
                max_leaves,
                coarse.max_candidates,
                coarse.stride as f64,
                use_wp,
                !coarse.leaf_offsets,
            ),
            coarse.stride as f64,
        ),
        coarse.value_tree,
    );
    params.index_first_depth = coarse.index_first_depth;
    if !speed.effort().tree_deep_final && coarse.stride > 1 {
        params.max_leaves = params.max_leaves.min(MA_LITE_MAX_LEAVES);
        params.max_candidates = params.max_candidates.min(MA_LITE_CANDIDATES);
    }
    // Palette index sources keep the narrow side search: like extra split
    // candidates, it overfits their near-deterministic contexts.
    if coarse.leaf_offsets && speed.effort().tree_wide_side_preds() {
        params.side_preds = MA_WIDE_SIDE_PREDS;
    }
    // A leaf budget past `MA_MAX_LEAVES` is a large photo under
    // `tree_photo_plan`: it learns with Slow's tools but keeps the
    // lookahead (six 18-24 MP photos 0.3 % smaller, 2.7 MP ones 0.18 %).
    if speed.effort().tree_lookahead() || max_leaves > MA_MAX_LEAVES {
        params.lookahead = MA_LOOKAHEAD_CANDIDATES;
    }
    let leaf_price = ma_leaf_price(&params, coarse.stride as f64);
    let scale = coarse.stride as f32;
    // Slow and slower only: at Medium the phase halved the decode speed of
    // two line drawings (their estimates pick the frame there).
    params.shared_tables = speed.effort().tree_dense_sampling.then_some(SharedTables {
        tables: MA_SHARED_TABLES,
        new_table_bits: MA_SHARED_NEW_TABLE_BITS,
        own_bits: MA_SHARED_OWN_BITS / scale,
        split_cost_bits: MA_SHARED_SPLIT_COST_BITS / scale,
        min_node: MA_SHARED_MIN_NODE_SAMPLES,
        max_bits_per_sample: MA_SHARED_MAX_BITS_PER_VALUE,
    });
    // A strong reduction from the first 32 leaves indicates predictable
    // transitions. Keep the ordinary estimate for every tournament decision.
    let mut trial = None;
    let sample_scale = coarse.stride as f64;
    // The continuation is never used if the ordinary tree fails its flat
    // gate or this order cannot be written. Neither test affects ranking.
    let can_write = |tree: &LearnedTree| {
        let bits = pruned_estimate(tree, sample_scale, leaf_price.expect("pruned palette"));
        bits < tree.flat_bits * sample_scale && continuation_cap.is_some_and(|cap| bits <= cap)
    };
    let continuation = (continuation_cap.is_some()
        && speed == crate::Speed::Medium
        && params.modal_offsets
        && !coarse.leaf_offsets
        && params.shared_tables.is_none()
        && coarse.stride <= 5
        && params.max_leaves <= MA_MAX_LEAVES)
        .then_some(crate::ma_tree::PaletteContinuation {
            limit: 0.72 * coarse.candidate.est_real / coarse.stride as f64,
            max_leaves: 12_287.min(crate::coder_scratch::LZ77_MAX_CONTEXTS - 1),
            can_write: &can_write,
            trial: &mut trial,
        });
    let (deep_tree, samples, ranges) = deepen_ma_tree(
        coarse.samples,
        params,
        coarse.candidate.tree.clone(),
        continuation,
        pool,
        scratch,
    );
    let mut deep = finish_ma_candidate(deep_tree, coarse.stride as f64, leaf_price);
    let gated = deep.est_real < deep.flat_real;
    if !gated && deep.tree.est_bits >= deep.tree.flat_bits * (1.0 - MA_RACE_MIN_SAVINGS) {
        return coarse.candidate;
    }
    if coarse.leaf_offsets {
        deep.set_leaf_offsets_with_ranges(&samples, 4, Some(&ranges));
    }
    if gated {
        // Losing trials need neither BFS tokens nor leaf tables.
        if let Some(tree) = trial
            && pruned_estimate(&tree, sample_scale, leaf_price.expect("pruned palette"))
                < 0.98 * deep.est_real
        {
            deep.raced = Some(Box::new(finish_ma_candidate(
                tree,
                sample_scale,
                leaf_price,
            )));
            deep.continued = true;
        }
        return deep;
    }
    LearnedCandidate {
        raced: Some(Box::new(deep)),
        ..coarse.candidate
    }
}

/// Presets are ranked only when the weighted predictor matters to the
/// first-stage tree: at least this share of its rows reach a WP leaf, or at
/// least `WP_RANK_MIN_SPLIT_SHARE` of its splits test the WP-error property
/// (the preset shapes that property too: a line-art image splitting on it in
/// 20% of nodes lost 0.4% without the ranking). Text and UI trees do neither
/// (0-4% of rows, no such splits; photos route 27-75% of rows), and there the
/// other presets never changed the frame beyond a few bytes while their
/// sampling walks were a quarter to a third of the encode.
const WP_RANK_MIN_ROW_SHARE: f64 = 0.02;

const WP_RANK_MIN_SPLIT_SHARE: f64 = 0.15;

/// Whether the WP preset can matter to `stage`'s tree (see the gate above;
/// every 16th row is routed, so the row share is a gate, not a rate).
fn wp_matters(stage: &CoarseLearn) -> bool {
    let tree = &stage.candidate.tree;
    let (mut splits, mut wp_splits) = (0usize, 0usize);
    for node in &tree.nodes {
        if let crate::ma_tree::MaNode::Split { prop, .. } = node {
            splits += 1;
            wp_splits += usize::from(*prop as usize == PROP_WP as usize);
        }
    }
    if wp_splits as f64 >= WP_RANK_MIN_SPLIT_SHARE * splits as f64 && wp_splits > 0 {
        return true;
    }
    let mut rows = 0usize;
    let mut wp_rows = 0usize;
    for props in stage.samples.props.iter().step_by(16) {
        rows += 1;
        if tree.lookup(&props).1 as usize == crate::ma_tree::PRED_WEIGHTED {
            wp_rows += 1;
        }
    }
    wp_rows as f64 >= WP_RANK_MIN_ROW_SHARE * rows as f64
}

/// Rank the WP presets of `source` by their first-stage learns, starting
/// from `first` (the result already computed under `first_params`), the rest in order
/// of how often they win; a preset trailing the best first stage seen by
/// more than `RANK_COARSE_PRUNE` is dropped. Without `all_presets` only
/// `first` is scored. Returns (best bits, best coarse bits, preset) and, with
/// `keep_stage`, the preset's stage.
#[allow(clippy::too_many_arguments)]
pub(super) fn rank_presets(
    source: &MaSource<'_>,
    xsize: usize,
    ysize: usize,
    min_symbol: u32,
    use_wp: bool,
    first: Option<CoarseLearn>,
    first_params: WpParams,
    header_bits: &dyn Fn(WpParams) -> f64,
    all_presets: bool,
    layout: GroupLayout,
    sampling: (usize, usize),
    keep_stage: bool,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (f64, f64, WpParams, Option<CoarseLearn>) {
    let mut best_stage = None;
    let mut best_bits = f64::INFINITY;
    let mut best_coarse = f64::INFINITY;
    let mut best_params = first_params;
    let mut order: Vec<WpParams> = vec![first_params];
    if use_wp && all_presets && first.as_ref().is_none_or(wp_matters) {
        for &preset in [1usize, 2, 3, 0].iter().map(|&i| &WpParams::PRESETS[i]) {
            if preset != first_params {
                order.push(preset);
            }
        }
    }
    let mut first = first;
    // Once the WP gate has read the rows, avoid holding a full sample
    // buffer across competing trials. A winning tree can still be reused.
    if order.len() > 1
        && let Some(stage) = &mut first
    {
        stage.samples = MaSamples::with_capacity(0);
    }
    for preset in order {
        let stage = if preset == first_params {
            first.take()
        } else {
            // Only the first preset needs rows for wp_matters. Later
            // trials keep just the tree, even when the winner is reused.
            learn_ma_candidate(
                source,
                xsize,
                ysize,
                layout,
                min_symbol,
                preset,
                use_wp,
                LearnMode::RankOnly,
                sampling,
                pool,
                scratch,
            )
        };
        let Some(stage) = stage else {
            continue;
        };
        let coarse = stage.candidate.est_real + header_bits(preset);
        if coarse > best_coarse * RANK_COARSE_PRUNE {
            continue;
        }
        best_coarse = best_coarse.min(coarse);
        let bits = rank_bits(&stage) + header_bits(preset);
        if bits < best_bits {
            best_bits = bits;
            best_params = preset;
            best_stage = keep_stage.then_some(stage);
        }
    }
    (best_bits, best_coarse, best_params, best_stage)
}

/// Whether `source`'s final learn should take the dense sample budget
/// without the Weighted Predictor: the source can spare the predictor when
/// a pair of first-stage learns at the lite budget, with and without it,
/// are within `DENSE_NO_WP_MAX_COST`. `None` when the dense budget samples
/// no more than the ranking's: a source sampled in full has nothing to gain.
#[allow(clippy::too_many_arguments)]
pub(super) fn dense_no_wp_final(
    source: &MaSource<'_>,
    xsize: usize,
    ysize: usize,
    min_symbol: u32,
    wp_params: WpParams,
    layout: GroupLayout,
    rank_sampling: (usize, usize),
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<bool> {
    let sampled = source.sampled_values(&source.flat_planes());
    let stride = |(target, limit): (usize, usize)| ma_sample_stride(sampled, target, limit);
    if stride(rank_sampling) == stride(MA_DENSE_SAMPLING) {
        return None;
    }
    let Some(with_wp) = learn_ma_candidate(
        source,
        xsize,
        ysize,
        layout,
        min_symbol,
        wp_params,
        true,
        LearnMode::CompareWp,
        MA_LITE_SAMPLING,
        pool,
        scratch,
    ) else {
        return Some(false);
    };
    // Coarse learning partitions a copy, leaving the original samples in
    // order. Only property 15 and predictor 6 depend on WP, and the second
    // learn excludes both. Reuse all the other properties and tokens.
    let without = learn_ma_coarse(
        source,
        with_wp.samples,
        with_wp.total_samples,
        with_wp.stride,
        min_symbol,
        false,
        LearnMode::CompareWp,
        pool,
        scratch,
    );
    Some(without.is_some_and(|stage| {
        stage.candidate.est_real <= with_wp.candidate.est_real * DENSE_NO_WP_MAX_COST
    }))
}

/// The leaf cap for a small sample and which rows later stages will read.
#[derive(Clone, Copy)]
pub(super) enum LearnMode {
    /// Final learn, including any deepening.
    Full,
    /// Both lite trials need the same ordered coarse selection.
    CompareWp,
    /// Ranking with the coarse leaf cap. Keep all rows for reuse or WP ranking.
    RankAndKeep,
    /// Keep the ranking rows only for a full-resolution sample.
    RankKeepStrideOne,
    /// Keep the candidate without the sample rows.
    RankOnly,
}

/// Sample every stream of `source` under `layout` (group-local coordinates
/// and a fresh WP state per group, exactly as the decoder will see them) and
/// run the first learning stage. `None` when no tree is estimated to beat
/// the flat path.
#[allow(clippy::too_many_arguments)]
pub(super) fn learn_ma_candidate(
    source: &MaSource<'_>,
    xsize: usize,
    ysize: usize,
    layout: GroupLayout,
    min_symbol: u32,
    wp_params: WpParams,
    use_wp: bool,
    mode: LearnMode,
    sampling: (usize, usize),
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<CoarseLearn> {
    let (samples, total_samples, stride) = sample_ma_source(
        source, xsize, ysize, layout, wp_params, use_wp, mode, sampling, pool, scratch,
    );
    let mut stage = learn_ma_coarse(
        source,
        samples,
        total_samples,
        stride,
        min_symbol,
        use_wp,
        mode,
        pool,
        scratch,
    )?;
    if !mode.keep_rows(stride) && !matches!(mode, LearnMode::CompareWp) {
        stage.samples = MaSamples::with_capacity(0);
    }
    Some(stage)
}

impl LearnMode {
    fn keep_rows(self, stride: usize) -> bool {
        match self {
            LearnMode::Full | LearnMode::RankAndKeep => true,
            LearnMode::RankKeepStrideOne => stride == 1,
            LearnMode::CompareWp | LearnMode::RankOnly => false,
        }
    }
}

/// Materialize the rows for a fresh learn or for deepening a ranked tree.
#[allow(clippy::too_many_arguments)]
fn sample_ma_source(
    source: &MaSource<'_>,
    xsize: usize,
    ysize: usize,
    layout: GroupLayout,
    wp_params: WpParams,
    use_wp: bool,
    mode: LearnMode,
    (target_samples, full_sample_limit): (usize, usize),
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (MaSamples, usize, usize) {
    let gdim = layout.dim();
    let xsize_groups = xsize.div_ceil(gdim);
    let num_groups = xsize_groups * ysize.div_ceil(gdim);
    let placement = source.placement(layout, num_groups == 1);
    let flat = source.flat_planes();
    let stride = ma_sample_stride(
        source.sampled_values(&flat),
        target_samples,
        full_sample_limit,
    );

    // Sampling jobs: global streams first, then group-major / channel-minor.
    struct Job<'a> {
        channel: usize,
        chan_id: u32,
        stream: i32,
        refs: Vec<MaRefPlane<'a>>,
        group_override: Option<usize>,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        stride: usize,
    }
    let flat_stride = (stride * FLAT_PLANE_STRIDE_MUL) | 1;
    let job_stride = |channel: usize| {
        if flat[channel] { flat_stride } else { stride }
    };
    let num_dc_groups = xsize.div_ceil(layout.lf_dim()) * ysize.div_ceil(layout.lf_dim());
    let mut jobs: Vec<Job> = Vec::new();
    // A packed palette has two meta channels of a few samples each. A
    // subsampled learn keeps one of them or none, and a node holding a
    // single stray sample of another channel may only split on the channel,
    // which never pays: the tree would stop at its root. Their values code
    // under whatever leaves the index image's tree routes them to.
    // Level palettes are a few hundred samples beside a photograph's
    // planes and code under the first color channels' leaves as well.
    let skip_meta = matches!(source.transform, MaTransform::PackedPalette { .. })
        || !source.level_palettes.is_empty();
    for p in placement.iter().filter(|p| p.global) {
        let ch = &source.channels[p.channel];
        if ch.constant.is_some() || (skip_meta && ch.meta) {
            continue;
        }
        jobs.push(Job {
            channel: p.channel,
            chan_id: p.chan_id,
            stream: 0,
            refs: source.ref_planes(&placement, p, 0, 0),
            group_override: None,
            x0: 0,
            y0: 0,
            w: ch.w,
            h: ch.h,
            stride: job_stride(p.channel),
        });
    }
    if num_groups > 1 {
        for group_index in 0..num_groups {
            let x0 = (group_index % xsize_groups) * source.group_columns(gdim);
            let y0 = (group_index / xsize_groups) * source.group_rows(gdim);
            if let Some(over) = source.group_override(group_index) {
                // A palettised group codes its own channels whole; reference
                // properties would compare a color table with an index
                // plane, so it has none.
                for (channel, ch) in over.channels.iter().enumerate() {
                    jobs.push(Job {
                        channel,
                        chan_id: channel as u32,
                        stream: ac_stream_id(num_dc_groups, group_index),
                        refs: Vec::new(),
                        group_override: Some(group_index),
                        x0: 0,
                        y0: 0,
                        w: ch.w,
                        h: ch.h,
                        stride,
                    });
                }
                continue;
            }
            for p in placement.iter().filter(|p| !p.global) {
                let ch = &source.channels[p.channel];
                if ch.constant.is_some() {
                    continue;
                }
                jobs.push(Job {
                    channel: p.channel,
                    chan_id: p.chan_id,
                    stream: ac_stream_id(num_dc_groups, group_index),
                    refs: source.ref_planes(&placement, p, x0, y0),
                    group_override: None,
                    x0,
                    y0,
                    w: source.group_columns(gdim).min(ch.w - x0),
                    h: source.group_rows(gdim).min(ch.h - y0),
                    stride: job_stride(p.channel),
                });
            }
        }
    }

    // Each job owns a disjoint range in the final sample arrays. The rotating
    // row phase gives this exact count, including narrow and partial groups.
    let counts: Vec<usize> = jobs
        .iter()
        .map(|job| ma_channel_sample_count(job.w, job.h, job.stride))
        .collect();
    let total_samples = counts.iter().sum::<usize>();
    let keep_rows = mode.keep_rows(stride);
    // Match the indexed learner even on platforms where its usize product
    // or u32 ordinal could overflow. Use that path unchanged in those cases.
    let compact = !keep_rows
        && total_samples > MA_COARSE_TARGET_SAMPLES
        && u32::try_from(total_samples).is_ok()
        && total_samples
            .checked_mul(MA_COARSE_TARGET_SAMPLES - 1)
            .is_some();
    let stored = if compact {
        MA_COARSE_TARGET_SAMPLES
    } else {
        total_samples
    };
    let leaf_offsets = matches!(source.transform, MaTransform::Rct(_));
    let mut samples = MaSamples {
        props: crate::ma_tree::MaProperties::zeroed(stored),
        tok: vec![[0; NUM_MA_PREDS]; stored],
        // RCT trees fit leaf offsets from routed residual symbols. Only the
        // modal leaves of other sources need the original sample value.
        val: if leaf_offsets {
            Vec::new()
        } else {
            vec![0; stored]
        },
    };
    loop {
        let overflow = crate::ma_tree::with_ma_properties!(&mut samples.props, |props| {
            let mut props = props.as_mut_slice();
            let mut tok = samples.tok.as_mut_slice();
            let mut val = samples.val.as_mut_slice();
            let mut ranges = Vec::with_capacity(jobs.len());
            let mut start = 0;
            for &count in &counts {
                let (window, selected) = if compact {
                    SampleWindow::coarse(start, count, total_samples)
                } else {
                    (SampleWindow::ALL, count)
                };
                start += count;
                let (p, rest_p) = props.split_at_mut(selected);
                let (t, rest_t) = tok.split_at_mut(selected);
                let (v, rest_v) = val.split_at_mut(if leaf_offsets { 0 } else { selected });
                ranges.push((p, t, v, false, window));
                (props, tok, val) = (rest_p, rest_t, rest_v);
            }
            pool.steal_for_each_mut(scratch, &mut ranges, |i, range, _scratch| {
                let job = &jobs[i];
                let (props, tokens, values, overflow, window) = range;
                if props.is_empty() {
                    return;
                }
                let ch = source.channel_at(job.group_override, job.channel);
                let mut rows = props.iter_mut().zip(tokens.iter_mut());
                let mut values = values.iter_mut();
                with_ma_pixels!(ch, |pixels| sample_channel_window(
                    |y| &pixels[(job.y0 + y) * ch.w + job.x0..][..job.w],
                    job.w,
                    job.h,
                    job.chan_id,
                    job.stream,
                    &job.refs,
                    wp_params,
                    use_wp,
                    job.stride,
                    *window,
                    |p, t, v| {
                        let (props, tok) = rows.next().expect("sample count");
                        if !crate::ma_tree::write_property_row(props, p) {
                            // The wide retry will regenerate this entire job.
                            *overflow = true;
                            return false;
                        }
                        *tok = t;
                        if let Some(val) = values.next() {
                            *val = v;
                        }
                        true
                    },
                ));
                debug_assert!(*overflow || rows.next().is_none());
                debug_assert!(*overflow || values.next().is_none());
            });
            ranges.iter().any(|range| range.3)
        });
        if !overflow {
            break;
        }
        // Retrying in wide storage preserves the exact sampling phases and
        // order. Release the narrow buffer before allocating its replacement;
        // the wide fallback does not keep both full property arrays alive.
        samples.props = crate::ma_tree::MaProperties::Wide(Vec::new());
        samples.props = crate::ma_tree::MaProperties::Wide(vec![[0; NUM_STORED_PROPS]; stored]);
    }
    (samples, total_samples, stride)
}

/// A ranking candidate whose 32-leaf coarse estimate trails the best coarse
/// estimate seen so far by more than this is not scored further.
pub(super) const RANK_COARSE_PRUNE: f64 = 1.005;

/// Estimated bits of a ranking learn: its first stage, or the flat
/// alternative when the tree does not qualify. Deepening the ranking learns
/// to 96 leaves first ranked no better than the 32-leaf stage (Kodak
/// +0.003%, a UI screenshot −2.0%) and cost a quarter of the encode.
pub(super) fn rank_bits(stage: &CoarseLearn) -> f64 {
    stage.candidate.est_real.min(stage.candidate.flat_real)
}

/// First learning stage under every layout, second stage for the preferred
/// (first) layout and for any later layout whose first stage already
/// estimates smaller; the full estimates pick the winner. Layouts are
/// processed one at a time so a single sample set is alive. `coarse_limit`
/// prunes a source by its first stage, `final_limit` by its first complete
/// layout. `first_stage`, when given, is the first layout's stage.
#[allow(clippy::too_many_arguments)]
pub(super) fn learn_best_layout(
    speed: crate::Speed,
    source: &MaSource<'_>,
    xsize: usize,
    ysize: usize,
    layouts: &[GroupLayout],
    min_symbol: u32,
    wp_params: WpParams,
    use_wp: bool,
    coarse_limit: f64,
    final_limit: f64,
    continuation_cap: Option<f64>,
    deepen_all: bool,
    sampling: (usize, usize),
    mut first_stage: Option<CoarseLearn>,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<(GroupLayout, LearnedCandidate, f64)> {
    let mut best_coarse_est = f64::INFINITY;
    let mut learned: Option<(GroupLayout, LearnedCandidate)> = None;
    for (index, &layout) in layouts.iter().enumerate() {
        // A source whose complete first layout already trails `final_limit`
        // cannot be written (the palette candidate against the RGB frame's
        // final estimate); its other layouts are not learned.
        if index > 0
            && let Some((_, best)) = &learned
            && best.est_real > final_limit
        {
            break;
        }
        let stage = first_stage.take().or_else(|| {
            learn_ma_candidate(
                source,
                xsize,
                ysize,
                layout,
                min_symbol,
                wp_params,
                use_wp,
                LearnMode::Full,
                sampling,
                pool,
                scratch,
            )
        });
        let Some(mut stage) = stage else {
            continue;
        };
        let coarse_est = stage.candidate.est_real;
        // A source whose first stage already trails `coarse_limit` is not
        // deepened (the palette candidate against the RGB one). Between this
        // source's own layouts the coarse estimate mis-ranks palette index
        // images (it prefers 1024 where the accurate estimate prefers 256, a
        // ~4% loss), so `deepen_all` sources deepen every layout and pick by
        // the final estimate; photos keep the cheap coarse prune.
        let layout_pruned = index > 0 && !deepen_all && coarse_est > best_coarse_est;
        if coarse_est > coarse_limit || layout_pruned {
            best_coarse_est = best_coarse_est.min(coarse_est);
            continue;
        }
        best_coarse_est = best_coarse_est.min(coarse_est);
        // A compact ranking retained the tree but discarded its rows.
        // Only a surviving tree that deepens needs the full sample set.
        if stage.deepen && stage.samples.len() == 0 {
            let (samples, total, stride) = sample_ma_source(
                source,
                xsize,
                ysize,
                layout,
                wp_params,
                use_wp,
                LearnMode::Full,
                sampling,
                pool,
                scratch,
            );
            debug_assert_eq!((total, stride), (stage.total_samples, stage.stride));
            stage.samples = samples;
        }
        let cand = finish_ma_learn(
            speed,
            stage,
            min_symbol,
            use_wp,
            source.max_leaves(),
            continuation_cap,
            pool,
            scratch,
        );
        if learned
            .as_ref()
            .is_none_or(|(_, best)| cand.est_real < best.est_real)
        {
            learned = Some((layout, cand));
        }
    }
    learned.map(|(layout, cand)| (layout, cand, best_coarse_est))
}

#[cfg(test)]
fn assert_same_stage(a: &CoarseLearn, b: &CoarseLearn) {
    assert_eq!(a.total_samples, b.total_samples);
    assert_eq!(a.stride, b.stride);
    assert_eq!(a.max_candidates, b.max_candidates);
    assert_eq!(a.leaf_offsets, b.leaf_offsets);
    assert_eq!(a.value_tree, b.value_tree);
    assert_eq!(a.index_first_depth, b.index_first_depth);
    assert_eq!(a.deepen, b.deepen);
    let (a, b) = (&a.candidate, &b.candidate);
    assert_eq!(a.tree.nodes, b.tree.nodes);
    assert_eq!(a.leaf_ctx, b.leaf_ctx);
    assert_eq!(a.leaf_offset, b.leaf_offset);
    assert_eq!(a.tree.est_bits.to_bits(), b.tree.est_bits.to_bits());
    assert_eq!(a.tree.flat_bits.to_bits(), b.tree.flat_bits.to_bits());
    assert_eq!(a.est_real.to_bits(), b.est_real.to_bits());
    assert_eq!(a.flat_real.to_bits(), b.flat_real.to_bits());
}

#[test]
fn flat_cost_respects_channel_and_predictor_masks() {
    use crate::ma_tree::{NUM_MA_PROPS, PRED_WEIGHTED, PRED_ZERO};
    // Each channel has one symbol per predictor, so only raw bits cost.
    // Left and Top exchange their two- and three-bit symbols across channels.
    let mut samples = MaSamples::new();
    for c in 0..2 {
        let mut props = [0; NUM_MA_PROPS];
        props[0] = c as i32;
        let mut tok = [24; NUM_MA_PREDS];
        tok[1 + c] = 16;
        tok[2 - c] = 20;
        tok[PRED_WEIGHTED] = 0;
        samples.push(props, tok);
    }
    let pool = ThreadPool::new(1);
    let mut scratch = CoderScratch::default();
    let mut cost = |p| learn_ma_tree(&samples, p, &pool, &mut scratch).flat_bits;
    let mut p = ma_learn_params(64, 1, 16, 1.0, true, false);
    assert_eq!(cost(p), 0.0);
    p.allow_wp = false;
    assert_eq!(cost(p), 4.0);
    p.allowed_preds = 1 << 1;
    assert_eq!(cost(p), 5.0);
    // Zero has no overlap with the flat mask, so the learner keeps its set.
    p.allowed_preds = 1 << PRED_ZERO;
    assert_eq!(cost(p), 8.0);
}

#[test]
fn partitioned_offsets_match_routing_across_leaf_boundaries() {
    // Four 257-row leaves put the first sample of each on a different phase.
    let mut samples = MaSamples::new();
    for i in 0..4 * 257 {
        let mut props = [0; crate::ma_tree::NUM_MA_PROPS];
        props[8] = i % 4;
        samples.push(props, [props[8] as u8 + 1; NUM_MA_PREDS]);
    }
    let seed = LearnedTree {
        nodes: vec![
            MaNode::Split {
                prop: 8,
                val: 1,
                gt: 1,
                le: 2,
            },
            MaNode::Leaf { pred: 0, offset: 0 },
            MaNode::Leaf { pred: 0, offset: 0 },
        ],
        est_bits: 0.0,
        flat_bits: 0.0,
    };
    let mut params = ma_learn_params(64, 4, 16, 1.0, false, false);
    params.prune_leaf_bits = 10.0;
    let (tree, mut samples, ranges) = deepen_ma_tree(
        samples,
        params,
        seed,
        None,
        &ThreadPool::new(4),
        &mut CoderScratch::default(),
    );
    let (_, ctx, n) = emit_learned_tree(&tree);
    assert_eq!(n, 4);
    // Give the globally selected rows a distinct residual after partitioning.
    for (i, tok) in samples.tok.iter_mut().enumerate() {
        let (node, pred) = tree.lookup(&samples.props.get(i));
        assert!(ranges.rows(node as usize).contains(&i));
        tok[pred as usize] = if i % 4 == 0 { 6 } else { 3 };
    }
    let expected = leaf_offsets(&tree, &ctx, n, &samples, 4, None);
    assert_eq!(expected, [3; 4]);
    assert_eq!(
        leaf_offsets(&tree, &ctx, n, &samples, 4, Some(&ranges)),
        expected
    );
}

#[test]
fn ranked_rows_match_fresh_coarse_learning_with_and_without_wp() {
    use crate::ma_tree::{NUM_MA_PROPS, PRED_WEIGHTED};
    let mut scratch = CoderScratch::default();
    let pool = ThreadPool::new(1);
    let samples = |wp| {
        let mut rows = MaSamples::new();
        for i in 0..=MA_COARSE_TARGET_SAMPLES {
            let class = i % 2;
            let mut props = [0; NUM_MA_PROPS];
            // The WP property separates the classes perfectly, the north
            // value only approximately. WP also forces wide storage.
            props[6] = (class ^ usize::from(i % 64 == 0)) as i32;
            props[4] = props[6];
            let mut tokens = [32; NUM_MA_PREDS];
            tokens[[1, 5][class]] = 0;
            if wp {
                props[15] = (class as i32) << 16;
                tokens[PRED_WEIGHTED] = class as u8;
            }
            rows.push(props, tokens);
        }
        rows
    };
    let image = crate::image::Image3Si::new(1, 1);
    let source = super::ma_source::rgb_ma_source(&image, None, 1, 6, None, 3, None);
    let mut learn = |rows: MaSamples, wp, mode| {
        let count = rows.len();
        learn_ma_coarse(&source, rows, count, 1, 64, wp, mode, &pool, &mut scratch).unwrap()
    };
    let ranked = learn(samples(true), true, LearnMode::RankAndKeep);
    let fresh = learn(samples(true), true, LearnMode::Full);
    assert_same_stage(&ranked, &fresh);
    assert_eq!(ranked.samples.props, fresh.samples.props);
    assert_eq!(ranked.samples.tok, fresh.samples.tok);
    let reused = learn(ranked.samples, false, LearnMode::CompareWp);
    let fresh = learn(samples(false), false, LearnMode::Full);
    assert_same_stage(&reused, &fresh);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn winning_wp_stage_matches_fresh_learn() {
    let (w, h) = (320, 224);
    let mut image = crate::image::Image3Si::new(w, h);
    let mut state = 17u32;
    for y in 0..h {
        for (x, v) in image.plane_row_mut(0, y).iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = if x < w / 2 { 0 } else { (state >> 24) as i32 };
        }
    }
    let source = super::ma_source::rgb_ma_source(&image, None, w, 0, None, 1, None);
    let pool = ThreadPool::new_lossless(1);
    let mut scratch = CoderScratch::lossless();
    let learn = |params, mode, scratch: &mut CoderScratch| {
        learn_ma_candidate(
            &source,
            w,
            h,
            GroupLayout::DEFAULT,
            64,
            params,
            true,
            mode,
            MA_LITE_SAMPLING,
            &pool,
            scratch,
        )
        .unwrap()
    };
    // With no first stage (the flat path won), the search must choose
    // among the compact trials. Otherwise let the first preset stand.
    for keep_first in [true, false] {
        let first =
            keep_first.then(|| learn(WpParams::DEFAULT, LearnMode::RankAndKeep, &mut scratch));
        let (_, _, params, stage) = rank_presets(
            &source,
            w,
            h,
            64,
            true,
            first,
            WpParams::DEFAULT,
            &|_| 0.0,
            !keep_first,
            GroupLayout::DEFAULT,
            MA_LITE_SAMPLING,
            true,
            &pool,
            &mut scratch,
        );
        assert_eq!(params == WpParams::DEFAULT, keep_first);
        let stage = stage.unwrap();
        let fresh = learn(params, LearnMode::Full, &mut scratch);
        assert_same_stage(&stage, &fresh);
        if keep_first {
            assert_eq!(stage.samples.props, fresh.samples.props);
            assert_eq!(stage.samples.tok, fresh.samples.tok);
        } else {
            assert_eq!(stage.samples.len(), 0);
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn score_only_ranking_matches_retained_multigroup_rows() {
    use super::ma_source::rgb_ma_source;
    use crate::image::Image3Si;
    let (w, h) = (517, 287);
    let mut image = Image3Si::new(w, h);
    let mut state = 17u32;
    for c in 0..2 {
        for y in 0..h {
            for (x, v) in image.plane_row_mut(c, y).iter_mut().enumerate() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = if (x / 64 + y / 64 + c) % 2 == 0 {
                    0
                } else {
                    (state >> 24) as i32 - 128
                };
            }
        }
    }
    // The third plane has its own flat-plane stride.
    let source = rgb_ma_source(&image, None, w, 6, None, 3, None);
    let pool = ThreadPool::new_lossless(2);
    let mut scratch = CoderScratch::lossless();
    for budget in [MA_LITE_SAMPLING, (1 << 17, 1 << 17)] {
        let mut rank = |mode, use_wp| {
            learn_ma_candidate(
                &source,
                w,
                h,
                GroupLayout::DEFAULT,
                64,
                WpParams::DEFAULT,
                use_wp,
                mode,
                budget,
                &pool,
                &mut scratch,
            )
        };
        let kept = rank(LearnMode::RankAndKeep, true).expect("retained reference should beat flat");
        let score = rank(LearnMode::RankOnly, true).expect("compact learn should beat flat");
        assert!(kept.samples.len() > MA_COARSE_TARGET_SAMPLES);
        assert_eq!(score.samples.len(), 0);
        assert_same_stage(&kept, &score);

        let pair = rank(LearnMode::CompareWp, true).unwrap();
        assert_eq!(pair.samples.len(), MA_COARSE_TARGET_SAMPLES);
        assert_same_stage(&kept, &pair);
        let fresh = rank(LearnMode::Full, false).unwrap();
        let reused = learn_ma_coarse(
            &source,
            pair.samples,
            pair.total_samples,
            pair.stride,
            64,
            false,
            LearnMode::CompareWp,
            &pool,
            &mut scratch,
        )
        .unwrap();
        assert_same_stage(&fresh, &reused);

        // Both gates agreed above. Exercise the second stage explicitly
        // even when this image would stop at the coarse tree.
        let mut finish = |mut stage: CoarseLearn| {
            stage.deepen = true;
            let (_, candidate, coarse) = learn_best_layout(
                crate::Speed::Slow,
                &source,
                w,
                h,
                &[GroupLayout::DEFAULT],
                64,
                WpParams::DEFAULT,
                true,
                f64::INFINITY,
                f64::INFINITY,
                None,
                false,
                budget,
                Some(stage),
                &pool,
                &mut scratch,
            )
            .unwrap();
            (candidate, coarse.to_bits())
        };
        let (expected, expected_coarse) = finish(kept);
        let (actual, actual_coarse) = finish(score);
        assert_eq!(actual_coarse, expected_coarse);
        assert_eq!(actual.tree.nodes, expected.tree.nodes);
        assert_eq!(
            actual.tree.est_bits.to_bits(),
            expected.tree.est_bits.to_bits()
        );
        assert_eq!(
            actual.tree.flat_bits.to_bits(),
            expected.tree.flat_bits.to_bits()
        );
        assert_eq!(actual.leaf_offset, expected.leaf_offset);
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn discarded_wide_property_does_not_change_coarse_scores() {
    use crate::ma_tree::MaProperties;
    let (w, h) = (512, 256);
    let mut image = crate::image::Image3Si::new(w, h);
    let mut state = 19u32;
    for y in 0..h {
        for (x, v) in image.plane_row_mut(0, y).iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = if x < w / 2 { 0 } else { (state >> 24) as i32 };
        }
    }
    // Only the last (odd) ordinal sees the outlier as its west neighbor.
    // The coarse selection keeps the even ordinals.
    image.plane_row_mut(0, h - 1)[w - 2] = 65535;
    let source = super::ma_source::rgb_ma_source(&image, None, w, 0, None, 1, None);
    let pool = ThreadPool::new_lossless(1);
    let mut scratch = CoderScratch::lossless();
    let mut rank = |mode| {
        learn_ma_candidate(
            &source,
            w,
            h,
            GroupLayout::LARGE,
            128,
            WpParams::DEFAULT,
            false,
            mode,
            MA_LITE_SAMPLING,
            &pool,
            &mut scratch,
        )
        .unwrap()
    };
    let kept = rank(LearnMode::RankAndKeep);
    let selected = rank(LearnMode::CompareWp);
    assert!(matches!(kept.samples.props, MaProperties::Wide(_)));
    assert!(matches!(selected.samples.props, MaProperties::Narrow(_)));
    assert_same_stage(&kept, &selected);
}
