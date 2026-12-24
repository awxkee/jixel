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

//! DC predictors, token collection, context trees and rate estimates.

use crate::bit_writer::BitWriter;
use crate::coder_scratch::DcPredictorScratch;
use crate::dc_group_data::DcGroupData;
use crate::entropy::{Token, f_log2, pack_signed};
use crate::static_entropy_codes::{
    K_CONTEXT_TREE_TOKENS, K_GRADIENT_CONTEXT_LUT, K_NUM_DC_CONTEXTS,
};
use crate::weighted_predictor::{WpNeighbors, WpParams, WpRowOffsets, WpState};

const K_NUM_TREE_CONTEXTS: usize = 6;

pub(super) const K_GRAD_RANGE_MID: i64 = 512;
pub(super) const K_GRAD_RANGE_MIN: i64 = 0;
pub(super) const K_GRAD_RANGE_MAX: i64 = 1023;

#[inline]
pub(super) fn clamped_gradient(n: i32, w: i32, l: i32) -> i32 {
    let mn = n.min(w);
    let mx = n.max(w);
    let g = (n as i64 + w as i64 - l as i64) as i32;
    g.clamp(mn, mx)
}

#[inline(always)]
fn visit_dc_prediction(
    wp: &mut WpState,
    visit: &mut impl FnMut(usize, i64, i64, WpNeighbors),
    x: usize,
    row: WpRowOffsets,
    value: i64,
    neighbors: WpNeighbors,
) {
    let weighted = wp.predict_and_update_flat_inlined(value, x, row, neighbors);
    let prop = (K_GRAD_RANGE_MID + wp.wp_prop).clamp(K_GRAD_RANGE_MIN, K_GRAD_RANGE_MAX) as usize;
    visit(prop, value, weighted, neighbors);
}

#[inline]
fn dc_gradient(neighbors: WpNeighbors) -> i64 {
    let WpNeighbors {
        north,
        west,
        north_west,
        ..
    } = neighbors;
    (north + west - north_west).clamp(north.min(west), north.max(west))
}

/// Per-leaf predictor selection for the DC plane, indexed by DC context.
pub(super) type DcPredictorChoice = [bool; K_NUM_DC_CONTEXTS];

pub(crate) const DC_PREDICTOR_WEIGHTED: DcPredictorChoice = [false; K_NUM_DC_CONTEXTS];
pub(super) const DC_PREDICTOR_GRADIENT: DcPredictorChoice = [true; K_NUM_DC_CONTEXTS];

/// Pick, for every DC leaf independently, whichever predictor codes its own
/// tokens in fewer bits. Both candidate streams share a context assignment, so
/// `wp[i]` and `grad[i]` differ only in value and the merged stream is a
/// per-token pick — no third tokenization pass.
pub(super) fn choose_dc_predictors(
    wp: &[Vec<Token>],
    grad: &[Vec<Token>],
    scratch: &mut DcPredictorScratch,
) -> DcPredictorChoice {
    // [candidate][context][symbol] counts, plus the raw extra bits per context.
    scratch.clear();
    let counts = &mut scratch.counts;
    let extra = &mut scratch.extra;
    for (cand, groups) in [wp, grad].into_iter().enumerate() {
        for token in groups.iter().flatten() {
            let (sym, nbits, _) = crate::entropy::uint_encode(token.value);
            let slot = cand * K_NUM_DC_CONTEXTS + token.context as usize;
            counts[slot][sym as usize] += 1;
            extra[slot] += nbits as u64;
        }
    }
    choose_dc_predictors_from_counts(scratch)
}

pub(super) fn choose_dc_predictors_from_counts(scratch: &DcPredictorScratch) -> DcPredictorChoice {
    let counts = &scratch.counts;
    let extra = &scratch.extra;
    let cost = |slot: usize, total: f64| -> f64 {
        let entropy: f64 = counts[slot]
            .iter()
            .filter(|&&n| n != 0)
            .map(|&n| f64::from(n) * f_log2(total / f64::from(n)))
            .sum();
        entropy + extra[slot] as f64
    };
    let mut choice = DC_PREDICTOR_WEIGHTED;
    for (ctx, out) in choice.iter_mut().enumerate() {
        // The per-context Shannon cost ignores the clustering the real code
        // applies afterward, and leaves with few tokens are exactly the ones
        // clustering folds into a neighbor. Require a population and a margin
        // so a leaf only flips when the saving survives that noise.
        // The predictors count the same samples in each context.
        let total = counts[ctx].iter().sum::<u32>();
        if total >= MIN_TOKENS_PER_DC_LEAF {
            let total = f64::from(total);
            *out = cost(K_NUM_DC_CONTEXTS + ctx, total) < cost(ctx, total) * DC_PREDICTOR_MARGIN;
        }
    }
    choice
}

/// A DC leaf must own at least this many tokens before its predictor may flip.
const MIN_TOKENS_PER_DC_LEAF: u32 = 256;

/// Required saving before flipping a leaf away from the weighted predictor.
const DC_PREDICTOR_MARGIN: f64 = 0.995;

#[cfg(test)]
fn collect_dc_tokens(
    dc_data: &DcGroupData,
    dc_gradient: &DcPredictorChoice,
    props: &mut Vec<crate::dc_tree::DcProp>,
    collect_props: bool,
) -> Vec<Token> {
    collect_dc_tokens_with_gradient(
        dc_data,
        dc_gradient,
        props,
        collect_props,
        false,
        WpParams::DEFAULT,
    )
    .0
}

pub(crate) fn collect_dc_tokens_with_gradient(
    dc_data: &DcGroupData,
    dc_gradient: &DcPredictorChoice,
    props: &mut Vec<crate::dc_tree::DcProp>,
    collect_props: bool,
    collect_gradient: bool,
    wp_params: WpParams,
) -> (Vec<Token>, Vec<Token>) {
    let token_count = [1usize, 0, 2]
        .into_iter()
        .map(|c| dc_data.quant_dc.plane(c).as_slice().len())
        .sum();
    let mut tokens = Vec::with_capacity(token_count);
    let mut gradient_tokens = Vec::with_capacity(if collect_gradient { token_count } else { 0 });
    if collect_props {
        props.reserve(token_count);
    }
    for (mchan, c) in [1usize, 0, 2].into_iter().enumerate() {
        let plane = dc_data.quant_dc.plane(c);
        walk_dc_channel(
            plane.as_slice(),
            plane.xsize(),
            plane.ysize(),
            plane.xsize(),
            mchan,
            dc_gradient,
            props,
            collect_props,
            collect_gradient,
            wp_params,
            &mut tokens,
            &mut gradient_tokens,
        );
    }
    (tokens, gradient_tokens)
}

/// One channel of [`collect_dc_tokens_with_gradient`]: plane `c` of the
/// group coded as modular channel `mchan`. Channels carry no state across
/// each other, so a group's tokens are its channels' in order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_dc_channel_tokens(
    dc_data: &DcGroupData,
    mchan: usize,
    c: usize,
    dc_gradient: &DcPredictorChoice,
    props: &mut Vec<crate::dc_tree::DcProp>,
    collect_props: bool,
    collect_gradient: bool,
    wp_params: WpParams,
) -> (Vec<Token>, Vec<Token>) {
    let plane = dc_data.quant_dc.plane(c);
    let token_count = plane.as_slice().len();
    let mut tokens = Vec::with_capacity(token_count);
    let mut gradient_tokens = Vec::with_capacity(if collect_gradient { token_count } else { 0 });
    walk_dc_channel(
        plane.as_slice(),
        plane.xsize(),
        plane.ysize(),
        plane.xsize(),
        mchan,
        dc_gradient,
        props,
        collect_props,
        collect_gradient,
        wp_params,
        &mut tokens,
        &mut gradient_tokens,
    );
    (tokens, gradient_tokens)
}

/// Tokenize one DC channel: a `xsize`×`ysize` window of rows `stride` apart.
///
/// Weighted-predictor DC, mirroring libjxl's kWPFixedDC path (enc_modular.cc
/// AddVarDCTDC at speed tiers falcon..squirrel): the guess is the
/// self-correcting WP and the context is the WP-error property (modular
/// property 15) bucketed by the same +-500 cutoffs the gradient tree used,
/// so K_GRADIENT_CONTEXT_LUT applies unchanged (write_context_tree emits the
/// matching tree: identical structure, property 15, Weighted leaves). The WP
/// state machine and border conventions are the bit-faithful lossless-path
/// ones, so encoder residuals match the reference decoder exactly.
///
/// NOTE: this walk is shared by the DC coder and by [`price_dc_plane`], which
/// prices the candidate planes of `choose_chroma_dc_coding`. Keep it the
/// single source of the DC tokenization: a change here reaches both, but a
/// change to how DC tokens are entropy-coded elsewhere (contexts, learned
/// trees, token packing) must be mirrored in `price_dc_plane`, or the
/// squeeze decision prices a coder that no longer exists.
#[allow(clippy::too_many_arguments)]
pub(super) fn walk_dc_channel<T: Copy + Into<i64>>(
    data: &[T],
    xsize: usize,
    ysize: usize,
    stride: usize,
    mchan: usize,
    use_gradient: &DcPredictorChoice,
    props: &mut Vec<crate::dc_tree::DcProp>,
    collect_props: bool,
    collect_gradient: bool,
    wp_params: WpParams,
    tokens: &mut Vec<Token>,
    gradient_tokens: &mut Vec<Token>,
) {
    let mut wp = WpState::with_params(xsize, wp_params);
    walk_dc_predictions(
        data,
        xsize,
        ysize,
        stride,
        &mut wp,
        |prop, value, weighted, neighbors| {
            if collect_props {
                props.push(crate::dc_tree::dc_prop(mchan, prop));
            }
            // Both predictors route through the same WP-error context.
            let context = K_GRADIENT_CONTEXT_LUT[prop] as usize;
            let prediction = if use_gradient[context] {
                dc_gradient(neighbors)
            } else {
                weighted
            };
            tokens.push(Token::new(
                context as u32,
                pack_signed((value - prediction) as i32),
            ));
            if collect_gradient {
                gradient_tokens.push(Token::new(
                    context as u32,
                    pack_signed((value - dc_gradient(neighbors)) as i32),
                ));
            }
        },
    );
}

/// Visit the DC predictions in raster order. The caller starts with a fresh
/// WP state for this plane, even when pricing several planes together.
fn walk_dc_predictions<T: Copy + Into<i64>>(
    data: &[T],
    xsize: usize,
    ysize: usize,
    stride: usize,
    wp: &mut WpState,
    mut visit: impl FnMut(usize, i64, i64, WpNeighbors),
) {
    if xsize == 0 || ysize == 0 {
        return;
    }
    let row = |y: usize| &data[y * stride..y * stride + xsize];

    // On the top row every unavailable north-side neighbor collapses to
    // the value on the left.
    let first_row = row(0);
    let wp_row = wp.row_offsets(0);
    let mut left = 0i64;
    for (x, &value) in first_row.iter().enumerate() {
        let value = value.into();
        visit_dc_prediction(
            wp,
            &mut visit,
            x,
            wp_row,
            value,
            WpNeighbors {
                north: left,
                west: left,
                north_east: left,
                north_west: left,
                north_north: left,
            },
        );
        left = value;
    }

    let mut row_above = first_row;
    let mut row_above2 = first_row;
    for y in 1..ysize {
        let current_row = row(y);
        let wp_row = wp.row_offsets(y);

        // First column: W and NW replicate N.
        let n = row_above[0].into();
        visit_dc_prediction(
            wp,
            &mut visit,
            0,
            wp_row,
            current_row[0].into(),
            WpNeighbors {
                north: n,
                west: n,
                north_east: row_above.get(1).copied().unwrap_or(row_above[0]).into(),
                north_west: n,
                north_north: row_above2[0].into(),
            },
        );

        // Interior columns have every neighbor available.
        let current_pairs = current_row.array_windows::<2>();
        let north_triplets = row_above.array_windows::<3>();
        for (offset, ((current, north), &nn)) in current_pairs
            .zip(north_triplets)
            .zip(row_above2.iter().skip(1))
            .enumerate()
        {
            visit_dc_prediction(
                wp,
                &mut visit,
                offset + 1,
                wp_row,
                current[1].into(),
                WpNeighbors {
                    north: north[1].into(),
                    west: current[0].into(),
                    north_east: north[2].into(),
                    north_west: north[0].into(),
                    north_north: nn.into(),
                },
            );
        }

        // Last column: NE replicates N. Width one was handled above.
        if xsize > 1 {
            let x = xsize - 1;
            let n = row_above[x].into();
            visit_dc_prediction(
                wp,
                &mut visit,
                x,
                wp_row,
                current_row[x].into(),
                WpNeighbors {
                    north: n,
                    west: current_row[x - 1].into(),
                    north_east: n,
                    north_west: row_above[x - 1].into(),
                    north_north: row_above2[x].into(),
                },
            );
        }

        row_above2 = row_above;
        row_above = current_row;
    }
}

/// Count the same residuals as the token writer for both DC predictors.
pub(super) fn count_dc_channel(
    plane: &crate::image::Plane<i16>,
    params: WpParams,
    wp: &mut WpState,
    hist: &mut DcPredictorScratch,
    all_zero: bool,
) {
    // Zero-valued planes leave every WP state error at zero, so both
    // predictors emit symbol zero in the same fixed context.
    if all_zero {
        let context = K_GRADIENT_CONTEXT_LUT[K_GRAD_RANGE_MID as usize] as usize;
        let count = u32::try_from(plane.as_slice().len()).expect("DC group sample count");
        hist.counts[context][0] += count;
        hist.counts[K_NUM_DC_CONTEXTS + context][0] += count;
        return;
    }
    let width = plane.xsize();
    wp.reset(width, params);
    walk_dc_predictions(
        plane.as_slice(),
        width,
        plane.ysize(),
        width,
        wp,
        |prop, value, weighted, neighbors| {
            let context = K_GRADIENT_CONTEXT_LUT[prop] as usize;
            let (symbol, raw, _) =
                crate::entropy::uint_encode(pack_signed((value - weighted) as i32));
            hist.counts[context][symbol as usize] += 1;
            hist.extra[context] += u64::from(raw);
            let slot = K_NUM_DC_CONTEXTS + context;
            let (symbol, raw, _) =
                crate::entropy::uint_encode(pack_signed((value - dc_gradient(neighbors)) as i32));
            hist.counts[slot][symbol as usize] += 1;
            hist.extra[slot] += u64::from(raw);
        },
    );
}

/// Bits to code `levels` — a `width`×`height` window of a DC plane whose rows
/// are `stride` apart — the way the DC coder codes it: the weighted
/// predictor's residuals in their WP-error contexts, priced as per-context
/// order-0 entropy of the hybrid-uint symbols plus their raw bits. This is
/// the price `choose_chroma_dc_coding` compares its candidate planes with.
///
/// NOTE: keep in step with the DC coder (see [`walk_dc_channel`]).
pub(crate) fn price_dc_plane(levels: &[i32], width: usize, height: usize, stride: usize) -> f64 {
    let mut price = DcPlanePrice::default();
    price.add(levels, width, height, stride);
    price.bits()
}

/// Reusable weighted-predictor price for one channel across DC groups. The
/// predictor restarts for every group, while all groups share the histograms,
/// just as they share the final frame's entropy code.
pub(crate) struct DcPlanePrice {
    pub(super) counts: Vec<[u32; crate::entropy::ALPHABET_SIZE]>,
    pub(super) raw_bits: u64,
}

impl Default for DcPlanePrice {
    fn default() -> Self {
        Self {
            counts: vec![[0; crate::entropy::ALPHABET_SIZE]; K_NUM_DC_CONTEXTS],
            raw_bits: 0,
        }
    }
}

impl DcPlanePrice {
    pub(crate) fn clear(&mut self) {
        self.counts.as_flattened_mut().fill(0);
        self.raw_bits = 0;
    }

    pub(crate) fn add<T: Copy + Into<i64>>(
        &mut self,
        levels: &[T],
        width: usize,
        height: usize,
        stride: usize,
    ) {
        let mut wp = WpState::new(width);
        walk_dc_predictions(
            levels,
            width,
            height,
            stride,
            &mut wp,
            |prop, value, weighted, _| {
                let context = u32::from(K_GRADIENT_CONTEXT_LUT[prop]);
                self.add_token(Token::new(context, pack_signed((value - weighted) as i32)));
            },
        );
    }

    /// Count a token from an existing weighted-predictor walk.
    pub(super) fn add_token(&mut self, token: Token) {
        let (sym, nbits, _) = crate::entropy::uint_encode(token.value);
        self.counts[token.context as usize][sym as usize] += 1;
        self.raw_bits += u64::from(nbits);
    }

    /// Count another plane price's tokens here, as if they had been added
    /// to this one.
    pub(super) fn merge(&mut self, other: &Self) {
        for (mine, theirs) in self.counts.iter_mut().zip(&other.counts) {
            for (count, &extra) in mine.iter_mut().zip(theirs) {
                *count += extra;
            }
        }
        self.raw_bits += other.raw_bits;
    }

    pub(crate) fn bits(&self) -> f64 {
        let mut bits = self.raw_bits as f64;
        for ctx in &self.counts {
            let total: u32 = ctx.iter().sum();
            if total == 0 {
                continue;
            }
            let total = f64::from(total);
            bits += ctx
                .iter()
                .filter(|&&n| n != 0)
                .map(|&n| f64::from(n) * f_log2(total / f64::from(n)))
                .sum::<f64>();
        }
        bits
    }
}

/// Build and emit the context tree.
pub(crate) fn write_context_tree(
    num_dc_groups: usize,
    dc_gradient: &DcPredictorChoice,
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    writer: &mut BitWriter,
) {
    let tokens = context_tree_tokens(num_dc_groups, dc_gradient);
    write_tree_tokens(&tokens, huffman_pool, writer);
}

/// The static context tree's tokens.
fn context_tree_tokens(num_dc_groups: usize, dc_gradient: &DcPredictorChoice) -> Vec<Token> {
    // Build tokens with the patched value at index 1.
    let mut tokens: Vec<Token> = K_CONTEXT_TREE_TOKENS
        .iter()
        .map(|&(ctx, val)| Token::new(ctx, val))
        .collect();
    tokens[1].value = pack_signed(1 + num_dc_groups as i32);
    // Retarget the DC-image region (leaves 11..=44) at the Weighted predictor,
    // mirroring libjxl's kWPFixedDC tree (enc_modular.cc / enc_ma PredefinedTree):
    // identical 33 cutoffs, but splitting on the WP-error property (15) instead
    // of the gradient property (9), with Weighted(6) leaves instead of
    // Gradient(5). Parse-aware transform of the static blob: prop-9 splits only
    // occur in the DC region; Gradient leaves also exist at meta contexts 9/10
    // (CfL), so predictor tokens are rewritten only for leaf indices >= 11.
    {
        let mut i = 0usize;
        let mut leaf_idx = 0usize;
        while i < tokens.len() {
            debug_assert_eq!(tokens[i].context, 1);
            if tokens[i].value == 0 {
                if leaf_idx >= 11 && tokens[i + 1].value == 5 && !dc_gradient[leaf_idx] {
                    tokens[i + 1] = Token::new(2, 6); // Gradient -> Weighted
                }
                leaf_idx += 1;
                i += 5;
            } else {
                if tokens[i].value == 9 + 1 {
                    tokens[i] = Token::new(1, 15 + 1); // gradient prop -> WP prop
                }
                i += 2; // split: PROPERTY, SPLITVAL
            }
        }
    }
    tokens
}

/// Serialize a context tree's token stream (its own entropy code included).
pub(crate) fn write_tree_tokens(
    tokens: &[Token],
    huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    writer: &mut BitWriter,
) {
    writer.write(1, 1); // not an empty tree
    // The tree's own code over its K_NUM_TREE_CONTEXTS=6 contexts.
    crate::entropy::write_raced_token_stream(tokens, K_NUM_TREE_CONTEXTS, huffman_pool, writer);
}

/// Which context tree the DC bundle is written with.
#[derive(Clone)]
pub(super) enum DcTreeChoice {
    /// The static blob with per-leaf predictor flips.
    Static(DcPredictorChoice),
    /// A per-image learned tree, already serialized to tokens.
    Learned(Vec<Token>),
}

impl DcTreeChoice {
    pub(super) fn tokens(&self, num_dc_groups: usize) -> Vec<Token> {
        match self {
            Self::Static(grad) => context_tree_tokens(num_dc_groups, grad),
            Self::Learned(tokens) => tokens.clone(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ModularTreeNode {
    /// PROPERTY and SPLITVAL token values; `prop > val` routes to `gt`.
    Split {
        prop: u32,
        val: u32,
        gt: usize,
        le: usize,
    },
    /// PREDICTOR, OFFSET, MULTIPLIER_LOG and MULTIPLIER_BITS token values.
    Leaf([u32; 4]),
}

/// Decode a BFS tree token stream into nodes (children in BFS order).
pub(super) fn parse_tree(tokens: &[Token]) -> Vec<ModularTreeNode> {
    let mut nodes = Vec::new();
    let mut declared = 1usize;
    let mut i = 0usize;
    while nodes.len() < declared {
        let prop = tokens[i].value;
        if prop == 0 {
            let leaf = std::array::from_fn(|k| tokens[i + 1 + k].value);
            nodes.push(ModularTreeNode::Leaf(leaf));
            i += 5;
        } else {
            nodes.push(ModularTreeNode::Split {
                prop,
                val: tokens[i + 1].value,
                gt: declared,
                le: declared + 1,
            });
            declared += 2;
            i += 2;
        }
    }
    debug_assert_eq!(i, tokens.len());
    nodes
}

pub(crate) struct CompactedTree {
    pub(crate) tokens: Vec<Token>,
    pub(crate) context_map: Vec<u8>,
    pub(crate) leaf_remap: Vec<u32>,
}

/// Remove splits whose branches reduce to the same predictor, offset,
/// multiplier and histogram. Remap the leaf IDs in bitstream order.
pub(super) fn compact_tree(tokens: &[Token], context_map: &[u8]) -> Option<CompactedTree> {
    use ModularTreeNode::{Leaf, Split};

    let nodes = parse_tree(tokens);
    let mut leaves: Vec<Option<([u32; 4], u8)>> = vec![None; nodes.len()];
    let mut context = 0;
    for (i, node) in nodes.iter().enumerate() {
        if let Leaf(value) = *node {
            leaves[i] = Some((value, context_map[context]));
            context += 1;
        }
    }
    debug_assert_eq!(context, context_map.len());

    let mut collapsed = false;
    for i in (0..nodes.len()).rev() {
        if let Split { gt, le, .. } = nodes[i]
            && leaves[gt].is_some()
            && leaves[le] == leaves[gt]
        {
            leaves[i] = leaves[gt];
            collapsed = true;
        }
    }
    // A one-leaf tree's pixel code uses an implicit context map.
    if !collapsed || leaves[0].is_some() {
        return None;
    }

    let mut queue = std::collections::VecDeque::from([0]);
    let mut remapped_nodes = vec![0u32; nodes.len()];
    let mut new_tokens = Vec::with_capacity(tokens.len());
    let mut new_map = Vec::with_capacity(context_map.len());
    while let Some(i) = queue.pop_front() {
        if let Some((value, cluster)) = leaves[i] {
            remapped_nodes[i] = new_map.len() as u32;
            new_map.push(cluster);
            new_tokens.push(Token::new(1, 0));
            new_tokens.extend(
                value
                    .into_iter()
                    .enumerate()
                    .map(|(k, v)| Token::new(2 + k as u32, v)),
            );
        } else if let Split { prop, val, gt, le } = nodes[i] {
            new_tokens.push(Token::new(1, prop));
            new_tokens.push(Token::new(0, val));
            queue.extend([gt, le]);
        }
    }
    // A removed subtree's original leaves inherit its replacement leaf ID.
    // Each node's parent precedes it in the original BFS numbering.
    for i in 0..nodes.len() {
        if let Split { gt, le, .. } = nodes[i]
            && leaves[i].is_some()
        {
            remapped_nodes[gt] = remapped_nodes[i];
            remapped_nodes[le] = remapped_nodes[i];
        }
    }
    let leaf_remap = nodes
        .into_iter()
        .zip(remapped_nodes)
        .filter_map(|(node, id)| matches!(node, Leaf(_)).then_some(id))
        .collect();
    Some(CompactedTree {
        tokens: new_tokens,
        context_map: new_map,
        leaf_remap,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn dc_plane_price_pools_histograms_and_restarts_prediction() {
        let mut price = super::DcPlanePrice::default();
        price.add(&[0i16], 1, 1, 1);
        price.add(&[1i16], 1, 1, 1);
        // Two equally frequent symbols in one shared context cost two bits;
        // pricing the one-symbol groups separately would incorrectly cost zero.
        assert_eq!(price.bits(), 2.0);

        price.clear();
        assert_eq!(price.bits(), 0.0);
        price.add(&[100i16], 1, 1, 1);
        price.add(&[100i16], 1, 1, 1);
        // Each group's first sample predicts zero, so both tokens are identical.
        // Treating them as one row would instead code residuals 100 and zero.
        assert_eq!(price.bits(), 2.0 * super::price_dc_plane(&[100], 1, 1, 1));
        assert!(super::price_dc_plane(&[100, 100], 2, 1, 2) < price.bits());
    }
}

#[cfg(test)]
mod fused_dc_tests {
    use super::*;
    #[test]
    fn fused_dc_candidates_match_separate_predictor_traversals() {
        for w in [1, 2, 3, 9, 32] {
            for h in [1, 2, 3, 17] {
                let mut dc = DcGroupData::new(w, h).unwrap();
                for c in 0..3 {
                    for y in 0..h {
                        for x in 0..w {
                            let i = (y * w + x + 1) * (c + 7);
                            dc.quant_dc.plane_row_mut(c, y)[x] =
                                (((i * 7919) ^ (i / 7 * 1237)) % 65536) as i16;
                        }
                    }
                }
                for collect_props in [false, true] {
                    for choice in [
                        DC_PREDICTOR_WEIGHTED,
                        DC_PREDICTOR_GRADIENT,
                        std::array::from_fn(|i| i % 2 == 0),
                    ] {
                        let mut expected_props = Vec::new();
                        let expected =
                            collect_dc_tokens(&dc, &choice, &mut expected_props, collect_props);
                        let grad =
                            collect_dc_tokens(&dc, &DC_PREDICTOR_GRADIENT, &mut Vec::new(), false);
                        let mut props = Vec::new();
                        let (fused, fused_grad) = collect_dc_tokens_with_gradient(
                            &dc,
                            &choice,
                            &mut props,
                            collect_props,
                            true,
                            WpParams::DEFAULT,
                        );
                        let values = |ts: Vec<Token>| {
                            ts.into_iter()
                                .map(|t| (t.context, t.value))
                                .collect::<Vec<_>>()
                        };
                        assert_eq!(values(fused), values(expected));
                        assert_eq!(values(fused_grad), values(grad));
                        assert_eq!(props, expected_props);
                    }
                }
            }
        }
    }
}
