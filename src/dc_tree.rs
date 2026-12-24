/*
 * // Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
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

//! Learned per-image DC context tree.

use crate::entropy::{Token, f_log2, pack_signed, uint_encode};
use crate::static_entropy_codes::K_CONTEXT_TREE_TOKENS;

const PRED_WEIGHTED: u32 = 6;
const PRED_GRADIENT: u32 = 5;

pub(crate) const NUM_ERR_BINS: usize = 1024;
const NUM_CHANNELS: usize = 3;

/// Encoder-side property record for one DC token: `bin | (channel << 10)`.
pub(crate) type DcProp = u16;

#[inline]
pub(crate) fn dc_prop(channel: usize, err_bin: usize) -> DcProp {
    debug_assert!(channel < NUM_CHANNELS && err_bin < NUM_ERR_BINS);
    (err_bin as u16) | ((channel as u16) << 10)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LeafTag {
    /// A static-tree leaf carrying its original BFS id.
    Static(u8),
    /// A learned DC leaf, numbered in DC-subtree BFS order.
    Dc,
    /// A refinement leaf under static metadata context `ctx`, numbered in
    /// refinement-subtree walk order via `seq`.
    Refined { ctx: u8, seq: u16 },
    /// A DC leaf learned by the MA learner, carrying its tree node index.
    Ma(u32),
    /// A metadata leaf learned by the MA learner, carrying its node index.
    MaMeta(u32),
}

#[derive(Clone)]
enum Node {
    Leaf {
        tag: LeafTag,
        pred: u32,
        offset: u32,
        mul_log: u32,
        mul_bits: u32,
    },
    Split {
        prop: u32,
        splitval: i32,
        /// "> splitval" branch (queued first in BFS).
        gt: Box<Node>,
        le: Box<Node>,
    },
}

fn unpack_signed(v: u32) -> i32 {
    if v & 1 == 0 {
        (v >> 1) as i32
    } else {
        -(((v + 1) >> 1) as i32)
    }
}

/// Parse the static blob (BFS layout, exactly like the decoder).
fn parse_static() -> Node {
    enum Flat {
        Leaf(u8, u32, u32, u32, u32),
        Split(u32, i32, usize, usize),
    }
    let mut flat: Vec<Flat> = Vec::new();
    let mut i = 0usize;
    let mut to_decode = 1usize;
    let mut leaf_id = 0u8;
    while to_decode > 0 {
        to_decode -= 1;
        let (ctx, val) = K_CONTEXT_TREE_TOKENS[i];
        debug_assert_eq!(ctx, 1);
        if val == 0 {
            flat.push(Flat::Leaf(
                leaf_id,
                K_CONTEXT_TREE_TOKENS[i + 1].1,
                K_CONTEXT_TREE_TOKENS[i + 2].1,
                K_CONTEXT_TREE_TOKENS[i + 3].1,
                K_CONTEXT_TREE_TOKENS[i + 4].1,
            ));
            leaf_id += 1;
            i += 5;
        } else {
            let gt = flat.len() + to_decode + 1;
            let le = flat.len() + to_decode + 2;
            flat.push(Flat::Split(
                val - 1,
                unpack_signed(K_CONTEXT_TREE_TOKENS[i + 1].1),
                gt,
                le,
            ));
            to_decode += 2;
            i += 2;
        }
    }
    debug_assert_eq!(i, K_CONTEXT_TREE_TOKENS.len());

    fn build(flat: &[Flat], n: usize) -> Node {
        match &flat[n] {
            Flat::Leaf(id, pred, offset, mul_log, mul_bits) => Node::Leaf {
                tag: LeafTag::Static(*id),
                pred: *pred,
                offset: *offset,
                mul_log: *mul_log,
                mul_bits: *mul_bits,
            },
            Flat::Split(prop, sv, gt, le) => Node::Split {
                prop: *prop,
                splitval: *sv,
                gt: Box::new(build(flat, *gt)),
                le: Box::new(build(flat, *le)),
            },
        }
    }
    build(&flat, 0)
}

fn serialize(root: &Node) -> (Vec<Token>, Vec<(LeafTag, u16)>, Vec<u32>) {
    let mut tokens = Vec::new();
    let mut leaves: Vec<(LeafTag, u16)> = Vec::new();
    let mut leaf_preds: Vec<u32> = Vec::new();
    let mut queue: std::collections::VecDeque<&Node> = std::collections::VecDeque::new();
    queue.push_back(root);
    let mut next_ctx = 0u16;
    while let Some(node) = queue.pop_front() {
        match node {
            Node::Leaf {
                tag,
                pred,
                offset,
                mul_log,
                mul_bits,
            } => {
                tokens.push(Token::new(1, 0));
                tokens.push(Token::new(2, *pred));
                tokens.push(Token::new(3, *offset));
                tokens.push(Token::new(4, *mul_log));
                tokens.push(Token::new(5, *mul_bits));
                leaves.push((*tag, next_ctx));
                leaf_preds.push(*pred);
                next_ctx += 1;
            }
            Node::Split {
                prop,
                splitval,
                gt,
                le,
            } => {
                tokens.push(Token::new(1, prop + 1));
                tokens.push(Token::new(0, pack_signed(*splitval)));
                queue.push_back(gt);
                queue.push_back(le);
            }
        }
    }
    (tokens, leaves, leaf_preds)
}

/// The static root splits streams: metadata on the ">" side, DC on the "<=".
fn static_sides() -> (Node, Node) {
    match parse_static() {
        Node::Split { prop, gt, le, .. } => {
            debug_assert_eq!(prop, 1, "root must split on the stream property");
            (*gt, *le)
        }
        Node::Leaf { .. } => unreachable!("static tree root is a split"),
    }
}

/// Symbol histogram width for DC residual tokens. The hybrid-uint token index
/// of any u32 stays below the 128-symbol prefix alphabet, and fine quantizers
/// (d < 0.3) genuinely reach past 48, so the full width is required.
const NUM_SYMBOLS: usize = crate::entropy::ALPHABET_SIZE;

/// Prefix histograms per context, with a shared row for consecutive empty bins.
/// Allocate a row only when a bin receives a token. The prefix pass then
/// carries that row's index across empty bins.
struct PrefixHistograms {
    bins: Vec<u16>,
    rows: Vec<BoxHist>,
}

impl PrefixHistograms {
    fn new(contexts: usize) -> Self {
        Self {
            bins: vec![0; contexts * NUM_ERR_BINS],
            rows: vec![BoxHist::default()],
        }
    }

    #[inline]
    fn add(&mut self, context: usize, bin: usize, value: u32) {
        let (sym, nbits, _) = uint_encode(value);
        let index = &mut self.bins[context * NUM_ERR_BINS + bin];
        if *index == 0 {
            *index = u16::try_from(self.rows.len()).expect("one histogram per occupied bin");
            self.rows.push(BoxHist::default());
        }
        let row = &mut self.rows[usize::from(*index)];
        row.counts[sym as usize] += 1;
        row.symbols = row.symbols.max(sym as usize + 1);
        row.extra += u64::from(nbits);
        row.total += 1;
    }

    fn make_prefix_sums(&mut self) {
        for context in self.bins.as_chunks_mut::<NUM_ERR_BINS>().0 {
            let mut prev = 0;
            for index in context {
                if *index == 0 {
                    *index = prev;
                } else {
                    if prev != 0 {
                        let [row, prior] = self
                            .rows
                            .get_disjoint_mut([usize::from(*index), usize::from(prev)])
                            .expect("each occupied bin has a distinct histogram");
                        for (count, &add) in
                            row.counts.iter_mut().zip(&prior.counts[..prior.symbols])
                        {
                            *count += add;
                        }
                        row.symbols = row.symbols.max(prior.symbols);
                        row.extra += prior.extra;
                        row.total += prior.total;
                    }
                    prev = *index;
                }
            }
        }
    }

    #[inline]
    fn range(&self, context: usize, bins: &std::ops::Range<usize>) -> (&BoxHist, &BoxHist) {
        let base = context * NUM_ERR_BINS;
        let high = self.bins[base + bins.end - 1];
        let low = if bins.start == 0 {
            0
        } else {
            self.bins[base + bins.start - 1]
        };
        (&self.rows[usize::from(high)], &self.rows[usize::from(low)])
    }
}

struct BoxHist {
    counts: [u64; NUM_SYMBOLS],
    symbols: usize,
    extra: u64,
    total: u64,
}

impl Default for BoxHist {
    fn default() -> Self {
        Self {
            counts: [0; NUM_SYMBOLS],
            symbols: 0,
            extra: 0,
            total: 0,
        }
    }
}

impl BoxHist {
    #[inline]
    fn add_range(
        &mut self,
        stats: &PrefixHistograms,
        context: usize,
        bins: &std::ops::Range<usize>,
    ) {
        let (high, low) = stats.range(context, bins);
        for ((dst, &high), &low) in self
            .counts
            .iter_mut()
            .zip(&high.counts[..high.symbols])
            .zip(&low.counts)
        {
            *dst += high - low;
        }
        self.symbols = self.symbols.max(high.symbols);
        self.extra += high.extra - low.extra;
        self.total += high.total - low.total;
    }

    fn gather(stats: &PrefixHistograms, arm: usize, b: &LearnBox) -> Self {
        let mut hist = Self::default();
        for ch in b.ch.clone() {
            hist.add_range(stats, arm * NUM_CHANNELS + ch, &b.bins);
        }
        hist
    }
    /// Shannon cost in bits: token entropy plus raw extra bits.
    fn cost(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let total = self.total as f64;
        let entropy: f64 = self.counts[..self.symbols]
            .iter()
            .filter(|&&n| n != 0)
            .map(|&n| n as f64 * f_log2(total / n as f64))
            .sum();
        entropy + self.extra as f64
    }
}

// Bits per token reserved for comparing two estimates. All nonzero
// counts and N/n lie in [1, 2^64], hence their logs are at most 64.
// Even allowing 1e-12 absolute error per log (including u64 conversion
// and division, well above f_log2's measured 0.5 ulp), weighting by n
// and summing gives at most 1e-12 * N of log error. Summing 128 positive
// terms adds about 128 * 2^-53 * 64 * N at worst. The subtraction, up to
// 29 raw bits per token and gain arithmetic leave ample room below 1e-8
// * N for both the estimate and the original ratio-log expression.
// Children partition N, so this same allowance covers the difference
// between two split gains, even if their errors have opposite signs.
const SCREEN_EPS: f64 = 1.0e-8;

/// Same guard rails as the per-leaf predictor selection: a leaf only serves
/// the gradient predictor on a populated, decisive win.
const MIN_LEAF_POPULATION: u64 = 256;
const PREDICTOR_MARGIN: f64 = 0.995;

/// A split must buy at least this many bits (with margin) beyond the
/// structural cost of the extra tree node before it is taken. The margin
/// hedges against the Shannon proxy overestimating what clustering-aware
/// coding realizes — the recurring lesson of this codebase.
const SPLIT_COST_BITS: f64 = 96.0;
const SPLIT_GAIN_MARGIN: f64 = 1.3;
const MAX_DC_LEAVES: usize = 40;
const MIN_SPLIT_POPULATION: u64 = 512;

#[derive(Clone)]
struct LearnBox {
    ch: std::ops::Range<usize>,
    bins: std::ops::Range<usize>,
}

/// Leaf cost under the better predictor, honoring the margin rules.
fn leaf_cost(stats: &PrefixHistograms, b: &LearnBox) -> (f64, bool, u64) {
    let wp = BoxHist::gather(stats, 0, b);
    let wp_cost = wp.cost();
    if wp.total < MIN_LEAF_POPULATION {
        return (wp_cost, false, wp.total);
    }
    let grad_cost = BoxHist::gather(stats, 1, b).cost();
    let use_grad = grad_cost < wp_cost * PREDICTOR_MARGIN;
    (
        if use_grad { grad_cost } else { wp_cost },
        use_grad,
        wp.total,
    )
}

// N log N − sum(n log n) equals Shannon entropy in real arithmetic.
// Single-channel leaves can read counts straight from the prefix pair.
fn estimate_arm(stats: &PrefixHistograms, arm: usize, b: &LearnBox, table: &[f64]) -> (f64, u64) {
    let xlogx = |n: u64| {
        if n < table.len() as u64 {
            table[n as usize]
        } else {
            n as f64 * f_log2(n as f64)
        }
    };
    if b.ch.len() == 1 {
        let (hi, lo) = stats.range(arm * NUM_CHANNELS + b.ch.start, &b.bins);
        let total = hi.total - lo.total;
        let sum: f64 = hi.counts[..hi.symbols]
            .iter()
            .zip(&lo.counts)
            .map(|(&a, &b)| xlogx(a - b))
            .sum();
        return (xlogx(total) - sum + (hi.extra - lo.extra) as f64, total);
    }
    let hist = BoxHist::gather(stats, arm, b);
    let sum: f64 = hist.counts[..hist.symbols].iter().map(|&n| xlogx(n)).sum();
    (xlogx(hist.total) - sum + hist.extra as f64, hist.total)
}

fn estimate_leaf(stats: &PrefixHistograms, b: &LearnBox, table: &[f64]) -> f64 {
    let (cost, total) = estimate_arm(stats, 0, b, table);
    if total < MIN_LEAF_POPULATION {
        return cost;
    }
    let (grad, _) = estimate_arm(stats, 1, b, table);
    // On a possible predictor tie either choice may affect the split.
    if (grad - cost * PREDICTOR_MARGIN).abs() <= total as f64 * SCREEN_EPS {
        leaf_cost(stats, b).0
    } else if grad < cost * PREDICTOR_MARGIN {
        grad
    } else {
        cost
    }
}

fn learn_subtree(stats: &PrefixHistograms, b: LearnBox, leaves_left: &mut usize) -> Node {
    let (base_cost, use_grad, population) = leaf_cost(stats, &b);
    let leaf = |use_grad: bool| Node::Leaf {
        tag: LeafTag::Dc,
        pred: if use_grad {
            PRED_GRADIENT
        } else {
            PRED_WEIGHTED
        },
        offset: 0,
        mul_log: 0,
        mul_bits: 0,
    };
    if *leaves_left <= 1 || population < MIN_SPLIT_POPULATION {
        return leaf(use_grad);
    }

    let table = crate::entropy::xlog2x_table();
    // At most two channel cuts and 64 error quantiles. Keep each
    // potential winner until the final score bound is known.
    let mut candidates = Vec::with_capacity(NUM_CHANNELS - 1 + 64);
    let mut best = 0.0f64;
    let slack = population as f64 * SCREEN_EPS;
    let mut consider = |prop: u32, sv: i32, gt: LearnBox, le: LearnBox| {
        let gain = base_cost
            - estimate_leaf(stats, &gt, table)
            - estimate_leaf(stats, &le, table)
            - SPLIT_COST_BITS * SPLIT_GAIN_MARGIN;
        if gain + slack >= best {
            best = best.max(gain);
            candidates.push((gain, prop, sv, gt, le));
        }
    };

    // Channel splits (property 0): "> sv" keeps channels sv+1.. .
    for cut in b.ch.start..b.ch.end.saturating_sub(1) {
        let gt = LearnBox {
            ch: cut + 1..b.ch.end,
            bins: b.bins.clone(),
        };
        let le = LearnBox {
            ch: b.ch.start..cut + 1,
            bins: b.bins.clone(),
        };
        consider(0, cut as i32, gt, le);
    }

    // Error splits (property 15) on a population-quantile candidate grid.
    // Boundary B means "> splitval" side = bins >= B, so splitval = B - 513.
    // Quantiles are ordered. Once a bin covers a target it also covers
    // the following targets strictly below the same cumulative count.
    let mut consumed = 0u64;
    let mut bins = b.bins.clone();
    for q in 1..=64u64 {
        let target = population * q / 65;
        if consumed > target {
            continue;
        }
        let Some(boundary) = bins.find(|&bin| {
            consumed =
                b.ch.clone()
                    .map(|ch| {
                        let (high, low) = stats.range(ch, &(b.bins.start..bin + 1));
                        high.total - low.total
                    })
                    .sum();
            consumed > target
        }) else {
            break;
        };
        if boundary == b.bins.start {
            continue;
        }
        let gt = LearnBox {
            ch: b.ch.clone(),
            bins: boundary..b.bins.end,
        };
        let le = LearnBox {
            ch: b.ch.clone(),
            bins: b.bins.start..boundary,
        };
        consider(15, boundary as i32 - 513, gt, le);
    }

    // The running estimate can only rise. An estimate within slack of
    // the final maximum must therefore have survived the first pass.
    // Include the unsplit gain of zero and replay survivors in candidate
    // order with the original ratio-log cost and strict tie rule.
    let cutoff = best - slack;
    let mut best: Option<(f64, u32, i32, LearnBox, LearnBox)> = None;
    for (estimate, prop, sv, gt, le) in candidates {
        if estimate < cutoff {
            continue;
        }
        let gain = base_cost
            - leaf_cost(stats, &gt).0
            - leaf_cost(stats, &le).0
            - SPLIT_COST_BITS * SPLIT_GAIN_MARGIN;
        if gain > best.as_ref().map_or(0.0, |b| b.0) {
            best = Some((gain, prop, sv, gt, le));
        }
    }

    match best {
        Some((_, prop, sv, gt_box, le_box)) => {
            *leaves_left -= 1;
            Node::Split {
                prop,
                splitval: sv,
                gt: Box::new(learn_subtree(stats, gt_box, leaves_left)),
                le: Box::new(learn_subtree(stats, le_box, leaves_left)),
            }
        }
        None => leaf(use_grad),
    }
}

/// DC leaves of a subtree in BFS order (their relative order in the full
/// tree's BFS numbering).
fn bfs_dc_leaves(root: &Node) -> Vec<*const Node> {
    let mut leaves = Vec::new();
    let mut queue: std::collections::VecDeque<&Node> = std::collections::VecDeque::new();
    queue.push_back(root);
    while let Some(n) = queue.pop_front() {
        match n {
            Node::Leaf {
                tag: LeafTag::Dc, ..
            } => leaves.push(n as *const Node),
            Node::Leaf { .. } => {}
            Node::Split { gt, le, .. } => {
                queue.push_back(gt);
                queue.push_back(le);
            }
        }
    }
    leaves
}

/// Everything the DC write path needs to use a learned tree.
pub(crate) struct LearnedDcTree {
    pub(crate) tokens: Vec<Token>,
    /// `(channel << 10) | bin` -> context id.
    pub(crate) dc_context: Vec<u16>,
    /// `(static metadata context << 10) | West bin` -> context id.
    pub(crate) meta_context: Vec<u16>,
    /// Context id -> serve the gradient predictor (meaningful for DC leaves).
    pub(crate) leaf_gradient: Vec<bool>,
    pub(crate) num_contexts: usize,
}

/// The static tree's DC cutoffs on the WP-error property (libjxl kWPFixedDC).
static WP_FIXED_DC_CUTOFFS: [i32; 33] = [
    -500, -392, -255, -191, -127, -95, -63, -47, -31, -23, -15, -11, -7, -4, -3, -1, 0, 1, 3, 5, 7,
    11, 15, 23, 31, 47, 63, 95, 127, 191, 255, 392, 500,
];

/// libjxl's fixed WP DC tree as `MakeFixedTree` sizes it: below 2^14 DC
/// samples a cutoff range is split only while it spans more than
/// `8 * (14 - ceil(log2(samples)))` cutoffs, so small images do not pay for a
/// 34-leaf tree their few samples cannot use. `None` at full size, where the
/// static tree is that same tree.
///
/// `used_meta` marks the static metadata contexts that carry tokens; the
/// leaves of the others are dropped, each split with one live side becoming
/// that side. A JPEG transcode's metadata is constant, so about half of the
/// metadata side goes.
pub(crate) fn fixed_wp_dc_tree(
    num_dc_groups: usize,
    dc_samples: usize,
    used_meta: &[bool; NUM_META_CONTEXTS],
) -> Option<LearnedDcTree> {
    let log_px = small_dc_tree_log(dc_samples)?;
    let min_gap = 8 * (14 - log_px);
    fn build(begin: usize, end: usize, min_gap: usize) -> Node {
        if begin + min_gap >= end {
            return Node::Leaf {
                tag: LeafTag::Dc,
                pred: PRED_WEIGHTED,
                offset: 0,
                mul_log: 0,
                mul_bits: 0,
            };
        }
        let split = (begin + end) / 2;
        Node::Split {
            prop: 15,
            splitval: WP_FIXED_DC_CUTOFFS[split],
            gt: Box::new(build(split + 1, end, min_gap)),
            le: Box::new(build(begin, split, min_gap)),
        }
    }
    let dc_root = build(0, WP_FIXED_DC_CUTOFFS.len(), min_gap);
    fn prune(node: Node, used: &[bool; NUM_META_CONTEXTS]) -> Option<Node> {
        match node {
            Node::Leaf {
                tag: LeafTag::Static(id),
                ..
            } => used
                .get(id as usize)
                .copied()
                .unwrap_or(true)
                .then_some(node),
            Node::Leaf { .. } => Some(node),
            Node::Split {
                prop,
                splitval,
                gt,
                le,
            } => match (prune(*gt, used), prune(*le, used)) {
                (Some(gt), Some(le)) => Some(Node::Split {
                    prop,
                    splitval,
                    gt: Box::new(gt),
                    le: Box::new(le),
                }),
                (side, None) | (None, side) => side,
            },
        }
    }
    let (static_meta, _) = static_sides();
    let meta_side = prune(static_meta.clone(), used_meta).unwrap_or(static_meta);
    let root = Node::Split {
        prop: 1,
        splitval: 1 + num_dc_groups as i32,
        gt: Box::new(meta_side),
        le: Box::new(dc_root),
    };
    Some(learned_from_root(root))
}

/// `ceil(log2(dc_samples))` where `fixed_wp_dc_tree` prunes the static tree.
pub(crate) fn small_dc_tree_log(dc_samples: usize) -> Option<usize> {
    let log_px = dc_samples.max(1).next_power_of_two().trailing_zeros() as usize;
    (log_px < 14).then_some(log_px)
}

/// Learn a per-image tree from both predictor arms of the DC tokens.
/// `props[g][i]` describes token `i` of group `g`; the two arms share
/// property values because both run the same WP state.
pub(crate) fn learn_dc_tree(
    num_dc_groups: usize,
    wp_tokens: &[Vec<Token>],
    grad_tokens: &[Vec<Token>],
    props: &[Vec<DcProp>],
    meta_tokens: &[Vec<Token>],
    meta_props: &[Vec<DcProp>],
) -> LearnedDcTree {
    let mut stats = PrefixHistograms::new(2 * NUM_CHANNELS);
    for ((wp, grad), pr) in wp_tokens.iter().zip(grad_tokens).zip(props) {
        debug_assert_eq!(wp.len(), pr.len());
        for ((w, g), &p) in wp.iter().zip(grad).zip(pr) {
            let channel = usize::from(p >> 10);
            let bin = usize::from(p & 1023);
            stats.add(channel, bin, w.value);
            stats.add(NUM_CHANNELS + channel, bin, g.value);
        }
    }
    stats.make_prefix_sums();

    let mut leaves_left = MAX_DC_LEAVES;
    let dc_root = learn_subtree(
        &stats,
        LearnBox {
            ch: 0..NUM_CHANNELS,
            bins: 0..NUM_ERR_BINS,
        },
        &mut leaves_left,
    );

    let meta_side = refined_meta_side(meta_tokens, meta_props);
    let root = Node::Split {
        prop: 1,
        splitval: 1 + num_dc_groups as i32,
        gt: Box::new(meta_side),
        le: Box::new(dc_root),
    };
    learned_from_root(root)
}

/// Serialize a stream-split root and derive the token context lookups.
fn learned_from_root(root: Node) -> LearnedDcTree {
    let (tokens, leaves, leaf_preds) = serialize(&root);

    let (meta_root, dc_root) = match &root {
        Node::Split { gt, le, .. } => (gt.as_ref(), le.as_ref()),
        Node::Leaf { .. } => unreachable!(),
    };

    // DC context lookup: decoder-faithful walk, leaves matched through their
    // relative BFS order (identical in the full tree and the subtree alone).
    let dc_leaf_ctx: Vec<u16> = leaves
        .iter()
        .filter(|(tag, _)| *tag == LeafTag::Dc)
        .map(|&(_, ctx)| ctx)
        .collect();
    let dc_leaves = bfs_dc_leaves(dc_root);
    debug_assert_eq!(dc_leaves.len(), dc_leaf_ctx.len());
    let mut dc_context = vec![0u16; NUM_CHANNELS * NUM_ERR_BINS];
    for (ch, lookup) in dc_context
        .as_chunks_mut::<NUM_ERR_BINS>()
        .0
        .iter_mut()
        .enumerate()
    {
        fill_context_range(dc_root, ch, 0, lookup, &|node| {
            let idx = dc_leaves
                .iter()
                .position(|&p| std::ptr::eq(p, node))
                .expect("resolved leaf must be a DC leaf");
            dc_leaf_ctx[idx]
        });
    }

    let meta_context = meta_context_lookup(meta_root, &leaves);

    let num_contexts = leaf_preds.len();
    let mut leaf_gradient = vec![false; num_contexts];
    for (ctx, pred) in leaf_preds.iter().enumerate() {
        leaf_gradient[ctx] = *pred == PRED_GRADIENT;
    }

    LearnedDcTree {
        tokens,
        dc_context,
        meta_context,
        leaf_gradient,
        num_contexts,
    }
}

/// Metadata refinement: per-static-context stats over the West property.
/// The pseudo-"channel" axis holds the static context, so the same cell
/// machinery serves; splits emit property 7 and never cross contexts, which
/// keeps every token's residual valid under its inherited predictor.
fn refined_meta_side(meta_tokens: &[Vec<Token>], meta_props: &[Vec<DcProp>]) -> Node {
    let mut meta_stats = PrefixHistograms::new(NUM_META_CONTEXTS);
    for (group, pr) in meta_tokens.iter().zip(meta_props) {
        debug_assert_eq!(group.len(), pr.len());
        for (t, &p) in group.iter().zip(pr) {
            meta_stats.add(t.context as usize, usize::from(p & 1023), t.value);
        }
    }
    meta_stats.make_prefix_sums();
    let (meta_side, _static_dc) = static_sides();
    refine_meta(meta_side, &meta_stats)
}

/// Metadata context lookup: static context -> (possibly refined) context per
/// West bin. Unrefined contexts map to a single id for every bin.
fn meta_context_lookup(meta_root: &Node, leaves: &[(LeafTag, u16)]) -> Vec<u16> {
    let mut refined_ctx: std::collections::HashMap<(u8, u16), u16> =
        std::collections::HashMap::new();
    let mut static_ctx: Vec<Option<u16>> = vec![None; NUM_META_CONTEXTS];
    for &(tag, ctx) in leaves {
        match tag {
            LeafTag::Refined { ctx: sc, seq } => {
                refined_ctx.insert((sc, seq), ctx);
            }
            LeafTag::Static(id) if (id as usize) < NUM_META_CONTEXTS => {
                static_ctx[id as usize] = Some(ctx);
            }
            _ => {}
        }
    }
    let mut meta_context = vec![0u16; NUM_META_CONTEXTS * NUM_ERR_BINS];
    let refinements = collect_refinements(meta_root);
    for (sc, lookup) in meta_context
        .as_chunks_mut::<NUM_ERR_BINS>()
        .0
        .iter_mut()
        .enumerate()
    {
        if let Some(sub) = refinements.get(&(sc as u8)) {
            fill_context_range(sub, 0, 0, lookup, &|node| match node {
                Node::Leaf {
                    tag: LeafTag::Refined { ctx, seq },
                    ..
                } => refined_ctx[&(*ctx, *seq)],
                _ => unreachable!("refinement leaves are tagged"),
            });
        } else {
            // A pruned tree has no leaf for a context without tokens.
            lookup.fill(static_ctx[sc].unwrap_or(0));
        }
    }
    meta_context
}

/// Fill a channel's contiguous property bins by following the splits once.
fn fill_context_range(
    node: &Node,
    channel: usize,
    first_bin: usize,
    lookup: &mut [u16],
    leaf_context: &impl Fn(&Node) -> u16,
) {
    if lookup.is_empty() {
        return;
    }
    match node {
        Node::Leaf { .. } => lookup.fill(leaf_context(node)),
        Node::Split {
            prop: 0,
            splitval,
            gt,
            le,
        } => {
            let child = if channel as i32 > *splitval { gt } else { le };
            fill_context_range(child, channel, first_bin, lookup, leaf_context);
        }
        Node::Split {
            splitval, gt, le, ..
        } => {
            // Bin zero represents -512. The GT side starts at splitval + 1.
            let boundary = splitval.saturating_add(513).max(0) as usize;
            let left_len = boundary.saturating_sub(first_bin).min(lookup.len());
            let (left, right) = lookup.split_at_mut(left_len);
            fill_context_range(le, channel, first_bin, left, leaf_context);
            fill_context_range(gt, channel, first_bin + left_len, right, leaf_context);
        }
    }
}

/// Everything the DC write path needs to use an MA-learned DC side.
pub(crate) struct MaDcTree {
    pub(crate) tokens: Vec<Token>,
    /// Context id per node of the MA tree (meaningful for its leaves).
    pub(crate) leaf_ctx: Vec<u32>,
    /// `(static metadata context << 10) | West bin` -> context id.
    pub(crate) meta_context: Vec<u16>,
    pub(crate) num_contexts: usize,
}

/// An MA-learned tree as a `Node` subtree; `offsets[node]` is the predictor
/// offset of each leaf (zeros for a metadata tree).
fn ma_subtree(nodes: &[crate::ma_tree::MaNode], offsets: &[i32], i: u32, meta: bool) -> Node {
    match nodes[i as usize] {
        crate::ma_tree::MaNode::Split { prop, val, gt, le } => Node::Split {
            prop: u32::from(prop),
            splitval: val,
            gt: Box::new(ma_subtree(nodes, offsets, gt, meta)),
            le: Box::new(ma_subtree(nodes, offsets, le, meta)),
        },
        crate::ma_tree::MaNode::Leaf { pred, .. } => Node::Leaf {
            tag: if meta {
                LeafTag::MaMeta(i)
            } else {
                LeafTag::Ma(i)
            },
            pred,
            offset: pack_signed(offsets[i as usize]),
            mul_log: 0,
            mul_bits: 0,
        },
    }
}

/// The DC write path's view of a tree whose DC and metadata sides are both
/// MA-learned: context id per node of either tree (meaningful for leaves).
pub(crate) struct MaDcMetaTree {
    pub(crate) tokens: Vec<Token>,
    pub(crate) dc_leaf_ctx: Vec<u32>,
    pub(crate) meta_leaf_ctx: Vec<u32>,
    pub(crate) num_contexts: usize,
}

/// Graft MA-learned DC and metadata subtrees under the stream-routing root
/// and number every leaf in global BFS order.
pub(crate) fn graft_ma_dc_meta_tree(
    num_dc_groups: usize,
    dc: &crate::ma_tree::LearnedTree,
    dc_offsets: &[i32],
    meta: &crate::ma_tree::LearnedTree,
) -> MaDcMetaTree {
    let meta_offsets = vec![0i32; meta.nodes.len()];
    let root = Node::Split {
        prop: 1,
        splitval: 1 + num_dc_groups as i32,
        gt: Box::new(ma_subtree(&meta.nodes, &meta_offsets, 0, true)),
        le: Box::new(ma_subtree(&dc.nodes, dc_offsets, 0, false)),
    };
    let (tokens, leaves, leaf_preds) = serialize(&root);
    let mut dc_leaf_ctx = vec![u32::MAX; dc.nodes.len()];
    let mut meta_leaf_ctx = vec![u32::MAX; meta.nodes.len()];
    for &(tag, ctx) in &leaves {
        match tag {
            LeafTag::Ma(i) => dc_leaf_ctx[i as usize] = u32::from(ctx),
            LeafTag::MaMeta(i) => meta_leaf_ctx[i as usize] = u32::from(ctx),
            _ => {}
        }
    }
    MaDcMetaTree {
        tokens,
        dc_leaf_ctx,
        meta_leaf_ctx,
        num_contexts: leaf_preds.len(),
    }
}

/// Graft an MA-learned DC subtree under the stream-routing root, beside the
/// refined metadata side, and number every leaf in global BFS order.
/// `offsets[node]` is the predictor offset of each MA leaf.
pub(crate) fn graft_ma_dc_tree(
    num_dc_groups: usize,
    ma: &crate::ma_tree::LearnedTree,
    offsets: &[i32],
    meta_tokens: &[Vec<Token>],
    meta_props: &[Vec<DcProp>],
) -> MaDcTree {
    let root = Node::Split {
        prop: 1,
        splitval: 1 + num_dc_groups as i32,
        gt: Box::new(refined_meta_side(meta_tokens, meta_props)),
        le: Box::new(ma_subtree(&ma.nodes, offsets, 0, false)),
    };
    let (tokens, leaves, leaf_preds) = serialize(&root);
    let mut leaf_ctx = vec![u32::MAX; ma.nodes.len()];
    for &(tag, ctx) in &leaves {
        if let LeafTag::Ma(i) = tag {
            leaf_ctx[i as usize] = u32::from(ctx);
        }
    }
    let meta_root = match &root {
        Node::Split { gt, .. } => gt.as_ref(),
        Node::Leaf { .. } => unreachable!(),
    };
    MaDcTree {
        tokens,
        leaf_ctx,
        meta_context: meta_context_lookup(meta_root, &leaves),
        num_contexts: leaf_preds.len(),
    }
}

/// Update the DC leaves of a grafted tree without changing the topology or
/// the context IDs. Predictor and offset are independent of BFS numbering.
pub(crate) fn rewrite_ma_dc_leaves(
    tokens: &mut [Token],
    dc: &crate::ma_tree::LearnedTree,
    leaf_ctx: &[u32],
    offsets: &[i32],
) {
    let mut leaf_positions = Vec::new();
    let mut pos = 0;
    while pos < tokens.len() {
        if tokens[pos].value == 0 {
            leaf_positions.push(pos + 1);
            pos += 5;
        } else {
            pos += 2;
        }
    }
    for (node, leaf) in dc.nodes.iter().enumerate() {
        if let crate::ma_tree::MaNode::Leaf { pred, .. } = *leaf {
            let pos = leaf_positions[leaf_ctx[node] as usize];
            tokens[pos].value = pred;
            tokens[pos + 1].value = pack_signed(offsets[node]);
        }
    }
}

/// Map from static metadata context to its refinement subtree, if any.
fn collect_refinements(meta_root: &Node) -> std::collections::HashMap<u8, &Node> {
    // A refinement subtree replaced a static leaf, so it is the maximal
    // subtree whose leaves are all Refined with one shared context.
    fn visit<'a>(n: &'a Node, out: &mut std::collections::HashMap<u8, &'a Node>) {
        match n {
            Node::Leaf { .. } => {}
            Node::Split { gt, le, .. } => {
                for child in [gt.as_ref(), le.as_ref()] {
                    match child {
                        Node::Leaf {
                            tag: LeafTag::Refined { ctx, .. },
                            ..
                        } => {
                            // Single-leaf refinement cannot occur (refine_meta
                            // keeps the plain static leaf then), but guard.
                            out.insert(*ctx, child);
                        }
                        Node::Split { .. } if subtree_refined_ctx(child).is_some() => {
                            out.insert(subtree_refined_ctx(child).unwrap(), child);
                        }
                        _ => visit(child, out),
                    }
                }
            }
        }
    }
    let mut out = std::collections::HashMap::new();
    // The meta root itself could be a refinement only if the whole meta side
    // were one leaf, which the static tree rules out.
    visit(meta_root, &mut out);
    out
}

/// If every leaf under `n` is Refined with the same static context, return it.
fn subtree_refined_ctx(n: &Node) -> Option<u8> {
    match n {
        Node::Leaf {
            tag: LeafTag::Refined { ctx, .. },
            ..
        } => Some(*ctx),
        Node::Leaf { .. } => None,
        Node::Split { gt, le, .. } => {
            let a = subtree_refined_ctx(gt)?;
            let b = subtree_refined_ctx(le)?;
            (a == b).then_some(a)
        }
    }
}

/// Number of static metadata contexts (leaves 0..=10).
pub(crate) const NUM_META_CONTEXTS: usize = 11;

/// Cap on extra contexts the metadata refinement may add.
const MAX_META_EXTRA_LEAVES: usize = 12;

/// Replace static metadata leaves with learned West-property refinements
/// where the split gain clears the same bar as the DC learner.
fn refine_meta(meta_side: Node, stats: &PrefixHistograms) -> Node {
    let mut extra_leaves = MAX_META_EXTRA_LEAVES;
    refine_meta_node(meta_side, stats, &mut extra_leaves)
}

fn refine_meta_node(node: Node, stats: &PrefixHistograms, extra: &mut usize) -> Node {
    match node {
        Node::Split {
            prop,
            splitval,
            gt,
            le,
        } => Node::Split {
            prop,
            splitval,
            gt: Box::new(refine_meta_node(*gt, stats, extra)),
            le: Box::new(refine_meta_node(*le, stats, extra)),
        },
        Node::Leaf {
            tag: LeafTag::Static(id),
            pred,
            offset,
            mul_log,
            mul_bits,
        } if (id as usize) < NUM_META_CONTEXTS => {
            let mut seq = 0u16;
            let sub = refine_leaf(
                stats,
                id,
                (pred, offset, mul_log, mul_bits),
                0..NUM_ERR_BINS,
                extra,
                &mut seq,
            );
            match sub {
                // No split found: keep the plain static leaf so unrefined
                // contexts stay recognizable.
                Node::Leaf { .. } => Node::Leaf {
                    tag: LeafTag::Static(id),
                    pred,
                    offset,
                    mul_log,
                    mul_bits,
                },
                refined => refined,
            }
        }
        leaf => leaf,
    }
}

fn refine_leaf(
    stats: &PrefixHistograms,
    static_ctx: u8,
    template: (u32, u32, u32, u32),
    bins: std::ops::Range<usize>,
    extra: &mut usize,
    seq: &mut u16,
) -> Node {
    let (pred, offset, mul_log, mul_bits) = template;
    let make_leaf = |seq: &mut u16| {
        let leaf = Node::Leaf {
            tag: LeafTag::Refined {
                ctx: static_ctx,
                seq: *seq,
            },
            pred,
            offset,
            mul_log,
            mul_bits,
        };
        *seq += 1;
        leaf
    };
    let static_ctx_idx = usize::from(static_ctx);
    let (high, low) = stats.range(static_ctx_idx, &bins);
    let population = high.total - low.total;
    if *extra == 0 || population < MIN_SPLIT_POPULATION {
        return make_leaf(seq);
    }

    // Select boundaries on the cumulative population in this context.
    let base_slot = static_ctx_idx * NUM_ERR_BINS;
    let prefix = &stats.bins[base_slot + bins.start..base_slot + bins.end];
    let mut candidates: Vec<usize> = (1..=32u64)
        .map(|q| {
            let target = low.total + population * q / 33;
            bins.start + prefix.partition_point(|&i| stats.rows[usize::from(i)].total <= target)
        })
        .filter(|&b| b > bins.start && b < bins.end)
        .collect();
    candidates.dedup();

    let mut base = BoxHist::default();
    base.add_range(stats, static_ctx_idx, &bins);
    let base_cost = base.cost();
    let mut best: Option<(f64, usize)> = None;
    for boundary in candidates {
        let mut low = BoxHist::default();
        low.add_range(stats, static_ctx_idx, &(bins.start..boundary));
        let mut high = BoxHist::default();
        high.add_range(stats, static_ctx_idx, &(boundary..bins.end));
        let gain = base_cost - low.cost() - high.cost() - SPLIT_COST_BITS * SPLIT_GAIN_MARGIN;
        if gain > 0.0 && best.is_none_or(|(g, _)| gain > g) {
            best = Some((gain, boundary));
        }
    }
    match best {
        Some((_, boundary)) => {
            *extra -= 1;
            Node::Split {
                prop: 7,
                splitval: boundary as i32 - 513,
                gt: Box::new(refine_leaf(
                    stats,
                    static_ctx,
                    template,
                    boundary..bins.end,
                    extra,
                    seq,
                )),
                le: Box::new(refine_leaf(
                    stats,
                    static_ctx,
                    template,
                    bins.start..boundary,
                    extra,
                    seq,
                )),
            }
        }
        None => make_leaf(seq),
    }
}

/// Largest |offset| a DC leaf may carry.
const DC_LEAF_OFFSET_LIMIT: i32 = 8;
/// Contexts with fewer tokens keep offset 0.
const DC_LEAF_OFFSET_MIN_TOKENS: u32 = 16;

/// Per-context median residual, clamped to the offset limit.
pub(crate) fn median_leaf_offsets(tokens: &[Vec<Token>], num_contexts: usize) -> Vec<i32> {
    const SPAN: usize = 2 * DC_LEAF_OFFSET_LIMIT as usize + 1;
    let mut counts = vec![[0u32; SPAN]; num_contexts];
    for t in tokens.iter().flatten() {
        let r = unpack_signed(t.value).clamp(-DC_LEAF_OFFSET_LIMIT, DC_LEAF_OFFSET_LIMIT);
        counts[t.context as usize][(r + DC_LEAF_OFFSET_LIMIT) as usize] += 1;
    }
    counts
        .iter()
        .map(|c| {
            let total: u32 = c.iter().sum();
            if total < DC_LEAF_OFFSET_MIN_TOKENS {
                return 0;
            }
            let mut seen = 0;
            for (i, &n) in c.iter().enumerate() {
                seen += n;
                if 2 * seen >= total {
                    return i as i32 - DC_LEAF_OFFSET_LIMIT;
                }
            }
            0
        })
        .collect()
}

/// Subtract an offset from a packed DC residual.
#[inline]
pub(crate) fn offset_dc_residual(value: u32, offset: i32) -> u32 {
    if offset == 0 {
        value
    } else {
        pack_signed(unpack_signed(value) - offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::static_entropy_codes::K_GRADIENT_CONTEXT_LUT;

    #[test]
    fn rewriting_dc_leaves_matches_a_fresh_graft() {
        use crate::ma_tree::{LearnedTree, MaNode};

        let original = LearnedTree {
            nodes: vec![
                MaNode::Split {
                    prop: 0,
                    val: 1,
                    gt: 2,
                    le: 1,
                },
                MaNode::Leaf { pred: 6, offset: 0 },
                MaNode::Leaf { pred: 5, offset: 0 },
            ],
            est_bits: 0.0,
            flat_bits: 0.0,
        };
        let mut repicked = original.clone();
        repicked.nodes[1] = MaNode::Leaf { pred: 3, offset: 0 };
        let offsets = [0, -2, 7];
        let values = |tokens: Vec<Token>| {
            tokens
                .into_iter()
                .map(|t| (t.context, t.value))
                .collect::<Vec<_>>()
        };

        let mut base = graft_ma_dc_tree(2, &original, &[0; 3], &[], &[]);
        let expected = graft_ma_dc_tree(2, &repicked, &offsets, &[], &[]);
        rewrite_ma_dc_leaves(&mut base.tokens, &repicked, &base.leaf_ctx, &offsets);
        assert_eq!(values(base.tokens), values(expected.tokens));
        assert_eq!(base.leaf_ctx, expected.leaf_ctx);
        assert_eq!(base.meta_context, expected.meta_context);

        let mut base = graft_ma_dc_meta_tree(2, &original, &[0; 3], &original);
        let expected = graft_ma_dc_meta_tree(2, &repicked, &offsets, &original);
        rewrite_ma_dc_leaves(&mut base.tokens, &repicked, &base.dc_leaf_ctx, &offsets);
        assert_eq!(values(base.tokens), values(expected.tokens));
        assert_eq!(base.dc_leaf_ctx, expected.dc_leaf_ctx);
        assert_eq!(base.meta_leaf_ctx, expected.meta_leaf_ctx);
    }

    #[test]
    fn sparse_prefix_histograms_match_token_counts_over_empty_bins() {
        let tokens = [
            (0, 1023, u32::MAX),
            (0, 0, 2),
            (1, 0, 13),
            (0, 534, 70),
            (1, 49, 0),
            (0, 0, 2),
        ];
        let mut stats = PrefixHistograms::new(3);
        for (context, bin, value) in tokens {
            stats.add(context, bin, value);
        }
        stats.make_prefix_sums();
        assert_eq!(stats.rows.len(), 6);
        for context in 0..3 {
            for bins in [
                0..1,
                0..NUM_ERR_BINS,
                1..534,
                48..535,
                535..1023,
                1023..1024,
            ] {
                let mut expected = BoxHist::default();
                for (ctx, bin, value) in tokens {
                    if ctx == context && bins.contains(&bin) {
                        let (sym, raw, _) = uint_encode(value);
                        expected.counts[sym as usize] += 1;
                        expected.symbols = expected.symbols.max(sym as usize + 1);
                        expected.extra += u64::from(raw);
                        expected.total += 1;
                    }
                }

                let mut gathered = BoxHist::default();
                gathered.add_range(&stats, context, &bins);
                assert_eq!(gathered.counts, expected.counts);
                assert_eq!(gathered.total, expected.total);
                assert_eq!(gathered.extra, expected.extra);
                assert_eq!(gathered.cost().to_bits(), expected.cost().to_bits());
            }
        }
    }

    #[test]
    fn screened_split_keeps_the_first_of_tied_channel_and_error_cuts() {
        // Both channel cuts and their equivalent error cuts have exactly
        // the same gain. Only the middle channel has a different symbol.
        let mut stats = PrefixHistograms::new(2 * NUM_CHANNELS);
        for (ch, bin) in [0, 500, 1023].into_iter().enumerate() {
            for _ in 0..4097 {
                for arm in 0..2 {
                    stats.add(arm * NUM_CHANNELS + ch, bin, u32::from(ch == 1));
                }
            }
        }
        stats.make_prefix_sums();
        let mut leaves = 2;
        let root = learn_subtree(
            &stats,
            LearnBox {
                ch: 0..NUM_CHANNELS,
                bins: 0..NUM_ERR_BINS,
            },
            &mut leaves,
        );
        assert!(matches!(
            root,
            Node::Split {
                prop: 0,
                splitval: 0,
                ..
            }
        ));
    }

    #[test]
    fn screened_leaf_cost_tracks_original_entropy_on_sparse_and_wide_counts() {
        let mut stats = PrefixHistograms::new(2 * NUM_CHANNELS);
        let mut state = 1234567u32;
        for i in 0..60000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let ch = i % NUM_CHANNELS;
            let bin = [0, 1, 2, 17, 92, 510, 1022, 1023][(state >> 29) as usize];
            let value = match ch {
                0 => state & 1,
                1 => state & 127,
                _ => state,
            };
            stats.add(ch, bin, value);
            stats.add(ch + NUM_CHANNELS, bin, value >> 1);
        }
        stats.make_prefix_sums();
        for ch in [0..1, 1..2, 2..3, 0..2, 1..3, 0..3] {
            for bins in [0..1024, 0..1, 4..16, 17..511, 1022..1024] {
                let b = LearnBox {
                    ch: ch.clone(),
                    bins,
                };
                let (cost, _, population) = leaf_cost(&stats, &b);
                let estimate = estimate_leaf(&stats, &b, crate::entropy::xlog2x_table());
                assert!((estimate - cost).abs() <= population as f64 * SCREEN_EPS / 4.0);
            }
        }
    }

    /// Parser and serializer must reproduce the static blob token-exactly;
    /// this pins every convention (BFS order, child order, token grammar).
    #[test]
    fn static_tree_round_trips_exactly() {
        let root = parse_static();
        let (tokens, leaves, _preds) = serialize(&root);
        assert_eq!(tokens.len(), K_CONTEXT_TREE_TOKENS.len());
        for (i, (t, &(ctx, val))) in tokens.iter().zip(K_CONTEXT_TREE_TOKENS.iter()).enumerate() {
            assert_eq!((t.context, t.value), (ctx, val), "token {i} diverged");
        }
        // Static leaves keep their identity numbering in a pure round trip.
        for (tag, ctx) in &leaves {
            assert_eq!(*tag, LeafTag::Static(*ctx as u8));
        }
    }

    /// Walking the static DC side must reproduce K_GRADIENT_CONTEXT_LUT for
    /// every channel — the invariant shipped bitstreams rely on.
    #[test]
    fn static_dc_side_walk_matches_lut() {
        let (_meta, dc) = static_sides();
        for bin in 0..NUM_ERR_BINS {
            let err = bin as i32 - 512;
            for ch in 0..3i32 {
                let mut node = &dc;
                loop {
                    match node {
                        Node::Leaf { tag, .. } => {
                            assert_eq!(
                                *tag,
                                LeafTag::Static(K_GRADIENT_CONTEXT_LUT[bin]),
                                "bin {bin} channel {ch}"
                            );
                            break;
                        }
                        Node::Split {
                            prop,
                            splitval,
                            gt,
                            le,
                        } => {
                            // Property 9 is rewritten to 15 at write time;
                            // the walk semantics are identical.
                            let v = match *prop {
                                9 | 15 => err,
                                0 => ch,
                                _ => unreachable!("unexpected property {prop} in DC side"),
                            };
                            node = if v > *splitval { gt } else { le };
                        }
                    }
                }
            }
        }
    }

    /// A learned tree's context lookup must agree with a decoder-faithful
    /// walk of its serialized tokens, including the metadata renumbering.
    #[test]
    fn learned_tree_lookup_matches_decoded_walk() {
        // Synthetic stats: channel 1 (X) benefits from its own context, and
        // large errors prefer the gradient arm.
        let mut wp = vec![Vec::new()];
        let mut grad = vec![Vec::new()];
        let mut props = vec![Vec::new()];
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut rand = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for i in 0..60_000u32 {
            let ch = (i % 3) as usize;
            let bin = 200 + (rand() % 600) as usize;
            props[0].push(dc_prop(ch, bin));
            let magnitude = if ch == 1 { 3 } else { 200 + rand() % 64 };
            wp[0].push(Token::new(0, magnitude));
            grad[0].push(Token::new(0, magnitude / 2));
        }
        // Metadata: QF-like tokens in static context 3 whose residual scale
        // depends strongly on West, so refinement must split it.
        let mut meta = vec![Vec::new()];
        let mut meta_props = vec![Vec::new()];
        for i in 0..40_000u32 {
            let w = if i % 2 == 0 { 2 } else { 40 };
            meta_props[0].push(dc_prop(0, (512 + w) as usize));
            let value = if w == 2 { 1 } else { 300 + (i % 32) };
            meta[0].push(Token::new(3, value));
        }
        let learned = learn_dc_tree(4, &wp, &grad, &props, &meta, &meta_props);

        // Decode the serialized tokens with an independent BFS parser and
        // walk it for a sample of (channel, err) points.
        let toks = &learned.tokens;
        let mut flat: Vec<(i64, i64, usize, usize, u32)> = Vec::new(); // (prop, sv, gt, le, pred); prop -1 = leaf
        let mut i = 0usize;
        let mut to_decode = 1usize;
        while to_decode > 0 {
            to_decode -= 1;
            assert_eq!(toks[i].context, 1);
            if toks[i].value == 0 {
                flat.push((-1, 0, 0, 0, toks[i + 1].value));
                i += 5;
            } else {
                let gt = flat.len() + to_decode + 1;
                let le = flat.len() + to_decode + 2;
                flat.push((
                    i64::from(toks[i].value) - 1,
                    i64::from(unpack_signed(toks[i + 1].value)),
                    gt,
                    le,
                    0,
                ));
                to_decode += 2;
                i += 2;
            }
        }
        assert_eq!(i, toks.len());

        let walk = |props: &dyn Fn(i64) -> i64| -> usize {
            let mut n = 0usize;
            loop {
                let (prop, sv, gt, le, _) = flat[n];
                if prop == -1 {
                    return flat[..n].iter().filter(|f| f.0 == -1).count();
                }
                n = if props(prop) > sv { gt } else { le };
            }
        };

        for ch in 0..3i64 {
            for bin in (0..NUM_ERR_BINS).step_by(17) {
                let err = bin as i64 - 512;
                // A DC-group stream id (<= 1 + num_dc_groups).
                let ctx = walk(&|p| match p {
                    0 => ch,
                    1 => 1,
                    15 => err,
                    _ => 0,
                });
                assert_eq!(
                    ctx,
                    learned.dc_context[((ch as usize) << 10) | bin] as usize,
                    "channel {ch} bin {bin}"
                );
            }
        }
        // Metadata streams (id > 1 + num_dc_groups) must land on remapped
        // metadata contexts.
        let meta_ctx = walk(&|p| match p {
            0 => 5,
            1 => 100,
            9 | 15 => 1,
            _ => 1,
        });
        let meta_ctxs: std::collections::HashSet<u16> =
            learned.meta_context.iter().copied().collect();
        assert!(
            meta_ctxs.contains(&(meta_ctx as u16)),
            "metadata walk landed outside the remapped metadata contexts"
        );
        // The synthetic QF stream must have been split on West: the two West
        // populations land in different contexts.
        let ctx_low = learned.meta_context[(3usize << 10) | (512 + 2)];
        let ctx_high = learned.meta_context[(3usize << 10) | (512 + 40)];
        assert_ne!(ctx_low, ctx_high, "refinement should split context 3");
        // The synthetic X channel must have earned its own context somewhere.
        let x_ctx = learned.dc_context[(1usize << 10) | 512];
        let y_ctx = learned.dc_context[512];
        assert_ne!(x_ctx, y_ctx, "channel split should separate X from Y");
    }
}
