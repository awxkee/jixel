/*
 * // Copyright (c) Radzivon Bartoshyk 8/2026. All rights reserved.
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

//! Learned MA (meta-adaptive) context-tree for the Slow lossless path.

use crate::adaptive_quant::dirty_log2f;
use crate::coder_scratch::CoderScratch;
use crate::entropy::{f_log2, pack_signed, uint_encode};
use crate::thread_pool::ThreadPool;
use crate::util::heap_array;
use std::sync::OnceLock;

mod properties;
pub(crate) use properties::{
    MaProperties, MaProperty, MaPropertySlice, NUM_STORED_PROPS, PropRow, with_ma_properties,
    write_property_row,
};

/// Property vector length (libjxl ids 0..=15). Index 1 is the decoder's
/// stream id (0 for the global stream, a fixed per-group id for AC groups),
/// so a global tree can specialize per group the way libjxl's does.
/// Reference (previously coded, same-size) channels whose values feed the
/// decoder's extra properties: four per channel from id 16, most recent
/// channel first (|v|, v, |v − g|, v − g with g the clamped gradient).
pub(crate) const MA_REF_CHANNELS: usize = 2;
pub(crate) const NUM_MA_PROPS: usize = 16 + 4 * MA_REF_CHANNELS;
/// Decoder predictors 0..=13 (libjxl `Predictor` enum order).
pub(crate) const NUM_MA_PREDS: usize = 14;
/// Properties the learner may split on (the WP-error property last).
static SPLIT_PROPS: [u8; NUM_MA_PROPS] = {
    // 0..=14, then the reference properties, with the WP property last so
    // `split_props(false)` can drop it.
    let mut props = [0u8; NUM_MA_PROPS];
    let mut i = 0;
    while i < 15 {
        props[i] = i as u8;
        i += 1;
    }
    let mut r = 16;
    while r < NUM_MA_PROPS {
        props[r - 1] = r as u8;
        r += 1;
    }
    props[NUM_MA_PROPS - 1] = 15;
    props
};

/// Split candidates, minus the WP-error property (last) when WP is excluded.
fn split_props(allow_wp: bool) -> &'static [u8] {
    if !allow_wp {
        &SPLIT_PROPS[..SPLIT_PROPS.len() - 1]
    } else {
        &SPLIT_PROPS
    }
}

/// Zero and Weighted predictor ids in the decoder predictor enumeration.
pub(crate) const PRED_ZERO: usize = 0;
pub(crate) const PRED_WEIGHTED: usize = 6;

/// Split candidates examined per property per node. Sixteen quantiles retain
/// nearly all the useful threshold resolution while bounding the repeated
/// histogram work performed for every property of every grown leaf.
const MAX_CANDIDATES: usize = 32;
/// Threshold-priced split cost (`MaLearnParams::threshold_cost`): the share
/// of `split_cost_bits` a split at threshold 0 pays, and the rise per bit of
/// the threshold's packed-signed size. Values of libjxl PR 5007.
/// Least leaf budget of a learn that looks ahead (`MaLearnParams::lookahead`).
/// A ranking learn's handful of leaves never collects the deferred gain: its
/// estimate got worse, and the choices made from it flipped (a line drawing
/// took the sampled final learn in place of the dense one and coded 2 %
/// larger; a chart 9 %).
const LOOKAHEAD_MIN_LEAF_BUDGET: usize = 256;
const THRESHOLD_COST_BASE: f32 = 0.72;
const THRESHOLD_COST_LOG: f32 = 0.052;
/// Strided value subset used to derive candidate thresholds.
const MAX_QUANTILE_PROBE: usize = 1024;
/// Narrow probe ranges use one presence bit per value instead of sorting.
const PROBE_BITMAP_BITS: usize = 4096;
/// Hard depth guard (decoder-side property lookups stay cheap).
const MAX_DEPTH: usize = 26;
/// Nodes with at least this many rows no longer sit in cache: they bin every
/// property in one pass over the rows, in concurrent row chunks of at least
/// `PARALLEL_SCAN_CHUNK_SAMPLES` (one multi-property histogram per chunk,
/// summed afterwards), instead of streaming the rows once per property.
const PARALLEL_SCAN_MIN_SAMPLES: usize = 1 << 17;

const PARALLEL_SCAN_CHUNK_SAMPLES: usize = 8192;
/// Serial scans switch to row chunks earlier unless signed and absolute
/// properties can share a packed histogram.
const SERIAL_MULTI_SCAN_MIN_SAMPLES: usize = 1 << 14;
/// Smaller nodes score their properties concurrently, one task per
/// property, from this many rows on; below it the tasks cost more than the
/// scans.
const PARALLEL_PLAN_MIN_SAMPLES: usize = 1024;
/// Both children of a split are scored concurrently when the smaller one has
/// at least this many samples (deep, small nodes are the serial tail).
const PARALLEL_CHILD_MIN_SAMPLES: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MaNode {
    /// `prop > val` routes to `gt`, else `le` (matches libjxl tree decode).
    Split {
        prop: u8,
        val: i32,
        gt: u32,
        le: u32,
    },
    Leaf {
        pred: u32,
        /// Added to the prediction (libjxl `predictor_offset`): the leaf's
        /// most frequent residual under `modal_offsets` (for a Zero leaf, its
        /// most frequent value).
        offset: i32,
    },
}

#[derive(Clone)]
pub(crate) struct LearnedTree {
    pub(crate) nodes: Vec<MaNode>,
    /// Estimated coded bits of all samples routed through the tree
    /// (sample domain; multiply by the sampling stride for image-domain bits).
    pub(crate) est_bits: f64,
    /// Estimated bits of the flat alternative: split by channel only, best
    /// single predictor per channel (the existing non-tree path's shape).
    pub(crate) flat_bits: f64,
}

impl LearnedTree {
    /// Route a property vector to (leaf node index, predictor id).
    #[inline]
    pub(crate) fn lookup<R: PropRow>(&self, p: &R) -> (u32, u32) {
        let mut i = 0usize;
        loop {
            match self.nodes[i] {
                MaNode::Split { prop, val, gt, le } => {
                    i = if p.prop(prop as usize) > val { gt } else { le } as usize;
                }
                MaNode::Leaf { pred, .. } => return (i as u32, pred),
            }
        }
    }
}

pub(crate) struct MaSamples {
    pub(crate) props: MaProperties,
    pub(crate) tok: Vec<[u8; NUM_MA_PREDS]>,
    /// The sampled value itself, for modal leaves (`MaLearnParams::
    /// modal_offsets`); empty when the learn does not use them.
    pub(crate) val: Vec<i32>,
}

fn select_rows<T: Copy>(rows: &[T], indices: &[u32]) -> Vec<T> {
    indices.iter().map(|&i| rows[i as usize]).collect()
}

impl MaSamples {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_capacity(0)
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            props: MaProperties::with_capacity(capacity),
            tok: Vec::with_capacity(capacity),
            val: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, props: [i32; NUM_MA_PROPS], tok: [u8; NUM_MA_PREDS]) {
        self.props.push(props);
        self.tok.push(tok);
    }

    /// `push` with the sample's value (every row of a set has one or none).
    #[inline]
    pub(crate) fn push_val(
        &mut self,
        props: [i32; NUM_MA_PROPS],
        tok: [u8; NUM_MA_PREDS],
        val: i32,
    ) {
        self.props.push(props);
        self.tok.push(tok);
        self.val.push(val);
    }

    pub(crate) fn len(&self) -> usize {
        self.props.len()
    }

    /// Append `other`'s rows (neither carries values).
    pub(crate) fn append(&mut self, other: &Self) {
        debug_assert!(self.val.is_empty() && other.val.is_empty());
        self.props.append(&other.props);
        self.tok.extend_from_slice(&other.tok);
    }

    /// Materialize a learner's current order once. Copy each field in one
    /// pass so allocation checks stay outside the sample loop.
    fn select(&self, indices: &[u32]) -> Self {
        Self {
            props: self.props.select(indices),
            tok: select_rows(&self.tok, indices),
            val: if self.val.is_empty() {
                Vec::new()
            } else {
                select_rows(&self.val, indices)
            },
        }
    }

    /// Group the rows by `keys` (one per row; `counts[key]` rows each),
    /// keys ascending and each key's rows in their original order, in place.
    /// The property rows and the token/value rows are grouped side by side
    /// on two threads.
    fn into_grouped(mut self, keys: &[u16], counts: &[usize], pool: &ThreadPool) -> Self {
        assert_eq!(keys.len(), self.len());
        let Self { props, tok, val } = &mut self;
        pool.join(
            || {
                with_ma_properties!(props, |rows| group_rows_in_place(rows, keys, counts));
            },
            || {
                group_rows_in_place(tok, keys, counts);
                if !val.is_empty() {
                    group_rows_in_place(val, keys, counts);
                }
            },
        );
        self
    }

    // `i32::from` widens the i16 `Narrow` rows; it is a no-op on `Wide` rows.
    #[allow(clippy::useless_conversion)]
    fn partition(&mut self, start: usize, end: usize, prop: u8, threshold: i32) -> usize {
        with_ma_properties!(&mut self.props, |rows| {
            let tokens = &mut self.tok[start..end];
            let values = val_range(&mut self.val, start, end);
            partition_by(
                &mut rows[start..end],
                {
                    let read = prop_reader(prop as usize);
                    move |row| read(row) > threshold
                },
                |i, back| {
                    swap_from_back(tokens, i, back.clone());
                    if !values.is_empty() {
                        swap_from_back(values, i, back);
                    }
                },
            )
        })
    }

    /// Compute the partition order without copying or moving any sample rows.
    // `i32::from` widens the i16 `Narrow` rows; it is a no-op on `Wide` rows.
    #[allow(clippy::useless_conversion)]
    fn partition_indices(
        &self,
        start: usize,
        end: usize,
        prop: u8,
        threshold: i32,
    ) -> (Vec<u32>, usize) {
        let mut indices: Vec<_> = (start as u32..end as u32).collect();
        let split = with_ma_properties!(&self.props, |rows| {
            partition_by(
                &mut indices,
                {
                    let read = prop_reader(prop as usize);
                    move |&i| read(&rows[i as usize]) > threshold
                },
                |_, _| {},
            )
        });
        (indices, split)
    }

    /// Deterministic evenly spaced selection for the coarse learning stage.
    /// Retain ordinals here so the learner materializes only its selected rows.
    pub(crate) fn evenly_sampled_indices(&self, target: usize) -> Vec<u32> {
        let selected = self.len().min(target);
        (0..selected)
            .map(|sample| (sample * self.len() / selected) as u32)
            .collect()
    }
}

/// Rows of one block of [`group_rows_in_place`]: a block of property rows is
/// 48-96 KiB, so the per-key buffers of a 32-leaf seed stay within a few
/// megabytes and every copy is a sequential run.
const GROUP_BLOCK_ROWS: usize = 1024;

/// Stable grouping of `rows` by `keys` (`counts[key]` rows per key) without
/// a second array. A cycle-following permutation moves every row in
/// cache-missing order and was a fifth of a large photo's wall time; here
/// every pass is sequential:
///
/// 1. Distribute: rows are read front to back into one block buffer per key;
///    a full buffer is written to the next block slot at the front, which the
///    read position has always passed.
/// 2. Order the written blocks by (key, sequence) with block swaps.
/// 3. From the last key down, shift each key's blocks right to its final
///    offset and append its partly filled buffer.
fn group_rows_in_place<T: Copy>(rows: &mut [T], keys: &[u16], counts: &[usize]) {
    const B: usize = GROUP_BLOCK_ROWS;
    debug_assert_eq!(rows.len(), keys.len());
    let num_keys = counts.len();
    let mut buffers: Vec<Vec<T>> = counts
        .iter()
        .map(|&count| Vec::with_capacity(count.min(B)))
        .collect();
    // Blocks written so far, per key, and each written slot's (key, sequence).
    let mut blocks = vec![0usize; num_keys];
    let mut slots: Vec<(u16, usize)> = Vec::with_capacity(rows.len() / B);
    for (i, &key) in keys.iter().enumerate() {
        let buffer = &mut buffers[key as usize];
        buffer.push(rows[i]);
        if buffer.len() == B {
            // Slots written, this one included, hold at most the i + 1 rows
            // read so far: the slot lies entirely behind the read position.
            let slot = slots.len();
            debug_assert!((slot + 1) * B <= i + 1);
            rows[slot * B..(slot + 1) * B].copy_from_slice(buffer);
            buffer.clear();
            slots.push((key, blocks[key as usize]));
            blocks[key as usize] += 1;
        }
    }

    // First block slot of each key once the blocks are in (key, sequence) order.
    let mut first_slot = vec![0usize; num_keys + 1];
    for key in 0..num_keys {
        first_slot[key + 1] = first_slot[key] + blocks[key];
    }
    let mut target: Vec<usize> = slots
        .iter()
        .map(|&(key, sequence)| first_slot[key as usize] + sequence)
        .collect();
    for slot in 0..target.len() {
        while target[slot] != slot {
            let other = target[slot];
            let (low, high) = rows.split_at_mut(slot.max(other) * B);
            low[slot.min(other) * B..][..B].swap_with_slice(&mut high[..B]);
            target.swap(slot, other);
        }
    }

    // A key's final offset is never left of its blocks (earlier keys only
    // add their buffered rows in between), so placing the last key first
    // overwrites nothing that is still to be moved.
    let mut end = rows.len();
    for key in (0..num_keys).rev() {
        let start = end - counts[key];
        let full = blocks[key] * B;
        let source = first_slot[key] * B;
        debug_assert!(source <= start);
        rows.copy_within(source..source + full, start);
        rows[start + full..end].copy_from_slice(&buffers[key]);
        end = start;
    }
    debug_assert_eq!(end, 0);
}

#[derive(Clone, Copy)]
pub(crate) struct MaLearnParams {
    pub(crate) alphabet: usize,
    pub(crate) max_leaves: usize,
    pub(crate) split_cost_bits: f32,
    pub(crate) min_node: usize,
    /// Whether leaves may use the Weighted Predictor and splits the WP-error
    /// property. Both force per-pixel WP state in the decoder.
    pub(crate) allow_wp: bool,
    /// Bitmask of decoder predictor ids leaves may use (bit p = predictor p).
    /// The lossy-modular path restricts leaves to scale-equivariant
    /// predictors; everywhere else this is `u16::MAX`.
    pub(crate) allowed_preds: u16,
    /// Bitmask of the predictors the frame's tree-less coder can use. The
    /// flat estimate a tree must beat is priced with these alone: a tree of
    /// one Zero-predictor leaf otherwise ties a baseline no frame can code.
    /// `u16::MAX` where no such coder competes.
    pub(crate) flat_preds: u16,
    /// How many of a node's cheapest predictors each side of a candidate
    /// split may choose from independently (libjxl's FindBestSplit scores
    /// every predictor per side). `1` scores both sides with the node's best
    /// predictor only.
    pub(crate) side_preds: usize,
    /// Split candidates evaluated per property per node (<= MAX_CANDIDATES).
    /// Photos want the full 32; near-deterministic palette index images
    /// overfit at more than 16.
    pub(crate) max_candidates: usize,
    /// Modal leaves: the Zero predictor of every node carries the node's
    /// most frequent sample value as its offset, so a leaf predicts the
    /// constant its context implies (an AA level of a palette index image)
    /// instead of 0; Left and Top carry the node's most frequent step from
    /// that neighbor (the next palette entry of a ramp). Needs
    /// `MaSamples::val`.
    pub(crate) modal_offsets: bool,
    /// Price a split by its threshold: `split_cost_bits` scaled by
    /// `THRESHOLD_COST_BASE`, rising with the size of the threshold as the
    /// tree stream codes it. A split at a small value is cheaper to signal
    /// than one far out in a tail.
    pub(crate) threshold_cost: bool,
    /// Lookahead: beside a node's best split, the best split of up to this
    /// many other properties is tried, and the one whose own gain plus the
    /// best split gains of its two children is largest is taken (0 = the
    /// greedy pick). Greedy growth misses a split that pays only through
    /// the splits it makes possible below it. Off under `modal_offsets`,
    /// whose index-first order is its own rule, and in learns with fewer
    /// than `LOOKAHEAD_MIN_LEAF_BUDGET` leaves.
    pub(crate) lookahead: u8,
    /// Grow-then-prune: bits one kept leaf is charged. 0 keeps best-first
    /// growth as it is. Otherwise the tree grows to its leaf cap at the
    /// caller's (small) `split_cost_bits` and `min_node`, then sibling
    /// leaves are merged bottom-up while the parent codes no more than the
    /// two of them plus this; greedy growth stops where no single split
    /// pays, pruning keeps a split whose descendants do.
    pub(crate) prune_leaf_bits: f32,
    /// A node holding more than one channel splits on the channel property
    /// only. The decoder resolves those splits once per channel, so every
    /// channel gets a tree of its own for free; left to the gains, the
    /// learner mixes channels in its early splits and codes larger.
    pub(crate) channel_first: bool,
    /// Bitmask of channel ids whose nodes may not use the Weighted Predictor
    /// or split on its error property (needs `channel_first`): the decoder
    /// then skips the per-pixel WP state for those channels.
    pub(crate) no_wp_channels: u32,
    /// Index first: a node above this depth holding `INDEX_FIRST_MIN_ROWS`
    /// rows splits on a neighbor's value (`INDEX_PROPS`) when that split
    /// pays and gains no less than 1 / `INDEX_FIRST_MAX_GAIN_RATIO` of the
    /// best one. On a palette index
    /// image ordered by color those values name the color family, and a
    /// tree that separates the families at its root shares the edge-shape
    /// splits below instead of repeating the partition inside every branch.
    /// 0 leaves the order to the gains.
    pub(crate) index_first_depth: u16,
    /// Shared-table growth after the regular one (`grow_shared`).
    pub(crate) shared_tables: Option<SharedTables>,
    /// Threshold refinement: a node of at most `FINE_MAX_ROWS` rows scores
    /// up to this many more thresholds of its winning property, taken
    /// between the winner's neighboring candidates. The candidates are
    /// quantiles of the property's distinct values, so a property with more
    /// values than candidates is first cut coarsely; 0 leaves it at that.
    pub(crate) fine_candidates: usize,
}

/// Settings of `grow_shared`, bit costs in sample-domain bits.
#[derive(Clone, Copy)]
pub(crate) struct SharedTables {
    /// Maximum number of clusters for the leaf histograms (up to `TABLE_CAPACITY`).
    pub(crate) tables: usize,
    /// A leaf opens a table when its cheapest existing one costs it this
    /// much more than its own histogram.
    pub(crate) new_table_bits: f32,
    /// What a node pays to keep a histogram of its own.
    pub(crate) own_bits: f32,
    pub(crate) split_cost_bits: f32,
    pub(crate) min_node: usize,
    /// Sources at or above this are left alone.
    pub(crate) max_bits_per_sample: f32,
}

/// The properties `MaLearnParams::index_first_depth` prefers: |N| and |W|.
static INDEX_PROPS: [u8; 2] = [4, 5];

/// Smaller nodes leave the split order to the gains: forced there, the
/// partition overfits small images.
const INDEX_FIRST_MIN_ROWS: usize = 4096;

/// Where another property gains more than this many times the best
/// neighbor-value split, the values name no family worth separating first
/// (scanned grey pages, whose trees grew 1.5% index first).
const INDEX_FIRST_MAX_GAIN_RATIO: f32 = 8.0;

/// Reusable scratch for scoring one property of one MA-tree node. One lives in
/// each encoder worker's `CoderScratch`, allowing independent properties to be
/// evaluated concurrently without per-node allocation.
pub(crate) struct MaPropertyScratch {
    probe: Vec<i32>,
    probe_present: Box<[u8; SHORT_PROBE_WIDTH]>,
    probe_bitmap: Box<[u64; PROBE_BITMAP_BITS / 64]>,
    /// Allocated on the first wide probe and zeroed as it is drained.
    wide_bitmap: Vec<u64>,
    cands: Vec<i32>,
    /// Candidate thresholds of every property of the node being scored.
    plans: Vec<SplitPlan>,
    /// Value -> bin tables of the plans with a narrow candidate span.
    luts: Vec<u8>,
    /// Every plan's `[bin][side pred][symbol]` histogram, back to back.
    multi_hist: Vec<u32>,
    /// Byte-sized histogram offsets, one per retained side predictor per row.
    split_slots: Vec<u8>,
    /// Seven-predictor scans use u16 for wider windows.
    wide_slots: Vec<[u16; 7]>,
    /// Distinct probe values kept for the winning property's refinement.
    fine_probes: Vec<Vec<i32>>,
    /// Value -> bin table of a threshold refinement.
    fine_luts: Vec<u8>,
    /// Residual histogram scratch of `rebase_modal` (modal offsets).
    multi_bin_count: Vec<u32>,
    /// Shared table costs accumulated through the current bin and in it.
    table_left: Vec<f32>,
    table_bin: Vec<f32>,
    /// Per predictor: running histogram of the `le` side.
    left_hist: Vec<u32>,
    /// Per predictor: token histogram and raw bits of the whole node.
    node_hist: Vec<u32>,
    node_nbits: Vec<u64>,
    /// Costs already computed when choosing the node's best predictor.
    node_costs: [f32; NUM_MA_PREDS],
    /// Reused across the nodes evaluated by this worker.
    side_preds: Vec<usize>,
    window: SymbolWindow,
    /// Per channel and predictor: the whole sample set's flat histograms.
    flat_hist: Vec<u32>,
}

impl Default for MaPropertyScratch {
    fn default() -> Self {
        Self {
            probe: Vec::with_capacity(MAX_QUANTILE_PROBE + 1),
            probe_present: heap_array(0),
            probe_bitmap: heap_array(0),
            wide_bitmap: Vec::new(),
            cands: Vec::with_capacity(MAX_CANDIDATES),
            plans: Vec::with_capacity(NUM_MA_PROPS),
            luts: Vec::new(),
            multi_hist: Vec::new(),
            split_slots: Vec::new(),
            wide_slots: Vec::new(),
            fine_probes: Vec::new(),
            fine_luts: Vec::new(),
            multi_bin_count: Vec::new(),
            table_left: Vec::new(),
            table_bin: Vec::new(),
            left_hist: Vec::new(),
            node_hist: Vec::new(),
            node_nbits: vec![0; NUM_MA_PREDS],
            node_costs: [f32::INFINITY; NUM_MA_PREDS],
            side_preds: Vec::new(),
            window: SymbolWindow::default(),
            flat_hist: Vec::new(),
        }
    }
}

impl MaPropertyScratch {
    fn prepare(&mut self, alphabet: usize) {
        if self.left_hist.len() < NUM_MA_PREDS * alphabet {
            self.left_hist.resize(NUM_MA_PREDS * alphabet, 0);
        }
        if self.node_hist.len() < NUM_MA_PREDS * alphabet {
            self.node_hist.resize(NUM_MA_PREDS * alphabet, 0);
        }
    }
}

/// One bit per shared table, in the original cluster order.
const TABLE_CAPACITY: usize = u32::BITS as usize;

/// Bit masks of the alternatives to one table for a particular symbol.
#[derive(Clone, Copy, Default)]
struct TableOrder {
    no_more: u32,
    less: u32,
}

/// The tables of `grow_shared`, grouped by symbol. Costs include raw bits.
pub(crate) struct Codebook {
    k: usize,
    cost: Vec<[f32; TABLE_CAPACITY]>,
    order: Vec<[TableOrder; TABLE_CAPACITY]>,
    /// Bits a node pays to keep a histogram of its own.
    own_bits: f32,
}

impl Codebook {
    fn from_tables(tables: &[Vec<f32>], own_bits: f32) -> Self {
        let k = tables.len();
        assert!((1..=TABLE_CAPACITY).contains(&k));
        let alphabet = tables[0].len();
        let mut cost = vec![[0.; TABLE_CAPACITY]; alphabet];
        let mut order = vec![[TableOrder::default(); TABLE_CAPACITY]; alphabet];
        for (t, table) in tables.iter().enumerate() {
            for (col, &rate) in cost.iter_mut().zip(table) {
                col[t] = rate;
            }
        }
        for (col, ranks) in cost.iter().zip(&mut order) {
            for (rank, &rate) in ranks.iter_mut().zip(&col[..k]) {
                for (j, &other) in col[..k].iter().enumerate() {
                    rank.no_more |= u32::from(other <= rate) << j;
                    rank.less |= u32::from(other < rate) << j;
                }
            }
        }
        Self {
            k,
            cost,
            order,
            own_bits,
        }
    }

    /// Update all tables together, keeping the symbol order of each sum.
    fn best(&self, hist: &[u32]) -> f32 {
        let mut sums = [0.0f32; TABLE_CAPACITY];
        for (&count, costs) in hist.iter().zip(&self.cost) {
            if count != 0 {
                for (sum, &rate) in sums.iter_mut().zip(costs) {
                    *sum += count as f32 * rate;
                }
            }
        }
        sums[..self.k].iter().copied().fold(f32::INFINITY, f32::min)
    }

    /// Retain the tables that are undominated over this predictor's symbols.
    /// An alternative must cost at most as much everywhere and beat the
    /// table somewhere. Earlier alternatives also win exact ties.
    fn retained(&self, active: &[usize]) -> Vec<usize> {
        let mut possible = [u32::MAX; TABLE_CAPACITY];
        let mut better: [u32; TABLE_CAPACITY] = std::array::from_fn(|i| (1 << i) - 1);
        for &s in active {
            let order = &self.order[s];
            for i in 0..TABLE_CAPACITY {
                possible[i] &= order[i].no_more;
                better[i] |= order[i].less;
            }
        }
        let mut kept = Vec::with_capacity(self.k);
        for i in 0..self.k {
            if possible[i] & better[i] == 0 {
                kept.push(i);
            }
        }
        kept
    }

    fn build(
        leaves: &[Vec<u32>],
        alphabet: usize,
        max_k: usize,
        new_bits: f32,
        own_bits: f32,
    ) -> Self {
        let raw = |s: usize| if s >= 16 { ((s >> 2) - 2) as f32 } else { 0.0 };
        let table = |counts: &[f64]| -> Vec<f32> {
            let n: f64 = counts.iter().sum();
            let eps = 0.25;
            counts
                .iter()
                .enumerate()
                .map(|(s, &c)| {
                    let p = (c + eps) / (n + eps * alphabet as f64);
                    (-f_log2(p)).min(13.0) as f32 + raw(s)
                })
                .collect()
        };
        let own = |h: &[u32]| -> f32 {
            let n: u32 = h.iter().sum();
            let mut b = 0.0f32;
            for (s, &c) in h.iter().enumerate() {
                if c != 0 {
                    b += c as f32 * (dirty_log2f(n as f32 / c as f32) + raw(s));
                }
            }
            b
        };
        let cross =
            |h: &[u32], t: &[f32]| -> f32 { h.iter().zip(t).map(|(&c, &r)| c as f32 * r).sum() };
        let mut order: Vec<usize> = (0..leaves.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(leaves[i].iter().sum::<u32>()));
        let mut sums: Vec<Vec<f64>> = Vec::new();
        let mut tables: Vec<Vec<f32>> = Vec::new();
        let mut assign = vec![0usize; leaves.len()];
        for &i in &order {
            let h = &leaves[i];
            let base = own(h);
            let mut best = (f32::INFINITY, 0usize);
            for (k, t) in tables.iter().enumerate() {
                let c = cross(h, t);
                if c < best.0 {
                    best = (c, k);
                }
            }
            if sums.is_empty() || (sums.len() < max_k && best.0 - base > new_bits) {
                sums.push(h.iter().map(|&c| c as f64).collect());
                tables.push(table(sums.last().unwrap()));
                assign[i] = sums.len() - 1;
            } else {
                for (a, &c) in sums[best.1].iter_mut().zip(h) {
                    *a += c as f64;
                }
                tables[best.1] = table(&sums[best.1]);
                assign[i] = best.1;
            }
        }
        for _ in 0..6 {
            for (i, h) in leaves.iter().enumerate() {
                let mut best = (f32::INFINITY, 0usize);
                for (k, t) in tables.iter().enumerate() {
                    let c = cross(h, t);
                    if c < best.0 {
                        best = (c, k);
                    }
                }
                assign[i] = best.1;
            }
            for sum in sums.iter_mut() {
                sum.fill(0.0);
            }
            for (i, h) in leaves.iter().enumerate() {
                for (a, &c) in sums[assign[i]].iter_mut().zip(h) {
                    *a += c as f64;
                }
            }
            for (t, sum) in tables.iter_mut().zip(&sums) {
                *t = table(sum);
            }
        }
        Self::from_tables(&tables, own_bits)
    }
}

/// A `Codebook` restricted to one node: per side predictor, the
/// tables no other table beats on every symbol the node holds, over the
/// predictor's symbol window.
struct NodeCodebook {
    own_bits: f32,
    /// Whole-node costs in predictor order, shared by all split plans.
    totals: Vec<f32>,
    preds: Vec<PredictorTables>,
}

struct PredictorTables {
    /// This predictor's entries in the node totals and running left costs.
    range: std::ops::Range<usize>,
    /// Costs in [packed symbol][kept table] order.
    costs: Vec<f32>,
}

impl PredictorTables {
    /// Every predictor has the same number of samples in this bin. Start
    /// with its first occupied symbol and stop when all samples are counted.
    /// Add the bin to the prefix separately to preserve rounding.
    fn bin_costs(&self, bin: &[u32], count: u32, sums: &mut [f32]) {
        let n = sums.len();
        let mut occupied = bin.iter().copied().enumerate().filter(|&(_, h)| h != 0);
        let (first, h) = occupied.next().unwrap();
        let row = &self.costs[first * n..][..n];
        for (sum, &rate) in sums.iter_mut().zip(row) {
            *sum = h as f32 * rate;
        }
        let mut remaining = count - h;
        if remaining == 0 {
            return;
        }
        for (s, h) in occupied {
            let row = &self.costs[s * n..][..n];
            for (sum, &rate) in sums.iter_mut().zip(row) {
                *sum += h as f32 * rate;
            }
            remaining -= h;
            if remaining == 0 {
                break;
            }
        }
    }
}

impl NodeCodebook {
    fn new(cb: &Codebook, preds: &[usize], window: &SymbolWindow, all_hist: &[u32]) -> Self {
        let alphabet = cb.cost.len();
        let mut totals = Vec::with_capacity(cb.k * preds.len());
        let per_pred = preds
            .iter()
            .zip(&window.spans)
            .map(|(&p, span)| {
                let node = &all_hist[p * alphabet..][..alphabet];
                let active: Vec<usize> = (0..alphabet).filter(|&s| node[s] != 0).collect();
                debug_assert_eq!(active.len(), span.width);
                let kept = cb.retained(&active);
                let start = totals.len();
                totals.resize(start + kept.len(), 0.0);
                let mut costs = Vec::with_capacity(kept.len() * span.width);
                let counts = &window.counts[span.offset..][..span.width];
                // Walk symbols in the same order as each table's dot product.
                for (&s, &count) in active.iter().zip(counts) {
                    for (&k, total) in kept.iter().zip(&mut totals[start..]) {
                        let cost = cb.cost[s][k];
                        costs.push(cost);
                        *total += count as f32 * cost;
                    }
                }
                PredictorTables {
                    range: start..totals.len(),
                    costs,
                }
            })
            .collect();
        Self {
            own_bits: cb.own_bits,
            totals,
            preds: per_pred,
        }
    }
}

struct Learner<'a> {
    cb: Option<Codebook>,
    s: &'a mut MaSamples,
    p: MaLearnParams,
    nodes: Vec<MaNode>,
    /// Per node: what it codes as a leaf, kept once it is split.
    info: Vec<NodeInfo>,
    leaves: u32,
    est_bits: f64,
}

/// A node's cost and leaf predictor, so pruning can turn a split node back
/// into the leaf it was scored as.
#[derive(Clone, Copy)]
struct NodeInfo {
    base_bits: f32,
    pred: u32,
    offset: i32,
    /// The node's rows in the learner's sample set, and its depth.
    start: u32,
    end: u32,
    depth: u16,
}

impl NodeInfo {
    fn of(pending: &Pending) -> Self {
        Self {
            base_bits: pending.base_bits,
            pred: pending.pred,
            offset: pending.offset,
            start: pending.start as u32,
            end: pending.end as u32,
            depth: pending.depth,
        }
    }
}

#[inline]
fn hist_entropy_bits(hist: &[u32], total: u32) -> f32 {
    if total == 0 {
        return 0.0;
    }
    // Reuse the split scorer's logarithms without reordering the sum.
    let logs = count_log2_table();
    let log_total = count_and_log(total, logs).1;
    let mut bits = 0.0f32;
    for &c in hist {
        if c != 0 {
            let (count, log_count) = count_and_log(c, logs);
            bits += count * (log_total - log_count);
        }
    }
    bits
}

// Split scoring needs both the float conversion and the logarithm of
// each population. Store them together in one shared 32 KiB table so a
// single lookup supplies both terms without changing their precision.
const COUNT_LOG_SIZE: usize = 4096;
type CountLogs = [(f32, f32); COUNT_LOG_SIZE];

fn count_log2_table() -> &'static CountLogs {
    static LOGS: OnceLock<Box<CountLogs>> = OnceLock::new();
    LOGS.get_or_init(|| {
        crate::util::heap_array_from_fn(|i| {
            // A finite value below log2(1) makes empty bins contribute +0.
            (i as f32, if i == 0 { -1.0 } else { dirty_log2f(i as f32) })
        })
    })
}

#[inline]
fn count_and_log(count: u32, logs: &CountLogs) -> (f32, f32) {
    logs.get(count as usize).copied().unwrap_or_else(|| {
        let count = count as f32;
        (count, dirty_log2f(count))
    })
}

// For a wide, sparsely occupied range, skip empty words through a second
// level of presence bits. Drain marked words to leave clean scratch.
// Matches the span of differences between unsigned 16-bit samples.
const WIDE_PROBE_BITS: usize = 1 << 17;

fn sort_wide_probe(probe: &mut Vec<i32>, min: i32, bitmap: &mut Vec<u64>) {
    bitmap.resize(WIDE_PROBE_BITS / 64, 0);
    let mut marked = [0u64; WIDE_PROBE_BITS / (64 * 64)];
    for &v in probe.iter() {
        let bit = (v - min) as usize;
        let word = bit / 64;
        bitmap[word] |= 1 << (bit % 64);
        marked[word / 64] |= 1 << (word % 64);
    }
    probe.clear();
    for (group, mut words) in marked.into_iter().enumerate() {
        while words != 0 {
            let word = group * 64 + words.trailing_zeros() as usize;
            words &= words - 1;
            let mut bits = std::mem::take(&mut bitmap[word]);
            while bits != 0 {
                probe.push(min + (word * 64 + bits.trailing_zeros() as usize) as i32);
                bits &= bits - 1;
            }
        }
    }
}

fn sort_unique_probe(
    probe: &mut Vec<i32>,
    bitmap: &mut [u64; PROBE_BITMAP_BITS / 64],
    wide: &mut Vec<u64>,
) {
    if probe.len() < 32 {
        probe.sort_unstable();
        probe.dedup();
        return;
    }
    let (min, max) = probe.iter().fold((i32::MAX, i32::MIN), |(min, max), &v| {
        (min.min(v), max.max(v))
    });
    if min == max {
        probe.truncate(1);
        return;
    }
    // Widen before subtracting: properties can span the entire i32 range.
    let span = max as i64 - min as i64;
    if span >= PROBE_BITMAP_BITS as i64 {
        // For short probes, sorting costs less than indexing the wide range.
        if span < WIDE_PROBE_BITS as i64 && probe.len() >= 128 {
            return sort_wide_probe(probe, min, wide);
        }
        probe.sort_unstable();
        probe.dedup();
        return;
    }
    let words = span as usize / 64 + 1;
    bitmap[..words].fill(0);
    for &v in probe.iter() {
        let bit = (v - min) as usize;
        bitmap[bit / 64] |= 1 << (bit % 64);
    }
    // Enumerating presence bits preserves quantiles over distinct values.
    // There are at most probe.len() set bits, so the existing buffer suffices.
    let mut output = probe.iter_mut();
    let mut len = 0;
    for (word, &bits) in bitmap[..words].iter().enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let offset = word * 64 + bits.trailing_zeros() as usize;
            *output.next().unwrap() = min + offset as i32;
            len += 1;
            bits &= bits - 1;
        }
    }
    probe.truncate(len);
}

#[inline]
fn probe_stride(rows: usize) -> usize {
    let stride = (rows / MAX_QUANTILE_PROBE).max(1);
    if stride.is_multiple_of(2) {
        stride + 1
    } else {
        stride
    }
}

/// Gather a strided probe once for all columns of a node. An odd stride
/// greater than one leaves fewer than twice MAX_QUANTILE_PROBE rows, so
/// further calls to probe_values on this slice visit every selected row.
fn probe_rows<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    stride: usize,
) -> std::borrow::Cow<'_, [[T; NUM_STORED_PROPS]]> {
    if stride == 1 {
        return std::borrow::Cow::Borrowed(properties);
    }
    let rows: Vec<_> = properties.iter().step_by(stride).copied().collect();
    debug_assert_eq!(probe_stride(rows.len()), 1);
    std::borrow::Cow::Owned(rows)
}

/// Read all columns of each probed row together. A constant stored column
/// gives at most one candidate value for both its signed and absolute forms.
fn probe_ranges<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
) -> ([T; NUM_STORED_PROPS], [T; NUM_STORED_PROPS]) {
    let mut lo = properties[0];
    let mut hi = lo;
    for row in &properties[1..] {
        for i in 0..NUM_STORED_PROPS {
            lo[i] = lo[i].min(row[i]);
            hi[i] = hi[i].max(row[i]);
        }
    }
    (lo, hi)
}

/// The probe's distinct values in ascending order. Common narrow columns
/// use one byte per value, avoiding a read-modify-write for every hit.
/// Other columns use the original range-adaptive selection.
fn probe_values<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    prop: usize,
    scratch: &mut MaPropertyScratch,
) {
    let stride = probe_stride(properties.len());
    let read = prop_reader(prop);
    scratch.probe.clear();
    if properties.len() >= 64 && std::mem::size_of::<T>() == 2 {
        const BIAS: i32 = 768;
        const WIDTH: usize = 2048;
        // One bit in touched covers 32 entries. Visit only occupied blocks.
        let mut present = [0u8; WIDTH];
        let mut range = 0u32;
        let mut touched = 0u64;
        for row in properties.iter().step_by(stride) {
            let bit = read(row).wrapping_add(BIAS) as u32;
            // OR the unmasked offsets. An outlier, including a negative
            // offset, invalidates the entire table before any value is read.
            range |= bit;
            let index = bit as usize & (WIDTH - 1);
            present[index] = 1;
            touched |= 1 << (index >> 5);
        }
        if range < WIDTH as u32 {
            let blocks = present.as_chunks::<32>().0;
            while touched != 0 {
                let word = touched.trailing_zeros() as usize;
                touched &= touched - 1;
                for (part, &bytes) in blocks[word].as_chunks::<8>().0.iter().enumerate() {
                    // Each set byte contributes its low bit, in value order.
                    let mut bits = u64::from_le_bytes(bytes);
                    while bits != 0 {
                        scratch.probe.push(
                            (word * 32 + part * 8) as i32 + (bits.trailing_zeros() / 8) as i32
                                - BIAS,
                        );
                        bits &= bits - 1;
                    }
                }
            }
            return;
        }
    }
    scratch
        .probe
        .extend(properties.iter().step_by(stride).map(read));
    sort_unique_probe(
        &mut scratch.probe,
        &mut scratch.probe_bitmap,
        &mut scratch.wide_bitmap,
    );
}

const SHORT_PROBE_WIDTH: usize = 2048;

/// Set-bit positions in ascending order, padded with zeros.
static PROBE_OFFSETS: [[u8; 8]; 256] = {
    let mut offsets = [[0; 8]; 256];
    let mut mask = 0usize;
    while mask < offsets.len() {
        let mut bits = mask;
        let mut i = 0;
        while bits != 0 {
            offsets[mask][i] = bits.trailing_zeros() as u8;
            bits &= bits - 1;
            i += 1;
        }
        mask += 1;
    }
    offsets
};

/// The sampled minimum and maximum bound all presence table writes.
/// For short ranges, visit the whole range instead of tracking blocks.
fn probe_short_range<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    prop: usize,
    (lo, hi): (i32, i32),
    scratch: &mut MaPropertyScratch,
) {
    let read = prop_reader(prop);
    let len = ((hi - lo) as usize + 1).next_multiple_of(8);
    let present = &mut scratch.probe_present;
    present[..len].fill(0);
    for row in properties {
        let offset = (read(row) - lo) as usize;
        debug_assert!(offset <= (hi - lo) as usize);
        // The mask is an identity for a bounded offset.
        present[offset & (SHORT_PROBE_WIDTH - 1)] = 1;
    }
    scratch.probe.resize(len, 0);
    let mut used = 0;
    for (part, &bytes) in present[..len].as_chunks::<8>().0.iter().enumerate() {
        // Each byte is 0 or 1. Gather their low bits into the top byte,
        // with the lowest value in bit 0, without any carries.
        let mask = (u64::from_le_bytes(bytes).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
        let base = lo + (part * 8) as i32;
        let values = PROBE_OFFSETS[mask as usize].map(|v| base + i32::from(v));
        // At most eight values per preceding word. The next store
        // overwrites the padding, and the final truncate drops the rest.
        scratch.probe[used..used + 8].copy_from_slice(&values);
        used += mask.count_ones() as usize;
    }
    scratch.probe.truncate(used);
}

fn pick_candidates(max_candidates: usize, scratch: &mut MaPropertyScratch) -> usize {
    if scratch.probe.len() < 2 {
        return 0;
    }
    // Thresholds at even quantiles of the distinct probe values; the max value
    // is excluded so the `gt` side is never structurally empty.
    scratch.cands.clear();
    let distinct = scratch.probe.len() - 1;
    let n = distinct.min(max_candidates.min(MAX_CANDIDATES));
    // The probe is sorted and unique. Since n <= distinct, successive
    // quantile indices always advance, even when every cut is selected.
    if n == distinct {
        scratch.cands.extend_from_slice(&scratch.probe[..n]);
    } else {
        scratch
            .cands
            .extend((0..n).map(|k| scratch.probe[k * distinct / n]));
    }
    n
}

/// Best split of contiguous rows on one property: candidate thresholds at
/// value quantiles, every planned property binned in one pass over the rows,
/// then each side independently picks its cheapest predictor among `preds`
/// (libjxl FindBestSplit semantics). The children are re-scored with every
/// predictor afterwards, so this only decides *where* to split, but that is
/// exactly what a node-locked predictor gets wrong on mixed content.
/// Candidate spans up to this wide get a direct value -> bin table instead
/// of comparing each sample with the thresholds.
const LUT_MAX_SPAN: usize = 4096;

/// Candidate thresholds of one property for one node, with the location of
/// its bins in the node's shared multi-property histogram.
#[derive(Clone, Copy)]
struct SplitPlan {
    prop: u8,
    /// `prop`'s stored column, and whether it reads as the column's |·|.
    column: u8,
    abs: bool,
    ncand: u8,
    use_lut: bool,
    lo_v: i32,
    hi_v: i32,
    /// Start of this property's value -> bin table in the shared LUT buffer.
    lut_start: u32,
    /// Start of this property's bins, each with packed side-predictor spans.
    hist_start: u32,
    /// One bin's span inside the block.
    bin_stride: u32,
    /// Unused entries are i32::MAX, so a padded cut never falls below a sample.
    cands: [i32; MAX_CANDIDATES],
}

impl SplitPlan {
    #[inline(always)]
    fn value<T: MaProperty>(&self, row: &[T; NUM_STORED_PROPS]) -> i32 {
        let v: i32 = row[self.column as usize].into();
        if self.abs { v.abs() } else { v }
    }

    /// bin = number of candidates < v; v <= cands[j] iff bin <= j.
    #[inline]
    fn bin_for(&self, v: i32, luts: &[u8]) -> usize {
        if self.use_lut {
            let offset = (v.max(self.lo_v).min(self.hi_v) - self.lo_v) as usize;
            luts[self.lut_start as usize + offset] as usize
        } else {
            self.cands[..self.ncand as usize].partition_point(|&c| c < v)
        }
    }

    fn hist_len(&self) -> usize {
        (self.ncand as usize + 1) * self.bin_stride as usize
    }
}

/// A symbol absent from the node contributes +0 to both sides of every
/// candidate split. Pack only occupied symbols, in ascending symbol order,
/// so the nonzero entropy and table terms retain their summation order.
#[derive(Default)]
struct SymbolWindow {
    small_counts: bool,
    bin_stride: usize,
    spans: Vec<PredictorSpan>,
    counts: Vec<u32>,
}

struct PredictorSpan {
    width: usize,
    offset: usize,
    /// Symbols with raw bits form a suffix even after packing out the holes.
    raw_widths: Vec<u8>,
    /// Token to packed histogram slot, resolved once per sample for all plans.
    slots: [u16; 256],
}

impl PredictorSpan {
    #[inline]
    fn slot(&self, token: u8) -> usize {
        self.slots[token as usize] as usize
    }
}

impl SymbolWindow {
    #[cfg(test)]
    fn new(preds: &[usize], alphabet: usize, all_hist: &[u32]) -> Self {
        let mut window = Self::default();
        window.prepare(preds, alphabet, all_hist);
        window
    }

    fn prepare(&mut self, preds: &[usize], alphabet: usize, all_hist: &[u32]) {
        const { assert!(NUM_MA_PREDS * 256 <= u16::MAX as usize) };
        self.counts.clear();
        self.counts.reserve(preds.len() * alphabet);
        self.spans.resize_with(preds.len(), || PredictorSpan {
            width: 0,
            offset: 0,
            raw_widths: Vec::new(),
            slots: [0; 256],
        });
        self.small_counts = true;
        for (&p, span) in preds.iter().zip(&mut self.spans) {
            let h = &all_hist[p * alphabet..(p + 1) * alphabet];
            span.offset = self.counts.len();
            span.raw_widths.clear();
            for (s, &count) in h.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                // Only tokens present in this node are looked up. Every such
                // slot is overwritten before the scans start.
                span.slots[s] = self.counts.len() as u16;
                if s >= 16 {
                    // The raw-bit cost belongs to the original symbol id.
                    span.raw_widths.push(((s >> 2) - 2) as u8);
                }
                self.small_counts &= (count as usize) < COUNT_LOG_SIZE;
                self.counts.push(count);
            }
            span.width = self.counts.len() - span.offset;
        }
        self.bin_stride = self.counts.len().max(1);
    }
}

/// Candidate thresholds of `prop` over the node, or `None` when the property
/// has fewer than two distinct probed values. A narrow span gets its
/// value -> bin table appended to `luts`; `hist_start` is where the
/// property's block will live and `bin_stride` is its number of cells per bin.
#[allow(clippy::too_many_arguments)]
fn plan_split<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    rows: usize,
    prop: usize,
    max_candidates: usize,
    bin_stride: usize,
    hist_start: u32,
    luts: &mut Vec<u8>,
    scratch: &mut MaPropertyScratch,
    range: Option<(i32, i32)>,
) -> Option<SplitPlan> {
    if let Some((lo, hi)) = range
        && hi.abs_diff(lo) < SHORT_PROBE_WIDTH as u32
    {
        probe_short_range(properties, prop, (lo, hi), scratch);
    } else {
        probe_values(properties, prop, scratch);
    }
    let ncand = pick_candidates(max_candidates, scratch);
    if ncand == 0 {
        return None;
    }
    Some(plan_from_candidates(
        &scratch.cands[..ncand],
        rows,
        prop,
        bin_stride,
        hist_start,
        luts,
    ))
}

/// The plan of `prop` over ascending thresholds `cands_src`, none of them
/// the property's maximum in the node.
fn plan_from_candidates(
    cands_src: &[i32],
    rows: usize,
    prop: usize,
    bin_stride: usize,
    hist_start: u32,
    luts: &mut Vec<u8>,
) -> SplitPlan {
    let ncand = cands_src.len();
    let lo_v = cands_src[0];
    // The maximum probed value is excluded, so the last threshold has room
    // for the overflow bin's sentinel.
    let hi_v = cands_src[ncand - 1] + 1;
    let span = (hi_v as i64 - lo_v as i64) as usize;
    let use_lut = span <= LUT_MAX_SPAN && span <= 4 * rows + 64;
    let lut_start = luts.len();
    if use_lut {
        if span <= 16 * ncand {
            // A bin changes just after each distinct cut. For short gaps,
            // prefix-sum those markers instead of filling each run separately.
            let len = span + 1;
            luts.resize(lut_start + len.next_multiple_of(8), 0);
            let lut = &mut luts[lut_start..];
            for &cut in cands_src {
                lut[(cut - lo_v) as usize + 1] = 1;
            }
            // Multiplication by repeated ones gives eight inclusive byte
            // sums in value order. The total fits in one byte, so no
            // carries cross a byte boundary, even with the previous sum.
            const { assert!(MAX_CANDIDATES <= u8::MAX as usize) };
            const ONES: u64 = 0x0101_0101_0101_0101;
            let mut previous = 0;
            for block in lut.as_chunks_mut::<8>().0 {
                let sums = (u64::from_le_bytes(*block) + previous).wrapping_mul(ONES);
                *block = sums.to_le_bytes();
                previous = sums >> 56;
            }
            luts.truncate(lut_start + len);
        } else {
            // With long gaps, fill the constant runs directly.
            luts.reserve(span + 1);
            for (k, &cut) in cands_src.iter().enumerate() {
                luts.resize(lut_start + (cut - lo_v) as usize + 1, k as u8);
            }
            luts.push(ncand as u8);
        }
    }
    let mut cands = [i32::MAX; MAX_CANDIDATES];
    cands[..ncand].copy_from_slice(cands_src);
    let (column, abs) = properties::prop_column(prop);
    SplitPlan {
        prop: prop as u8,
        column: column as u8,
        abs,
        ncand: ncand as u8,
        use_lut,
        lo_v,
        hi_v,
        lut_start: lut_start as u32,
        hist_start,
        bin_stride: bin_stride as u32,
        cands,
    }
}

/// Thresholds of `prop` strictly between `lo` and `hi` (open ends where
/// `None`) other than `at`, at most `max_fine` at even quantiles of the
/// node's distinct probed values, into `scratch.cands`. Returns how many.
fn pick_fine_candidates(
    prop: usize,
    (lo, at, hi): (Option<i32>, i32, Option<i32>),
    max_fine: usize,
    scratch: &mut MaPropertyScratch,
) -> usize {
    let probe = &mut scratch.fine_probes[prop];
    scratch.cands.clear();
    let Some(&max) = probe.last() else {
        return 0;
    };
    probe.retain(|&v| {
        v < max && v != at && lo.is_none_or(|lo| v > lo) && hi.is_none_or(|hi| v < hi)
    });
    let distinct = probe.len();
    let n = distinct.min(max_fine.min(MAX_CANDIDATES));
    for k in 0..n {
        scratch.cands.push(probe[k * distinct / n]);
    }
    n
}

/// Nodes of more rows keep their coarse threshold: refining them gained
/// nothing (four images, +0.2 % on three) and their scans are the long ones.
const FINE_MAX_ROWS: usize = 4096;

/// Histogram offsets for a fixed number of side predictors in a sample row.
fn wide_split_slots<'a, const N: usize>(
    tokens: &'a [[u8; NUM_MA_PREDS]],
    preds: [usize; N],
    spans: &'a [PredictorSpan; N],
) -> impl Iterator<Item = [usize; N]> + 'a {
    assert!(preds.iter().all(|&p| p < NUM_MA_PREDS));
    tokens
        .iter()
        .map(move |toks| std::array::from_fn(|i| spans[i].slot(toks[preds[i]])))
}

// Screen art has long runs of samples with identical predictors and
// non-spatial properties. Count those properties once per run, and
// account for each sample's coordinates while finding the run boundary.
fn scan_split_runs<T: MaProperty, const N: usize>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    plans: &[SplitPlan],
    luts: &[u8],
    preds: [usize; N],
    window: &SymbolWindow,
    hist: &mut [u32],
) {
    // A run contributes to every non-spatial property. Bind the short
    // lookups once, keeping wide threshold searches out of that loop.
    let mut lookups = Vec::with_capacity(plans.len());
    let mut wide = Vec::new();
    let mut axes = [None; 2];
    for plan in plans {
        if matches!(plan.prop, 2 | 3) {
            axes[(plan.prop - 2) as usize] = Some(plan);
        } else if plan.use_lut {
            let (lo, hi) = (plan.lo_v, plan.hi_v);
            let start = plan.lut_start as usize;
            let lut = &luts[start..=start + (hi - lo) as usize];
            let value = prop_reader::<T>(plan.prop as usize);
            let bin = move |row: &[T; NUM_STORED_PROPS]| {
                lut[(value(row).clamp(lo, hi) - lo) as usize] as usize
            };
            lookups.push((plan.hist_start, bin));
        } else {
            wide.push(plan);
        }
    }
    let spatial = if let [Some(y), Some(x)] = axes
        && y.use_lut
        && x.use_lut
    {
        Some([y, x].map(|plan| {
            let (lo, hi) = (plan.lo_v, plan.hi_v);
            let start = plan.lut_start as usize;
            // X and Y are visited for every row, even inside a run.
            // Keep both maps local with a fixed bound on the bin lookup.
            let len = (hi - lo) as usize + 1;
            let mut lut = [0u8; LUT_MAX_SPAN + 1];
            lut[..len].copy_from_slice(&luts[start..start + len]);
            let bin = move |v: T| lut[(v.into().clamp(lo, hi) - lo) as usize] as usize;
            (plan, bin)
        }))
    } else {
        // Keep independent scans for single axes and wide coordinates.
        for plan in axes.into_iter().flatten() {
            let start = plan.hist_start as usize;
            scan_split_plan(
                properties,
                tokens,
                plan,
                luts,
                &preds,
                window,
                None,
                &mut hist[start..start + plan.hist_len()],
            );
        }
        None
    };

    // All predictors in a run see the same X and Y bins. Count each axis
    // once per tuple of predictor slots, then expand into the original bins.
    // Limit scratch to about 4 KiB, independent of the number of samples.
    const GROUPS: usize = 16;
    let mut groups = [(None, [[0u32; MAX_CANDIDATES + 1]; 2]); GROUPS];
    let stride = window.bin_stride;

    // The same non-spatial row often returns after a gap. Keep one
    // representative and a total per entry. Reserve empty entries for
    // longer runs so that isolated samples do not crowd them out.
    const ENTRIES: usize = 256;
    let mut pending = [(0usize, 0u32); ENTRIES];
    let slots_for = |tok: &[u8; NUM_MA_PREDS]| -> [u16; N] {
        std::array::from_fn(|k| window.spans[k].slots[tok[preds[k]] as usize])
    };
    let add = |hist: &mut [u32], index: usize, slots: [u16; N], count: u32| {
        let row = &properties[index];
        let mut update = |start: u32, bin: usize| {
            let base = start as usize + bin * stride;
            for slot in slots {
                hist[base + slot as usize] += count;
            }
        };
        for (start, bin) in &lookups {
            update(*start, bin(row));
        }
        for &plan in &wide {
            update(plan.hist_start, plan.bin_for(plan.value(row), luts));
        }
    };
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        let slots = slots_for(tok);
        let end = if let Some([(y, by), (x, bx)]) = &spatial {
            let index = slots.iter().fold(0, |a, b| a ^ b) as usize & (GROUPS - 1);
            let (key, counts) = &mut groups[index];
            // The index only selects a cache entry. Check all slots
            // before sharing counters and count collisions directly.
            if *key.get_or_insert(slots) == slots {
                visit_split_run(properties, tokens, i, |row| {
                    counts[0][by(row[2])] += 1;
                    counts[1][bx(row[3])] += 1;
                })
            } else {
                visit_split_run(properties, tokens, i, |row| {
                    let a = y.hist_start as usize + by(row[2]) * stride;
                    let b = x.hist_start as usize + bx(row[3]) * stride;
                    for slot in slots {
                        hist[a + slot as usize] += 1;
                        hist[b + slot as usize] += 1;
                    }
                })
            }
        } else {
            visit_split_run(properties, tokens, i, |_| {})
        };

        // Use a few tokens, the north sample and the first reference
        // to choose a slot. Only a full match can share counts. X and Y
        // have already been counted for every sample above.
        let row = &properties[i];
        let north: i32 = row[properties::prop_column(6).0].into();
        let reference: i32 = row[properties::prop_column(17).0].into();
        let key = u32::from_le_bytes([tok[0], tok[1], tok[2], tok[3]])
            ^ north as u32
            ^ (reference as u32).rotate_left(8);
        let slot = key.wrapping_mul(0x9e37_79b9) >> (32 - ENTRIES.trailing_zeros());
        let (first, total) = &mut pending[slot as usize];
        let count = (end - i) as u32;
        if *total == 0 && count >= 4 {
            *first = i;
            *total = count;
        } else if *total != 0
            && tokens[*first] == *tok
            && same_split_properties(&properties[*first], row)
        {
            *total += count;
        } else {
            add(hist, i, slots, count);
        }
        i = end;
    }
    for (first, total) in pending {
        if total != 0 {
            add(hist, first, slots_for(&tokens[first]), total);
        }
    }
    if let Some(axes) = spatial {
        for (key, counts) in &groups {
            let Some(slots) = key else { continue };
            for ((plan, _), counts) in axes.iter().zip(counts) {
                for (bin, &count) in counts[..=plan.ncand as usize].iter().enumerate() {
                    let base = plan.hist_start as usize + bin * stride;
                    for &slot in slots {
                        hist[base + slot as usize] += count;
                    }
                }
            }
        }
    }
}

// Visit coordinates while finding the end of a run. Every other property
// and all predictor tokens must match the first row.
#[inline(always)]
fn visit_split_run<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    start: usize,
    mut visit: impl FnMut(&[T; NUM_STORED_PROPS]),
) -> usize {
    let first = &properties[start];
    let token = &tokens[start];
    let mut end = start;
    loop {
        visit(&properties[end]);
        end += 1;
        if end == tokens.len()
            || &tokens[end] != token
            || !same_split_properties(&properties[end], first)
        {
            return end;
        }
    }
}

/// A cheap estimate only selects the counting algorithm. Both paths
/// count the same samples, including every mismatch in a predicted run.
fn repeated_tokens(tokens: &[[u8; NUM_MA_PREDS]]) -> bool {
    repeated_samples(tokens, |_| true)
}

// Split runs must also match every non-spatial property. Equal tokens
// alone are common on photos even when those properties keep changing.
fn same_split_properties<T: MaProperty>(
    a: &[T; NUM_STORED_PROPS],
    b: &[T; NUM_STORED_PROPS],
) -> bool {
    a[..2] == b[..2] && a[4..] == b[4..]
}

fn repeated_split_rows<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
) -> bool {
    repeated_samples(tokens, |i| {
        same_split_properties(&properties[i], &properties[i + 1])
    })
}

fn repeated_samples(tokens: &[[u8; NUM_MA_PREDS]], matches: impl Fn(usize) -> bool) -> bool {
    tokens.len() >= 1024
        && (0..64)
            .filter(|&j| {
                let i = j * (tokens.len() / 64);
                tokens[i] == tokens[i + 1] && matches(i)
            })
            .count()
            >= 24
}

// Bound per-row IDs to 256 KiB for four predictors and 512 KiB for seven.
const PAIR_SCAN_ROWS: usize = 1 << 16;

/// Count each pair of predictor symbols with one increment per property.
/// For an odd predictor count the last predictor keeps its own counters.
/// IDs are local to this block. Return false before updating `hist` if the
/// joint alphabet is too large to pay for projecting back to single symbols.
fn scan_split_pairs<T: MaProperty, const N: usize, const K: usize>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    plans: &[SplitPlan],
    luts: &[u8],
    preds: [usize; N],
    window: &SymbolWindow,
    hist: &mut [u32],
) -> bool {
    const { assert!(matches!(N, 4 | 7) && K == N.div_ceil(2)) };
    let spans: &[PredictorSpan; N] = window.spans.as_slice().try_into().unwrap();
    // A pair costs two additions per bin to project. Bound the joint
    // alphabet by the rows per bin and cap temporary storage per pair.
    const IDS_PER_PAIR: usize = 768;
    let bins: usize = plans.iter().map(|plan| plan.ncand as usize + 1).sum();
    let limit = (tokens.len() * plans.len() / bins).min(IDS_PER_PAIR * (N / 2));
    // Reserve the first counters for the unpaired predictor, if present.
    let last = &spans[N - 1];
    let single = if N.is_multiple_of(2) { 0 } else { last.width };
    let mut starts = [0; K];
    let mut size = 0;
    for (i, start) in starts[..N / 2].iter_mut().enumerate() {
        *start = size;
        size += spans[2 * i].width * spans[2 * i + 1].width;
    }
    // Each pair occupies its own Cartesian product. Only observed
    // combinations get a counter.
    let mut ids = vec![u16::MAX; size];
    let mut pairs = Vec::with_capacity(limit + N / 2);
    let mut slots = Vec::with_capacity(tokens.len());
    for offsets in wide_split_slots(tokens, preds, spans) {
        let mut row = [0u16; K];
        for i in 0..N / 2 {
            let a = offsets[2 * i];
            let b = offsets[2 * i + 1];
            let right = &spans[2 * i + 1];
            let index = starts[i] + (a - spans[2 * i].offset) * right.width + (b - right.offset);
            let id = &mut ids[index];
            if *id == u16::MAX {
                *id = (single + pairs.len()) as u16;
                pairs.push([a as u16, b as u16]);
            }
            row[i] = *id;
        }
        if pairs.len() > limit {
            return false;
        }
        if !N.is_multiple_of(2) {
            row[K - 1] = (offsets[N - 1] - last.offset) as u16;
        }
        slots.push(row);
    }

    let stride = single + pairs.len();
    // Keep just one property's joint histogram live. Include the overflow
    // bin, and add to any counts already produced by earlier blocks.
    drop(ids);
    let mut joint = Vec::with_capacity(stride * (MAX_CANDIDATES + 1));
    for plan in plans {
        let packed = SplitPlan {
            bin_stride: stride as u32,
            ..*plan
        };
        joint.clear();
        joint.resize(packed.hist_len(), 0);
        scan_split_plan_fixed(
            properties,
            &packed,
            luts,
            slots.iter().map(|r| r.map(usize::from)),
            &mut joint,
        );
        let dst = &mut hist[plan.hist_start as usize..][..plan.hist_len()];
        for (bin, counts) in dst
            .chunks_exact_mut(window.bin_stride)
            .zip(joint.chunks_exact(stride))
        {
            if !N.is_multiple_of(2) {
                for (dst, &count) in bin[last.offset..].iter_mut().zip(&counts[..single]) {
                    *dst += count;
                }
            }
            for (&[left, right], &count) in pairs.iter().zip(&counts[single..]) {
                bin[left as usize] += count;
                bin[right as usize] += count;
            }
        }
    }
    true
}

/// Seven predictors need a third pair dictionary and a separate counter
/// per unpaired symbol. Only build those dictionaries for full blocks.
fn scan_split_blocks<T: MaProperty, const N: usize, const K: usize>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    plans: &[SplitPlan],
    luts: &[u8],
    preds: [usize; N],
    window: &SymbolWindow,
    hist: &mut [u32],
) {
    let min_rows = if N == 7 {
        PAIR_SCAN_ROWS
    } else {
        SERIAL_MULTI_SCAN_MIN_SAMPLES
    };
    for (rows, block) in properties
        .chunks(PAIR_SCAN_ROWS)
        .zip(tokens.chunks(PAIR_SCAN_ROWS))
    {
        if block.len() >= min_rows
            && plans.len() >= 4
            && scan_split_pairs::<_, N, K>(rows, block, plans, luts, preds, window, hist)
        {
            continue;
        }
        scan_tiled_split_plans(rows, block, plans, luts, preds, window, hist);
    }
}

/// Bind one property's thresholds at a time, reusing a tile of symbol
/// offsets across all properties. The tile holds at most 14 KiB for the
/// seven lossless predictors or 28 KiB for the full DC predictor set.
fn scan_tiled_split_plans<T: MaProperty, const N: usize>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    plans: &[SplitPlan],
    luts: &[u8],
    preds: [usize; N],
    window: &SymbolWindow,
    hist: &mut [u32],
) {
    let spans = window
        .spans
        .as_slice()
        .try_into()
        .expect("one span per predictor");
    const TILE: usize = 1024;
    let mut packed = Vec::new();
    let mut wide = Vec::new();
    for (props, block) in properties.chunks(TILE).zip(tokens.chunks(TILE)) {
        let offsets = wide_split_slots(block, preds, spans);
        if N <= 7 && window.bin_stride <= 256 {
            packed.clear();
            packed.extend(offsets.map(|r| r.map(|i| i as u8)));
            for plan in plans {
                let dst = &mut hist[plan.hist_start as usize..];
                // A following plan can supply the packed scan's addressable
                // tail. Only slots inside the current plan are ever updated.
                let padded = plan.hist_len() + 256 - window.bin_stride;
                if plan.use_lut && padded <= dst.len() {
                    scan_packed_split(props, plan, luts, &packed, &mut dst[..padded]);
                } else {
                    scan_split_plan_fixed(
                        props,
                        plan,
                        luts,
                        packed.iter().map(|r| r.map(usize::from)),
                        &mut dst[..plan.hist_len()],
                    );
                }
            }
        } else {
            wide.clear();
            wide.extend(offsets.map(|r| r.map(|i| i as u16)));
            for plan in plans {
                let start = plan.hist_start as usize;
                scan_split_plan_fixed(
                    props,
                    plan,
                    luts,
                    wide.iter().map(|r| r.map(usize::from)),
                    &mut hist[start..start + plan.hist_len()],
                );
            }
        }
    }
}

/// Bin every planned property. Every side predictor's token lies in its
/// span, so a bin's row count is the sum of any predictor's span. Pure
/// integer counts add exactly across tiles and parallel chunks.
fn scan_split_plans<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    plans: &[SplitPlan],
    luts: &[u8],
    preds: &[usize],
    window: &SymbolWindow,
    hist: &mut [u32],
) {
    debug_assert_eq!(properties.len(), tokens.len());
    if plans.len() > 3 && repeated_split_rows(properties, tokens) {
        if let Ok(&p) = <&[usize; 4]>::try_from(preds) {
            return scan_split_runs(properties, tokens, plans, luts, p, window, hist);
        }
        if let Ok(&p) = <&[usize; 7]>::try_from(preds) {
            return scan_split_runs(properties, tokens, plans, luts, p, window, hist);
        }
    }
    if plans.len() > 1
        && let Ok(&preds) = <&[usize; NUM_MA_PREDS]>::try_from(preds)
    {
        return scan_tiled_split_plans(properties, tokens, plans, luts, preds, window, hist);
    }
    if let &[pred] = preds {
        // One side predictor needs only one offset per row. Work on a
        // cache-sized tile with the thresholds fixed in the inner loop.
        const TILE: usize = 1024;
        let span = &window.spans[0];
        assert!(pred < NUM_MA_PREDS);
        // A single predictor has at most 256 occupied symbols.
        debug_assert!(window.bin_stride <= 256);
        let mut slots = [0u8; TILE];
        for (props, toks) in properties.chunks(TILE).zip(tokens.chunks(TILE)) {
            for (dst, row) in slots.iter_mut().zip(toks) {
                *dst = span.slot(row[pred]) as u8;
            }
            for plan in plans {
                let start = plan.hist_start as usize;
                scan_split_plan_fixed(
                    props,
                    plan,
                    luts,
                    slots[..toks.len()].iter().map(|&s| [s as usize]),
                    &mut hist[start..start + plan.hist_len()],
                );
            }
        }
    } else if let Ok(&preds) = <&[usize; 4]>::try_from(preds) {
        scan_split_blocks::<_, 4, 2>(properties, tokens, plans, luts, preds, window, hist);
    } else if let Ok(&preds) = <&[usize; 7]>::try_from(preds) {
        scan_split_blocks::<_, 7, 4>(properties, tokens, plans, luts, preds, window, hist);
    } else {
        // A row's side-predictor slots are the same in every plan's bins:
        // resolve them once per row, then count them into each plan's bin.
        let n = preds.len().min(window.spans.len());
        let mut slots = [0u32; NUM_MA_PREDS];
        for (props, toks) in properties.iter().zip(tokens) {
            for (slot, (&p, span)) in slots.iter_mut().zip(preds.iter().zip(&window.spans)) {
                *slot = span.slot(toks[p]) as u32;
            }
            for plan in plans {
                let bin = plan.bin_for(plan.value(props), luts);
                let stride = plan.bin_stride as usize;
                let base = plan.hist_start as usize + bin * stride;
                let cells = &mut hist[base..base + stride];
                for &slot in &slots[..n] {
                    cells[slot as usize] += 1;
                }
            }
        }
    }
}

/// A cache-resident node scans one property at a time. Bind its LUT or
/// thresholds once, so classification does not reload the plan in each row.
#[allow(clippy::too_many_arguments)]
fn scan_split_plan<T: MaProperty>(
    properties: &[[T; NUM_STORED_PROPS]],
    tokens: &[[u8; NUM_MA_PREDS]],
    plan: &SplitPlan,
    luts: &[u8],
    preds: &[usize],
    window: &SymbolWindow,
    packed_wide: Option<&[[u16; 7]]>,
    hist: &mut [u32],
) {
    if let &[pred] = preds {
        let span = &window.spans[0];
        assert!(pred < NUM_MA_PREDS);
        scan_split_plan_fixed(
            properties,
            plan,
            luts,
            tokens.iter().map(|toks| [span.slot(toks[pred])]),
            hist,
        );
        return;
    }
    if let Ok(&preds) = <&[usize; 7]>::try_from(preds) {
        if let Some(slots) = packed_wide {
            debug_assert_eq!(properties.len(), slots.len());
            scan_split_plan_fixed(
                properties,
                plan,
                luts,
                slots.iter().map(|row| row.map(usize::from)),
                hist,
            );
        } else {
            let spans: &[PredictorSpan; 7] = window
                .spans
                .as_slice()
                .try_into()
                .expect("one span per side predictor");
            scan_split_plan_fixed(
                properties,
                plan,
                luts,
                wide_split_slots(tokens, preds, spans),
                hist,
            );
        }
        return;
    }
    let &[p0, p1, p2, p3] = preds else {
        let mut local = *plan;
        local.hist_start = 0;
        scan_split_plans(
            properties,
            tokens,
            std::slice::from_ref(&local),
            luts,
            preds,
            window,
            hist,
        );
        return;
    };
    scan_split_plan_fixed(
        properties,
        plan,
        luts,
        split_slots(tokens, [p0, p1, p2, p3], &window.spans),
        hist,
    );
}

fn split_slots<'a>(
    tokens: &'a [[u8; NUM_MA_PREDS]],
    [p0, p1, p2, p3]: [usize; 4],
    spans: &'a [PredictorSpan],
) -> impl Iterator<Item = [usize; 4]> + 'a {
    let [s0, s1, s2, s3] = spans else {
        unreachable!("one span per side predictor");
    };
    assert!(p0 < NUM_MA_PREDS && p1 < NUM_MA_PREDS && p2 < NUM_MA_PREDS && p3 < NUM_MA_PREDS);
    tokens.iter().map(move |toks| {
        [
            s0.slot(toks[p0]),
            s1.slot(toks[p1]),
            s2.slot(toks[p2]),
            s3.slot(toks[p3]),
        ]
    })
}

/// A reader of `prop` from stored rows, its column and abs resolved once.
#[inline(always)]
fn prop_reader<T: MaProperty>(prop: usize) -> impl Fn(&[T; NUM_STORED_PROPS]) -> i32 + Copy {
    let (column, abs) = properties::prop_column(prop);
    move |row| {
        let v: i32 = row[column].into();
        if abs { v.abs() } else { v }
    }
}

/// `prop` of every row.
#[inline]
fn prop_values<T: MaProperty>(
    rows: &[[T; NUM_STORED_PROPS]],
    prop: usize,
) -> impl Iterator<Item = i32> + '_ {
    rows.iter().map(prop_reader(prop))
}

// A short LUT can fold the bin stride into each entry once per scan.
// Avoid the setup on small nodes and keep at most 1 KiB per column.
const OFFSET_LUT_SIZE: usize = 512;

#[inline]
fn use_offset_lut(plan: &SplitPlan, rows: usize) -> bool {
    rows >= 256 && plan.hi_v.abs_diff(plan.lo_v) < OFFSET_LUT_SIZE as u32
}

/// Map a property directly to the first histogram cell of its bin.
/// A signed/magnitude scan has at most three cuts per candidate at
/// stride <= 256. Column pairs are capped at 16384 cells in total.
#[inline]
fn packed_offsets<'a, T: MaProperty>(
    rows: &'a [[T; NUM_STORED_PROPS]],
    plan: &SplitPlan,
    luts: &[u8],
    scale: usize,
    table: &'a mut [u16; OFFSET_LUT_SIZE],
) -> impl Iterator<Item = usize> + 'a {
    const { assert!(OFFSET_LUT_SIZE.is_power_of_two()) };
    const { assert!(3 * MAX_CANDIDATES * 256 <= u16::MAX as usize) };
    let lo = plan.lo_v;
    let hi = plan.hi_v;
    let start = plan.lut_start as usize;
    let lut = &luts[start..=start + (hi - lo) as usize];
    debug_assert!(lut.len() <= table.len());
    for (dst, &bin) in table.iter_mut().zip(lut) {
        debug_assert!(usize::from(bin) * scale <= u16::MAX as usize);
        *dst = u16::from(bin) * scale as u16;
    }
    // Clamping already puts the index in range. The mask also makes
    // that bound visible to the compiler in the inner loop.
    prop_values(rows, plan.prop as usize)
        .map(move |v| table[(v.max(lo).min(hi) - lo) as usize & (OFFSET_LUT_SIZE - 1)] as usize)
}

/// The number of cuts below each sample. Bind the column and LUT once.
#[inline]
fn packed_bins<'a, T: MaProperty>(
    rows: &'a [[T; NUM_STORED_PROPS]],
    plan: &SplitPlan,
    luts: &'a [u8],
) -> impl Iterator<Item = usize> + 'a {
    let lo = plan.lo_v;
    let hi = plan.hi_v;
    let start = plan.lut_start as usize;
    let lut = &luts[start..=start + (hi - lo) as usize];
    prop_values(rows, plan.prop as usize)
        .map(move |v| lut[(v.max(lo).min(hi) - lo) as usize] as usize)
}

// A packed slot fits in one byte. Give the last bin the same 256-cell
// addressable tail as every other bin, so all updates share one
// bounds check. Valid slots still lie inside the original stride.
#[inline]
fn count_packed_bins<const P: usize>(
    bins: impl Iterator<Item = usize>,
    stride: usize,
    slots: &[[u8; P]],
    hist: &mut [u32],
) {
    debug_assert!(stride <= 256);
    let mut bins = bins;
    let mut tail = slots;
    if matches!(P, 4 | 7) {
        // Look up several independent bins before updating the histograms.
        // With fewer predictors the setup costs more than it saves.
        const BATCH: usize = 6;
        let (blocks, remainder) = slots.as_chunks::<BATCH>();
        for block in blocks {
            let bases: [usize; BATCH] =
                std::array::from_fn(|_| bins.next().expect("one bin per slot row") * stride);
            for (j, &offsets) in block.iter().enumerate() {
                let base = bases[j];
                let cells = &mut hist[base..base + 256];
                for slot in offsets {
                    cells[slot as usize] += 1;
                }
            }
        }
        tail = remainder;
    }
    for (bin, offsets) in bins.zip(tail) {
        let base = bin * stride;
        let cells = &mut hist[base..base + 256];
        for &slot in offsets {
            cells[slot as usize] += 1;
        }
    }
}

fn scan_packed_split<T: MaProperty, const P: usize>(
    rows: &[[T; NUM_STORED_PROPS]],
    plan: &SplitPlan,
    luts: &[u8],
    slots: &[[u8; P]],
    hist: &mut [u32],
) {
    if use_offset_lut(plan, rows.len()) {
        let mut table = [0; OFFSET_LUT_SIZE];
        let bases = packed_offsets(rows, plan, luts, plan.bin_stride as usize, &mut table);
        count_packed_bins(bases, 1, slots, hist);
        return;
    }
    count_packed_bins(
        packed_bins(rows, plan, luts),
        plan.bin_stride as usize,
        slots,
        hist,
    );
}

// After selecting the side predictors, equal token columns give identical
// counts, raw bits and shared-table costs on both sides of every threshold.
// Only compare adjacent ties in the sorted shortlist, keeping the first.
// Check every row because even identical node histograms can put the
// same symbols on different rows.
fn dedup_split_predictors(
    preds: &mut Vec<usize>,
    tokens: &[[u8; NUM_MA_PREDS]],
    costs: &[f32; NUM_MA_PREDS],
) {
    preds.dedup_by(|&mut a, &mut b| {
        costs[a] == costs[b] && tokens.iter().all(|row| row[a] == row[b])
    });
}

// Keep fixed-width updates in the hot loop even when only a subset of
// the four or seven side predictors needs a separate histogram.
enum PackedSlots<'a> {
    One(&'a [[u8; 1]]),
    Two(&'a [[u8; 2]]),
    Three(&'a [[u8; 3]]),
    Four(&'a [[u8; 4]]),
    Five(&'a [[u8; 5]]),
    Six(&'a [[u8; 6]]),
    Seven(&'a [[u8; 7]]),
}

impl<'a> PackedSlots<'a> {
    fn new(
        tokens: &[[u8; NUM_MA_PREDS]],
        preds: &[usize],
        window: &SymbolWindow,
        slots: &'a mut Vec<u8>,
    ) -> Self {
        fn pack<'a, const P: usize>(
            tokens: &[[u8; NUM_MA_PREDS]],
            preds: &[usize],
            window: &SymbolWindow,
            bytes: &'a mut [u8],
        ) -> &'a [[u8; P]] {
            let spans = window
                .spans
                .as_slice()
                .try_into()
                .expect("one span per predictor");
            let offsets = wide_split_slots(tokens, preds.try_into().unwrap(), spans);
            let (rows, tail) = bytes.as_chunks_mut::<P>();
            debug_assert!(tail.is_empty());
            for (row, offsets) in rows.iter_mut().zip(offsets) {
                *row = offsets.map(|i| i as u8);
            }
            rows
        }
        debug_assert!(window.bin_stride <= 256);
        slots.resize(tokens.len() * preds.len(), 0);
        match preds.len() {
            1 => Self::One(pack(tokens, preds, window, slots)),
            2 => Self::Two(pack(tokens, preds, window, slots)),
            3 => Self::Three(pack(tokens, preds, window, slots)),
            4 => Self::Four(pack(tokens, preds, window, slots)),
            5 => Self::Five(pack(tokens, preds, window, slots)),
            6 => Self::Six(pack(tokens, preds, window, slots)),
            7 => Self::Seven(pack(tokens, preds, window, slots)),
            _ => unreachable!(),
        }
    }

    fn scan<T: MaProperty>(
        &self,
        rows: &[[T; NUM_STORED_PROPS]],
        plan: &SplitPlan,
        other: Option<&SplitPlan>,
        luts: &[u8],
        hist: &mut Vec<u32>,
    ) {
        match self {
            Self::One(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
            Self::Two(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
            Self::Three(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
            Self::Four(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
            Self::Five(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
            Self::Six(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
            Self::Seven(s) => scan_packed_plans(rows, plan, other, luts, s, hist),
        }
    }
}

// If all side predictors emit the same token on every row, their packed
// spans have identical widths and symbol order. Equal node counts alone
// would also allow different permutations of the tokens among the rows.
fn shared_split_slots(
    tokens: &[[u8; NUM_MA_PREDS]],
    preds: &[usize],
    window: &SymbolWindow,
) -> Option<Vec<[u8; 1]>> {
    let span = &window.spans[0];
    let first = preds[0];
    if !window.spans.iter().all(|s| s.width == span.width)
        || !tokens
            .iter()
            .all(|row| preds[1..].iter().all(|&p| row[p] == row[first]))
    {
        return None;
    }
    // Spread successive rows across the first four identical spans so
    // long runs of the same symbol don't serialize the increments.
    debug_assert!(preds.len() >= 4 && window.bin_stride <= 256);
    Some(
        tokens
            .iter()
            .enumerate()
            .map(|(i, row)| [(span.slot(row[first]) + (i % 4) * span.width) as u8])
            .collect(),
    )
}

// Restore every predictor's counts before scoring. Paired scans concatenate
// two blocks with the same stride, so this handles both in one pass.
fn expand_shared_bins(hist: &mut [u32], window: &SymbolWindow) {
    let width = window.spans[0].width;
    for bin in hist.chunks_exact_mut(window.bin_stride) {
        let (first, rest) = bin.split_at_mut(width);
        for part in rest.chunks_exact(width).take(3) {
            for (a, &b) in first.iter_mut().zip(part) {
                *a += b;
            }
        }
        for part in rest.chunks_exact_mut(width) {
            part.copy_from_slice(first);
        }
    }
}

/// Packed offsets work for both the four- and seven-predictor searches.
/// Only LUT-backed properties may share a scan. A wider property still
/// uses the same cached offsets with direct threshold comparisons.
fn scan_packed_plans<T: MaProperty, const N: usize>(
    rows: &[[T; NUM_STORED_PROPS]],
    plan: &SplitPlan,
    other: Option<&SplitPlan>,
    luts: &[u8],
    slots: &[[u8; N]],
    hist: &mut Vec<u32>,
) {
    debug_assert_eq!(rows.len(), slots.len());
    if let Some(other) = other {
        debug_assert!(plan.use_lut && other.use_lut);
        if plan.column == other.column {
            scan_signed_pair(rows, plan, other, luts, slots, hist);
        } else {
            scan_column_pair(rows, plan, other, luts, slots, hist);
        }
        return;
    }
    hist.clear();
    if plan.use_lut {
        hist.resize(plan.hist_len() + 256 - plan.bin_stride as usize, 0);
        scan_packed_split(rows, plan, luts, slots, hist);
        hist.truncate(plan.hist_len());
    } else {
        hist.resize(plan.hist_len(), 0);
        scan_split_plan_fixed(
            rows,
            plan,
            luts,
            slots.iter().map(|row| row.map(usize::from)),
            hist,
        );
    }
}

// An absolute property precedes its signed counterpart. Pair only
// narrow joint tables on nodes large enough to amortize projection.
fn signed_pairs(plans: &[SplitPlan], rows: usize) -> [Option<usize>; NUM_MA_PROPS] {
    let mut pairs = [None; NUM_MA_PROPS];
    for (i, abs) in plans.iter().enumerate() {
        if !abs.abs || !abs.use_lut {
            continue;
        }
        if let Some((j, signed)) = plans
            .iter()
            .enumerate()
            .skip(i + 1)
            .find(|(_, p)| !p.abs && p.column == abs.column && p.use_lut)
        {
            let lo = signed.lo_v.min(-abs.hi_v);
            let hi = signed.hi_v.max(abs.hi_v);
            if hi as i64 - lo as i64 <= LUT_MAX_SPAN.min(rows) as i64 {
                pairs[i] = Some(j);
                pairs[j] = Some(i);
            }
        }
    }
    pairs
}

/// Pair remaining LUT plans from different columns after reserving the
/// cheaper signed/magnitude pairs. Limit the joint table to 64 KiB and
/// bound the cost of projecting its counts relative to the rows saved.
fn pair_split_columns(plans: &[SplitPlan], rows: usize, pairs: &mut [Option<usize>; NUM_MA_PROPS]) {
    // The extra lookup and projection pay off later on x86.
    let limit = if cfg!(target_arch = "aarch64") { 6 } else { 2 };
    let max_cells = (limit * rows).min(16384);

    // Pair a wide plan with a narrow one. If even the narrowest
    // remaining partner exceeds the budget, scan the widest plan alone.
    // The caller still compares all scores in original property order.
    let mut ids = [0usize; NUM_MA_PROPS];
    let mut end = 0;
    for (i, plan) in plans.iter().enumerate() {
        if plan.use_lut && pairs[i].is_none() {
            ids[end] = i;
            end += 1;
        }
    }
    ids[..end].sort_unstable_by_key(|&i| plans[i].ncand);
    let mut start = 0;
    while start + 1 < end {
        end -= 1;
        let (i, j) = (ids[start], ids[end]);
        let cells = (plans[i].ncand as usize + 1) * plans[j].hist_len();
        if plans[i].column != plans[j].column && cells <= max_cells {
            pairs[i] = Some(j);
            pairs[j] = Some(i);
            start += 1;
        }
    }
}

/// Count the predictor symbols once per row in the Cartesian product of
/// the two bin sets. Summing its rows and columns recovers both original
/// histograms exactly, including their overflow bins.
fn scan_column_pair<T: MaProperty, const P: usize>(
    rows: &[[T; NUM_STORED_PROPS]],
    a: &SplitPlan,
    b: &SplitPlan,
    luts: &[u8],
    slots: &[[u8; P]],
    hist: &mut Vec<u32>,
) {
    debug_assert_eq!(a.bin_stride, b.bin_stride);
    let stride = a.bin_stride as usize;
    let width = b.ncand as usize + 1;
    let len = a.hist_len() + b.hist_len();
    hist.clear();
    hist.resize(len + a.hist_len() * width + 256 - stride, 0);
    let (results, scratch) = hist.split_at_mut(len);
    if use_offset_lut(a, rows.len()) && use_offset_lut(b, rows.len()) {
        // The joint bin starts at x * width * stride + y * stride.
        let mut x = [0; OFFSET_LUT_SIZE];
        let mut y = [0; OFFSET_LUT_SIZE];
        let bases = packed_offsets(rows, a, luts, stride * width, &mut x)
            .zip(packed_offsets(rows, b, luts, stride, &mut y))
            .map(|(x, y)| x + y);
        count_packed_bins(bases, 1, slots, scratch);
    } else {
        let bins = packed_bins(rows, a, luts)
            .zip(packed_bins(rows, b, luts))
            .map(|(x, y)| x * width + y);
        count_packed_bins(bins, stride, slots, scratch);
    }

    let (left, right) = results.split_at_mut(a.hist_len());
    for (x, row) in left
        .chunks_exact_mut(stride)
        .zip(scratch.chunks_exact(b.hist_len()))
    {
        for (y, counts) in right.chunks_exact_mut(stride).zip(row.chunks_exact(stride)) {
            for ((u, v), &count) in x.iter_mut().zip(y.iter_mut()).zip(counts) {
                *u += count;
                *v += count;
            }
        }
    }
    hist.truncate(len);
}

/// A signed value and its magnitude share one stored column. Scan the
/// common refinement of their thresholds once, then project the counts
/// onto each plan. A signed cut changes one bin and an absolute cut can
/// change two, one on each side of zero.
fn scan_signed_pair<T: MaProperty, const P: usize>(
    rows: &[[T; NUM_STORED_PROPS]],
    abs: &SplitPlan,
    signed: &SplitPlan,
    luts: &[u8],
    slots: &[[u8; P]],
    hist: &mut Vec<u32>,
) {
    let lo = signed.lo_v.min(-abs.hi_v);
    let hi = signed.hi_v.max(abs.hi_v);
    let span = (hi as i64 - lo as i64) as usize;
    // Outside these endpoints both original classifications are constant.
    const { assert!(3 * MAX_CANDIDATES < 256) };
    let mut lut = [0u8; LUT_MAX_SPAN + 1];
    let mut bins = [(0, 0); 3 * MAX_CANDIDATES + 1];
    let mut n = 0;
    for (off, bin) in lut[..=span].iter_mut().enumerate() {
        let v = lo + off as i32;
        let pair = (abs.bin_for(v.abs(), luts), signed.bin_for(v, luts));
        if n == 0 || bins[n - 1] != pair {
            bins[n] = pair;
            n += 1;
        }
        *bin = (n - 1) as u8;
    }

    let stride = signed.bin_stride as usize;
    let joint = SplitPlan {
        lo_v: lo,
        hi_v: hi,
        lut_start: 0,
        ..*signed
    };

    let len = abs.hist_len() + signed.hist_len();
    hist.clear();
    hist.resize(len + n * stride + 256 - stride, 0);
    let (results, scratch) = hist.split_at_mut(len);
    scan_packed_split(rows, &joint, &lut, slots, scratch);
    let (left, right) = results.split_at_mut(abs.hist_len());
    for (&(a, b), counts) in bins[..n].iter().zip(scratch.chunks_exact(stride)) {
        let x = &mut left[a * stride..][..stride];
        let y = &mut right[b * stride..][..stride];
        for ((u, v), &count) in x.iter_mut().zip(y.iter_mut()).zip(counts) {
            *u += count;
            *v += count;
        }
    }

    hist.truncate(len);
}

fn scan_split_plan_fixed<T: MaProperty, const N: usize>(
    properties: &[[T; NUM_STORED_PROPS]],
    plan: &SplitPlan,
    luts: &[u8],
    slots: impl Iterator<Item = [usize; N]>,
    hist: &mut [u32],
) {
    let prop = plan.prop as usize;
    assert!(prop < NUM_MA_PROPS);
    let values = prop_values(properties, prop);
    let stride = plan.bin_stride as usize;
    if cfg!(target_arch = "aarch64") && N == 1 && plan.ncand <= 4 {
        // On AArch64 four direct comparisons beat a dependent lookup.
        let [a, b, c, d, ..] = plan.cands;
        scan_split_plan_bins(
            values
                .map(|v| (a < v) as usize + (b < v) as usize + (c < v) as usize + (d < v) as usize),
            slots,
            stride,
            hist,
        );
    } else if plan.use_lut {
        let lo = plan.lo_v;
        let hi = plan.hi_v;
        let start = plan.lut_start as usize;
        let lut = &luts[start..=start + (hi - lo) as usize];
        scan_split_plan_bins(
            values.map(|v| lut[(v.max(lo).min(hi) - lo) as usize] as usize),
            slots,
            stride,
            hist,
        );
    } else {
        // A wide property has no lookup table. Counting the cuts below
        // the value gives the same bin as a binary search, with independent
        // comparisons. Keep the common shorter plans on a smaller block.
        if plan.ncand <= 16 {
            scan_split_plan_bins(
                values.map(|v| count_cuts(&plan.cands[..16], v)),
                slots,
                stride,
                hist,
            );
        } else {
            scan_split_plan_bins(
                values.map(|v| count_cuts(&plan.cands, v)),
                slots,
                stride,
                hist,
            );
        }
    }
}

#[inline]
fn count_cuts(cuts: &[i32], value: i32) -> usize {
    cuts.iter().map(|&cut| u32::from(cut < value)).sum::<u32>() as usize
}

#[inline]
fn scan_split_plan_bins<const N: usize>(
    bins: impl Iterator<Item = usize>,
    slots: impl Iterator<Item = [usize; N]>,
    stride: usize,
    hist: &mut [u32],
) {
    for (bin, offsets) in bins.zip(slots) {
        let base = bin * stride;
        for offset in offsets {
            hist[base + offset] += 1;
        }
    }
}

/// Samples use uint_encode's fixed (4, 2, 0) config, so a symbol determines
/// its raw-bit count: zero below 16, otherwise (symbol / 4) - 2. Summing
/// over the symbols a predictor uses in the node avoids storing and
/// accumulating it for every sample.
#[inline]
fn raw_bits_windowed(counts: &[u32], widths: &[u8]) -> u64 {
    counts[counts.len() - widths.len()..]
        .iter()
        .zip(widths)
        .map(|(&n, &bits)| u64::from(n) * u64::from(bits))
        .sum()
}

/// Add one symbol's contributions to the two entropy sums.
#[inline(always)]
fn split_entropy_step<const SMALL: bool>(
    e: &mut (f32, f32),
    l: u32,
    n: u32,
    log_left: f32,
    log_right: f32,
    logs: &CountLogs,
) {
    let terms = |n: u32| {
        if SMALL {
            const { assert!(COUNT_LOG_SIZE.is_power_of_two()) };
            debug_assert!((n as usize) < COUNT_LOG_SIZE);
            logs[n as usize & (COUNT_LOG_SIZE - 1)]
        } else {
            count_and_log(n, logs)
        }
    };
    // Both sides contain samples. An empty symbol bin adds +0 in the same
    // accumulation order as occupied bins.
    let (count, log_count) = terms(l);
    e.0 += count * (log_left - log_count);
    let c = n - l;
    let (count, log_count) = terms(c);
    e.1 += count * (log_right - log_count);
}

/// `split_entropy_step` over two predictors' windows, interleaved.
#[inline]
fn split_entropy_pair<const SMALL: bool>(
    a: (&[u32], &[u32]),
    b: (&[u32], &[u32]),
    log_left: f32,
    log_right: f32,
    logs: &CountLogs,
) -> ((f32, f32), (f32, f32)) {
    let (la, na) = a;
    let (lb, nb) = b;
    let (wa, wb) = (la.len(), lb.len());
    let (na, nb) = (&na[..wa], &nb[..wb]);
    let (mut ea, mut eb) = ((0.0f32, 0.0f32), (0.0f32, 0.0f32));
    let both = wa.min(wb);
    for j in 0..both {
        split_entropy_step::<SMALL>(&mut ea, la[j], na[j], log_left, log_right, logs);
        split_entropy_step::<SMALL>(&mut eb, lb[j], nb[j], log_left, log_right, logs);
    }
    for j in both..wa {
        split_entropy_step::<SMALL>(&mut ea, la[j], na[j], log_left, log_right, logs);
    }
    for j in both..wb {
        split_entropy_step::<SMALL>(&mut eb, lb[j], nb[j], log_left, log_right, logs);
    }
    (ea, eb)
}

const SPLIT_BATCH: usize = 4;

/// Score four successive thresholds in one pass over the packed symbols.
/// Only used when every symbol count fits the log table and no codebook
/// needs the individual bins. Each threshold still accumulates in symbol
/// order, and ties still go to the first predictor and threshold.
fn score_adjacent_splits(
    plan: &SplitPlan,
    preds: &[usize],
    window: &SymbolWindow,
    hist: &[u32],
    all_nbits: &[u64; NUM_MA_PREDS],
    total_count: u32,
    scratch: &mut MaPropertyScratch,
) -> Option<(i32, f32)> {
    // At most 256 symbols, each with fewer than COUNT_LOG_SIZE
    // occurrences and at most 61 raw bits per occurrence.
    const { assert!(256 * (COUNT_LOG_SIZE - 1) * 61 <= u32::MAX as usize) };
    let stride = window.bin_stride;
    let left = &mut scratch.left_hist[..stride];
    left.fill(0);
    let logs = count_log2_table();
    let mut left_count = 0;
    let mut best = None;
    let mut bins = hist.chunks_exact(stride);
    for cuts in plan.cands[..plan.ncand as usize].chunks(SPLIT_BATCH) {
        // A zero bin leaves the last prefix unchanged in unused positions.
        let batch: [&[u32]; SPLIT_BATCH] = std::array::from_fn(|i| {
            if i < cuts.len() {
                bins.next().unwrap()
            } else {
                &[0; NUM_MA_PREDS * 256][..stride]
            }
        });
        let mut log = [(0., 0.); SPLIT_BATCH];
        let mut valid = [false; SPLIT_BATCH];
        for i in 0..cuts.len() {
            left_count += batch[i][..window.spans[0].width].iter().sum::<u32>();
            valid[i] = left_count != 0 && left_count < total_count;
            log[i] = (
                count_and_log(left_count, logs).1,
                count_and_log(total_count - left_count, logs).1,
            );
        }
        let mut sides = [(f32::INFINITY, f32::INFINITY); SPLIT_BATCH];
        for (&p, span) in preds.iter().zip(&window.spans) {
            let range = span.offset..span.offset + span.width;
            let node = &window.counts[range.clone()];
            let prefix = &mut left[range.clone()];
            let bins = batch.map(|bin| &bin[range.clone()]);
            let mut entropy = [(0., 0.); SPLIT_BATCH];
            let mut raw = [0u32; SPLIT_BATCH];
            // The low symbols carry no raw bits. Accumulate the suffix's
            // integer costs while the four left counts are available.
            let skip = span.width - span.raw_widths.len();
            for j in 0..skip {
                let mut count = prefix[j];
                for i in 0..SPLIT_BATCH {
                    count += bins[i][j];
                    split_entropy_step::<true>(
                        &mut entropy[i],
                        count,
                        node[j],
                        log[i].0,
                        log[i].1,
                        logs,
                    );
                }
                prefix[j] = count;
            }
            for (j, &width) in (skip..span.width).zip(&span.raw_widths) {
                let mut count = prefix[j];
                for i in 0..SPLIT_BATCH {
                    count += bins[i][j];
                    split_entropy_step::<true>(
                        &mut entropy[i],
                        count,
                        node[j],
                        log[i].0,
                        log[i].1,
                        logs,
                    );
                    raw[i] += count * u32::from(width);
                }
                prefix[j] = count;
            }
            for i in 0..SPLIT_BATCH {
                sides[i].0 = sides[i].0.min(entropy[i].0 + raw[i] as f32);
                sides[i].1 = sides[i]
                    .1
                    .min(entropy[i].1 + (all_nbits[p] - u64::from(raw[i])) as f32);
            }
        }
        for (i, &threshold) in cuts.iter().enumerate() {
            let cost = sides[i].0 + sides[i].1;
            if valid[i] && best.is_none_or(|(_, bits)| cost < bits) {
                best = Some((threshold, cost));
            }
        }
    }
    best
}

/// Best threshold of one planned property from its binned block. `hist` is
/// the plan's packed bins. `window.counts` and `all_nbits` are the node's
/// per-predictor token histograms and raw-bit totals.
#[allow(clippy::too_many_arguments)]
fn score_split_plan(
    plan: &SplitPlan,
    preds: &[usize],
    window: &SymbolWindow,
    hist: &[u32],
    all_nbits: &[u64; NUM_MA_PREDS],
    total_count: u32,
    cb: Option<&NodeCodebook>,
    scratch: &mut MaPropertyScratch,
) -> Option<(i32, f32)> {
    // Each side's symbol count is bounded by that symbol's node count.
    // Even large nodes can use direct lookups. Side totals are checked separately.
    if window.small_counts {
        if cb.is_none() && plan.ncand as usize >= SPLIT_BATCH {
            return score_adjacent_splits(
                plan,
                preds,
                window,
                hist,
                all_nbits,
                total_count,
                scratch,
            );
        }
        score_split_plan_inner::<true>(
            plan,
            preds,
            window,
            hist,
            all_nbits,
            total_count,
            cb,
            scratch,
        )
    } else {
        score_split_plan_inner::<false>(
            plan,
            preds,
            window,
            hist,
            all_nbits,
            total_count,
            cb,
            scratch,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn score_split_plan_inner<const SMALL: bool>(
    plan: &SplitPlan,
    preds: &[usize],
    window: &SymbolWindow,
    hist: &[u32],
    all_nbits: &[u64; NUM_MA_PREDS],
    total_count: u32,
    cb: Option<&NodeCodebook>,
    scratch: &mut MaPropertyScratch,
) -> Option<(i32, f32)> {
    let ncand = plan.ncand as usize;
    let stride = plan.bin_stride as usize;
    let cb_left = &mut scratch.table_left;
    let cb_bin = &mut scratch.table_bin;
    if let Some(cb) = cb {
        cb_left.clear();
        cb_left.resize(cb.totals.len(), 0.0);
        cb_bin.resize(cb.totals.len(), 0.0);
    }
    let left_hist = &mut scratch.left_hist[..stride];
    left_hist.fill(0);
    let side = preds.len().min(window.spans.len());
    let logs = count_log2_table();
    let mut left_count = 0u32;
    let mut best: Option<(i32, f32)> = None;
    for (&candidate, bin) in plan.cands[..ncand].iter().zip(hist.chunks_exact(stride)) {
        // Rows of bin j: every row's first side-predictor token lies in the
        // window, so its row of the bin sums to the bin's row count.
        let bin_count = bin[..window.spans[0].width].iter().sum::<u32>();
        // An empty bin repeats the preceding split, which wins ties.
        if bin_count == 0 {
            continue;
        }
        left_count += bin_count;
        if left_count == total_count {
            break;
        }
        let log_left = count_and_log(left_count, logs).1;
        let log_right = count_and_log(total_count - left_count, logs).1;
        let mut best_l = f32::INFINITY;
        let mut best_r = f32::INFINITY;
        // Update all predictors together. Both entropy and raw bits can read
        // the resulting prefix, while shared tables still score the current bin.
        for (left, &count) in left_hist.iter_mut().zip(bin) {
            *left += count;
        }
        let counts = |span: &PredictorSpan| {
            let range = span.offset..span.offset + span.width;
            (&left_hist[range.clone()], &window.counts[range])
        };
        // Each predictor's two sums run in ascending symbol order, as one
        // serial chain each: predictors are taken two at a time so that the
        // chains of both overlap (the sums and their order are unchanged).
        let mut entropy = [(0.0f32, 0.0f32); NUM_MA_PREDS];
        let mut i = 0;
        while i + 1 < side {
            let a = counts(&window.spans[i]);
            let b = counts(&window.spans[i + 1]);
            let (ea, eb) = split_entropy_pair::<SMALL>(a, b, log_left, log_right, logs);
            entropy[i] = ea;
            entropy[i + 1] = eb;
            i += 2;
        }
        if i < side {
            let (left, node) = counts(&window.spans[i]);
            let mut e = (0.0, 0.0);
            for (&l, &n) in left.iter().zip(node) {
                split_entropy_step::<SMALL>(&mut e, l, n, log_left, log_right, logs);
            }
            entropy[i] = e;
        }
        for (i, (&p, span)) in preds.iter().zip(&window.spans).enumerate() {
            let range = span.offset..span.offset + span.width;
            let left_nbits = raw_bits_windowed(&left_hist[range.clone()], &span.raw_widths);
            let (mut cost_l, mut cost_r) = entropy[i];
            cost_l += left_nbits as f32;
            cost_r += (all_nbits[p] - left_nbits) as f32;
            if let Some(cb) = cb {
                let bin = &bin[range];
                cost_l += cb.own_bits;
                cost_r += cb.own_bits;
                let tables = &cb.preds[i];
                tables.bin_costs(bin, bin_count, &mut cb_bin[tables.range.clone()]);
            }
            best_l = best_l.min(cost_l);
            best_r = best_r.min(cost_r);
        }
        if let Some(cb) = cb {
            // The cheapest table on each side may come from any predictor.
            // Update all prefixes and take the two minima in a single pass.
            for ((l, &c), &total) in cb_left.iter_mut().zip(cb_bin.iter()).zip(&cb.totals) {
                *l += c;
                best_l = best_l.min(*l);
                best_r = best_r.min((total - *l).max(0.0));
            }
        }
        let cost = best_l + best_r;
        if best.is_none() || cost < best.unwrap().1 {
            best = Some((candidate, cost));
        }
    }
    best
}

/// Samples use uint_encode's fixed (4, 2, 0) config, so a symbol determines
/// its raw-bit count: zero below 16, otherwise (symbol / 4) - 2. Summing
/// the integer histogram avoids storing and accumulating it for every sample.
#[inline]
fn raw_bits_from_hist(hist: &[u32]) -> u64 {
    hist.iter()
        .enumerate()
        .skip(16)
        .map(|(token, &count)| count as u64 * ((token >> 2) - 2) as u64)
        .sum()
}

/// Token-histogram cost of sample rows under every predictor; returns (best bits
/// incl. raw bits, best predictor) and leaves the per-predictor histograms
/// and costs in `scratch.node_hist` / `scratch.node_nbits` / `scratch.node_costs`.
fn node_cost_all(
    supplied: Option<&[u32]>,
    tokens: &[[u8; NUM_MA_PREDS]],
    params: &MaLearnParams,
    cb: Option<&Codebook>,
    scratch: &mut MaPropertyScratch,
) -> (f32, usize) {
    let alpha = params.alphabet;
    scratch.prepare(alpha);
    let MaPropertyScratch {
        node_hist,
        node_nbits,
        node_costs,
        ..
    } = scratch;
    let hist = &mut node_hist[..NUM_MA_PREDS * alpha];
    let total = tokens.len() as u32;
    if let Some(counts) = supplied {
        hist.copy_from_slice(counts);
    } else {
        hist.fill(0);
        count_node_tokens(tokens, hist, alpha);
    }
    predictor_costs(hist, total, params, cb, node_nbits, node_costs)
}

/// Cache a large pending node's counts only where counting a child costs
/// more than copying the predictor tables. This does not gate any split.
const MIN_HISTOGRAM_REUSE_ROWS: usize = 1024;

/// The partition reorders token rows but preserves their multiset. Count
/// the smaller side, and reuse the parent's allocation for the complement.
/// Each child still selects and scores its own predictors in the usual order.
fn split_node_counts(
    mut parent: Box<[u32]>,
    tokens: &[[u8; NUM_MA_PREDS]],
    split: usize,
    alpha: usize,
) -> [Box<[u32]>; 2] {
    let (gt, le) = tokens.split_at(split);
    let gt_small = gt.len() <= le.len();
    let mut small = vec![0; parent.len()].into_boxed_slice();
    count_node_tokens(if gt_small { gt } else { le }, &mut small, alpha);
    for (dst, &count) in parent.iter_mut().zip(small.iter()) {
        *dst -= count;
    }
    if gt_small {
        [small, parent]
    } else {
        [parent, small]
    }
}

fn count_node_tokens(tokens: &[[u8; NUM_MA_PREDS]], hist: &mut [u32], alpha: usize) {
    if repeated_tokens(tokens) {
        for run in tokens.chunk_by(|a, b| a == b) {
            for (pred_hist, &token) in hist.chunks_exact_mut(alpha).zip(&run[0]) {
                pred_hist[token as usize] += run.len() as u32;
            }
        }
    } else {
        for toks in tokens {
            count_predictor_tokens(hist, alpha, toks);
        }
    }
}

#[inline]
fn count_predictor_tokens(hist: &mut [u32], alphabet: usize, tokens: &[u8; NUM_MA_PREDS]) {
    // Iterate over the fixed predictor array so the compiler sees all
    // fourteen offsets even when the node alphabet varies.
    debug_assert_eq!(hist.len(), alphabet * NUM_MA_PREDS);
    for (p, &token) in tokens.iter().enumerate() {
        debug_assert!((token as usize) < alphabet);
        hist[p * alphabet + token as usize] += 1;
    }
}

fn predictor_costs(
    hist: &[u32],
    total: u32,
    params: &MaLearnParams,
    cb: Option<&Codebook>,
    node_nbits: &mut [u64],
    node_costs: &mut [f32; NUM_MA_PREDS],
) -> (f32, usize) {
    let alpha = params.alphabet;
    node_costs.fill(f32::INFINITY);
    for (nbits, pred_hist) in node_nbits.iter_mut().zip(hist.chunks_exact(alpha)) {
        *nbits = raw_bits_from_hist(pred_hist);
    }
    let skip_wp = !params.allow_wp;
    let mut best = f32::INFINITY;
    let mut best_pred = 0usize;
    for (p, ((cost, &nbits), pred_hist)) in node_costs
        .iter_mut()
        .zip(node_nbits.iter())
        .zip(hist.chunks_exact(alpha))
        .enumerate()
    {
        if skip_wp && p == PRED_WEIGHTED {
            continue;
        }
        if params.allowed_preds & (1 << p) == 0 {
            continue;
        }
        let own = hist_entropy_bits(pred_hist, total) + nbits as f32;
        let bits = match cb {
            Some(cb) => (own + cb.own_bits).min(cb.best(pred_hist)),
            None => own,
        };
        *cost = bits;
        if bits < best {
            best = bits;
            best_pred = p;
        }
    }
    (best, best_pred)
}

impl Learner<'_> {
    /// Bits charged for a split at `threshold`.
    #[inline]
    fn split_cost(&self, threshold: i32) -> f32 {
        if !self.p.threshold_cost {
            return self.p.split_cost_bits;
        }
        let t = threshold as i64;
        let packed = if t >= 0 { 2 * t } else { -2 * t - 1 };
        self.p.split_cost_bits
            * THRESHOLD_COST_BASE
            * (1.0 + THRESHOLD_COST_LOG * ((1 + packed) as f32).log2())
    }

    /// Whether this learn looks ahead (`MaLearnParams::lookahead`).
    #[inline]
    fn looks_ahead(&self) -> bool {
        self.p.lookahead > 0
            && !self.p.modal_offsets
            && self.p.max_leaves >= LOOKAHEAD_MIN_LEAF_BUDGET
    }

    /// Lookahead on a pending node whose rows are in place: its own split
    /// and the best split of up to `lookahead` other properties are each
    /// scored as their own gain plus the best split gain of both children,
    /// on copies of the rows. Returns the winner with its scored children
    /// (first row of the `le` child, `gt`, `le`), or `None` to keep the
    /// node's split and score its children as usual.
    fn look_ahead(
        &self,
        p: &mut Pending,
        own: Option<&ScoredChildren>,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Option<((u8, i32), ScoredChildren)> {
        let (prop, threshold) = p.split?;
        let mut alts = std::mem::take(&mut p.alts);
        alts.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut cands: Vec<(u8, i32, f32)> = vec![(prop, threshold, p.gain)];
        for &(ap, at, bits) in &alts {
            if cands.len() > self.p.lookahead as usize {
                break;
            }
            if cands.iter().any(|c| c.0 == ap) {
                continue;
            }
            let g = p.base_bits - bits - self.split_cost(at);
            if g > 0.0 {
                cands.push((ap, at, g));
            }
        }
        if cands.len() < 2 {
            return None;
        }
        // A split scored ahead of its turn is still first and wins ties.
        let mut best_total =
            own.map_or(f32::NEG_INFINITY, |(_, gt, le)| p.gain + gt.gain + le.gain);
        let candidates = &cands[usize::from(own.is_some())..];
        let lanes = if pool.num_threads() > 1 && candidates.len() > 1 {
            lookahead_lanes(&self.s.props, p.end - p.start)
        } else {
            1
        };
        let score = |k: usize, scratch: &mut CoderScratch| {
            let (cp, ct, _) = candidates[k];
            let (indices, split_at) = self.s.partition_indices(p.start, p.end, cp, ct);
            if split_at == 0 || split_at == indices.len() {
                return None;
            }
            // A lookahead partition leaves token values unchanged. Count
            // the smaller child and subtract it from the saved parent.
            let gather_tokens = || {
                let tokens = select_rows(&self.s.tok, &indices);
                let counts = p.counts.as_ref().map(|parent| {
                    split_node_counts(parent.clone(), &tokens, split_at, self.p.alphabet)
                });
                (tokens, counts)
            };
            // When a large node is scored one candidate at a time, a spare
            // worker can gather both children's properties in partition order
            // while we gather and count tokens. Otherwise keep one child at a time.
            let ((tokens, counts), properties) = if lanes == 1
                && pool.num_threads() > 1
                && indices.len() >= PARALLEL_SCAN_MIN_SAMPLES
            {
                pool.join(gather_tokens, || Some(self.s.props.select(&indices)))
            } else {
                (gather_tokens(), None)
            };
            let mut side = |i: usize, rows: std::ops::Range<usize>| {
                let child;
                let props = if let Some(all) = &properties {
                    all.slice(rows.clone())
                } else {
                    child = self.s.props.select(&indices[rows.clone()]);
                    child.slice(0..rows.len())
                };
                self.evaluate_rows(
                    0,
                    p.start + rows.start,
                    p.start + rows.end,
                    props,
                    &tokens[rows],
                    p.depth + 1,
                    [0; MODAL_PREDS.len()],
                    true,
                    Some(cp),
                    counts.as_ref().map(|h| h[i].as_ref()),
                    pool,
                    scratch,
                )
            };
            let gt = side(0, 0..split_at);
            let le = side(1, split_at..indices.len());
            Some((p.start + split_at, gt, le))
        };
        // Reduce in candidate order, regardless of which worker finished first.
        let mut pick = None;
        let mut consider = |k: usize, children: Option<ScoredChildren>| {
            if let Some((at, gt, le)) = children {
                let (cp, ct, g) = candidates[k];
                let total = g + gt.gain + le.gain;
                if total > best_total {
                    best_total = total;
                    pick = Some(((cp, ct), (at, gt, le)));
                }
            }
        };
        if lanes > 1 {
            let scores = pool.steal_map_with_threads(scratch, candidates.len(), lanes, score);
            for (k, children) in scores.into_iter().enumerate() {
                consider(k, children);
            }
        } else {
            for k in 0..candidates.len() {
                consider(k, score(k, scratch));
            }
        }
        pick
    }

    /// The least any split can be charged.
    #[inline]
    fn min_split_cost(&self) -> f32 {
        if self.p.threshold_cost {
            self.p.split_cost_bits * THRESHOLD_COST_BASE
        } else {
            self.p.split_cost_bits
        }
    }

    /// Score one leaf: its best predictor and best split. Deterministic per
    /// node, so any number of leaves may be evaluated concurrently.
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        node_id: u32,
        start: usize,
        end: usize,
        depth: u16,
        modal: ModalOffsets,
        score_split: bool,
        parent_prop: Option<u8>,
        supplied: Option<&[u32]>,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Pending {
        self.evaluate_rows(
            node_id,
            start,
            end,
            self.s.props.slice(start..end),
            &self.s.tok[start..end],
            depth,
            modal,
            score_split,
            parent_prop,
            supplied,
            pool,
            scratch,
        )
    }

    /// `rebase_modal` over the learner's rows `start..end` (zeros without
    /// `modal_offsets`).
    fn rebase(
        &mut self,
        start: usize,
        end: usize,
        base: Option<ModalOffsets>,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> ModalOffsets {
        if !self.p.modal_offsets || self.s.val.is_empty() {
            return [0; MODAL_PREDS.len()];
        }
        let tok = &mut self.s.tok[start..end];
        let val = &self.s.val[start..end];
        with_ma_properties!(&self.s.props, |rows| rebase_modal(
            tok,
            &rows[start..end],
            val,
            base,
            Some(pool),
            scratch,
        ))
    }

    /// Apply modes already found when scoring these rows ahead of their turn.
    /// Residuals are packed as `i32`, so the stored modes' low 32 bits suffice.
    fn apply_modal_offsets(
        &mut self,
        rows: std::ops::Range<usize>,
        base: ModalOffsets,
        modes: ModalOffsets,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        with_ma_properties!(&self.s.props, |props| retoken_modal(
            &mut self.s.tok[rows.clone()],
            &props[rows.clone()],
            &self.s.val[rows],
            Some(base),
            modes.map(i64::from),
            Some(pool),
            scratch,
        ));
    }

    /// `evaluate` over rows supplied by the caller: the same rows (in the same
    /// order) that `start..end` will hold, possibly a copy made before the
    /// learner's own array was partitioned.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_rows(
        &self,
        node_id: u32,
        start: usize,
        end: usize,
        properties: MaPropertySlice<'_>,
        tokens: &[[u8; NUM_MA_PREDS]],
        depth: u16,
        modal: ModalOffsets,
        score_split: bool,
        parent_prop: Option<u8>,
        supplied: Option<&[u32]>,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Pending {
        match properties {
            MaPropertySlice::Narrow(rows) => self.evaluate_rows_typed(
                node_id,
                start,
                end,
                rows,
                tokens,
                depth,
                modal,
                score_split,
                parent_prop,
                supplied,
                pool,
                scratch,
            ),
            MaPropertySlice::Wide(rows) => self.evaluate_rows_typed(
                node_id,
                start,
                end,
                rows,
                tokens,
                depth,
                modal,
                score_split,
                parent_prop,
                supplied,
                pool,
                scratch,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_rows_typed<T: MaProperty>(
        &self,
        node_id: u32,
        start: usize,
        end: usize,
        properties: &[[T; NUM_STORED_PROPS]],
        tokens: &[[u8; NUM_MA_PREDS]],
        depth: u16,
        modal: ModalOffsets,
        score_split: bool,
        parent_prop: Option<u8>,
        supplied: Option<&[u32]>,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Pending {
        debug_assert_eq!(properties.len(), end - start);
        // `channel_first`: the node's channel, or `None` when it holds several.
        let channel = (self.p.channel_first && !properties.is_empty()).then(|| {
            let first: i32 = properties[0][0].into();
            // Mixed-channel parents can split only on property 0. Any
            // other split therefore gives both children a single channel.
            let inherited = parent_prop.is_some_and(|prop| prop != 0);
            let uniform = || properties.iter().all(|row| row.prop(0) == first);
            debug_assert!(!inherited || uniform());
            (inherited || uniform()).then_some(first)
        });
        let no_wp = matches!(channel, Some(Some(c)) if (0..32).contains(&c) && self.p.no_wp_channels >> c & 1 != 0);
        let node_p;
        let params = if no_wp && self.p.allow_wp {
            node_p = MaLearnParams {
                allow_wp: false,
                ..self.p
            };
            &node_p
        } else {
            &self.p
        };
        let (base_bits, base_pred) = node_cost_all(
            supplied,
            tokens,
            params,
            self.cb.as_ref(),
            &mut scratch.ma_property,
        );
        let mut split = None;
        let mut counts = None;
        let mut gain = 0.0f32;
        let mut alts: Vec<(u8, i32, f32)> = Vec::new();
        // A split gains at most `base_bits - split_cost_bits`: a node that is
        // already (near-)deterministic cannot be worth splitting, so its
        // properties are not scored at all. Exact, and the bulk of the work
        // on flat graphics and text once the tree has isolated their zeros.
        if score_split
            && properties.len() >= self.p.min_node
            && (depth as usize) < MAX_DEPTH
            && base_bits > self.min_split_cost()
        {
            let mut best: Option<(usize, i32, f32)> = None; // (prop, threshold, bits)
            // Best split on a neighbor's value, tracked apart while the node
            // is within `index_first_depth`.
            let mut best_index: Option<(usize, i32, f32)> = None;
            let index_first =
                depth < self.p.index_first_depth && properties.len() >= INDEX_FIRST_MIN_ROWS;
            let all_props: &[u8] = if channel == Some(None) {
                &[0]
            } else {
                split_props(params.allow_wp)
            };
            let keep_alts = self.looks_ahead();
            if keep_alts {
                alts.reserve_exact(all_props.len());
            }
            let mut consider = |best: &mut Option<(usize, i32, f32)>,
                                best_index: &mut Option<(usize, i32, f32)>,
                                prop: u8,
                                t: i32,
                                bits: f32| {
                if keep_alts {
                    alts.push((prop, t, bits));
                }
                if best.is_none_or(|b| bits < b.2) {
                    *best = Some((prop as usize, t, bits));
                }
                if index_first
                    && INDEX_PROPS.contains(&prop)
                    && best_index.is_none_or(|b| bits < b.2)
                {
                    *best_index = Some((prop as usize, t, bits));
                }
            };
            let alphabet = self.p.alphabet;
            let all_hist = &scratch.ma_property.node_hist[..NUM_MA_PREDS * alphabet];
            if tokens.len() >= MIN_HISTOGRAM_REUSE_ROWS {
                counts = Some(Box::<[u32]>::from(all_hist));
            }
            let mut all_nbits = [0u64; NUM_MA_PREDS];
            all_nbits.copy_from_slice(&scratch.ma_property.node_nbits[..NUM_MA_PREDS]);
            // Side candidates: the node's `side_preds` cheapest predictors.
            let mut preds = std::mem::take(&mut scratch.ma_property.side_preds);
            preds.clear();
            preds.extend((0..NUM_MA_PREDS).filter(|&p| {
                (params.allow_wp || p != PRED_WEIGHTED) && params.allowed_preds & (1 << p) != 0
            }));
            // Keep the stable sort's predictor-id tie order without evaluating
            // the same histogram entropy again for every comparison.
            crate::util::sort_small_by(&mut preds, |&a, &b| {
                scratch.ma_property.node_costs[a].total_cmp(&scratch.ma_property.node_costs[b])
            });
            preds.truncate(self.p.side_preds.max(1));
            let n = properties.len();
            let packable = matches!(preds.len(), 4 | 7);
            // Leave large block scans and the repeated-row counter on
            // their specialized four- and seven-predictor paths.
            let repeated = packable && repeated_split_rows(properties, tokens);
            if packable && n < SERIAL_MULTI_SCAN_MIN_SAMPLES && !repeated {
                dedup_split_predictors(&mut preds, tokens, &scratch.ma_property.node_costs);
            }
            let mut window = std::mem::take(&mut scratch.ma_property.window);
            window.prepare(&preds, alphabet, all_hist);
            let node_cb = self
                .cb
                .as_ref()
                .map(|cb| NodeCodebook::new(cb, &preds, &window, all_hist));
            // Below an index split only the index properties are scored
            // first; every property follows where none of them pays.
            let index_only = index_first
                && channel != Some(None)
                && parent_prop.is_some_and(|prop| INDEX_PROPS.contains(&prop));
            let max_candidates = self.p.max_candidates;

            // Candidate thresholds of every property, each with its own block
            // of the node's multi-property histogram.
            let MaPropertyScratch {
                plans,
                luts,
                multi_hist: hist,
                ..
            } = &mut scratch.ma_property;
            let mut plans = std::mem::take(plans);
            let mut luts = std::mem::take(luts);
            let mut hist = std::mem::take(hist);
            let refine = self.p.fine_candidates > 0 && n <= FINE_MAX_ROWS;
            // A worker can evaluate another node while waiting for a
            // parallel scan. Keep the probes with this node's plans.
            let mut fine_probes = std::mem::take(&mut scratch.ma_property.fine_probes);
            if refine {
                fine_probes.resize_with(NUM_MA_PROPS, Vec::new);
            }
            for index_pass in [index_only, false] {
                let props = if index_pass {
                    &INDEX_PROPS[..]
                } else {
                    all_props
                };
                plans.clear();
                luts.clear();
                let mut hist_len = 0usize;
                let mut planned = 0u32;
                let stride = probe_stride(n);
                // Amortize the column scan only when probing many
                // properties. A strided probe bounds candidate values
                // but cannot certify equality on the unsampled rows.
                let sampled = (props.len() >= NUM_STORED_PROPS && !properties.is_empty())
                    .then(|| probe_rows(properties, stride));
                let ranges = sampled.as_deref().map(probe_ranges);
                for &prop in props {
                    let (column, abs) = properties::prop_column(prop as usize);
                    if let Some((lo, hi)) = &ranges
                        && lo[column] == hi[column]
                    {
                        continue;
                    }
                    // An absolute-value property and its signed counterpart can
                    // be identical throughout this node. Their quantiles, bins,
                    // and costs then match, and the earlier property wins ties.
                    let absolute = match prop {
                        6 | 7 => Some(prop - 2),
                        17 | 19 | 21 | 23 => Some(prop - 1),
                        _ => None,
                    };
                    if let Some(absolute) = absolute
                        && planned & (1 << absolute) != 0
                        && (stride == 1
                            && ranges
                                .as_ref()
                                .is_some_and(|(lo, _)| lo[column].into() >= 0)
                            || properties.iter().all(|row| {
                                let a = row.prop(absolute as usize);
                                let b = row.prop(prop as usize);
                                a == b
                            }))
                    {
                        continue;
                    }
                    let range = ranges.as_ref().map(|(lo, hi)| {
                        let (lo, hi) = (lo[column].into(), hi[column].into());
                        if abs && lo < 0 {
                            (0, lo.saturating_abs().max(hi))
                        } else {
                            (lo, hi)
                        }
                    });
                    if let Some(plan) = plan_split(
                        sampled.as_deref().unwrap_or(properties),
                        n,
                        prop as usize,
                        max_candidates,
                        window.bin_stride,
                        hist_len as u32,
                        &mut luts,
                        &mut scratch.ma_property,
                        range,
                    ) {
                        if refine {
                            let sc = &mut scratch.ma_property;
                            let saved = &mut fine_probes[prop as usize];
                            saved.clear();
                            // The largest value cannot be a threshold. If every
                            // other value was scored, no refinement is possible.
                            if sc.probe.len() > plan.ncand as usize + 1 {
                                std::mem::swap(saved, &mut sc.probe);
                            }
                        }
                        hist_len += plan.hist_len();
                        plans.push(plan);
                        planned |= 1 << prop;
                    }
                }

                let pack_slots = plans.len() >= 4 && window.bin_stride <= 256 && packable;
                // For larger nodes, keep the original predictor count but
                // share one offset if all columns match. Bound it to 1 MiB.
                let shared = if pack_slots
                    && (SERIAL_MULTI_SCAN_MIN_SAMPLES..=1 << 20).contains(&n)
                    && !repeated
                {
                    shared_split_slots(tokens, &preds, &window)
                } else {
                    None
                };
                // Every i16 magnitude is representable in i32, even outside
                // the joint LUT.
                let mut pairs = if pack_slots
                    && std::mem::size_of::<T>() == 2
                    && (shared.is_some() || (1024..PARALLEL_SCAN_MIN_SAMPLES).contains(&n))
                {
                    signed_pairs(&plans, n)
                } else {
                    [None; NUM_MA_PROPS]
                };
                // Sharing a signed property scan saves a pass over all rows.
                // Keep that path for serial nodes of the same sizes already
                // handled by the parallel per-property search.
                let multi_scan = shared.is_none()
                    && (n >= PARALLEL_SCAN_MIN_SAMPLES
                        || (pool.num_threads() == 1
                            && n >= SERIAL_MULTI_SCAN_MIN_SAMPLES
                            && pairs.iter().all(Option::is_none)));
                // Screen content can have long runs even in cache-resident
                // nodes. Count repeated rows once across all properties in
                // the four-predictor search. Only large nodes need chunks.
                let runs = match preds.as_slice() {
                    &[a, b, c, d] if !multi_scan && plans.len() > 3 && repeated => {
                        Some([a, b, c, d])
                    }
                    _ => None,
                };
                if multi_scan || runs.is_some() {
                    hist.clear();
                    hist.resize(hist_len, 0);
                    let (plans_ref, luts_ref, preds_ref) = (&plans, &luts, &preds);
                    if let Some(p) = runs {
                        scan_split_runs(
                            properties, tokens, plans_ref, luts_ref, p, &window, &mut hist,
                        );
                    } else if pool.num_threads() > 1 {
                        let chunks = (n / PARALLEL_SCAN_CHUNK_SAMPLES).clamp(2, pool.num_threads());
                        let parts = pool.steal_map(scratch, chunks, |c, _worker_scratch| {
                            let start = c * n / chunks;
                            let end = (c + 1) * n / chunks;
                            let mut hist = vec![0u32; hist_len];
                            scan_split_plans(
                                &properties[start..end],
                                &tokens[start..end],
                                plans_ref,
                                luts_ref,
                                preds_ref,
                                &window,
                                &mut hist,
                            );
                            hist
                        });
                        for part_hist in &parts {
                            for (a, &b) in hist.iter_mut().zip(part_hist) {
                                *a += b;
                            }
                        }
                    } else {
                        scan_split_plans(
                            properties, tokens, plans_ref, luts_ref, preds_ref, &window, &mut hist,
                        );
                    }
                    for plan in plans.iter() {
                        let start = plan.hist_start as usize;
                        let end = start + plan.hist_len();
                        let score = score_split_plan(
                            plan,
                            &preds,
                            &window,
                            &hist[start..end],
                            &all_nbits,
                            n as u32,
                            node_cb.as_ref(),
                            &mut scratch.ma_property,
                        );
                        if let Some((t, bits)) = score {
                            consider(&mut best, &mut best_index, plan.prop, t, bits);
                        }
                    }
                } else {
                    // Cache-resident node: each property is binned and scored on
                    // its own (concurrently for medium nodes); a small
                    // single-property histogram stays in L1 and beats summing
                    // per-chunk multi-property ones.
                    let mut slots = std::mem::take(&mut scratch.ma_property.split_slots);
                    let packed = (pack_slots && shared.is_none())
                        .then(|| PackedSlots::new(tokens, &preds, &window, &mut slots));
                    let mut wide_slots = std::mem::take(&mut scratch.ma_property.wide_slots);
                    wide_slots.clear();
                    if !pack_slots
                        && plans.len() >= 4
                        && let Ok(&preds) = <&[usize; 7]>::try_from(preds.as_slice())
                    {
                        let spans = window
                            .spans
                            .as_slice()
                            .try_into()
                            .expect("one span per predictor");
                        let offsets = wide_split_slots(tokens, preds, spans);
                        wide_slots.extend(offsets.map(|row| row.map(|s| s as u16)));
                    }
                    // Full DC search reuses one row of offsets across all plans.
                    // SymbolWindow bounds every slot by NUM_MA_PREDS * 256.
                    let full_slots = if plans.len() >= 4
                        && let Ok(&preds) = <&[usize; NUM_MA_PREDS]>::try_from(preds.as_slice())
                    {
                        let spans = window
                            .spans
                            .as_slice()
                            .try_into()
                            .expect("one span per predictor");
                        Some(
                            wide_split_slots(tokens, preds, spans)
                                .map(|r| r.map(|i| i as u16))
                                .collect::<Vec<_>>(),
                        )
                    } else {
                        None
                    };
                    let min_rows = if cfg!(target_arch = "aarch64") {
                        1024
                    } else {
                        4096
                    };
                    if pack_slots && n >= min_rows {
                        pair_split_columns(&plans, n, &mut pairs);
                    }
                    let packed_wide = (!wide_slots.is_empty()).then_some(wide_slots.as_slice());
                    let one_plan = |i: usize, sc: &mut MaPropertyScratch| {
                        let plan = &plans[i];
                        let pair = pairs[i];
                        if pair.is_some_and(|j| j < i) {
                            return [None; 2];
                        }
                        sc.prepare(alphabet);
                        let mut hist = std::mem::take(&mut sc.multi_hist);
                        let other = pair.map(|j| &plans[j]);
                        if let Some(shared) = &shared {
                            scan_packed_plans(properties, plan, other, &luts, shared, &mut hist);
                            expand_shared_bins(&mut hist, &window);
                        } else if let Some(packed) = &packed {
                            packed.scan(properties, plan, other, &luts, &mut hist);
                        } else {
                            hist.clear();
                            hist.resize(plan.hist_len(), 0);
                            if let Some(offsets) = &full_slots {
                                scan_split_plan_fixed(
                                    properties,
                                    plan,
                                    &luts,
                                    offsets.iter().map(|row| row.map(usize::from)),
                                    &mut hist,
                                );
                            } else {
                                scan_split_plan(
                                    properties,
                                    tokens,
                                    plan,
                                    &luts,
                                    &preds,
                                    &window,
                                    packed_wide,
                                    &mut hist,
                                );
                            }
                        }
                        let mut score = |plan: &SplitPlan, bins: &[u32]| {
                            score_split_plan(
                                plan,
                                &preds,
                                &window,
                                bins,
                                &all_nbits,
                                n as u32,
                                node_cb.as_ref(),
                                sc,
                            )
                        };
                        let (first, second) = hist.split_at(plan.hist_len());
                        let scores = [
                            score(plan, first),
                            pair.and_then(|j| score(&plans[j], second)),
                        ];
                        sc.multi_hist = hist;
                        scores
                    };
                    // Each property has at most one scan result and one
                    // paired result. Write both directly into their final
                    // slots, retaining the property order for tie breaking.
                    let mut scores = [[None; 2]; NUM_MA_PROPS];
                    let scores = &mut scores[..plans.len()];
                    if n >= PARALLEL_PLAN_MIN_SAMPLES && pool.num_threads() > 1 {
                        pool.steal_for_each_mut(scratch, scores, |k, score, worker| {
                            *score = one_plan(k, &mut worker.ma_property);
                        });
                    } else {
                        for (k, score) in scores.iter_mut().enumerate() {
                            *score = one_plan(k, &mut scratch.ma_property);
                        }
                    }
                    // Keep the original visit order for equal costs.
                    for (i, plan) in plans.iter().enumerate() {
                        let score = match pairs[i] {
                            Some(j) if j < i => scores[j][1],
                            _ => scores[i][0],
                        };
                        if let Some((t, bits)) = score {
                            consider(&mut best, &mut best_index, plan.prop, t, bits);
                        }
                    }
                    scratch.ma_property.split_slots = slots;
                    scratch.ma_property.wide_slots = wide_slots;
                }
                if !index_pass || best.is_some_and(|b| base_bits - b.2 > self.p.split_cost_bits) {
                    break;
                }
                best = None;
                best_index = None;
            }
            scratch.ma_property.fine_probes = fine_probes;
            scratch.ma_property.plans = plans;
            scratch.ma_property.luts = luts;
            scratch.ma_property.multi_hist = hist;
            let best = best_index
                .filter(|index| {
                    let gain = base_bits - index.2;
                    gain > self.p.split_cost_bits
                        && best.is_none_or(|free| {
                            gain * INDEX_FIRST_MAX_GAIN_RATIO >= base_bits - free.2
                        })
                })
                .or(best);
            // Threshold refinement: the winning property's distinct values
            // between the winner's neighbors are scored as well.
            let mut best = best;
            if refine
                && let Some((prop, threshold, bits)) = best
                && let Some(plan) = scratch
                    .ma_property
                    .plans
                    .iter()
                    .find(|plan| plan.prop as usize == prop)
                    .copied()
            {
                let cands = &plan.cands[..plan.ncand as usize];
                let at = cands.partition_point(|&c| c < threshold);
                let lo = (at > 0).then(|| cands[at - 1]);
                let hi = cands.get(at + 1).copied();
                let sc = &mut scratch.ma_property;
                let fine =
                    pick_fine_candidates(prop, (lo, threshold, hi), self.p.fine_candidates, sc);
                if fine > 0 {
                    let mut fine_luts = std::mem::take(&mut sc.fine_luts);
                    let mut fine_hist = std::mem::take(&mut sc.multi_hist);
                    fine_luts.clear();
                    let fine_plan = plan_from_candidates(
                        &sc.cands[..fine],
                        n,
                        prop,
                        window.bin_stride,
                        0,
                        &mut fine_luts,
                    );
                    fine_hist.clear();
                    fine_hist.resize(fine_plan.hist_len(), 0);
                    scan_split_plan(
                        properties,
                        tokens,
                        &fine_plan,
                        &fine_luts,
                        &preds,
                        &window,
                        None,
                        &mut fine_hist,
                    );
                    let score = score_split_plan(
                        &fine_plan,
                        &preds,
                        &window,
                        &fine_hist,
                        &all_nbits,
                        n as u32,
                        node_cb.as_ref(),
                        sc,
                    );
                    if let Some((fine_threshold, fine_bits)) = score
                        && fine_bits < bits
                    {
                        best = Some((prop, fine_threshold, fine_bits));
                    }
                    sc.fine_luts = fine_luts;
                    sc.multi_hist = fine_hist;
                }
            }
            scratch.ma_property.window = window;
            scratch.ma_property.side_preds = preds;
            if let Some((prop, threshold, bits)) = best {
                let g = base_bits - bits - self.split_cost(threshold);
                if g > 0.0 {
                    split = Some((prop as u8, threshold));
                    gain = g;
                }
            }
        }
        Pending {
            alts,
            counts,
            node_id,
            start,
            end,
            depth,
            base_bits,
            split,
            gain,
            pred: base_pred as u32,
            offset: MODAL_PREDS
                .iter()
                .position(|&pred| pred == base_pred)
                .map_or(0, |k| modal[k]),
            modal,
        }
    }
}

/// A grown-but-unsplit leaf with its best available split, ordered by gain.
struct Pending {
    /// Unpacked token counts for all predictors, before side selection.
    counts: Option<Box<[u32]>>,
    node_id: u32,
    /// Best single predictor of the node (becomes the leaf predictor).
    pred: u32,
    /// Leaf offset: the node's modal value when `pred` is Zero under
    /// `modal_offsets`, else 0.
    offset: i32,
    /// The offsets the node's `MODAL_PREDS` tokens are coded against.
    modal: ModalOffsets,
    start: usize,
    end: usize,
    depth: u16,
    base_bits: f32,
    split: Option<(u8, i32)>,
    gain: f32,
    /// Under `MaLearnParams::lookahead`: every scored property's best split
    /// as (property, threshold, bits of the two sides).
    alts: Vec<(u8, i32, f32)>,
}

impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.gain == other.gain
    }
}
impl Eq for Pending {}
impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Pending {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.gain.total_cmp(&other.gain)
    }
}

fn new_learner(samples: &mut MaSamples, params: MaLearnParams, nodes: Vec<MaNode>) -> Learner<'_> {
    let leaves = nodes
        .iter()
        .filter(|node| matches!(node, MaNode::Leaf { .. }))
        .count() as u32;
    // Seed splits have no leaf score: never pruned.
    let info = nodes
        .iter()
        .map(|node| match *node {
            MaNode::Leaf { pred, offset } => NodeInfo {
                base_bits: 0.0,
                pred,
                offset,
                start: 0,
                end: 0,
                depth: 0,
            },
            MaNode::Split { .. } => NodeInfo {
                base_bits: f32::INFINITY,
                pred: 0,
                offset: 0,
                start: 0,
                end: 0,
                depth: 0,
            },
        })
        .collect();
    Learner {
        cb: None,
        s: samples,
        nodes,
        info,
        leaves,
        est_bits: 0.0,
        p: params,
    }
}

fn flat_cost(learner: &Learner<'_>, scratch: &mut CoderScratch) -> f64 {
    let samples = &*learner.s;
    let alphabet = learner.p.alphabet;
    let channel_stride = NUM_MA_PREDS * alphabet;
    let MaPropertyScratch {
        flat_hist,
        node_nbits,
        node_costs,
        ..
    } = &mut scratch.ma_property;
    flat_hist.clear();
    flat_hist.resize(4 * channel_stride, 0);
    // A learner held to predictors the flat coder lacks keeps its own set.
    let mut flat_params = learner.p;
    if learner.p.allowed_preds & learner.p.flat_preds != 0 {
        flat_params.allowed_preds &= learner.p.flat_preds;
    }
    // Flat scoring only consumes enabled predictors. Neither child scoring
    // nor the node histogram cache uses these per-channel counts.
    let mut active = [0usize; NUM_MA_PREDS];
    let mut len = 0;
    for p in 0..NUM_MA_PREDS {
        if flat_params.allowed_preds & (1 << p) != 0 && (flat_params.allow_wp || p != PRED_WEIGHTED)
        {
            active[len] = p;
            len += 1;
        }
    }
    let active = &active[..len];
    let mut counts = [0u32; 4];
    with_ma_properties!(&samples.props, |rows| {
        for (props, tokens) in rows.iter().zip(&samples.tok) {
            let c = props[0].clamp(0, 3) as usize;
            counts[c] += 1;
            let hist = &mut flat_hist[c * channel_stride..][..channel_stride];
            for &p in active {
                hist[p * alphabet + tokens[p] as usize] += 1;
            }
        }
    });
    let mut flat_bits = 0.0;
    for (hist, count) in flat_hist.chunks_exact(channel_stride).zip(counts) {
        if count != 0 {
            let (bits, _) =
                predictor_costs(hist, count, &flat_params, None, node_nbits, node_costs);
            flat_bits += bits as f64;
        }
    }
    flat_bits
}

/// First row of the `le` child after partitioning, then the `gt` and `le` scores.
type ScoredChildren = (usize, Pending, Pending);

/// A pending split whose children are already scored, ahead of its turn.
struct Ahead {
    /// `None` when the quantile candidate straddles no actual sample boundary.
    children: Option<ScoredChildren>,
}

/// Pending splits scored ahead of their turn, on top of the one being
/// committed: the heap's best-first commit order is untouched (so the tree,
/// leaf cap included, is identical), only the child evaluations run in
/// batches of up to `2 * splits` concurrent tasks instead of two at a time.
/// This is what keeps the deep tail of small nodes, where a node's own scan
/// is too small to parallelize, off a single thread.
fn speculative_splits(pool: &ThreadPool) -> usize {
    match pool.num_threads() {
        1 => 1,
        threads => (2 * threads).min(SPECULATE_MAX_WINDOW),
    }
}

/// Budget for row copies beyond the one candidate needed even in serial.
const LOOKAHEAD_COPY_BUDGET: usize = 16 << 20;

/// Each concurrent candidate holds indices and tokens for the node and the
/// properties of one child at a time. Charge a full node for that child.
/// The pool also caps the lanes by the worker and candidate counts.
fn lookahead_lanes(properties: &MaProperties, rows: usize) -> usize {
    let prop_bytes = match properties {
        MaProperties::Narrow(_) => size_of::<[i16; NUM_STORED_PROPS]>(),
        MaProperties::Wide(_) => size_of::<[i32; NUM_STORED_PROPS]>(),
    };
    let row_bytes = size_of::<u32>() + size_of::<[u8; NUM_MA_PREDS]>() + prop_bytes;
    // Divide in two steps so the node size cannot overflow usize.
    1 + (LOOKAHEAD_COPY_BUDGET / row_bytes) / rows
}

/// Upper bound of the speculation window (nodes scored per round).
const SPECULATE_MAX_WINDOW: usize = 8;

/// Bound the size of the child copies scored ahead of their turn. The
/// learner's own row order changes only when a split is committed.
const SPECULATE_MAX_ROWS: usize = 1 << 16;

/// Equivalent to swapping `i` with each index in `back` in descending order.
/// The first row of the range ends up at `i` and the old front row at
/// the far end. Shift the intervening rows just once.
#[inline]
fn swap_from_back<T>(rows: &mut [T], i: usize, back: std::ops::Range<usize>) {
    rows.swap(i, back.start);
    if back.len() > 1 {
        rows[back].rotate_left(1);
    }
}

/// The learner's two-ended partition. Returns the first `le` row. Preserve
/// the scalar swap order for rows and indices so every quantile probe sees
/// the same sequence before and after committing a split.
fn partition_by<T>(
    rows: &mut [T],
    is_gt: impl Fn(&T) -> bool,
    mut swap_parallel_rows: impl FnMut(usize, std::ops::Range<usize>),
) -> usize {
    let mut lo = 0;
    let mut hi = rows.len();
    // Collect the front positions that need a swap without branching on
    // every row. Each incoming gt row fills one position. An le row must
    // swap again at that same position, just as in the scalar loop below.
    const BLOCK: usize = 64;
    let mut offsets = [0u8; BLOCK];
    while hi - lo >= 2 * BLOCK {
        let end = lo + BLOCK;
        let mut n = 0;
        for (i, row) in rows[lo..end].iter().enumerate() {
            offsets[n] = i as u8;
            n += usize::from(!is_gt(row));
        }
        let mut pending = &offsets[..n];
        while !pending.is_empty() && hi > end {
            // Even if every incoming row is gt, this batch cannot run
            // past the pending positions or touch the classified block.
            let start = (hi - pending.len()).max(end);
            let mut filled = 0;
            for j in (start..hi).rev() {
                let i = lo + pending[filled] as usize;
                filled += usize::from(is_gt(&rows[j]));
                rows.swap(i, j);
                swap_parallel_rows(i, j..j + 1);
            }
            hi = start;
            pending = &pending[filled..];

            // If the entire batch hit the same front position, look for
            // a longer run of le rows. Include the first incoming gt when
            // present. This keeps mixed batches on the branchless path.
            if filled == 0 && hi > end {
                let incoming = rows[end..hi].iter().rposition(&is_gt);
                let start = end + incoming.unwrap_or(0);
                if hi - start >= 8 {
                    let i = lo + pending[0] as usize;
                    swap_from_back(rows, i, start..hi);
                    swap_parallel_rows(i, start..hi);
                    hi = start;
                    if incoming.is_some() {
                        pending = &pending[1..];
                    }
                }
            }
        }
        // If the two scans met, resume at the first unfilled position.
        lo += pending.first().map_or(BLOCK, |&offset| offset as usize);
    }
    while lo < hi {
        if is_gt(&rows[lo]) {
            lo += 1;
        } else {
            hi -= 1;
            rows.swap(lo, hi);
            swap_parallel_rows(lo, hi..hi + 1);
        }
    }
    lo
}

/// `val[start..end]`, or an empty slice for a sample set without values.
fn val_range(val: &mut [i32], start: usize, end: usize) -> &mut [i32] {
    let n = val.len();
    &mut val[start.min(n)..end.min(n)]
}

/// Predictors whose tokens follow the node's modal residual: Zero, Left, Top.
const MODAL_PREDS: [usize; 3] = [PRED_ZERO, 1, 2];
/// The property holding each of `MODAL_PREDS`' predictions (none for Zero).
const MODAL_PRED_PROPS: [Option<usize>; 3] = [None, Some(7), Some(6)];
/// One offset per `MODAL_PREDS` entry.
type ModalOffsets = [i32; MODAL_PREDS.len()];

/// Residual spans up to this, or up to four bins per row, are binned to find
/// the mode; wider ones are sorted.
const MODAL_MAX_SPAN: i64 = 4096;

/// Nodes of more rows keep Left and Top at offset 0: a step worth an
/// offset shows once the neighbor's own value is pinned down, deep in the
/// tree, and scanning every large node for one is most of the cost.
const MODAL_STEP_MAX_ROWS: usize = 4096;

/// Tokens below this are the packed residual itself.
const EXACT_TOKENS: usize = 16;

/// The most frequent of `rows` residuals, the smallest on a tie.
fn residual_mode(
    residuals: impl ExactSizeIterator<Item = i64> + Clone,
    hist: &mut Vec<u32>,
) -> i64 {
    let rows = residuals.len();
    let (lo, hi) = residuals
        .clone()
        .fold((i64::MAX, i64::MIN), |(lo, hi), r| (lo.min(r), hi.max(r)));
    let span = hi - lo + 1;
    hist.clear();
    if span > u32::MAX as i64 {
        0
    } else if span > MODAL_MAX_SPAN.max(4 * rows as i64) {
        // Sparse over a wide range: sort instead of binning.
        hist.extend(residuals.map(|r| (r - lo) as u32));
        hist.sort_unstable();
        let (mut best, mut count, mut run) = (0u32, 0usize, 0usize);
        let mut previous = hist[0];
        for &r in hist.iter() {
            run = if previous == r { run + 1 } else { 1 };
            previous = r;
            if run > count {
                (best, count) = (r, run);
            }
        }
        lo + i64::from(best)
    } else {
        hist.resize(span as usize, 0);
        for r in residuals {
            hist[(r - lo) as usize] += 1;
        }
        let (best, _) =
            hist.iter().enumerate().fold(
                (0usize, 0u32),
                |acc, (i, &c)| if c > acc.1 { (i, c) } else { acc },
            );
        lo + best as i64
    }
}

/// Counts of the exact tokens of the Left and Top columns (by `MODAL_PREDS`
/// index).
fn near_counts(tok: &[[u8; NUM_MA_PREDS]]) -> [[u32; EXACT_TOKENS]; MODAL_PREDS.len()] {
    let mut near = [[0u32; EXACT_TOKENS]; MODAL_PREDS.len()];
    for t in tok {
        // Zero's mode is searched in the values: its column is not counted.
        for (counts, &pred) in near.iter_mut().zip(&MODAL_PREDS).skip(1) {
            if let Some(count) = counts.get_mut(t[pred] as usize) {
                *count += 1;
            }
        }
    }
    near
}

/// Residuals of `MODAL_PREDS[k]` in sample order.
#[inline]
fn modal_residuals<'a, T: MaProperty>(
    props: &'a [[T; NUM_STORED_PROPS]],
    val: &'a [i32],
    k: usize,
) -> impl ExactSizeIterator<Item = i64> + Clone + 'a {
    debug_assert_eq!(props.len(), val.len());
    let property = MODAL_PRED_PROPS[k];
    val.iter().zip(props).map(move |(&value, row)| {
        i64::from(value) - property.map_or(0, |prop| i64::from(row.prop(prop)))
    })
}

/// Code the `MODAL_PREDS[k]` tokens of the rows against `offset`.
fn retoken<T: MaProperty>(
    tok: &mut [[u8; NUM_MA_PREDS]],
    props: &[[T; NUM_STORED_PROPS]],
    val: &[i32],
    k: usize,
    offset: i64,
) {
    debug_assert_eq!(tok.len(), val.len());
    let pred = MODAL_PREDS[k];
    for (t, residual) in tok.iter_mut().zip(modal_residuals(props, val, k)) {
        let (token, _, _) = uint_encode(pack_signed((residual - offset) as i32));
        t[pred] = token.min(u8::MAX as u32) as u8;
    }
}

/// Nodes from this many rows on rewrite their tokens in concurrent row
/// chunks (given a pool).
const PARALLEL_REBASE_MIN_ROWS: usize = 1 << 15;

fn retoken_modal<T: MaProperty>(
    tok: &mut [[u8; NUM_MA_PREDS]],
    props: &[[T; NUM_STORED_PROPS]],
    val: &[i32],
    base: Option<ModalOffsets>,
    modes: [i64; MODAL_PREDS.len()],
    pool: Option<&ThreadPool>,
    scratch: &mut CoderScratch,
) {
    let rows = val.len();
    let parallel = pool
        .filter(|pool| pool.num_threads() > 1 && rows >= PARALLEL_REBASE_MIN_ROWS)
        .map(|pool| {
            let chunks = (rows / PARALLEL_SCAN_CHUNK_SAMPLES).clamp(2, pool.num_threads());
            (pool, rows.div_ceil(chunks))
        });
    for (k, mode) in modes.into_iter().enumerate() {
        if base.is_some_and(|base| i64::from(base[k]) == mode) {
            continue;
        }
        match parallel {
            None => retoken(tok, props, val, k, mode),
            Some((pool, chunk_rows)) => {
                let mut chunks: Vec<_> = tok.chunks_mut(chunk_rows).collect();
                pool.steal_for_each_mut(scratch, &mut chunks, |chunk, tok, _| {
                    let start = chunk * chunk_rows;
                    let end = start + tok.len();
                    retoken(tok, &props[start..end], &val[start..end], k, mode);
                });
            }
        }
    }
}

/// Rebase a node's `MODAL_PREDS` tokens on each one's modal residual: a leaf
/// of the node using that predictor adds the mode as its offset (a Zero leaf
/// predicts the node's most frequent value, a Left leaf its most frequent
/// step from the west neighbor), and the split scan prices both children
/// against it. Returns the offsets. Left and Top keep offset 0 in nodes of
/// more than `MODAL_STEP_MAX_ROWS` rows. `base` holds the offsets the tokens
/// are coded against on entry (`None` when unknown): a predictor keeping its
/// offset keeps its tokens, and those tokens name the steps near it exactly,
/// which settles its mode unless the far ones could outnumber it.
fn rebase_modal<T: MaProperty + Sync>(
    tok: &mut [[u8; NUM_MA_PREDS]],
    props: &[[T; NUM_STORED_PROPS]],
    val: &[i32],
    base: Option<ModalOffsets>,
    pool: Option<&ThreadPool>,
    scratch: &mut CoderScratch,
) -> ModalOffsets {
    const N: usize = MODAL_PREDS.len();
    let rows = val.len();
    if rows == 0 {
        return [0; N];
    }
    let steps = rows <= MODAL_STEP_MAX_ROWS;
    let near = match base {
        Some(_) if steps => near_counts(tok),
        _ => [[0; EXACT_TOKENS]; N],
    };
    let hist = &mut scratch.ma_property.multi_bin_count;
    let modes: [i64; N] = core::array::from_fn(|k| {
        if k != 0 && !steps {
            return 0;
        }
        let near_mode = base.filter(|_| k != 0).and_then(|base| {
            let reach = (EXACT_TOKENS / 2) as i32;
            let (mut best, mut count) = (0i32, 0u32);
            for r in -reach..reach {
                let c = near[k][pack_signed(r) as usize];
                if c > count {
                    (best, count) = (r, c);
                }
            }
            let far = rows as u32 - near[k].iter().sum::<u32>();
            (count > far).then(|| i64::from(base[k]) + i64::from(best))
        });
        near_mode.unwrap_or_else(|| residual_mode(modal_residuals(props, val, k), hist))
    });
    retoken_modal(tok, props, val, base, modes, pool, scratch);
    modes.map(|mode| mode as i32)
}

/// Row ownership after the final partition, pruning and shared-table growth.
/// Only leaf ranges are meaningful. Seed splits have no contiguous row range.
pub(crate) struct LeafRanges(Vec<NodeInfo>);

impl LeafRanges {
    pub(crate) fn rows(&self, node: usize) -> std::ops::Range<usize> {
        let info = self.0[node];
        info.start as usize..info.end as usize
    }
}

fn grow_tree(
    mut learner: Learner<'_>,
    mut heap: std::collections::BinaryHeap<Pending>,
    flat_bits: f64,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (LearnedTree, LeafRanges) {
    grow(&mut learner, &mut heap, false, pool, scratch);
    drop(heap);
    if learner.p.prune_leaf_bits > 0.0 {
        learner.est_bits = prune_tree(
            &mut learner.nodes,
            &mut learner.info,
            learner.p.prune_leaf_bits,
        );
        learner.leaves = learner.nodes.len().div_ceil(2) as u32;
    }
    grow_shared(&mut learner, pool, scratch);
    let tree = LearnedTree {
        est_bits: learner.est_bits,
        flat_bits,
        nodes: learner.nodes,
    };
    (tree, LeafRanges(learner.info))
}

/// Shared-table growth on a tree past half its leaf budget: the share of the
/// budget above which it is skipped. A tree within a sixteenth of its cap
/// gained nothing on 7 of 7 images for 1.1-1.6x the encode time.
const SHARED_PAST_HALF_MAX_FILL: f64 = 15.0 / 16.0;
/// ... and the estimated bits per sample at or above which it is skipped.
/// The phase re-scores every leaf against the tables, which on line art
/// near 0.8-0.95 bits per sample cost 1.4-2.4x the encode for 0.5-0.9 %.
const SHARED_PAST_HALF_MAX_BITS_PER_SAMPLE: f64 = 0.75;

/// Shared-table growth (`MaLearnParams::shared_tables`): the grown tree's
/// leaf histograms are clustered into a few tables, and growth continues
/// with a node priced as the cheaper of its own histogram plus
/// `SharedTables::own_bits` and its cheapest table. A split whose children
/// each fit a table the tree already pays for costs tree bits only, so it
/// may go on where a histogram of its own would overfit. Skipped for trees
/// at their leaf budget and for sources costing
/// `SharedTables::max_bits_per_sample` or more. A tree past half its budget
/// runs the phase only while it has room and the source is cheap
/// (`SHARED_PAST_HALF_MAX_FILL`, `SHARED_PAST_HALF_MAX_BITS_PER_SAMPLE`):
/// skipping every such tree made a few more leaves in the first growth cost
/// the whole phase (a line drawing 2 % larger for 58 more leaves).
fn grow_shared(learner: &mut Learner<'_>, pool: &ThreadPool, scratch: &mut CoderScratch) {
    let Some(shared) = learner.p.shared_tables else {
        return;
    };
    if learner.leaves as usize >= learner.p.max_leaves
        || learner.est_bits >= shared.max_bits_per_sample as f64 * learner.s.len() as f64
    {
        return;
    }
    if learner.nodes.len() > learner.p.max_leaves
        && (learner.leaves as f64 >= SHARED_PAST_HALF_MAX_FILL * learner.p.max_leaves as f64
            || learner.est_bits >= SHARED_PAST_HALF_MAX_BITS_PER_SAMPLE * learner.s.len() as f64)
    {
        return;
    }
    let leaves: Vec<usize> = (0..learner.nodes.len())
        .filter(|&node| {
            matches!(learner.nodes[node], MaNode::Leaf { .. })
                && learner.info[node].end > learner.info[node].start
        })
        .collect();
    if leaves.len() < 2 {
        return;
    }
    // A pruned leaf's rows carry the tokens of the subtree it replaced:
    // every leaf is rebased afresh.
    let ranges: Vec<(usize, usize)> = leaves
        .iter()
        .map(|&node| {
            (
                learner.info[node].start as usize,
                learner.info[node].end as usize,
            )
        })
        .collect();
    let modal: Vec<ModalOffsets> = ranges
        .iter()
        .map(|&(start, end)| learner.rebase(start, end, None, pool, scratch))
        .collect();
    let alphabet = learner.p.alphabet;
    // The tables are built from each leaf's tokens under the predictor it
    // was grown with.
    let hists: Vec<Vec<u32>> = {
        let learner_ref = &*learner;
        pool.steal_map(scratch, leaves.len(), |k, _| {
            let (start, end) = ranges[k];
            let pred = (learner_ref.info[leaves[k]].pred as usize).min(NUM_MA_PREDS - 1);
            let mut hist = vec![0u32; alphabet];
            for tok in &learner_ref.s.tok[start..end] {
                hist[tok[pred] as usize] += 1;
            }
            hist
        })
    };
    learner.cb = Some(Codebook::build(
        &hists,
        alphabet,
        shared.tables,
        shared.new_table_bits,
        shared.own_bits,
    ));
    drop(hists);
    learner.p.split_cost_bits = shared.split_cost_bits;
    learner.p.min_node = shared.min_node;
    learner.p.prune_leaf_bits = 0.0;
    learner.p.index_first_depth = 0;
    // The phase at most doubles the leaves (a tree tripled to its cap
    // coded 0.9 % larger than the one it grew from), and a tree free of
    // the Weighted Predictor stays so: one new leaf using it makes the
    // decoder keep its per-pixel state for the whole channel.
    learner.p.max_leaves = learner.p.max_leaves.min(2 * learner.leaves as usize);
    let uses_wp = learner.nodes.iter().any(|node| match *node {
        MaNode::Leaf { pred, .. } => pred as usize == PRED_WEIGHTED,
        MaNode::Split { prop, .. } => prop == 15,
    });
    learner.p.allow_wp &= uses_wp;
    let pendings = {
        let learner_ref = &*learner;
        pool.steal_map(scratch, leaves.len(), |k, worker_scratch| {
            let (start, end) = ranges[k];
            let mut pending = learner_ref.evaluate(
                leaves[k] as u32,
                start,
                end,
                learner_ref.info[leaves[k]].depth,
                modal[k],
                true,
                None,
                None,
                pool,
                worker_scratch,
            );
            pending.node_id = leaves[k] as u32;
            pending
        })
    };
    let mut heap = std::collections::BinaryHeap::new();
    learner.est_bits = 0.0;
    for pending in pendings {
        learner.nodes[pending.node_id as usize] = MaNode::Leaf {
            pred: pending.pred,
            offset: pending.offset,
        };
        learner.info[pending.node_id as usize] = NodeInfo::of(&pending);
        learner.est_bits += pending.base_bits as f64;
        if pending.split.is_some() {
            heap.push(pending);
        }
    }
    grow(learner, &mut heap, false, pool, scratch);
}

/// Best-first growth: splits the pending leaf of the largest gain until the
/// leaf budget is spent or no split pays.
fn grow(
    learner: &mut Learner<'_>,
    heap: &mut std::collections::BinaryHeap<Pending>,
    may_continue: bool,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) {
    let window = speculative_splits(pool);
    // Node ids are dense. Only speculated leaves need a pair of scores.
    let mut ahead: Vec<Option<Box<Ahead>>> = Vec::new();
    let modal = learner.p.modal_offsets && !learner.s.val.is_empty();
    while learner.leaves < learner.p.max_leaves as u32 {
        let Some(mut p) = heap.pop() else { break };
        let remaining = (learner.p.max_leaves as u32 - learner.leaves) as usize;
        let (mut prop, mut threshold) = p.split.expect("only splittable nodes are queued");
        let mut cached = ahead
            .get_mut(p.node_id as usize)
            .and_then(Option::take)
            .map(|entry| *entry);
        if learner.looks_ahead() && !modal && p.alts.len() > 1 {
            let own = cached.as_ref().and_then(|a| a.children.as_ref());
            if let Some((split, children)) = learner.look_ahead(&mut p, own, pool, scratch) {
                (prop, threshold) = split;
                p.split = Some(split);
                cached = Some(Ahead {
                    children: Some(children),
                });
            }
        }
        let children = if let Some(Ahead { children }) = cached {
            let lo = p.start + learner.s.partition(p.start, p.end, prop, threshold);
            if modal {
                if let Some((split, gt, le)) = &children {
                    debug_assert_eq!(*split, lo);
                    learner.apply_modal_offsets(p.start..lo, p.modal, gt.modal, pool, scratch);
                    learner.apply_modal_offsets(lo..p.end, p.modal, le.modal, pool, scratch);
                } else {
                    learner.rebase(p.start, lo, Some(p.modal), pool, scratch);
                    learner.rebase(lo, p.end, Some(p.modal), pool, scratch);
                }
            }
            children
        } else {
            // The committed node: use the original two-ended partition order,
            // but move complete rows instead of indices. Each child is a
            // contiguous view of the local rows; every child and quantile
            // probe sees exactly the original sequence.
            let lo = p.start + learner.s.partition(p.start, p.end, prop, threshold);
            let offsets = (
                learner.rebase(p.start, lo, Some(p.modal), pool, scratch),
                learner.rebase(lo, p.end, Some(p.modal), pool, scratch),
            );
            let committed_live = lo != p.start && lo != p.end;
            // A changed modal offset can rewrite tokens during rebase.
            // Retain the usual independent counts whenever either side changed.
            let child_counts = p
                .counts
                .take()
                .filter(|_| committed_live && offsets == (p.modal, p.modal))
                .map(|counts| {
                    split_node_counts(
                        counts,
                        &learner.s.tok[p.start..p.end],
                        lo - p.start,
                        learner.p.alphabet,
                    )
                });
            // Speculated nodes: the next best pending splits by gain (ties
            // may pick either, which only decides what is computed early,
            // never what is committed). Their rows are untouched until they
            // commit, so partition their indices to find the rows each child
            // will own in the same order.
            let mut speculated: Vec<(u32, usize, usize, u8, i32, u16, ModalOffsets)> = Vec::new();
            let speculate = window.min(remaining) - 1;
            if speculate > 0 {
                ahead.resize_with(learner.nodes.len(), || None);
                // Only the first few eligible leaves will be scored. Keep that
                // prefix in descending gain order, inserting after equal gains
                // to match a stable sort of the heap iteration order.
                let mut next: Vec<&Pending> = Vec::with_capacity(speculate);
                for q in heap.iter() {
                    if next.len() == speculate && q <= next[speculate - 1] {
                        continue;
                    }
                    if q.end - q.start > SPECULATE_MAX_ROWS || ahead[q.node_id as usize].is_some() {
                        continue;
                    }
                    let pos = next.partition_point(|&prev| prev >= q);
                    if next.len() == speculate {
                        next.pop();
                    }
                    next.insert(pos, q);
                }
                for q in next {
                    let (prop, threshold) = q.split.expect("only splittable nodes are queued");
                    speculated.push((
                        q.node_id,
                        q.start,
                        q.end,
                        prop,
                        threshold,
                        q.depth + 1,
                        q.modal,
                    ));
                }
            }
            // Two tasks per node, `gt` then `le`. A committed child scores
            // its rows in place; a speculated child gathers only its own rows
            // after partitioning the indices.
            let committed_tasks = if committed_live { 2 } else { 0 };
            let learner_ref = &*learner;
            let speculated_ref = &speculated;
            let score = |k: usize, worker_scratch: &mut CoderScratch| -> Option<(usize, Pending)> {
                if k < committed_tasks {
                    let (start, end, offset) = if k == 0 {
                        (p.start, lo, offsets.0)
                    } else {
                        (lo, p.end, offsets.1)
                    };
                    let pending = learner_ref.evaluate(
                        0,
                        start,
                        end,
                        p.depth + 1,
                        offset,
                        // A checkpoint needs the same pending splits as speculative workers.
                        remaining > 1 || may_continue,
                        Some(prop),
                        child_counts.as_ref().map(|c| &*c[k]),
                        pool,
                        worker_scratch,
                    );
                    return Some((lo, pending));
                }
                let j = (k - committed_tasks) / 2;
                let (_, start, end, prop, threshold, depth, base) = speculated_ref[j];
                let (indices, split_at) =
                    learner_ref.s.partition_indices(start, end, prop, threshold);
                if split_at == 0 || split_at == indices.len() {
                    // Quantile candidate straddled no actual sample boundary.
                    return None;
                }
                let rows = if (k - committed_tasks).is_multiple_of(2) {
                    0..split_at
                } else {
                    split_at..indices.len()
                };
                let mut copy = learner_ref.s.select(&indices[rows.clone()]);
                let offset = if modal {
                    with_ma_properties!(&copy.props, |rows| rebase_modal(
                        &mut copy.tok,
                        rows,
                        &copy.val,
                        Some(base),
                        None,
                        worker_scratch,
                    ))
                } else {
                    [0; MODAL_PREDS.len()]
                };
                let pending = learner_ref.evaluate_rows(
                    0,
                    start + rows.start,
                    start + rows.end,
                    copy.props.slice(0..copy.len()),
                    &copy.tok,
                    depth,
                    offset,
                    true,
                    Some(prop),
                    None,
                    pool,
                    worker_scratch,
                );
                Some((start + split_at, pending))
            };
            let tasks = committed_tasks + 2 * speculated.len();
            let smallest = if committed_live {
                (lo - p.start).min(p.end - lo)
            } else {
                0
            };
            let parallel =
                pool.num_threads() > 1 && (tasks > 2 || smallest >= PARALLEL_CHILD_MIN_SAMPLES);
            let mut scores = parallel.then(|| pool.steal_map(scratch, tasks, score).into_iter());
            let mut scored = (0..tasks).map(|k| match &mut scores {
                Some(scores) => scores.next().expect("child score"),
                None => score(k, scratch),
            });
            let children = committed_live.then(|| {
                let (_, gt) = scored.next().expect("gt child").expect("committed gt");
                let (_, le) = scored.next().expect("le child").expect("committed le");
                (lo, gt, le)
            });
            for &(node_id, ..) in &speculated {
                let gt = scored.next().expect("gt child");
                let le = scored.next().expect("le child");
                let children = match (gt, le) {
                    (Some((lo, gt)), Some((_, le))) => Some((lo, gt, le)),
                    _ => None,
                };
                ahead[node_id as usize] = Some(Box::new(Ahead { children }));
            }
            children
        };
        let Some((_, mut gt, mut le)) = children else {
            // Quantile candidate straddled no actual sample boundary.
            continue;
        };

        let gt_id = learner.nodes.len() as u32;
        learner.nodes.push(MaNode::Leaf {
            pred: gt.pred,
            offset: gt.offset,
        });
        let le_id = learner.nodes.len() as u32;
        learner.nodes.push(MaNode::Leaf {
            pred: le.pred,
            offset: le.offset,
        });
        learner.nodes[p.node_id as usize] = MaNode::Split {
            prop,
            val: threshold,
            gt: gt_id,
            le: le_id,
        };
        learner.info[p.node_id as usize] = NodeInfo::of(&p);
        learner.info.push(NodeInfo::of(&gt));
        learner.info.push(NodeInfo::of(&le));
        learner.leaves += 1;
        gt.node_id = gt_id;
        le.node_id = le_id;
        learner.est_bits += (gt.base_bits + le.base_bits - p.base_bits) as f64;
        if gt.split.is_some() {
            heap.push(gt);
        }
        if le.split.is_some() {
            heap.push(le);
        }
    }
}

/// Grow-then-prune (`MaLearnParams::prune_leaf_bits`): bottom-up over the
/// grown tree, a split becomes the leaf it was scored as where that leaf
/// codes no more than its pruned subtree plus one leaf's bits per split
/// kept, whatever the subtree's depth. Children are numbered after their
/// parent, so one descending pass prices every subtree before its parent.
/// The reachable nodes (and their `info`) are then renumbered in preorder.
/// Returns the pruned tree's estimated bits.
fn prune_tree(nodes: &mut Vec<MaNode>, info: &mut Vec<NodeInfo>, leaf_bits: f32) -> f64 {
    let bits;
    (*nodes, *info, bits) = pruned_tree(nodes, info, leaf_bits);
    bits
}

// Build the compact snapshot directly from the live learner. The unpruned
// nodes and ranges remain available to a continuation at the ordinary cap.
fn pruned_tree(
    nodes: &[MaNode],
    info: &[NodeInfo],
    leaf_bits: f32,
) -> (Vec<MaNode>, Vec<NodeInfo>, f64) {
    let n = nodes.len();
    let mut sizes = vec![1u32; n];
    // Leaf bits of each pruned subtree, and the same plus the penalty of
    // every split it keeps: the first is the estimate, the second decides.
    let mut subtree_bits = vec![0.0f64; n];
    let mut priced_bits = vec![0.0f64; n];
    for i in (0..n).rev() {
        match nodes[i] {
            MaNode::Leaf { .. } => {
                subtree_bits[i] = info[i].base_bits as f64;
                priced_bits[i] = subtree_bits[i];
            }
            MaNode::Split { gt, le, .. } => {
                let kept = priced_bits[gt as usize] + priced_bits[le as usize] + leaf_bits as f64;
                if info[i].base_bits as f64 <= kept {
                    subtree_bits[i] = info[i].base_bits as f64;
                    priced_bits[i] = subtree_bits[i];
                } else {
                    subtree_bits[i] = subtree_bits[gt as usize] + subtree_bits[le as usize];
                    sizes[i] += sizes[gt as usize] + sizes[le as usize];
                    priced_bits[i] = kept;
                }
            }
        }
    }
    // Preorder places the left child immediately after the parent,
    // then the right child just past the entire left subtree.
    let mut compact = Vec::with_capacity(sizes[0] as usize);
    let mut ranges = Vec::with_capacity(sizes[0] as usize);
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        let node = match nodes[i] {
            MaNode::Split { prop, val, gt, le } if sizes[i] > 1 => {
                stack.push(le as usize);
                stack.push(gt as usize);
                let first = compact.len() as u32 + 1;
                MaNode::Split {
                    prop,
                    val,
                    gt: first,
                    le: first + sizes[gt as usize],
                }
            }
            MaNode::Split { .. } => MaNode::Leaf {
                pred: info[i].pred,
                offset: info[i].offset,
            },
            leaf => leaf,
        };
        compact.push(node);
        ranges.push(info[i]);
    }
    (compact, ranges, subtree_bits[0])
}

/// Learn a context tree from `samples`. Never fails; a degenerate sample set
/// yields a single-leaf tree.
pub(crate) fn learn_ma_tree(
    samples: &MaSamples,
    params: MaLearnParams,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> LearnedTree {
    let idx: Vec<u32> = (0..samples.len() as u32).collect();
    learn_ma_tree_indexed(samples, idx, params, pool, scratch)
}

/// Learns from an ordered selection of `samples`. Materialize just the selected
/// rows, retaining the input for any later deep stage. The learner partitions
/// its local rows in place and no longer needs the source index vector.
pub(crate) fn learn_ma_tree_indexed(
    samples: &MaSamples,
    idx: Vec<u32>,
    params: MaLearnParams,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> LearnedTree {
    let mut compact = {
        let selection = idx;
        samples.select(&selection)
    };
    learn_ma_tree_in_place(&mut compact, params, pool, scratch)
}

/// Learn without copying samples whose original order is no longer needed.
/// Partitions rows in place, using the same initial order as indexed learning.
pub(crate) fn learn_ma_tree_in_place(
    samples: &mut MaSamples,
    params: MaLearnParams,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> LearnedTree {
    let n = samples.len();
    let mut learner = new_learner(samples, params, vec![MaNode::Leaf { pred: 0, offset: 0 }]);
    let flat_bits = flat_cost(&learner, scratch);
    let mut heap = std::collections::BinaryHeap::new();
    let offset = learner.rebase(0, n, None, pool, scratch);
    let root = learner.evaluate(
        0,
        0,
        n,
        0,
        offset,
        learner.p.max_leaves as u32 > 1,
        None,
        None,
        pool,
        scratch,
    );
    learner.nodes[0] = MaNode::Leaf {
        pred: root.pred,
        offset: root.offset,
    };
    learner.info[0] = NodeInfo::of(&root);
    learner.est_bits = root.base_bits as f64;
    if root.split.is_some() {
        heap.push(root);
    }
    grow_tree(learner, heap, flat_bits, pool, scratch).0
}

// A 32-leaf coarse tree fits in six index bits. Mark edges to leaves
// in the next bit so a batch can stop without another node lookup.
const SEED_LEAF: u8 = 1 << 6;
type SeedRoutes = [SeedStep; SEED_LEAF as usize];

#[derive(Clone, Copy, Default)]
struct SeedStep {
    threshold: i32,
    column: u8,
    abs: bool,
    /// Low byte for <=, high byte for >.
    children: u16,
}

fn seed_routes(nodes: &[MaNode]) -> Option<SeedRoutes> {
    if nodes.len() > SEED_LEAF as usize {
        return None;
    }
    let edge = |i: u32| match nodes[i as usize] {
        MaNode::Leaf { .. } => i as u8 | SEED_LEAF,
        MaNode::Split { .. } => i as u8,
    };
    let mut routes = [SeedStep::default(); SEED_LEAF as usize];
    for (i, &node) in nodes.iter().enumerate() {
        routes[i] = match node {
            MaNode::Split { prop, val, gt, le } => {
                let (column, abs) = properties::prop_column(prop as usize);
                SeedStep {
                    threshold: val,
                    column: column as u8,
                    abs,
                    children: u16::from_le_bytes([edge(le), edge(gt)]),
                }
            }
            // Shorter paths stay at their leaf until the whole batch finishes.
            MaNode::Leaf { .. } => SeedStep {
                children: u16::from_le_bytes([i as u8 | SEED_LEAF; 2]),
                ..SeedStep::default()
            },
        };
    }
    Some(routes)
}

/// Interleave independent paths through the same seed. Emit leaf indices
/// in input order so stable grouping preserves the learner's row order.
fn route_seed_rows<T: MaProperty>(
    seed: &LearnedTree,
    routes: Option<&SeedRoutes>,
    rows: &[[T; NUM_STORED_PROPS]],
    keys: &mut [u16],
    counts: &mut [usize],
) {
    const BATCH: usize = 8;
    debug_assert_eq!(rows.len(), keys.len());
    let (rows, keys) = if let Some(routes) = routes {
        let (batches, tail) = rows.as_chunks::<BATCH>();
        let (outputs, remaining) = keys.as_chunks_mut::<BATCH>();
        for (batch, dst) in batches.iter().zip(outputs) {
            let mut ids = [0u8; BATCH];
            loop {
                let mut finished = SEED_LEAF;
                for i in 0..BATCH {
                    let step = routes[(ids[i] & (SEED_LEAF - 1)) as usize];
                    let x: i32 = batch[i][step.column as usize].into();
                    let v = if step.abs { x.abs() } else { x };
                    ids[i] = (step.children >> (8 * u32::from(v > step.threshold))) as u8;
                    finished &= ids[i];
                }
                if finished != 0 {
                    break;
                }
            }
            for (key, id) in dst.iter_mut().zip(ids) {
                let leaf = id & (SEED_LEAF - 1);
                *key = u16::from(leaf);
                counts[leaf as usize] += 1;
            }
        }
        (tail, remaining)
    } else {
        (rows, keys)
    };
    // Partial batch or a seed larger than the compact table.
    for (key, row) in keys.iter_mut().zip(rows) {
        let (leaf, _) = seed.lookup(row);
        *key = leaf as u16;
        counts[leaf as usize] += 1;
    }
}

/// Optional continuation of a fully grown palette tree. The caller retains
/// the ordinary candidate for ranking and compares the trial on coded bytes.
pub(crate) struct PaletteContinuation<'a> {
    pub(crate) limit: f64,
    pub(crate) max_leaves: usize,
    pub(crate) can_write: &'a dyn Fn(&LearnedTree) -> bool,
    pub(crate) trial: &'a mut Option<LearnedTree>,
}

/// Re-score a coarse tree on the full sample set and continue best-first
/// growth from its leaves. The expensive upper topology is retained instead
/// of being rediscovered by the deep stage.
pub(crate) fn deepen_ma_tree(
    samples: MaSamples,
    params: MaLearnParams,
    seed: LearnedTree,
    continuation: Option<PaletteContinuation<'_>>,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (LearnedTree, MaSamples, LeafRanges) {
    let depths = {
        let mut depths = vec![0u16; seed.nodes.len()];
        let mut stack = vec![0usize];
        while let Some(node) = stack.pop() {
            if let MaNode::Split { gt, le, .. } = seed.nodes[node] {
                depths[gt as usize] = depths[node] + 1;
                depths[le as usize] = depths[node] + 1;
                stack.push(gt as usize);
                stack.push(le as usize);
            }
        }
        depths
    };

    // Stable grouping by coarse leaf. Each leaf becomes one contiguous range
    // that can participate in the existing in-place growth. Rows are routed
    // in chunks on the pool's threads; the chunks come back in row order.
    let (counts, offsets, keys) = {
        const ROUTE_CHUNK_ROWS: usize = 1 << 15;
        let num_rows = samples.len();
        let num_nodes = seed.nodes.len();
        assert!(num_nodes <= usize::from(u16::MAX) + 1);
        let routes = seed_routes(&seed.nodes);
        let mut keys = vec![0u16; num_rows];
        let mut chunk_counts = vec![0usize; num_rows.div_ceil(ROUTE_CHUNK_ROWS) * num_nodes];
        let mut chunks: Vec<_> = keys
            .chunks_mut(ROUTE_CHUNK_ROWS)
            .zip(chunk_counts.chunks_exact_mut(num_nodes))
            .collect();
        with_ma_properties!(&samples.props, |rows| {
            pool.steal_for_each_mut(scratch, &mut chunks, |chunk, (keys, counts), _| {
                let start = chunk * ROUTE_CHUNK_ROWS;
                let part = &rows[start..start + keys.len()];
                route_seed_rows(&seed, routes.as_ref(), part, keys, counts);
            });
        });
        let mut counts = vec![0usize; num_nodes];
        for part in chunk_counts.chunks_exact(num_nodes) {
            for (count, &more) in counts.iter_mut().zip(part) {
                *count += more;
            }
        }
        let mut offsets = vec![0usize; num_nodes + 1];
        let mut total = 0;
        for (offset, &count) in offsets.iter_mut().skip(1).zip(&counts) {
            total += count;
            *offset = total;
        }
        (counts, offsets, keys)
    };
    let mut compact = samples.into_grouped(&keys, &counts, pool);
    drop(keys);
    let mut learner = new_learner(&mut compact, params, seed.nodes);
    let flat_bits = flat_cost(&learner, scratch);
    let mut heap = std::collections::BinaryHeap::new();
    let seed_leaves: Vec<usize> = (0..learner.nodes.len())
        .filter(|&node| matches!(learner.nodes[node], MaNode::Leaf { .. }) && counts[node] != 0)
        .collect();
    let modal_offsets: Vec<ModalOffsets> = seed_leaves
        .iter()
        .map(|&node| learner.rebase(offsets[node], offsets[node + 1], None, pool, scratch))
        .collect();
    let pendings = {
        let learner_ref = &learner;
        pool.steal_map(scratch, seed_leaves.len(), |k, worker_scratch| {
            let node = seed_leaves[k];
            learner_ref.evaluate(
                node as u32,
                offsets[node],
                offsets[node + 1],
                depths[node],
                modal_offsets[k],
                learner_ref.leaves < learner_ref.p.max_leaves as u32,
                None,
                None,
                pool,
                worker_scratch,
            )
        })
    };
    for pending in pendings {
        learner.nodes[pending.node_id as usize] = MaNode::Leaf {
            pred: pending.pred,
            offset: pending.offset,
        };
        learner.info[pending.node_id as usize] = NodeInfo::of(&pending);
        learner.est_bits += pending.base_bits as f64;
        if pending.split.is_some() {
            heap.push(pending);
        }
    }
    if let Some(extra) = continuation {
        // At the ordinary cap the learner still owns the pending splits.
        // Save only topology and node costs, never a second copy of the rows.
        debug_assert!(params.modal_offsets && params.shared_tables.is_none());
        grow(&mut learner, &mut heap, true, pool, scratch);
        if !heap.is_empty()
            && learner.leaves as usize == params.max_leaves
            && learner.est_bits + f64::from(params.prune_leaf_bits) * f64::from(learner.leaves)
                < extra.limit
        {
            let (nodes, info, est_bits) =
                pruned_tree(&learner.nodes, &learner.info, params.prune_leaf_bits);
            let tree = LearnedTree {
                nodes,
                flat_bits,
                est_bits,
            };
            if (extra.can_write)(&tree) {
                // Descendant partitions only reorder rows within the old leaves.
                learner.p.max_leaves = extra.max_leaves;
                let (trial, _) = grow_tree(learner, heap, flat_bits, pool, scratch);
                *extra.trial = Some(trial);
            }
            return (tree, compact, LeafRanges(info));
        }
    }
    let (tree, ranges) = grow_tree(learner, heap, flat_bits, pool, scratch);
    (tree, compact, ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_limits_extra_row_copies_by_storage_width() {
        for (props, bytes) in [
            (MaProperties::Narrow(Vec::new()), size_of::<i16>()),
            (MaProperties::Wide(Vec::new()), size_of::<i32>()),
        ] {
            let row_bytes = size_of::<u32>() + NUM_MA_PREDS + NUM_STORED_PROPS * bytes;
            for extra in 1..=3 {
                let rows = LOOKAHEAD_COPY_BUDGET / (extra * row_bytes);
                assert_eq!(lookahead_lanes(&props, rows), 1 + extra);
                assert_eq!(lookahead_lanes(&props, rows + 1), extra);
            }
        }
    }

    #[test]
    fn lookahead_preserves_ties_and_reuses_the_original_split() {
        check_lookahead_ties(4096);
        // At this size the copy budget allows only one candidate at a
        // time, so the four-thread run gathers both children together.
        check_lookahead_ties(1 << 19);
    }

    fn check_lookahead_ties(n: usize) {
        // Each property reveals one bit of the token. The first two
        // properties even give identical partitions. All four totals tie.
        let mut samples = MaSamples::with_capacity(n);
        for i in 0..n {
            let mut props = [0; NUM_MA_PROPS];
            let symbol = (i % 8) as u8;
            props[2] = i32::from(symbol & 1);
            props[3] = props[2];
            props[8] = i32::from((symbol >> 1) & 1);
            props[9] = i32::from(symbol >> 2);
            samples.push(props, [symbol; NUM_MA_PREDS]);
        }
        let params = MaLearnParams {
            alphabet: 16,
            max_leaves: LOOKAHEAD_MIN_LEAF_BUDGET,
            split_cost_bits: 1.0,
            min_node: 8,
            allow_wp: true,
            allowed_preds: u16::MAX,
            flat_preds: u16::MAX,
            side_preds: 4,
            max_candidates: 16,
            modal_offsets: false,
            threshold_cost: true,
            lookahead: 3,
            index_first_depth: 0,
            shared_tables: None,
            fine_candidates: 0,
            prune_leaf_bits: 0.0,
            channel_first: false,
            no_wp_channels: 0,
        };
        let learner = new_learner(&mut samples, params, Vec::new());
        let mut scratch = CoderScratch::lossless();
        for threads in [1, 4] {
            let pool = ThreadPool::new_lossless(threads);
            let root = |scratch: &mut CoderScratch| {
                learner.evaluate(
                    0,
                    0,
                    n,
                    0,
                    [0; MODAL_PREDS.len()],
                    true,
                    None,
                    None,
                    &pool,
                    scratch,
                )
            };
            let mut p = root(&mut scratch);
            assert_eq!(p.alts.len(), 4);
            assert!(p.counts.is_some());
            let (winner, children) = learner
                .look_ahead(&mut p, None, &pool, &mut scratch)
                .unwrap();
            assert_eq!(winner, (2, 0));
            assert_eq!(children.0, n / 2);
            for (child, parity) in [(&children.1, 1), (&children.2, 0)] {
                let counts = child.counts.as_ref().unwrap();
                for (i, &count) in counts.iter().enumerate() {
                    let symbol = i % params.alphabet;
                    let occupied = symbol < 8 && symbol % 2 == parity;
                    assert_eq!(count, if occupied { n as u32 / 8 } else { 0 });
                }
            }
            // Ties leave a previously scored split in the caller's cache.
            let mut cached = root(&mut scratch);
            assert!(
                learner
                    .look_ahead(&mut cached, Some(&children), &pool, &mut scratch)
                    .is_none()
            );
        }
    }

    #[test]
    fn cached_split_terms_match_direct_conversion_and_logs() {
        let logs = count_log2_table();
        for n in (0..=4096).chain([4097, 1 << 24, (1 << 24) + 1, u32::MAX]) {
            let (count, log) = count_and_log(n, logs);
            let expected = if n == 0 { -1.0 } else { dirty_log2f(n as f32) };
            assert_eq!(count.to_bits(), (n as f32).to_bits());
            assert_eq!(log.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn node_entropy_matches_direct_logs() {
        for hist in [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 17, 23, 6],
            [4095, 0, 0, 0],
            [4095, 1, 0, 0],
            [1, 4096, 0, 4095],
            [4096, 0, 1_000_000, 1],
        ] {
            let total = hist.iter().sum::<u32>();
            let mut direct = 0.0f32;
            for &c in &hist {
                if c != 0 {
                    direct += c as f32 * (dirty_log2f(total as f32) - dirty_log2f(c as f32));
                }
            }
            assert_eq!(hist_entropy_bits(&hist, total).to_bits(), direct.to_bits());
        }
    }

    #[test]
    fn sibling_histograms_match_independent_counts() {
        for alpha in [43, 64, 256] {
            let tokens: Vec<[u8; NUM_MA_PREDS]> = (0..2054)
                .map(|i| {
                    std::array::from_fn(|p| {
                        let v = if i < 1024 { i / 59 } else { i * 139 };
                        ((v + p * 17) % alpha) as u8
                    })
                })
                .collect();
            let direct = |rows: &[[u8; NUM_MA_PREDS]]| {
                let mut hist = vec![0; alpha * NUM_MA_PREDS];
                for row in rows {
                    for (counts, &token) in hist.chunks_exact_mut(alpha).zip(row) {
                        counts[token as usize] += 1;
                    }
                }
                hist.into_boxed_slice()
            };
            for split in [1, 781, 1027, 1100, tokens.len() - 1] {
                let [gt, le] = split_node_counts(direct(&tokens), &tokens, split, alpha);
                assert_eq!(gt, direct(&tokens[..split]));
                assert_eq!(le, direct(&tokens[split..]));
            }
        }
    }

    #[test]
    fn split_run_coordinates_preserve_collisions_and_existing_counts() {
        // Each predictor has two slots. The two tuples differ in every
        // slot but have the same XOR, so they cannot share counters.
        let preds = [0, 1, 2, 3];
        let tokens: Vec<_> = (0..127)
            .map(|i| [((i / 13) % 2) as u8; NUM_MA_PREDS])
            .collect();
        let mut node = [0; 2 * NUM_MA_PREDS];
        count_node_tokens(&tokens, &mut node, 2);
        let window = SymbolWindow::new(&preds, 2, &node);
        let rows: Vec<_> = (0..tokens.len())
            .map(|i| {
                let mut row = [0i32; NUM_STORED_PROPS];
                row[2] = (i / 7) as i32;
                row[3] = (i % 7) as i32;
                row
            })
            .collect();
        for x_cuts in [&[1, 4][..], &[1, 8192], &[]] {
            let mut luts = Vec::new();
            let mut plans = Vec::new();
            let mut len = 0;
            for (prop, cuts) in [(3, x_cuts), (2, &[0, 9, 14])] {
                if cuts.is_empty() {
                    continue;
                }
                let plan = plan_from_candidates(
                    cuts,
                    rows.len(),
                    prop,
                    window.bin_stride,
                    len as u32,
                    &mut luts,
                );
                len += plan.hist_len();
                plans.push(plan);
            }
            let mut expected = vec![7; len];
            for plan in &plans {
                let start = plan.hist_start as usize;
                scan_split_plan(
                    &rows,
                    &tokens,
                    plan,
                    &luts,
                    &preds,
                    &window,
                    None,
                    &mut expected[start..start + plan.hist_len()],
                );
            }
            let mut actual = vec![7; len];
            scan_split_runs(&rows, &tokens, &plans, &luts, preds, &window, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn separated_runs_only_combine_matching_non_spatial_rows() {
        // Each A returns after a collision. B changes only a property
        // outside the key, C changes only the seventh predictor token.
        let mut rows = Vec::new();
        let mut tokens = Vec::new();
        for (kind, count) in [('A', 6), ('B', 5), ('A', 2), ('C', 8), ('A', 9)] {
            for _ in 0..count {
                let mut row = [0i16; NUM_STORED_PROPS];
                row[2] = (rows.len() / 5) as i16;
                row[3] = (rows.len() % 5) as i16;
                row[properties::prop_column(23).0] = i16::from(kind == 'B');
                rows.push(row);
                let mut token = [0u8; NUM_MA_PREDS];
                token[6] = u8::from(kind == 'C');
                tokens.push(token);
            }
        }
        let preds = [0, 1, 2, 3, 4, 5, 6];
        let mut node = [0; 2 * NUM_MA_PREDS];
        count_node_tokens(&tokens, &mut node, 2);
        let window = SymbolWindow::new(&preds, 2, &node);
        let mut luts = Vec::new();
        let mut len = 0;
        let plans = [2, 3, 23, 0].map(|prop| {
            let plan = plan_from_candidates(
                &[0, 2],
                rows.len(),
                prop,
                window.bin_stride,
                len as u32,
                &mut luts,
            );
            len += plan.hist_len();
            plan
        });
        let mut expected = vec![3; len];
        for plan in &plans {
            let start = plan.hist_start as usize;
            scan_split_plan(
                &rows,
                &tokens,
                plan,
                &luts,
                &preds,
                &window,
                None,
                &mut expected[start..start + plan.hist_len()],
            );
        }
        let mut actual = vec![3; len];
        scan_split_runs(&rows, &tokens, &plans, &luts, preds, &window, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn repeated_rows_match_per_sample_counts() {
        const ALPHA: usize = 64;
        let tokens: Vec<[u8; NUM_MA_PREDS]> = (0..2053)
            .map(|i| std::array::from_fn(|p| ((i / 73 + p * 3) % ALPHA) as u8))
            .collect();
        assert!(repeated_tokens(&tokens));
        let mut reference = vec![0; NUM_MA_PREDS * ALPHA];
        for tok in &tokens {
            count_predictor_tokens(&mut reference, ALPHA, tok);
        }
        let params = MaLearnParams {
            alphabet: ALPHA,
            max_leaves: 16,
            split_cost_bits: 10.0,
            min_node: 8,
            allow_wp: true,
            allowed_preds: u16::MAX,
            flat_preds: u16::MAX,
            side_preds: 4,
            max_candidates: 16,
            modal_offsets: false,
            threshold_cost: false,
            lookahead: 0,
            index_first_depth: 0,
            shared_tables: None,
            fine_candidates: 0,
            prune_leaf_bits: 0.0,
            channel_first: false,
            no_wp_channels: 0,
        };
        let mut scratch = MaPropertyScratch::default();
        node_cost_all(None, &tokens, &params, None, &mut scratch);
        assert_eq!(scratch.node_hist, reference);

        // Identical tokens can span changes of channel, stream and neighbor
        // values. X and Y also vary within runs of otherwise identical rows.
        let rows: Vec<[i16; NUM_STORED_PROPS]> = (0..tokens.len())
            .map(|i| {
                let mut row = [0; NUM_STORED_PROPS];
                row[0] = (i / 509 % 3) as i16;
                row[1] = (i / 227) as i16;
                row[2] = (i / 43) as i16;
                row[3] = (i % 43) as i16;
                row[properties::prop_column(6).0] = (i / 19 % 7) as i16 - 3;
                row[properties::prop_column(23).0] = (i / 137) as i16;
                row
            })
            .collect();
        assert!(repeated_split_rows(&rows, &tokens));
        let mut distinct = rows.clone();
        for (i, row) in distinct.iter_mut().enumerate() {
            row[properties::prop_column(6).0] = i as i16;
        }
        assert!(!repeated_split_rows(&distinct, &tokens));
        for n in [4, 7, NUM_MA_PREDS] {
            let preds = &[2, 0, 5, 1, 9, 8, 7, 12, 11, 10, 13, 3, 4, 6][..n];
            let window = SymbolWindow::new(preds, ALPHA, &reference);
            let mut luts = Vec::new();
            let mut plans = Vec::new();
            let mut len = 0;
            for prop in [0, 1, 2, 3, 4, 6, 23] {
                // Exercise the full coordinate LUT alongside a non-spatial
                // property whose span requires direct threshold searches.
                let cuts: &[i32] = match prop {
                    3 => &[0, 17, 27, 4095],
                    23 => &[0, 7, 4096],
                    _ => &[-4, -1, 0, 1, 2, 3, 7, 17, 27],
                };
                let plan = plan_from_candidates(
                    cuts,
                    rows.len(),
                    prop,
                    window.bin_stride,
                    len as u32,
                    &mut luts,
                );
                assert_eq!(plan.use_lut, prop != 23);
                len += plan.hist_len();
                plans.push(plan);
            }
            let mut actual = vec![0; len];
            scan_split_plans(&rows, &tokens, &plans, &luts, preds, &window, &mut actual);
            let mut expected = vec![0; len];
            for (row, tok) in rows.iter().zip(&tokens) {
                for plan in &plans {
                    let bin = plan.bin_for(plan.value(row), &luts);
                    for (&p, span) in preds.iter().zip(&window.spans) {
                        expected[plan.hist_start as usize
                            + bin * window.bin_stride
                            + span.slot(tok[p])] += 1;
                    }
                }
            }
            assert_eq!(actual, expected);
        }

        // Probe every row so a permutation changes only run detection.
        // Step 97 visits all 1536 rows once and breaks every 73-row run.
        let learn = |step: usize, threads| {
            let mut samples = MaSamples::new();
            for j in 0..1536 {
                let i = j * step % 1536;
                samples.push(std::array::from_fn(|p| rows[i].prop(p)), tokens[i]);
            }
            assert_eq!(repeated_tokens(&samples.tok), step == 1);
            learn_ma_tree(
                &samples,
                params,
                &ThreadPool::new(threads),
                &mut CoderScratch::default(),
            )
        };
        let per_row = learn(97, 1);
        assert!(per_row.nodes.len() > 1);
        let counts: &[usize] = if cfg!(target_family = "wasm") {
            &[1]
        } else {
            &[1, 4]
        };
        for &threads in counts {
            let runs = learn(1, threads);
            assert_eq!(runs.nodes, per_row.nodes);
            assert_eq!(runs.est_bits.to_bits(), per_row.est_bits.to_bits());
            assert_eq!(runs.flat_bits.to_bits(), per_row.flat_bits.to_bits());
        }
    }

    #[test]
    fn small_split_entropy_matches_general_branch_at_table_limit() {
        let logs = count_log2_table();
        for n in [1, 7, 127, 4094, 4095] {
            for l in 0..=n {
                let mut small = (7.5, 0.0);
                let mut general = small;
                split_entropy_step::<true>(&mut small, l, n, logs[4095].1, logs[4095].1, logs);
                split_entropy_step::<false>(&mut general, l, n, logs[4095].1, logs[4095].1, logs);
                assert_eq!(small.0.to_bits(), general.0.to_bits());
                assert_eq!(small.1.to_bits(), general.1.to_bits());
            }
        }
    }

    #[test]
    fn reused_symbol_windows_match_fresh_windows() {
        let mut reused = SymbolWindow::default();
        for (alphabet, preds) in [
            (256, &[0, 3, 1, 2][..]),
            (17, &[2, 1][..]),
            (64, &[3, 2, 0][..]),
            (256, &[1, 0, 3][..]),
        ] {
            let mut hist = vec![0; NUM_MA_PREDS * alphabet];
            for &p in preds {
                let row = &mut hist[p * alphabet..][..alphabet];
                row[p] = (p + 1) as u32;
                row[alphabet - 1 - p] = if alphabet == 256 {
                    COUNT_LOG_SIZE as u32
                } else {
                    2
                };
            }
            reused.prepare(preds, alphabet, &hist);
            let fresh = SymbolWindow::new(preds, alphabet, &hist);
            assert_eq!(reused.small_counts, fresh.small_counts);
            assert_eq!(reused.bin_stride, fresh.bin_stride);
            assert_eq!(reused.counts, fresh.counts);
            assert_eq!(reused.spans.len(), preds.len());
            for ((a, b), &p) in reused.spans.iter().zip(&fresh.spans).zip(preds) {
                assert_eq!((a.offset, a.width), (b.offset, b.width));
                assert_eq!(a.raw_widths, b.raw_widths);
                for symbol in 0..alphabet {
                    if hist[p * alphabet + symbol] != 0 {
                        assert_eq!(a.slots[symbol], b.slots[symbol]);
                    }
                }
            }
        }
    }

    #[test]
    fn packed_split_counts_at_log_table_limit() {
        let mut hist = [0; 256];
        hist[15] = 7;
        hist[16] = 123;
        hist[255] = 4095;
        // The node is larger than the table, but each individual count fits.
        let window = SymbolWindow::new(&[0], 256, &hist);
        assert!(window.small_counts);
        assert_eq!(
            raw_bits_windowed(&window.counts, &window.spans[0].raw_widths),
            raw_bits_from_hist(&hist)
        );
        hist[255] += 1;
        assert!(!SymbolWindow::new(&[0], 256, &hist).small_counts);
    }

    #[test]
    fn shared_tables_match_pairwise_dominance_and_dense_costs() {
        // Every nonempty symbol subset, including ties between tables that
        // differ only at an absent symbol. Exercise both ends of the mask.
        const ALPHA: usize = 6;
        let mut rates: Vec<Vec<f32>> = (0..TABLE_CAPACITY)
            .map(|k| {
                (0..ALPHA)
                    .map(|s| ((k * (s + 1) + s * s) % 11 + 1) as f32 * 0.371)
                    .collect()
            })
            .collect();
        rates[TABLE_CAPACITY - 1][0] = 0.1;
        for n in [1, 3, 17, TABLE_CAPACITY] {
            let rates = &rates[..n];
            let cb = Codebook::from_tables(rates, 100.0);
            for mask in 1..1 << ALPHA {
                let active: Vec<_> = (0..ALPHA).filter(|&s| mask & (1 << s) != 0).collect();
                let mut expected = Vec::new();
                let mut best = f32::INFINITY;
                for (i, row) in rates.iter().enumerate() {
                    let dominated = rates.iter().enumerate().any(|(j, other)| {
                        active.iter().all(|&s| other[s] <= row[s])
                            && (j < i || active.iter().any(|&s| other[s] < row[s]))
                    });
                    if !dominated {
                        expected.push(i);
                    }
                    let mut cost = 0.0;
                    for &s in &active {
                        cost += (s * s + 1) as f32 * row[s];
                    }
                    best = best.min(cost);
                }
                let mut hist = [0; ALPHA];
                for &s in &active {
                    hist[s] = (s * s + 1) as u32;
                }
                assert_eq!(cb.retained(&active), expected);
                assert_eq!(cb.best(&hist).to_bits(), best.to_bits());
            }
        }
    }

    #[test]
    fn shared_bin_costs_overwrite_scratch_in_symbol_order() {
        let tables = PredictorTables {
            range: 0..3,
            costs: (1..=18).map(|i| i as f32 * 0.113).collect(),
        };
        let mut sums = [f32::NAN; 3];
        for bin in [
            [0, 0, 0, 0, 0, 1],
            [0, 7, 0, 4, 0, 0],
            [1, 0, 511, 0, 1, 1],
            [9, 0, 0, 0, 0, 0],
        ] {
            tables.bin_costs(&bin, bin.iter().sum(), &mut sums);
            for (i, sum) in sums.iter().enumerate() {
                let mut expected = 0.0;
                for (s, &h) in bin.iter().enumerate() {
                    expected += h as f32 * tables.costs[3 * s + i];
                }
                assert_eq!(sum.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn packed_split_symbols_match_dense_scores() {
        const ALPHA: usize = 256;
        const SYMBOLS: [u8; 10] = [0, 255, 15, 16, 19, 20, 32, 60, 127, 238];
        let tokens: Vec<[u8; NUM_MA_PREDS]> = (0..8193)
            .map(|i| {
                std::array::from_fn(|p| {
                    // Some predictors have a nonzero first symbol.
                    let first = 2 * (p % 3);
                    let width = 2 + p % (SYMBOLS.len() - first - 1);
                    SYMBOLS[first + (i / (p + 1)) % width]
                })
            })
            .collect();
        let props: Vec<[i32; NUM_STORED_PROPS]> = (0..tokens.len())
            .map(|i| {
                let mut row = [0; NUM_STORED_PROPS];
                row[2] = (i % 33) as i32;
                row
            })
            .collect();
        let mut hist = vec![0; NUM_MA_PREDS * ALPHA];
        for tok in &tokens {
            count_predictor_tokens(&mut hist, ALPHA, tok);
        }
        let raw = std::array::from_fn(|p| raw_bits_from_hist(&hist[p * ALPHA..][..ALPHA]));
        // The first two tables trade off odd/even symbols. The third
        // wins only at an absent symbol, so only the dense test keeps it.
        let rates: Vec<Vec<f32>> = (0..3)
            .map(|k| {
                (0..ALPHA)
                    .map(|i| match k {
                        0 => 0.371 + (i % 2) as f32 * 1.127,
                        1 => 1.627 - (i % 2) as f32 * 1.373,
                        _ if i == 17 => 0.01,
                        _ => 3.5,
                    })
                    .collect()
            })
            .collect();
        let cb = Codebook::from_tables(&rates, 100.0);
        let mut scratch = MaPropertyScratch::default();
        scratch.prepare(ALPHA);
        for n in [1, 4, 7] {
            let preds = &[2, 0, 5, 1, 9, 8, 7][..n];
            let packed = SymbolWindow::new(preds, ALPHA, &hist);
            // Force a complete 0..=255 window, then restore the true
            // populations. This retains every internal hole in the sums.
            let full = vec![1; hist.len()];
            let mut dense = SymbolWindow::new(preds, ALPHA, &full);
            // Restoring the actual populations can exceed the table limit.
            // Always use the general path for this reference.
            dense.small_counts = false;
            for (&p, counts) in preds.iter().zip(dense.counts.chunks_exact_mut(ALPHA)) {
                counts.copy_from_slice(&hist[p * ALPHA..][..ALPHA]);
            }
            assert!(packed.bin_stride < dense.bin_stride);
            let mut scores = |window: &SymbolWindow, populations: &[u32]| {
                let tables = NodeCodebook::new(&cb, preds, window, populations);
                let expected = if window.bin_stride == n * ALPHA { 3 } else { 2 };
                for (&p, kept) in preds.iter().zip(&tables.preds) {
                    assert_eq!(kept.range.len(), expected);
                    // The surviving tables are the first two (all three for
                    // the dense window). Compare the cached totals to direct
                    // dot products in original symbol order, holes included.
                    let counts = &hist[p * ALPHA..][..ALPHA];
                    for (k, &cost) in tables.totals[kept.range.clone()].iter().enumerate() {
                        let direct: f32 = counts
                            .iter()
                            .zip(&rates[k])
                            .map(|(&count, &rate)| count as f32 * rate)
                            .sum();
                        assert_eq!(cost.to_bits(), direct.to_bits());
                    }
                }
                let mut luts = Vec::new();
                let plan = plan_from_candidates(
                    &[-1, 0, 1, 4, 8, 17, 21, 29, 31, 32],
                    props.len(),
                    2,
                    window.bin_stride,
                    0,
                    &mut luts,
                );
                let mut bins = vec![0; plan.hist_len()];
                scan_split_plans(&props, &tokens, &[plan], &luts, preds, window, &mut bins);
                let mut out = Vec::new();
                for ncand in 1..=plan.ncand {
                    let prefix = SplitPlan { ncand, ..plan };
                    for shared in [None, Some(&tables)] {
                        out.push(
                            score_split_plan(
                                &prefix,
                                preds,
                                window,
                                &bins,
                                &raw,
                                tokens.len() as u32,
                                shared,
                                &mut scratch,
                            )
                            .map(|(threshold, cost)| (threshold, cost.to_bits())),
                        );
                    }
                }
                out
            };
            assert_eq!(scores(&packed, &hist), scores(&dense, &full));
        }
    }

    #[test]
    fn adjacent_split_scores_match_individual_thresholds() {
        const ALPHA: usize = 256;
        // Include predictors with no raw bits, all raw bits and mixed
        // symbols. A large node can still have only small symbol counts.
        let preds = [6, 1, 5, 0, 4, 8, 2];
        let tokens: Vec<[u8; NUM_MA_PREDS]> = (0..8190)
            .map(|i| {
                std::array::from_fn(|p| match p {
                    6 => (i % 2) as u8,
                    1 => [16, 32, 63, 255][i % 4],
                    _ => ((i / (p + 1) * 31) % 256) as u8,
                })
            })
            .collect();
        let mut hist = vec![0; NUM_MA_PREDS * ALPHA];
        count_node_tokens(&tokens, &mut hist, ALPHA);
        let raw = std::array::from_fn(|p| raw_bits_from_hist(&hist[p * ALPHA..][..ALPHA]));
        let window = SymbolWindow::new(&preds, ALPHA, &hist);
        assert!(window.small_counts);
        let mut scratch = MaPropertyScratch::default();
        scratch.prepare(ALPHA);
        // Empty first and last sides are invalid. Empty interior bins
        // repeat the preceding score and must keep the earlier threshold.
        let mut luts = Vec::new();
        let plan = plan_from_candidates(
            &[-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            tokens.len(),
            2,
            window.bin_stride,
            0,
            &mut luts,
        );
        let mut bins = vec![0; plan.hist_len()];
        for (i, row) in tokens.iter().enumerate() {
            let start = (1 + (i % 6) * 2) * window.bin_stride;
            for (&p, span) in preds.iter().zip(&window.spans) {
                bins[start + span.slot(row[p])] += 1;
            }
        }
        for ncand in 4..=plan.ncand {
            let prefix = SplitPlan { ncand, ..plan };
            let score = |result: Option<(i32, f32)>| result.map(|(t, bits)| (t, bits.to_bits()));
            let expected = score_split_plan_inner::<true>(
                &prefix,
                &preds,
                &window,
                &bins,
                &raw,
                tokens.len() as u32,
                None,
                &mut scratch,
            );
            let actual = score_split_plan(
                &prefix,
                &preds,
                &window,
                &bins,
                &raw,
                tokens.len() as u32,
                None,
                &mut scratch,
            );
            assert_eq!(score(actual), score(expected), "{ncand} thresholds");
        }
    }

    #[test]
    fn paired_split_counts_match_independent_bins() {
        check_split_counts::<4, 2>([6, 1, 5, 0]);
        check_split_counts::<7, 4>([6, 1, 5, 0, 4, 8, 2]);
    }

    fn check_split_counts<const N: usize, const K: usize>(preds: [usize; N]) {
        // Include a short final block, different predictor orders, sparse
        // slots above 255, and both LUT and direct comparison thresholds.
        let n = PAIR_SCAN_ROWS + 37;
        let properties: Vec<[i32; NUM_STORED_PROPS]> = (0..n)
            .map(|i| {
                let mut row = [0; NUM_STORED_PROPS];
                row[2] = (i % 79) as i32 - 39;
                row[3] = row[2] * 10_000;
                row[properties::prop_column(6).0] = (i % 31) as i32 - 15;
                row
            })
            .collect();
        for (diverse, compact) in [(false, true), (false, false), (true, false)] {
            let tokens: Vec<_> = (0..n)
                .map(|i| {
                    let mut t = [0u8; NUM_MA_PREDS];
                    t[6] = i as u8;
                    t[1] = if diverse { (i >> 8) as u8 } else { t[6] / 4 };
                    t[5] = (i * 3) as u8;
                    t[0] = t[5] / 4;
                    t[4] = (i % 13) as u8;
                    t[8] = t[4] * 2;
                    t[2] = (i % 73) as u8;
                    if compact {
                        t = t.map(|v| v % 31);
                    }
                    t
                })
                .collect();
            let mut node = vec![0; 256 * NUM_MA_PREDS];
            count_node_tokens(&tokens, &mut node, 256);
            let window = SymbolWindow::new(&preds, 256, &node);
            assert_eq!(window.bin_stride <= 256, compact);
            let mut luts = Vec::new();
            let mut len = 0;
            let plans = [2, 3, 4, 6].map(|prop| {
                let cuts = if prop == 3 {
                    [-100_000, 0, 100_000]
                } else {
                    [-10, 0, 10]
                };
                let plan =
                    plan_from_candidates(&cuts, n, prop, window.bin_stride, len as u32, &mut luts);
                len += plan.hist_len();
                plan
            });
            let mut actual = vec![0; len];
            assert_eq!(
                scan_split_pairs::<_, N, K>(
                    &properties[..PAIR_SCAN_ROWS],
                    &tokens[..PAIR_SCAN_ROWS],
                    &plans,
                    &luts,
                    preds,
                    &window,
                    &mut actual
                ),
                !diverse,
            );
            if diverse {
                assert!(actual.iter().all(|&c| c == 0));
            }
            actual.fill(0);
            scan_split_plans(
                &properties,
                &tokens,
                &plans,
                &luts,
                &preds,
                &window,
                &mut actual,
            );
            let mut expected = vec![0; len];
            for plan in &plans {
                let cuts = &plan.cands[..plan.ncand as usize];
                for (row, tok) in properties.iter().zip(&tokens) {
                    let bin = cuts.partition_point(|&c| c < row.prop(plan.prop as usize));
                    let start = plan.hist_start as usize + bin * window.bin_stride;
                    for (&p, span) in preds.iter().zip(&window.spans) {
                        expected[start + span.slot(tok[p])] += 1;
                    }
                }
            }
            assert_eq!(actual, expected);
            // Check the fallback across complete tiles as well as the short
            // final block, including the last plan with no addressable tail.
            actual.fill(0);
            scan_tiled_split_plans(
                &properties,
                &tokens,
                &plans,
                &luts,
                preds,
                &window,
                &mut actual,
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn identical_split_predictors_preserve_scores_and_tie_order() {
        const ALPHA: usize = 64;
        let selected = [6, 1, 5, 0, 4, 8, 2];
        let mut slots = Vec::new();
        let mut scratch = MaPropertyScratch::default();
        scratch.prepare(ALPHA);
        let rows: Vec<_> = (0..1152)
            .map(|i| {
                let mut row = [0i16; NUM_STORED_PROPS];
                row[2] = (i % 32) as i16;
                row
            })
            .collect();
        for distinct in 1..=selected.len() {
            // All columns have the same histogram and node cost. The first
            // distinct columns are permutations, the rest copy the last one.
            let tokens: Vec<_> = (0..rows.len())
                .map(|i| {
                    let mut row = [0; NUM_MA_PREDS];
                    for (j, &p) in selected.iter().enumerate() {
                        row[p] = ((i + j.min(distinct - 1)) % 32) as u8;
                    }
                    row
                })
                .collect();
            let mut preds = selected.to_vec();
            dedup_split_predictors(&mut preds, &tokens, &[1.0; NUM_MA_PREDS]);
            assert_eq!(preds, selected[..distinct]);

            let mut node = vec![0; NUM_MA_PREDS * ALPHA];
            count_node_tokens(&tokens, &mut node, ALPHA);
            let raw = std::array::from_fn(|p| raw_bits_from_hist(&node[p * ALPHA..][..ALPHA]));
            let mut score = |side: &[usize], packed: bool| {
                let window = SymbolWindow::new(side, ALPHA, &node);
                let mut luts = Vec::new();
                let plan = plan_from_candidates(
                    &[0, 6, 17, 30],
                    rows.len(),
                    2,
                    window.bin_stride,
                    0,
                    &mut luts,
                );
                let mut bins = vec![0; plan.hist_len()];
                if packed {
                    PackedSlots::new(&tokens, side, &window, &mut slots)
                        .scan(&rows, &plan, None, &luts, &mut bins);
                } else {
                    scan_split_plan(&rows, &tokens, &plan, &luts, side, &window, None, &mut bins);
                }
                score_split_plan(
                    &plan,
                    side,
                    &window,
                    &bins,
                    &raw,
                    rows.len() as u32,
                    None,
                    &mut scratch,
                )
                .map(|(t, cost)| (t, cost.to_bits()))
            };
            assert_eq!(score(&preds, true), score(&selected, false));
        }
    }

    #[test]
    fn shared_split_slots_preserve_each_predictors_counts() {
        let n = 8195; // A partial final group of four.
        let mut rows = vec![[0i16; NUM_STORED_PROPS]; n];
        for (i, row) in rows.iter_mut().enumerate() {
            row[properties::prop_column(6).0] = (i % 91) as i16 - 45;
            row[properties::prop_column(7).0] = (i * 17) as i16;
        }
        for (side, width) in [(4, 64), (7, 23)] {
            let preds = &[6, 1, 5, 0, 4, 8, 2][..side];
            let mut tokens = vec![[0; NUM_MA_PREDS]; n];
            for (i, row) in tokens.iter_mut().enumerate() {
                for &p in preds {
                    row[p] = (3 * (i % width)) as u8;
                }
            }
            let mut node = vec![0; 256 * NUM_MA_PREDS];
            count_node_tokens(&tokens, &mut node, 256);
            let window = SymbolWindow::new(preds, 256, &node);
            let slots = shared_split_slots(&tokens, preds, &window).unwrap();
            let stride = window.bin_stride;
            let mut luts = Vec::new();
            let a = plan_from_candidates(&[0, 7, 39], n, 4, stride, 0, &mut luts);
            let b = plan_from_candidates(&[-12, 1, 8], n, 6, stride, 0, &mut luts);
            let c = plan_from_candidates(&[-99, 1], n, 7, stride, 0, &mut luts);
            let wide = plan_from_candidates(&[-9000, 27], n, 7, stride, 0, &mut luts);
            let mut hist = Vec::new();
            for (plan, other) in [(&a, Some(&b)), (&a, Some(&c)), (&wide, None)] {
                scan_packed_plans(&rows, plan, other, &luts, &slots, &mut hist);
                expand_shared_bins(&mut hist, &window);
                let mut expected = Vec::new();
                for p in std::iter::once(plan).chain(other) {
                    let start = expected.len();
                    expected.resize(start + p.hist_len(), 0);
                    for (row, tok) in rows.iter().zip(&tokens) {
                        let bin = p.bin_for(p.value(row), &luts);
                        for (&pred, span) in preds.iter().zip(&window.spans) {
                            expected[start + bin * stride + span.slot(tok[pred])] += 1;
                        }
                    }
                }
                assert_eq!(hist, expected);
            }
            // Swapping just two tokens leaves the full node histograms equal.
            let (prefix, end) = tokens.split_at_mut(n - 1);
            let last = preds[side - 1];
            std::mem::swap(&mut prefix[n - 2][last], &mut end[0][last]);
            assert!(shared_split_slots(&tokens, preds, &window).is_none());
        }
    }

    #[test]
    fn packed_batches_preserve_tails_and_accumulate_repeated_cells() {
        let slots = [[0, 3, 7, 12, 55, 89, 255]; 17];
        for len in 0..=slots.len() {
            let bins = (0..len).map(|i| (i / 6) % 2);
            let mut expected = [7u32; 512];
            for bin in bins.clone() {
                for &slot in &slots[0] {
                    expected[bin * 256 + slot as usize] += 1;
                }
            }
            let mut actual = [7u32; 512];
            count_packed_bins(bins, 256, &slots[..len], &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn packed_split_slots_match_individual_bins() {
        let rows: Vec<[i16; NUM_STORED_PROPS]> =
            (-140..=140).map(|v| [v; NUM_STORED_PROPS]).collect();
        for stride in [4, 5, 61, 128, 255, 256] {
            let slots: Vec<[u8; 4]> = (0..rows.len())
                .map(|i| [0, 1, (2 + i % (stride - 3)) as u8, (stride - 1) as u8])
                .collect();
            for prop in [4, 6] {
                let mut luts = vec![0; 19];
                let plan = plan_from_candidates(
                    &[-55, -4, -1, 0, 5, 10, 44, 88],
                    rows.len(),
                    prop,
                    stride,
                    0,
                    &mut luts,
                );
                assert!(plan.use_lut);
                let mut expected = vec![0; plan.hist_len() + 256 - stride];
                for (row, &offsets) in rows.iter().zip(&slots) {
                    let bin = plan.cands[..plan.ncand as usize]
                        .iter()
                        .filter(|&&v| v < plan.value(row))
                        .count();
                    for slot in offsets {
                        expected[bin * stride + slot as usize] += 1;
                    }
                }
                let mut actual = vec![0; expected.len()];
                scan_packed_split(&rows, &plan, &luts, &slots, &mut actual);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn paired_columns_match_both_independent_histograms() {
        let n = 8192;
        let mut rows = vec![[0i16; NUM_STORED_PROPS]; n];
        for (i, row) in rows.iter_mut().enumerate() {
            row[properties::prop_column(4).0] = (i * 97) as i16;
            row[properties::prop_column(7).0] = (i * 721) as i16;
        }
        rows[0][properties::prop_column(4).0] = i16::MIN;
        let mut hist = vec![123; 400];
        let wide = [0, 11, 38, 256, 511, 1024, 4095];
        let signed = [-2048, -37, -1, 0, 19, 80, 2047];
        // Exercise the 512-entry offset tables at the maximum
        // joint table size, then make one table one entry too long.
        let short = [0, 11, 38, 128, 255, 384, 510];
        let narrow = [-256, -37, -1, 0, 19, 80, 254];
        let longer = [-256, -37, -1, 0, 19, 80, 255];
        for (stride, first, cuts) in [
            (4, wide, signed),
            (81, wide, signed),
            (256, wide, signed),
            (256, short, narrow),
            (256, short, longer),
        ] {
            let mut luts = vec![0; 5];
            let a = plan_from_candidates(&first, n, 4, stride, 0, &mut luts);
            let width = if stride == 256 { 7 } else { 4 };
            let b = plan_from_candidates(&cuts[..width], n, 7, stride, 0, &mut luts);
            let mut pairs = [None; NUM_MA_PROPS];
            pair_split_columns(&[a, b], n, &mut pairs);
            assert_eq!(&pairs[..2], &[Some(1), Some(0)]);
            let slots: Vec<_> = (0..n)
                .map(|i| [0, 1, (2 + i % (stride - 3)) as u8, (stride - 1) as u8])
                .collect();
            scan_column_pair(&rows, &a, &b, &luts, &slots, &mut hist);
            let mut expected = vec![0; a.hist_len() + b.hist_len()];
            for (plan, start) in [(a, 0), (b, a.hist_len())] {
                for (row, slot) in rows.iter().zip(&slots) {
                    let bin = plan.cands[..plan.ncand as usize]
                        .partition_point(|&cut| cut < plan.value(row));
                    for &offset in slot {
                        expected[start + bin * stride + offset as usize] += 1;
                    }
                }
            }
            assert_eq!(hist, expected);
        }
    }

    #[test]
    fn column_pairs_match_wide_plans_with_narrow_partners() {
        let mut luts = Vec::new();
        let mut plan = |p, cuts: &[i32]| plan_from_candidates(cuts, 16384, p, 256, 0, &mut luts);
        let plans = [
            plan(4, &[1, 2]),
            plan(8, &[0]),
            plan(6, &[-1, 0]),
            plan(9, &[-4096, 4096]),
            plan(10, &[1, 10]),
            plan(11, &[0, 1, 2, 3, 4, 5, 6]),
            plan(12, &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
            // Even the two-bin partner would exceed 64 KiB.
            plan(13, &std::array::from_fn::<_, 32, _>(|i| i as i32)),
        ];
        let mut pairs = signed_pairs(&plans, 16384);
        pair_split_columns(&plans, 16384, &mut pairs);
        assert_eq!(
            &pairs[..8],
            &[
                Some(2),
                Some(6),
                Some(0),
                None,
                Some(5),
                Some(4),
                Some(1),
                None
            ]
        );
    }

    #[test]
    fn packed_signed_pairs_match_large_node_scan() {
        let n = PAIR_SCAN_ROWS + 37;
        let preds = [6, 1, 5, 0];
        let rows: Vec<[i16; NUM_STORED_PROPS]> = (0..n)
            .map(|i| [(i % 129) as i16 - 64; NUM_STORED_PROPS])
            .collect();
        let tokens: Vec<_> = (0..n)
            .map(|i| {
                let mut t = [0; NUM_MA_PREDS];
                for (k, &p) in preds.iter().enumerate() {
                    t[p] = ((i >> k) % (7 + k)) as u8;
                }
                t
            })
            .collect();
        let mut node = vec![0; 256 * NUM_MA_PREDS];
        count_node_tokens(&tokens, &mut node, 256);
        let window = SymbolWindow::new(&preds, 256, &node);
        let slots: Vec<_> = split_slots(&tokens, preds, &window.spans)
            .map(|r| r.map(|s| s as u8))
            .collect();
        let mut luts = Vec::new();
        let mut len = 0;
        let plans = [4, 5, 6, 7].map(|prop| {
            let cuts = if prop < 6 { [1, 15, 47] } else { [-40, 0, 23] };
            let plan =
                plan_from_candidates(&cuts, n, prop, window.bin_stride, len as u32, &mut luts);
            len += plan.hist_len();
            plan
        });
        let mut expected = vec![0; len];
        scan_split_plans(
            &rows,
            &tokens,
            &plans,
            &luts,
            &preds,
            &window,
            &mut expected,
        );
        let mut hist = Vec::new();
        for i in 0..2 {
            let a = &plans[i];
            let b = &plans[i + 2];
            scan_signed_pair(&rows, a, b, &luts, &slots, &mut hist);
            let (left, right) = hist.split_at(a.hist_len());
            for (p, h) in [(a, left), (b, right)] {
                assert_eq!(h, &expected[p.hist_start as usize..][..p.hist_len()]);
            }
        }
    }

    #[test]
    fn signed_pair_matches_separate_histograms() {
        let rows: Vec<[i16; NUM_STORED_PROPS]> = (i16::MIN..=i16::MAX)
            .map(|x| [x; NUM_STORED_PROPS])
            .collect();
        let mut hist = vec![77; 300];
        for stride in [4, 81, 256] {
            let slots: Vec<[u8; 4]> = (0..rows.len())
                .map(|i| [0, 1, 2, (3 + i % (stride - 3)) as u8])
                .collect();
            let mut luts = vec![0; 7];
            // All cuts change distinct bins, reaching the maximum of
            // three changes per candidate and the full LUT span.
            let cuts: Vec<i32> = (0..MAX_CANDIDATES as i32).map(|i| 2 * i + 2).collect();
            let mut signed: Vec<i32> = cuts.iter().map(|v| v + 1).collect();
            signed[0] = -2048;
            *signed.last_mut().unwrap() = 2047;
            let a = plan_from_candidates(&cuts, rows.len(), 4, stride, 0, &mut luts);
            let b = plan_from_candidates(&signed, rows.len(), 6, stride, 0, &mut luts);
            assert_eq!(&signed_pairs(&[a, b], rows.len())[..2], &[Some(1), Some(0)]);
            assert_eq!(signed_pairs(&[a, b], 4095)[0], None);
            scan_signed_pair(&rows, &a, &b, &luts, &slots, &mut hist);
            let mut expected = vec![0; a.hist_len() + b.hist_len()];
            for (plan, start) in [(a, 0), (b, a.hist_len())] {
                for (row, slot) in rows.iter().zip(&slots) {
                    let bin = plan.bin_for(plan.value(row), &luts);
                    for &offset in slot {
                        expected[start + bin * stride + offset as usize] += 1;
                    }
                }
            }
            assert_eq!(expected, hist);
        }
    }

    #[test]
    fn split_lookup_matches_search_across_block_and_gap_boundaries() {
        let mut luts = vec![143; 5];
        for n in 1..=MAX_CANDIDATES {
            // End the last interval on either side of the dense table cutoff.
            for gap in [1, 3, 7, 8, 15, 16, 17, 32] {
                let cuts: Vec<_> = (0..n).map(|i| i as i32 * gap - 123).collect();
                let start = luts.len();
                let plan = plan_from_candidates(&cuts, 1024, 2, 4, 0, &mut luts);
                assert!(plan.use_lut);
                assert_eq!(plan.lut_start as usize, start);
                assert_eq!(luts.len(), start + (plan.hi_v - plan.lo_v) as usize + 1);
                for v in plan.lo_v - 1..=plan.hi_v + 1 {
                    assert_eq!(plan.bin_for(v, &luts), cuts.partition_point(|&c| c < v));
                }
            }
        }
        assert_eq!(&luts[..5], &[143; 5]);
    }

    #[test]
    fn wide_split_counts_match_search_with_padded_cuts() {
        for n in 2..=MAX_CANDIDATES {
            let mut cuts = vec![i32::MIN];
            cuts.extend((1..n - 1).map(|i| i as i32 * 1234 - 9000));
            cuts.push(i32::MAX - 1);
            let mut luts = Vec::new();
            let plan = plan_from_candidates(&cuts, 256, 2, 4, 0, &mut luts);
            assert!(!plan.use_lut);
            let rows: Vec<_> = cuts
                .iter()
                .flat_map(|&c| [c.saturating_sub(1), c, c + 1])
                .map(|v| [v; NUM_STORED_PROPS])
                .collect();
            let mut expected = vec![7; plan.hist_len()];
            for row in &rows {
                let bin = cuts.partition_point(|&cut| cut < row[2]);
                for count in &mut expected[4 * bin..][..4] {
                    *count += 1;
                }
            }
            let mut actual = vec![7; plan.hist_len()];
            scan_split_plan_fixed(
                &rows,
                &plan,
                &luts,
                rows.iter().map(|_| [0, 1, 2, 3]),
                &mut actual,
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn single_predictor_scans_match_reference_bins() {
        // Occupy all 256 slots and cross a tile boundary. Exercise both
        // table and direct comparison plans, including equality at a cut.
        let properties: Vec<[i32; NUM_STORED_PROPS]> =
            (-1024..=1024).map(|i| [i; NUM_STORED_PROPS]).collect();
        let tokens: Vec<_> = (0..properties.len())
            .map(|i| [i as u8; NUM_MA_PREDS])
            .collect();
        let preds = [3];
        let window = SymbolWindow::new(&preds, 256, &vec![1; NUM_MA_PREDS * 256]);
        let cuts = [-100_000, -1, 0, 1023, 1024];
        for candidates in [&cuts[1..2], &cuts[1..3], &cuts[1..4], &cuts[..4], &cuts[..]] {
            let mut luts = Vec::new();
            let plan = plan_from_candidates(candidates, properties.len(), 2, 256, 0, &mut luts);
            let mut expected = vec![0; plan.hist_len()];
            for (props, tokens) in properties.iter().zip(&tokens) {
                let bin = candidates.partition_point(|&c| c < props[2]);
                expected[bin * 256 + tokens[preds[0]] as usize] += 1;
            }
            let mut actual = vec![0; plan.hist_len()];
            scan_split_plans(
                &properties,
                &tokens,
                &[plan],
                &luts,
                &preds,
                &window,
                &mut actual,
            );
            assert_eq!(actual, expected);
            actual.fill(0);
            scan_split_plan(
                &properties,
                &tokens,
                &plan,
                &luts,
                &preds,
                &window,
                None,
                &mut actual,
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn packed_seven_predictors_match_direct_counts() {
        let n = 4097;
        let preds = [6, 1, 3, 5, 9, 10, 12];
        let rows: Vec<[i16; NUM_STORED_PROPS]> = (0..n)
            .map(|i| std::array::from_fn(|c| (i * (37 + c)) as i16))
            .collect();
        // Six windows of 36 symbols and a final window ending at slot 255.
        let tokens: Vec<[u8; NUM_MA_PREDS]> = (0..n)
            .map(|i| std::array::from_fn(|p| (i % if p == 12 { 40 } else { 36 }) as u8))
            .collect();
        let mut node = vec![0; NUM_MA_PREDS * 256];
        count_node_tokens(&tokens, &mut node, 256);
        let window = SymbolWindow::new(&preds, 256, &node);
        assert_eq!(window.bin_stride, 256);
        let spans = window.spans.as_slice().try_into().unwrap();
        let slots: Vec<_> = wide_split_slots(&tokens, preds, spans)
            .map(|row| row.map(|s| s as u8))
            .collect();
        let mut luts = Vec::new();
        let mut plan = |prop, cuts: &[i32]| plan_from_candidates(cuts, n, prop, 256, 0, &mut luts);
        let abs = plan(4, &[1, 23, 511]);
        let signed = plan(6, &[-312, 0, 234]);
        let other = plan(7, &[-100, -1, 100]);
        let wide = plan(8, &[-20000, 27, 20000]);
        assert!(!wide.use_lut);
        let mut hist = vec![123; 400];
        for (first, second) in [
            (&abs, Some(&signed)),
            (&abs, Some(&other)),
            (&signed, None),
            (&wide, None),
        ] {
            scan_packed_plans(&rows, first, second, &luts, &slots, &mut hist);
            let mut expected = Vec::new();
            for plan in std::iter::once(first).chain(second) {
                let start = expected.len();
                expected.resize(start + plan.hist_len(), 0);
                let cuts = &plan.cands[..plan.ncand as usize];
                for (row, tok) in rows.iter().zip(&tokens) {
                    let bin = cuts.partition_point(|&cut| cut < row.prop(plan.prop as usize));
                    for (&pred, span) in preds.iter().zip(&window.spans) {
                        expected[start + bin * 256 + span.slot(tok[pred])] += 1;
                    }
                }
            }
            assert_eq!(hist, expected);
        }
    }

    #[test]
    fn seven_predictor_scans_match_reference_histograms() {
        let preds = [0, 2, 4, 6, 8, 10, 12];
        // Two complete tiles and a short tail, with offsets wider than a byte.
        let properties: Vec<[i32; NUM_STORED_PROPS]> = (0..2061)
            .map(|row| std::array::from_fn(|c| (row * (c as i32 + 1)) % 521 - 260))
            .collect();
        let tokens: Vec<[u8; NUM_MA_PREDS]> = (0..properties.len())
            .map(|row| std::array::from_fn(|p| (row * 13 + p * 19) as u8))
            .collect();
        let mut node_hist = vec![0; NUM_MA_PREDS * 256];
        for row in &tokens {
            for &pred in &preds {
                node_hist[pred * 256 + row[pred] as usize] += 1;
            }
        }
        let window = SymbolWindow::new(&preds, 256, &node_hist);
        assert!(window.bin_stride > 256);
        let mut luts = Vec::new();
        let first = plan_from_candidates(
            &[-40, 0, 40],
            properties.len(),
            2,
            window.bin_stride,
            0,
            &mut luts,
        );
        let second = plan_from_candidates(
            &[-100_000, 0, 100_000],
            properties.len(),
            4,
            window.bin_stride,
            first.hist_len() as u32,
            &mut luts,
        );
        let plans = [first, second];
        let mut actual = vec![0; first.hist_len() + second.hist_len()];
        scan_split_plans(
            &properties,
            &tokens,
            &plans,
            &luts,
            &preds,
            &window,
            &mut actual,
        );
        for plan in plans {
            let mut expected = vec![0; plan.hist_len()];
            for (properties, tokens) in properties.iter().zip(&tokens) {
                let bin = plan.bin_for(plan.value(properties), &luts);
                for (&pred, span) in preds.iter().zip(&window.spans) {
                    expected[bin * window.bin_stride + span.slot(tokens[pred])] += 1;
                }
            }
            let start = plan.hist_start as usize;
            assert_eq!(&actual[start..start + plan.hist_len()], expected);

            let spans = window.spans.as_slice().try_into().unwrap();
            let cached: Vec<_> = wide_split_slots(&tokens, preds, spans)
                .map(|row| row.map(|offset| offset as u16))
                .collect();
            for cached in [None, Some(cached.as_slice())] {
                let mut single = vec![0; plan.hist_len()];
                scan_split_plan(
                    &properties,
                    &tokens,
                    &plan,
                    &luts,
                    &preds,
                    &window,
                    cached,
                    &mut single,
                );
                assert_eq!(single, expected);
            }
        }
    }

    #[test]
    fn blocked_partition_preserves_scalar_swaps() {
        let mut state = 17u32;
        for n in [0, 1, 63, 64, 127, 128, 129, 191, 192, 255, 256, 257, 4097] {
            for pattern in 0..13 {
                let gt: Vec<_> = (0..n)
                    .map(|i| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        match pattern {
                            0 => false,
                            1 => true,
                            2 => i < n / 2,
                            3 => i >= n / 2,
                            4 => i % 2 == 0,
                            5 => i % 64 == 0,
                            6 => i % 64 != 0,
                            // After 64 unsuccessful swaps, the next
                            // incoming gt completes a run of 7, 8 or 9.
                            10 => i + 64 + 7 == n,
                            11 => i + 64 + 8 == n,
                            12 => i + 64 + 9 == n,
                            _ => state >> 28 < [1, 8, 15][pattern - 7],
                        }
                    })
                    .collect();
                // Row identities distinguish equal-valued samples. Later
                // quantile probes depend on the order within both children.
                let mut expected: Vec<_> = (0..n).collect();
                let mut actual = expected.clone();
                let mut swaps = Vec::new();
                let (mut lo, mut hi) = (0, n);
                while lo < hi {
                    if gt[expected[lo]] {
                        lo += 1;
                    } else {
                        hi -= 1;
                        expected.swap(lo, hi);
                        swaps.push((lo, hi));
                    }
                }
                let mut swaps = swaps.into_iter();
                let split = partition_by(
                    &mut actual,
                    |&i| gt[i],
                    |i, back| {
                        for j in back.rev() {
                            assert_eq!(swaps.next(), Some((i, j)));
                        }
                    },
                );
                assert_eq!(swaps.next(), None);
                assert_eq!(split, lo);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn in_place_grouping_matches_a_stable_sort() {
        let mut state = 0x739feb12u32;
        let pool = ThreadPool::new(3);
        for len in [0, 1, 2, 3, 31, 1023, 1024, 1025, 4096, 5000, 70_000] {
            for num_keys in [1usize, 2, 5, 63] {
                for kind in 0..4 {
                    let mut samples = MaSamples::new();
                    let mut keys = Vec::with_capacity(len);
                    for i in 0..len {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        keys.push(match kind {
                            // One key, runs, skewed and uniform keys.
                            0 => (num_keys - 1) as u16,
                            1 => ((i / 700) % num_keys) as u16,
                            2 => ((state % 97) as usize * num_keys / 4000).min(num_keys - 1) as u16,
                            _ => (state as usize % num_keys) as u16,
                        });
                        samples.push_val(
                            properties::consistent(core::array::from_fn(|p| {
                                ((i * 101 + p) % 30_000) as i32
                            })),
                            core::array::from_fn(|p| (i * 13 + p) as u8),
                            i as i32,
                        );
                    }
                    let mut counts = vec![0usize; num_keys];
                    for &key in &keys {
                        counts[key as usize] += 1;
                    }
                    let mut indices: Vec<u32> = (0..len as u32).collect();
                    indices.sort_by_key(|&i| keys[i as usize]);
                    let expected = samples.select(&indices);
                    let props_ptr = samples.props.as_ptr();
                    let tok_ptr = samples.tok.as_ptr();
                    let actual = samples.into_grouped(&keys, &counts, &pool);
                    assert_eq!(actual.props, expected.props);
                    assert_eq!(actual.tok, expected.tok);
                    assert_eq!(actual.val, expected.val);
                    assert_eq!(actual.props.as_ptr(), props_ptr);
                    assert_eq!(actual.tok.as_ptr(), tok_ptr);
                }
            }
        }
    }

    #[test]
    fn probe_values_match_strided_sort_and_dedup() {
        let mut scratch = MaPropertyScratch::default();
        let col = properties::prop_column(6).0;
        for len in [0, 1, 63, 64, 65, 257, 1024, 2047, 2048, 3071, 4096, 8191] {
            let mut stride = (len / MAX_QUANTILE_PROBE).max(1);
            if stride % 2 == 0 {
                stride += 1;
            }
            for (lo, hi) in [
                (-768, 1279),
                (-769, 1279),
                (-768, 1280),
                (0, 0),
                (-100, 100),
                (-32768, 32767),
                (123, 125),
            ] {
                let rows: Vec<[i16; NUM_STORED_PROPS]> = (0..len)
                    .map(|i| {
                        let mut row = [0; NUM_STORED_PROPS];
                        let v = match i {
                            0 => lo,
                            n if n == stride => hi,
                            _ => lo + (i as i32 * 1597) % (hi - lo + 1),
                        };
                        row[col] = v as i16;
                        row
                    })
                    .collect();
                for prop in [6, 4] {
                    let mut expected: Vec<_> =
                        rows.iter().step_by(stride).map(prop_reader(prop)).collect();
                    expected.sort_unstable();
                    expected.dedup();
                    probe_values(&rows, prop, &mut scratch);
                    assert_eq!(
                        scratch.probe, expected,
                        "len={len} prop={prop} range={lo}..={hi}"
                    );
                }
            }
        }
        let mut wide = vec![[0i32; NUM_STORED_PROPS]; 128];
        wide[3][col] = i32::MIN;
        wide[47][col] = i32::MAX;
        probe_values(&wide, 6, &mut scratch);
        assert_eq!(scratch.probe, [i32::MIN, 0, i32::MAX]);
    }

    #[test]
    fn short_probe_preserves_sorted_values_across_word_boundaries() {
        let mut scratch = MaPropertyScratch::default();
        let column = properties::prop_column(6).0;
        for hi in [i32::MAX, i32::MIN + 20] {
            let lo = hi - 20;
            for mask in 0u32..256 {
                // A full or empty middle word, duplicates, and a partial tail.
                let mut rows = vec![[0i32; NUM_STORED_PROPS]; 12];
                for (i, row) in rows.iter_mut().enumerate() {
                    row[column] = match i {
                        0 => lo,
                        1 => hi,
                        2..=9 if mask & (1 << (i - 2)) != 0 => lo + i as i32 + 6,
                        _ => lo + 7,
                    };
                }
                let mut expected: Vec<_> = rows.iter().map(|r| r[column]).collect();
                expected.sort_unstable();
                expected.dedup();
                probe_short_range(&rows, 6, (lo, hi), &mut scratch);
                assert_eq!(scratch.probe, expected);
            }
        }
    }

    #[test]
    fn threshold_refinement_keeps_each_nodes_probe() {
        // Each node has one perfect separator. Vary the cutoff and the
        // probe stride, and mix in a node that exhausts all cuts up front.
        let mut samples = MaSamples::new();
        let mut cases = Vec::new();
        for (n, levels, cut) in [
            (2048, 64, 18),
            (1024, 64, 50),
            (4096, 64, 36),
            (2047, 64, 12),
            (63, 32, 10),
            (1024, 4, 1),
        ] {
            let start = samples.len();
            for i in 0..n {
                let mut props = [0; NUM_MA_PROPS];
                props[2] = i % levels;
                // Extra columns let the parallel scan steal other node jobs.
                for (j, p) in props[8..14].iter_mut().enumerate() {
                    *p = (i / levels) % (3 + j as i32);
                }
                samples.push(props, [u8::from(props[2] > cut); NUM_MA_PREDS]);
            }
            cases.push((start, samples.len(), cut));
        }
        let params = MaLearnParams {
            alphabet: 16,
            max_leaves: 8,
            split_cost_bits: 1.0,
            min_node: 8,
            allow_wp: false,
            allowed_preds: u16::MAX,
            flat_preds: u16::MAX,
            side_preds: 4,
            max_candidates: 4,
            modal_offsets: false,
            threshold_cost: false,
            lookahead: 0,
            index_first_depth: 0,
            shared_tables: None,
            fine_candidates: MAX_CANDIDATES,
            prune_leaf_bits: 0.0,
            channel_first: false,
            no_wp_channels: 0,
        };
        let learner = new_learner(&mut samples, params, Vec::new());
        let mut scratch = CoderScratch::lossless();
        for threads in [1, 4] {
            let pool = ThreadPool::new_lossless(threads);
            let splits = pool.steal_map(&mut scratch, cases.len(), |i, worker| {
                let (start, end, _) = cases[i];
                learner
                    .evaluate(
                        0,
                        start,
                        end,
                        0,
                        [0; MODAL_PREDS.len()],
                        true,
                        None,
                        None,
                        &pool,
                        worker,
                    )
                    .split
            });
            for (split, &(_, _, cut)) in splits.iter().zip(&cases) {
                assert_eq!(*split, Some((2, cut)));
            }
        }
    }

    #[test]
    fn bounded_probes_use_only_sampled_rows() {
        let mut scratch = MaPropertyScratch::default();
        let column = properties::prop_column(6).0;
        let half = (SHORT_PROBE_WIDTH / 2) as i16;
        let bound = i32::from(half);
        for len in [64, 2047, 2048, 8192] {
            let stride = probe_stride(len);
            let mut rows = vec![[i16::MIN; NUM_STORED_PROPS]; len];
            for (i, row) in rows.iter_mut().step_by(stride).enumerate() {
                row[column] = match i {
                    0 => -half,
                    1 => half - 1,
                    _ => (i % SHORT_PROBE_WIDTH) as i16 - half,
                };
            }
            let sampled = probe_rows(&rows, stride);
            let (lo, hi) = probe_ranges(&sampled);
            assert_eq!((lo[column], hi[column]), (-half, half - 1));
            for (prop, range) in [(6, (-bound, bound - 1)), (4, (0, bound))] {
                probe_short_range(&sampled, prop, range, &mut scratch);
                let mut expected: Vec<_> =
                    rows.iter().step_by(stride).map(prop_reader(prop)).collect();
                expected.sort_unstable();
                expected.dedup();
                assert_eq!(scratch.probe, expected);
            }
        }
    }

    #[test]
    fn probe_bitmap_matches_sort_dedup() {
        let mut state = 0x83d2eaf1u32;
        let mut bitmap = [u64::MAX; PROBE_BITMAP_BITS / 64];
        let mut wide = Vec::new();
        for len in [0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 2047] {
            for range in [
                1i64,
                2,
                63,
                64,
                65,
                256,
                4095,
                4096,
                4097,
                65536,
                131072,
                131073,
                1 << 32,
            ] {
                for min in [i32::MIN as i64, -(range / 2), i32::MAX as i64 - range + 1] {
                    let mut input = Vec::with_capacity(len);
                    for i in 0..len {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let offset = match i {
                            0 => 0,
                            1 => range - 1,
                            _ => state as i64 % range,
                        };
                        input.push((min + offset) as i32);
                    }
                    let mut expected = input.clone();
                    expected.sort_unstable();
                    expected.dedup();
                    // Reuse the bitmap across different ranges, orders and
                    // fallback paths to catch stale presence bits as well.
                    for order in 0..3 {
                        if order == 1 {
                            input.sort_unstable();
                        } else if order == 2 {
                            input.reverse();
                        }
                        let mut actual = input.clone();
                        sort_unique_probe(&mut actual, &mut bitmap, &mut wide);
                        assert_eq!(actual, expected, "len={len}, range={range}, min={min}");
                    }
                }
            }
        }
    }

    use crate::entropy::{pack_signed, uint_encode};

    #[test]
    fn histogram_raw_bits_match_encoded_values() {
        let mut hist = [0u32; 128];
        let mut expected = 0u64;
        let mut add = |value| {
            let (token, nbits, _) = uint_encode(value);
            hist[token as usize] += 1;
            expected += nbits as u64;
        };
        for value in 0..65_536 {
            add(value);
        }
        for bit in 0..32 {
            let value = 1u32 << bit;
            for delta in 0..8 {
                add(value.saturating_sub(delta));
                add(value.saturating_add(delta));
            }
        }
        add(u32::MAX);
        assert_eq!(raw_bits_from_hist(&hist), expected);
    }

    /// Synthetic set: property 4 (|N|) cleanly separates two populations that
    /// prefer different predictors. The learner must find that split, and
    /// lookup must route samples to leaves whose predictor matches.
    #[test]
    fn learns_a_discriminating_split() {
        let mut s = MaSamples::new();
        let mut push = |prop4: i32, good_pred: usize| {
            let mut props = [0i32; NUM_MA_PROPS];
            props[4] = prop4;
            props[6] = prop4;
            let mut tok = [0u8; NUM_MA_PREDS];
            for p in 0..NUM_MA_PREDS {
                // The good predictor has residual 0; all others residual 200.
                let res = if p == good_pred { 0 } else { 200 };
                let (t, _, _) = uint_encode(pack_signed(res));
                tok[p] = t as u8;
            }
            s.push(props, tok);
        };
        for i in 0..8192 {
            push(i % 8, 1); // low-activity population: predictor 1
            push(64 + i % 8, 5); // high-activity population: predictor 5
        }
        let mut serial_scratch = CoderScratch::default();
        let serial_pool = ThreadPool::new(1);
        let serial = learn_ma_tree(
            &s,
            MaLearnParams {
                alphabet: 64,
                max_leaves: 8,
                split_cost_bits: 10.0,
                min_node: 64,
                allow_wp: true,
                allowed_preds: u16::MAX,
                flat_preds: u16::MAX,
                side_preds: NUM_MA_PREDS,
                max_candidates: MAX_CANDIDATES,
                modal_offsets: false,
                threshold_cost: false,
                lookahead: 0,
                index_first_depth: 0,
                shared_tables: None,
                fine_candidates: 0,
                prune_leaf_bits: 0.0,
                channel_first: false,
                no_wp_channels: 0,
            },
            &serial_pool,
            &mut serial_scratch,
        );
        let mut parallel_scratch = CoderScratch::default();
        let parallel_pool = ThreadPool::new(4);
        let tree = learn_ma_tree(
            &s,
            MaLearnParams {
                alphabet: 64,
                max_leaves: 8,
                split_cost_bits: 10.0,
                min_node: 64,
                allow_wp: true,
                allowed_preds: u16::MAX,
                flat_preds: u16::MAX,
                side_preds: NUM_MA_PREDS,
                max_candidates: MAX_CANDIDATES,
                modal_offsets: false,
                threshold_cost: false,
                lookahead: 0,
                index_first_depth: 0,
                shared_tables: None,
                fine_candidates: 0,
                prune_leaf_bits: 0.0,
                channel_first: false,
                no_wp_channels: 0,
            },
            &parallel_pool,
            &mut parallel_scratch,
        );
        assert_eq!(serial.nodes, tree.nodes);
        assert_eq!(serial.est_bits, tree.est_bits);
        assert_eq!(serial.flat_bits, tree.flat_bits);
        assert!(tree.est_bits < tree.flat_bits);
        assert!(matches!(tree.nodes[0], MaNode::Split { prop: 4, .. }));
        for i in 0..s.len() {
            let (_, pred) = tree.lookup(&s.props.get(i));
            let expected = if s.props.get(i)[4] < 32 { 1 } else { 5 };
            assert_eq!(pred, expected, "sample {i} routed to wrong predictor");
        }
    }

    #[test]
    fn batched_seed_routes_match_individual_lookups() {
        fn check<T: MaProperty>(seed: &LearnedTree, rows: &[[T; NUM_STORED_PROPS]]) {
            let routes = seed_routes(&seed.nodes);
            assert_eq!(routes.is_some(), seed.nodes.len() <= 64);
            let mut keys = vec![u16::MAX; rows.len()];
            let mut counts = vec![0; seed.nodes.len()];
            route_seed_rows(seed, routes.as_ref(), rows, &mut keys, &mut counts);
            let mut expected = vec![0; seed.nodes.len()];
            for (&key, row) in keys.iter().zip(rows) {
                let (leaf, _) = seed.lookup(row);
                assert_eq!(u32::from(key), leaf);
                expected[leaf as usize] += 1;
            }
            assert_eq!(counts, expected);
        }

        // Mixed path lengths, both sides of an absolute cut, ties and a
        // partial final batch. The largest seed takes the ordinary lookup.
        let rows: [[i32; NUM_STORED_PROPS]; 19] = std::array::from_fn(|i| {
            let mut row = [0; NUM_STORED_PROPS];
            row[properties::prop_column(4).0] = [i32::MAX, -32768, -8, -7, 0, 7, 8, 65536][i % 8];
            row[properties::prop_column(17).0] = i as i32 - 9;
            row
        });
        for n in [1, 5, 63, 65] {
            let mut nodes = vec![MaNode::Leaf { pred: 0, offset: 0 }; n];
            for (i, node) in nodes[..n / 2].iter_mut().enumerate() {
                let (prop, val) = if i % 2 == 0 { (4, 7) } else { (17, -1) };
                *node = MaNode::Split {
                    prop,
                    val,
                    gt: (2 * i + 1) as u32,
                    le: (2 * i + 2) as u32,
                };
            }
            let seed = LearnedTree {
                nodes,
                est_bits: 0.0,
                flat_bits: 0.0,
            };
            check(&seed, &rows);
            check(&seed, &rows.map(|row| row.map(|x| x as i16)));
        }
    }

    #[test]
    fn modal_deepening_preserves_order_and_costs_in_parallel() {
        // Both seed leaves split further, so the parallel learner can score
        // a split ahead. The final routing chunk is shorter than the first.
        let samples = || {
            let mut samples = MaSamples::new();
            for i in 0..32_777 {
                let group = i % 8;
                let sample = i / 8;
                let value = 11 + 13 * group + sample % 3;
                let mut props = [0; NUM_MA_PROPS];
                props[8] = group;
                props[6] = (sample % 11) * 3;
                props[7] = (sample % 13) * 5;
                props[4] = props[6];
                props[5] = props[7];
                let mut tokens = [0; NUM_MA_PREDS];
                for (pred, prediction) in [0, props[7], props[6]].into_iter().enumerate() {
                    tokens[pred] = uint_encode(pack_signed(value - prediction)).0 as u8;
                }
                samples.push_val(props, tokens, value);
            }
            samples
        };
        let seed = LearnedTree {
            nodes: vec![
                MaNode::Split {
                    prop: 8,
                    val: 3,
                    gt: 1,
                    le: 2,
                },
                MaNode::Leaf { pred: 0, offset: 0 },
                MaNode::Leaf { pred: 0, offset: 0 },
            ],
            est_bits: 0.0,
            flat_bits: 0.0,
        };
        let params = MaLearnParams {
            alphabet: 64,
            max_leaves: 8,
            split_cost_bits: 10.0,
            min_node: 64,
            allow_wp: false,
            allowed_preds: 1 << PRED_ZERO,
            flat_preds: u16::MAX,
            side_preds: 1,
            max_candidates: MAX_CANDIDATES,
            modal_offsets: true,
            threshold_cost: false,
            lookahead: 0,
            index_first_depth: 0,
            shared_tables: None,
            fine_candidates: 0,
            prune_leaf_bits: 0.0,
            channel_first: false,
            no_wp_channels: 0,
        };
        // A continued learn retains exactly the smaller ordinary tree. Exercise
        // both the budget decision and the no-reordering-across-leaves invariant.
        let short = MaLearnParams {
            max_leaves: 4,
            prune_leaf_bits: 20.0,
            ..params
        };
        let (ordinary, _, _) = deepen_ma_tree(
            samples(),
            short,
            seed.clone(),
            None,
            &ThreadPool::new(1),
            &mut CoderScratch::default(),
        );
        let mut accepted = None;
        for (threads, limit, writable) in [
            (1, 0.0, true),
            (1, f64::INFINITY, false),
            (1, f64::INFINITY, true),
            (4, f64::INFINITY, true),
        ] {
            let mut trial = None;
            let (saved, rows, ranges) = deepen_ma_tree(
                samples(),
                short,
                seed.clone(),
                Some(PaletteContinuation {
                    limit,
                    max_leaves: 8,
                    can_write: &|_| writable,
                    trial: &mut trial,
                }),
                &ThreadPool::new(threads),
                &mut CoderScratch::default(),
            );
            assert_eq!(saved.nodes, ordinary.nodes);
            assert_eq!(saved.est_bits.to_bits(), ordinary.est_bits.to_bits());
            for i in 0..rows.len() {
                let (leaf, _) = saved.lookup(&rows.props.get(i));
                assert!(ranges.rows(leaf as usize).contains(&i));
            }
            if limit == 0.0 || !writable {
                assert!(trial.is_none());
            } else {
                let trial = trial.unwrap();
                assert!(trial.nodes.len() > saved.nodes.len());
                assert!(trial.est_bits < saved.est_bits);
                if let Some(expected) = &accepted {
                    assert_eq!(&trial.nodes, expected);
                }
                accepted = Some(trial.nodes);
            }
        }
        let (serial, serial_samples, _) = deepen_ma_tree(
            samples(),
            params,
            seed.clone(),
            None,
            &ThreadPool::new(1),
            &mut CoderScratch::default(),
        );
        let (parallel, parallel_samples, _) = deepen_ma_tree(
            samples(),
            params,
            seed,
            None,
            &ThreadPool::new(4),
            &mut CoderScratch::default(),
        );
        assert_eq!(serial.nodes.len(), 15);
        assert_eq!(serial.nodes, parallel.nodes);
        assert_eq!(serial.est_bits.to_bits(), parallel.est_bits.to_bits());
        assert_eq!(serial.flat_bits.to_bits(), parallel.flat_bits.to_bits());
        assert_eq!(serial_samples.props, parallel_samples.props);
        assert_eq!(serial_samples.tok, parallel_samples.tok);
        assert_eq!(serial_samples.val, parallel_samples.val);
    }

    #[test]
    fn prune_merges_sibling_leaves_bottom_up_and_compacts() {
        let leaf = |pred: u32| MaNode::Leaf { pred, offset: 0 };
        let split = |gt: u32, le: u32| MaNode::Split {
            prop: 2,
            val: 0,
            gt,
            le,
        };
        let info = |base_bits: f32, pred: u32, offset: i32| NodeInfo {
            base_bits,
            pred,
            offset,
            start: 0,
            end: 0,
            depth: 0,
        };
        // Root (200 bits as a leaf) over an inner split (100 bits) with leaf
        // children of 40 + 45 bits, and a 50-bit leaf.
        let grown = vec![split(1, 2), split(3, 4), leaf(1), leaf(2), leaf(3)];
        let infos = [
            info(200.0, 5, 0),
            info(100.0, 0, 7),
            info(50.0, 1, 0),
            info(40.0, 2, 0),
            info(45.0, 3, 0),
        ];

        // 20 bits per leaf: the inner split (40 + 45 + 20 >= 100) merges
        // into its Zero+7 leaf; the root (100 + 50 + 20 < 200) stays.
        let mut nodes = grown.clone();
        let est = prune_tree(&mut nodes, &mut infos.to_vec(), 20.0);
        assert_eq!(
            nodes,
            vec![split(1, 2), MaNode::Leaf { pred: 0, offset: 7 }, leaf(1)]
        );
        assert_eq!(est, 150.0);

        // 60 bits per leaf: the merge cascades to the root.
        let mut nodes = grown.clone();
        let est = prune_tree(&mut nodes, &mut infos.to_vec(), 60.0);
        assert_eq!(nodes, vec![leaf(5)]);
        assert_eq!(est, 200.0);

        // 10 bits per leaf: the inner split (40 + 45 + 10 < 100) stays, so
        // a root leaf of 150 bits beats the whole subtree only with both
        // splits priced (40 + 45 + 50 + 2 * 10 = 155); merging sibling
        // leaves alone would keep every node.
        let mut nodes = grown;
        let mut infos = infos;
        infos[0].base_bits = 150.0;
        let est = prune_tree(&mut nodes, &mut infos.to_vec(), 10.0);
        assert_eq!(nodes, vec![leaf(5)]);
        assert_eq!(est, 150.0);
    }
}
