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

//! Learned-tree sources, layouts, candidates, and sampling budgets.

use super::header::write_modular_transforms;
use super::level_compaction::LevelCompaction;
use super::lz77::ConstantTail;
use super::ma_learning::leaf_offsets;
use super::ma_sampling::MaRefPlane;
use super::ma_streams::{LZ_DEEP_MATCHER_MAX_RATIO_PALETTE, LZ_DEEP_MATCHER_MAX_RATIO_RCT};
use super::palette::write_palette_transform;
use super::rct::write_rct_transform;
use super::tree::{TREE_CTX_OFFSET, emit_learned_tree};
use super::{GroupLayout, palette};
use crate::bit_writer::BitWriter;
use crate::coder_scratch::LZ77_MAX_CONTEXTS;
use crate::encode_image::AlphaPlane;
use crate::entropy::{Token, pack_signed};
use crate::image::Image3Si;
use crate::ma_tree::{LeafRanges, LearnedTree, MA_REF_CHANNELS, MaNode, MaSamples};

// ---------------------------------------------------------------------------
// Learned MA context tree (v2): greedy learned tree over the standard modular
// property vector (libjxl ids 0..=15) with per-leaf predictors. The learner
// lives in ma_tree.rs; this section computes the property vectors (bit-exact
// with libjxl's PredictImpl, which the decoder re-runs), samples the image,
// and routes every pixel through the learned tree.
// ---------------------------------------------------------------------------

/// Target sample count for tree learning (across all channels/groups). Photos
/// stop gaining well below this (Kodak: stride 1 is not better than 3), but
/// graphics with many near-deterministic contexts keep gaining.
const MA_TARGET_SAMPLES: usize = 1 << 21;

/// Preserve full sampling for genuinely small images. Above the former 256K
/// target, a stride of three is both cheaper and less prone to fitting local
/// pixel-phase noise than switching abruptly to a full-image sample.
const MA_FULL_SAMPLE_LIMIT: usize = 1 << 22;

const MA_FINAL_TARGET_SAMPLES: usize = 1 << 23;

const MA_LITE_TARGET_SAMPLES: usize = 1 << 19;

const MA_LITE_FULL_SAMPLE_LIMIT: usize = 1 << 19;

const MA_FINAL_FULL_SAMPLE_LIMIT: usize = 1 << 24;

/// (target samples, full-sample limit) of `tree_full_sampling`, the lite
/// budget and the dense final learn.
pub(crate) const MA_FULL_SAMPLING: (usize, usize) = (MA_TARGET_SAMPLES, MA_FULL_SAMPLE_LIMIT);

pub(crate) const MA_LITE_SAMPLING: (usize, usize) =
    (MA_LITE_TARGET_SAMPLES, MA_LITE_FULL_SAMPLE_LIMIT);

pub(crate) const MA_DENSE_SAMPLING: (usize, usize) =
    (MA_FINAL_TARGET_SAMPLES, MA_FINAL_FULL_SAMPLE_LIMIT);

/// The dense final budget applies to sources whose first-stage estimate
/// costs at least this many bits per value.
pub(crate) const DENSE_FINAL_MIN_BITS_PER_VALUE: f64 = 1.0;

/// Screen and flat-art sources below that take the dense budget without the
/// Weighted Predictor when a pair of lite first-stage learns prices the
/// predictor's absence at most this factor (`dense_no_wp_final`).
pub(crate) const DENSE_NO_WP_MAX_COST: f64 = 1.07;

/// `MaLearnParams::fine_candidates` of the lossless learns: 8, 16 and 32
/// refined thresholds coded the same within 0.03 %.
pub(crate) const MA_FINE_CANDIDATES: usize = 16;

/// Shared-table growth of a final learn (`ma_tree::SharedTables`).
/// `MaLearnParams::lookahead` of a final learn under `tree_lookahead`. 
pub(crate) const MA_LOOKAHEAD_CANDIDATES: u8 = 3;
pub(crate) const MA_SHARED_TABLES: usize = 32;
pub(crate) const MA_SHARED_NEW_TABLE_BITS: f32 = 150.0;
pub(crate) const MA_SHARED_OWN_BITS: f32 = 100.0;
pub(crate) const MA_SHARED_SPLIT_COST_BITS: f32 = 24.0;
pub(crate) const MA_SHARED_MIN_NODE_SAMPLES: usize = 8;

/// Sources estimated at this many bits per value or more skip it: photos
/// gained 0.1 % at twice their encode.
pub(crate) const MA_SHARED_MAX_BITS_PER_VALUE: f32 = 1.0;

/// `MaLearnParams::index_first_depth` of a global palette's index image.
const MA_INDEX_FIRST_DEPTH: u16 = 8;

/// A one-dimensional palette (`MaSource::palette_is_ramp`) above this many
/// colors keeps the split order of the gains: its index is the grey level
/// itself and names no color family (scanned grey pages coded up to 1.4%
/// larger index first; a handful of flat tones still gains).
const MA_INDEX_FIRST_RAMP_MAX_COLORS: u32 = 16;

/// Share of a row's index changes that go to the next or the previous
/// palette entry from which the index is a level.
const MA_INDEX_LEVEL_MIN_SHARE: f64 = 0.5;

/// Rows between the ones `MaSource::index_is_level` reads.
const MA_INDEX_LEVEL_ROW_STRIDE: usize = 4;

/// First-stage learner budget. Most unhelpful or simple trees terminate here;
/// only a saturated tree with a clear rate win is retrained on the full probe.
pub(crate) const MA_COARSE_TARGET_SAMPLES: usize = 1 << 16;

pub(crate) const MA_COARSE_MAX_LEAVES: usize = 32;

/// A coarse tree with at least this many leaves is deepened (when it also
/// saves `MA_DEEPEN_MIN_SAVINGS`). Below the cap: a source sampled at stride
/// 1 scales its split cost up by the coarse subsample, and its coarse tree
/// can stop a few leaves short of the cap on an image that needs 5× more
/// (a 1.6 MP RGBA layer: 29 coarse leaves kept, 169 when deepened, +6 %).
pub(crate) const MA_DEEPEN_MIN_LEAVES: usize = 24;

pub(crate) const MA_DEEPEN_MIN_SAVINGS: f64 = 0.02;

/// Bits a split must save (image domain) before it's kept. Growth is
/// best-first, so this mostly prunes the tail once the leaf budget is spent.
pub(crate) const MA_SPLIT_COST_BITS: f32 = 100.0;

/// Split cost of the final learns. Half the first-stage cost grows trees
/// that code 0.4-2.2% smaller on nearly every photo, painting and UI screen
/// for 15-25% more encode time there.
pub(crate) const MA_FINAL_SPLIT_COST_BITS: f32 = 50.0;

/// Leaf cap: ANS clustering reduces the leaves to <= 255 histograms.
/// Best-first growth adds exactly one leaf per split, so the cap is hard.
/// Pixel contexts + the LZ77 distance context must fit the
/// LZ77_MAX_CONTEXTS scratch, which leaves room for `MA_PHOTO_MAX_LEAVES`.
pub(crate) const MA_MAX_LEAVES: usize = 4095;

/// The leaf budget of a large photographic RGB source under
/// `tree_photo_plan`: one leaf per `MA_PHOTO_LEAF_PIXELS` pixels, between
/// `MA_MAX_LEAVES` and `MA_PHOTO_MAX_LEAVES`. Three 16-24 MP photos code
/// 1.8 % smaller at 1.17 times Slow's encode; a leaf per 300 or 150 pixels
/// adds nothing there and costs eight 2.8 MP ones 0.04-0.18 %.
pub(crate) const MA_PHOTO_LEAF_PIXELS: usize = 600;

pub(crate) const MA_PHOTO_MAX_LEAVES: usize = LZ77_MAX_CONTEXTS - 1;

/// The final sample budget of such a source, twice `MA_DENSE_SAMPLING`: with
/// the leaf budget the three photos code 2.4 % smaller at 1.32 times Slow's
/// encode and the eight 0.21 % at 1.29.
pub(crate) const MA_PHOTO_SAMPLING: (usize, usize) =
    (2 * MA_FINAL_TARGET_SAMPLES, 2 * MA_FINAL_FULL_SAMPLE_LIMIT);

/// `MaSource::leaf_cap` of a photographic RGB source of that many pixels.
pub(crate) fn photo_leaf_cap(pixels: usize) -> usize {
    (pixels / MA_PHOTO_LEAF_PIXELS).clamp(MA_MAX_LEAVES, MA_PHOTO_MAX_LEAVES)
}

/// Channels of a learned lossless tree that go without the Weighted
/// Predictor (`MaLearnParams::no_wp_channels`). `0b110`, the two chroma
/// channels of an RCT source.
pub(crate) const MA_NO_WP_CHANNELS: u32 = 0;

/// Minimum samples in a node before it must become a leaf.
pub(crate) const MA_MIN_NODE_SAMPLES: usize = 128;

/// Grow-then-prune of palette index trees (`with_ma_prune`): growth split
/// cost and minimum node, and the bits the prune charges per kept leaf.
pub(crate) const MA_PRUNE_SPLIT_COST_BITS: f32 = 20.0;

pub(crate) const MA_PRUNE_MIN_NODE_SAMPLES: usize = 16;

pub(crate) const MA_PRUNE_LEAF_BITS: f32 = 40.0;

/// Predictors each side of a candidate split may choose from (the node's
/// cheapest ones).
pub(crate) const MA_SIDE_PREDS: usize = 4;

/// `MA_SIDE_PREDS` of the final RCT tree learn under `tree_wide_side_preds`.
pub(crate) const MA_WIDE_SIDE_PREDS: usize = 7;

/// Leaf cap of sub-sampled final learns without `tree_deep_final`.
pub(crate) const MA_LITE_MAX_LEAVES: usize = 1024;

/// Split candidates of sub-sampled final learns without `tree_deep_final`.
pub(crate) const MA_LITE_CANDIDATES: usize = 16;

/// First learning stage: the merged samples with a gated coarse tree (or the
/// complete tree for small sample sets). Cheap enough to run once per group
/// layout; only the winning layout is deepened.
pub(crate) struct CoarseLearn {
    /// Empty when a compact ranking kept just the tree. In that case
    /// only deepening needs to materialize the full set of sample rows.
    pub(crate) samples: MaSamples,
    /// Count before coarse selection, also used to price the second WP trial.
    pub(crate) total_samples: usize,
    pub(crate) stride: usize,
    pub(crate) max_candidates: usize,
    /// Leaf predictor offsets apply (RCT sources; palette indices lose).
    pub(crate) leaf_offsets: bool,
    /// `MaSource::value_tree`.
    pub(crate) value_tree: bool,
    /// `MaSource::index_first_depth`.
    pub(crate) index_first_depth: u16,
    pub(crate) candidate: LearnedCandidate,
    /// The coarse tree saturated its leaf budget with a clear win, so the
    /// full-probe second stage is worth its cost.
    pub(crate) deepen: bool,
}

/// A gated learned tree with its BFS emission and rate estimate.
pub(crate) struct LearnedCandidate {
    pub(crate) tree: LearnedTree,
    pub(crate) tree_tokens: Vec<Token>,
    pub(crate) leaf_ctx: Vec<u32>,
    /// Predictor offset per context (see `leaf_offsets`).
    pub(crate) leaf_offset: Vec<i32>,
    pub(crate) num_ctx: u32,
    /// Estimated image-domain bits of the tree-coded frame, headers included.
    pub(crate) est_real: f64,
    /// Estimated image-domain bits of the flat alternative.
    pub(crate) flat_real: f64,
    /// Estimated fractional saving over the flat path.
    pub(crate) estimated_savings: f64,
    /// The context of the constant channel's leaf, once `with_constant_channel`
    /// wrapped the tree (always 0: the leaf is the root's first child).
    pub(crate) constant_ctx: Option<u32>,
    /// The deeper tree that failed its gate and left the source to this
    /// one (`MA_RACE_MIN_SAVINGS`). The RGB and global-palette frames are
    /// written under both and the smaller is kept; every estimate and
    /// decision stays this tree's.
    pub(crate) raced: Option<Box<LearnedCandidate>>,
    /// `raced` is this tree grown past its leaf limit (see
    /// `PaletteContinuation`), not a tree that failed its gate. A lossy
    /// layer holds its frame back from the size races.
    pub(crate) continued: bool,
}

impl LearnedCandidate {
    /// The tree routed through a channel split whose upper branch is a
    /// Zero-predictor leaf with offset `value` for channel `chan_id` (the
    /// last channel of its stream); the learned tree keeps every other
    /// channel. Leaf contexts shift by one; the new leaf is context 0.
    pub(crate) fn with_constant_channel(&self, chan_id: u32, value: i32) -> LearnedCandidate {
        assert!(
            chan_id >= 1,
            "a constant channel follows the color channels"
        );
        assert!(self.constant_ctx.is_none(), "one constant channel per tree");
        let mut nodes = Vec::with_capacity(self.tree.nodes.len() + 2);
        nodes.push(MaNode::Split {
            prop: 0,
            val: chan_id as i32 - 1,
            gt: 1,
            le: 2,
        });
        nodes.push(MaNode::Leaf {
            pred: 0,
            offset: value,
        });
        nodes.extend(self.tree.nodes.iter().map(|node| match *node {
            MaNode::Split { prop, val, gt, le } => MaNode::Split {
                prop,
                val,
                gt: gt + 2,
                le: le + 2,
            },
            leaf @ MaNode::Leaf { .. } => leaf,
        }));
        let tree = LearnedTree {
            nodes,
            est_bits: self.tree.est_bits,
            flat_bits: self.tree.flat_bits,
        };
        let (mut tree_tokens, leaf_ctx, num_ctx) = emit_learned_tree(&tree);
        debug_assert_eq!(num_ctx, self.num_ctx + 1);
        debug_assert_eq!(leaf_ctx[1], 0);
        let mut leaf_offset = Vec::with_capacity(num_ctx as usize);
        leaf_offset.push(value);
        leaf_offset.extend_from_slice(&self.leaf_offset);
        for (token, &offset) in tree_tokens
            .iter_mut()
            .filter(|token| token.context == TREE_CTX_OFFSET)
            .zip(&leaf_offset)
        {
            token.value = pack_signed(offset);
        }
        LearnedCandidate {
            tree,
            tree_tokens,
            leaf_ctx,
            leaf_offset,
            num_ctx,
            est_real: self.est_real,
            flat_real: self.flat_real,
            estimated_savings: self.estimated_savings,
            constant_ctx: Some(0),
            raced: None,
            continued: false,
        }
    }

    /// The tail of a `w` x `h` crop of the constant channel.
    pub(crate) fn constant_tail(&self, w: usize, h: usize) -> ConstantTail {
        ConstantTail {
            context: self.constant_ctx.expect("constant channel leaf"),
            count: w * h,
        }
    }

    /// Fill offset tokens in BFS context order from the retained offset sample.
    pub(crate) fn set_leaf_offsets(&mut self, samples: &MaSamples, step: usize) {
        self.set_leaf_offsets_with_ranges(samples, step, None);
    }

    pub(super) fn set_leaf_offsets_with_ranges(
        &mut self,
        samples: &MaSamples,
        step: usize,
        ranges: Option<&LeafRanges>,
    ) {
        self.leaf_offset = leaf_offsets(
            &self.tree,
            &self.leaf_ctx,
            self.num_ctx,
            samples,
            step,
            ranges,
        );
        for (token, &offset) in self
            .tree_tokens
            .iter_mut()
            .filter(|token| token.context == TREE_CTX_OFFSET)
            .zip(&self.leaf_offset)
        {
            token.value = pack_signed(offset);
        }
    }
}

/// One modular channel as the learner and tokenizer see it.
pub(crate) struct MaChannel<'a> {
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// Meta channels (palette) always live in the global stream, whatever
    /// their size.
    pub(crate) meta: bool,
    pub(crate) pixels: MaPixels<'a>,
    /// `Some(value)` for a channel whose every sample is `value`: it is
    /// neither sampled nor tokenized, and the written tree routes it to a
    /// Zero-predictor leaf with that offset (see `ConstantTail`).
    pub(crate) constant: Option<i32>,
}

/// Borrow the original sample representation, including palette indices and
/// alpha, without expanding or copying rows for MA traversal.
pub(crate) enum MaPixels<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    I32(&'a [i32]),
}

// Resolve the sample type once per rectangle so the row kernels remain
// monomorphized. All variants provide the same cropped, borrowed row interface.
macro_rules! with_ma_pixels {
    ($channel:expr, |$pixels:ident| $body:expr) => {
        match &$channel.pixels {
            crate::lossless::ma_source::MaPixels::U8($pixels) => $body,
            crate::lossless::ma_source::MaPixels::U16($pixels) => $body,
            crate::lossless::ma_source::MaPixels::I32($pixels) => $body,
        }
    };
}

/// Split candidates for a photographic (RGB/RCT) source; palette index
/// images overfit above `MA_PALETTE_CANDIDATES`.
pub(crate) const MA_PHOTO_CANDIDATES: usize = 32;

/// Split candidates for a palette index image: more than this overfits the
/// near-deterministic index.
pub(crate) const MA_PALETTE_CANDIDATES: usize = 16;

/// The single global transform a learned-tree frame declares.
#[derive(Clone, Copy)]
pub(crate) enum MaTransform {
    /// RCT on the first three channels (`6` = YCoCg).
    Rct(u32),
    /// Global palette over `num_c` components: channel 0 is the palette
    /// meta-channel (`nb_colors` x `num_c`), channel 1 the index image.
    Palette { num_c: u32, nb_colors: u32 },
    /// A two-color global palette whose index image is packed two pixels to
    /// a sample: Palette, one Squeeze of the index channel (`horizontal` or
    /// vertical), then a Palette of `packed_colors` entries over the average
    /// and residual channels. Channel 0 is the second palette's meta-channel
    /// (`packed_colors` x 2), channel 1 the first one's, channel 2 the
    /// half-size index image. In the page lab an optional second squeeze
    /// covers both first-pass channels, leaving a four-row second palette
    /// and a quarter-size index image.
    PackedPalette {
        num_c: u32,
        nb_colors: u32,
        packed_colors: u32,
        horizontal: bool,
        second_axis: Option<bool>,
    },
}

/// The modular channels of a frame plus their transform.
pub(crate) struct MaSource<'a> {
    pub(crate) channels: Vec<MaChannel<'a>>,
    pub(crate) transform: MaTransform,
    /// Horizontal and vertical shifts of the non-meta channels (a squeezed
    /// channel covers `dim >> shift` columns or rows of a group).
    pub(crate) hshift: u32,
    pub(crate) vshift: u32,
    /// Every leaf uses the Zero predictor without an offset, so the coded
    /// residual is the sample itself. LZ77 copies residuals: under per-leaf
    /// predictors those of a repeated pattern differ from one occurrence to
    /// the next, and a screentone a period back is never matched.
    pub(crate) value_tree: bool,
    /// The split order is left to the gains whatever the palette
    /// (`index_first_depth` is 0): the order race's first-stage learns,
    /// whose 32 leaves an index-first root fills before any other split.
    pub(crate) gain_order: bool,
    /// Per-AC-group channel overrides: a group whose entry is `Some` codes
    /// those channels (a group-local Palette transform declared in its own
    /// GroupHeader) instead of crops of `channels`. Empty means none.
    pub(crate) group_channels: Vec<Option<MaGroupChannels<'a>>>,
    /// Single-channel Palette transforms signaled before an `Rct` source's
    /// color transform (see `LevelCompaction`), as (`begin_c`, levels) in
    /// signaling order. Each one puts its meta-channel first, so the
    /// channels open with the palettes in reverse order, and the color
    /// transform begins after them.
    pub(crate) level_palettes: Vec<(u32, u32)>,
    /// Leaves a final learn may grow: `MA_MAX_LEAVES`, or `photo_leaf_cap`.
    pub(crate) leaf_cap: usize,
}

/// One AC group's own channels: the palette meta-channel followed by the
/// index channel, as the decoder reads them after that group's transform.
pub(crate) struct MaGroupChannels<'a> {
    pub(crate) channels: Vec<MaChannel<'a>>,
    pub(crate) nb_colors: u32,
    pub(crate) num_c: u32,
}

/// Quant tables reserved in the decoder's modular stream numbering
/// (`kNumQuantTables`); AC group streams are numbered after them.
const MODULAR_NUM_QUANT_TABLES: usize = 17;

/// The decoder's stream id (MA property 1) of AC group `group_index`:
/// `ModularStreamId::ModularAC(group, pass 0)` = 1 + 3 * DC groups + quant
/// tables + group. The global stream is id 0.
pub(crate) fn ac_stream_id(num_dc_groups: usize, group_index: usize) -> i32 {
    (1 + 3 * num_dc_groups + MODULAR_NUM_QUANT_TABLES + group_index) as i32
}

/// Where a channel is coded under a layout: in the single section / the
/// DC-global stream, or per AC group. Channel ids restart per stream, as the
/// decoder's channel property does.
pub(crate) struct MaPlacement {
    pub(crate) channel: usize,
    pub(crate) chan_id: u32,
    pub(crate) global: bool,
}

impl MaSource<'_> {
    /// Whether the global palette is one-dimensional: every component is
    /// constant or equals the first one that varies (an opaque grey ramp).
    fn palette_is_ramp(&self) -> bool {
        let meta = &self.channels[0];
        let MaPixels::I32(palette) = meta.pixels else {
            return false;
        };
        let mut varying: Option<&[i32]> = None;
        for component in palette.chunks_exact(meta.w.max(1)) {
            if component.iter().all(|&v| v == component[0]) {
                continue;
            }
            match varying {
                None => varying = Some(component),
                Some(first) if first == component => {}
                Some(_) => return false,
            }
        }
        true
    }

    /// Whether the global palette's index image is a level: where it
    /// changes along a row it mostly steps to the entry beside it, as the
    /// grey level of a ramp does. The palette order follows the image there
    /// (contour bands, height maps): a neighbor's index predicts the next
    /// one by its value, and its range names no color family.
    fn index_is_level(&self) -> bool {
        let index = &self.channels[1];
        let width = index.w.max(1);
        let (mut changes, mut steps) = (0u64, 0u64);
        with_ma_pixels!(index, |pixels| {
            for row in pixels
                .chunks_exact(width)
                .step_by(MA_INDEX_LEVEL_ROW_STRIDE)
            {
                for pair in row.windows(2) {
                    let step = i64::from(pair[1]) - i64::from(pair[0]);
                    changes += u64::from(step != 0);
                    steps += u64::from(step.abs() == 1);
                }
            }
        });
        steps as f64 >= MA_INDEX_LEVEL_MIN_SHARE * changes as f64
    }

    /// `MaLearnParams::index_first_depth` of this source's trees.
    pub(crate) fn index_first_depth(&self) -> u16 {
        if self.gain_order {
            return 0;
        }
        match self.transform {
            MaTransform::Palette { nb_colors, .. }
                if nb_colors <= MA_INDEX_FIRST_RAMP_MAX_COLORS
                    || !(self.palette_is_ramp() || self.index_is_level()) =>
            {
                MA_INDEX_FIRST_DEPTH
            }
            _ => 0,
        }
    }

    /// Columns of a non-meta channel that one group of `gdim` frame pixels
    /// holds.
    #[inline]
    pub(crate) fn group_columns(&self, gdim: usize) -> usize {
        gdim >> self.hshift
    }

    /// Rows of a non-meta channel that one group of `gdim` frame pixels
    /// holds.
    #[inline]
    pub(crate) fn group_rows(&self, gdim: usize) -> usize {
        gdim >> self.vshift
    }

    /// Leaf budget of a final learn: the constant channel's leaf, added when
    /// the tree is written, must fit the context limit too.
    pub(crate) fn max_leaves(&self) -> usize {
        self.leaf_cap - usize::from(self.channels.iter().any(|ch| ch.constant.is_some()))
    }

    /// Split candidates the learner should evaluate for this source.
    pub(crate) fn max_candidates(&self) -> usize {
        match self.transform {
            MaTransform::Palette { .. } | MaTransform::PackedPalette { .. } => {
                MA_PALETTE_CANDIDATES
            }
            MaTransform::Rct(_) => MA_PHOTO_CANDIDATES,
        }
    }

    /// How far the run-token estimate may trail literals before the deep
    /// LZ77 matcher is skipped (see `LZ_DEEP_MATCHER_MAX_RATIO_RCT`); any
    /// palette index stream, global or per group, keeps the wide margin.
    pub(crate) fn deep_lz_max_ratio(&self) -> f64 {
        match self.transform {
            MaTransform::Rct(_) if self.group_channels.iter().all(Option::is_none) => {
                LZ_DEEP_MATCHER_MAX_RATIO_RCT
            }
            _ => LZ_DEEP_MATCHER_MAX_RATIO_PALETTE,
        }
    }

    pub(crate) fn write_transforms(&self, w: &mut BitWriter) {
        match self.transform {
            MaTransform::Rct(rct_type) if self.level_palettes.is_empty() => {
                write_modular_transforms(self.channels.len(), rct_type, w)
            }
            MaTransform::Rct(rct_type) => {
                let palettes = self.level_palettes.len();
                let rct = self.channels.len() - palettes >= 3;
                let count = palettes + usize::from(rct);
                // transforms count U32(Val(0), Val(1), BitsOffset(4, 2), ..).
                if count == 1 {
                    w.write(2, 0b01);
                } else {
                    w.write(2, 0b10);
                    w.write(4, count as u64 - 2);
                }
                for &(begin_c, levels) in &self.level_palettes {
                    palette::write_palette_transform_entry(begin_c, 1, levels, w);
                }
                if rct {
                    write_rct_transform(palettes as u32, rct_type, w);
                }
            }
            MaTransform::Palette { num_c, nb_colors } => {
                write_palette_transform(num_c, nb_colors, w)
            }
            MaTransform::PackedPalette {
                num_c,
                nb_colors,
                packed_colors,
                horizontal,
                second_axis,
            } => {
                // transforms count U32(Val(0), Val(1), BitsOffset(4, 2), ..) = 3.
                w.write(2, 0b10);
                w.write(4, 1);
                palette::write_palette_transform_entry(0, num_c, nb_colors, w);
                let first = crate::squeeze::SqueezeStep {
                    horizontal,
                    in_place: true,
                    begin_c: 1,
                    num_c: 1,
                };
                if let Some(axis) = second_axis {
                    let second = crate::squeeze::SqueezeStep {
                        horizontal: axis,
                        num_c: 2,
                        ..first
                    };
                    super::squeeze::write_squeeze_transform_entry(&[first, second], w);
                    palette::write_palette_transform_entry(1, 4, packed_colors, w);
                } else {
                    super::squeeze::write_squeeze_transform_entry(&[first], w);
                    palette::write_palette_transform_entry(1, 2, packed_colors, w);
                }
            }
        }
    }

    /// Channels no larger than a group are coded in the global stream (the
    /// decoder stops the global decode at the first bigger channel); in a
    /// single-group frame everything shares one stream.
    pub(crate) fn placement(&self, layout: GroupLayout, single_group: bool) -> Vec<MaPlacement> {
        let gdim = layout.dim();
        let mut global_id = 0u32;
        let mut group_id = 0u32;
        self.channels
            .iter()
            .enumerate()
            .map(|(channel, ch)| {
                let global = single_group || ch.meta || (ch.w <= gdim && ch.h <= gdim);
                let chan_id = if single_group {
                    channel as u32
                } else if global {
                    let id = global_id;
                    global_id += 1;
                    id
                } else {
                    let id = group_id;
                    group_id += 1;
                    id
                };
                MaPlacement {
                    channel,
                    chan_id,
                    global,
                }
            })
            .collect()
    }

    /// The flat planes the learner samples sparsely: color planes of an RGB
    /// source holding one value throughout (the chroma of a gray image, a
    /// solid color under a varying alpha). Any predictor codes them as zero
    /// residuals, and at a fixed sample budget they thinned the other
    /// channels' samples: two flat chroma planes and a solid luma left alpha
    /// a quarter of the budget (see `FLAT_PLANE_STRIDE_MUL`).
    pub(crate) fn flat_planes(&self) -> Vec<bool> {
        let mut skip: Vec<bool> = self
            .channels
            .iter()
            .map(|ch| {
                matches!(self.transform, MaTransform::Rct(_))
                    && ch.constant.is_none()
                    && !ch.meta
                    && with_ma_pixels!(ch, |pixels| pixels
                        .split_first()
                        .is_some_and(|(first, rest)| rest.iter().all(|v| v == first)))
            })
            .collect();
        // A source of flat planes only is sampled evenly.
        if self
            .channels
            .iter()
            .zip(&skip)
            .all(|(ch, &s)| s || ch.constant.is_some())
        {
            skip.fill(false);
        }
        skip
    }

    /// Values the learner samples at its stride: `total_values` without
    /// the `flat_planes`.
    pub(crate) fn sampled_values(&self, flat: &[bool]) -> usize {
        self.channels
            .iter()
            .zip(flat)
            .filter(|(c, skip)| c.constant.is_none() && !**skip)
            .map(|(c, _)| c.w * c.h)
            .sum()
    }

    /// Values the learner samples and the tokenizer codes (constant
    /// channels have none).
    pub(crate) fn total_values(&self) -> usize {
        self.channels
            .iter()
            .filter(|c| c.constant.is_none())
            .map(|c| c.w * c.h)
            .sum()
    }

    /// The constant channel of this source with its value, if it has one.
    /// It is the last channel of its stream, so the root channel split of
    /// `LearnedCandidate::with_constant_channel` isolates it.
    pub(crate) fn constant_placement<'p>(
        &self,
        placement: &'p [MaPlacement],
    ) -> Option<(&'p MaPlacement, i32)> {
        let mut found: Option<(&MaPlacement, i32)> = None;
        for p in placement {
            if let Some(value) = self.channels[p.channel].constant {
                assert!(found.is_none(), "one constant channel per source");
                found = Some((p, value));
            }
        }
        let (p, value) = found?;
        assert!(
            placement
                .iter()
                .filter(|q| q.global == p.global)
                .all(|q| q.chan_id <= p.chan_id),
            "the constant channel is the last of its stream"
        );
        Some((p, value))
    }

    /// The override of AC group `group_index`, if it has one.
    pub(crate) fn group_override(&self, group_index: usize) -> Option<&MaGroupChannels<'_>> {
        self.group_channels
            .get(group_index)
            .and_then(Option::as_ref)
    }

    /// The channel a job or placement refers to: an override's own channel
    /// when `group_override` is set, else one of the source's channels.
    pub(crate) fn channel_at(
        &self,
        group_override: Option<usize>,
        channel: usize,
    ) -> &MaChannel<'_> {
        match group_override {
            Some(group_index) => {
                &self
                    .group_override(group_index)
                    .expect("override group")
                    .channels[channel]
            }
            None => &self.channels[channel],
        }
    }

    /// The reference planes of placement `p`'s channel: earlier channels of
    /// the same stream and size, most recent first, cropped at (x0, y0).
    pub(crate) fn ref_planes(
        &self,
        placement: &[MaPlacement],
        p: &MaPlacement,
        x0: usize,
        y0: usize,
    ) -> Vec<MaRefPlane<'_>> {
        let ch = &self.channels[p.channel];
        placement[..p.channel]
            .iter()
            .rev()
            .filter(|q| q.global == p.global)
            .filter_map(|q| {
                let other = &self.channels[q.channel];
                match other.pixels {
                    // The decoder also compares the shifts, which set a
                    // meta channel apart from an image channel of its size.
                    crate::lossless::ma_source::MaPixels::I32(pixels)
                        if other.meta == ch.meta && other.w == ch.w && other.h == ch.h =>
                    {
                        Some(MaRefPlane {
                            pixels,
                            stride: other.w,
                            x0,
                            y0,
                        })
                    }
                    _ => None,
                }
            })
            .take(MA_REF_CHANNELS)
            .collect()
    }
}

/// The YCoCg(A) planes with per-group Palette transforms where a group's
/// color count allows one. Groups without a palette code the planes
/// directly, so the frame keeps its RCT and one learned tree serves both.
pub(crate) fn mixed_ma_source<'a>(
    ycocg: &'a Image3Si,
    alpha: Option<&'a AlphaPlane>,
    xsize: usize,
    palettes: impl IntoIterator<Item = Option<&'a palette::LocalPaletteGroup>>,
    alpha_constant: Option<i32>,
) -> MaSource<'a> {
    let mut source = rgb_ma_source(ycocg, alpha, xsize, 6, alpha_constant, 3, None);
    source.group_channels = palettes
        .into_iter()
        .map(|palette| {
            let palette = palette?;
            let num_c = palette.palette.len() / palette.nb_colors;
            Some(MaGroupChannels {
                channels: vec![
                    MaChannel {
                        w: palette.nb_colors,
                        h: num_c,
                        meta: true,
                        pixels: crate::lossless::ma_source::MaPixels::I32(&palette.palette),
                        constant: None,
                    },
                    MaChannel {
                        w: palette.w,
                        h: palette.h,
                        meta: false,
                        pixels: crate::lossless::ma_source::MaPixels::U16(&palette.indices),
                        constant: None,
                    },
                ],
                nb_colors: palette.nb_colors as u32,
                num_c: num_c as u32,
            })
        })
        .collect();
    source
}

/// The YCoCg(A) planes, or the single gray plane, as a learned-tree source.
/// Under `compaction`, `linear` holds its planes (or their RCT) and the
/// source opens with the level palettes.
pub(crate) fn rgb_ma_source<'a>(
    linear: &'a Image3Si,
    alpha: Option<&'a AlphaPlane>,
    xsize: usize,
    rct_type: u32,
    alpha_constant: Option<i32>,
    num_color: usize,
    compaction: Option<&'a LevelCompaction>,
) -> MaSource<'a> {
    let ysize = linear.ysize();
    let palettes = compaction.map_or(&[][..], |compaction| &compaction.palettes[..]);
    // The k-th palette finds k meta-channels ahead of its color channel.
    let level_palettes = palettes
        .iter()
        .enumerate()
        .map(|(k, palette)| ((k + palette.channel) as u32, palette.levels.len() as u32))
        .collect();
    let mut channels: Vec<MaChannel<'a>> = palettes
        .iter()
        .rev()
        .map(|palette| MaChannel {
            w: palette.levels.len(),
            h: 1,
            meta: true,
            pixels: crate::lossless::ma_source::MaPixels::I32(&palette.levels),
            constant: None,
        })
        .collect();
    channels.extend((0..num_color).map(|c| {
        let pd = linear.plane_data(c);
        MaChannel {
            w: xsize,
            h: ysize,
            meta: false,
            pixels: crate::lossless::ma_source::MaPixels::I32(pd),
            constant: None,
        }
    }));
    if let Some(a) = alpha {
        channels.push(MaChannel {
            w: xsize,
            h: ysize,
            meta: false,
            pixels: match a {
                AlphaPlane::U8(pixels) => crate::lossless::ma_source::MaPixels::U8(pixels),
                AlphaPlane::U16 { data, .. } => crate::lossless::ma_source::MaPixels::U16(data),
                AlphaPlane::F32(pixels) => crate::lossless::ma_source::MaPixels::I32(pixels),
            },
            constant: alpha_constant,
        });
    }
    MaSource {
        channels,
        transform: MaTransform::Rct(rct_type),
        hshift: 0,
        vshift: 0,
        value_tree: false,
        gain_order: false,
        group_channels: Vec::new(),
        level_palettes,
        leaf_cap: MA_MAX_LEAVES,
    }
}

/// Below this covered-area fraction the patched alternative is not encoded.
pub(crate) const PATCH_MIN_COVERAGE: f64 = 0.05;

/// A palette candidate whose first complete layout trails the RGB frame's
/// final estimate by more than `PALETTE_FINAL_MARGIN` times this does not
/// learn its 256-px layout.
pub(crate) const PALETTE_LAYOUT_MARGIN: f64 = 1.04;

/// Below this many values (pixels x channels) the WP-preset rankings are
/// skipped: each is a complete learn of the image
/// (20-35 ms single-threaded for a 128x128 icon coded in under a kilobyte),
/// six to eight of them were most of a small icon's encode time, and their
/// absolute gain on such files is a few bytes.
pub(crate) const RANK_MIN_VALUES: usize = 1 << 19;

/// RGB sources above this many values (pixels x channels) learn only the
/// 1024-px group layout; see the layout selection.
pub(crate) const RGB_SINGLE_LAYOUT_MIN_VALUES: usize = 1 << 20;

pub(crate) fn source_values_of(xsize: usize, ysize: usize, nb_chans: usize) -> usize {
    xsize * ysize * nb_chans
}

/// A per-group-palette first stage is grown into a complete frame only when
/// it already beats the best source's own first stage.
pub(crate) const PER_GROUP_MARGIN: f64 = 1.0;

pub(crate) use with_ma_pixels;
