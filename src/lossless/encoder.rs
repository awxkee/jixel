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

//! One lossless frame, coded step by step.
//!
//! 1. Palette transform: an image of few colors (per frame or per group)
//!    codes as a palette and an index channel and is done.
//! 2. Squeeze: a progressive frame codes its Squeeze pyramid and is done.
//! 3. Color transform: the RCTs are ranked; YCoCg stays unless one wins.
//!    A tier without learned trees decides here, on the ranking's cost,
//!    whether a frame whose channels skip levels codes the ranks of its
//!    levels (`LevelCompaction`): steps 4 to 8 then run on those.
//! 4. Weighted-predictor parameters for the chosen transform.
//! 5. Learned trees ([`trees`]): the RGB planes, a global palette and
//!    per-group palettes each grow a tree and write a complete frame. A tree
//!    estimated to win clearly ends the search here. A frame without a
//!    palette whose channels skip levels codes the ranks of its levels
//!    instead when its coarse learn ranks them ahead: steps 3 to 5 run on
//!    those.
//! 6. Per-channel predictors for the remaining candidates.
//! 7. The v1 context tree (WP-activity contexts) writes its frame.
//! 8. The flat coder ([`flat`]) writes its frame.
//!
//! Below Slow only the flat frame is written; otherwise every written frame
//! competes on its complete byte-aligned size.

mod flat;
mod trees;

use super::context::{try_encode_context_tree_multi_group, try_encode_context_tree_single_group};
use super::level_compaction::LevelCompaction;
use super::ma_source::{MaSource, rgb_ma_source};
use super::palette::{
    is_bilevel_image, try_encode_local_palette_multi_group, try_encode_palette_single_group,
};
use super::predictor::{
    GradPackInteriorFn, choose_predictors_with_wp, choose_wp_params, fixed_predictor,
    selected_grad_pack_interior_fn,
};
use super::rct::{gradient_plane_cost, rank_rcts, rct_candidates, rct_planes};
use super::squeeze::{encode_squeeze_multigroup, encode_squeeze_single_group};
use super::{GroupGrid, GroupLayout, LosslessSettings, constant_alpha_value, lossless_min_symbol};
use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::effort::Effort;
use crate::encode_image::AlphaPlane;
use crate::image::Image3Si;
use crate::patches::ModularFrameKind;
use crate::thread_pool::ThreadPool;
use crate::weighted_predictor::WpParams;
use flat::FlatCoder;

/// The learned-tree entropy proxy must beat its flat alternative decisively
/// before Slow mode trusts it enough to omit the context/flat final encodes.
/// Near decisions retain the exact byte-level tournament.
pub(super) const MA_DECISIVE_MIN_SAVINGS: f64 = 0.18;

/// Row steps of the RCT ranking under `rct_dense_rows` and below it.
const RCT_DENSE_ROW_STEP: usize = 4;

const RCT_SPARSE_ROW_STEP: usize = 16;

#[inline]
pub(super) fn learned_tree_is_decisive(estimated_savings: f64) -> bool {
    estimated_savings >= MA_DECISIVE_MIN_SAVINGS
}

#[derive(Clone, Copy)]
pub(super) enum TreeSearch {
    /// Include a second, per-group tree when its rate estimate qualifies.
    Full,
    /// Use the frame-wide learned trees only.
    Global,
    /// Use frame-wide trees and rank the vector palette before the full race.
    Vector,
}

/// Codes one lossless frame of `linear` (YCoCg planes, or one gray plane)
/// and `alpha`. Returns whether a learned tree won decisively, which tells
/// the caller a tile-patch plan cannot beat this frame.
pub(crate) fn encode_frame_lossless_core(
    linear: &Image3Si,
    alpha: Option<&AlphaPlane>,
    settings: LosslessSettings,
    frame_kind: ModularFrameKind<'_>,
    local_trees: bool,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    writer: &mut BitWriter,
) -> bool {
    encode_frame_lossless_core_impl(
        linear,
        alpha,
        settings,
        frame_kind,
        true,
        if local_trees {
            TreeSearch::Full
        } else {
            TreeSearch::Global
        },
        pool,
        scratch,
        writer,
    )
}

/// [`encode_frame_lossless_core`], with the palette-transform step
/// optional: the step's own size comparison codes the frame without it.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_frame_lossless_core_impl(
    linear: &Image3Si,
    alpha: Option<&AlphaPlane>,
    settings: LosslessSettings,
    frame_kind: ModularFrameKind<'_>,
    allow_palette_candidates: bool,
    tree_search: TreeSearch,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    writer: &mut BitWriter,
) -> bool {
    let frame = CoreFrame::new(linear, alpha, settings, frame_kind, tree_search);

    // Step 1: a few-color image codes as a palette and an index channel.
    if allow_palette_candidates
        && let Some(decisive) = frame.encode_palette_transform(pool, scratch, writer)
    {
        return decisive;
    }

    // Step 2: a progressive frame codes its Squeeze pyramid. A multi-group
    // frame whose squeezed channels outgrow the global stream falls through
    // to the non-progressive path.
    if frame.encode_squeeze(pool, scratch, writer) {
        return false;
    }

    // Step 3: the color transform.
    let color = ColorTransform::rank(&frame, pool, scratch);

    // Step 3a: a tier without the coarse tree learns takes a frame's level
    // compaction here, and steps 4 to 8 then run on the ranks.
    let compaction = gradient_level_compaction(&frame, &color, pool, scratch);
    let (frame, mut color) = match &compaction {
        Some((compaction, rct_type)) => {
            let ranked = frame.level_compacted(compaction);
            let color = ColorTransform::of_type(&ranked, *rct_type);
            (ranked, color)
        }
        None => (frame, color),
    };

    // Step 4: the Weighted Predictor's parameters under that transform.
    let wp_params = frame.choose_wp_params(color.rct_type, pool, scratch);

    // Step 5: learned-tree candidates. Each one written is a complete frame;
    // the smallest so far is kept.
    let mut best = SmallestFrame::default();
    let trees =
        trees::learn_tree_candidates(&frame, &mut color, wp_params, &mut best, pool, scratch);
    if trees.decisive || trees.skip_alternatives {
        writer.append(best.get().expect("decisive learned-tree candidate"));
        return trees.decisive;
    }

    // Step 6: per-channel predictors for the v1 and flat candidates, under
    // the learned tree's group layout (deferred: a decisive tree never
    // needs them).
    let layout = trees.layout;
    let grid = GroupGrid::new(frame.xsize, frame.ysize, layout);
    let rct_type = color.rct_type;
    let planes = color.planes(pool, scratch);
    let predictors = if frame.effort.predictor_search {
        choose_predictors_with_wp(
            planes,
            frame.alpha.filter(|_| frame.alpha_constant.is_none()),
            frame.xsize,
            frame.ysize,
            frame.num_color,
            pool,
            scratch,
            trees.wp_params,
            frame.use_wp,
        )
    } else {
        [fixed_predictor(frame.use_wp); 4]
    };
    let flat = FlatCoder::new(
        &frame,
        planes,
        rct_type,
        layout,
        &predictors,
        trees.wp_params,
    );

    // Step 7: the v1 context tree splits each channel's context on the WP
    // activity property; a big win on smooth+edge content.
    if frame.compare_tree_candidates
        && frame.effort.tree_ctx_v1
        && frame.use_wp
        && frame.compaction.is_none()
    {
        let mut candidate = BitWriter::new();
        let written = if grid.single_group() {
            try_encode_context_tree_single_group(
                frame.settings.speed,
                frame.num_color,
                planes,
                frame.alpha,
                frame.alpha_constant,
                frame.xsize,
                frame.ysize,
                layout,
                frame.kind,
                &predictors,
                frame.min_symbol,
                rct_type,
                pool,
                scratch,
                trees.wp_params,
                &mut candidate,
            )
        } else {
            try_encode_context_tree_multi_group(
                frame.settings.speed,
                frame.num_color,
                planes,
                frame.alpha,
                frame.alpha_constant,
                frame.xsize,
                frame.ysize,
                layout,
                frame.kind,
                &predictors,
                grid.x_groups,
                grid.y_groups,
                grid.num_dc_groups(),
                frame.min_symbol,
                rct_type,
                pool,
                scratch,
                trees.wp_params,
                &mut candidate,
            )
        };
        if written {
            best.offer(candidate);
        }
    }

    // Step 8: the flat coder, the last candidate (and below Slow the only
    // one, written straight to the output).
    if frame.compare_tree_candidates {
        let mut candidate = BitWriter::new();
        flat.write_frame(pool, scratch, &mut candidate);
        best.offer(candidate);
        writer.append(best.get().expect("flat lossless candidate"));
    } else {
        flat.write_frame(pool, scratch, writer);
    }
    false
}

/// One frame's input and every setting derived from it before a candidate
/// is tried.
struct CoreFrame<'a> {
    /// The lossless front end's YCoCg planes (one plane for gray).
    ycocg: &'a Image3Si,
    alpha: Option<&'a AlphaPlane>,
    settings: LosslessSettings,
    effort: Effort,
    kind: ModularFrameKind<'a>,
    tree_search: TreeSearch,
    xsize: usize,
    ysize: usize,
    num_color: usize,
    /// Modular channels: the color planes, then alpha.
    nb_chans: usize,
    /// The value of a solid alpha plane. It is coded as a constant channel
    /// (Zero predictor, offset = the value, one-symbol histogram): no bits,
    /// no predictor and no context-tree work in the decoder, which otherwise
    /// ran the Weighted Predictor over the whole plane.
    alpha_constant: Option<i32>,
    /// Channels that carry samples: size gates treat a solid-alpha image as
    /// its color image.
    coded_chans: usize,
    /// Near-lossless samples share a `2k+1` grid. The Weighted predictor's
    /// averaging leaves it, so the tiers without a learned tree keep their
    /// fixed predictor on the grid with Gradient instead.
    use_wp: bool,
    /// The first LZ77 symbol (see [`lossless_min_symbol`]).
    min_symbol: u32,
    /// The codestream-default (256-px) group grid.
    grid: GroupGrid,
    grad_pack_fn: GradPackInteriorFn,
    /// The learned-tree tournament runs: every candidate writes a complete
    /// frame and the smallest wins. Tree headers, clustering, hybrid uint
    /// choices and LZ77 can otherwise reverse the order predicted from
    /// residual entropy.
    compare_tree_candidates: bool,
    /// One plane carries every sample (gray, or RGB with R = G = B) and the
    /// tier learns its tree for that reason alone (`flat_chroma_tree`); the
    /// palette transform then stays off.
    one_plane_tree: bool,
    /// One plane carries every sample: gray, or RGB with R = G = B.
    gray: bool,
    /// The frame is coded over the ranks of its levels: `ycocg` holds the
    /// compaction's planes, and every tree source opens with its palettes.
    compaction: Option<&'a LevelCompaction>,
}

/// The YCoCg chroma planes are all zero: the RGB image is gray.
fn chroma_is_flat(ycocg: &Image3Si) -> bool {
    (1..3).all(|c| ycocg.plane_data(c).iter().all(|&v| v == 0))
}

/// A one-plane frame learns its tree below `learned_tree` when at least this
/// share of its samples repeats the one to the left.
const ONE_PLANE_TREE_MIN_RUN_SHARE: f64 = 0.15;

/// Share of samples equal to their left neighbor, over every third row
/// (coprime with the 2-, 4- and 8-row periods of ordered dithers).
fn left_repeat_share(plane: &[i32], xsize: usize) -> f64 {
    if xsize < 2 {
        return 0.0;
    }
    let (mut equal, mut total) = (0usize, 0usize);
    for row in plane.chunks_exact(xsize).step_by(3) {
        equal += row.array_windows::<2>().filter(|p| p[0] == p[1]).count();
        total += xsize - 1;
    }
    if total == 0 {
        0.0
    } else {
        equal as f64 / total as f64
    }
}

/// Whether the tier codes lossless frames on the fixed predictors alone. The
/// weighted predictor was over half of a Fastest encode, and over 64 images
/// the frames came out smaller in total without it (photos slightly larger).
fn codes_without_wp(settings: &LosslessSettings, kind: ModularFrameKind<'_>) -> bool {
    matches!(
        settings.speed,
        crate::Speed::UltraFast | crate::Speed::Fastest
    ) && !settings.lossy_layer
        && kind.is_regular()
}

impl<'a> CoreFrame<'a> {
    fn new(
        ycocg: &'a Image3Si,
        alpha: Option<&'a AlphaPlane>,
        settings: LosslessSettings,
        kind: ModularFrameKind<'a>,
        tree_search: TreeSearch,
    ) -> Self {
        let mut effort = *settings.speed.effort();
        let (xsize, ysize) = (ycocg.xsize(), ycocg.ysize());
        let num_color = settings.num_color;
        let gray = num_color == 1 || (num_color == 3 && chroma_is_flat(ycocg));
        let one_plane_tree = !effort.learned_tree
            && effort.flat_chroma_tree
            && !settings.near_lossless
            && !settings.lossy_layer
            && kind.is_regular()
            && gray
            && left_repeat_share(ycocg.plane_data(0), xsize) >= ONE_PLANE_TREE_MIN_RUN_SHARE;
        effort.learned_tree |= one_plane_tree;
        // ... with the frame-wide trees only: per-group trees were two
        // thirds of such an encode.
        let tree_search = if one_plane_tree {
            TreeSearch::Global
        } else {
            tree_search
        };
        let alpha_constant = alpha.and_then(constant_alpha_value);
        Self {
            ycocg,
            alpha,
            settings,
            effort,
            kind,
            tree_search,
            xsize,
            ysize,
            num_color,
            nb_chans: num_color + usize::from(alpha.is_some()),
            alpha_constant,
            coded_chans: num_color + usize::from(alpha.is_some() && alpha_constant.is_none()),
            use_wp: settings.decoding_speed.use_weighted_predictor()
                && !codes_without_wp(&settings, kind)
                && (effort.learned_tree || !settings.near_lossless),
            min_symbol: lossless_min_symbol(settings.max_bits),
            grid: GroupGrid::new(xsize, ysize, GroupLayout::DEFAULT),
            grad_pack_fn: selected_grad_pack_interior_fn(),
            compare_tree_candidates: kind.allows_learned_tree()
                && effort.learned_tree
                && (num_color == 3 || num_color == 1)
                && settings.decoding_speed.use_ma_trees(),
            one_plane_tree,
            gray,
            compaction: None,
        }
    }

    /// The color planes (`planes` under `rct_type`) and alpha as a
    /// learned-tree source.
    fn rgb_source<'s>(&'s self, planes: &'s Image3Si, rct_type: u32) -> MaSource<'s> {
        rgb_ma_source(
            planes,
            self.alpha,
            self.xsize,
            rct_type,
            self.alpha_constant,
            self.num_color,
            self.compaction,
        )
    }

    /// A whole image coded losslessly: not a lossy encode's layer, a
    /// near-lossless frame or a region frame.
    fn plain_lossless(&self) -> bool {
        matches!(self.kind, ModularFrameKind::Regular)
            && !self.settings.lossy_layer
            && !self.settings.near_lossless
    }

    /// Share of the first plane's samples equal to their left neighbor.
    fn left_repeat_share(&self) -> f64 {
        left_repeat_share(self.ycocg.plane_data(0), self.xsize)
    }

    /// Whether the frame may code the ranks of its levels: a plain lossless
    /// frame, not already compacted.
    fn allows_level_compaction(&self) -> bool {
        self.effort.level_compaction
            && self.compaction.is_none()
            && matches!(self.kind, ModularFrameKind::Regular)
            && !matches!(self.tree_search, TreeSearch::Vector)
            && !self.settings.near_lossless
            && !self.settings.lossy_layer
            && !self.settings.progressive
            && self.settings.upsampling == 1
    }

    /// Whether step 3a's gradient cost decides the frame's level compaction
    /// (otherwise step 5a's coarse tree learns do): a frame of a tier
    /// without learned trees, the one-plane frames that learn one there
    /// included.
    fn levels_on_gradient_cost(&self) -> bool {
        self.one_plane_tree || !self.compare_tree_candidates
    }

    /// The frame over `compaction`'s planes, the ranks of its levels.
    fn level_compacted<'c>(&self, compaction: &'c LevelCompaction) -> CoreFrame<'c>
    where
        'a: 'c,
    {
        let mut frame = CoreFrame::new(
            &compaction.planes,
            self.alpha,
            self.settings,
            self.kind,
            self.tree_search,
        );
        frame.compaction = Some(compaction);
        frame
    }

    /// Whether the frame's pooled residual code is rANS in place of prefix
    /// codes: a regular 8-bit RGB frame at Fastest or Fast.
    fn fast_rgb_ans(&self) -> bool {
        let tier = match self.settings.speed {
            crate::Speed::Fastest => true,
            crate::Speed::Fast => self.use_wp,
            _ => false,
        };
        tier && self.regular_rgb8()
    }

    fn regular_rgb8(&self) -> bool {
        self.settings.max_bits == 8
            && self.num_color == 3
            && self.alpha.is_none()
            && !self.settings.near_lossless
            && !self.settings.progressive
            && !self.settings.lossy_layer
            && self.settings.upsampling == 1
            && matches!(self.kind, ModularFrameKind::Regular)
    }

    /// The codestream-default layout at the frame's upsampling.
    fn default_layout(&self) -> GroupLayout {
        GroupLayout::DEFAULT.with_upsampling(self.settings.upsampling)
    }

    /// WP headers a frame signals: one per section that has a GroupHeader.
    fn wp_header_count(&self) -> usize {
        if self.grid.single_group() {
            1
        } else {
            2 + self.grid.num_dc_groups() + self.grid.num_groups()
        }
    }

    /// Bits the frame's WP headers cost over the default preset's.
    fn wp_header_bits(&self, params: WpParams) -> f64 {
        if params == WpParams::DEFAULT {
            0.0
        } else {
            (51 * self.wp_header_count()) as f64
        }
    }

    /// Step 1: the Palette transform, for regular RGB(A) frames whose single
    /// group holds at most 256 colors, or whose 256-px groups are each
    /// low-color although the frame is not (large graphics). High-color
    /// groups stay on the normal path. A gray frame takes it below the
    /// learned trees, for the groups whose levels leave gaps
    /// (`gray_palette_frame`). Returns `None` when it does not apply, else
    /// the decisive flag of the frame written.
    fn encode_palette_transform(
        &self,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
        writer: &mut BitWriter,
    ) -> Option<bool> {
        let colors = match self.num_color {
            3 => true,
            1 => self.gray_palette_frame(),
            _ => false,
        };
        if !self.kind.is_regular() || !colors || self.one_plane_tree {
            return None;
        }
        // A two-color image in several groups leaves this frame to the
        // learned trees when they compete anyway: over one global palette
        // they coded 56 bi-level pages 2.4 to 4.2 times smaller than the
        // per-group palettes, which took a seventh of the encode.
        if self.effort.palette_dual
            && !self.grid.single_group()
            && self.alpha.is_none()
            && is_bilevel_image(self.ycocg)
        {
            return None;
        }
        if !self.grid.single_group() && self.photo_bypasses_palettes(pool, scratch) {
            return None;
        }
        let mut palette_writer = BitWriter::new();
        let applies = if self.grid.single_group() {
            try_encode_palette_single_group(
                self.ycocg,
                self.alpha,
                self.num_color,
                self.xsize,
                self.ysize,
                self.min_symbol,
                self.grad_pack_fn,
                self.settings.speed,
                self.use_wp,
                self.kind,
                self.default_layout(),
                scratch,
                &mut palette_writer,
            )
        } else {
            try_encode_local_palette_multi_group(
                self.ycocg,
                self.alpha,
                self.num_color,
                self.xsize,
                self.ysize,
                self.grid.x_groups,
                self.grid.y_groups,
                self.grid.num_dc_groups(),
                self.min_symbol,
                self.grad_pack_fn,
                self.settings.speed,
                self.use_wp,
                self.fast_rgb_ans(),
                self.kind,
                self.default_layout(),
                pool,
                scratch,
                &mut palette_writer,
            )
        };
        if !applies {
            return None;
        }
        // `palette_dual`: the frame without the transform competes on size.
        // So does a frame of so few pixels that any content fits a palette:
        // a 32 px photograph's 1024 colors coded 42 % larger than its planes.
        let few_pixels = self.xsize * self.ysize <= 2 * super::palette::LOCAL_PALETTE_MAX_COLORS;
        if self.effort.palette_dual || few_pixels {
            let mut normal_writer = BitWriter::new();
            let normal_decisive = encode_frame_lossless_core_impl(
                self.ycocg,
                self.alpha,
                self.settings,
                self.kind,
                false,
                self.tree_search,
                pool,
                scratch,
                &mut normal_writer,
            );
            if normal_writer.bits_written() < palette_writer.bits_written() {
                writer.append(&normal_writer);
                return Some(normal_decisive);
            }
        }
        writer.append(&palette_writer);
        Some(false)
    }

    /// Whether a multi-group frame skips step 1 for the photo coder. One
    /// accepted group palette codes the whole frame through the palette
    /// frame's general coder
    fn photo_bypasses_palettes(&self, pool: &ThreadPool, scratch: &mut CoderScratch) -> bool {
        if !matches!(
            self.settings.speed,
            crate::Speed::UltraFast | crate::Speed::Fastest
        ) || !self.regular_rgb8()
        {
            return false;
        }
        // The planes before any transform search (YCoCg, type 6) classify
        // the frame as well as the ones it will be coded under.
        let probe = FlatCoder::new(
            self,
            self.ycocg,
            6,
            self.default_layout(),
            &[fixed_predictor(self.use_wp); 4],
            WpParams::DEFAULT,
        );
        if !probe.photo(pool) {
            return false;
        }
        let candidates = super::palette::local_palette_candidate_pixels(
            self.ycocg,
            self.num_color,
            self.xsize,
            self.ysize,
            self.grid.x_groups,
            self.grid.y_groups,
            pool,
            scratch,
        );
        candidates * 2 < self.xsize * self.ysize
    }

    /// Whether a gray frame tries step 1's palettes. Not beside the learned
    /// trees: on 14 gray pages at Medium the palette frame an RGB frame of
    /// the same pixels built never beat its tree. And not where the levels
    /// leave gaps over the whole frame and step 3a may code their ranks:
    /// one palette then serves every group (two comb photographs at Fast,
    /// 0.4 and 3.3 % smaller than under group palettes).
    fn gray_palette_frame(&self) -> bool {
        if self.effort.learned_tree {
            return false;
        }
        let compacts = self.alpha.is_none()
            && self.allows_level_compaction()
            && LevelCompaction::detect(self.ycocg, 1, self.xsize, self.ysize).is_some();
        !compacts
    }

    /// Step 2: the Squeeze pyramid of a progressive regular RGB(A) frame.
    /// Returns whether it was written: a multi-group frame needs every
    /// squeezed channel to fit the global stream.
    fn encode_squeeze(
        &self,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
        writer: &mut BitWriter,
    ) -> bool {
        if !self.settings.progressive || !self.kind.is_regular() {
            return false;
        }
        if self.num_color != 3 {
            // A gray frame's pyramid always takes the learned forest. It
            // codes 28-40 % larger than the regular gray frame on line art
            // and 4 % on a photo: the price of the previews asked for.
            if self.num_color != 1
                || self.alpha.is_some()
                || !self.plain_lossless()
                || self.settings.speed < crate::Speed::Fast
                || !self.kind.allows_learned_tree()
                || !self.settings.decoding_speed.use_ma_trees()
                || self.settings.max_bits > 8
                || self.settings.upsampling != 1
                || crate::squeeze::default_squeeze_steps(self.xsize, self.ysize, 1).is_empty()
            {
                return false;
            }
            super::squeeze::encode_squeeze_gray(
                self.ycocg,
                self.xsize,
                self.ysize,
                self.settings.speed,
                pool,
                scratch,
                writer,
            );
            return true;
        }
        // Nothing to refine at 8 px a side or less: there are no Squeeze
        // steps, and a Squeeze transform that lists none asks the decoder
        // for its default pyramid.
        if crate::squeeze::default_squeeze_steps(self.xsize, self.ysize, 3).is_empty() {
            return false;
        }
        // The learned pyramid (see `write_lossless_pyramid`), with alpha as
        // its fourth channel. Measured on 8-bit input only: deeper input
        // does not reach a progressive frame.
        let learned = self.plain_lossless()
            && if matches!(
                self.settings.speed,
                crate::Speed::Fastest | crate::Speed::Fast
            ) {
                // These tiers have no learned-tree tournament; their
                // pyramids still learn a small forest.
                // A single group at Fastest keeps the fixed predictor, which
                // the forest writer falls back to there (1-2 % larger).
                self.kind.allows_learned_tree()
                    && self.settings.decoding_speed.use_ma_trees()
                    && !(self.settings.speed == crate::Speed::Fastest && self.grid.single_group())
            } else {
                self.compare_tree_candidates && self.settings.speed >= crate::Speed::Medium
            }
            && self.settings.upsampling == 1;
        if self.grid.single_group() {
            encode_squeeze_single_group(
                self.ycocg,
                self.alpha,
                self.xsize,
                self.ysize,
                self.min_symbol,
                self.grad_pack_fn,
                self.settings.speed,
                self.use_wp,
                learned,
                self.kind,
                self.default_layout(),
                pool,
                scratch,
                writer,
            );
            true
        } else {
            encode_squeeze_multigroup(
                self.ycocg,
                self.alpha,
                self.xsize,
                self.ysize,
                self.min_symbol,
                self.grid.x_groups,
                self.grid.y_groups,
                self.grid.x_dc_groups,
                self.grid.y_dc_groups,
                self.grid.num_dc_groups(),
                self.grid.num_groups(),
                self.grad_pack_fn,
                self.settings.speed,
                self.use_wp,
                learned,
                self.kind,
                self.default_layout(),
                pool,
                scratch,
                writer,
            )
        }
    }

    /// Step 4: the WP preset searched under `wp_search`, else the default.
    fn choose_wp_params(
        &self,
        rct_type: u32,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> WpParams {
        if self.effort.wp_search && self.use_wp {
            choose_wp_params(
                self.ycocg,
                rct_type,
                self.alpha,
                self.alpha_constant,
                self.num_color,
                self.wp_header_count(),
                pool,
                scratch,
            )
        } else {
            WpParams::DEFAULT
        }
    }
}

/// Step 3: the reversible color transform (RCT) the frame is coded under.
///
/// Slow ranks every transform over the same fixed-context gradient cost
/// libjxl uses. When a non-YCoCg transform wins, the color planes are
/// rebuilt (on first use: an ink frame's palette source usually wins
/// without them) and the frame headers signal it. A single gray plane has
/// no RCT. Near-lossless planes rank at every tier: their values share a
/// `2k+1` grid that only the subtract-type transforms preserve, and
/// YCoCg's shifts would scatter it.
struct ColorTransform<'a> {
    ycocg: &'a Image3Si,
    num_color: usize,
    /// The signaled RCT: 6 (YCoCg, the input itself) for color, 0 for gray.
    rct_type: u32,
    /// The color planes under a non-YCoCg `rct_type`, once built.
    planes: Option<Image3Si>,
    /// The ranking's cost of `rct_type`, over the rows it scored.
    cost: Option<f32>,
}

/// Rows between the ones the transform ranking scores.
fn rct_row_step(effort: &Effort) -> usize {
    if effort.rct_every_row {
        1
    } else if effort.rct_dense_rows {
        RCT_DENSE_ROW_STEP
    } else {
        RCT_SPARSE_ROW_STEP
    }
}

impl<'a> ColorTransform<'a> {
    fn rank(frame: &CoreFrame<'a>, pool: &ThreadPool, scratch: &mut CoderScratch) -> Self {
        let effort = frame.effort;
        let ranked = if frame.kind.allows_learned_tree()
            && (effort.rct_search || frame.settings.near_lossless)
            && frame.num_color == 3
        {
            rank_rcts(
                frame.ycocg,
                frame.xsize,
                frame.ysize,
                rct_row_step(&effort),
                rct_candidates(effort.rct_all_types),
                pool,
                scratch,
            )
        } else {
            Vec::new()
        };
        let default_rct = if frame.num_color == 3 { 6 } else { 0 };
        Self {
            ycocg: frame.ycocg,
            num_color: frame.num_color,
            rct_type: ranked.first().map_or(default_rct, |&(t, _)| t),
            planes: None,
            cost: ranked.first().map(|&(_, cost)| cost),
        }
    }

    /// The transform `rct_type`, ranked for `frame` before.
    fn of_type(frame: &CoreFrame<'a>, rct_type: u32) -> Self {
        Self {
            ycocg: frame.ycocg,
            num_color: frame.num_color,
            rct_type,
            planes: None,
            cost: None,
        }
    }

    /// The ranking's gradient cost of the color planes in bits, scaled from
    /// the scored rows to the frame. Without a ranking (a gray plane, a tier
    /// that keeps YCoCg) the input planes are scored the same way.
    fn gradient_bits(&self, frame: &CoreFrame<'_>, scratch: &CoderScratch) -> f64 {
        let row_step = rct_row_step(&frame.effort);
        let cost = self.cost.unwrap_or_else(|| {
            (0..self.num_color)
                .map(|c| {
                    gradient_plane_cost(
                        self.ycocg.plane_data(c),
                        frame.xsize,
                        row_step,
                        scratch.entropy_of_hist,
                    )
                })
                .sum()
        });
        f64::from(cost) * frame.ysize as f64 / frame.ysize.div_ceil(row_step) as f64
    }

    /// The color planes under `rct_type`, built on first use.
    fn planes(&mut self, pool: &ThreadPool, scratch: &mut CoderScratch) -> &Image3Si {
        if self.num_color != 3 || self.rct_type == 6 {
            return self.ycocg;
        }
        let ycocg = self.ycocg;
        let rct_type = self.rct_type;
        self.planes.get_or_insert_with(|| {
            rct_planes(ycocg, ycocg.xsize(), ycocg.ysize(), rct_type, pool, scratch)
        })
    }

    /// Frees the transformed planes. A decisive learned tree never returns to
    /// the RCT-based v1/flat paths, and the palette candidates need only the
    /// YCoCg input.
    fn release_planes(&mut self) {
        self.planes = None;
    }
}

/// Step 3a takes a level compaction when the gradient cost of the ranks
/// and the palettes stays under this share of the levels' cost.
const GRADIENT_LEVEL_COMPACTION_MARGIN: f64 = 0.995;

/// The same share for a one-plane frame, which learns a tree. The tree
/// codes exact relations between neighboring levels that the ranks break
/// and the gradient cost does not see: its frames came out up to four
/// points worse than the cost predicted (a screentone page of 231 levels:
/// 2.0 % smaller predicted, 1.8 % larger written).
const ONE_PLANE_LEVEL_COMPACTION_MARGIN: f64 = 0.96;

/// Step 3a: the level compaction of a frame of a tier without learned
/// trees, with the transform ranked for its ranks. No coarse learn compares
/// levels and ranks there, so the transform ranking's gradient cost
/// decides, each side under its own transform.
fn gradient_level_compaction(
    frame: &CoreFrame<'_>,
    color: &ColorTransform<'_>,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<(LevelCompaction, u32)> {
    if !frame.levels_on_gradient_cost() || !frame.allows_level_compaction() {
        return None;
    }
    let compaction =
        LevelCompaction::detect(frame.ycocg, frame.num_color, frame.xsize, frame.ysize)?;
    let rct_type = {
        let ranked = frame.level_compacted(&compaction);
        let ranked_color = ColorTransform::rank(&ranked, pool, scratch);
        let levels = color.gradient_bits(frame, scratch);
        let ranks = ranked_color.gradient_bits(&ranked, scratch) + compaction.palette_bits();
        let margin = if frame.one_plane_tree {
            ONE_PLANE_LEVEL_COMPACTION_MARGIN
        } else {
            GRADIENT_LEVEL_COMPACTION_MARGIN
        };
        if ranks > levels * margin {
            return None;
        }
        ranked_color.rct_type
    };
    Some((compaction, rct_type))
}

/// The smallest complete frame among the candidates written so far. A
/// candidate may carry a credit below one: its size counts as that much
/// smaller against the others, for a frame that decodes faster than they do.
struct SmallestFrame {
    writer: Option<BitWriter>,
    credit: f64,
}

impl Default for SmallestFrame {
    fn default() -> Self {
        Self {
            writer: None,
            credit: 1.0,
        }
    }
}

impl SmallestFrame {
    fn offer(&mut self, candidate: BitWriter) {
        self.offer_credited(candidate, 1.0);
    }

    /// `offer` with the candidate's size scaled by `credit` in every
    /// comparison, this one and the later ones it is held through.
    fn offer_credited(&mut self, candidate: BitWriter, credit: f64) {
        if self.writer.as_ref().is_none_or(|held| {
            candidate.bits_written() as f64 * credit < held.bits_written() as f64 * self.credit
        }) {
            self.writer = Some(candidate);
            self.credit = credit;
        }
    }

    fn bits(&self) -> Option<usize> {
        self.writer.as_ref().map(BitWriter::bits_written)
    }

    fn get(&self) -> Option<&BitWriter> {
        self.writer.as_ref()
    }
}
