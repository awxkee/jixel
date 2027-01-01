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

//! Step 5 of a lossless frame: the learned-tree tournament.
//!
//! Three sources may each grow a learned MA tree (greedy over the standard
//! property vector, per-leaf predictors) and write a complete frame:
//!
//! - the RGB planes under the chosen color transform;
//! - a global palette's index image, for frames of at most 1024 colors;
//! - per-group palettes, for screens whose 256-px groups are low-color.
//!
//! A frame without a global palette whose channels skip levels (a levels
//! edit, 12-bit data in 16-bit samples) runs the tournament on the ranks of
//! its levels instead, under one Palette transform per channel
//! ([`encode_level_compacted`]).
//!
//! First a ranking ([`SourcePlan::rank`]) compares the RGB and palette
//! sources by one coarse learn each and ranks the WP presets per source: the
//! corner-sampled WP proxy mis-ranks on a third of images. Then each
//! surviving source is learned in full and written, cheapest first; a source
//! whose estimate trails the best so far is not written.

use super::{ColorTransform, CoreFrame, SmallestFrame, TreeSearch, learned_tree_is_decisive};
use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::lossless::GroupLayout;
use crate::lossless::level_compaction::LevelCompaction;
use crate::lossless::ma_encoding::write_learned_tree_frame;
use crate::lossless::ma_learning::{
    LearnMode, dense_no_wp_final, finish_ma_learn, learn_best_layout, learn_ma_candidate,
    rank_bits, rank_presets,
};
use crate::lossless::ma_source::{
    CoarseLearn, DENSE_FINAL_MIN_BITS_PER_VALUE, LearnedCandidate, MA_COARSE_MAX_LEAVES,
    MA_COARSE_TARGET_SAMPLES, MA_DENSE_SAMPLING, MA_FULL_SAMPLING, MA_LITE_SAMPLING, MA_MAX_LEAVES,
    MA_PHOTO_SAMPLING, MaSource, PALETTE_LAYOUT_MARGIN, PER_GROUP_MARGIN, RANK_MIN_VALUES,
    RGB_SINGLE_LAYOUT_MIN_VALUES, mixed_ma_source, photo_leaf_cap, source_values_of,
};
use crate::lossless::palette::{
    self, GlobalPalette, LARGE_PALETTE_COARSE_MARGIN, LEVELS_ALONE_COARSE_LEAD, OrderRace,
    PALETTE_COARSE_MARGIN, PALETTE_FINAL_MARGIN, PackedPalette, TENTATIVE_PALETTE_COARSE_LEAD,
    build_global_palettes,
};
use crate::patches::ModularFrameKind;
use crate::thread_pool::ThreadPool;
use crate::weighted_predictor::WpParams;

/// A learned tree estimated to save at least this fraction over the flat
/// coder also skips the v1 context-tree and flat frame candidates.
const MA_ALTERNATIVES_MIN_SAVINGS: f64 = 0.05;

/// Limit Medium's denser index learn to substantial streams. The area
/// ceiling bounds sample storage on large screenshots and gradients.
const MEDIUM_INDEX_MIN_BITS: f64 = 16.0 * 1024.0 * 8.0;
const MEDIUM_INDEX_MAX_PIXELS: usize = 1 << 22;

/// A vector frame's global palette must lead by at least 25% at the shared
/// first-stage budget before the full RGB tree is skipped.
const VECTOR_PALETTE_MAX_SHARE: f64 = 0.75;

/// What the tournament leaves to the later steps.
pub(super) struct TreeOutcome {
    /// The RGB learn's group layout (else the first candidate layout): the
    /// v1 and flat candidates code under it.
    pub(super) layout: GroupLayout,
    /// The WP preset the RGB ranking chose: the per-group, v1 and flat
    /// candidates' too.
    pub(super) wp_params: WpParams,
    /// A written tree was estimated to win decisively over the flat coder.
    pub(super) decisive: bool,
    /// The RGB tree saves enough that the v1 and flat candidates are skipped.
    pub(super) skip_alternatives: bool,
}

/// Learns and writes every learned-tree candidate into `best`.
pub(super) fn learn_tree_candidates(
    frame: &CoreFrame<'_>,
    color: &mut ColorTransform<'_>,
    wp_params: WpParams,
    best: &mut SmallestFrame,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> TreeOutcome {
    let layouts = LayoutPlan::new(frame);
    if !frame.compare_tree_candidates {
        return TreeOutcome {
            layout: layouts.all[0],
            wp_params,
            decisive: false,
            skip_alternatives: false,
        };
    }
    let effort = frame.effort;

    // 5a': channels that skip levels code their ranks. That frame stands
    // alone: its coarse learn already ranked it ahead. A gray frame of more
    // levels than eight bits hold tries it before any palette (12-bit data
    // in 16-bit samples: the ranks code 1.1-1.4 % smaller than a palette of
    // 4096 levels, whose index order alone took ten times the encode).
    let level_compacted = |compaction: &LevelCompaction,
                           color: &mut ColorTransform<'_>,
                           best: &mut SmallestFrame,
                           scratch: &mut CoderScratch| {
        let (written, decisive) =
            encode_level_compacted(frame, compaction, color, wp_params, &layouts, pool, scratch)?;
        best.offer(written);
        Some(TreeOutcome {
            layout: layouts.all[0],
            wp_params,
            decisive,
            skip_alternatives: true,
        })
    };
    let detect_levels =
        || LevelCompaction::detect(frame.ycocg, frame.num_color, frame.xsize, frame.ysize);
    let learn_levels = frame.allows_level_compaction() && !frame.levels_on_gradient_cost();
    let gray_levels = (frame.num_color == 1 && learn_levels)
        .then(detect_levels)
        .flatten();
    let ranks_first = gray_levels.as_ref().is_some_and(|compaction| {
        let levels = &compaction.palettes[0].levels;
        let span = i64::from(levels[levels.len() - 1]) - i64::from(levels[0]) + 1;
        levels.len() > GRAY_PALETTE_MAX_LEVELS
            || (2 * levels.len() as i64 > span
                && frame.left_repeat_share() < GRAY_LINE_ART_MIN_RUN_SHARE)
    });
    if ranks_first
        && let Some(compaction) = &gray_levels
        && let Some(outcome) = level_compacted(compaction, color, best, scratch)
    {
        return outcome;
    }

    // 5a: the global palette, when the frame has one.
    let vector = matches!(frame.tree_search, TreeSearch::Vector);
    let palettes = if effort.tree_global_palette && frame.compaction.is_none() {
        build_global_palettes(
            frame.ycocg,
            frame.alpha,
            frame.num_color,
            frame.xsize,
            frame.ysize,
            // Vector-layer frames race the order at their Medium effort too:
            // a base of 500-1000 colors under the estimate's order is what
            // loses the layered arm its race against the VarDCT stack (31
            // illustrations and comics, 7 distances: two gain 14.5 % and
            // 25.3 % at equal SSIMULACRA2, none loses over 0.6 %).
            (effort.palette_order_race || effort.palette_large || vector).then_some(OrderRace {
                min_symbol: frame.min_symbol,
                use_wp: frame.use_wp,
                // A vector-layer frame keeps its palette in place of
                // the RGB tree.
                large: effort.palette_large && !vector,
                small: effort.palette_order_race || vector,
                // A vector-layer frame is flat by construction, which
                // is what the ramp order is for (a manga page at
                // distance 0.5 and 1: 15 % and 9 % smaller; 116 other
                // lossy encodes unchanged at equal time).
                ramp: vector,
            }),
            pool,
            scratch,
        )
    } else {
        None
    };
    let (palette, raced_palette) = match palettes {
        Some((palette, raced)) => (Some(palette), raced),
        None => (None, None),
    };

    // 5a' again, for the frames no palette holds.
    if palette.is_none() && !ranks_first && learn_levels {
        let levels = if frame.num_color == 1 {
            gray_levels
        } else {
            detect_levels()
        };
        if let Some(compaction) = &levels
            && let Some(outcome) = level_compacted(compaction, color, best, scratch)
        {
            return outcome;
        }
    }

    // A layout changes both ranking and prediction at group boundaries.
    // Keep the first tournament intact, including its decisions about later
    // flat candidates. Only the actual frame bytes compete across layouts.
    let alternate = GroupLayout {
        shift: 2,
        ..GroupLayout::DEFAULT
    };
    let retry = frame.settings.speed >= crate::Speed::Medium
        && (!frame.settings.lossy_layer || frame.settings.hold_reorder)
        // Four groups keep a decoder's threads busy; smaller pictures
        // would trade most of their parallel decode for the bytes.
        && frame.xsize.div_ceil(512) * frame.ysize.div_ceil(512) >= 4
        && matches!(frame.settings.decoding_speed, crate::DecodingSpeed::Slow)
        && matches!(frame.kind, ModularFrameKind::Regular)
        && frame.alpha.is_none()
        && !frame.settings.progressive
        && !frame.settings.near_lossless
        && frame.settings.max_bits <= 8
        && frame.settings.upsampling == 1
        && palette.as_ref().is_some_and(|p| !p.is_bilevel())
        && !frame.grid.single_group()
        && layouts
            .all
            .iter()
            .all(|l| l.shift < alternate.shift);
    let run = |layouts: LayoutPlan,
               color: &mut ColorTransform<'_>,
               best: &mut SmallestFrame,
               scratch: &mut CoderScratch| {
        learn_layout_candidates(
            frame,
            color,
            wp_params,
            palette.as_ref(),
            raced_palette.as_ref(),
            layouts,
            best,
            pool,
            scratch,
        )
    };
    let layouts = layouts.for_photo(frame, palette.is_none() && photo_direct(frame));
    let normal = run(layouts, color, best, scratch);
    if retry && let Some(held) = best.bits() {
        let mut trial = SmallestFrame::default();
        let large = LayoutPlan {
            all: vec![alternate],
            rgb_count: 1,
            far: false,
        };
        run(large, color, &mut trial, scratch);
        if let Some(writer) = trial.writer
            && writer.bits_written() < held
        {
            if frame.settings.lossy_layer {
                // Held back like the extra palette order: the smallest of
                // this frame and its own reordered twin stands in for the
                // frame the mode races priced, once they are over.
                let first = frame_bytes(best.get().expect("held frame").clone());
                let bytes = frame_bytes(writer);
                let large = crate::coder_scratch::smallest_twin(&scratch.reordered, &bytes);
                let current = crate::coder_scratch::smallest_twin(&scratch.reordered, &first);
                if large.len() < current.len() {
                    let large = if large.len() == bytes.len() {
                        bytes
                    } else {
                        large.to_vec()
                    };
                    scratch.reordered.push((first, large));
                }
            } else {
                best.offer(writer);
            }
        }
    }
    normal
}

/// The frame of a candidate's raced tree. A continued tree's frame in a
/// lossy layer stands aside as a twin of the frame held (see
/// `LosslessSettings::hold_reorder`); any other competes on bytes.
fn offer_raced(
    settings: crate::lossless::LosslessSettings,
    continued: bool,
    frame: BitWriter,
    best: &mut SmallestFrame,
    scratch: &mut CoderScratch,
) {
    if !(continued && settings.lossy_layer) {
        best.offer(frame);
    } else if settings.hold_reorder
        && let Some(held) = best.get()
        && frame.bits_written() < held.bits_written()
    {
        scratch
            .reordered
            .push((frame_bytes(held.clone()), frame_bytes(frame)));
    }
}

/// A complete frame's bytes.
fn frame_bytes(mut writer: BitWriter) -> Vec<u8> {
    writer.zero_pad_to_byte();
    writer.into_bytes()
}

#[allow(clippy::too_many_arguments)]
fn learn_layout_candidates(
    frame: &CoreFrame<'_>,
    color: &mut ColorTransform<'_>,
    wp_params: WpParams,
    palette: Option<&GlobalPalette>,
    raced_palette: Option<&GlobalPalette>,
    layouts: LayoutPlan,
    best: &mut SmallestFrame,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> TreeOutcome {
    let effort = frame.effort;
    // 5b: which sources to learn, under which presets.
    let mut sources = SourcePlan::new(frame, wp_params, palette.is_some());
    // A bi-level palette carries the same repeats as the RGB planes: its
    // estimates rank right (two pages: the RGB frame written in vain, x2
    // the time).
    sources.keep_both = layouts.far && !palette.is_some_and(GlobalPalette::is_bilevel);
    // With no palette and a fixed preset and budget, the ranking cannot
    // change the final learn. A small single group is below the preset
    // search floor and already fits both budgets, even at the slow tiers.
    let rank_unneeded = palette.is_none()
        && matches!(frame.kind, ModularFrameKind::Regular)
        && !frame.settings.lossy_layer
        && ((!effort.tree_dense_sampling && !effort.tree_rank_deep())
            || (frame.grid.single_group()
                && frame.compaction.is_none()
                && source_values_of(frame.xsize, frame.ysize, frame.coded_chans)
                    < RANK_MIN_VALUES));
    if effort.tree_rank
        && !rank_unneeded
        && matches!(frame.settings.decoding_speed, crate::DecodingSpeed::Slow)
    {
        sources.rank(frame, color, palette, &layouts, pool, scratch);
    } else if matches!(frame.tree_search, TreeSearch::Vector)
        && let Some(palette) = palette
    {
        sources.rank_vector(frame, color, palette, layouts.rank_layout(), pool, scratch);
    }
    sources.keep_reusable_stages(
        &layouts,
        matches!(
            frame.settings.speed,
            crate::Speed::Medium | crate::Speed::MediumSlow
        ),
    );

    // 5c-5e: learn and write each source.
    let mut tournament = Tournament::new(layouts.all[0]);
    if sources.rgb {
        tournament.learn_rgb(frame, color, &mut sources, &layouts, best, pool, scratch);
    }
    if tournament.decisive {
        color.release_planes();
    }
    let large_palette = palette.is_some_and(GlobalPalette::is_large);
    let bits_before_palette = best.bits();
    if sources.palette
        && let Some(palette) = palette
    {
        tournament.learn_global_palette(
            frame,
            color,
            &mut sources,
            palette,
            raced_palette,
            &layouts,
            best,
            pool,
            scratch,
        );
    }
    if effort.palette_bands
        && sources.palette
        && frame.num_color == 3
        && let Some(palette) = palette
    {
        tournament.learn_banded_palette(
            frame, color, &sources, palette, &layouts, best, pool, scratch,
        );
    }
    // A global palette that already won leaves nothing for per-group ones,
    // and building them would scan the image for nothing.
    let global_palette_won = best.bits() != bits_before_palette;
    // A large palette is one more candidate: it does not stand in for the
    // per-group ones.
    if effort.tree_group_palette
        && frame.num_color == 3
        && frame.compaction.is_none()
        && (large_palette || !global_palette_won)
    {
        tournament.learn_group_palettes(frame, color, &sources, best, pool, scratch);
    }

    // Preserve the ordinary tournament's pruning and layout. Only try a
    // second order if the global palette already improved the written frame.
    if frame.settings.speed == crate::Speed::Medium
        && !frame.settings.lossy_layer
        && frame.num_color == 3
        && frame.alpha.is_none()
        && matches!(frame.kind, ModularFrameKind::Regular)
        && sources.palette
        && global_palette_won
        && let Some(other) = palette.and_then(GlobalPalette::chroma_order)
    {
        let arm = other.source(frame.xsize, frame.ysize);
        let write_cap = tournament.palette_final * CHROMA_ORDER_FINAL_MARGIN;
        if let Some((layout, cand, _)) = tournament.learn_palette_layouts(
            frame,
            &sources,
            &arm,
            &layouts.all,
            None,
            tournament.best_source_coarse * CHROMA_ORDER_COARSE_MARGIN,
            write_cap,
            pool,
            scratch,
        ) && cand.est_real <= write_cap
        {
            Tournament::offer_palette(frame, &sources, &arm, layout, &cand, best, pool, scratch);
        }
    }

    // Compare one more complete RGB frame after the original order race.
    if frame.settings.speed == crate::Speed::Medium
        && frame.num_color == 3
        && (!frame.settings.lossy_layer || frame.settings.hold_reorder)
        && frame.alpha.is_none()
        && matches!(frame.kind, ModularFrameKind::Regular)
        && sources.palette
        && global_palette_won
        && let Some(p) = palette
        && let Some(other) = (if frame.settings.lossy_layer {
            p.chroma_order()
        } else {
            p.hue_order()
        })
    {
        let arm = other.source(frame.xsize, frame.ysize);
        // The 32-leaf learn overprices ramps on particularly cheap frames.
        let cheap = tournament.palette_final < 0.25 * (frame.xsize * frame.ysize) as f64;
        let cap = if cheap { 2.0 } else { 1.10 };
        let write_cap = tournament.palette_final * 1.01;
        if let Some((layout, cand, _)) = tournament.learn_palette_layouts(
            frame,
            &sources,
            &arm,
            &layouts.all,
            None,
            tournament.best_source_coarse * cap,
            write_cap,
            pool,
            scratch,
        ) && cand.est_real <= write_cap
        {
            if frame.settings.lossy_layer {
                // The frame held now is the one the lossy mode races see.
                let mut twin = SmallestFrame::default();
                Tournament::offer_palette(
                    frame, &sources, &arm, layout, &cand, &mut twin, pool, scratch,
                );
                if let (Some(held), Some(twin)) = (best.get(), twin.writer)
                    && twin.bits_written() < held.bits_written()
                {
                    scratch
                        .reordered
                        .push((frame_bytes(held.clone()), frame_bytes(twin)));
                }
            } else {
                Tournament::offer_palette(
                    frame, &sources, &arm, layout, &cand, best, pool, scratch,
                );
            }
        }
    }

    TreeOutcome {
        layout: tournament.layout,
        wp_params: sources.wp_params,
        decisive: tournament.decisive,
        skip_alternatives: tournament.skip_alternatives,
    }
}

/// The ranks of a frame's levels are coded in place of the levels when their
/// coarse learn, palettes included, estimates at most this share of the
/// levels' own.
const LEVEL_COMPACTION_MARGIN: f64 = 0.995;

/// Frames whose levels the coarse learn prices under this many bits per
/// value are line art and screentone. Their trees code exact relations
/// between neighboring levels, which the ranks break and no estimate sees,
/// so they are held to `LEVEL_COMPACTION_LINE_ART_MARGIN`; photographs and
/// scans from 1.79 bits up all follow their estimate.
const LEVEL_COMPACTION_LINE_ART_BITS_PER_VALUE: f64 = 1.6;

/// The share of the levels' estimate a line-art frame's ranks must stay
/// under, on the coarse learn and on the transform ranking's gradient cost
/// both.
const LEVEL_COMPACTION_LINE_ART_MARGIN: f64 = 0.96;

/// A gray frame of more levels than this tries its ranks before a palette.
const GRAY_PALETTE_MAX_LEVELS: usize = 256;

/// So does one of fewer levels whose palette could only keep the order of
/// their values (`build_global_palettes`), unless this share of its samples
/// repeats the one to the left.
const GRAY_LINE_ART_MIN_RUN_SHARE: f64 = 0.3;

/// Sample budget of the two coarse learns that decide it.
const LEVEL_COMPACTION_SAMPLING: (usize, usize) = (1 << 17, 1 << 17);

/// The learned-tree frame of the ranks of `frame`'s levels (`compaction`)
/// with its decisive flag, when one coarse learn of the ranks beats one of
/// the levels, each under its own color transform. Steps 3 to 5 then run
/// on the ranks.
fn encode_level_compacted(
    frame: &CoreFrame<'_>,
    compaction: &LevelCompaction,
    color: &mut ColorTransform<'_>,
    wp_params: WpParams,
    layouts: &LayoutPlan,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> Option<(BitWriter, bool)> {
    let coarse = |source: &MaSource<'_>, scratch: &mut CoderScratch| {
        learn_ma_candidate(
            source,
            frame.xsize,
            frame.ysize,
            layouts.rank_layout(),
            frame.min_symbol,
            wp_params,
            frame.use_wp,
            LearnMode::RankOnly,
            LEVEL_COMPACTION_SAMPLING,
            pool,
            scratch,
        )
        .map(|stage| rank_bits(&stage))
    };
    let levels = {
        let rct_type = color.rct_type;
        let planes = color.planes(pool, scratch);
        coarse(&frame.rgb_source(planes, rct_type), scratch)?
    };
    let values = source_values_of(frame.xsize, frame.ysize, frame.coded_chans);
    let ranked = frame.level_compacted(compaction);
    let mut ranked_color = ColorTransform::rank(&ranked, pool, scratch);
    let ranks = {
        let rct_type = ranked_color.rct_type;
        let planes = ranked_color.planes(pool, scratch);
        coarse(&ranked.rgb_source(planes, rct_type), scratch)?
    };
    let palette_bits = compaction.palette_bits();
    if levels < LEVEL_COMPACTION_LINE_ART_BITS_PER_VALUE * values as f64 {
        let margin = LEVEL_COMPACTION_LINE_ART_MARGIN;
        if ranks + palette_bits > levels * margin {
            return None;
        }
        let levels = color.gradient_bits(frame, scratch);
        let ranks = ranked_color.gradient_bits(&ranked, scratch);
        if ranks + palette_bits > levels * margin {
            return None;
        }
    } else if ranks + palette_bits > levels * LEVEL_COMPACTION_MARGIN {
        return None;
    }
    let ranked_wp = ranked.choose_wp_params(ranked_color.rct_type, pool, scratch);
    let mut best = SmallestFrame::default();
    let trees = learn_tree_candidates(
        &ranked,
        &mut ranked_color,
        ranked_wp,
        &mut best,
        pool,
        scratch,
    );
    best.writer.map(|written| (written, trees.decisive))
}

/// In the palette order race, an order whose complete estimate under the
/// first layout trails the other order's by more than this is neither
/// learned further nor written. The estimate ratio of two orders follows
/// their coded ratio within 3 % on frames above
/// [`ORDER_RACE_BOTH_MAX_BITS`] (34 raced frames of 134 graphics, photos
/// and screenshots).
const ORDER_RACE_MARGIN: f64 = 1.02;

/// A packed index image of more than four colors is learned past its first
/// stage only while that stage's estimate stays within this of the plain
/// index image's. The packed form wins about one such frame in six, and the
/// frames it wins start at or below the plain estimate with few exceptions.
const PACKED_COARSE_MARGIN: f64 = 1.1;
const ORDER_RACE_BOTH_MAX_BITS: f64 = 65536.0;

/// A large palette's frame at most this share of the RGB frame's bits ends
/// the per-group palettes' race by its coarse learn.
const LARGE_PALETTE_CLEAR_LEAD: f64 = 0.92;

/// The co-occurrence-ordered per-group palettes replace the color-sorted
/// ones only when their first-stage estimate leads by this factor.
const ORDERED_GROUP_PALETTE_MARGIN: f64 = 0.97;

/// A per-group-palette frame wins while within 1 % of the smallest other
/// frame: its groups decode one index plane where the others decode every
/// color plane. A 6.7 MP screenshot whose palette frame trailed by 0.56 %
/// decodes at 13.4 MP/s on one thread with it and 4.9 without, for 0.27 % of
/// the file; of 49 screenshots, composites, illustrations and comics that is
/// the only file the credit changes. A wider credit buys less: at 4 % a
/// second file changes, 0.88 % larger for 9 % of decode speed.
const GROUP_PALETTE_CREDIT: f64 = 0.99;

/// The credit when the RGB source's final learns went dense without the
/// Weighted Predictor (`SourcePlan::rgb_dense_no_wp`) and nearly every group
/// has a palette (`GROUP_PALETTE_DENSE_COVERAGE`). The denser tree shrinks
/// the RGB frame more than the per-group-palette one: two UI screenshots
/// whose palette frames then trail by 1.1 % and 4.1 % decode 1.9-2.5 times
/// faster with them.
const GROUP_PALETTE_DENSE_CREDIT: f64 = 0.96;

/// Share of the frame's pixels in palettised groups that earns
/// `GROUP_PALETTE_DENSE_CREDIT`. Those screenshots are at 99 % and 100 %; a
/// web page at 93 % decodes 5 % slower from its palette frame, not faster.
const GROUP_PALETTE_DENSE_COVERAGE: f64 = 0.98;

/// Groups a frame keeps under its large layout. One modular group decodes
/// on one thread, so an image under ~4 MP in 1024-px groups decodes on one
/// to four. With 512-px groups there (256-px at Kodak size) djxl decodes
/// 2.5-3.8x faster on eight threads; 63 images cost +0.17% (Kodak), +0.10%
/// (screens), +0.02% (art), +0.05% (2-3 MP photos), inside the learner's
/// per-image noise except on Kodak, and encode 1-8% faster. Larger images
/// already have the groups and are untouched.
const PARALLEL_MIN_GROUPS: usize = 6;

/// Frames up to this size skip `PARALLEL_MIN_GROUPS` under
/// `layout_small_large_groups`. Kodak in one group codes 0.32 % smaller and
/// eight 1 MP photo crops in two 0.13 %, both encoding 3-4 % faster; djxl
/// decodes Kodak at the same 4.8 MP/s on one thread and at 4.9 instead of 18
/// on eight (80 ms an image for 22). Eight 2.8 MP photos gain 0.04 %.
const SMALL_FRAME_MAX_PIXELS: usize = 1 << 20;

/// Share of luma samples equal to their left neighbor below which a dense RGB
/// source is a camera photo for `SourcePlan::rgb_settings`. Photos measure
/// 0.05-0.20 (one Kodak image 0.26) and code 0.05 % smaller with Slow's
/// stream tools; dense screenshots measure 0.25-0.65 and lose 0.6-1.6 %.
const PHOTO_STREAMS_MAX_RUN_SHARE: f64 = 0.2;

/// The group layouts the learns try.
///
/// With every decoding tool available, Slow lossless runs the first learning
/// stage (sampling plus a 32-leaf tree) under both the large and 256-pixel
/// groups, one layout at a time so a single sample set is alive. Everything
/// else keeps the codestream default.
/// Sample budget of a Medium frame of `photo_mid_groups` without a palette:
/// twice the lite one. A photo pays for it with its larger groups; the
/// other 206 such frames code 0.74 % smaller for 3 % more time (195
/// smaller, three larger, the worst +1.5 %).
const PHOTO_MID_SAMPLING: (usize, usize) = (1 << 20, 1 << 20);

/// Largest share of pixels equal to their left neighbor, in all three
/// channels, for a frame to count as a photo. Of 295 frames without a
/// palette, the 89 below it changed by -1.1 % to +0.14 % under 512-px
/// groups and the 206 above by -18 % to +7 %; racing those on bytes costs
/// x1.7 for 0.64 %.
const PHOTO_MAX_LEFT_REPEAT_SHARE: f64 = 0.2;

/// A photo among `photo_mid_groups` frames. It learns under 512-px groups
/// from twice the samples, with no race: the larger groups save the encoder
/// what the samples cost. 73 photos code 0.43 % smaller at the same encode
/// time (38 smaller, one larger by 0.04 %).
fn photo_direct(frame: &CoreFrame<'_>) -> bool {
    photo_mid_groups(frame) && pixel_left_repeat_share(frame) < PHOTO_MAX_LEFT_REPEAT_SHARE
}

/// Share of pixels whose three channels all equal the left neighbor's,
/// over every third row.
fn pixel_left_repeat_share(frame: &CoreFrame<'_>) -> f64 {
    let xsize = frame.xsize;
    if xsize < 2 {
        return 0.0;
    }
    let planes: [&[i32]; 3] = std::array::from_fn(|c| frame.ycocg.plane_data(c));
    let (mut equal, mut total) = (0usize, 0usize);
    for y in (0..frame.ysize).step_by(3) {
        let rows = planes.map(|plane| &plane[y * xsize..][..xsize]);
        equal += (1..xsize)
            .filter(|&x| rows.iter().all(|row| row[x] == row[x - 1]))
            .count();
        total += xsize - 1;
    }
    equal as f64 / total.max(1) as f64
}

/// A Medium or MediumSlow 8-bit RGB or RGBA lossless frame of four 512-px
/// groups or more, which keep a decoder's threads busy. MediumSlow already
/// samples more than `PHOTO_MID_SAMPLING`: its photos take the groups alone,
/// 0.14 % smaller over 142 images and 6 % faster (75 smaller, seven larger
/// by 0.22 % at most). With alpha, 626 images code 0.55 %
/// smaller at the same time (261 smaller, four larger, the worst +1.6 %);
/// gray photos gain 0.29 % for 21 % more time and stay out.
fn photo_mid_groups(frame: &CoreFrame<'_>) -> bool {
    matches!(
        frame.settings.speed,
        crate::Speed::Medium | crate::Speed::MediumSlow
    )
        && frame.plain_lossless()
        && frame.compare_tree_candidates
        && matches!(frame.settings.decoding_speed, crate::DecodingSpeed::Slow)
        && frame.settings.num_color == 3
        && frame.settings.max_bits <= 8
        && frame.settings.upsampling == 1
        && !frame.settings.progressive
        && frame.xsize.div_ceil(512) * frame.ysize.div_ceil(512) >= 4
}

struct LayoutPlan {
    /// Every candidate layout; the ranking learns run under the first.
    all: Vec<GroupLayout>,
    /// How many of them the RGB source learns.
    rgb_count: usize,
    /// The first layout was taken for content repeating past a 256-px
    /// group (`far_repeat_layout`).
    far: bool,
}

impl LayoutPlan {
    fn new(frame: &CoreFrame<'_>) -> Self {
        let dual = frame.compare_tree_candidates
            && frame.effort.tree_dual_layout
            && matches!(frame.settings.decoding_speed, crate::DecodingSpeed::Slow)
            // An image inside one 256-px group learns the same thing under
            // both layouts.
            && (frame.xsize > GroupLayout::DEFAULT.dim() || frame.ysize > GroupLayout::DEFAULT.dim());
        // The largest groups that still leave the decoder
        // `PARALLEL_MIN_GROUPS` of them to run on its threads.
        let large = (GroupLayout::DEFAULT.shift..=GroupLayout::LARGE.shift)
            .rev()
            .map(|shift| GroupLayout {
                shift,
                ..GroupLayout::DEFAULT
            })
            .find(|layout| {
                frame.xsize.div_ceil(layout.dim()) * frame.ysize.div_ceil(layout.dim())
                    >= PARALLEL_MIN_GROUPS
            })
            .filter(|_| {
                !(frame.effort.layout_small_large_groups()
                    && frame.plain_lossless()
                    && frame.xsize * frame.ysize <= SMALL_FRAME_MAX_PIXELS)
            })
            // A frame too small for that many 256-px groups (0.4 MP, or a
            // cropped region frame) decodes in no time: it keeps the density.
            .unwrap_or(GroupLayout::LARGE);
        // Content repeating past a 256-px group's reach takes the layout
        // that brings it within LZ77's.
        let far = frame
            .effort
            .far_repeat_layout
            .then(|| {
                far_repeat_layout(
                    frame.ycocg,
                    frame.settings.num_color,
                    frame.alpha.filter(|_| frame.alpha_constant.is_none()),
                )
            })
            .flatten();
        let all: Vec<GroupLayout> = if let Some(layout) = far {
            if dual {
                vec![layout, GroupLayout::DEFAULT]
            } else {
                vec![layout]
            }
        } else if dual && large != GroupLayout::DEFAULT {
            vec![large, GroupLayout::DEFAULT]
        } else {
            vec![GroupLayout::DEFAULT]
        }
        .into_iter()
        .map(|layout| layout.with_upsampling(frame.settings.upsampling))
        .collect();
        // RGB sources of more than a megapixel-channel learn the large
        // layout only: the 256 layout's first stage costs a sampling pass and
        // its full learn doubles the frame's learning time.
        let rgb_count = if dual
            && source_values_of(frame.xsize, frame.ysize, frame.coded_chans)
                > RGB_SINGLE_LAYOUT_MIN_VALUES
        {
            1
        } else {
            all.len()
        };
        Self {
            all,
            rgb_count,
            far: far.is_some(),
        }
    }

    /// A Medium photo trades the 256-px groups for 512-px ones (see
    /// `photo_direct`).
    fn for_photo(&self, _frame: &CoreFrame<'_>, photo: bool) -> Self {
        let mut plan = Self {
            all: self.all.clone(),
            rgb_count: self.rgb_count,
            far: self.far,
        };
        if photo
            && !self.far
            && self.all == [GroupLayout::DEFAULT]
        {
            plan.all = vec![GroupLayout {
                shift: 2,
                ..GroupLayout::DEFAULT
            }];
            plan.rgb_count = 1;
        }
        plan
    }

    fn rank_layout(&self) -> GroupLayout {
        self.all[0]
    }

    fn rgb(&self) -> &[GroupLayout] {
        &self.all[..self.rgb_count]
    }
}

/// Pixels in the row windows of [`far_repeat_layout`].
const REPEAT_WINDOW: usize = 16;
/// One window in 32 (by five bits of its hash) is looked up.
const REPEAT_ANCHOR_MASK: u64 = 31;
/// Busy anchors (a quarter of the window's pixels differ from their left
/// neighbor) whose copy only bigger groups bring within LZ77's reach, as a
/// share of all busy anchors, that switch the layout.
const FAR_REPEAT_MIN_SHARE: f64 = 0.25;
/// The smallest layout keeping this share of the largest one's gain wins.
const FAR_REPEAT_KEEP: f64 = 0.9;

/// The group layout for a frame whose content repeats exactly at distances
/// a 256-px group cannot reach and a 512 or 1024 px one can (a tiled dither
/// or texture with a 256-px period, a pattern repeated across a wide
/// banner).
///
/// Anchored 16-px row windows (one in 32, by hash, so copies at any offset
/// share their anchors) are kept per group of each layout; a busy anchor
/// already seen in its group is reachable there.
fn far_repeat_layout(
    ycocg: &crate::image::Image3Si,
    colors: usize,
    alpha: Option<&crate::encode_image::AlphaPlane>,
) -> Option<GroupLayout> {
    const ROW_MUL: u64 = 0x9e37_79b9_7f4a_7c15;
    let (w, h) = (ycocg.xsize(), ycocg.ysize());
    let small = GroupLayout::DEFAULT;
    if w < REPEAT_WINDOW || (w <= small.dim() && h <= small.dim()) {
        return None;
    }
    let row_out = (0..REPEAT_WINDOW).fold(1u64, |acc, _| acc.wrapping_mul(ROW_MUL));
    let shifts = small.shift..=GroupLayout::LARGE.shift;
    let mut seen: std::collections::HashSet<
        u64,
        std::hash::BuildHasherDefault<crate::patches::ContentHasher>,
    > = Default::default();
    let mut reach = [0usize; 4];
    let mut busy = 0usize;
    let mut keys = vec![0u64; w];
    let colors = colors.min(3);
    for y in 0..h {
        for (x, k) in keys.iter_mut().enumerate() {
            *k = (alpha.map_or(0, |a| a.get_i32(y * w + x)) as u32 as u64).rotate_left(48);
        }
        for c in 0..colors {
            for (k, &v) in keys.iter_mut().zip(ycocg.plane_row(c, y)) {
                *k ^= (v as u32 as u64).rotate_left(16 * c as u32);
            }
        }
        for k in &mut keys {
            *k = (*k ^ (*k >> 29)).wrapping_mul(0xff51_afd7_ed55_8ccd) | 1;
        }
        let mut rh = 0u64;
        let mut changes = 0usize;
        for x in 0..w {
            rh = rh.wrapping_mul(ROW_MUL).wrapping_add(keys[x]);
            if x > 0 && keys[x] != keys[x - 1] {
                changes += 1;
            }
            if x >= REPEAT_WINDOW {
                rh = rh.wrapping_sub(keys[x - REPEAT_WINDOW].wrapping_mul(row_out));
                let first = x + 1 - REPEAT_WINDOW;
                if keys[first] != keys[first - 1] {
                    changes -= 1;
                }
            }
            if x + 1 < REPEAT_WINDOW
                || (rh >> 40) & REPEAT_ANCHOR_MASK != 0
                || changes < REPEAT_WINDOW / 4
            {
                continue;
            }
            busy += 1;
            let x0 = x + 1 - REPEAT_WINDOW;
            for shift in shifts.clone() {
                let dim = 128usize << shift;
                let group = ((y / dim) * w.div_ceil(dim) + x0 / dim) as u64;
                let key = rh ^ (group << 2 | u64::from(shift)).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
                if !seen.insert(key) {
                    reach[shift as usize] += 1;
                }
            }
        }
    }
    if busy == 0 {
        return None;
    }
    let gain =
        |shift: u32| (reach[shift as usize] - reach[small.shift as usize]) as f64 / busy as f64;
    let best = gain(GroupLayout::LARGE.shift);
    if best < FAR_REPEAT_MIN_SHARE {
        return None;
    }
    let shift = (small.shift + 1..=GroupLayout::LARGE.shift)
        .find(|&s| gain(s) >= FAR_REPEAT_KEEP * best)?;
    Some(GroupLayout { shift, ..small })
}

/// Which sources the tournament learns, and how.
struct SourcePlan {
    /// Learn a tree over the RGB planes.
    rgb: bool,
    /// Learn one over the global palette's index image.
    palette: bool,
    /// The RGB source's WP preset (also the per-group, v1 and flat ones').
    wp_params: WpParams,
    /// The palette source's WP preset.
    palette_wp: WpParams,
    /// The ranking learns' sample budget.
    rank_sampling: (usize, usize),
    /// The final learns' sample budget: the ranking's, or dense for an RGB
    /// source costing many bits per value.
    final_sampling: (usize, usize),
    /// The RGB source's final learns (the per-group palettes' too) take the
    /// dense budget without the Weighted Predictor (`dense_no_wp_final`).
    rgb_dense_no_wp: bool,
    /// The same for the palette source.
    palette_dense_no_wp: bool,
    /// The RGB source's final learns take the dense budget and keep the
    /// Weighted Predictor: a gray frame that could spare it.
    rgb_dense_wp: bool,
    /// The same for the palette source.
    palette_dense_wp: bool,
    /// Ranking stages eligible to start the final learns.
    rgb_stage: Option<CoarseLearn>,
    palette_stage: Option<CoarseLearn>,
    /// The RGB source is dense under `tree_photo_plan`: its first-stage
    /// estimate costs `DENSE_FINAL_MIN_BITS_PER_VALUE` or more.
    photo: bool,
    /// Such a source writes its streams with Slow's tools: its luma repeats
    /// the left neighbor on less than `PHOTO_STREAMS_MAX_RUN_SHARE` of it.
    photo_streams: bool,
    /// `MaSource::leaf_cap` of the RGB source's final learn.
    rgb_leaf_cap: usize,
    /// Both sources are learned and written whatever the estimates say: on
    /// a frame repeating past a 256-px group LZ77 carries the bytes, and
    /// the estimates do not see it (a dithered RGBA gradient: the palette
    /// ranked ahead and came out 1.45x the RGB frame).
    keep_both: bool,
}

impl SourcePlan {
    fn new(frame: &CoreFrame<'_>, wp_params: WpParams, has_palette: bool) -> Self {
        let sampling = if frame.effort.tree_full_sampling {
            MA_FULL_SAMPLING
        } else if !has_palette && photo_mid_groups(frame) {
            PHOTO_MID_SAMPLING
        } else {
            MA_LITE_SAMPLING
        };
        // A lossy encode's layer frame learns its final trees from the full
        // budget; its sources are still ranked at the tier's.
        let final_sampling = if frame.settings.lossy_layer && frame.effort.layer_full_final_sampling
        {
            MA_FULL_SAMPLING
        } else {
            sampling
        };
        Self {
            rgb: true,
            palette: has_palette,
            wp_params,
            palette_wp: wp_params,
            rank_sampling: sampling,
            final_sampling,
            rgb_dense_no_wp: false,
            palette_dense_no_wp: false,
            rgb_dense_wp: false,
            palette_dense_wp: false,
            rgb_stage: None,
            palette_stage: None,
            photo: false,
            photo_streams: false,
            rgb_leaf_cap: MA_MAX_LEAVES,
            keep_both: false,
        }
    }

    /// The RGB source learns under the larger leaf budget.
    fn large_photo(&self) -> bool {
        self.rgb_leaf_cap > MA_MAX_LEAVES
    }

    /// The tier whose tools learn the RGB source, with or without per-group
    /// palettes. Under the larger leaf budget that is Slow: ExtraSlow's
    /// wider side predictors take 46 % of its extra encode on eight Kodak
    /// images for 0.04 % and change four 2.8 MP photos by 0.01 %. Smaller
    /// sources keep them: two dense drawings code 0.8 % and 1.2 % smaller.
    fn rgb_learn_speed(&self, frame: &CoreFrame<'_>) -> crate::Speed {
        if self.large_photo() {
            crate::Speed::Slow
        } else {
            frame.settings.speed
        }
    }

    /// The settings that write it. A dense source's streams keep Slow's
    /// tools: on eight Kodak images ExtraSlow's entropy search of the LZ77
    /// streams takes 13 % of its extra encode for 0.02 % and its priced
    /// parses 5 % for no byte.
    fn rgb_settings(&self, frame: &CoreFrame<'_>) -> crate::lossless::LosslessSettings {
        let speed = if self.photo_streams {
            crate::Speed::Slow
        } else {
            frame.settings.speed
        };
        crate::lossless::LosslessSettings {
            speed,
            ..frame.settings
        }
    }

    fn dense_no_wp(&self, palette: bool) -> bool {
        if palette {
            self.palette_dense_no_wp
        } else {
            self.rgb_dense_no_wp
        }
    }

    /// The sample budget of a source's final learns.
    fn final_budget(&self, palette: bool) -> (usize, usize) {
        let dense_wp = if palette {
            self.palette_dense_wp
        } else {
            self.rgb_dense_wp
        };
        if self.dense_no_wp(palette) || dense_wp {
            MA_DENSE_SAMPLING
        } else {
            self.final_sampling
        }
    }

    /// Whether a source's final learns may use the Weighted Predictor.
    fn final_wp(&self, frame: &CoreFrame<'_>, palette: bool) -> bool {
        frame.use_wp && !self.dense_no_wp(palette)
    }

    /// Vector frames use the same preset and RCT for the ranking and final
    /// learn. Skip a clearly trailing RGB tree and deepen the palette's
    /// first stage directly, with both complete encodes still racing close
    /// scores. The ranking's reduced leaf budget differs on small probes.
    fn rank_vector(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        palette: &GlobalPalette,
        layout: GroupLayout,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        let sample = |source: &MaSource<'_>, scratch: &mut CoderScratch| {
            learn_ma_candidate(
                source,
                frame.xsize,
                frame.ysize,
                layout,
                frame.min_symbol,
                self.wp_params,
                frame.use_wp,
                LearnMode::RankAndKeep,
                self.rank_sampling,
                pool,
                scratch,
            )
        };
        let palette = palette.source(frame.xsize, frame.ysize);
        if palette.total_values() <= MA_COARSE_TARGET_SAMPLES {
            return;
        }
        let Some(palette_stage) = sample(&palette, scratch)
            .filter(|stage| stage.samples.len() > MA_COARSE_TARGET_SAMPLES)
        else {
            return;
        };
        let rct_type = color.rct_type;
        let planes = color.planes(pool, scratch);
        let rgb = frame.rgb_source(planes, rct_type);
        if let Some(rgb_stage) = sample(&rgb, scratch) {
            if palette_stage.candidate.est_real
                <= VECTOR_PALETTE_MAX_SHARE * rgb_stage.candidate.est_real
            {
                self.rgb = false;
            } else if rgb_stage.samples.len() > MA_COARSE_TARGET_SAMPLES {
                self.rgb_stage = Some(rgb_stage);
            }
        }
        self.palette_stage = Some(palette_stage);
    }

    /// Ranks the sources by one coarse learn each under the current preset,
    /// then ranks the WP presets of each surviving source.
    fn rank(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        palette: Option<&GlobalPalette>,
        layouts: &LayoutPlan,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        let (xsize, ysize) = (frame.xsize, frame.ysize);
        let effort = frame.effort;
        let rank_layout = layouts.rank_layout();
        let header_bits = |params: WpParams| frame.wp_header_bits(params);
        let rank_presets_deep = effort.tree_rank_deep();
        // An ink frame is a palette image by construction: its color planes
        // hold one value per ink, so only the palette source is learned. A
        // two-color palette also stands alone: the RGB source never came
        // within the margin of it on 86 bi-level pages.
        let palette_only = (matches!(frame.kind, ModularFrameKind::XybBlend { .. })
            && palette.is_some())
            || palette.is_some_and(GlobalPalette::is_bilevel);
        let rank_sampling = self.rank_sampling;
        let coarse = |pool: &ThreadPool,
                      source: &MaSource<'_>,
                      wp_params: WpParams,
                      scratch: &mut CoderScratch| {
            let mode = if rank_presets_deep || !effort.tree_fresh_final_samples {
                LearnMode::RankAndKeep
            } else if palette.is_none() {
                // One source can keep its full-resolution rows without
                // overlapping the other source's sampling pass.
                LearnMode::RankKeepStrideOne
            } else {
                LearnMode::RankOnly
            };
            learn_ma_candidate(
                source,
                xsize,
                ysize,
                rank_layout,
                frame.min_symbol,
                wp_params,
                frame.use_wp,
                mode,
                rank_sampling,
                pool,
                scratch,
            )
        };

        let photo = |stage: &CoarseLearn| {
            stage.candidate.est_real
                >= DENSE_FINAL_MIN_BITS_PER_VALUE
                    * source_values_of(xsize, ysize, frame.coded_chans) as f64
        };
        let spare_wp = |source: &MaSource<'_>, wp_params: WpParams, scratch: &mut CoderScratch| {
            if !(effort.tree_dense_sampling && frame.use_wp) {
                return None;
            }
            dense_no_wp_final(
                source,
                xsize,
                ysize,
                frame.min_symbol,
                wp_params,
                rank_layout,
                rank_sampling,
                pool,
                scratch,
            )
        };

        // One coarse learn per source decides which are learned in full.
        let wp_params = self.wp_params;
        let mut rgb_spare_wp = None;
        let mut early_palette = None;
        let mut rgb_stage = if palette_only {
            None
        } else {
            let rct_type = color.rct_type;
            let planes = color.planes(pool, scratch);
            let source = frame.rgb_source(planes, rct_type);
            // Small atlases can rank the color and index planes concurrently.
            // Give each worker a whole tree, avoiding nested node dispatches.
            let stage = if let Some(palette) = palette
                && matches!(
                    frame.kind,
                    ModularFrameKind::XybReferenceOnly { fine: false, .. }
                )
                && xsize * ysize <= OrderRace::PARALLEL_MAX_PIXELS
                && pool.num_threads() > 1
            {
                let serial = ThreadPool::new_lossless(1);
                let index = palette.source(xsize, ysize);
                let mut stages = pool.steal_map(scratch, 2, |i, scratch| {
                    coarse(
                        &serial,
                        if i == 0 { &source } else { &index },
                        wp_params,
                        scratch,
                    )
                });
                early_palette = stages.pop();
                stages.pop().unwrap()
            } else {
                coarse(pool, &source, wp_params, scratch)
            };
            if stage.as_ref().is_some_and(|stage| !photo(stage)) {
                rgb_spare_wp = spare_wp(&source, wp_params, scratch);
            }
            stage
        };
        let dense = effort.tree_dense_sampling && rgb_stage.as_ref().is_some_and(photo);
        let coarse_of = |stage: &Option<CoarseLearn>| {
            stage.as_ref().map_or(f64::INFINITY, |s| {
                s.candidate.est_real + header_bits(wp_params)
            })
        };
        let mut palette_spare_wp = None;
        // A two-color palette is learned whatever its coarse learn says:
        // nothing ranks against it, and without the preset ranking nothing
        // starts from that learn either (26 pages byte-identical, 5 % of
        // their encode).
        let unranked = !rank_presets_deep && palette.is_some_and(GlobalPalette::is_bilevel);
        let rgb_coarse = coarse_of(&rgb_stage);
        let mut palette_stage = palette.filter(|_| !unranked).and_then(|p| {
            let source = p.source(xsize, ysize);
            let stage =
                early_palette.unwrap_or_else(|| coarse(pool, &source, wp_params, scratch))?;
            // A tentative palette goes no further without a lead.
            let lead = rgb_coarse * TENTATIVE_PALETTE_COARSE_LEAD;
            if p.is_tentative() && stage.candidate.est_real + header_bits(wp_params) > lead {
                return None;
            }
            // A two-color index keeps the predictor and the regular budget:
            // dense without it, 10 of 26 bi-level pages coded 0.4-5.3 %
            // larger and a scanned manga page 0.3 % smaller at 1.5 times
            // its encode.
            if !dense && !p.is_bilevel() {
                palette_spare_wp = spare_wp(&source, wp_params, scratch);
            }
            Some(stage)
        });
        let palette_coarse = coarse_of(&palette_stage);
        if dense {
            self.final_sampling = MA_DENSE_SAMPLING;
            if effort.tree_photo_plan() && !palette_only && frame.plain_lossless() {
                self.photo = true;
                self.photo_streams = frame.left_repeat_share() < PHOTO_STREAMS_MAX_RUN_SHARE;
                self.rgb_leaf_cap = photo_leaf_cap(xsize * ysize);
                if self.rgb_leaf_cap > MA_MAX_LEAVES {
                    self.final_sampling = MA_PHOTO_SAMPLING;
                }
            }
        }
        // A source under the larger leaf budget ranks one preset: eight
        // 2.8 MP photos lose 0.01 % to the deep ranking for 11 % of Slow's
        // encode and three of 16-24 MP change by nothing for 14 % (24 Kodak
        // images, below that budget, gain 0.08 % for 19 %).
        let rank_presets_deep = rank_presets_deep && !self.large_photo();
        // A source that needs the predictor keeps it for the other one too.
        if rgb_spare_wp != Some(false) && palette_spare_wp != Some(false) {
            // A gray frame takes the dense budget and keeps the predictor:
            // the lite pair rated it spare (1.00-1.04) on halftone pages
            // whose frames came out up to 8.6 % larger without it (a scanned
            // manga cover, Slow above Medium). The regular budget is no way
            // out there: its stride-5 samples met the cover's screen at one
            // phase, and that tree estimated 13 % under its frame.
            let (rgb, palette) = if frame.gray {
                (&mut self.rgb_dense_wp, &mut self.palette_dense_wp)
            } else {
                (&mut self.rgb_dense_no_wp, &mut self.palette_dense_no_wp)
            };
            *rgb = rgb_spare_wp == Some(true);
            *palette = palette_spare_wp == Some(true);
        }
        let large_palette = palette.is_some_and(GlobalPalette::is_large);
        // At `Slow` the RGB candidate stays in further behind the palette
        // (`RGB_COARSE_MARGIN`). Below it the wider margin changed one image
        // of 136 and cost five others 2.8 times their encode.
        let rgb_margin = if frame.settings.speed >= crate::Speed::Slow {
            palette::RGB_COARSE_MARGIN
        } else {
            PALETTE_COARSE_MARGIN
        };
        self.rgb = self.keep_both
            || large_palette
            || (!unranked && rgb_coarse <= palette_coarse * rgb_margin);
        // A gray plane's levels well ahead are learned alone
        // (`LEVELS_ALONE_COARSE_LEAD`).
        if !self.keep_both
            && palette.is_some_and(|p| p.is_value_order() && !p.is_tentative())
            && palette_coarse <= rgb_coarse * LEVELS_ALONE_COARSE_LEAD
        {
            self.rgb = false;
        }
        let palette_margin = if large_palette {
            LARGE_PALETTE_COARSE_MARGIN
        } else {
            PALETTE_COARSE_MARGIN
        };
        // The index plane's own estimate is a second opinion at `Slow`: a
        // palette it places ahead of the RGB tree stays in while the coarse
        // learn has it within the wider margin. A doodle of 1914 colors
        // ranked 1.12 at the coarse learn and 0.88 by the index estimate,
        // and its palette frame wrote 6.6 % smaller.
        let index_leads = !large_palette
            && rgb_margin > PALETTE_COARSE_MARGIN
            && palette
                .and_then(GlobalPalette::index_bits)
                .is_some_and(|bits| bits <= rgb_coarse)
            && palette_coarse <= rgb_coarse * rgb_margin;
        self.palette = unranked
            || (palette_stage.is_some()
                && (self.keep_both
                    || index_leads
                    || palette_coarse <= rgb_coarse * palette_margin));

        // Palette indices have rare, nearly deterministic transitions. A
        // subsampled tree misses them even when the ranking is decisive.
        // Keep the cheap ranking and use the denser final learn only on
        // substantial index streams that fit the budget.
        if self.palette
            && frame.settings.speed == crate::Speed::Medium
            && matches!(frame.kind, ModularFrameKind::Regular)
            && frame.alpha.is_none()
            && !frame.settings.near_lossless
            && frame.settings.max_bits <= 8
            && xsize * ysize <= MEDIUM_INDEX_MAX_PIXELS
            && palette.is_some_and(|p| !p.is_bilevel())
            && palette_coarse >= MEDIUM_INDEX_MIN_BITS
        {
            self.palette_dense_wp = true;
        }

        // Small images stop here: the preset ranking costs more than it finds.
        let rank_more = source_values_of(xsize, ysize, frame.coded_chans) >= RANK_MIN_VALUES;
        if self.rgb && rank_more {
            // The RGB source's WP presets.
            let (_, _, params, stage) = {
                let rct_type = color.rct_type;
                let planes = color.planes(pool, scratch);
                let source = frame.rgb_source(planes, rct_type);
                rank_presets(
                    &source,
                    xsize,
                    ysize,
                    frame.min_symbol,
                    frame.use_wp,
                    if palette_only {
                        coarse(pool, &source, self.wp_params, scratch)
                    } else {
                        rgb_stage.take()
                    },
                    self.wp_params,
                    &header_bits,
                    rank_presets_deep,
                    rank_layout,
                    self.rank_sampling,
                    true,
                    pool,
                    scratch,
                )
            };
            // The estimator's first transform stands. Scoring its runner-up
            // with a ranking learn changed 12 of 74 photos, six each way
            // (Kodak +0.11%, the rest -0.03%), for 5-7% of the encode: a
            // 32-leaf tree favors transforms that decorrelate more and then
            // gain less from depth, and no estimate margin told its wins
            // from its losses.
            self.wp_params = params;
            rgb_stage = stage;
        }
        if self.rgb {
            // The RGB stage was learned under the winning preset. Even a
            // compact trial can supply the coarse tree for the final learn.
            self.rgb_stage = rgb_stage;
        }
        if self.palette
            && rank_more
            && rank_presets_deep
            && let Some(p) = palette
        {
            // The first palette stage predates the RGB preset search, so
            // its rows may not match the starting preset passed here.
            let (_, _, params, _) = rank_presets(
                &p.source(xsize, ysize),
                xsize,
                ysize,
                frame.min_symbol,
                frame.use_wp,
                palette_stage.take(),
                self.wp_params,
                &header_bits,
                true,
                rank_layout,
                self.rank_sampling,
                false,
                pool,
                scratch,
            );
            self.palette_wp = params;
        }
        if !rank_presets_deep {
            self.palette_stage = palette_stage;
        }
    }

    /// Drops the ranking stages the final learns cannot start from. A stage
    /// stands in for a final learn's first stage when both sampled the same
    /// source under the same layout, WP mode and sampling stride. A direct
    /// full-sample best-first learn can stand in for the complete tree when
    /// it exhausted its splits before the ranking cap.
    fn keep_reusable_stages(&mut self, layouts: &LayoutPlan, reuse_complete: bool) {
        let rank_sampling = self.rank_sampling;
        let reusable = |stage: Option<CoarseLearn>, final_layout: GroupLayout, budget| {
            stage.filter(|stage| {
                final_layout == layouts.rank_layout()
                    && (budget == rank_sampling
                        || (budget == MA_DENSE_SAMPLING && stage.stride == 1))
                    // Above the coarse target both learns use the same
                    // leaf cap and evenly spaced ordinals, even when the
                    // ranking kept only the tree.
                    && (stage.total_samples > MA_COARSE_TARGET_SAMPLES
                        // Sources with post-learn offsets use unpruned best-first growth.
                        || (reuse_complete
                            && stage.leaf_offsets
                            && stage.stride == 1
                            && stage.candidate.tree.nodes.len().div_ceil(2) < MA_COARSE_MAX_LEAVES))
            })
        };
        self.rgb_stage = reusable(
            self.rgb_stage.take().filter(|_| !self.rgb_dense_no_wp),
            layouts.rgb()[0],
            self.final_budget(false),
        );
        self.palette_stage = reusable(
            self.palette_stage
                .take()
                .filter(|_| !self.palette_dense_no_wp),
            layouts.all[0],
            self.final_budget(true),
        );
    }
}

/// The tournament's running state across its sources.
struct Tournament {
    /// The RGB learn's layout, else the first candidate layout.
    layout: GroupLayout,
    /// A written candidate's tree was estimated decisive.
    decisive: bool,
    /// The RGB tree saves enough to skip the v1 and flat candidates.
    skip_alternatives: bool,
    /// The RGB source's first-stage (coarse) and final estimates.
    rgb_coarse: f64,
    rgb_final: f64,
    /// The best source's first-stage estimate so far: the bar a further
    /// candidate must clear before it is grown into a complete frame.
    best_source_coarse: f64,
    /// The smallest final estimate of the global palette's frames.
    palette_final: f64,
}

/// The chroma-ordered palette's first-stage estimate may trail the written
/// palette's by this much and still be learned in full: of 23 graphics that
/// reached it, the 13 it made smaller stood at 0.86-1.05 (one at 1.11, for
/// 0.2 % of its file), six of the other ten past 1.06.
const CHROMA_ORDER_COARSE_MARGIN: f64 = 1.06;
/// Its final estimate against the written palette's, before the frame write
/// that is most of its cost: winners 0.82-1.02, nine of ten others past 1.03.
const CHROMA_ORDER_FINAL_MARGIN: f64 = 1.03;

impl Tournament {
    fn new(layout: GroupLayout) -> Self {
        Self {
            layout,
            decisive: false,
            skip_alternatives: false,
            rgb_coarse: f64::INFINITY,
            rgb_final: f64::INFINITY,
            best_source_coarse: f64::INFINITY,
            palette_final: f64::INFINITY,
        }
    }

    /// 5c: the RGB planes under the chosen color transform.
    #[allow(clippy::too_many_arguments)]
    fn learn_rgb(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        sources: &mut SourcePlan,
        layouts: &LayoutPlan,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        let first_stage = sources.rgb_stage.take();
        let rct_type = color.rct_type;
        let planes = color.planes(pool, scratch);
        let mut source = frame.rgb_source(planes, rct_type);
        source.leaf_cap = sources.rgb_leaf_cap;
        let settings = sources.rgb_settings(frame);
        let Some((layout, cand, coarse)) = learn_best_layout(
            sources.rgb_learn_speed(frame),
            &source,
            frame.xsize,
            frame.ysize,
            layouts.rgb(),
            frame.min_symbol,
            sources.wp_params,
            sources.final_wp(frame, false),
            f64::INFINITY,
            f64::INFINITY,
            None,
            false,
            sources.final_budget(false),
            first_stage,
            pool,
            scratch,
        ) else {
            return;
        };
        self.layout = layout;
        self.rgb_coarse = coarse;
        self.rgb_final = cand.est_real;
        self.best_source_coarse = coarse;

        let write = |cand: &LearnedCandidate, scratch: &mut CoderScratch| {
            let mut candidate = BitWriter::new();
            let estimated_savings = write_learned_tree_frame(
                settings,
                &source,
                frame.alpha.is_some(),
                frame.kind,
                frame.xsize,
                frame.ysize,
                layout,
                frame.min_symbol,
                pool,
                scratch,
                sources.wp_params,
                sources.final_wp(frame, false),
                cand,
                frame.tree_search,
                &mut candidate,
            );
            (candidate, estimated_savings)
        };
        let (first, estimated_savings) = write(&cand, scratch);
        best.offer(first);
        if let Some(raced) = &cand.raced {
            let second = write(raced, scratch).0;
            offer_raced(frame.settings, cand.continued, second, best, scratch);
        }
        self.decisive = learned_tree_is_decisive(estimated_savings);
        self.skip_alternatives = estimated_savings >= MA_ALTERNATIVES_MIN_SAVINGS;
        // A small frame's tree that skipped its gate ends nothing.
        if cand.est_real >= cand.flat_real {
            self.decisive = false;
            self.skip_alternatives = false;
        }
    }

    /// 5d: the global palette's index image, with its own learned tree, WP
    /// preset, layout and literal/LZ77 choice. libjxl's e7 lossless gains
    /// ~10% from it on palette graphics; a decisive palette tree ends the
    /// search like a decisive RGB tree does.
    #[allow(clippy::too_many_arguments)]
    fn learn_global_palette(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        sources: &mut SourcePlan,
        palette: &GlobalPalette,
        raced: Option<&GlobalPalette>,
        layouts: &LayoutPlan,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        let first_stage = sources.palette_stage.take();
        let source = palette.source(frame.xsize, frame.ysize);
        // A large palette learns the first layout only: the second changed
        // no file of thirteen and took a fifth of their encode time. So does
        // a two-color one, in each of its forms: over 56 bi-level pages the
        // second layout's estimate led in 4 of 91 learns, by 0.6-2.2 % and
        // in a form that lost to another, so no file changed. So does a
        // gray plane's levels in the order of their values: of 34 such
        // pages the second layout changed.
        let palette_layouts =
            if palette.is_large() || palette.is_bilevel() || palette.is_value_order() {
                &layouts.all[..1]
            } else {
                &layouts.all[..]
            };
        // A frame of a few colors also codes its index image two pixels to a
        // sample; past four colors that form waits for the plain one's
        // estimate. A bi-level one holding a repeated screen codes
        // each form under a tree of Zero-predictor leaves as well, where LZ77
        // copies the screen's pixels. The smallest written frame stays.
        // The packed index image of a frame odd both ways lies in a frame
        // one column wider, cropped to the image by the decoder.
        let may_pad = matches!(frame.kind, ModularFrameKind::Regular) && frame.alpha.is_none();
        let packed = PackedPalette::new(palette, frame.xsize, frame.ysize, may_pad);
        let padded = |packed: Option<&PackedPalette<'_>>| {
            let (xsize, ysize) = packed?.padded_size()?;
            Some(CoreFrame {
                xsize,
                ysize,
                kind: ModularFrameKind::RgbCrop {
                    x0: 0,
                    y0: 0,
                    width: xsize,
                    height: ysize,
                    full: true,
                    last: true,
                },
                ..*frame
            })
        };
        let padded_frame = padded(packed.as_ref());
        let packed_frame = padded_frame.as_ref().unwrap_or(frame);
        let mut held: Option<(GroupLayout, LearnedCandidate)> = None;
        if packed.is_some() || palette.is_bilevel() {
            let screen_share = if palette.is_bilevel() {
                palette.screen_share(frame.xsize, frame.ysize)
            } else {
                0.0
            };
            let screen = screen_share >= palette::SCREEN_MIN_SHARE;
            // A page with some repeated screen also codes its index image
            // four pixels to a sample (see `PackedPalette::blocks`), in a
            // frame padded to even sizes. Its estimates do not rank it
            // against the pair form (winners measure 0.88..1.19 of the
            // pair estimate, losers from 1.01), so the frame is written
            // and the smallest stays.
            let blocks = (screen_share >= palette::BLOCKS_MIN_SHARE)
                .then(|| PackedPalette::blocks(palette, frame.xsize, frame.ysize, may_pad))
                .flatten();
            let blocks_padded = padded(blocks.as_ref());
            if let Some(blocks) = &blocks {
                let arm = blocks.source();
                let frame = blocks_padded.as_ref().unwrap_or(frame);
                if let Some((layout, cand, _)) = self.learn_palette_layouts(
                    frame,
                    sources,
                    &arm,
                    palette_layouts,
                    None,
                    f64::INFINITY,
                    f64::INFINITY,
                    pool,
                    scratch,
                ) {
                    self.write_palette(
                        frame, color, sources, &arm, layout, &cand, best, pool, scratch,
                    );
                }
            }
            let mut arms: Vec<MaSource<'_>> = Vec::with_capacity(3);
            if let Some(packed) = packed.as_ref().filter(|packed| !packed.races_coarse()) {
                arms.push(packed.source());
            }
            if screen {
                // The value tree on the plain index image only where no
                // packed one exists: on 16 screen pages it was the smallest
                // file once (a 1.4 kB page, by 17 bytes) and its learn and
                // write took a quarter of their encodes.
                if let Some(packed) = &packed {
                    let mut values = packed.source();
                    values.value_tree = true;
                    arms.push(values);
                } else {
                    let mut values = palette.source(frame.xsize, frame.ysize);
                    values.value_tree = true;
                    arms.push(values);
                }
            }
            for arm in &arms {
                let frame = if arm.hshift + arm.vshift > 0 {
                    packed_frame
                } else {
                    frame
                };
                if let Some((layout, cand, _)) = self.learn_palette_layouts(
                    frame,
                    sources,
                    arm,
                    palette_layouts,
                    None,
                    f64::INFINITY,
                    f64::INFINITY,
                    pool,
                    scratch,
                ) {
                    // A two-color image writes its packed or its plain index
                    // image, whichever the final learn estimates smaller: at
                    // Slow the estimate named the smaller file on 25 of 26
                    // pages (the other by 21 bytes) and the second write was
                    // 15 % of their encode.
                    if palette.is_bilevel()
                        && !arm.value_tree
                        && raced.is_none()
                        && frame.effort.tree_dense_sampling
                    {
                        held = Some((layout, cand));
                        continue;
                    }
                    self.write_palette(
                        frame, color, sources, arm, layout, &cand, best, pool, scratch,
                    );
                }
            }
        }
        let Some(raced) = raced else {
            let plain = self.learn_palette_layouts(
                frame,
                sources,
                &source,
                palette_layouts,
                first_stage,
                f64::INFINITY,
                f64::INFINITY,
                pool,
                scratch,
            );
            if let Some((_, _, coarse)) = &plain {
                self.learn_late_packed(
                    packed_frame,
                    color,
                    sources,
                    packed.as_ref(),
                    palette_layouts,
                    *coarse,
                    best,
                    pool,
                    scratch,
                );
            }
            let plain_est = plain
                .as_ref()
                .map_or(f64::INFINITY, |(_, cand, _)| cand.est_real);
            if let Some((held_layout, held_cand)) = held.take()
                && held_cand.est_real < plain_est
                && let Some(packed) = &packed
            {
                let packed_source = packed.source();
                self.write_palette(
                    packed_frame,
                    color,
                    sources,
                    &packed_source,
                    held_layout,
                    &held_cand,
                    best,
                    pool,
                    scratch,
                );
                if let Some((_, _, coarse)) = plain {
                    self.best_source_coarse = self.best_source_coarse.min(coarse);
                }
                return;
            }
            if let Some((layout, cand, coarse)) = plain {
                let before = best.bits();
                self.write_palette(
                    frame, color, sources, &source, layout, &cand, best, pool, scratch,
                );
                // The per-group palettes still race a large palette whose
                // frame leads the RGB one by little: its coarse learn pruned
                // them on a screenshot they coded 0.3 % smaller. Past that
                // lead (10-30 % on seven frames) they only cost time.
                let narrow = palette.is_large()
                    && before.zip(best.bits()).is_some_and(|(before, after)| {
                        after as f64 > before as f64 * LARGE_PALETTE_CLEAR_LEAD
                    });
                if !narrow {
                    self.best_source_coarse = self.best_source_coarse.min(coarse);
                }
            }
            return;
        };
        // The order race: both orders learn the first layout, and an order
        // whose complete estimate there trails the other's by more than
        // `ORDER_RACE_MARGIN` stops; the rest learn the other layouts and
        // are written.
        let raced_source = raced.source(frame.xsize, frame.ysize);
        let (head, tail) = palette_layouts.split_at(1);
        // Neither order can be pruned until both estimates are available.
        // Share workers across these independent learns on small palettes,
        // keeping the order of the writes and their size tie-break intact.
        let mut learns = [(&source, first_stage, None), (&raced_source, None, None)];
        let threads = if frame.xsize * frame.ysize <= OrderRace::PARALLEL_MAX_PIXELS {
            2
        } else {
            1
        };
        pool.steal_for_each_mut_with_threads(
            scratch,
            &mut learns,
            threads,
            |_, (source, stage, learn), scratch| {
                *learn = self.learn_palette_layouts(
                    frame,
                    sources,
                    source,
                    head,
                    stage.take(),
                    f64::INFINITY,
                    f64::INFINITY,
                    pool,
                    scratch,
                );
            },
        );
        let mut learns = learns.map(|(source, _, learn)| (source, learn));
        let plain_coarse = learns
            .iter()
            .filter_map(|(_, learn)| learn.as_ref().map(|learn| learn.2))
            .fold(f64::INFINITY, f64::min);
        self.learn_late_packed(
            packed_frame,
            color,
            sources,
            packed.as_ref(),
            palette_layouts,
            plain_coarse,
            best,
            pool,
            scratch,
        );
        let est_of = |learn: &Option<(GroupLayout, LearnedCandidate, f64)>| {
            learn
                .as_ref()
                .map_or(f64::INFINITY, |(_, cand, _)| cand.est_real)
        };
        let lead = est_of(&learns[0].1).min(est_of(&learns[1].1));
        // Estimates of a few kilobytes miss by more than the margin, and
        // such frames cost nothing to write twice.
        let limit = if lead <= ORDER_RACE_BOTH_MAX_BITS {
            f64::INFINITY
        } else {
            lead * ORDER_RACE_MARGIN
        };
        let final_limit = self.rgb_final * PALETTE_FINAL_MARGIN * PALETTE_LAYOUT_MARGIN;
        for (source, learn) in learns.iter_mut() {
            let Some((mut layout, mut cand, mut coarse)) = learn.take() else {
                continue;
            };
            if cand.est_real > limit {
                self.best_source_coarse = self.best_source_coarse.min(coarse);
                continue;
            }
            if !tail.is_empty()
                && cand.est_real <= final_limit
                && let Some((tail_layout, tail_cand, tail_coarse)) = self.learn_palette_layouts(
                    frame,
                    sources,
                    source,
                    tail,
                    None,
                    f64::INFINITY,
                    f64::INFINITY,
                    pool,
                    scratch,
                )
            {
                coarse = coarse.min(tail_coarse);
                if tail_cand.est_real < cand.est_real {
                    (layout, cand) = (tail_layout, tail_cand);
                }
            }
            self.write_palette(
                frame, color, sources, source, layout, &cand, best, pool, scratch,
            );
            self.best_source_coarse = self.best_source_coarse.min(coarse);
        }
    }

    /// The packed index image of a palette past four colors: learned once
    /// the plain index image's first-stage estimate is known, dropped when
    /// its own trails that by more than [`PACKED_COARSE_MARGIN`], and
    /// written otherwise.
    #[allow(clippy::too_many_arguments)]
    fn learn_late_packed(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        sources: &SourcePlan,
        packed: Option<&PackedPalette<'_>>,
        layouts: &[GroupLayout],
        plain_coarse: f64,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        let Some(packed) = packed.filter(|packed| packed.races_coarse()) else {
            return;
        };
        if !plain_coarse.is_finite() {
            return;
        }
        let arm = packed.source();
        if let Some((layout, cand, _)) = self.learn_palette_layouts(
            frame,
            sources,
            &arm,
            layouts,
            None,
            plain_coarse * PACKED_COARSE_MARGIN,
            f64::INFINITY,
            pool,
            scratch,
        ) {
            self.write_palette(
                frame, color, sources, &arm, layout, &cand, best, pool, scratch,
            );
        }
    }

    /// The palette source's learn under `layouts`, pruned against the RGB
    /// tree's estimates and against `coarse_cap`.
    #[allow(clippy::too_many_arguments)]
    fn learn_palette_layouts(
        &self,
        frame: &CoreFrame<'_>,
        sources: &SourcePlan,
        source: &MaSource<'_>,
        layouts: &[GroupLayout],
        first_stage: Option<CoarseLearn>,
        coarse_cap: f64,
        write_cap: f64,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> Option<(GroupLayout, LearnedCandidate, f64)> {
        learn_best_layout(
            frame.settings.speed,
            source,
            frame.xsize,
            frame.ysize,
            layouts,
            frame.min_symbol,
            sources.palette_wp,
            sources.final_wp(frame, true),
            (self.rgb_coarse * PALETTE_COARSE_MARGIN).min(coarse_cap),
            // Room for the 256 layout's ~4% on palette graphics.
            self.rgb_final * PALETTE_FINAL_MARGIN * PALETTE_LAYOUT_MARGIN,
            (!frame.settings.lossy_layer || frame.settings.hold_reorder).then_some(write_cap),
            true,
            sources.final_budget(true),
            first_stage,
            pool,
            scratch,
        )
    }

    /// 5d': the global palette's banded form (`GlobalPalette::banded`), for
    /// an image whose bands share few colors. It is learned in full and
    /// written when its final estimate undercuts the plain palette's.
    #[allow(clippy::too_many_arguments)]
    fn learn_banded_palette(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        sources: &SourcePlan,
        palette: &GlobalPalette,
        layouts: &LayoutPlan,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        if !self.palette_final.is_finite() || palette.is_large() || palette.is_bilevel() {
            return;
        }
        let Some(banded) = palette.banded(frame.xsize, frame.ysize, pool, scratch) else {
            return;
        };
        let source = banded.source(frame.xsize, frame.ysize);
        let Some((layout, cand, coarse)) = self.learn_palette_layouts(
            frame,
            sources,
            &source,
            &layouts.all[..1],
            None,
            f64::INFINITY,
            f64::INFINITY,
            pool,
            scratch,
        ) else {
            return;
        };
        if cand.est_real < self.palette_final {
            self.write_palette(
                frame, color, sources, &source, layout, &cand, best, pool, scratch,
            );
            self.best_source_coarse = self.best_source_coarse.min(coarse);
        }
    }

    /// Writes the learned palette frame and offers it to `best`. The frame
    /// write (tokenize, code, sections) is the palette candidate's most
    /// expensive step after the learn; a final estimate clearly behind the
    /// RGB frame's cannot win the size comparison.
    #[allow(clippy::too_many_arguments)]
    fn write_palette(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        sources: &SourcePlan,
        source: &MaSource<'_>,
        layout: GroupLayout,
        cand: &LearnedCandidate,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        self.palette_final = self.palette_final.min(cand.est_real);
        if !sources.keep_both && cand.est_real > self.rgb_final * PALETTE_FINAL_MARGIN {
            return;
        }
        let estimated_savings =
            Self::offer_palette(frame, sources, source, layout, cand, best, pool, scratch);
        if learned_tree_is_decisive(estimated_savings) {
            self.decisive = true;
            color.release_planes();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn offer_palette(
        frame: &CoreFrame<'_>,
        sources: &SourcePlan,
        source: &MaSource<'_>,
        layout: GroupLayout,
        cand: &LearnedCandidate,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) -> f64 {
        let write = |cand: &LearnedCandidate, scratch: &mut CoderScratch| {
            let mut candidate = BitWriter::new();
            let estimated_savings = write_learned_tree_frame(
                frame.settings,
                source,
                frame.alpha.is_some(),
                frame.kind,
                frame.xsize,
                frame.ysize,
                layout,
                frame.min_symbol,
                pool,
                scratch,
                sources.palette_wp,
                sources.final_wp(frame, true),
                cand,
                frame.tree_search,
                &mut candidate,
            );
            (candidate, estimated_savings)
        };
        let (first, estimated_savings) = write(cand, scratch);
        best.offer(first);
        if let Some(raced) = &cand.raced
            && !(cand.continued && frame.settings.lossy_layer && !frame.settings.hold_reorder)
        {
            let second = write(raced, scratch).0;
            offer_raced(frame.settings, cand.continued, second, best, scratch);
        }
        estimated_savings
    }

    /// 5e: per-group palettes. Screen content is a mosaic of low-color
    /// regions (a UI screen: 9 of 15 groups hold 221 to 870 colors) that no
    /// global palette can capture. Each qualifying group declares its own
    /// Palette transform while one learned tree still codes the whole frame,
    /// telling the regimes apart through the stream-id property.
    fn learn_group_palettes(
        &mut self,
        frame: &CoreFrame<'_>,
        color: &mut ColorTransform<'_>,
        sources: &SourcePlan,
        best: &mut SmallestFrame,
        pool: &ThreadPool,
        scratch: &mut CoderScratch,
    ) {
        let grid = frame.grid;
        if grid.single_group() {
            return;
        }
        let palettes: Vec<Option<palette::LocalPaletteGroup>> =
            pool.steal_map(scratch, grid.num_groups(), |group_index, _scratch| {
                let (x0, y0, w, h) = grid.rect(group_index);
                palette::build_local_palette_group_limited(
                    frame.ycocg,
                    frame.alpha,
                    frame.num_color,
                    frame.xsize,
                    x0,
                    y0,
                    w,
                    h,
                    palette::LOCAL_PALETTE_MAX_COLORS,
                )
            });
        let covered: usize = palettes
            .iter()
            .flatten()
            .map(|palette| palette.w * palette.h)
            .sum();
        // The groups that keep their color planes cost the same either way,
        // so the candidate is only worth its sampling and first-stage learn
        // when most of the frame palettises (a UI screen: 60%; a
        // screen-content photo mosaic: 44%, where the complete frame then
        // loses anyway).
        let pixels = frame.xsize * frame.ysize;
        if covered * 2 < pixels {
            return;
        }
        // Two index orders per group race on their first-stage estimate: the
        // color sort (luma first), which the learned tree codes cheaper on
        // antialiased text and UI, and the spatial co-occurrence chain, which
        // wins on screen maps and quantised fields. The index-plane
        // estimator alone cannot tell them apart under a learned tree (it
        // picked the chain on screenshots at +2.7..+3.5 % of the frame).
        let ordered: Vec<Option<palette::LocalPaletteGroup>> =
            pool.steal_map(scratch, grid.num_groups(), |group_index, _scratch| {
                palette::ordered_local_palette(palettes[group_index].as_ref()?)
            });
        let layout = frame.default_layout();
        let mut raced: Option<(MaSource<'_>, CoarseLearn)> = None;
        let has_reordered = ordered.iter().any(Option::is_some);
        for use_reordered in [false, true]
            .into_iter()
            .take(1 + usize::from(has_reordered))
        {
            let groups = palettes.iter().zip(&ordered).map(|(original, changed)| {
                if use_reordered {
                    changed.as_ref().or(original.as_ref())
                } else {
                    original.as_ref()
                }
            });
            let mut mixed = mixed_ma_source(
                frame.ycocg,
                frame.alpha,
                frame.xsize,
                groups,
                frame.alpha_constant,
            );
            // A 24 MP skyline whose sky palettises is written from this
            // source: it shares the photo's leaf budget and tools.
            mixed.leaf_cap = sources.rgb_leaf_cap;
            let stage = learn_ma_candidate(
                &mixed,
                frame.xsize,
                frame.ysize,
                layout,
                frame.min_symbol,
                sources.wp_params,
                sources.final_wp(frame, false),
                LearnMode::Full,
                sources.final_budget(false),
                pool,
                scratch,
            );
            let Some(stage) = stage else {
                continue;
            };
            // The chain's estimate runs ~2 % optimistic against its written
            // frame (the final tree recovers more from the color sort), so
            // it has to lead by more than that.
            if raced.as_ref().is_none_or(|(_, leader)| {
                stage.candidate.est_real < leader.candidate.est_real * ORDERED_GROUP_PALETTE_MARGIN
            }) {
                raced = Some((mixed, stage));
            }
        }
        // The first stage is grown into a frame only when it is close to the
        // best source's own first stage (a winning per-group plan lands at
        // 0.75, the losers at 1.08 and above; the margin covers a
        // screen-content tie).
        let Some((mixed, stage)) = raced else {
            return;
        };
        if stage.candidate.est_real >= self.best_source_coarse * PER_GROUP_MARGIN {
            return;
        }
        let settings = sources.rgb_settings(frame);
        let cand = finish_ma_learn(
            sources.rgb_learn_speed(frame),
            stage,
            frame.min_symbol,
            sources.final_wp(frame, false),
            mixed.max_leaves(),
            None, // Group palettes only write the ordinary tree.
            pool,
            scratch,
        );
        let mut candidate = BitWriter::new();
        let estimated_savings = write_learned_tree_frame(
            settings,
            &mixed,
            frame.alpha.is_some(),
            frame.kind,
            frame.xsize,
            frame.ysize,
            layout,
            frame.min_symbol,
            pool,
            scratch,
            sources.wp_params,
            sources.final_wp(frame, false),
            &cand,
            frame.tree_search,
            &mut candidate,
        );
        if learned_tree_is_decisive(estimated_savings) {
            self.decisive = true;
            color.release_planes();
        }
        let palettised = covered as f64 >= GROUP_PALETTE_DENSE_COVERAGE * pixels as f64;
        let credit = if sources.rgb_dense_no_wp && palettised {
            GROUP_PALETTE_DENSE_CREDIT
        } else {
            GROUP_PALETTE_CREDIT
        };
        best.offer_credited(candidate, credit);
    }
}

#[cfg(test)]
mod far_repeat_tests {
    use super::*;
    use crate::image::Image3Si;

    /// A gray image of noise repeating every `period` columns.
    fn periodic(w: usize, h: usize, period: usize) -> Image3Si {
        let mut img = Image3Si::new(w, h);
        let mut s = 0x1234_5678_9abc_def0u64;
        let tile: Vec<i32> = (0..period * h)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 255) as i32
            })
            .collect();
        for y in 0..h {
            for (x, v) in img.plane_row_mut(0, y).iter_mut().enumerate() {
                *v = tile[y * period + x % period];
            }
        }
        img
    }

    #[test]
    fn period_past_a_group_takes_large_groups() {
        let layout = far_repeat_layout(&periodic(834, 300, 256), 3, None);
        assert_eq!(layout.map(GroupLayout::dim), Some(1024));
    }

    #[test]
    fn period_inside_a_group_keeps_the_default() {
        assert!(far_repeat_layout(&periodic(834, 300, 64), 3, None).is_none());
        assert!(far_repeat_layout(&periodic(834, 300, 834), 3, None).is_none());
    }
}
