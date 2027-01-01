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

//! Per-tier encoder tool switches. Every effort-dependent decision reads one
//! named gate here instead of comparing against a [`Speed`] variant, so a
//! tier is just a row of this table.

use crate::Speed;

macro_rules! effort_gates {
    (
        $($(#[$doc:meta])* $name:ident,)* ;
        $($(#[$xdoc:meta])* $xname:ident,)*
    ) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct Effort {
            $($(#[$doc])* pub(crate) $name: bool,)*
            $($xname: bool,)*
        }

        impl Effort {
            const NONE: Self = Self { $($name: false,)* $($xname: false,)* };
            const ALL: Self = Self { $($name: true,)* $($xname: true,)* };

            $(
                $(#[$xdoc])*
                #[cfg_attr(not(feature = "extraslow"), allow(dead_code))]
                #[inline(always)]
                pub(crate) const fn $xname(&self) -> bool {
                    cfg!(feature = "extraslow") && self.$xname
                }
            )*

            #[cfg(test)]
            fn gates(&self) -> Vec<(&'static str, bool)> {
                vec![$((stringify!($name), self.$name),)* $((stringify!($xname), self.$xname),)*]
            }
        }
    };
}

effort_gates! {
    // --- lossy VarDCT ---
    /// Full thread budget on small images (otherwise one lane per 64K pixels).
    full_threads,
    /// Square merge search (16x16/32x32) over the plain 8x8 DCT grid, with
    /// the per-strategy block contexts and custom-matrix accounting it needs.
    square_merges,
    /// 32x32 merges in the square search (otherwise 16x16 only).
    merge_32,
    /// Evaluate merges on quads whose DCT8 incumbent already exceeds
    /// `MERGE_PRESCREEN_BITS`.
    merge_busy_quads,
    /// Per-block quantizer refinement after the transform search.
    quant_refine,
    /// The refinement's second, coarser XYB step competes on its bare cost.
    /// Faster tiers charge it `QF_SECOND_STEP_PENALTY`: block SSIM alone
    /// under-prices the wider interval on strong contours.
    quant_refine_free_second_step,
    /// Pixel-chromacity X steps outside the chroma policy.
    pixel_chromacity_x,
    /// CfL slope search for YCbCr frames.
    cfl_ycbcr_rdo,
    /// Weighted DC predictor with per-context gradient fallback.
    dc_predictor_search,
    /// Requantize B DC using the actual luma reconstruction error.
    dc_b_compensation,
    /// Chroma DC rounding with frozen residual prices and a pooled rate check.
    dc_rdoq,
    /// Round DC under the written tree and re-tokenize. The static-price
    /// pass is optional since this pass reads the original source DC.
    dc_rdoq_refit,
    /// Per-image learned DC context tree raced against the static tree.
    dc_learned_tree,
    /// The DC streams race the second libjxl weighted-predictor preset
    /// exactly against the default (Fast and up).
    dc_wp_race,
    /// The MA-learned DC tree arm under its xlite budget (128 leaves, 64K
    /// samples, one side predictor, static metadata side).
    ma_dc_tree_xlite,
    /// ... under its lite budget (`ma_dc_tree` runs the full budget).
    ma_dc_tree_lite,
    /// ... with 400 leaves learned from every DC sample (Medium; large
    /// screenshots carry it, small DC planes never fill the lite cap).
    ma_dc_tree_deep,
    /// ... and fit the parameters by coordinate descent when it wins
    /// (`dc_wp_fit` races every preset and always fits).
    dc_wp_fit_on_win,
    /// Per-cluster hybrid-uint config selection.
    huc_select,
    /// Prefix-model AC context clustering (otherwise a coarse context merge).
    ac_prefix_clustering,
    /// Greedy context clustering may open every cluster the format allows
    /// (otherwise `FAST_CLUSTERS_LIMIT`).
    wide_clustering,
    /// Fast ANS cluster refinement of the DC and AC codes.
    ans_fast_refine,
    /// The refined ANS codes race their prefix-coded twins.
    ans_prefix_race,
    /// Below `ans_recluster`: recluster at distance >= 3 during the fast refinement.
    ans_recluster_coarse,
    /// ... and already from distance 2: on Kodak the DC streams lose
    /// 0.3-1.0% of the file there for 4-5% of Medium's time, and nothing
    /// measurable below it.
    ans_recluster_mid,
    /// Rectangular, sub-8x8 (DCT4/AFV/IDENTITY) and leaf-first transform search.
    rectangles,
    /// SSIM reconstruction rerank at every distance (otherwise high quality only).
    full_rerank,
    dct64,
    fine_mosaic,
    learned_rate,
    /// Chroma content analysis and every policy it drives: saturated/pair-B/x-heavy
    /// tables, point chroma, chroma HF protection, pixel-chromacity B steps.
    chroma_policy,
    /// Exact DP re-tiling of closed 64x64 tiles over 8/16/32-family pieces at
    /// any 8-pixel origin; skipped where `layout_loop` re-chooses layouts exactly.
    /// Where it installs its layout, the rerank's downgrade and upgrade passes
    /// are skipped: the DP covers both.
    layout_retile,
    /// 32-family pieces (strips, 32x16/16x32, 32x32) in the `layout_retile` DP;
    /// otherwise it re-tiles over DCT8, pairs and 16x16 only.
    layout_retile_32,
    /// After the aligned `layout_retile` pass, passes on half-tile-shifted
    /// grids whose pieces may cross the 64px CfL tiles (the format only
    /// fences the 256px group). libjxl and jxl-rs decode them exactly;
    /// jxl-oxide 0.12 applies CfL per tile and deviates on crossing pieces.
    /// Also drives the shifted passes of the coefficient-model DP.
    layout_crossing,
    /// The two axis-shifted grids after the diagonal one of `layout_crossing`.
    layout_crossing_axes,
    /// Coefficient-model DP re-tiling of the merge search's tiles over DCT8,
    /// pairs and 16x16 at any 8-pixel origin; superseded by `layout_retile`.
    layout_dp_coefficient,
    /// The coefficient-model DP also places pairs and 16x16 squares off the
    /// 16-pixel grid (otherwise only inside aligned 2x2 quads).
    layout_dp_unaligned,
    cfl_rdo,
    /// Frame-constant EPF strength and pass count fitted on the final
    /// reconstruction by the luma proxy.
    epf_fit,
    yellow_opsin,
    /// A refine pass re-quantizes every group on custom coefficient orders
    /// with RDOQ under the first pass's token prices.
    coeff_orders,
    /// RDOQ by a beam of backward paths (otherwise one greedy pass).
    rdoq_beam,
    /// RDOQ by the count-banded trellis (over `rdoq_beam`).
    rdoq_trellis,
    ac_ctx_plan,
    ma_dc_tree,
    /// Luma-error-compensated B DC targets and, per chroma channel, a 2x finer
    /// DC step holding a squeeze-smoothed plane when cheaper and closer.
    chroma_dc_squeeze,
    /// Frame-level X DC chroma-from-luma search on the unrounded source,
    /// under the final luma levels and DC quantization steps.
    dc_x_cfl,
    ans_refine,
    /// Below `ans_refine`: recluster at every distance (otherwise from d=3).
    ans_recluster,
    lossy_modular_auto,
    splines,
    patches_default,
    /// Lossy encodes turn `EncodeConfig::patches` on in its lite form
    /// (glyph and tile patches without the lattice search; no templates, no
    /// patch EPF) at this speed.
    patches_lite_default,
    /// `EncodeConfig::ink_layer` is on by default at this speed.
    ink_layer_default,
    /// `EncodeConfig::vector_layers` is on by default at this speed.
    vector_layers_default,
    /// Saturated pixels take a free target beyond the clip limit before the
    /// forward transform.
    clip_continuation,
    /// Lossy tile patches also match near-duplicate tiles, not only exact ones.
    near_patch_tiles,
    /// Any config strictly cheaper than the default hybrid-uint wins (else a 0.5% bar).
    huc_strict,
    // --- modular (lossless, lossy squeeze, patch atlases) ---
    /// Ring-hash LZ77 matcher next to run-only LZ77.
    lz_deep,
    /// ANS, per-cluster hybrid-uint selection and refined clustering for LZ streams.
    lz_refined_entropy,
    /// Lossless frames code a large rectangle repeated far away once, on a
    /// reference frame placed twice by patches (see `find_lossless_copies`).
    lossless_copies,
    /// Lossless frames whose content repeats past a 256-px group's reach
    /// take 512 or 1024 px groups (see `far_repeat_layout`).
    far_repeat_layout,
    predictor_search,
    rct_search,
    /// RCT ranking covers all 42 rct_types (otherwise cjxl -e7's seven).
    rct_all_types,
    /// RCT ranking scores every row (otherwise one row in `RCT_DENSE_ROW_STEP`).
    rct_every_row,
    /// RCT ranking scores one row in `RCT_DENSE_ROW_STEP` (otherwise one in
    /// `RCT_SPARSE_ROW_STEP`).
    rct_dense_rows,
    wp_search,
    /// Parallel per-group palettes behind a global coverage gate.
    local_palette_select,
    /// Searched predictors for the local-palette frame (otherwise fixed).
    local_palette_predictors,
    /// Flat-path channels split their context on the WP error property at
    /// fixed cut-offs (`WP_CONTEXT_CUTOFFS`).
    flat_wp_contexts,
    /// Encode the normal frame too when a palette frame succeeded; keep the smaller.
    palette_dual,
    /// Meta-adaptive learned trees and the candidate-frame race.
    learned_tree,
    /// ... on frames whose samples sit in one plane (gray, or RGB with
    /// R = G = B) also without `learned_tree`: one plane costs a third of
    /// the learn, and the fixed contexts miss screentone and halftone.
    flat_chroma_tree,
    /// Coarse-learn comparison of the palette and RGB sources.
    tree_rank,
    /// 8M/16M-sample final tree learn.
    tree_dense_sampling,
    /// 2M-sample tree learn (otherwise 512K).
    tree_full_sampling,
    /// The final tree learns of a lossy encode's lossless layer frames (ink,
    /// crop, vector and atlas frames) take the 2M-sample budget while the
    /// ranking learns keep the tier's: these frames are a small share of the
    /// encode and on graphics up to a third of its bytes.
    layer_full_final_sampling,
    /// Learn under both the 1024 px and the 256 px group layouts.
    tree_dual_layout,
    /// Final learns of sub-sampled sources keep the full leaf budget and split
    /// candidates (otherwise `MA_LITE_MAX_LEAVES` and `MA_LITE_CANDIDATES`).
    tree_deep_final,
    /// Prefer compact ranking samples. A single source can keep full-resolution
    /// rows, and the first preset of a deep search needs rows for the WP gate.
    tree_fresh_final_samples,
    tree_global_palette,
    /// Channels using only some of their levels code the ranks of those
    /// levels under one Palette transform each (`LevelCompaction`).
    level_compaction,
    /// The global palette's index order by the cheap estimate races the
    /// coarse learn's best other order: complete estimates under the first
    /// layout, then complete frames when those are close.
    palette_order_race,
    /// A frame of 4097 to 16384 colors learns a global palette beside its
    /// other sources (`OrderRace::large`).
    palette_large,
    /// A global palette's banded form, entries of their own for every band
    /// of the image, is learned beside it (`GlobalPalette::banded`).
    palette_bands,
    tree_group_palette,
    tree_ctx_v1,
    /// Gradient and photo-like rectangles of a screenshot as cropped frames
    /// of their own (`region_frames`).
    region_frames,
    /// A squeezed extra channel codes its AC groups through the frame's global
    /// tree beside the DC tree, raced against their local trees.
    extra_global_tree,
    ;
    // --- ExtraSlow only: always off without the `extraslow` feature ---
    /// Closed-loop quant-field refinement on the reconstructed luma (MS-SSIM).
    aq_closed_loop,
    /// Per-coefficient polish of the settled frame against the exact
    /// SSIMULACRA2 and ColorVideoVDP states (`coef_polish`).
    coef_polish,
    /// Lossy-modular luma residuals polished against the exact SSIMULACRA2
    /// and ColorVideoVDP states (`lossy_modular::polish`).
    lm_residual_polish,
    /// 128-family transforms placed by the closed loop's exact SSIMULACRA2 arbiter.
    dct128_loop,
    /// 16x16 transform layouts (DCT8 quad, DCT16, rectangle pairs) re-chosen by
    /// the closed loop's exact SSIMULACRA2 arbiter.
    layout_loop,
    /// The same loop also re-chooses aligned 32x32 sites among their family:
    /// DCT32, the 32x16 and 16x32 pairs, and quads of DCT16, 32x8 or 8x32.
    layout_loop_32,
    /// Race frequency-derived coefficient orders against natural scans using
    /// serialized permutation headers and final entropy-coded AC streams.
    coeff_order_entropy_race,
    /// Rank B DC CfL slopes with weighted prediction in pooled WP-error contexts.
    dc_cfl_weighted,
    /// Re-tokenize on the custom orders before pricing RDOQ however little
    /// the scans moved (otherwise only past `RDOQ_FRESH_PRICES_MIN_SCAN_MOVE`).
    rdoq_fresh_prices,
    /// Broader final hybrid-uint and ANS-table search.
    ans_exhaustive,
    /// Price every hybrid-uint candidate under its fully searched ANS table.
    lz_exhaustive_entropy,
    /// Broader cost-aware LZ77 parses alongside the normal stream candidates.
    lz_priced_search,
    /// The priced LZ77 parse is a shortest path over token positions
    /// (otherwise greedy: the best match at each position).
    lz_optimal_parse,
    /// Ranking learns of every WP preset.
    tree_rank_deep,
    /// The VarDCT DC streams race libjxl's four weighted-predictor presets
    /// exactly, then fit the parameters from the winner by coordinate
    /// descent on a proxy and price the fit exactly.
    dc_wp_fit,
    /// Final RCT tree learns score more predictors on each side of a split.
    tree_wide_side_preds,
    /// Frames of at most `SMALL_FRAME_MAX_PIXELS` take the largest group
    /// layout whatever it leaves the decoder's threads.
    layout_small_large_groups,
    /// A dense RGB source (see `SourcePlan::photo`) writes its streams with
    /// Slow's searches. A large one learns under a leaf budget and sample
    /// budget that grow with the frame, in place of the deep preset ranking
    /// and the wider side predictors.
    tree_photo_plan,
    /// One EM step on the MA-learned DC tree: leaves re-pick their predictor
    /// under the clustered histograms and the winning arm is priced again.
    ma_dc_repick,
    /// Final tree learns of RCT sources look one split ahead: a node's best
    /// split on a few other properties is tried too, each scored with the
    /// best split of both children (`MaLearnParams::lookahead`).
    tree_lookahead,
}

static ULTRAFAST: Effort = Effort {
    dc_learned_tree: true,
    ans_fast_refine: true,
    ..Effort::NONE
};

static FASTEST: Effort = Effort {
    // --- modular (lossless) ---
    rct_search: true,
    local_palette_predictors: true,
    // --- VarDCT ---
    square_merges: true,
    merge_32: true,
    merge_busy_quads: true,
    layout_dp_coefficient: true,
    dc_predictor_search: true,
    dc_b_compensation: true,
    ma_dc_tree_xlite: true,
    ac_prefix_clustering: true,
    ..ULTRAFAST
};

static FAST: Effort = Effort {
    full_threads: true,
    square_merges: true,
    merge_32: true,
    merge_busy_quads: true,
    quant_refine: true,
    dc_rdoq_refit: true,
    layout_dp_coefficient: true,
    layout_dp_unaligned: true,
    layout_crossing: true,
    pixel_chromacity_x: true,
    cfl_ycbcr_rdo: true,
    dc_predictor_search: true,
    dc_b_compensation: true,
    dc_learned_tree: true,
    dc_wp_race: true,
    ma_dc_tree_xlite: true,
    ma_dc_tree_lite: true,
    huc_select: true,
    ac_prefix_clustering: true,
    wide_clustering: true,
    ans_fast_refine: true,
    ans_prefix_race: true,
    ans_recluster_coarse: true,
    rct_search: true,
    local_palette_predictors: true,
    flat_wp_contexts: true,
    flat_chroma_tree: true,
    level_compaction: true,
    coeff_orders: true,
    ..Effort::NONE
};

static MEDIUM: Effort = Effort {
    quant_refine_free_second_step: true,
    ans_recluster_mid: true,
    layout_crossing: true,
    layout_crossing_axes: true,
    cfl_rdo: true,
    yellow_opsin: true,
    rdoq_beam: true,
    chroma_policy: true,
    fine_mosaic: true,
    dc_rdoq: true,
    dc_wp_race: true,
    ma_dc_tree_deep: true,
    chroma_dc_squeeze: true,
    dc_x_cfl: true,
    ink_layer_default: true,
    patches_lite_default: true,
    clip_continuation: true,
    lz_deep: true,
    lz_refined_entropy: true,
    lossless_copies: true,
    far_repeat_layout: true,
    predictor_search: true,
    rct_dense_rows: true,
    wp_search: true,
    local_palette_select: true,
    palette_dual: true,
    learned_tree: true,
    tree_rank: true,
    layer_full_final_sampling: true,
    tree_global_palette: true,
    palette_large: true,
    tree_group_palette: true,
    ..FAST
};

static MEDIUM_SLOW: Effort = Effort {
    layout_retile_32: false,
    vector_layers_default: false,
    ac_ctx_plan: false,
    lossy_modular_auto: false,
    splines: false,
    rct_every_row: false,
    tree_dense_sampling: false,
    tree_dual_layout: false,
    tree_ctx_v1: false,
    tree_deep_final: false,
    tree_fresh_final_samples: false,
    palette_order_race: false,
    palette_bands: false,
    patches_default: false,
    region_frames: false,
    ..SLOW
};

static SLOW: Effort = Effort {
    aq_closed_loop: false,
    coef_polish: false,
    lm_residual_polish: false,
    dct128_loop: false,
    layout_loop: false,
    layout_loop_32: false,
    coeff_order_entropy_race: false,
    dc_cfl_weighted: false,
    rdoq_fresh_prices: false,
    ans_exhaustive: false,
    lz_exhaustive_entropy: false,
    lz_priced_search: false,
    lz_optimal_parse: false,
    tree_rank_deep: false,
    dc_wp_fit: false,
    tree_wide_side_preds: false,
    layout_small_large_groups: false,
    tree_photo_plan: false,
    ma_dc_repick: false,
    tree_lookahead: false,
    ..Effort::ALL
};

#[cfg(feature = "extraslow")]
static EXTRASLOW: Effort = Effort::ALL;

impl Speed {
    pub(crate) const fn effort(self) -> &'static Effort {
        match self {
            Speed::UltraFast => &ULTRAFAST,
            Speed::Fastest => &FASTEST,
            Speed::Fast => &FAST,
            Speed::Medium => &MEDIUM,
            Speed::MediumSlow => &MEDIUM_SLOW,
            Speed::Slow => &SLOW,
            #[cfg(feature = "extraslow")]
            Speed::ExtraSlow => &EXTRASLOW,
            #[cfg(not(feature = "extraslow"))]
            Speed::ExtraSlow => &SLOW,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slower_tiers_keep_every_faster_tool() {
        let tiers = [
            Speed::UltraFast,
            Speed::Fastest,
            Speed::Fast,
            Speed::Medium,
            Speed::MediumSlow,
            Speed::Slow,
            Speed::ExtraSlow,
        ];
        for pair in tiers.array_windows::<2>() {
            let (faster, slower) = (pair[0].effort().gates(), pair[1].effort().gates());
            for ((name, on), (_, slower_on)) in faster.into_iter().zip(slower) {
                assert!(
                    !on || slower_on,
                    "{name} on at {:?} but off at {:?}",
                    pair[0],
                    pair[1]
                );
            }
        }
    }
}
