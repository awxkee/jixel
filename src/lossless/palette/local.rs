/*
 * // Copyright (c) Radzivon Bartoshyk 9/2026. All rights reserved.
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

//! Per-group palettes and multi-group palette frame encoding.

use super::super::entropy::selected_entropy_of_hist_fn;
use super::super::groups::{
    DeepLzScratchPool, SLOW_DEEP_LZ_MAX_THREADS, group_lz_threads, write_lz_groups_with_header,
};
use super::super::header::{
    write_frame_header_modular_kind, write_modular_transforms, write_toc_entry,
};
use super::super::lz77::{
    LzToken, RunLzWriter, build_lz_pixel_code, build_lz_pixel_code_ans,
    lz77_compress_channels_for_speed_with_depth, lz77_compress_for_speed_with_depth,
    write_local_tree_lz77, write_lz_section,
};
use super::super::predictor::{
    GradPackInteriorFn, GradientScratch, SqueezePredictorCost, TokenSink, channel_to_context,
    choose_predictor_for_rows, fixed_predictor, tokenize_channels_with_wp, tokenize_plane_rows,
    tokenize_runs_with_wp, tokenize_sample_rows,
};
use super::super::{GROUP_DIM, GroupLayout};
use super::global::{
    ColorMap, FAST_TOUR_OR_OPT_SEGMENT, TOUR_OR_OPT_SEGMENT, cooccurrence_chain_path,
    improve_chain_tour, index_cooccurrence, index_cost_rows, order_of_path,
};
use super::{visit_group_colors, write_palette_transform};
use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::encode_image::AlphaPlane;
use crate::image::Image3Si;
use crate::patches::ModularFrameKind;
use crate::thread_pool::ThreadPool;
use crate::weighted_predictor::WpParams;

/// A sparse set of local-palette groups forces Slow mode to build a complete
/// alternate frame while most groups lose the learned-tree model. Require a
/// useful frame footprint before paying for that exact candidate.
/// color cap of a per-group palette. libjxl's own per-group cap is about
/// 640 for a 256x256 group, and screen content lives there: a 1280x720 UI
/// screen has 9 of its 15 groups between 221 and 870 colors.
pub(in crate::lossless) const LOCAL_PALETTE_MAX_COLORS: usize = 1024;

/// The flat local-palette frame keeps the original 256-color cap: it codes
/// every group without the learned tree, so wider palettes only buy it a
/// losing candidate (a 1000-color synthetic: +21% encode, no bytes).
const FLAT_LOCAL_PALETTE_MAX_COLORS: usize = 256;

const LOCAL_PALETTE_MIN_COVERAGE_NUM: usize = 1;

const LOCAL_PALETTE_MIN_COVERAGE_DEN: usize = 4;

#[inline]
pub(in crate::lossless) fn local_palette_coverage_is_sufficient(
    palette_pixels: usize,
    total_pixels: usize,
) -> bool {
    palette_pixels.saturating_mul(LOCAL_PALETTE_MIN_COVERAGE_DEN)
        >= total_pixels.saturating_mul(LOCAL_PALETTE_MIN_COVERAGE_NUM)
}

/// Rows between the ones `local_palette_candidate_pixels` reads.
const CANDIDATE_ROW_STEP: usize = 8;

/// An upper bound on the pixels in groups that could take a local palette:
/// a group counts unless a sample of its rows already holds more colors
/// than a palette may.
pub(in crate::lossless) fn local_palette_candidate_pixels(
    linear: &Image3Si,
    num_color: usize,
    xsize: usize,
    ysize: usize,
    xsize_groups: usize,
    ysize_groups: usize,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> usize {
    pool.steal_map(scratch, xsize_groups * ysize_groups, |group_index, _| {
        let x0 = group_index % xsize_groups * GROUP_DIM;
        let y0 = group_index / xsize_groups * GROUP_DIM;
        let w = GROUP_DIM.min(xsize - x0);
        let h = GROUP_DIM.min(ysize - y0);
        let mut seen = ColorMap::<()>::with_capacity_and_hasher(
            FLAT_LOCAL_PALETTE_MAX_COLORS + 1,
            Default::default(),
        );
        let mut previous = None;
        let few = (0..h).step_by(CANDIDATE_ROW_STEP).all(|y| {
            visit_group_colors(linear, None, num_color, xsize, x0, y0 + y, w, 1, |color| {
                if previous != Some(color) {
                    seen.entry(color).or_insert(());
                    previous = Some(color);
                }
                seen.len() <= FLAT_LOCAL_PALETTE_MAX_COLORS
            })
        });
        if few { w * h } else { 0 }
    })
    .into_iter()
    .sum()
}

#[derive(Clone)]
pub(in crate::lossless) struct LocalPaletteGroup {
    pub(in crate::lossless) palette: Vec<i32>,
    pub(in crate::lossless) indices: Vec<u16>,
    pub(in crate::lossless) nb_colors: usize,
    pub(in crate::lossless) w: usize,
    pub(in crate::lossless) h: usize,
}

impl LocalPaletteGroup {
    pub(super) fn tokenize(
        &self,
        num_contexts: usize,
        predictors: &[u32],
        grad_pack_fn: GradPackInteriorFn,
        scratch: &mut GradientScratch,
        out: &mut impl TokenSink,
    ) {
        tokenize_plane_rows(
            channel_to_context(0, num_contexts),
            |y| &self.palette[y * self.nb_colors..][..self.nb_colors],
            self.nb_colors,
            self.palette.len() / self.nb_colors,
            predictors[0],
            grad_pack_fn,
            scratch,
            out,
        );
        tokenize_sample_rows(
            channel_to_context(1, num_contexts),
            |y| &self.indices[y * self.w..][..self.w],
            self.w,
            self.h,
            predictors[1],
            grad_pack_fn,
            scratch,
            out,
        );
    }
}

fn add_alpha_predictor_cost(
    cost: &mut SqueezePredictorCost,
    alpha: &AlphaPlane,
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    use_wp: bool,
) {
    match alpha {
        AlphaPlane::U8(data) => {
            cost.add_rows(|y| &data[(y0 + y) * stride + x0..][..w], w, h, use_wp)
        }
        AlphaPlane::U16 { data, .. } => {
            cost.add_rows(|y| &data[(y0 + y) * stride + x0..][..w], w, h, use_wp)
        }
        AlphaPlane::F32(data) => {
            cost.add_rows(|y| &data[(y0 + y) * stride + x0..][..w], w, h, use_wp)
        }
    }
}

pub(crate) fn write_local_lz_stream(
    lz: &[LzToken],
    predictors: &[u32],
    num_contexts: usize,
    min_symbol: u32,
    speed: crate::Speed,
    scratch: &mut CoderScratch,
    writer: &mut BitWriter,
) {
    let code = build_lz_pixel_code(
        speed.effort().lz_exhaustive_entropy(),
        std::iter::once(lz),
        num_contexts,
        min_symbol,
        speed.effort().lz_refined_entropy,
        &mut scratch.lz_entropy,
        &mut scratch.huffman_pool,
    );
    write_local_tree_lz77(
        predictors,
        &code,
        min_symbol,
        &mut scratch.huffman_pool,
        writer,
    );
    write_lz_section(lz, num_contexts as u32, &code, min_symbol, writer);
}

pub(super) struct LocalPalettePrice {
    bits: usize,
    index_cost: SqueezePredictorCost,
    pub(super) predictors: [u32; 2],
    pub(super) stream: Option<BitWriter>,
}

/// Bits of one order of a group palette under the flat coder: its chosen
/// predictors, the run/literal stream estimate and the transform header,
/// with the index channel's predictor costs.
#[allow(clippy::too_many_arguments)]
fn price_local_palette(
    palette: &LocalPaletteGroup,
    nb_chans: usize,
    min_symbol: u32,
    grad_pack_fn: GradPackInteriorFn,
    speed: crate::Speed,
    use_wp: bool,
    keep_stream: bool,
    scratch: &mut CoderScratch,
) -> LocalPalettePrice {
    // Below Slow the price keeps the fixed predictor: the frame pools one
    // index predictor over every palette group, so a per-group best
    // predictor prices orders the frame never codes that way (opendoodles
    // at Fast: +10 % when it did).
    let mut index_cost = SqueezePredictorCost::default();
    let palette_predictors = if speed.effort().predictor_search {
        [
            choose_predictor_for_rows(
                |y| &palette.palette[y * palette.nb_colors..][..palette.nb_colors],
                palette.nb_colors,
                nb_chans,
                use_wp,
            ),
            {
                index_cost.add_rows(
                    |y| &palette.indices[y * palette.w..][..palette.w],
                    palette.w,
                    palette.h,
                    use_wp,
                );
                index_cost.predictor(use_wp)
            },
        ]
    } else {
        [fixed_predictor(use_wp); 2]
    };
    let mut palette_tokens = RunLzWriter::with_capacity(
        (nb_chans * palette.nb_colors + palette.w * palette.h).min(16 * 1024),
    );
    palette.tokenize(
        2,
        &palette_predictors,
        grad_pack_fn,
        &mut scratch.gradient,
        &mut palette_tokens,
    );
    let mut palette_transform = BitWriter::new();
    write_palette_transform(
        nb_chans as u32,
        palette.nb_colors as u32,
        &mut palette_transform,
    );
    let palette_lz = palette_tokens.finish();
    let mut stream = BitWriter::new();
    write_local_lz_stream(
        &palette_lz,
        &palette_predictors,
        2,
        min_symbol,
        speed,
        scratch,
        &mut stream,
    );
    LocalPalettePrice {
        bits: stream.bits_written() + palette_transform.bits_written(),
        index_cost,
        predictors: palette_predictors,
        stream: keep_stream.then_some(stream),
    }
}

/// The cheapest index order of a group palette under the flat coder: the
/// color sort it was built with against the co-occurrence chain and its
/// tour, each priced by `price_local_palette`. The index-plane
/// estimator misranks them by a few percent on illustrations; the coder's
/// own price does not. Returns the winner with its bits and index costs.
#[allow(clippy::too_many_arguments)]
pub(super) fn race_local_palette_orders(
    palette: LocalPaletteGroup,
    orders: Vec<Vec<i32>>,
    nb_chans: usize,
    min_symbol: u32,
    grad_pack_fn: GradPackInteriorFn,
    speed: crate::Speed,
    use_wp: bool,
    keep_stream: bool,
    scratch: &mut CoderScratch,
) -> (LocalPaletteGroup, LocalPalettePrice) {
    let mut price = price_local_palette(
        &palette,
        nb_chans,
        min_symbol,
        grad_pack_fn,
        speed,
        use_wp,
        keep_stream,
        scratch,
    );
    let mut best = None;
    for order in orders {
        let mut candidate = palette.clone();
        apply_palette_order(&mut candidate, &order);
        let candidate_price = price_local_palette(
            &candidate,
            nb_chans,
            min_symbol,
            grad_pack_fn,
            speed,
            use_wp,
            keep_stream,
            scratch,
        );
        if candidate_price.bits < price.bits {
            price = candidate_price;
            best = Some(candidate);
        }
    }
    (best.unwrap_or(palette), price)
}

/// The group's palette frame (in its cheapest index order) against its
/// plain channels, both priced by the flat coder. Returns the palette when
/// it is the smaller.
#[allow(clippy::too_many_arguments)]
fn local_palette_is_better(
    palette: LocalPaletteGroup,
    linear: &Image3Si,
    alpha: Option<&AlphaPlane>,
    num_color: usize,
    xsize: usize,
    x0: usize,
    y0: usize,
    min_symbol: u32,
    grad_pack_fn: GradPackInteriorFn,
    speed: crate::Speed,
    use_wp: bool,
    scratch: &mut CoderScratch,
) -> Option<(LocalPaletteGroup, SqueezePredictorCost)> {
    let nb_chans = num_color + usize::from(alpha.is_some());
    let fast = matches!(speed, crate::Speed::UltraFast | crate::Speed::Fastest);
    let orders = local_palette_order_candidates(
        &palette,
        if fast {
            FAST_TOUR_OR_OPT_SEGMENT
        } else {
            TOUR_OR_OPT_SEGMENT
        },
    );
    let (palette, price) = race_local_palette_orders(
        palette,
        orders,
        nb_chans,
        min_symbol,
        grad_pack_fn,
        speed,
        use_wp,
        false,
        scratch,
    );

    // UltraFast takes the palette of every group that has one: pricing the
    // plain channels as well is a tenth of its palette frames and changes
    // 0.01 % of their bytes. Fastest keeps the comparison (a line-art page
    // grew 5 % without it).
    if speed == crate::Speed::UltraFast {
        return Some((palette, price.index_cost));
    }
    let plain_predictors: Vec<u32> = if speed.effort().predictor_search {
        (0..nb_chans)
            .map(|chan| {
                if chan < num_color {
                    let plane = linear.plane_data(chan);
                    choose_predictor_for_rows(
                        |y| &plane[(y0 + y) * xsize + x0..][..palette.w],
                        palette.w,
                        palette.h,
                        use_wp,
                    )
                } else {
                    let alpha = alpha.expect("alpha channel must exist");
                    let mut cost = SqueezePredictorCost::default();
                    add_alpha_predictor_cost(
                        &mut cost, alpha, xsize, x0, y0, palette.w, palette.h, use_wp,
                    );
                    cost.predictor(use_wp)
                }
            })
            .collect()
    } else {
        vec![fixed_predictor(use_wp); nb_chans]
    };
    let plain_lz = tokenize_runs_with_wp(
        linear,
        alpha,
        xsize,
        x0,
        y0,
        palette.w,
        palette.h,
        num_color,
        &plain_predictors,
        grad_pack_fn,
        scratch,
        WpParams::DEFAULT,
        None,
        None,
    );
    let mut plain_stream = BitWriter::new();
    write_local_lz_stream(
        &plain_lz,
        &plain_predictors,
        nb_chans,
        min_symbol,
        speed,
        scratch,
        &mut plain_stream,
    );
    let plain_bits = plain_stream.bits_written() + 2; // zero-transform count

    (price.bits < plain_bits).then_some((palette, price.index_cost))
}

/// The flat path's builder: the original 256-color cap.
fn build_local_palette_group(
    linear: &Image3Si,
    alpha: Option<&AlphaPlane>,
    num_color: usize,
    xsize: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> Option<LocalPaletteGroup> {
    build_local_palette_group_limited(
        linear,
        alpha,
        num_color,
        xsize,
        x0,
        y0,
        w,
        h,
        FLAT_LOCAL_PALETTE_MAX_COLORS,
    )
}

/// A gray group codes as many indices as samples, so its palette pays only
/// where its levels leave gaps: at most this share of their span is used.
const GRAY_LEVELS_MAX_SPAN_SHARE: (usize, usize) = (15, 16);

/// Longest span of gray levels a group's palette is looked for in.
const GRAY_LEVELS_MAX_SPAN: usize = 1 << 16;

/// The palette of a gray group without alpha: its levels, ascending, when
/// they leave gaps (`GRAY_LEVELS_MAX_SPAN_SHARE`). No hashing: the levels
/// are found in a table over their span.
fn build_gray_levels_group(
    linear: &Image3Si,
    xsize: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    max_colors: usize,
) -> Option<LocalPaletteGroup> {
    let plane = linear.plane_data(0);
    let samples = || (y0..y0 + h).flat_map(|y| &plane[y * xsize + x0..][..w]);
    let (lo, hi) = samples().fold((i32::MAX, i32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let span = usize::try_from(i64::from(hi) - i64::from(lo) + 1).ok()?;
    if span > GRAY_LEVELS_MAX_SPAN {
        return None;
    }
    const ABSENT: u16 = u16::MAX;
    let mut rank = vec![ABSENT; span];
    for &v in samples() {
        rank[(v - lo) as usize] = 0;
    }
    let mut palette = Vec::new();
    for (level, rank) in rank.iter_mut().enumerate() {
        if *rank != ABSENT {
            *rank = palette.len() as u16;
            palette.push(lo + level as i32);
        }
    }
    let nb_colors = palette.len();
    let (num, den) = GRAY_LEVELS_MAX_SPAN_SHARE;
    if nb_colors > max_colors || nb_colors * den > span * num || nb_colors + 16 >= w * h {
        return None;
    }
    let indices = samples().map(|&v| rank[(v - lo) as usize]).collect();
    Some(LocalPaletteGroup {
        palette,
        indices,
        nb_colors,
        w,
        h,
    })
}

pub(in crate::lossless) fn build_local_palette_group_limited(
    linear: &Image3Si,
    alpha: Option<&AlphaPlane>,
    num_color: usize,
    xsize: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    max_colors: usize,
) -> Option<LocalPaletteGroup> {
    if num_color == 1 && alpha.is_none() {
        return build_gray_levels_group(linear, xsize, x0, y0, w, h, max_colors);
    }
    let num_c = num_color + usize::from(alpha.is_some());
    let num_pixels = w * h;
    // Most photographic groups exceed the palette limit almost immediately.
    // Probe only the distinct set first, avoiding a full-group tuple allocation
    // on that overwhelmingly common rejection path.
    // Palette indices come from the sorted colors below, independently of
    // hash-table iteration order. Reuse the global palette's cheap hasher.
    let mut seen = ColorMap::<()>::with_capacity_and_hasher(max_colors + 1, Default::default());
    let mut previous = None;
    if !visit_group_colors(linear, alpha, num_color, xsize, x0, y0, w, h, |color| {
        if previous != Some(color) {
            seen.entry(color).or_insert(());
            previous = Some(color);
        }
        seen.len() <= max_colors
    }) {
        return None;
    }

    let nb_colors = seen.len();
    // Palette coding replaces `num_c * num_pixels` samples with one index per
    // pixel plus `num_c * nb_colors` palette samples. Leave a small margin for
    // the transform header and altered entropy statistics.
    let palette_samples = num_pixels + num_c * nb_colors + 16;
    if nb_colors == 0 || palette_samples >= num_c * num_pixels {
        return None;
    }

    let mut colors: Vec<[i32; 4]> = seen.keys().copied().collect();
    colors.sort_unstable();
    let mut index_of = ColorMap::<i32>::with_capacity_and_hasher(nb_colors, Default::default());
    let mut palette = vec![0i32; num_c * nb_colors];
    for (index, color) in colors.iter().enumerate() {
        index_of.insert(*color, index as i32);
    }
    for (c, row) in palette.chunks_exact_mut(nb_colors).enumerate() {
        for (value, color) in row.iter_mut().zip(&colors) {
            *value = color[c];
        }
    }
    let mut indices = Vec::with_capacity(num_pixels);
    let mut previous = ([0; 4], -1);
    visit_group_colors(linear, alpha, num_color, xsize, x0, y0, w, h, |color| {
        if previous.1 < 0 || previous.0 != color {
            previous = (color, index_of[&color]);
        }
        indices.push(previous.1 as u16);
        true
    });

    Some(LocalPaletteGroup {
        palette,
        indices,
        nb_colors,
        w,
        h,
    })
}

/// Index orders of a group palette besides the color sort it was built
/// with, as `order[canonical] = index`: the spatial co-occurrence chain and
/// its 2-opt/Or-opt tour (when the tour changed it). Gradient predictors
/// on the index image only work when adjacent indices are adjacent in the
/// image, which a color sort cannot know.
pub(in crate::lossless) fn local_palette_order_candidates(
    group: &LocalPaletteGroup,
    or_opt_segment: usize,
) -> Vec<Vec<i32>> {
    let n = group.nb_colors;
    if n < 3 {
        return Vec::new();
    }
    // Gray entries (a gray frame's, or both chroma rows zero) are sorted by
    // value already, the order a gradient predictor wants; the tour over a
    // scan's ~200 grays took most of a Fast encode.
    if group.palette.len() < 3 * n || group.palette[n..3 * n].iter().all(|&v| v == 0) {
        return Vec::new();
    }
    let cooc = index_cooccurrence(&group.indices, group.w, group.h, n);
    let chain = cooccurrence_chain_path(&cooc);
    let tour = improve_chain_tour(&cooc, chain.clone(), or_opt_segment);
    let mut orders = vec![order_of_path(&chain)];
    if tour != chain {
        orders.push(order_of_path(&tour));
    }
    // Both callers already price the color-sorted order.
    orders.retain(|order| order.iter().enumerate().any(|(i, &v)| v as usize != i));
    orders
}

/// Re-indexes the group's palette and index image by `order`.
pub(in crate::lossless) fn apply_palette_order(group: &mut LocalPaletteGroup, order: &[i32]) {
    let n = group.nb_colors;
    let num_c = group.palette.len() / n;
    for v in group.indices.iter_mut() {
        *v = order[*v as usize] as u16;
    }
    let old = std::mem::replace(&mut group.palette, vec![0; num_c * n]);
    for c in 0..num_c {
        for (canonical, &index) in order.iter().enumerate() {
            group.palette[c * n + index as usize] = old[c * n + canonical];
        }
    }
}

/// Returns a reordered palette when the index-plane estimator prefers it
/// to the color sort. The learned-tree path races the result against the
/// original using a first-stage learn.
pub(in crate::lossless) fn ordered_local_palette(
    group: &LocalPaletteGroup,
) -> Option<LocalPaletteGroup> {
    let n = group.nb_colors;
    let orders = local_palette_order_candidates(group, TOUR_OR_OPT_SEGMENT);
    if orders.is_empty() {
        return None;
    }
    let entropy_of_hist = selected_entropy_of_hist_fn();
    let identity: Vec<i32> = (0..n as i32).collect();
    let mut best_cost =
        index_cost_rows(&group.indices, group.w, 0, group.h, &identity, n).cost(entropy_of_hist);
    let mut best = None;
    for order in &orders {
        let cost =
            index_cost_rows(&group.indices, group.w, 0, group.h, order, n).cost(entropy_of_hist);
        if cost < best_cost {
            best_cost = cost;
            best = Some(order);
        }
    }
    let order = best?;
    let mut reordered = group.clone();
    apply_palette_order(&mut reordered, order);
    Some(reordered)
}

/// Group step of the local-palette frame's plain-channel predictor costs
/// under `local_palette_predictors` alone.
const PLAIN_PREDICTOR_GROUP_STEP: usize = 4;

#[allow(clippy::too_many_arguments)]
pub(in crate::lossless) fn try_encode_local_palette_multi_group(
    linear: &Image3Si,
    alpha: Option<&AlphaPlane>,
    num_color: usize,
    xsize: usize,
    ysize: usize,
    xsize_groups: usize,
    ysize_groups: usize,
    num_dc_groups: usize,
    min_symbol: u32,
    grad_pack_fn: GradPackInteriorFn,
    speed: crate::Speed,
    use_wp: bool,
    ans: bool,
    frame_kind: ModularFrameKind<'_>,
    layout: GroupLayout,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    writer: &mut BitWriter,
) -> bool {
    let nb_chans = num_color + usize::from(alpha.is_some());
    // A palette group codes two channels, its palette and its indices: a
    // gray frame without alpha, one channel of its own, has a context for
    // each, and its plain groups code their channel under the first.
    let tree_chans = nb_chans.max(2);
    let plain_context_shift = (tree_chans - nb_chans) as u32;
    let num_ac_groups = xsize_groups * ysize_groups;
    // Index samples are bytes, so these residual histograms stay small.
    // Merge only accepted palettes while their group costs are still available;
    // do not retain one set of histograms per group or serialize group scoring.
    let pooled_index_cost = std::sync::Mutex::new(SqueezePredictorCost::default());
    let palettes = if speed.effort().local_palette_select {
        let palettes = pool.steal_map(scratch, num_ac_groups, |group_index, _scratch| {
            let gx = group_index % xsize_groups;
            let gy = group_index / xsize_groups;
            let x0 = gx * GROUP_DIM;
            let y0 = gy * GROUP_DIM;
            let w = GROUP_DIM.min(xsize - x0);
            let h = GROUP_DIM.min(ysize - y0);
            build_local_palette_group(linear, alpha, num_color, xsize, x0, y0, w, h)
        });
        let palette_pixels: usize = palettes
            .iter()
            .flatten()
            .map(|palette| palette.w * palette.h)
            .sum();
        if !local_palette_coverage_is_sufficient(palette_pixels, xsize * ysize) {
            return false;
        }

        pool.steal_map(scratch, num_ac_groups, |group_index, scratch| {
            let palette = palettes[group_index].clone()?;
            let gx = group_index % xsize_groups;
            let gy = group_index / xsize_groups;
            let (palette, index_cost) = local_palette_is_better(
                palette,
                linear,
                alpha,
                num_color,
                xsize,
                gx * GROUP_DIM,
                gy * GROUP_DIM,
                min_symbol,
                grad_pack_fn,
                speed,
                use_wp,
                scratch,
            )?;
            pooled_index_cost
                .lock()
                .unwrap()
                .costs
                .merge(&index_cost.costs);
            Some(palette)
        })
    } else {
        pool.steal_map(scratch, num_ac_groups, |group_index, scratch| {
            let gx = group_index % xsize_groups;
            let gy = group_index / xsize_groups;
            let x0 = gx * GROUP_DIM;
            let y0 = gy * GROUP_DIM;
            let w = GROUP_DIM.min(xsize - x0);
            let h = GROUP_DIM.min(ysize - y0);
            let palette = build_local_palette_group(linear, alpha, num_color, xsize, x0, y0, w, h)?;
            local_palette_is_better(
                palette,
                linear,
                alpha,
                num_color,
                xsize,
                x0,
                y0,
                min_symbol,
                grad_pack_fn,
                speed,
                use_wp,
                scratch,
            )
            .map(|(palette, _)| palette)
        })
    };
    if !palettes.iter().any(Option::is_some) {
        return false;
    }

    // The global MA tree sees group-local channel slots. Pool predictor costs
    // for palette/index channels and ordinary YCoCg(A) channels by those slots.
    let predictors: Vec<u32> = if speed.effort().predictor_search
        || speed.effort().local_palette_predictors
    {
        // Without `predictor_search` the plain channels are costed on a
        // diagonal of every `PLAIN_PREDICTOR_GROUP_STEP`-th group.
        let plain_step = if speed.effort().predictor_search {
            1
        } else {
            PLAIN_PREDICTOR_GROUP_STEP
        };
        // Without `predictor_search` no index costs were pooled. A gray
        // frame samples them here: its index slot is otherwise costed on
        // the alpha of its plain groups alone, a predictor for a mask's
        // edges (an aerial photograph under a round mask: 6.3 % larger
        // than at the tier below).
        let sample_indices = num_color == 1 && !speed.effort().predictor_search;
        // Split the remaining palette-meta and plain-channel work by group.
        // Each crop still resets WP; integer histogram merging leaves the
        // final costs and predictor tie-breaking unchanged.
        let tasks = pool
            .num_threads()
            .min(SLOW_DEEP_LZ_MAX_THREADS)
            .min(num_ac_groups)
            .max(1);
        let groups_per_task = num_ac_groups.div_ceil(tasks);
        let parts = pool.steal_map(scratch, tasks, |task, _scratch| {
            let mut costs: [SqueezePredictorCost; 4] =
                std::array::from_fn(|_| SqueezePredictorCost::default());
            let begin = task * groups_per_task;
            let end = (begin + groups_per_task).min(num_ac_groups);
            for group_index in begin..end {
                let palette = &palettes[group_index];
                let sampled = (group_index % xsize_groups + group_index / xsize_groups)
                    .is_multiple_of(plain_step);
                for (slot, cost) in costs[..tree_chans].iter_mut().enumerate() {
                    if let Some(palette) = palette {
                        if slot == 0 {
                            cost.add_rows(
                                |y| &palette.palette[y * palette.nb_colors..][..palette.nb_colors],
                                palette.nb_colors,
                                nb_chans,
                                use_wp,
                            );
                        } else if slot == 1 && sample_indices && sampled {
                            cost.add_rows(
                                |y| &palette.indices[y * palette.w..][..palette.w],
                                palette.w,
                                palette.h,
                                use_wp,
                            );
                        }
                        // Slot 1 already includes accepted palette indices.
                        continue;
                    }
                    if !sampled {
                        continue;
                    }

                    let gx = group_index % xsize_groups;
                    let gy = group_index / xsize_groups;
                    let x0 = gx * GROUP_DIM;
                    let y0 = gy * GROUP_DIM;
                    let w = GROUP_DIM.min(xsize - x0);
                    let h = GROUP_DIM.min(ysize - y0);
                    if slot >= nb_chans {
                        continue;
                    }
                    if slot < num_color {
                        let plane = linear.plane_data(slot);
                        cost.add_rows(|y| &plane[(y0 + y) * xsize + x0..][..w], w, h, use_wp);
                    } else {
                        let alpha = alpha.expect("alpha slot requires alpha channel");
                        add_alpha_predictor_cost(cost, alpha, xsize, x0, y0, w, h, use_wp);
                    }
                }
            }
            costs
        });
        let mut costs: [SqueezePredictorCost; 4] =
            std::array::from_fn(|_| SqueezePredictorCost::default());
        costs[1] = pooled_index_cost.into_inner().unwrap();
        for part in parts {
            for (cost, part) in costs.iter_mut().zip(part) {
                cost.costs.merge(&part.costs);
            }
        }
        costs[..tree_chans]
            .iter()
            .map(|cost| cost.predictor(use_wp))
            .collect()
    } else {
        vec![fixed_predictor(use_wp); tree_chans]
    };

    let distance_ctx = tree_chans as u32;
    let group_lz_tokens: Vec<Vec<LzToken>> = {
        let deep_lz = speed
            .effort()
            .lz_deep
            .then(|| DeepLzScratchPool::new(group_lz_threads(speed, pool)));
        pool.steal_map_with_threads(
            scratch,
            num_ac_groups,
            group_lz_threads(speed, pool),
            |group_index, scratch| {
                if let Some(palette) = &palettes[group_index] {
                    let capacity = nb_chans * palette.nb_colors + palette.w * palette.h;
                    if let Some(deep_lz) = &deep_lz {
                        let mut tokens = Vec::with_capacity(capacity);
                        palette.tokenize(
                            tree_chans,
                            &predictors,
                            grad_pack_fn,
                            &mut scratch.gradient,
                            &mut tokens,
                        );
                        deep_lz.with_depth(|depth| {
                            lz77_compress_for_speed_with_depth(
                                &tokens,
                                distance_ctx,
                                speed,
                                depth,
                                None,
                                scratch,
                            )
                        })
                    } else {
                        let mut runs = RunLzWriter::with_capacity(capacity.min(16 * 1024));
                        palette.tokenize(
                            tree_chans,
                            &predictors,
                            grad_pack_fn,
                            &mut scratch.gradient,
                            &mut runs,
                        );
                        runs.finish()
                    }
                } else {
                    let gx = group_index % xsize_groups;
                    let gy = group_index / xsize_groups;
                    let x0 = gx * GROUP_DIM;
                    let y0 = gy * GROUP_DIM;
                    let w = GROUP_DIM.min(xsize - x0);
                    let h = GROUP_DIM.min(ysize - y0);
                    if speed.effort().lz_deep {
                        let mut channel_tokens = tokenize_channels_with_wp(
                            linear,
                            alpha,
                            xsize,
                            ysize,
                            x0,
                            y0,
                            w,
                            h,
                            num_color,
                            &predictors,
                            grad_pack_fn,
                            pool,
                            scratch,
                            WpParams::DEFAULT,
                            None,
                            None,
                        );
                        for token in channel_tokens.iter_mut().flatten() {
                            token.context += plain_context_shift;
                        }
                        deep_lz.as_ref().unwrap().with_depth(|depth| {
                            lz77_compress_channels_for_speed_with_depth(
                                channel_tokens,
                                distance_ctx,
                                speed,
                                depth,
                                scratch,
                            )
                        })
                    } else {
                        let mut runs = tokenize_runs_with_wp(
                            linear,
                            alpha,
                            xsize,
                            x0,
                            y0,
                            w,
                            h,
                            num_color,
                            &predictors,
                            grad_pack_fn,
                            scratch,
                            WpParams::DEFAULT,
                            None,
                            None,
                        );
                        for token in &mut runs {
                            token.raise_context(plain_context_shift);
                        }
                        runs
                    }
                }
            },
        )
    };
    // Only transform metadata is needed after tokenization. Release palette
    // planes before allocating entropy tables and serialized group sections.
    let palette_sizes: Vec<_> = palettes
        .into_iter()
        .map(|palette| palette.map(|palette| palette.nb_colors))
        .collect();

    let code = if ans {
        build_lz_pixel_code_ans(
            speed.effort().lz_exhaustive_entropy(),
            group_lz_tokens.iter().map(Vec::as_slice),
            tree_chans,
            min_symbol,
            speed.effort().lz_refined_entropy,
            true,
            &mut scratch.lz_entropy,
            &mut scratch.huffman_pool,
        )
    } else {
        build_lz_pixel_code(
            speed.effort().lz_exhaustive_entropy(),
            group_lz_tokens.iter().map(Vec::as_slice),
            tree_chans,
            min_symbol,
            speed.effort().lz_refined_entropy,
            &mut scratch.lz_entropy,
            &mut scratch.huffman_pool,
        )
    };

    write_frame_header_modular_kind(alpha.is_some(), frame_kind, layout, writer);
    let num_sections = 1 + num_dc_groups + 1 + num_ac_groups;
    let mut sections: Vec<BitWriter> = (0..num_sections).map(|_| BitWriter::new()).collect();

    crate::lossless::header::write_dc_quant(frame_kind, &mut sections[0]);
    sections[0].write(1, 1); // has global tree
    write_local_tree_lz77(
        &predictors,
        &code,
        min_symbol,
        &mut scratch.huffman_pool,
        &mut sections[0],
    );
    sections[0].write(1, 1); // use_global_tree
    sections[0].write(1, 1); // wp_default
    write_modular_transforms(nb_chans, 6, &mut sections[0]);
    // An empty global stream still carries its ANS state: jxl-oxide reads it.
    write_lz_section::<LzToken>(&[], distance_ctx, &code, min_symbol, &mut sections[0]);
    sections[0].zero_pad_to_byte();

    for section in sections[1..num_dc_groups + 1].iter_mut() {
        section.write(1, 1);
        section.write(1, 1);
        section.write(2, 0);
        section.zero_pad_to_byte();
    }

    let ac_global_idx = 1 + num_dc_groups;
    sections[ac_global_idx].write(1, 1);
    sections[ac_global_idx].write(1, 1);
    sections[ac_global_idx].zero_pad_to_byte();

    write_lz_groups_with_header(
        &group_lz_tokens,
        &[],
        &code,
        distance_ctx,
        min_symbol,
        pool,
        &mut sections[2 + num_dc_groups..],
        |group_index, section| {
            section.write(1, 1); // use_global_tree
            section.write(1, 1); // wp_default
            if let Some(nb_colors) = palette_sizes[group_index] {
                write_palette_transform(nb_chans as u32, nb_colors as u32, section);
            } else {
                section.write(2, 0); // no local transforms
            }
        },
    );

    writer.write(1, 0); // no TOC permutation
    writer.zero_pad_to_byte();
    for section in &sections {
        write_toc_entry(section.bits_written() / 8, writer);
    }
    writer.zero_pad_to_byte();
    writer.append_byte_aligned(&mut sections);
    writer.zero_pad_to_byte();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_pixels_bound_the_groups_a_palette_could_take() {
        // Left group: two colors. Right group: a new color at every pixel.
        // Bottom-left group: many colors, but only on rows the probe skips.
        let (w, h) = (2 * GROUP_DIM, GROUP_DIM + 16);
        let mut image = Image3Si::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x >= GROUP_DIM {
                    (x + y * w) as i32
                } else if y >= GROUP_DIM && y % CANDIDATE_ROW_STEP != 0 {
                    (x * 7 + y) as i32
                } else {
                    (x / 64 % 2) as i32
                };
                for c in 0..3 {
                    image.plane_row_mut(c, y)[x] = v >> (8 * c);
                }
            }
        }
        let pool = ThreadPool::new_lossless(1);
        let candidates = local_palette_candidate_pixels(
            &image,
            3,
            w,
            h,
            2,
            2,
            &pool,
            &mut CoderScratch::lossless(),
        );
        assert_eq!(candidates, GROUP_DIM * GROUP_DIM + GROUP_DIM * 16);
        // The exact builder takes the first group and rejects the third.
        let exact = |x0, y0, gh| {
            build_local_palette_group(&image, None, 3, w, x0, y0, GROUP_DIM, gh).is_some()
        };
        assert!(exact(0, 0, GROUP_DIM));
        assert!(!exact(GROUP_DIM, 0, GROUP_DIM));
        assert!(!exact(0, GROUP_DIM, 16));
    }
}
