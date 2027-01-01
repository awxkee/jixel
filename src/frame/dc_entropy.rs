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

//! Select and refine the static, learned or MA-learned global DC entropy code.

use super::dc_tokens::{
    DC_PREDICTOR_GRADIENT, DC_PREDICTOR_WEIGHTED, DcTreeChoice, choose_dc_predictors,
    choose_dc_predictors_from_counts, collect_dc_channel_tokens, collect_dc_tokens_with_gradient,
    count_dc_channel, write_context_tree, write_tree_tokens,
};
use super::metadata::collect_ac_metadata_tokens;
use crate::bit_writer::BitWriter;
use crate::coder_scratch::{CoderScratch, DcPredictorScratch};
use crate::dc_group_data::DcGroupData;
use crate::encoding_context::EncodingContext;
use crate::entropy::{EntropyCode, OwnedEntropyCode, Token, f_log2, write_entropy_code};
use crate::static_entropy_codes::K_NUM_DC_CONTEXTS;
use crate::thread_pool::ThreadPool;
use crate::weighted_predictor::{WpParams, WpState};

pub(crate) struct DcEntropy {
    pub(crate) tree: DcTreeChoice,
    pub(crate) dc: Vec<Vec<Token>>,
    pub(crate) meta: Vec<Vec<Token>>,
    pub(crate) code: OwnedEntropyCode,
    pub(crate) refinement: Option<crate::entropy::AnsRefinement>,
    /// Weighted-predictor parameters of the DC streams (their GroupHeaders).
    pub(crate) wp_params: WpParams,
    /// The MA-learned DC tree, for a re-run under other predictor parameters.
    pub(crate) ma_tree: Option<MaDcTrees>,
    /// Context id per node of the written DC tree and the predictor offset
    /// per node (empty without the MA arm).
    pub(crate) ma_leaf_ctx: Vec<u32>,
    pub(crate) ma_offsets: Vec<i32>,
}

impl DcEntropy {
    /// Bits of the DC-global tree and code headers plus the DC and metadata
    /// payload estimate: what one choice of predictor parameters costs.
    pub(crate) fn bits(&self, num_dc_groups: usize, scratch: &mut CoderScratch) -> u64 {
        self.bits_with(num_dc_groups, scratch, &self.dc, self.wp_params, &self.code)
    }

    /// `bits` with other DC tokens and predictor parameters under this
    /// entropy's tree and metadata tokens.
    pub(crate) fn bits_with(
        &self,
        num_dc_groups: usize,
        scratch: &mut CoderScratch,
        dc: &[Vec<Token>],
        wp_params: WpParams,
        code: &OwnedEntropyCode,
    ) -> u64 {
        // Every DC group writes its own WP header. The tree and the entropy
        // code headers are shared by the groups.
        let mut wp_header = BitWriter::new();
        crate::weighted_predictor::write_wp_header(wp_params, &mut wp_header);
        let mut w = BitWriter::new();
        match &self.tree {
            DcTreeChoice::Static(grad) => {
                write_context_tree(num_dc_groups, grad, &mut scratch.huffman_pool, &mut w);
            }
            DcTreeChoice::Learned(tokens) => {
                write_tree_tokens(tokens, &mut scratch.huffman_pool, &mut w);
            }
        }
        write_entropy_code(&code.as_ref(), &mut scratch.huffman_pool, &mut w);
        (wp_header.bits_written() as u64) * (num_dc_groups as u64)
            + w.bits_written() as u64
            + crate::entropy::estimate_ac_plain_bits(
                dc.iter()
                    .map(Vec::as_slice)
                    .chain(self.meta.iter().map(Vec::as_slice)),
                code,
            )
    }

    /// The DC tokens of every group through this entropy's MA-learned tree
    /// under `wp_params` (or the current DC values under the same
    /// parameters), numbered and offset as the written tree has them.
    /// `None` without the MA arm.
    pub(crate) fn dc_tokens_under(
        &self,
        ctx: &EncodingContext,
        scratch: &mut CoderScratch,
        dc_datas: &[DcGroupData],
        wp_params: WpParams,
    ) -> Option<Vec<Vec<Token>>> {
        let trees = self.ma_tree.as_ref()?;
        if self.ma_leaf_ctx.is_empty() {
            return None;
        }
        let groups = dc_planes(dc_datas);
        let pool = &ctx.thread_pool;
        if self.ma_offsets.iter().all(|&o| o == 0) {
            return Some(tokenize_streams(
                pool,
                scratch,
                &groups,
                &trees.dc,
                &self.ma_leaf_ctx,
                wp_params,
            ));
        }
        // Each written context belongs to one leaf. Move its offset to
        // context order so we can emit the final residual and context together.
        let mut context_offsets = vec![0; self.code.context_map.len()];
        for (&ctx, &offset) in self.ma_leaf_ctx.iter().zip(&self.ma_offsets) {
            if ctx != u32::MAX {
                context_offsets[ctx as usize] = offset;
            }
        }
        Some(tokenize_streams_with_offsets(
            pool,
            scratch,
            &groups,
            &trees.dc,
            &self.ma_leaf_ctx,
            &context_offsets,
            wp_params,
        ))
    }

    /// Reuse the current tokens when only the WP header changes and the
    /// selected MA tree uses neither the weighted predictor nor its error.
    pub(super) fn dc_tokens_with_wp(
        &self,
        ctx: &EncodingContext,
        scratch: &mut CoderScratch,
        dc_datas: &[DcGroupData],
        params: WpParams,
    ) -> Option<std::borrow::Cow<'_, [Vec<Token>]>> {
        use crate::ma_tree::{MaNode, PRED_WEIGHTED};

        let trees = self.ma_tree.as_ref()?;
        if self.ma_leaf_ctx.is_empty() {
            return None;
        }
        let uses_wp = trees.dc.nodes.iter().any(|node| match *node {
            MaNode::Split { prop, .. } => prop == 15,
            MaNode::Leaf { pred, .. } => pred as usize == PRED_WEIGHTED,
        });
        if uses_wp {
            self.dc_tokens_under(ctx, scratch, dc_datas, params)
                .map(std::borrow::Cow::Owned)
        } else {
            Some(std::borrow::Cow::Borrowed(&self.dc))
        }
    }

    /// Recount the finished code with replacement DC tokens and refine it
    /// from the current context map and configurations. The tree and
    /// metadata tokens are shared with the incumbent.
    pub(super) fn warmed_code(
        &self,
        ctx: &EncodingContext,
        scratch: &mut CoderScratch,
        dc: &[Vec<Token>],
    ) -> Option<OwnedEntropyCode> {
        let streams = dc
            .iter()
            .map(Vec::as_slice)
            .chain(self.meta.iter().map(Vec::as_slice));
        crate::entropy::recount_entropy_code(
            &self.code,
            streams,
            // Fast reuses this code for both the weighted-predictor race
            // and tree-priced rounding. The incumbent is already refined
            // for nearly the same tokens, so a same-configuration batch
            // is within 0.02% of the full refinement at a third of its time.
            if ctx.speed.effort().dc_rdoq {
                crate::entropy::AnsRefinement::Slow
            } else {
                crate::entropy::AnsRefinement::Fast { recluster: false }
            },
            &ctx.thread_pool,
            scratch,
        )
    }

    pub(super) fn warm_current_dc(
        &mut self,
        ctx: &EncodingContext,
        scratch: &mut CoderScratch,
    ) -> bool {
        let Some(code) = self.warmed_code(ctx, scratch, &self.dc) else {
            return false;
        };
        self.code = code;
        true
    }

    #[cfg(feature = "extraslow")]
    pub(super) fn retokenize_and_warm(
        &mut self,
        ctx: &EncodingContext,
        scratch: &mut CoderScratch,
        dc_datas: &[DcGroupData],
    ) -> bool {
        let Some(dc) = self.dc_tokens_under(ctx, scratch, dc_datas, self.wp_params) else {
            return false;
        };
        let Some(code) = self.warmed_code(ctx, scratch, &dc) else {
            return false;
        };
        self.dc = dc;
        self.code = code;
        true
    }
}

/// Proxy bits of the static DC arm under `params`: the DC tokens with the
/// per-leaf predictor flips, priced as order-0 Shannon bits per context
/// plus the raw bits. The metadata streams do not depend on the parameters
/// and are left out. Ranks candidates against each other; the exact
/// pipeline prices the finalist. (Pricing through the frame's MA-learned
/// tree instead was tried: the tree learned under the default parameters
/// favors them and the fit stalls.)
pub(crate) fn dc_wp_proxy_bits(
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    dc_datas: &[DcGroupData],
    params: WpParams,
) -> f64 {
    DcWpProxy::new(pool, dc_datas).bits(scratch, params)
}

struct DcWpProxy<'a> {
    pool: &'a ThreadPool,
    dc_datas: &'a [DcGroupData],
    parts: Vec<(DcPredictorScratch, WpState)>,
    zero_channels: Vec<bool>,
}

impl<'a> DcWpProxy<'a> {
    fn new(pool: &'a ThreadPool, dc_datas: &'a [DcGroupData]) -> Self {
        let samples: usize = dc_datas
            .iter()
            .map(|d| {
                (0..3)
                    .map(|c| d.quant_dc.plane(c).as_slice().len())
                    .sum::<usize>()
            })
            .sum();
        // Each part has two histogram banks to clear and merge. On small DC
        // planes, one part costs less than splitting that work among workers.
        const MIN_SAMPLES_PER_PART: usize = 4096;
        let num_parts = (samples / MIN_SAMPLES_PER_PART)
            .max(1)
            .min(pool.num_threads())
            .min((dc_datas.len() * 3).max(1));
        let parts = (0..num_parts)
            .map(|_| (DcPredictorScratch::default(), WpState::new(0)))
            .collect();
        let zero_channels = dc_datas
            .iter()
            .flat_map(|group| {
                (0..3).map(|c| group.quant_dc.plane(c).as_slice().iter().all(|&v| v == 0))
            })
            .collect();
        Self {
            pool,
            dc_datas,
            parts,
            zero_channels,
        }
    }

    fn bits(&mut self, scratch: &mut CoderScratch, params: WpParams) -> f64 {
        let num_parts = self.parts.len();
        self.pool
            .steal_for_each_mut(scratch, &mut self.parts, |i, (hist, wp), _| {
                hist.clear();
                for channel in (i..self.dc_datas.len() * 3).step_by(num_parts) {
                    let plane = self.dc_datas[channel / 3].quant_dc.plane(channel % 3);
                    count_dc_channel(plane, params, wp, hist, self.zero_channels[channel]);
                }
            });
        let ((hist, _), others) = self.parts.split_first_mut().expect("at least one WP part");
        for (part, _) in others {
            hist.merge(part);
        }
        dc_wp_histogram_bits(hist)
    }
}

fn dc_wp_histogram_bits(hist: &DcPredictorScratch) -> f64 {
    let flips = choose_dc_predictors_from_counts(hist);
    // The predictor choice has already counted both streams. Take the
    // selected row for each context and keep the proxy's overflow bin.
    const OVERFLOW_SYMBOL: usize = 63;
    let slots: [usize; K_NUM_DC_CONTEXTS] =
        std::array::from_fn(|ctx| ctx + usize::from(flips[ctx]) * K_NUM_DC_CONTEXTS);
    let raw_bits: u64 = slots.iter().map(|&i| hist.extra[i]).sum();
    let mut bits = raw_bits as f64;
    for slot in slots {
        let (head, tail) = hist.counts[slot].split_at(OVERFLOW_SYMBOL);
        let overflow: u64 = tail.iter().map(|&n| u64::from(n)).sum();
        let counts = || head.iter().map(|&n| u64::from(n)).chain([overflow]);
        let total: u64 = counts().sum();
        if total == 0 {
            continue;
        }
        let total = total as f64;
        bits += counts()
            .filter(|&c| c != 0)
            .map(|c| c as f64 * f_log2(total / c as f64))
            .sum::<f64>();
    }
    bits
}

#[cfg(test)]
#[test]
fn learned_trace_tokens_include_changed_reference_planes() {
    use super::dc_rdo::{LearnedDcRates, refine_dc_rounding_learned};
    use crate::color_correlation::CflFrame;
    use crate::entropy::{Histogram, build_ans_code_parts, build_entropy_code_no_cluster};
    use crate::image::Plane;
    use crate::ma_tree::{LearnedTree, MaNode};

    // Luma changes from alternating ±1 to zero. The unchanged X levels
    // must now use the other branch of the reference-plane split.
    let tree = LearnedTree {
        nodes: vec![
            MaNode::Split {
                prop: 16,
                val: 0,
                gt: 1,
                le: 2,
            },
            MaNode::Leaf { pred: 0, offset: 0 },
            MaNode::Leaf { pred: 6, offset: 0 },
        ],
        est_bits: 0.0,
        flat_bits: 0.0,
    };
    let mut code = build_entropy_code_no_cluster(&[Token::new(0, 0)], 1, &mut Vec::new());
    let mut hist = Histogram::new();
    for _ in 0..128 {
        hist.add(0);
    }
    for symbol in 1..16 {
        hist.add(symbol);
    }
    code.ans_histograms = build_ans_code_parts(&[hist], false).0;
    code.use_prefix_code = false;
    code.context_map = vec![0, 0];
    let rates = LearnedDcRates {
        tree: &tree,
        leaf_ctx: &[u32::MAX, 1, 0],
        offsets: &[0, 1, 0],
        code: &code,
        wp_params: WpParams::DEFAULT,
    };
    let mut groups = [(1, 3), (17, 5), (65, 64)].map(|(w, h)| {
        let mut dc = DcGroupData::new(w, h).unwrap();
        dc.source_dc_x = Some(Plane::new(w, h));
        dc.source_dc_y = Some(Plane::new(w, h));
        dc.source_dc_b = Some(Plane::new(w, h));
        for (i, q) in dc
            .quant_dc
            .plane_mut(1)
            .as_mut_slice()
            .iter_mut()
            .enumerate()
        {
            *q = if i % 2 == 0 { 1 } else { -1 };
        }
        dc
    });
    let pool = ThreadPool::new(if cfg!(target_family = "wasm") { 1 } else { 2 });
    let mut scratch = CoderScratch::default();
    let mut tokenize = |groups: &[DcGroupData]| {
        tokenize_streams_with_offsets(
            &pool,
            &mut scratch,
            &dc_planes(groups),
            &tree,
            rates.leaf_ctx,
            &[0, 1],
            rates.wp_params,
        )
    };
    let mut tokens = tokenize(&groups);
    assert_eq!(tokens[0][3].context, 1);
    let params = super::quantization::compute_distance_params(2.0);
    for expected in [true, false] {
        let changed = refine_dc_rounding_learned(
            &mut groups,
            &params,
            0,
            CflFrame::XYB,
            false,
            &rates,
            &mut tokens,
            &pool,
        )
        .unwrap();
        assert_eq!(expected, changed);
        assert_eq!(tokens[0][3].context, 0);
        for (got, want) in tokens.iter().zip(tokenize(&groups)) {
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(want) {
                assert_eq!((a.context, a.value), (b.context, b.value));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn zero_dc_channels_match_tokenized_predictor_histograms() {
    let mut group = DcGroupData::new(31, 19).unwrap();
    for y in 0..19 {
        for (x, value) in group.quant_dc.plane_row_mut(1, y).iter_mut().enumerate() {
            *value = (y * 1567 + x * 3131) as i16;
        }
    }
    let groups = [group];
    let pool = ThreadPool::new(1);
    let mut scratch = CoderScratch::default();
    let mut proxy = DcWpProxy::new(&pool, &groups);
    assert_eq!(proxy.zero_channels, [true, false, true]);
    for params in WpParams::PRESETS {
        let (weighted, gradient) = collect_dc_tokens_with_gradient(
            &groups[0],
            &DC_PREDICTOR_WEIGHTED,
            &mut Vec::new(),
            false,
            true,
            params,
        );
        choose_dc_predictors(&[weighted], &[gradient], &mut scratch.dc_predictor);
        proxy.bits(&mut scratch, params);
        assert_eq!(proxy.parts[0].0.counts, scratch.dc_predictor.counts);
        assert_eq!(proxy.parts[0].0.extra, scratch.dc_predictor.extra);
    }
}

/// Coordinate descent over the eleven weighted-predictor parameters from
/// `start`, one unit per step, priced by [`dc_wp_proxy_bits`]. The start
/// matters: the default parameters are a proxy minimum on most frames, so
/// the caller passes its exact preset winner.
pub(crate) fn fit_dc_wp_params(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    dc_datas: &[DcGroupData],
    start: WpParams,
) -> WpParams {
    const ROUNDS: usize = 3;
    const COORDINATES: usize = 11;
    const P_MAX: i64 = 31;
    const W_MAX: u32 = 15;
    let mut best = start;
    let mut proxy = DcWpProxy::new(&ctx.thread_pool, dc_datas);
    let mut best_bits = proxy.bits(scratch, best);
    // A step can revisit the incumbent it just left or a candidate from
    // an earlier round. Prices depend only on the parameters and DC levels.
    let mut prices = Vec::with_capacity(1 + 2 * COORDINATES * ROUNDS);
    prices.push((best, best_bits));
    for _ in 0..ROUNDS {
        let mut improved = false;
        for coord in 0..COORDINATES {
            for delta in [-1i64, 1] {
                let mut candidate = best;
                if coord < 7 {
                    let v = candidate.p[coord] + delta;
                    if !(0..=P_MAX).contains(&v) {
                        continue;
                    }
                    candidate.p[coord] = v;
                } else {
                    let v = candidate.w[coord - 7] as i64 + delta;
                    if !(0..=i64::from(W_MAX)).contains(&v) {
                        continue;
                    }
                    candidate.w[coord - 7] = v as u32;
                }
                let bits = if let Some((_, bits)) = prices.iter().find(|(p, _)| *p == candidate) {
                    *bits
                } else {
                    let bits = proxy.bits(scratch, candidate);
                    prices.push((candidate, bits));
                    bits
                };
                if bits < best_bits {
                    best = candidate;
                    best_bits = bits;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    best
}

/// `wp_params` are the DC streams' weighted-predictor parameters; `ma_tree`
/// reuses an MA-learned DC tree from an earlier call (its splits stay valid
/// under other parameters, only the tokens change).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_dc_entropy(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    dc_datas: &[DcGroupData],
    num_dc_groups: usize,
    epf_sharpness: i32,
    use_dc_frame: bool,
    distance: f32,
    wp_params: WpParams,
    ma_tree: Option<&MaDcTrees>,
) -> DcEntropy {
    // Build adaptive DC entropy code from all DC + AC-metadata tokens.
    // Per-leaf DC predictor selection.
    let effort = ctx.speed.effort();
    // The learned tree splits on weighted-predictor errors.
    let dc_predictor_search = effort.dc_predictor_search || effort.dc_learned_tree;
    let dc_samples: usize = dc_datas
        .iter()
        .map(|d| {
            (0..3)
                .map(|c| d.quant_dc.plane(c).xsize() * d.quant_dc.plane(c).ysize())
                .sum::<usize>()
        })
        .sum();
    let ma_budget = ma_dc_budget(effort).filter(|budget| dc_samples >= budget.min_samples);
    // UltraFast codes the DC through a fixed gradient grid: no weighted
    // predictor, no tree search and no legacy token streams.
    let grid_dc = ctx.speed == crate::Speed::UltraFast && !use_dc_frame;
    let ma_refinement = if ctx.speed == crate::Speed::Fastest {
        crate::entropy::AnsRefinement::Fast { recluster: true }
    } else {
        crate::entropy::AnsRefinement::Slow
    };
    // A successful large MA arm needs the metadata, but never the legacy DC
    // streams. Build those on demand if the MA arm fails.
    let defer_legacy_dc =
        grid_dc || (!use_dc_frame && dc_samples >= MA_ARM_ALONE_SAMPLES && ma_budget.is_some());
    let legacy_predictor = if dc_predictor_search {
        &DC_PREDICTOR_WEIGHTED
    } else {
        &DC_PREDICTOR_GRADIENT
    };
    let collect_dc_part = |group, part| {
        let mut props = Vec::new();
        // Both residual candidates use the same WP state and context.
        let (wp, grad) = collect_dc_channel_tokens(
            &dc_datas[group],
            part,
            [1usize, 0, 2][part],
            legacy_predictor,
            &mut props,
            effort.dc_learned_tree,
            dc_predictor_search,
            wp_params,
        );
        (wp, props, grad)
    };
    let collect_legacy_group = |group: &DcGroupData| {
        let mut props = Vec::new();
        let (wp, grad) = if use_dc_frame {
            (Vec::new(), Vec::new())
        } else {
            collect_dc_tokens_with_gradient(
                group,
                legacy_predictor,
                &mut props,
                effort.dc_learned_tree,
                dc_predictor_search,
                wp_params,
            )
        };
        (wp, props, grad)
    };
    let collect_metadata = |group: &DcGroupData| {
        let mut props = Vec::new();
        let meta = collect_ac_metadata_tokens(
            group,
            &mut props,
            epf_sharpness,
            grid_dc || (effort.dc_learned_tree && !use_dc_frame),
        );
        (meta, props)
    };

    const DC_CHANNELS: usize = 3;
    let legacy_capacity = if defer_legacy_dc { 0 } else { dc_datas.len() };
    let mut wp_tokens_per_group = Vec::with_capacity(legacy_capacity);
    let mut props_per_group = Vec::with_capacity(legacy_capacity);
    let mut grad_tokens_per_group = Vec::with_capacity(legacy_capacity);
    let mut meta_tokens_per_group = Vec::with_capacity(dc_datas.len());
    let mut meta_props_per_group = Vec::with_capacity(dc_datas.len());
    let mut store_group = |(wp, props, grad)| {
        wp_tokens_per_group.push(wp);
        props_per_group.push(props);
        grad_tokens_per_group.push(grad);
    };
    if ctx.thread_pool.num_threads() > 1 && !defer_legacy_dc && !use_dc_frame {
        // Split the three independent channels and the metadata across workers.
        const PARTS_PER_GROUP: usize = DC_CHANNELS + 1;
        let parts = ctx
            .thread_pool
            .steal_map(scratch, dc_datas.len() * PARTS_PER_GROUP, |i, _| {
                let (group, part) = (i / PARTS_PER_GROUP, i % PARTS_PER_GROUP);
                if part < DC_CHANNELS {
                    collect_dc_part(group, part)
                } else {
                    let (meta, props) = collect_metadata(&dc_datas[group]);
                    (meta, props, Vec::new())
                }
            });
        let mut parts = parts.into_iter();
        for _ in dc_datas {
            let (mut wp, mut props, mut grad) = parts.next().expect("first DC channel");
            for _ in 1..DC_CHANNELS {
                let (channel_wp, channel_props, channel_grad) = parts.next().expect("DC channel");
                wp.extend(channel_wp);
                props.extend(channel_props);
                grad.extend(channel_grad);
            }
            store_group((wp, props, grad));
            let (meta, props, _) = parts.next().expect("metadata part");
            meta_tokens_per_group.push(meta);
            meta_props_per_group.push(props);
        }
    } else {
        // A serial encode can fill each group's final token buffers directly.
        for (dc, (meta, props)) in ctx.thread_pool.steal_map(scratch, dc_datas.len(), |i, _| {
            let group = &dc_datas[i];
            let dc = (!defer_legacy_dc).then(|| collect_legacy_group(group));
            (dc, collect_metadata(group))
        }) {
            if let Some(dc) = dc {
                store_group(dc);
            }
            meta_tokens_per_group.push(meta);
            meta_props_per_group.push(props);
        }
    }

    // Price an arm end to end: serialized tree + entropy-code header
    // (measured by writing them) plus the payload estimate.
    let payload =
        |dc: &[Vec<Token>], meta: &[Vec<Token>], code: &crate::entropy::OwnedEntropyCode| {
            crate::entropy::estimate_ac_plain_bits(
                dc.iter()
                    .map(Vec::as_slice)
                    .chain(meta.iter().map(Vec::as_slice)),
                code,
            )
        };
    let header = |tree: &DcTreeChoice, code: &EntropyCode, scratch: &mut CoderScratch| {
        let mut w = BitWriter::new();
        match tree {
            DcTreeChoice::Static(grad) => {
                write_context_tree(num_dc_groups, grad, &mut scratch.huffman_pool, &mut w);
            }
            DcTreeChoice::Learned(tokens) => {
                write_tree_tokens(tokens, &mut scratch.huffman_pool, &mut w);
            }
        }
        write_entropy_code(code, &mut scratch.huffman_pool, &mut w);
        w.bits_written() as u64
    };
    // The margin absorbs the small estimator noise so near-ties keep the
    // battle-tested static tree.
    const LEARNED_TREE_MARGIN_BITS: u64 = 64;
    let ans_refinement = if effort.ans_refine {
        Some(crate::entropy::AnsRefinement::slow_for_speed(ctx.speed))
    } else if effort.ans_fast_refine && !effort.ans_prefix_race {
        Some(crate::entropy::AnsRefinement::FastNoRace)
    } else if effort.ans_fast_refine {
        Some(crate::entropy::AnsRefinement::Fast {
            recluster: (distance >= 3.0 && effort.ans_recluster_coarse)
                || (distance >= 2.0 && effort.ans_recluster_mid)
                || effort.ans_recluster,
        })
    } else {
        None
    };

    if grid_dc {
        return grid_dc_entropy(
            ctx,
            scratch,
            dc_datas,
            num_dc_groups,
            dc_samples,
            meta_tokens_per_group,
            &meta_props_per_group,
            ans_refinement,
            wp_params,
        );
    }

    // Arm C: the DC side learned over the full modular property set and
    // every predictor, as the lossless path does. Above a few DC samples it
    // has won every image measured, so the static and learned arms are then
    // not built at all; small images still race all three.
    let mut learned_ma_tree: Option<MaDcTrees> = None;
    let mut ma_leaf_map: (Vec<u32>, Vec<i32>) = (Vec::new(), Vec::new());
    let ma_arm = if use_dc_frame {
        None
    } else {
        ma_budget
            .and_then(|budget| {
                learn_ma_dc_arm(
                    &ctx.thread_pool,
                    scratch,
                    dc_datas,
                    &meta_tokens_per_group,
                    &meta_props_per_group,
                    epf_sharpness,
                    wp_params,
                    ma_tree,
                    budget,
                )
            })
            .and_then(|(arms, trees)| {
                let price = |arm: MaDcArm, scratch: &mut CoderScratch| {
                    let streams = || {
                        arm.dc
                            .iter()
                            .map(Vec::as_slice)
                            .chain(arm.meta.iter().map(Vec::as_slice))
                    };
                    let mut code = crate::entropy::optimize_entropy_code_ac_streams(
                        streams(),
                        arm.num_contexts,
                        &mut scratch.huffman_pool,
                        true,
                        ctx.speed,
                        Some(&ctx.thread_pool),
                    );
                    // The prefix-cost clustering collapses a context-rich
                    // tree (59 contexts -> 3 histograms on kodim20); price
                    // the arm on the code the final ANS refinement would
                    // produce. (Pricing with the tier's own refinement was
                    // measured on 15 images: +0.34 % bytes at Fast and
                    // +0.32 % at Medium; Fast for the race and Slow once on
                    // the winner +0.005 % / +0.015 %, up to +0.28 % on one
                    // image, for −1..−2.5 % single-thread wall and nothing
                    // at 12 threads, where the arms refine side by side.)
                    crate::entropy::refine_entropy_bundle(
                        &mut code,
                        streams(),
                        ma_refinement,
                        &ctx.thread_pool,
                        scratch,
                    );
                    let mut w = BitWriter::new();
                    write_tree_tokens(&arm.tree, &mut scratch.huffman_pool, &mut w);
                    write_entropy_code(&code.as_ref(), &mut scratch.huffman_pool, &mut w);
                    let cost = w.bits_written() as u64 + payload(&arm.dc, &arm.meta, &code);
                    (cost, arm, code)
                };
                // Arms price independently, one worker each, kept in arm
                // order so ties resolve as in a serial pass.
                let price_arms = |arms: Vec<MaDcArm>, scratch: &mut CoderScratch| {
                    let mut slots: Vec<_> = arms.into_iter().map(|arm| (Some(arm), None)).collect();
                    ctx.thread_pool
                        .steal_for_each_mut(scratch, &mut slots, |_, slot, scratch| {
                            slot.1 = slot.0.take().map(|arm| price(arm, scratch));
                        });
                    slots
                        .into_iter()
                        .filter_map(|slot| slot.1)
                        .collect::<Vec<_>>()
                };
                let mut best = price_arms(arms, scratch).into_iter().min_by_key(|v| v.0)?;
                let mut trees = trees;
                // One EM step: leaves re-pick their predictor under the
                // clustered histograms, and the winning arm's configuration
                // (offsets, metadata side) is assembled and priced again.
                if effort.ma_dc_repick() && !best.2.use_prefix_code {
                    let groups = dc_planes(dc_datas);
                    if let Some(repicked) = repick_leaf_predictors(
                        &groups,
                        &trees,
                        &best.1.dc_leaf_ctx,
                        &best.1.offsets,
                        &best.2,
                        wp_params,
                    ) && let Some(arm) = assemble_repicked_arm(
                        &ctx.thread_pool,
                        scratch,
                        &groups,
                        &repicked.dc,
                        &best.1,
                        wp_params,
                    ) {
                        let better = price(arm, scratch);
                        if better.0 < best.0 {
                            best = better;
                            trees = repicked;
                        }
                    }
                }
                learned_ma_tree = Some(trees);
                let (cost, arm, code) = best;
                ma_leaf_map = (arm.dc_leaf_ctx, arm.offsets);
                Some((
                    cost,
                    arm.dc,
                    arm.meta,
                    code,
                    DcTreeChoice::Learned(arm.tree),
                ))
            })
    };

    // `dc_code_refined`: the arm pricing already used ANS-refined codes, so
    // the winner needs no second refinement.
    let (dc_tokens_per_group, meta_tokens_per_group, mut dc_code_owned, dc_tree, dc_code_refined) =
        match ma_arm {
            Some((_, dc_tokens, meta_tokens, code, tree)) if dc_samples >= MA_ARM_ALONE_SAMPLES => {
                (dc_tokens, meta_tokens, code, tree, true)
            }
            ma_arm => {
                if defer_legacy_dc {
                    for dc in ctx.thread_pool.steal_map(scratch, dc_datas.len(), |i, _| {
                        collect_legacy_group(&dc_datas[i])
                    }) {
                        store_group(dc);
                    }
                }
                if ma_arm.is_none() {
                    ma_leaf_map = (Vec::new(), Vec::new());
                }
                let dc_gradient = if !dc_predictor_search {
                    DC_PREDICTOR_GRADIENT
                } else if use_dc_frame {
                    DC_PREDICTOR_WEIGHTED
                } else {
                    choose_dc_predictors(
                        &wp_tokens_per_group,
                        &grad_tokens_per_group,
                        &mut scratch.dc_predictor,
                    )
                };
                // The learner needs both predictors with their original values.
                // Afterwards the two buffers can hold the two arms directly.
                let learned = (effort.dc_learned_tree && !use_dc_frame).then(|| {
                    crate::dc_tree::learn_dc_tree(
                        num_dc_groups,
                        &wp_tokens_per_group,
                        &grad_tokens_per_group,
                        &props_per_group,
                        &meta_tokens_per_group,
                        &meta_props_per_group,
                    )
                });
                if let Some(tree) = &learned {
                    for ((wp, grad), props) in wp_tokens_per_group
                        .iter_mut()
                        .zip(&mut grad_tokens_per_group)
                        .zip(&props_per_group)
                    {
                        for ((w, g), &p) in wp.iter_mut().zip(grad).zip(props) {
                            // Read the learned choice before overwriting either input.
                            let ctx = tree.dc_context[p as usize];
                            let value = if tree.leaf_gradient[ctx as usize] {
                                g.value
                            } else {
                                w.value
                            };
                            if dc_gradient[w.context as usize] {
                                *w = *g;
                            }
                            *g = Token::new(u32::from(ctx), value);
                        }
                    }
                } else if dc_predictor_search && dc_gradient.iter().any(|&gradient| gradient) {
                    for (w, g) in wp_tokens_per_group
                        .iter_mut()
                        .flatten()
                        .zip(grad_tokens_per_group.iter().flatten())
                    {
                        if dc_gradient[w.context as usize] {
                            *w = *g;
                        }
                    }
                }
                let dc_tokens_static = &wp_tokens_per_group;
                // Each static context picks a single predictor. Reuse its
                // default HybridUint counts and add only the metadata.
                let counted =
                    (dc_predictor_search && !use_dc_frame && !effort.huc_select).then(|| {
                        dc_gradient
                            .iter()
                            .enumerate()
                            .map(|(i, &grad)| {
                                let counts = scratch.dc_predictor.counts
                                    [i + usize::from(grad) * K_NUM_DC_CONTEXTS];
                                crate::entropy::Histogram {
                                    total_count: counts.iter().sum(),
                                    counts,
                                }
                            })
                            .collect()
                    });
                let (code_static, bits_static) = crate::entropy::optimize_dc_streams(
                    dc_tokens_static
                        .iter()
                        .map(Vec::as_slice)
                        .chain(meta_tokens_per_group.iter().map(Vec::as_slice)),
                    K_NUM_DC_CONTEXTS,
                    counted.map(|rows| (dc_tokens_static.len(), rows)),
                    &mut scratch.huffman_pool,
                    ctx.speed,
                    &ctx.thread_pool,
                );
                let tree_static = DcTreeChoice::Static(dc_gradient);
                let best = if let Some(learned) = learned {
                    // Arm B: a per-image learned tree over WP error and channel, with
                    // its own per-leaf predictor choice. Leaf renumbering shifts the
                    // metadata contexts, so those tokens are remapped alongside.
                    let dc_tokens_learned = std::mem::take(&mut grad_tokens_per_group);
                    let meta_tokens_learned: Vec<Vec<Token>> = meta_tokens_per_group
                        .iter()
                        .zip(&meta_props_per_group)
                        .map(|(group, props)| {
                            group
                                .iter()
                                .zip(props)
                                .map(|(t, &p)| {
                                    let slot = ((t.context as usize) << 10) | (p & 1023) as usize;
                                    Token::new(u32::from(learned.meta_context[slot]), t.value)
                                })
                                .collect()
                        })
                        .collect();
                    let (code_learned, bits_learned) = crate::entropy::optimize_dc_streams(
                        dc_tokens_learned
                            .iter()
                            .map(Vec::as_slice)
                            .chain(meta_tokens_learned.iter().map(Vec::as_slice)),
                        learned.num_contexts,
                        None,
                        &mut scratch.huffman_pool,
                        ctx.speed,
                        &ctx.thread_pool,
                    );
                    let tree_learned = DcTreeChoice::Learned(learned.tokens);
                    let cost_static = header(&tree_static, &code_static.as_ref(), scratch)
                        + bits_static.unwrap_or_else(|| {
                            payload(dc_tokens_static, &meta_tokens_per_group, &code_static)
                        });
                    let cost_learned = header(&tree_learned, &code_learned.as_ref(), scratch)
                        + bits_learned.unwrap_or_else(|| {
                            payload(&dc_tokens_learned, &meta_tokens_learned, &code_learned)
                        });
                    if cost_learned + LEARNED_TREE_MARGIN_BITS < cost_static {
                        (
                            dc_tokens_learned,
                            meta_tokens_learned,
                            code_learned,
                            tree_learned,
                        )
                    } else {
                        (
                            std::mem::take(&mut wp_tokens_per_group),
                            meta_tokens_per_group,
                            code_static,
                            tree_static,
                        )
                    }
                } else {
                    (
                        std::mem::take(&mut wp_tokens_per_group),
                        meta_tokens_per_group,
                        code_static,
                        tree_static,
                    )
                };
                match ma_arm {
                    Some((cost, dc_tokens, meta_tokens, code, tree)) => {
                        // Refine the incumbent too, so both arms are priced on
                        // the codes the final refinement would write.
                        let (best_dc, best_meta, mut best_code, best_tree) = best;
                        crate::entropy::refine_entropy_bundle(
                            &mut best_code,
                            best_dc
                                .iter()
                                .map(Vec::as_slice)
                                .chain(best_meta.iter().map(Vec::as_slice)),
                            crate::entropy::AnsRefinement::Slow,
                            &ctx.thread_pool,
                            scratch,
                        );
                        let best_cost = header(&best_tree, &best_code.as_ref(), scratch)
                            + payload(&best_dc, &best_meta, &best_code);
                        if cost + LEARNED_TREE_MARGIN_BITS < best_cost {
                            (dc_tokens, meta_tokens, code, tree, true)
                        } else {
                            ma_leaf_map = (Vec::new(), Vec::new());
                            (best_dc, best_meta, best_code, best_tree, true)
                        }
                    }
                    None => (best.0, best.1, best.2, best.3, false),
                }
            }
        };
    drop(wp_tokens_per_group);
    drop(grad_tokens_per_group);
    drop(props_per_group);
    drop(meta_props_per_group);
    if let Some(refinement) = ans_refinement.filter(|_| !dc_code_refined) {
        crate::entropy::refine_entropy_bundle(
            &mut dc_code_owned,
            dc_tokens_per_group
                .iter()
                .map(Vec::as_slice)
                .chain(meta_tokens_per_group.iter().map(Vec::as_slice)),
            refinement,
            &ctx.thread_pool,
            scratch,
        );
    } else if dc_code_refined && ctx.speed.effort().ans_exhaustive() {
        crate::entropy::refine_ans_entropy_exhaustive(
            &mut dc_code_owned,
            dc_tokens_per_group
                .iter()
                .map(Vec::as_slice)
                .chain(meta_tokens_per_group.iter().map(Vec::as_slice)),
            &ctx.thread_pool,
            scratch,
        );
    }

    DcEntropy {
        tree: dc_tree,
        dc: dc_tokens_per_group,
        meta: meta_tokens_per_group,
        code: dc_code_owned,
        refinement: ans_refinement,
        wp_params,
        ma_tree: learned_ma_tree,
        ma_leaf_ctx: ma_leaf_map.0,
        ma_offsets: ma_leaf_map.1,
    }
}

/// The DC entropy of a fixed gradient grid (`dc_grid`): the grid's tree
/// grafted onto the static metadata side, tokens counted while they are
/// made, and a code clustered from those counts.
#[allow(clippy::too_many_arguments)]
fn grid_dc_entropy(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    dc_datas: &[DcGroupData],
    num_dc_groups: usize,
    dc_samples: usize,
    meta_tokens: Vec<Vec<Token>>,
    meta_props: &[Vec<crate::dc_tree::DcProp>],
    refinement: Option<crate::entropy::AnsRefinement>,
    wp_params: WpParams,
) -> DcEntropy {
    use super::dc_grid::{DcGrid, GroupPlanes};
    // Coded channel order: Y, X, B.
    const CHANNELS: [usize; 3] = [1, 0, 2];
    let groups: Vec<GroupPlanes<'_>> = dc_datas
        .iter()
        .map(|d| GroupPlanes {
            planes: CHANNELS.map(|c| d.quant_dc.plane(c).as_slice()),
            dims: CHANNELS.map(|c| (d.quant_dc.plane(c).xsize(), d.quant_dc.plane(c).ysize())),
        })
        .collect();
    let grid = DcGrid::fit(&groups, dc_samples);
    let offsets = vec![0i32; grid.tree.nodes.len()];
    let grafted = crate::dc_tree::graft_ma_dc_tree(
        num_dc_groups,
        &grid.tree,
        &offsets,
        &meta_tokens,
        meta_props,
    );
    let (dc, counts) = grid.tokenize(
        &groups,
        &grafted.leaf_ctx,
        grafted.num_contexts,
        &ctx.thread_pool,
    );
    // The graft renumbers the static metadata contexts by their West bin.
    let mut meta = meta_tokens;
    ctx.thread_pool
        .steal_for_each_mut(scratch, &mut meta, |g, tokens, _| {
            for (t, &p) in tokens.iter_mut().zip(&meta_props[g]) {
                let slot = ((t.context as usize) << 10) | (p & 1023) as usize;
                t.context = u32::from(grafted.meta_context[slot]);
            }
        });
    let code = crate::entropy::counted_dc_code(
        counts,
        meta.iter().map(Vec::as_slice),
        &ctx.thread_pool,
        scratch,
    );
    DcEntropy {
        tree: DcTreeChoice::Learned(grafted.tokens),
        dc,
        meta,
        code,
        refinement,
        wp_params,
        ma_tree: Some(MaDcTrees {
            dc: grid.tree,
            meta: None,
        }),
        ma_leaf_ctx: grafted.leaf_ctx,
        ma_offsets: offsets,
    }
}

/// Serialize the final global tree and its pixel code. Compare the actual
/// headers because collapsing a split can reorder the tree and map tokens.
pub(crate) fn write_dc_tree_and_code<'a>(
    tree: &DcTreeChoice,
    code: &mut OwnedEntropyCode,
    streams: impl Iterator<Item = &'a mut Vec<Token>>,
    num_dc_groups: usize,
    scratch: &mut CoderScratch,
    writer: &mut BitWriter,
) {
    let tokens = tree.tokens(num_dc_groups);
    let candidate = if code.orig_context_map.is_none() {
        super::dc_tokens::compact_tree(&tokens, &code.context_map)
    } else {
        None
    };
    let mut write_header = |tokens: &[Token], code: &EntropyCode, w: &mut BitWriter| {
        write_tree_tokens(tokens, &mut scratch.huffman_pool, w);
        w.write(1, 0); // no LZ77 for the pixel histograms
        write_entropy_code(code, &mut scratch.huffman_pool, w);
    };
    let Some(candidate) = candidate else {
        write_header(&tokens, &code.as_ref(), writer);
        return;
    };
    let mut original_header = BitWriter::new();
    let mut compacted_header = BitWriter::new();
    let original_code = code.as_ref();
    write_header(&tokens, &original_code, &mut original_header);
    let mut compacted_code = original_code;
    compacted_code.context_map = &candidate.context_map;
    compacted_code.num_contexts = candidate.context_map.len();
    write_header(&candidate.tokens, &compacted_code, &mut compacted_header);
    if compacted_header.bits_written() >= original_header.bits_written() {
        writer.append_bits(&original_header);
        return;
    }

    // Each old leaf keeps its operation and entropy cluster. Previously
    // serialized joint extra-channel streams therefore still use the same bits.
    for token in streams.flatten() {
        token.context = candidate.leaf_remap[token.context as usize];
    }
    code.orig_num_contexts = candidate.context_map.len();
    code.context_map = candidate.context_map;
    writer.append_bits(&compacted_header);
}

/// DC-side sample budget of the MA-learned DC arm; larger DC images are
/// sampled with an odd stride.
const MA_DC_TARGET_SAMPLES: usize = 1 << 19;
/// Leaf budget of the MA-learned DC side (the metadata side adds at most
/// ~25 more; context ids stay below 256).
/// Binds on large images only: small DC images stop splitting well before
/// it, and the coder clusters the contexts to 128 histograms regardless
/// (a 256-cluster coder was tried: no gain).
const MA_DC_MAX_LEAVES: usize = 400;
/// Estimated header bits of one more DC leaf: its tree tokens, context-map
/// entry and a share of a histogram.
const MA_DC_SPLIT_COST_BITS: f32 = 50.0;
const MA_DC_MIN_NODE_SAMPLES: usize = 64;

/// The quantized DC planes of every group in the modular channel order
/// (Y, X, B) the MA-learned DC arm codes them in.
fn dc_planes(dc_datas: &[DcGroupData]) -> Vec<crate::lossless::DcPlanes> {
    dc_datas
        .iter()
        .enumerate()
        .map(|(group, dc)| {
            let q = &dc.quant_dc;
            let plane = |c: usize| {
                q.plane(c)
                    .as_slice()
                    .iter()
                    .map(|&v| i32::from(v))
                    .collect()
            };
            let dims = |c: usize| (q.plane(c).xsize(), q.plane(c).ysize());
            crate::lossless::DcPlanes {
                planes: vec![plane(1), plane(0), plane(2)],
                dims: vec![dims(1), dims(0), dims(2)],
                stream: 1 + group as i32,
            }
        })
        .collect()
}

/// The AC-metadata modular image of every DC group as planes: the CfL tile
/// maps, the block-info channel (first blocks wide; transform type over
/// QF − 1) and the EPF sharpness plane, with the decoder's stream id.
fn meta_planes(dc_datas: &[DcGroupData], epf_sharpness: i32) -> Vec<crate::lossless::DcPlanes> {
    let num_dc_groups = dc_datas.len();
    dc_datas
        .iter()
        .enumerate()
        .map(|(group, dc)| {
            let tile = |m: &crate::image::ImageSB| -> Vec<i32> {
                m.as_slice().iter().map(|&v| i32::from(v)).collect()
            };
            let (xt, yt) = (dc.ytox_map.xsize(), dc.ytox_map.ysize());
            let (xb, yb) = (dc.ac_strategy.xsize(), dc.ac_strategy.ysize());
            let first = dc.ac_strategy.count_first_blocks();
            let mut info = Vec::with_capacity(2 * first);
            let mut qfs = Vec::with_capacity(first);
            for y in 0..yb {
                let row = dc.raw_quant_field.row(y);
                for x in 0..xb {
                    if dc.ac_strategy.is_first_block(x, y) {
                        info.push(dc.ac_strategy.strategy_code(x, y) as i32);
                        qfs.push(i32::from(row[x]) - 1);
                    }
                }
            }
            info.extend(qfs);
            crate::lossless::DcPlanes {
                planes: vec![
                    tile(&dc.ytox_map),
                    tile(&dc.ytob_map),
                    info,
                    vec![epf_sharpness; xb * yb],
                ],
                dims: vec![(xt, yt), (xt, yt), (first, 2), (xb, yb)],
                stream: (1 + 2 * num_dc_groups + group) as i32,
            }
        })
        .collect()
}

/// Learn the DC side of the global tree with the lossless MA learner (full
/// property set, every predictor) and tokenize the DC groups and the
/// metadata streams through the grafted tree. Returns the candidate
/// (DC tokens, serialized tree) pairs — without and, when any leaf has one,
/// with median leaf offsets — the metadata tokens and the context count.
/// Learning budget of the MA-learned DC arm.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaDcBudget {
    /// DC-side sample budget; larger DC images are sampled with an odd stride.
    pub(crate) target_samples: usize,
    pub(crate) max_leaves: usize,
    pub(crate) max_candidates: usize,
    pub(crate) side_preds: usize,
    /// Also price the tree with median leaf offsets.
    pub(crate) offsets_variant: bool,
    /// Also learn the metadata side over the modular property set and race
    /// it against the static refined side.
    pub(crate) learn_meta: bool,
    /// DC samples (all channels) below which the arm is not built: its
    /// fixed cost (tokenizing through the tree, the code build and its Slow
    /// refinement) is a loss on small images at the fast tiers.
    pub(crate) min_samples: usize,
}

impl MaDcBudget {
    /// Slow and up. Over the 160-leaf / 4-side-predictor / static-metadata.
    pub(crate) const FULL: Self = Self {
        target_samples: MA_DC_TARGET_SAMPLES,
        max_leaves: MA_DC_MAX_LEAVES,
        max_candidates: 32,
        side_preds: 14,
        offsets_variant: true,
        learn_meta: true,
        min_samples: 0,
    };
    /// Fast and Medium: a quarter of the samples, 128 leaves, 8 split
    /// candidates.
    pub(crate) const LITE: Self = Self {
        target_samples: 1 << 17,
        max_leaves: 128,
        max_candidates: 8,
        side_preds: 4,
        offsets_variant: false,
        learn_meta: true,
        min_samples: 0,
    };
    /// Medium: the lite budget with 400 leaves learned from every DC sample
    /// up to the full budget's.
    pub(crate) const DEEP_LITE: Self = Self {
        target_samples: MA_DC_TARGET_SAMPLES,
        max_leaves: MA_DC_MAX_LEAVES,
        ..Self::LITE
    };

    /// Fastest: 64K samples, 128 leaves, 4 split candidates, one side
    /// predictor.
    pub(crate) const XLITE: Self = Self {
        target_samples: 1 << 16,
        max_leaves: 128,
        max_candidates: 4,
        side_preds: 1,
        offsets_variant: false,
        learn_meta: false,
        min_samples: MA_ARM_ALONE_SAMPLES,
    };
}

/// The MA-learned trees of a DC arm, for a re-run under other predictor
/// parameters: the DC side and, when learned, the metadata side.
#[derive(Clone)]
pub(crate) struct MaDcTrees {
    pub(crate) dc: crate::ma_tree::LearnedTree,
    pub(crate) meta: Option<crate::ma_tree::LearnedTree>,
}

/// One priced candidate of the MA-learned DC arm: DC and metadata tokens
/// numbered by the serialized tree's contexts.
pub(crate) struct MaDcArm {
    pub(crate) dc: Vec<Vec<Token>>,
    pub(crate) meta: Vec<Vec<Token>>,
    pub(crate) tree: Vec<Token>,
    pub(crate) num_contexts: usize,
    /// Context id per node of the DC tree (meaningful for its leaves).
    pub(crate) dc_leaf_ctx: Vec<u32>,
    /// Predictor offset per node of the DC tree.
    pub(crate) offsets: Vec<i32>,
}

const MA_META_MAX_LEAVES: usize = 64;
/// DC samples from which the MA arm alone is coded: below it the static and
/// learned arms still win now and then (abstract 365x547 +0.5 % without
/// them at d4), above it they never have.
const MA_ARM_ALONE_SAMPLES: usize = 32_768;

/// Contexts the DC and metadata sides may take together: the coder
/// clusters them anyway, and the context map grows with each.
const MA_MAX_TREE_CONTEXTS: usize = 512;

/// Learn one MA tree over the planes of every group, sampling large images
/// with an odd stride down to the budget.
fn learn_planes(
    pool: &crate::thread_pool::ThreadPool,
    scratch: &mut CoderScratch,
    planes: &[crate::lossless::DcPlanes],
    budget: MaDcBudget,
    max_leaves: usize,
    wp_params: WpParams,
) -> Option<crate::ma_tree::LearnedTree> {
    let total: usize = planes.iter().map(|g| g.len()).sum();
    let mut stride = total.div_ceil(budget.target_samples).max(1);
    if stride > 1 && stride.is_multiple_of(2) {
        stride += 1;
    }
    let mut samples = crate::lossless::sample_dc_planes(pool, planes, stride, wp_params);
    if samples.len() < 4 * MA_DC_MIN_NODE_SAMPLES {
        return None;
    }
    let params = ma_dc_params(&samples, budget, max_leaves, stride);
    // The samples are not read again: learn in place instead of on a copy.
    Some(crate::ma_tree::learn_ma_tree_in_place(
        &mut samples,
        params,
        pool,
        scratch,
    ))
}

/// Learner parameters of the DC arm.
fn ma_dc_params(
    samples: &crate::ma_tree::MaSamples,
    budget: MaDcBudget,
    max_leaves: usize,
    stride: usize,
) -> crate::ma_tree::MaLearnParams {
    let alphabet = samples
        .tok
        .iter()
        .flat_map(|t| t.iter())
        .copied()
        .max()
        .unwrap_or(0) as usize
        + 1;
    crate::ma_tree::MaLearnParams {
        alphabet,
        max_leaves,
        split_cost_bits: MA_DC_SPLIT_COST_BITS / stride as f32,
        min_node: MA_DC_MIN_NODE_SAMPLES,
        allow_wp: true,
        allowed_preds: u16::MAX,
        flat_preds: u16::MAX,
        side_preds: budget.side_preds,
        max_candidates: budget.max_candidates,
        modal_offsets: false,
        threshold_cost: false,
        lookahead: 0,
        index_first_depth: 0,
        shared_tables: None,
        fine_candidates: 0,
        prune_leaf_bits: 0.0,
        channel_first: false,
        no_wp_channels: 0,
    }
}

/// Learn the metadata side as one subtree per part — the CfL maps, the
/// strategy row, the QF row and the EPF plane — each on its own samples,
/// routed by fixed channel/row splits so no leaf mixes streams whose
/// statistics differ by construction. `cap` bounds the leaves in all.
fn learn_meta_parts(
    pool: &crate::thread_pool::ThreadPool,
    scratch: &mut CoderScratch,
    planes: &[crate::lossless::DcPlanes],
    budget: MaDcBudget,
    cap: usize,
) -> Option<crate::ma_tree::LearnedTree> {
    use crate::ma_tree::{LearnedTree, MaNode};
    let total: usize = planes.iter().map(|g| g.len()).sum();
    let mut stride = total.div_ceil(budget.target_samples).max(1);
    if stride > 1 && stride.is_multiple_of(2) {
        stride += 1;
    }
    let samples = crate::lossless::sample_dc_planes(pool, planes, stride, WpParams::DEFAULT);
    // Part of each sample: 0 CfL, 1 strategy row, 2 QF row, 3 EPF.
    let mut idx: [Vec<u32>; 4] = Default::default();
    for (i, row) in samples.props.iter().enumerate() {
        let part = match (row[0], row[2]) {
            (0 | 1, _) => 0,
            (2, 0) => 1,
            (2, _) => 2,
            _ => 3,
        };
        idx[part].push(i as u32);
    }
    // Leaves per part: the block-info rows carry the bits.
    let caps = [
        (cap / 8).max(2),
        (cap * 2 / 5).max(4),
        (cap * 2 / 5).max(4),
        2,
    ];
    let params = ma_dc_params(&samples, budget, 0, stride);
    // The parts learn independently of each other, one pool task each
    // (each learner uses the pool for its own scans as well).
    let learned: Vec<Option<LearnedTree>> = {
        let (samples, idx) = (&samples, &idx);
        pool.steal_map(scratch, idx.len(), |part, worker_scratch| {
            let part_idx = &idx[part];
            if part_idx.len() < MA_DC_MIN_NODE_SAMPLES {
                return None;
            }
            let params = crate::ma_tree::MaLearnParams {
                max_leaves: caps[part],
                ..params
            };
            Some(crate::ma_tree::learn_ma_tree_indexed(
                samples,
                part_idx.clone(),
                params,
                pool,
                worker_scratch,
            ))
        })
    };
    let mut parts: Vec<Vec<MaNode>> = Vec::with_capacity(4);
    let mut est_bits = 0.0;
    let mut flat_bits = 0.0;
    for tree in learned {
        match tree {
            None => parts.push(vec![MaNode::Leaf { pred: 0, offset: 0 }]),
            Some(tree) => {
                est_bits += tree.est_bits;
                flat_bits += tree.flat_bits;
                parts.push(tree.nodes);
            }
        }
    }
    // Routing prefix: channel > 2 → EPF; channel > 1 → (y > 0 → QF, else
    // strategy); else CfL.
    let mut nodes = vec![
        MaNode::Split {
            prop: 0,
            val: 2,
            gt: 0,
            le: 1,
        },
        MaNode::Split {
            prop: 0,
            val: 1,
            gt: 2,
            le: 0,
        },
        MaNode::Split {
            prop: 2,
            val: 0,
            gt: 0,
            le: 0,
        },
    ];
    let mut roots = [0u32; 4];
    for (part, part_nodes) in parts.into_iter().enumerate() {
        let base = nodes.len() as u32;
        roots[part] = base;
        nodes.extend(part_nodes.into_iter().map(|n| match n {
            MaNode::Split { prop, val, gt, le } => MaNode::Split {
                prop,
                val,
                gt: gt + base,
                le: le + base,
            },
            leaf => leaf,
        }));
    }
    nodes[0] = MaNode::Split {
        prop: 0,
        val: 2,
        gt: roots[3],
        le: 1,
    };
    nodes[1] = MaNode::Split {
        prop: 0,
        val: 1,
        gt: 2,
        le: roots[0],
    };
    nodes[2] = MaNode::Split {
        prop: 2,
        val: 0,
        gt: roots[2],
        le: roots[1],
    };
    Some(LearnedTree {
        nodes,
        est_bits,
        flat_bits,
    })
}

/// Learn the DC side of the global tree with the lossless MA learner (full
/// property set, every predictor) and, on request, the metadata side too;
/// tokenize the DC groups and the metadata streams through every grafted
/// tree. Returns the candidate arms — without and, when any leaf has one,
/// with median DC leaf offsets, each with the static refined metadata side
/// and with the learned one — and the trees for a re-run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn learn_ma_dc_arm(
    pool: &crate::thread_pool::ThreadPool,
    scratch: &mut CoderScratch,
    dc_datas: &[DcGroupData],
    meta_tokens: &[Vec<Token>],
    meta_props: &[Vec<crate::dc_tree::DcProp>],
    epf_sharpness: i32,
    wp_params: WpParams,
    reuse: Option<&MaDcTrees>,
    budget: MaDcBudget,
) -> Option<(Vec<MaDcArm>, MaDcTrees)> {
    let groups = dc_planes(dc_datas);
    let mut metadata = None;
    let trees = match reuse {
        Some(trees) => trees.clone(),
        None => {
            // The metadata side's leaf cap leaves room for the DC side's
            // leaves; when the DC leaf budget alone settles it (every budget
            // in use), the two sides learn at the same time, the metadata
            // learner filling the lanes the DC learner's deep tail leaves
            // idle. Neither reads the other's samples.
            let meta_cap_from_budget = (budget.learn_meta
                && MA_MAX_TREE_CONTEXTS.saturating_sub(budget.max_leaves) >= MA_META_MAX_LEAVES)
                .then_some(MA_META_MAX_LEAVES);
            let (dc, meta) = match meta_cap_from_budget {
                Some(cap) => {
                    let planes = metadata.insert(meta_planes(dc_datas, epf_sharpness));
                    let mut meta_scratch = CoderScratch::lossless();
                    pool.join(
                        || {
                            learn_planes(
                                pool,
                                scratch,
                                &groups,
                                budget,
                                budget.max_leaves,
                                wp_params,
                            )
                        },
                        || learn_meta_parts(pool, &mut meta_scratch, planes, budget, cap),
                    )
                }
                None => {
                    let dc =
                        learn_planes(pool, scratch, &groups, budget, budget.max_leaves, wp_params);
                    let meta = match (&dc, budget.learn_meta) {
                        (Some(dc), true) => {
                            let dc_leaves = dc
                                .nodes
                                .iter()
                                .filter(|n| matches!(n, crate::ma_tree::MaNode::Leaf { .. }))
                                .count();
                            let cap = MA_META_MAX_LEAVES
                                .min(MA_MAX_TREE_CONTEXTS.saturating_sub(dc_leaves));
                            if cap >= 8 {
                                let planes = metadata.insert(meta_planes(dc_datas, epf_sharpness));
                                learn_meta_parts(pool, scratch, planes, budget, cap)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    (dc, meta)
                }
            };
            let dc = dc?;
            MaDcTrees { dc, meta }
        }
    };
    if trees.meta.is_some() && metadata.is_none() {
        metadata = Some(meta_planes(dc_datas, epf_sharpness));
    }
    let arms = assemble_ma_arms(
        pool,
        scratch,
        &groups,
        metadata.as_deref(),
        meta_tokens,
        meta_props,
        wp_params,
        &trees,
        budget.offsets_variant,
    );
    Some((arms, trees))
}

/// Tokenize every stream through `tree`, one pool task per channel, joined
/// per stream in channel order.
fn tokenize_streams(
    pool: &crate::thread_pool::ThreadPool,
    scratch: &mut CoderScratch,
    streams: &[crate::lossless::DcPlanes],
    tree: &crate::ma_tree::LearnedTree,
    leaf_ctx: &[u32],
    wp_params: WpParams,
) -> Vec<Vec<Token>> {
    tokenize_streams_with_offsets(pool, scratch, streams, tree, leaf_ctx, &[], wp_params)
}

fn tokenize_streams_with_offsets(
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    streams: &[crate::lossless::DcPlanes],
    tree: &crate::ma_tree::LearnedTree,
    leaf_ctx: &[u32],
    offsets: &[i32],
    wp_params: WpParams,
) -> Vec<Vec<Token>> {
    if pool.num_threads() == 1 {
        return streams
            .iter()
            .map(|stream| {
                let mut tokens = Vec::with_capacity(stream.len());
                for c in 0..stream.dims.len() {
                    crate::lossless::tokenize_dc_channel(
                        stream,
                        c,
                        tree,
                        leaf_ctx,
                        offsets,
                        wp_params,
                        &mut tokens,
                    );
                }
                tokens
            })
            .collect();
    }
    let channels = crate::lossless::dc_channels(streams);
    let parts = pool.steal_map(scratch, channels.len(), |i, _scratch| {
        let (g, c) = channels[i];
        let (w, h) = streams[g].dims[c];
        let mut out = Vec::with_capacity(w * h);
        crate::lossless::tokenize_dc_channel(
            &streams[g],
            c,
            tree,
            leaf_ctx,
            offsets,
            wp_params,
            &mut out,
        );
        out
    });
    let mut tokens: Vec<Vec<Token>> = streams
        .iter()
        .map(|g| Vec::with_capacity(g.len()))
        .collect();
    for (&(g, _), part) in channels.iter().zip(parts) {
        tokens[g].extend(part);
    }
    tokens
}

/// Tokenize the DC groups and the metadata streams through every graft of
/// `trees`: without and, when any leaf has one, with median DC leaf
/// offsets, each with the static refined metadata side and, when learned,
/// the learned one.
#[allow(clippy::too_many_arguments)]
fn assemble_ma_arms(
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    groups: &[crate::lossless::DcPlanes],
    metadata: Option<&[crate::lossless::DcPlanes]>,
    meta_tokens: &[Vec<Token>],
    meta_props: &[Vec<crate::dc_tree::DcProp>],
    wp_params: WpParams,
    trees: &MaDcTrees,
    offsets_variant: bool,
) -> Vec<MaDcArm> {
    let num_dc_groups = groups.len();
    let zero_offsets = vec![0i32; trees.dc.nodes.len()];
    let static_meta = |meta_context: &[u16]| -> Vec<Vec<Token>> {
        pool.map(meta_tokens.len(), |g| {
            meta_tokens[g]
                .iter()
                .zip(&meta_props[g])
                .map(|(t, &p)| {
                    let slot = ((t.context as usize) << 10) | (p & 1023) as usize;
                    Token::new(u32::from(meta_context[slot]), t.value)
                })
                .collect()
        })
    };
    // Fastest has one MA candidate. Its final contexts are already known,
    // so write them during tokenization and avoid a full remap.
    if !offsets_variant && trees.meta.is_none() {
        let grafted = crate::dc_tree::graft_ma_dc_tree(
            num_dc_groups,
            &trees.dc,
            &zero_offsets,
            meta_tokens,
            meta_props,
        );
        return vec![MaDcArm {
            dc: tokenize_streams(
                pool,
                scratch,
                groups,
                &trees.dc,
                &grafted.leaf_ctx,
                wp_params,
            ),
            meta: static_meta(&grafted.meta_context),
            tree: grafted.tokens,
            num_contexts: grafted.num_contexts,
            dc_leaf_ctx: grafted.leaf_ctx,
            offsets: zero_offsets,
        }];
    }
    // Tokens carry their leaf's node index as context; each graft maps them
    // to its BFS context numbering.
    let dc_identity: Vec<u32> = (0..trees.dc.nodes.len() as u32).collect();
    let dc_nodes = tokenize_streams(pool, scratch, groups, &trees.dc, &dc_identity, wp_params);
    let meta_nodes: Option<Vec<Vec<Token>>> = trees.meta.as_ref().map(|meta_tree| {
        let planes = metadata.expect("learned metadata tree has planes");
        let identity: Vec<u32> = (0..meta_tree.nodes.len() as u32).collect();
        tokenize_streams(
            pool,
            scratch,
            planes,
            meta_tree,
            &identity,
            WpParams::DEFAULT,
        )
    });
    let grafted = crate::dc_tree::graft_ma_dc_tree(
        num_dc_groups,
        &trees.dc,
        &zero_offsets,
        meta_tokens,
        meta_props,
    );
    let mut arms = vec![MaDcArm {
        dc: map_ma_tokens(pool, &dc_nodes, &grafted.leaf_ctx, None),
        meta: static_meta(&grafted.meta_context),
        tree: grafted.tokens,
        num_contexts: grafted.num_contexts,
        dc_leaf_ctx: grafted.leaf_ctx,
        offsets: zero_offsets.clone(),
    }];
    if let (Some(meta_tree), Some(meta_nodes)) = (&trees.meta, &meta_nodes) {
        let joint = crate::dc_tree::graft_ma_dc_meta_tree(
            num_dc_groups,
            &trees.dc,
            &zero_offsets,
            meta_tree,
        );
        arms.push(MaDcArm {
            dc: map_ma_tokens(pool, &dc_nodes, &joint.dc_leaf_ctx, None),
            meta: map_ma_tokens(pool, meta_nodes, &joint.meta_leaf_ctx, None),
            tree: joint.tokens,
            num_contexts: joint.num_contexts,
            dc_leaf_ctx: joint.dc_leaf_ctx,
            offsets: zero_offsets,
        });
    }
    if offsets_variant {
        let offsets = crate::dc_tree::median_leaf_offsets(&dc_nodes, trees.dc.nodes.len());
        if offsets.iter().any(|&offset| offset != 0) {
            // Leaf offsets preserve both graft topology and metadata contexts.
            // Keep the original arm order and only change the DC leaves.
            for i in 0..arms.len() {
                let arm = &arms[i];
                let dc = map_ma_tokens(pool, &dc_nodes, &arm.dc_leaf_ctx, Some(&offsets));
                let mut tree = arm.tree.clone();
                crate::dc_tree::rewrite_ma_dc_leaves(
                    &mut tree,
                    &trees.dc,
                    &arm.dc_leaf_ctx,
                    &offsets,
                );
                arms.push(MaDcArm {
                    dc,
                    meta: arm.meta.clone(),
                    tree,
                    num_contexts: arm.num_contexts,
                    dc_leaf_ctx: arm.dc_leaf_ctx.clone(),
                    offsets: offsets.clone(),
                });
            }
        }
    }
    arms
}

fn map_ma_tokens(
    pool: &ThreadPool,
    tokens: &[Vec<Token>],
    leaf_ctx: &[u32],
    offsets: Option<&[i32]>,
) -> Vec<Vec<Token>> {
    pool.map(tokens.len(), |g| {
        let group = &tokens[g];
        if let Some(offsets) = offsets {
            group
                .iter()
                .map(|token| {
                    let node = token.context as usize;
                    let value = crate::dc_tree::offset_dc_residual(token.value, offsets[node]);
                    Token::new(leaf_ctx[node], value)
                })
                .collect()
        } else {
            group
                .iter()
                .map(|token| Token::new(leaf_ctx[token.context as usize], token.value))
                .collect()
        }
    })
}

/// Reprice the incumbent's offset and metadata choice with re-picked DC
/// predictors. Neither the tree's topology nor the metadata values changed.
fn assemble_repicked_arm(
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    groups: &[crate::lossless::DcPlanes],
    tree: &crate::ma_tree::LearnedTree,
    incumbent: &MaDcArm,
    wp_params: WpParams,
) -> Option<MaDcArm> {
    let (dc, offsets) = if incumbent.offsets.iter().any(|&o| o != 0) {
        let identity: Vec<u32> = (0..tree.nodes.len() as u32).collect();
        let tokens = tokenize_streams(pool, scratch, groups, tree, &identity, wp_params);
        let offsets = crate::dc_tree::median_leaf_offsets(&tokens, tree.nodes.len());
        if offsets.iter().all(|&o| o == 0) {
            return None;
        }
        let dc = map_ma_tokens(pool, &tokens, &incumbent.dc_leaf_ctx, Some(&offsets));
        (dc, offsets)
    } else {
        let dc = tokenize_streams(
            pool,
            scratch,
            groups,
            tree,
            &incumbent.dc_leaf_ctx,
            wp_params,
        );
        (dc, incumbent.offsets.clone())
    };
    let mut tokens = incumbent.tree.clone();
    crate::dc_tree::rewrite_ma_dc_leaves(&mut tokens, tree, &incumbent.dc_leaf_ctx, &offsets);
    Some(MaDcArm {
        dc,
        meta: incumbent.meta.clone(),
        tree: tokens,
        num_contexts: incumbent.num_contexts,
        dc_leaf_ctx: incumbent.dc_leaf_ctx.clone(),
        offsets,
    })
}

/// Re-pick every DC leaf's predictor by the cost of its residuals under the
/// leaf's clustered histogram in `code` (the learner picked by the leaf's
/// own order-0 entropy, before clustering merged it with others). Returns
/// the trees with the new leaves when any changed.
fn repick_leaf_predictors(
    groups: &[crate::lossless::DcPlanes],
    trees: &MaDcTrees,
    arm_leaf_ctx: &[u32],
    arm_offsets: &[i32],
    code: &OwnedEntropyCode,
    wp_params: WpParams,
) -> Option<MaDcTrees> {
    use crate::ma_tree::{MaNode, NUM_MA_PREDS};
    let cost_tables: Vec<Vec<f32>> = code
        .ans_histograms
        .iter()
        .map(|h| {
            h.freqs
                .iter()
                .map(|&f| {
                    if f == 0 {
                        crate::entropy::ANS_LOG_TAB_SIZE as f32
                    } else {
                        (f64::from(crate::entropy::ANS_LOG_TAB_SIZE) - f_log2(f64::from(f))) as f32
                    }
                })
                .collect()
        })
        .collect();
    let nodes = trees.dc.nodes.len();
    let mut cost = vec![0f32; nodes * NUM_MA_PREDS];
    for g in groups {
        crate::lossless::walk_dc_planes_predictors(g, &trees.dc, wp_params, |node, residuals| {
            let ctx = arm_leaf_ctx[node as usize] as usize;
            let cl = code.context_map[ctx] as usize;
            let config = code.hybrid_uint_configs[cl];
            let table = &cost_tables[cl];
            let row = &mut cost[node as usize * NUM_MA_PREDS..(node as usize + 1) * NUM_MA_PREDS];
            for (c, &r) in row.iter_mut().zip(residuals) {
                let (sym, nbits, _) = crate::entropy::uint_encode_with_config(
                    crate::entropy::pack_signed((r - i64::from(arm_offsets[node as usize])) as i32),
                    config,
                );
                *c += table[(sym as usize).min(table.len() - 1)] + nbits as f32;
            }
        });
    }
    let mut changed = false;
    let mut dc = trees.dc.clone();
    for (node, n) in dc.nodes.iter_mut().enumerate() {
        if let MaNode::Leaf { pred, .. } = n {
            let row = &cost[node * NUM_MA_PREDS..(node + 1) * NUM_MA_PREDS];
            let (best, _) = row.iter().enumerate().fold(
                (*pred as usize, row[*pred as usize]),
                |acc, (p, &c)| {
                    if c < acc.1 { (p, c) } else { acc }
                },
            );
            if best != *pred as usize {
                *pred = best as u32;
                changed = true;
            }
        }
    }
    changed.then(|| MaDcTrees {
        dc,
        meta: trees.meta.clone(),
    })
}

/// The MA-learned DC arm's budget at this effort.
pub(crate) fn ma_dc_budget(effort: &crate::effort::Effort) -> Option<MaDcBudget> {
    if effort.ma_dc_tree {
        Some(MaDcBudget::FULL)
    } else if effort.ma_dc_tree_deep {
        Some(MaDcBudget::DEEP_LITE)
    } else if effort.ma_dc_tree_lite {
        Some(MaDcBudget::LITE)
    } else if effort.ma_dc_tree_xlite {
        Some(MaDcBudget::XLITE)
    } else {
        None
    }
}

/// One exact palette for the already rounded Y, X, B values in each DC group.
/// Stop on the first high-cardinality group, before allocating any token streams.
fn dc_palettes(data: &[DcGroupData]) -> Option<Vec<crate::lossless::DcPlanes>> {
    use std::collections::HashMap;
    let mut groups = Vec::with_capacity(data.len());
    for (index, group) in data.iter().enumerate() {
        let channels = [1, 0, 2].map(|c| group.quant_dc.plane(c));
        let dims = channels.map(|p| (p.xsize(), p.ysize()));
        let (w, h) = dims[0];
        if dims.iter().any(|&d| d != (w, h)) || w * h < 256 {
            return None;
        }
        let samples = channels.map(|p| p.as_slice());
        let key = |i: usize| samples.map(|p| i32::from(p[i]));
        let cap = (w * h / 8).min(4096);
        let mut histogram = HashMap::new();
        for i in 0..w * h {
            *histogram.entry(key(i)).or_insert(0usize) += 1;
            if histogram.len() > cap {
                return None;
            }
        }
        let k = histogram.len();
        // The palette is a meta-channel, never a reference for the index map.
        if (k, 3) == (w, h) {
            return None;
        }
        let mut colors: Vec<_> = histogram
            .iter()
            .map(|(&c, &n)| (std::cmp::Reverse(n), c))
            .collect();
        colors.sort_unstable();
        for (i, &(_, c)) in colors.iter().enumerate() {
            histogram.insert(c, i);
        }
        let mut entries = Vec::with_capacity(3 * k);
        for c in 0..3 {
            entries.extend(colors.iter().map(|(_, v)| v[c]));
        }
        let indices = (0..w * h).map(|i| histogram[&key(i)] as i32).collect();
        groups.push(crate::lossless::DcPlanes {
            planes: vec![entries, indices],
            dims: vec![(k, 3), (w, h)],
            stream: 1 + index as i32,
        });
    }
    Some(groups)
}

/// Palette size of each DC group, and the coded arms to race.
type DcPaletteTrials = (Vec<u32>, Vec<(MaDcArm, OwnedEntropyCode)>);

/// Encode the transformed groups and their shared metadata code. The writer
/// compares actual section lengths after the AC sections are available.
pub(super) fn dc_palette_trials(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    data: &[DcGroupData],
    sharpness: i32,
    wp: WpParams,
    meta_tree: Option<crate::ma_tree::LearnedTree>,
) -> Option<DcPaletteTrials> {
    let groups = dc_palettes(data)?;
    let colors = groups.iter().map(|g| g.dims[0].0 as u32).collect();
    let pool = &ctx.thread_pool;
    let budget = MaDcBudget::DEEP_LITE;
    let dc = learn_planes(pool, scratch, &groups, budget, budget.max_leaves, wp)?;
    let metadata = meta_planes(data, sharpness);
    let meta = meta_tree
        .or_else(|| learn_meta_parts(pool, scratch, &metadata, budget, MA_META_MAX_LEAVES));
    let (tokens, props): (Vec<_>, Vec<_>) = data
        .iter()
        .map(|d| {
            let mut p = Vec::new();
            let t = collect_ac_metadata_tokens(d, &mut p, sharpness, true);
            (t, p)
        })
        .unzip();
    let arms = assemble_ma_arms(
        pool,
        scratch,
        &groups,
        Some(&metadata),
        &tokens,
        &props,
        wp,
        &MaDcTrees { dc, meta },
        false,
    );
    let mut trials = Vec::new();
    for arm in arms {
        let streams = || arm.dc.iter().chain(&arm.meta).map(Vec::as_slice);
        let mut code = crate::entropy::optimize_entropy_code_ac_streams(
            streams(),
            arm.num_contexts,
            &mut scratch.huffman_pool,
            true,
            ctx.speed,
            Some(pool),
        );
        crate::entropy::refine_entropy_bundle(
            &mut code,
            streams(),
            crate::entropy::AnsRefinement::Slow,
            pool,
            scratch,
        );
        trials.push((arm, code));
    }
    Some((colors, trials))
}

#[cfg(test)]
#[test]
fn dc_palette_round_trip_signed_yxb_and_ties() {
    let mut group = DcGroupData::new(16, 16).unwrap();
    // Two rare colors tie. Break the tie on signed Y, then X and B.
    let colors = [[3, 4, -9], [i16::MIN, 7, 1], [i16::MAX, -2, 3]];
    for y in 0..16 {
        for x in 0..16 {
            let color = colors[(x % 4usize).saturating_sub(1)];
            for (c, v) in color.into_iter().enumerate() {
                group.quant_dc.plane_row_mut(c, y)[x] = v;
            }
        }
    }
    let data = [group];
    let groups = dc_palettes(&data).unwrap();
    let p = &groups[0];
    assert_eq!(p.dims, [(3, 3), (16, 16)]);
    assert_eq!(&p.planes[0][..3], &[4, -2, 7]);
    for (row, c) in [1, 0, 2].into_iter().enumerate() {
        for (i, &rank) in p.planes[1].iter().enumerate() {
            assert_eq!(
                p.planes[0][3 * row + rank as usize],
                i32::from(data[0].quant_dc.plane(c).as_slice()[i])
            );
        }
    }
}

#[cfg(test)]
#[test]
fn dc_palette_bails_when_any_group_exceeds_the_budget() {
    let mut data = [
        DcGroupData::new(16, 16).unwrap(),
        DcGroupData::new(16, 16).unwrap(),
    ];
    for i in 0..256 {
        data[1].quant_dc.plane_row_mut(0, i / 16)[i % 16] = (i % 32) as i16;
    }
    let groups = dc_palettes(&data).unwrap();
    assert_eq!(groups[0].dims[0], (1, 3));
    assert_eq!(groups[1].dims[0], (32, 3));
    assert_eq!(groups[1].stream, 2);
    data[1].quant_dc.plane_row_mut(0, 0)[0] = 32;
    assert!(dc_palettes(&data).is_none());
}
