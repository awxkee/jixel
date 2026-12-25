/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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

//! A fixed gradient-grid tree for the DC image at UltraFast.
//!
//! Each channel splits on W-NW (property 10) and NW-N (property 11), and
//! on large images also on N-NE (property 12), at cuts fitted to the planes.
//! Every leaf predicts with the clamped gradient, so neither the weighted
//! predictor nor a tree search runs. A row is classified by a branch-free
//! kernel over its neighbor slices; a second walk maps classes to contexts,
//! stores the tokens and counts each context's symbols.

use crate::entropy::{Histogram, Token, pack_signed, uint_encode};
use crate::ma_tree::{LearnedTree, MaNode};
use crate::thread_pool::ThreadPool;

const PREDICTOR_GRADIENT: u32 = 5;
const PROP_CHANNEL: u8 = 0;
const PROP_W_NW: u8 = 10;
const PROP_NW_N: u8 = 11;
const PROP_N_NE: u8 = 12;

/// DC samples (all channels) below which each gradient has five classes.
/// A 7x7 grid costs more in tables than it saves on a Kodak-size frame.
const SEVEN_BINS_MIN_SAMPLES: usize = 1 << 16;
/// DC samples from which N-NE joins the grid: clustering its 441 contexts
/// is a fixed cost that only large frames repay.
const NORTH_EAST_MIN_SAMPLES: usize = 1 << 19;
/// N-NE splits by sign alone.
const NORTH_EAST_CUTS: [i32; 2] = [-1, 0];
/// About this many rows of a channel, spread over its groups, fit its cuts.
const FIT_ROWS: usize = 64;
/// Every group contributes at least this many of them.
const FIT_GROUP_ROWS: usize = 4;
/// Magnitude bins of the fit; larger differences share the last one.
const FIT_BINS: usize = 1 << 12;
const MAX_CUTS: usize = 6;
/// Class combinations of one channel, rounded up to a power of two.
const TABLE: usize = 256;
const _: () = assert!((MAX_CUTS + 1) * (MAX_CUTS + 1) * (NORTH_EAST_CUTS.len() + 1) <= TABLE);

/// The DC planes of one group in coded order (Y, X, B), each `dims` wide and
/// tall with no row padding.
pub(crate) struct GroupPlanes<'a> {
    pub(crate) planes: [&'a [i16]; 3],
    pub(crate) dims: [(usize, usize); 3],
}

/// Ascending cuts of one property: class `k` holds the values above exactly
/// `k` cuts. Unused slots hold `i32::MAX`, which no value exceeds, so the
/// class of a value is a sum over all of them.
#[derive(Clone, Copy)]
struct Cuts {
    values: [i32; MAX_CUTS],
    len: usize,
}

impl Cuts {
    const NONE: Self = Self {
        values: [i32::MAX; MAX_CUTS],
        len: 0,
    };

    fn new(cuts: &[i32]) -> Self {
        debug_assert!(cuts.is_sorted_by(|a, b| a < b));
        let mut values = [i32::MAX; MAX_CUTS];
        values[..cuts.len()].copy_from_slice(cuts);
        Self {
            values,
            len: cuts.len(),
        }
    }

    fn as_slice(&self) -> &[i32] {
        &self.values[..self.len]
    }

    #[inline(always)]
    fn class(&self, v: i32) -> u32 {
        self.values.iter().map(|&c| u32::from(v > c)).sum()
    }

    /// Symmetric cuts around zero from quantiles of the nonzero magnitudes
    /// counted in `magnitudes`.
    fn fit(magnitudes: &[u32; FIT_BINS], bins: usize) -> Self {
        let nonzero: u64 = magnitudes[1..].iter().map(|&n| u64::from(n)).sum();
        let quantile = |f: f64| -> i32 {
            if nonzero == 0 {
                return 1;
            }
            let rank = ((nonzero - 1) as f64 * f) as u64;
            let mut seen = 0u64;
            for (magnitude, &n) in magnitudes.iter().enumerate().skip(1) {
                seen += u64::from(n);
                if seen > rank {
                    return magnitude as i32;
                }
            }
            unreachable!()
        };
        if bins == 5 {
            let t = quantile(0.6);
            Self::new(&[-t - 1, -1, 0, t])
        } else {
            let near = quantile(0.5);
            let far = quantile(0.85).max(near + 1);
            Self::new(&[-far - 1, -near - 1, -1, 0, near, far])
        }
    }
}

/// The grid of one channel.
#[derive(Clone, Copy)]
struct Channel {
    w_nw: Cuts,
    nw_n: Cuts,
    /// `Cuts::NONE` without the N-NE level: every sample is in class 0.
    n_ne: Cuts,
}

impl Channel {
    /// Split levels from the root down.
    fn levels(&self) -> impl Iterator<Item = (u8, &[i32])> {
        [
            (PROP_W_NW, self.w_nw.as_slice()),
            (PROP_NW_N, self.nw_n.as_slice()),
            (PROP_N_NE, self.n_ne.as_slice()),
        ]
        .into_iter()
        .filter(|(_, cuts)| !cuts.is_empty())
    }

    /// Class index and packed gradient residual of one sample.
    #[inline(always)]
    fn sample(&self, value: i32, left: i32, top: i32, top_left: i32, top_right: i32) -> (u16, u32) {
        let index = (self.w_nw.class(left - top_left) * (self.nw_n.len as u32 + 1)
            + self.nw_n.class(top_left - top))
            * (self.n_ne.len as u32 + 1)
            + self.n_ne.class(top - top_right);
        let prediction = (left + top - top_left)
            .max(left.min(top))
            .min(left.max(top));
        (index as u16, pack_signed(value - prediction))
    }

    /// `sample` over a run of samples with all four neighbors in slices.
    #[inline]
    fn classify(
        &self,
        values: &[i16],
        left: &[i16],
        top: &[i16],
        top_left: &[i16],
        top_right: &[i16],
        index: &mut [u16],
        residual: &mut [u32],
    ) {
        let n = values.len();
        let (left, top, top_left, top_right) =
            (&left[..n], &top[..n], &top_left[..n], &top_right[..n]);
        let (index, residual) = (&mut index[..n], &mut residual[..n]);
        for i in 0..n {
            (index[i], residual[i]) = self.sample(
                i32::from(values[i]),
                i32::from(left[i]),
                i32::from(top[i]),
                i32::from(top_left[i]),
                i32::from(top_right[i]),
            );
        }
    }
}

pub(crate) struct DcGrid {
    pub(crate) tree: LearnedTree,
    channels: [Channel; 3],
}

/// Splits of the first level over `cuts`, then the next level under each
/// class.
fn branch(nodes: &mut Vec<MaNode>, levels: &[(u8, &[i32])], cuts: &[i32]) -> u32 {
    if cuts.is_empty() {
        if let [_, rest @ ..] = levels
            && let Some(&(_, next)) = rest.first()
        {
            return branch(nodes, rest, next);
        }
        nodes.push(MaNode::Leaf {
            pred: PREDICTOR_GRADIENT,
            offset: 0,
        });
        return nodes.len() as u32 - 1;
    }
    let id = nodes.len();
    let mid = cuts.len() / 2;
    nodes.push(MaNode::Leaf { pred: 0, offset: 0 });
    let gt = branch(nodes, levels, &cuts[mid + 1..]);
    let le = branch(nodes, levels, &cuts[..mid]);
    nodes[id] = MaNode::Split {
        prop: levels[0].0,
        val: cuts[mid],
        gt,
        le,
    };
    id as u32
}

impl DcGrid {
    /// Fit the grid to the planes; `samples` counts every channel's DC.
    pub(crate) fn fit(groups: &[GroupPlanes<'_>], samples: usize) -> Self {
        let bins = if samples < SEVEN_BINS_MIN_SAMPLES {
            5
        } else {
            7
        };
        let n_ne = if samples >= NORTH_EAST_MIN_SAMPLES {
            Cuts::new(&NORTH_EAST_CUTS)
        } else {
            Cuts::NONE
        };
        let group_rows = (FIT_ROWS / groups.len().max(1)).max(FIT_GROUP_ROWS);
        // Two placeholders for the channel splits at the root.
        let mut nodes = vec![MaNode::Leaf { pred: 0, offset: 0 }; 2];
        let mut roots = [0u32; 3];
        let channels = std::array::from_fn(|m| {
            // Magnitudes of W-NW and NW-N at the interior samples of the
            // fitted rows.
            let mut vertical = [0u32; FIT_BINS];
            let mut horizontal = [0u32; FIT_BINS];
            let bin = |d: i32| (d.unsigned_abs() as usize).min(FIT_BINS - 1);
            for g in groups {
                let (w, h) = g.dims[m];
                if w < 3 {
                    continue;
                }
                let step = (h / group_rows).max(1);
                for y in (1..h).step_by(step) {
                    let up = &g.planes[m][(y - 1) * w..y * w];
                    let cur = &g.planes[m][y * w..y * w + w - 2];
                    for (&west, &[north_west, north]) in cur.iter().zip(up.array_windows()) {
                        let north_west = i32::from(north_west);
                        vertical[bin(i32::from(west) - north_west)] += 1;
                        horizontal[bin(north_west - i32::from(north))] += 1;
                    }
                }
            }
            let channel = Channel {
                w_nw: Cuts::fit(&vertical, bins),
                nw_n: Cuts::fit(&horizontal, bins),
                n_ne,
            };
            let levels: Vec<_> = channel.levels().collect();
            roots[m] = branch(&mut nodes, &levels, levels[0].1);
            channel
        });
        nodes[1] = MaNode::Split {
            prop: PROP_CHANNEL,
            val: 0,
            gt: roots[1],
            le: roots[0],
        };
        nodes[0] = MaNode::Split {
            prop: PROP_CHANNEL,
            val: 1,
            gt: roots[2],
            le: 1,
        };
        Self {
            tree: LearnedTree {
                nodes,
                est_bits: 0.0,
                flat_bits: 0.0,
            },
            channels,
        }
    }

    /// The context of every class index of channel `m`: the tree leaf a
    /// representative of each class reaches. Unused slots stay zero.
    fn contexts(&self, m: usize, leaf_ctx: &[u32]) -> [u32; TABLE] {
        let levels: Vec<_> = self.channels[m].levels().collect();
        let total: usize = levels.iter().map(|(_, cuts)| cuts.len() + 1).product();
        let mut table = [0u32; TABLE];
        for (slot, context) in table[..total].iter_mut().enumerate() {
            let mut index = slot;
            let mut props = [0i32; PROP_N_NE as usize + 1];
            props[PROP_CHANNEL as usize] = m as i32;
            for &(prop, cuts) in levels.iter().rev() {
                let class = index % (cuts.len() + 1);
                index /= cuts.len() + 1;
                props[prop as usize] = if class == 0 {
                    cuts[0]
                } else {
                    cuts[class - 1] + 1
                };
            }
            let mut node = 0usize;
            *context = loop {
                match self.tree.nodes[node] {
                    MaNode::Split { prop, val, gt, le } => {
                        node = if props[prop as usize] > val { gt } else { le } as usize;
                    }
                    MaNode::Leaf { .. } => break leaf_ctx[node],
                }
            };
        }
        table
    }

    /// Tokens of every group in channel order, numbered by `leaf_ctx` (the
    /// context of each tree node), and the symbol counts of each context.
    pub(crate) fn tokenize(
        &self,
        groups: &[GroupPlanes<'_>],
        leaf_ctx: &[u32],
        num_contexts: usize,
        pool: &ThreadPool,
    ) -> (Vec<Vec<Token>>, Vec<Histogram>) {
        let tables: [[u32; TABLE]; 3] = std::array::from_fn(|m| self.contexts(m, leaf_ctx));
        let parts = pool.map(groups.len(), |g| {
            let group = &groups[g];
            let mut counts = vec![Histogram::new(); num_contexts];
            let total = group.dims.iter().map(|&(w, h)| w * h).sum();
            let mut tokens = vec![Token::new(0, 0); total];
            let width = group.dims.iter().map(|d| d.0).max().unwrap_or(0);
            let mut index = vec![0u16; width];
            let mut residual = vec![0u32; width];
            let mut rest = tokens.as_mut_slice();
            for m in 0..3 {
                let (w, h) = group.dims[m];
                let (out, tail) = rest.split_at_mut(w * h);
                rest = tail;
                tokenize_plane(
                    &self.channels[m],
                    &tables[m],
                    group.planes[m],
                    w,
                    out,
                    &mut counts,
                    &mut index,
                    &mut residual,
                );
            }
            (tokens, counts)
        });
        // The walks leave the totals to this merge.
        let mut counts = vec![Histogram::new(); num_contexts];
        let mut tokens = Vec::with_capacity(parts.len());
        for (group, part) in parts {
            for (sum, h) in counts.iter_mut().zip(&part) {
                for (o, &n) in sum.counts.iter_mut().zip(h.counts.iter()) {
                    *o += n;
                    sum.total_count += n;
                }
            }
            tokens.push(group);
        }
        (tokens, counts)
    }
}

/// One plane into `out`, a token per sample in raster order. `counts` gets
/// the symbols only; its totals are left alone.
#[allow(clippy::too_many_arguments)]
fn tokenize_plane(
    channel: &Channel,
    table: &[u32; TABLE],
    plane: &[i16],
    w: usize,
    out: &mut [Token],
    counts: &mut [Histogram],
    index: &mut [u16],
    residual: &mut [u32],
) {
    if w == 0 {
        return;
    }
    let (index, residual) = (&mut index[..w], &mut residual[..w]);
    let mut north: &[i16] = &[];
    for (cur, out) in plane.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
        if north.is_empty() {
            // Without a row above, every neighbor is the sample on the left
            // (zero for the first one).
            (index[0], residual[0]) = channel.sample(i32::from(cur[0]), 0, 0, 0, 0);
            let left = &cur[..w - 1];
            channel.classify(
                &cur[1..],
                left,
                left,
                left,
                left,
                &mut index[1..],
                &mut residual[1..],
            );
        } else {
            // First column: W and NW replicate N.
            let top = i32::from(north[0]);
            let top_right = north.get(1).map_or(top, |&v| i32::from(v));
            (index[0], residual[0]) = channel.sample(i32::from(cur[0]), top, top, top, top_right);
            if w > 2 {
                channel.classify(
                    &cur[1..w - 1],
                    cur,
                    &north[1..],
                    north,
                    &north[2..],
                    &mut index[1..],
                    &mut residual[1..],
                );
            }
            // Last column: NE replicates N.
            if w > 1 {
                let x = w - 1;
                let top = i32::from(north[x]);
                (index[x], residual[x]) = channel.sample(
                    i32::from(cur[x]),
                    i32::from(cur[x - 1]),
                    top,
                    i32::from(north[x - 1]),
                    top,
                );
            }
        }
        for ((token, &index), &value) in out.iter_mut().zip(index.iter()).zip(residual.iter()) {
            let context = table[usize::from(index) % TABLE];
            let symbols = &mut counts[context as usize].counts;
            symbols[uint_encode(value).0 as usize % symbols.len()] += 1;
            *token = Token::new(context, value);
        }
        north = cur;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weighted_predictor::WpParams;

    fn noise(seed: &mut u32) -> i32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 24) as i32
    }

    /// Smooth ramps with noise of a different strength on each channel.
    fn planes(dims: [(usize, usize); 3], seed: u32) -> [Vec<i16>; 3] {
        let mut seed = seed;
        std::array::from_fn(|m| {
            let (w, h) = dims[m];
            (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w.max(1)) as i32, (i / w.max(1)) as i32);
                    let spread = [64, 6, 12][m];
                    (3 * x - 2 * y + noise(&mut seed) % spread - spread / 2) as i16
                })
                .collect()
        })
    }

    fn leaves(tree: &LearnedTree) -> usize {
        tree.nodes
            .iter()
            .filter(|n| matches!(n, MaNode::Leaf { .. }))
            .count()
    }

    #[test]
    fn grid_grows_with_the_dc_image() {
        let dims = [(40, 30); 3];
        let data = planes(dims, 7);
        let group = || GroupPlanes {
            planes: [&data[0], &data[1], &data[2]],
            dims,
        };
        let small = DcGrid::fit(&[group()], SEVEN_BINS_MIN_SAMPLES - 1);
        let mid = DcGrid::fit(&[group()], SEVEN_BINS_MIN_SAMPLES);
        let large = DcGrid::fit(&[group()], NORTH_EAST_MIN_SAMPLES);
        assert_eq!(leaves(&small.tree), 3 * 5 * 5);
        assert_eq!(leaves(&mid.tree), 3 * 7 * 7);
        assert_eq!(leaves(&large.tree), 3 * 7 * 7 * (NORTH_EAST_CUTS.len() + 1));
        for grid in [&small, &mid, &large] {
            // A binary tree: one split less than leaves.
            assert_eq!(grid.tree.nodes.len(), 2 * leaves(&grid.tree) - 1);
            for channel in &grid.channels {
                for (_, cuts) in channel.levels() {
                    assert!(cuts.is_sorted_by(|a, b| a < b));
                }
            }
        }
    }

    #[test]
    fn histogram_quantiles_match_sorted_magnitudes() {
        let mut seed = 5u32;
        for (len, spread) in [(0usize, 1), (1, 3), (2, 9), (999, 40), (5000, 700)] {
            let values: Vec<i32> = (0..len)
                .map(|_| noise(&mut seed) * spread / 255 - spread / 2)
                .collect();
            let mut magnitudes = [0u32; FIT_BINS];
            for &v in &values {
                magnitudes[v.unsigned_abs() as usize] += 1;
            }
            let mut sorted: Vec<i32> = values
                .iter()
                .filter(|&&v| v != 0)
                .map(|v| v.abs())
                .collect();
            sorted.sort_unstable();
            let quantile = |f: f64| {
                if sorted.is_empty() {
                    1
                } else {
                    sorted[((sorted.len() - 1) as f64 * f) as usize]
                }
            };
            let t = quantile(0.6);
            assert_eq!(Cuts::fit(&magnitudes, 5).as_slice(), [-t - 1, -1, 0, t]);
            let near = quantile(0.5);
            let far = quantile(0.85).max(near + 1);
            assert_eq!(
                Cuts::fit(&magnitudes, 7).as_slice(),
                [-far - 1, -near - 1, -1, 0, near, far]
            );
        }
    }

    #[test]
    fn padded_cuts_classify_like_a_count_of_exceeded_cuts() {
        for cuts in [&[][..], &[-1, 0], &[-9, -1, 0, 8], &[-40, -3, -1, 0, 2, 39]] {
            let padded = Cuts::new(cuts);
            assert_eq!(padded.as_slice(), cuts);
            for v in -50..=50 {
                let expected = cuts.iter().filter(|&&c| v > c).count() as u32;
                assert_eq!(padded.class(v), expected);
            }
            assert_eq!(padded.class(i32::MAX), cuts.len() as u32);
            assert_eq!(padded.class(i32::MIN), 0);
        }
    }

    #[test]
    fn flat_planes_still_fit_distinct_cuts() {
        let dims = [(9, 5); 3];
        let data: [Vec<i16>; 3] = std::array::from_fn(|_| vec![17; 45]);
        let group = GroupPlanes {
            planes: [&data[0], &data[1], &data[2]],
            dims,
        };
        for samples in [1, SEVEN_BINS_MIN_SAMPLES, NORTH_EAST_MIN_SAMPLES] {
            let grid = DcGrid::fit(std::slice::from_ref(&group), samples);
            for channel in &grid.channels {
                for (_, cuts) in channel.levels() {
                    assert!(cuts.is_sorted_by(|a, b| a < b));
                }
            }
            let leaf_ctx: Vec<u32> = (0..grid.tree.nodes.len() as u32).collect();
            let (tokens, counts) = grid.tokenize(
                std::slice::from_ref(&group),
                &leaf_ctx,
                leaf_ctx.len(),
                &ThreadPool::new_lossless(1),
            );
            // Only the first sample of each plane is not predicted exactly.
            assert_eq!(tokens[0].iter().filter(|t| t.value != 0).count(), 3);
            assert_eq!(counts.iter().map(|h| h.total_count).sum::<u32>(), 3 * 45);
        }
    }

    #[test]
    fn tokens_and_counts_match_the_generic_tree_tokenizer() {
        // Two groups, with single rows, single columns and planes of
        // different sizes among them.
        let shapes = [
            [(37, 23), (37, 23), (37, 23)],
            [(1, 9), (11, 1), (2, 2)],
            [(1, 1), (0, 0), (3, 17)],
        ];
        for samples in [1, SEVEN_BINS_MIN_SAMPLES, NORTH_EAST_MIN_SAMPLES] {
            let data: Vec<[Vec<i16>; 3]> = shapes
                .iter()
                .enumerate()
                .map(|(i, &dims)| planes(dims, 11 + i as u32))
                .collect();
            let groups: Vec<GroupPlanes<'_>> = data
                .iter()
                .zip(shapes)
                .map(|(d, dims)| GroupPlanes {
                    planes: [&d[0], &d[1], &d[2]],
                    dims,
                })
                .collect();
            let grid = DcGrid::fit(&groups, samples);
            // Any numbering of the leaves; here a reversed one.
            let nodes = grid.tree.nodes.len() as u32;
            let leaf_ctx: Vec<u32> = (0..nodes).map(|i| nodes - 1 - i).collect();
            for threads in [1, 3] {
                let pool = ThreadPool::new_lossless(threads);
                let (tokens, counts) = grid.tokenize(&groups, &leaf_ctx, nodes as usize, &pool);
                let mut expected_counts = vec![Histogram::new(); nodes as usize];
                for (g, (d, dims)) in data.iter().zip(shapes).enumerate() {
                    let reference = crate::lossless::DcPlanes {
                        planes: d
                            .iter()
                            .map(|p| p.iter().map(|&v| i32::from(v)).collect())
                            .collect(),
                        dims: dims.to_vec(),
                        stream: 1 + g as i32,
                    };
                    let mut expected = Vec::new();
                    for c in 0..3 {
                        crate::lossless::tokenize_dc_channel(
                            &reference,
                            c,
                            &grid.tree,
                            &leaf_ctx,
                            &[],
                            WpParams::DEFAULT,
                            &mut expected,
                        );
                    }
                    assert_eq!(tokens[g].len(), expected.len());
                    for (i, (a, b)) in tokens[g].iter().zip(&expected).enumerate() {
                        assert_eq!(
                            (a.context, a.value),
                            (b.context, b.value),
                            "group {g} token {i} with {samples} samples"
                        );
                        expected_counts[b.context as usize].add(uint_encode(b.value).0);
                    }
                }
                for (a, b) in counts.iter().zip(&expected_counts) {
                    assert_eq!(a.counts, b.counts);
                    assert_eq!(a.total_count, b.total_count);
                }
            }
        }
    }
}
