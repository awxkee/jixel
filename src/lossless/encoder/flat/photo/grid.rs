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
//! Choose a shallow gradient tree for the pooled 7×7 grid. Every cell,
//! including cells missed during sampling, retains its original code.
use super::{BINS, CUTS, CtTree, PREDICTOR_GRADIENT};

// Inclusive intervals along either gradient, indexed by their upper endpoint.
const INTERVALS: usize = BINS * (BINS + 1) / 2;

#[derive(Clone, Copy, Default)]
struct Plan {
    cost: [u64; 2],
    split: [Option<(u8, u8)>; 2],
}

#[derive(Clone, Copy)]
struct Rect {
    lo: [usize; 2],
    hi: [usize; 2],
}
impl Rect {
    #[inline]
    fn index(self) -> usize {
        let [a, b] = std::array::from_fn(|i| self.lo[i] + self.hi[i] * (self.hi[i] + 1) / 2);
        a * INTERVALS + b
    }
    #[inline]
    fn parts(self, axis: usize, cut: usize) -> (Self, Self) {
        let (mut left, mut right) = (self, self);
        left.hi[axis] = cut;
        right.lo[axis] = cut + 1;
        (left, right)
    }
    fn emit(self, plans: &[Plan], base: usize, parity: usize) -> CtTree {
        let Some((axis, cut)) = plans[self.index()].split[parity] else {
            // A rectangle gets the tag of its first cell. This keeps leaf tags
            // unique even when several rectangles share one prefix code.
            return CtTree::Leaf(
                PREDICTOR_GRADIENT,
                (base + self.lo[0] * BINS + self.lo[1]) as u32,
            );
        };
        let (axis, cut) = (usize::from(axis), usize::from(cut));
        let (le, gt) = self.parts(axis, cut);
        CtTree::Split(
            10 + axis as u32,
            CUTS[cut],
            Box::new(gt.emit(plans, base, 1 - parity)),
            Box::new(le.emit(plans, base, 1 - parity)),
        )
    }
}

pub(super) fn tree(c: usize, model: &[u8], samples: &[u32]) -> CtTree {
    let base = c * BINS * BINS;
    let model = &model[base..base + BINS * BINS];
    let samples = &samples[base..base + BINS * BINS];
    let mut plans = [Plan::default(); INTERVALS * INTERVALS];
    // The decoder can traverse two splits in one lookup after pruning
    // the channel. Charge sampled visits at even depths, plus a fixed
    // cost per split to discourage duplicating small subtrees.
    let penalty = 1 + samples.iter().map(|&v| u64::from(v)).sum::<u64>() / 16;
    // Increasing side lengths ensure both children have already been
    // solved for every possible split of this rectangle.
    for a in 0..BINS {
        for b in 0..BINS {
            for x in 0..BINS - a {
                for y in 0..BINS - b {
                    let rect = Rect {
                        lo: [x, y],
                        hi: [x + a, y + b],
                    };
                    let first = model[x * BINS + y];
                    let mut mass = 0u64;
                    let mut same = true;
                    for i in x..=x + a {
                        for j in y..=y + b {
                            let idx = i * BINS + j;
                            mass += u64::from(samples[idx]);
                            same &= model[idx] == first;
                        }
                    }
                    if same {
                        continue;
                    }
                    let mut best = Plan {
                        cost: [u64::MAX; 2],
                        split: [None; 2],
                    };
                    for axis in 0..2 {
                        for cut in rect.lo[axis]..rect.hi[axis] {
                            let (le, gt) = rect.parts(axis, cut);
                            let l = plans[le.index()];
                            let r = plans[gt.index()];
                            for state in 0..2 {
                                let cost = l.cost[1 - state] + r.cost[1 - state];
                                if cost < best.cost[state] {
                                    best.cost[state] = cost;
                                    best.split[state] = Some((axis as u8, cut as u8));
                                }
                            }
                        }
                    }
                    best.cost[0] += mass + penalty;
                    best.cost[1] += penalty;
                    plans[rect.index()] = best;
                }
            }
        }
    }
    Rect {
        lo: [0, 0],
        hi: [BINS - 1, BINS - 1],
    }
    .emit(&plans, base, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::context::emit_ct_tree;

    fn find(node: &CtTree, props: [i32; 2]) -> usize {
        match node {
            CtTree::Leaf(pred, tag) => {
                assert_eq!(*pred, PREDICTOR_GRADIENT);
                *tag as usize
            }
            CtTree::Split(prop, cut, gt, le) => {
                let value = props[*prop as usize - 10];
                find(if value > *cut { gt } else { le }, props)
            }
            CtTree::ConstLeaf(_, _) => unreachable!(),
        }
    }

    #[test]
    fn simplified_trees_preserve_each_model_entry() {
        const N: usize = 3 * BINS * BINS;
        let mut samples = [0; N];
        let mut model = [0; N];
        for (tag, (weight, id)) in samples.iter_mut().zip(&mut model).enumerate() {
            *weight = ((tag * 199) % 257) as u32;
            *id = match tag / (BINS * BINS) {
                0 => 0,
                1 => u8::from((tag / BINS) % BINS > 2 || tag % BINS > 4),
                _ => tag as u8,
            };
        }
        for (c, expected) in [1, 3, BINS * BINS].into_iter().enumerate() {
            let root = tree(c, &model, &samples);
            let mut tokens = Vec::new();
            let ids = emit_ct_tree(&root, &mut tokens);
            assert_eq!(ids.len(), expected);
            // Tags remain unique, even when many leaves refer to one code.
            let mut emitted = vec![false; ids.len()];
            for &id in ids.values() {
                emitted[id as usize] = true;
            }
            assert!(emitted.into_iter().all(|used| used));
            for i in 0..BINS {
                for j in 0..BINS {
                    let values = [i, j].map(|k| CUTS.get(k).copied().unwrap_or(510));
                    let tag = find(&root, values);
                    assert_eq!(tag / (BINS * BINS), c);
                    assert_eq!(model[tag], model[(c * BINS + i) * BINS + j]);
                }
            }
        }
    }
}
