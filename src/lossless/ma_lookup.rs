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
use crate::coder_scratch::LZ77_MAX_CONTEXTS;
use crate::ma_tree::{LearnedTree, MaNode, NUM_MA_PREDS, NUM_MA_PROPS};

// The learner reserves one context for distance symbols, so its split count
// is below this power-of-two capacity. The low bits index the split table
// even for lanes that have already reached a leaf.
const SPLIT_CAPACITY: usize = LZ77_MAX_CONTEXTS;
const SPLIT_MASK: u32 = SPLIT_CAPACITY as u32 - 1;
const LEAF: u32 = 1 << 31;
const PREDICTOR_BITS: u32 = 4;
// A split target holds the slot and its property. A leaf holds the predictor
// and context below that property field, so settled lanes read property zero.
const PROPERTY_SHIFT: u32 = SPLIT_CAPACITY.ilog2() + PREDICTOR_BITS;
const PROPERTY_MASK: u32 = (NUM_MA_PROPS.next_power_of_two() - 1) as u32;
const _: () = assert!(SPLIT_CAPACITY.is_power_of_two());
const _: () = assert!(NUM_MA_PREDS <= 1 << PREDICTOR_BITS);
const _: () = assert!((PROPERTY_MASK as u64) << PROPERTY_SHIFT < LEAF as u64);

#[derive(Clone, Copy, Default)]
struct Split {
    value: i32,
    // Both targets share one load: low word for <=, high word for >.
    children: u64,
}

impl Split {
    #[inline]
    fn select(&self, value: i32) -> u32 {
        if value > self.value {
            (self.children >> u32::BITS) as u32
        } else {
            self.children as u32
        }
    }
}

#[inline]
fn leaf(target: u32) -> (u32, u32) {
    (
        (target & !LEAF) >> PREDICTOR_BITS,
        target & ((1 << PREDICTOR_BITS) - 1),
    )
}

/// An execution form of the emitted tree for one fixed channel and stream id. The
/// original tree still drives learning, estimates, and codestream emission.
/// Leaf targets embed the original context and predictor, avoiding another
/// node load and a separate context-table lookup at every pixel.
pub(crate) struct MaLookup {
    splits: Box<[Split; SPLIT_CAPACITY]>,
    split_count: usize,
    root: u32,
    needs_wp: bool,
    reference_planes: usize,
}

impl MaLookup {
    pub(crate) fn new(tree: &LearnedTree, contexts: &[u32], channel: u32, stream: i32) -> Self {
        let mut lookup = Self {
            splits: Box::new([Split::default(); SPLIT_CAPACITY]),
            split_count: 0,
            root: 0,
            needs_wp: false,
            reference_planes: 0,
        };
        lookup.root = lookup.add_node(tree, contexts, [channel as i32, stream], 0);
        lookup
    }

    fn add_node(
        &mut self,
        tree: &LearnedTree,
        contexts: &[u32],
        fixed: [i32; 2],
        index: u32,
    ) -> u32 {
        match tree.nodes[index as usize] {
            MaNode::Leaf { pred, .. } => {
                let context = contexts[index as usize];
                assert!(pred < NUM_MA_PREDS as u32);
                assert!(context < LZ77_MAX_CONTEXTS as u32);
                self.needs_wp |= pred == 6;
                LEAF | (context << PREDICTOR_BITS) | pred
            }
            MaNode::Split { prop, val, gt, le } => {
                assert!((prop as usize) < NUM_MA_PROPS);
                // These properties are constant throughout this channel's
                // stream. Folding them preserves every possible pixel route.
                if prop <= 1 {
                    let value = fixed[prop as usize];
                    return self.add_node(tree, contexts, fixed, if value > val { gt } else { le });
                }
                let slot = self.split_count;
                assert!(slot < SPLIT_CAPACITY);
                self.split_count += 1;
                self.needs_wp |= prop == 15;
                if prop >= 16 {
                    self.reference_planes =
                        self.reference_planes.max((usize::from(prop) - 16) / 4 + 1);
                }
                let le = self.add_node(tree, contexts, fixed, le);
                let gt = self.add_node(tree, contexts, fixed, gt);
                self.splits[slot] = Split {
                    value: val,
                    children: u64::from(le) | (u64::from(gt) << u32::BITS),
                };
                slot as u32 | (u32::from(prop) << PROPERTY_SHIFT)
            }
        }
    }

    /// With no remaining splits, every pixel uses the same context and predictor.
    pub(super) fn single_leaf(&self) -> Option<(u32, u32)> {
        (self.root & LEAF != 0).then(|| leaf(self.root))
    }

    pub(super) fn needs_wp(&self) -> bool {
        self.needs_wp
    }

    /// Number of leading reference planes the folded tree can read.
    pub(super) fn reference_planes(&self) -> usize {
        self.reference_planes
    }

    /// Return the unchanged leaf context and predictor for this channel.
    #[inline]
    pub(crate) fn lookup(&self, properties: &[i32; NUM_MA_PROPS]) -> (u32, u32) {
        let mut target = self.root;
        while target & LEAF == 0 {
            let split = &self.splits[(target & SPLIT_MASK) as usize];
            target = split.select(properties[(target >> PROPERTY_SHIFT) as usize]);
        }
        leaf(target)
    }

    /// For a flat span, only X and reference properties can vary. Reject
    /// any X split that changes branch before the last pixel. The caller
    /// must check the reference planes used along the remaining path.
    pub(super) fn flat_leaf(
        &self,
        properties: &[i32; NUM_MA_PROPS],
        last_x: i32,
    ) -> Option<((u32, u32), usize)> {
        let mut target = self.root;
        let mut refs = 0;
        while target & LEAF == 0 {
            let split = &self.splits[(target & SPLIT_MASK) as usize];
            let prop = (target >> PROPERTY_SHIFT) as usize;
            if prop >= 16 {
                refs |= 1 << ((prop - 16) / 4);
            } else if prop == 3 && properties[3] <= split.value && last_x > split.value {
                return None;
            }
            target = split.select(properties[prop]);
        }
        Some((leaf(target), refs))
    }

    /// [`Self::lookup`] for a batch of pixels walked in step. One pixel's
    /// walk is a chain of dependent loads; independent chains overlap, and
    /// the loop ends once for the batch instead of once per pixel.
    #[inline]
    pub(super) fn lookup_batch<const N: usize>(
        &self,
        properties: &[[i32; NUM_MA_PROPS]; N],
    ) -> [(u32, u32); N] {
        if let Some(result) = self.single_leaf() {
            return [result; N];
        }
        // The first non-constant split always occupies slot zero. All lanes
        // use its property and none has settled yet.
        let root = &self.splits[0];
        let property = (self.root >> PROPERTY_SHIFT) as usize;
        let mut targets: [u32; N] = std::array::from_fn(|i| root.select(properties[i][property]));
        while targets.iter().any(|target| target & LEAF == 0) {
            for (target, properties) in targets.iter_mut().zip(properties) {
                // Both loads depend only on the target, so the pixel property
                // can be read in parallel with the split's threshold and children.
                let split = &self.splits[(*target & SPLIT_MASK) as usize];
                let property = (*target >> PROPERTY_SHIFT) & PROPERTY_MASK;
                let next = split.select(properties[property as usize]);
                *target = if *target & LEAF == 0 { next } else { *target };
            }
        }
        targets.map(leaf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(tree: &LearnedTree, contexts: &[u32], channel: u32, mut p: [i32; NUM_MA_PROPS]) {
        p[0] = channel as i32;
        for stream in [0, 21, 77, i32::MIN, i32::MAX] {
            p[1] = stream;
            let lookup = MaLookup::new(tree, contexts, channel, stream);
            let (node, pred) = tree.lookup(&p);
            assert_eq!(lookup.lookup(&p), (contexts[node as usize], pred));
            assert_eq!(lookup.lookup_batch(&[p; 3]), [lookup.lookup(&p); 3]);
        }
    }

    #[test]
    fn lookup_preserves_every_property_comparison_and_constant_branch() {
        for prop in 0..NUM_MA_PROPS as u8 {
            for threshold in [i32::MIN, -1, 0, 1, i32::MAX] {
                let tree = LearnedTree {
                    nodes: vec![
                        MaNode::Split {
                            prop,
                            val: threshold,
                            gt: 1,
                            le: 2,
                        },
                        MaNode::Leaf {
                            pred: 13,
                            offset: 0,
                        },
                        MaNode::Leaf { pred: 6, offset: 0 },
                    ],
                    est_bits: 0.,
                    flat_bits: 0.,
                };
                let contexts = [u32::MAX, LZ77_MAX_CONTEXTS as u32 - 1, 7];
                for channel in [0, 1, 7, u32::MAX] {
                    for value in [
                        i32::MIN,
                        threshold.saturating_sub(1),
                        threshold,
                        threshold.saturating_add(1),
                        i32::MAX,
                    ] {
                        let mut p = [0; NUM_MA_PROPS];
                        p[prop as usize] = value;
                        check(&tree, &contexts, channel, p);
                    }
                    let lookup = MaLookup::new(&tree, &contexts, channel, 0);
                    if prop <= 1 {
                        assert_eq!(lookup.split_count, 0);
                        let value = if prop == 0 { channel as i32 } else { 0 };
                        assert_eq!(lookup.needs_wp(), value <= threshold);
                    } else {
                        assert_eq!(lookup.split_count, 1);
                        assert!(lookup.needs_wp());
                    }
                }
            }
        }
    }

    #[test]
    fn batch_keeps_early_leaves_while_other_pixels_follow_reference_splits() {
        let last = NUM_MA_PROPS - 1;
        let tree = LearnedTree {
            nodes: vec![
                MaNode::Split {
                    prop: 3,
                    val: 1,
                    gt: 2,
                    le: 1,
                },
                MaNode::Leaf {
                    pred: 13,
                    offset: 0,
                },
                MaNode::Split {
                    prop: last as u8,
                    val: -1,
                    gt: 3,
                    le: 4,
                },
                MaNode::Leaf { pred: 6, offset: 0 },
                MaNode::Leaf { pred: 0, offset: 0 },
            ],
            est_bits: 0.,
            flat_bits: 0.,
        };
        let contexts = [u32::MAX, LZ77_MAX_CONTEXTS as u32 - 1, u32::MAX, 1, 0];
        let lookup = MaLookup::new(&tree, &contexts, 0, 0);
        let batch = std::array::from_fn::<_, 8, _>(|x| {
            let mut props = [0; NUM_MA_PROPS];
            props[3] = x as i32;
            props[last] = (x % 2) as i32 - 1;
            props
        });
        let expected = batch.map(|props| {
            let (node, pred) = tree.lookup(&props);
            (contexts[node as usize], pred)
        });
        assert_eq!(lookup.lookup_batch(&batch), expected);
    }

    #[test]
    fn lookup_preserves_all_routes_near_the_split_capacity() {
        const DEPTH: usize = SPLIT_CAPACITY.ilog2() as usize;
        const { assert!(DEPTH + 2 <= NUM_MA_PROPS) };
        fn build(
            nodes: &mut Vec<MaNode>,
            contexts: &mut Vec<u32>,
            depth: usize,
            leaves: &mut u32,
        ) -> u32 {
            let index = nodes.len() as u32;
            nodes.push(MaNode::Leaf { pred: 0, offset: 0 });
            contexts.push(u32::MAX);
            if depth == 0 {
                nodes[index as usize] = MaNode::Leaf {
                    pred: *leaves % NUM_MA_PREDS as u32,
                    offset: 0,
                };
                contexts[index as usize] = SPLIT_CAPACITY as u32 - 1 - *leaves;
                *leaves += 1;
            } else {
                let le = build(nodes, contexts, depth - 1, leaves);
                let gt = build(nodes, contexts, depth - 1, leaves);
                nodes[index as usize] = MaNode::Split {
                    prop: (2 + DEPTH - depth) as u8,
                    val: 0,
                    gt,
                    le,
                };
            }
            index
        }
        let mut nodes = Vec::new();
        let mut contexts = Vec::new();
        build(&mut nodes, &mut contexts, DEPTH, &mut 0);
        let tree = LearnedTree {
            nodes,
            est_bits: 0.,
            flat_bits: 0.,
        };
        let lookup = MaLookup::new(&tree, &contexts, 3, 0);
        assert_eq!(lookup.split_count, SPLIT_CAPACITY - 1);
        for route in 0..SPLIT_CAPACITY {
            let mut p = [0; NUM_MA_PROPS];
            p[0] = 3;
            for (bit, value) in p[2..2 + DEPTH].iter_mut().enumerate() {
                *value = if route & (1 << bit) == 0 { -1 } else { 1 };
            }
            let (node, pred) = tree.lookup(&p);
            assert_eq!(lookup.lookup(&p), (contexts[node as usize], pred));
        }
    }

    #[test]
    fn lookup_rejects_fields_that_would_be_truncated() {
        for (nodes, contexts) in [
            (
                vec![MaNode::Leaf {
                    pred: NUM_MA_PREDS as u32,
                    offset: 0,
                }],
                vec![0],
            ),
            (
                vec![MaNode::Leaf { pred: 0, offset: 0 }],
                vec![LZ77_MAX_CONTEXTS as u32],
            ),
            (
                vec![MaNode::Split {
                    prop: NUM_MA_PROPS as u8,
                    val: 0,
                    gt: 0,
                    le: 0,
                }],
                vec![0],
            ),
        ] {
            let tree = LearnedTree {
                nodes,
                est_bits: 0.,
                flat_bits: 0.,
            };
            assert!(std::panic::catch_unwind(|| MaLookup::new(&tree, &contexts, 0, 0)).is_err());
        }
    }
}
