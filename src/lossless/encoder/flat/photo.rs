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
//! Sample gradient rows to classify the image and fit prefix codes. Write each
//! gradient group directly from the color planes. Its intermediate tokens
//! are one row of packed (local context, signed residual) pairs.
//!
//! With fast decoding, property 1 selects a code once per group. Fast
//! can split selected groups on the unclamped gradient (property 9). For density,
//! Fastest uses both signed gradients at each pixel. Neither tree needs
//! weighted predictor state. Fast with slow decoding keeps the existing
//! weighted predictor tree and encodes its literal tokens with ANS.
use super::{
    BitWriter, CoderScratch, FlatCoder, GroupLayout, PREDICTOR_GRADIENT, ThreadPool,
    write_wp_header,
};
use crate::entropy::{
    EntropyCode, Histogram, HybridUintConfig, PrefixCode, Token, build_huffman_codes, pack_signed,
    uint_encode,
};
use crate::lossless::context::{CtTree, emit_ct_tree};
use crate::lossless::lz77::{lz77_length_encode, write_tree_lz77};

use crate::lossless::predictor::pack_gradient_row;
use crate::lossless::{GROUP_DIM, GroupGrid, ac_stream_id};

mod adaptive;
mod families;
mod grid;
mod joint;
mod weighted;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Static,
    Property9,
    Grid,
}

#[derive(Clone, Copy)]
struct Choice {
    mode: Mode,
    base: usize,
}

fn group_choice(choices: &[Choice], index: usize) -> Choice {
    choices.get(index).copied().unwrap_or(Choice {
        mode: Mode::Static,
        base: index,
    })
}

const OUTER: i32 = 5;
const CUTS: [i32; 6] = [-OUTER - 1, -2, -1, 0, 1, OUTER];
const BINS: usize = CUTS.len() + 1;
// Both presets share codes across bands. Fast can afford a finer grid
// and a second pass over the sampled distributions.
const MAX_BANDS: usize = 64;
const POOLED_BANDS: usize = 256;
const SMALL: GroupLayout = GroupLayout {
    shift: 0,
    ..GroupLayout::DEFAULT
};

// All three channels can pool into one table. At most ceil(height / 8)
// rows per channel are sampled and counts are scaled by eight. With
// height >= 128 this leaves room for the prior and Huffman count limits.
const MAX_POOLED_PIXELS: usize = u32::MAX as usize / 4;

const GRID_STRIDE: usize = 32;
const MIN_SYMBOL: u32 = 64;
const RESIDUAL_BITS: u32 = 10;
const RESIDUAL_MASK: u32 = (1 << RESIDUAL_BITS) - 1;
// With the default HybridUint config, values 0..128 use symbols 0..28
// and the full folded RGB8 range uses symbols 0..40.
const LITERALS: usize = 40;
const SHORT_SYMBOLS: usize = 28;

// All leaves use Gradient. After pruning by channel and stream ID, the
// decoder sees a single leaf or a tree on property 9. The dense grid
// uses properties 10 (W-NW) and 11 (NW-N) instead.
fn tree(
    group_cuts: &[i32],
    model: &[u8],
    distance: usize,
    choices: &[Choice],
    samples: &[u32],
) -> (Vec<Token>, Vec<u8>) {
    fn branch(prop: u32, start: usize, cuts: &[i32], leaf: &impl Fn(usize) -> CtTree) -> CtTree {
        if cuts.is_empty() {
            return leaf(start);
        }
        let mid = cuts.len() / 2;
        CtTree::Split(
            prop,
            cuts[mid],
            Box::new(branch(prop, start + mid + 1, &cuts[mid + 1..], leaf)),
            Box::new(branch(prop, start, &cuts[..mid], leaf)),
        )
    }

    let root = branch(0, 0, &[0, 1], &|c| {
        if !group_cuts.is_empty() {
            return branch(1, 0, group_cuts, &|i| {
                let j = c * (group_cuts.len() + 1) + i;
                let Choice { mode, base } = group_choice(choices, j);
                let leaf = |bucket: usize| CtTree::Leaf(PREDICTOR_GRADIENT, (base + bucket) as u32);
                if mode == Mode::Property9 {
                    // Consecutive buckets sharing one code need only one
                    // leaf. Keep the tag of the first bucket in each run.
                    let mut cuts = [0; adaptive::BUCKETS - 1];
                    let mut first = [0; adaptive::BUCKETS];
                    let mut n = 0;
                    for (i, &cut) in adaptive::cuts(c).iter().enumerate() {
                        if model[base + i] != model[base + i + 1] {
                            cuts[n] = cut;
                            n += 1;
                            first[n] = i + 1;
                        }
                    }
                    branch(9, 0, &cuts[..n], &|k| leaf(first[k]))
                } else {
                    leaf(0)
                }
            });
        }
        grid::tree(c, model, samples)
    });
    let mut tokens = Vec::new();
    let ids = emit_ct_tree(&root, &mut tokens);
    let mut map = vec![0; ids.len()];
    for (tag, id) in ids {
        map[id as usize] = model[tag as usize];
    }
    // The LZ distance context follows the tree leaves.
    map.push(distance as u8);
    (tokens, map)
}

#[inline(always)]
fn class(x: i32) -> u32 {
    // Four consecutive splits around zero, plus the two outer cuts.
    (x.clamp(-2, 2) + 3 + i32::from(x > OUTER) - i32::from(x < -OUTER)) as u32
}

// YCoCg planes fit in -255..=255, so a folded difference uses at most ten bits.
#[inline]
fn row(cur: &[i32], north: Option<&[i32]>, dst: &mut [u32]) {
    let center = ((BINS * BINS / 2) as u32) << RESIDUAL_BITS;
    assert_eq!(cur.len(), dst.len());
    let Some(north) = north else {
        dst[0] = center | pack_signed(cur[0]);
        for (d, &[w, x]) in dst[1..].iter_mut().zip(cur.array_windows::<2>()) {
            *d = center | pack_signed(x - w);
        }
        return;
    };
    dst[0] = center | pack_signed(cur[0] - north[0]);
    for ((d, &[w, x]), &[nw, n]) in dst[1..]
        .iter_mut()
        .zip(cur.array_windows::<2>())
        .zip(north.array_windows::<2>())
    {
        let pred = (w + n - nw).clamp(w.min(n), w.max(n));
        let ctx = class(w - nw) * BINS as u32 + class(nw - n);
        *d = (ctx << RESIDUAL_BITS) | pack_signed(x - pred);
    }
}

fn rows(
    flat: &FlatCoder,
    grid: GroupGrid,
    group: usize,
    c: usize,
    mode: Mode,
    sampling: bool,
    mut visit: impl FnMut(&[u32]),
) {
    let (x0, y0, w, h) = grid.rect(group);
    let mut buf = [0u32; GROUP_DIM];
    let plane = flat.planes.plane_data(c);
    let stride = flat.frame.xsize;
    let step = match (sampling, flat.frame.settings.speed) {
        (false, _) => 1,
        (true, crate::Speed::Fast) => 8,
        _ => GRID_STRIDE,
    };
    for base in (0..h).step_by(step) {
        // Stagger the sampled rows to avoid locking onto repeating patterns.
        let y = if sampling {
            let offset = 1 + (group * 13 + (base / step) * 7) % (step - 1);
            if base + offset >= h {
                continue;
            }
            base + offset
        } else {
            base
        };
        let start = (y + y0) * stride + x0;
        let north = (y > 0).then(|| &plane[start - stride..][..w]);
        let cur = &plane[start..][..w];
        match mode {
            Mode::Grid => row(cur, north, &mut buf[..w]),
            Mode::Property9 => adaptive::gradient_row(cur, north, &mut buf[..w], c),
            Mode::Static => pack_gradient_row(cur, north, &mut buf[..w], flat.frame.grad_pack_fn),
        }
        visit(&buf[..w]);
    }
}

trait Sink {
    fn literal(&mut self, packed: u32);
    fn copy(&mut self, ctx: usize, len: u32);
    #[inline]
    fn eight(&mut self, chunk: &[u32; 8]) {
        for &x in chunk {
            self.literal(x);
        }
    }
}

#[inline]
fn scan(mut pixels: &[u32], sink: &mut impl Sink) {
    while let Some(a) = pixels.first_chunk::<8>() {
        if a.iter().fold(0, |acc, &v| acc | v) & RESIDUAL_MASK != 0 {
            sink.eight(a);
            pixels = &pixels[8..];
        } else {
            let extra = pixels[8..]
                .iter()
                .take_while(|&&x| x & RESIDUAL_MASK == 0)
                .count();
            // One literal followed by a distance-one copy. The length field
            // omits the minimum match length of three.
            sink.literal(a[0]);
            sink.copy((a[1] >> RESIDUAL_BITS) as usize, (extra + 4) as u32);
            pixels = &pixels[8 + extra..];
        }
    }
    for &p in pixels {
        sink.literal(p);
    }
}

struct Sample<'a, const SIGNED: bool>(&'a mut [Histogram]);
impl<const SIGNED: bool> Sink for Sample<'_, SIGNED> {
    fn literal(&mut self, p: u32) {
        let v = p & RESIDUAL_MASK;
        let symbol = if SIGNED {
            joint::SYMBOLS[v as usize] as u32
        } else {
            uint_encode(v).0
        };
        self.0[(p >> RESIDUAL_BITS) as usize].add(symbol);
    }
    fn copy(&mut self, ctx: usize, len: u32) {
        self.0[ctx].add(MIN_SYMBOL + lz77_length_encode(len).0);
    }
}

// The low six bits carry the length. A folded residual takes at most
// 15 prefix and seven raw bits. Each pair thus fits in 44 payload bits.
type Fields = [u32; 1 << RESIDUAL_BITS];

fn compile(pc: &PrefixCode, cfg: HybridUintConfig) -> Fields {
    let mut fields = [0; 1 << RESIDUAL_BITS];
    let start = |s: usize, extra: u32| {
        let depth = u32::from(pc.depths[s]);
        debug_assert!(depth > 0);
        (
            (u32::from(pc.bits[s]) << 6) | (depth + extra),
            1u32 << (depth + 6),
        )
    };
    for (v, f) in fields[..16].iter_mut().enumerate() {
        *f = start(v, 0).0;
    }
    // Beyond the direct literals each default symbol covers 2^n
    // consecutive values. In the signed table the two parities have
    // independent codes and share the same sequence of extra bits.
    let mut rest = &mut fields[16..];
    debug_assert!(cfg == HybridUintConfig::DEFAULT || cfg == joint::SIGNED);
    for n in 2..=7 {
        let first = (n as usize + 2) * 4;
        for symbol in first..first + 4 {
            let (dst, tail) = rest.split_at_mut(1 << n);
            rest = tail;
            if cfg == HybridUintConfig::DEFAULT {
                let (base, step) = start(symbol, n);
                for (i, f) in dst.iter_mut().enumerate() {
                    *f = base + step * i as u32;
                }
            } else {
                let s = 16 + (symbol - 16) * 2;
                let (even, de) = start(s, n - 1);
                let (odd, delta) = start(s + 1, n - 1);
                for (i, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *pair = [even + de * i as u32, odd + delta * i as u32];
                }
            }
        }
    }
    fields
}

fn copy_field(pc: &PrefixCode, len: u32) -> (usize, u64) {
    let (s, n, bits) = lz77_length_encode(len);
    let sym = (MIN_SYMBOL + s) as usize;
    let d = pc.depths[sym] as usize;
    // The distance alphabet is {0,1}, so distance one has code 1.
    (
        d + n as usize + 1,
        u64::from(pc.bits[sym]) | ((u64::from(bits) | (1 << n)) << d),
    )
}

// FIXED selects the static group's table once outside the pixel loop.
// The other modes use the same remapping for literals and run lengths.
struct Emit<'a, 'b, const FIXED: bool> {
    tables: &'a [Fields],
    codes: &'a [PrefixCode],
    map: &'a [u8],
    out: &'a mut crate::bit_writer::FieldWriter<'b>,
}
impl<const FIXED: bool> Emit<'_, '_, FIXED> {
    #[inline(always)]
    fn lookup(&self, p: u32) -> u32 {
        let idx = if FIXED {
            0
        } else {
            self.map[(p >> RESIDUAL_BITS) as usize] as usize
        };
        self.tables[idx][(p & RESIDUAL_MASK) as usize]
    }
    #[inline(always)]
    fn four(&mut self, a: u32, b: u32, c: u32, d: u32) {
        // Both lengths fit in six bits, even after adding two 22-bit fields.
        let pair = |x: u32, y: u32| {
            let lo = u64::from(x >> 6);
            let hi = u64::from(y >> 6);
            (lo | (hi << (x & 63)), ((x + y) & 63) as usize)
        };
        let (lo, n) = pair(a, b);
        let (hi, m) = pair(c, d);
        if n + m <= BitWriter::MAX_BITS_PER_CALL {
            self.out.write(n + m, lo | (hi << n));
        } else {
            self.out.write(n, lo);
            self.out.write(m, hi);
        }
    }
}

impl<const FIXED: bool> Sink for Emit<'_, '_, FIXED> {
    #[inline(always)]
    fn eight(&mut self, values: &[u32; 8]) {
        let [a, b, c, d, e, f, g, h] = values.map(|x| self.lookup(x));
        self.four(a, b, c, d);
        self.four(e, f, g, h);
    }

    #[inline]
    fn literal(&mut self, x: u32) {
        let v = self.lookup(x);
        self.out.write((v & 63) as usize, u64::from(v >> 6));
    }

    fn copy(&mut self, ctx: usize, len: u32) {
        let idx = if FIXED { 0 } else { self.map[ctx] as usize };
        let (n, bits) = copy_field(&self.codes[idx], len);
        self.out.write(n, bits);
    }
}

pub(super) struct Plan {
    hist: Vec<Histogram>,
    cuts: Vec<i32>,
    span: usize,
}

pub(super) fn prepare(flat: &mut FlatCoder, pool: &ThreadPool) -> Option<Plan> {
    let frame = flat.frame;
    // Amortize the tree and prefix tables, and bound the sampled
    // histogram counts even after scaling them by eight.
    if !matches!(
        frame.settings.speed,
        crate::Speed::UltraFast | crate::Speed::Fastest | crate::Speed::Fast
    ) || !frame.regular_rgb8()
        || flat.grid.single_group()
        || flat.layout != GroupLayout::DEFAULT
        || !frame.settings.decoding_speed.use_ma_trees()
        || frame.compaction.is_some()
        || frame.xsize < 128
        || frame.ysize < 128
        || !(262_144..=u32::MAX as usize).contains(&(frame.xsize * frame.ysize))
    {
        return None;
    }
    if frame.settings.speed == crate::Speed::Fast {
        if frame.xsize * frame.ysize > MAX_POOLED_PIXELS {
            return None;
        }
        if frame.settings.decoding_speed == crate::DecodingSpeed::Fast {
            let grid = GroupGrid::new(frame.xsize, frame.ysize, SMALL);
            let plan = sample::<false>(flat, grid, POOLED_BANDS, pool)?;
            flat.layout = SMALL;
            flat.grid = grid;
            return Some(plan);
        }
        // Only need the aggregate photo check for the weighted path.
        return sample::<false>(
            flat,
            flat.grid,
            if flat.wp_tree.is_some() { 1 } else { MAX_BANDS },
            pool,
        );
    }
    if frame.settings.decoding_speed == crate::DecodingSpeed::Slow {
        sample::<true>(flat, flat.grid, MAX_BANDS, pool)
    } else {
        sample::<false>(flat, flat.grid, MAX_BANDS, pool)
    }
}

// Run-dominated graphics benefit from the general match parser. At the
// opposite extreme, large residuals are better handled by the pooled ANS code.
fn photo_like<const SIGNED: bool>(hist: &[Histogram], samples: u64) -> bool {
    let total = |r: std::ops::Range<usize>| -> u64 {
        hist.iter()
            .flat_map(|h| &h.counts[r.clone()])
            .map(|&v| u64::from(v))
            .sum()
    };
    // Keep images with at least 60% literals, at most 1/16 long
    // literals and fewer than 3/4 literal zeros.
    let (short, end) = if SIGNED {
        (joint::SYMBOLS[128] as usize, MIN_SYMBOL as usize)
    } else {
        (SHORT_SYMBOLS, LITERALS)
    };
    let literals = total(0..end);
    literals * 5 >= samples * 3
        && total(short..end) * 16 <= literals
        && total(0..1) * 4 < literals * 3
}

fn sample<const PER_PIXEL: bool>(
    flat: &FlatCoder,
    grid: GroupGrid,
    bands: usize,
    pool: &ThreadPool,
) -> Option<Plan> {
    let span = grid.num_groups().div_ceil(bands);
    let (size, cuts) = if PER_PIXEL {
        (BINS * BINS, Vec::new())
    } else {
        let cuts: Vec<_> = (span..grid.num_groups())
            .step_by(span)
            .map(|i| ac_stream_id(grid.num_dc_groups(), i - 1))
            .collect();
        (cuts.len() + 1, cuts)
    };
    // Independent static bands can be sampled in parallel. For the
    // dense grid each channel owns all its contexts. Neither requires a
    // cross-worker histogram reduction.
    let mut hist = vec![Histogram::new(); 3 * size];
    let mut parts: Vec<_> = hist
        .chunks_exact_mut(if PER_PIXEL { size } else { 1 })
        .map(|h| (h, 0u64))
        .collect();
    pool.for_each_mut(&mut parts, |index, (counts, samples)| {
        let (channel, range, mode) = if PER_PIXEL {
            (index, 0..grid.num_groups(), Mode::Grid)
        } else {
            let start = index % size * span;
            (
                index / size,
                start..(start + span).min(grid.num_groups()),
                Mode::Static,
            )
        };
        let mut sample = Sample::<PER_PIXEL>(counts);
        for i in range {
            rows(flat, grid, i, channel, mode, true, |buf| {
                *samples += buf.len() as u64;
                scan(buf, &mut sample)
            });
        }
    });
    let samples = parts.into_iter().map(|(_, n)| n).sum();
    photo_like::<PER_PIXEL>(&hist, samples).then_some(Plan { hist, cuts, span })
}

pub(super) fn write(
    flat: &FlatCoder,
    plan: Plan,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    global: &mut BitWriter,
    groups: &mut [BitWriter],
) {
    if let Some(tree) = &flat.wp_tree {
        write_weighted(flat, tree, pool, scratch, global, groups);
    } else if plan.cuts.is_empty() {
        write_gradient::<true>(flat, plan, pool, scratch, global, groups);
    } else {
        write_gradient::<false>(flat, plan, pool, scratch, global, groups);
    }
}

fn write_gradient<const PER_PIXEL: bool>(
    flat: &FlatCoder,
    plan: Plan,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    global: &mut BitWriter,
    groups: &mut [BitWriter],
) {
    let Plan {
        mut hist,
        cuts,
        span,
    } = plan;
    let size = hist.len() / 3;
    // Pooling replaces the per-cell counts with totals for the shared codes.
    let samples: Vec<u32> = if PER_PIXEL {
        hist.iter().map(|h| h.total_count).collect()
    } else {
        Vec::new()
    };
    let pooled = flat.frame.xsize * flat.frame.ysize <= MAX_POOLED_PIXELS;
    let mut distances = Histogram::new();
    distances.add(0);
    distances.add(1);
    let (choices, model, pcs, configs) = if PER_PIXEL && pooled {
        let (map, mut pcs, mut configs) = joint::train(&hist, pool, scratch);
        pcs.push(PrefixCode::zero());
        crate::entropy::build_huffman_codes_into(
            &[distances],
            &mut pcs[configs.len()..],
            &mut scratch.huffman_pool,
        );
        configs.push(HybridUintConfig::DEFAULT);
        (Vec::new(), map, pcs, configs)
    } else {
        let (choices, model) = if flat.layout == SMALL {
            adaptive::select(flat, span, &mut hist, pool, &mut scratch.huffman_pool)
        } else if pooled {
            (Vec::new(), families::pool(&mut hist))
        } else {
            // Large Fastest frames retain independent default codes.
            if PER_PIXEL {
                for h in &mut hist {
                    joint::fold(h);
                }
            }
            (Vec::new(), (0..hist.len() as u8).collect())
        };
        families::add_prior(&mut hist);
        hist.push(distances);
        let pcs = build_huffman_codes(&hist, &mut scratch.huffman_pool);
        let configs = vec![HybridUintConfig::DEFAULT; pcs.len()];
        (choices, model, pcs, configs)
    };
    let distance = pcs.len() - 1;
    let (tree, map) = tree(&cuts, &model, distance, &choices, &samples);
    let code = EntropyCode {
        context_map: &map,
        num_contexts: map.len(),
        prefix_codes: &pcs,
        hybrid_uint_configs: &configs,
        num_prefix_codes: pcs.len(),
        orig_context_map: None,
        orig_num_contexts: map.len(),
        use_prefix_code: true,
        ans_histograms: &[],
        ans_symbols: &[],
        ans_reverse_maps: &[],
        lz_min_symbol: 0,
        ans_log_alpha: 7,
    };
    crate::lossless::header::write_dc_quant(flat.frame.kind, global);
    global.write(1, 1);
    write_tree_lz77(&tree, &code, MIN_SYMBOL, &mut scratch.huffman_pool, global);
    global.write(1, 1);
    write_wp_header(flat.wp_params, global);
    flat.write_transforms(global);
    global.zero_pad_to_byte();
    let tables: Vec<_> = pcs[..distance]
        .iter()
        .zip(&configs)
        .map(|(pc, &cfg)| compile(pc, cfg))
        .collect();
    pool.steal_for_each_mut(scratch, groups, |i, out, _| {
        out.write(1, 1);
        write_wp_header(flat.wp_params, out);
        out.write(2, 0);

        {
            let mut fields = out.fields();
            for c in 0..3 {
                let choice = if PER_PIXEL {
                    Choice {
                        base: c * size,
                        mode: Mode::Grid,
                    }
                } else {
                    group_choice(&choices, c * size + i / span)
                };
                if choice.mode == Mode::Static {
                    let idx = model[choice.base] as usize;
                    let mut sink = Emit::<true> {
                        tables: &tables[idx..],
                        codes: &pcs[idx..],
                        map: &[],
                        out: &mut fields,
                    };
                    rows(flat, flat.grid, i, c, Mode::Static, false, |buf| {
                        scan(buf, &mut sink)
                    });
                } else {
                    let mut sink = Emit::<false> {
                        tables: &tables,
                        codes: &pcs,
                        map: &model[choice.base..],
                        out: &mut fields,
                    };
                    rows(flat, flat.grid, i, c, choice.mode, false, |buf| {
                        scan(buf, &mut sink)
                    });
                }
            }
        }
        out.zero_pad_to_byte();
    });
}

/// A run interrupts a sequence of context-dependent residuals. For
/// photos, coding the literals directly often costs less and lets the
/// decoder use its no-LZ weighted-predictor lookup.
fn write_weighted(
    flat: &FlatCoder,
    tree: &super::WpContextTree,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
    global: &mut BitWriter,
    groups: &mut [BitWriter],
) {
    let (channels, mut counts) = weighted::collect(flat, tree, pool, scratch);
    let code = super::FastPrefix::ans_from_counts(
        &mut counts,
        0,
        &mut scratch.lz_entropy,
        &mut scratch.huffman_pool,
    );
    crate::lossless::header::write_dc_quant(flat.frame.kind, global);
    global.write(1, 1);
    crate::entropy::write_raced_token_stream(
        &tree.tokens,
        crate::lossless::tree::NUM_TREE_CONTEXTS,
        &mut scratch.huffman_pool,
        global,
    );
    global.write(1, 0); // no LZ77
    crate::entropy::write_entropy_code(&code, &mut scratch.huffman_pool, global);
    global.write(1, 1);
    write_wp_header(flat.wp_params, global);
    flat.write_transforms(global);
    // Even an empty modular stream has an initial ANS state. jxl-oxide
    // consumes it before moving on to the groups.
    super::write_literal_ans_chunks(&[], &code, global);
    global.zero_pad_to_byte();
    pool.for_each_mut(groups, |i, out| {
        out.write(1, 1);
        write_wp_header(flat.wp_params, out);
        out.write(2, 0);
        weighted::write(&channels[3 * i..][..3], &code, out);
        out.zero_pad_to_byte();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_gradients_match_group_boundaries_and_signed_splits() {
        let pack = crate::lossless::predictor::selected_grad_pack_interior_fn();
        for w in [1, 2, 7, 8, 9, 31, 127, 255, 256] {
            let cur: Vec<i32> = (0..w).map(|x| (x * 37 + 510) % 511 - 255).collect();
            let prev: Vec<i32> = (0..w).map(|x| (x * 113) % 511 - 255).collect();
            for north in [None, Some(prev.as_slice())] {
                let mut expected = vec![0; cur.len()];
                let mut actual = vec![0; cur.len()];
                pack_gradient_row(&cur, north, &mut expected, pack);
                row(&cur, north, &mut actual);
                for (i, &v) in actual.iter().enumerate() {
                    assert_eq!(v & RESIDUAL_MASK, expected[i]);
                    if i == 0 || north.is_none() {
                        assert_eq!((v >> RESIDUAL_BITS) as usize, BINS * BINS / 2);
                    }
                }
            }
        }
        for a in -OUTER - 1..=OUTER + 1 {
            for b in -OUTER - 1..=OUTER + 1 {
                let mut packed = [0; 2];
                row(&[a, 1], Some(&[0, -b]), &mut packed);
                let bucket = |d| CUTS.partition_point(|&cut| cut < d);
                assert_eq!(
                    (packed[1] >> RESIDUAL_BITS) as usize,
                    bucket(a) * BINS + bucket(b)
                );
            }
        }
    }

    #[test]
    fn batched_literals_and_runs_match_individual_fields() {
        let configs = [HybridUintConfig::DEFAULT, joint::SIGNED];
        let mut h = [Histogram::new(), Histogram::new()];
        for (i, histogram) in h.iter_mut().enumerate() {
            for v in 0..=1020 {
                histogram.add(crate::entropy::uint_encode_with_config(v, configs[i]).0);
            }
            for n in 4..=252 {
                histogram.add(MIN_SYMBOL + lz77_length_encode(n).0);
            }
            histogram.counts[i] += 1 << 20;
            histogram.total_count += 1 << 20;
        }
        let codes = build_huffman_codes(&h, &mut Vec::new());
        let tables: Vec<_> = codes
            .iter()
            .zip(configs)
            .map(|(code, cfg)| compile(code, cfg))
            .collect();
        let mut actual = BitWriter::new();
        let mut expected = BitWriter::new();
        let mut fields = actual.fields();
        let mut sink = Emit::<false> {
            map: &[1, 0],
            codes: &codes,
            tables: &tables,
            out: &mut fields,
        };
        // Exercise every reachable residual and the split write for long fields.
        let pixels: Vec<_> = (0..=1020).map(|v| ((v & 1) << RESIDUAL_BITS) | v).collect();
        scan(&pixels, &mut sink);
        for &p in &pixels {
            let idx = 1 - (p >> RESIDUAL_BITS) as usize;
            let pc = &codes[idx];
            let (s, n, b) =
                crate::entropy::uint_encode_with_config(p & RESIDUAL_MASK, configs[idx]);
            expected.write(pc.depths[s as usize] as usize, pc.bits[s as usize] as u64);
            expected.write(n as usize, b as u64);
        }
        for len in 8..=GROUP_DIM {
            let mut run = [0; GROUP_DIM];
            run[1] = 1 << RESIDUAL_BITS;
            scan(&run[..len], &mut sink);
            expected.write(codes[1].depths[0] as usize, codes[1].bits[0] as u64);
            let (s, n, b) = lz77_length_encode((len - 4) as u32);
            let i = (MIN_SYMBOL + s) as usize;
            expected.write(codes[0].depths[i] as usize, codes[0].bits[i] as u64);
            expected.write(n as usize, b as u64);
            expected.write(1, 1);
        }
        drop(fields);
        assert_eq!(expected.bits_written(), actual.bits_written());
        expected.zero_pad_to_byte();
        actual.zero_pad_to_byte();
        assert_eq!(expected.into_bytes(), actual.into_bytes());
    }

    #[test]
    fn fixed_pairs_match_individual_fields_with_partial_tails() {
        let mut hist = Histogram::new();
        for x in 0..=1020 {
            hist.add(uint_encode(x).0);
        }
        let codes = build_huffman_codes(&[hist], &mut Vec::new());
        let tables = [compile(&codes[0], HybridUintConfig::DEFAULT)];
        let mut actual = BitWriter::new();
        let mut expected = BitWriter::new();
        let pixels: Vec<u32> = (0..=1020).collect();
        for tail in 0..8 {
            let mut fields = actual.fields();
            let mut sink = Emit::<true> {
                tables: &tables,
                codes: &codes,
                map: &[],
                out: &mut fields,
            };
            let row = &pixels[tail..];
            scan(row, &mut sink);
            for &x in row {
                let (s, n, b) = uint_encode(x);
                expected.write(
                    codes[0].depths[s as usize] as usize,
                    u64::from(codes[0].bits[s as usize]),
                );
                expected.write(n as usize, u64::from(b));
            }
        }
        actual.zero_pad_to_byte();
        expected.zero_pad_to_byte();
        assert_eq!(actual.into_bytes(), expected.into_bytes());
    }

    #[test]
    fn property9_tree_emits_one_leaf_per_contiguous_family() {
        let mut choices = Vec::new();
        let mut model = Vec::new();
        for band in 0..6 {
            let base = model.len();
            let mode = if band == 0 {
                model.resize(adaptive::BUCKETS, 0);
                model[3..8].fill(1);
                Mode::Property9
            } else {
                model.push(band + 1);
                Mode::Static
            };
            choices.push(Choice { mode, base });
        }
        let (_, mut map) = tree(&[1], &model, 7, &choices, &[]);
        assert_eq!(map.pop(), Some(7));
        map.sort_unstable();
        assert_eq!(map, [0, 0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn pooled_tree_keeps_wide_leaf_tags_until_remapping() {
        let cuts: Vec<_> = (1..POOLED_BANDS as i32).collect();
        let mut model: Vec<_> = (0..3 * POOLED_BANDS).map(|tag| (tag % 13) as u8).collect();
        let (_, mut map) = tree(&cuts, &model, 13, &[], &[]);
        assert_eq!(map.pop(), Some(13));
        map.sort_unstable();
        model.sort_unstable();
        assert_eq!(map, model);
    }

    #[test]
    fn route_flat_and_noisy_samples_to_general_parser() {
        let mut hist = [Histogram::new()];
        scan(&[0; GROUP_DIM], &mut Sample::<false>(&mut hist));
        assert!(!photo_like::<false>(&hist, GROUP_DIM as u64));
        let mut hist = [Histogram::new()];
        scan(&[128; GROUP_DIM], &mut Sample::<false>(&mut hist));
        assert!(!photo_like::<false>(&hist, GROUP_DIM as u64));
        let mut hist = [Histogram::new()];
        scan(&[1; GROUP_DIM], &mut Sample::<false>(&mut hist));
        assert!(photo_like::<false>(&hist, GROUP_DIM as u64));
    }
}
