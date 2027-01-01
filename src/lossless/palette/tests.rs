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

//! Tests for palette.

use super::super::rct::inverse_ycocg;
use super::global::{
    Cooccurrence, PackedPalette, SCREEN_MIN_SHARE, TOUR_OR_OPT_SEGMENT, bilevel_screen_share,
    build_global_palette, cooccurrence, cooccurrence_chain_path, estimate_index_plane_cost,
    improve_chain_tour, index_cost_rows, path_cooccurrence, ramp_path, screen_share,
};
use super::{LOCAL_PALETTE_MAX_COLORS, build_local_palette_group_limited, visit_palette_colors};
use crate::coder_scratch::CoderScratch;
use crate::encode_image::AlphaPlane;
use crate::image::Image3Si;
use crate::thread_pool::ThreadPool;

#[test]
fn hue_order_preserves_rgb_for_neutrals_and_primaries() {
    let n = 32;
    let mut palette = vec![0; 3 * n];
    for i in 0..n {
        if i % 4 == 0 {
            for c in 0..3 {
                palette[c * n + i] = i as i32;
            }
        } else {
            palette[(i % 3) * n + i] = (200 + i) as i32;
        }
    }
    let base = super::global::GlobalPalette {
        palette,
        indices: (0..n as u16).rev().collect(),
        nb_colors: n,
        index_cost: None,
        num_c: 3,
        tentative: false,
        value_order: false,
    };
    let alt = base.hue_order().unwrap();
    assert_ne!(alt.indices, base.indices);
    for (&a, &b) in base.indices.iter().zip(&alt.indices) {
        for c in 0..3 {
            assert_eq!(
                base.palette[c * n + a as usize],
                alt.palette[c * n + b as usize]
            );
        }
    }
}

#[test]
fn global_palette_reconstructs_rgb_and_alpha_from_input_tuple_ids() {
    use super::super::rct::forward_ycocg;

    let (w, h) = (37, 19);
    let pool = ThreadPool::new_lossless(3);
    let mut scratch = CoderScratch::lossless();
    for alpha_only in [false, true] {
        let colors: Vec<[i32; 4]> = (0..17)
            .map(|i| {
                if alpha_only {
                    [11, 22, 33, i * 3855]
                } else {
                    [i * 3855, 65535 - i * 1997, i * 977, i * 3855]
                }
            })
            .collect();
        let mut linear = Image3Si::new(w, h);
        let mut alpha = Vec::with_capacity(w * h);
        let mut expected = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let color = colors[(x / 3 + y * 7) % colors.len()];
                let (yy, co, cg) = forward_ycocg(color[0], color[1], color[2]);
                for (c, value) in [yy, co, cg].into_iter().enumerate() {
                    linear.plane_row_mut(c, y)[x] = value;
                }
                alpha.push(color[3] as u16);
                expected.push(color);
            }
        }
        let alpha = AlphaPlane::U16 {
            data: alpha,
            bits: 16,
        };
        let palette =
            build_global_palette(&linear, Some(&alpha), 3, w, h, &pool, &mut scratch).unwrap();
        assert_eq!(palette.nb_colors, colors.len());
        // Band selection reuses the winning order's cost after remapping.
        let identity = (0..palette.nb_colors as i32).collect::<Vec<_>>();
        let cost =
            estimate_index_plane_cost(&palette.indices, w, h, &identity, &pool, &mut scratch);
        assert_eq!(palette.index_cost, Some(cost));
        for (&index, color) in palette.indices.iter().zip(expected) {
            for (c, value) in color.into_iter().enumerate() {
                assert_eq!(
                    palette.palette[c * palette.nb_colors + index as usize],
                    value
                );
            }
        }
    }
}

#[test]
fn pooled_index_cost_matches_serial_histograms() {
    let entropy_of_hist = super::super::selected_entropy_of_hist_fn();
    const COLORS: usize = 17;
    for (w, h) in [(0, 0), (0, 5), (1, 1), (1, 17), (3, 5), (257, 259)] {
        let indices: Vec<u16> = (0..w * h)
            .map(|i| ((i * 7 + i / w.max(1) * 11) % COLORS) as u16)
            .collect();
        for order in [
            (0..COLORS as i32).collect::<Vec<_>>(),
            (0..COLORS as i32).rev().collect(),
            (0..COLORS).map(|i| ((i * 7) % COLORS) as i32).collect(),
        ] {
            let whole = index_cost_rows(&indices, w, 0, h, &order, COLORS);
            // Bands sum to the whole plane's histograms.
            for begin in [0, h / 2, h] {
                let mut bands = index_cost_rows(&indices, w, 0, begin, &order, COLORS);
                bands.add(&index_cost_rows(&indices, w, begin, h, &order, COLORS));
                assert_eq!(bands.tokens, whole.tokens, "{w}x{h}, begin={begin}");
                assert_eq!(bands.raw_bits, whole.raw_bits);
                assert_eq!(bands.values, whole.values);
            }
            let reference = whole.cost(entropy_of_hist);
            for threads in [1, 2, 8] {
                let pool = ThreadPool::new_lossless(threads);
                let mut scratch = CoderScratch::lossless();
                let cost = estimate_index_plane_cost(&indices, w, h, &order, &pool, &mut scratch);
                assert_eq!(
                    cost.to_bits(),
                    reference.to_bits(),
                    "{w}x{h}, threads={threads}"
                );
            }
        }
    }
}

#[test]
fn repeated_palette_rows_preserve_flat_runs_and_boundary_residuals() {
    // The first sample differs from the zero padding, and the value changes
    // in the middle of each row. Split inside a group of identical rows.
    let (w, h) = (97, 23);
    let indices = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            if x == 48 && y == 7 {
                13
            } else if x < 37 {
                82
            } else {
                0
            }
        })
        .collect::<Vec<u16>>();
    let order = (0..100).collect::<Vec<i32>>();
    let rows = |start, end| index_cost_rows(&indices, w, start, end, &order, order.len());
    let mut reference = rows(0, 1);
    for y in 1..h {
        reference.add(&rows(y, y + 1));
    }
    let mut split = rows(0, 15);
    split.add(&rows(15, h));
    assert_eq!(split.tokens, reference.tokens);
    assert_eq!(split.raw_bits, reference.raw_bits);
    assert_eq!(split.values, reference.values);
    // Constant zero, including the padding, gives only token zero.
    let flat = index_cost_rows(&vec![0; w * h], w, 0, h, &[0], 1);
    assert_eq!(flat.values[40], (w * h) as u64);
    assert_eq!(flat.tokens.iter().sum::<u64>(), (3 * w * h) as u64);
    assert_eq!(flat.raw_bits.iter().sum::<u64>(), 0);
}

#[test]
fn chain_tour_never_lowers_the_path_cooccurrence() {
    let mut state = 0x9e37_79b9u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut strictly_better = 0usize;
    for &n in &[1usize, 2, 3, 5, 17, 64] {
        for _ in 0..8 {
            // Sparse symmetric weights: most pairs never meet.
            let mut cooc = vec![0u32; n * n];
            for a in 0..n {
                for b in a + 1..n {
                    let v = next();
                    let weight = if v % 3 == 0 { (v >> 8) % 1000 } else { 0 };
                    cooc[a * n + b] = weight;
                    cooc[b * n + a] = weight;
                }
            }
            let cooc = Cooccurrence::from_dense(n, cooc);
            let chain = cooccurrence_chain_path(&cooc);
            let tour = improve_chain_tour(&cooc, chain.clone(), TOUR_OR_OPT_SEGMENT);
            let mut sorted = tour.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
            let (before, after) = (
                path_cooccurrence(&cooc, &chain),
                path_cooccurrence(&cooc, &tour),
            );
            assert!(after >= before, "{after} < {before} at n={n}");
            strictly_better += usize::from(after > before);
        }
    }
    assert!(strictly_better > 0);
}

#[test]
fn palette_scan_matches_indexed_crops_and_early_rejection() {
    for stride in [1, 3, 33, 257] {
        let height = 5;
        let mut linear = Image3Si::new(stride, height);
        for c in 0..3 {
            for y in 0..height {
                for (x, value) in linear.plane_row_mut(c, y).iter_mut().enumerate() {
                    *value = ((x * 977 + y * 619 + c * 71) & 0xffff) as i32 - 32768;
                }
            }
        }
        let n = stride * height;
        let alphas = [
            None,
            Some(AlphaPlane::U8((0..n).map(|i| i as u8).collect())),
            Some(AlphaPlane::U16 {
                data: (0..n).map(|i| (i * 71) as u16).collect(),
                bits: 16,
            }),
            Some(AlphaPlane::F32((0..n).map(|i| !(i as i32)).collect())),
        ];
        for alpha in &alphas {
            for rgb in [false, true] {
                for (x0, y0, w, h) in [
                    (0, 0, stride, height),
                    (stride / 2, 2, stride - stride / 2, 2),
                    (0, 0, 0, height),
                    (0, 0, stride, 0),
                ] {
                    let mut expected = Vec::new();
                    for y in y0..y0 + h {
                        for x in x0..x0 + w {
                            let i = y * stride + x;
                            let (a, b, c) = (
                                linear.plane_data(0)[i],
                                linear.plane_data(1)[i],
                                linear.plane_data(2)[i],
                            );
                            let (a, b, c) = if rgb {
                                inverse_ycocg(a, b, c)
                            } else {
                                (a, b, c)
                            };
                            expected.push([a, b, c, alpha.as_ref().map_or(0, |a| a.get_i32(i))]);
                        }
                    }
                    for stop in [1, stride + 1, usize::MAX] {
                        let mut actual = Vec::new();
                        let visit = |color| {
                            actual.push(color);
                            actual.len() < stop
                        };
                        let complete = if rgb {
                            visit_palette_colors::<true>(
                                &linear,
                                alpha.as_ref(),
                                stride,
                                x0,
                                y0,
                                w,
                                h,
                                visit,
                            )
                        } else {
                            visit_palette_colors::<false>(
                                &linear,
                                alpha.as_ref(),
                                stride,
                                x0,
                                y0,
                                w,
                                h,
                                visit,
                            )
                        };
                        assert_eq!(actual, expected[..expected.len().min(stop)]);
                        assert_eq!(complete, expected.len() < stop);
                    }
                }
            }
        }
    }
}

/// A gray plane of `levels` values chosen by `level_at`.
fn gray_plane(w: usize, h: usize, level_at: impl Fn(usize, usize) -> i32) -> Image3Si {
    let mut linear = Image3Si::new(w, h);
    for y in 0..h {
        for x in 0..w {
            linear.plane_row_mut(0, y)[x] = level_at(x, y);
        }
    }
    linear
}

#[test]
fn packed_palette_inverts_through_the_decoder_squeeze() {
    let pool = ThreadPool::new_lossless(2);
    let mut scratch = CoderScratch::lossless();
    let (w, h) = (38, 11);
    let bilevel = |x: usize, y: usize| 255 * i32::from((x * x + 3 * y + x / 5) % 3 == 0);
    let linear = gray_plane(w, h, bilevel);
    let palette = build_global_palette(&linear, None, 1, w, h, &pool, &mut scratch).unwrap();
    assert_eq!(palette.nb_colors, 2);
    let packed = PackedPalette::new(&palette, w, h, false).unwrap();
    assert_eq!(packed.packed_colors, 4);
    assert_eq!(packed.indices.len(), w / 2 * h);
    // The decoder's inverse horizontal Squeeze with a zero smoothing term.
    let unpacked: Vec<u16> = packed
        .indices
        .iter()
        .flat_map(|&index| {
            let average = packed.tuples[usize::from(index)];
            let residual = packed.tuples[packed.packed_colors + usize::from(index)];
            let parity = if residual > 0 {
                -(residual & 1)
            } else {
                residual & 1
            };
            let left = (2 * average + residual + parity) >> 1;
            [left as u16, (left - residual) as u16]
        })
        .collect();
    assert_eq!(unpacked, palette.indices);
    let source = packed.source();
    assert!(packed.horizontal);
    assert_eq!((source.hshift, source.vshift), (1, 0));
    assert_eq!(
        source
            .channels
            .iter()
            .map(|c| (c.w, c.h, c.meta))
            .collect::<Vec<_>>(),
        [(4, 2, true), (2, 1, true), (w / 2, h, false)]
    );

    // An odd width pairs along columns when the height is even.
    let (w, h) = (37, 12);
    let linear = gray_plane(w, h, bilevel);
    let palette = build_global_palette(&linear, None, 1, w, h, &pool, &mut scratch).unwrap();
    let packed = PackedPalette::new(&palette, w, h, false).unwrap();
    assert!(!packed.horizontal);
    let source = packed.source();
    assert_eq!((source.hshift, source.vshift), (0, 1));
    assert_eq!((source.channels[2].w, source.channels[2].h), (w, h / 2));
    for (i, &index) in packed.indices.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let average = packed.tuples[usize::from(index)];
        let residual = packed.tuples[packed.packed_colors + usize::from(index)];
        let top = (2 * average
            + residual
            + if residual > 0 {
                -(residual & 1)
            } else {
                residual & 1
            })
            >> 1;
        assert_eq!(top as u16, palette.indices[2 * y * w + x]);
        assert_eq!(
            (top - residual) as u16,
            palette.indices[(2 * y + 1) * w + x]
        );
    }

    // Sizes odd both ways, and palettes of another size, stay unpacked.
    let (w, h) = (38, 11);
    let odd = gray_plane(w - 1, h, bilevel);
    let odd_palette = build_global_palette(&odd, None, 1, w - 1, h, &pool, &mut scratch).unwrap();
    assert!(PackedPalette::new(&odd_palette, w - 1, h, false).is_none());
    // Allowed a wider frame, they pair up along rows with the last column
    // repeated: the last pair of every row holds one color twice.
    let padded = PackedPalette::new(&odd_palette, w - 1, h, true).unwrap();
    assert_eq!(padded.padded_xsize(), Some(w));
    assert!(padded.horizontal);
    assert_eq!(padded.indices.len(), w / 2 * h);
    for (y, row) in padded.indices.chunks_exact(w / 2).enumerate() {
        let last = usize::from(*row.last().unwrap());
        let (average, residual) = (
            padded.tuples[last],
            padded.tuples[padded.packed_colors + last],
        );
        assert_eq!(residual, 0);
        assert_eq!(average as u16, odd_palette.indices[y * (w - 1) + w - 2]);
    }
    let even = PackedPalette::new(&palette, w, h, true).unwrap();
    assert_eq!(even.padded_xsize(), None);
    // A bi-level plane of odd width and even height pairs along columns in
    // its own frame and along rows in a wider one; its four pairs are in
    // `first + 2 * second` order.
    let tall = gray_plane(w - 1, h + 1, bilevel);
    let tall_palette =
        build_global_palette(&tall, None, 1, w - 1, h + 1, &pool, &mut scratch).unwrap();
    let columns = PackedPalette::new(&tall_palette, w - 1, h + 1, false).unwrap();
    assert!(!columns.horizontal && columns.padded_xsize().is_none());
    let rows = PackedPalette::new(&tall_palette, w - 1, h + 1, true).unwrap();
    assert!(rows.horizontal);
    assert_eq!(rows.padded_xsize(), Some(w));
    assert_eq!(rows.packed_colors, 4);
    let pairs: Vec<(i32, i32)> = (0..4)
        .map(|i| {
            let (average, residual) = (rows.tuples[i], rows.tuples[4 + i]);
            let first = average + residual / 2;
            (first, first - residual)
        })
        .collect();
    assert_eq!(pairs, [(0, 0), (1, 0), (0, 1), (1, 1)]);
    let nine = gray_plane(w, h, |x, y| 30 * ((x + 2 * y) % 9) as i32);
    let nine_palette = build_global_palette(&nine, None, 1, w, h, &pool, &mut scratch).unwrap();
    assert_eq!(nine_palette.nb_colors, 9);
    assert!(PackedPalette::new(&nine_palette, w, h, false).is_none());

    // A plane without one of the four pairs keeps a shorter second palette.
    let stripes = gray_plane(w, h, |x, _| 255 * (x % 2) as i32);
    let stripes_palette =
        build_global_palette(&stripes, None, 1, w, h, &pool, &mut scratch).unwrap();
    let packed = PackedPalette::new(&stripes_palette, w, h, false).unwrap();
    assert_eq!(packed.packed_colors, 1);
    assert!(packed.indices.iter().all(|&index| index == 0));
}

#[test]
fn block_packed_palette_inverts_through_the_decoder_squeezes() {
    use crate::squeeze::{Channel, SqueezeStep, apply_step_inverse};
    let pool = ThreadPool::new_lossless(2);
    let mut scratch = CoderScratch::lossless();
    let dots = |x: usize, y: usize| 255 * i32::from((x % 4 < 2) ^ (y % 3 == 0) ^ (x * y % 11 == 0));
    for (w, h) in [(38usize, 12usize), (37, 12), (38, 11), (37, 11)] {
        let plane = gray_plane(w, h, dots);
        let palette = build_global_palette(&plane, None, 1, w, h, &pool, &mut scratch).unwrap();
        assert_eq!(palette.nb_colors, 2);
        let padded = w % 2 == 1 || h % 2 == 1;
        // A size odd either way needs the larger frame.
        assert_eq!(
            PackedPalette::blocks(&palette, w, h, false).is_none(),
            padded
        );
        let packed = PackedPalette::blocks(&palette, w, h, true).unwrap();
        let (fw, fh) = (w.next_multiple_of(2), h.next_multiple_of(2));
        assert_eq!(packed.padded_size(), padded.then_some((fw, fh)));
        let n = packed.packed_colors;
        assert!((2..=256).contains(&n));
        assert_eq!(packed.indices.len(), fw / 2 * fh / 2);
        let source = packed.source();
        assert_eq!((source.hshift, source.vshift), (1, 1));
        assert_eq!((source.channels[0].w, source.channels[0].h), (n, 4));
        // The decoder's two inverse Squeezes, the later one first.
        let mut channels: Vec<Channel> = (0..4)
            .map(|c| Channel {
                data: packed
                    .indices
                    .iter()
                    .map(|&i| packed.tuples[c * n + usize::from(i)])
                    .collect(),
                w: fw / 2,
                h: fh / 2,
                hshift: 1,
                vshift: 1,
            })
            .collect();
        for (horizontal, num_c) in [(true, 2), (false, 1)] {
            apply_step_inverse(
                &mut channels,
                &SqueezeStep {
                    horizontal,
                    begin_c: 0,
                    num_c,
                    in_place: true,
                },
            );
        }
        assert_eq!(channels.len(), 1);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(channels[0].at(x, y), i32::from(palette.indices[y * w + x]));
            }
        }
    }
    // More than two colors keep the pair form.
    let four = gray_plane(38, 12, |x, y| 60 * ((x + y) % 4) as i32);
    let four_palette = build_global_palette(&four, None, 1, 38, 12, &pool, &mut scratch).unwrap();
    assert!(PackedPalette::blocks(&four_palette, 38, 12, true).is_none());
}

#[test]
fn packed_few_color_palette_inverts_through_the_decoder_squeeze() {
    let pool = ThreadPool::new_lossless(2);
    let mut scratch = CoderScratch::lossless();
    // Ramps of three to eight colors: the smoothing term is nonzero on them.
    for (colors, (w, h)) in [
        (3usize, (40, 13)),
        (4, (40, 13)),
        (3, (37, 14)),
        (4, (37, 14)),
        (5, (40, 13)),
        (8, (40, 13)),
        (8, (37, 14)),
    ] {
        let plane = gray_plane(w, h, |x, y| {
            30 * (((x / 3 + y / 2) + (x * y) % 7 / 6) % colors) as i32
        });
        let palette = build_global_palette(&plane, None, 1, w, h, &pool, &mut scratch).unwrap();
        assert_eq!(palette.nb_colors, colors);
        let packed = PackedPalette::new(&palette, w, h, false).unwrap();
        assert_eq!(packed.horizontal, w % 2 == 0);
        let n = packed.packed_colors;
        assert!(n >= colors && packed.indices.iter().all(|&i| usize::from(i) < n));
        let (aw, ah) = if packed.horizontal {
            (w / 2, h)
        } else {
            (w, h / 2)
        };
        assert_eq!(packed.indices.len(), aw * ah);
        let channel = |pick: usize| crate::squeeze::Channel {
            data: packed
                .indices
                .iter()
                .map(|&i| packed.tuples[pick * n + usize::from(i)])
                .collect(),
            w: aw,
            h: ah,
            hshift: i32::from(packed.horizontal),
            vshift: i32::from(!packed.horizontal),
        };
        let (avg, res) = (channel(0), channel(1));
        let restored = if packed.horizontal {
            crate::squeeze::inv_h_squeeze(&avg, &res)
        } else {
            crate::squeeze::inv_v_squeeze(&avg, &res)
        };
        let expected: Vec<i32> = palette.indices.iter().map(|&i| i32::from(i)).collect();
        assert_eq!(restored.data, expected, "{colors} colors {w}x{h}");
    }
}

#[test]
fn screen_share_tells_a_dot_screen_from_strokes() {
    let (w, h) = (256, 96);
    // A 45-degree dot screen of pitch 8: rows repeat eight rows up.
    let dots = |x: usize, y: usize| (x + y) % 8 < 3 && (x + 8 - y % 8) % 8 < 3;
    assert!(screen_share(dots, w, h) > 0.9);
    // Vertical rules and a diagonal stroke repeat from the row above or not
    // at all.
    let rules = |x: usize, _: usize| x % 23 < 2;
    assert_eq!(screen_share(rules, w, h), 0.0);
    let stroke = |x: usize, y: usize| x.abs_diff(2 * y) < 3;
    assert!(screen_share(stroke, w, h) < SCREEN_MIN_SHARE);
    // Blank and narrow images have no busy span.
    assert_eq!(screen_share(|_, _| false, w, h), 0.0);
    assert_eq!(screen_share(dots, 63, h), 0.0);

    // Two colors qualify whatever they are; a third does not.
    let mut linear = Image3Si::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let value = if dots(x, y) { [7, -3, 2] } else { [200, 0, 0] };
            for (c, v) in value.into_iter().enumerate() {
                linear.plane_row_mut(c, y)[x] = v;
            }
        }
    }
    assert!(bilevel_screen_share(&linear).unwrap() > 0.9);
    linear.plane_row_mut(1, 5)[9] = 77;
    assert!(bilevel_screen_share(&linear).is_none());
    let flat = Image3Si::new(w, h);
    assert!(bilevel_screen_share(&flat).is_none());
}

/// Two flat colors with a fourteen-step blend between them.
#[test]
fn ramp_order_keeps_a_blend_contiguous_and_pair_counts_match_the_dense_matrix() {
    let (w, h) = (64usize, 48usize);
    // Canonical colors: 0 and 15 flat, 1..=14 their blend.
    let colors: Vec<[i32; 4]> = (0..16).map(|i| [i * 16, i * 12, 10, 255]).collect();
    let mut indices = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            // The blend crosses the edge on three rows only: rarer than an
            // anchor.
            indices[y * w + x] = match x {
                0..=20 => 0,
                21..=34 if y < 3 => (x - 20) as u16,
                21..=27 => 0,
                _ => 15,
            };
        }
    }
    let n = colors.len();
    let path = ramp_path(&colors, &indices, w).expect("two anchors");
    let mut sorted = path.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    let at = |c: usize| path.iter().position(|&p| p == c).unwrap() as i64;
    let step = at(1) - at(0);
    assert_eq!(step.abs(), 1);
    for c in 1..16 {
        assert_eq!(at(c) - at(c - 1), step, "blend color {c}");
    }

    let (dense, sparse) = (
        cooccurrence(&indices, w, h, n, true),
        cooccurrence(&indices, w, h, n, false),
    );
    for a in 0..n {
        assert_eq!(dense.row(a), sparse.row(a));
        for b in 0..n {
            assert_eq!(dense.get(a, b), sparse.get(a, b));
        }
    }
}

/// A gray plane of all 256 levels has a palette only where its histogram is
/// jagged, tentative where it is mildly so; fewer levels over the same span
/// have one whatever their histogram.
#[test]
fn gray_levels_palette_follows_the_histogram() {
    let pool = ThreadPool::new_lossless(2);
    let mut scratch = CoderScratch::lossless();
    let (w, h) = (256usize, 64usize);
    // Rows above `even_rows` hold the even levels only: the histogram's
    // jaggedness is twice their share.
    let page = |even_rows: usize| {
        gray_plane(w, h, move |x, y| {
            let level = x as i32;
            if y < even_rows { level & !1 } else { level }
        })
    };
    let mut palette =
        |linear: &Image3Si| build_global_palette(linear, None, 1, w, h, &pool, &mut scratch);
    assert!(palette(&page(0)).is_none());
    assert!(palette(&page(4)).is_none());
    for (even_rows, tentative) in [(8, true), (10, true), (12, false), (32, false)] {
        let linear = page(even_rows);
        let palette = palette(&linear).expect("a jagged histogram");
        assert_eq!(palette.is_tentative(), tentative, "{even_rows} rows");
        // The order of the values: the index image is the plane.
        assert_eq!(palette.nb_colors, 256);
        assert!(palette.palette.iter().copied().eq(0..256));
        assert!(
            palette
                .indices
                .iter()
                .zip(linear.plane_data(0))
                .all(|(&index, &level)| i32::from(index) == level)
        );
    }
    let sparse = gray_plane(w, h, |x, _| (x as i32) & !3);
    let palette = palette(&sparse).expect("a quarter of the span");
    assert_eq!(palette.nb_colors, 64);
    assert!(!palette.is_tentative());
}

/// A gray group's palette is its levels, ascending, and only where they
/// leave gaps.
#[test]
fn gray_group_palette_holds_the_levels_in_use() {
    let (w, h) = (96usize, 80usize);
    let (x0, y0, gw, gh) = (32, 16, 48, 40);
    let rank = |x: usize, y: usize| ((x + 3 * y) % 40) as i32;
    let group = |linear: &Image3Si| {
        let max = LOCAL_PALETTE_MAX_COLORS;
        build_local_palette_group_limited(linear, None, 1, w, x0, y0, gw, gh, max)
    };
    // Every third level from -9 inside the group, every level around it.
    let comb = gray_plane(w, h, |x, y| {
        let inside = (x0..x0 + gw).contains(&x) && (y0..y0 + gh).contains(&y);
        if inside {
            3 * rank(x, y) - 9
        } else {
            rank(x, y)
        }
    });
    let palette = group(&comb).expect("levels with gaps");
    assert_eq!((palette.nb_colors, palette.w, palette.h), (40, gw, gh));
    assert!(
        palette
            .palette
            .iter()
            .copied()
            .eq((0..40).map(|k| 3 * k - 9))
    );
    for y in 0..gh {
        for x in 0..gw {
            let index = palette.indices[y * gw + x];
            assert_eq!(i32::from(index), rank(x0 + x, y0 + y));
        }
    }
    // The same group without gaps keeps its samples.
    assert!(group(&gray_plane(w, h, rank)).is_none());
}

#[test]
fn small_palette_atlas_keeps_identical_bytes_across_workers() {
    use crate::bit_writer::BitWriter;

    // Repeated spots on a sparse background, with enough colors for
    // independent spatial, luma and chroma orders.
    let (w, h) = (72usize, 48usize);
    let planes = std::array::from_fn(|c| {
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let r2 = (x % 6).abs_diff(3).pow(2) + (y % 6).abs_diff(3).pow(2);
                let star = (x / 6 + 13 * (y / 6)) % 29;
                let scale = ((star * [13, 7, 19][c]) % 29) as i32 - 12;
                (5 - r2 as i32).max(0) * scale
            })
            .collect()
    });
    let encode = |threads| {
        let mut writer = BitWriter::new();
        assert!(super::super::xyb::encode_modular_xyb_atlas_tree(
            &planes,
            w,
            h,
            None,
            crate::Speed::Slow,
            &ThreadPool::new_lossless(threads),
            &mut CoderScratch::lossless(),
            &mut writer,
        ));
        let bits = writer.bits_written();
        writer.zero_pad_to_byte();
        (bits, writer.into_bytes())
    };
    assert_eq!(encode(1), encode(4));
}
