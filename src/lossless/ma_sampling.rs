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

//! Modular property traversal, sampling, and DC plane tokenization.

use super::ma_lookup::MaLookup;
use super::predictor::row_kernels::{Rows, Sample, selected as selected_row_kernels};
use super::predictor::{PredictorNeighbors, predictor_value};
use super::tokens::RawTokens;
use crate::entropy::{Token, pack_signed, uint_encode};
use crate::ma_tree::{
    LearnedTree, MA_REF_CHANNELS, MaSamples, NUM_MA_PREDS, NUM_MA_PROPS, PRED_WEIGHTED,
};
use crate::weighted_predictor::{WpNeighbors, WpParams, WpState};

/// A previously coded channel of the same size as the one being walked,
/// cropped like it: the source of the decoder's reference properties.
#[derive(Clone, Copy)]
pub(crate) struct MaRefPlane<'a> {
    pub(crate) pixels: &'a [i32],
    pub(crate) stride: usize,
    pub(crate) x0: usize,
    pub(crate) y0: usize,
}

/// libjxl `PrecomputeReferences`: per reference channel |v|, v, |v − g|,
/// v − g, with left = 0 at the crop's left edge, top = left on its first row
/// and top-left = left on either edge, g the clamped gradient.
#[inline]
fn ref_props(refs: &[MaRefPlane<'_>], x: usize, y: usize, p: &mut [i32; NUM_MA_PROPS]) {
    for (r, props) in refs.iter().zip(p[16..].as_chunks_mut::<4>().0) {
        let row = &r.pixels[(r.y0 + y) * r.stride + r.x0..];
        let v = row[x] as i64;
        let left = if x > 0 { row[x - 1] as i64 } else { 0 };
        let (top, top_left) = if y > 0 {
            let above = &r.pixels[(r.y0 + y - 1) * r.stride + r.x0..];
            (
                above[x] as i64,
                if x > 0 { above[x - 1] as i64 } else { left },
            )
        } else {
            (left, left)
        };
        let g = (left + top - top_left).clamp(left.min(top), left.max(top));
        let residual = v - g;
        *props = [
            v.abs() as i32,
            v as i32,
            residual.abs() as i32,
            residual as i32,
        ];
    }
}

fn flat_neighbors(value: i64) -> PredictorNeighbors {
    PredictorNeighbors {
        left: value,
        top: value,
        top_left: value,
        top_right: value,
        left_left: value,
        top_top: value,
        top_right_right: value,
    }
}

// The gradient carried from the preceding flat pixel is also value.
// Only X and the reference channels still vary within the run.
fn flat_properties(chan: u32, stream: i32, y: usize, value: i32) -> [i32; NUM_MA_PROPS] {
    let mut props = [0; NUM_MA_PROPS];
    props[0] = chan as i32;
    props[1] = stream;
    props[2] = y as i32;
    props[4] = value.wrapping_abs();
    props[5] = props[4];
    props[6] = value;
    props[7] = value;
    props[9] = value;
    props
}

/// Visit every pixel with its MA properties, neighbors and WP prediction.
pub(super) fn walk_channel_ma<'a, T: Copy + 'a>(
    get_row: impl Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    use_wp: bool,
    mut visit: impl FnMut(usize, usize, i64, &[i32; NUM_MA_PROPS], PredictorNeighbors, i64),
) where
    i64: From<T>,
{
    walk_ma_spans::<T, false>(
        get_row,
        gw,
        gh,
        chan,
        stream,
        refs,
        wp_params,
        use_wp,
        |x, y, v, p, n, wp, _| visit(x, y, v, p, n, wp),
    );
}

/// The last visitor argument is the exclusive end of the span. With RUNS,
/// an exact flat prediction can cover multiple pixels. Properties describe
/// the first pixel, with only X and reference properties allowed to vary.
fn walk_ma_spans<'a, T: Copy + 'a, const RUNS: bool>(
    get_row: impl Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    use_wp: bool,
    mut visit: impl FnMut(usize, usize, i64, &[i32; NUM_MA_PROPS], PredictorNeighbors, i64, usize),
) where
    i64: From<T>,
{
    let disabled = !use_wp;
    let mut wp = WpState::with_params(gw, wp_params);
    let mut p = [0i32; NUM_MA_PROPS];
    p[0] = chan as i32;
    p[1] = stream;
    let mut north_row: &[T] = &[];
    let mut north_north_row: &[T] = &[];
    for y in 0..gh {
        let current_row = get_row(y);
        assert_eq!(current_row.len(), gw);
        // Bind valid rows even at the top border, so all three lengths are
        // established before entering the pixel loop.
        if y == 0 {
            north_row = current_row;
        }
        if y < 2 {
            north_north_row = north_row;
        }
        assert_eq!(north_row.len(), gw);
        assert_eq!(north_north_row.len(), gw);
        let row = wp.row_offsets(y);
        p[2] = y as i32;
        p[9] = 0; // "local gradient" carry, reset per row (InitPropsRow)
        // Keep property updates in each loop, but fuse WP only in the hot
        // interior. First-row, border, and tail visits share the WP operation.
        let border = |wp: &mut WpState, value, x, row, neighbors| {
            (wp.predict_and_update_flat(value, x, row, neighbors), false)
        };
        macro_rules! visit_pixel {
            ($predict:path, $x:expr, $value:expr, $neighbors:expr) => {{
                let x = $x;
                let value = $value;
                let n = $neighbors;
                p[3] = x as i32;
                p[4] = n.top.abs() as i32;
                p[5] = n.left.abs() as i32;
                p[6] = n.top as i32;
                p[7] = n.left as i32;
                // p[8] reads the previous pixel's p[9] (0 at row start).
                p[8] = (n.left - p[9] as i64) as i32;
                p[9] = (n.left + n.top - n.top_left) as i32;
                p[10] = (n.left - n.top_left) as i32;
                p[11] = (n.top_left - n.top) as i32;
                p[12] = (n.top - n.top_right) as i32;
                p[13] = (n.top - n.top_top) as i32;
                p[14] = (n.left - n.left_left) as i32;
                let (wp_pred, flat) = if disabled {
                    (0, false)
                } else {
                    $predict(
                        &mut wp,
                        value,
                        x,
                        row,
                        WpNeighbors {
                            north: n.top,
                            west: n.left,
                            north_east: n.top_right,
                            north_west: n.top_left,
                            north_north: n.top_top,
                        },
                    )
                };
                p[15] = if disabled { 0 } else { wp.wp_prop as i32 };
                ref_props(refs, x, y, &mut p);
                visit(x, y, value, &p, n, wp_pred, x + 1);
                flat
            }};
        }
        if y == 0 {
            if let Some((&first, tail)) = current_row.split_first() {
                let first = i64::from(first);
                visit_pixel!(
                    border,
                    0,
                    first,
                    PredictorNeighbors {
                        left: 0,
                        top: 0,
                        top_left: 0,
                        top_right: 0,
                        left_left: 0,
                        top_top: 0,
                        top_right_right: 0,
                    }
                );
                let mut left = first;
                let mut left_left = first;
                for (x, &value) in tail.iter().enumerate() {
                    let value = i64::from(value);
                    visit_pixel!(
                        border,
                        x + 1,
                        value,
                        PredictorNeighbors {
                            left,
                            top: left,
                            top_left: left,
                            top_right: left,
                            left_left,
                            top_top: left,
                            top_right_right: left,
                        }
                    );
                    left_left = left;
                    left = value;
                }
            }
        } else {
            let edge = |x: usize| {
                let top = i64::from(north_row[x]);
                let left = if x > 0 {
                    i64::from(current_row[x - 1])
                } else {
                    top
                };
                let top_right = north_row.get(x + 1).map_or(top, |&v| i64::from(v));
                PredictorNeighbors {
                    left,
                    top,
                    top_left: if x > 0 {
                        i64::from(north_row[x - 1])
                    } else {
                        left
                    },
                    top_right,
                    left_left: if x > 1 {
                        i64::from(current_row[x - 2])
                    } else {
                        left
                    },
                    top_top: i64::from(north_north_row[x]),
                    top_right_right: north_row.get(x + 2).map_or(top_right, |&v| i64::from(v)),
                }
            };
            for (x, &value) in current_row.iter().take(2).enumerate() {
                visit_pixel!(border, x, i64::from(value), edge(x));
            }
            if gw > 4 {
                let mut left = i64::from(current_row[1]);
                let mut left_left = i64::from(current_row[0]);
                let mut pixels = current_row[2..gw - 2]
                    .iter()
                    .zip(north_row[1..].array_windows::<4>())
                    .zip(&north_north_row[2..])
                    .enumerate();
                while let Some((x, ((&value, &[nw, n, ne, nee]), &nn))) = pixels.next() {
                    let value = i64::from(value);
                    let flat = visit_pixel!(
                        WpState::predict_and_update_detect_flat,
                        x + 2,
                        value,
                        PredictorNeighbors {
                            left,
                            top: i64::from(n),
                            top_left: i64::from(nw),
                            top_right: i64::from(ne),
                            left_left,
                            top_top: i64::from(nn),
                            top_right_right: i64::from(nee),
                        }
                    );
                    left_left = left;
                    left = value;
                    if RUNS && flat {
                        // The interior starts at column 2. The pixel just
                        // visited certifies the left edge and the gradient carry.
                        let start = x + 3;
                        let end = wp.extend_flat_run(
                            start,
                            row,
                            value,
                            current_row,
                            north_row,
                            north_north_row,
                        );
                        if end > start {
                            let mut props = flat_properties(chan, stream, y, value as i32);
                            props[3] = start as i32;
                            ref_props(refs, start, y, &mut props);
                            visit(start, y, value, &props, flat_neighbors(value), value, end);
                            // Consume exactly the pixels handled by the visitor.
                            pixels.nth(end - start - 1);
                        }
                    }
                }
            }
            for x in gw.saturating_sub(2).max(2)..gw {
                visit_pixel!(border, x, i64::from(current_row[x]), edge(x));
            }
        }
        north_north_row = north_row;
        north_row = current_row;
    }
}

/// Exact sample count for the rotating row phase.
pub(super) fn ma_channel_sample_count(w: usize, h: usize, stride: usize) -> usize {
    // A complete cycle of row phases selects exactly w samples. In the
    // remaining rows, the first w % stride phases select one extra sample.
    (h / stride) * w + (h % stride) * (w / stride) + (h % stride).min(w % stride)
}

/// A slice of the same evenly spaced ordinals as
/// `MaSamples::evenly_sampled_indices`, relative to one sampling job.
/// Keep the fractional position in units of 1 / TARGET of a sample.
#[derive(Clone, Copy)]
pub(super) struct SampleWindow {
    position: u64,
    step: u64,
}

impl SampleWindow {
    const TARGET: u64 = super::ma_source::MA_COARSE_TARGET_SAMPLES as u64;
    pub(super) const ALL: Self = Self {
        position: 0,
        step: Self::TARGET,
    };

    /// Invert floor(i * total / TARGET) at both job boundaries. Only the
    /// output count changes. The channel still visits the original pixels.
    pub(super) fn coarse(start: usize, count: usize, total: usize) -> (Self, usize) {
        let step = total as u64;
        debug_assert!(step > Self::TARGET);
        let begin = start as u64 * Self::TARGET;
        let end = begin + count as u64 * Self::TARGET;
        let first = begin.div_ceil(step);
        let limit = end.div_ceil(step);
        (
            Self {
                position: first * step - begin,
                step,
            },
            (limit - first) as usize,
        )
    }

    #[inline]
    fn take(&mut self) -> bool {
        let selected = self.position < Self::TARGET;
        if selected {
            self.position += self.step;
        }
        self.position -= Self::TARGET;
        selected
    }
}

/// Visit the selected pixels with residual tokens under every decoder predictor.
pub(crate) fn sample_channel_ma<'a, T: Sample + 'a>(
    get_row: impl Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    use_wp: bool,
    stride: usize,
    mut push: impl FnMut([i32; NUM_MA_PROPS], [u8; NUM_MA_PREDS], i32),
) where
    i64: From<T>,
{
    sample_channel_window(
        get_row,
        gw,
        gh,
        chan,
        stream,
        refs,
        wp_params,
        use_wp,
        stride,
        SampleWindow::ALL,
        |p, t, v| {
            push(p, t, v);
            true
        },
    );
}

/// Stop the job on the first rejected row. A narrow output buffer that
/// cannot represent a property will be retried in wide storage.
pub(super) fn sample_channel_window<'a, T: Sample + 'a>(
    get_row: impl Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    use_wp: bool,
    stride: usize,
    window: SampleWindow,
    mut push: impl FnMut([i32; NUM_MA_PROPS], [u8; NUM_MA_PREDS], i32) -> bool,
) where
    i64: From<T>,
{
    let sample = match (use_wp, window.step == SampleWindow::TARGET) {
        (true, true) => sample_channel_ma_shared::<T, true, false>,
        (false, true) => sample_channel_ma_shared::<T, false, false>,
        (true, false) => sample_channel_ma_shared::<T, true, true>,
        (false, false) => sample_channel_ma_shared::<T, false, true>,
    };
    sample(
        &get_row, gw, gh, chan, stream, refs, wp_params, stride, window, &mut push,
    );
}

// Share the loop across callback types: one getter call per row and one output
// call per selected sample. Keep WP-on/off specializations so disabled WP work
// is removed, especially for lossy modular sampling.
fn sample_channel_ma_shared<'a, T: Sample + 'a, const USE_WP: bool, const COARSE: bool>(
    get_row: &dyn Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    stride: usize,
    mut window: SampleWindow,
    push: &mut dyn FnMut([i32; NUM_MA_PROPS], [u8; NUM_MA_PREDS], i32) -> bool,
) where
    i64: From<T>,
{
    debug_assert!(stride != 0);
    let disabled = !USE_WP;
    // With WP we already have the neighbors and the weighted prediction
    // in hand. Generate all symbols together at each selected position.
    // Without WP, keep the fixed-predictor row kernel for dense samples.
    let mut dense = if !USE_WP && !COARSE && stride == 1 && gw >= 16 {
        T::ma_row_kernel(selected_row_kernels()).map(|kernel| (kernel, vec![[0; NUM_MA_PREDS]; gw]))
    } else {
        None
    };
    let mut wp = WpState::with_params(gw, wp_params);
    let mut north_row: &[T] = &[];
    let mut north_north_row: &[T] = &[];
    for y in 0..gh {
        let current_row = get_row(y);
        assert_eq!(current_row.len(), gw);
        // Bind valid rows even at the top border, so all three lengths are
        // established before entering the pixel loop.
        if y == 0 {
            north_row = current_row;
        }
        if y < 2 {
            north_north_row = north_row;
        }
        assert_eq!(north_row.len(), gw);
        assert_eq!(north_north_row.len(), gw);
        if let Some((kernel, symbols)) = &mut dense {
            kernel(
                Rows {
                    current: current_row,
                    north: (y > 0).then_some(north_row),
                    north_north: (y > 1).then_some(north_north_row),
                },
                symbols,
            );
        }
        let row = wp.row_offsets(y);
        let mut west = 0i64;
        let mut west_west = 0i64;
        let mut previous_local_gradient = 0i32;
        // Rotate the sampling phase every row so the probe never locks onto
        // one column residue (a row width divisible by the stride would
        // otherwise sample a single x phase for the whole channel).
        let mut until_sample = 1 + y % stride;
        let mut x = 0;
        while x < gw {
            let value = i64::from(current_row[x]);
            let north = if y > 0 { i64::from(north_row[x]) } else { west };
            let left = if x > 0 { west } else { north };
            let top_left = if x > 0 && y > 0 {
                i64::from(north_row[x - 1])
            } else {
                left
            };
            let top_right = if x + 1 < gw && y > 0 {
                i64::from(north_row[x + 1])
            } else {
                north
            };
            let top_top = if y > 1 {
                i64::from(north_north_row[x])
            } else {
                north
            };
            let (wp_pred, flat) = if disabled {
                (0, false)
            } else {
                let wp_neighbors = WpNeighbors {
                    north,
                    west: left,
                    north_east: top_right,
                    north_west: top_left,
                    north_north: top_top,
                };
                // Only an exact flat prediction can start a run.
                wp.predict_and_update_detect_flat(value, x, row, wp_neighbors)
            };
            let local_gradient = (left + north - top_left) as i32;

            until_sample -= 1;
            let due = until_sample == 0;
            if due {
                until_sample = stride;
            }
            if due && (!COARSE || window.take()) {
                let neighbors = PredictorNeighbors {
                    left,
                    top: north,
                    top_left,
                    top_right,
                    left_left: if x > 1 { west_west } else { left },
                    top_top,
                    top_right_right: if x + 2 < gw && y > 0 {
                        i64::from(north_row[x + 2])
                    } else {
                        top_right
                    },
                };
                let mut props = [0i32; NUM_MA_PROPS];
                props[0] = chan as i32;
                props[1] = stream;
                props[2] = y as i32;
                props[3] = x as i32;
                props[4] = north.abs() as i32;
                props[5] = left.abs() as i32;
                props[6] = north as i32;
                props[7] = left as i32;
                props[8] = (left - previous_local_gradient as i64) as i32;
                props[9] = local_gradient;
                props[10] = (left - top_left) as i32;
                props[11] = (top_left - north) as i32;
                props[12] = (north - top_right) as i32;
                props[13] = (north - top_top) as i32;
                props[14] = (left - neighbors.left_left) as i32;
                props[15] = if disabled { 0 } else { wp.wp_prop as i32 };
                ref_props(refs, x, y, &mut props);

                let tok = if let Some((_, symbols)) = &dense {
                    let mut tok = symbols[x];
                    tok[PRED_WEIGHTED] = tok[0];
                    tok
                } else {
                    sample_symbols(value, neighbors, wp_pred)
                };
                if !push(props, tok, value as i32) {
                    return;
                }
            }
            previous_local_gradient = local_gradient;
            west_west = west;
            west = value;
            x += 1;

            // An exact flat pixel leaves both west values and the
            // gradient carry equal to the sample for the rest of the run.
            if flat && y > 0 && x >= 2 {
                let end =
                    wp.extend_flat_run(x, row, value, current_row, north_row, north_north_row);
                let mut remaining = end - x;
                if remaining >= until_sample {
                    // Keep the usual rounding for every predictor, including
                    // those whose residual can be nonzero on a flat patch.
                    let symbols = sample_symbols(value, flat_neighbors(value), value);
                    let mut props = flat_properties(chan, stream, y, value as i32);
                    // Advance the original sampling phase, including coarse
                    // ordinals that will be discarded by the window.
                    while remaining >= until_sample {
                        remaining -= until_sample;
                        until_sample = stride;
                        if !COARSE || window.take() {
                            let at = end - remaining - 1;
                            props[3] = at as i32;
                            ref_props(refs, at, y, &mut props);
                            if !push(props, symbols, value as i32) {
                                return;
                            }
                        }
                    }
                }
                until_sample -= remaining;
                x = end;
            }
        }
        north_north_row = north_row;
        north_row = current_row;
    }
}

/// Compute the same hybrid-uint symbols as `uint_encode` for all predictors.
/// One range check covers every residual at this pixel. Wide residuals use
/// the full calculation, including the original narrowing to signed 32 bits.
#[inline(always)]
fn sample_symbols(value: i64, neighbors: PredictorNeighbors, wp_pred: i64) -> [u8; NUM_MA_PREDS] {
    const SIZE: usize = 1 << 11;
    static SYMBOLS: [u8; SIZE] = {
        let mut table = [0; SIZE];
        let mut i = 0;
        while i < SIZE {
            let diff = i as i32 - (SIZE / 2) as i32;
            table[i] = uint_encode(pack_signed(diff)).0 as u8;
            i += 1;
        }
        table
    };

    let residuals: [i32; NUM_MA_PREDS] = std::array::from_fn(|pred| {
        (value - predictor_value(pred as u32, neighbors, wp_pred)) as i32
    });
    // Bias [-1024, 1023] into the table. For a power-of-two size, the
    // combined high bits are zero exactly when every index fits. The mask
    // then leaves each index unchanged and avoids per-symbol bounds checks.
    let indices = residuals.map(|d| (d as u32).wrapping_add((SIZE / 2) as u32));
    if indices.iter().fold(0, |bits, &i| bits | i) < SIZE as u32 {
        indices.map(|i| SYMBOLS[i as usize & (SIZE - 1)])
    } else {
        residuals.map(|d| uint_encode(pack_signed(d)).0 as u8)
    }
}

/// Pixels whose tree walks advance together (`MaLookup::lookup_batch`).
const LOOKUP_BATCH: usize = 8;

#[inline]
fn residual_token(context: u32, residual: u32, offset: i32) -> Token {
    let value = if offset == 0 {
        residual
    } else {
        let signed = (residual >> 1) as i32 ^ -((residual & 1) as i32);
        pack_signed(signed - offset)
    };
    Token::new(context, value)
}

// A probe selects the walker only. Every run is verified against its
// actual neighbors and WP errors before advancing the predictor.
fn has_flat_runs<'a, T: Copy + 'a>(
    get_row: &impl Fn(usize) -> &'a [T],
    w: usize,
    h: usize,
    refs: &[MaRefPlane<'_>],
) -> bool
where
    i64: From<T>,
{
    if w < 16 || h < 8 || w > i32::MAX as usize {
        return false;
    }
    // Look for eight matches among 32 evenly spaced 8-by-3 patches.
    let mut count = 0;
    for j in 0..8 {
        let y = 2 + j * ((h - 2) / 8);
        let rows = [get_row(y), get_row(y - 1), get_row(y - 2)];
        for i in 0..4 {
            let x = (i * 2 + 1) * ((w - 8) / 8);
            let v = i64::from(rows[0][x]);
            if rows
                .iter()
                .all(|row| row[x..x + 8].iter().all(|&a| i64::from(a) == v))
                && uniform_references(refs, usize::MAX, x, y, x + 8)
            {
                count += 1;
                if count == 8 {
                    return true;
                }
            }
        }
    }
    false
}

// Include the pixel on the left. Constant current and north rows then
// give a zero gradient residual even when their values differ.
fn uniform_references(
    refs: &[MaRefPlane<'_>],
    mask: usize,
    x: usize,
    y: usize,
    end: usize,
) -> bool {
    for (i, r) in refs.iter().enumerate() {
        if mask & (1 << i) == 0 {
            continue;
        }
        let cur = (r.y0 + y) * r.stride + r.x0;
        for start in [cur, cur - r.stride] {
            let row = &r.pixels[start + x - 1..start + end];
            if !row.iter().all(|&v| v == row[0]) {
                return false;
            }
        }
    }
    true
}

/// Tokenize the channel rectangle through the learned tree: every pixel is
/// routed to its leaf's context and coded with its leaf's predictor.
pub(super) fn tokenize_channel_ma<'a, T: Sample + 'a>(
    get_row: impl Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    use_wp: bool,
    lookup: &MaLookup,
    offsets: &[i32],
    out: &mut RawTokens,
) where
    i64: From<T>,
{
    let refs = &refs[..refs.len().min(lookup.reference_planes())];
    let tokenize = if use_wp && lookup.needs_wp() && has_flat_runs(&get_row, gw, gh, refs) {
        tokenize_ma_rows::<T, true>
    } else {
        tokenize_ma_rows::<T, false>
    };
    tokenize(
        &get_row, gw, gh, chan, stream, refs, wp_params, use_wp, lookup, offsets, out,
    )
}

fn tokenize_ma_rows<'a, T: Sample + 'a, const RUNS: bool>(
    get_row: &dyn Fn(usize) -> &'a [T],
    gw: usize,
    gh: usize,
    chan: u32,
    stream: i32,
    refs: &[MaRefPlane<'a>],
    wp_params: WpParams,
    use_wp: bool,
    lookup: &MaLookup,
    offsets: &[i32],
    out: &mut RawTokens,
) where
    i64: From<T>,
{
    if gw == 0 || gh == 0 {
        return;
    }
    // The traversal resolves each pixel's leaf; a row's residuals then come
    // from one SIMD pass per fixed predictor its leaves name, so no pixel
    // dispatches on its predictor. The row scratch is reused for the channel.
    let kernels = selected_row_kernels();
    let rows_at = |y| Rows {
        current: get_row(y),
        north: (y > 0).then(|| get_row(y - 1)),
        north_north: (y > 1).then(|| get_row(y - 2)),
    };
    let mut row = Vec::with_capacity(gw);
    // Folding channel and stream can leave a single fixed predictor. It
    // needs only the row kernel, with no per-pixel properties or traversal.
    if let Some((context, pred)) = lookup.single_leaf()
        && pred as usize != PRED_WEIGHTED
    {
        let offset = offsets[context as usize];
        let mut packed = vec![0u32; gw];
        for y in 0..gh {
            T::pack(kernels, rows_at(y), pred, &mut packed);
            row.extend(packed.iter().map(|&v| residual_token(context, v, offset)));
            out.extend(&row);
            row.clear();
        }
        return;
    }
    let mut leaves: Vec<(u32, u32)> = Vec::with_capacity(gw);
    let mut batch = [[0i32; NUM_MA_PROPS]; LOOKUP_BATCH];
    let mut packed = vec![0u32; NUM_MA_PREDS * gw];
    let mut used = 0u32;
    walk_ma_spans::<T, RUNS>(
        get_row,
        gw,
        gh,
        chan,
        stream,
        refs,
        wp_params,
        use_wp && lookup.needs_wp(),
        |x, y, v, p, _, wp_pred, end| {
            if RUNS && end > x + 1 {
                // The walker leaves two tail pixels, so row emission below
                // always runs on an ordinary pixel. WP is exact throughout.
                debug_assert!(end < gw);
                packed[PRED_WEIGHTED * gw + x..PRED_WEIGHTED * gw + end].fill(0);
                // Share a leaf only for complete batches. Keep both partial
                // batches in their usual slots, including across span edges.
                let aligned_end = end - end % LOOKUP_BATCH;
                let shared = if x.next_multiple_of(LOOKUP_BATCH) < aligned_end {
                    lookup
                        .flat_leaf(p, (aligned_end - 1) as i32)
                        .filter(|&(_, mask)| uniform_references(refs, mask, x, y, aligned_end))
                        .map(|(leaf, _)| leaf)
                } else {
                    None
                };
                let mut props = *p;
                let mut at = x;
                while at < end {
                    let slot = at % LOOKUP_BATCH;
                    if slot == 0
                        && at < aligned_end
                        && let Some(leaf) = shared
                    {
                        leaves.resize(aligned_end, leaf);
                        used |= 1 << leaf.1;
                        at = aligned_end;
                        continue;
                    }
                    props[3] = at as i32;
                    ref_props(refs, at, y, &mut props);
                    batch[slot] = props;
                    if slot + 1 == LOOKUP_BATCH {
                        for (context, pred) in lookup.lookup_batch(&batch) {
                            leaves.push((context, pred));
                            used |= 1 << pred;
                        }
                    }
                    at += 1;
                }
                return;
            }
            // Only read back where a leaf names the weighted predictor.
            packed[PRED_WEIGHTED * gw + x] = pack_signed((v - wp_pred) as i32);
            let slot = x % LOOKUP_BATCH;
            batch[slot] = *p;
            if slot + 1 == LOOKUP_BATCH || x + 1 == gw {
                // A short last batch walks stale rows and drops their leaves.
                for &(context, pred) in &lookup.lookup_batch(&batch)[..=slot] {
                    leaves.push((context, pred));
                    used |= 1 << pred;
                }
            }
            if x + 1 == gw {
                let rows = rows_at(y);
                let mut fixed = used & !(1 << PRED_WEIGHTED);
                while fixed != 0 {
                    let pred = fixed.trailing_zeros();
                    fixed &= fixed - 1;
                    T::pack(kernels, rows, pred, &mut packed[pred as usize * gw..][..gw]);
                }
                row.extend(leaves.iter().enumerate().map(|(x, &(context, pred))| {
                    let residual = packed[pred as usize * gw + x];
                    residual_token(context, residual, offsets[context as usize])
                }));
                out.extend(&row);
                row.clear();
                leaves.clear();
                used = 0;
            }
        },
    );
}

/// The modular channels of one VarDCT DC-group stream (DC planes in channel
/// order Y, X, B, or the AC-metadata image) with the decoder's stream id.
pub(crate) struct DcPlanes {
    pub(crate) planes: Vec<Vec<i32>>,
    /// Width and height of each plane: chroma DC planes of a subsampled JPEG
    /// transcode are smaller than luma's; metadata channels all differ.
    pub(crate) dims: Vec<(usize, usize)>,
    /// The stream property the decoder sees for this modular image.
    pub(crate) stream: i32,
}

impl DcPlanes {
    /// Previously coded channels of `c` with its dimensions, most recent
    /// first, as the decoder's reference properties see them (channels of
    /// another size are skipped).
    pub(super) fn refs(&self, c: usize) -> Vec<MaRefPlane<'_>> {
        let (w, h) = self.dims[c];
        (0..c)
            .rev()
            .filter(|&r| self.dims[r] == (w, h))
            .take(MA_REF_CHANNELS)
            .map(|r| MaRefPlane {
                pixels: &self.planes[r],
                stride: w,
                x0: 0,
                y0: 0,
            })
            .collect()
    }

    /// Pixels over the planes.
    pub(crate) fn len(&self) -> usize {
        self.dims.iter().map(|&(w, h)| w * h).sum()
    }
}

/// MA samples of every stream's planes, taking every `stride`-th pixel.
/// Channels sample independently on the pool and join in stream order.
pub(crate) fn sample_dc_planes(
    pool: &crate::thread_pool::ThreadPool,
    groups: &[DcPlanes],
    stride: usize,
    wp_params: WpParams,
) -> MaSamples {
    let channels = dc_channels(groups);
    let parts = pool.map(channels.len(), |i| {
        let (g, c) = channels[i];
        let g = &groups[g];
        let (w, h) = g.dims[c];
        let mut part = MaSamples::with_capacity(ma_channel_sample_count(w, h, stride));
        let refs = g.refs(c);
        let pixels = &g.planes[c];
        sample_channel_ma(
            |y| &pixels[y * w..(y + 1) * w],
            w,
            h,
            c as u32,
            g.stream,
            &refs,
            wp_params,
            true,
            stride,
            |props, tok, _| part.push(props, tok),
        );
        part
    });
    let mut samples = MaSamples::with_capacity(parts.iter().map(MaSamples::len).sum());
    for part in &parts {
        samples.append(part);
    }
    samples
}

/// The non-empty `(stream, channel)` pairs of `groups` in coding order.
pub(crate) fn dc_channels(groups: &[DcPlanes]) -> Vec<(usize, usize)> {
    groups
        .iter()
        .enumerate()
        .flat_map(|(g, planes)| {
            planes
                .dims
                .iter()
                .enumerate()
                .filter(|&(_, &(w, h))| w != 0 && h != 0)
                .map(move |(c, _)| (g, c))
        })
        .collect()
}

/// Walk one stream's planes through a learned tree, handing the visitor
/// each pixel's leaf node and its residual under every decoder predictor.
pub(crate) fn walk_dc_planes_predictors(
    g: &DcPlanes,
    tree: &LearnedTree,
    wp_params: WpParams,
    mut visit: impl FnMut(u32, &[i64; NUM_MA_PREDS]),
) {
    for c in 0..g.planes.len() {
        let (w, h) = g.dims[c];
        if w == 0 || h == 0 {
            continue;
        }
        let refs = g.refs(c);
        let pixels = &g.planes[c];
        walk_channel_ma(
            |y| &pixels[y * w..(y + 1) * w],
            w,
            h,
            c as u32,
            g.stream,
            &refs,
            wp_params,
            true,
            |_x, _y, v, p, n, wp_pred| {
                let (node, _) = tree.lookup(p);
                let mut residuals = [0i64; NUM_MA_PREDS];
                for (pred, r) in residuals.iter_mut().enumerate() {
                    *r = v - predictor_value(pred as u32, n, wp_pred);
                }
                visit(node, &residuals);
            },
        );
    }
}

/// Tokenize channel `c` of one stream through a learned tree: every pixel
/// takes its leaf's context (`leaf_ctx`, indexed by tree node) and
/// predictor. Channels read only earlier channels' pixels, so a stream's
/// tokens are its channels' in order.
pub(crate) fn tokenize_dc_channel(
    g: &DcPlanes,
    c: usize,
    tree: &LearnedTree,
    leaf_ctx: &[u32],
    context_offsets: &[i32],
    wp_params: WpParams,
    out: &mut Vec<Token>,
) {
    let (w, h) = g.dims[c];
    if w == 0 || h == 0 {
        return;
    }
    let refs = g.refs(c);
    let pixels = &g.planes[c];
    let offsets = if context_offsets.is_empty() {
        &[0; crate::coder_scratch::LZ77_MAX_CONTEXTS]
    } else {
        context_offsets
    };
    // Batching pays for its lookup and row scratch on larger DC channels.
    const MIN_BATCH_VALUES: usize = 4096;
    if w * h >= MIN_BATCH_VALUES {
        let lookup = MaLookup::new(tree, leaf_ctx, c as u32, g.stream);
        let mut tokens = RawTokens::Wide(std::mem::take(out));
        tokenize_channel_ma(
            |y| &pixels[y * w..(y + 1) * w],
            w,
            h,
            c as u32,
            g.stream,
            &refs,
            wp_params,
            true,
            &lookup,
            offsets,
            &mut tokens,
        );
        let RawTokens::Wide(wide) = tokens else {
            unreachable!()
        };
        *out = wide;
        return;
    }
    walk_channel_ma(
        |y| &pixels[y * w..(y + 1) * w],
        w,
        h,
        c as u32,
        g.stream,
        &refs,
        wp_params,
        true,
        |_x, _y, v, p, n, wp_pred| {
            let (node, pred) = tree.lookup(p);
            let pv = predictor_value(pred, n, wp_pred);
            let context = leaf_ctx[node as usize];
            out.push(Token::new(
                context,
                pack_signed((v - pv) as i32 - offsets[context as usize]),
            ));
        },
    );
}

#[test]
fn coarse_windows_preserve_sample_ordinals_across_jobs() {
    let target = super::ma_source::MA_COARSE_TARGET_SAMPLES;
    for total in [target + 1, target * 2, target * 17 + 33] {
        let mut start = 0;
        let mut indices = Vec::new();
        for end in [0, 1, 256, 257, 260, 1024, 32769, total - 1, total] {
            let (mut window, selected) = SampleWindow::coarse(start, end - start, total);
            let before = indices.len();
            indices.extend((start..end).filter(|_| window.take()));
            assert_eq!(indices.len() - before, selected);
            start = end;
        }
        let expected: Vec<_> = (0..target)
            .map(|i| (i as u64 * total as u64 / target as u64) as usize)
            .collect();
        assert_eq!(indices, expected);
    }
}

#[test]
fn sample_symbols_match_full_encoding_at_table_and_integer_boundaries() {
    let zero = PredictorNeighbors {
        left: 0,
        top: 0,
        top_left: 0,
        top_right: 0,
        left_left: 0,
        top_top: 0,
        top_right_right: 0,
    };
    // Every predictor returns zero, so this exercises every table entry
    // and the first out-of-range value on each side.
    for d in -1025..=1024 {
        let symbol = uint_encode(pack_signed(d)).0 as u8;
        assert_eq!(sample_symbols(d as i64, zero, 0), [symbol; NUM_MA_PREDS]);
    }

    // A single wide predictor must force the fallback for the whole pixel.
    // Also cover residuals that narrow across the signed 32-bit boundary.
    let min = i64::from(i32::MIN);
    let max = i64::from(i32::MAX);
    let mixed = PredictorNeighbors {
        left: min,
        top: max,
        top_right: -1,
        ..zero
    };
    for (value, neighbors, wp) in [
        (0, zero, 1025),
        (0, zero, -1024),
        (min, mixed, max),
        (max, mixed, min),
    ] {
        let symbols = sample_symbols(value, neighbors, wp);
        for (pred, &symbol) in symbols.iter().enumerate() {
            let residual = value - predictor_value(pred as u32, neighbors, wp);
            assert_eq!(symbol as u32, uint_encode(pack_signed(residual as i32)).0);
        }
    }
}

#[test]
fn flat_token_runs_match_individual_routes_and_residuals() {
    use crate::ma_tree::MaNode::{Leaf, Split};

    // Cross an X split on the first rows. Later rows test a reference
    // gradient and a second reference plane on the same path.
    let tree = LearnedTree {
        nodes: vec![
            Split {
                prop: 2,
                val: 5,
                gt: 1,
                le: 2,
            },
            Split {
                prop: 19,
                val: 0,
                gt: 3,
                le: 4,
            },
            Split {
                prop: 3,
                val: 26,
                gt: 5,
                le: 6,
            },
            Leaf { pred: 0, offset: 0 },
            Split {
                prop: 21,
                val: 0,
                gt: 7,
                le: 8,
            },
            Leaf { pred: 6, offset: 0 },
            Leaf { pred: 1, offset: 0 },
            Leaf {
                pred: 13,
                offset: 0,
            },
            Leaf { pred: 6, offset: 0 },
        ],
        est_bits: 0.,
        flat_bits: 0.,
    };
    let contexts = [0, 0, 0, 0, 0, 1, 2, 3, 4];
    let offsets = [-1, 2, -3, 4, -5];
    let lookup = MaLookup::new(&tree, &contexts, 2, 0);
    let (w, h) = (97, 32);
    let mut plane = vec![-17i32; w * h];
    let stride = w + 4;
    let mut first = vec![0; stride * (h + 1)];
    let mut second = vec![1; first.len()];
    for y in 0..h {
        let start = (y + 1) * stride + 2;
        if y == 8 {
            first[start + 29] = 5;
        }
        if y >= 11 {
            second[start..start + w].fill(-2);
        }
        if y == 12 {
            second[start + 39..start + 72].fill(1);
        }
        if y >= 16 {
            // Start and end runs partway through lookup batches.
            plane[y * w + 32..y * w + 58].fill(37);
        }
    }
    let refs = [&first, &second].map(|pixels| MaRefPlane {
        pixels,
        stride,
        x0: 2,
        y0: 1,
    });
    let get_row = |y| &plane[y * w..][..w];
    assert!(has_flat_runs(&get_row, w, h, &refs));
    for params in WpParams::PRESETS {
        let mut expected = Vec::new();
        walk_channel_ma(
            get_row,
            w,
            h,
            2,
            0,
            &refs,
            params,
            true,
            |_, _, value, props, n, wp| {
                let (node, pred) = tree.lookup(props);
                let context = contexts[node as usize];
                let residual = (value - predictor_value(pred, n, wp)) as i32;
                expected.push((context, pack_signed(residual - offsets[context as usize])));
            },
        );
        let mut actual = RawTokens::with_capacity(plane.len());
        tokenize_channel_ma(
            get_row,
            w,
            h,
            2,
            0,
            &refs,
            params,
            true,
            &lookup,
            &offsets,
            &mut actual,
        );
        let tokens = match actual {
            RawTokens::Compact(v) => v.into_iter().map(|t| t.unpack()).collect(),
            RawTokens::Wide(v) => v,
        };
        assert!(tokens.iter().map(|t| (t.context, t.value)).eq(expected));
    }
}

#[test]
fn flat_runs_match_individual_predictions_and_sample_ordinals() {
    let (w, h) = (83, 17);
    let mut plane = vec![0i32; w * h];
    let reference: Vec<_> = (0..w * h).map(|i| (i * 29 % 257) as i32 - 100).collect();
    let refs = [MaRefPlane {
        pixels: &reference,
        stride: w,
        x0: 0,
        y0: 0,
    }];
    for (y, line) in plane.chunks_exact_mut(w).enumerate() {
        line[10..54].fill(-17);
        line[59..].fill(8192);
        // Interrupt otherwise flat runs on different rows and near the edge.
        line[13 + (y * 7) % 31] += 1;
        if y % 3 == 0 {
            line[w - 3] = 8193;
        }
    }
    let get_row = |y| &plane[y * w..][..w];
    for params in WpParams::PRESETS {
        // The full channel walk advances WP one pixel at a time.
        let mut expected = Vec::new();
        walk_channel_ma(
            get_row,
            w,
            h,
            2,
            7,
            &refs,
            params,
            true,
            |_, _, v, p, n, weighted| {
                expected.push((*p, sample_symbols(v, n, weighted), v as i32));
            },
        );
        for stride in [1, 3, 11, 97] {
            let samples: Vec<_> = expected
                .iter()
                .enumerate()
                .filter(|(i, _)| (i % w) % stride == (i / w) % stride)
                .map(|(_, &sample)| sample)
                .collect();
            let (coarse, _) =
                SampleWindow::coarse(27, samples.len(), SampleWindow::TARGET as usize * 3 + 17);
            for window in [SampleWindow::ALL, coarse] {
                let mut rows = Vec::new();
                sample_channel_window(
                    get_row,
                    w,
                    h,
                    2,
                    7,
                    &refs,
                    params,
                    true,
                    stride,
                    window,
                    |p, t, v| {
                        rows.push((p, t, v));
                        true
                    },
                );
                let mut select = window;
                assert!(
                    rows.iter().eq(samples.iter().filter(|_| select.take())),
                    "stride {stride}"
                );
            }
        }
    }
}

#[test]
fn coarse_windows_preserve_predictors_and_rotating_phase() {
    let (w, h) = (257, 61);
    let plane: Vec<_> = (0..w * h)
        .map(|i| (i * 141 % 65536) as i32 - 32767)
        .collect();
    let refs = [MaRefPlane {
        pixels: &plane,
        stride: w,
        x0: 0,
        y0: 0,
    }];
    let target = super::ma_source::MA_COARSE_TARGET_SAMPLES;
    for (stride, use_wp) in [(1, true), (1, false), (3, true), (9, false), (257, true)] {
        let sample = |window| {
            let mut result = Vec::new();
            sample_channel_window(
                |y| &plane[y * w..][..w],
                w,
                h,
                1,
                4,
                &refs,
                WpParams::DEFAULT,
                use_wp,
                stride,
                window,
                |p, t, v| {
                    result.push((p, t, v));
                    true
                },
            );
            result
        };
        let all = sample(SampleWindow::ALL);
        assert_eq!(all.len(), ma_channel_sample_count(w, h, stride));
        let start = 257;
        let total = target * 7 + 13;
        let (window, count) = SampleWindow::coarse(start, all.len(), total);
        let selected = sample(window);
        let expected: Vec<_> = (0..target)
            .filter_map(|i| ((i as u64 * total as u64 / target as u64) as usize).checked_sub(start))
            .filter_map(|j| all.get(j).copied())
            .collect();
        assert_eq!(selected.len(), count);
        assert_eq!(selected, expected);
    }
}
