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

//! Spline and dot detection, fitting, and rendering with SIMD128.

use crate::splines::{
    ALONG_PENALTY, BlobWeightRow, FilterBounds, FitMatrix, FitRows, MAX_SUBPIXEL_OFFSET, Point,
    RidgeRow, SPAN_STEPS, Sample, Segments, ridge_row_scalar, vertical_row_scalar_tail,
};
use std::arch::wasm32::*;

#[inline]
fn load4(input: &[f32; 4]) -> v128 {
    // SAFETY: the array contains a full vector.
    unsafe { v128_load(input.as_ptr().cast()) }
}

#[inline]
fn store4(out: &mut [f32; 4], v: v128) {
    // SAFETY: the array contains a full vector.
    unsafe { v128_store(out.as_mut_ptr().cast(), v) }
}

pub(crate) fn dot_contrast_wasm(
    src: &[f32],
    stride: usize,
    dst: &mut [f32],
    side: usize,
    bg: f32,
    [sx, sy]: [f32; 2],
) {
    let rows = crate::splines::dots::contrast_patch_rows(src, stride, dst, side);
    let radius = (side / 2) as i32;
    // A 9×9 patch has at most two full vectors per row.
    let horizontal = [0, 4].map(|x| f32x4_mul(f32x4_splat(sx), dx_lanes(x, radius as f32)));
    for (y, (src, dst)) in rows.enumerate() {
        let vertical = sy * (y as i32 - radius) as f32;
        let (blocks, src) = src.as_chunks::<4>();
        let (out, dst) = dst.as_chunks_mut::<4>();
        for ((pixels, output), x) in blocks.iter().zip(out).zip(horizontal) {
            let delta = f32x4_sub(f32x4_sub(load4(pixels), f32x4_splat(bg)), x);
            store4(output, f32x4_sub(delta, f32x4_splat(vertical)));
        }
        let start = (side - dst.len()) as i32 - radius;
        for ((value, &pixel), x) in dst.iter_mut().zip(src).zip(start..) {
            *value = pixel - bg - sx * x as f32 - vertical;
        }
    }
}

pub(crate) fn vertical_row_wasm(
    src: &[f32],
    w: usize,
    bounds: FilterBounds,
    kernel: &[f32],
    dst: &mut [f32],
) {
    // Keep the replicated border taps in their original order.
    let (blocks, tail) = dst.as_chunks_mut::<16>();
    for (i, block) in blocks.iter_mut().enumerate() {
        let mut sums = [f32x4_splat(0.0); 4];
        for (j, &weight) in kernel.iter().enumerate() {
            let x = bounds.index(j) * w + i * 16;
            let row = src[x..].first_chunk::<16>().unwrap();
            let weight = f32x4_splat(weight);
            for (acc, v) in sums.iter_mut().zip(row.as_chunks::<4>().0) {
                *acc = f32x4_add(*acc, f32x4_mul(weight, load4(v)));
            }
        }
        for (out, sum) in block.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
            store4(out, sum);
        }
    }
    vertical_row_scalar_tail(src, w, bounds, kernel, blocks.len() * 16, tail);
}

#[inline]
fn squared_norm(x: v128, y: v128) -> v128 {
    f32x4_add(f32x4_mul(x, x), f32x4_mul(y, y))
}

pub(crate) fn spline_distance_wasm(p: Point<f32>, blocks: &[Segments]) -> f32 {
    let (px, py) = (f32x4_splat(p.x), f32x4_splat(p.y));
    let mut best = f32x4_splat(f32::INFINITY);
    for b in blocks {
        let (x, y) = (load4(&b.x), load4(&b.y));
        let (dx, dy) = (load4(&b.dx), load4(&b.dy));
        let len2 = load4(&b.len2);
        let dot = f32x4_add(
            f32x4_mul(f32x4_sub(px, x), dx),
            f32x4_mul(f32x4_sub(py, y), dy),
        );
        let t = v128_and(f32x4_div(dot, len2), f32x4_gt(len2, f32x4_splat(1e-12)));
        let t = f32x4_pmin(f32x4_pmax(t, f32x4_splat(0.0)), f32x4_splat(1.0));
        let ex = f32x4_sub(px, f32x4_add(x, f32x4_mul(t, dx)));
        let ey = f32x4_sub(py, f32x4_add(y, f32x4_mul(t, dy)));
        best = f32x4_pmin(best, squared_norm(ex, ey));
    }
    let mut lanes = [0.0; 4];
    store4(&mut lanes, best);
    lanes.into_iter().fold(f32::INFINITY, f32::min)
}

pub(crate) fn spline_ridge_row_wasm(s: f32, derivatives: [&[f32]; 5], output: RidgeRow<'_>) {
    let n = output.validate(derivatives);
    let end = n / 4 * 4;
    let scale = f32x4_splat(s);
    let s2 = f32x4_splat(s * s);
    let zero = f32x4_splat(0.0);
    let eps = f32x4_splat(1e-12);
    for i in (0..end).step_by(4) {
        let load = |row: &[f32]| load4(row[i..].first_chunk().unwrap());
        let [xx, yy, xy, gx, gy] = derivatives.map(load);
        let tr = f32x4_mul(f32x4_splat(0.5), f32x4_add(xx, yy));
        let half = f32x4_mul(f32x4_splat(0.5), f32x4_sub(xx, yy));
        let df = f32x4_sqrt(squared_norm(half, xy));
        let (a, b) = (f32x4_add(tr, df), f32x4_sub(tr, df));
        let choose_a = f32x4_gt(f32x4_abs(a), f32x4_abs(b));
        let big = v128_bitselect(a, b, choose_a);
        let small = v128_bitselect(b, a, choose_a);
        let penalty = f32x4_mul(f32x4_splat(ALONG_PENALTY), f32x4_abs(small));
        let strength = f32x4_mul(s2, f32x4_pmax(zero, f32x4_sub(f32x4_abs(big), penalty)));
        let better = f32x4_gt(strength, load(output.strength));
        if !v128_any_true(better) {
            continue;
        }
        let gradient = f32x4_mul(scale, f32x4_sqrt(squared_norm(gx, gy)));
        let active = v128_andnot(better, f32x4_gt(gradient, f32x4_mul(s2, f32x4_abs(big))));
        let lanes = i32x4_bitmask(active);
        if lanes == 0 {
            continue;
        }
        let y = f32x4_sub(big, xx);
        let norm = f32x4_sqrt(squared_norm(xy, y));
        let degenerate = f32x4_lt(norm, eps);
        let vx = v128_bitselect(f32x4_splat(1.0), f32x4_div(xy, norm), degenerate);
        let vy = v128_bitselect(zero, f32x4_div(y, norm), degenerate);
        let dot = f32x4_add(f32x4_mul(gx, vx), f32x4_mul(gy, vy));
        let t = f32x4_div(f32x4_neg(dot), big);
        let limit = f32x4_splat(MAX_SUBPIXEL_OFFSET);
        let t = f32x4_pmin(f32x4_pmax(t, f32x4_neg(limit)), limit);
        let offset = v128_bitselect(zero, t, f32x4_lt(f32x4_abs(big), eps));
        let write = |row: &mut [f32], value| {
            let block = row[i..].first_chunk_mut().unwrap();
            store4(block, v128_bitselect(value, load4(block), active));
        };
        write(output.strength, strength);
        write(output.nx, vx);
        write(output.ny, vy);
        write(output.scale, scale);
        write(output.offset, offset);
        let positive = i32x4_bitmask(f32x4_gt(big, zero));
        for (lane, polarity) in output.polarity[i..i + 4].iter_mut().enumerate() {
            if lanes & (1 << lane) != 0 {
                *polarity = if positive & (1 << lane) != 0 { -1 } else { 1 };
            }
        }
    }
    if end != n {
        ridge_row_scalar(
            s,
            derivatives.map(|row| &row[end..]),
            RidgeRow {
                strength: &mut output.strength[end..],
                nx: &mut output.nx[end..],
                ny: &mut output.ny[end..],
                scale: &mut output.scale[end..],
                polarity: &mut output.polarity[end..],
                offset: &mut output.offset[end..],
            },
        );
    }
}

pub(crate) fn sample_span_wasm(
    controls: &[Point<f32>; 4],
    distances: [f32; 3],
    knots: [f32; 4],
    out: &mut Vec<Point<f32>>,
) {
    let [d0, d1, d2] = distances;
    let sums = [f32x4_splat(d0 + d1), f32x4_splat(d1 + d2)];
    let distances = distances.map(|d| f32x4_splat(d));
    let knots = knots.map(|t| f32x4_splat(t));
    let q = controls.map(|p| [f32x4_splat(p.x), f32x4_splat(p.y)]);
    let mut points = [Point::default(); SPAN_STEPS.len()];

    let lerp = |a: [v128; 2], b: [v128; 2], f| {
        [
            f32x4_add(a[0], f32x4_mul(f, f32x4_sub(b[0], a[0]))),
            f32x4_add(a[1], f32x4_mul(f, f32x4_sub(b[1], a[1]))),
        ]
    };
    for (points, steps) in points
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(SPAN_STEPS.as_chunks::<4>().0)
    {
        // SAFETY: the step array holds four elements.
        let step = unsafe { v128_load(steps.as_ptr().cast()) };
        let tt = f32x4_add(distances[0], f32x4_mul(step, distances[1]));
        let dt0 = f32x4_sub(tt, knots[0]);
        let dt1 = f32x4_sub(tt, knots[1]);
        let dt2 = f32x4_sub(tt, knots[2]);
        // Keep the scalar division and interpolation rounding in each lane.
        let f1 = f32x4_div(dt1, distances[1]);
        let a0 = lerp(q[0], q[1], f32x4_div(dt0, distances[0]));
        let a1 = lerp(q[1], q[2], f1);
        let a2 = lerp(q[2], q[3], f32x4_div(dt2, distances[2]));
        let b0 = lerp(a0, a1, f32x4_div(dt0, sums[0]));
        let b1 = lerp(a1, a2, f32x4_div(dt1, sums[1]));
        let [x, y] = lerp(b0, b1, f1);
        let mut xy = [[0.0; 4]; 2];
        // SAFETY: each array holds one vector of interleaved coordinates.
        unsafe {
            v128_store(xy[0].as_mut_ptr().cast(), i32x4_shuffle::<0, 4, 1, 5>(x, y));
            v128_store(xy[1].as_mut_ptr().cast(), i32x4_shuffle::<2, 6, 3, 7>(x, y));
        }
        for (point, &[x, y]) in points.iter_mut().zip(xy.as_flattened().as_chunks::<2>().0) {
            *point = Point { x, y };
        }
    }

    // The caller writes the span's first control point directly.
    out.extend_from_slice(&points[1..]);
}

fn fast_cos_wasm(x: v128) -> v128 {
    use std::f32::consts::{PI, SQRT_2};
    let pi2 = f32x4_splat(PI * 2.0);
    let periods = f32x4_floor(f32x4_mul(x, f32x4_splat(0.5 / PI)));
    let xmod = f32x4_sub(x, f32x4_mul(periods, pi2));
    let x_pi = f32x4_min(xmod, f32x4_sub(pi2, xmod));
    let above = f32x4_ge(x_pi, f32x4_splat(PI / 2.0));
    let xh = v128_bitselect(f32x4_sub(f32x4_splat(PI), x_pi), x_pi, above);
    let xs = f32x4_mul(xh, f32x4_splat(0.25));
    let x2 = f32x4_mul(xs, xs);
    let x4 = f32x4_mul(x2, x2);
    let pre = f32x4_add(
        f32x4_mul(x4, f32x4_splat(0.06960438)),
        f32x4_add(
            f32x4_mul(x2, f32x4_splat(-0.84087373)),
            f32x4_splat(1.68179268),
        ),
    );
    let s1 = f32x4_sub(f32x4_mul(pre, pre), f32x4_splat(SQRT_2));
    let s2 = f32x4_sub(f32x4_mul(s1, s1), f32x4_splat(1.0));
    v128_bitselect(f32x4_neg(s2), s2, above)
}

pub(crate) fn continuous_idct_wasm(dct: &[[f32; 4]], t: f32) -> [f32; 4] {
    if dct.len() == 32 {
        continuous_idct_impl(&dct[..32], t)
    } else {
        continuous_idct_impl(dct, t)
    }
}

#[inline]
fn continuous_idct_impl(dct: &[[f32; 4]], t: f32) -> [f32; 4] {
    let mut result = f32x4_splat(0.0);
    let mut indices = f32x4(0.0, 1.0, 2.0, 3.0);
    let cosine = |indices| {
        let args = f32x4_mul(
            f32x4_mul(indices, f32x4_splat(std::f32::consts::PI / 32.0)),
            f32x4_splat(t + 0.5),
        );
        let cos = fast_cos_wasm(args);
        [
            f32x4_splat(f32x4_extract_lane::<0>(cos)),
            f32x4_splat(f32x4_extract_lane::<1>(cos)),
            f32x4_splat(f32x4_extract_lane::<2>(cos)),
            f32x4_splat(f32x4_extract_lane::<3>(cos)),
        ]
    };
    let mut accumulate = |row: &[f32; 4], cos| {
        let values = unsafe { v128_load(row.as_ptr().cast()) };
        result = f32x4_add(result, f32x4_mul(values, cos));
    };
    let (blocks, tail) = dct.as_chunks::<4>();
    for rows in blocks {
        rows.iter()
            .zip(cosine(indices))
            .for_each(|(row, cos)| accumulate(row, cos));
        indices = f32x4_add(indices, f32x4_splat(4.0));
    }
    if !tail.is_empty() {
        tail.iter()
            .zip(cosine(indices))
            .for_each(|(row, cos)| accumulate(row, cos));
    }
    let mut out = [0.0; 4];
    unsafe { v128_store(out.as_mut_ptr().cast(), result) };
    out
}

#[inline]
fn fast_erf_wasm(x: v128) -> v128 {
    let a = f32x4_abs(x);
    let d1 = f32x4_add(
        f32x4_mul(a, f32x4_splat(7.77394369e-02)),
        f32x4_splat(2.05260015e-04),
    );
    let d2 = f32x4_add(f32x4_mul(d1, a), f32x4_splat(2.32120216e-01));
    let d3 = f32x4_add(f32x4_mul(d2, a), f32x4_splat(2.77820801e-01));
    let one = f32x4_splat(1.0);
    let d4 = f32x4_add(f32x4_mul(d3, a), one);
    let inv = f32x4_div(one, f32x4_mul(d4, d4));
    let r = f32x4_sub(one, f32x4_mul(inv, inv));
    v128_bitselect(f32x4_neg(r), r, f32x4_le(x, f32x4_splat(0.0)))
}

#[inline]
fn blob_weights(dx_squared: v128, dy_squared: f32, inv_sigma: v128, amp: v128) -> v128 {
    let dist = f32x4_sqrt(f32x4_add(dx_squared, f32x4_splat(dy_squared)));
    let half = f32x4_mul(dist, f32x4_splat(0.5));
    let offset = f32x4_splat(0.353_553_39);
    let a = f32x4_mul(f32x4_add(half, offset), inv_sigma);
    let b = f32x4_mul(f32x4_sub(half, offset), inv_sigma);
    let e = f32x4_sub(fast_erf_wasm(a), fast_erf_wasm(b));
    f32x4_mul(f32x4_mul(amp, e), e)
}

#[inline]
fn dx_lanes(x: i32, center: f32) -> v128 {
    // Convert absolute coordinates so rounding is correct above 2^24.
    let xs = i32x4_add(i32x4_splat(x), i32x4(0, 1, 2, 3));
    f32x4_sub(f32x4_convert_i32x4(xs), f32x4_splat(center))
}

#[inline]
pub(crate) fn blob_weight_row_wasm(row: BlobWeightRow, x0: i32, weights: &mut [f32]) {
    let (blocks, tail) = weights.as_chunks_mut::<4>();
    for (j, out) in blocks.iter_mut().enumerate() {
        let dx = f32x4_mul(
            dx_lanes(x0 + 4 * j as i32, row.center),
            f32x4_splat(row.step),
        );
        let v = blob_weights(
            f32x4_mul(dx, dx),
            row.dy * row.dy,
            f32x4_splat(row.inv_sigma),
            f32x4_splat(row.amp),
        );
        // SAFETY: out contains four floats.
        unsafe { v128_store(out.as_mut_ptr().cast(), v) };
    }
    if !tail.is_empty() {
        row.fill_scalar(x0 + 4 * blocks.len() as i32, tail);
    }
}

pub(crate) fn fill_weights_wasm(
    sample: &Sample,
    x: usize,
    y: usize,
    stride: usize,
    out: &mut [f32],
) {
    for (i, weights) in out.chunks_exact_mut(stride).enumerate() {
        blob_weight_row_wasm(
            BlobWeightRow {
                center: sample.position.x,
                step: 1.0,
                dy: (y + i) as f32 - sample.position.y,
                inv_sigma: sample.inv_sigma,
                amp: sample.amp,
            },
            x as i32,
            weights,
        );
    }
}

/// Draw one clipped sample into an 8x8 tile, sharing x distances across rows.
pub(crate) fn spline_render_tile_wasm(
    sample: &Sample,
    tx: usize,
    ty: usize,
    (x0, x1, y0, y1): (usize, usize, usize, usize),
    pixels: &mut [[f32; 64]; 3],
    sign: f32,
    weights: Option<(&[f32], usize)>,
) {
    debug_assert!(x0 >= tx && x1 <= tx + 8 && x0 < x1);
    debug_assert!(y0 >= ty && y1 <= ty + 8 && y0 < y1);
    let local_x0 = x0 - tx;
    let local_x1 = x1 - tx;
    let local_y = y0 - ty..y1 - ty;
    let amp = f32x4_splat(sample.amp * sign);
    let inv_sigma = f32x4_splat(sample.inv_sigma);
    let colors = sample.color.map(|color| {
        f32x4_splat(if weights.is_some() {
            color * sign
        } else {
            color
        })
    });
    let [rx, ry, rb] = pixels.each_mut().map(|plane| plane.as_chunks_mut::<8>().0);
    let offsets = i32x4(0, 1, 2, 3);
    // Wide windows use two disjoint halves. Narrow ones need just one vector.
    let wide = local_x1 - local_x0 > 4;
    for half in 0..if wide { 2 } else { 1 } {
        let col = if wide { half * 4 } else { local_x0.min(4) };
        let columns = i32x4_add(i32x4_splat(col as i32), offsets);
        let dx = dx_lanes((tx + col) as i32, sample.position.x);
        let dx_squared = f32x4_mul(dx, dx);
        let active = v128_and(
            i32x4_ge(columns, i32x4_splat(local_x0 as i32)),
            i32x4_lt(columns, i32x4_splat(local_x1 as i32)),
        );
        let clipped = col < local_x0 || col + 4 > local_x1;
        for (((rx, ry), rb), y) in rx[local_y.clone()]
            .iter_mut()
            .zip(&mut ry[local_y.clone()])
            .zip(&mut rb[local_y.clone()])
            .zip(y0..)
        {
            let weights = if let Some((data, stride)) = weights {
                let row = &data[(y - y0) * stride + col..][..4];
                // SAFETY: the cache includes padding for masked columns.
                unsafe { v128_load(row.as_ptr().cast()) }
            } else {
                let dy = y as f32 - sample.position.y;
                blob_weights(dx_squared, dy * dy, inv_sigma, amp)
            };
            for (row, color) in [rx, ry, rb].into_iter().zip(colors) {
                let block = row[col..].first_chunk_mut::<4>().unwrap();
                // SAFETY: the block contains four readable and writable pixels.
                unsafe {
                    let ptr = block.as_mut_ptr().cast();
                    let original = v128_load(ptr);
                    let drawn = f32x4_add(original, f32x4_mul(color, weights));
                    let out = if clipped {
                        v128_bitselect(drawn, original, active)
                    } else {
                        drawn
                    };
                    v128_store(ptr, out);
                }
            }
        }
    }
}

#[inline]
fn load_pair(v: &[f64; 2]) -> v128 {
    // SAFETY: each pair holds a full vector.
    unsafe { v128_load(v.as_ptr().cast()) }
}

#[inline]
pub(crate) fn add_scaled_f64_wasm(dst: &mut [f64], src: &[f64], scale: f64) {
    let (blocks, out) = dst.as_chunks_mut::<2>();
    let (inputs, tail) = src.as_chunks::<2>();
    for (y, x) in blocks.iter_mut().zip(inputs) {
        let sum = f64x2_add(load_pair(y), f64x2_mul(f64x2_splat(scale), load_pair(x)));
        // SAFETY: y holds a full vector.
        unsafe { v128_store(y.as_mut_ptr().cast(), sum) };
    }
    if let ([y], [x]) = (out, tail) {
        *y += scale * x;
    }
}

// Vectorize independent products, then reduce in coefficient order. A horizontal
// reduction or relaxed multiply-add would change WASM fitting decisions.
pub(crate) fn sub_dot_wasm(mut acc: f64, left: &[f64], right: &[f64]) -> f64 {
    let (left, l) = left.as_chunks::<2>();
    let (right, r) = right.as_chunks::<2>();
    for (a, b) in left.iter().zip(right) {
        let products = f64x2_mul(load_pair(a), load_pair(b));
        acc -= f64x2_extract_lane::<0>(products);
        acc -= f64x2_extract_lane::<1>(products);
    }
    if let ([a], [b]) = (l, r) {
        acc -= a * b;
    }
    acc
}

pub(crate) fn fit_score_wasm(ata: &FitMatrix, rhs: &[f64], sol: &[f64]) -> (f64, f64) {
    let (pairs, tail) = sol.as_chunks::<2>();
    let (mut lin, mut quad) = (0.0, 0.0);
    for ((&value, &rhs), row) in sol.iter().zip(rhs).zip(ata) {
        lin += value * rhs;
        let (coeffs, rem) = row[..sol.len()].as_chunks::<2>();
        for (a, b) in coeffs.iter().zip(pairs) {
            let scaled = f64x2_mul(f64x2_splat(value), load_pair(a));
            let products = f64x2_mul(scaled, load_pair(b));
            quad += f64x2_extract_lane::<0>(products);
            quad += f64x2_extract_lane::<1>(products);
        }
        if let ([a], [b]) = (rem, tail) {
            quad += value * a * b;
        }
    }
    (lin, quad)
}

#[inline]
pub(crate) fn update_fit_tile_wasm<const M: usize>(
    output: &mut FitRows<M>,
    column: usize,
    rows: &FitRows<4>,
    scales: &[[f64; M]; 4],
) {
    // SIMD128 has two doubles per register. Each chunk holds both halves.
    // Keep the scalar path's separate multiply and add rounding.
    let load = |v: &[f64; 4]| {
        [
            load_pair(v.first_chunk().unwrap()),
            load_pair(v.last_chunk().unwrap()),
        ]
    };
    let mut sums = output
        .each_ref()
        .map(|line| load(&line.as_chunks::<4>().0[column]));
    for (row, factors) in rows.iter().zip(scales) {
        let [lo, hi] = load(&row.as_chunks::<4>().0[column]);
        for ([a, b], &f) in sums.iter_mut().zip(factors) {
            let scale = f64x2_splat(f);
            *a = f64x2_add(*a, f64x2_mul(scale, lo));
            *b = f64x2_add(*b, f64x2_mul(scale, hi));
        }
    }
    for (line, [lo, hi]) in output.iter_mut().zip(sums) {
        let ptr = line.as_chunks_mut::<4>().0[column].as_mut_ptr();
        // SAFETY: each chunk contains two writable pairs.
        unsafe {
            v128_store(ptr.cast(), lo);
            v128_store(ptr.add(2).cast(), hi);
        }
    }
}
