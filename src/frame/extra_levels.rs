/*
 * // Copyright (c) Radzivon Bartoshyk 11/2026. All rights reserved.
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

//! Lossy palette of an extra channel: the fewest sample levels whose squared
//! error stays within a budget, coded losslessly through the Palette path.
//!
//! The levels are an exact 1-D optimal quantization: contiguous cells over
//! the sorted distinct values, each reconstructed at its rounded weighted
//! mean, with a min-error dynamic program per level count. The error is
//! weighted per sample ([`error_weights`]): levels show as contours on smooth
//! partial ramps, where a squeeze barely errs, so error there counts more.
//! Zero is never merged and no other value reconstructs to zero, so the
//! invisible-pixel set (which the color coding reads) is unchanged; a black
//! plate (`keep_full`) keeps its no-ink value the same way.

use crate::encode_image::AlphaPlane;
use std::ops::{Add, Div, Mul, Sub};

/// Most distinct nonzero values the exhaustive program runs over
/// (O(values² · levels)); deeper planes take the divide-and-conquer one
/// (O(values · log values · levels)).
const MAX_VALUES: usize = 256;

/// Most nonzero levels of a deep plane: its palette holds 256 entries.
const MAX_DEEP_LEVELS: usize = 255;

/// Extra weight of the squared error on smooth partial samples.
const SMOOTH_WEIGHT: u8 = 4;
/// Largest neighbor difference of a smooth sample, in 8-bit units.
const SMOOTH_STEP: i32 = 16;

/// Per-sample weight of the squared error: `1 + SMOOTH_WEIGHT` on partial
/// samples (neither zero nor full) whose vertical and horizontal central
/// differences are both at most `SMOOTH_STEP`, 1 elsewhere.
pub(crate) fn error_weights(plane: &AlphaPlane, xsize: usize, ysize: usize) -> Vec<u8> {
    let max = (1i32 << plane.bits()) - 1;
    let step = SMOOTH_STEP * max / 255;
    let at = |x: usize, y: usize| plane.get_i32(y * xsize + x);
    let mut weights = vec![1; xsize * ysize];
    for y in 0..ysize {
        let (up, down) = (y.saturating_sub(1), (y + 1).min(ysize - 1));
        for x in 0..xsize {
            let v = at(x, y);
            if v == 0 || v == max {
                continue;
            }
            let (left, right) = (x.saturating_sub(1), (x + 1).min(xsize - 1));
            let dv = (at(x, up) - at(x, down)).abs();
            let dh = (at(left, y) - at(right, y)).abs();
            if dv.max(dh) <= step {
                weights[y * xsize + x] += SMOOTH_WEIGHT;
            }
        }
    }
    weights
}

/// Allow half the squeeze's weighted squared error on an integer plane
/// after the decoder's clamp.
pub(crate) fn squeeze_budget(plane: &AlphaPlane, samples: &[i32], weights: &[u8]) -> u128 {
    fn squared_error<T: Copy + Into<i32>>(
        source: &[T],
        samples: &[i32],
        weights: &[u8],
        max: i32,
    ) -> u128 {
        let len = samples.len().min(weights.len());
        source[..len]
            .iter()
            .zip(samples)
            .zip(weights)
            .map(|((&s, &v), &w)| {
                let e = i64::from(v.clamp(0, max) - s.into());
                u128::from((e * e) as u64 * u64::from(w))
            })
            .sum()
    }

    let error = match plane {
        AlphaPlane::U8(data) => squared_error(data, samples, weights, 255),
        AlphaPlane::U16 { data, bits } => squared_error(data, samples, weights, (1i32 << bits) - 1),
        AlphaPlane::F32(_) => unreachable!("float extra channels are not squeezed"),
    };
    // Palette errors are integers, so rounding the budget down keeps the same cutoff.
    error / 2
}

/// Side of the blocks `low_pass_error` averages over.
const LOW_PASS_BLOCK: usize = 8;

/// Mean squared error of the `LOW_PASS_BLOCK`-pixel block means of
/// `samples` (clamped like the decoder's) against the plane's, in squared
/// 8-bit units. Unlike the per-sample error it sees a shifted local mean:
/// the bands a few levels leave on a noisy gradient.
pub(crate) fn low_pass_error(
    plane: &AlphaPlane,
    samples: impl Fn(usize) -> i32,
    xsize: usize,
    ysize: usize,
) -> f64 {
    let max = (1i32 << plane.bits()) - 1;
    let unit = 255.0 / f64::from(max);
    let (mut total, mut blocks) = (0.0f64, 0usize);
    for by in (0..ysize).step_by(LOW_PASS_BLOCK) {
        for bx in (0..xsize).step_by(LOW_PASS_BLOCK) {
            let (mut sum, mut n) = (0i64, 0i64);
            for y in by..(by + LOW_PASS_BLOCK).min(ysize) {
                for x in bx..(bx + LOW_PASS_BLOCK).min(xsize) {
                    let i = y * xsize + x;
                    sum += i64::from(samples(i).clamp(0, max) - plane.get_i32(i));
                    n += 1;
                }
            }
            let mean = sum as f64 / n as f64 * unit;
            total += mean * mean;
            blocks += 1;
        }
    }
    total / blocks.max(1) as f64
}

/// The low-pass guard of [`fewest_levels`]: the plane's dimensions and the
/// squeeze's own `low_pass_error`.
#[derive(Clone, Copy)]
pub(crate) struct LowPass {
    pub(crate) xsize: usize,
    pub(crate) ysize: usize,
    pub(crate) squeeze: f64,
}

/// Largest `low_pass_error` of the levels as a multiple of the squeeze's.
/// A noisy glow (225 values, neighbors 28 apart on average) met the
/// per-sample budget with 6-10 levels at 11-16 times the squeeze's low-pass
/// error and showed as rings; under the limit it keeps the squeeze. Of 207
/// other encodes four take one to three more levels.
const LOW_PASS_RATIO: f64 = 2.0;
/// A `low_pass_error` the levels may always reach: half an 8-bit step RMS.
const LOW_PASS_FLOOR: f64 = 0.25;

impl LowPass {
    fn limit(&self) -> f64 {
        (LOW_PASS_RATIO * self.squeeze).max(LOW_PASS_FLOOR)
    }
}

trait Accumulator:
    Copy
    + From<u64>
    + Ord
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    const MAX: Self;
    fn as_level(self) -> u32;
}

impl Accumulator for u64 {
    const MAX: Self = u64::MAX;

    fn as_level(self) -> u32 {
        self as u32
    }
}

impl Accumulator for u128 {
    const MAX: Self = u128::MAX;

    fn as_level(self) -> u32 {
        self as u32
    }
}

/// Running sums over the sorted distinct values: weight, Σwv, Σwv².
struct Sums<T> {
    n: Vec<T>,
    s1: Vec<T>,
    s2: Vec<T>,
    /// The levels' grid: the greatest common divisor of the values.
    step: T,
}

impl<T: Accumulator> Sums<T> {
    fn new(vals: &[u32], counts: &[u64]) -> Self {
        let zero = T::from(0);
        let mut n = vec![zero; vals.len() + 1];
        let mut s1 = n.clone();
        let mut s2 = n.clone();

        let (mut count, mut sum, mut sum_sq) = (zero, zero, zero);

        let outputs = n.iter_mut().zip(&mut s1).zip(&mut s2).skip(1);

        for (((n, s1), s2), (&v, &c)) in outputs.zip(vals.iter().zip(counts)) {
            let v = T::from(u64::from(v));
            let c = T::from(c);
            let weighted = c * v;

            count = count + c;
            sum = sum + weighted;
            sum_sq = sum_sq + weighted * v;

            *n = count;
            *s1 = sum;
            *s2 = sum_sq;
        }
        let step = T::from(u64::from(vals.iter().fold(0, |g, &v| gcd(g, v))));
        Self { n, s1, s2, step }
    }

    /// The level of cell `i..=j` and its squared error.
    #[inline]
    fn cell(&self, i: usize, j: usize) -> (u32, T) {
        let n = self.n[j + 1] - self.n[i];
        let s1 = self.s1[j + 1] - self.s1[i];
        let s2 = self.s2[j + 1] - self.s2[i];
        let two = T::from(2);
        let divisor = n * self.step;
        let r = (s1 + divisor / two) / divisor * self.step;
        let error = s2 + r * r * n - two * r * s1;
        (r.as_level(), error)
    }
}

/// One more cell for ends `lo..=hi` of a deep plane: the least error of
/// `vals[..=j]` with the last cell starting in `first..=last` (its earliest
/// start is `k`, one value per earlier cell), recursing on the middle end's
/// best start.
#[allow(clippy::too_many_arguments)]
fn split_points<T: Accumulator>(
    sums: &Sums<T>,
    cost: &[T],
    k: usize,
    lo: usize,
    hi: usize,
    first: usize,
    last: usize,
    next: &mut [T],
    start: &mut [u16],
) {
    let j = (lo + hi) / 2;
    let mut best = (T::MAX, first);
    for i in first.max(k)..=last.min(j) {
        let c = cost[i - 1] + sums.cell(i, j).1;
        if c < best.0 {
            best = (c, i);
        }
    }
    (next[j], start[j]) = (best.0, best.1 as u16);
    if lo < j {
        split_points(sums, cost, k, lo, j - 1, first, best.1, next, start);
    }
    if j < hi {
        split_points(sums, cost, k, j + 1, hi, best.1, last, next, start);
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The plane with the fewest levels whose squared error, weighted by
/// `weights`, is at most `budget`, or None when the plane is not integer,
/// needs every one of its values, or (deep planes) more than
/// `MAX_DEEP_LEVELS` levels. The levels stay on the values' own grid (their
/// greatest common divisor), so a plane scaled onto a wider lattice keeps a
/// divisible palette.
pub(crate) fn fewest_levels(
    plane: &AlphaPlane,
    weights: &[u8],
    budget: u128,
    keep_full: bool,
    low_pass: Option<LowPass>,
) -> Option<AlphaPlane> {
    let max = match plane {
        AlphaPlane::U8(_) => 255u32,
        AlphaPlane::U16 { bits, .. } => (1u32 << bits) - 1,
        AlphaPlane::F32(_) => return None,
    };
    let mut hist = vec![0u64; max as usize + 1];
    for (i, &w) in weights.iter().enumerate().take(plane.len()) {
        hist[plane.get_i32(i) as usize] += u64::from(w);
    }
    // Zero never merges (alpha: the invisible set); with `keep_full`
    // neither does the full value (K: no ink). A cell of the other values
    // reconstructs strictly inside them, so no level lands on either.
    let top = if keep_full { max - 1 } else { max };
    let (vals, counts): (Vec<u32>, Vec<u64>) = (1..=top)
        .filter(|&v| hist[v as usize] > 0)
        .map(|v| (v, hist[v as usize]))
        .unzip();
    if vals.len() < 2 || vals.len() > usize::from(u16::MAX) {
        return None;
    }
    // At weight five, the image dimension limit keeps the total below 2^63.
    let total_weight: u64 = counts.iter().sum();
    // Bound the cell-error formula's terms and intermediate sum by
    // 2 * total_weight * top² before selecting the accumulator width.
    let accept = |lut: &[u32]| {
        low_pass.is_none_or(|lp| {
            low_pass_error(
                plane,
                |i| lut[plane.get_i32(i) as usize] as i32,
                lp.xsize,
                lp.ysize,
            ) <= lp.limit()
        })
    };
    let lut = if total_weight <= u64::MAX / (2 * u64::from(top).pow(2)) {
        let budget = budget.min(u128::from(u64::MAX)) as u64;
        level_lut(&vals, &counts, budget, max, accept)?
    } else {
        level_lut(&vals, &counts, budget, max, accept)?
    };
    Some(match plane {
        AlphaPlane::U8(data) => {
            AlphaPlane::U8(data.iter().map(|&v| lut[v as usize] as u8).collect())
        }
        AlphaPlane::U16 { data, bits } => AlphaPlane::U16 {
            data: data.iter().map(|&v| lut[v as usize] as u16).collect(),
            bits: *bits,
        },
        AlphaPlane::F32(_) => unreachable!(),
    })
}

fn level_lut<T: Accumulator>(
    vals: &[u32],
    counts: &[u64],
    budget: T,
    max: u32,
    accept: impl Fn(&[u32]) -> bool,
) -> Option<Vec<u32>> {
    let m = vals.len();
    let deep = m > MAX_VALUES;
    let sums = Sums::new(vals, counts);
    // cost[j]: least error of vals[..=j] in the current number of cells;
    // starts[k][j]: first value of the last cell in that partition.
    let mut cost: Vec<T> = (0..m).map(|j| sums.cell(0, j).1).collect();
    let mut starts: Vec<Vec<u16>> = vec![vec![0; m]];
    loop {
        if cost[m - 1] <= budget {
            let lut = lut_of(vals, &sums, &starts, max);
            if accept(&lut) {
                return Some(lut);
            }
        }
        if starts.len() + 1 >= m || (deep && starts.len() >= MAX_DEEP_LEVELS) {
            return None;
        }
        let k = starts.len();
        let mut next = vec![T::MAX; m];
        let mut start = vec![0u16; m];
        if deep {
            split_points(&sums, &cost, k, k, m - 1, k, m - 1, &mut next, &mut start);
        } else {
            for j in k..m {
                for i in k..=j {
                    let c = cost[i - 1] + sums.cell(i, j).1;
                    if c < next[j] {
                        next[j] = c;
                        start[j] = i as u16;
                    }
                }
            }
        }
        cost = next;
        starts.push(start);
    }
}

/// The value-to-level table of the partition `starts` describes.
fn lut_of<T: Accumulator>(vals: &[u32], sums: &Sums<T>, starts: &[Vec<u16>], max: u32) -> Vec<u32> {
    let m = vals.len();
    let mut lut: Vec<u32> = (0..=max).collect();
    let mut j = m - 1;
    for k in (0..starts.len()).rev() {
        let i = starts[k][j] as usize;
        let level = sums.cell(i, j).0;
        for v in &mut lut[vals[i] as usize..=vals[j] as usize] {
            *v = level;
        }
        if i == 0 {
            break;
        }
        j = i - 1;
    }
    lut
}

/// Contexts of the index price in [`predictable_levels`]: the clamped
/// gradient of the source neighbors in `PRICE_BINS` ranges, doubled by
/// whether north and west differ by more than `PRICE_EDGE` 8-bit steps.
const PRICE_BINS: usize = 32;
const PRICE_CONTEXTS: usize = 2 * PRICE_BINS;
const PRICE_EDGE: i32 = 8;
/// Bits charged for a palette entry.
const PRICE_ENTRY_BITS: f64 = 10.0;
/// Multiplier steps of the search for the cheapest admissible levels.
const PRICE_STEPS: usize = 14;
/// Value ranges a plane of more than this many values is cut into before
/// the program runs (the incumbent's own cuts are kept on top).
const PRICE_ATOMS: usize = 256;

/// Levels of an integer plane that should code smaller than `incumbent`
/// ([`fewest_levels`]' answer) without being worse: more levels can cost
/// fewer bytes when their indices follow the neighbors better. Each
/// contiguous cell of values is priced by the entropy of landing in it given
/// the source neighbors' context; a program over cells minimises weighted
/// error plus a multiple of that price, and the multiple is searched for the
/// cheapest levels whose weighted error and [`low_pass_error`] are both at
/// most the incumbent's. None when nothing but the incumbent qualifies. The
/// caller still codes both and keeps the smaller.
///
/// A plane of more than `PRICE_ATOMS` values cuts only between
/// `PRICE_ATOMS` equal value ranges and where the incumbent does.
///
/// Without the two caps (only the squeeze budget and the guard's limit) 4
/// of 24 changed 8-bit encodes lost 0.5-3.2 SSIMULACRA2 points on
/// composites; with them none of 8 at Slow did, for 0.44 % of the bytes of
/// 207 encodes.
pub(crate) fn predictable_levels(
    plane: &AlphaPlane,
    weights: &[u8],
    keep_full: bool,
    low_pass: LowPass,
    incumbent: &AlphaPlane,
) -> Option<AlphaPlane> {
    let max = match (plane, incumbent) {
        (AlphaPlane::U8(_), AlphaPlane::U8(_)) => 255i32,
        (AlphaPlane::U16 { bits, .. }, AlphaPlane::U16 { bits: other, .. }) if bits == other => {
            (1i32 << bits) - 1
        }
        _ => return None,
    };
    let (xsize, len) = (low_pass.xsize, plane.len());
    if incumbent.len() != len || weights.len() < len {
        return None;
    }
    let coded = |v: i32| v != 0 && !(keep_full && v == max);
    // The incumbent's level of every value, its weighted error and the
    // weight of every coded value.
    let mut hist = vec![0u64; max as usize + 1];
    let mut level_of = vec![0i32; max as usize + 1];
    let mut error_cap = 0u128;
    for (i, &w) in weights.iter().enumerate().take(len) {
        let (v, level) = (plane.get_i32(i), incumbent.get_i32(i));
        let e = i64::from(v) - i64::from(level);
        error_cap += (e * e) as u128 * u128::from(w);
        if coded(v) {
            hist[v as usize] += u64::from(w);
            level_of[v as usize] = level;
        }
    }
    let low_pass_cap = low_pass.limit().min(low_pass_error(
        plane,
        |i| incumbent.get_i32(i),
        xsize,
        low_pass.ysize,
    ));
    let (vals, counts): (Vec<u32>, Vec<u64>) = (1..=max as u32)
        .filter(|&v| hist[v as usize] > 0)
        .map(|v| (v, hist[v as usize]))
        .unzip();
    if vals.len() < 3 {
        return None;
    }
    // Atoms: runs of values the program never cuts. Every value is one
    // unless the plane has more than `PRICE_ATOMS` of them.
    let fine = vals.len() <= PRICE_ATOMS;
    let range = |v: u32| v as usize * PRICE_ATOMS / (max as usize + 1);
    let mut atoms: Vec<(usize, usize)> = Vec::new();
    let mut atom_of = vec![0u16; max as usize + 1];
    for (k, &v) in vals.iter().enumerate() {
        let cut = k == 0
            || fine
            || range(vals[k - 1]) != range(v)
            || level_of[vals[k - 1] as usize] != level_of[v as usize];
        if cut {
            atoms.push((k, k));
        }
        atoms.last_mut().expect("the first value opens an atom").1 = k;
        atom_of[v as usize] = (atoms.len() - 1) as u16;
    }
    let m = atoms.len();
    if m < 3 {
        return None;
    }
    let edge = PRICE_EDGE * max / 255;
    let mut contexts = vec![[0u32; PRICE_CONTEXTS]; m];
    for i in 0..len {
        let v = plane.get_i32(i);
        if !coded(v) {
            continue;
        }
        let left = if i % xsize > 0 {
            plane.get_i32(i - 1)
        } else {
            0
        };
        let up = if i >= xsize {
            plane.get_i32(i - xsize)
        } else {
            left
        };
        let corner = if i >= xsize && i % xsize > 0 {
            plane.get_i32(i - 1 - xsize)
        } else {
            up
        };
        let gradient = (left + up - corner).clamp(left.min(up), left.max(up));
        let context = gradient as usize * PRICE_BINS / (max as usize + 1)
            + PRICE_BINS * usize::from((left - up).abs() > edge);
        contexts[atom_of[v as usize] as usize][context] += 1;
    }
    // errors[j * m + i], prices[j * m + i]: the cell of atoms i..=j. The
    // price is the entropy of its indices given the context, less a term
    // every partition shares.
    let sums = Sums::<u128>::new(&vals, &counts);
    let n_log_n = |n: u32| {
        if n <= 1 {
            0.0
        } else {
            f64::from(n) * f64::from(n).log2()
        }
    };
    let mut errors = vec![0u128; m * m];
    let mut prices = vec![0f64; m * m];
    for j in 0..m {
        let mut cell = [0u32; PRICE_CONTEXTS];
        let mut price = PRICE_ENTRY_BITS;
        for i in (0..=j).rev() {
            for (total, &n) in cell.iter_mut().zip(&contexts[i]) {
                if n != 0 {
                    price += n_log_n(*total) - n_log_n(*total + n);
                    *total += n;
                }
            }
            prices[j * m + i] = price;
            errors[j * m + i] = sums.cell(atoms[i].0, atoms[j].1).1;
        }
    }
    let lut_of_cuts = |cuts: &[usize]| {
        // cuts: first atom of every cell, last cell first.
        let mut lut: Vec<u32> = (0..=max as u32).collect();
        let mut end = m;
        for &start in cuts {
            let (first, last) = (atoms[start].0, atoms[end - 1].1);
            let level = sums.cell(first, last).0;
            lut[vals[first] as usize..=vals[last] as usize].fill(level);
            end = start;
        }
        lut
    };
    let (mut lo, mut hi) = (0f64, f64::INFINITY);
    let mut lambda = (error_cap as f64 / counts.iter().sum::<u64>() as f64).max(f64::MIN_POSITIVE);
    let mut best: Option<(Vec<usize>, f64)> = None;
    let mut seen: Vec<(Vec<usize>, bool)> = Vec::new();
    let mut cost = vec![0f64; m + 1];
    let mut back = vec![0usize; m + 1];
    for _ in 0..PRICE_STEPS {
        for j in 0..m {
            let (mut least, mut parent) = (f64::INFINITY, 0);
            for i in 0..=j {
                let c = cost[i] + errors[j * m + i] as f64 + lambda * prices[j * m + i];
                if c < least {
                    (least, parent) = (c, i);
                }
            }
            cost[j + 1] = least;
            back[j + 1] = parent;
        }
        let mut cuts = Vec::new();
        let (mut error, mut price) = (0u128, 0f64);
        let mut j = m;
        while j > 0 {
            let i = back[j];
            error += errors[(j - 1) * m + i];
            price += prices[(j - 1) * m + i];
            cuts.push(i);
            j = i;
        }
        let admissible = error <= error_cap
            && match seen.iter().find(|(known, _)| *known == cuts) {
                Some(&(_, ok)) => ok,
                None => {
                    let lut = lut_of_cuts(&cuts);
                    let ok = low_pass_error(
                        plane,
                        |i| lut[plane.get_i32(i) as usize] as i32,
                        xsize,
                        low_pass.ysize,
                    ) <= low_pass_cap;
                    seen.push((cuts.clone(), ok));
                    ok
                }
            };
        if admissible {
            if best.as_ref().is_none_or(|(_, least)| price < *least) {
                best = Some((cuts, price));
            }
            lo = lambda;
        } else {
            hi = lambda;
        }
        lambda = if hi.is_infinite() {
            4.0 * lo
        } else {
            0.5 * (lo + hi)
        };
    }
    let lut = lut_of_cuts(&best?.0);
    let levels = match plane {
        AlphaPlane::U8(data) => {
            AlphaPlane::U8(data.iter().map(|&v| lut[v as usize] as u8).collect())
        }
        AlphaPlane::U16 { data, bits } => AlphaPlane::U16 {
            data: data.iter().map(|&v| lut[v as usize] as u16).collect(),
            bits: *bits,
        },
        AlphaPlane::F32(_) => unreachable!("float planes return early"),
    };
    let same = |other: &AlphaPlane| (0..len).all(|i| levels.get_i32(i) == other.get_i32(i));
    (!same(incumbent) && !same(plane)).then_some(levels)
}

// Alternate coding of 8-bit lossy alpha. A zero residual is likely when
// adjacent samples use the same index or when Select predicts the index.
mod spatial {
    use super::{AlphaPlane, LowPass, PRICE_ENTRY_BITS, PRICE_STEPS, Sums, low_pass_error};

    #[derive(Clone, Copy, Default)]
    struct Cell {
        error: u64,
        level: u8,
        price: [f64; 2],
    }

    /// Build the two prices of every contiguous interval of nonzero values.
    /// Index zero in a rank context is reserved for transparent samples.
    fn cells(
        src: &[u8],
        width: usize,
        vals: &[usize],
        rank: &[usize; 256],
        hist: &[u64; 256],
        colors: usize,
    ) -> Vec<Cell> {
        let m = vals.len();
        let mut slot = [0; 256];
        for (i, &v) in vals.iter().enumerate() {
            slot[v] = i;
        }
        let mut contexts = vec![vec![0u32; 2 * (colors + 1)]; m];
        let mut pairs = vec![[0u32; 2]; m * m];
        for (i, &v) in src.iter().enumerate() {
            if v == 0 {
                continue;
            }
            let l = if i % width > 0 { src[i - 1] } else { 0 };
            let u = if i >= width { src[i - width] } else { l };
            let b = if i >= width && i % width > 0 {
                src[i - 1 - width]
            } else {
                u
            };
            let (x, y, z) = (rank[l as usize], rank[u as usize], rank[b as usize]);
            let pred = (x + y).saturating_sub(z).clamp(x.min(y), x.max(y));
            contexts[slot[v as usize]][2 * pred + usize::from(x != y)] += 1;
            let mut record = |other: u8, kind: usize| {
                if other != 0 && v != other {
                    let hi = slot[v.max(other) as usize];
                    let lo = slot[v.min(other) as usize];
                    pairs[hi * m + lo][kind] += 1;
                }
            };
            record(l, 0);
            if i >= width {
                record(u, 0);
            }
            record(if l.abs_diff(b) > u.abs_diff(b) { l } else { u }, 1);
        }
        let sums = Sums::<u64>::new(
            &vals.iter().map(|&v| v as u32).collect::<Vec<_>>(),
            &vals.iter().map(|&v| hist[v]).collect::<Vec<_>>(),
        );
        let nlogn = |n: u32| {
            if n < 2 {
                0.0
            } else {
                f64::from(n) * f64::from(n).log2()
            }
        };
        let mut out = vec![Cell::default(); m * m];
        let mut totals = vec![0u32; 2 * (colors + 1)];
        for j in 0..m {
            totals.fill(0);
            let mut conditional = PRICE_ENTRY_BITS;
            let mut row = [0u32; 2];
            for i in (0..=j).rev() {
                let t = j * m + i;
                for (total, &n) in totals.iter_mut().zip(&contexts[i]) {
                    if n != 0 {
                        conditional += nlogn(*total) - nlogn(*total + n);
                        *total += n;
                    }
                }
                // The triangle i..=j is the triangle i..j plus the pairs
                // with larger endpoint j and smaller endpoint at least i.
                for (k, count) in row.iter_mut().enumerate() {
                    *count += pairs[t][k];
                    pairs[t][k] = *count + if i < j { pairs[t - m][k] } else { 0 };
                }
                let (level, error) = sums.cell(i, j);
                out[t] = Cell {
                    level: level as u8,
                    error,
                    price: [
                        conditional - f64::from(pairs[t][0]),
                        PRICE_ENTRY_BITS - 4.0 * f64::from(pairs[t][1]),
                    ],
                };
            }
        }
        out
    }

    /// The real writer breaks ties between the proposals. The second price
    /// is only tried against Squeeze. A palette already has a spatial model.
    pub(crate) fn alternatives(
        plane: &AlphaPlane,
        weights: &[u8],
        budget: u128,
        lp: LowPass,
        first: &AlphaPlane,
        incumbent: Option<&AlphaPlane>,
        samples: &[i32],
    ) -> Vec<AlphaPlane> {
        let (AlphaPlane::U8(src), AlphaPlane::U8(anchor)) = (plane, incumbent.unwrap_or(first))
        else {
            return Vec::new();
        };
        // At most two pairs per pixel. This also bounds the moments in u64.
        if src.len() > u32::MAX as usize / 2
            || src.len() != anchor.len()
            || src.len() != weights.len()
            || (incumbent.is_none() && samples.len() != src.len())
        {
            return Vec::new();
        }
        let mut hist = [0u64; 256];
        let mut counts = [0u64; 256];
        let mut previous = [0u8; 256];
        let (mut sse, mut weighted, mut peak) = (0u64, 0u64, 0u8);
        for (i, &v) in src.iter().enumerate() {
            let old = if incumbent.is_some() {
                anchor[i]
            } else {
                samples[i].clamp(0, 255) as u8
            };
            let d = v.abs_diff(old);
            peak = peak.max(d);
            let e = u64::from(d).pow(2);
            sse += e;
            weighted += u64::from(weights[i]) * e;
            hist[v as usize] += u64::from(weights[i]);
            counts[v as usize] += 1;
            previous[v as usize] = anchor[i];
        }
        let vals: Vec<_> = (1..256).filter(|&i| hist[i] != 0).collect();
        let m = vals.len();
        let mut rank = [0; 256];
        let mut colors = 0;
        for (i, &v) in vals.iter().enumerate() {
            if i == 0 || previous[vals[i - 1]] != previous[v] {
                colors += 1;
            }
            rank[v] = colors;
        }
        if sse == 0 || !(4..=32).contains(&colors) {
            return Vec::new();
        }
        let cap = budget.min(u128::from(weighted)) as u64;
        let low = if incumbent.is_some() {
            low_pass_error(plane, |i| i32::from(anchor[i]), lp.xsize, lp.ysize)
        } else {
            lp.squeeze
        }
        .min(lp.limit());
        let cells = cells(src, lp.xsize, &vals, &rank, &hist, colors);
        let mut proposals = Vec::new();
        let mut seen = Vec::<([u8; 256], bool)>::new();
        let mut cost = vec![0.0; m + 1];
        let mut back = vec![0; m + 1];
        for arm in 0..if incumbent.is_some() { 1 } else { 2 } {
            let mut best = None;
            let mut best_price = f64::INFINITY;
            let (mut lo, mut hi) = (0.0, f64::INFINITY);
            let mut lambda = cap as f64 / hist[1..].iter().sum::<u64>() as f64;
            for _ in 0..PRICE_STEPS {
                for j in 0..m {
                    let (mut min, mut start) = (f64::INFINITY, 0);
                    for i in 0..=j {
                        let c = cells[j * m + i];
                        let v = cost[i] + c.error as f64 + lambda * c.price[arm];
                        if v < min {
                            (min, start) = (v, i);
                        }
                    }
                    cost[j + 1] = min;
                    back[j + 1] = start;
                }
                let (mut lut, mut j, mut n) = ([0u8; 256], m, 0);
                let (mut price, mut error) = (0.0, 0u64);
                while j > 0 {
                    let i = back[j];
                    let c = cells[(j - 1) * m + i];
                    for &v in &vals[i..j] {
                        lut[v] = c.level;
                    }
                    price += c.price[arm];
                    error += c.error;
                    n += 1;
                    j = i;
                }
                let mut raw = 0;
                let mut max = 0;
                for &v in &vals {
                    let d = (v as u8).abs_diff(lut[v]);
                    raw += counts[v] * u64::from(d).pow(2);
                    max = max.max(d);
                }
                let valid = error <= cap
                    && raw <= sse
                    && match seen.iter().find(|(q, _)| *q == lut) {
                        Some((_, ok)) => *ok,
                        None => {
                            let ok = low_pass_error(
                                plane,
                                |i| i32::from(lut[src[i] as usize]),
                                lp.xsize,
                                lp.ysize,
                            ) <= low;
                            seen.push((lut, ok));
                            ok
                        }
                    };
                if valid {
                    if price < best_price && n < m {
                        best_price = price;
                        best = Some((lut, raw, max));
                    }
                    lo = lambda;
                } else {
                    hi = lambda;
                }
                lambda = if hi.is_infinite() {
                    4.0 * lo
                } else {
                    0.5 * (lo + hi)
                };
            }
            if let Some((lut, raw, max)) = best
                && max <= peak
                && raw * 20 <= sse * if incumbent.is_some() { 16 } else { 19 }
                && !proposals.contains(&lut)
            {
                proposals.push(lut);
            }
        }
        proposals
            .into_iter()
            .map(|lut| AlphaPlane::U8(src.iter().map(|&v| lut[v as usize]).collect()))
            .collect()
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn cell_prices_match_direct_neighbor_counts() {
            let src = [1u8, 1, 5, 7, 5, 0, 1, 9, 9, 7, 1, 5];
            let vals = [1, 5, 7, 9];
            let mut rank = [0; 256];
            let mut hist = [0; 256];
            for &v in &src {
                hist[v as usize] += 1;
            }
            for (v, r) in [(1, 1), (5, 2), (7, 2), (9, 3)] {
                rank[v] = r;
            }
            let table = cells(&src, 4, &vals, &rank, &hist, 3);
            for i in 0..4 {
                for j in i..4 {
                    let inside = |v: u8| (vals[i]..=vals[j]).contains(&(v as usize));
                    let mut counts = [0u32; 8];
                    let mut pair = 0;
                    let mut select = 0;
                    for (k, &v) in src.iter().enumerate() {
                        if !inside(v) {
                            continue;
                        }
                        let l = if k % 4 > 0 { src[k - 1] } else { 0 };
                        let u = if k >= 4 { src[k - 4] } else { l };
                        let b = if k >= 4 && k % 4 > 0 { src[k - 5] } else { u };
                        let equal = |a| inside(a) && a != v;
                        pair += usize::from(equal(l)) + usize::from(k >= 4 && equal(u));
                        select +=
                            usize::from(equal(if l.abs_diff(b) > u.abs_diff(b) { l } else { u }));
                        let [x, y, z] = [l, u, b].map(|v| rank[v as usize] as i32);
                        let pred = (x + y - z).clamp(x.min(y), x.max(y));
                        counts[2 * pred as usize + usize::from(x != y)] += 1;
                    }
                    let sum: f64 = counts
                        .iter()
                        .filter(|&&n| n > 0)
                        .map(|&n| f64::from(n) * f64::from(n).log2())
                        .sum();
                    assert!(
                        (table[j * 4 + i].price[0] - (PRICE_ENTRY_BITS - sum - pair as f64)).abs()
                            < 1e-8
                    );
                    assert_eq!(
                        table[j * 4 + i].price[1],
                        PRICE_ENTRY_BITS - 4.0 * select as f64
                    );
                }
            }
        }

        #[test]
        fn spatial_proposals_preserve_zero_and_fit_the_error_caps() {
            let src = (0..17 * 19).map(|i| (i % 9) as u8).collect::<Vec<_>>();
            let sample: Vec<_> = src.iter().map(|&v| i32::from(v) + 6).collect();
            let plane = AlphaPlane::U8(src.clone());
            let weights = vec![1; src.len()];
            let budget = 18 * src.len() as u128;
            let lp = LowPass {
                xsize: 17,
                ysize: 19,
                squeeze: 36.0,
            };
            let trials = alternatives(&plane, &weights, budget, lp, &plane, None, &sample);
            assert!(!trials.is_empty());
            for t in trials {
                let AlphaPlane::U8(data) = t else {
                    unreachable!()
                };
                assert!(
                    data.iter()
                        .zip(&src)
                        .all(|(&a, &b)| (a == 0) == (b == 0) && a.abs_diff(b) <= 6)
                );
                let err: u128 = data
                    .iter()
                    .zip(&src)
                    .map(|(&a, &b)| u128::from(a.abs_diff(b)).pow(2))
                    .sum();
                assert!(err <= budget);
                assert!(low_pass_error(&plane, |i| i32::from(data[i]), 17, 19) <= lp.squeeze);
            }
            assert!(
                alternatives(&plane, &weights, budget, lp, &plane, Some(&plane), &sample)
                    .is_empty()
            );
        }
    }
}
pub(super) use spatial::alternatives as spatial_levels;

#[cfg(test)]
mod tests {
    use super::*;

    fn sse(a: &AlphaPlane, b: &AlphaPlane, weights: &[u8]) -> u128 {
        (0..a.len())
            .map(|i| {
                let difference = a.get_i32(i).abs_diff(b.get_i32(i));
                u128::from(weights[i]) * u128::from(difference).pow(2)
            })
            .sum()
    }

    fn levels(p: &AlphaPlane) -> usize {
        let mut v: Vec<i32> = (0..p.len()).map(|i| p.get_i32(i)).collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    }

    /// Exhaustive fewest-cells search over contiguous partitions.
    #[test]
    fn low_pass_guard_adds_levels_on_a_dithered_ramp() {
        // A ramp dithered by +-20: two levels meet a loose per-sample budget
        // but shift every block's mean.
        let (w, h) = (64usize, 64usize);
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                (40 + 2 * x + if (x + y) % 2 == 0 { 20 } else { 0 }) as u8
            })
            .collect();
        let plane = AlphaPlane::U8(data);
        let weights = vec![1u8; w * h];
        let budget = (w * h) as u128 * 40 * 40;
        let free = fewest_levels(&plane, &weights, budget, false, None).expect("levels");
        let guard = LowPass {
            xsize: w,
            ysize: h,
            squeeze: 0.0,
        };
        let kept = fewest_levels(&plane, &weights, budget, false, Some(guard)).expect("levels");
        assert!(levels(&kept) > levels(&free));
        let error = low_pass_error(&kept, |i| plane.get_i32(i), w, h);
        assert!(error <= LOW_PASS_FLOOR, "{error}");
    }

    /// A soft ramp with a hard-edged plateau, at `bits` per sample.
    fn priced_fixture(bits: u32) -> (AlphaPlane, usize, usize) {
        let (w, h) = (96usize, 64usize);
        let scale = ((1u32 << bits) - 1) / 255;
        let data: Vec<u16> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let v = if (24..72).contains(&x) && (16..48).contains(&y) {
                    200 + (x + y) % 3
                } else {
                    20 + 2 * x + y % 5
                };
                (v as u32 * scale) as u16
            })
            .collect();
        let plane = if bits == 8 {
            AlphaPlane::U8(data.iter().map(|&v| v as u8).collect())
        } else {
            AlphaPlane::U16 {
                data,
                bits: bits as u8,
            }
        };
        (plane, w, h)
    }

    #[test]
    fn predictable_levels_stay_within_the_incumbent() {
        for bits in [8u32, 10, 16] {
            let (plane, w, h) = priced_fixture(bits);
            let weights = error_weights(&plane, w, h);
            let scale = u128::from(((1u32 << bits) - 1) / 255);
            let budget = (w * h) as u128 * 36 * scale * scale;
            let guard = LowPass {
                xsize: w,
                ysize: h,
                squeeze: 1.0,
            };
            let incumbent =
                fewest_levels(&plane, &weights, budget, false, Some(guard)).expect("levels");
            let Some(priced) = predictable_levels(&plane, &weights, false, guard, &incumbent)
            else {
                continue;
            };
            assert!(sse(&plane, &priced, &weights) <= sse(&plane, &incumbent, &weights));
            let low = |q: &AlphaPlane| low_pass_error(&plane, |i| q.get_i32(i), w, h);
            assert!(low(&priced) <= low(&incumbent), "{bits} bits");
            // Zero and untouched samples keep their place.
            for i in 0..plane.len() {
                assert_eq!(plane.get_i32(i) == 0, priced.get_i32(i) == 0);
            }
        }
    }

    #[test]
    fn predictable_levels_refuse_mismatched_planes() {
        let (plane, w, h) = priced_fixture(8);
        let (deep, ..) = priced_fixture(16);
        let weights = vec![1u8; w * h];
        let guard = LowPass {
            xsize: w,
            ysize: h,
            squeeze: 1.0,
        };
        assert!(predictable_levels(&plane, &weights, false, guard, &deep).is_none());
    }

    fn brute(vals: &[u32], counts: &[u64], budget: u128) -> usize {
        let sums = Sums::<u128>::new(vals, counts);
        let m = vals.len();
        for k in 1..=m {
            // Cut masks with k - 1 cuts among m - 1 gaps.
            for mask in 0u32..(1 << (m - 1)) {
                if mask.count_ones() as usize != k - 1 {
                    continue;
                }
                let (mut i, mut err) = (0, 0);
                for j in 0..m {
                    if j == m - 1 || mask & (1 << j) != 0 {
                        err += sums.cell(i, j).1;
                        i = j + 1;
                    }
                }
                if err <= budget {
                    return k;
                }
            }
        }
        m
    }

    #[test]
    fn fewest_levels_matches_exhaustive_partitions_and_keeps_zero() {
        let mut seed = 0x2545f491u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..60 {
            let n = 400;
            let data: Vec<u8> = (0..n)
                .map(|_| match rnd() % 4 {
                    0 => 0,
                    1 => 255,
                    _ => (rnd() % 12 * 21 + 1) as u8,
                })
                .collect();
            let plane = AlphaPlane::U8(data.clone());
            let weights: Vec<u8> = (0..n).map(|_| 1 + (rnd() % 3) as u8).collect();
            let mut hist = [0u64; 256];
            for (&v, &w) in data.iter().zip(&weights) {
                hist[v as usize] += u64::from(w);
            }
            let (vals, counts): (Vec<u32>, Vec<u64>) = (1..256u32)
                .filter(|&v| hist[v as usize] > 0)
                .map(|v| (v, hist[v as usize]))
                .unzip();
            let budget = u128::from(rnd() % 40_000);
            let want = brute(&vals, &counts, budget);
            match fewest_levels(&plane, &weights, budget, false, None) {
                Some(q) => {
                    assert!(sse(&plane, &q, &weights) <= budget);
                    let zeros = data.iter().filter(|&&v| v == 0).count();
                    assert_eq!(zeros, (0..q.len()).filter(|&i| q.get_i32(i) == 0).count());
                    let zero_level = usize::from(zeros > 0);
                    assert_eq!(levels(&q), want + zero_level);
                }
                None => assert_eq!(want, vals.len()),
            }
        }
    }

    /// Fewest cells by the exhaustive program, at any number of values.
    fn exhaustive(vals: &[u32], counts: &[u64], budget: u128) -> usize {
        let sums = Sums::<u64>::new(vals, counts);
        let m = vals.len();
        let mut cost: Vec<u64> = (0..m).map(|j| sums.cell(0, j).1).collect();
        let mut k = 1;
        while u128::from(cost[m - 1]) > budget {
            let mut next = vec![u64::MAX; m];
            for j in k..m {
                for i in k..=j {
                    next[j] = next[j].min(cost[i - 1] + sums.cell(i, j).1);
                }
            }
            cost = next;
            k += 1;
        }
        k
    }

    #[test]
    fn deep_levels_match_the_exhaustive_program() {
        let mut seed = 0x9e3779b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for bits in [10, 16] {
            let max = (1u32 << bits) - 1;
            let n = 1200;
            // Mostly empty or full, antialiased edges in between.
            let data: Vec<u16> = (0..n)
                .map(|_| match rnd() % 4 {
                    0 => 0,
                    1 => max as u16,
                    _ => (rnd() % max + 1) as u16,
                })
                .collect();
            let plane = AlphaPlane::U16 {
                data: data.clone(),
                bits,
            };
            let weights: Vec<u8> = (0..n).map(|_| 1 + (rnd() % 3) as u8).collect();
            let mut hist = vec![0u64; max as usize + 1];
            for (&v, &w) in data.iter().zip(&weights) {
                hist[v as usize] += u64::from(w);
            }
            let (vals, counts): (Vec<u32>, Vec<u64>) = (1..=max)
                .filter(|&v| hist[v as usize] > 0)
                .map(|v| (v, hist[v as usize]))
                .unzip();
            assert!(vals.len() > MAX_VALUES, "a deep plane");
            let one_cell_error = Sums::<u128>::new(&vals, &counts).cell(0, vals.len() - 1).1;
            for divisor in [100, 10_000] {
                let budget = one_cell_error / divisor;
                let q = fewest_levels(&plane, &weights, budget, false, None).expect("quantized");
                assert!(sse(&plane, &q, &weights) <= budget);
                let zeros = data.iter().filter(|&&v| v == 0).count();
                assert_eq!(zeros, (0..q.len()).filter(|&i| q.get_i32(i) == 0).count());
                assert_eq!(levels(&q), exhaustive(&vals, &counts, budget) + 1);
            }
        }
    }

    #[test]
    fn cell_keeps_small_errors_with_large_moments() {
        let vals = [65532, 65533, 65534, 65535];
        let counts = [1 << 49, 1, 1, 1];
        let sums = Sums::<u128>::new(&vals, &counts);
        assert_eq!(sums.cell(0, 3), (65532, 14));
        assert_eq!(sums.cell(1, 3), (65534, 2));
        let lut = level_lut::<u128>(&vals, &counts, 2, 65535, |_| true).expect("quantized");
        assert_eq!(&lut[65532..], &[65532, 65534, 65534, 65534]);
    }

    #[test]
    fn squeeze_budget_clamps_samples_and_rounds_down() {
        let plane = AlphaPlane::U8(vec![0, 1, 255, 254]);
        assert_eq!(
            squeeze_budget(&plane, &[i32::MIN, 0, i32::MAX, 255], &[1, 5, 1, 2]),
            3
        );
        let plane = AlphaPlane::U16 {
            data: vec![0, 1, 65535, 65534],
            bits: 16,
        };
        assert_eq!(
            squeeze_budget(&plane, &[i32::MIN, 0, i32::MAX, 65535], &[1, 5, 1, 2]),
            3
        );
        let plane = AlphaPlane::U16 {
            data: vec![0, 65535],
            bits: 16,
        };
        assert_eq!(
            squeeze_budget(&plane, &[65535, 0], &[5, 5]),
            5 * 65535u128.pow(2)
        );
    }

    #[test]
    fn keep_full_preserves_the_no_ink_value_and_zero() {
        // A plate of near-full values around 255 and near-empty ones around 0.
        let data: Vec<u8> = (0..4096u32)
            .map(|i| match i % 8 {
                0 => 255,
                1 => 254,
                2 => 253,
                3 => 0,
                4 => 1,
                5 => 2,
                _ => 128 + (i % 3) as u8,
            })
            .collect();
        let plane = AlphaPlane::U8(data.clone());
        let weights = vec![1; data.len()];
        let loose =
            fewest_levels(&plane, &weights, 4096 * 4_000_000, false, None).expect("quantized");
        assert!((0..loose.len()).any(|i| data[i] == 255 && loose.get_i32(i) != 255));
        let kept =
            fewest_levels(&plane, &weights, 4096 * 4_000_000, true, None).expect("quantized");
        for i in 0..kept.len() {
            assert_eq!(kept.get_i32(i) == 255, data[i] == 255);
            assert_eq!(kept.get_i32(i) == 0, data[i] == 0);
        }
        assert!(levels(&kept) <= levels(&loose) + 1);
    }

    #[test]
    fn fewest_levels_stay_on_the_values_grid() {
        // 8-bit samples on the 16-bit lattice: every level a multiple of 257.
        let data: Vec<u16> = (0..4096).map(|i| (i % 200 + 1) as u16 * 257).collect();
        let plane = AlphaPlane::U16 { data, bits: 16 };
        let weights = vec![1; plane.len()];
        let q = fewest_levels(&plane, &weights, 4096 * 4_000_000, false, None).expect("quantized");
        assert!((0..q.len()).all(|i| q.get_i32(i) % 257 == 0 && q.get_i32(i) > 0));
        assert!(levels(&q) < 200);
    }

    #[test]
    fn fewest_levels_keeps_the_bit_depth_of_wide_planes() {
        let data: Vec<u16> = (0..4096).map(|i| (i % 64 * 16) as u16).collect();
        let plane = AlphaPlane::U16 { data, bits: 10 };
        let weights = vec![1; plane.len()];
        let q = fewest_levels(&plane, &weights, 4096 * 400, false, None).expect("quantized");
        assert!(matches!(q, AlphaPlane::U16 { bits: 10, .. }));
        assert!(levels(&q) < 64);
        assert!(sse(&plane, &q, &weights) <= 4096 * 400);
    }
}
