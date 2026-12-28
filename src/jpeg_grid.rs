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
//! The 8x8 grid a previous JPEG encode left in RGB samples.
//!
//! A crop that starts off that grid spreads each JPEG block over four of the
//! frame's blocks. [`detect_shift`] finds how many columns and rows are
//! missing before the first whole block, from 96 luma neighborhoods: at the
//! true origin most AC coefficients of an 8x8 DCT are within rounding of zero.

/// Neighborhoods across and down.
const ACROSS: usize = 12;
const DOWN: usize = 8;
/// Step between visited neighborhoods, in raster order.
const VISIT_STRIDE: usize = 37;
/// Visits before the early check, and what it asks of them: neighborhoods
/// with texture, and the mean lead of the best origin.
const EARLY_VISITS: usize = ACROSS * DOWN / 4;
const EARLY_MIN_NEIGHBORHOODS: u32 = 4;
const EARLY_MIN_LEAD: u32 = 2;
/// Smallest side that is sampled.
const MIN_SIDE: usize = 128;
/// A neighborhood with this many near-zero ACs at every origin is flat.
const FLAT_ZEROS: u32 = 55;
/// Fewest neighborhoods with texture.
const MIN_NEIGHBORHOODS: usize = 24;
/// Mean lead of the best origin over the second, in near-zero coefficients.
const MIN_LEAD: u32 = 5;
/// Tenth percentile of the low AC magnitudes on the grid: finer grids
/// (high-quality JPEG) leave too little to save.
const MIN_STEP: f32 = 5.0;

/// `t[x][k]`: sample `x`'s weight in coefficient `k` of an orthonormal
/// 8-point DCT, for the first four samples. Sample `7 - x` has the same
/// weight in the even coefficients and the opposite one in the odd.
fn basis() -> [[f32; 8]; 4] {
    std::array::from_fn(|x| {
        std::array::from_fn(|k| {
            let scale = if k == 0 { 1.0 / 8.0_f32.sqrt() } else { 0.5 };
            scale * (std::f32::consts::PI * ((2 * x + 1) * k) as f32 / 16.0).cos()
        })
    })
}

type Lane = [f32; 8];

/// 8-point DCTs of eight signals at once: `x[s][n]` is sample `s` of signal
/// `n`, the result's `[k][n]` its coefficient `k`. Sums and differences of
/// mirrored samples halve the multiplies, and every loop is one operation
/// on a lane.
#[inline(always)]
fn dct8_lanes(x: &[Lane; 8], t: &[[f32; 8]; 4]) -> [Lane; 8] {
    let mut even = [[0f32; 8]; 4];
    let mut odd = [[0f32; 8]; 4];
    for s in 0..4 {
        let (a, b) = (x[s], x[7 - s]);
        for n in 0..8 {
            even[s][n] = a[n] + b[n];
            odd[s][n] = a[n] - b[n];
        }
    }
    std::array::from_fn(|k| {
        let [h0, h1, h2, h3] = if k % 2 == 0 { even } else { odd };
        let (w0, w1, w2, w3) = (t[0][k], t[1][k], t[2][k], t[3][k]);
        let mut out = [0f32; 8];
        for n in 0..8 {
            out[n] = (h0[n] * w0 + h1[n] * w1) + (h2[n] * w2 + h3[n] * w3);
        }
        out
    })
}

type Patch = [[f32; 15]; 15];

fn luma_patch(rgb: &[u8], w: usize, left: usize, top: usize) -> Patch {
    let mut patch = [[0f32; 15]; 15];
    for (j, row) in patch.iter_mut().enumerate() {
        let pos = ((top + j) * w + left) * 3;
        for (l, p) in row.iter_mut().zip(rgb[pos..pos + 45].as_chunks::<3>().0) {
            let y = 19595 * p[0] as u32 + 38470 * p[1] as u32 + 7471 * p[2] as u32;
            *l = ((y + 32768) >> 16) as f32;
        }
    }
    patch
}

/// The eight samples from each of the first eight columns of `row`:
/// `[s][i]` is sample `s` of the run that starts at column `i`.
#[inline(always)]
fn runs(row: &[f32; 15]) -> [Lane; 8] {
    let mut runs = [[0f32; 8]; 8];
    for (s, run) in runs.iter_mut().enumerate() {
        run.copy_from_slice(&row[s..s + 8]);
    }
    runs
}

/// Near-zero AC coefficients of the block at each of the 64 origins
/// (`8 * row + column`).
fn near_zero_counts(patch: &Patch, t: &[[f32; 8]; 4]) -> [u32; 64] {
    // across[u][r][i]: horizontal frequency `u` of the run from column `i`
    // of row `r`. A lane holds one value per origin column, so neither
    // pass moves samples between layouts.
    let mut across = [[[0f32; 8]; 15]; 8];
    for (r, row) in patch.iter().enumerate() {
        let c = dct8_lanes(&runs(row), t);
        for (across, c) in across.iter_mut().zip(c) {
            across[r] = c;
        }
    }
    let mut z = [[0u32; 8]; 8];
    for (u, across) in across.iter().enumerate() {
        for (j, z) in z.iter_mut().enumerate() {
            let c = dct8_lanes(across[j..j + 8].try_into().unwrap(), t);
            for lane in &c {
                for n in 0..8 {
                    z[n] += u32::from(lane[n].abs() < 1.0);
                }
            }
            // The count above includes the DC.
            if u == 0 {
                for n in 0..8 {
                    z[n] -= u32::from(c[0][n].abs() < 1.0);
                }
            }
        }
    }
    let mut out = [0u32; 64];
    for (out, z) in out.as_chunks_mut::<8>().0.iter_mut().zip(z) {
        *out = z;
    }
    out
}

/// Magnitudes of the five lowest AC coefficients of the block at `origin`.
fn low_coefficients(patch: &Patch, origin: usize, t: &[[f32; 8]; 4]) -> [f32; 5] {
    let (i, j) = (origin % 8, origin / 8);
    let across: [[Lane; 8]; 8] = std::array::from_fn(|y| dct8_lanes(&runs(&patch[j + y]), t));
    // c[u][v]: lane `i` of the columns of horizontal frequency `u`.
    let c: [Lane; 3] = std::array::from_fn(|u| {
        let column: [Lane; 8] = std::array::from_fn(|s| across[s][u]);
        dct8_lanes(&column, t).map(|lane| lane[i])
    });
    [c[1][0], c[2][0], c[0][1], c[1][1], c[0][2]].map(f32::abs)
}

/// Columns and rows (each 0..8, not both 0) to add at the left and top so
/// that the frame's blocks land on the source JPEG's, or `None` when the
/// samples show no coarse grid or are already on it.
pub(crate) fn detect_shift(rgb: &[u8], w: usize, h: usize) -> Option<(u8, u8)> {
    if w < MIN_SIDE || h < MIN_SIDE || rgb.len() != 3 * w * h {
        return None;
    }
    let t = basis();
    let mut sums = [0u32; 64];
    let mut unique = [0u32; 64];
    let mut patches: Vec<Patch> = Vec::with_capacity(ACROSS * DOWN);
    for visit in 0..ACROSS * DOWN {
        if visit == EARLY_VISITS {
            // A grid that will pass leads from the start: after a quarter
            // of the visits every detected crop led by 6.5 or more per
            // neighborhood and won 47% of them outright, and none had fewer
            // than 13 with texture. Seven in ten other images stop here.
            let n = patches.len() as u32;
            let best = (0..64).max_by_key(|&k| sums[k]).unwrap();
            let second = (0..64).filter(|&k| k != best).map(|k| sums[k]).max().unwrap();
            if n < EARLY_MIN_NEIGHBORHOODS
                || sums[best] - second < EARLY_MIN_LEAD * n
                || 4 * unique[best] < n
            {
                return None;
            }
        }
        // A stride coprime to the count spreads any prefix over the image.
        let cell = visit * VISIT_STRIDE % (ACROSS * DOWN);
        let (x, y) = (cell % ACROSS, cell / ACROSS);
        let top = (y * ((h - 15) / 8) / (DOWN - 1)) * 8;
        let left = (x * ((w - 15) / 8) / (ACROSS - 1)) * 8;
        let patch = luma_patch(rgb, w, left, top);
        let z = near_zero_counts(&patch, &t);
        if z.iter().all(|&v| v >= FLAT_ZEROS) {
            continue;
        }
        let max = *z.iter().max().unwrap();
        let mut count = 0;
        let mut win = 0;
        for k in 0..64 {
            sums[k] += z[k];
            if z[k] == max {
                count += 1;
                win = k;
            }
        }
        unique[win] += u32::from(count == 1);
        patches.push(patch);
    }
    let n = patches.len();
    let best = (0..64).max_by_key(|&k| sums[k]).unwrap();
    let second = (0..64).filter(|&k| k != best).map(|k| sums[k]).max().unwrap();
    if n < MIN_NEIGHBORHOODS
        || sums[best] - second < MIN_LEAD * n as u32
        || 5 * unique[best] < 3 * n as u32
    {
        return None;
    }
    let mut ac: Vec<f32> = patches
        .iter()
        .flat_map(|patch| low_coefficients(patch, best, &t))
        .filter(|&a| a > 1.5)
        .collect();
    if ac.len() < 32 {
        return None;
    }
    ac.sort_unstable_by(f32::total_cmp);
    let m = (ac.len() - 1) / 10;
    let step = ac[m] + (ac[m + 1] - ac[m]) * (((ac.len() - 1) % 10) as f32 * 0.1);
    if step < MIN_STEP {
        return None;
    }
    let shift = (((8 - best % 8) % 8) as u8, ((8 - best / 8) % 8) as u8);
    (shift != (0, 0)).then_some(shift)
}

/// `rgb` with its first column repeated `x` times and its first row `y` times.
pub(crate) fn pad_left_top(rgb: &[u8], w: usize, h: usize, x: usize, y: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(3 * (w + x) * (h + y));
    for j in 0..h + y {
        let row = &rgb[3 * w * j.saturating_sub(y)..][..3 * w];
        for _ in 0..x {
            out.extend_from_slice(&row[..3]);
        }
        out.extend_from_slice(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks of one 8x8 pattern each, as a coarse JPEG leaves them.
    fn blocky(w: usize, h: usize, ox: usize, oy: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; 3 * w * h];
        for y in 0..h {
            for x in 0..w {
                let (bx, by) = ((x + ox) / 8, (y + oy) / 8);
                let (ix, iy) = ((x + ox) % 8, (y + oy) % 8);
                let seed = (bx * 37 + by * 91) % 23;
                let dc = 60 + (seed * 7) as i32;
                let amp = 12 + (seed % 5) as i32 * 6;
                let c = (std::f32::consts::PI * (2 * ix + 1) as f32 / 16.0).cos();
                let r = (std::f32::consts::PI * (2 * iy + 1) as f32 / 16.0).cos();
                let v = dc + (amp as f32 * if seed % 2 == 0 { c } else { r }).round() as i32;
                rgb[3 * (y * w + x)..][..3].fill(v.clamp(0, 255) as u8);
            }
        }
        rgb
    }

    #[test]
    fn finds_the_missing_margin_and_skips_aligned_and_smooth_input() {
        for (ox, oy) in [(3usize, 5usize), (0, 6), (7, 0), (1, 1)] {
            let rgb = blocky(200, 160, ox, oy);
            assert_eq!(detect_shift(&rgb, 200, 160), Some((ox as u8, oy as u8)));
        }
        assert_eq!(detect_shift(&blocky(200, 160, 0, 0), 200, 160), None);
        let ramp: Vec<u8> = (0..200 * 160 * 3).map(|i| ((i / 3) % 200) as u8).collect();
        assert_eq!(detect_shift(&ramp, 200, 160), None);
        assert_eq!(detect_shift(&blocky(100, 160, 3, 5), 100, 160), None);
    }

    #[test]
    fn padding_repeats_the_first_row_and_column() {
        let rgb: Vec<u8> = (0..2 * 2 * 3).map(|i| i as u8).collect();
        let out = pad_left_top(&rgb, 2, 2, 2, 1);
        assert_eq!(out.len(), 3 * 4 * 3);
        assert_eq!(&out[..12], &[0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 5]);
        assert_eq!(&out[12..24], &out[..12]);
        assert_eq!(&out[24..], &[6, 7, 8, 6, 7, 8, 6, 7, 8, 9, 10, 11]);
    }
}
