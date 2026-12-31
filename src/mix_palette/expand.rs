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

//! One RGB palette proposal for very flat images that the ordinary mix
//! classifier or its size screen skipped. A large number of distinct
//! edge colors can hide a small palette of solid areas and their blends.

use super::{apart, area_error, area_limits, detail_error, estimated_bytes, key};
use std::collections::HashMap;

type Rgb = [u8; 3];
const SOURCE_LIMIT: usize = 1 << 18;
const PALETTE_LIMIT: usize = 4096;
/// The proposal is written when its estimate is at most this many times
/// the lossy file. Of 30 proposals over 987 encodes, 13 of the 14 that won
/// stood at 0.58-1.19 and one at 1.46; ten of the 16 that lost stood past
/// 1.2, and their writes were three fifths of the time the losers took.
const WRITE_LIMIT: f64 = 1.2;

#[derive(Default)]
struct Color {
    rgb: Rgb,
    count: u32,
    interior: u32,
}

impl Color {
    fn solid(&self) -> bool {
        self.interior >= 16 && self.interior * 3 >= self.count
    }
}

struct Cluster {
    seed: Rgb,
    sum: [u64; 3],
    count: u64,
    low: Rgb,
    high: Rgb,
}

impl Cluster {
    fn new(seed: Rgb) -> Self {
        Self {
            seed,
            sum: [0; 3],
            count: 0,
            low: [0; 3],
            high: [255; 3],
        }
    }

    // The seed lies in every member's box. The clipped mean is therefore
    // always feasible, including for a cluster containing solid colors.
    fn add(&mut self, c: &Color, radius: u8) {
        let n = u64::from(c.count);
        self.count += n;
        for (i, &v) in c.rgb.iter().enumerate() {
            self.sum[i] += n * u64::from(v);
            self.low[i] = self.low[i].max(v.saturating_sub(radius));
            self.high[i] = self.high[i].min(v.saturating_add(radius));
        }
    }

    fn mean(&self) -> Rgb {
        std::array::from_fn(|i| {
            (((self.sum[i] + self.count / 2) / self.count) as u8).clamp(self.low[i], self.high[i])
        })
    }
}

// RGB squared distance plus a penalty on approximate luma displacement.
fn cost(p: Rgb, q: Rgb) -> i32 {
    let diff = |j: usize| i32::from(p[j]) - i32::from(q[j]);
    let (r, g, b) = (diff(0), diff(1), diff(2));
    r * r + g * g + b * b + (r + 2 * g + b).pow(2) / 4
}

fn cover(colors: &[Color], t: u8) -> Option<Vec<Rgb>> {
    let mut order: Vec<_> = (0..colors.len()).collect();
    order.sort_unstable_by_key(|&i| {
        let e = &colors[i];
        (std::cmp::Reverse((e.solid(), e.count)), i)
    });
    let side = usize::from(t) + 1;
    let dim = 256usize.div_ceil(side);
    let range = |v: u8| v.saturating_sub(t) as usize / side..=v.saturating_add(t) as usize / side;
    let mut bins = vec![Vec::<usize>::new(); dim * dim * dim];
    let mut pool = Vec::<Cluster>::new();
    let mut group = vec![0; colors.len()];
    for i in order {
        let c = &colors[i];
        let p = c.rgb;
        // For sources that overflow the ordinary histogram, keep
        // solid fills and the neutral text ramp exact. This avoids
        // introducing a color cast in otherwise gray strokes.
        let neutral = p[0] == p[1] && p[1] == p[2];
        let radius = if colors.len() > super::MAX_COLORS && (c.solid() || neutral) {
            0
        } else if c.solid() {
            (t / 5).min(2)
        } else {
            t
        };
        let mut best = None;
        let mut score = i32::MAX;
        for r in range(p[0]) {
            for g in range(p[1]) {
                for b in range(p[2]) {
                    for &k in &bins[(r * dim + g) * dim + b] {
                        let q = pool[k].seed;
                        if apart(p, q) > radius {
                            continue;
                        }
                        let dist = cost(p, q);
                        if dist < score {
                            best = Some(k);
                            score = dist
                        }
                    }
                }
            }
        }
        let k = match best {
            Some(k) => k,
            None => {
                if pool.len() == PALETTE_LIMIT {
                    return None;
                }
                let k = pool.len();
                pool.push(Cluster::new(p));
                let [r, g, b] = p.map(|v| v as usize / side);
                bins[(r * dim + g) * dim + b].push(k);
                k
            }
        };
        pool[k].add(c, radius);
        group[i] = k;
    }
    let palette: Vec<_> = pool.iter().map(Cluster::mean).collect();
    Some(group.iter().map(|&i| palette[i]).collect())
}

pub(crate) fn candidate(
    pixels: &[Rgb],
    w: usize,
    h: usize,
    distance: f32,
    max_detail: f32,
    bytes: usize,
    min_colors: usize,
) -> Option<Vec<Rgb>> {
    if !(0.5..=3.0).contains(&distance)
        || !(4096..=10_000_000).contains(&pixels.len())
        || w < 16
        || h < 16
    {
        return None;
    }
    // Reject photographs before building a histogram.
    let mut changes = 0;
    for row in pixels.chunks_exact(w) {
        changes += row.windows(2).filter(|p| p[0] != p[1]).count();
        if changes > pixels.len() / 5 {
            return None;
        }
    }
    let mut colors = Vec::<Color>::new();
    let mut ids = HashMap::new();
    let mut pos = 0;
    for run in pixels.chunk_by(|a, b| a == b) {
        let rgb = run[0];
        let id = *ids.entry(key(rgb)).or_insert_with(|| {
            let i = colors.len();
            colors.push(Color {
                rgb,
                ..Color::default()
            });
            i
        });
        if colors.len() > SOURCE_LIMIT {
            return None;
        }
        let c = &mut colors[id];
        c.count += run.len() as u32;
        // Count solid 2x2 interiors. A run can cross a row boundary.
        for j in (pos + 1).max(w + 1)..pos + run.len() {
            if pixels[j - w] == rgb && pixels[j - w - 1] == rgb && j % w != 0 {
                c.interior += 1
            }
        }
        pos += run.len();
    }
    if colors.len() < min_colors {
        return None;
    }
    let t = (super::TOLERANCE_PER_DISTANCE * distance).min(super::MAX_TOLERANCE) as u8;
    let mapping = cover(&colors, t)?;
    let mut out = Vec::with_capacity(pixels.len());
    for run in pixels.chunk_by(|a, b| a == b) {
        out.resize(out.len() + run.len(), mapping[ids[&key(run[0])]]);
    }
    let (f, l) = area_error(pixels, &out, w, h);
    let (f_max, l_max) = area_limits(distance);
    if f > f_max * 1.1
        || l > l_max
        || detail_error(pixels, &out, w, h) > max_detail
        || estimated_bytes(&out, w) > bytes as f64 * WRITE_LIMIT
    {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_table_preserves_neutrals_and_interiors() {
        let colors: Vec<_> = (0..=super::super::MAX_COLORS)
            .map(|i| {
                let rgb = match i {
                    0 => [78, 78, 78],
                    1 => [76, 80, 84],
                    _ => [(i / 1024) as u8, (i / 32 % 32) as u8, (i % 32) as u8],
                };
                Color {
                    rgb,
                    count: 100,
                    interior: if i == 1 { 70 } else { 0 },
                }
            })
            .collect();
        let q = cover(&colors, 12).unwrap();
        assert_eq!(q[0], colors[0].rgb);
        assert_eq!(q[1], colors[1].rgb);
        for (v, x) in colors.iter().zip(q) {
            assert!(apart(v.rgb, x) <= 12);
            if v.rgb[0] == v.rgb[1] && v.rgb[1] == v.rgb[2] {
                assert_eq!(v.rgb, x)
            }
        }
    }

    #[test]
    fn common_representative_obeys_every_box() {
        let mut k = Cluster::new([220, 6, 80]);
        k.add(
            &Color {
                rgb: [220, 6, 80],
                count: 1,
                interior: 0,
            },
            1,
        );
        k.add(
            &Color {
                rgb: [234, 0, 72],
                count: 1000,
                interior: 0,
            },
            14,
        );
        assert_eq!(k.mean(), [221, 5, 79]);
    }

    #[test]
    fn reject_dense_noise_and_small_dictionaries() {
        let noise: Vec<_> = (0..128 * 128)
            .map(|x| [x as u8, (x >> 8) as u8, 0])
            .collect();
        assert!(candidate(&noise, 128, 128, 1.5, 0.1, 1000, 512).is_none());
        let flat = vec![[0, 0, 1]; 128 * 128];
        assert!(candidate(&flat, 128, 128, 1.5, 0.1, 1000, 512).is_none());
    }
}
