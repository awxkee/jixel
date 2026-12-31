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

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sample {
    pub(crate) blocks: u32,
    pub(crate) flat: u32,
    pub(crate) equal: u32,
    pub(crate) active: u32,
    pub(crate) edges: u32,
    pub(crate) hard: u32,
    pub(crate) chromatic: u32,
    pixels: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Trial {
    Skip,
    Illustration,
    Sparse,
}

impl Sample {
    #[inline(always)]
    fn pair<const C: usize>(&mut self, a: &[u8; C], b: &[u8; C]) {
        let dr = a[0] as i32 - b[0] as i32;
        let dg = a[1] as i32 - b[1] as i32;
        let db = a[2] as i32 - b[2] as i32;
        let lo = dr.min(dg).min(db);
        let hi = dr.max(dg).max(db);
        let change = hi.max(-lo);
        self.equal += (change == 0) as u32;
        self.active += (change >= 4) as u32;
        self.edges += (change >= 16) as u32;
        self.hard += (change >= 64) as u32;
        self.chromatic += ((change >= 16) & (hi - lo >= 8)) as u32;
    }

    /// Eight-bit interleaved RGB or RGBA. Only color contributes to the
    /// screen. Restrict use to workloads where alpha is already exact.
    pub(crate) fn read<const C: usize>(input: &[[u8; C]], width: usize, height: usize) -> Self {
        Self::read_seeded(input, width, height, 0)
    }

    pub(crate) fn read_seeded<const C: usize>(
        input: &[[u8; C]],
        width: usize,
        height: usize,
        seed: u32,
    ) -> Self {
        let mut s = Self::default();
        if !matches!(C, 3 | 4)
            || width < 8
            || height < 8
            || width.checked_mul(height) != Some(input.len())
        {
            return s;
        }
        s.pixels = input.len();
        let bw = width / 8;
        let total = bw * (height / 8);
        let n = total.min(512);
        s.blocks = n as u32;
        // One full block in each equal-length span of the raster. Hash the
        // span index to avoid sampling the same phase of repeated patterns.
        for i in 0..n {
            let mut z = seed.wrapping_add(i as u32 + 1).wrapping_mul(0x9e37_79b9);
            z = (z ^ (z >> 16)).wrapping_mul(0x7feb_352d);
            z = (z ^ (z >> 15)).wrapping_mul(0x846c_a68b);
            z ^= z >> 16;
            let lo = (total / n) * i + (total % n) * i / n;
            let hi = (total / n) * (i + 1) + (total % n) * (i + 1) / n;
            let block = lo + ((z as u128 * (hi - lo) as u128) >> 32) as usize;
            let origin = (block / bw) * 8 * width + block % bw * 8;
            let before = s.equal;
            let mut prev = &input[origin..origin + 8];
            for y in 0..8 {
                let start = origin + y * width;
                let row = &input[start..start + 8];
                for x in 1..8 {
                    s.pair(&row[x - 1], &row[x]);
                }
                if y != 0 {
                    for x in 0..8 {
                        s.pair(&prev[x], &row[x]);
                    }
                }
                prev = row;
            }
            s.flat += (s.equal - before == 112) as u32;
        }
        s
    }

    /// Require a mix of chromatic transitions and edges of different
    /// strengths. The hard-edge fraction is allowed to range from 10%
    /// to two thirds. The low end includes gently antialiased contours.
    pub(crate) fn content(&self) -> Trial {
        let n = self.blocks * 112;
        if n == 0
            || 8 * self.equal < n
            || 1000 * self.edges < n
            || 8 * self.chromatic < 3 * self.edges
            || 10 * self.hard < self.edges
            || 3 * self.hard > 2 * self.edges
        {
            return Trial::Skip;
        }
        // An exact flat background can surround gently shaded artwork.
        // Without that support, reject fields of small gradient changes.
        if 20 * self.edges < n - self.equal && (4 * self.flat < self.blocks || 2 * self.equal < n) {
            return Trial::Skip;
        }
        if 64 * self.edges < n {
            Trial::Sparse
        } else {
            Trial::Illustration
        }
    }

    // The original linear floor would reach zero at d2. The base file
    // keeps getting cheaper faster than Squeeze after d1.
    fn floor(&self, distance: f32) -> f64 {
        let d = distance as f64;
        let active = self.active as f64 / (112 * self.blocks) as f64;
        (8.0 - 4.0 * d).max(4.0 - 2.25 * (d - 1.0)) * active
    }

    // Text screens can be much smaller at the cost of damaged strokes.
    // Require predominantly chromatic edges and some gentler transitions.
    fn color_edges(&self) -> bool {
        5 * self.chromatic >= 3 * self.edges && 5 * self.edges <= 4 * self.active
    }

    /// Compare actual file bits per pixel with the fraction of neighbor
    /// pairs that moved by at least 4 codes. This is an empirical floor
    /// for opening a trial, with no guaranteed rate or quality bound.
    pub(crate) fn trial(&self, distance: f32, current_bytes: usize) -> Trial {
        // Past 1.25 a fractal came out 15 % smaller at SSIMULACRA2 71 for 95.
        if !(0.5..=1.25).contains(&distance)
            || self.pixels == 0
            || (distance > 1.0 && !self.color_edges())
        {
            return Trial::Skip;
        }
        let rate = 8.0 * current_bytes as f64 / self.pixels as f64;
        if rate < self.floor(distance) {
            return Trial::Skip;
        }
        self.content()
    }

    /// Pick one alternate distance and the largest acceptable file ratio.
    /// A high first price buys finer contours without a second trial.
    pub(crate) fn illustration(&self, d: f32, bytes: usize) -> Option<(f32, f64)> {
        if self.trial(d, bytes) != Trial::Illustration {
            return None;
        }
        if d <= 0.7 || !self.color_edges() {
            return Some((0.5 + 0.78 * (d - 0.5), 0.97));
        }
        let rate = 8.0 * bytes as f64 / self.pixels as f64;
        let (at_one, at_quarter, at_half) = if rate >= 1.4 * self.floor(d) {
            (0.80, 1.00, 1.45)
        } else {
            (0.89, 1.12, 1.60)
        };
        let distance = if d < 1.0 {
            0.656 + (at_one - 0.656) * ((d - 0.7) / 0.3)
        } else if d < 1.25 {
            at_one + (at_quarter - at_one) * (4.0 * (d - 1.0))
        } else {
            at_quarter + (at_half - at_quarter) * (4.0 * (d - 1.25))
        };
        // Only the stricter screen admits a near tie at the low-rate end.
        Some((distance, if d >= 1.0 { 0.99 } else { 0.97 }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_or_insufficient_input() {
        let p = [[0u8; 3]; 64];
        for (w, h) in [(8, 7), (8, 9), (usize::MAX, 8), (64, 1), (0, 0)] {
            assert_eq!(Sample::read(&p, w, h).trial(0.5, 1000), Trial::Skip);
        }
        assert_eq!(Sample::read(&[[0u8; 2]; 64], 8, 8).blocks, 0);
    }
    #[test]
    fn pair_thresholds_and_alpha() {
        let mut s = Sample::default();
        for v in [
            [0, 0, 0, 80],
            [4, 1, 2, 0],
            [16, 16, 16, 0],
            [65, 57, 57, 1],
        ] {
            s.pair(&v, &[0, 0, 0, 0]);
        }
        assert_eq!(
            (s.equal, s.active, s.edges, s.hard, s.chromatic),
            (1, 3, 2, 1, 1)
        );
    }
    #[test]
    fn constant_and_gray_skip() {
        let mut p = vec![[128u8; 4]; 257 * 139];
        let s = Sample::read(&p, 257, 139);
        assert_eq!((s.blocks, s.flat, s.equal), (512, 512, 512 * 112));
        assert_eq!(s.content(), Trial::Skip);
        for (i, pix) in p.iter_mut().enumerate() {
            *pix = [i as u8; 4];
        }
        assert_eq!(Sample::read(&p, 257, 139).chromatic, 0);
    }
    #[test]
    fn hard_edges_and_chroma_are_conditional_on_all_edges() {
        let mut s = Sample {
            pixels: 1_000_000,
            blocks: 100,
            equal: 9000,
            active: 1000,
            edges: 600,
            hard: 60,
            chromatic: 225,
            flat: 30,
        };
        assert_eq!(s.content(), Trial::Illustration);
        s.hard = 59;
        assert_eq!(s.content(), Trial::Skip);
        s.hard = 400;
        assert_eq!(s.content(), Trial::Illustration);
        s.hard = 401;
        assert_eq!(s.content(), Trial::Skip);
        s.hard = 150;
        s.chromatic = 224;
        assert_eq!(s.content(), Trial::Skip);
    }

    #[test]
    fn extension_needs_color_edges_and_a_real_price() {
        let mut s = Sample {
            pixels: 112_000,
            blocks: 100,
            equal: 9000,
            active: 1000,
            edges: 500,
            hard: 140,
            chromatic: 300,
            flat: 30,
        };
        // The measured rate per active fraction is bytes / 1250.
        assert_eq!(s.illustration(0.5, 10_000), Some((0.5, 0.97)));
        assert_eq!(s.illustration(1.0, 4_999), None);
        assert_eq!(s.illustration(1.0, 5_500), Some((0.89, 0.99)));
        assert_eq!(s.illustration(1.0, 8_000), Some((0.8, 0.99)));
        assert_eq!(s.illustration(1.25, 5_000), Some((1.12, 0.99)));
        assert_eq!(s.illustration(1.25, 7_000), Some((1.0, 0.99)));
        assert_eq!(s.illustration(1.5, 3_500), None);
        assert_eq!(s.illustration(1.26, 6_000), None);
        assert_eq!(s.illustration(1.5, 6_000), None);
        s.chromatic -= 1;
        assert_eq!(s.illustration(1.25, 7_000), None);
        assert_eq!(s.illustration(1.0, 8_000).unwrap().1, 0.97);
        s.chromatic += 1;
        s.active = 624;
        assert_eq!(s.illustration(1.25, 7_000), None);
    }

    #[test]
    fn price_and_distance_matter() {
        let mut s = Sample {
            pixels: 1_000_000,
            blocks: 100,
            equal: 9000,
            active: 1000,
            edges: 500,
            hard: 140,
            chromatic: 300,
            flat: 30,
        };
        assert_eq!(s.trial(0.5, 10_000), Trial::Skip);
        assert_eq!(s.trial(0.5, 100_000), Trial::Illustration);
        for d in [f32::NAN, 0.25, 1.51] {
            assert_eq!(s.trial(d, 100_000), Trial::Skip);
        }
        s.edges = 100;
        s.hard = 25;
        s.chromatic = 75;
        assert_eq!(s.trial(0.5, 100_000), Trial::Sparse);
        s.flat = 0;
        assert_eq!(s.trial(0.5, 100_000), Trial::Skip);
    }
}
