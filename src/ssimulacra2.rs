/*
 * // Copyright (c) Radzivon Bartoshyk 10/2026. All rights reserved.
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
//! SSIMULACRA 2 of XYB images for the closed loop, on the `ssimu2-lite`
//! crate: the source is analyzed once, candidates are scored in full or by
//! region-incremental updates in linear RGB.
use crate::image::Image3F;
use ssimu2_lite::{IncrementalState, PreparedReference, RgbImage};

pub(crate) use ssimu2_lite::{Checkpoint as Ssimulacra2Checkpoint, Rect};

/// Linear RGB planes of an XYB image (the encoder's inverse opsin transform).
pub(crate) fn linear_of_xyb(img: &Image3F) -> [Vec<f32>; 3] {
    let (w, h) = (img.xsize(), img.ysize());
    let mut out = [vec![0f32; w * h], vec![0f32; w * h], vec![0f32; w * h]];
    let [r, g, b] = &mut out;
    for y in 0..h {
        let span = y * w..(y + 1) * w;
        crate::xyb::xyb_to_rgb_rows(
            &crate::xyb::XybMatrix::SPEC,
            [
                img.plane_row(0, y),
                img.plane_row(1, y),
                img.plane_row(2, y),
            ],
            [&mut r[span.clone()], &mut g[span.clone()], &mut b[span]],
        );
    }
    out
}

/// Per-pixel opacity (0..1) of the frame the closed loop judges. A judge
/// built with it scores the reconstruction blended back toward the source
/// by `1 - opacity`: an error counts as much as the composite shows it.
pub(crate) struct JudgeAlpha {
    width: usize,
    height: usize,
    weights: Vec<f32>,
}

impl JudgeAlpha {
    /// Opacity in frame order, `width * height` values in 0..=1.
    pub(crate) fn new(width: usize, height: usize, weights: Vec<f32>) -> Self {
        debug_assert_eq!(weights.len(), width * height);
        Self {
            width,
            height,
            weights,
        }
    }
}

/// The source's linear RGB and the opacity of a judged crop.
struct Blend {
    source: [Vec<f32>; 3],
    weights: Vec<f32>,
}

impl Blend {
    /// `None` where the crop is opaque throughout: the blend would leave
    /// every pixel as it is.
    fn new(
        alpha: &JudgeAlpha,
        (ox, oy): (usize, usize),
        source: [Vec<f32>; 3],
        w: usize,
        h: usize,
    ) -> Option<Self> {
        if ox + w > alpha.width || oy + h > alpha.height {
            return None;
        }
        let rows = || (oy..oy + h).map(|y| &alpha.weights[y * alpha.width + ox..][..w]);
        if rows().all(|row| row.iter().all(|&a| a >= 1.0)) {
            return None;
        }
        let weights = rows().flatten().copied().collect();
        Some(Self { source, weights })
    }

    /// Blends the pixels `xs` of row `y` of `linear` (width `w`).
    fn apply_row(
        &self,
        linear: &mut [Vec<f32>; 3],
        w: usize,
        y: usize,
        xs: std::ops::Range<usize>,
    ) {
        let weights = &self.weights[y * w..][xs.clone()];
        for (plane, source) in linear.iter_mut().zip(&self.source) {
            let span = y * w + xs.start..y * w + xs.end;
            for ((v, &s), &a) in plane[span.clone()]
                .iter_mut()
                .zip(&source[span])
                .zip(weights)
            {
                *v = s + a * (*v - s);
            }
        }
    }
}

fn planes(linear: &[Vec<f32>; 3], w: usize, h: usize) -> RgbImage<'_> {
    RgbImage::linear_rgb([&linear[0], &linear[1], &linear[2]], w, h, w)
        .expect("frame-sized linear planes")
}

/// The source frame, analyzed once.
pub(crate) struct Ssimulacra2Reference {
    prepared: PreparedReference,
    blend: Option<std::sync::Arc<Blend>>,
    width: usize,
    height: usize,
}

impl Ssimulacra2Reference {
    /// `None` below the metric's 8x8 minimum.
    pub(crate) fn new(source: &Image3F) -> Option<Self> {
        Self::judged(source, None)
    }

    /// [`Self::new`] of a crop at `origin` of a frame whose errors count by
    /// its opacity (see [`JudgeAlpha`]).
    pub(crate) fn judged(
        source: &Image3F,
        alpha: Option<(&JudgeAlpha, (usize, usize))>,
    ) -> Option<Self> {
        let (width, height) = (source.xsize(), source.ysize());
        let linear = linear_of_xyb(source);
        let prepared = PreparedReference::new(planes(&linear, width, height)).ok()?;
        let blend = alpha
            .and_then(|(alpha, origin)| Blend::new(alpha, origin, linear, width, height))
            .map(std::sync::Arc::new);
        Some(Self {
            prepared,
            blend,
            width,
            height,
        })
    }

    /// The linear RGB of `recon` as the judge sees it.
    fn judged_linear(&self, recon: &Image3F) -> [Vec<f32>; 3] {
        let mut linear = linear_of_xyb(recon);
        if let Some(blend) = &self.blend {
            for y in 0..self.height {
                blend.apply_row(&mut linear, self.width, y, 0..self.width);
            }
        }
        linear
    }

    /// `100 - SSIMULACRA2` of `recon` and the per-pixel map whose mean is
    /// the (linearized) deficit. A non-finite reconstruction scores NaN.
    pub(crate) fn deficit_and_map(&self, recon: &Image3F) -> (f32, Vec<f32>) {
        let linear = self.judged_linear(recon);
        match self
            .prepared
            .compare_with_map(planes(&linear, self.width, self.height))
        {
            Ok((score, map)) => ((100.0 - score) as f32, map),
            Err(_) => (f32::NAN, vec![0.0; self.width * self.height]),
        }
    }

    /// The identical pooled score when no per-pixel map is consumed.
    pub(crate) fn deficit(&self, recon: &Image3F) -> f32 {
        let linear = self.judged_linear(recon);
        self.prepared
            .compare(planes(&linear, self.width, self.height))
            .map_or(f32::NAN, |score| (100.0 - score) as f32)
    }

    /// Incremental state following `recon`.
    pub(crate) fn state(&self, recon: &Image3F) -> Ssimulacra2State {
        let linear = self.judged_linear(recon);
        let state = self
            .prepared
            .incremental(planes(&linear, self.width, self.height))
            .expect("finite reconstruction");
        Ssimulacra2State {
            state,
            linear,
            blend: self.blend.clone(),
            width: self.width,
            height: self.height,
        }
    }
}

/// Incremental SSIMULACRA 2 of a fixed source against a mutable reconstruction.
pub(crate) struct Ssimulacra2State {
    state: IncrementalState,
    /// Linear RGB staging of the reconstruction; an update converts and reads
    /// only its rect, so rolled-back pixels elsewhere are never read.
    linear: [Vec<f32>; 3],
    blend: Option<std::sync::Arc<Blend>>,
    width: usize,
    height: usize,
}

impl Ssimulacra2State {
    /// `100 - score`.
    pub(crate) fn deficit(&self) -> f32 {
        (100.0 - self.state.score()) as f32
    }

    #[cfg(feature = "extraslow")]
    /// `deficit` without the narrowing: single DC moves change it by less
    /// than an f32 step.
    pub(crate) fn deficit64(&self) -> f64 {
        100.0 - self.state.score()
    }

    /// Refresh the linear RGB staging inside the clipped rectangle.
    fn write_linear(&mut self, recon: &Image3F, (ox, oy): (usize, usize), r: Rect) -> Option<Rect> {
        let (w, h) = (self.width, self.height);
        let r = Rect::new(r.x0, r.y0, r.x1.min(w), r.y1.min(h));
        if r.x1 <= r.x0 || r.y1 <= r.y0 {
            return None;
        }
        let [lr, lg, lb] = &mut self.linear;
        let xs = r.x0 - ox..r.x1 - ox;
        for y in r.y0..r.y1 {
            let span = y * w + r.x0..y * w + r.x1;
            crate::xyb::xyb_to_rgb_rows(
                &crate::xyb::XybMatrix::SPEC,
                [
                    &recon.plane_row(0, y - oy)[xs.clone()],
                    &recon.plane_row(1, y - oy)[xs.clone()],
                    &recon.plane_row(2, y - oy)[xs.clone()],
                ],
                [&mut lr[span.clone()], &mut lg[span.clone()], &mut lb[span]],
            );
        }
        if let Some(blend) = &self.blend {
            for y in r.y0..r.y1 {
                blend.apply_row(&mut self.linear, w, y, r.x0..r.x1);
            }
        }
        Some(r)
    }

    /// Commit a reconstruction change without saving rollback data.
    /// `origin` locates the supplied reconstruction in frame coordinates.
    pub(crate) fn update_region(&mut self, recon: &Image3F, origin: (usize, usize), r: Rect) {
        let Some(r) = self.write_linear(recon, origin, r) else {
            return;
        };
        let result = self
            .state
            .update(planes(&self.linear, self.width, self.height), r);
        debug_assert!(result.is_ok(), "non-finite reconstruction");
    }

    /// The reconstruction changed inside `r`: refresh, saving what changes
    /// into `cp` for `rollback`.
    pub(crate) fn update_checkpointed(
        &mut self,
        recon: &Image3F,
        r: Rect,
        cp: &mut Ssimulacra2Checkpoint,
    ) {
        self.update_region_checkpointed(recon, (0, 0), r, cp);
    }

    pub(crate) fn update_region_checkpointed(
        &mut self,
        recon: &Image3F,
        origin: (usize, usize),
        r: Rect,
        cp: &mut Ssimulacra2Checkpoint,
    ) {
        let Some(r) = self.write_linear(recon, origin, r) else {
            return;
        };
        let result =
            self.state
                .update_checkpointed(planes(&self.linear, self.width, self.height), r, cp);
        debug_assert!(result.is_ok(), "non-finite reconstruction");
    }

    /// Undo the `update_checkpointed` that filled `cp`.
    pub(crate) fn rollback(&mut self, cp: &Ssimulacra2Checkpoint) {
        self.state.rollback(cp);
    }

    /// Per-pixel linearized map (mean = deficit).
    pub(crate) fn map(&self) -> Vec<f32> {
        self.state.error_map()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crop(recon: &Image3F, r: Rect) -> Image3F {
        let (x1, y1) = (r.x1.min(recon.xsize()), r.y1.min(recon.ysize()));
        let mut out = Image3F::new(x1 - r.x0, y1 - r.y0);
        for c in 0..3 {
            for y in r.y0..y1 {
                out.plane_row_mut(c, y - r.y0)
                    .copy_from_slice(&recon.plane_row(c, y)[r.x0..x1]);
            }
        }
        out
    }

    fn textured(seed: u32, w: usize, h: usize) -> Image3F {
        let mut img = Image3F::new(w, h);
        let mut rng = seed;
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = (rng >> 24) as f32 / 255.0;
                    let base = if c == 1 { 0.3 } else { 0.0 };
                    img.plane_row_mut(c, y)[x] = base
                        + 0.3 * ((x / 8 + y / 8) % 2) as f32 * (if c == 1 { 1.0 } else { 0.1 })
                        + 0.05 * noise;
                }
            }
        }
        img
    }

    #[test]
    fn alpha_weighted_judge_ignores_invisible_errors_and_tracks_updates() {
        let (w, h) = (96, 64);
        let source = textured(7, w, h);
        let mut recon = textured(8, w, h);
        // Opaque left half, transparent right half; the crop below sits at
        // (32, 0) of this frame.
        let weights = (0..w * h)
            .map(|i| if i % w < w / 2 { 1.0 } else { 0.0 })
            .collect();
        let alpha = JudgeAlpha::new(w, h, weights);
        let full = Ssimulacra2Reference::new(&source).unwrap();
        let judged = Ssimulacra2Reference::judged(&source, Some((&alpha, (0, 0)))).unwrap();
        // Errors only under alpha 0 cost nothing.
        let mut hidden = source.clone();
        for y in 0..h {
            hidden.plane_row_mut(1, y)[w / 2..]
                .iter_mut()
                .for_each(|v| *v += 0.1);
        }
        assert!(full.deficit(&hidden) > 1.0);
        assert!(judged.deficit(&hidden).abs() < 1e-4);
        // A fully opaque judge is the plain one.
        let opaque = JudgeAlpha::new(w, h, vec![1.0; w * h]);
        let same = Ssimulacra2Reference::judged(&source, Some((&opaque, (0, 0)))).unwrap();
        assert!((same.deficit(&recon) - full.deficit(&recon)).abs() < 1e-5);
        // Incremental updates stay equal to a full recompute.
        let mut state = judged.state(&recon);
        let r = Rect::new(30, 10, 70, 40);
        for y in r.y0..r.y1 {
            recon.plane_row_mut(1, y)[r.x0..r.x1]
                .iter_mut()
                .for_each(|v| *v += 0.02);
        }
        state.update_region(&recon, (0, 0), r);
        assert!((state.deficit() - judged.deficit(&recon)).abs() < 1e-3);
        // A crop takes the weights at its origin.
        let window = Rect::new(32, 0, 64, 64);
        let cropped = Ssimulacra2Reference::judged(&crop(&source, window), Some((&alpha, (32, 0))));
        let mut moved = crop(&source, window);
        for y in 0..h {
            moved.plane_row_mut(1, y)[16..]
                .iter_mut()
                .for_each(|v| *v += 0.1);
        }
        assert!(cropped.unwrap().deficit(&moved).abs() < 1e-4);
    }

    #[test]
    fn score_only_preserves_the_map_scores_exact_bits() {
        for (w, h) in [(8, 8), (9, 17), (161, 97)] {
            let source = textured(7, w, h);
            let reference = Ssimulacra2Reference::new(&source).unwrap();
            for seed in [7, 8, 19] {
                let recon = textured(seed, w, h);
                assert_eq!(
                    reference.deficit(&recon).to_bits(),
                    reference.deficit_and_map(&recon).0.to_bits(),
                    "{w}x{h}, seed={seed}",
                );
            }
        }
    }

    #[test]
    fn incremental_updates_and_rollback_track_full_scores() {
        let (w, h) = (161, 97);
        let src = textured(7, w, h);
        let mut rec = textured(8, w, h);
        let reference = Ssimulacra2Reference::new(&src).unwrap();
        let mut state = reference.state(&rec);
        let (d0, map0) = reference.deficit_and_map(&rec);
        assert!((state.deficit() - d0).abs() < 1e-3);
        assert!(
            map0.iter()
                .zip(state.map())
                .all(|(a, b)| (a - b).abs() < 1e-3)
        );
        let r = Rect::new(40, 30, 90, 70);
        for y in r.y0..r.y1 {
            for v in &mut rec.plane_row_mut(1, y)[r.x0..r.x1] {
                *v += 0.02;
            }
        }
        let mut cp = Ssimulacra2Checkpoint::default();
        state.update_checkpointed(&rec, r, &mut cp);
        let (d1, _) = reference.deficit_and_map(&rec);
        assert!(
            (state.deficit() - d1).abs() < 1e-3,
            "{} vs {d1}",
            state.deficit()
        );
        assert!(d1 > d0);
        state.rollback(&cp);
        assert!((state.deficit() - d0).abs() < 1e-6);
    }

    #[test]
    fn committed_updates_match_checkpointed_updates_and_later_rollbacks() {
        let (w, h) = (65, 49);
        let source = textured(7, w, h);
        let mut recon = textured(8, w, h);
        let reference = Ssimulacra2Reference::new(&source).unwrap();
        let mut committed = reference.state(&recon);
        let mut checkpointed = reference.state(&recon);
        let mut cp = Ssimulacra2Checkpoint::default();
        let mut trial_cp = Ssimulacra2Checkpoint::default();
        for r in [
            Rect::new(7, 9, 24, 31),
            Rect::new(64, 48, 65, 49),
            Rect::new(0, 0, w + 5, h + 3),
            Rect::new(16, 8, 16, 8),
        ] {
            for c in 0..3 {
                for y in r.y0..r.y1.min(h) {
                    for v in &mut recon.plane_row_mut(c, y)[r.x0..r.x1.min(w)] {
                        *v += (c + 1) as f32 * 0.0007;
                    }
                }
            }
            committed.update_region(&recon, (0, 0), r);
            checkpointed.update_region_checkpointed(&crop(&recon, r), (r.x0, r.y0), r, &mut cp);
            let base = committed.deficit().to_bits();
            assert_eq!(base, checkpointed.deficit().to_bits());
            assert_eq!(committed.linear, checkpointed.linear);
            assert_eq!(committed.map(), checkpointed.map());

            let mut trial = recon.clone();
            trial.plane_row_mut(1, 17)[23] += 0.003;
            let rect = Rect::new(23, 17, 24, 18);
            committed.update_checkpointed(&trial, rect, &mut trial_cp);
            checkpointed.update_region_checkpointed(
                &crop(&trial, rect),
                (rect.x0, rect.y0),
                rect,
                &mut cp,
            );
            assert_eq!(
                committed.deficit().to_bits(),
                checkpointed.deficit().to_bits()
            );
            committed.rollback(&trial_cp);
            checkpointed.rollback(&cp);
            assert_eq!(committed.deficit().to_bits(), base);
            assert_eq!(checkpointed.deficit().to_bits(), base);
            assert_eq!(committed.map(), checkpointed.map());
        }
    }

    #[test]
    fn identical_frames_have_no_deficit() {
        let src = textured(3, 64, 48);
        let reference = Ssimulacra2Reference::new(&src).unwrap();
        let (d, map) = reference.deficit_and_map(&src);
        assert!(d.abs() < 1e-4 && map.iter().all(|v| v.abs() < 1e-6));
        assert!(Ssimulacra2Reference::new(&textured(3, 7, 48)).is_none());
    }
}
