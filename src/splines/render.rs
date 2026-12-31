//! Prepared decoder rendering. Samples retain absolute coordinates and their
//! original order, including when a trial renders only a sparse set of blocks.

use super::{
    CHANNEL_WEIGHT, LN_RENDER_CUTOFF, PixelBox, Point, QuantizedSpline, Y_TO_B, Y_TO_X,
    adjusted_quant, blob_weight, blob_window, sample_curve,
};
use crate::adaptive_quant::dirty_log2f;
use crate::encoding_context::EncodingContext;
#[cfg(test)]
use crate::image::Image3F;
use crate::shared_sort::SharedSort;
use crate::simd::scaled_add::{AddScaledFn, add_scaled_scalar};
use std::sync::Arc;

struct DotPlacement {
    add_scaled: AddScaledFn,
    template: Arc<super::dots::DotTemplate>,
    x0: i32,
    y0: i32,
}

impl DotPlacement {
    fn row(&self, y: usize, x: usize, rows: [&mut [f32]; 3], sign: f32) {
        let side = self.template.side;
        let planes = &self.template.xyb;
        let start = (y as i32 - self.y0) as usize * side + (x as i32 - self.x0) as usize;
        for (row, source) in rows.into_iter().zip(planes.chunks_exact(side * side)) {
            let src = &source[start..][..row.len()];
            add_dot_row(row, src, sign, self.add_scaled);
        }
    }
}

#[inline]
fn add_dot_row(row: &mut [f32], src: &[f32], sign: f32, add_scaled: AddScaledFn) {
    if row.len() < 8 {
        add_scaled_scalar(row, src, sign);
    } else {
        add_scaled(row, src, sign);
    }
}

/// A batch borrows its lattice templates until all row bands finish.
#[derive(Clone, Copy)]
pub(super) struct DotDraw<'a> {
    pub(super) center: Point<i32>,
    pub(super) template: &'a super::dots::DotTemplate,
}

impl DotDraw<'_> {
    pub(super) fn draw_band(
        self,
        band: &mut [&mut [f32]; 3],
        first: usize,
        stride: usize,
        add_scaled: AddScaledFn,
    ) {
        let end = first + band[0].len() / stride;
        let t = self.template;
        let side = t.side;
        let (x, y) = (self.center.x - t.radius, self.center.y - t.radius);
        let left = x.max(0) as usize;
        let right = (x + side as i32).clamp(0, stride as i32) as usize;
        let top = y.max(first as i32) as usize;
        let bottom = (y + side as i32).clamp(0, end as i32) as usize;
        if left >= right || top >= bottom {
            return;
        }
        let start = (top as i32 - y) as usize * side + (left as i32 - x) as usize;
        let pos = (top - first) * stride + left;
        let width = right - left;
        for j in 0..bottom - top {
            for (dst, src) in band.iter_mut().zip(t.xyb.chunks_exact(side * side)) {
                let row = &mut dst[pos + j * stride..][..width];
                add_dot_row(row, &src[start + j * side..][..width], -1.0, add_scaled);
            }
        }
    }
}

pub(crate) struct Sample {
    pub(crate) position: Point<f32>,
    pub(crate) color: [f32; 3],
    pub(crate) inv_sigma: f32,
    pub(crate) amp: f32,
    /// Half-open pixel window.
    window: (usize, usize, usize, usize),
}

impl Sample {
    #[cfg(test)]
    #[inline]
    fn row(&self, kernel: RenderRowFn, y: usize, x0: usize, rows: [&mut [f32]; 3], sign: f32) {
        kernel(self, y as f32 - self.position.y, x0, rows, self.amp * sign);
    }

    #[inline]
    pub(crate) fn scalar_row(&self, dy: f32, x0: usize, rows: [&mut [f32]; 3], amp: f32) {
        let [rx, ry, rb] = rows;
        for (x, ((rx, ry), rb)) in (x0..).zip(rx.iter_mut().zip(ry).zip(rb)) {
            let li = blob_weight(x as f32 - self.position.x, dy, self.inv_sigma, amp);
            *rx += self.color[0] * li;
            *ry += self.color[1] * li;
            *rb += self.color[2] * li;
        }
    }

    pub(super) fn fill_weights(&self, x: usize, y: usize, stride: usize, out: &mut [f32]) {
        for (j, row) in out.chunks_exact_mut(stride).enumerate() {
            let dy = (y + j) as f32 - self.position.y;
            for (k, v) in row.iter_mut().enumerate() {
                *v = blob_weight(
                    (x + k) as f32 - self.position.x,
                    dy,
                    self.inv_sigma,
                    self.amp,
                );
            }
        }
    }

    pub(super) fn scalar_cached_tile(
        &self,
        tx: usize,
        ty: usize,
        (x0, x1, y0, y1): (usize, usize, usize, usize),
        pixels: &mut [[f32; 64]; 3],
        sign: f32,
        (data, stride): (&[f32], usize),
    ) {
        for y in y0..y1 {
            let row = &data[(y - y0) * stride..][..8];
            for (plane, c) in pixels.iter_mut().zip(self.color) {
                let out = &mut plane[(y - ty) * 8..][..8];
                for x in x0 - tx..x1 - tx {
                    out[x] += row[x] * (c * sign);
                }
            }
        }
    }

    pub(crate) fn scalar_tile(
        &self,
        tx: usize,
        ty: usize,
        (x0, x1, y0, y1): (usize, usize, usize, usize),
        pixels: &mut [[f32; 64]; 3],
        sign: f32,
    ) {
        let amp = self.amp * sign;
        for y in y0..y1 {
            let start = (y - ty) * 8 + x0 - tx;
            let end = start + x1 - x0;
            let [rx, ry, rb] = &mut *pixels;
            self.scalar_row(
                y as f32 - self.position.y,
                x0,
                [
                    &mut rx[start..end],
                    &mut ry[start..end],
                    &mut rb[start..end],
                ],
                amp,
            );
        }
    }
}

#[cfg(test)]
pub(crate) type RenderRowFn = fn(&Sample, f32, usize, [&mut [f32]; 3], f32);
/// The tile callback receives an absolute, half-open sample window clipped
/// to the tile at `(tx, ty)`. Pixels outside that window are left alone.
pub(crate) type RenderTileFn =
    fn(&Sample, usize, usize, (usize, usize, usize, usize), &mut [[f32; 64]; 3], f32);

/// The weights start at (tx, y0) and include padding for masked lanes.
pub(super) type CachedTileFn = fn(
    &Sample,
    usize,
    usize,
    (usize, usize, usize, usize),
    &mut [[f32; 64]; 3],
    f32,
    (&[f32], usize),
);

pub(crate) struct RenderPlan {
    samples: Vec<Sample>,
    dot: Option<DotPlacement>,
    pub(crate) bounds: Option<PixelBox>,
    width: usize,
    kernels: &'static super::SplinesContext,
}

impl RenderPlan {
    pub(crate) fn new(
        ctx: &EncodingContext,
        sp: &QuantizedSpline,
        adjust: i32,
        w: usize,
        h: usize,
    ) -> Self {
        if super::dots::is_dot(sp) {
            return Self::dot(
                ctx,
                sp.points[0],
                Arc::new(super::dots::DotTemplate::new(
                    ctx.spline_kernels,
                    super::dots::template_key(sp),
                )),
                w,
                h,
            );
        }
        Self::from_curve(ctx, sp, adjust, w, h, &sample_curve(&sp.points))
    }

    /// Color and width alternatives on identical control points share the
    /// decoder's arc samples. Their DCTs and clipping windows remain separate.
    pub(super) fn from_curve(
        ctx: &EncodingContext,
        sp: &QuantizedSpline,
        adjust: i32,
        w: usize,
        h: usize,
        curve: &(Vec<super::ArcSample>, f32),
    ) -> Self {
        let (samples, arc) = (&curve.0, curve.1);
        let inv_quant = 1.0 / adjusted_quant(adjust);
        let mut dct = [[0f32; 4]; 32];
        for (i, row) in dct.iter_mut().enumerate() {
            let f = if i == 0 {
                std::f32::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            for ((v, channel), weight) in row.iter_mut().zip(&sp.dct).zip(CHANNEL_WEIGHT) {
                *v = channel[i] as f32 * f * weight * inv_quant;
            }
            row[0] += Y_TO_X * row[1];
            row[2] += Y_TO_B * row[1];
            for v in row {
                *v *= std::f32::consts::SQRT_2;
            }
        }
        let mut plan = Self {
            samples: Vec::new(),
            dot: None,
            bounds: None,
            width: w,
            kernels: ctx.spline_kernels,
        };
        if arc <= 0.0 {
            return plan;
        }
        plan.samples.reserve(samples.len());
        let continuous_idct = ctx.spline_kernels.continuous_idct;
        // Interleaved rows include the Y contribution to X and B. Keep DC
        // even when all four channels are zero.
        let active = dct[1..]
            .iter()
            .rposition(|row| row.iter().any(|&coefficient| coefficient != 0.0))
            .map_or(1, |last| last + 2);
        let dct = &dct[..active];
        let constant = (active == 1).then(|| continuous_idct(dct, 0.0));
        for (k, sample) in samples.iter().enumerate() {
            let Point { x: cx, y: cy } = sample.position;
            let mult = sample.multiplier;
            let [x, y, b, sigma] = constant.unwrap_or_else(|| {
                let t = 31.0 * (k as f32 / arc).min(1.0);
                continuous_idct(dct, t)
            });
            let color = [x, y, b];
            if !(sigma.is_finite() && sigma != 0.0 && (1.0 / sigma).is_finite()) {
                continue;
            }
            let mut max_color = 0.01f32;
            for c in color {
                max_color = max_color.max((c * mult).abs());
            }
            let reach = (-2.0
                * sigma
                * sigma
                * (LN_RENDER_CUTOFF - dirty_log2f(max_color) * std::f32::consts::LN_2))
                .sqrt();
            let (x0, x1, y0, y1) = blob_window(cx, cy, reach, w, h);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            plan.samples.push(Sample {
                position: sample.position,
                color,
                inv_sigma: 1.0 / sigma,
                amp: 0.25 * sigma * mult,
                window: (x0, x1, y0, y1),
            });
            plan.bounds = Some(match plan.bounds {
                None => (x0, y0, x1 - 1, y1 - 1),
                Some(b) => (b.0.min(x0), b.1.min(y0), b.2.max(x1 - 1), b.3.max(y1 - 1)),
            });
        }
        plan
    }

    /// Use the same lattice samples as the decoder for every trial and draw.
    pub(crate) fn dot(
        ctx: &EncodingContext,
        center: Point<i32>,
        template: Arc<super::dots::DotTemplate>,
        w: usize,
        h: usize,
    ) -> Self {
        let (radius, side) = (template.radius, template.side);
        let x0 = center.x - radius;
        let y0 = center.y - radius;
        let mut plan = Self {
            samples: Vec::new(),
            dot: None,
            bounds: None,
            width: w,
            kernels: ctx.spline_kernels,
        };
        let left = x0.clamp(0, w as i32) as usize;
        let top = y0.clamp(0, h as i32) as usize;
        let right = (x0 + side as i32).clamp(0, w as i32) as usize;
        let bottom = (y0 + side as i32).clamp(0, h as i32) as usize;
        if left < right && top < bottom {
            plan.bounds = Some((left, top, right - 1, bottom - 1));
            plan.dot = Some(DotPlacement {
                add_scaled: ctx.add_scaled,
                template,
                x0,
                y0,
            });
        }
        plan
    }

    #[cfg(test)]
    pub(crate) fn draw(&self, image: &mut Image3F, sign: f32) {
        if let Some(dot) = &self.dot {
            let (x0, y0, x1, y1) = self.bounds.unwrap();
            for y in y0..=y1 {
                let [rx, ry, rb] = image.all_plane_rows_mut(y);
                dot.row(
                    y,
                    x0,
                    [&mut rx[x0..=x1], &mut ry[x0..=x1], &mut rb[x0..=x1]],
                    sign,
                );
            }
            return;
        }
        for sample in &self.samples {
            let (x0, x1, y0, y1) = sample.window;
            for y in y0..y1 {
                let [rx, ry, rb] = image.all_plane_rows_mut(y);
                sample.row(
                    self.kernels.render_row,
                    y,
                    x0,
                    [&mut rx[x0..x1], &mut ry[x0..x1], &mut rb[x0..x1]],
                    sign,
                );
            }
        }
    }

    pub(crate) fn tiled(self) -> TiledSpline {
        let blocks_w = self.width.div_ceil(8);
        if self.dot.is_some() {
            let (x0, y0, x1, y1) = self.bounds.unwrap();
            let mut tiles = Vec::with_capacity((x1 / 8 - x0 / 8 + 1) * (y1 / 8 - y0 / 8 + 1));
            for by in y0 / 8..=y1 / 8 {
                tiles.extend((x0 / 8..=x1 / 8).map(|bx| Tile {
                    cell: by * blocks_w + bx,
                    start: 0,
                    end: 0,
                }));
            }
            return TiledSpline {
                plan: self,
                tiles,
                sample_indices: Vec::new(),
            };
        }
        if let Some((x0, y0, x1, y1)) = self.bounds {
            let bx0 = x0 / 8;
            let by0 = y0 / 8;
            let bw = x1 / 8 - bx0 + 1;
            let bh = y1 / 8 - by0 + 1;
            // Count directly into local rows for compact curves. Every sample
            // covers at least one cell, so the counter array stays bounded
            // even for long diagonals with mostly empty bounding boxes.
            if bw * bh <= self.samples.len() * 4 {
                let visit_rows = || {
                    self.samples.iter().enumerate().flat_map(|(index, sample)| {
                        let (x0, x1, y0, y1) = sample.window;
                        (y0 / 8..=(y1 - 1) / 8).map(move |by| {
                            let row = (by - by0) * bw;
                            (index, row + x0 / 8 - bx0..=row + (x1 - 1) / 8 - bx0)
                        })
                    })
                };
                let mut offsets = vec![0usize; bw * bh];
                for (_, range) in visit_rows() {
                    for count in &mut offsets[range] {
                        *count += 1;
                    }
                }
                let mut tiles = Vec::new();
                let mut end = 0;
                for (local, count) in offsets.iter_mut().enumerate() {
                    let start = end;
                    end += *count;
                    if *count != 0 {
                        tiles.push(Tile {
                            cell: (local / bw + by0) * blocks_w + local % bw + bx0,
                            start,
                            end,
                        });
                    }
                    *count = start;
                }
                let mut sample_indices = vec![0usize; end];
                // Replay the windows in decoder order instead of storing and
                // sorting an intermediate (cell, sample) pair for every hit.
                for (index, range) in visit_rows() {
                    for slot in &mut offsets[range] {
                        sample_indices[*slot] = index;
                        *slot += 1;
                    }
                }
                return TiledSpline {
                    plan: self,
                    tiles,
                    sample_indices,
                };
            }
        }
        let mut coverage = Vec::new();
        for (index, sample) in self.samples.iter().enumerate() {
            let (x0, x1, y0, y1) = sample.window;
            for by in y0 / 8..=(y1 - 1) / 8 {
                coverage.extend((x0 / 8..=(x1 - 1) / 8).map(|bx| (by * blocks_w + bx, index)));
            }
        }
        // The sample index is a secondary key: each pixel sees additions in
        // decoder order even though different blocks can be rendered separately.
        coverage.shared_sort();
        let mut tiles: Vec<Tile> = Vec::new();
        let mut sample_indices = Vec::with_capacity(coverage.len());
        for (cell, index) in coverage {
            if tiles.last().is_none_or(|tile| tile.cell != cell) {
                tiles.push(Tile {
                    cell,
                    start: sample_indices.len(),
                    end: sample_indices.len(),
                });
            }
            sample_indices.push(index);
            tiles.last_mut().unwrap().end += 1;
        }
        TiledSpline {
            plan: self,
            tiles,
            sample_indices,
        }
    }
}

pub(crate) struct Tile {
    pub(crate) cell: usize,
    start: usize,
    end: usize,
}

pub(crate) struct TiledSpline {
    plan: RenderPlan,
    pub(crate) tiles: Vec<Tile>,
    sample_indices: Vec<usize>,
}

/// Color alternatives share arc samples but can have different clipping
/// windows. Store the spatial weights over their union. A knot deletion
/// can also leave a prefix of the incumbent's samples unchanged.
#[derive(Default)]
pub(super) struct RenderWeights {
    entries: Vec<WeightWindow>,
    data: Vec<f32>,
}

struct WeightWindow {
    position: Point<f32>,
    amp: f32,
    inv_sigma: f32,
    x: usize,
    y: usize,
    stride: usize,
    height: usize,
    start: usize,
}

impl RenderWeights {
    /// Limit scratch per serial search, including sample descriptors.
    /// The extra vector on each side allows masked reads at tile edges.
    pub(super) fn prepare(&mut self, plans: &[TiledSpline]) -> bool {
        const LIMIT: usize = 1024 * 1024;
        let Some(first) = plans.first() else {
            return false;
        };
        let samples = &first.plan.samples;
        if samples.is_empty()
            || samples.len() > LIMIT / size_of::<WeightWindow>()
            || plans.iter().any(|p| p.plan.samples.len() != samples.len())
        {
            return false;
        }
        let max_weights = (LIMIT - samples.len() * size_of::<WeightWindow>()) / size_of::<f32>();
        self.entries.clear();
        let mut start = 8;
        for (i, sample) in samples.iter().enumerate() {
            let (mut x, mut right, mut y, mut bottom) = sample.window;
            for other in &plans[1..] {
                let (a, b, c, d) = other.plan.samples[i].window;
                x = x.min(a);
                right = right.max(b);
                y = y.min(c);
                bottom = bottom.max(d);
            }
            let stride = (right - x).next_multiple_of(4);
            let height = bottom - y;
            if height > max_weights.saturating_sub(start + 8) / stride {
                return false;
            }
            self.entries.push(WeightWindow {
                position: sample.position,
                amp: sample.amp,
                inv_sigma: sample.inv_sigma,
                x,
                y,
                stride,
                height,
                start,
            });
            start += stride * height;
        }
        // Only generate weights once the entire plan is known to fit.
        self.data.resize(start + 8, 0.0);
        for (entry, sample) in self.entries.iter().zip(samples) {
            let WeightWindow {
                x,
                y,
                stride,
                start,
                height,
                ..
            } = *entry;
            let out = &mut self.data[start..][..stride * height];
            (first.plan.kernels.fill_weights)(sample, x, y, stride, out);
        }
        true
    }

    #[inline]
    fn lookup(
        &self,
        index: usize,
        sample: &Sample,
        tx: usize,
        (x0, x1, y0, y1): (usize, usize, usize, usize),
    ) -> Option<(&[f32], usize)> {
        let entry = self.entries.get(index)?;
        if entry.position != sample.position
            || entry.amp.to_bits() != sample.amp.to_bits()
            || entry.inv_sigma.to_bits() != sample.inv_sigma.to_bits()
            || x0 < entry.x
            || x1 > entry.x + entry.stride
            || y0 < entry.y
            || y1 > entry.y + entry.height
        {
            return None;
        }
        // Anchor reads at the tile origin. Up to seven masked lanes may
        // precede or follow a row, including the first and last rows.
        let offset = entry.start + (y0 - entry.y) * entry.stride + tx - entry.x;
        Some((&self.data[offset..], entry.stride))
    }
}

impl TiledSpline {
    pub(crate) fn bounds(&self) -> Option<PixelBox> {
        self.plan.bounds
    }

    #[cfg(test)]
    pub(crate) fn draw(&self, image: &mut Image3F, sign: f32) {
        self.plan.draw(image, sign);
    }

    pub(crate) fn draw_tile(&self, tile: &Tile, pixels: &mut [[f32; 64]; 3], sign: f32) {
        self.draw_weighted(tile, pixels, sign, None);
    }

    pub(super) fn draw_weighted(
        &self,
        tile: &Tile,
        pixels: &mut [[f32; 64]; 3],
        sign: f32,
        weights: Option<&RenderWeights>,
    ) {
        debug_assert!(weights.is_none() || sign.abs() == 1.0);
        let blocks_w = self.plan.width.div_ceil(8);
        let (tx, ty) = (tile.cell % blocks_w * 8, tile.cell / blocks_w * 8);
        if let Some(dot) = &self.plan.dot {
            let (sx0, sy0, sx1, sy1) = self.plan.bounds.unwrap();
            let (x0, x1) = (sx0.max(tx), (sx1 + 1).min(tx + 8));
            for y in sy0.max(ty)..(sy1 + 1).min(ty + 8) {
                let start = (y - ty) * 8 + x0 - tx;
                let end = start + x1 - x0;
                let [rx, ry, rb] = &mut *pixels;
                dot.row(
                    y,
                    x0,
                    [
                        &mut rx[start..end],
                        &mut ry[start..end],
                        &mut rb[start..end],
                    ],
                    sign,
                );
            }
            return;
        }
        for &index in &self.sample_indices[tile.start..tile.end] {
            let sample = &self.plan.samples[index];
            let (sx0, sx1, sy0, sy1) = sample.window;
            let (x0, x1) = (sx0.max(tx), sx1.min(tx + 8));
            let (y0, y1) = (sy0.max(ty), sy1.min(ty + 8));
            let bounds = (x0, x1, y0, y1);
            if let Some(cached) = weights.and_then(|cache| cache.lookup(index, sample, tx, bounds))
            {
                // Multiplication by the sign is exact and can be applied to
                // the color, leaving the cached magnitude valid in both directions.
                (self.plan.kernels.render_cached_tile)(
                    sample, tx, ty, bounds, pixels, sign, cached,
                );
            } else {
                (self.plan.kernels.render_tile)(sample, tx, ty, bounds, pixels, sign);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_trials_match_decoded_atlas_at_every_block_alignment() {
        let ctx = EncodingContext::default();
        let (w, h) = (47, 39);
        for sigma in [-11, -10, -4, -1, 1, 4, 10, 11] {
            // The bright, wide case also exercises heap scratch for templates
            // larger than the constructor's inline capacity.
            for level in [3, 10, 17, 30] {
                let template = Arc::new(super::super::dots::DotTemplate::new(
                    ctx.spline_kernels,
                    (sigma, level, -3, 2),
                ));
                for y in 0..8 {
                    for x in 0..8 {
                        let center = Point::new(16 + x, 16 + y);
                        let atlas = super::super::dots::build_dot_patches(
                            ctx.spline_kernels,
                            &[super::super::dots::Dot {
                                center,
                                key: template.key,
                            }],
                        );
                        let mut expected = Image3F::new(w, h);
                        for reference in atlas.references() {
                            for (px, py) in reference.positions {
                                for j in 0..reference.height {
                                    for i in 0..reference.width {
                                        let k = (reference.atlas_y + j) * atlas.width
                                            + reference.atlas_x
                                            + i;
                                        let y = atlas.atlas[0][k];
                                        expected.plane_row_mut(0, py + j)[px + i] -=
                                            atlas.atlas[1][k] as f32 / 4096.0;
                                        expected.plane_row_mut(1, py + j)[px + i] -=
                                            y as f32 / 512.0;
                                        expected.plane_row_mut(2, py + j)[px + i] -=
                                            (atlas.atlas[2][k] + y) as f32 / 256.0;
                                    }
                                }
                            }
                        }
                        let mut actual = Image3F::new(w, h);
                        let plan = RenderPlan::dot(&ctx, center, template.clone(), w, h).tiled();
                        for tile in &plan.tiles {
                            let mut pixels = [[0.; 64]; 3];
                            plan.draw_tile(tile, &mut pixels, -1.0);
                            let (bx, by) =
                                (tile.cell % w.div_ceil(8) * 8, tile.cell / w.div_ceil(8) * 8);
                            for c in 0..3 {
                                for j in 0..8.min(h - by) {
                                    let width = 8.min(w - bx);
                                    actual.plane_row_mut(c, by + j)[bx..bx + width]
                                        .copy_from_slice(&pixels[c][j * 8..j * 8 + width]);
                                }
                            }
                        }
                        for c in 0..3 {
                            assert_eq!(actual.plane_data(c), expected.plane_data(c));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn render_row_matches_scalar_for_all_alignments_and_tails() {
        let ctx = EncodingContext::default();
        for x0 in [
            3,
            16_777_215,
            16_777_217,
            crate::encode_image::MAX_DIMENSION - 32,
        ] {
            for inv_sigma in [-1.7, 0.31] {
                for dy in [-0.0, 2.375] {
                    let sample = Sample {
                        position: Point::new(x0 as f32 + 0.35, 0.0),
                        color: [-0.013, 0.071, 0.017],
                        inv_sigma,
                        amp: -0.12,
                        window: (0, 0, 0, 0),
                    };
                    for start in 0..8 {
                        for len in 0..=25 {
                            let end = start + len;
                            let mut expected: [[f32; 40]; 3] = std::array::from_fn(|c| {
                                std::array::from_fn(|i| (i * 19 + c * 7) as f32 * 0.003 - 0.3)
                            });
                            let mut actual = expected;
                            let [rx, ry, rb] = &mut expected;
                            sample.scalar_row(
                                dy,
                                x0,
                                [
                                    &mut rx[start..end],
                                    &mut ry[start..end],
                                    &mut rb[start..end],
                                ],
                                sample.amp,
                            );
                            let [rx, ry, rb] = &mut actual;
                            (ctx.spline_kernels.render_row)(
                                &sample,
                                dy,
                                x0,
                                [
                                    &mut rx[start..end],
                                    &mut ry[start..end],
                                    &mut rb[start..end],
                                ],
                                sample.amp,
                            );
                            for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "x0={x0}, start={start}, len={len}, inv_sigma={inv_sigma}, dy={dy}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn clipped_tile_matches_rendered_rows_at_every_width() {
        let ctx = EncodingContext::default();
        let kernels = ctx.spline_kernels;
        for tx in [8, 16_777_216] {
            let ty = 16;
            let sample = Sample {
                position: Point::new(tx as f32 + 3.35, ty as f32 + 4.25),
                color: [-0.013, 0.071, 0.017],
                inv_sigma: 0.83,
                amp: 0.42,
                window: (tx, tx + 8, ty, ty + 8),
            };
            for left in 0..8 {
                for end in left + 1..=8 {
                    for sign in [-1.0, 1.0] {
                        let mut actual: [[f32; 64]; 3] = std::array::from_fn(|c| {
                            std::array::from_fn(|i| (i * 19 + c * 7) as f32 * 0.003 - 0.3)
                        });
                        // Masked lanes may read padding or a neighboring row.
                        // Use NaN padding and signed zero to catch stray writes.
                        actual[1].fill(-0.0);
                        let mut cached = actual;
                        let mut expected = actual;
                        let bounds = (tx + left, tx + end, ty + 1, ty + 7);
                        (kernels.render_tile)(&sample, tx, ty, bounds, &mut actual, sign);
                        let stride = (end - left).next_multiple_of(4);
                        let mut data = [f32::NAN; 64];
                        (kernels.fill_weights)(
                            &sample,
                            bounds.0,
                            bounds.2,
                            stride,
                            &mut data[left..][..6 * stride],
                        );
                        (kernels.render_cached_tile)(
                            &sample,
                            tx,
                            ty,
                            bounds,
                            &mut cached,
                            sign,
                            (&data, stride),
                        );
                        assert_eq!(
                            actual.map(|p| p.map(f32::to_bits)),
                            cached.map(|p| p.map(f32::to_bits)),
                            "cached tx={tx}, columns {left}..{end}, sign={sign}"
                        );
                        for y in 1..7 {
                            let [x, luma, b] = &mut expected;
                            let range = y * 8 + left..y * 8 + end;
                            sample.row(
                                kernels.render_row,
                                ty + y,
                                tx + left,
                                [
                                    &mut x[range.clone()],
                                    &mut luma[range.clone()],
                                    &mut b[range],
                                ],
                                sign,
                            );
                        }
                        assert_eq!(
                            actual.map(|p| p.map(f32::to_bits)),
                            expected.map(|p| p.map(f32::to_bits)),
                            "tx={tx}, columns {left}..{end}, sign={sign}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shared_weights_match_direct_draws_across_colors_and_edits() {
        let ctx = EncodingContext::default();
        let plan = |sp: &QuantizedSpline| {
            RenderPlan::new(&ctx, sp, super::super::QUANT_ADJUST, 137, 91).tiled()
        };
        let mut sp = QuantizedSpline {
            points: vec![
                Point::new(0, 1),
                Point::new(13, 7),
                Point::new(36, 31),
                Point::new(57, 66),
                Point::new(68, 74),
                Point::new(103, 50),
                Point::new(136, 89),
            ],
            dct: [[0; 32]; 4],
        };
        sp.dct[1][0] = 2;
        sp.dct[2][1] = -3;
        sp.dct[3][0] = 6;
        let faint = plan(&sp);
        sp.dct[0][0] = -5;
        sp.dct[1][0] = 45;
        sp.dct[1][3] = -8;
        let bright = plan(&sp);
        assert!(
            faint
                .plan
                .samples
                .iter()
                .zip(&bright.plan.samples)
                .any(|(a, b)| a.window != b.window)
        );
        let mut weights = RenderWeights::default();
        let colors = [faint, bright];
        assert!(weights.prepare(&colors));

        let check = |plan: &TiledSpline, weights: &RenderWeights| {
            for tile in &plan.tiles {
                for sign in [-1.0, 1.0] {
                    let mut expected: [[f32; 64]; 3] = std::array::from_fn(|c| {
                        std::array::from_fn(|i| ((i * 13 + c * 5) % 67) as f32 * 0.001)
                    });
                    let mut actual = expected;
                    plan.draw_tile(tile, &mut expected, sign);
                    plan.draw_weighted(tile, &mut actual, sign, Some(weights));
                    assert_eq!(
                        actual.map(|p| p.map(f32::to_bits)),
                        expected.map(|p| p.map(f32::to_bits)),
                        "tile {}, sign {sign}",
                        tile.cell
                    );
                }
            }
        };
        for color in &colors {
            check(color, &weights);
        }
        assert!(weights.prepare(&colors[..1]));
        check(&colors[1], &weights);
        sp.points.remove(4);
        let edited = plan(&sp);
        check(&edited, &weights);
        sp.dct[3][1] = -1;
        check(&plan(&sp), &weights);
    }

    #[test]
    fn tile_binning_preserves_sorted_coverage_and_sample_order() {
        let ctx = EncodingContext::default();
        // Exercise the threshold, a nonzero tile origin, clipped edge tiles,
        // empty cells inside dense bins, and a large sparse bounding rectangle.
        for (count, sparse) in [(0, false), (2, false), (3, false), (4, false), (257, true)] {
            let width = 263usize;
            let blocks_w = width.div_ceil(8);
            let mut plan = RenderPlan {
                samples: Vec::new(),
                dot: None,
                bounds: None,
                width,
                kernels: ctx.spline_kernels,
            };
            for i in 0..count {
                let (x, y) = if i % 2 == 0 {
                    if sparse { (8, 8) } else { (240, 32) }
                } else if sparse {
                    (256, 576)
                } else {
                    (256, 48)
                };
                let (x1, y1) = ((x + 11).min(width), y + 11);
                plan.samples.push(Sample {
                    position: Point::new(x as f32, y as f32),
                    color: [1.0; 3],
                    inv_sigma: 1.0,
                    amp: 1.0,
                    window: (x, x1, y, y1),
                });
                plan.bounds = Some(match plan.bounds {
                    None => (x, y, x1 - 1, y1 - 1),
                    Some(b) => (b.0.min(x), b.1.min(y), b.2.max(x1 - 1), b.3.max(y1 - 1)),
                });
            }
            // The original representation is sorted by (image block, sample).
            let mut expected = Vec::new();
            for (index, sample) in plan.samples.iter().enumerate() {
                let (x0, x1, y0, y1) = sample.window;
                for by in y0 / 8..=(y1 - 1) / 8 {
                    for bx in x0 / 8..=(x1 - 1) / 8 {
                        expected.push((by * blocks_w + bx, index));
                    }
                }
            }
            expected.shared_sort();
            if let Some((x0, y0, x1, y1)) = plan.bounds {
                let cells = (x1 / 8 - x0 / 8 + 1) * (y1 / 8 - y0 / 8 + 1);
                assert_eq!(cells > count * 4, sparse || count == 2);
            }
            let tiled = plan.tiled();
            let mut actual = Vec::new();
            let mut end = 0;
            for tile in &tiled.tiles {
                assert_eq!(tile.start, end);
                assert!(tile.start < tile.end);
                actual.extend(
                    tiled.sample_indices[tile.start..tile.end]
                        .iter()
                        .map(|&i| (tile.cell, i)),
                );
                end = tile.end;
            }
            assert_eq!(end, tiled.sample_indices.len());
            assert_eq!(actual, expected, "count={count}, sparse={sparse}");
        }
    }
}
