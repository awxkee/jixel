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

use crate::bit_writer::BitWriter;

// Self-correcting Weighted Predictor (WP), bit-faithful to libjxl's
// `weighted::State` in context_predict.h.
const WP_EXTRA_BITS: i64 = 3;
const WP_PRED_ROUND: i64 = ((1 << WP_EXTRA_BITS) >> 1) - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WpParams {
    /// Sub-predictor weights (4 bits each).
    pub(crate) w: [u32; 4],
    /// Error weights p1, p2, p3a..p3e (5 bits each).
    pub(crate) p: [i64; 7],
}

impl WpParams {
    pub(crate) const PRESETS: [Self; 4] = [
        // libjxl mode 0: lossless16 and the bitstream default.
        Self {
            w: [0xd, 0xc, 0xc, 0xc],
            p: [16, 10, 7, 7, 7, 0, 0],
        },
        // libjxl mode 1: default lossless8.
        Self {
            w: [0xd, 0xc, 0xc, 0xb],
            p: [8, 8, 4, 0, 3, 23, 2],
        },
        // libjxl mode 2: west-oriented lossless8.
        Self {
            w: [0xd, 0xc, 0xd, 0xc],
            p: [10, 9, 7, 0, 0, 16, 9],
        },
        // libjxl mode 3: north-oriented lossless8.
        Self {
            w: [0xd, 0xd, 0xc, 0xc],
            p: [16, 8, 0, 16, 0, 23, 0],
        },
    ];
    pub(crate) const DEFAULT: Self = Self::PRESETS[0];
}

pub(crate) fn write_wp_header(params: WpParams, writer: &mut BitWriter) {
    if params == WpParams::DEFAULT {
        writer.write(1, 1);
        return;
    }
    writer.write(1, 0);
    for &param in &params.p {
        writer.write(5, param as u64);
    }
    for &weight in &params.w {
        writer.write(4, weight as u64);
    }
}

// divlookup[i] = (1<<24)/(i+1)
static WP_DIV: [u32; 64] = [
    16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152, 1864135, 1677721,
    1525201, 1398101, 1290555, 1198372, 1118481, 1048576, 986895, 932067, 883011, 838860, 798915,
    762600, 729444, 699050, 671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288, 508400,
    493447, 479349, 466033, 453438, 441505, 430185, 419430, 409200, 399457, 390167, 381300, 372827,
    364722, 356962, 349525, 342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593, 294337,
    289262, 284359, 279620, 275036, 270600, 266305, 262144,
];

// One row for each maximum weight used by the four built-in presets.
const WP_TABLE_SIZE: usize = 512;
type WeightTables = [&'static [u32; WP_TABLE_SIZE]; 4];

#[derive(Clone, PartialEq)]
pub(crate) struct WpState {
    xsize: usize,
    pred_errors: [Vec<u32>; 4],
    error: Vec<i64>,
    prediction: [i64; 4],
    pred: i64,
    /// libjxl property kWPProp (p[15]): the signed neighbor WP-error with the
    /// largest absolute value among {W, N, NW, NE}. Set on each prediction.
    pub(crate) wp_prop: i64,
    params: WpParams,
    weight_tables: Option<WeightTables>,
}

#[derive(Clone, Copy)]
pub(crate) struct WpRowOffsets {
    current: usize,
    previous: usize,
}

/// What one `update` records for its sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WpUpdate {
    error: i64,
    pred_errors: [u32; 4],
}

/// The sub-predictions behind one `predict`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WpPrediction {
    pred: i64,
    prediction: [i64; 4],
}

#[derive(Clone, Copy)]
pub(crate) struct WpNeighbors {
    pub(crate) north: i64,
    pub(crate) west: i64,
    pub(crate) north_east: i64,
    pub(crate) north_west: i64,
    pub(crate) north_north: i64,
}

impl WpState {
    pub(crate) fn new(xsize: usize) -> Self {
        Self::with_params(xsize, WpParams::DEFAULT)
    }

    pub(crate) fn with_params(xsize: usize, params: WpParams) -> Self {
        let n = (xsize + 2) * 2;
        Self {
            xsize,
            weight_tables: Self::weight_tables(params.w),
            pred_errors: [vec![0u32; n], vec![0u32; n], vec![0u32; n], vec![0u32; n]],
            error: vec![0i64; n],
            prediction: [0; 4],
            pred: 0,
            wp_prop: 0,
            params,
        }
    }

    pub(crate) fn reset(&mut self, xsize: usize, params: WpParams) {
        let n = (xsize + 2) * 2;
        for errors in &mut self.pred_errors {
            errors.resize(n, 0);
            errors.fill(0);
        }
        self.error.resize(n, 0);
        self.error.fill(0);
        self.xsize = xsize;
        self.params = params;
        self.weight_tables = Self::weight_tables(params.w);
        self.prediction = [0; 4];
        self.pred = 0;
        self.wp_prop = 0;
    }

    #[inline]
    fn add_bits(x: i64) -> i64 {
        x << WP_EXTRA_BITS
    }

    #[inline]
    const fn floor_log2(x: u64) -> u32 {
        debug_assert!(x >= 1);
        63 - x.leading_zeros()
    }

    #[inline]
    const fn error_weight(x: u64, maxweight: u32) -> u32 {
        let mut shift = Self::floor_log2(x + 1) as i32 - 5;
        if shift < 0 {
            shift = 0;
        }
        // x < 2^(shift + 6), so the index is below 64 and the mask is a no-op.
        4 + (((maxweight as u64 * WP_DIV[(x >> shift) as usize & 63] as u64) >> shift) as u32)
    }

    // Resolve the four lookups once per parameter set. Custom weights
    // outside the table and large sums use the original calculation.
    fn weight_tables(w: [u32; 4]) -> Option<WeightTables> {
        const { assert!(WP_TABLE_SIZE.is_power_of_two()) };
        static TABLE: [[u32; WP_TABLE_SIZE]; 3] = {
            let mut table = [[0; WP_TABLE_SIZE]; 3];
            let mut i = 0;
            while i < WP_TABLE_SIZE {
                table[0][i] = WpState::error_weight(i as u64, 11);
                table[1][i] = WpState::error_weight(i as u64, 12);
                table[2][i] = WpState::error_weight(i as u64, 13);
                i += 1;
            }
            table
        };
        w.iter()
            .all(|v| (11..=13).contains(v))
            .then(|| w.map(|v| &TABLE[v as usize - 11]))
    }

    #[inline(always)]
    fn weights(&self, sums: [u64; 4]) -> [u32; 4] {
        if let Some(tables) = &self.weight_tables
            && (sums[0] | sums[1] | sums[2] | sums[3]) < WP_TABLE_SIZE as u64
        {
            std::array::from_fn(|i| tables[i][sums[i] as usize & (WP_TABLE_SIZE - 1)])
        } else {
            std::array::from_fn(|i| Self::error_weight(sums[i], self.params.w[i]))
        }
    }

    #[inline]
    fn weighted_average(pred: &[i64; 4], w_in: &[u32; 4]) -> i64 {
        let mut weight_sum: u32 = w_in.iter().sum();
        let log_weight = Self::floor_log2(weight_sum as u64);
        let mut w = [0u32; 4];
        weight_sum = 0;
        for i in 0..4 {
            w[i] = w_in[i] >> (log_weight - 4);
            weight_sum += w[i];
        }
        let mut sum: i64 = (weight_sum as i64 >> 1) - 1;
        for i in 0..4 {
            sum += pred[i] * w[i] as i64;
        }
        // Normalized weights total 13..=31 (every weight is at least 4), so
        // the mask is a no-op.
        (sum * WP_DIV[(weight_sum - 1) as usize & 63] as i64) >> 24
    }

    #[inline]
    pub(crate) fn row_offsets(&self, y: usize) -> WpRowOffsets {
        let second = self.xsize + 2;
        if y & 1 == 1 {
            WpRowOffsets {
                current: 0,
                previous: second,
            }
        } else {
            WpRowOffsets {
                current: second,
                previous: 0,
            }
        }
    }

    #[inline(always)]
    fn predict_with_row<const FLAT_SHORTCUT: bool>(
        &mut self,
        x: usize,
        row: WpRowOffsets,
        n: WpNeighbors,
    ) -> (i64, bool) {
        self.check_slot(x, row);
        // SAFETY: `check_slot` bounds every slot read below.
        let error = |i: usize| unsafe { *self.error.get_unchecked(i) };
        let pred_error = |p: usize, i: usize| unsafe { *self.pred_errors[p].get_unchecked(i) };
        let pos_n = row.previous + x;
        let pos_ne = if x < self.xsize - 1 { pos_n + 1 } else { pos_n };
        let pos_nw = if x > 0 { pos_n - 1 } else { pos_n };
        let te_w = if x == 0 {
            0
        } else {
            error(row.current + x - 1)
        };
        let te_n = error(pos_n);
        let te_nw = error(pos_nw);
        let te_ne = error(pos_ne);
        // Equal neighbors and zero WP errors make every subprediction equal.
        // Normalized weights total 13..=31; within +/-65536 fixed-point units
        // the reciprocal's truncation error stays below its rounding bias, so
        // the weighted average and clamped prediction equal `common` exactly.
        // Use this shortcut for MA and palette traversals: checking it in general
        // prediction loops costs more than it saves on photographic inputs.
        // Combine the four neighbor comparisons and four error checks
        // into one zero test. XOR also handles negative samples exactly.
        let errors = te_w | te_n | te_nw | te_ne;
        let differences = (n.north ^ n.west)
            | (n.north ^ n.north_east)
            | (n.north ^ n.north_west)
            | (n.north ^ n.north_north);
        if FLAT_SHORTCUT && (errors | differences) == 0 && (-8192..=8192).contains(&n.north) {
            let common = Self::add_bits(n.north);
            self.prediction = [common; 4];
            self.pred = common;
            self.wp_prop = 0;
            return (n.north, true);
        }
        let sums = std::array::from_fn(|i| {
            pred_error(i, pos_n) as u64
                + pred_error(i, pos_ne) as u64
                + pred_error(i, pos_nw) as u64
        });
        let weights = self.weights(sums);
        let an = Self::add_bits(n.north);
        let aw = Self::add_bits(n.west);
        let ane = Self::add_bits(n.north_east);
        let anw = Self::add_bits(n.north_west);
        let ann = Self::add_bits(n.north_north);
        // Compare independent pairs first, keeping the earlier neighbor
        // on ties in the original W, N, NW, NE order.
        let larger = |a: i64, b: i64| if a.abs() >= b.abs() { a } else { b };
        self.wp_prop = larger(larger(te_w, te_n), larger(te_nw, te_ne));
        let s_wn = te_n + te_w;
        self.prediction[0] = aw + ane - an;
        self.prediction[1] = an - (((s_wn + te_ne) * self.params.p[0]) >> 5);
        self.prediction[2] = aw - (((s_wn + te_nw) * self.params.p[1]) >> 5);
        self.prediction[3] = an
            - ((te_nw * self.params.p[2]
                + te_n * self.params.p[3]
                + te_ne * self.params.p[4]
                + (ann - an) * self.params.p[5]
                + (anw - aw) * self.params.p[6])
                >> 5);
        let pred = Self::weighted_average(&self.prediction, &weights);
        if ((te_n ^ te_w) | (te_n ^ te_nw)) > 0 {
            self.pred = pred;
            ((pred + WP_PRED_ROUND) >> WP_EXTRA_BITS, false)
        } else {
            let mx = aw.max(ane).max(an);
            let mn = aw.min(ane).min(an);
            let predc = pred.max(mn).min(mx);
            self.pred = predc;
            ((predc + WP_PRED_ROUND) >> WP_EXTRA_BITS, false)
        }
    }

    /// Every buffer holds two rows of `xsize + 2` slots (`with_params`,
    /// `reset`) and `row_offsets` starts rows at 0 or `xsize + 2`. With
    /// `x < xsize` every slot at `x - 1..=x + 1` of either row is in bounds.
    #[inline(always)]
    fn check_slot(&self, x: usize, row: WpRowOffsets) {
        assert!(x < self.xsize && row.previous.max(row.current) <= self.xsize + 2);
    }

    #[inline(always)]
    fn update_with_row(&mut self, val: i64, x: usize, row: WpRowOffsets) {
        self.install_with_row(Self::update_for(self.last_prediction(), val), x, row);
    }

    /// Record `update` as row `y`'s state at `x`: what [`Self::update`]
    /// writes for the sample whose `predict` produced `update`.
    #[inline]
    pub(crate) fn install_update(&mut self, update: WpUpdate, x: usize, y: usize) {
        self.install_with_row(update, x, self.row_offsets(y));
    }

    #[inline(always)]
    fn install_with_row(&mut self, update: WpUpdate, x: usize, row: WpRowOffsets) {
        self.check_slot(x, row);
        // SAFETY: `check_slot` bounds both slots.
        unsafe {
            *self.error.get_unchecked_mut(row.current + x) = update.error;
            for (errors, &error) in self.pred_errors.iter_mut().zip(&update.pred_errors) {
                *errors.get_unchecked_mut(row.current + x) = error;
                let slot = errors.get_unchecked_mut(row.previous + x + 1);
                *slot = slot.wrapping_add(error);
            }
        }
    }

    /// Resume row `y` in front of column `x` on a state whose rows above are
    /// complete: `next` is the state the unchanged row leaves behind (the
    /// start of row `y + 1`). The cells before `x` take their records from
    /// it, with the sums they left in the row above.
    #[cfg(feature = "extraslow")]
    pub(crate) fn enter_row(&mut self, next: &WpState, y: usize, x: usize) {
        let row = self.row_offsets(y);
        let cur = row.current..row.current + x;
        self.error[cur.clone()].copy_from_slice(&next.error[cur.clone()]);
        for (errors, from) in self.pred_errors.iter_mut().zip(&next.pred_errors) {
            errors[cur.clone()].copy_from_slice(&from[cur.clone()]);
            for j in 0..x {
                let slot = &mut errors[row.previous + j + 1];
                *slot = slot.wrapping_add(from[row.current + j]);
            }
        }
    }

    /// Complete row `y` from column `x` with the records of `next`, the
    /// state the unchanged row leaves behind.
    #[cfg(feature = "extraslow")]
    pub(crate) fn leave_row(&mut self, next: &WpState, y: usize, x: usize) {
        let row = self.row_offsets(y);
        let cur = row.current + x..row.current + self.xsize;
        self.error[cur.clone()].copy_from_slice(&next.error[cur.clone()]);
        for (errors, from) in self.pred_errors.iter_mut().zip(&next.pred_errors) {
            errors[cur.clone()].copy_from_slice(&from[cur.clone()]);
        }
    }

    /// The sub-predictions behind the last `predict`.
    #[inline(always)]
    pub(crate) fn last_prediction(&self) -> WpPrediction {
        WpPrediction {
            pred: self.pred,
            prediction: self.prediction,
        }
    }

    /// What `update` records for `val` after `prediction`.
    #[inline(always)]
    pub(crate) fn update_for(prediction: WpPrediction, val: i64) -> WpUpdate {
        let valb = Self::add_bits(val);
        WpUpdate {
            error: prediction.pred - valb,
            pred_errors: std::array::from_fn(|i| {
                (((prediction.prediction[i] - valb).abs() + WP_PRED_ROUND) >> WP_EXTRA_BITS) as u32
            }),
        }
    }

    /// The previous row's sub-predictor error slots that row `y`'s updates
    /// accumulate into, one per column, saved so the row can be predicted
    /// again from its start after [`Self::restore_row_base`].
    pub(crate) fn save_row_base(&self, y: usize, into: &mut Vec<[u32; 4]>) {
        let row = self.row_offsets(y);
        into.clear();
        into.extend(
            (0..self.xsize).map(|x| std::array::from_fn(|i| self.pred_errors[i][row.previous + x])),
        );
    }

    pub(crate) fn restore_row_base(&mut self, y: usize, base: &[[u32; 4]]) {
        let row = self.row_offsets(y);
        for (x, slots) in base.iter().enumerate() {
            for (errors, &slot) in self.pred_errors.iter_mut().zip(slots) {
                errors[row.previous + x] = slot;
            }
        }
    }

    /// Install one path's updates at `x - 1` and `x - 2` as row `y`'s state
    /// over the row's saved `base`, so `predict` at `x` continues that path.
    #[inline]
    pub(crate) fn stage_path(
        &mut self,
        x: usize,
        y: usize,
        base: &[[u32; 4]],
        west: Option<WpUpdate>,
        west2: Option<WpUpdate>,
    ) {
        let row = self.row_offsets(y);
        if let Some(west) = west {
            self.error[row.current + x - 1] = west.error;
            for (i, errors) in self.pred_errors.iter_mut().enumerate() {
                errors[row.previous + x] = base[x][i].wrapping_add(west.pred_errors[i]);
            }
        }
        if let Some(west2) = west2 {
            for (i, errors) in self.pred_errors.iter_mut().enumerate() {
                errors[row.previous + x - 1] = base[x - 1][i].wrapping_add(west2.pred_errors[i]);
            }
        }
    }

    /// Complete one sequential WP state transition using row offsets already
    /// selected by the caller's row kernel.
    /// Share the full transition across typed row kernels and border handlers;
    /// the private helpers stay fused within this operation.
    pub(crate) fn predict_and_update(
        &mut self,
        val: i64,
        x: usize,
        row: WpRowOffsets,
        neighbors: WpNeighbors,
    ) -> i64 {
        let (prediction, _) = self.predict_with_row::<false>(x, row, neighbors);
        self.update_with_row(val, x, row);
        prediction
    }

    /// MA and palette traversals benefit from the exact flat-span shortcut.
    pub(crate) fn predict_and_update_flat(
        &mut self,
        val: i64,
        x: usize,
        row: WpRowOffsets,
        neighbors: WpNeighbors,
    ) -> i64 {
        self.predict_and_update_flat_inlined(val, x, row, neighbors)
    }

    #[inline(always)]
    pub(crate) fn predict_and_update_flat_inlined(
        &mut self,
        val: i64,
        x: usize,
        row: WpRowOffsets,
        neighbors: WpNeighbors,
    ) -> i64 {
        self.predict_and_update_detect_flat(val, x, row, neighbors)
            .0
    }

    /// The flag certifies that every subprediction equals the sample,
    /// all five neighbors equal it and all four incoming errors are zero.
    #[inline(always)]
    pub(crate) fn predict_and_update_detect_flat(
        &mut self,
        val: i64,
        x: usize,
        row: WpRowOffsets,
        neighbors: WpNeighbors,
    ) -> (i64, bool) {
        let (prediction, flat) = self.predict_with_row::<true>(x, row, neighbors);
        let exact = flat && prediction == val;
        if exact {
            // The shortcut makes all four predictions exactly val << 3.
            // Clear the current errors; adding zero to the north-east
            // subpredictor errors would leave that state unchanged.
            // SAFETY: the prediction checked this slot (`check_slot`).
            unsafe {
                *self.error.get_unchecked_mut(row.current + x) = 0;
                for errors in &mut self.pred_errors {
                    *errors.get_unchecked_mut(row.current + x) = 0;
                }
            }
        } else {
            self.update_with_row(val, x, row);
        }
        (prediction, exact)
    }

    /// Advance to the exclusive end of a flat run on this row. The pixel
    /// at `start - 1` must have returned true from `predict_and_update_detect_flat`.
    /// MA also needs the north neighbor two columns ahead, so leave
    /// the last two pixels to the ordinary loop.
    pub(crate) fn extend_flat_run<T: Copy>(
        &mut self,
        start: usize,
        row: WpRowOffsets,
        value: i64,
        current: &[T],
        north: &[T],
        north_north: &[T],
    ) -> usize
    where
        i64: From<T>,
    {
        // Reject short patches before setting up the scan.
        if start + 2 >= current.len()
            || i64::from(north[start + 1]) != value
            || i64::from(current[start]) != value
            || i64::from(current[start + 2]) != value
        {
            return start;
        }
        // The previous pixel certifies W, NW and N and their errors.
        // The guard established the first NE. Check NE's error, NN,
        // the sample, and the next NE to preserve the invariant.
        let incoming = &self.error[row.previous + start + 1..row.previous + current.len() - 1];
        let mut end = start;
        for (((&sample, &nn), &nee), &error) in current[start..]
            .iter()
            .zip(&north_north[start..])
            .zip(&north[start + 2..])
            .zip(incoming)
        {
            if (i64::from(sample) ^ value)
                | (i64::from(nn) ^ value)
                | (i64::from(nee) ^ value)
                | error
                != 0
            {
                break;
            }
            end += 1;
        }
        // Each ordinary update would store zero and add zero to the
        // previous row. The predictions and WP property stay unchanged.
        let range = row.current + start..row.current + end;
        self.error[range.clone()].fill(0);
        for errors in &mut self.pred_errors {
            errors[range.clone()].fill(0);
        }
        end
    }

    /// Compatibility API for callers that perform work between prediction and
    /// error-state update.
    #[inline]
    pub(crate) fn predict(
        &mut self,
        x: usize,
        y: usize,
        north: i64,
        west: i64,
        north_east: i64,
        north_west: i64,
        north_north: i64,
    ) -> i64 {
        self.predict_with_row::<false>(
            x,
            self.row_offsets(y),
            WpNeighbors {
                north,
                west,
                north_east,
                north_west,
                north_north,
            },
        )
        .0
    }

    #[inline]
    pub(crate) fn update(&mut self, val: i64, x: usize, y: usize) {
        self.update_with_row(val, x, self.row_offsets(y));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_error_weights_match_direct_calculation() {
        for w in WpParams::PRESETS
            .map(|p| p.w)
            .into_iter()
            .chain([[0, 11, 14, 15]])
        {
            let wp = WpState::with_params(
                1,
                WpParams {
                    w,
                    ..WpParams::DEFAULT
                },
            );
            for i in 0..=WP_TABLE_SIZE as u64 {
                for sums in [
                    [i, i, i, i],
                    [1, 4, 511, i],
                    [i, 1 << 24, u32::MAX as u64 * 3, 0],
                ] {
                    let expected = std::array::from_fn(|j| WpState::error_weight(sums[j], w[j]));
                    assert_eq!(wp.weights(sums), expected);
                }
            }
        }
    }

    #[test]
    fn equal_predictions_keep_the_exact_fixed_point_average() {
        for total in 13i64..=31 {
            let reciprocal = WP_DIV[total as usize - 1] as i64;
            for prediction in -65_536i64..=65_536 {
                let sum = prediction * total + (total >> 1) - 1;
                assert_eq!((sum * reciprocal) >> 24, prediction);
            }
        }
        let mut seed = 17u32;
        for _ in 0..10_000 {
            let weights: [u32; 4] = std::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                4 + seed % (15 << 24)
            });
            let sum: u32 = weights.iter().sum();
            let shift = WpState::floor_log2(sum as u64) - 4;
            let normalized: u32 = weights.iter().map(|w| w >> shift).sum();
            assert!((13..=31).contains(&normalized));
            for prediction in [-65_536, -1, 0, 1, 65_536] {
                assert_eq!(
                    WpState::weighted_average(&[prediction; 4], &weights),
                    prediction
                );
            }
        }
    }

    #[test]
    fn flat_detection_requires_matching_neighbors_and_zero_errors() {
        let mut wp = WpState::new(3);
        let row = wp.row_offsets(1);
        for value in [-8193i64, -8192, -1, 0, 8192, 8193] {
            for mask in 0..256 {
                let diff = |bit: u32| if mask & (1 << bit) == 0 { 0 } else { -1 };
                let neighbors = WpNeighbors {
                    north: value,
                    west: value ^ diff(0),
                    north_east: value ^ diff(1),
                    north_west: value ^ diff(2),
                    north_north: value ^ diff(3),
                };
                wp.error[row.current] = diff(4);
                wp.error[row.previous + 1] = diff(5);
                wp.error[row.previous] = diff(6);
                wp.error[row.previous + 2] = diff(7);
                let (_, flat) = wp.predict_with_row::<true>(1, row, neighbors);
                assert_eq!(flat, mask == 0 && (-8192..=8192).contains(&value));
            }
        }
    }

    #[test]
    fn signed_wp_property_keeps_the_first_maximum() {
        let mut wp = WpState::new(3);
        let row = wp.row_offsets(1);
        let neighbors = WpNeighbors {
            north: 0,
            west: 0,
            north_east: 0,
            north_west: 0,
            north_north: 0,
        };
        for (errors, expected) in [
            ([5, -5, -5, 5], 5),
            ([1, -5, 5, 5], -5),
            ([1, -2, 5, -5], 5),
            ([1, -2, 3, -5], -5),
        ] {
            wp.error[row.current] = errors[0];
            wp.error[row.previous + 1] = errors[1];
            wp.error[row.previous] = errors[2];
            wp.error[row.previous + 2] = errors[3];
            wp.predict_with_row::<true>(1, row, neighbors);
            assert_eq!(wp.wp_prop, expected);
        }
    }

    #[test]
    fn flat_shortcut_preserves_prediction_and_error_state() {
        for params in WpParams::PRESETS {
            for width in [1, 17] {
                for value in [-8193, -8192, -1, 0, 1, 8192, 8193, 65535] {
                    let mut general = WpState::with_params(width, params);
                    let mut ma = WpState::with_params(width, params);
                    for (i, errors) in general.pred_errors.iter_mut().enumerate() {
                        for (j, error) in errors.iter_mut().enumerate() {
                            *error = (i * 191 + j * 73) as u32;
                        }
                    }
                    ma.pred_errors.clone_from(&general.pred_errors);
                    for y in 0..8 {
                        for x in 0..width {
                            let delta = if (2..5).contains(&y) {
                                x as i64 * 31 + y as i64 * 17
                            } else {
                                0
                            };
                            let neighbors = WpNeighbors {
                                north: value,
                                west: value + delta,
                                north_east: value - delta,
                                north_west: value + delta * 2,
                                north_north: value - delta * 3,
                            };
                            assert_eq!(
                                ma.predict_and_update_flat(
                                    value + delta,
                                    x,
                                    ma.row_offsets(y),
                                    neighbors,
                                ),
                                general.predict_and_update(
                                    value + delta,
                                    x,
                                    general.row_offsets(y),
                                    neighbors,
                                )
                            );
                            assert_eq!(ma.pred, general.pred);
                            assert_eq!(ma.prediction, general.prediction);
                            assert_eq!(ma.wp_prop, general.wp_prop);
                            assert_eq!(ma.error, general.error);
                            assert_eq!(ma.pred_errors, general.pred_errors);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flat_run_matches_individual_updates_and_stops_at_incoming_error() {
        const WIDTH: usize = 25;
        for params in WpParams::PRESETS {
            for value in [-8192, -17, 0, 8192] {
                let samples = [value; WIDTH];
                let neighbors = WpNeighbors {
                    north: value,
                    west: value,
                    north_east: value,
                    north_west: value,
                    north_north: value,
                };
                for stop in [2, 15, WIDTH - 2] {
                    let mut bulk = WpState::with_params(WIDTH, params);
                    let row = bulk.row_offsets(2);
                    // Simulate stale slots from two rows ago and nonzero
                    // subpredictor errors even where WP was exact.
                    bulk.error[row.current + 2..row.current + WIDTH].fill(55);
                    for errors in &mut bulk.pred_errors {
                        errors.fill(123);
                    }
                    if stop < WIDTH - 2 {
                        bulk.error[row.previous + stop + 1] = 71;
                    }
                    let mut individual = bulk.clone();
                    assert_eq!(
                        bulk.predict_and_update_detect_flat(value, 1, row, neighbors),
                        (value, true)
                    );
                    let end = bulk.extend_flat_run(2, row, value, &samples, &samples, &samples);
                    assert_eq!(end, stop);
                    for x in 1..end {
                        individual.predict_and_update(value, x, row, neighbors);
                    }
                    assert!(bulk == individual);
                }
            }
        }
    }

    #[test]
    fn reset_matches_fresh_state_after_width_and_parameter_changes() {
        let mut reused = WpState::new(0);
        for (round, width) in [17, 3, 257, 1, 17].into_iter().enumerate() {
            let params = WpParams::PRESETS[round % WpParams::PRESETS.len()];
            reused.reset(width, params);
            let mut fresh = WpState::with_params(width, params);
            for y in 0..5 {
                for x in 0..width {
                    let value = (x * 37 + y * 101 + round * 17) as i64;
                    let neighbors = WpNeighbors {
                        north: value - 13,
                        west: value + 7,
                        north_east: value - 29,
                        north_west: value + 3,
                        north_north: value - 19,
                    };
                    assert_eq!(
                        reused.predict_and_update(value, x, reused.row_offsets(y), neighbors),
                        fresh.predict_and_update(value, x, fresh.row_offsets(y), neighbors)
                    );
                    assert_eq!(reused.wp_prop, fresh.wp_prop);
                }
            }
        }
    }
}
