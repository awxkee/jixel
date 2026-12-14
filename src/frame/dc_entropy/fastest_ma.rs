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
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * // ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * // WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

use super::super::dc_tokens::clamped_gradient;
use crate::dc_group_data::DcGroupData;

/// Two-split tree fitted to the actual codestream sizes of the Fastest MA budgets.
pub(super) fn prefer_deeper_tree(groups: &[DcGroupData]) -> bool {
    // Fractions are expressed in units of 1/1024, with the same floor as training.
    let flat_x = sampled_fraction(groups, 0, |_, west, north, northwest| {
        west == north && north == northwest
    });
    flat_x > 400
        && sampled_fraction(groups, 2, |center, west, north, northwest| {
            center == clamped_gradient(north, west, northwest)
        }) <= 816
}

fn sampled_fraction(
    groups: &[DcGroupData],
    channel: usize,
    matches: impl Fn(i32, i32, i32, i32) -> bool,
) -> usize {
    const MAX_GROUPS: usize = 8;
    const DRAWS_PER_GROUP: usize = 64;
    let group_step = groups.len().div_ceil(MAX_GROUPS).max(1);
    // Reset the sampler per channel to reproduce the training positions.
    let mut state = 0xc70f_a398_77d1_067d_u64;
    let mut hits = 0;
    let mut count = 0;
    for group in groups.iter().step_by(group_step) {
        let plane = group.quant_dc.plane(channel);
        let (width, height) = (plane.xsize(), plane.ysize());
        if width < 2 || height < 2 {
            continue;
        }
        let samples = plane.as_slice();
        let interior_width = width - 1;
        let interior_len = interior_width * (height - 1);
        for _ in 0..DRAWS_PER_GROUP {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let pos = (state >> 32) as usize % interior_len;
            let i = width + 1 + (pos / interior_width) * width + pos % interior_width;
            hits += usize::from(matches(
                i32::from(samples[i]),
                i32::from(samples[i - 1]),
                i32::from(samples[i - width]),
                i32::from(samples[i - width - 1]),
            ));
        }
        count += DRAWS_PER_GROUP;
    }
    hits * 1024 / count.max(1)
}

#[cfg(test)]
#[test]
fn deepest_budget_requires_flat_x_and_missed_b_gradient() {
    let mut groups = [DcGroupData::new(31, 19).unwrap()];
    assert!(!prefer_deeper_tree(&groups));

    for channel in [2, 0] {
        for y in 0..19 {
            let row = groups[0].quant_dc.plane_row_mut(channel, y);
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = ((x + y) % 2) as i16;
            }
        }
        assert_eq!(prefer_deeper_tree(&groups), channel == 2);
    }
}
