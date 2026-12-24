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
//! Retain just the folded residual and WP leaf for reverse ANS coding.
//! Count while packing each channel, while its tokens are still local.

use super::super::WpContextTree;
use super::{
    BitWriter, CoderScratch, EntropyCode, FlatCoder, Histogram, ThreadPool, Token, uint_encode,
};
use crate::entropy::histogram_add;
use crate::lossless::lz77::write_literal_ans;
use crate::lossless::predictor::{WP_CONTEXT_BUCKETS, tokenize_channel_with_wp};

// Three planes of 18 buckets fit in six bits. WP can overshoot even in
// RGB8. Reserve one unused context for full-width exceptions.
const VALUE_BITS: u32 = 10;
const VALUES: usize = 1 << VALUE_BITS;
const ESCAPE: u16 = u16::MAX;
const _: () = assert!(3 * WP_CONTEXT_BUCKETS < (1 << (16 - VALUE_BITS)));

// The literal-only writer always uses the default HybridUint config.
// Share its split between prediction and the reverse pass.
static FIELDS: [(u8, u8, u8); VALUES] = {
    let mut entries = [(0, 0, 0); VALUES];
    let mut i = 0;
    while i < VALUES {
        let (s, n, b) = uint_encode(i as u32);
        entries[i] = (s as u8, n as u8, b as u8);
        i += 1;
    }
    entries
};

pub(super) struct Plane {
    packed: Vec<u16>,
    exceptions: Vec<Token>,
}

impl Plane {
    fn pack(tokens: &[Token], counts: &mut [Histogram]) -> Self {
        let mut packed = Vec::with_capacity(tokens.len());
        let mut exceptions = Vec::new();
        for &t in tokens {
            let hist = &mut counts[t.context as usize];
            if let Some(&(symbol, _, _)) = FIELDS.get(t.value as usize) {
                hist.counts[symbol as usize] += 1;
                packed.push(((t.context << VALUE_BITS) | t.value) as u16);
            } else {
                hist.counts[uint_encode(t.value).0 as usize] += 1;
                exceptions.push(t);
                packed.push(ESCAPE);
            }
        }
        Self { packed, exceptions }
    }

    #[inline]
    fn field(v: u16) -> (u32, (u32, u32, u32)) {
        let (s, n, b) = FIELDS[usize::from(v) & (VALUES - 1)];
        (
            u32::from(v) >> VALUE_BITS,
            (u32::from(s), u32::from(n), u32::from(b)),
        )
    }

    fn reversed(&self) -> impl Iterator<Item = (u32, (u32, u32, u32))> {
        let mut wide = self.exceptions.iter().rev();
        self.packed.iter().rev().map(move |&v| {
            if v == ESCAPE {
                let t = wide.next().unwrap();
                (t.context, uint_encode(t.value))
            } else {
                Self::field(v)
            }
        })
    }
}

pub(super) fn write(planes: &[Plane], code: &EntropyCode<'_>, out: &mut BitWriter) {
    if planes.iter().all(|p| p.exceptions.is_empty()) {
        let fields = planes
            .iter()
            .rev()
            .flat_map(|p| p.packed.iter().rev().map(|&v| Plane::field(v)));
        write_literal_ans(fields, code, out);
    } else {
        write_literal_ans(planes.iter().rev().flat_map(Plane::reversed), code, out);
    }
}

pub(super) fn collect(
    flat: &FlatCoder,
    tree: &WpContextTree,
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (Vec<Plane>, Vec<Histogram>) {
    assert!(tree.num_ctx <= 3 * WP_CONTEXT_BUCKETS);
    let n = flat.grid.num_groups() * 3;
    // A task retains only one uncompressed plane of at most 256x256 pixels.
    // Batch adjacent planes to bound the number of private histograms.
    let batch = n.div_ceil(pool.num_threads().saturating_mul(4));
    let batches = pool.steal_map(scratch, n.div_ceil(batch), |part, scratch| {
        let start = part * batch;
        let end = (start + batch).min(n);
        let mut counts = vec![Histogram::new(); tree.num_ctx];
        let mut planes = Vec::with_capacity(end - start);
        let mut tokens = Vec::new();
        for i in start..end {
            let c = i % 3;
            let (x, y, w, h) = flat.grid.rect(i / 3);
            tokens.clear();
            tokens.reserve(w * h);
            tokenize_channel_with_wp(
                flat.planes,
                None,
                flat.frame.xsize,
                x,
                y,
                w,
                h,
                3,
                flat.plane_predictors(),
                c,
                flat.frame.grad_pack_fn,
                &mut scratch.gradient,
                &mut tokens,
                flat.wp_params,
                Some(&tree.buckets[c]),
            );
            planes.push(Plane::pack(&tokens, &mut counts));
        }
        (planes, counts)
    });
    let mut counts = vec![Histogram::new(); tree.num_ctx];
    let mut planes = Vec::with_capacity(n);
    for (part, local) in batches {
        for (to, from) in counts.iter_mut().zip(&local) {
            histogram_add(to, from);
        }
        planes.extend(part);
    }
    for h in &mut counts {
        h.total_count = h.counts.iter().sum();
    }
    (planes, counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_and_escaped_literals_keep_their_fields_and_contexts() {
        const N: usize = 3 * WP_CONTEXT_BUCKETS;
        let mut counts = vec![Histogram::new(); N];
        let mut expected = vec![Histogram::new(); N];
        let mut tokens = Vec::new();
        for value in (0..VALUES as u32).chain([1024, 17, 4095, u32::MAX, 0]) {
            for context in [0, 17, (N - 1) as u32] {
                expected[context as usize].add(uint_encode(value).0);
                tokens.push(Token::new(context, value));
            }
        }
        let plane = Plane::pack(&tokens, &mut counts);
        assert_eq!(plane.exceptions.len(), 9);
        assert!(
            plane.reversed().eq(tokens
                .iter()
                .rev()
                .map(|t| (t.context, uint_encode(t.value))))
        );
        for (a, b) in counts.iter().zip(&expected) {
            assert_eq!(a.counts, b.counts);
        }
    }
}
