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
//! Choose a prefix code and a HybridUint representation for each candidate
//! family, then assign gradient cells to those codes at their actual bit prices.
use super::families::{self, LIMIT, Prices, RUNS};
use super::{
    BitWriter, CoderScratch, Histogram, HybridUintConfig, LITERALS, MIN_SYMBOL, PrefixCode,
    RESIDUAL_BITS, ThreadPool, uint_encode,
};
use crate::entropy::{HuffmanNode, build_huffman_codes_into, write_prefix_codes};
use std::cmp::Reverse;

// Keep the low (sign) bit in the prefix symbol above 15. This exactly
// refines the default alphabet and uses all 64 slots below the LZ lengths.
pub(super) const SIGNED: HybridUintConfig = HybridUintConfig {
    split_exponent: 4,
    msb_in_token: 2,
    lsb_in_token: 1,
};

pub(super) static SYMBOLS: [u8; 1 << RESIDUAL_BITS] = {
    let mut symbols = [0; 1 << RESIDUAL_BITS];
    let mut v = 0;
    while v < symbols.len() {
        let s = uint_encode(v as u32).0;
        symbols[v] = if s < 16 {
            s
        } else {
            16 + 2 * (s - 16) + (v as u32 & 1)
        } as u8;
        v += 1;
    }
    symbols
};

// Combine the two signs without changing the literal count or the runs.
pub(super) fn fold(h: &mut Histogram) {
    for i in 16..LITERALS {
        let first = 16 + (i - 16) * 2;
        h.counts[i] = h.counts[first] + h.counts[first + 1];
    }
    h.counts[LITERALS..MIN_SYMBOL as usize].fill(0);
}

struct Table {
    code: PrefixCode,
    config: HybridUintConfig,
    prices: [u8; RUNS.end],
    header: u32,
}

impl Table {
    fn new(h: &Histogram, config: HybridUintConfig, scratch: &mut Vec<HuffmanNode>) -> Self {
        let mut hist = h.clone();
        if config == SIGNED {
            families::prior(&mut hist, MIN_SYMBOL as usize);
        } else {
            fold(&mut hist);
            families::prior(&mut hist, LITERALS);
        }
        let mut code = PrefixCode::zero();
        build_huffman_codes_into(&[hist], std::slice::from_mut(&mut code), scratch);
        // In the default code the sign costs one extra raw bit. All
        // other extra bits (including those on runs) cancel in comparisons.
        let prices = std::array::from_fn(|i| {
            if config == HybridUintConfig::DEFAULT && (16..MIN_SYMBOL as usize).contains(&i) {
                code.depths[16 + (i - 16) / 2] + 1
            } else {
                code.depths[i]
            }
        });
        let mut w = BitWriter::new();
        write_prefix_codes(&[code], &[config], scratch, &mut w);
        // The prefix flag is shared by all tables.
        let header = (w.bits_written() - 1) as u32;
        Self {
            code,
            config,
            prices,
            header,
        }
    }

    fn cost(&self, h: &Histogram) -> u64 {
        let bits = h
            .counts
            .iter()
            .zip(self.prices)
            .map(|(&n, d)| u64::from(n) * u64::from(d))
            .sum::<u64>();
        bits * super::GRID_STRIDE as u64 + u64::from(self.header)
    }
}

fn choose(h: &Histogram, scratch: &mut Vec<HuffmanNode>) -> Table {
    let plain = Table::new(h, HybridUintConfig::DEFAULT, scratch);
    let signed = Table::new(h, SIGNED, scratch);
    // Each occupied pair learns one extra sign probability from 1/32 of
    // the rows. Charge three sampled bits per extra bin against overfitting.
    let pairs = h.counts[16..MIN_SYMBOL as usize]
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|p| p[0] != 0 && p[1] != 0)
        .count();
    if signed.cost(h) + ((3 * pairs * super::GRID_STRIDE) as u64) < plain.cost(h) {
        signed
    } else {
        plain
    }
}

pub(super) fn train(
    hist: &[Histogram],
    pool: &ThreadPool,
    scratch: &mut CoderScratch,
) -> (Vec<u8>, Vec<PrefixCode>, Vec<HybridUintConfig>) {
    let (mut map, seeds) = families::fit(hist.iter(), 16.0);
    let tables = pool.steal_map(scratch, seeds.len(), |i, s| {
        choose(&seeds[i], &mut s.huffman_pool)
    });
    let prices = Prices::from_depths(tables.iter().map(|t| t.prices.as_slice()));
    let mut charge: Vec<_> = tables.iter().map(|t| t.header).collect();
    // Give well-sampled cells first choice. The first use pays for the
    // configuration, alphabet size and Huffman tree. Keep the priced
    // tables fixed so later assignments cannot change earlier costs.
    let mut order: Vec<_> = hist
        .iter()
        .enumerate()
        .filter(|(_, h)| h.total_count != 0)
        .collect();
    order.sort_by_key(|(_, h)| Reverse(h.total_count));
    for (i, h) in order {
        let bits = prices.bits(h);
        let j = (0..tables.len())
            .min_by_key(|&j| u64::from(bits[j]) * super::GRID_STRIDE as u64 + u64::from(charge[j]))
            .unwrap();
        map[i] = j as u8;
        charge[j] = 0;
    }

    // Drop unused codes and number the rest in leaf order. Empty cells
    // retain a shared prior-only code, even on partial edge groups.
    let mut codes = Vec::with_capacity(tables.len() + 2);
    let mut configs = Vec::with_capacity(tables.len() + 2);
    let mut remap = [u8::MAX; LIMIT + 1];
    for id in &mut map {
        let j = *id as usize;
        if remap[j] == u8::MAX {
            remap[j] = codes.len() as u8;
            let table = if j == LIMIT {
                &Table::new(
                    &Histogram::new(),
                    HybridUintConfig::DEFAULT,
                    &mut scratch.huffman_pool,
                )
            } else {
                &tables[j]
            };
            codes.push(table.code);
            configs.push(table.config);
        }
        *id = remap[j];
    }
    (map, codes, configs)
}

#[cfg(test)]
mod tests {
    use super::super::{compile, photo_like};
    use super::*;
    use crate::entropy::{uint_encode_with_config, write_prefix_codes};

    #[test]
    fn grid_symbols_preserve_classification_and_project_exactly() {
        let mut signed = Histogram::new();
        let mut plain = Histogram::new();
        for (v, &symbol) in SYMBOLS.iter().enumerate() {
            assert_eq!(symbol as u32, uint_encode_with_config(v as u32, SIGNED).0);
            assert!((symbol as u32) < MIN_SYMBOL);
            assert_eq!(symbol < SYMBOLS[128], v < 128);
            for _ in 0..1 + v % 7 {
                plain.add(uint_encode(v as u32).0);
                signed.add(symbol as u32);
            }
        }
        for i in RUNS {
            plain.add(i as u32);
            signed.add(i as u32);
        }
        assert_eq!(
            photo_like::<true>(&[signed.clone()], 4090),
            photo_like::<false>(&[plain.clone()], 4090)
        );
        fold(&mut signed);
        assert_eq!(plain.counts, signed.counts);
        assert_eq!(plain.total_count, signed.total_count);
    }

    #[test]
    fn predicted_cost_difference_matches_actual_mixed_table_stream() {
        let mut h = Histogram::new();
        let values = (0..1024u32).chain(std::iter::repeat_n(49, 1000));
        for v in values.clone() {
            h.add(SYMBOLS[v as usize] as u32);
        }
        let mut scratch = Vec::new();
        let plain = Table::new(&h, HybridUintConfig::DEFAULT, &mut scratch);
        let signed = Table::new(&h, SIGNED, &mut scratch);
        let mut w = BitWriter::new();
        write_prefix_codes(
            &[plain.code, signed.code],
            &[plain.config, signed.config],
            &mut scratch,
            &mut w,
        );
        assert_eq!(w.bits_written() as u32, 1 + plain.header + signed.header);
        let actual = |t: &Table| {
            let lookup = compile(&t.code, t.config);
            let mut out = BitWriter::new();
            for v in values.clone() {
                let (s, n, b) = uint_encode_with_config(v, t.config);
                let d = t.code.depths[s as usize];
                assert_ne!(d, 0);
                let bits = t.code.bits[s as usize];
                assert_eq!(
                    lookup[v as usize],
                    (((b << d) | u32::from(bits)) << 6) | (u32::from(d) + n)
                );
                out.write(d as usize, bits as u64);
                out.write(n as usize, b as u64);
            }
            (out.bits_written() * super::super::GRID_STRIDE) as i64 + i64::from(t.header)
        };
        assert_eq!(
            actual(&plain) - actual(&signed),
            plain.cost(&h) as i64 - signed.cost(&h) as i64
        );
    }

    #[test]
    fn signed_and_direct_families_cover_unsampled_values_and_runs() {
        let mut cells = vec![Histogram::new(); 5];
        for _ in 0..4000 {
            cells[1].add(0);
            cells[2].add(16);
            cells[4].add(16);
        }
        let (map, codes, configs) = train(
            &cells,
            &ThreadPool::new_lossless(1),
            &mut CoderScratch::lossless(),
        );
        assert_eq!(map, [0, 1, 2, 0, 2]);
        assert_eq!(
            configs,
            [HybridUintConfig::DEFAULT, HybridUintConfig::DEFAULT, SIGNED]
        );
        for (code, cfg) in codes.iter().zip(configs) {
            for v in 0..1024 {
                assert_ne!(code.depths[uint_encode_with_config(v, cfg).0 as usize], 0);
            }
            assert!(code.depths[RUNS].iter().all(|&d| d > 0));
        }
    }
}
