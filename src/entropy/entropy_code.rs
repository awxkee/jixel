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
use super::TokenSlice;
use super::ans::{ANS_LOG_TAB_SIZE, AnsEncSymbolInfo, AnsHistogram};
use super::prefix_code::{ALPHABET_SIZE, PrefixCode};
use super::token::{HybridUintConfig, Token, uint_encode_with_config};
use crate::adaptive_quant::dirty_log2f;
use crate::entropy::f_log2;

pub(crate) struct EntropyCode<'a> {
    pub(crate) context_map: &'a [u8],
    pub(crate) num_contexts: usize,
    pub(crate) prefix_codes: &'a [PrefixCode],
    pub(crate) hybrid_uint_configs: &'a [HybridUintConfig],
    #[allow(unused)]
    pub(crate) num_prefix_codes: usize,
    /// Original (pre-cluster) context map. None for static codes.
    pub(crate) orig_context_map: Option<&'a [u8]>,
    pub(crate) orig_num_contexts: usize,
    /// When false, the bundle is encoded with rANS using the fields below.
    pub(crate) use_prefix_code: bool,
    pub(crate) ans_histograms: &'a [AnsHistogram],
    pub(crate) ans_symbols: &'a [Vec<AnsEncSymbolInfo>],
    pub(crate) ans_reverse_maps: &'a [u16],
    /// First LZ77 length symbol the code was built for, when its builder
    /// raised it above the stream's default; 0 otherwise. Literal symbols
    /// stay below it, so the writers must signal and use this value.
    pub(crate) lz_min_symbol: u32,
    /// `log_alpha_size` of an ANS code: 7, or 8 for a wide lossless code
    /// (its tables then hold `WIDE_TABLE_ENTRIES` symbols).
    pub(crate) ans_log_alpha: u32,
}

/// Owned entropy code: heap-allocated context_map and prefix_codes,
/// suitable for runtime-built codes.
#[derive(Clone)]
pub(crate) struct OwnedEntropyCode {
    pub(crate) context_map: Vec<u8>,
    pub(crate) prefix_codes: Vec<PrefixCode>,
    pub(crate) hybrid_uint_configs: Vec<HybridUintConfig>,
    /// Pre-cluster context map, if clustering was applied.
    pub(crate) orig_context_map: Option<Vec<u8>>,
    pub(crate) orig_num_contexts: usize,
    /// rANS selection + tables. Empty / true when the prefix path is used.
    pub(crate) use_prefix_code: bool,
    pub(crate) ans_histograms: Vec<AnsHistogram>,
    /// Full-precision probability tables for provisional RDOQ pricing, packed
    /// contiguously to avoid one allocation per histogram.
    pub(crate) ans_pricing_freqs: Vec<u16>,
    pub(crate) ans_symbols: Vec<Vec<AnsEncSymbolInfo>>,
    pub(crate) ans_reverse_maps: Vec<u16>,
}

impl OwnedEntropyCode {
    pub(crate) fn as_ref(&self) -> EntropyCode<'_> {
        EntropyCode {
            context_map: &self.context_map,
            num_contexts: self.context_map.len(),
            prefix_codes: &self.prefix_codes,
            hybrid_uint_configs: &self.hybrid_uint_configs,
            num_prefix_codes: self.prefix_codes.len(),
            orig_context_map: self.orig_context_map.as_deref(),
            orig_num_contexts: self.orig_num_contexts,
            use_prefix_code: self.use_prefix_code,
            ans_histograms: &self.ans_histograms,
            ans_symbols: &self.ans_symbols,
            ans_reverse_maps: &self.ans_reverse_maps,
            lz_min_symbol: 0,
            ans_log_alpha: super::write::ANS_LOG_ALPHA_SIZE,
        }
    }
}

pub(crate) struct FrozenTokenPrices {
    context_map: Vec<u8>,
    configs: Vec<HybridUintConfig>,
    symbol_bits: Vec<[f32; ALPHABET_SIZE]>,
    small_value_bits: Vec<f32>,
}

/// Integer counts for the adaptive rate estimate under frozen token contexts.
pub(crate) struct AdaptiveRate<'a> {
    prices: &'a FrozenTokenPrices,
    counts: Vec<u32>,
    extra: u64,
}

impl AdaptiveRate<'_> {
    pub(crate) fn add(&mut self, stream: TokenSlice<'_>) {
        for token in stream.iter() {
            let cluster = self.prices.context_map[token.context as usize] as usize;
            let (symbol, extra_bits, _) =
                uint_encode_with_config(token.value, self.prices.configs[cluster]);
            self.counts[cluster * ALPHABET_SIZE + (symbol as usize).min(ALPHABET_SIZE - 1)] += 1;
            self.extra += u64::from(extra_bits);
        }
    }

    pub(crate) fn bits(self) -> f32 {
        let mut bits = self.extra as f64;
        for hist in self.counts.as_chunks::<ALPHABET_SIZE>().0 {
            let total: u32 = hist.iter().sum();
            if total == 0 {
                continue;
            }
            let log_total = f_log2(total as f64);
            for &n in hist {
                if n > 0 {
                    bits += n as f64 * (log_total - f_log2(n as f64));
                }
            }
        }
        bits as f32
    }
}

impl FrozenTokenPrices {
    const NUM_SMALL_VALUES: usize = 256;

    pub(crate) fn new(code: &OwnedEntropyCode) -> Self {
        const UNSEEN_SYMBOL_BITS: f32 = 15.0;
        let mut symbol_bits =
            vec![[UNSEEN_SYMBOL_BITS; ALPHABET_SIZE]; code.hybrid_uint_configs.len()];
        if code.use_prefix_code {
            for (bits, prefix) in symbol_bits.iter_mut().zip(&code.prefix_codes) {
                for (price, &depth) in bits.iter_mut().zip(&prefix.depths) {
                    if depth != 0 {
                        *price = if prefix.single_symbol {
                            0.0
                        } else {
                            depth as f32
                        };
                    }
                }
            }
        } else {
            for (histogram_index, (bits, histogram)) in
                symbol_bits.iter_mut().zip(&code.ans_histograms).enumerate()
            {
                let start = histogram_index * ALPHABET_SIZE;
                let pricing_freqs = code
                    .ans_pricing_freqs
                    .get(start..start + ALPHABET_SIZE)
                    .unwrap_or(&histogram.freqs);
                for (price, &freq) in bits.iter_mut().zip(pricing_freqs) {
                    if freq != 0 {
                        *price = ANS_LOG_TAB_SIZE as f32 - dirty_log2f(freq as f32);
                    }
                }
            }
        }
        let mut small_value_bits = Vec::with_capacity(symbol_bits.len() * Self::NUM_SMALL_VALUES);
        for (bits, &config) in symbol_bits.iter().zip(&code.hybrid_uint_configs) {
            small_value_bits.extend((0..Self::NUM_SMALL_VALUES).map(|value| {
                let (symbol, extra_bits, _) = uint_encode_with_config(value as u32, config);
                bits[symbol as usize] + extra_bits as f32
            }));
        }
        Self {
            context_map: code.context_map.clone(),
            configs: code.hybrid_uint_configs.clone(),
            symbol_bits,
            small_value_bits,
        }
    }

    #[inline]
    pub(crate) fn token_bits(&self, token: Token) -> f32 {
        let cluster = self.context_map[token.context as usize] as usize;
        if token.value < Self::NUM_SMALL_VALUES as u32 {
            return self.small_value_bits[cluster * Self::NUM_SMALL_VALUES + token.value as usize];
        }
        let (symbol, extra_bits, _) = uint_encode_with_config(token.value, self.configs[cluster]);
        self.symbol_bits[cluster][symbol as usize] + extra_bits as f32
    }

    #[cfg_attr(not(feature = "extraslow"), allow(dead_code))]
    /// Shannon bits of `streams` under this code's clustering and hybrid-uint
    /// configs with the symbol histograms rebuilt from the streams themselves:
    /// the cost of an adapted code, without its header.
    pub(crate) fn adaptive_bits<'a, I>(&self, streams: I) -> f32
    where
        I: IntoIterator,
        I::Item: Into<TokenSlice<'a>>,
    {
        let mut rate = self.adaptive_rate();
        for stream in streams {
            rate.add(stream.into());
        }
        rate.bits()
    }

    pub(crate) fn adaptive_rate(&self) -> AdaptiveRate<'_> {
        AdaptiveRate {
            prices: self,
            counts: vec![0; self.configs.len() * ALPHABET_SIZE],
            extra: 0,
        }
    }

    /// Prices the adjacent `prev = 0/1` coefficient contexts together.
    #[inline(always)]
    pub(crate) fn token_bits_pair(&self, context: u32, value: u32) -> [f32; 2] {
        let cluster0 = self.context_map[context as usize] as usize;
        let cluster1 = self.context_map[context as usize + 1] as usize;
        if value < Self::NUM_SMALL_VALUES as u32 {
            let value = value as usize;
            return [
                self.small_value_bits[cluster0 * Self::NUM_SMALL_VALUES + value],
                self.small_value_bits[cluster1 * Self::NUM_SMALL_VALUES + value],
            ];
        }
        self.large_token_bits_pair(cluster0, cluster1, value)
    }

    #[inline(never)]
    fn large_token_bits_pair(&self, cluster0: usize, cluster1: usize, value: u32) -> [f32; 2] {
        let (symbol0, extra0, _) = uint_encode_with_config(value, self.configs[cluster0]);
        let (symbol1, extra1, _) = uint_encode_with_config(value, self.configs[cluster1]);
        [
            self.symbol_bits[cluster0][symbol0 as usize] + extra0 as f32,
            self.symbol_bits[cluster1][symbol1 as usize] + extra1 as f32,
        ]
    }
}
