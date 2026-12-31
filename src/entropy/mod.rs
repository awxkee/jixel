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

mod ans;
mod cluster;
mod dlog2;
mod entropy_code;
mod estimate;
mod histogram;
mod huffman_tree;
mod prefix_code;
mod token;
mod token_stream;
mod write;

pub(crate) use ans::{
    ANS_LOG_TAB_SIZE, ANS_SIGNATURE, ANS_TAB_SIZE, AnsCoder, AnsEncSymbolInfo, AnsHistogram,
    PreparedAnsCode, WIDE_TABLE_ENTRIES, write_ans_group, write_ans_tokens,
};
pub(crate) use cluster::{
    ANS_CLUSTERS_LIMIT, CLUSTERS_LIMIT, FixedClusterScratch, ResidualShape, cluster_histograms,
    cluster_histograms_ans, cluster_histograms_fixed, cluster_residuals, histogram_add,
};
pub(crate) use dlog2::f_log2;
pub(crate) use entropy_code::{EntropyCode, FrozenTokenPrices, OwnedEntropyCode};
pub(crate) use estimate::{estimate_ac_plain_bits, estimate_ac_plain_bits_pooled};
pub(crate) use histogram::Histogram;
pub(crate) use huffman_tree::{HuffmanNode, create_huffman_tree};
pub(crate) use prefix_code::{ALPHABET_SIZE, PrefixCode, convert_bit_depths_to_symbols};
pub(crate) use token::{
    CompactToken, HybridUintConfig, Token, pack_signed, uint_encode, uint_encode_with_config,
};
pub(crate) use token_stream::{AcTokens, TokenSlice};
#[cfg(any(feature = "splines", test))]
pub(crate) use write::optimize_entropy_code_ac;
#[cfg(feature = "splines")]
pub(crate) use write::prefix_token_stream;
pub(crate) use write::{
    ANS_LOG_ALPHA_SIZE, AnsRefinement, HybridUintSamples, LzSamples, WIDE_LOG_ALPHA_SIZE,
    build_ans_code_parts, build_entropy_code_no_cluster, build_huffman_codes,
    build_huffman_codes_into, build_wide_ans_code_parts, counted_dc_code, finalize_default_ac,
    finalize_hybrid_ac, fitted_ans_cost, optimize_dc_streams, optimize_entropy_code,
    optimize_entropy_code_ac_streams, optimize_entropy_code_ac_streams_fast,
    optimize_entropy_code_jpeg_ac_streams, optimize_entropy_code_small_streams, raced_token_stream,
    recount_entropy_code, refine_ans_entropy_exhaustive, refine_entropy_bundle,
    select_free_config_counted, smooth_context_map, write_brotli_prefix_code, write_context_map,
    write_entropy_code, write_prefix_codes, write_raced_token_stream, write_token, xlog2x_table,
};
