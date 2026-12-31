/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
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
mod ac_strategy;
mod adaptive_quant;
mod afv;
mod cfl;
#[cfg(feature = "extraslow")]
mod coef_polish;
mod dc_ops;
mod dct;
mod divide;
mod entropy;
mod frame;
mod gray_scan;
mod haar;
mod inflated_cost;
mod ink_layer;
mod lossless_grad;
mod lossless_search;
mod lz_match;
mod noise;
mod quant;
mod quantize_xyb;
#[cfg(feature = "splines")]
mod splines;
mod xyb;
mod ytob;

pub(crate) use ac_strategy::{sse_and_rate_wasm, sse_and_rate_wasm_impl};
pub(crate) use adaptive_quant::fill_quant_field;
pub(crate) use afv::{afv0_wasm, afv1_wasm, afv2_wasm, afv3_wasm};
pub(crate) use cfl::{
    apply_cfl_wasm, cfl_rd_costs_wasm, cfl_rdo_block_wasm, cfl_rdo_refill_wasm, cfl_rdo_stats_wasm,
    cfl_regression_wasm,
};
pub(crate) use dc_ops::{
    adjust_b_dc_wasm, compensate_b_dc_wasm, dc_distortion_row_wasm, dc_error_row_wasm,
    reconstruct_dc_wasm,
};
pub(crate) use dct::*;
pub(crate) use divide::rounded_quotients_wasm;
pub(crate) use entropy::counts_bit_cost_wasm;
pub(crate) use frame::chroma_gradient_sums_wasm;
pub(crate) use gray_scan::{gray_rgb8_wasm, gray_rgb16_wasm, gray_rgba8_wasm, gray_rgba16_wasm};
pub(crate) use haar::haar_rows_wasm;
pub(crate) use inflated_cost::{
    combine_error_wasm, recon_quantize_error_wasm, rgb_hue_chroma_edge_loss_wasm,
};
pub(crate) use ink_layer::{luma_row_wasm, ridge_row_wasm};
pub(crate) use lossless_grad::grad_pack_interior;
pub(crate) use lossless_search::{palette_row_wasm, rct_row_wasm};
pub(crate) use lz_match::{match_len_compact_wasm, match_len_wasm};
pub(crate) use noise::{noise_laplacian_stats_wasm, noise_shrink_wasm, noise_texture_score_wasm};
pub(crate) use quant::{
    dequantize_y_wasm, quantize_block_ac_wasm, quantize_dc_cfl_i32_wasm, quantize_dc_cfl_wasm,
    quantize_dc_i32_wasm, quantize_dc_wasm,
};
pub(crate) use quantize_xyb::{
    quantize_xyb_channels_wasm, quantize_xyb_tile_colors_wasm, round_lattice_pow2_wasm,
};
pub(crate) use xyb::xyb_lattice_wasm;
pub(crate) use xyb::{to_linear_rows_wasm, to_xyb_wasm_band};
pub(crate) use ytob::{fill_ytob_residuals_wasm, fill_ytob_row_wasm};

#[cfg(feature = "splines")]
pub(crate) use splines::{
    add_scaled_f64_wasm, blob_weight_row_wasm, continuous_idct_wasm, dot_contrast_wasm,
    fill_weights_wasm, fit_score_wasm, sample_span_wasm, spline_distance_wasm,
    spline_render_tile_wasm, spline_ridge_row_wasm, sub_dot_wasm, update_fit_tile_wasm,
    vertical_row_wasm,
};

#[cfg(feature = "extraslow")]
pub(crate) use coef_polish::polish_count_nonzero_wasm;
