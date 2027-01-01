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
mod ac_strategy;
mod adaptive_quant;
mod afv;
mod cfl;
#[cfg(feature = "extraslow")]
mod coef_polish;
mod color;
mod dc_ops;
mod dct;
mod divide;
mod entropy;
mod frame;
mod gray_scan;
mod haar;
mod inflated_cost;
mod ink_layer;
mod lattice;
mod lossless_grad;
mod lossless_search;
mod lz_match;
mod modular;
mod motion;
mod noise;
mod quant;
mod quantize_xyb;
mod xyb;
mod yellow_opsin;
mod ytob;

#[cfg(feature = "splines")]
pub(crate) use ac_strategy::spline_sse_and_rate_neon;
pub(crate) use ac_strategy::{sse_and_rate_neon, sse_and_rate_neon_impl};
pub(crate) use adaptive_quant::{chroma_hf_stats_neon, fill_quant_field};
pub(crate) use afv::{afv0_neon, afv1_neon, afv2_neon, afv3_neon};
pub(crate) use cfl::{
    apply_cfl_neon, cfl_rd_cost_neon, cfl_rd_costs_neon, cfl_rdo_block_neon, cfl_rdo_refill_neon,
    cfl_rdo_stats_neon, cfl_regression_neon,
};
pub(crate) use color::color_matrix_shaper_neon;
pub(crate) use dc_ops::{
    adjust_b_dc_neon, compensate_b_dc_neon, dc_distortion_row_neon, dc_error_row_neon,
    reconstruct_dc_neon,
};
pub(crate) use dct::{
    dc_from_dct8x32_neon, dc_from_dct16x32_neon, dc_from_dct32x16_neon, dc_from_dct32x32_neon,
    dc_from_dct32x64_neon, dc_from_dct64x32_neon, dc_from_dct64x64_neon, dct2x2_8x8_neon,
    dct4x4_neon, dct4x8_neon, dct8x4_neon, dct8x8_neon, dct8x16_neon, dct8x32_neon, dct16_row_neon,
    dct16x8_neon, dct16x16_neon, dct16x32_neon, dct32x8_neon, dct32x16_neon, dct32x32_neon,
    dct32x64_neon, dct64x32_neon, dct64x64_neon, identity8x8_neon, inv_dct2x2_8x8_neon,
    inv_dct8x8_neon, inv_dct8x16_neon, inv_dct8x32_neon, inv_dct16x8_neon, inv_dct16x16_neon,
    inv_dct16x32_neon, inv_dct32x8_neon, inv_dct32x16_neon, inv_dct32x32_neon, inv_dct32x64_neon,
    inv_dct64x32_neon, inv_dct64x64_neon, inv_identity8x8_neon,
};
#[cfg(feature = "extraslow")]
pub(crate) use dct::{
    dc_from_dct64x128_neon, dc_from_dct128x64_neon, dc_from_dct128x128_neon, dct64x128_neon,
    dct128x64_neon, dct128x128_neon, inv_dct64x128_neon, inv_dct128x64_neon, inv_dct128x128_neon,
};
pub(crate) use divide::rounded_quotients_neon;
pub(crate) use entropy::{counts_bit_cost_neon, entropy_of_hist_neon};
pub(crate) use frame::chroma_gradient_sums_neon;
pub(crate) use gray_scan::{gray_rgb8_neon, gray_rgb16_neon, gray_rgba8_neon, gray_rgba16_neon};
pub(crate) use haar::haar_rows_neon;
pub(crate) use inflated_cost::{
    RECON_QUANTIZE_ERROR_NEON, combine_error_neon, recon_chroma_phase_neon,
    recon_dist_and_rate_neon, recon_luma_phase_neon, rgb_hue_chroma_edge_loss_neon,
    ssim_deficit_neon,
};
pub(crate) use ink_layer::{luma_row_neon, ridge_row_neon};
pub(crate) use lattice::lag_dots_neon;
pub(crate) use lossless_grad::grad_pack_interior;
pub(crate) use lossless_search::{palette_row_neon, rct_row_neon};
pub(crate) use lz_match::{match_len_compact_neon, match_len_neon};
pub(crate) use modular::{
    tokenize_alpha_u8_first_row_neon, tokenize_alpha_u8_interior_neon,
    tokenize_alpha_u16_first_row_neon, tokenize_alpha_u16_interior_neon,
};
pub(crate) use motion::motion_row_stats_neon;
pub(crate) use noise::{noise_laplacian_stats_neon, noise_shrink_neon, noise_texture_score_neon};
pub(crate) use quant::{
    dequantize_y_neon, quantize_block_ac_neon, quantize_dc_cfl_i32_neon, quantize_dc_cfl_neon,
    quantize_dc_i32_neon, quantize_dc_neon, quantize_dct8_neon,
};
pub(crate) use quantize_xyb::{
    quantize_xyb_channels_neon, quantize_xyb_tile_colors_neon, round_lattice_pow2_neon,
};
pub(crate) use xyb::xyb_lattice_neon;
pub(crate) use xyb::{rgb8_to_xyb_neon, to_linear_rows_neon, to_xyb_neon_band};
pub(crate) use yellow_opsin::sampled_b_gradient_ratio_neon;
pub(crate) use ytob::{accumulate_ytob_weights_neon, fill_ytob_residuals_neon, fill_ytob_row_neon};

#[cfg(feature = "extraslow")]
pub(crate) use coef_polish::polish_count_nonzero_neon;
