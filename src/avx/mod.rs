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
#[cfg(feature = "splines")]
mod spline_fit;
#[cfg(feature = "splines")]
mod splines;
mod xyb;
mod yellow_opsin;
mod ytob;

pub(crate) use ac_strategy::{sse_and_rate_avx2, sse_and_rate_avx2_impl};
pub(crate) use adaptive_quant::{chroma_hf_stats_avx2, fill_quant_field};
pub(crate) use afv::{afv0_avx2, afv1_avx2, afv2_avx2, afv3_avx2};
pub(crate) use cfl::{
    apply_cfl_avx2, cfl_rd_cost_avx2, cfl_rd_costs_avx2, cfl_rdo_block_avx2, cfl_rdo_refill_avx2,
    cfl_rdo_stats_avx2, cfl_regression_avx2,
};
pub(crate) use color::color_matrix_shaper_avx2;
pub(crate) use dc_ops::{
    adjust_b_dc_avx2, compensate_b_dc_avx2, dc_distortion_row_avx2, dc_error_row_avx2,
    reconstruct_dc_avx2,
};
pub(crate) use dct::{
    dc_from_dct8x32_avx2, dc_from_dct16x32_avx2, dc_from_dct32x16_avx2, dc_from_dct32x32_avx2,
    dc_from_dct32x64_avx2, dc_from_dct64x32_avx2, dc_from_dct64x64_avx2, dct2x2_8x8_avx2,
    dct4x4_avx2, dct4x8_avx2, dct8x4_avx2, dct8x8_avx2, dct8x16_avx2, dct8x32_avx2, dct16_row_avx2,
    dct16x8_avx2, dct16x16_avx2, dct16x32_avx2, dct32x8_avx2, dct32x16_avx2, dct32x32_avx2,
    dct32x64_avx2, dct64x32_avx2, dct64x64_avx2, identity8x8_avx2, inv_dct2x2_8x8_avx2,
    inv_dct8x8_avx2, inv_dct8x16_avx2, inv_dct8x32_avx2, inv_dct16x8_avx2, inv_dct16x16_avx2,
    inv_dct16x32_avx2, inv_dct32x8_avx2, inv_dct32x16_avx2, inv_dct32x32_avx2, inv_dct32x64_avx2,
    inv_dct64x32_avx2, inv_dct64x64_avx2, inv_identity8x8_avx2,
};
#[cfg(feature = "extraslow")]
pub(crate) use dct::{
    dc_from_dct64x128_avx2, dc_from_dct128x64_avx2, dc_from_dct128x128_avx2, dct64x128_avx2,
    dct128x64_avx2, dct128x128_avx2, inv_dct64x128_avx2, inv_dct128x64_avx2, inv_dct128x128_avx2,
};
pub(crate) use divide::rounded_quotients_avx2;
pub(crate) use entropy::{counts_bit_cost_avx2, entropy_of_hist_avx2};
pub(crate) use frame::chroma_gradient_sums_avx2;
pub(crate) use gray_scan::{gray_rgb8_avx2, gray_rgb16_avx2, gray_rgba8_avx2, gray_rgba16_avx2};
pub(crate) use haar::haar_rows_avx2;
pub(crate) use inflated_cost::{
    RECON_QUANTIZE_ERROR_AVX2, combine_error_avx2, recon_chroma_phase_avx2,
    recon_dist_and_rate_avx2, recon_luma_phase_avx2, rgb_hue_chroma_edge_loss_avx2,
    ssim_deficit_avx2,
};
pub(crate) use ink_layer::{luma_row_avx2, ridge_row_avx2};
pub(crate) use lattice::lag_dots_avx2;
pub(crate) use lossless_grad::grad_pack_interior;
pub(crate) use lossless_search::{palette_row_avx2, rct_row_avx2};
pub(crate) use lz_match::{match_len_avx2, match_len_compact_avx2};
pub(crate) use modular::{
    tokenize_alpha_u8_first_row_avx2, tokenize_alpha_u8_interior_avx2,
    tokenize_alpha_u16_first_row_avx2, tokenize_alpha_u16_interior_avx2,
};
pub(crate) use motion::motion_row_stats_avx2;
pub(crate) use noise::{noise_laplacian_stats_avx2, noise_shrink_avx2, noise_texture_score_avx2};
pub(crate) use quant::quantize_dct8_avx2;
pub(crate) use quant::{
    dequantize_y_avx2, quantize_block_ac_avx2, quantize_dc_avx2, quantize_dc_cfl_avx2,
    quantize_dc_cfl_i32_avx2, quantize_dc_i32_avx2,
};
pub(crate) use quantize_xyb::{
    quantize_xyb_channels_avx2, quantize_xyb_tile_colors_avx2, round_lattice_pow2_avx2,
};
pub(crate) use xyb::xyb_lattice_avx2;
pub(crate) use xyb::{rgb8_to_xyb_avx2, to_linear_rows_avx2, to_xyb_avx2_band};
pub(crate) use yellow_opsin::sampled_b_gradient_ratio_avx2;
pub(crate) use ytob::{accumulate_ytob_weights_avx2, fill_ytob_residuals_avx2, fill_ytob_row_avx2};

#[cfg(feature = "splines")]
pub(crate) use spline_fit::{
    accumulate_fit_avx2, add_scaled_f64_avx2, fit_score_avx2, sub_dot_avx2, update_fit_tile_avx2,
};
#[cfg(all(feature = "splines", test))]
pub(crate) use splines::spline_render_row_avx2;
#[cfg(feature = "splines")]
pub(crate) use splines::{
    blob_weight_row_avx2, continuous_idct_avx2, dot_contrast_avx2, fill_weights_avx2,
    sample_span_avx2, spline_distance_avx2, spline_render_tile_avx2, spline_ridge_row_avx2,
    vertical_row_avx2,
};

#[cfg(feature = "extraslow")]
pub(crate) use coef_polish::polish_count_nonzero_avx2;
