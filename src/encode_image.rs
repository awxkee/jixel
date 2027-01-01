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
pub(crate) mod motion;

use crate::bit_writer::BitWriter;
use crate::coder_scratch::CoderScratch;
use crate::coding::CodingTransform;
use crate::color::{
    ColorTransform, FloatTransferDecoder, RgbBlockTransform, TransferDecoder, TransferLut,
};
use crate::color_encoding::{RenderingIntent, write_color_encoding_with_icc};
use crate::encoding_context::EncodingContext;
use crate::frame::encode_frame;
use crate::gain_map::{EncodedGainMap, GainMap, encode_gain_map};
use crate::gray_scan::GraySample;
use crate::image::{Image3F, Image3Si};
use crate::jpeg::BrotliCompression;
use crate::lossless::rct_simd::{forward_ycocg_in_place, rgb8_to_ycocg};
use crate::lossless::{encode_frame_lossless, encode_frame_lossless_float};
use crate::orientation::Orientation;
use crate::xyb::XybMatrix;
use crate::{ColorEncoding, EncodeError, Grain};
use std::num::NonZero;
use std::sync::Arc;
use std::thread::available_parallelism;

pub(crate) fn checked_buffer_size<T>(
    width: usize,
    height: usize,
    channels: usize,
) -> Result<usize, EncodeError> {
    let pixel_size = size_of::<T>();
    let total_size = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(channels));

    _ = total_size
        .and_then(|v| v.checked_mul(pixel_size))
        .and_then(|v| isize::try_from(v).ok())
        .map(|v| v as usize)
        .ok_or(EncodeError::DimensionTooLarge {
            width: height,
            height,
        })?;

    total_size
        .and_then(|v| isize::try_from(v).ok())
        .map(|v| v as usize)
        .ok_or(EncodeError::DimensionTooLarge {
            width: height,
            height,
        })
}

/// 8-bit alpha plane (row-major, stride = `xsize`).
#[derive(Debug, Clone)]
pub(crate) enum AlphaPlane {
    /// 8-bit alpha, values 0..=255.
    U8(Vec<u8>),
    /// 10-bit (`bits=10`, values 0..=1023) or 12-bit (`bits=12`, values 0..=4095) alpha.
    U16 { data: Vec<u16>, bits: u8 },
    /// IEEE-754 single-precision alpha, stored as the raw 32-bit float bits
    /// reinterpreted as `i32` (matching libjxl's float_to_int for 32-bit float).
    F32(Vec<i32>),
}

/// Codestream marker byte that follows the leading 0xFF. Identifies this as
/// a raw JXL codestream (vs an ISOBMFF-wrapped one).
const CODESTREAM_MARKER: u8 = 0x0A;

/// Practical lower bound for lossy encoding; lossless bypasses this clamp.
pub(crate) const MIN_DISTANCE: f32 = 0.05;

/// JXL's image dimension field encodes (size - 1) in either 9, 13, 18, or
/// 30 bits, so 2^30 is the largest representable dimension.
pub(crate) const MAX_DIMENSION: usize = 0x3FFF_FFFF;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BitsPerSample {
    #[default]
    Eight,
    Ten,
    Twelve,
    Sixteen,
    /// IEEE-754 half (16-bit, 5 exponent bits). Lossy only.
    F16,
    /// IEEE-754 single (32-bit, 8 exponent bits). Lossy only.
    F32,
}

impl BitsPerSample {
    pub(crate) fn bits(self) -> u32 {
        match self {
            BitsPerSample::Eight => 8,
            BitsPerSample::Ten => 10,
            BitsPerSample::Twelve => 12,
            BitsPerSample::Sixteen => 16,
            BitsPerSample::F16 => 16,
            BitsPerSample::F32 => 32,
        }
    }

    /// True for IEEE-754 float sample formats (f16/f32).
    pub(crate) fn is_float(self) -> bool {
        matches!(self, BitsPerSample::F16 | BitsPerSample::F32)
    }

    /// Number of exponent bits (5 for f16, 8 for f32); 0 for integer formats.
    pub(crate) fn exp_bits(self) -> u32 {
        match self {
            BitsPerSample::F16 => 5,
            BitsPerSample::F32 => 8,
            _ => 0,
        }
    }
}

impl AlphaPlane {
    /// Create an 8-bit alpha plane.
    #[inline]
    pub(crate) fn from_u8(data: Vec<u8>) -> Self {
        Self::U8(data)
    }

    /// Create a 10-bit alpha plane (values 0..=1023).
    #[inline]
    pub(crate) fn from_u16_10bit(data: Vec<u16>) -> Self {
        Self::U16 { data, bits: 10 }
    }

    /// Create a 12-bit alpha plane (values 0..=4095).
    #[inline]
    pub(crate) fn from_u16_12bit(data: Vec<u16>) -> Self {
        Self::U16 { data, bits: 12 }
    }

    /// Create a 16-bit alpha plane (values 0..=65535).
    #[inline]
    pub(crate) fn from_u16_16bit(data: Vec<u16>) -> Self {
        Self::U16 { data, bits: 16 }
    }

    /// Number of pixels.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16 { data, .. } => data.len(),
            Self::F32(v) => v.len(),
        }
    }

    /// True if every sample holds the same value.
    pub(crate) fn is_constant(&self) -> bool {
        fn same<T: PartialEq>(v: &[T]) -> bool {
            v.split_first()
                .is_none_or(|(first, rest)| rest.iter().all(|x| x == first))
        }
        match self {
            Self::U8(v) => same(v),
            Self::U16 { data, .. } => same(data),
            Self::F32(v) => same(v),
        }
    }

    /// Bit depth of the alpha samples (8, 10, or 12).
    #[inline]
    pub(crate) fn bits(&self) -> u8 {
        match self {
            Self::U8(_) => 8,
            Self::U16 { bits, .. } => *bits,
            Self::F32(_) => 32,
        }
    }

    /// True if the alpha samples are IEEE-754 float (stored as raw bits).
    #[inline]
    pub(crate) fn is_float(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    /// Read pixel `idx` as `i32`.  Encoder hot path — kept tiny for inlining.
    #[inline]
    pub(crate) fn get_i32(&self, idx: usize) -> i32 {
        match self {
            Self::U8(v) => v[idx] as i32,
            Self::U16 { data, .. } => data[idx] as i32,
            Self::F32(v) => v[idx],
        }
    }

    /// Copy the first `len` samples as `i32`, preserving raw float bits.
    /// Select the storage type and check the length once before iterating.
    pub(crate) fn to_i32_vec(&self, len: usize) -> Vec<i32> {
        match self {
            Self::U8(data) => data[..len].iter().map(|&v| i32::from(v)).collect(),
            Self::U16 { data, .. } => data[..len].iter().map(|&v| i32::from(v)).collect(),
            Self::F32(data) => data[..len].to_vec(),
        }
    }
}

/// The JXL ToneMapping bundle (HDR luminance metadata). All fields are
/// optional refinements on top of the SDR defaults; set them for fuller
/// mastering metadata. Constraints (enforced by decoders): `intensity_target`
/// must be > 0 and `0 <= min_nits <= intensity_target`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ToneMappingParams {
    /// Peak display luminance in nits. `None` keeps the 255-nit SDR default.
    pub intensity_target: Option<f32>,
    /// Minimum display luminance (mastering black level) in nits. Default 0.
    pub min_nits: f32,
    /// If true, sample values are relative to the max display luminance. Default false.
    pub relative_to_max_display: bool,
    /// Luminance below which the transfer is linear. Relative (0..1) when
    /// `relative_to_max_display`, otherwise in nits. Default 0.
    pub linear_below: f32,
}

impl ToneMappingParams {
    /// True when every field is at its JXL default (no ToneMapping bundle needed).
    fn is_default(&self) -> bool {
        self.intensity_target.is_none()
            && self.min_nits == 0.0
            && !self.relative_to_max_display
            && self.linear_below == 0.0
    }
}

/// Encoder speed/density tradeoff, ordered from fastest to densest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[non_exhaustive]
pub enum Speed {
    /// No transform search at all: every block is coded as a plain 8×8 DCT
    /// with the cheapest entropy coding. Skips everything `Fastest` skips.
    UltraFast,
    /// 16×16 merges on quiet blocks only, prefix-clustered contexts and the
    /// DC predictor choice. Large lossy frames fit a DC tree with a fixed
    /// 32-leaf limit and use fast ANS refinement. Large lossless RGB8 photos
    /// can use sampled prefix codes. For faster decoding of these photos
    /// select [`DecodingSpeed::Fast`] to avoid per-pixel gradient contexts.
    Fastest,
    /// Square transforms only. Lossless uses no learned context trees.
    /// On large RGB8 photos, [`DecodingSpeed::Fast`] can use 128×128 groups
    /// with shared prefix codes. The default keeps weighted prediction.
    #[default]
    Fast,
    /// `Fast`'s square transforms and coefficient-model layout search with
    /// `Slow`'s custom coefficient orders, DC coding tools, chroma-from-luma
    /// search, color tools and ink layer; lossless learns its context tree
    /// from a smaller sample and skips the predictor-preset ranking.
    Medium,
    /// The full transform search of `Slow` with its reconstruction rerank and
    /// exact layout search over pieces up to 16x16, learned rate prices, the
    /// learned DC tree, entropy-code refinement and the EPF strength fit; no
    /// content layers (patches, splines, vector layers, region frames) by
    /// default. Lossless learns its context tree from `Slow`'s full sample
    /// but keeps `Medium`'s single group layout, so it decodes as fast.
    MediumSlow,
    /// Every coding tool with the standard search budget.
    Slow,
    /// All `Slow` tools with stronger final ANS entropy search for lossy and
    /// lossless encoding, additional lossless LZ77 candidates, and wider
    /// large-transform quantization search at distance >= 3. Without the
    /// `extraslow` cargo feature it encodes exactly as `Slow`.
    ExtraSlow,
}

/// The perceptual metric whose preferences settle the **lossy** encoder's
/// decisions where metrics disagree. Ignored for lossless.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Arbiter {
    /// SSIMULACRA2.
    #[default]
    Ssimulacra2,
    /// ColorVideoVDP
    Cvvdp,
}

/// Decode-speed/density tradeoff for **lossless** encoding. Ignored for lossy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecodingSpeed {
    /// No Weighted Predictor and no meta-adaptive context trees
    Fastest,
    /// No Weighted Predictor.
    Fast,
    /// All coding tools; densest output, slowest to decode.
    #[default]
    Slow,
}

impl DecodingSpeed {
    /// Whether the emitted stream may use the Weighted Predictor (and the
    /// WP-error tree property, which also forces decoder-side WP state).
    pub(crate) fn use_weighted_predictor(self) -> bool {
        matches!(self, DecodingSpeed::Slow)
    }

    /// Whether the encoder may signal per-pixel meta-adaptive context trees.
    pub(crate) fn use_ma_trees(self) -> bool {
        !matches!(self, DecodingSpeed::Fastest)
    }
}

#[derive(Debug, Clone)]
pub struct EncodeConfig {
    /// Positive, finite lossy distance, clamped to a minimum of 0.05.
    /// Ignored when `lossless` is true.
    pub distance: f32,
    pub color_encoding: ColorEncoding,
    /// ICC profile of the source (see [`EncodeConfig::with_icc_profile`]).
    pub icc_profile: Option<Vec<u8>>,
    /// EXIF/TIFF metadata to embed via an `Exif` container box. Forces the
    /// output into the JXL container form. Raw TIFF bytes (no "Exif\0\0" prefix).
    pub exif: Option<Vec<u8>>,
    /// XMP packet to embed via an `xml ` container box, or a `brob` box when a
    /// Brotli implementation is supplied. Forces the output into container form.
    pub xmp: Option<Vec<u8>>,
    /// Optional Brotli encoder for EXIF and XMP metadata boxes.
    ///
    /// When set, metadata is emitted in `brob` boxes. When absent, it remains
    /// in uncompressed `Exif` and `xml ` boxes.
    pub brotli_compression: Option<Arc<dyn BrotliCompression>>,
    /// Image orientation: how the decoder should rotate/flip the stored pixels
    /// for display (default [`Orientation::Normal`]).
    pub orientation: Orientation,
    /// If true, encode losslessly via the modular encoder. `distance` is then
    /// ignored. RGB and alpha both round-trip bit-perfectly.
    pub lossless: bool,
    /// Use a fitted region decision for supported lossless Slow RGB frames.
    /// Defaults to true. See [`EncodeConfig::with_lossless_slow_region_policy`].
    pub lossless_slow_region_policy: bool,
    /// Use a fitted region decision for supported lossless ExtraSlow RGB frames.
    /// Defaults to false. See [`EncodeConfig::with_lossless_extraslow_region_policy`].
    pub lossless_extraslow_region_policy: bool,
    /// Smooth color samples underneath fully transparent pixels before lossy
    /// encoding, using libjxl's neighbor fill, then flatten every fully
    /// transparent 8x8 block to its mean. Alpha and partially transparent
    /// source samples are unchanged by this preprocessing. Defaults to true.
    /// Ignored for lossless encoding and CMYK images.
    pub fill_invisible: bool,
    /// Distance of the alpha channel in lossy frames, in the units of
    /// `distance`. `None` (the default) codes alpha at the frame distance;
    /// `Some(0.0)` keeps it lossless. Lossy alpha is a quantized Squeeze
    /// pyramid; the encoder keeps lossless alpha wherever that is no larger,
    /// so solid and hard-edged alpha stays exact. Values are clamped to
    /// `0.0..=25.0`; NaN means lossless. Ignored when `lossless` is true.
    pub alpha_distance: Option<f32>,
    /// Nested Palette/profile coding of coherent alpha gradients (8- to
    /// 16-bit) and 8-bit CMYK black plates in single-pass VarDCT frames of at
    /// most 8 MP, at
    /// [`Speed::Medium`] and above, in any color space (with an ICC profile
    /// only the single-frame form below). Fits bounded
    /// whole-plane models and keeps the ordinary coding unless a model is
    /// smaller and passes the sample/perceptual checks. Lossless alpha
    /// permits only exact models. Defaults to true; planes without such
    /// structure are screened out in a few milliseconds.
    ///
    /// With lossy alpha, a plane that a function explains only in part (a
    /// glow around a hard-edged shape, rings) may instead be written as two
    /// layers: an undisplayed base frame holding the function and the
    /// displayed frame holding the lossy residual, added to it by the
    /// decoder (extra-channel `kAdd` blending). It is kept only when its
    /// coding is smaller and a multi-scale SSIM proxy, pooled over the alpha
    /// plane and its lightness composites over black and white, does not
    /// drop against the ordinary coding ([`Speed::ExtraSlow`] with the
    /// `extraslow` Cargo feature asks SSIMULACRA2 and CVVDP instead, on SDR
    /// sRGB input). The
    /// residual may also be coded with its misfits of one or two code values
    /// dropped. A plane that repeats one tile on a grid (a pattern mask)
    /// takes the same form with the tile as the function and the samples
    /// that break the repetition coded exactly; this one also applies to
    /// lossless alpha.
    ///
    /// Uses standard delta-palette syntax that jxl-oxide 0.12.6 does not decode
    /// correctly; libjxl and jxl-rs support it. See
    /// [`EncodeConfig::function_fields_portable`] for files that decoder reads.
    pub function_fields: bool,
    /// Keep [`EncodeConfig::function_fields`] to syntax jxl-oxide 0.12.6
    /// decodes: the function is written with one ordinary Palette and its
    /// coordinate plane coded directly, instead of through a second Palette
    /// with explicit deltas. A function under a residual goes into a modular
    /// frame of its own with 1024-pixel groups, where this costs about what
    /// the delta form does up to 1024x1024 and the axes once more per extra
    /// group beyond; a function that is the whole plane stays in the image
    /// frame's 256-pixel groups and wins less often. Off by default.
    pub function_fields_portable: bool,
    /// If true (and lossless), use the progressive Squeeze transform: a low-res
    /// preview that refines to bit-exact. Works at any size (single- and
    /// multi-group) and with alpha.
    ///
    /// For lossy (`!lossless`) encoding, `true` selects 2-pass progressive
    /// VarDCT (equivalent to `progressive_passes = Some(2)`).
    pub progressive: bool,
    /// Encode repeated content through the JPEG XL patch dictionary: glyphs
    /// and other small marks on flat backgrounds at any position, and
    /// repeated grid-aligned tiles. Supported for both lossless Modular and
    /// lossy VarDCT encoding. Lossless keeps patches only when they reduce
    /// the final size; lossy takes a plan on its coverage, since the patched
    /// frame is also the sharper one, and photographic content finds none.
    pub patches: bool,
    /// Edge-preserving filter fitting for final, single-pass XYB VarDCT
    /// frames with glyph patches, and for the base frames under ink stacks and
    /// crop frames. The fit scores glyphs and glyph templates over the
    /// filtered base, and what later frames lay over a base (ink by its
    /// coverage, crops over their boxes). When the frame also uses
    /// replacement tiles, the score uses the tile atlas's source luma. Text
    /// screenshots, web pages and inked art gain 1–3 % at equal quality (more
    /// on some art) for up to 10 % more encode time. Requires [`Speed::MediumSlow`] or higher and
    /// [`EncodeConfig::patches`]. Defaults to false; [`Speed::Slow`] and
    /// [`Speed::ExtraSlow`] turn it on with the patches.
    pub patch_epf: bool,
    /// Experimental: detect thin curvilinear structures (wires, veins, ink
    /// lines) and code them as JPEG XL splines next to the lossy VarDCT image.
    /// Every spline passes a rate-distortion test against the VarDCT cost of
    /// the same pixels. Slow speed and the default decoding speed only; costs
    /// encode time and some decode time.
    /// Requires the `splines` Cargo feature. Defaults to false.
    #[cfg(feature = "splines")]
    pub splines: bool,
    /// Experimental: code coherent edge detail as signed pairs of JPEG XL
    /// splines. Tries bounded amplitudes against the native transform layout,
    /// including the spline section cost. Independent of `splines`, which
    /// detects thin lines. Requires Slow effort, XYB, distance > 1 and a
    /// single-pass, non-progressive frame; patched frames, alpha and the base of
    /// a layered stack take part, with each pixel weighted by what the decoder
    /// shows of it. Defaults to false; `ExtraSlow` codes them regardless, at
    /// a wider rate reserve.
    #[cfg(feature = "splines")]
    pub edge_splines: bool,
    /// Experimental: detect isolated bright or dark spots and code them as
    /// signed Gaussian dots drawn from a small template atlas (additive
    /// patches), next to the lossy VarDCT image. Dots, templates and the whole
    /// set pass rate-distortion tests; unprofitable sets fall back to VarDCT.
    /// Slow speed and the default decoding speed only; costs encode time.
    /// Requires the `splines` Cargo feature. Defaults to false.
    #[cfg(feature = "splines")]
    pub dots: bool,
    /// Number of VarDCT passes for **lossy** progressive encoding. `None` falls
    /// back to `progressive` (2 passes if set, else 1). `Some(1)` = single pass;
    /// `Some(n)` for n in 2..=4 = n-pass progressive with an automatic
    /// coarse-to-fine bit-shift schedule (`[n-1, .., 1, 0]`). Values above 4 are
    /// clamped (the per-pass shift field is 2 bits with no downsampling).
    /// Ignored when `lossless`. Overridden by `progressive_shifts` if set.
    pub progressive_passes: Option<u32>,
    /// Explicit per-pass coefficient-shift schedule for lossy progressive
    /// encoding, overriding `progressive_passes`. The length is the pass count;
    /// each entry is the decoder left-shift for that pass (0..=3). A larger
    /// pass-0 shift makes the first (preview) pass smaller and coarser. Must end
    /// in 0 and contain only values 0..=3; otherwise it is ignored. Examples:
    /// `[1,0]` (default 2-pass), `[2,0]` / `[3,0]` (coarser thumbnail then full),
    /// `[2,1,0]` (3-step ramp). Ignored when `lossless`.
    pub progressive_shifts: Option<Vec<u32>>,
    /// HDR luminance signaling. When `Some(nits)`, the codestream's tone-mapping
    /// metadata declares this peak display luminance (`intensity_target`), e.g.
    /// `10000.0` for PQ/HDR10 or a measured mastering peak. `None` leaves the
    /// SDR default. Must be > 0.
    pub intensity_target: Option<f32>,
    /// HDR mastering black level in nits (ToneMapping `min_nits`). Default 0.
    pub min_nits: f32,
    /// ToneMapping `relative_to_max_display`. Default false.
    pub relative_to_max_display: bool,
    /// ToneMapping `linear_below` (nits, or 0..1 if relative). Default 0.
    pub linear_below: f32,
    pub num_threads: usize,
    pub speed: Speed,
    /// Metric the lossy encoder tunes for (see [`Arbiter`]). Default
    /// [`Arbiter::Ssimulacra2`].
    pub arbiter: Arbiter,
    /// Decode-speed/density tradeoff for lossless encoding (see
    /// [`DecodingSpeed`]). Ignored for lossy.
    pub decoding_speed: DecodingSpeed,
    /// Near-lossless bound for `lossless` encodes: the maximum absolute error
    /// per channel, in input code values. `0` (default) keeps every sample
    /// exact. Alpha always stays exact. Ignored for lossy.
    pub near_lossless: u16,
    /// Code integer-upscaled content at its cell grid and let the decoder
    /// scale it back with a nearest-neighbor kernel: a `lossless` image whose
    /// 2x2, 4x4 or 8x8 cells are all one color (pixel art, a 2x asset) is
    /// coded at a half, quarter or eighth of its size, and such a region
    /// inside an image becomes a layer blended over the rest, which then gains
    /// an opaque alpha channel. Exact. The search costs about 30 ms per
    /// megapixel. Defaults to false. Ignored for lossy and progressive encodes.
    pub upsampling: bool,
    /// Lossy encoding arm selection (see [`LossyModular`]). Default `Off`.
    pub lossy_modular: LossyModular,
    /// Start the shared Squeeze pyramid vertically in XYB frames encoded
    /// with [LossyModular::Force]. This opt-in can change the decoded
    /// reconstruction. Defaults to false (start along the longer dimension).
    pub modular_vertical_first: bool,
    /// Shallow XYB Squeeze for motion-blurred photos, set by
    /// `directional_blur_frame`. Takes effect with forced lossy Modular at
    /// Medium, on frames with both dimensions in 64..=4096.
    pub(crate) modular_motion: bool,
    /// Shared Squeeze schedule for high-quality illustrations, set by
    /// `illustration_race` on its trial encode. Takes effect with forced
    /// lossy Modular, YCbCr, Medium, color input, distance 0.1 to 3.0 and,
    /// for RGBA, lossless alpha.
    pub(crate) modular_illustration: bool,
    /// Experimental: lift line/text colors into one palette frame with
    /// coverage alpha, blended over a VarDCT base that is free under the ink.
    /// Source color and edge statistics select the decomposition before the
    /// base and ink frames are encoded once. Supports 8-bit RGB/RGBA in XYB;
    /// non-opaque pixels stay in the base and retain their original alpha.
    /// Layered RGB declares an opaque alpha channel. Lossless and progressive
    /// DC ignore it. Defaults to false.
    pub ink_layer: bool,
    /// Experimental: flat-color art with antialiased edges is split in one
    /// pass into a lossless palette base and a lossless coverage frame
    /// (kBlend) that carries the antialiasing; other images are coded as
    /// usual. 8-bit RGB input only; the output is near-lossless and
    /// independent of `distance`. Defaults to false.
    pub vector_layers: bool,
    /// Crop frames for mixed composites (slides, posters, screen captures
    /// with photos): flat rectangles of an image the whole-image layer arms
    /// reject are cut out as cropped frames on the XYB lattice over a
    /// VarDCT base filled smooth under them, raced against the ordinary
    /// encode. 8-bit RGB lossy XYB only. Defaults to false.
    pub crop_frames: bool,
    /// Glyph templates for text screenshots: when the glyph patches find
    /// text recurring over different backgrounds (labels on panels, links on
    /// tinted rows), a second encode declares an opaque alpha channel and
    /// codes each such glyph once as a color-and-coverage template placed
    /// with alpha blending; the smaller file is kept. Images without such
    /// text pay nothing; images with it pay a second encode. Opaque integer
    /// RGB lossy input with [`EncodeConfig::patches`] only. Defaults to
    /// false; [`Speed::Medium`] and [`Speed::MediumSlow`] turn it on for
    /// glyphs over gradients alone.
    pub glyph_templates: bool,
    /// Progressive DC for lossy VarDCT: the 1:8 DC image is coded as its own
    /// squeezed modular frame ahead of the main frame, so a decoder can show
    /// previews refining from 1:256 to 1:8 before any AC data arrives.
    /// Costs some size. XYB frames without alpha only; other frames ignore it.
    /// Defaults to false.
    pub progressive_dc: bool,
    /// Squeeze levels of the progressive DC frame, finest first; each level
    /// halves the preview resolution. `None` (default) squeezes down to an
    /// 8x8 preview. `Some(n)` keeps the `n` finest levels, clamped to between
    /// one and the most the image allows; fewer levels give fewer, larger
    /// previews. A single level costs noticeably more size; two or more cost
    /// about the same as the full pyramid. Used only with `progressive_dc`.
    pub progressive_dc_levels: Option<u32>,
    /// Codestream order of the lossy VarDCT groups (see [`GroupOrder`]).
    /// Default [`GroupOrder::Scanline`].
    pub group_order: GroupOrder,
    /// Choose VarDCT transforms by what each candidate costs under the
    /// image's own coefficient statistics instead of a fixed rate model.
    /// Patterned and synthetic content compresses much better; photographs
    /// are about unchanged. Takes effect at [`Speed::MediumSlow`] and above, where it
    /// costs encode time. Defaults to true.
    pub learned_rate: bool,
    /// Optional HDR gain map (see [`GainMap`]). When set, the gain map is
    /// encoded as a second JPEG XL codestream and shipped in a `jhgm`
    /// container box together with its ISO 21496-1 metadata. Forces the
    /// output into the JXL container form.
    pub gain_map: Option<GainMap>,
    /// Color transform of lossy frames (see [`CodingTransform`]).
    pub coding_transform: CodingTransform,
    /// Decoder-side grain synthesis over lossy VarDCT frames (see
    /// [`Grain`]). The decoder adds fine high-passed noise scaled per
    /// intensity; the frame carries only the 8-point strength table. Lossy
    /// modular frames and lossless encodes ignore it. Default [`Grain::Off`].
    pub grain: Grain,
    /// The templated arm of the glyph-template race: glyph searches build
    /// templates (frames carry the declared opaque alpha).
    pub(crate) templates_active: bool,
    /// `glyph_templates` came from a speed tier below [`Speed::Slow`]: the
    /// race runs only for glyphs over smooth ground (labels on a ramp, text
    /// on a wallpaper gradient), which no other arm of those tiers shares.
    pub(crate) templates_ground_only: bool,
    /// `patches` came from the speed tier's lite default, not from
    /// `with_patches`: lossy frames only, without the Slow-tier races.
    pub(crate) patches_lite: bool,
    /// A lossy request coded losslessly (bi-level or few-level content):
    /// its frames count as a lossy encode's (`LosslessSettings::lossy_layer`).
    pub(crate) lossy_fallback: bool,
    /// Collects, for a lossy encode, each palette-coded file that has a
    /// smaller twin with reordered indices and the same pixels: the file
    /// as the mode races priced it, then the twin (see `swap_reordered`).
    pub(crate) reorder_twins: Option<ReorderTwins>,
    /// The plain arm of the glyph-template race: glyph searches report how
    /// many shapes templates could share.
    pub(crate) template_probe: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    /// The RGB samples are one gray plane repeated ([`encode_image_gray`]
    /// through the RGB arms): every file the arms write is a gray image.
    pub(crate) gray: bool,
}

/// Order in which a lossy VarDCT frame stores its groups. A progressive
/// decoder renders groups as they arrive, so this is the order the image
/// fills in. Costs a few bytes for the signaled permutation; the pixels are
/// identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupOrder {
    /// Row by row from the top left (the default).
    #[default]
    Scanline,
    /// Rings around the image center, each swept clockwise from the top;
    /// with several passes, every pass fills in from the center again.
    CenterFirst,
    /// Both corner-to-corner diagonals first, growing out from the center,
    /// then bands ever farther from them: the image draws an X that
    /// thickens until it fills the frame.
    Diagonals,
}

/// Which arm the **lossy** encoder uses. Besides VarDCT, jixel carries a lossy
/// modular arm (quantized Squeeze pyramid): multi-resolution residual coding
/// that outperforms block DCT on smooth/gradient-heavy content, most clearly
/// from medium quality down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LossyModular {
    /// VarDCT only (the default).
    #[default]
    Off,
    /// Encode BOTH arms per frame — the modular arm at a distance calibrated
    /// to match the VarDCT arm's quality — and keep the smaller frame.
    /// [`Speed::Slow`] and above (falls back to VarDCT otherwise).
    Auto,
    /// Always use the modular arm when the frame supports it (XYB: RGB
    /// without alpha; other coding transforms: any integer image, gray, CMYK
    /// and alpha included; all above tiny sizes); other frames fall back to
    /// VarDCT.
    Force,
}

#[derive(Debug, Clone)]
pub(crate) struct EncodeConfigImpl {
    pub(crate) distance: f32,
    pub(crate) color_encoding: ColorEncoding,
    pub(crate) icc_profile: Option<Vec<u8>>,
    pub(crate) exif: Option<Vec<u8>>,
    pub(crate) xmp: Option<Vec<u8>>,
    pub(crate) brotli_compression: Option<Arc<dyn BrotliCompression>>,
    pub(crate) orientation: Orientation,
    pub(crate) alpha: Option<AlphaPlane>,
    /// The `alpha` plane is the K channel of a CMYK image (kBlack).
    pub(crate) black: bool,
    /// Bit depth declared in the codestream (default: 8).
    pub(crate) bits_per_sample: BitsPerSample,
    /// If true, encode losslessly via the modular encoder. `distance` is then
    /// ignored. RGB and alpha both round-trip bit-perfectly.
    pub(crate) lossless: bool,
    pub(crate) region_policy: bool,
    /// A lossy request coded losslessly (bi-level or few-level content): its
    /// frames count as a lossy encode's (`LosslessSettings::lossy_layer`).
    pub(crate) lossy_fallback: bool,
    /// Collects, for a lossy encode, each palette-coded file that has a
    /// smaller twin with reordered indices and the same pixels: the file
    /// as the mode races priced it, then the twin (see `swap_reordered`).
    pub(crate) reorder_twins: Option<ReorderTwins>,
    /// Invisible-color preprocessing (see `EncodeConfig::fill_invisible`).
    pub(crate) fill_invisible: bool,
    pub(crate) progressive: bool,
    pub(crate) patches: bool,
    #[cfg(feature = "splines")]
    pub(crate) splines: bool,
    #[cfg(feature = "splines")]
    pub(crate) edge_splines: bool,
    #[cfg(feature = "splines")]
    pub(crate) dots: bool,
    /// Number of lossy VarDCT passes (see `EncodeConfig::progressive_passes`).
    pub(crate) progressive_passes: Option<u32>,
    /// Explicit per-pass shift schedule (see `EncodeConfig::progressive_shifts`).
    pub(crate) progressive_shifts: Option<Vec<u32>>,
    /// If true, the image is grayscale: the codestream declares a Gray color
    /// space so the decoder emits a single-channel (L / LA) image. Internally
    /// the data still flows through the XYB pipeline with R=G=B, so the X and B
    /// chroma channels are ~constant and cost almost nothing.
    pub(crate) grayscale: bool,
    /// HDR peak display luminance in nits (see `EncodeConfig::intensity_target`).
    pub(crate) intensity_target: Option<f32>,
    pub(crate) min_nits: f32,
    pub(crate) relative_to_max_display: bool,
    pub(crate) linear_below: f32,
    /// Worker-thread count for VarDCT encoding (see `EncodeConfig::num_threads`).
    pub(crate) num_threads: usize,
    pub(crate) speed: Speed,
    /// Decode-speed/density tradeoff for lossless (see `EncodeConfig::decoding_speed`).
    pub(crate) decoding_speed: DecodingSpeed,
    /// Near-lossless error bound (see `EncodeConfig::near_lossless`).
    pub(crate) near_lossless: u16,
    /// Nearest-neighbor upsampling of cell content (see `EncodeConfig::upsampling`).
    pub(crate) upsampling: bool,
    /// Pre-encoded `jhgm` gain map bundle (see `EncodeConfig::gain_map`).
    pub(crate) gain_map: Option<EncodedGainMap>,
    /// Decoder-side grain synthesis (see `EncodeConfig::grain`).
    pub(crate) grain: Grain,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            distance: 1.0,
            color_encoding: ColorEncoding::default(),
            icc_profile: None,
            exif: None,
            xmp: None,
            brotli_compression: None,
            orientation: Orientation::Normal,
            lossless: false,
            lossless_slow_region_policy: true,
            lossless_extraslow_region_policy: false,
            fill_invisible: true,
            alpha_distance: None,
            function_fields: true,
            function_fields_portable: false,
            progressive: false,
            patches: false,
            patch_epf: false,
            upsampling: false,
            #[cfg(feature = "splines")]
            splines: false,
            #[cfg(feature = "splines")]
            edge_splines: false,
            #[cfg(feature = "splines")]
            dots: false,
            progressive_passes: None,
            progressive_shifts: None,
            intensity_target: None,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
            num_threads: available_parallelism()
                .unwrap_or(NonZero::new(1).unwrap())
                .get(),
            speed: Speed::Fast,
            arbiter: Arbiter::Ssimulacra2,
            decoding_speed: DecodingSpeed::Slow,
            near_lossless: 0,
            lossy_modular: LossyModular::Off,
            modular_vertical_first: false,
            modular_motion: false,
            modular_illustration: false,
            ink_layer: false,
            vector_layers: false,
            crop_frames: false,
            glyph_templates: false,
            progressive_dc: false,
            progressive_dc_levels: None,
            group_order: GroupOrder::Scanline,
            learned_rate: true,
            gain_map: None,
            coding_transform: CodingTransform::Xyb,
            grain: Grain::Off,
            templates_active: false,
            templates_ground_only: false,
            patches_lite: false,
            lossy_fallback: false,
            reorder_twins: None,
            template_probe: None,
            gray: false,
        }
    }
}

impl Default for EncodeConfigImpl {
    fn default() -> Self {
        Self {
            distance: 1.0,
            color_encoding: ColorEncoding::default(),
            icc_profile: None,
            exif: None,
            xmp: None,
            brotli_compression: None,
            orientation: Orientation::Normal,
            alpha: None,
            black: false,
            bits_per_sample: BitsPerSample::Eight,
            lossless: false,
            region_policy: false,
            lossy_fallback: false,
            reorder_twins: None,
            fill_invisible: true,
            progressive: false,
            patches: false,
            upsampling: false,
            #[cfg(feature = "splines")]
            splines: false,
            #[cfg(feature = "splines")]
            edge_splines: false,
            #[cfg(feature = "splines")]
            dots: false,
            grayscale: false,
            progressive_passes: None,
            progressive_shifts: None,
            intensity_target: None,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
            num_threads: available_parallelism()
                .unwrap_or(NonZero::new(1).unwrap())
                .get(),
            speed: Speed::Fast,
            decoding_speed: DecodingSpeed::Slow,
            near_lossless: 0,
            gain_map: None,
            grain: Grain::Off,
        }
    }
}

impl EncodeConfigImpl {
    pub(crate) fn with_lossy_fallback(mut self, config: &EncodeConfig) -> Self {
        self.lossy_fallback = config.lossy_fallback;
        self.reorder_twins = config.reorder_twins.clone();
        self
    }

    /// Convenience builder with the given butteraugli distance and otherwise
    /// default settings (sRGB primaries and transfer).
    pub(crate) fn with_distance(distance: f32) -> Self {
        Self {
            distance,
            ..Self::default()
        }
    }

    /// Set the worker-thread count (see `EncodeConfig::num_threads`).
    pub(crate) fn with_num_threads(mut self, n: usize) -> Self {
        self.num_threads = n;
        self
    }

    /// Embed an ICC profile in the codestream (predicted + entropy-coded ICC stream).
    pub(crate) fn with_icc_profile(mut self, icc: Option<Vec<u8>>) -> Self {
        self.icc_profile = icc;
        self
    }
    pub(crate) fn with_exif(mut self, exif: Option<Vec<u8>>) -> Self {
        self.exif = exif;
        self
    }
    pub(crate) fn with_xmp(mut self, xmp: Option<Vec<u8>>) -> Self {
        self.xmp = xmp;
        self
    }
    pub(crate) fn with_brotli_compression(
        mut self,
        compressor: Option<Arc<dyn BrotliCompression>>,
    ) -> Self {
        self.brotli_compression = compressor;
        self
    }
    pub(crate) fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Attach the alpha plane, coded in the frame's modular streams.
    /// Length must equal `xsize * ysize` of the image passed to encode.
    pub(crate) fn with_alpha(mut self, alpha: AlphaPlane) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// Declare the extra plane as the K channel of a CMYK image.
    pub(crate) fn with_black(mut self, black: bool) -> Self {
        self.black = black;
        self
    }

    pub(crate) fn with_bits_per_sample(mut self, bps: BitsPerSample) -> Self {
        self.bits_per_sample = bps;
        self
    }

    pub(crate) fn with_lossless(mut self, lossless: bool) -> Self {
        self.lossless = lossless;
        self
    }

    fn with_region_policy(mut self, enabled: bool) -> Self {
        self.region_policy = enabled;
        self
    }

    pub(crate) fn with_fill_invisible(mut self, fill_invisible: bool) -> Self {
        self.fill_invisible = fill_invisible;
        self
    }

    pub(crate) fn with_progressive(mut self, progressive: bool) -> Self {
        self.progressive = progressive;
        self
    }

    pub(crate) fn with_patches(mut self, patches: bool) -> Self {
        self.patches = patches;
        self
    }

    #[cfg(feature = "splines")]
    pub(crate) fn with_splines(mut self, splines: bool) -> Self {
        self.splines = splines;
        self
    }

    #[cfg(feature = "splines")]
    pub(crate) fn with_edge_splines(mut self, edge_splines: bool) -> Self {
        self.edge_splines = edge_splines;
        self
    }

    #[cfg(feature = "splines")]
    pub(crate) fn with_dots(mut self, dots: bool) -> Self {
        self.dots = dots;
        self
    }

    pub(crate) fn with_progressive_passes(mut self, passes: Option<u32>) -> Self {
        self.progressive_passes = passes;
        self
    }

    pub(crate) fn with_progressive_shifts(mut self, shifts: Option<Vec<u32>>) -> Self {
        self.progressive_shifts = shifts;
        self
    }

    pub(crate) fn with_grain(mut self, grain: Grain) -> Self {
        self.grain = grain;
        self
    }

    /// Copy frame settings from a public `EncodeConfig`.
    pub(crate) fn with_progressive_from(self, config: &EncodeConfig) -> Self {
        let lossless = self.lossless;
        #[cfg(feature = "splines")]
        let this = self
            .with_splines(config.splines)
            .with_edge_splines(config.edge_splines)
            .with_dots(config.dots);
        #[cfg(not(feature = "splines"))]
        let this = self;
        this.with_progressive(config.progressive)
            .with_grain(config.grain)
            .with_fill_invisible(config.fill_invisible)
            .with_patches(config.patches_in(lossless))
            .with_progressive_passes(config.progressive_passes)
            .with_progressive_shifts(config.progressive_shifts.clone())
            .with_speed(config.speed)
            .with_decoding_speed(config.decoding_speed)
    }

    pub(crate) fn with_speed(mut self, speed: Speed) -> Self {
        self.speed = speed;
        self
    }

    pub(crate) fn with_decoding_speed(mut self, decoding_speed: DecodingSpeed) -> Self {
        self.decoding_speed = decoding_speed;
        self
    }

    pub(crate) fn with_near_lossless(mut self, max_error: u16) -> Self {
        self.near_lossless = max_error;
        self
    }

    pub(crate) fn with_upsampling(mut self, upsampling: bool) -> Self {
        self.upsampling = upsampling;
        self
    }

    /// Mark the image as grayscale (declares a Gray color space).
    pub(crate) fn with_grayscale(mut self, grayscale: bool) -> Self {
        self.grayscale = grayscale;
        self
    }

    /// Replace the color encoding (white point / primaries / transfer / intent).
    pub(crate) fn with_color_encoding(mut self, enc: ColorEncoding) -> Self {
        self.color_encoding = enc;
        self
    }

    pub(crate) fn tone_mapping(&self) -> ToneMappingParams {
        ToneMappingParams {
            intensity_target: self.intensity_target,
            min_nits: self.min_nits,
            relative_to_max_display: self.relative_to_max_display,
            linear_below: self.linear_below,
        }
    }

    pub(crate) fn with_intensity_target(mut self, nits: Option<f32>) -> Self {
        self.intensity_target = nits;
        self
    }

    /// Attach an already-encoded gain map bundle to be written as a `jhgm` box.
    pub(crate) fn with_gain_map(mut self, gain_map: Option<EncodedGainMap>) -> Self {
        self.gain_map = gain_map;
        self
    }
}

impl EncodeConfig {
    /// Convenience builder with the given butteraugli distance and otherwise
    /// default settings (sRGB primaries, linear transfer).
    pub fn with_distance(mut self, distance: f32) -> Self {
        self.distance = distance;
        self
    }

    /// Convenience builder with quality on a libjpeg-like 0..=100 scale.
    /// See [`distance_from_quality`] for the mapping.
    pub fn with_quality(self, quality: f32) -> Self {
        self.with_distance(distance_from_quality(quality))
    }

    /// Replace the color encoding (white point / primaries / transfer / intent).
    pub fn with_color_encoding(mut self, enc: ColorEncoding) -> Self {
        self.color_encoding = enc;
        self
    }

    /// Signal HDR peak display luminance (nits) in the tone-mapping metadata.
    pub fn with_intensity_target(mut self, nits: f32) -> Self {
        self.intensity_target = Some(nits);
        self
    }

    /// HDR mastering black level in nits (ToneMapping `min_nits`).
    pub fn with_min_nits(mut self, nits: f32) -> Self {
        self.min_nits = nits;
        self
    }

    /// Set ToneMapping `relative_to_max_display`.
    pub fn with_relative_to_max_display(mut self, rel: bool) -> Self {
        self.relative_to_max_display = rel;
        self
    }

    /// Set ToneMapping `linear_below` (nits, or 0..1 when relative).
    pub fn with_linear_below(mut self, v: f32) -> Self {
        self.linear_below = v;
        self
    }

    /// Whether frames may be blended over an XYB frame (crop stack, ink
    /// stack, layered function fields). libjxl blends XYB frames only when
    /// it decodes to the image's original color encoding
    /// (`stage_blending.cc`, "Blending in unsupported color space"), and an
    /// ICC-tagged XYB image never decodes to its original: djxl and every
    /// libjxl viewer fail on such a file. jxl-oxide decodes it either way.
    /// Single frames, patches (blended before the color transform) and
    /// non-XYB layers (lossless vector frames) are unaffected.
    pub(crate) fn xyb_layers_decodable(&self) -> bool {
        self.icc_profile.is_none()
    }

    pub(crate) fn tone_mapping(&self) -> ToneMappingParams {
        ToneMappingParams {
            intensity_target: self.intensity_target,
            min_nits: self.min_nits,
            relative_to_max_display: self.relative_to_max_display,
            linear_below: self.linear_below,
        }
    }

    /// The source's ICC profile, embedded in the codestream (predicted +
    /// entropy-coded ICC stream).
    ///
    /// A lossy XYB encode writes a profile that only restates
    /// [`EncodeConfig::color_encoding`] (sRGB, Display P3, Rec. 2020 or
    /// linear sRGB matrix/TRC profiles, D65) as that enum instead, with the
    /// profile's rendering intent, as libjxl does: the decoder converts XYB to
    /// the declared space either way. Set `color_encoding` to the profile's
    /// space for this to apply. Any other profile is embedded, and then the
    /// encode keeps to frames that libjxl can decode under it: no ink or
    /// crop-frame stacks, which libjxl cannot blend in an ICC-tagged XYB
    /// image. Lossless and non-XYB encodes always embed the profile.
    pub fn with_icc_profile(mut self, icc: Vec<u8>) -> Self {
        self.icc_profile = Some(icc);
        self
    }

    /// Embed EXIF/TIFF metadata (raw TIFF bytes) via an `Exif` container box.
    pub fn with_exif(mut self, exif: Vec<u8>) -> Self {
        self.exif = Some(exif);
        self
    }

    /// Embed an XMP packet via an uncompressed `xml ` container box.
    pub fn with_xmp(mut self, xmp: Vec<u8>) -> Self {
        self.xmp = Some(xmp);
        self
    }
    /// Compress EXIF and XMP metadata using a caller-provided Brotli encoder.
    pub fn with_brotli_compression(mut self, compressor: Box<dyn BrotliCompression>) -> Self {
        self.brotli_compression = Some(Arc::from(compressor));
        self
    }
    /// Set the image [`Orientation`].
    pub fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }
    pub fn with_lossless(mut self, lossless: bool) -> Self {
        self.lossless = lossless;
        self
    }

    /// Let a fitted model select a small region split in a close race at
    /// [`Speed::Slow`] when the whole frame has a glyph patch plan. Applies
    /// to regular lossless RGB8 frames through [`encode_image`] with
    /// [`DecodingSpeed::Slow`], without alpha, progressive encoding or
    /// upsampling. Defaults to true. Pass `false` to compare both complete
    /// encodes in close races. The encoded size can change, and the decoded
    /// pixels remain exact.
    pub fn with_lossless_slow_region_policy(mut self, enabled: bool) -> Self {
        self.lossless_slow_region_policy = enabled;
        self
    }

    /// Let a model fitted at [`Speed::ExtraSlow`] select a small region split
    /// when the whole frame has a glyph patch plan. The eligible inputs match
    /// [`EncodeConfig::with_lossless_slow_region_policy`]. Requires the
    /// `extraslow` feature and defaults to false. The encoded size can change,
    /// and the decoded pixels remain exact.
    pub fn with_lossless_extraslow_region_policy(mut self, enabled: bool) -> Self {
        self.lossless_extraslow_region_policy = enabled;
        self
    }

    /// Enable invisible-color preprocessing (see [`EncodeConfig::fill_invisible`]).
    /// Enabled by default; set to false to retain the original hidden colors
    /// as input to lossy encoding.
    pub fn with_fill_invisible(mut self, fill_invisible: bool) -> Self {
        self.fill_invisible = fill_invisible;
        self
    }

    /// Alpha distance of lossy frames (see [`EncodeConfig::alpha_distance`]);
    /// `0.0` keeps alpha lossless.
    pub fn with_alpha_distance(mut self, alpha_distance: f32) -> Self {
        self.alpha_distance = Some(alpha_distance);
        self
    }

    /// Function-like extra-channel coding (see
    /// [`EncodeConfig::function_fields`]). Enabled by default.
    pub fn with_function_fields(mut self, enabled: bool) -> Self {
        self.function_fields = enabled;
        self
    }

    /// Restrict function fields to syntax jxl-oxide 0.12.6 decodes (see
    /// [`EncodeConfig::function_fields_portable`]). Disabled by default.
    pub fn with_function_fields_portable(mut self, enabled: bool) -> Self {
        self.function_fields_portable = enabled;
        self
    }

    /// Enable progressive lossless. Only effective when `lossless`.
    pub fn with_progressive(mut self, progressive: bool) -> Self {
        self.progressive = progressive;
        self
    }

    /// Enable exact patch-dictionary matching with full rate comparison.
    pub fn with_patches(mut self, patches: bool) -> Self {
        self.patches = patches;
        self.patches_lite = false;
        self
    }

    /// Patches for a lossless (`true`) or lossy frame: the lite default
    /// covers lossy frames only.
    pub(crate) fn patches_in(&self, lossless: bool) -> bool {
        self.patches && !(lossless && self.patches_lite)
    }

    /// Fit the edge-preserving filter with glyph patches in the reconstruction
    /// (see [`EncodeConfig::patch_epf`]).
    pub fn with_patch_epf(mut self, enabled: bool) -> Self {
        self.patch_epf = enabled;
        self
    }

    /// Experimental spline coding for lossy VarDCT (see [`EncodeConfig::splines`]).
    /// Requires the `splines` Cargo feature.
    #[cfg(feature = "splines")]
    pub fn with_splines(mut self, splines: bool) -> Self {
        self.splines = splines;
        self
    }

    /// Experimental coherent edge coding (see [`EncodeConfig::edge_splines`]).
    /// Requires the `splines` Cargo feature.
    #[cfg(feature = "splines")]
    pub fn with_edge_splines(mut self, edge_splines: bool) -> Self {
        self.edge_splines = edge_splines;
        self
    }

    /// Experimental bright/dark dot coding for lossy VarDCT (see [`EncodeConfig::dots`]).
    /// Requires the `splines` Cargo feature.
    #[cfg(feature = "splines")]
    pub fn with_dots(mut self, dots: bool) -> Self {
        self.dots = dots;
        self
    }

    /// Code lossy frames in `transform` (see [`CodingTransform`]).
    pub fn with_coding_transform(mut self, transform: CodingTransform) -> Self {
        self.coding_transform = transform;
        self
    }

    /// Decoder-side grain synthesis (see [`EncodeConfig::grain`]).
    pub fn with_grain(mut self, grain: Grain) -> Self {
        self.grain = grain;
        self
    }

    /// Select the lossy encoding arm (see [`LossyModular`]).
    pub fn with_lossy_modular(mut self, mode: LossyModular) -> Self {
        self.lossy_modular = mode;
        self
    }

    /// Start the shared XYB Squeeze pyramid vertically when forcing lossy Modular.
    /// See [EncodeConfig::modular_vertical_first].
    pub fn with_modular_vertical_first(mut self, enabled: bool) -> Self {
        self.modular_vertical_first = enabled;
        self
    }

    /// Experimental ink layer for cel and line art (see
    /// [`EncodeConfig::ink_layer`]).
    pub fn with_ink_layer(mut self, ink_layer: bool) -> Self {
        self.ink_layer = ink_layer;
        self
    }

    /// Experimental vector layers for flat-color art (see
    /// [`EncodeConfig::vector_layers`]).
    pub fn with_vector_layers(mut self, vector_layers: bool) -> Self {
        self.vector_layers = vector_layers;
        self
    }

    /// Glyph templates for text screenshots (see
    /// [`EncodeConfig::glyph_templates`]).
    pub fn with_glyph_templates(mut self, glyph_templates: bool) -> Self {
        self.glyph_templates = glyph_templates;
        self.templates_ground_only = false;
        self
    }

    /// Crop frames for mixed composites (see [`EncodeConfig::crop_frames`]).
    pub fn with_crop_frames(mut self, crop_frames: bool) -> Self {
        self.crop_frames = crop_frames;
        self
    }

    /// Code the lossy DC as a progressive DC frame (see
    /// [`EncodeConfig::progressive_dc`]).
    pub fn with_progressive_dc(mut self, progressive_dc: bool) -> Self {
        self.progressive_dc = progressive_dc;
        self
    }

    /// Store the lossy VarDCT groups in `order` (see [`GroupOrder`]).
    pub fn with_group_order(mut self, order: GroupOrder) -> Self {
        self.group_order = order;
        self
    }

    /// Limit the progressive DC frame to its `levels` finest squeeze levels
    /// (see [`EncodeConfig::progressive_dc_levels`]).
    pub fn with_progressive_dc_levels(mut self, levels: u32) -> Self {
        self.progressive_dc_levels = Some(levels);
        self
    }

    /// Price VarDCT transform candidates by the image's own coefficient
    /// statistics (see [`EncodeConfig::learned_rate`]).
    pub fn with_learned_rate(mut self, learned_rate: bool) -> Self {
        self.learned_rate = learned_rate;
        self
    }

    /// Attach an HDR gain map (see [`GainMap`]). It is encoded as its own
    /// JPEG XL codestream and written into a `jhgm` container box.
    pub fn with_gain_map(mut self, gain_map: GainMap) -> Self {
        self.gain_map = Some(gain_map);
        self
    }

    /// Set the worker-thread count (see `EncodeConfig::num_threads`).
    pub fn with_num_threads(mut self, n: usize) -> Self {
        self.num_threads = n;
        self
    }

    /// Select the lossless decode-speed/density tradeoff (see [`DecodingSpeed`]).
    pub fn with_decoding_speed(mut self, decoding_speed: DecodingSpeed) -> Self {
        self.decoding_speed = decoding_speed;
        self
    }

    /// Bound the per-channel error of a lossless encode (see
    /// [`EncodeConfig::near_lossless`]).
    pub fn with_near_lossless(mut self, max_error: u16) -> Self {
        self.near_lossless = max_error;
        self
    }

    /// Decoder-side nearest-neighbor upsampling of integer-upscaled content
    /// (see [`EncodeConfig::upsampling`]).
    pub fn with_upsampling(mut self, upsampling: bool) -> Self {
        self.upsampling = upsampling;
        self
    }

    /// Select the metric the lossy encoder tunes for (see [`Arbiter`]).
    pub fn with_arbiter(mut self, arbiter: Arbiter) -> Self {
        self.arbiter = arbiter;
        self
    }

    /// Select the encode-speed/density tradeoff (see [`Speed`]).
    /// [`Speed::Slow`] and [`Speed::ExtraSlow`] also turn on [`EncodeConfig::patches`],
    /// [`EncodeConfig::glyph_templates`], [`EncodeConfig::patch_epf`],
    /// [`EncodeConfig::vector_layers`] and
    /// [`EncodeConfig::crop_frames`]; [`Speed::Medium`] and above turn on
    /// [`EncodeConfig::ink_layer`]. [`Speed::Medium`] and
    /// [`Speed::MediumSlow`] turn on a lite form of
    /// [`EncodeConfig::patches`] for lossy encodes (no lattice search,
    /// templates or patch EPF; lossless encodes keep patches off);
    /// [`EncodeConfig::with_patches`] after this call overrides it.
    pub fn with_speed(mut self, speed: Speed) -> Self {
        self.speed = speed;
        if speed.effort().patches_default {
            self.patches = true;
            self.glyph_templates = true;
            self.templates_ground_only = false;
            self.patch_epf = true;
            self.patches_lite = false;
        } else if speed.effort().patches_lite_default {
            if !self.patches {
                self.patches = true;
                self.patches_lite = true;
            }
            if !self.glyph_templates {
                self.glyph_templates = true;
                self.templates_ground_only = true;
            }
        }
        if speed.effort().ink_layer_default {
            self.ink_layer = true;
        }
        if speed.effort().vector_layers_default {
            self.vector_layers = true;
            self.crop_frames = true;
        }
        self
    }
}

pub fn distance_from_quality(quality: f32) -> f32 {
    assert!(!quality.is_nan(), "quality must not be NaN");
    let q = quality.clamp(0.0, 100.0);
    let d = if q >= 99.0 {
        // Reserve the final quality point for the practical VarDCT ceiling:
        // q99 = 0.10, q100 = 0.05.
        0.05 * 2.0f32.powf(100.0 - q)
    } else if q >= 90.0 {
        // Logarithmic upper range: q90 = 1.0, q99 = 0.1.
        10.0f32.powf((99.0 - q) / 9.0 - 1.0)
    } else if q >= 30.0 {
        0.1 + (100.0 - q) * 0.09
    } else {
        6.24 + 2.5f32.powf((30.0 - q) / 5.0) / 6.25
    };
    d.min(25.0)
}

/// Adaptive B-bias opsin swap for yellow content that quantization would
/// desaturate (two tiers, `Speed::Slow` only — see `yellow_opsin`). Must run
/// after linearization and before any XYB conversion; the non-spec matrix is
/// signaled via the explicit CustomTransformData bundle in `write_headers`.
fn apply_yellow_opsin(ctx: &mut EncodingContext, linear: &Image3F, distance: f32) {
    if !ctx.speed.effort().yellow_opsin || !ctx.coding.is_xyb() {
        return;
    }
    let selection = crate::yellow_opsin::select_yellow(linear, distance, &ctx.thread_pool);
    if let Some(m) = selection.matrix {
        ctx.set_xyb_matrix(m, distance, selection.default_channel_weights);
    }
    // The yellow selector runs before XYB conversion, so the post-XYB
    // `x_heavy` flag is not available yet. Apply only its own staged B scale
    // here; `frame::encode_frame` ORs in the X-gradient decision later.
    ctx.raise_b_qm_scale(selection.b_qm_scale);
}

/// Squeeze quantizer distance of lossy alpha per unit of alpha distance, in
/// the lossy-modular arm's luma units.
const ALPHA_SQUEEZE_SCALE: f32 = 4.0;
const MAX_ALPHA_DISTANCE: f32 = 25.0;

/// Whether lossy alpha learns its context trees. The trees use no weighted
/// predictor, so the tree-free decoding tier rules them out; they halve the
/// alpha bits but cost encode time, so only the slow tiers learn them.
fn alpha_learned_trees(config: &EncodeConfig) -> bool {
    config.decoding_speed != DecodingSpeed::Fastest
        && matches!(config.speed, Speed::Slow | Speed::ExtraSlow)
}

pub(crate) fn alpha_plane_tree(
    speed: Speed,
    decoding_speed: DecodingSpeed,
) -> Option<crate::lossless::PlaneTreeBudget> {
    use crate::lossless::PlaneTreeBudget;
    if decoding_speed == DecodingSpeed::Fastest {
        return None;
    }
    match speed {
        Speed::UltraFast => None,
        Speed::Fastest | Speed::Fast => Some(PlaneTreeBudget {
            samples: 1 << 16,
            leaves: 16,
            gradient_only: true,
        }),
        Speed::Medium | Speed::MediumSlow => Some(PlaneTreeBudget {
            samples: 1 << 18,
            leaves: 256,
            gradient_only: false,
        }),
        Speed::Slow | Speed::ExtraSlow => Some(PlaneTreeBudget::FULL),
    }
}

pub(crate) fn lossy_context(
    config: &EncodeConfig,
    distance: f32,
    xyb: XybMatrix,
    pixels: usize,
) -> EncodingContext {
    // The fastest tiers' work per pixel is deliberately small, so
    // oversubscribing tiny images spends more time constructing and
    // synchronizing workers than it saves. Keep the requested count as a maximum and give each active lane
    // roughly 64K pixels; larger images still receive the full thread budget.
    let num_threads = if config.speed.effort().full_threads {
        config.num_threads
    } else {
        config.num_threads.min(pixels.div_ceil(64 * 1024).max(1))
    };
    let mut ctx = EncodingContext::new(config.speed, config.arbiter, xyb, distance, num_threads);
    ctx.lossy_modular = config.lossy_modular;
    ctx.modular_vertical_first = config.modular_vertical_first;
    ctx.modular_motion = config.modular_motion;
    ctx.modular_illustration = config.modular_illustration;
    ctx.progressive_dc = config.progressive_dc;
    ctx.progressive_dc_levels = config.progressive_dc_levels;
    ctx.group_order = config.group_order;
    ctx.learned_rate = config.learned_rate && config.speed.effort().learned_rate;
    ctx.grain = config.grain;
    let alpha_distance = match config.alpha_distance {
        None => distance,
        Some(d) if d.is_nan() => 0.0,
        Some(d) => d.clamp(0.0, MAX_ALPHA_DISTANCE),
    };
    ctx.extra_squeeze_distance = ALPHA_SQUEEZE_SCALE * alpha_distance;
    ctx.extra_learned_trees = alpha_learned_trees(config);
    ctx.extra_plane_tree = alpha_plane_tree(config.speed, config.decoding_speed);
    ctx.extra_context_trees = config.decoding_speed != DecodingSpeed::Fastest;
    ctx.alpha_patches = config.patches && !config.patches_lite;
    ctx.patch_epf = config.patch_epf;
    ctx.patch_lite = config.patches_lite;
    ctx.glyph_templates = config.templates_active && config.patches;
    ctx.template_probe = config.template_probe.clone();
    ctx.template_ground_only = config.templates_ground_only;
    // The representation is color-agnostic: the plane is judged against its
    // own ordinary coding, on views that need no color management.
    ctx.function_fields = config.function_fields
        && config.speed >= Speed::Medium
        && pixels <= crate::function_fields::MAX_PIXELS
        && config.grain == Grain::Off
        && !config.progressive_dc
        && progressive_schedule(
            config.progressive,
            config.progressive_passes,
            config.progressive_shifts.as_deref(),
        ) == [0]
        && config.decoding_speed == DecodingSpeed::Slow;
    ctx.function_fields_layered = ctx.function_fields && config.xyb_layers_decodable();
    ctx.function_fields_portable = config.function_fields_portable;
    ctx.function_fields_exact = ctx.function_fields
        && cfg!(feature = "extraslow")
        && config.speed >= Speed::ExtraSlow
        && config.icc_profile.is_none()
        && config.color_encoding.primaries == crate::Primaries::Bt709
        && config.color_encoding.white_point == crate::WhitePoint::D65
        && config.color_encoding.transfer == crate::TransferFunction::Srgb
        && config.intensity_target.is_none_or(|nits| nits <= 255.0);
    #[cfg(feature = "splines")]
    {
        let slow = config.speed.effort().splines && config.decoding_speed == DecodingSpeed::Slow;
        ctx.splines = config.splines && slow;
        // ExtraSlow codes edge pairs unasked, at a wider rate reserve.
        let default_on = config.speed >= Speed::ExtraSlow;
        ctx.edge_splines = (config.edge_splines || default_on) && slow;
        if !config.edge_splines && default_on {
            ctx.edge_side_margin = crate::splines::DEFAULT_ON_EDGE_SIDE_MARGIN;
        }
        ctx.dots = config.dots && slow;
    }
    ctx
}

pub(crate) fn for_each_linear_band<F>(
    image: &mut Image3F,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    f: F,
) where
    F: Fn(usize, [&mut [f32]; 3]) + Sync,
{
    let mut pixel_start = 0;
    let mut jobs: Vec<_> = image
        .row_bands_mut(ctx.thread_pool.num_threads())
        .into_iter()
        .map(|band| {
            let start = pixel_start;
            pixel_start += band[0].len();
            Some((start, band))
        })
        .collect();

    if jobs.len() <= 1 {
        for job in jobs {
            let (start, band) = job.unwrap();
            f(start, band);
        }
    } else {
        ctx.thread_pool
            .steal_for_each_mut(scratch, &mut jobs, |_i, job, _scratch| {
                let (start, band) = job.take().unwrap();
                f(start, band);
            });
    }
}

fn linearize_rgb<T, X, const CHANNELS: usize>(
    input: &[T],
    width: usize,
    height: usize,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    transform: &X,
) -> Image3F
where
    T: Copy + Sync,
    X: RgbBlockTransform<T>,
{
    debug_assert!(CHANNELS >= 3);
    let mut linear = Image3F::new(width, height);
    for_each_linear_band(&mut linear, ctx, scratch, |pixel_start, [r, g, b]| {
        let src = &input[pixel_start * CHANNELS..][..r.len() * CHANNELS];
        transform.transform_block(src.as_chunks::<CHANNELS>().0, [r, g, b]);
    });
    linear
}

/// Apply the crop backgrounds before linearization using one bounded RGB
/// block per worker. Only blocks touching a crop need a mutable copy.
fn linearize_crop_base(
    input: &[u8],
    width: usize,
    height: usize,
    fills: &[(crate::crop_frames::CropBox, [u8; 3])],
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    transform: &ColorTransform<TransferLut>,
) -> Image3F {
    // A multiple of the color shapers' 1-, 2-, and 4-pixel SIMD batches
    // preserves the lane and tail positions within each original row band.
    const BLOCK: usize = 2048;
    let input = input.as_chunks::<3>().0;
    let mut linear = Image3F::new(width, height);
    for_each_linear_band(&mut linear, ctx, scratch, |pixel_start, [r, g, b]| {
        let mut staged = [[0u8; 3]; BLOCK];
        let band = &input[pixel_start..][..r.len()];
        for (i, (((src, r), g), b)) in band
            .chunks(BLOCK)
            .zip(r.chunks_mut(BLOCK))
            .zip(g.chunks_mut(BLOCK))
            .zip(b.chunks_mut(BLOCK))
            .enumerate()
        {
            let start = pixel_start + i * BLOCK;
            let end = start + src.len();
            let first_row = start / width;
            let end_row = end.div_ceil(width);
            let mut painted = false;
            for &(bounds, color) in fills {
                for y in first_row.max(bounds.y0)..end_row.min(bounds.y0 + bounds.height) {
                    let row_start = y * width + bounds.x0;
                    let from = start.max(row_start);
                    let to = end.min(row_start + bounds.width);
                    if from < to {
                        if !painted {
                            staged[..src.len()].copy_from_slice(src);
                            painted = true;
                        }
                        staged[from - start..to - start].fill(color);
                    }
                }
            }
            let src = if painted { &staged[..src.len()] } else { src };
            transform.transform_block(src, [r, g, b]);
        }
    });
    linear
}

fn linearize_gray<T, D, const CHANNELS: usize>(
    input: &[T],
    width: usize,
    height: usize,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    decoder: &D,
) -> Image3F
where
    T: Copy + Sync,
    D: TransferDecoder<T>,
{
    let input = input.as_chunks::<CHANNELS>().0;
    let mut linear = Image3F::new(width, height);
    for_each_linear_band(&mut linear, ctx, scratch, |pixel_start, [r, g, b]| {
        let src = &input[pixel_start..][..r.len()];
        for (((r, g), b), pixel) in r
            .iter_mut()
            .zip(g.iter_mut())
            .zip(b.iter_mut())
            .zip(src.iter())
        {
            let linear = decoder.decode(pixel[0]);
            *r = linear;
            *g = linear;
            *b = linear;
        }
    });
    linear
}

/// Atlas area templates must save, per image pixel, before the templated
/// encode is tried: below it the opaque alpha and the un-premultiplied base
/// cost about what the shared tiles save (text screenshots: wins from 0.0064,
/// losses and ties under 0.002).
const TEMPLATE_MIN_SAVED_SHARE: f64 = 0.002;

/// Encode interleaved 8-bit RGB samples. Lossy encoding interprets the samples
/// using `config.color_encoding`; the default is sRGB.
pub fn encode_image(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image(input, width, height, config)
        });
    }
    // Lossy RGB samples that repeat one gray plane code as the gray image
    // (as lossless ones do, see `encode_gray_input`): its file declares one
    // color channel, and shaded art takes the gray path's quantized page
    // (`few_level::quantize_shaded`).
    let gray = !config.lossless
        && config.icc_profile.is_none()
        && checked_buffer_size::<u8>(width, height, 3).is_ok_and(|size| size == input.len())
        && crate::gray_scan::is_gray(input, width, 3);
    if !gray && let Some(blurred) = motion::directional_blur_frame(input, width, height, config) {
        return blurred;
    }
    let encode = |config: &EncodeConfig| {
        if gray {
            encode_image_gray(&gray_plane(input), width, height, config)
        } else {
            encode_image_selected(input, width, height, config)
        }
    };
    swap_reordered(config, |config| {
        let coded = encode(config)?;
        Ok(illustration_race::<3>(
            input, width, height, config, coded, encode,
        ))
    })
}

type ReorderTwins = Arc<std::sync::Mutex<Vec<(Vec<u8>, Vec<u8>)>>>;

/// Hold smaller equivalent files outside the lossy mode comparisons.
/// Once all races finish, return the chosen file's reordered twin when
/// it has one. A reordered frame decodes to the same pixels and is smaller,
/// but letting it compete would move the races between lossy modes: on a
/// Tatoeba screenshot at d3 the cheaper palette file then beat a file
/// 13 SSIMULACRA2 points better.
fn swap_reordered(
    config: &EncodeConfig,
    encode: impl FnOnce(&EncodeConfig) -> Result<Vec<u8>, EncodeError>,
) -> Result<Vec<u8>, EncodeError> {
    if config.lossless || config.speed < Speed::Medium || config.reorder_twins.is_some() {
        return encode(config);
    }
    let mut holding = config.clone();
    let twins = ReorderTwins::default();
    holding.reorder_twins = Some(Arc::clone(&twins));
    let coded = encode(&holding)?;
    let twin = twins.lock().ok().and_then(|mut twins| {
        let at = twins.iter().position(|(held, _)| *held == coded)?;
        Some(twins.swap_remove(at).1)
    });
    Ok(twin.unwrap_or(coded))
}

/// Fewest source colours the wide palette fallback takes at Medium.
const WIDE_MIN_COLORS: usize = 512;
/// Above Medium the encoder's own file is closer to exact on low-colour
/// sources: at Slow a 777-colour heatmap lost 5 SSIMULACRA2 points to the
/// fallback and a 3,195-colour screenshot 0.3-0.8, while its 11 clean wins
/// had 6,177 colours or more.
const WIDE_MIN_COLORS_SLOW: usize = 4096;

/// An RGBA image races when at most one pixel in this many is not opaque.
const ILLUSTRATION_MAX_CLEAR_SHARE: usize = 64;

/// One shared-Squeeze YCbCr encode of a colour illustration from Medium up,
/// d 0.5-1.25, opened by `squeeze_gate` and kept when it is smaller.
fn illustration_race<const C: usize>(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    coded: Vec<u8>,
    encode: impl FnOnce(&EncodeConfig) -> Result<Vec<u8>, EncodeError>,
) -> Vec<u8> {
    if config.lossless
        || config.speed < Speed::Medium
        || config.lossy_modular != LossyModular::Off
        || config.coding_transform != CodingTransform::Xyb
        || config.progressive
        || config.progressive_dc
        || config.near_lossless != 0
        || config.icc_profile.is_some()
        || config.gray
        || !checked_buffer_size::<u8>(width, height, C).is_ok_and(|size| size == input.len())
    {
        return coded;
    }
    let sample = crate::squeeze_gate::Sample::read(input.as_chunks::<C>().0, width, height);
    let Some((distance, max_ratio)) = sample.illustration(config.distance, coded.len()) else {
        return coded;
    };
    // The profile codes alpha exactly, which pays only on a nearly opaque
    // image: two RGBA wins had 0.2-0.3 % non-opaque pixels, and 15 images
    // that lost 45 races had 15-100 %.
    if C == 4 {
        let clear = input.iter().skip(3).step_by(4).filter(|&&a| a != 255).count();
        if clear * ILLUSTRATION_MAX_CLEAR_SHARE > width * height {
            return coded;
        }
    }
    let mut art = config.clone();
    art.coding_transform = CodingTransform::YCbCr;
    art.lossy_modular = LossyModular::Force;
    art.modular_illustration = true;
    // The profile needs exact alpha, which is never worse than the request.
    if C == 4 {
        art.alpha_distance = Some(0.0);
    }
    art.distance = distance;
    match encode(&art) {
        Ok(bytes) if (bytes.len() as f64) < max_ratio * coded.len() as f64 => bytes,
        _ => coded,
    }
}

fn encode_image_selected(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if let Some(shifted) = jpeg_grid_frame(input, width, height, config) {
        return shifted;
    }
    let coded = encode_rgb_templates(input, width, height, config)?;
    // Once, against the finished file: the lossy arms code the image
    // several times over on their way to it.
    let (mixed, priced) = mix_palette_arm(input, width, height, config, coded.len())?;
    if let Some(mixed) = mixed {
        return Ok(mixed);
    }
    if let Some(page) = palette_page_arm(input, width, height, config, coded.len())? {
        return Ok(page);
    }
    // One full RGB palette write from Medium up. Keep the file already
    // selected by the encoder unless this new proposal saves at least 5%.
    if !priced
        && config.speed >= Speed::Medium
        && mix_palette_codes(config)
        && let Some(frame) = crate::mix_palette::extended_candidate(
            input.as_chunks::<3>().0,
            width,
            height,
            config.distance,
            0.9 * page_error_limit(config.distance),
            coded.len(),
            if config.speed > Speed::Medium {
                WIDE_MIN_COLORS_SLOW
            } else {
                WIDE_MIN_COLORS
            },
        )
    {
        let mut exact = config.clone();
        exact.lossless = true;
        exact.lossy_fallback = true;
        if let Ok(bytes) = encode_image_rgb(frame.as_flattened(), width, height, &exact)
            && (bytes.len() as f64) < PAGE_MARGIN * coded.len() as f64
        {
            return Ok(bytes);
        }
    }
    Ok(coded)
}

/// A crop of a coarse JPEG that starts off its 8x8 grid codes as one plain
/// frame moved back onto it: up to seven repeated columns and rows before the
/// canvas, which the frame's negative origin hides again. Aligned, each
/// source block's near-zero coefficients stay near zero.
fn jpeg_grid_frame(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Option<Result<Vec<u8>, EncodeError>> {
    if config.lossless
        || config.near_lossless != 0
        || config.gray
        || config.progressive_dc
        || config.lossy_modular == LossyModular::Force
        || config.distance.is_nan()
        || config.distance > JPEG_GRID_MAX_DISTANCE
        || width + 7 > MAX_DIMENSION
        || height + 7 > MAX_DIMENSION
    {
        return None;
    }
    let (x, y) = crate::jpeg_grid::detect_shift(input, width, height)?;
    let (px, py) = (usize::from(x), usize::from(y));
    let padded = crate::jpeg_grid::pad_left_top(input, width, height, px, py);
    Some(encode_rgb_frame_at(&padded, width + px, height + py, config, (x, y)))
}

/// Coarsest distance at which a detected JPEG grid moves the frame. Up to
/// here crops of quality 30-70 JPEGs gain on every metric (Medium, distance
/// 1: 7-35% smaller and 3-5 dB closer). Past it the frame quantizes more
/// coarsely than the source did: PSNR still gains, Butteraugli is level and
/// SSIMULACRA2 loses 1-7%.
const JPEG_GRID_MAX_DISTANCE: f32 = 1.5;

/// [`encode_image`] of a prepared config without the palette arm: what the
/// arms that code the image or its crops again call.
fn encode_rgb_templates(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    // Templates need an alpha channel and an RGB atlas: a gray image keeps
    // the plain encode.
    if config.gray {
        return encode_image_rgb(input, width, height, config);
    }
    race_glyph_templates(config, width, height, |config| {
        if config.templates_active {
            encode_lossy_u8_alpha::<3>(input, width, height, config)
        } else {
            encode_image_rgb(input, width, height, config)
        }
    })
}

/// The glyph-template race of an opaque RGB image. Templates need an alpha
/// channel, which the image declares only when it pays: the plain encode
/// reports the atlas area templates would save, and only a large enough
/// share races a second encode with an opaque 8-bit alpha (`encode` is
/// called with `templates_active` set for it); the smaller file is kept.
fn race_glyph_templates(
    config: &EncodeConfig,
    width: usize,
    height: usize,
    encode: impl Fn(&EncodeConfig) -> Result<Vec<u8>, EncodeError>,
) -> Result<Vec<u8>, EncodeError> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let race = config.glyph_templates
        && config.patches
        && !config.lossless
        && config.near_lossless == 0
        && config.coding_transform == CodingTransform::Xyb
        && !config.progressive_dc;
    if !race {
        return encode(config);
    }
    let probe = Arc::new(AtomicUsize::new(0));
    let mut plain_config = config.clone();
    plain_config.glyph_templates = false;
    plain_config.template_probe = Some(Arc::clone(&probe));
    let plain = encode(&plain_config)?;
    let saved = probe.load(Ordering::Relaxed) as f64;
    if saved < TEMPLATE_MIN_SAVED_SHARE * (width * height) as f64 {
        return Ok(plain);
    }
    let mut templated_config = config.clone();
    templated_config.glyph_templates = false;
    templated_config.templates_active = true;
    Ok(match encode(&templated_config) {
        Ok(templated) if templated.len() < plain.len() => templated,
        _ => plain,
    })
}

/// A lossy request for an opaque 8-bit image of at most two colors is coded
/// by the lossless coder, after the outline flips its distance allows
/// ([`flip_bilevel`]). The bi-level lossless coder is smaller than
/// every lossy arm on such images even before that: 25 scans, drawings, manga pages and
/// dithers came out 33 % smaller at Medium (where the lossy file reached
/// SSIMULACRA2 90, and below zero on dithers at distance 3) and 9 % smaller
/// at Slow, larger on one by 1 %. Requests that ask for something the
/// lossless frame does not give (progressive passes, grain, a non-XYB
/// transform) keep the lossy path.
fn bilevel_codes_exactly(config: &EncodeConfig) -> bool {
    !config.lossless
        && config.near_lossless == 0
        && !config.progressive
        && !config.progressive_dc
        && !config.upsampling
        && config.coding_transform == CodingTransform::Xyb
        && config.grain == Grain::Off
}

/// The lossy step every bi-level encode takes: `pixels` (of at most two
/// colors) with the outline pixels flipped that the page's own context
/// model finds costly, as far as `distance` allows and without changing any
/// shape's topology (see [`crate::bilevel_lossy::flip_pixels`]); `None`
/// when nothing changes.
fn flip_bilevel<const CHANNELS: usize>(
    pixels: &[[u8; CHANNELS]],
    width: usize,
    height: usize,
    distance: f32,
) -> Option<Vec<[u8; CHANNELS]>> {
    let budget = crate::bilevel_lossy::FlipBudget::at(distance)?;
    let (mut ink, colors) = bilevel_ink(pixels)?;
    // A screen codes through exact repeats, which flips would break: a
    // screentone scan came out 5-10 % larger flipped. A dither has no
    // outlines to move.
    if crate::lossless::is_bilevel_screen(&ink, width, height)
        || crate::bilevel_lossy::is_dither(&ink, width, height)
        || crate::bilevel_lossy::flip_pixels(&mut ink, width, height, budget) == 0
    {
        return None;
    }
    Some(ink.iter().map(|&ink| colors[usize::from(ink)]).collect())
}

/// A gray RGB image (every pixel has equal components) that is few-level
/// line art, quantized for the lossless coder (see [`crate::few_level`]);
/// `None` for anything else.
fn few_level_rgb(
    pixels: &[[u8; 3]],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Option<Vec<[u8; 3]>> {
    if !pixels.iter().all(|&[r, g, b]| r == g && g == b) {
        return None;
    }
    let gray: Vec<u8> = pixels.iter().map(|pixel| pixel[0]).collect();
    let quantized = crate::few_level::quantize(&gray, width, height, config.distance)?;
    Some(quantized.iter().map(|&value| [value; 3]).collect())
}

/// The ink mask of a two-color image with its `[paper, ink]` colors; the
/// rarer color is the ink. `None` for a single color.
fn bilevel_ink<const CHANNELS: usize>(
    pixels: &[[u8; CHANNELS]],
) -> Option<(Vec<bool>, [[u8; CHANNELS]; 2])> {
    let first = *pixels.first()?;
    let other = *pixels.iter().find(|&&pixel| pixel != first)?;
    let first_count = pixels.iter().filter(|&&pixel| pixel == first).count();
    let (ink_color, paper_color) = if 2 * first_count <= pixels.len() {
        (first, other)
    } else {
        (other, first)
    };
    Some((
        pixels.iter().map(|&pixel| pixel == ink_color).collect(),
        [paper_color, ink_color],
    ))
}

/// No third color among `pixels`.
fn at_most_two_colors<const CHANNELS: usize>(pixels: &[[u8; CHANNELS]]) -> bool {
    let Some(&first) = pixels.first() else {
        return true;
    };
    let mut second = None;
    pixels
        .iter()
        .all(|&pixel| pixel == first || *second.get_or_insert(pixel) == pixel)
}

/// The RGB encode proper (see [`encode_image`]).
fn encode_image_rgb(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    let expected = checked_buffer_size::<u8>(width, height, 3)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: input.len(),
        });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }
    if bilevel_codes_exactly(config) && at_most_two_colors(input.as_chunks::<3>().0) {
        let mut exact = config.clone();
        exact.lossless = true;
        exact.lossy_fallback = true;
        let flipped = flip_bilevel(input.as_chunks::<3>().0, width, height, config.distance);
        let pixels = flipped.as_deref().unwrap_or(input.as_chunks::<3>().0);
        return encode_image_rgb(pixels.as_flattened(), width, height, &exact);
    }
    if bilevel_codes_exactly(config)
        && let Some(quantized) = few_level_rgb(input.as_chunks::<3>().0, width, height, config)
    {
        let mut exact = config.clone();
        exact.lossless = true;
        exact.lossy_fallback = true;
        return encode_image_rgb(quantized.as_flattened(), width, height, &exact);
    }
    if config.lossless && config.gray {
        let mut exact = config.clone();
        exact.gray = false;
        return encode_gray_impl::<1>(&gray_plane(input), width, height, &exact);
    }
    if config.lossless {
        let region_policy = !config.upsampling
            && match config.speed {
                Speed::Slow => config.lossless_slow_region_policy,
                Speed::ExtraSlow => {
                    cfg!(feature = "extraslow") && config.lossless_extraslow_region_policy
                }
                _ => false,
            };
        return encode_with_config_loseless(
            input,
            width,
            height,
            false,
            8,
            &EncodeConfigImpl::with_distance(config.distance)
                .with_lossless(config.lossless)
                .with_region_policy(region_policy)
                .with_lossy_fallback(config)
                .with_progressive(config.progressive)
                .with_patches(config.patches_in(config.lossless))
                .with_icc_profile(config.icc_profile.clone())
                .with_exif(config.exif.clone())
                .with_gain_map(encode_gain_map(config)?)
                .with_xmp(config.xmp.clone())
                .with_brotli_compression(config.brotli_compression.clone())
                .with_orientation(config.orientation)
                .with_color_encoding(config.color_encoding)
                .with_intensity_target(config.intensity_target)
                .with_speed(config.speed)
                .with_decoding_speed(config.decoding_speed)
                .with_near_lossless(config.near_lossless)
                .with_upsampling(config.upsampling)
                .with_num_threads(config.num_threads),
        );
    }
    encode_rgb_lossy_arms(input, width, height, config)
}

/// The one plane of RGB samples that repeat a gray plane.
fn gray_plane(rgb: &[u8]) -> Vec<u8> {
    let pixels = rgb.as_chunks::<3>().0;
    debug_assert!(pixels.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    pixels.iter().map(|p| p[1]).collect()
}

/// Whether the mix-palette arms run: lossy XYB sRGB at `Medium` and up.
fn mix_palette_codes(config: &EncodeConfig) -> bool {
    bilevel_codes_exactly(config)
        && config.speed >= Speed::Medium
        && matches!(
            config.color_encoding.transfer,
            crate::color_encoding::TransferFunction::Srgb
        )
        && config.icc_profile.is_none()
}

/// Flat-color art quantized to fills and their mixes and coded losslessly,
/// when that is smaller than the `lossy` file (see
/// [`crate::mix_palette::search`]); `None` for any other frame.
/// The second result tracks full-frame writes, ignoring any crop probe.
fn mix_palette_arm(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    lossy: usize,
) -> Result<(Option<Vec<u8>>, bool), EncodeError> {
    if !mix_palette_codes(config) {
        return Ok((None, false));
    }
    let mut exact = config.clone();
    exact.lossless = true;
    exact.lossy_fallback = true;
    let mut priced = false;
    let chosen = crate::mix_palette::search(
        input.as_chunks::<3>().0,
        width,
        height,
        config.distance,
        lossy,
        || 0.0,
        None,
        config.speed,
        |frame, _, width, height, speed| {
            priced |= frame.as_flattened().len() == input.len();
            exact.speed = speed;
            encode_image_rgb(frame.as_flattened(), width, height, &exact)
        },
    )?;
    Ok((chosen, priced))
}

/// The share of [`crate::mix_palette::estimated_bytes`] of an alpha plane
/// that the RGBA arm counts as the plane's lossless bytes. On 30 flat-art
/// planes those bytes came out 0.55..1.07 times the estimate (quartiles):
/// the low side keeps every frame that wins, while the estimate alone
/// spent ×1.8 of the lossy encode on frames that never did.
const ALPHA_ESTIMATE_SHARE: f64 = 0.5;
/// The RGBA arm gives a frame up past this ratio of its estimate (with the
/// alpha share) to the `lossy` file. On the 32 flat RGBA images at `Medium`
/// every frame that won was within 1.14 of it, and the 13 frames coded
/// between 1.17 and the plain arm's 1.4 all lost: the arm's cost there
/// came down from +44 % to +35 % of the lossy encode, all of the wins kept.
const RGBA_ESTIMATE_MAX: f64 = 1.2;

/// [`mix_palette_arm`] of an RGBA frame: the palette of its color, with
/// invisible pixels taking the color to their left, and its alpha exact,
/// coded losslessly. Measured 2026-12-01 on 32 flat RGBA images at
/// `Medium`: it takes 34 of 128 files, −11 % bytes over the set.
fn rgba_mix_palette_arm(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    lossy: usize,
) -> Result<Option<Vec<u8>>, EncodeError> {
    if !mix_palette_codes(config) {
        return Ok(None);
    }
    let pixels = input.as_chunks::<4>().0;
    let mut color = Vec::with_capacity(pixels.len());
    let mut left = [0u8; 3];
    for &[r, g, b, a] in pixels {
        if a != 0 {
            left = [r, g, b];
        }
        color.push(left);
    }
    let side = || {
        let alpha: Vec<[u8; 3]> = pixels.iter().map(|p| [p[3]; 3]).collect();
        ALPHA_ESTIMATE_SHARE * crate::mix_palette::estimated_bytes(&alpha, width)
    };
    let mut exact = config.clone();
    exact.lossless = true;
    exact.lossy_fallback = true;
    crate::mix_palette::search(
        &color,
        width,
        height,
        config.distance,
        lossy,
        side,
        Some(RGBA_ESTIMATE_MAX),
        config.speed,
        |frame, (x0, y0), w, h, speed| {
            exact.speed = speed;
            let source_rows = pixels[y0 * width..].chunks(width).take(h);
            let mut merged: Vec<u8> = Vec::with_capacity(4 * w * h);
            for (row, source_row) in frame.chunks_exact(w).zip(source_rows) {
                for (&[r, g, b], source) in row.iter().zip(&source_row[x0..x0 + w]) {
                    merged.extend_from_slice(&[r, g, b, source[3]]);
                }
            }
            encode_image_with_alpha(&merged, w, h, &exact)
        },
    )
}

/// The page's palette frame is not coded when its estimate is past this
/// many times the `lossy` file.
const PAGE_ESTIMATE_MAX: f64 = 1.0;
/// The least a palette frame costs, as a share of its estimate.
const PAGE_ESTIMATE_MIN: f64 = 0.8;
/// What a slower tier's palette frame may still take off the price of
/// the page with its frame of the Medium tier, as a share of the `lossy`
/// file.
const PAGE_SLOW_GAIN: f64 = 0.05;
/// Photographs may cover this share of the page: they are coded plainly,
/// without the layers the whole-frame arms would give them.
const PAGE_MAX_PHOTOGRAPHS: f64 = 0.5;
/// The page file is taken under this share of the `lossy` one: closer, the
/// palette's own loss outweighs the bytes.
const PAGE_MARGIN: f64 = 0.95;

/// A page of flat art with photographs on it (see [`crate::palette_base`]):
/// the page under the photographs as a palette frame that is never shown,
/// and a lossy frame of the photographs that copies the rest from it.
/// `None` unless that is smaller than the `lossy` file.
fn palette_page_arm(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    lossy: usize,
) -> Result<Option<Vec<u8>>, EncodeError> {
    use crate::palette_base;
    if !bilevel_codes_exactly(config)
        || !config.ink_layer
        || !config.xyb_layers_decodable()
        || config.speed < Speed::Medium
        || !matches!(
            config.color_encoding.transfer,
            crate::color_encoding::TransferFunction::Srgb
        )
    {
        return Ok(None);
    }
    let pixels = input.as_chunks::<3>().0;
    // The fills are those of the page outside the photographs, which
    // must be flat art: a first plan on the color counts alone finds them,
    // the second knows shading from fills.
    let few = |boxes: &Vec<crate::crop_frames::CropBox>| {
        let photographs: usize = boxes.iter().map(|b| b.width * b.height).sum();
        photographs > 0 && photographs as f64 <= PAGE_MAX_PHOTOGRAPHS * (width * height) as f64
    };
    let Some(boxes) = palette_base::plan(pixels, None, width, height)
        .filter(few)
        .and_then(|boxes| {
            let page = palette_base::outside(pixels, width, &boxes);
            crate::mix_palette::fill_mask(&page, pixels)
        })
        .and_then(|on_fill| palette_base::plan(pixels, Some(&on_fill), width, height))
        .filter(few)
    else {
        return Ok(None);
    };
    let painted = palette_base::page(pixels, width, &boxes);
    let Some(page) = crate::mix_palette::palette_frame(&painted, width, height, config.distance)
    else {
        return Ok(None);
    };
    let estimate = crate::mix_palette::estimated_bytes(&page, width);
    if estimate > lossy as f64 * PAGE_ESTIMATE_MAX {
        return Ok(None);
    }
    // The palette holds flat art closer than the lossy coder does at the
    // same distance, and text looser: the page has to stay as near its
    // detail as a lossy file of the distance would.
    if crate::mix_palette::detail_error(&painted, &page, width, height)
        > page_error_limit(config.distance)
    {
        return Ok(None);
    }
    let distance = config.distance.max(MIN_DISTANCE);
    let transform = ColorTransform::for_integer(
        8,
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );
    let ground = palette_base::photographs(pixels, width, &boxes);
    let rectangles = palette_base::rectangles(width, height, &boxes);
    let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
    let mut scratch = Box::<CoderScratch>::default();
    // The lossy coder's context for the photographs and their ground.
    let context = |config: &EncodeConfig, scratch: &mut CoderScratch| {
        let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
        ctx.lossy_modular = LossyModular::Off;
        let linear = linearize_rgb::<_, _, 3>(
            ground.as_flattened(),
            width,
            height,
            &ctx,
            scratch,
            &transform,
        );
        ctx.set_coding(CodingTransform::Xyb, distance);
        apply_yellow_opsin(&mut ctx, &linear, distance);
        if fit_base_overlay(&ctx, distance, width, height) {
            // The copied rectangles do not count in the edge-preserving
            // filter fit: the ground under them is never shown.
            let mut coverage = vec![0; width * height];
            for r in &rectangles {
                for row in coverage.chunks_exact_mut(width).skip(r.y0).take(r.height) {
                    row[r.x0..r.x0 + r.width].fill(1);
                }
            }
            ctx.epf_overlay = Some(crate::epf_filter::EpfOverlay::Crops { coverage });
        }
        (ctx, linear)
    };
    // The page on the lattice of `ctx`'s opsin matrix.
    let page_frame = |ctx: &EncodingContext, speed: Speed, scratch: &mut CoderScratch| {
        let mut image = Image3Si::new(width, height);
        rgb_to_xyb_lattice_scaled(
            &ctx.xyb,
            &transform,
            &page,
            image.all_planes_mut().map(|plane| plane.as_mut_slice()),
            crate::xyb::CROP_LATTICE_SCALE,
        );
        let mut frame = BitWriter::new();
        crate::lossless::encode_frame_lossless_xyb_page(
            &image,
            crate::patches::MODULAR_PATCH_REF_ID,
            speed,
            config.decoding_speed,
            &pool,
            scratch,
            &mut frame,
        );
        frame
    };
    // The file: `frame` ahead of the lossy frame that copies from it.
    let finish = |config: &EncodeConfig,
                  mut ctx: EncodingContext,
                  linear: Image3F,
                  frame: BitWriter,
                  scratch: &mut CoderScratch|
     -> Result<Vec<u8>, EncodeError> {
        ctx.patch_page = Some(crate::patches::PatchPage {
            frame,
            references: rectangles
                .iter()
                .map(|r| crate::patches::PatchReference {
                    atlas_x: r.x0,
                    atlas_y: r.y0,
                    width: r.width,
                    height: r.height,
                    ref_frame: crate::patches::MODULAR_PATCH_REF_ID,
                    alpha_only: false,
                    add: false,
                    mul: false,
                    positions: vec![(r.x0, r.y0)],
                })
                .collect(),
        });
        let mut w = BitWriter::new();
        w.write(8, 0xFF);
        w.write(8, CODESTREAM_MARKER as u64);
        write_size_header(width, height, &mut w);
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: config.tone_mapping(),
                color_encoding: &config.color_encoding,
                alpha: None,
                black: false,
                icc_profile: config.icc_profile.as_deref(),
                bps: BitsPerSample::Eight,
                lossless: false,
                xyb_encoded: true,
                xyb: &ctx.xyb,
                grayscale: config.gray,
                orientation: config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: None,
            },
            scratch,
            &mut w,
        );
        let mut frames = BitWriter::new();
        encode_frame(
            &ctx,
            scratch,
            distance,
            linear,
            None,
            false,
            None,
            config.fill_invisible,
            &[0],
            false,
            true,
            &mut frames,
        )?;
        w.append_bits(&frames);
        drop(frames);
        finalize_container(
            w.into_bytes(),
            config.exif.as_deref(),
            config.xmp.as_deref(),
            config.brotli_compression.as_deref(),
            false,
            encode_gain_map(config)?.as_ref(),
        )
    };
    // The photographs are priced first, at a fast tier and without the
    // page: on a page of text they and the estimate are past the file
    // already, and the palette frame is the costly one to code.
    let mut fast = config.clone();
    fast.speed = Speed::Fast;
    let (ctx, linear) = context(&fast, &mut scratch);
    let photographs = finish(&fast, ctx, linear, BitWriter::new(), &mut scratch)?.len() as f64;
    // With the Medium frame the price is the file's size at that tier.
    let slower = config.speed > Speed::Medium;
    let price_max = (PAGE_MARGIN + if slower { PAGE_SLOW_GAIN } else { 0.0 }) * lossy as f64;
    if photographs + PAGE_ESTIMATE_MIN * estimate > price_max {
        return Ok(None);
    }
    let (ctx, linear) = context(config, &mut scratch);
    let mut frame = page_frame(&ctx, Speed::Medium, &mut scratch);
    if photographs + (frame.bits_written() / 8) as f64 > price_max {
        return Ok(None);
    }
    if slower {
        let slow = page_frame(&ctx, Speed::Slow, &mut scratch);
        if slow.bits_written() < frame.bits_written() {
            frame = slow;
        }
    }
    let coded = finish(config, ctx, linear, frame, &mut scratch)?;
    Ok(((coded.len() as f64) < PAGE_MARGIN * lossy as f64).then_some(coded))
}

/// The [`detail_error`](crate::mix_palette::detail_error) a page's
/// palette may reach at `distance`: where its SSIMULACRA2 score falls to
/// what the lossy coder reaches on such pages, and a few points.
fn page_error_limit(distance: f32) -> f32 {
    static KNOTS: [(f32, f32); 4] = [(0.5, 0.063), (1.0, 0.078), (2.0, 0.127), (3.0, 0.174)];
    let (first, last) = (KNOTS[0], KNOTS[KNOTS.len() - 1]);
    if distance <= first.0 {
        return first.1;
    }
    KNOTS
        .array_windows::<2>()
        .find(|pair| distance <= pair[1].0)
        .map_or(last.1 + 0.047 * (distance - last.0), |pair| {
            let t = (distance - pair[0].0) / (pair[1].0 - pair[0].0);
            pair[0].1 + t * (pair[1].1 - pair[0].1)
        })
        .min(0.3)
}

/// The lossy arms of an RGB encode: vector layers, ink, crop frames and
/// the plain frame.
fn encode_rgb_lossy_arms(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    let vector_source = config
        .vector_layers
        .then(|| crate::vector_layers::SplitSource::rgb(input, width, height))
        .flatten();
    let mut vector = vector_source
        .as_ref()
        .map(|source| VectorSearch::new(source, config.distance));
    let (whole, crop_share) = encode_image_arms(input, width, height, config, vector.as_mut())?;
    // Crop frames race the whole-image encode on mixed composites unless the
    // vector layers took the image: crops over a plain VarDCT base do not
    // beat a near-lossless vector encode.
    if config.crop_frames
        && config.xyb_layers_decodable()
        && let Some(crop_share) = crop_share
        && config.coding_transform == CodingTransform::Xyb
        && !config.progressive
        && !config.progressive_dc
        && let Some(stack) =
            encode_crop_stack(input, width, height, config, whole.len(), crop_share)?
        && (stack.len() as f64) < crop_share * whole.len() as f64
    {
        return snapped_vector_race(input, vector, width, height, config, stack);
    }
    snapped_vector_race(input, vector, width, height, config, whole)
}

/// Work shared by the RGB vector budget fit, handover and final race.
struct VectorSearch<'source, 'pixels> {
    source: &'source crate::vector_layers::SplitSource<'pixels, 3>,
    snap_reach: u8,
    snapped: std::cell::OnceCell<Option<crate::vector_layers::SplitPlan<'source, 'pixels, 3>>>,
    snapped_floor: Option<(u32, Vec<u8>)>,
    plain_split: bool,
    prefer_flattened: bool,
    /// Color changes between neighbors in the base of the plain split, when
    /// its encode was given up (see [`VECTOR_GIVE_UP`]).
    given_up_changes: Option<usize>,
}

impl<'source, 'pixels> VectorSearch<'source, 'pixels> {
    fn new(source: &'source crate::vector_layers::SplitSource<'pixels, 3>, distance: f32) -> Self {
        Self {
            source,
            snap_reach: crate::vector_layers::snap_reach(distance),
            snapped: std::cell::OnceCell::new(),
            snapped_floor: None,
            plain_split: false,
            prefer_flattened: false,
            given_up_changes: None,
        }
    }

    fn split_snapped(&self, steps: u32) -> Option<crate::vector_layers::VectorSplit> {
        self.snapped
            .get_or_init(|| self.source.prepare(Some(self.snap_reach)))
            .as_ref()?
            .split_for_retry(steps, self.prefer_flattened)
    }

    fn encode_snapped_floor(
        &mut self,
        steps: u32,
        width: usize,
        height: usize,
        config: &EncodeConfig,
    ) -> Result<Option<&[u8]>, EncodeError> {
        if let Some(split) = self.split_snapped(steps) {
            let bytes = encode_vector_layers(split, width, height, config)?.bytes;
            let (_, bytes) = self.snapped_floor.insert((steps, bytes));
            Ok(Some(bytes))
        } else {
            Ok(None)
        }
    }
}

/// The vector layers of the fringe-snapped split against the finished encode,
/// smaller file standing. The snap passes art the split's gates would refuse
/// and the edge-cost budget misjudges, so only real bytes decide.
fn snapped_vector_race(
    input: &[u8],
    search: Option<VectorSearch<'_, '_>>,
    width: usize,
    height: usize,
    config: &EncodeConfig,
    current: Vec<u8>,
) -> Result<Vec<u8>, EncodeError> {
    if !config.vector_layers
        || config.speed < Speed::Slow
        || config.coding_transform != CodingTransform::Xyb
        || config.progressive
        || config.progressive_dc
    {
        return Ok(current);
    }
    let Some(mut search) = search else {
        return Ok(current);
    };
    // The finest edge precision whose encode comes under the finished one:
    // the distance's own, then coarser down to that of twice the distance
    // (three levels at least), below which edges degrade faster than the
    // distance asks.
    let nominal = crate::vector_layers::coverage_steps(config.distance);
    let floor = crate::vector_layers::coverage_steps(2.0 * config.distance).max(3);
    let coarser = [8, 6, 4, 3]
        .into_iter()
        .filter(|&s| s < nominal && s >= floor);
    let mut smallest: Option<Vec<u8>> = None;
    // The handover below reads `smallest` only while it is under twice the
    // finished encode, and no step wins from there.
    let give_up = Some(VECTOR_GIVE_UP * current.len());
    for steps in std::iter::once(nominal).chain(coarser) {
        let snapped = if let Some((_, bytes)) = search
            .snapped_floor
            .take_if(|(cached_steps, _)| *cached_steps == steps)
        {
            bytes
        } else {
            let Some(split) = search.split_snapped(steps) else {
                break;
            };
            // The plain split was given up at twice the plain encode; the
            // snap must have flattened much of its base for this one to
            // differ. A base codes at steady bytes per color change (within
            // a quarter between the two splits of one image), so halving
            // the bytes takes the changes under 0.63.
            if let Some(plain_changes) = search.given_up_changes
                && base_changes(&split.base, width) as f64
                    > SNAP_KEPT_CHANGES * plain_changes as f64
            {
                break;
            }
            match encode_vector_layers_within(split, width, height, config, give_up)? {
                Some(encoded) => encoded.bytes,
                None => break,
            }
        };
        // A coarser encode gives edge quality away, and the finished encode
        // may be the vector one at full precision: it must save a tenth
        // (line art at distance 1 otherwise dropped under its distance 1.5
        // encode for 7 % of the bytes).
        let limit = if steps == nominal {
            current.len()
        } else {
            current.len() - current.len() / 10
        };
        if snapped.len() < limit {
            return Ok(snapped);
        }
        // Coarser edges take little off (8 % at most over 16 gray pages):
        // an encode this far over is not carried further, unless the
        // handover below still wants the smallest one.
        let far = snapped.len() as f64 > SNAP_COARSER_REACH * current.len() as f64;
        if smallest.as_ref().is_none_or(|s| snapped.len() < s.len()) {
            smallest = Some(snapped);
        }
        if far && (search.plain_split || config.distance < SNAP_HANDOVER_MIN_DISTANCE) {
            break;
        }
    }
    // Art only the snapped split takes hands over the same way as
    // [`vector_handover`], here on real bytes: while its smallest vector
    // encode stays under twice the finished one, the other arms run finer
    // (half the distance at a tie), and the smaller of that and the vector
    // encode stands. Resized flat art at distance 2: 19.8 kB at SSIMULACRA2
    // 80.6 -> 20.4 kB at 88.2, where distance 1.5 gave 90.6. Below
    // `SNAP_HANDOVER_MIN_DISTANCE` the arms are close enough already.
    if config.distance >= SNAP_HANDOVER_MIN_DISTANCE
        && let Some(smallest) = smallest
        && smallest.len() < 2 * current.len()
        && !search.plain_split
    {
        let ratio = smallest.len() as f32 / current.len() as f32;
        let mut finer_config = config.clone();
        finer_config.distance =
            (config.distance * (0.5 + 0.5 * (ratio - 1.0).clamp(0.0, 1.0))).max(MIN_DISTANCE);
        let (finer, _) = encode_image_arms(input, width, height, &finer_config, None)?;
        return Ok(if smallest.len() <= finer.len() {
            smallest
        } else {
            finer
        });
    }
    Ok(current)
}

/// Share of the plain split's base color changes a snapped split may keep
/// and still be coded after the plain one was given up.
const SNAP_KEPT_CHANGES: f64 = 0.65;

/// A snapped encode past this many times the finished one ends the search
/// of coarser edge precisions.
const SNAP_COARSER_REACH: f64 = 1.25;

/// Pixels of an interleaved RGB frame whose color differs from the pixel to
/// their left, plus those that differ from the pixel above.
fn base_changes(rgb: &[u8], width: usize) -> usize {
    let px = rgb.as_chunks::<3>().0;
    let across = px
        .chunks_exact(width)
        .map(|row| row.windows(2).filter(|pair| pair[0] != pair[1]).count())
        .sum::<usize>();
    let down = px
        .iter()
        .zip(&px[width.min(px.len())..])
        .filter(|(above, below)| above != below)
        .count();
    across + down
}

/// Distance from which the snapped split's handover runs.
const SNAP_HANDOVER_MIN_DISTANCE: f32 = 1.5;

/// Vector encodes over the edge-cost budget by less than this are measured
/// at the coarsest edge precision before the handover is judged.
const HANDOVER_MAX_MISS: f64 = 3.0;
/// A handover stands only while the smallest vector encode is within this
/// many times the finer fallback: the budget is a model, and on a mostly
/// blank screenshot it ran 40 times over the real encode.
const HANDOVER_MAX_RATIO: f64 = 2.5;

/// The smallest vector encode stands over the finer fallback while it is
/// within this factor of the fallback's bytes: it holds SSIMULACRA2 86..90
/// where the fallback starts near 81. A cat illustration at distance 2.9
/// fell back to 88.9 kB at 82.5 from a vector encode of 84.8 kB at 86.3, and
/// at distance 3 to 80.9 kB at 81.3; past that the fallback is a fifth
/// smaller and stands.
const HANDOVER_VECTOR_KEEP: f64 = 1.1;

/// The fallback of art that has just left the vector arm. That arm holds
/// SSIMULACRA2 86..90 over its whole range, far above the other arms at the
/// distance where its budget runs out (a cat illustration: 86.3 at distance
/// 2.5, 68.8 from the ink stack at 3). So past the handover distance (the
/// largest one whose budget still covers the smallest vector encode) the
/// other arms run finer than asked: at half the distance right at the
/// handover, at the distance itself from twice the handover on. The same
/// illustration: 79.6, 74.6, 69.9, 64.9 at distances 3.1, 3.5, 4, 4.5. The
/// vector encode itself is returned while [`HANDOVER_VECTOR_KEEP`] holds.
/// `None` when the art is not within a factor of two of a handover.
#[allow(clippy::too_many_arguments)]
fn vector_handover(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    search: &mut VectorSearch<'_, '_>,
    plan: crate::vector_layers::SplitPlan<'_, '_, 3>,
    steps: u32,
    mut smallest: Vec<u8>,
    coarsest_coded: bool,
) -> Result<Option<Vec<u8>>, EncodeError> {
    if config.speed < Speed::Slow {
        return Ok(None);
    }
    let edges = crate::vector_layers::vardct_edge_histogram(input, width, height);
    let budget = |distance| {
        crate::vector_layers::VARDCT_BYTES_MARGIN
            * crate::vector_layers::vardct_bytes_from_edges(&edges, distance)
    };
    // Far from the budget the fit never coded the coarsest precision.
    let coarsest = crate::vector_layers::coverage_steps(2.0 * config.distance).max(3);
    if !coarsest_coded
        && coarsest <= steps
        && (smallest.len() as f64) < HANDOVER_MAX_MISS * budget(config.distance)
    {
        if coarsest < steps
            && let Some(split) = plan.split_for_retry(coarsest, search.prefer_flattened)
        {
            let bytes = encode_vector_layers(split, width, height, config)?.bytes;
            if bytes.len() < smallest.len() {
                smallest = bytes;
            }
        }
        if let Some(bytes) = search.encode_snapped_floor(coarsest, width, height, config)?
            && bytes.len() < smallest.len()
        {
            smallest = bytes.to_vec();
        }
    }
    drop(plan);
    let covers = |distance: f32| smallest.len() as f64 <= budget(distance);
    let (mut lo, mut hi) = (config.distance / 2.0, config.distance);
    if !covers(lo) {
        return Ok(None);
    }
    for _ in 0..6 {
        let mid = 0.5 * (lo + hi);
        if covers(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let scale = 0.5 + 0.5 * (config.distance / lo - 1.0).clamp(0.0, 1.0);
    let mut finer_config = config.clone();
    finer_config.distance = (config.distance * scale).max(MIN_DISTANCE);
    let (finer, _) = encode_image_arms(input, width, height, &finer_config, None)?;
    if smallest.len() as f64 > HANDOVER_MAX_RATIO * finer.len() as f64 {
        return Ok(None);
    }
    // The model picked the handover; real bytes decide what stands.
    Ok(Some(
        if smallest.len() as f64 <= HANDOVER_VECTOR_KEEP * finer.len() as f64 {
            smallest
        } else {
            finer
        },
    ))
}

/// The whole-image arms (vector layers, ink stack, VarDCT) of a validated
/// lossy RGB encode, and the share of it a crop-frame stack must come under:
/// all of a plain encode, [`INK_CROP_SHARE`] of a marginal ink stack; `None`
/// after a decisive ink stack or the vector layers.
fn encode_image_arms(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    search: Option<&mut VectorSearch<'_, '_>>,
) -> Result<(Vec<u8>, Option<f64>), EncodeError> {
    // The ink plan serves both layer paths: the ink stack codes it, and the
    // vector race reads its glyph-text flag.
    let ink_plan = plan_ink(input, width, height, config);
    let glyph_text = config.patches && ink_plan.as_ref().is_some_and(|plan| plan.glyph_text);
    let race = match search {
        Some(search) => match vector_arm(input, width, height, config, search, glyph_text)? {
            VectorArm::Stands(bytes) => return Ok((bytes, None)),
            VectorArm::Raced(race) => race,
        },
        None => VectorRace::default(),
    };
    if config.ink_layer
        && config.xyb_layers_decodable()
        && let Some(ink_plan) = ink_plan
    {
        return ink_arm(input, width, height, config, ink_plan, race);
    }
    match (race.vector, race.plain) {
        (Some(vector), Some(plain)) => {
            let stood = vector.len() > plain.len();
            Ok((smaller_or_vector(vector, plain), stood.then_some(1.0)))
        }
        (Some(vector), None) => Ok((vector, None)),
        (None, Some(plain)) => Ok((plain, Some(1.0))),
        (None, None) => encode_rgb_frame(input, width, height, config).map(|b| (b, Some(1.0))),
    }
}

/// The ink plan of a lossy RGB encode, where an ink stack or the vector
/// race's glyph-text flag can use it.
fn plan_ink(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Option<crate::ink_layer::InkLayers> {
    let layers = config.coding_transform == CodingTransform::Xyb && !config.progressive_dc;
    // An ICC-tagged encode codes no ink stack; only the vector race's
    // glyph-text flag can still want the plan.
    let ink_stack = config.ink_layer && config.xyb_layers_decodable();
    if !(layers
        && width * height >= 64 * 64
        && (ink_stack || (config.vector_layers && config.patches)))
    {
        return None;
    }
    let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
    crate::ink_layer::InkCandidates::new_fast(input, None, width, height, &pool)
        .and_then(|candidates| candidates.select(config.distance, &pool))
}

/// The encode without ink stack, vector layers or crop frames.
fn encode_without_layers(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    let mut plain_config = config.clone();
    plain_config.ink_layer = false;
    plain_config.vector_layers = false;
    plain_config.crop_frames = false;
    encode_rgb_templates(input, width, height, &plain_config)
}

/// On a tie the vector encode stands: exact where the others are lossy.
fn smaller_or_vector(vector: Vec<u8>, other: Vec<u8>) -> Vec<u8> {
    if vector.len() <= other.len() {
        vector
    } else {
        other
    }
}

/// What the vector arm leaves for the other arms to race.
#[derive(Default)]
struct VectorRace {
    /// The plain encode, where glyph text made it the vector budget.
    plain: Option<Vec<u8>>,
    /// The vector encode that fit a plain-encode budget: one candidate among
    /// the layer stacks.
    vector: Option<Vec<u8>>,
    /// The edge-cost estimate of the VarDCT size, where it was taken.
    modeled_bytes: Option<f64>,
}

enum VectorArm {
    /// The vector encode (or its handover) stands on its own.
    Stands(Vec<u8>),
    Raced(VectorRace),
}

/// The vector layers of a lossy RGB encode. They are near-lossless and cost
/// the same at every distance: they replace the lossy frame only where its
/// own size would be close, taken from the edge-cost model instead of a
/// second encode. Their band precision follows the distance, then drops
/// until the budget covers it, but never below the precision of twice the
/// distance; the bare palette base only stands where that floor reaches it.
fn vector_arm(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    search: &mut VectorSearch<'_, '_>,
    glyph_text: bool,
) -> Result<VectorArm, EncodeError> {
    let mut race = VectorRace::default();
    let steps = crate::vector_layers::coverage_steps(config.distance);
    let Some(plan) = search.source.prepare(None) else {
        return Ok(VectorArm::Raced(race));
    };
    let Some(split) = plan.split(steps) else {
        return Ok(VectorArm::Raced(race));
    };
    search.plain_split = true;
    // The model sizes the VarDCT encode within 0.78..1.39 of its measure;
    // the layers, far above VarDCT in quality, are kept up to that margin.
    // Repeated-glyph patches code thin text far below the model, which does
    // not see them: there the plain encode sets the budget and the vector
    // encode is one candidate among the layer stacks. So it is on a gray
    // image: the model was fitted on color art, and a gray VarDCT encode,
    // with no chroma to code, measures 0.08..1.1 of it (median 0.51 of 86
    // gray pages at distance 1.2).
    if glyph_text || config.gray {
        race.plain = Some(encode_without_layers(input, width, height, config)?);
    }
    let budget = match &race.plain {
        Some(plain) => plain.len() as f64,
        None => {
            let estimate =
                crate::vector_layers::vardct_bytes(input, width, height, config.distance);
            race.modeled_bytes = Some(estimate);
            estimate * crate::vector_layers::VARDCT_BYTES_MARGIN
        }
    };
    // Against a real plain encode a hopeless vector encode stops early.
    let give_up = race
        .plain
        .as_ref()
        .map(|plain| VECTOR_GIVE_UP * plain.len());
    let changes = give_up.map(|_| base_changes(&split.base, width));
    let Some(encoded) = encode_vector_layers_within(split, width, height, config, give_up)? else {
        search.given_up_changes = changes;
        return Ok(VectorArm::Raced(race));
    };
    // Reuse a clear win from the nominal split to price alternate edge
    // precisions. Close races keep both representations: some line art
    // compresses better as separate fill and coverage frames.
    search.prefer_flattened =
        config.speed == Speed::Slow && encoded.bytes.len() as f64 <= 0.90 * encoded.layered as f64;
    let fit = fit_vector_to_budget(search, &plan, encoded, steps, budget, width, height, config)?;
    match (fit.fitted, &race.plain) {
        (Some(bytes), None) => return Ok(VectorArm::Stands(bytes)),
        (Some(bytes), Some(_)) => race.vector = Some(bytes),
        (None, None) => {
            if let Some(finer) = vector_handover(
                input,
                width,
                height,
                config,
                search,
                plan,
                steps,
                fit.smallest,
                fit.coarsest_coded,
            )? {
                return Ok(VectorArm::Stands(finer));
            }
        }
        (None, Some(_)) => {}
    }
    Ok(VectorArm::Raced(race))
}

/// The vector encode the budget admits, if any.
struct VectorFit {
    fitted: Option<Vec<u8>>,
    /// The smallest vector encode seen (empty when one was fitted), and
    /// whether the coarsest edge precision was among them (for
    /// [`vector_handover`]).
    smallest: Vec<u8>,
    coarsest_coded: bool,
}

/// Fits the vector encode at the distance's precision (`encoded`, of `plan`
/// at `steps`) to the budget: as it is, at the coarser precision the size
/// model picks, or at the floor precision on real bytes.
#[allow(clippy::too_many_arguments)]
fn fit_vector_to_budget(
    search: &mut VectorSearch<'_, '_>,
    plan: &crate::vector_layers::SplitPlan<'_, '_, 3>,
    encoded: VectorEncode,
    steps: u32,
    budget: f64,
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<VectorFit, EncodeError> {
    let VectorEncode {
        bytes,
        layered,
        base,
        band,
    } = encoded;
    let mut fit = VectorFit {
        fitted: None,
        smallest: Vec::new(),
        coarsest_coded: false,
    };
    // The budget judges the two-frame encode, as the model was fitted on it;
    // the single frame only ever makes an accepted encode smaller.
    if layered as f64 <= budget {
        fit.fitted = Some(bytes);
        return Ok(fit);
    }
    fit.smallest = bytes;
    if base as f64 >= budget {
        return Ok(fit);
    }
    let room = ((budget - base as f64) / band.max(1) as f64
        * crate::vector_layers::band_bytes_ratio(steps))
    .max(0.0);
    let modeled = (5.0 * room - 1.0).exp2().floor().clamp(1.0, steps as f64) as u32;
    let floor = crate::vector_layers::coverage_steps(2.0 * config.distance);
    if (floor..steps).contains(&modeled)
        && let Some(split) = plan.split_for_retry(modeled, search.prefer_flattened)
    {
        fit.fitted = Some(encode_vector_layers(split, width, height, config)?.bytes);
    } else if modeled < floor && (3..steps).contains(&floor) {
        // The fit reads the two-frame model, which runs well over the single
        // frame and knows nothing of the fringe snap: at the floor the real
        // encodes decide (the plain split passed the gates, so the snapped
        // one is safe here).
        let best = encode_vector_floor(search, plan, floor, width, height, config)?;
        if let Some(best) = &best
            && best.len() < fit.smallest.len()
        {
            fit.smallest.clone_from(best);
        }
        fit.coarsest_coded = true;
        fit.fitted = best.filter(|b| b.len() as f64 <= budget);
    }
    Ok(fit)
}

/// The smaller of the plain and the fringe-snapped vector encode at the
/// floor precision.
fn encode_vector_floor(
    search: &mut VectorSearch<'_, '_>,
    plan: &crate::vector_layers::SplitPlan<'_, '_, 3>,
    floor: u32,
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Option<Vec<u8>>, EncodeError> {
    let plain_floor = plan.split_for_retry(floor, search.prefer_flattened);
    let mut best = plain_floor
        .map(|split| encode_vector_layers(split, width, height, config))
        .transpose()?
        .map(|encoded| encoded.bytes);
    if let Some(bytes) = search.encode_snapped_floor(floor, width, height, config)?
        && best.as_ref().is_none_or(|b| bytes.len() < b.len())
    {
        best = Some(bytes.to_vec());
    }
    Ok(best)
}

/// The ink stack against the plain encode and the vector candidate, and the
/// crop share of the winner.
fn ink_arm(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    ink_plan: crate::ink_layer::InkLayers,
    race: VectorRace,
) -> Result<(Vec<u8>, Option<f64>), EncodeError> {
    let VectorRace {
        plain,
        vector,
        modeled_bytes,
    } = race;
    let (inked, outcome) = select_ink_layered_margin(
        ink_plan,
        width,
        height,
        config,
        None,
        modeled_bytes.unwrap_or_else(|| {
            crate::vector_layers::vardct_bytes(input, width, height, config.distance)
        }),
        |_| {
            match plain {
                Some(plain) => Ok(plain),
                None => encode_without_layers(input, width, height, config),
            }
            .map(PricedFile::plain)
        },
    )?;
    let inked = inked.bytes;
    // Crop frames still race a marginal ink stack: one accepted on the
    // edge-cost budget can tie the plain encode while the page's flat
    // panels code far smaller as crops (a wiki main page: stack 183 KB,
    // crops 145 KB). A decisive stack (cel art) is left alone.
    let vector_won = vector.as_ref().is_some_and(|v| v.len() <= inked.len());
    let chosen = match vector {
        Some(vector) => smaller_or_vector(vector, inked),
        None => inked,
    };
    let crop_share = match outcome {
        _ if vector_won => None,
        InkOutcome::Ordinary => Some(1.0),
        InkOutcome::Marginal => Some(INK_CROP_SHARE),
        InkOutcome::Decisive => None,
    };
    Ok((chosen, crop_share))
}

/// One lossy frame of the RGB samples, no layers.
fn encode_rgb_frame(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    encode_rgb_frame_at(input, width, height, config, (0, 0))
}

/// [`encode_rgb_frame`] of samples whose first `origin` columns and rows lie
/// outside the canvas.
fn encode_rgb_frame_at(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    origin: (u8, u8),
) -> Result<Vec<u8>, EncodeError> {
    let distance = config.distance.max(MIN_DISTANCE);
    let transform = ColorTransform::for_integer(
        8,
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );
    let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    let mut scratch = Box::<CoderScratch>::default();
    ctx.set_coding(config.coding_transform, distance);
    ctx.frame_origin = origin;
    let cfg = EncodeConfigImpl::with_distance(distance)
        .with_progressive_from(config)
        .with_grayscale(config.gray)
        .with_icc_profile(config.icc_profile.clone())
        .with_exif(config.exif.clone())
        .with_gain_map(encode_gain_map(config)?)
        .with_xmp(config.xmp.clone())
        .with_brotli_compression(config.brotli_compression.clone())
        .with_orientation(config.orientation)
        .with_color_encoding(config.color_encoding)
        .with_intensity_target(config.intensity_target)
        .with_num_threads(config.num_threads);
    // The yellow selector and lossy-modular texture estimate both need
    // linear RGB. Otherwise a single band pass can decode straight to XYB.
    if ctx.coding.is_xyb()
        && !ctx.speed.effort().yellow_opsin
        && !ctx.speed.effort().lossy_modular_auto
        && ctx.lossy_modular != LossyModular::Force
        && let Some(lut) = transform.rgb8_linear_lut()
        && let Some(convert) = crate::xyb::selected_rgb8_to_xyb(&ctx.xyb, lut)
    {
        let mut xyb = Image3F::new(width, height);
        let pixels = input.as_chunks::<3>().0;
        for_each_linear_band(&mut xyb, &ctx, &mut scratch, |start, planes| {
            let src = &pixels[start..start + planes[0].len()];
            // SAFETY: dispatch checked the CPU features of the selected kernel.
            unsafe { convert(&ctx.xyb, lut, src, planes) };
        });
        return encode_with_coded_planes(
            crate::frame::FrameInput::Xyb(xyb),
            None,
            &cfg,
            &ctx,
            &mut scratch,
        );
    }
    let linear = linearize_rgb::<_, _, 3>(input, width, height, &ctx, &mut scratch, &transform);
    apply_yellow_opsin(&mut ctx, &linear, distance);
    encode_samples_lossy(
        Samples::U8 {
            data: input,
            stride: 3,
        },
        false,
        linear,
        &cfg,
        &ctx,
        &mut scratch,
    )
}

/// Preserve the original cost for selection even when emitting fewer bytes.
struct PricedFile {
    price: usize,
    bytes: Vec<u8>,
}

impl PricedFile {
    fn plain(bytes: Vec<u8>) -> Self {
        Self {
            price: bytes.len(),
            bytes,
        }
    }
}

/// Which encode an ink selection kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InkOutcome {
    /// The ordinary (plain) encode.
    Ordinary,
    /// An ink stack above [`INK_DECISIVE_SHARE`] of what it replaced.
    Marginal,
    /// An ink stack well under what it replaced.
    Decisive,
}

/// Encode the selected decomposition or use the ordinary path, reporting
/// whether an ink stack won by a clear margin ([`INK_DECISIVE_SHARE`]).
fn select_ink_layered_margin(
    plan: crate::ink_layer::InkLayers,
    width: usize,
    height: usize,
    config: &EncodeConfig,
    alpha: Option<AlphaPlane>,
    budget: f64,
    ordinary: impl FnOnce(Option<AlphaPlane>) -> Result<PricedFile, EncodeError>,
) -> Result<(PricedFile, InkOutcome), EncodeError> {
    let ordinary_only = |bytes: PricedFile| (bytes, InkOutcome::Ordinary);
    let stack_outcome = |stack: usize, replaced: f64| {
        if stack as f64 <= INK_DECISIVE_SHARE * replaced {
            InkOutcome::Decisive
        } else {
            InkOutcome::Marginal
        }
    };
    // More inks leave fewer coverage entries in the shared palette. At high
    // quality, silently capping the requested precision can flatten the rate
    // curve even when the source is an exact ink/background mixture.
    if config.distance < 1.0
        && ink_levels(config.distance, 1) > (255 / plan.inks.len().max(1)) as u32
    {
        drop(plan);
        return ordinary(alpha).map(ordinary_only);
    }
    // Repeated-glyph patches may code thin text better than the ink frame,
    // and the model does not see them: the plain encode decides, and the
    // stack has no quality edge over patched text to pay for.
    let glyph_text = plan.glyph_text && config.patches;
    // The edge-cost budget was fitted on flat art. Over photographs (phone
    // mock-ups, store screenshots) it overshoots the plain encode several
    // times, and strokes extracted from photographed text are not exact, so
    // the stack must simply be smaller than the plain encode.
    let photographic = plan.textured > INK_MODEL_MAX_TEXTURED;
    // Nor is the model trusted on a gray image (see `vector_arm`): the stack
    // is built to the same budget as that of an RGB image, and must then be
    // smaller than the plain encode.
    let gray = config.gray;
    // Only the bytes outlive the stack: release its planes and context before
    // the plain encode allocates its own.
    let Some(stack) = InkStack::encode(plan, width, height, config, alpha.as_ref(), budget)? else {
        return ordinary(alpha).map(ordinary_only);
    };
    if !glyph_text && !photographic && !gray && stack.len() as f64 <= budget {
        let outcome = stack_outcome(stack.len(), budget);
        return Ok((PricedFile::plain(stack), outcome));
    }
    // Past the modeled VarDCT size the plain encode decides: the stack, exact
    // on its strokes, may cost one quality step more than it.
    let plain = ordinary(alpha)?;
    let step = if glyph_text || photographic || gray {
        1.0
    } else {
        INK_STACK_STEP
    };
    Ok(if stack.len() as f64 <= plain.price as f64 * step {
        let outcome = stack_outcome(stack.len(), plain.price as f64);
        (PricedFile::plain(stack), outcome)
    } else {
        (plain, InkOutcome::Ordinary)
    })
}

/// Bytes an ink stack may cost relative to the plain encode it replaces: one
/// quality step of the rate curve.
const INK_STACK_STEP: f64 = 1.15;

/// An ink stack at most this share of the modeled VarDCT size (or of the plain
/// encode it raced) stands decisively; above it crop frames still race it.
/// Ink-winning art measures 0.30..0.83 of the model, a wiki main page whose
/// stack only tied the plain encode 0.90 (its crops are 21 % smaller).
const INK_DECISIVE_SHARE: f64 = 0.85;

/// Share of a marginal ink stack a crop-frame stack must come under: the
/// stack is exact on its strokes, crops are not, so a near tie keeps it.
const INK_CROP_SHARE: f64 = 0.99;

/// Textured block share above which the ink budget model is not trusted:
/// ink-winning art measures 0.05..0.15, a phone mock-up over a photo 0.34.
const INK_MODEL_MAX_TEXTURED: f32 = 0.2;

/// Coverage levels of the ink frame at a distance: 7 at distance 1, more
/// below it, fewer above, within the palette's room for the inks.
fn ink_levels(distance: f32, inks: usize) -> u32 {
    (7.0 / distance.max(0.01))
        .round()
        .clamp(2.0, (255 / inks.max(1)) as f32) as u32
}

/// One VarDCT base and its palette coverage frame.
struct InkStack {
    width: usize,
    height: usize,
    ctx: EncodingContext,
    /// Ink colors and coverage levels; index zero is transparent.
    inks: Vec<[u8; 3]>,
    ink: Vec<u8>,
    coverage: Vec<u8>,
}

impl InkStack {
    fn encode(
        mut plan: crate::ink_layer::InkLayers,
        width: usize,
        height: usize,
        config: &EncodeConfig,
        alpha: Option<&AlphaPlane>,
        budget: f64,
    ) -> Result<Option<Vec<u8>>, EncodeError> {
        let mut scratch = Box::<CoderScratch>::default();
        let (ctx, base_frame) =
            encode_ink_base(&mut plan, width, height, config, alpha, &mut scratch)?;
        let stack = Self {
            width,
            height,
            ctx,
            inks: plan.inks,
            ink: plan.ink,
            coverage: plan.coverage,
        };
        // The coverage precision follows the distance, then drops until the
        // modeled VarDCT size, within the model's margin, covers the stack;
        // the hard mask stands last from distance 1. Below it, keep at least
        // the coverage precision of twice the requested distance, like the
        // vector layer path, or leave the image to the ordinary encoder.
        let budget = budget * crate::vector_layers::VARDCT_BYTES_MARGIN;
        let mut levels = ink_levels(config.distance, stack.inks.len());
        let floor = if config.distance < 1.0 {
            ink_levels(2.0 * config.distance, stack.inks.len())
        } else {
            1
        };
        let header = stack.image_header(config, alpha, &mut scratch);
        let base_bits = header.bits_written() + base_frame.bits_written();
        // Even before the ink frame and container overhead, a base that
        // fills the budget rules out every precision above the hard mask.
        if base_bits.div_ceil(8) as f64 > budget {
            if floor > 1 {
                return Ok(None);
            }
            levels = 1;
        }
        let transform = ColorTransform::for_integer(
            8,
            config.color_encoding.transfer,
            config.color_encoding.primaries,
            config.intensity_target,
        );
        let mut gain_map = None;
        loop {
            let ink_frame = stack.encode_coverage(config, &transform, levels, &mut scratch)?;
            let codestream_bytes = (base_bits + ink_frame.bits_written()).div_ceil(8);
            // A container can only add bytes. Assemble only the candidates
            // that can meet the budget, plus the hard mask when it stands.
            if codestream_bytes as f64 <= budget || levels == 1 {
                let mut w = header.clone();
                w.append_bits(&base_frame);
                w.append_bits(&ink_frame);
                if gain_map.is_none() && config.gain_map.is_some() {
                    gain_map = encode_gain_map(config)?;
                }
                let bytes = finalize_container(
                    w.into_bytes(),
                    config.exif.as_deref(),
                    config.xmp.as_deref(),
                    config.brotli_compression.as_deref(),
                    false,
                    gain_map.as_ref(),
                )?;
                if bytes.len() as f64 <= budget || levels == 1 {
                    return Ok(Some(bytes));
                }
            }
            if levels == floor {
                return Ok(None);
            }
            levels = [7, 5, 3, 2, 1]
                .into_iter()
                .find(|&l| l < levels)
                .unwrap_or(1)
                .max(floor);
        }
    }

    fn image_header(
        &self,
        config: &EncodeConfig,
        alpha: Option<&AlphaPlane>,
        scratch: &mut CoderScratch,
    ) -> BitWriter {
        // The image header reads only the alpha bit depth.
        let opaque = alpha.is_none().then(|| AlphaPlane::from_u8(Vec::new()));
        let base_alpha = alpha.or(opaque.as_ref()).expect("base alpha");
        let mut w = BitWriter::new();
        w.write(8, 0xFF);
        w.write(8, CODESTREAM_MARKER as u64);
        write_size_header(self.width, self.height, &mut w);
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: config.tone_mapping(),
                color_encoding: &config.color_encoding,
                alpha: Some(base_alpha),
                black: false,
                icc_profile: config.icc_profile.as_deref(),
                bps: BitsPerSample::Eight,
                lossless: false,
                xyb_encoded: true,
                xyb: &self.ctx.xyb,
                grayscale: config.gray,
                orientation: config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: None,
            },
            scratch,
            &mut w,
        );
        w
    }

    /// Final palette ink frame with coverage on `levels` steps above zero.
    fn encode_coverage(
        &self,
        config: &EncodeConfig,
        transform: &ColorTransform<TransferLut>,
        levels: u32,
        scratch: &mut CoderScratch,
    ) -> Result<BitWriter, EncodeError> {
        let mut palette = Vec::with_capacity(1 + self.inks.len() * levels as usize);
        palette.push(([0u8; 3], 0u8));
        for &ink in &self.inks {
            for step in 1..=levels {
                palette.push((ink, ((step * 255 + levels / 2) / levels) as u8));
            }
        }
        let steps: [u8; 256] = std::array::from_fn(|a| ((a as u32 * levels + 127) / 255) as u8);
        let indices = self.ink.iter().zip(&self.coverage).map(|(&k, &a)| {
            let step = usize::from(steps[usize::from(a)]);
            if k == 0 || step == 0 {
                0
            } else {
                (usize::from(k) - 1) * levels as usize + step
            }
        });
        encode_ink_frame(
            &self.ctx,
            transform,
            &palette,
            indices,
            self.width,
            self.height,
            config,
            scratch,
        )
    }
}

/// The VarDCT base of a layered codestream, saved to reference slot 0, with
/// the context whose opsin matrix every ink frame must share.
fn encode_ink_base(
    plan: &mut crate::ink_layer::InkLayers,
    width: usize,
    height: usize,
    config: &EncodeConfig,
    original_alpha: Option<&AlphaPlane>,
    scratch: &mut CoderScratch,
) -> Result<(EncodingContext, BitWriter), EncodeError> {
    use crate::encoding_context::FrameRole;
    let distance = config.distance.max(MIN_DISTANCE);
    let transform = ColorTransform::for_integer(
        8,
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );
    let pixels = width * height;
    let opaque = original_alpha
        .is_none()
        .then(|| AlphaPlane::from_u8(vec![255; pixels]));
    let base_alpha = original_alpha.or(opaque.as_ref()).expect("base alpha");
    let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, pixels);
    ctx.lossy_modular = LossyModular::Off;
    // Coverage is zero wherever the source alpha is not opaque. Keeping the
    // reference alpha exact makes kBlend preserve it at those pixels.
    ctx.extra_squeeze_distance = 0.0;
    ctx.extra_step = 1;
    ctx.frame_role = FrameRole::SavedFirst;
    // The ink frame is blended over this base: edge splines see only the
    // uncovered share of each pixel.
    #[cfg(feature = "splines")]
    if ctx.edge_splines {
        ctx.overlay_coverage = Some(
            plan.ink
                .iter()
                .zip(&plan.coverage)
                .map(|(&k, &a)| if k == 0 { 0.0 } else { f32::from(a) / 255.0 })
                .collect(),
        );
    }
    let base = std::mem::take(&mut plan.base);
    let linear = linearize_rgb::<_, _, 3>(&base, width, height, &ctx, scratch, &transform);
    drop(base);
    ctx.set_coding(CodingTransform::Xyb, distance);
    apply_yellow_opsin(&mut ctx, &linear, distance);
    if fit_base_overlay(&ctx, distance, width, height) {
        // The ink frame is blended over this base by its coverage: the
        // edge-preserving filter fit scores that composite. The inks go
        // through the base's own XYB conversion.
        let mut ink_xyb = linearize_rgb::<_, _, 3>(
            plan.inks.as_flattened(),
            plan.inks.len(),
            1,
            &ctx,
            scratch,
            &transform,
        );
        crate::xyb::to_xyb_in_place_with_fn(
            ctx.to_xyb_band,
            &ctx.xyb,
            &mut ink_xyb,
            &ctx.thread_pool,
            scratch,
        );
        let mut luma = Vec::with_capacity(plan.inks.len() + 1);
        luma.push(0.0);
        luma.extend_from_slice(ink_xyb.plane_row(1, 0));
        ctx.epf_overlay = Some(crate::epf_filter::EpfOverlay::Ink {
            indices: std::mem::take(&mut plan.ink),
            coverage: std::mem::take(&mut plan.coverage),
            luma,
        });
    }
    let mut frame = BitWriter::new();
    let result = encode_frame(
        &ctx,
        scratch,
        distance,
        linear,
        None,
        false,
        Some(base_alpha),
        config.fill_invisible,
        &[0],
        config.patches,
        true,
        &mut frame,
    );
    if let Some(crate::epf_filter::EpfOverlay::Ink {
        indices, coverage, ..
    }) = ctx.epf_overlay.take()
    {
        plan.ink = indices;
        plan.coverage = coverage;
    }
    #[cfg(feature = "splines")]
    {
        ctx.overlay_coverage = None;
    }
    result.map(|_| (ctx, frame))
}

/// Ink and crop bases are single-pass XYB frames saved for later blending.
fn fit_base_overlay(ctx: &EncodingContext, distance: f32, width: usize, height: usize) -> bool {
    ctx.patch_epf
        && ctx.speed.effort().epf_fit
        && (0.5..=24.0).contains(&distance)
        && width >= 16
        && height >= 16
}

/// Use a bounded RGB staging buffer for both ink palettes and full crops.
fn rgb_to_xyb_lattice_scaled(
    matrix: &XybMatrix,
    transform: &ColorTransform<TransferLut>,
    rgb: &[[u8; 3]],
    [luma, co, cg]: [&mut [i32]; 3],
    scale: u32,
) {
    const BLOCK: usize = 256;
    let mut linear = [[0.0; BLOCK]; 3];
    for (((pixels, luma), co), cg) in rgb
        .chunks(BLOCK)
        .zip(luma.chunks_mut(BLOCK))
        .zip(co.chunks_mut(BLOCK))
        .zip(cg.chunks_mut(BLOCK))
    {
        transform.transform_block(pixels, linear.each_mut().map(|p| &mut p[..pixels.len()]));
        crate::xyb::xyb_lattice_ycocg_scaled(
            matrix,
            linear.each_ref().map(|p| &p[..pixels.len()]),
            [luma, co, cg],
            scale,
        );
    }
}

/// The palette of inks on the base frame's XYB lattice, with exact coverage.
#[allow(clippy::too_many_arguments)]
fn encode_ink_frame(
    ctx: &EncodingContext,
    transform: &ColorTransform<TransferLut>,
    colors: &[([u8; 3], u8)],
    indices: impl Iterator<Item = usize>,
    width: usize,
    height: usize,
    config: &EncodeConfig,
    scratch: &mut CoderScratch,
) -> Result<BitWriter, EncodeError> {
    let mut rgb = [[0; 3]; 256];
    let rgb = &mut rgb[..colors.len()];
    for (rgb, &(ink, _)) in rgb.iter_mut().zip(colors) {
        *rgb = ink;
    }
    let mut palette = [[0; 256]; 3];
    rgb_to_xyb_lattice_scaled(
        &ctx.xyb,
        transform,
        rgb,
        palette.each_mut().map(|p| &mut p[..colors.len()]),
        crate::xyb::CROP_LATTICE_SCALE,
    );
    let [palette_y, palette_co, palette_cg] = &palette;
    let mut image = Image3Si::new(width, height);
    let mut alpha = vec![0u8; width * height];
    let [luma, co, cg] = image.all_planes_mut().map(|plane| plane.as_mut_slice());
    let dst = luma.iter_mut().zip(co).zip(cg).zip(&mut alpha);
    for ((((luma, co), cg), alpha), index) in dst.zip(indices) {
        (*luma, *co, *cg, *alpha) = (
            palette_y[index],
            palette_co[index],
            palette_cg[index],
            colors[index].1,
        );
    }
    let alpha = AlphaPlane::from_u8(alpha);
    // The ink frame is a full-resolution learned-tree frame: Slow's LZ77 and
    // refinement take 14% off it on text and the base already paid the time.
    let speed = if config.speed >= Speed::Slow {
        Speed::Slow
    } else {
        Speed::Medium
    };
    let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
    let mut frame = BitWriter::new();
    crate::lossless::encode_frame_lossless_xyb_ink(
        &image,
        &alpha,
        speed,
        config.decoding_speed,
        &pool,
        scratch,
        &mut frame,
    );
    Ok(frame)
}

/// Crop frames for a mixed composite (see `crop_frames`): the image with the
/// chosen flat rectangles filled flat, as a VarDCT base saved to reference
/// slot 0, then each rectangle as a cropped kReplace frame on the base's XYB
/// lattice. A rectangle is chosen when its frame costs less than the plain
/// VarDCT encode of the same crop (the edge model of `vector_layers` ranks
/// screen crops wrongly: text it overprices, bars and rounded sheets it
/// underprices). `None` when none is chosen or the stack cannot beat
/// `whole` bytes.
fn encode_crop_stack(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    whole: usize,
    crop_share: f64,
) -> Result<Option<Vec<u8>>, EncodeError> {
    use crate::crop_frames;
    use crate::encoding_context::FrameRole;
    use crate::patches::ModularFrameKind;
    struct CropCandidate {
        bounds: crop_frames::CropBox,
        content: Vec<u8>,
        saving: f64,
        estimated_bytes: f64,
        lossy: bool,
        background: [u8; 3],
    }
    let boxes = crop_frames::plan(input, width, height);
    // Achromatic sharp detail goes to lossy modular crops, where the squeeze
    // beats VarDCT on luma-only edges.
    let detail =
        if config.speed >= Speed::Slow && config.distance <= crop_frames::DETAIL_MAX_DISTANCE {
            crop_frames::plan_detail(input, width, height, &boxes)
        } else {
            Vec::new()
        };
    if boxes.is_empty() && detail.is_empty() {
        return Ok(None);
    }
    let distance = config.distance.max(MIN_DISTANCE);
    let transform = ColorTransform::for_integer(
        8,
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );
    let speed = if config.speed >= Speed::Slow {
        Speed::Slow
    } else {
        Speed::Medium
    };
    let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
    let mut scratch = Box::<CoderScratch>::default();
    // One crop frame on the lattice of `ctx`'s opsin matrix.
    let crop_frame = |ctx: &EncodingContext,
                      rgb: &[u8],
                      b: &crop_frames::CropBox,
                      last: bool,
                      speed: Speed,
                      scratch: &mut CoderScratch|
     -> BitWriter {
        let mut image = Image3Si::new(b.width, b.height);
        rgb_to_xyb_lattice_scaled(
            &ctx.xyb,
            &transform,
            rgb.as_chunks::<3>().0,
            image.all_planes_mut().map(|plane| plane.as_mut_slice()),
            crate::xyb::CROP_LATTICE_SCALE,
        );
        let mut frame = BitWriter::new();
        crate::lossless::encode_frame_lossless_xyb_crop(
            &image,
            ModularFrameKind::XybCrop {
                x0: b.x0,
                y0: b.y0,
                width: b.width,
                height: b.height,
                full: b.width == width && b.height == height,
                last,
            },
            speed,
            config.decoding_speed,
            &pool,
            scratch,
            &mut frame,
        );
        frame
    };
    // One lossy modular crop frame; None when the crop is too small to squeeze.
    let lossy_frame = |ctx: &EncodingContext,
                       rgb: &[u8],
                       b: &crop_frames::CropBox,
                       last: bool,
                       scratch: &mut CoderScratch|
     -> Option<BitWriter> {
        let linear = linearize_rgb::<_, _, 3>(rgb, b.width, b.height, ctx, scratch, &transform);
        let mut frame = BitWriter::new();
        crate::frame::encode_modular_crop_frame(
            ctx,
            scratch,
            distance,
            linear,
            [b.x0, b.y0],
            b.width == width && b.height == height,
            last,
            &mut frame,
        )?;
        Some(frame)
    };
    // Choose on the spec matrix's lattice: the base's own matrix is only
    // known once the base is coded, and moves the crop size by a few bytes.
    let spec = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    // Both sides of the choice are priced at a fast tier: Fast VarDCT runs
    // ~5-10 % over Slow on a crop and the Medium lossless frame ~5 % over
    // Slow, so the comparison holds at a fraction of the time.
    let mut vardct_config = config.clone();
    vardct_config.ink_layer = false;
    vardct_config.vector_layers = false;
    vardct_config.crop_frames = false;
    vardct_config.speed = Speed::Fast;
    let mut chosen = Vec::new();
    for b in &boxes {
        let crop = crop_frames::cut(input, width, b);
        // What VarDCT spends on the rectangle: the crop coded on its own by
        // the plain encoder at this distance.
        let model = encode_rgb_templates(&crop, b.width, b.height, &vardct_config)?.len() as f64;
        let content = crop_frames::content(crop, b, config.distance);
        let frame = crop_frame(&spec, &content, b, false, Speed::Medium, &mut scratch);
        let bytes = frame.bits_written() as f64 / 8.0 + crop_frames::FRAME_OVERHEAD;
        if bytes < model {
            chosen.push(CropCandidate {
                bounds: *b,
                content,
                saving: model - bytes,
                estimated_bytes: bytes,
                lossy: false,
                background: crop_frames::background_color(input, width, *b),
            });
        }
    }
    for b in &detail {
        let crop = crop_frames::cut(input, width, b);
        let model = encode_rgb_templates(&crop, b.width, b.height, &vardct_config)?.len() as f64;
        let Some(frame) = lossy_frame(&spec, &crop, b, false, &mut scratch) else {
            continue;
        };
        let bytes = frame.bits_written() as f64 / 8.0 + crop_frames::FRAME_OVERHEAD;
        if bytes < crop_frames::DETAIL_MARGIN * model {
            chosen.push(CropCandidate {
                bounds: *b,
                content: crop,
                saving: model - bytes,
                estimated_bytes: bytes,
                lossy: true,
                background: crop_frames::background_color(input, width, *b),
            });
        }
    }
    drop(spec);
    // Each kind must promise 1 % of the whole on its own: flat crops that
    // promise less do not join a stack the detail crops pay for.
    for lossy in [false, true] {
        let saving: f64 = chosen
            .iter()
            .filter(|c| c.lossy == lossy)
            .map(|c| c.saving)
            .sum();
        if saving < 0.01 * whole as f64 {
            chosen.retain(|c| c.lossy != lossy);
        }
    }
    if chosen.is_empty() {
        return Ok(None);
    }
    // The filled base and the chosen crops over it, finalized.
    // `None` with the base's bytes when the stack cannot beat `whole`.
    let stack = |chosen: &[&CropCandidate],
                 scratch: &mut CoderScratch|
     -> Result<(Option<Vec<u8>>, usize), EncodeError> {
        let fills: Vec<_> = chosen.iter().map(|c| (c.bounds, c.background)).collect();
        let pixels = width * height;
        let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, pixels);
        ctx.lossy_modular = LossyModular::Off;
        ctx.frame_role = FrameRole::SavedFirst;
        ctx.crop_base = true;
        let linear = linearize_crop_base(input, width, height, &fills, &ctx, scratch, &transform);
        ctx.set_coding(CodingTransform::Xyb, distance);
        apply_yellow_opsin(&mut ctx, &linear, distance);
        if fit_base_overlay(&ctx, distance, width, height) {
            // The crop frames replace their boxes: the base under them does
            // not count in the edge-preserving filter fit.
            let mut coverage = vec![0; pixels];
            for (b, _) in &fills {
                for row in coverage.chunks_exact_mut(width).skip(b.y0).take(b.height) {
                    row[b.x0..b.x0 + b.width].fill(1);
                }
            }
            ctx.epf_overlay = Some(crate::epf_filter::EpfOverlay::Crops { coverage });
        }
        let mut base = BitWriter::new();
        encode_frame(
            &ctx,
            scratch,
            distance,
            linear,
            None,
            false,
            None,
            config.fill_invisible,
            &[0],
            config.patches,
            true,
            &mut base,
        )?;
        ctx.epf_overlay = None;
        let base_bytes = base.bits_written() / 8;
        if base_bytes >= whole {
            return Ok((None, base_bytes));
        }
        let mut w = BitWriter::new();
        w.write(8, 0xFF);
        w.write(8, CODESTREAM_MARKER as u64);
        write_size_header(width, height, &mut w);
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: config.tone_mapping(),
                color_encoding: &config.color_encoding,
                alpha: None,
                black: false,
                icc_profile: config.icc_profile.as_deref(),
                bps: BitsPerSample::Eight,
                lossless: false,
                xyb_encoded: true,
                xyb: &ctx.xyb,
                grayscale: config.gray,
                orientation: config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: None,
            },
            scratch,
            &mut w,
        );
        w.append_bits(&base);
        drop(base);
        let last = chosen.len() - 1;
        for (i, crop) in chosen.iter().enumerate() {
            let frame = if crop.lossy {
                lossy_frame(&ctx, &crop.content, &crop.bounds, i == last, scratch)
                    .expect("the crop squeezed when it was priced")
            } else {
                crop_frame(&ctx, &crop.content, &crop.bounds, i == last, speed, scratch)
            };
            w.append_bits(&frame);
        }
        finalize_container(
            w.into_bytes(),
            config.exif.as_deref(),
            config.xmp.as_deref(),
            config.brotli_compression.as_deref(),
            false,
            encode_gain_map(config)?.as_ref(),
        )
        .map(|bytes| (Some(bytes), base_bytes))
    };
    // The flat crops race the whole encode on their own first, as they do
    // without detail crops: a set that loses must not ride in on a detail
    // crop's saving.
    let flat: Vec<_> = chosen.iter().filter(|c| !c.lossy).collect();
    let lossy: Vec<_> = chosen.iter().filter(|c| c.lossy).collect();
    let mut best_stack: Option<Vec<u8>> = None;
    let mut flat_stood = false;
    if !flat.is_empty() {
        let (first, first_base) = stack(&flat, &mut scratch)?;
        if first.as_ref().is_some_and(|bytes| bytes.len() < whole) || flat.len() == 1 {
            flat_stood = first
                .as_ref()
                .is_some_and(|bytes| (bytes.len() as f64) < crop_share * whole as f64);
            best_stack = first;
        } else {
            // The plain crop encode overprices a rectangle the whole encode
            // codes cheaply (its patches, its shared context), so a full set
            // can lose where its best member alone wins: one more base, that
            // member alone.
            let best = flat
                .iter()
                .max_by(|a, b| a.saving.total_cmp(&b.saving))
                .expect("flat is not empty");
            // The second base fills less, so it costs at least the first:
            // with the best crop's frame on top already past `whole`, it
            // cannot win.
            best_stack = if best.saving < 0.03 * whole as f64
                || first_base as f64 + best.estimated_bytes >= whole as f64
            {
                first
            } else {
                stack(&[best], &mut scratch)?.0
            };
        }
    }
    if lossy.is_empty() {
        return Ok(best_stack);
    }
    // The detail crops go on top of the flat set that stood, or alone.
    let with_detail: Vec<_> = if flat_stood {
        chosen.iter().collect()
    } else {
        lossy
    };
    let detail_stack = stack(&with_detail, &mut scratch)?.0;
    let size = |s: &Option<Vec<u8>>| s.as_ref().map_or(usize::MAX, Vec::len);
    Ok(if size(&detail_stack) < size(&best_stack) {
        detail_stack
    } else {
        best_stack
    })
}

/// Two lossless modular frames for a vector split: the palette base saved
/// to reference slot 0, then the coverage frame blended over it (kBlend).
struct VectorEncode {
    bytes: Vec<u8>,
    /// Bytes of the two-frame encode, before the single-frame race.
    layered: usize,
    /// Bytes of the palette base frame and of the coverage band frame.
    base: usize,
    band: usize,
}

fn encode_vector_layers(
    split: crate::vector_layers::VectorSplit,
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<VectorEncode, EncodeError> {
    let encoded = encode_vector_layers_within(split, width, height, config, None)?;
    Ok(encoded.expect("no limit to give up at"))
}

/// A vector encode whose base frame alone is this many times the encode it
/// races is given up: the base holds what the split could not flatten, the
/// band and the single frame add to it or take a tenth off, and of 26 gray
/// pages the smallest win was 0.64 of the raced encode.
const VECTOR_GIVE_UP: usize = 2;

/// [`encode_vector_layers`], or `None` once the base frame alone is over
/// `give_up` bytes: the band and single-frame encodes, two thirds of the
/// work, are then skipped.
fn encode_vector_layers_within(
    split: crate::vector_layers::VectorSplit,
    width: usize,
    height: usize,
    config: &EncodeConfig,
    give_up: Option<usize>,
) -> Result<Option<VectorEncode>, EncodeError> {
    use crate::patches::ModularFrameKind;
    let pixels = width * height;
    let gray = config.gray;
    let convert = |rgb: &[u8], image: &mut Image3Si| {
        if gray {
            let plane = image.plane_mut(0).as_mut_slice();
            for (out, pixel) in plane.iter_mut().zip(rgb.as_chunks::<3>().0) {
                debug_assert!(pixel[0] == pixel[1] && pixel[1] == pixel[2]);
                *out = i32::from(pixel[1]);
            }
            return;
        }
        rgb8_to_ycocg(
            rgb.as_chunks::<3>().0,
            image.all_planes_mut().map(|plane| plane.as_mut_slice()),
        );
    };
    let crate::vector_layers::VectorSplit {
        base,
        layer,
        coverage,
        base_alpha,
    } = split;
    let transparent = base_alpha.is_some();
    let mut base_alpha = AlphaPlane::from_u8(base_alpha.unwrap_or_else(|| vec![255; pixels]));
    let band = coverage
        .iter()
        .any(|&a| a != 0)
        .then_some((layer, AlphaPlane::from_u8(coverage)));
    let mut image = if gray {
        Image3Si::try_new_per_plane([(width, height), (0, 0), (0, 0)])?
    } else {
        Image3Si::new(width, height)
    };
    let mut scratch = Box::new(CoderScratch::lossless());
    let mut w = BitWriter::new();
    w.write(8, 0xFF);
    w.write(8, CODESTREAM_MARKER as u64);
    write_size_header(width, height, &mut w);
    write_image_metadata(
        &ImageMetadataParams {
            tone_mapping: config.tone_mapping(),
            color_encoding: &config.color_encoding,
            alpha: Some(&base_alpha),
            black: false,
            icc_profile: config.icc_profile.as_deref(),
            bps: BitsPerSample::Eight,
            lossless: true,
            xyb_encoded: false,
            xyb: &XybMatrix::SPEC,
            grayscale: config.gray,
            orientation: config.orientation,
            lossy_modular_16: false,
            extra_16: false,
            upsampling_kernel: None,
        },
        &mut scratch,
        &mut w,
    );
    // The frames hold flat regions and a thin band: the Medium lossless
    // effort codes them within 12% of Slow at a third of the time; the
    // fastest tiers have no palette or learned tree and triple the size.
    let speed = if cfg!(feature = "extraslow") && config.speed >= Speed::ExtraSlow {
        Speed::Slow
    } else {
        Speed::Medium
    };
    // The Weighted Predictor costs these flat frames decode time and gains
    // them nothing: 1-2% larger with it.
    let decoding_speed = if config.decoding_speed == DecodingSpeed::Fastest {
        DecodingSpeed::Fastest
    } else {
        DecodingSpeed::Fast
    };
    let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
    let header = band.as_ref().map(|_| w.clone());
    let start = w.bits_written();
    // Art with transparency codes smaller as one frame nearly always (61 of
    // 62 encodes, 0.73 of the two frames on average).
    let single_only = transparent && band.is_some();
    if !single_only {
        convert(&base, &mut image);
        crate::lossless::encode_frame_lossless_layer(
            &image,
            &base_alpha,
            if band.is_some() {
                ModularFrameKind::RgbSavedFirst
            } else {
                ModularFrameKind::Regular
            },
            gray,
            speed,
            decoding_speed,
            &pool,
            &mut scratch,
            &mut w,
        );
    }
    let base_bytes = (w.bits_written() - start) / 8;
    if give_up.is_some_and(|limit| base_bytes > limit) {
        return Ok(None);
    }
    if let Some((layer, coverage)) = band.as_ref().filter(|_| !single_only) {
        convert(layer, &mut image);
        crate::lossless::encode_frame_lossless_layer(
            &image,
            coverage,
            ModularFrameKind::RgbBlendLast,
            gray,
            speed,
            decoding_speed,
            &pool,
            &mut scratch,
            &mut w,
        );
    }
    let band_bytes = (w.bits_written() - start) / 8 - base_bytes;
    let mut layered_bytes = w.bits_written().div_ceil(8);
    if let Some((layer, coverage)) = band {
        let mut composite = base;
        // The same pixels as one lossless frame (a palette of the fills and
        // their mixes on flat art): the band blended over the base.
        let AlphaPlane::U8(alpha) = coverage else {
            unreachable!()
        };
        crate::simd::rgb8_blend::blend_in_place(
            composite.as_chunks_mut::<3>().0,
            layer.as_chunks::<3>().0,
            &alpha,
        );
        // Over a transparent base the blend leaves the band's color at the
        // band's coverage.
        if transparent {
            let AlphaPlane::U8(out) = &mut base_alpha else {
                unreachable!()
            };
            for (((a, base), layer), &c) in out
                .iter_mut()
                .zip(composite.as_chunks_mut::<3>().0)
                .zip(layer.as_chunks::<3>().0)
                .zip(&alpha)
            {
                if *a == 0 && c != 0 {
                    *a = c;
                    *base = *layer;
                }
            }
        }
        drop(alpha);
        drop(layer);
        convert(&composite, &mut image);
        drop(composite);
        let mut single = header.expect("band header");
        crate::lossless::encode_frame_lossless_layer(
            &image,
            &base_alpha,
            ModularFrameKind::Regular,
            gray,
            speed,
            decoding_speed,
            &pool,
            &mut scratch,
            &mut single,
        );
        if single_only {
            layered_bytes = single.bits_written().div_ceil(8);
            w = single;
        } else if single.bits_written() < w.bits_written() {
            w = single;
        }
    }
    drop(image);
    drop(base_alpha);
    let saved = layered_bytes - w.bits_written().div_ceil(8);
    let bytes = finalize_container(
        w.into_bytes(),
        config.exif.as_deref(),
        config.xmp.as_deref(),
        config.brotli_compression.as_deref(),
        false,
        encode_gain_map(config)?.as_ref(),
    )?;
    Ok(Some(VectorEncode {
        layered: bytes.len() + saved,
        bytes,
        base: base_bytes,
        band: band_bytes,
    }))
}

/// Encode interleaved 8-bit RGBA samples. Lossy RGB samples use
/// `config.color_encoding`; alpha is linear opacity.
pub fn encode_image_with_alpha(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_with_alpha(input, width, height, config)
        });
    }
    let coded = encode_rgba_selected(input, width, height, config)?;
    Ok(illustration_race::<4>(input, width, height, config, coded, |art| {
        encode_rgba_selected(input, width, height, art)
    }))
}

fn encode_rgba_selected(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    let expected = checked_buffer_size::<u8>(width, height, 4)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: input.len(),
        });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }

    if config.lossless && config.gray {
        let mut exact = config.clone();
        exact.gray = false;
        let pixels = input.as_chunks::<4>().0;
        debug_assert!(pixels.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
        let gray_alpha: Vec<u8> = pixels.iter().flat_map(|p| [p[1], p[3]]).collect();
        return encode_gray_impl::<2>(&gray_alpha, width, height, &exact);
    }
    if config.lossless {
        return encode_with_config_loseless(
            input,
            width,
            height,
            true,
            8,
            &EncodeConfigImpl::with_distance(config.distance)
                .with_lossless(config.lossless)
                .with_lossy_fallback(config)
                .with_progressive(config.progressive)
                .with_patches(config.patches_in(config.lossless))
                .with_icc_profile(config.icc_profile.clone())
                .with_exif(config.exif.clone())
                .with_gain_map(encode_gain_map(config)?)
                .with_xmp(config.xmp.clone())
                .with_brotli_compression(config.brotli_compression.clone())
                .with_orientation(config.orientation)
                .with_color_encoding(config.color_encoding)
                .with_intensity_target(config.intensity_target)
                .with_speed(config.speed)
                .with_decoding_speed(config.decoding_speed)
                .with_near_lossless(config.near_lossless)
                .with_upsampling(config.upsampling)
                .with_num_threads(config.num_threads),
        );
    }
    // An exact-alpha mix palette also changes the RGB. Let it compete
    // against the original whole-file price even when we found a cheaper
    // lossy alpha representation. Vector layers only enter at Slow.
    let coded = if config.speed == Speed::Medium
        && !config.gray
        && config.alpha_distance.is_none_or(|d| d > 0.0)
        && config.coding_transform == CodingTransform::Xyb
    {
        encode_lossy_u8_alpha_arms::<4>(input, width, height, config, true)?
    } else {
        PricedFile::plain(encode_lossy_u8_alpha::<4>(input, width, height, config)?)
    };
    if let Some(mixed) = rgba_mix_palette_arm(input, width, height, config, coded.price)? {
        return Ok(mixed);
    }
    Ok(coded.bytes)
}

/// Lossy 8-bit color with either interleaved alpha or synthetic opaque alpha
/// for the glyph-template candidate.
fn encode_lossy_u8_alpha<const CHANNELS: usize>(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    let arms = |config: &EncodeConfig| {
        encode_lossy_u8_alpha_arms::<CHANNELS>(input, width, height, config, false)
            .map(|file| file.bytes)
    };
    // Vector layers of flat art with transparency against the other arms,
    // smaller file standing: there is no size model for RGBA, and the layers
    // are near-lossless where the other arms are lossy. Their alpha is on
    // coverage levels, so a request for exact alpha keeps the other arms.
    if CHANNELS != 4
        || !config.vector_layers
        || width * height < 64 * 64
        || config.speed < Speed::Slow
        || config.coding_transform != CodingTransform::Xyb
        || config.progressive
        || config.progressive_dc
        || config
            .alpha_distance
            .is_some_and(|d| d <= 0.0 || d.is_nan())
    {
        return arms(config);
    }
    let pixels = input.as_chunks::<4>().0;
    let mut alpha: Vec<u8> = pixels.iter().map(|px| px[3]).collect();
    crate::alpha_fringe::clear(&mut alpha, width, height, 255);
    let Some(source) = crate::vector_layers::SplitSource::rgba(pixels, &alpha, width, height)
    else {
        return arms(config);
    };
    let steps = crate::vector_layers::coverage_steps(config.distance);
    // The fringe-snapped split first: it is the smaller one nearly always,
    // and the plain split is only coded when the snapped one did not win.
    let snapped = source
        .prepare(Some(crate::vector_layers::snap_reach(config.distance)))
        .and_then(|plan| plan.split(steps));
    let was_snapped = snapped.is_some();
    let first = snapped.or_else(|| source.prepare(None).and_then(|plan| plan.split(steps)));
    let Some(first) = first else {
        return arms(config);
    };
    let first = encode_vector_layers(first, width, height, config)?.bytes;
    // A plain encode at the Fast tier takes an eighth of the full arms and
    // lands within 0.76..2.5 of their size: a vector encode far under it is
    // smaller than the arms would be, which then need not run.
    {
        let mut proxy_config = config.clone();
        proxy_config.speed = Speed::Fast;
        proxy_config.ink_layer = false;
        proxy_config.patches = false;
        proxy_config.glyph_templates = false;
        proxy_config.vector_layers = false;
        proxy_config.crop_frames = false;
        let proxy = arms(&proxy_config)?;
        if first.len() * 5 <= proxy.len() * 2 {
            return Ok(first);
        }
    }
    let current = arms(config)?;
    if first.len() < current.len() {
        return Ok(first);
    }
    let mut smallest = first;
    if was_snapped && let Some(split) = source.prepare(None).and_then(|plan| plan.split(steps)) {
        let vector = encode_vector_layers(split, width, height, config)?.bytes;
        if vector.len() < current.len() {
            return Ok(vector);
        }
        if vector.len() < smallest.len() {
            smallest = vector;
        }
    }
    drop(source);
    drop(alpha);
    // The handover of [`snapped_vector_race`], for art with transparency:
    // while the smallest vector encode stays under twice the finished one,
    // the other arms run finer and the smaller of the two stands. A chat
    // page icon at distance 3: 4.1 kB at SSIMULACRA2 77.4 -> 4.5 kB at 91.7.
    if config.distance >= SNAP_HANDOVER_MIN_DISTANCE && smallest.len() < 2 * current.len() {
        let ratio = smallest.len() as f32 / current.len() as f32;
        let mut finer_config = config.clone();
        finer_config.distance =
            (config.distance * (0.5 + 0.5 * (ratio - 1.0).clamp(0.0, 1.0))).max(MIN_DISTANCE);
        let finer = arms(&finer_config)?;
        return Ok(if smallest.len() <= finer.len() {
            smallest
        } else {
            finer
        });
    }
    Ok(current)
}

/// The ink stack and ordinary frame of [`encode_lossy_u8_alpha`].
fn encode_lossy_u8_alpha_arms<const CHANNELS: usize>(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    spatial: bool,
) -> Result<PricedFile, EncodeError> {
    let pixels = input.as_chunks::<CHANNELS>().0;
    let lossy_alpha = config.alpha_distance.is_none_or(|d| d > 0.0);
    let make_alpha = || {
        if CHANNELS == 3 {
            vec![255; width * height]
        } else {
            let mut alpha: Vec<u8> = pixels.iter().map(|px| px[3]).collect();
            if lossy_alpha {
                crate::alpha_fringe::clear(&mut alpha, width, height, 255);
            }
            alpha
        }
    };
    let mut alpha = None;
    let ordinary = |alpha: Option<AlphaPlane>| {
        encode_lossy_u8_alpha_frame::<CHANNELS>(
            input,
            width,
            height,
            config,
            alpha.unwrap_or_else(|| AlphaPlane::from_u8(make_alpha())),
            spatial,
        )
    };
    if config.ink_layer
        && config.xyb_layers_decodable()
        && config.coding_transform == CodingTransform::Xyb
        && !config.progressive_dc
        && width * height >= 64 * 64
    {
        let (rgb, mask) = if CHANNELS == 3 {
            (std::borrow::Cow::Borrowed(input), None)
        } else {
            let rgb: Vec<_> = pixels.iter().flat_map(|px| [px[0], px[1], px[2]]).collect();
            (
                std::borrow::Cow::Owned(rgb),
                Some(alpha.insert(make_alpha()).as_slice()),
            )
        };
        let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
        let plan = crate::ink_layer::InkCandidates::new_fast(&rgb, mask, width, height, &pool)
            .and_then(|candidates| candidates.select(config.distance, &pool));
        drop(pool);
        if let Some(plan) = plan {
            let budget = crate::vector_layers::vardct_bytes(&rgb, width, height, config.distance);
            drop(rgb);
            let alpha = alpha.unwrap_or_else(make_alpha);
            return select_ink_layered_margin(
                plan,
                width,
                height,
                config,
                Some(AlphaPlane::from_u8(alpha)),
                budget,
                ordinary,
            )
            .map(|(bytes, _)| bytes);
        }
    }
    ordinary(alpha.map(AlphaPlane::from_u8))
}

fn encode_lossy_u8_alpha_frame<const CHANNELS: usize>(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    alpha: AlphaPlane,
    spatial: bool,
) -> Result<PricedFile, EncodeError> {
    let distance = config.distance.max(MIN_DISTANCE);
    let transform = ColorTransform::for_integer(
        8,
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );
    let ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    let mut scratch = Box::<CoderScratch>::default();
    let linear =
        linearize_rgb::<_, _, CHANNELS>(input, width, height, &ctx, &mut scratch, &transform);
    let mut ctx = ctx;
    ctx.set_coding(config.coding_transform, distance);
    apply_yellow_opsin(&mut ctx, &linear, distance);
    let cfg = EncodeConfigImpl::with_distance(distance)
        .with_progressive_from(config)
        .with_grayscale(config.gray)
        .with_alpha(alpha)
        .with_icc_profile(config.icc_profile.clone())
        .with_exif(config.exif.clone())
        .with_gain_map(encode_gain_map(config)?)
        .with_xmp(config.xmp.clone())
        .with_brotli_compression(config.brotli_compression.clone())
        .with_orientation(config.orientation)
        .with_color_encoding(config.color_encoding)
        .with_intensity_target(config.intensity_target)
        .with_num_threads(config.num_threads);
    if spatial {
        ctx.spatial_alpha = Some(Default::default());
    }
    let bytes = encode_samples_lossy(
        Samples::U8 {
            data: input,
            stride: CHANNELS,
        },
        false,
        linear,
        &cfg,
        &ctx,
        &mut scratch,
    )?;
    let price = bytes.len() + ctx.spatial_alpha.as_ref().map_or(0, |p| p.saved());
    Ok(PricedFile { price, bytes })
}

pub fn encode_image_with_alpha_10bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_with_alpha_10bit(input, width, height, config)
        });
    }
    encode_high_depth_rgba(input, width, height, true, config, BitsPerSample::Ten)
}

pub fn encode_image_with_alpha_12bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_with_alpha_12bit(input, width, height, config)
        });
    }
    encode_high_depth_rgba(input, width, height, true, config, BitsPerSample::Twelve)
}

/// Encode a 16-bit RGBA image. `input` is interleaved `[R, G, B, A]`,
/// `width * height * 4` samples, each in 0..=65535.
pub fn encode_image_with_alpha_16bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_with_alpha_16bit(input, width, height, config)
        });
    }
    let coded = encode_high_depth_rgba(input, width, height, true, config, BitsPerSample::Sixteen)?;
    // Widened 8-bit RGBA keeps the 16-bit path, which codes its alpha
    // better than the 8-bit one on some soft planes: only the 8-bit
    // palette arm races it.
    if mix_palette_codes(config)
        && let Some(eight) = eight_bit_samples(input, config)
        && let Some(mixed) = rgba_mix_palette_arm(&eight, width, height, config, coded.len())?
    {
        return Ok(mixed);
    }
    Ok(coded)
}

/// The 8-bit samples of 16-bit `input` that holds 8-bit data (every sample
/// a multiple of 257, as 8-bit art widened to 16 bits is), for a lossy
/// encode: the 8-bit entry sees the same picture and has the layers, the
/// gray paths and the palette arms that the 16-bit one lacks. The file then
/// declares 8 bits per sample. Measured at `Medium`: 12 widened flat-art
/// RGB images −52 % bytes (2026-11-30); 40 gray images (photos, line art,
/// flat art, screens) BD SS2 −10.4 %, the few-level ones −78..−86 %, the
/// rest within noise (2026-12-02). Gray with alpha keeps the 16-bit path:
/// the 8-bit one codes its alpha differently, +1.1 % over 88 images.
fn eight_bit_samples(input: &[u16], config: &EncodeConfig) -> Option<Vec<u8>> {
    if config.lossless || !input.iter().all(|&v| v % 257 == 0) {
        return None;
    }
    Some(input.iter().map(|&v| (v / 257) as u8).collect())
}

/// Encode a 16-bit RGB image. `input` is interleaved `[R, G, B]`,
/// `width * height * 3` samples, each in 0..=65535.
pub fn encode_image_16bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_16bit(input, width, height, config)
        });
    }
    if let Some(eight) = eight_bit_samples(input, config) {
        return encode_image(&eight, width, height, config);
    }
    race_glyph_templates(config, width, height, |config| {
        encode_high_depth_rgba(input, width, height, false, config, BitsPerSample::Sixteen)
    })
}

pub fn encode_image_10bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_10bit(input, width, height, config)
        });
    }
    race_glyph_templates(config, width, height, |config| {
        encode_high_depth_rgba(input, width, height, false, config, BitsPerSample::Ten)
    })
}

pub fn encode_image_12bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_12bit(input, width, height, config)
        });
    }
    race_glyph_templates(config, width, height, |config| {
        encode_high_depth_rgba(input, width, height, false, config, BitsPerSample::Twelve)
    })
}

/// Encode an 8-bit grayscale image. `input` is `width * height` luma bytes.
/// The codestream declares a Gray color space, so the decoder emits a
/// single-channel (L) image. Internally the luma is run through the XYB
/// pipeline with R=G=B; the chroma channels are ~constant and cost almost
/// nothing.
pub fn encode_image_gray(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray(input, width, height, config)
        });
    }
    encode_gray_impl::<1>(input, width, height, config)
}

pub fn encode_image_gray_alpha(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_alpha(input, width, height, config)
        });
    }
    let expected = checked_buffer_size::<u8>(width, height, 2)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected: width * height * 2,
            actual: input.len(),
        });
    }
    encode_gray_impl::<2>(input, width, height, config)
}

/// Shared grayscale encode path, with optional interleaved alpha.
fn encode_gray_impl<const CHANNELS: usize>(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    let expected = checked_buffer_size::<u8>(width, height, CHANNELS)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected: width * height,
            actual: input.len(),
        });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }
    let pixels = input.as_chunks::<CHANNELS>().0;
    if CHANNELS == 1 && bilevel_codes_exactly(config) && at_most_two_colors(pixels) {
        let mut exact = config.clone();
        exact.lossless = true;
        exact.lossy_fallback = true;
        let flipped = flip_bilevel(pixels, width, height, config.distance);
        let pixels = flipped.as_deref().unwrap_or(pixels);
        return encode_gray_impl::<CHANNELS>(pixels.as_flattened(), width, height, &exact);
    }
    if CHANNELS == 1
        && bilevel_codes_exactly(config)
        && let Some(quantized) = crate::few_level::quantize(input, width, height, config.distance)
    {
        let mut exact = config.clone();
        exact.lossless = true;
        exact.lossy_fallback = true;
        return encode_gray_impl::<CHANNELS>(&quantized, width, height, &exact);
    }
    let alpha = || (CHANNELS == 2).then(|| pixels.iter().map(|px| px[1]).collect::<Vec<_>>());
    if config.lossless {
        let mut image = Image3Si::try_new_per_plane([(width, height), (0, 0), (0, 0)])?;
        for (out, pixel) in image.plane_mut(0).as_mut_slice().iter_mut().zip(pixels) {
            *out = pixel[0].to_signed_int(8);
        }
        crate::lossless::quantize_planes(&mut image, 255, i32::from(config.near_lossless));
        let alpha_plane = alpha().map(AlphaPlane::U8);
        return encode_lossless_planes(
            &image,
            &alpha_plane,
            8,
            &EncodeConfigImpl::with_distance(config.distance)
                .with_lossless(true)
                .with_lossy_fallback(config)
                .with_progressive(config.progressive)
                .with_grayscale(true)
                .with_patches(config.patches_in(true))
                .with_icc_profile(config.icc_profile.clone())
                .with_exif(config.exif.clone())
                .with_gain_map(encode_gain_map(config)?)
                .with_xmp(config.xmp.clone())
                .with_brotli_compression(config.brotli_compression.clone())
                .with_orientation(config.orientation)
                .with_color_encoding(config.color_encoding)
                .with_intensity_target(config.intensity_target)
                .with_speed(config.speed)
                .with_decoding_speed(config.decoding_speed)
                .with_near_lossless(config.near_lossless)
                .with_upsampling(config.upsampling)
                .with_num_threads(config.num_threads),
        );
    }
    // Gray with alpha takes the arms of an RGBA image of the same pixels
    // (vector layers, ink stack, mix palette), each writing a gray file.
    if CHANNELS == 2 && config.coding_transform == CodingTransform::Xyb {
        let rgba: Vec<u8> = pixels
            .iter()
            .flat_map(|px| [px[0], px[0], px[0], px[1]])
            .collect();
        let mut config = config.clone();
        config.gray = true;
        let coded = encode_lossy_u8_alpha::<4>(&rgba, width, height, &config)?;
        if let Some(mixed) = rgba_mix_palette_arm(&rgba, width, height, &config, coded.len())? {
            return Ok(mixed);
        }
        return Ok(coded);
    }
    // An opaque gray image takes the arms of an RGB one of the same pixels
    // (layers, crop frames, palettes), each writing a gray file.
    if CHANNELS == 1 && config.coding_transform == CodingTransform::Xyb {
        let rgb: Vec<u8> = input.iter().flat_map(|&v| [v; 3]).collect();
        let mut config = config.clone();
        config.gray = true;
        let mut coded = encode_rgb_templates(&rgb, width, height, &config)?;
        if let (Some(mixed), _) = mix_palette_arm(&rgb, width, height, &config, coded.len())? {
            coded = mixed;
        } else if let Some(page) = palette_page_arm(&rgb, width, height, &config, coded.len())? {
            coded = page;
        }
        drop(rgb);
        // Shaded art with flat fills also races its quantized page through
        // the lossless coder (see [`crate::few_level::quantize_shaded`]),
        // where its differences promise a file near the lossy one: the
        // second encode costs about what a `Medium` lossy one does.
        if config.speed >= Speed::Medium
            && bilevel_codes_exactly(&config)
            && let Some(quantized) =
                crate::few_level::quantize_shaded(input, width, height, config.distance)
            && crate::few_level::difference_bytes(&quantized, width)
                <= crate::few_level::shaded_max_difference_share(config.speed >= Speed::Slow)
                    * coded.len() as f64
        {
            let mut exact = config.clone();
            exact.gray = false;
            exact.lossless = true;
            exact.lossy_fallback = true;
            let shaded = encode_gray_impl::<1>(&quantized, width, height, &exact)?;
            if shaded.len() < coded.len() {
                return Ok(shaded);
            }
        }
        return Ok(coded);
    }
    let distance = config.distance.max(MIN_DISTANCE);
    let decoder = TransferLut::for_gray(8, config.color_encoding.transfer, config.intensity_target);
    let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    ctx.set_coding(config.coding_transform, distance);
    let mut scratch = Box::<CoderScratch>::default();
    let linear =
        linearize_gray::<_, _, CHANNELS>(input, width, height, &ctx, &mut scratch, &decoder);
    let mut cfg = EncodeConfigImpl::with_distance(distance)
        .with_progressive_from(config)
        .with_grayscale(true)
        .with_icc_profile(config.icc_profile.clone())
        .with_exif(config.exif.clone())
        .with_gain_map(encode_gain_map(config)?)
        .with_xmp(config.xmp.clone())
        .with_brotli_compression(config.brotli_compression.clone())
        .with_orientation(config.orientation)
        .with_color_encoding(config.color_encoding)
        .with_intensity_target(config.intensity_target)
        .with_num_threads(config.num_threads);
    if let Some(mut a) = alpha() {
        if config.alpha_distance.is_none_or(|d| d > 0.0) {
            crate::alpha_fringe::clear(&mut a, width, height, 255);
        }
        cfg = cfg.with_alpha(AlphaPlane::from_u8(a));
    }
    encode_samples_lossy(
        Samples::U8 {
            data: input,
            stride: CHANNELS,
        },
        true,
        linear,
        &cfg,
        &ctx,
        &mut scratch,
    )
}

/// Encode a 10-bit grayscale image. `input` is `width * height` luma samples (0..=1023).
pub fn encode_image_gray_10bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_10bit(input, width, height, config)
        });
    }
    encode_gray_high_depth_impl::<1>(input, width, height, config, BitsPerSample::Ten)
}

/// Encode a 12-bit grayscale image. `input` is `width * height` luma samples (0..=4095).
pub fn encode_image_gray_12bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_12bit(input, width, height, config)
        });
    }
    encode_gray_high_depth_impl::<1>(input, width, height, config, BitsPerSample::Twelve)
}

/// Encode a 10-bit grayscale+alpha image. `input` is interleaved `[L, A]` pairs,
/// `width * height * 2` samples total, each in 0..=1023.
pub fn encode_image_gray_alpha_10bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_alpha_10bit(input, width, height, config)
        });
    }
    let expected = checked_buffer_size::<u16>(width, height, 2)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected: width * height * 2,
            actual: input.len(),
        });
    }
    encode_gray_high_depth_impl::<2>(input, width, height, config, BitsPerSample::Ten)
}

/// Encode a 12-bit grayscale+alpha image. `input` is interleaved `[L, A]` pairs,
/// `width * height * 2` samples total, each in 0..=4095.
pub fn encode_image_gray_alpha_12bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_alpha_12bit(input, width, height, config)
        });
    }
    let expected = checked_buffer_size::<u16>(width, height, 2)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected: width * height * 2,
            actual: input.len(),
        });
    }
    encode_gray_high_depth_impl::<2>(input, width, height, config, BitsPerSample::Twelve)
}

/// Encode a 16-bit grayscale image. `input` is `width * height` luma samples (0..=65535).
pub fn encode_image_gray_16bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_16bit(input, width, height, config)
        });
    }
    if let Some(eight) = eight_bit_samples(input, config) {
        return encode_image_gray(&eight, width, height, config);
    }
    encode_gray_high_depth_impl::<1>(input, width, height, config, BitsPerSample::Sixteen)
}

/// Encode a 16-bit grayscale+alpha image. `input` is interleaved `[L, A]` pairs,
/// `width * height * 2` samples total, each in 0..=65535.
pub fn encode_image_gray_alpha_16bit(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_alpha_16bit(input, width, height, config)
        });
    }
    let expected = checked_buffer_size::<u16>(width, height, 2)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected: width * height * 2,
            actual: input.len(),
        });
    }
    encode_gray_high_depth_impl::<2>(input, width, height, config, BitsPerSample::Sixteen)
}

/// Shared high-bit-depth grayscale path, with optional interleaved alpha.
fn encode_gray_high_depth_impl<const CHANNELS: usize>(
    input: &[u16],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    bps: BitsPerSample,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    let expected = checked_buffer_size::<u16>(width, height, CHANNELS)?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: input.len(),
        });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }

    let pixels = input.as_chunks::<CHANNELS>().0;
    if config.lossless {
        let mut image = Image3Si::try_new_per_plane([(width, height), (0, 0), (0, 0)])?;
        for (out, pixel) in image.plane_mut(0).as_mut_slice().iter_mut().zip(pixels) {
            *out = pixel[0].to_signed_int(bps.bits() as u8);
        }
        let alpha_plane = (CHANNELS == 2).then(|| {
            let bits = bps.bits() as u8;
            let data = pixels
                .iter()
                .map(|px| px[1].to_signed_int(bits) as u16)
                .collect();
            AlphaPlane::U16 { data, bits }
        });
        return encode_lossless_planes(
            &image,
            &alpha_plane,
            bps.bits() as u8,
            &EncodeConfigImpl::with_distance(config.distance)
                .with_lossless(true)
                .with_lossy_fallback(config)
                .with_grayscale(true)
                .with_patches(config.patches_in(true))
                .with_bits_per_sample(bps)
                .with_icc_profile(config.icc_profile.clone())
                .with_exif(config.exif.clone())
                .with_gain_map(encode_gain_map(config)?)
                .with_xmp(config.xmp.clone())
                .with_brotli_compression(config.brotli_compression.clone())
                .with_orientation(config.orientation)
                .with_color_encoding(config.color_encoding)
                .with_intensity_target(config.intensity_target)
                .with_speed(config.speed)
                .with_decoding_speed(config.decoding_speed)
                .with_near_lossless(config.near_lossless)
                .with_upsampling(config.upsampling)
                .with_num_threads(config.num_threads),
        );
    }

    let distance = config.distance.max(MIN_DISTANCE);
    let decoder = TransferLut::for_gray(
        bps.bits(),
        config.color_encoding.transfer,
        config.intensity_target,
    );
    let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    ctx.set_coding(config.coding_transform, distance);
    let mut scratch = Box::<CoderScratch>::default();
    let linear =
        linearize_gray::<_, _, CHANNELS>(input, width, height, &ctx, &mut scratch, &decoder);

    let alpha_plane = (CHANNELS == 2).then(|| {
        let mut a: Vec<_> = pixels.iter().map(|px| px[1]).collect();
        if config.alpha_distance.is_none_or(|d| d > 0.0) {
            crate::alpha_fringe::clear(&mut a, width, height, (1u32 << bps.bits()) - 1);
        }
        AlphaPlane::U16 {
            data: a,
            bits: bps.bits() as u8,
        }
    });

    let mut cfg = EncodeConfigImpl::with_distance(distance)
        .with_progressive_from(config)
        .with_grayscale(true)
        .with_bits_per_sample(bps)
        .with_icc_profile(config.icc_profile.clone())
        .with_exif(config.exif.clone())
        .with_gain_map(encode_gain_map(config)?)
        .with_xmp(config.xmp.clone())
        .with_brotli_compression(config.brotli_compression.clone())
        .with_orientation(config.orientation)
        .with_color_encoding(config.color_encoding)
        .with_intensity_target(config.intensity_target)
        .with_num_threads(config.num_threads);
    if let Some(ap) = alpha_plane {
        cfg = cfg.with_alpha(ap);
    }
    encode_samples_lossy(
        Samples::U16 {
            data: input,
            stride: CHANNELS,
            max: ((1u32 << bps.bits()) - 1) as u16,
        },
        true,
        linear,
        &cfg,
        &ctx,
        &mut scratch,
    )
}

/// Shared implementation for 10-bit and 12-bit RGBA encoding.
fn encode_high_depth_rgba(
    input: &[u16],
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &EncodeConfig,
    bps: BitsPerSample,
) -> Result<Vec<u8>, EncodeError> {
    let expected = checked_buffer_size::<u16>(width, height, if has_alpha { 4 } else { 3 })?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: input.len(),
        });
    }

    if config.lossless {
        return encode_with_config_loseless(
            input,
            width,
            height,
            has_alpha,
            bps.bits() as u8,
            &EncodeConfigImpl::with_distance(config.distance)
                .with_lossless(config.lossless)
                .with_lossy_fallback(config)
                .with_progressive(config.progressive)
                .with_bits_per_sample(bps)
                .with_patches(config.patches_in(config.lossless))
                .with_icc_profile(config.icc_profile.clone())
                .with_exif(config.exif.clone())
                .with_gain_map(encode_gain_map(config)?)
                .with_xmp(config.xmp.clone())
                .with_brotli_compression(config.brotli_compression.clone())
                .with_orientation(config.orientation)
                .with_color_encoding(config.color_encoding)
                .with_intensity_target(config.intensity_target)
                .with_speed(config.speed)
                .with_decoding_speed(config.decoding_speed)
                .with_near_lossless(config.near_lossless)
                .with_upsampling(config.upsampling)
                .with_num_threads(config.num_threads),
        );
    }
    let distance = config.distance.max(MIN_DISTANCE);
    let transform = ColorTransform::for_integer(
        bps.bits(),
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );
    let ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    let mut scratch = Box::<CoderScratch>::default();

    // For 16-bit, (1 << 16) - 1 overflows u16's shift; compute in u32 and cap.
    let bp_max: u16 = if bps.bits() >= 16 {
        u16::MAX
    } else {
        ((1u32 << bps.bits()) - 1) as u16
    };

    if has_alpha {
        let linear = linearize_rgb::<_, _, 4>(input, width, height, &ctx, &mut scratch, &transform);
        let mut ctx = ctx;
        ctx.set_coding(config.coding_transform, distance);
        apply_yellow_opsin(&mut ctx, &linear, distance);
        let mut alpha_plane: Vec<u16> = input
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[3].min(bp_max))
            .collect();
        if config.alpha_distance.is_none_or(|d| d > 0.0) {
            crate::alpha_fringe::clear(&mut alpha_plane, width, height, u32::from(bp_max));
        }
        let cfg = EncodeConfigImpl::with_distance(distance)
            .with_progressive_from(config)
            .with_alpha(match bps {
                BitsPerSample::Ten => AlphaPlane::from_u16_10bit(alpha_plane),
                BitsPerSample::Twelve => AlphaPlane::from_u16_12bit(alpha_plane),
                BitsPerSample::Sixteen => AlphaPlane::from_u16_16bit(alpha_plane),
                BitsPerSample::Eight => unreachable!("high-depth path called with 8-bit bps"),
                BitsPerSample::F16 | BitsPerSample::F32 => {
                    unreachable!("float path does not use the integer alpha match")
                }
            })
            .with_bits_per_sample(bps)
            .with_icc_profile(config.icc_profile.clone())
            .with_exif(config.exif.clone())
            .with_gain_map(encode_gain_map(config)?)
            .with_xmp(config.xmp.clone())
            .with_brotli_compression(config.brotli_compression.clone())
            .with_orientation(config.orientation)
            .with_color_encoding(config.color_encoding)
            .with_intensity_target(config.intensity_target)
            .with_num_threads(config.num_threads);
        encode_samples_lossy(
            Samples::U16 {
                data: input,
                stride: 4,
                max: bp_max,
            },
            false,
            linear,
            &cfg,
            &ctx,
            &mut scratch,
        )
    } else {
        let linear = linearize_rgb::<_, _, 3>(input, width, height, &ctx, &mut scratch, &transform);
        let mut ctx = ctx;
        ctx.set_coding(config.coding_transform, distance);
        apply_yellow_opsin(&mut ctx, &linear, distance);
        let mut cfg = EncodeConfigImpl::with_distance(distance)
            .with_progressive_from(config)
            .with_bits_per_sample(bps)
            .with_icc_profile(config.icc_profile.clone())
            .with_exif(config.exif.clone())
            .with_gain_map(encode_gain_map(config)?)
            .with_xmp(config.xmp.clone())
            .with_brotli_compression(config.brotli_compression.clone())
            .with_orientation(config.orientation)
            .with_color_encoding(config.color_encoding)
            .with_intensity_target(config.intensity_target)
            .with_num_threads(config.num_threads);
        if config.templates_active {
            // The templated arm of the glyph-template race: the opaque
            // alpha the templates blend by is 8-bit at any color depth.
            cfg = cfg.with_alpha(AlphaPlane::U8(vec![u8::MAX; width * height]));
        }
        encode_samples_lossy(
            Samples::U16 {
                data: input,
                stride: 3,
                max: bp_max,
            },
            false,
            linear,
            &cfg,
            &ctx,
            &mut scratch,
        )
    }
}

/// Shared float (f16/f32) RGB(A) **lossy** encode path. `input` is interleaved
/// f32 samples (encoded per `config.color_encoding`, normalized to [0, 1]), 3
/// or 4 per pixel. Alpha,
/// if present, is linear opacity quantized to a 16-bit integer extra channel
/// (alpha rarely needs float precision, and this reuses the 16-bit alpha path).
/// Lossless float is not supported here; `config.lossless` is ignored.
/// f32 lossless (v1): non-negative float RGB only. Reinterprets each float's
/// IEEE-754 bits as an int32 modular channel (matching libjxl's float_to_int
/// for 32-bit float) and codes them with no RCT and no LZ77.
fn encode_f32_lossless_rgba(
    input: &[f32],
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }

    // Guard once: v1 supports only finite, non-negative floats (negatives map to
    // large-magnitude negative int32 bits whose residuals overflow i32, which
    // needs the future 64-bit token path). Applies to RGB and alpha alike.
    for &v in input.iter() {
        if !v.is_finite() || v < 0.0 {
            return Err(EncodeError::Unsupported(
                "f32 lossless v1 supports only finite non-negative values",
            ));
        }
    }

    let nchan = if has_alpha { 4 } else { 3 };
    let mut image3s = Image3Si::new(width, height);
    let mut alpha_bits: Vec<i32> = if has_alpha {
        Vec::with_capacity(width * height)
    } else {
        Vec::new()
    };
    for (y, row) in input.chunks_exact(width * nchan).enumerate() {
        let [r_row, g_row, b_row] = image3s.all_plane_rows_mut(y);
        for (x, src) in row.chunks_exact(nchan).enumerate() {
            r_row[x] = src[0].to_bits() as i32;
            g_row[x] = src[1].to_bits() as i32;
            b_row[x] = src[2].to_bits() as i32;
            if has_alpha {
                alpha_bits.push(src[3].to_bits() as i32);
            }
        }
    }
    let alpha = if has_alpha {
        Some(AlphaPlane::F32(alpha_bits))
    } else {
        None
    };

    let mut w = BitWriter::new();
    w.write(8, 0xFF);
    w.write(8, CODESTREAM_MARKER as u64);
    write_size_header(width, height, &mut w);
    {
        let mut metadata_scratch = Box::new(CoderScratch::lossless());
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: config.tone_mapping(),
                color_encoding: &config.color_encoding,
                alpha: alpha.as_ref(),
                black: false,
                icc_profile: config.icc_profile.as_deref(),
                bps: BitsPerSample::F32,
                lossless: true,
                xyb_encoded: false,
                xyb: &XybMatrix::SPEC,
                grayscale: false,
                orientation: config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: None,
            },
            &mut metadata_scratch,
            &mut w,
        );
    }
    encode_frame_lossless_float(&image3s, alpha.as_ref(), config.num_threads, &mut w);
    let codestream = w.into_bytes();
    let alpha_bits_md = if has_alpha { 32 } else { 0 };
    let gain_map = encode_gain_map(config)?;
    finalize_container(
        codestream,
        config.exif.as_deref(),
        config.xmp.as_deref(),
        config.brotli_compression.as_deref(),
        needs_level_10(32, true, alpha_bits_md),
        gain_map.as_ref(),
    )
}

fn encode_float_rgba(
    input: &[f32],
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &EncodeConfig,
    bps: BitsPerSample,
) -> Result<Vec<u8>, EncodeError> {
    let expected = checked_buffer_size::<f32>(width, height, if has_alpha { 4 } else { 3 })?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: input.len(),
        });
    }
    if config.lossless && matches!(bps, BitsPerSample::F32) {
        return encode_f32_lossless_rgba(input, width, height, has_alpha, config);
    }
    let distance = config.distance.max(MIN_DISTANCE);
    // Float input skips the red-dominance classifier (integer-domain sampling).
    let ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    let mut scratch = Box::<CoderScratch>::default();
    let transform = ColorTransform::for_float(
        config.color_encoding.transfer,
        config.color_encoding.primaries,
        config.intensity_target,
    );

    if has_alpha {
        let linear = linearize_rgb::<_, _, 4>(input, width, height, &ctx, &mut scratch, &transform);
        let mut ctx = ctx;
        ctx.set_coding(config.coding_transform, distance);
        apply_yellow_opsin(&mut ctx, &linear, distance);
        let alpha_plane = input
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| (px[3].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16)
            .collect();
        let cfg = EncodeConfigImpl::with_distance(distance)
            .with_progressive_from(config)
            .with_alpha(AlphaPlane::from_u16_16bit(alpha_plane))
            .with_bits_per_sample(bps)
            .with_icc_profile(config.icc_profile.clone())
            .with_exif(config.exif.clone())
            .with_gain_map(encode_gain_map(config)?)
            .with_xmp(config.xmp.clone())
            .with_brotli_compression(config.brotli_compression.clone())
            .with_orientation(config.orientation)
            .with_color_encoding(config.color_encoding)
            .with_intensity_target(config.intensity_target)
            .with_num_threads(config.num_threads);
        encode_samples_lossy(
            Samples::F32 {
                data: input,
                stride: 4,
            },
            false,
            linear,
            &cfg,
            &ctx,
            &mut scratch,
        )
    } else {
        let linear = linearize_rgb::<_, _, 3>(input, width, height, &ctx, &mut scratch, &transform);
        let mut ctx = ctx;
        ctx.set_coding(config.coding_transform, distance);
        apply_yellow_opsin(&mut ctx, &linear, distance);
        let cfg = EncodeConfigImpl::with_distance(distance)
            .with_progressive_from(config)
            .with_bits_per_sample(bps)
            .with_icc_profile(config.icc_profile.clone())
            .with_exif(config.exif.clone())
            .with_gain_map(encode_gain_map(config)?)
            .with_xmp(config.xmp.clone())
            .with_brotli_compression(config.brotli_compression.clone())
            .with_orientation(config.orientation)
            .with_color_encoding(config.color_encoding)
            .with_intensity_target(config.intensity_target)
            .with_num_threads(config.num_threads);
        encode_samples_lossy(
            Samples::F32 {
                data: input,
                stride: 3,
            },
            false,
            linear,
            &cfg,
            &ctx,
            &mut scratch,
        )
    }
}

/// Float (f16/f32) grayscale **lossy** encode path. `luma` is `width * height`
/// f32 samples (encoded per `config.color_encoding`, [0, 1]).
fn encode_float_gray(
    luma: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    bps: BitsPerSample,
) -> Result<Vec<u8>, EncodeError> {
    let expected = checked_buffer_size::<f32>(width, height, 1)?;
    if luma.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected: width * height,
            actual: luma.len(),
        });
    }
    let distance = config.distance.max(MIN_DISTANCE);
    let mut ctx = lossy_context(config, distance, XybMatrix::SPEC, width * height);
    ctx.set_coding(config.coding_transform, distance);
    let mut scratch = Box::<CoderScratch>::default();
    let decoder =
        FloatTransferDecoder::for_gray(config.color_encoding.transfer, config.intensity_target);
    let linear = linearize_gray::<_, _, 1>(luma, width, height, &ctx, &mut scratch, &decoder);
    let cfg = EncodeConfigImpl::with_distance(distance)
        .with_progressive_from(config)
        .with_grayscale(true)
        .with_bits_per_sample(bps)
        .with_icc_profile(config.icc_profile.clone())
        .with_exif(config.exif.clone())
        .with_gain_map(encode_gain_map(config)?)
        .with_xmp(config.xmp.clone())
        .with_brotli_compression(config.brotli_compression.clone())
        .with_orientation(config.orientation)
        .with_color_encoding(config.color_encoding)
        .with_intensity_target(config.intensity_target)
        .with_num_threads(config.num_threads);
    encode_samples_lossy(
        Samples::F32 {
            data: luma,
            stride: 1,
        },
        true,
        linear,
        &cfg,
        &ctx,
        &mut scratch,
    )
}

/// Encode a 32-bit float RGB image (lossy). `input` is interleaved `[R, G, B]`,
/// `width * height * 3` samples encoded per `config.color_encoding` in [0, 1].
pub fn encode_image_f32(
    input: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_f32(input, width, height, config)
        });
    }
    encode_float_rgba(input, width, height, false, config, BitsPerSample::F32)
}

/// Encode a 16-bit-half float RGB image (lossy). Input is f32 in [0, 1]; the
/// stream is declared as f16.
pub fn encode_image_f16(
    input: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_f16(input, width, height, config)
        });
    }
    encode_float_rgba(input, width, height, false, config, BitsPerSample::F16)
}

/// Encode a 32-bit float RGBA image (lossy). `input` is interleaved
/// `[R, G, B, A]`; RGB uses `config.color_encoding` in [0, 1], A is linear opacity in [0, 1]
/// (quantized to a 16-bit alpha channel).
pub fn encode_image_with_alpha_f32(
    input: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_with_alpha_f32(input, width, height, config)
        });
    }
    encode_float_rgba(input, width, height, true, config, BitsPerSample::F32)
}

/// Encode a 16-bit-half float RGBA image (lossy).
pub fn encode_image_with_alpha_f16(
    input: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Rgb) {
        return with_prepared_config(config, IccTarget::Rgb, |config| {
            encode_image_with_alpha_f16(input, width, height, config)
        });
    }
    encode_float_rgba(input, width, height, true, config, BitsPerSample::F16)
}

/// Encode a 32-bit float grayscale image (lossy). `input` is `width * height`
/// luma samples encoded per `config.color_encoding` in [0, 1].
pub fn encode_image_gray_f32(
    input: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_f32(input, width, height, config)
        });
    }
    encode_float_gray(input, width, height, config, BitsPerSample::F32)
}

/// Encode a 16-bit-half float grayscale image (lossy).
pub fn encode_image_gray_f16(
    input: &[f32],
    width: usize,
    height: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    if needs_preparing(config, IccTarget::Gray) {
        return with_prepared_config(config, IccTarget::Gray, |config| {
            encode_image_gray_f16(input, width, height, config)
        });
    }
    encode_float_gray(input, width, height, config, BitsPerSample::F16)
}

/// Resolve the per-pass VarDCT coefficient-shift schedule for lossy encoding.
/// Returns `[shift_pass0, .., shift_passN-1]` with the last element 0. A single
/// pass is `[0]`. The decoder reconstructs each AC coefficient by summing
/// `(sent_p << shift_p)` over passes, so the schedule must end in 0.
///
/// An explicit `shifts` is used when valid (non-empty, ends in 0, all entries
/// 0..=3, non-increasing); otherwise it is ignored and we fall back to a count:
/// `passes` (clamped 1..=4) or the `progressive` bool, yielding the
/// coarse-to-fine schedule `[n-1, .., 1, 0]`.
pub(crate) fn progressive_schedule(
    progressive: bool,
    passes: Option<u32>,
    shifts: Option<&[u32]>,
) -> Vec<u32> {
    if let Some(s) = shifts {
        let valid = !s.is_empty()
            && s.len() <= 11
            && *s.last().unwrap() == 0
            && s.iter().all(|&v| v <= 3)
            && s.array_windows::<2>().all(|w| w[0] >= w[1]);
        if valid {
            return s.to_vec();
        }
    }
    let n = passes
        .map(|p| p.clamp(1, 4))
        .unwrap_or(if progressive { 2 } else { 1 }) as usize;
    (0..n).rev().map(|p| p as u32).collect()
}

/// Integer or float samples of one lossy entry point, as the frame codes
/// them under a non-XYB transform.
enum Samples<'a> {
    /// Interleaved integer channels (`stride` per pixel), at most `max`.
    U8 { data: &'a [u8], stride: usize },
    U16 {
        data: &'a [u16],
        stride: usize,
        max: u16,
    },
    /// Interleaved float channels, coded as given.
    F32 { data: &'a [f32], stride: usize },
}

impl Samples<'_> {
    /// Channel `c` of pixel `px` in nominal [0, 1] units.
    #[inline]
    fn get(&self, px: usize, c: usize) -> f32 {
        match *self {
            Samples::U8 { data, stride } => f32::from(data[px * stride + c]) * (1.0 / 255.0),
            Samples::U16 { data, stride, max } => {
                f32::from(data[px * stride + c].min(max)) / f32::from(max)
            }
            Samples::F32 { data, stride } => data[px * stride + c],
        }
    }
}

/// Lossy encode from the input samples. Non-XYB transforms code them as given,
/// in the image's declared color space (gray as three equal channels); `linear`
/// then only steers adaptive quantization.
fn encode_samples_lossy(
    samples: Samples<'_>,
    gray: bool,
    linear: Image3F,
    config: &EncodeConfigImpl,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
) -> Result<Vec<u8>, EncodeError> {
    if ctx.coding.is_xyb() {
        return encode_with_context(linear, config, ctx, scratch);
    }
    let (width, height) = (linear.xsize(), linear.ysize());
    let mut coded = Image3F::try_new(width, height)?;
    for y in 0..height {
        let [p0, p1, p2] = coded.all_plane_rows_mut(y);
        for x in 0..width {
            let px = y * width + x;
            let [r, g, b] = if gray {
                [samples.get(px, 0); 3]
            } else {
                [samples.get(px, 0), samples.get(px, 1), samples.get(px, 2)]
            };
            [p0[x], p1[x], p2[x]] = ctx.coding.code(r, g, b);
        }
    }
    encode_with_coded_planes(linear, Some(coded), config, ctx, scratch)
}

fn encode_with_context(
    input: Image3F,
    config: &EncodeConfigImpl,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
) -> Result<Vec<u8>, EncodeError> {
    encode_with_coded_planes(input, None, config, ctx, scratch)
}

/// `coded` carries the planes of a non-XYB frame when they are not the
/// sRGB rendition of `input`, which then only steers adaptive quantization.
pub(crate) fn encode_with_coded_planes(
    input: impl Into<crate::frame::FrameInput>,
    coded: Option<Image3F>,
    config: &EncodeConfigImpl,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
) -> Result<Vec<u8>, EncodeError> {
    let input = input.into();
    let (width, height) = match &input {
        crate::frame::FrameInput::Linear(image) | crate::frame::FrameInput::Xyb(image) => {
            (image.xsize(), image.ysize())
        }
    };
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }

    if let Some(alpha) = config.alpha.as_ref() {
        let expected = match &alpha {
            AlphaPlane::U8(_) => checked_buffer_size::<u8>(width, height, 1)?,
            AlphaPlane::U16 { .. } => checked_buffer_size::<u16>(width, height, 1)?,
            AlphaPlane::F32(_) => checked_buffer_size::<f32>(width, height, 1)?,
        };
        if alpha.len() != expected {
            return Err(EncodeError::AlphaSizeMismatch {
                expected,
                actual: alpha.len(),
            });
        }
    }

    let distance = config.distance.max(MIN_DISTANCE);
    let mut w = BitWriter::new();
    w.write(8, 0xFF);
    w.write(8, CODESTREAM_MARKER as u64);
    // The canvas: a frame aligned to a source JPEG grid starts before it.
    write_size_header(
        width - usize::from(ctx.frame_origin.0),
        height - usize::from(ctx.frame_origin.1),
        &mut w,
    );
    let coeff_shifts = progressive_schedule(
        config.progressive,
        config.progressive_passes,
        config.progressive_shifts.as_deref(),
    );
    // The frame first: a lossy modular frame of a non-XYB codestream changes
    // the declared bit depth.
    let mut frame = BitWriter::new();
    let lossy_modular_16 = encode_frame(
        ctx,
        scratch,
        distance,
        input,
        coded,
        config.grayscale,
        config.alpha.as_ref(),
        config.fill_invisible && !config.lossless && !config.black,
        &coeff_shifts,
        config.patches,
        !config.bits_per_sample.is_float(),
        &mut frame,
    )?;
    write_image_metadata(
        &ImageMetadataParams {
            tone_mapping: config.tone_mapping(),
            color_encoding: &config.color_encoding,
            alpha: config.alpha.as_ref(),
            black: config.black,
            icc_profile: config.icc_profile.as_deref(),
            bps: config.bits_per_sample,
            lossless: config.lossless,
            xyb_encoded: !config.lossless && ctx.coding.is_xyb(),
            xyb: &ctx.xyb,
            grayscale: config.grayscale,
            orientation: config.orientation,
            lossy_modular_16,
            extra_16: lossy_modular_16 && ctx.extra_squeeze_distance > 0.0,
            upsampling_kernel: None,
        },
        scratch,
        &mut w,
    );
    w.append(&frame);
    let codestream = w.into_bytes();
    let alpha_bits = config.alpha.as_ref().map(|a| a.bits() as u32).unwrap_or(0);
    let stream_len = codestream.len();
    let bytes = finalize_container(
        codestream,
        config.exif.as_deref(),
        config.xmp.as_deref(),
        config.brotli_compression.as_deref(),
        needs_level_10(config.bits_per_sample.bits(), config.lossless, alpha_bits) || config.black,
        config.gain_map.as_ref(),
    )?;
    if bytes.len() > stream_len
        && let Some(price) = &ctx.spatial_alpha
    {
        price.record(container_saving(stream_len, price.saved()));
    }
    Ok(bytes)
}

/// The metadata is unchanged. The ordinary jxlc box may have needed
/// an extra eight length bytes at the short-to-extended size boundary.
fn container_saving(stream_len: usize, saved: usize) -> usize {
    let short_limit = u32::MAX as usize - 8;
    if stream_len <= short_limit && stream_len + saved > short_limit {
        saved + 8
    } else {
        saved
    }
}

pub(crate) trait AsSignedInt {
    fn to_signed_int(self, max_bp: u8) -> i32;
}

impl AsSignedInt for u8 {
    #[inline]
    fn to_signed_int(self, _: u8) -> i32 {
        self as i32
    }
}

impl AsSignedInt for u16 {
    #[inline]
    fn to_signed_int(self, max_bp: u8) -> i32 {
        let max_colors = ((1u32 << max_bp) - 1) as i32;
        (self as i32).min(max_colors)
    }
}

/// Encode a linear-light RGB `Image3F` with the supplied configuration.
pub(crate) fn encode_with_config_loseless<T: AsSignedInt + GraySample>(
    input: &[T],
    width: usize,
    height: usize,
    has_alpha: bool,
    max_bp: u8,
    config: &EncodeConfigImpl,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    let expected = checked_buffer_size::<T>(width, height, if has_alpha { 4 } else { 3 })?;
    if input.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: input.len(),
        });
    }

    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }
    // Input whose pixels are all gray is a Gray image: one plane to scan,
    // learn and decode. Of 50 gray images that codes within 0.15 % of the
    // RGB frame of the same pixels at every tier (0.1 % smaller at Fastest)
    // for 35-70 % of its encode time.
    let channels = if has_alpha { 4 } else { 3 };
    if gray_image_fits(config) && crate::gray_scan::is_gray(input, width, channels) {
        return encode_gray_input(input, width, height, has_alpha, max_bp, config);
    }

    let mut image3s = Image3Si::new(width, height);
    let mut alpha_plane: Option<AlphaPlane> = None;

    if has_alpha {
        if max_bp > 8 {
            let mut new_alpha_plane = vec![0u16; width * height];
            for (y, (row, alpha_row)) in input
                .chunks_exact(width * 4)
                .zip(new_alpha_plane.chunks_exact_mut(width))
                .enumerate()
            {
                let [r_row, g_row, b_row] = image3s.all_plane_rows_mut(y);
                for ((((r, g), b), src), alpha) in r_row
                    .iter_mut()
                    .zip(g_row.iter_mut())
                    .zip(b_row.iter_mut())
                    .zip(row.as_chunks::<4>().0.iter())
                    .zip(alpha_row.iter_mut())
                {
                    *r = src[0].to_signed_int(max_bp);
                    *g = src[1].to_signed_int(max_bp);
                    *b = src[2].to_signed_int(max_bp);
                    *alpha = src[3].to_signed_int(max_bp) as u16;
                }
            }

            alpha_plane = Some(AlphaPlane::U16 {
                data: new_alpha_plane,
                bits: max_bp,
            });
        } else {
            let mut new_alpha_plane = vec![0u8; width * height];
            for (y, (row, alpha_row)) in input
                .chunks_exact(width * 4)
                .zip(new_alpha_plane.chunks_exact_mut(width))
                .enumerate()
            {
                let [r_row, g_row, b_row] = image3s.all_plane_rows_mut(y);
                for ((((r, g), b), src), alpha) in r_row
                    .iter_mut()
                    .zip(g_row.iter_mut())
                    .zip(b_row.iter_mut())
                    .zip(row.as_chunks::<4>().0.iter())
                    .zip(alpha_row.iter_mut())
                {
                    *r = src[0].to_signed_int(max_bp);
                    *g = src[1].to_signed_int(max_bp);
                    *b = src[2].to_signed_int(max_bp);
                    *alpha = src[3].to_signed_int(max_bp) as u8;
                }
            }
            alpha_plane = Some(AlphaPlane::U8(new_alpha_plane));
        }
    } else {
        for (y, row) in input.chunks_exact(width * 3).enumerate() {
            let [r_row, g_row, b_row] = image3s.all_plane_rows_mut(y);
            for (((r, g), b), src) in r_row
                .iter_mut()
                .zip(g_row.iter_mut())
                .zip(b_row.iter_mut())
                .zip(row.as_chunks::<3>().0.iter())
            {
                *r = src[0].to_signed_int(max_bp);
                *g = src[1].to_signed_int(max_bp);
                *b = src[2].to_signed_int(max_bp);
            }
        }
    }

    if config.near_lossless > 0 {
        let max_value = ((1u32 << max_bp) - 1) as i32;
        crate::lossless::quantize_planes(&mut image3s, max_value, i32::from(config.near_lossless));
    }
    forward_ycocg_in_place(image3s.all_planes_mut().map(|plane| plane.as_mut_slice()));

    encode_lossless_planes(&image3s, &alpha_plane, max_bp, config)
}

/// Whether the image this configuration describes may be declared Gray when
/// its pixels are: not the CMY planes of a CMYK image, not under an ICC
/// profile (an RGB one), and not progressive, which Gray frames do not code.
fn gray_image_fits(config: &EncodeConfigImpl) -> bool {
    !config.grayscale && !config.black && !config.progressive && config.icc_profile.is_none()
}

/// Encodes RGB or RGBA input whose pixels are all gray
/// (`gray_scan::is_gray`) as a Gray image: R as the one color plane, alpha
/// as it is.
fn encode_gray_input<T: AsSignedInt + Copy>(
    input: &[T],
    width: usize,
    height: usize,
    has_alpha: bool,
    max_bp: u8,
    config: &EncodeConfigImpl,
) -> Result<Vec<u8>, EncodeError> {
    let pixels = input.chunks_exact(if has_alpha { 4 } else { 3 });
    let mut image = Image3Si::try_new_per_plane([(width, height), (0, 0), (0, 0)])?;
    let gray = image.plane_mut(0).as_mut_slice().iter_mut();
    for (out, pixel) in gray.zip(pixels.clone()) {
        *out = pixel[0].to_signed_int(max_bp);
    }
    if config.near_lossless > 0 {
        let max_value = ((1u32 << max_bp) - 1) as i32;
        crate::lossless::quantize_planes(&mut image, max_value, i32::from(config.near_lossless));
    }
    let alpha = pixels.map(|pixel| pixel[3].to_signed_int(max_bp));
    let alpha_plane = has_alpha.then(|| {
        if max_bp > 8 {
            AlphaPlane::U16 {
                data: alpha.map(|a| a as u16).collect(),
                bits: max_bp,
            }
        } else {
            AlphaPlane::U8(alpha.map(|a| a as u8).collect())
        }
    });
    let config = config.clone().with_grayscale(true);
    encode_lossless_planes(&image, &alpha_plane, max_bp, &config)
}

fn encode_lossless_planes(
    image3s: &Image3Si,
    alpha_plane: &Option<AlphaPlane>,
    max_bp: u8,
    config: &EncodeConfigImpl,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = (image3s.xsize(), image3s.ysize());
    let mut w = BitWriter::new();
    w.write(8, 0xFF);
    w.write(8, CODESTREAM_MARKER as u64);
    write_size_header(width, height, &mut w);
    // An integer-upscaled source (pixel art, a 2x asset) is coded at its
    // cell grid and scaled back by the decoder's nearest-neighbor kernel,
    // exactly. Progressive frames keep their own headers at full size.
    let upsampling = if config.upsampling && !config.progressive {
        crate::upsampling::constant_cell_factor(image3s, alpha_plane.as_ref())
    } else {
        1
    };
    let downsampled = (upsampling > 1)
        .then(|| crate::upsampling::downsample(image3s, alpha_plane.as_ref(), upsampling));
    let kernel = (upsampling > 1).then(|| crate::upsampling::nearest_weights(upsampling));
    let (image3s, alpha_plane) = match &downsampled {
        Some((base, base_alpha)) => (base, base_alpha),
        None => (image3s, alpha_plane),
    };
    let write_metadata = |alpha: Option<&AlphaPlane>, kernel: Option<&[f32]>, w: &mut BitWriter| {
        let mut metadata_scratch = Box::new(CoderScratch::lossless());
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: config.tone_mapping(),
                color_encoding: &config.color_encoding,
                alpha,
                black: config.black,
                icc_profile: config.icc_profile.as_deref(),
                bps: config.bits_per_sample,
                lossless: config.lossless,
                xyb_encoded: !config.lossless,
                xyb: &XybMatrix::SPEC,
                grayscale: config.grayscale,
                orientation: config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: kernel,
            },
            &mut metadata_scratch,
            w,
        );
    };
    write_metadata(alpha_plane.as_ref(), kernel.as_deref(), &mut w);
    let alpha_bits = alpha_plane.as_ref().map(|a| a.bits() as u32).unwrap_or(0);
    let eff_bits = (max_bp as u32).max(alpha_bits);
    let num_color = if config.grayscale { 1 } else { 3 };
    let frame_start = w.bits_written() / 8;
    let hold_reorder = config.lossy_fallback && config.reorder_twins.is_some();
    let reordered = encode_frame_lossless(
        image3s,
        alpha_plane.as_ref(),
        crate::lossless::LosslessSettings {
            max_bits: eff_bits,
            progressive: config.progressive,
            num_color,
            speed: config.speed,
            decoding_speed: config.decoding_speed,
            upsampling,
            near_lossless: config.near_lossless > 0,
            lossy_layer: config.lossy_fallback,
            hold_reorder,
            region_policy: config.region_policy,
        },
        config.patches,
        config.num_threads,
        &mut w,
    );
    // The integer-upscaled part of a mixed image as a cell layer (see
    // `cell_layer`): the base with the covered cells filled, saved to slot
    // 0, then the cells coded at their grid and blended over it with their
    // coverage as alpha; the output gains an opaque alpha channel, so an
    // input whose alpha is solid opaque qualifies as well. The complete
    // stream competes with the plain encode on size.
    let opaque =
        |alpha: &AlphaPlane| matches!(alpha, AlphaPlane::U8(a) if a.iter().all(|&v| v == 255));
    let cell_plan = (config.upsampling
        && upsampling == 1
        && alpha_plane.as_ref().is_none_or(opaque)
        && max_bp == 8
        && !config.grayscale
        && !config.progressive)
        .then(|| crate::cell_layer::plan(image3s))
        .flatten();
    if let Some(plan) = cell_plan {
        let (base, base_alpha) = crate::cell_layer::base(image3s, &plan);
        let (layer, layer_alpha) = crate::cell_layer::layer(image3s, &plan);
        let layer_kernel = crate::upsampling::nearest_weights(plan.factor as u32);
        let mut layered = BitWriter::new();
        layered.write(8, 0xFF);
        layered.write(8, CODESTREAM_MARKER as u64);
        write_size_header(width, height, &mut layered);
        write_metadata(Some(&base_alpha), Some(&layer_kernel), &mut layered);
        let pool = crate::thread_pool::ThreadPool::new_lossless(config.num_threads);
        let mut scratch = Box::new(CoderScratch::lossless());
        crate::lossless::encode_frame_lossless_base(
            &base,
            &base_alpha,
            config.patches,
            config.speed,
            config.decoding_speed,
            config.near_lossless > 0,
            &pool,
            &mut scratch,
            &mut layered,
        );
        crate::lossless::encode_frame_lossless_core(
            &layer,
            Some(&layer_alpha),
            crate::lossless::LosslessSettings {
                upsampling: plan.factor as u32,
                near_lossless: config.near_lossless > 0,
                ..crate::lossless::LosslessSettings::rgb8(config.speed, config.decoding_speed)
            },
            crate::patches::ModularFrameKind::RgbBlendCrop {
                x0: plan.x0,
                y0: plan.y0,
                width: plan.width,
                height: plan.height,
            },
            true,
            &pool,
            &mut scratch,
            &mut layered,
        );
        if layered.bits_written() < w.bits_written() {
            w = layered;
        }
    }
    let codestream = w.into_bytes();
    let alpha_bits = alpha_plane.as_ref().map(|a| a.bits() as u32).unwrap_or(0);
    let finalize = |codestream: Vec<u8>| {
        finalize_container(
            codestream,
            config.exif.as_deref(),
            config.xmp.as_deref(),
            config.brotli_compression.as_deref(),
            needs_level_10(max_bp as u32, true, alpha_bits) || config.black,
            config.gain_map.as_ref(),
        )
    };
    // A frame starts and ends on a byte, so the written frame is the tail
    // of the codestream when it survived the encoder's own races.
    if reordered.is_empty() {
        return finalize(codestream);
    }
    let twin = codestream.get(frame_start..).and_then(|frame| {
        let twin = crate::coder_scratch::smallest_twin(&reordered, frame);
        (twin.len() < frame.len()).then(|| [&codestream[..frame_start], twin].concat())
    });
    let coded = finalize(codestream);
    if let (Some(twin), Some(twins), Ok(coded)) = (twin, &config.reorder_twins, &coded)
        && let Ok(twin) = finalize(twin)
        && let Ok(mut twins) = twins.lock()
    {
        twins.push((coded.clone(), twin));
    }
    coded
}

/// Write a single dimension using JXL's 4-bucket variable-length encoding.
fn write_size(size: u32, w: &mut BitWriter) {
    let size_minus_one = size - 1;
    const BUCKET_BITS: [u32; 4] = [9, 13, 18, 30];
    for (selector, &bits) in BUCKET_BITS.iter().enumerate() {
        if size_minus_one < (1 << bits) {
            w.write(2, selector as u64);
            w.write(bits as usize, size_minus_one as u64);
            return;
        }
    }
    unreachable!("dimension was bounds-checked against MAX_DIMENSION");
}

fn write_size_header(xsize: usize, ysize: usize, w: &mut BitWriter) {
    assert!(
        xsize <= MAX_DIMENSION && ysize <= MAX_DIMENSION,
        "image too large: max dimension is {MAX_DIMENSION}"
    );
    w.write(1, 0); // small = false (use full dimension fields)
    write_size(ysize as u32, w);
    w.write(3, 0); // ratio = 0 (no fixed aspect)
    write_size(xsize as u32, w);
}

/// Whether the content requires codestream **level 10**: a modular channel
/// exceeding 16 bits. That happens for a 16-bit (or wider) alpha extra channel,
/// or for >=16-bit lossless (YCoCg-R color residuals are 17-bit). Level 5
/// (the implicit level of a bare codestream) caps modular at 16 bits, so such
/// files MUST be wrapped in a container declaring level 10 or a conformant
/// decoder rejects them.
pub(crate) fn needs_level_10(bits: u32, lossless: bool, alpha_bits: u32) -> bool {
    (lossless && bits >= 16) || alpha_bits >= 16
}

fn push_container_box(out: &mut Vec<u8>, kind: &[u8; 4], contents: &[u8]) {
    let size = 8u64 + contents.len() as u64;
    if size <= u32::MAX as u64 {
        out.extend_from_slice(&(size as u32).to_be_bytes());
        out.extend_from_slice(kind);
    } else {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&(size + 8).to_be_bytes());
    }
    out.extend_from_slice(contents);
}

fn push_metadata_box(
    out: &mut Vec<u8>,
    kind: &[u8; 4],
    contents: &[u8],
    compressor: Option<&dyn BrotliCompression>,
) -> Result<(), EncodeError> {
    if let Some(compressor) = compressor {
        let compressed = compressor.compress(contents)?;
        let mut brob = Vec::with_capacity(4 + compressed.len());
        brob.extend_from_slice(kind);
        brob.extend_from_slice(&compressed);
        push_container_box(out, b"brob", &brob);
    } else {
        push_container_box(out, kind, contents);
    }
    Ok(())
}

/// Wrap a bare codestream in a minimal JXL (ISO BMFF) container that declares
/// `level` via a `jxll` box. Box order: signature, ftyp, jxll, jxlc, then the
/// optional `jhgm` gain map bundle and metadata boxes.
///
/// When `exif` is `Some`, an `Exif` box is appended after the codestream. Its
/// payload is a 4-byte big-endian TIFF-header offset (0) followed by the raw
/// EXIF/TIFF byte stream (the bytes that begin with the "II"/"MM" byte-order
/// mark — *not* the JPEG "Exif\0\0" APP1 prefix). `xmp`, when present, is
/// written as the payload of an `xml ` box. If `compressor` is supplied, EXIF
/// and XMP are instead wrapped in Brotli-compressed `brob` boxes.
pub(crate) fn wrap_jxl_container(
    codestream: Vec<u8>,
    level: u8,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    compressor: Option<&dyn BrotliCompression>,
    gain_map: Option<&[u8]>,
) -> Result<Vec<u8>, EncodeError> {
    let exif_extra = exif.map(|e| e.len() + 12).unwrap_or(0);
    let xmp_extra = xmp.map(|x| x.len() + 8).unwrap_or(0);
    let gain_map_extra = gain_map.map(|g| g.len() + 8).unwrap_or(0);
    let mut out =
        Vec::with_capacity(codestream.len() + 41 + exif_extra + xmp_extra + gain_map_extra);
    // JXL signature box.
    out.extend_from_slice(&[
        0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ]);
    // ftyp box (major brand "jxl ", minor 0, compatible "jxl ").
    out.extend_from_slice(&[
        0, 0, 0, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0, 0, 0, 0, b'j', b'x',
        b'l', b' ',
    ]);
    // jxll level box.
    out.extend_from_slice(&[0, 0, 0, 0x09, b'j', b'x', b'l', b'l', level]);
    push_container_box(&mut out, b"jxlc", &codestream);
    // Gain map bundle (`jhgm`), right after the codestream it belongs to.
    if let Some(g) = gain_map {
        push_container_box(&mut out, b"jhgm", g);
    }
    // Exif metadata box (after the codestream; libjxl convention).
    if let Some(e) = exif {
        let mut contents = Vec::with_capacity(4 + e.len());
        contents.extend_from_slice(&0u32.to_be_bytes()); // TIFF-header offset = 0
        contents.extend_from_slice(e);
        push_metadata_box(&mut out, b"Exif", &contents, compressor)?;
    }
    if let Some(x) = xmp {
        push_metadata_box(&mut out, b"xml ", x, compressor)?;
    }
    Ok(out)
}

/// Decide final output form: wrap in a container when level 10 is required or
/// when an EXIF/XMP/gain-map box must be carried (a bare codestream cannot
/// hold them).
fn finalize_container(
    codestream: Vec<u8>,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    compressor: Option<&dyn BrotliCompression>,
    need_l10: bool,
    gain_map: Option<&EncodedGainMap>,
) -> Result<Vec<u8>, EncodeError> {
    // A level-10 gain map codestream raises the whole file's level.
    let need_l10 = need_l10 || gain_map.is_some_and(|g| g.needs_level_10);
    if need_l10 || exif.is_some() || xmp.is_some() || gain_map.is_some() {
        wrap_jxl_container(
            codestream,
            if need_l10 { 10 } else { 5 },
            exif,
            xmp,
            compressor,
            gain_map.map(|g| g.bundle.as_slice()),
        )
    } else {
        Ok(codestream)
    }
}

/// Which profile an entry point's ICC may be replaced by an enum for.
#[derive(Clone, Copy)]
pub(crate) enum IccTarget {
    Rgb,
    Gray,
    /// The profile is part of the pixel format (CMYK): always kept.
    Keep,
}

/// The rendering intent to declare when `config`'s ICC profile only restates
/// its color encoding on an XYB encode, so the header can carry the enum
/// instead (see [`crate::icc_match`]). Lossless and non-XYB encodes keep
/// their profile: their samples are in the profile's own space.
fn describable_icc(config: &EncodeConfig, target: IccTarget) -> Option<RenderingIntent> {
    let grayscale = match target {
        IccTarget::Rgb => false,
        IccTarget::Gray => true,
        IccTarget::Keep => return None,
    };
    if config.lossless || config.coding_transform != CodingTransform::Xyb {
        return None;
    }
    crate::icc_match::matching_intent(
        config.icc_profile.as_deref()?,
        &config.color_encoding,
        grayscale,
    )
}

/// Whether an entry point must go through [`with_prepared_config`].
pub(crate) fn needs_preparing(config: &EncodeConfig, target: IccTarget) -> bool {
    config.gain_map.is_some() || describable_icc(config, target).is_some()
}

pub(crate) fn with_prepared_config(
    config: &EncodeConfig,
    target: IccTarget,
    encode: impl FnOnce(&EncodeConfig) -> Result<Vec<u8>, EncodeError>,
) -> Result<Vec<u8>, EncodeError> {
    // A malformed gain map fails before the primary is coded; a malformed
    // primary fails before the gain map is. The two encodes never overlap.
    if let Some(gain_map) = &config.gain_map {
        gain_map.validate()?;
    }
    let mut inner = config.clone();
    inner.gain_map = None;
    if let Some(intent) = describable_icc(config, target) {
        inner.icc_profile = None;
        inner.color_encoding.rendering_intent = intent;
    }
    let bytes = encode(&inner)?;
    drop(inner);
    match encode_gain_map(config)? {
        Some(gain_map) => attach_gain_map(bytes, &gain_map),
        None => Ok(bytes),
    }
}

/// Add a `jhgm` box to a finished encode: right after the codestream, where
/// `wrap_jxl_container` puts it, with the level raised to 10 when the gain
/// map codestream needs it. A bare codestream is wrapped first.
fn attach_gain_map(bytes: Vec<u8>, gain_map: &EncodedGainMap) -> Result<Vec<u8>, EncodeError> {
    if !bytes.starts_with(&crate::gain_map::CONTAINER_SIGNATURE) {
        return finalize_container(bytes, None, None, None, false, Some(gain_map));
    }
    let mut out = Vec::with_capacity(bytes.len() + gain_map.bundle.len() + 32);
    let mut attached = false;
    let mut leveled = false;
    let mut pos = 0usize;
    while pos < bytes.len() {
        let malformed = EncodeError::GainMap("internal: malformed container before the gain map");
        if pos + 8 > bytes.len() {
            return Err(malformed);
        }
        let small = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let (header, size) = match small {
            0 => (8, bytes.len() - pos),
            1 => {
                if pos + 16 > bytes.len() {
                    return Err(malformed);
                }
                let large = u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
                (16, usize::try_from(large).map_err(|_| malformed.clone())?)
            }
            n => (8, n),
        };
        if size < header || pos + size > bytes.len() {
            return Err(malformed);
        }
        let payload = &bytes[pos + header..pos + size];
        match &kind {
            b"jxll" if gain_map.needs_level_10 => {
                push_container_box(&mut out, b"jxll", &[10]);
                leveled = true;
            }
            // Re-sized explicitly: a box running to the end of the file
            // (size 0) would swallow the gain map box after it.
            b"jxlc" => {
                // The level box precedes the codestream it governs.
                if gain_map.needs_level_10 && !leveled {
                    push_container_box(&mut out, b"jxll", &[10]);
                    leveled = true;
                }
                push_container_box(&mut out, b"jxlc", payload);
                push_container_box(&mut out, b"jhgm", &gain_map.bundle);
                attached = true;
            }
            _ => out.extend_from_slice(&bytes[pos..pos + size]),
        }
        pos += size;
    }
    if attached {
        Ok(out)
    } else {
        Err(EncodeError::GainMap(
            "internal: gain map container without a jxlc box",
        ))
    }
}

fn write_int_bit_depth(bits: u32, w: &mut BitWriter) {
    w.write(1, 0); // floating_point_sample = false
    match bits {
        8 => w.write(2, 0),
        10 => w.write(2, 1),
        12 => w.write(2, 2),
        _ => {
            w.write(2, 3); // selector 3 → BitsOffset(6, 1)
            w.write(6, (bits - 1) as u64);
        }
    }
}

/// Write a JXL `BitDepth` field for an **IEEE-754 float** sample.
///
/// Layout: `floating_point_sample` (1 bit, = 1) followed by
/// `U32(Val(32), Val(16), Val(24), BitsOffset(6, 1))` for the total bit width
/// (f32 → selector 0, f16 → selector 1), then 4 bits = `exp_bits - 1`
/// (f32: 8 → 7 = 0b0111; f16: 5 → 4 = 0b0100).
fn write_float_bit_depth(bits: u32, exp_bits: u32, w: &mut BitWriter) {
    w.write(1, 1); // floating_point_sample = true
    match bits {
        32 => w.write(2, 0),
        16 => w.write(2, 1),
        24 => w.write(2, 2),
        _ => {
            w.write(2, 3);
            w.write(6, (bits - 1) as u64);
        }
    }
    w.write(4, (exp_bits - 1) as u64);
}

/// The image-level fields `write_image_metadata` serializes.
#[derive(Clone, Copy)]
struct ImageMetadataParams<'a> {
    tone_mapping: ToneMappingParams,
    color_encoding: &'a ColorEncoding,
    /// The single extra channel: alpha, or K when `black`.
    alpha: Option<&'a AlphaPlane>,
    black: bool,
    icc_profile: Option<&'a [u8]>,
    bps: BitsPerSample,
    lossless: bool,
    xyb_encoded: bool,
    /// Opsin matrix of an XYB codestream; a non-default one is signaled.
    xyb: &'a XybMatrix,
    grayscale: bool,
    orientation: Orientation,
    /// The frame is a lossy modular frame on the 16-bit lattice: the image
    /// declares 16 bits whatever the input depth was.
    lossy_modular_16: bool,
    /// The extra channel (K, or lossy alpha) sits on that lattice too.
    extra_16: bool,
    /// Frames are coded at the image size over 2, 4 or 8 and scaled back
    /// with this kernel (15, 55 or 210 weights), signaled here.
    upsampling_kernel: Option<&'a [f32]>,
}

fn write_image_metadata(
    params: &ImageMetadataParams<'_>,
    scratch: &mut CoderScratch,
    w: &mut BitWriter,
) {
    let ImageMetadataParams {
        tone_mapping: tm,
        color_encoding,
        alpha,
        black,
        icc_profile,
        bps,
        lossless,
        xyb_encoded,
        xyb,
        grayscale,
        orientation,
        lossy_modular_16,
        extra_16,
        upsampling_kernel,
    } = *params;
    // HDR transfers without an explicit peak declare libjxl's defaults (PQ
    // 10 000, HLG 1000 nits): decoders invert the HLG OOTF and tone-map with
    // this value, and the HLG linearization above used it.
    let tm = ToneMappingParams {
        intensity_target: tm
            .intensity_target
            .or_else(|| crate::color::default_intensity_target(color_encoding.transfer)),
        ..tm
    };
    let bps = if lossy_modular_16 {
        BitsPerSample::Sixteen
    } else {
        bps
    };
    w.write(1, 0); // all_default = false
    // tone_mapping (HDR luminance) is gated by extra_fields; a non-identity
    // orientation also lives in the extra_fields block, so either forces it on.
    let extra_fields = !tm.is_default() || orientation != Orientation::Normal;
    w.write(1, if extra_fields { 1 } else { 0 }); // extra_fields
    if extra_fields {
        w.write(3, orientation.to_u3()); // orientation: 1 + u(3)
        w.write(1, 0); // have_intrinsic_size = false
        w.write(1, 0); // have_preview = false
        w.write(1, 0); // have_animation = false
    }
    if bps.is_float() {
        write_float_bit_depth(bps.bits(), bps.exp_bits(), w);
    } else {
        write_int_bit_depth(bps.bits(), w);
    }
    // modular_16_bit_buffer_sufficient: a modular integer channel of N bits needs
    // N+1 signed buffer bits (libjxl enc_modular). So any 16-bit modular channel
    // needs 17 bits → 16-bit buffers are NOT sufficient. Modular channels here:
    //   * lossless: the color image (YCoCg-R residuals, 17-bit at 16-bit input);
    //   * lossy or lossless: a 16-bit alpha extra channel (values up to 65535).
    let alpha_bits = alpha.map(|a| a.bits() as u32).unwrap_or(0);
    let needs_32 = (lossless && bps.bits() >= 16) || alpha_bits >= 16 || lossy_modular_16;
    w.write(1, if needs_32 { 0 } else { 1 });

    if let Some(alpha) = alpha {
        w.write(2, 1); // num_extra_channels = 1
        // Alpha ECI bit depth MUST match the actual stored sample width.
        // - 8-bit alpha: U8 (all_default=true gives U8 inherently)
        // - 10-bit alpha: declare ECI as 10-bit explicitly
        // - 12-bit alpha: declare ECI as 12-bit explicitly
        //
        // Mismatches show as wrong opacity: e.g. declaring 10-bit while storing
        // u8 makes the decoder compute opacity = stored/1023 ≈ 0.25 for fully-
        // opaque pixels.
        match alpha.bits() {
            bits if black => {
                // kBlack: no all-default form (that one is 8-bit alpha) and
                // no type-specific fields. A lossy modular frame codes K on
                // the 16-bit lattice too.
                w.write(1, 0); // all_default = false
                w.write(2, 2); // ec_type: BitsOffset(4, 2) selector
                w.write(4, 4 - 2); // ec_type = Black (4)
                write_int_bit_depth(if extra_16 { 16 } else { bits as u32 }, w);
                w.write(2, 0); // dim_shift = 0
                w.write(2, 0); // name length = 0
            }
            8 if !extra_16 => {
                w.write(1, 1); // all_default = true → U8 alpha
            }
            bits => {
                w.write(1, 0); // all_default = false
                w.write(2, 0); // ec_type = Alpha (selector 0)
                if alpha.is_float() {
                    write_float_bit_depth(32, 8, w); // f32 alpha bit depth
                } else {
                    write_int_bit_depth(if extra_16 { 16 } else { bits as u32 }, w);
                }
                w.write(2, 0); // dim_shift = 0
                w.write(2, 0); // name length = 0
                w.write(1, 0); // alpha_associated = false
            }
        }
    } else {
        w.write(2, 0); // num_extra_channels = 0
    }

    // Lossy frames are XYB unless a non-XYB coding transform was chosen;
    // lossless modular carries un-transformed pixel values.
    w.write(1, u64::from(xyb_encoded)); // xyb_encoded
    let want_icc = icc_profile.is_some();
    write_color_encoding_with_icc(color_encoding, want_icc, grayscale, w);
    // tone_mapping bundle (gated by extra_fields). ToneMapping fields:
    // intensity_target (F16), min_nits (F16), relative_to_max_display (bool),
    // linear_below (F16). We signal intensity_target and leave the rest default.
    if extra_fields {
        // ToneMapping bundle, all fields explicit (all_default = false).
        w.write(1, 0);
        let it = tm.intensity_target.unwrap_or(255.0);
        w.write(16, crate::util::f32_to_f16_bits(it) as u64); // intensity_target
        w.write(16, crate::util::f32_to_f16_bits(tm.min_nits) as u64); // min_nits
        w.write(1, if tm.relative_to_max_display { 1 } else { 0 }); // relative_to_max_display
        w.write(16, crate::util::f32_to_f16_bits(tm.linear_below) as u64); // linear_below
    }
    w.write(2, 0); // extensions: U64 selector = 0 (no extensions)
    // End of ImageMetadata. Now CustomTransformData (part of FileHeader, but kept here for
    // backward-compatible bit alignment with the no-ICC path).
    let explicit_opsin = xyb_encoded && !xyb.is_decoder_default();
    let upsampling = upsampling_kernel.map_or(1, |kernel| match kernel.len() {
        15 => 2,
        55 => 4,
        _ => 8,
    });
    if !explicit_opsin && upsampling == 1 {
        w.write(1, 1); // CustomTransformData.all_default = 1
    } else {
        // A non-spec forward opsin matrix needs its matching inverse in the
        // codestream, and an upsampled frame its kernel, so the bundle is
        // explicit. Layout: all_default, [xyb_encoded] OpsinInverseMatrix,
        // custom_weights_mask, then the weights of each set mask bit.
        w.write(1, 0); // CustomTransformData.all_default = 0
        if xyb_encoded && !explicit_opsin {
            w.write(1, 1); // OpsinInverseMatrix.all_default = 1
        } else if xyb_encoded {
            w.write(1, 0); // OpsinInverseMatrix.all_default = 0
            for &v in &xyb.inv {
                w.write(16, crate::util::f32_to_f16_bits(v) as u64);
            }
            for _ in 0..3 {
                // Opsin biases (defaults; the forward bias is unchanged).
                w.write(16, crate::util::f32_to_f16_bits(-0.003_793_073_4) as u64);
            }
            // Per-channel quant biases + numerator. X/Y keep the libjxl defaults;
            // B's ±1 reconstruction is raised to a full step: the explicit bundle
            // is only written for the chroma-gated content classes, where the
            // dying ±1 B residuals are exactly the desaturating ones. Measured
            // free (+0.03..0.05 SS2 at byte-identical streams) on every class
            // probed — fractal, blue-rotated victim, smooth-yellow photos;
            // overshoot past 1.0 was noise. The encoder's dequantization model
            // follows via `DequantBias::channels`.
            for v in crate::group::EXPLICIT_QUANT_BIASES {
                w.write(16, crate::util::f32_to_f16_bits(v) as u64);
            }
        }
        if upsampling == 1 {
            w.write(3, 0); // custom_weights_mask = 0 (default upsampling kernels)
        } else {
            // Bit 0, 1, 2 of the mask select the 2x, 4x and 8x kernel; the
            // frame header's `upsampling` picks which one the decoder runs.
            w.write(3, (upsampling >> 1) as u64);
            for &weight in upsampling_kernel.unwrap_or_default() {
                w.write(16, crate::util::f32_to_f16_bits(weight) as u64);
            }
        }
    }
    // ICC stream goes AFTER FileHeader, before the zero-pad to byte boundary.
    if let Some(icc) = icc_profile {
        crate::icc_codec::write_icc_stream(icc, &mut scratch.huffman_pool, w);
    }
    w.zero_pad_to_byte();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_region_policy_keeps_explicit_override_with_speed() {
        let default = EncodeConfig::default().with_speed(Speed::Slow);
        assert!(default.lossless_slow_region_policy);
        let before = EncodeConfig::default()
            .with_lossless_slow_region_policy(false)
            .with_speed(Speed::Slow);
        let after = default.with_lossless_slow_region_policy(false);
        assert!(!before.lossless_slow_region_policy);
        assert!(!after.lossless_slow_region_policy);
    }

    #[test]
    fn crop_base_staging_matches_filled_rgb_linearization() {
        use crate::crop_frames::CropBox;

        let (width, height) = (113, 71);
        let input: Vec<u8> = (0..width * height * 3)
            .map(|i| ((i * 31) ^ (i / 7)) as u8)
            .collect();
        let fills = [
            (
                CropBox {
                    x0: 11,
                    y0: 9,
                    width: 67,
                    height: 52,
                },
                [200, 100, 51],
            ),
            (
                CropBox {
                    x0: 57,
                    y0: 37,
                    width: 41,
                    height: 9,
                },
                [2, 5, 19],
            ),
        ];
        let mut filled = input.clone();
        for (bounds, color) in fills {
            for y in bounds.y0..bounds.y0 + bounds.height {
                filled.as_chunks_mut::<3>().0[y * width + bounds.x0..][..bounds.width].fill(color);
            }
        }
        for threads in [1, 3] {
            let config = EncodeConfig::default()
                .with_speed(Speed::Slow)
                .with_num_threads(threads);
            let ctx = lossy_context(&config, 2.0, XybMatrix::SPEC, width * height);
            let mut scratch = Box::<CoderScratch>::default();
            for (transfer, primaries) in [
                (crate::TransferFunction::Srgb, crate::Primaries::Bt709),
                (crate::TransferFunction::Srgb, crate::Primaries::Smpte432),
                (crate::TransferFunction::Hlg, crate::Primaries::Bt2020),
            ] {
                let transform = ColorTransform::for_integer(8, transfer, primaries, None);
                let expected = linearize_rgb::<_, _, 3>(
                    &filled,
                    width,
                    height,
                    &ctx,
                    &mut scratch,
                    &transform,
                );
                let staged = linearize_crop_base(
                    &input,
                    width,
                    height,
                    &fills,
                    &ctx,
                    &mut scratch,
                    &transform,
                );
                for c in 0..3 {
                    assert!(
                        staged
                            .plane_data(c)
                            .iter()
                            .zip(expected.plane_data(c))
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{transfer:?} {primaries:?}, {threads} threads, plane {c}",
                    );
                }
            }
        }
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn quality_mapping_anchor_points() {
        assert!(close(distance_from_quality(100.0), 0.05));
        assert!(close(distance_from_quality(99.0), 0.1));
        assert!(close(distance_from_quality(90.0), 1.0));
        assert!(close(distance_from_quality(30.0), 6.4));
        // Below 30, the formula is quadratic-ish; q=25 must come in just above 6.4.
        let d25 = distance_from_quality(25.0);
        assert!(d25 > 6.4 && d25 < 7.0, "q=25 -> {d25}");
        // Far below 30, it climbs and clamps at 25.
        assert!(close(distance_from_quality(0.0), 25.0));
        assert!(close(distance_from_quality(-50.0), 25.0));
        // Above 100, clamped to the practical VarDCT endpoint.
        assert!(close(distance_from_quality(110.0), 0.05));
    }

    #[test]
    fn quality_mapping_monotone() {
        // Strictly decreasing in quality.
        let mut prev = distance_from_quality(0.0);
        for q in 1..=100 {
            let d = distance_from_quality(q as f32);
            assert!(d <= prev, "non-monotonic at q={q}: prev={prev}, d={d}");
            prev = d;
        }
    }

    #[test]
    fn slow_encodes_short_wide_strips() {
        for (width, height, distance) in [
            (1598usize, 9usize, 0.5f32),
            (1598, 1, 1.0),
            (9, 1598, 3.0),
            (777, 15, 1.0),
        ] {
            let mut pixels = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                for x in 0..width {
                    let v = ((x * 37 + y * 101) ^ (x * y)) as u8;
                    pixels.extend_from_slice(&[v, v.wrapping_mul(3), 255 - v]);
                }
            }
            let config = EncodeConfig::default()
                .with_distance(distance)
                .with_speed(Speed::Slow);
            let bytes = encode_image(&pixels, width, height, &config)
                .unwrap_or_else(|e| panic!("{width}x{height} d={distance}: {e:?}"));
            assert!(!bytes.is_empty());
        }
    }

    #[test]
    fn srgb_linearization_uses_requested_threads() {
        use std::collections::HashSet;
        use std::sync::{Barrier, Mutex};

        let config = EncodeConfig::default().with_num_threads(4);
        let ctx = lossy_context(&config, 1.0, XybMatrix::SPEC, 1);
        let mut scratch = Box::<CoderScratch>::default();
        let mut image = Image3F::new(8, 4);
        let barrier = Barrier::new(4);
        let threads = Mutex::new(HashSet::new());

        for_each_linear_band(&mut image, &ctx, &mut scratch, |_start, _band| {
            threads.lock().unwrap().insert(std::thread::current().id());
            barrier.wait();
        });

        assert_eq!(threads.into_inner().unwrap().len(), 4);
    }

    #[test]
    #[should_panic(expected = "quality must not be NaN")]
    fn quality_nan_panics() {
        let _ = distance_from_quality(f32::NAN);
    }
}

#[cfg(test)]
mod encode_smoke_tests {
    use super::*;

    /// Sixteen exact inks with exact half-coverage edges. Their source-domain
    /// flattening error is zero, so only coverage precision can reject them.
    fn many_ink_half_coverage_fixture() -> Vec<u8> {
        let mut rgb = vec![255u8; 256 * 256 * 3];
        let mut slot = 0;
        for r in [1u8, 65] {
            for g in [1u8, 65] {
                for b in [1u8, 65, 129, 193] {
                    let ink = [r, g, b];
                    let x0 = (slot % 4) * 64 + 5;
                    let y0 = (slot / 4) * 64 + 3;
                    for line in 0..3 {
                        for y in y0..y0 + 57 {
                            let x = x0 + line * 17 + (y - y0) / 16;
                            for dx in 0..5 {
                                let color = if dx == 0 || dx == 4 {
                                    ink.map(|c| ((255 + u16::from(c)) / 2) as u8)
                                } else {
                                    ink
                                };
                                let i = (y * 256 + x + dx) * 3;
                                rgb[i..i + 3].copy_from_slice(&color);
                            }
                        }
                    }
                    slot += 1;
                }
            }
        }
        rgb
    }

    /// Two flat discs with antialiased rims on a flat background.
    fn antialiased_discs_fixture(size: usize) -> Vec<u8> {
        let bg = [236.0f32, 240.0, 248.0];
        let discs = [
            (0.35, 0.4, 0.25, [40.0f32, 90.0, 200.0]),
            (0.7, 0.65, 0.2, [230.0, 120.0, 30.0]),
        ];
        let mut rgb = Vec::with_capacity(size * size * 3);
        for y in 0..size {
            for x in 0..size {
                let mut color = bg;
                for &(cx, cy, r, fill) in &discs {
                    let (dx, dy) = (
                        x as f32 + 0.5 - cx * size as f32,
                        y as f32 + 0.5 - cy * size as f32,
                    );
                    let edge = r * size as f32 - (dx * dx + dy * dy).sqrt();
                    let a = (edge + 0.5).clamp(0.0, 1.0);
                    for k in 0..3 {
                        color[k] += (fill[k] - color[k]) * a;
                    }
                }
                rgb.extend(color.map(|c| c.round() as u8));
            }
        }
        rgb
    }

    #[test]
    fn lossy_request_for_two_colors_is_the_lossless_file() {
        let (w, h) = (96, 80);
        let ink = |x: usize, y: usize| (x * 3 + y * 5) % 11 < 4 || x / 7 == y / 9;
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                if ink(i % w, i / w) {
                    [20, 30, 90]
                } else {
                    [250, 250, 240]
                }
            })
            .collect();
        let gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|px| px[0]).collect();
        let lossy = EncodeConfig::default()
            .with_distance(2.0)
            .with_speed(Speed::Medium);
        let exact = lossy.clone().with_lossless(true);
        assert_eq!(
            encode_image(&rgb, w, h, &lossy).unwrap(),
            encode_image(&rgb, w, h, &exact).unwrap()
        );
        assert_eq!(
            encode_image_gray(&gray, w, h, &lossy).unwrap(),
            encode_image_gray(&gray, w, h, &exact).unwrap()
        );
        // A progressive request keeps the lossy path.
        assert!(!bilevel_codes_exactly(
            &lossy.clone().with_progressive(true)
        ));
        assert!(at_most_two_colors::<1>(&[]) && at_most_two_colors(&[[1u8], [1], [2], [1]]));
        assert!(!at_most_two_colors(&[[1u8], [2], [3]]));
    }

    #[test]
    fn vector_layers_single_frame_never_exceeds_the_layered_encode() {
        let size = 256;
        let rgb = antialiased_discs_fixture(size);
        let config = EncodeConfig::default()
            .with_speed(Speed::Slow)
            .with_num_threads(1);
        let steps = crate::vector_layers::coverage_steps(1.5);
        let split = crate::vector_layers::split(&rgb, size, size, steps).expect("flat art splits");
        assert!(
            split.coverage.iter().any(|&a| a != 0),
            "the rims form a band"
        );
        let encoded = encode_vector_layers(split, size, size, &config).unwrap();
        assert!(encoded.bytes.len() <= encoded.layered);
        // The rims mix only two fills each: one palette of fills and mixes
        // beats a base plus a coverage frame.
        assert!(
            encoded.bytes.len() < encoded.layered,
            "{} vs {}",
            encoded.bytes.len(),
            encoded.layered
        );
        let source = crate::vector_layers::SplitSource::rgb(&rgb, size, size).unwrap();
        let plan = source.prepare(None).unwrap();
        let split = plan.split_for_retry(steps, true).expect("flat art splits");
        let flattened = encode_vector_layers(split, size, size, &config).unwrap();
        assert_eq!(flattened.bytes, encoded.bytes);
    }

    /// A 288x32 strip clipped from a screenshot: white page and the bottoms
    /// of gray 3-px glyph stems in the top seven rows. Its ink frame's
    /// learned tree is not decisive against the flat coder.
    fn clipped_text_strip_fixture() -> (Vec<u8>, usize, usize) {
        let (width, height) = (288, 32);
        let mut rgb = vec![255u8; width * height * 3];
        let mut seed = 2u64;
        let mut rnd = move || {
            seed = (seed * 1_103_515_245 + 12_345) & 0x7fff_ffff;
            (seed >> 16) as usize
        };
        let mut x = 2;
        while x < width - 6 {
            if rnd() % 4 != 0 {
                for y in 0..7 - rnd() % 3 {
                    rgb[(y * width + x) * 3..][..9].fill(102);
                }
            }
            x += 6 + rnd() % 4;
        }
        (rgb, width, height)
    }

    /// Regression: a non-decisive ink frame used to fail the whole encode
    /// with `EmptyImage`: the lossless core's "learned tree was decisive"
    /// flag was read as success.
    #[test]
    fn icc_tagged_xyb_encodes_stay_single_frame() {
        // libjxl cannot blend XYB frames into an ICC-tagged image (it never
        // decodes to the original space there): with a profile attached,
        // the ink and crop stacks must not run at all.
        let rgb = many_ink_half_coverage_fixture();
        let icc = b"\0\0\x02\x18appl\x04\0\0\0mntrRGB XYZ ".to_vec();
        let layered_off =
            |config: EncodeConfig| config.with_ink_layer(false).with_crop_frames(false);
        // Medium: the ink stack takes the fixture (≈ 0.65 kB vs 8.8 kB plain).
        let config = EncodeConfig::default()
            .with_speed(Speed::Medium)
            .with_distance(1.0)
            .with_num_threads(1);
        // The fixture layers when nothing forbids it (the lossy arms alone:
        // the palette arm takes so few colors either way).
        let plain = encode_rgb_templates(&rgb, 256, 256, &config).unwrap();
        let flat = encode_rgb_templates(&rgb, 256, 256, &layered_off(config.clone())).unwrap();
        assert_ne!(plain, flat, "the fixture must take a layered arm");
        let tagged = config.with_icc_profile(icc);
        assert!(!tagged.xyb_layers_decodable());
        assert_eq!(
            encode_image(&rgb, 256, 256, &tagged).unwrap(),
            encode_image(&rgb, 256, 256, &layered_off(tagged.clone())).unwrap()
        );
    }

    #[test]
    fn describable_icc_becomes_the_enum_and_keeps_the_layers() {
        use crate::icc_match::tests::synthetic_profile;
        let rgb = many_ink_half_coverage_fixture();
        let config = EncodeConfig::default()
            .with_speed(Speed::Medium)
            .with_distance(1.0)
            .with_num_threads(1);
        let encode = |config: &EncodeConfig| encode_image(&rgb, 256, 256, config).unwrap();
        // A perceptual-intent sRGB profile on an sRGB encode: the enum, with
        // the profile's intent, and the ink stack still runs.
        let srgb_icc = synthetic_profile(crate::Primaries::Bt709, None, &[], 0);
        let mut perceptual = config.clone();
        perceptual.color_encoding.rendering_intent = RenderingIntent::Perceptual;
        let tagged = encode(&config.clone().with_icc_profile(srgb_icc.clone()));
        assert_eq!(tagged, encode(&perceptual));
        // The lossy arms alone: the palette arm takes so few colors with
        // or without the layers.
        let lossy = |config: &EncodeConfig| encode_rgb_templates(&rgb, 256, 256, config).unwrap();
        assert_ne!(
            lossy(&perceptual),
            lossy(
                &perceptual
                    .clone()
                    .with_ink_layer(false)
                    .with_crop_frames(false)
            )
        );
        // A P3 profile on an sRGB encode restates nothing: it is kept, and
        // the layered arms are off.
        let p3_icc = synthetic_profile(crate::Primaries::Smpte431, None, &[], 0);
        let mismatched = config.clone().with_icc_profile(p3_icc);
        assert_eq!(
            encode(&mismatched),
            encode(
                &mismatched
                    .clone()
                    .with_ink_layer(false)
                    .with_crop_frames(false)
            )
        );
        assert_ne!(encode(&mismatched), encode(&perceptual));
        // Lossless samples are in the profile's own space: it stays.
        let lossless = EncodeConfig::default()
            .with_lossless(true)
            .with_num_threads(1);
        assert_ne!(
            encode(&lossless.clone().with_icc_profile(srgb_icc)),
            encode(&lossless)
        );
    }

    #[test]
    fn ink_frame_without_a_decisive_tree_encodes() {
        let (rgb, width, height) = clipped_text_strip_fixture();
        let pool = crate::thread_pool::ThreadPool::new(1);
        for speed in [Speed::Medium, Speed::Slow] {
            for distance in [0.5, 1.0, 2.0, 4.0] {
                let config = EncodeConfig::default()
                    .with_speed(speed)
                    .with_distance(distance)
                    .with_num_threads(1);
                encode_image(&rgb, width, height, &config)
                    .unwrap_or_else(|e| panic!("{speed:?} d{distance}: {e:?}"));
                // The ink stack itself, whether the race keeps it.
                let Some(plan) =
                    crate::ink_layer::InkCandidates::new_fast(&rgb, None, width, height, &pool)
                        .and_then(|candidates| candidates.select(distance, &pool))
                else {
                    continue;
                };
                InkStack::encode(plan, width, height, &config, None, f64::INFINITY)
                    .unwrap_or_else(|e| panic!("ink stack {speed:?} d{distance}: {e:?}"));
            }
        }
    }

    #[test]
    fn palette_ink_is_deterministic_across_workers_and_preserves_plain_fallback() {
        let (width, height) = (600, 130);
        let rgb: Vec<_> = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    if (8..122).contains(&y) && (x % 40 < 2) {
                        [16; 3]
                    } else if y % 31 < 2 {
                        [150, 20, 40]
                    } else {
                        [240; 3]
                    }
                })
            })
            .collect();
        let config = EncodeConfig::default()
            .with_distance(1.5)
            .with_ink_layer(true)
            .with_patches(false);
        let single =
            encode_image(&rgb, width, height, &config.clone().with_num_threads(1)).unwrap();
        let parallel =
            encode_image(&rgb, width, height, &config.clone().with_num_threads(4)).unwrap();
        assert_eq!(single, parallel);
        let flat = vec![200; 64 * 64 * 3];
        assert_eq!(
            encode_image(&flat, 64, 64, &config).unwrap(),
            encode_image(&flat, 64, 64, &config.with_ink_layer(false)).unwrap()
        );
    }

    const W: usize = 16;
    const H: usize = 16;

    fn rgb8() -> Vec<u8> {
        (0..W * H * 3).map(|i| (i % 256) as u8).collect()
    }

    fn box_payload<'a>(container: &'a [u8], wanted: &[u8; 4]) -> Option<&'a [u8]> {
        let mut pos = 0usize;
        while pos + 8 <= container.len() {
            let small = u32::from_be_bytes(container[pos..pos + 4].try_into().unwrap()) as usize;
            let kind: &[u8; 4] = container[pos + 4..pos + 8].try_into().unwrap();
            let (header, size) = if small == 1 {
                if pos + 16 > container.len() {
                    return None;
                }
                (
                    16,
                    u64::from_be_bytes(container[pos + 8..pos + 16].try_into().unwrap()) as usize,
                )
            } else {
                (8, small)
            };
            if size < header || pos.checked_add(size)? > container.len() {
                return None;
            }
            if kind == wanted {
                return Some(&container[pos + header..pos + size]);
            }
            pos += size;
        }
        None
    }

    fn box_kinds(container: &[u8]) -> Vec<[u8; 4]> {
        let mut kinds = Vec::new();
        let mut pos = 0usize;
        while pos + 8 <= container.len() {
            let size = u32::from_be_bytes(container[pos..pos + 4].try_into().unwrap()) as usize;
            kinds.push(container[pos + 4..pos + 8].try_into().unwrap());
            assert!(size >= 8, "large boxes not expected in these tests");
            pos += size;
        }
        assert_eq!(pos, container.len());
        kinds
    }

    fn gain_map_metadata() -> crate::IsoGainMap {
        crate::IsoGainMap::from_floats(&crate::GainMapFloats {
            max: [2.0; 3],
            alternate_hdr_headroom: 2.0,
            ..crate::GainMapFloats::default()
        })
        .unwrap()
    }

    fn gray_gain_map(w: usize, h: usize) -> crate::GainMap {
        let gain: Vec<u8> = (0..w * h).map(|i| (i * 4) as u8).collect();
        crate::GainMap::gray8(gain, w, h, gain_map_metadata())
    }

    #[test]
    fn gain_map_is_written_to_a_jhgm_box_after_the_codestream() {
        let md = gain_map_metadata();
        let gm = gray_gain_map(8, 8)
            .with_lossless(true)
            .with_alternate_color_encoding(ColorEncoding::bt2020_pq());
        let encoded = encode_image(&rgb8(), W, H, &lossy().with_gain_map(gm)).unwrap();

        assert_eq!(
            box_kinds(&encoded),
            [*b"JXL ", *b"ftyp", *b"jxll", *b"jxlc", *b"jhgm"]
        );
        assert_eq!(box_payload(&encoded, b"jxll"), Some(&[5u8][..]));
        let jhgm = box_payload(&encoded, b"jhgm").expect("jhgm box");
        let p = crate::gain_map::parse_jhgm_bundle(jhgm).unwrap();
        assert_eq!(p.version, 0);
        assert_eq!(crate::IsoGainMap::from_metadata(p.metadata).unwrap(), md);
        assert!(!p.color_encoding.is_empty());
        assert!(p.alt_icc.is_empty());
        assert_eq!(&p.codestream[..2], &[0xFF, 0x0A]);
        // A naked codestream: no container signature inside the bundle.
        assert_ne!(&p.codestream[..4], &[0, 0, 0, 0x0C]);
    }

    #[test]
    fn gain_map_box_precedes_metadata_boxes() {
        let exif = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        let encoded = encode_image(
            &rgb8(),
            W,
            H,
            &lossy()
                .with_exif(exif.clone())
                .with_xmp(b"<x/>".to_vec())
                .with_gain_map(gray_gain_map(4, 4)),
        )
        .unwrap();
        assert_eq!(
            box_kinds(&encoded),
            [
                *b"JXL ", *b"ftyp", *b"jxll", *b"jxlc", *b"jhgm", *b"Exif", *b"xml "
            ]
        );
        assert_eq!(box_payload(&encoded, b"xml "), Some(&b"<x/>"[..]));
    }

    #[test]
    fn gain_map_leaves_the_primary_encode_untouched() {
        // The primary codestream is decided without the gain map (no arm
        // prices its bytes), and the map is coded once, at the caller's
        // settings, not at whatever speed or distance an arm runs at.
        let gm = crate::GainMap::rgb8(
            (0..W * H * 3).map(|i| (i * 5) as u8).collect(),
            W,
            H,
            gain_map_metadata(),
        );
        for config in [lossy(), slow_lossy(1.5), lossless()] {
            let with = config.clone().with_gain_map(gm.clone());
            let encoded = encode_image(&rgb8(), W, H, &with).unwrap();
            let plain = encode_image(&rgb8(), W, H, &config).unwrap();
            let (codestream, _) = crate::gain_map::strip_container(plain).unwrap();
            assert_eq!(box_payload(&encoded, b"jxlc"), Some(&codestream[..]));
            let once = encode_gain_map(&with).unwrap().unwrap();
            assert_eq!(box_payload(&encoded, b"jhgm"), Some(&once.bundle[..]));
        }
    }

    #[test]
    fn gain_map_attaches_after_a_codestream_box_running_to_the_end() {
        let mut container = crate::gain_map::CONTAINER_SIGNATURE.to_vec();
        push_container_box(&mut container, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_container_box(&mut container, b"jxll", &[5]);
        container.extend_from_slice(&0u32.to_be_bytes());
        container.extend_from_slice(b"jxlc");
        container.extend_from_slice(&[0xFF, 0x0A, 1, 2, 3]);
        let gain_map = EncodedGainMap {
            bundle: vec![9, 8, 7],
            needs_level_10: true,
        };
        let out = attach_gain_map(container, &gain_map).unwrap();
        assert_eq!(
            box_kinds(&out),
            [*b"JXL ", *b"ftyp", *b"jxll", *b"jxlc", *b"jhgm"]
        );
        assert_eq!(box_payload(&out, b"jxll"), Some(&[10u8][..]));
        assert_eq!(box_payload(&out, b"jxlc"), Some(&[0xFF, 0x0A, 1, 2, 3][..]));
        assert_eq!(box_payload(&out, b"jhgm"), Some(&[9u8, 8, 7][..]));
    }

    #[test]
    fn gain_map_attach_declares_level_10_when_the_container_has_no_level_box() {
        let mut container = crate::gain_map::CONTAINER_SIGNATURE.to_vec();
        push_container_box(&mut container, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_container_box(&mut container, b"jxlc", &[0xFF, 0x0A, 1]);
        push_container_box(&mut container, b"Exif", &[0, 0, 0, 0, b'I', b'I']);
        let level_10 = EncodedGainMap {
            bundle: vec![9],
            needs_level_10: true,
        };
        let out = attach_gain_map(container.clone(), &level_10).unwrap();
        assert_eq!(
            box_kinds(&out),
            [*b"JXL ", *b"ftyp", *b"jxll", *b"jxlc", *b"jhgm", *b"Exif"]
        );
        assert_eq!(box_payload(&out, b"jxll"), Some(&[10u8][..]));
        // A level-5 gain map adds no level box.
        let level_5 = EncodedGainMap {
            bundle: vec![9],
            needs_level_10: false,
        };
        let out = attach_gain_map(container, &level_5).unwrap();
        assert_eq!(
            box_kinds(&out),
            [*b"JXL ", *b"ftyp", *b"jxlc", *b"jhgm", *b"Exif"]
        );
    }

    #[test]
    fn gain_map_rides_along_every_primary_encoder_path() {
        let cfg = lossy().with_gain_map(
            crate::GainMap::rgb8(
                (0..4 * 4 * 3).map(|i| i as u8).collect(),
                4,
                4,
                gain_map_metadata(),
            )
            .with_distance(3.0),
        );
        let rgba: Vec<u8> = (0..W * H * 4).map(|i| i as u8).collect();
        let gray: Vec<u8> = (0..W * H).map(|i| i as u8).collect();
        let rgb16: Vec<u16> = (0..W * H * 3).map(|i| (i * 7) as u16).collect();
        let f32s: Vec<f32> = (0..W * H * 3).map(|i| (i % 255) as f32 / 255.0).collect();
        let outputs = [
            encode_image_with_alpha(&rgba, W, H, &cfg).unwrap(),
            encode_image_gray(&gray, W, H, &cfg).unwrap(),
            encode_image_16bit(&rgb16, W, H, &cfg).unwrap(),
            encode_image_f32(&f32s, W, H, &cfg).unwrap(),
            encode_image(
                &rgb8(),
                W,
                H,
                &lossless().with_gain_map(gray_gain_map(4, 4)),
            )
            .unwrap(),
            encode_image_16bit(&rgb16, W, H, &lossless().with_gain_map(gray_gain_map(4, 4)))
                .unwrap(),
            encode_image_f32(&f32s, W, H, &lossless().with_gain_map(gray_gain_map(4, 4))).unwrap(),
        ];
        for out in &outputs {
            let jhgm = box_payload(out, b"jhgm").expect("every path writes the jhgm box");
            let p = crate::gain_map::parse_jhgm_bundle(jhgm).unwrap();
            assert_eq!(&p.codestream[..2], &[0xFF, 0x0A]);
        }
    }

    #[test]
    fn invalid_gain_map_fails_the_encode() {
        let gm = crate::GainMap::gray8(vec![0; 15], 4, 4, gain_map_metadata());
        assert!(matches!(
            encode_image(&rgb8(), W, H, &lossy().with_gain_map(gm)),
            Err(EncodeError::GainMapSizeMismatch {
                expected: 16,
                actual: 15
            })
        ));
    }

    #[test]
    fn xmp_is_written_to_an_xml_box() {
        let xmp = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>";
        let encoded = encode_image(&rgb8(), W, H, &lossy().with_xmp(xmp.to_vec())).unwrap();
        assert_eq!(box_payload(&encoded, b"xml "), Some(xmp.as_slice()));
    }

    #[test]
    fn custom_brotli_writes_brob_metadata() {
        struct MarkerCompressor;
        impl BrotliCompression for MarkerCompressor {
            fn compress(&self, data: &[u8]) -> Result<Vec<u8>, EncodeError> {
                assert_eq!(data, b"<x:xmpmeta/>");
                Ok(vec![0xAA, 0xBB])
            }
        }

        let encoded = encode_image(
            &rgb8(),
            W,
            H,
            &lossy()
                .with_xmp(b"<x:xmpmeta/>".to_vec())
                .with_brotli_compression(Box::new(MarkerCompressor)),
        )
        .unwrap();
        assert_eq!(box_payload(&encoded, b"brob"), Some(&b"xml \xAA\xBB"[..]));
        assert!(box_payload(&encoded, b"xml ").is_none());
    }

    #[test]
    fn custom_brotli_error_is_returned() {
        struct FailingCompressor;
        impl BrotliCompression for FailingCompressor {
            fn compress(&self, _data: &[u8]) -> Result<Vec<u8>, EncodeError> {
                Err(EncodeError::Brotli("backend failed".into()))
            }
        }

        assert_eq!(
            encode_image(
                &rgb8(),
                W,
                H,
                &lossy()
                    .with_xmp(b"<x:xmpmeta/>".to_vec())
                    .with_brotli_compression(Box::new(FailingCompressor)),
            ),
            Err(EncodeError::Brotli("backend failed".into()))
        );
    }

    fn rgba8() -> Vec<u8> {
        (0..W * H * 4).map(|i| (i % 256) as u8).collect()
    }

    fn rgb16() -> Vec<u16> {
        (0..W * H * 3).map(|i| (i % 65536) as u16).collect()
    }

    fn rgba16() -> Vec<u16> {
        (0..W * H * 4).map(|i| (i % 65536) as u16).collect()
    }

    fn gray8() -> Vec<u8> {
        (0..W * H).map(|i| (i % 256) as u8).collect()
    }

    fn gray_alpha8() -> Vec<u8> {
        (0..W * H * 2).map(|i| (i % 256) as u8).collect()
    }

    fn gray16() -> Vec<u16> {
        (0..W * H).map(|i| (i % 65536) as u16).collect()
    }

    fn rgb_f32() -> Vec<f32> {
        (0..W * H * 3).map(|i| (i % 256) as f32 / 255.0).collect()
    }

    fn gray_f32() -> Vec<f32> {
        (0..W * H).map(|i| (i % 256) as f32 / 255.0).collect()
    }

    fn lossy() -> EncodeConfig {
        EncodeConfig::default().with_distance(1.0)
    }

    fn lossless() -> EncodeConfig {
        EncodeConfig::default().with_lossless(true)
    }

    fn ok(r: Result<Vec<u8>, EncodeError>) {
        let bytes = r.expect("encode failed");
        assert!(!bytes.is_empty(), "encoded output is empty");
    }

    // --- encode_image (RGB u8) ---

    #[test]
    fn rgb8_lossy() {
        ok(encode_image(&rgb8(), W, H, &lossy()));
    }

    #[test]
    fn progressive_dc_only_where_supported() {
        // 160x96 has a 20x12 DC image, large enough to squeeze.
        let (w, h) = (160, 96);
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [(x + y) as u8, (2 * x) as u8, ((x * y) % 251) as u8]
            })
            .collect();
        let rgba: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 200])
            .collect();
        let off = lossy().with_num_threads(1);
        let on = off.clone().with_progressive_dc(true);
        let full = encode_image(&rgb, w, h, &on).unwrap();
        assert_ne!(encode_image(&rgb, w, h, &off).unwrap(), full);
        // Level counts clamp to the 1..=2 this DC image allows.
        let levels = |n| encode_image(&rgb, w, h, &on.clone().with_progressive_dc_levels(n));
        assert_eq!(levels(99).unwrap(), full);
        assert_eq!(levels(0).unwrap(), levels(1).unwrap());
        assert_ne!(levels(1).unwrap(), full);
        // A 2x2 DC image cannot be squeezed; alpha frames keep their DC.
        assert_eq!(
            encode_image(&rgb8(), W, H, &off).unwrap(),
            encode_image(&rgb8(), W, H, &on).unwrap()
        );
        assert_eq!(
            encode_image_with_alpha(&rgba, w, h, &off).unwrap(),
            encode_image_with_alpha(&rgba, w, h, &on).unwrap()
        );
    }

    #[test]
    fn invisible_fill_preserves_lossless_and_nontransparent_inputs() {
        let on = lossy().with_num_threads(1);
        let off = on.clone().with_fill_invisible(false);
        assert_eq!(
            encode_image(&rgb8(), W, H, &on).unwrap(),
            encode_image(&rgb8(), W, H, &off).unwrap()
        );
        let mut rgba = rgba8();
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 128; // Partial alpha must not be premultiplied or filled.
        }
        for coding in [
            CodingTransform::Xyb,
            CodingTransform::Rgb,
            CodingTransform::YCbCr,
        ] {
            let on = on.clone().with_coding_transform(coding);
            let off = off.clone().with_coding_transform(coding);
            assert_eq!(
                encode_image_with_alpha(&rgba, W, H, &on).unwrap(),
                encode_image_with_alpha(&rgba, W, H, &off).unwrap()
            );
        }
        let lossless_on = on.with_lossless(true);
        let lossless_off = off.with_lossless(true);
        assert_eq!(
            encode_image_with_alpha(&rgba8(), W, H, &lossless_on).unwrap(),
            encode_image_with_alpha(&rgba8(), W, H, &lossless_off).unwrap()
        );
    }

    #[test]
    fn public_lossy_paths_share_the_minimum_distance() {
        for speed in [Speed::Fast, Speed::Slow] {
            let at_floor = EncodeConfig::default()
                .with_speed(speed)
                .with_distance(0.05);
            let below = at_floor.clone().with_distance(0.001);
            macro_rules! same_output {
                ($encode:ident, $pixels:expr) => {
                    assert_eq!(
                        $encode(&$pixels, W, H, &below).unwrap(),
                        $encode(&$pixels, W, H, &at_floor).unwrap(),
                        "{}: speed={speed:?}",
                        stringify!($encode)
                    );
                };
            }
            same_output!(encode_image, rgb8());
            same_output!(encode_image_with_alpha, rgba8());
            same_output!(encode_image_16bit, rgb16());
            same_output!(encode_image_gray, gray8());
            same_output!(encode_image_gray_16bit, gray16());
            same_output!(encode_image_f32, rgb_f32());
            same_output!(encode_image_gray_f32, gray_f32());
        }
    }

    fn slow_lossy(distance: f32) -> EncodeConfig {
        EncodeConfig::default()
            .with_distance(distance)
            .with_speed(Speed::Slow)
    }

    /// A tall black plane under a faint smooth alpha: every AC-band residual
    /// of the squeezed alpha rounds to zero, and the joint extra-channel
    /// bundle then prefers prefix codes, which the ANS-coded joint sections
    /// cannot carry; the local codings stand instead.
    #[test]
    fn faint_smooth_tall_alpha_encodes() {
        const W: usize = 400;
        const H: usize = 850;
        let rgba: Vec<u8> = (0..W * H)
            .flat_map(|i| {
                let (x, y) = ((i % W) as f32 / W as f32, (i / W) as f32 / H as f32);
                let bump = (x * std::f32::consts::PI).sin() * (y * std::f32::consts::PI).sin();
                [0, 0, 0, (51.0 * bump).round() as u8]
            })
            .collect();
        for speed in [Speed::MediumSlow, Speed::Slow] {
            let config = EncodeConfig::default()
                .with_distance(3.0)
                .with_speed(speed)
                .with_num_threads(1);
            encode_image_with_alpha(&rgba, W, H, &config).unwrap();
        }
    }

    #[test]
    fn lossy_patches_are_rate_safe() {
        let plain = encode_image(&rgb8(), W, H, &lossy()).unwrap();
        let checked = encode_image(&rgb8(), W, H, &lossy().with_patches(true)).unwrap();
        assert!(checked.len() <= plain.len());
    }

    #[test]
    fn rgb8_slow_low_quality_rect_merge_lossy() {
        let config = EncodeConfig::default()
            .with_distance(2.5)
            .with_speed(Speed::Slow);
        for (width, height) in [(32, 64), (64, 32)] {
            let pixels = vec![128u8; width * height * 3];
            ok(encode_image(&pixels, width, height, &config));
        }
    }

    #[test]
    fn lossy_output_is_independent_of_thread_count() {
        const WIDTH: usize = 257;
        const HEIGHT: usize = 65;
        let input: Vec<u8> = (0..WIDTH * HEIGHT * 3)
            .map(|i| i.wrapping_mul(37).wrapping_add((i / 7).wrapping_mul(13)) as u8)
            .collect();
        let config = lossy().with_speed(Speed::Slow);

        let single = encode_image(&input, WIDTH, HEIGHT, &config.clone().with_num_threads(1))
            .expect("single-threaded lossy encode failed");
        let threaded = encode_image(&input, WIDTH, HEIGHT, &config.with_num_threads(4))
            .expect("multi-threaded lossy encode failed");

        assert_eq!(single, threaded);
    }

    #[test]
    fn rgb8_lossless() {
        ok(encode_image(&rgb8(), W, H, &lossless()));
    }

    #[test]
    fn rgb8_lossless_patches_fall_back_when_rate_is_worse() {
        const PW: usize = 64;
        const PH: usize = 64;
        let mut state = 0x1234_5678u32;
        let mut pixels = vec![0u8; PW * PH * 3];
        for sample in &mut pixels {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *sample = (state >> 24) as u8;
        }
        for y in 0..16 {
            for x in 0..48 {
                let pixel = (y * PW + x) * 3;
                for sample in &mut pixels[pixel..pixel + 3] {
                    *sample = 0;
                }
            }
        }

        let plain = encode_image(&pixels, PW, PH, &lossless()).unwrap();
        let checked = encode_image(&pixels, PW, PH, &lossless().with_patches(true)).unwrap();
        assert_eq!(checked, plain, "a losing patch candidate must be discarded");
    }

    /// A 4-pixel red checkerboard under a slow brightness drift.
    fn checkerboard_rgb(size: usize) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(size * size * 3);
        for y in 0..size {
            for x in 0..size {
                let lit = (x / 4 + y / 4) % 2 == 1;
                let drift = (x * 24 / size + y * 12 / size) as u8;
                pixels.extend_from_slice(&if lit {
                    [210 - drift, 8, 6]
                } else {
                    [40 - drift.min(40), 0, 0]
                });
            }
        }
        pixels
    }

    fn learned_rate_lossy(distance: f32) -> EncodeConfig {
        EncodeConfig::default()
            .with_distance(distance)
            .with_speed(Speed::Slow)
            .with_patches(false)
            .with_ink_layer(false)
            .with_vector_layers(false)
            .with_learned_rate(true)
    }

    #[test]
    fn learned_rate_encodes_images_smaller_than_a_region() {
        for (size, distance) in [(8usize, 1.0f32), (40, 3.0), (63, 1.0), (100, 3.0)] {
            let pixels = checkerboard_rgb(size);
            let bytes = encode_image(&pixels, size, size, &learned_rate_lossy(distance))
                .expect("encode failed");
            assert!(!bytes.is_empty(), "{size} at d={distance}");
        }
    }

    #[test]
    fn learned_rate_prices_every_transform_of_a_small_image() {
        // Nine 64x64 positions: too few for a table by count, enough by
        // the blocks they cover. Left on the fixed model, the 64x64
        // transform undercuts the learned ones and takes the image.
        const SIZE: usize = 192;
        let pixels = checkerboard_rgb(SIZE);
        let learned = learned_rate_lossy(1.0).with_num_threads(1);
        let fixed = learned.clone().with_learned_rate(false);
        let learned = encode_image(&pixels, SIZE, SIZE, &learned).unwrap();
        let fixed = encode_image(&pixels, SIZE, SIZE, &fixed).unwrap();
        // The bug this guards took 2.6x the fixed size; a shared-DC saving
        // shrinks both sides equally, so the bound must not sit at the ratio.
        assert!(
            learned.len() < fixed.len() * 2,
            "{} vs {}",
            learned.len(),
            fixed.len()
        );
    }

    // --- 16-bit RGBA ---

    #[test]
    fn rgba16_lossy() {
        ok(encode_image_with_alpha_16bit(&rgba16(), W, H, &lossy()));
    }

    #[test]
    fn rgba16_lossless() {
        ok(encode_image_with_alpha_16bit(&rgba16(), W, H, &lossless()));
    }

    // --- float RGB ---

    #[test]
    fn rgb_f32_lossy() {
        ok(encode_image_f32(&rgb_f32(), W, H, &lossy()));
    }

    // --- grayscale u8 ---

    #[test]
    fn gray8_lossy() {
        ok(encode_image_gray(&gray8(), W, H, &lossy()));
    }

    #[test]
    fn gray_alpha8_lossless() {
        ok(encode_image_gray_alpha(&gray_alpha8(), W, H, &lossless()));
    }

    // --- error paths ---

    #[test]
    fn empty_width_rejected() {
        assert!(matches!(
            encode_image(&[], 0, H, &lossy()),
            Err(EncodeError::EmptyImage)
        ));
    }

    #[test]
    fn wrong_buffer_size_rejected() {
        let short = vec![0u8; W * H]; // too short for RGB
        assert!(matches!(
            encode_image(&short, W, H, &lossy()),
            Err(EncodeError::InputSizeMismatch { .. })
        ));
    }

    #[test]
    fn invalid_distance_rejected() {
        assert!(matches!(
            encode_image(&rgb8(), W, H, &EncodeConfig::default().with_distance(-1.0)),
            Err(EncodeError::InvalidDistance(_))
        ));
    }

    // --- 1x1 edge cases ---

    #[test]
    fn one_by_one_rgb8() {
        ok(encode_image(&[128u8, 64, 32], 1, 1, &lossy()));
    }

    #[test]
    fn one_by_one_rgba8_lossless() {
        ok(encode_image_with_alpha(
            &[128u8, 64, 32, 255],
            1,
            1,
            &lossless(),
        ));
    }

    /// Flat discs of three inks on a transparent ground, hard-edged.
    fn flat_rgba_fixture(w: usize, h: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; w * h * 4];
        let discs = [
            (40.0, 40.0, 30.0, [200u8, 30, 30]),
            (90.0, 70.0, 28.0, [20, 120, 220]),
            (60.0, 100.0, 20.0, [250, 210, 40]),
        ];
        for y in 0..h {
            for x in 0..w {
                for &(cx, cy, r, ink) in &discs {
                    let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                    if dx * dx + dy * dy <= r * r {
                        rgba[(y * w + x) * 4..][..4]
                            .copy_from_slice(&[ink[0], ink[1], ink[2], 255]);
                    }
                }
            }
        }
        rgba
    }

    #[test]
    fn spatial_price_accounts_for_extended_jxlc() {
        let limit = u32::MAX as usize - 8;
        assert_eq!(container_saving(limit - 12, 12), 12);
        assert_eq!(container_saving(limit - 12, 13), 21);
        assert_eq!(container_saving(limit, 1), 9);
        assert_eq!(container_saving(limit + 1, 1), 1);
        assert_eq!(container_saving(limit, 0), 0);
    }

    #[test]
    fn spatial_price_ignores_probes_and_replaces_a_grain_trial() {
        let price = crate::encoding_context::SpatialPrice::default();
        price.record(600);
        assert_eq!(price.saved(), 0);
        price.activate();
        price.record(34);
        assert_eq!(price.saved(), 34);
        price.record(0);
        assert_eq!(price.saved(), 0);
    }

    #[test]
    fn rgba_mix_palette_arm_takes_flat_art_and_keeps_its_gates() {
        let (w, h) = (128, 128);
        let rgba = flat_rgba_fixture(w, h);
        let medium = EncodeConfig::default()
            .with_distance(1.0)
            .with_speed(Speed::Medium);
        let lossy = encode_lossy_u8_alpha::<4>(&rgba, w, h, &medium).unwrap();
        let arm = rgba_mix_palette_arm(&rgba, w, h, &medium, lossy.len())
            .unwrap()
            .expect("flat RGBA art takes the palette arm");
        assert!(arm.len() <= lossy.len(), "{} > {}", arm.len(), lossy.len());
        assert_eq!(encode_image_with_alpha(&rgba, w, h, &medium).unwrap(), arm);
        // Below Medium the arm does not run.
        let fast = medium.clone().with_speed(Speed::Fast);
        assert!(
            rgba_mix_palette_arm(&rgba, w, h, &fast, usize::MAX)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn widened_16bit_input_codes_through_the_8bit_entry() {
        let (w, h) = (128, 128);
        let rgba = flat_rgba_fixture(w, h);
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let widen = |v: &[u8]| v.iter().map(|&v| u16::from(v) * 257).collect::<Vec<u16>>();
        let config = EncodeConfig::default()
            .with_distance(1.0)
            .with_speed(Speed::Medium);
        assert_eq!(
            encode_image_16bit(&widen(&rgb), w, h, &config).unwrap(),
            encode_image(&rgb, w, h, &config).unwrap()
        );
        let gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
        assert_eq!(
            encode_image_gray_16bit(&widen(&gray), w, h, &config).unwrap(),
            encode_image_gray(&gray, w, h, &config).unwrap()
        );
        // Widened RGBA flat art takes the 8-bit palette arm's file.
        let lossy = encode_lossy_u8_alpha::<4>(&rgba, w, h, &config).unwrap();
        let arm = rgba_mix_palette_arm(&rgba, w, h, &config, usize::MAX)
            .unwrap()
            .unwrap();
        assert!(arm.len() <= lossy.len());
        assert_eq!(
            encode_image_with_alpha_16bit(&widen(&rgba), w, h, &config).unwrap(),
            arm
        );
        // Real 16-bit data and lossless requests keep the 16-bit path.
        let mut deep = widen(&rgb);
        deep[0] += 1;
        assert!(eight_bit_samples(&deep, &config).is_none());
        assert!(eight_bit_samples(&widen(&rgb), &config.clone().with_lossless(true)).is_none());
    }
}

#[cfg(test)]
mod lossy_alpha_tests {
    use super::*;
    use crate::util::fast_hypot;

    const W: usize = 160;
    const H: usize = 136;

    fn rgba(alpha: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        (0..W * H)
            .flat_map(|i| {
                let (x, y) = (i % W, i / W);
                [(x * 255 / W) as u8, (y * 255 / H) as u8, 96, alpha(x, y)]
            })
            .collect()
    }

    fn disc_radius(x: usize, y: usize) -> f32 {
        fast_hypot(x as f32 - W as f32 / 2.0, y as f32 - H as f32 / 2.0) / H as f32
    }

    fn soft(x: usize, y: usize) -> u8 {
        (255.0 * ((0.45 - disc_radius(x, y)) / 0.25).clamp(0.0, 1.0)).round() as u8
    }

    fn hard(x: usize, y: usize) -> u8 {
        if disc_radius(x, y) < 0.4 { 255 } else { 0 }
    }

    fn encode(pixels: &[u8], config: &EncodeConfig) -> Vec<u8> {
        encode_image_with_alpha(pixels, W, H, config).unwrap()
    }

    fn fast() -> EncodeConfig {
        EncodeConfig::default()
            .with_distance(1.5)
            .with_num_threads(1)
    }

    #[test]
    fn solid_alpha_is_coded_as_before() {
        for value in [255, 77, 0] {
            let pixels = rgba(|_, _| value);
            assert_eq!(
                encode(&pixels, &fast()),
                encode(&pixels, &fast().with_alpha_distance(0.0)),
                "constant alpha {value}"
            );
        }
    }

    #[test]
    fn lossy_alpha_never_grows_the_file() {
        let noisy = |x: usize, y: usize| {
            let h = (x * 7919 + y * 104_729) % 251;
            if h < 5 { 200 + h as u8 } else { 255 }
        };
        for alpha in [hard as fn(usize, usize) -> u8, noisy] {
            let pixels = rgba(alpha);
            assert!(
                encode(&pixels, &fast()).len()
                    <= encode(&pixels, &fast().with_alpha_distance(0.0)).len()
            );
        }
    }

    #[test]
    fn alpha_distance_follows_the_frame_by_default() {
        let pixels = rgba(soft);
        assert_eq!(
            encode(&pixels, &fast()),
            encode(&pixels, &fast().with_alpha_distance(1.5))
        );
        let lossless = encode(&pixels, &fast().with_alpha_distance(0.0));
        for odd in [f32::NAN, -1.0] {
            assert_eq!(encode(&pixels, &fast().with_alpha_distance(odd)), lossless);
        }
        assert!(encode(&pixels, &fast().with_alpha_distance(4.0)).len() < lossless.len());
    }

    #[test]
    fn illustration_requires_forced_ycbcr_with_exact_alpha() {
        let (w, h) = (37, 29);
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| [i as u8, (i / w) as u8, 90, (i * 13) as u8])
            .collect();
        let differs = |mut config: EncodeConfig| {
            let encode = |cfg: &EncodeConfig| encode_image_with_alpha(&pixels, w, h, cfg).unwrap();
            let original = encode(&config);
            config.modular_illustration = true;
            original != encode(&config)
        };
        let config = EncodeConfig::default()
            .with_num_threads(1)
            .with_speed(Speed::Medium)
            .with_distance(0.5)
            .with_alpha_distance(0.0)
            .with_coding_transform(crate::CodingTransform::YCbCr);
        assert!(!differs(config.clone()));
        let forced = config.with_lossy_modular(LossyModular::Force);
        assert!(differs(forced.clone()));
        assert!(!differs(forced.clone().with_alpha_distance(1.0)));
        assert!(!differs(
            forced.with_coding_transform(crate::CodingTransform::Rgb)
        ));
    }

    #[test]
    fn progressive_lossless_of_a_tiny_image_has_no_squeeze() {
        // 8 px a side leaves no Squeeze step, and a Squeeze transform that
        // lists none makes a decoder apply its default pyramid: such files
        // used to decode to other pixels. They code as the plain frame.
        let pixels: Vec<u8> = (0..8 * 8 * 3).map(|i| (i * 89 % 251) as u8).collect();
        let lossless = EncodeConfig::default()
            .with_speed(Speed::Medium)
            .with_lossless(true);
        let plain = encode_image(&pixels, 8, 8, &lossless).unwrap();
        let progressive = encode_image(&pixels, 8, 8, &lossless.with_progressive(true)).unwrap();
        assert_eq!(plain, progressive);
    }

    #[test]
    fn reordered_twin_replaces_only_the_file_the_races_chose() {
        let medium = EncodeConfig::default()
            .with_speed(Speed::Medium)
            .with_distance(1.0);
        let run = |config: &EncodeConfig, chosen: &[u8]| {
            swap_reordered(config, |held| {
                if let Some(twins) = &held.reorder_twins {
                    twins.lock().unwrap().push((vec![1, 2, 3], vec![4, 5]));
                }
                Ok(chosen.to_vec())
            })
            .unwrap()
        };
        assert_eq!(run(&medium, &[1, 2, 3]), vec![4, 5]);
        assert_eq!(run(&medium, &[1, 2]), vec![1, 2]);
        // Faster tiers and lossless requests hold nothing back.
        assert_eq!(
            run(&medium.clone().with_speed(Speed::Fast), &[1, 2, 3]),
            vec![1, 2, 3]
        );
        assert_eq!(run(&medium.with_lossless(true), &[1, 2, 3]), vec![1, 2, 3]);
    }

    #[test]
    fn shallow_motion_requires_forced_medium_xyb() {
        let differs = |cfg: &EncodeConfig, w, h| {
            let pixels: Vec<u8> = (0..w * h)
                .flat_map(|i| [i as u8, (i / w) as u8, (i * 13) as u8])
                .collect();
            let mut trial = cfg.clone();
            trial.modular_motion = true;
            encode_image(&pixels, w, h, cfg).unwrap()
                != encode_image(&pixels, w, h, &trial).unwrap()
        };
        let cfg = EncodeConfig::default()
            .with_distance(1.2)
            .with_num_threads(1)
            .with_speed(Speed::Medium);
        assert!(!differs(&cfg, 129, 97));
        let cfg = cfg.with_lossy_modular(LossyModular::Force);
        assert!(differs(&cfg, 129, 97));
        assert!(differs(&cfg, 97, 129));
        assert!(!differs(&cfg, 129, 63));
        assert!(!differs(&cfg.clone().with_speed(Speed::Fast), 129, 97));
        let cfg = cfg.with_coding_transform(crate::CodingTransform::YCbCr);
        assert!(!differs(&cfg, 129, 97));
    }

    #[test]
    fn vertical_first_requires_forced_xyb_modular() {
        let (w, h) = (37, 29);
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let v = (i * 13 + i / w * 29) as u8;
                [v, v, v]
            })
            .collect();
        let config = EncodeConfig::default()
            .with_distance(3.0)
            .with_num_threads(1);
        let encode = |config: &EncodeConfig| encode_image(&pixels, w, h, config).unwrap();
        assert_eq!(
            encode(&config),
            encode(&config.clone().with_modular_vertical_first(true)),
        );
        let config = config.with_lossy_modular(LossyModular::Force);
        assert_ne!(
            encode(&config),
            encode(&config.clone().with_modular_vertical_first(true)),
        );
        let config = config.with_coding_transform(crate::CodingTransform::Rgb);
        assert_eq!(
            encode(&config),
            encode(&config.clone().with_modular_vertical_first(true)),
        );
    }
}

#[cfg(test)]
mod gray_input_tests {
    use super::*;
    use crate::gray_scan::is_gray;

    /// The configuration the RGB entry points hand the lossless core.
    fn core_config(config: &EncodeConfig, bps: BitsPerSample) -> EncodeConfigImpl {
        EncodeConfigImpl::with_distance(config.distance)
            .with_lossless(true)
            .with_bits_per_sample(bps)
            .with_patches(config.patches_in(true))
            .with_orientation(config.orientation)
            .with_color_encoding(config.color_encoding)
            .with_intensity_target(config.intensity_target)
            .with_speed(config.speed)
            .with_decoding_speed(config.decoding_speed)
            .with_upsampling(config.upsampling)
            .with_num_threads(config.num_threads)
    }

    /// A lossy gray image with alpha takes the layer arms of an RGBA one: a
    /// flat cut-out codes far below its plain frame.
    #[test]
    fn lossy_gray_alpha_flat_art_takes_the_layer_arms() {
        let (width, height) = (256usize, 256usize);
        let gray_alpha: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = ((i % width) as f32 - 128.0, (i / width) as f32 - 128.0);
                let radius = (x * x + y * y).sqrt();
                // A flat disc with a flat ring, anti-aliased against nothing.
                let cover = (100.0 - radius + 0.5).clamp(0.0, 1.0);
                let value = if radius < 60.0 { 60 } else { 190 };
                [value, (255.0 * cover).round() as u8]
            })
            .collect();
        let config = EncodeConfig::default()
            .with_distance(1.0)
            .with_speed(Speed::Slow)
            .with_num_threads(1);
        let mut plain = config.clone();
        plain.vector_layers = false;
        plain.ink_layer = false;
        let layered = encode_image_gray_alpha(&gray_alpha, width, height, &config).unwrap();
        let plain = encode_image_gray_alpha(&gray_alpha, width, height, &plain).unwrap();
        assert!(
            layered.len() * 10 < plain.len() * 9,
            "{} against {} plain",
            layered.len(),
            plain.len()
        );
    }

    /// Lossy RGB input that repeats one gray plane is the gray image's file;
    /// one pixel of color keeps it RGB.
    #[test]
    fn lossy_gray_rgb_input_codes_as_the_gray_image() {
        let (width, height) = (96usize, 64usize);
        let gray: Vec<u8> = (0..width * height)
            .map(|i| ((i % width * 2 + i / width * 3) ^ (i / 7)) as u8)
            .collect();
        let mut rgb: Vec<u8> = gray.iter().flat_map(|&v| [v; 3]).collect();
        for speed in [Speed::Fast, Speed::Medium] {
            let config = EncodeConfig::default()
                .with_distance(1.5)
                .with_speed(speed)
                .with_num_threads(1);
            let as_gray = encode_image_gray(&gray, width, height, &config).unwrap();
            assert_eq!(encode_image(&rgb, width, height, &config).unwrap(), as_gray);
            rgb[5] ^= 0x40;
            assert_ne!(encode_image(&rgb, width, height, &config).unwrap(), as_gray);
            rgb[5] ^= 0x40;
        }
    }

    /// A lossy gray image takes the layer arms of an RGB one: flat art codes
    /// far below its plain VarDCT frame.
    #[test]
    fn lossy_gray_flat_art_takes_the_layer_arms() {
        let (width, height) = (256usize, 256usize);
        let gray: Vec<u8> = (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32 - 128.0, (i / width) as f32 - 120.0);
                // An anti-aliased disc over a flat ground, and a flat bar.
                let cover = (70.0 - (x * x + y * y).sqrt() + 0.5).clamp(0.0, 1.0);
                if i / width >= 224 {
                    120
                } else {
                    (200.0 - 160.0 * cover).round() as u8
                }
            })
            .collect();
        let config = EncodeConfig::default()
            .with_distance(1.0)
            .with_speed(Speed::Slow)
            .with_num_threads(1);
        let mut plain = config.clone();
        plain.vector_layers = false;
        plain.ink_layer = false;
        plain.crop_frames = false;
        let layered = encode_image_gray(&gray, width, height, &config).unwrap();
        let plain = encode_image_gray(&gray, width, height, &plain).unwrap();
        assert!(
            layered.len() * 10 < plain.len() * 9,
            "{} against {} plain",
            layered.len(),
            plain.len()
        );
    }

    /// RGB and RGBA input that the scan finds gray codes, sample depth by
    /// sample depth, as the very file of the Gray entry points.
    #[test]
    fn gray_rgb_input_codes_as_the_gray_image() {
        let (width, height) = (160usize, 96usize);
        let at = |i: usize| (i % width, i / width);
        let gray: Vec<u8> = (0..width * height)
            .map(at)
            .map(|(x, y)| ((x * 3 + y * 5) ^ (x * y / 7)) as u8)
            .collect();
        let alpha = |i: usize| (at(i).0 * 255 / (width - 1)) as u8;
        let rgb: Vec<u8> = gray.iter().flat_map(|&v| [v; 3]).collect();
        let pairs = gray.iter().enumerate();
        let rgba: Vec<u8> = pairs
            .clone()
            .flat_map(|(i, &v)| [v, v, v, alpha(i)])
            .collect();
        let gray_alpha: Vec<u8> = pairs.flat_map(|(i, &v)| [v, alpha(i)]).collect();
        let deep: Vec<u16> = gray.iter().map(|&v| u16::from(v) * 251 + 3).collect();
        let deep_rgb: Vec<u16> = deep.iter().flat_map(|&v| [v; 3]).collect();
        assert!(is_gray(&rgb, width, 3) && is_gray(&rgba, width, 4));
        assert!(is_gray(&deep_rgb, width, 3));
        for speed in [Speed::Fastest, Speed::Fast] {
            let config = EncodeConfig::default()
                .with_lossless(true)
                .with_speed(speed)
                .with_num_threads(1);
            let core = core_config(&config, BitsPerSample::Eight);
            assert!(gray_image_fits(&core));
            assert_eq!(
                encode_gray_input(&rgb, width, height, false, 8, &core).unwrap(),
                encode_image_gray(&gray, width, height, &config).unwrap()
            );
            assert_eq!(
                encode_gray_input(&rgba, width, height, true, 8, &core).unwrap(),
                encode_image_gray_alpha(&gray_alpha, width, height, &config).unwrap()
            );
            let core = core_config(&config, BitsPerSample::Sixteen);
            assert_eq!(
                encode_gray_input(&deep_rgb, width, height, false, 16, &core).unwrap(),
                encode_image_gray_16bit(&deep, width, height, &config).unwrap()
            );
            // The entry points route there.
            assert_eq!(
                encode_image(&rgb, width, height, &config).unwrap(),
                encode_image_gray(&gray, width, height, &config).unwrap()
            );
            assert_eq!(
                encode_image_with_alpha(&rgba, width, height, &config).unwrap(),
                encode_image_gray_alpha(&gray_alpha, width, height, &config).unwrap()
            );
            assert_eq!(
                encode_image_16bit(&deep_rgb, width, height, &config).unwrap(),
                encode_image_gray_16bit(&deep, width, height, &config).unwrap()
            );
            // One colored sample keeps the image RGB.
            let mut tinted = rgb.clone();
            tinted[3 * (width * height / 2) + 1] ^= 1;
            let tinted = encode_image(&tinted, width, height, &config).unwrap();
            assert_ne!(
                tinted[..16],
                encode_image(&rgb, width, height, &config).unwrap()[..16]
            );
        }
    }

    /// A Gray declaration would drop what these configurations carry.
    #[test]
    fn gray_declaration_keeps_to_plain_rgb_images() {
        let plain = EncodeConfigImpl::with_distance(1.0).with_lossless(true);
        assert!(gray_image_fits(&plain));
        assert!(!gray_image_fits(&plain.clone().with_grayscale(true)));
        assert!(!gray_image_fits(&plain.clone().with_black(true)));
        assert!(!gray_image_fits(&plain.clone().with_progressive(true)));
        assert!(!gray_image_fits(
            &plain.clone().with_icc_profile(Some(vec![0; 128]))
        ));
    }

    /// Groups whose levels leave gaps code their ranks at the tier of the
    /// fixed trees: two 256-px groups on combs of every fifth level, one
    /// two levels off the other, against the page of the ranks.
    #[test]
    fn gray_groups_on_combs_code_like_their_ranks() {
        let (width, height) = (512usize, 256usize);
        let rank = |i: usize| {
            let (x, y) = (i % width, i / width);
            (((x + 2 * y) / 7 + (x * 31 + y * 17) % 4) % 40) as u8
        };
        let ranks: Vec<u8> = (0..width * height).map(rank).collect();
        let comb: Vec<u8> = (0..width * height)
            .map(|i| rank(i) * 5 + 2 * ((i % width / 256) as u8) + 10)
            .collect();
        let config = EncodeConfig::default()
            .with_lossless(true)
            .with_speed(Speed::Fastest)
            .with_num_threads(1);
        let ranks = encode_image_gray(&ranks, width, height, &config).unwrap();
        let comb = encode_image_gray(&comb, width, height, &config).unwrap();
        assert!(
            comb.len() * 100 <= ranks.len() * 102,
            "comb {} ranks {}",
            comb.len(),
            ranks.len()
        );
    }

    /// A gray page of repeated glyphs takes the patch dictionary an RGB one
    /// of the same pixels takes.
    #[test]
    fn gray_page_of_repeated_glyphs_codes_with_patches() {
        let (width, height) = (480usize, 360usize);
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as usize
        };
        const GLYPH: usize = 11;
        let glyphs: Vec<[[u8; GLYPH]; GLYPH]> = (0..12)
            .map(|_| [(); GLYPH].map(|()| [(); GLYPH].map(|()| (next() % 200) as u8)))
            .collect();
        let mut page = vec![255u8; width * height];
        // A 16-px grid, each cell with one glyph at a random offset.
        for cell_y in 0..height / 16 {
            for cell_x in 0..width / 16 {
                let glyph = &glyphs[next() % glyphs.len()];
                let (x0, y0) = (cell_x * 16 + 1 + next() % 3, cell_y * 16 + 1 + next() % 3);
                for (row, samples) in glyph.iter().enumerate() {
                    page[(y0 + row) * width + x0..][..GLYPH].copy_from_slice(samples);
                }
            }
        }
        let config = |patches: bool| {
            EncodeConfig::default()
                .with_lossless(true)
                .with_speed(Speed::Slow)
                .with_num_threads(1)
                .with_patches(patches)
        };
        let plain = encode_image_gray(&page, width, height, &config(false)).unwrap();
        let patched = encode_image_gray(&page, width, height, &config(true)).unwrap();
        assert!(
            patched.len() * 10 < plain.len() * 9,
            "patched {} plain {}",
            patched.len(),
            plain.len()
        );
    }
}
