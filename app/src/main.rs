#![forbid(unsafe_code)]

use jixel::{CodingTransform, ColorEncoding, DecodingSpeed, EncodeConfig, Speed};
use std::num::NonZero;
use std::path::Path;
use std::thread::available_parallelism;

/// Bits per pixel to aim for.
const TARGET_BPP: f64 = 0.8;
/// Stop once the size is this close to the target (relative).
const TOLERANCE: f64 = 0.03;
/// Upper bound on encodes; the search normally ends in 2-4.
const MAX_ENCODES: usize = 6;
const MIN_DISTANCE: f64 = 0.05;
const MAX_DISTANCE: f64 = 25.0;
/// Assumed slope of log(bpp) over log(distance) until two points are measured.
const FIRST_SLOPE: f64 = -0.8;

fn main() {
    let output = "encoded_lossless.jxl";
    let image = image::open(Path::new(
        "./assets/cropped_nebula.jpg",
    ))
    .unwrap();
    let rgb_img = image.to_rgb8();
    let width = image.width() as usize;
    let height = image.height() as usize;
    let pixels = (width * height) as f64;
    let encode = |distance: f64| {
        let cfg = EncodeConfig::default()
            .with_lossless(false)
            .with_distance(distance as f32)
            .with_speed(Speed::ExtraSlow)
            .with_progressive(false)
            .with_decoding_speed(DecodingSpeed::Slow)
            .with_upsampling(false)
            .with_patches(true)
            .with_color_encoding(ColorEncoding::srgb())
            .with_coding_transform(CodingTransform::Xyb)
            .with_num_threads(
                available_parallelism()
                    .unwrap_or(NonZero::new(1).unwrap())
                    .get(),
            )
            .with_ink_layer(true)
            .with_vector_layers(true)
            .with_splines(true)
            .with_dots(true);
        jixel::encode_image(&rgb_img, width, height, &cfg).unwrap()
    };

    // Size falls roughly as a power of the distance, so the search is a
    // secant step on log(bpp) against log(distance).
    let target = TARGET_BPP.ln();
    let mut distance = 1.64f64;
    // Last two measured points as (ln distance, ln bpp).
    let mut prev: Option<(f64, f64)> = None;
    let mut best: Option<(f64, Vec<u8>)> = None;
    for step in 0..MAX_ENCODES {
        let bytes = encode(distance);
        let bpp = bytes.len() as f64 * 8.0 / pixels;
        let miss = (bpp / TARGET_BPP - 1.0).abs();
        println!("encode {}: distance {distance:.3} -> {bpp:.4} bpp", step + 1);
        if best.as_ref().is_none_or(|(m, _)| miss < *m) {
            best = Some((miss, bytes));
        }
        if miss <= TOLERANCE {
            break;
        }
        let here = (distance.ln(), bpp.ln());
        let slope = match prev {
            Some((x, y)) if (here.0 - x).abs() > 1e-6 && (here.1 - y) / (here.0 - x) < -0.05 => {
                (here.1 - y) / (here.0 - x)
            }
            _ => FIRST_SLOPE,
        };
        let next = (here.0 + (target - here.1) / slope)
            .exp()
            .clamp(MIN_DISTANCE, MAX_DISTANCE);
        if (next - distance).abs() < 1e-4 {
            break;
        }
        prev = Some(here);
        distance = next;
    }
    let (_, bytes) = best.expect("at least one encode ran");
    println!(
        "kept {:.4} bpp ({:+.1} % from target {TARGET_BPP})",
        bytes.len() as f64 * 8.0 / pixels,
        (bytes.len() as f64 * 8.0 / pixels / TARGET_BPP - 1.0) * 100.0
    );
    std::fs::write(output, &bytes).expect("failed to write output");
}
