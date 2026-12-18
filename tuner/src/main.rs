//! `jixel-tuner` — a minimal encode-only CLI used by the offline parameter
//! optimizer in `parameters_fit/`.
//!
//! It loads an image, encodes it with jixel at a given butteraugli distance,
//! writes the `.jxl`, and prints one line of JSON describing the result:
//!
//! ```text
//! {"bytes":12345,"encode_ms":18.3,"width":768,"height":768,"pixels":589824,"bpp":0.1675}
//! ```
//!
//! Decoding and quality scoring (djxl + ssimulacra2) are done by the Python
//! harness; this binary stays trivial.
//!
//! Usage:
//! ```text
//! jixel-tuner <input-image> <output.jxl> --distance <d> [--threads <n>]
//! ```

use std::num::NonZeroUsize;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "usage: jixel-tuner <input-image> <output.jxl> --distance <d> [--threads <n>]\n\
         [--speed extraslow|slow|mediumslow|medium|fast|fastest|ultrafast] [--lossless]\n\
         [--decoding-speed slow|fast|fastest] [--near-lossless <k>] (lossless only)"
    );
    eprintln!("         [--splines] (experimental spline coding; requires --speed slow)");
    eprintln!(
        "         [--edge-splines] (experimental edge pairs; requires --speed slow, distance > 1)"
    );
    eprintln!("         [--dots] (experimental dot coding; requires --speed slow)");
    eprintln!("         [--patches | --no-patches] (override the speed preset)");
    eprintln!("         [--patch-epf] (experimental glyph-patch filter fit; MediumSlow or higher)");
    eprintln!(
        "         [--alpha] (encode the RGBA input with its alpha channel)
         [--gray] (encode the input as one 8-bit gray channel)"
    );
    eprintln!("         [--no-lossless-slow-region-policy] (compare both Slow RGB region encodes)");
    eprintln!(
        "         [--lossless-extraslow-region-policy] (enable fitted ExtraSlow RGB region selection)"
    );
    eprintln!("         [--encode-repeats <n>] (report the median encode time after a warmup)");
    eprintln!("         [--alpha-distance <d>] (lossy alpha distance; 0 = lossless)");
    eprintln!("         [--arbiter ssimulacra2|cvvdp]");
    eprintln!("         [--progressive-dc] (code the DC as a progressive DC frame)");
    eprintln!("         [--lossy-modular off|auto|force] (modular arm instead of VarDCT)");
    eprintln!("         [--modular-vertical-first] (use with --lossy-modular force in XYB)");
    eprintln!("         [--coding xyb|ycbcr|rgb] (coding transform of lossy frames)");
    eprintln!("         [--no-ink-layer] (no ink or vector layer stacks)");
    eprintln!(
        "         [--progressive-dc-levels <n>] (DC frame squeeze levels; implies --progressive-dc)"
    );
    eprintln!("         [--progressive-shifts <s0,s1,..>] (lossy VarDCT pass shifts, ending in 0)");
    eprintln!(
        "         [--group-order scanline|center-first|diagonals] (lossy VarDCT group order)"
    );
    std::process::exit(2);
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<String> = Vec::new();
    let mut distance: Option<f32> = None;
    let mut threads: usize = 1;
    let mut gray = false;
    let mut speed = jixel::Speed::Fast;
    let mut lossless = false;
    let mut lossless_slow_region_policy = None;
    let mut lossless_extraslow_region_policy = false;
    let mut near_lossless: u16 = 0;
    let mut splines = false;
    let mut edge_splines = false;
    let mut dots = false;
    let mut patches = None;
    let mut patch_epf = false;
    let mut keep_alpha = false;
    let mut alpha_distance: Option<f32> = None;
    let mut progressive_dc = false;
    let mut lossy_modular = jixel::LossyModular::Off;
    let mut modular_vertical_first = false;
    let mut coding = jixel::CodingTransform::Xyb;
    let mut ink_layer: Option<bool> = None;
    let mut progressive_dc_levels: Option<u32> = None;
    let mut progressive_shifts: Option<Vec<u32>> = None;
    let mut group_order = jixel::GroupOrder::Scanline;
    let mut decoding_speed = jixel::DecodingSpeed::Slow;
    let mut arbiter = jixel::Arbiter::Ssimulacra2;
    let mut encode_repeats = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--distance" | "-d" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                distance = Some(v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --distance: {v}");
                    std::process::exit(2);
                }));
                i += 2;
            }
            "--threads" | "-t" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                threads = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --threads: {v}");
                    std::process::exit(2);
                });
                i += 2;
            }
            "--encode-repeats" => {
                encode_repeats = Some(
                    args.get(i + 1)
                        .and_then(|value| value.parse::<NonZeroUsize>().ok())
                        .unwrap_or_else(|| usage()),
                );
                i += 2;
            }
            "--speed" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                speed = match v.as_str() {
                    "extraslow" => jixel::Speed::ExtraSlow,
                    "slow" => jixel::Speed::Slow,
                    "medium" => jixel::Speed::Medium,
                    "mediumslow" => jixel::Speed::MediumSlow,
                    "fast" => jixel::Speed::Fast,
                    "fastest" => jixel::Speed::Fastest,
                    "ultrafast" => jixel::Speed::UltraFast,
                    _ => {
                        eprintln!("invalid --speed: {v}");
                        std::process::exit(2);
                    }
                };
                i += 2;
            }
            "--arbiter" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                arbiter = match v.as_str() {
                    "ssimulacra2" => jixel::Arbiter::Ssimulacra2,
                    "cvvdp" => jixel::Arbiter::Cvvdp,
                    _ => {
                        eprintln!("invalid --arbiter: {v}");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--decoding-speed" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                decoding_speed = match v.as_str() {
                    "slow" => jixel::DecodingSpeed::Slow,
                    "fast" => jixel::DecodingSpeed::Fast,
                    "fastest" => jixel::DecodingSpeed::Fastest,
                    _ => {
                        eprintln!("invalid --decoding-speed: {v}");
                        std::process::exit(2);
                    }
                };
                i += 2;
            }
            "--splines" => {
                splines = true;
                i += 1;
            }
            "--edge-splines" => {
                edge_splines = true;
                i += 1;
            }
            "--dots" => {
                dots = true;
                i += 1;
            }
            "--alpha" => {
                keep_alpha = true;
                i += 1;
            }
            "--gray" => {
                gray = true;
                i += 1;
            }
            "--alpha-distance" => {
                alpha_distance = args.get(i + 1).and_then(|v| v.parse().ok());
                if alpha_distance.is_none() {
                    usage();
                }
                i += 2;
            }
            "--patches" | "--no-patches" => {
                patches = Some(args[i] == "--patches");
                i += 1;
            }
            "--patch-epf" => {
                patch_epf = true;
                i += 1;
            }
            "--lossless" => {
                lossless = true;
                i += 1;
            }
            "--lossless-slow-region-policy" | "--no-lossless-slow-region-policy" => {
                lossless_slow_region_policy = Some(args[i] == "--lossless-slow-region-policy");
                i += 1;
            }
            "--lossless-extraslow-region-policy" => {
                lossless_extraslow_region_policy = true;
                i += 1;
            }
            "--near-lossless" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                near_lossless = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --near-lossless: {v}");
                    std::process::exit(2)
                });
                i += 2;
            }
            "--progressive-dc" => {
                progressive_dc = true;
                i += 1;
            }
            "--no-ink-layer" => {
                ink_layer = Some(false);
                i += 1;
            }
            "--coding" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                coding = match v.as_str() {
                    "xyb" => jixel::CodingTransform::Xyb,
                    "ycbcr" => jixel::CodingTransform::YCbCr,
                    "rgb" => jixel::CodingTransform::Rgb,
                    _ => {
                        eprintln!("invalid --coding: {v}");
                        std::process::exit(2)
                    }
                };
                i += 2;
            }
            "--modular-vertical-first" => {
                modular_vertical_first = true;
                i += 1;
            }
            "--lossy-modular" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                lossy_modular = match v.as_str() {
                    "off" => jixel::LossyModular::Off,
                    "auto" => jixel::LossyModular::Auto,
                    "force" => jixel::LossyModular::Force,
                    _ => {
                        eprintln!("invalid --lossy-modular: {v}");
                        std::process::exit(2)
                    }
                };
                i += 2;
            }
            "--group-order" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                group_order = match v.as_str() {
                    "scanline" => jixel::GroupOrder::Scanline,
                    "center-first" => jixel::GroupOrder::CenterFirst,
                    "diagonals" => jixel::GroupOrder::Diagonals,
                    _ => {
                        eprintln!("invalid --group-order: {v}");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--progressive-shifts" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                progressive_shifts = Some(
                    v.split(',')
                        .map(|t| {
                            t.parse().unwrap_or_else(|_| {
                                eprintln!("invalid --progressive-shifts: {v}");
                                std::process::exit(2);
                            })
                        })
                        .collect(),
                );
                i += 2;
            }
            "--progressive-dc-levels" => {
                let v = args.get(i + 1).unwrap_or_else(|| usage());
                progressive_dc_levels = Some(v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --progressive-dc-levels: {v}");
                    std::process::exit(2);
                }));
                progressive_dc = true;
                i += 2;
            }
            "--color-recovery" => {
                eprintln!("--color-recovery is no longer supported");
                return ExitCode::FAILURE;
            }
            "-h" | "--help" => usage(),
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    if positional.len() != 2 {
        usage();
    }
    let input = &positional[0];
    let output = &positional[1];
    let distance = if lossless {
        // Ignored by the lossless path, but config validation wants it valid.
        distance.unwrap_or(1.0)
    } else {
        distance.unwrap_or_else(|| usage())
    };

    let image = match image::open(Path::new(input)) {
        Ok(img) => img,
        Err(e) => {
            eprintln!("failed to open {input}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let width = image.width() as usize;
    let height = image.height() as usize;
    let rgb = image.to_rgb8();
    let rgba = keep_alpha.then(|| image.to_rgba8());

    let cfg = jixel::EncodeConfig::default()
        .with_lossless(lossless)
        .with_lossless_extraslow_region_policy(lossless_extraslow_region_policy)
        .with_distance(distance)
        .with_num_threads(threads.max(1))
        .with_speed(speed)
        .with_arbiter(arbiter)
        .with_decoding_speed(decoding_speed)
        .with_near_lossless(near_lossless)
        .with_splines(splines)
        .with_edge_splines(edge_splines)
        .with_dots(dots)
        .with_patch_epf(patch_epf)
        .with_progressive_dc(progressive_dc)
        .with_lossy_modular(lossy_modular)
        .with_modular_vertical_first(modular_vertical_first)
        .with_coding_transform(coding);
    let cfg = match lossless_slow_region_policy {
        Some(enabled) => cfg.with_lossless_slow_region_policy(enabled),
        None => cfg,
    };
    let cfg = match ink_layer {
        Some(ink) => cfg.with_ink_layer(ink).with_vector_layers(ink),
        None => cfg,
    };
    let cfg = cfg.with_group_order(group_order);
    let cfg = match progressive_shifts {
        Some(shifts) => {
            let mut cfg = cfg;
            cfg.progressive_shifts = Some(shifts);
            cfg
        }
        None => cfg,
    };
    let cfg = match progressive_dc_levels {
        Some(levels) => cfg.with_progressive_dc_levels(levels),
        None => cfg,
    };
    let cfg = match alpha_distance {
        Some(d) => cfg.with_alpha_distance(d),
        None => cfg,
    };
    let cfg = if let Some(patches) = patches {
        cfg.with_patches(patches)
    } else {
        cfg
    };
    let encode = || match &rgba {
        _ if gray => jixel::encode_image_gray(image.to_luma8().as_raw(), width, height, &cfg),
        Some(rgba) => jixel::encode_image_with_alpha(rgba.as_raw(), width, height, &cfg),
        None => jixel::encode_image(rgb.as_raw(), width, height, &cfg),
    };
    let mut times = Vec::new();
    let mut data = Vec::new();
    let warmup = usize::from(encode_repeats.is_some());
    for repetition in 0..encode_repeats
        .map_or(1, NonZeroUsize::get)
        .saturating_add(warmup)
    {
        let start = Instant::now();
        match encode() {
            Ok(encoded) => data = encoded,
            Err(e) => {
                eprintln!("jixel encode failed: {e:?}");
                return ExitCode::FAILURE;
            }
        }
        if repetition >= warmup {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    times.sort_unstable_by(f64::total_cmp);
    let encode_ms = (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.0;

    if let Err(e) = std::fs::write(output, &data) {
        eprintln!("failed to write {output}: {e}");
        return ExitCode::FAILURE;
    }

    let bytes = data.len() as u64;
    let pixels = (width * height) as f64;
    let bpp = (bytes as f64 * 8.0) / pixels;
    // Single flat JSON line on stdout — easy for the Python harness to parse.
    println!(
        "{{\"bytes\":{bytes},\"encode_ms\":{encode_ms:.3},\"width\":{width},\
         \"height\":{height},\"pixels\":{},\"bpp\":{bpp:.6}}}",
        width * height
    );
    ExitCode::SUCCESS
}
