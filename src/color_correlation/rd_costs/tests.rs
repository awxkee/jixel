use crate::color_correlation::{CflRdCostFn, CflRdCostsFn};

fn backends() -> Vec<(CflRdCostsFn, CflRdCostFn)> {
    #[allow(unused_mut)]
    let mut out: Vec<(CflRdCostsFn, CflRdCostFn)> = vec![];
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        out.push((
            |m, s, f, r, i, w, l, b, c| unsafe {
                crate::neon::cfl_rd_costs_neon(m, s, f, r, i, w, l, b, c)
            },
            |m, s, f, w, l, b| unsafe { crate::neon::cfl_rd_cost_neon(m, s, f, w, l, b) },
        ));
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        out.push((
            |m, s, f, r, i, w, l, b, c| unsafe {
                crate::avx::cfl_rd_costs_avx2(m, s, f, r, i, w, l, b, c)
            },
            |m, s, f, w, l, b| unsafe { crate::avx::cfl_rd_cost_avx2(m, s, f, w, l, b) },
        ));
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        out.push((
            |m, s, f, r, i, w, l, b, c| unsafe {
                crate::sse::cfl_rd_costs_sse41(m, s, f, r, i, w, l, b, c)
            },
            |m, s, f, w, l, b| unsafe { crate::sse::cfl_rd_cost_sse41(m, s, f, w, l, b) },
        ));
    }
    #[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
    out.push((
        crate::wasm::cfl_rd_costs_wasm,
        crate::color_correlation::cfl_rd_cost_scalar,
    ));
    out
}

fn winner(costs: &[f32], rates: &[f32]) -> usize {
    let mut best = (f32::MAX, 0);
    for (i, (&cost, &rate)) in costs.iter().zip(rates).enumerate() {
        if cost + rate < best.0 {
            best = (cost + rate, i);
        }
    }
    best.1
}

#[test]
fn zero_vectors_keep_half_steps_in_every_lane() {
    use crate::color_correlation::cfl_rd_cost_scalar;

    let bias = crate::group::DequantBias::DEFAULT[0];
    // One nonzero residual makes the reduction exact for any vector width.
    // With zero lambda, test the exact transitions from zero to a unit
    // level and from a unit level to the general cost.
    for (batch, single) in backends() {
        for x in [0.5f32, 1.5]
            .into_iter()
            .flat_map(|v| [v.next_down(), v, v.next_up()])
        {
            for lane in 0..8 {
                let m = [0.0; 64];
                let mut s = [-0.0; 64];
                s[32 + lane] = if lane % 2 == 0 { x } else { -x };
                let expected = cfl_rd_cost_scalar(&m, &s, 0.0, 1.0, 0.0, bias);
                assert_eq!(single(&m, &s, 0.0, 1.0, 0.0, bias), expected);
                let mut costs = [0.0; 4];
                batch(&m, &s, &[0.0; 4], &[0.0; 4], 0, 1.0, 0.0, bias, &mut costs);
                assert_eq!(costs, [expected; 4]);
            }
        }
    }
}

#[test]
fn batching_and_bounds_keep_backend_bits_and_winners() {
    for (batch, single) in backends() {
        for len in [0, 1, 3, 4, 7, 8, 15, 63, 64, 65, 127, 129, 1025, 4095] {
            for pattern in 0..3 {
                let m: Vec<_> = (0..len + 1)
                    .map(|i| {
                        if pattern == 1 || (pattern == 2 && i % 17 < 13) {
                            0.0
                        } else {
                            (i as f32 % 37. - 18.) * 0.03125
                        }
                    })
                    .collect();
                let s: Vec<_> = (0..len + 1)
                    .map(|i| (i as f32 % 71. - 35.) * 0.09375)
                    .collect();
                let factors: [f32; 28] = std::array::from_fn(|i| (i as f32 - 14.) * 0.125);
                let rates: [f32; 28] = std::array::from_fn(|i| (i % 5) as f32 * 0.031);
                for bias in crate::group::DequantBias::channels(true) {
                    for (w, l) in [
                        (0.3, 0.03),
                        (1.0, 0.0),
                        (0.0, 0.03),
                        (-0.1, 0.03),
                        (0.3, -0.03),
                    ] {
                        let expected = factors.map(|f| single(&m[1..], &s[1..], f, w, l, bias));
                        for n in [0usize, 1, 3, 4, 5, 7, 19, 28] {
                            for first in [0, n.saturating_sub(1)] {
                                let mut actual = [f32::NAN; 28];
                                batch(
                                    &m[1..],
                                    &s[1..],
                                    &factors[..n],
                                    &rates[..n],
                                    first,
                                    w,
                                    l,
                                    bias,
                                    &mut actual[..n],
                                );
                                for i in 0..n {
                                    assert!(
                                        actual[i] == f32::INFINITY
                                            || actual[i].to_bits() == expected[i].to_bits(),
                                        "len={len}, pattern={pattern}, n={n}, first={first}, i={i}, actual={}, expected={}",
                                        actual[i],
                                        expected[i]
                                    );
                                }
                                assert_eq!(
                                    winner(&actual[..n], &rates[..n]),
                                    winner(&expected[..n], &rates[..n])
                                );
                                assert!(actual[n..].iter().all(|v| v.is_nan()));
                            }
                        }
                    }
                }
            }
        }
    }
}
