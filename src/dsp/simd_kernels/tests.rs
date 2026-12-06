// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

#[cfg(test)]
use super::*;
#[cfg(test)]
use fearless_simd::Level;
#[cfg(test)]
use std::vec;
#[cfg(test)]
use std::vec::Vec;

#[cfg(test)]
fn synth(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32 / 16_777_216.0) - 0.5
        })
        .collect()
}

#[test]
fn dot_product_scalar_and_simd_match_f64_reference_across_tails() {
    let level = Level::fallback();
    let best = crate::dsp::backend::SimdBackend::detect_or_baseline().level();
    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 64, 257] {
        let a = synth(n, 0x101 + n as u32);
        let b = synth(n, 0x202 + n as u32);
        let ref_f64: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let s = dot_product_scalar(&a, &b);
        let f = dot_product_simd(level, &a, &b);
        let v = dot_product_simd(best, &a, &b);
        assert!((s as f64 - ref_f64).abs() < 1e-5, "scalar n={n}");
        assert!((f as f64 - ref_f64).abs() < 1e-5, "fallback n={n}");
        assert!((v as f64 - ref_f64).abs() < 1e-5, "simd n={n}");
    }
}

#[test]
fn cmac_fdl_range_matches_naive_across_wrap_widths_and_strips() {
    let best = crate::dsp::backend::SimdBackend::detect_or_baseline().level();
    let cases = [
        (8usize, 33usize, 3usize, 0usize, 8usize),
        (8, 33, 1, 2, 7),
        (70, 33, 17, 0, 70),
        (12, 513, 4, 3, 10),
        (6, 601, 2, 1, 6),
    ];
    for (p_total, bins, ring_start, start_p, end_p) in cases {
        let total = p_total * bins;
        let fdl_re = synth(total, 11);
        let fdl_im = synth(total, 22);
        let ir_re = synth(total, 33);
        let ir_im = synth(total, 44);

        let mut ref_re = vec![0.0f64; bins];
        let mut ref_im = vec![0.0f64; bins];
        let mut ring_idx = ring_start % p_total;
        for p in start_p..end_p {
            for k in 0..bins {
                let xr = fdl_re[ring_idx * bins + k] as f64;
                let xi = fdl_im[ring_idx * bins + k] as f64;
                let hr = ir_re[p * bins + k] as f64;
                let hi = ir_im[p * bins + k] as f64;
                ref_re[k] += xr * hr - xi * hi;
                ref_im[k] += xr * hi + xi * hr;
            }
            ring_idx = if ring_idx == 0 {
                p_total - 1
            } else {
                ring_idx - 1
            };
        }

        let (mut s_re, mut s_im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
        cmac_fdl_range_scalar(
            &mut s_re, &mut s_im, &fdl_re, &fdl_im, &ir_re, &ir_im, p_total, bins, ring_start,
            start_p, end_p,
        );
        let (mut v_re, mut v_im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
        cmac_fdl_range_simd(
            best, &mut v_re, &mut v_im, &fdl_re, &fdl_im, &ir_re, &ir_im, p_total, bins,
            ring_start, start_p, end_p,
        );

        for k in 0..bins {
            assert!(
                (s_re[k] as f64 - ref_re[k]).abs() < 1e-4
                    && (s_im[k] as f64 - ref_im[k]).abs() < 1e-4,
                "scalar mismatch bins={bins} P={p_total} k={k}"
            );
            assert!(
                (v_re[k] as f64 - ref_re[k]).abs() < 1e-4
                    && (v_im[k] as f64 - ref_im[k]).abs() < 1e-4,
                "simd mismatch bins={bins} P={p_total} k={k}"
            );
        }
    }
}
