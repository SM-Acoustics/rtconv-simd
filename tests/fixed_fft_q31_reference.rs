// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Reference verification of the public Q1.31 / BFP-32 real FFT API (`dsp::fixed::fft_q31`)
//! against an exact `f64` DFT oracle, Parseval's identity, burst vs staged bit-exactness,
//! error contracts, extreme Q1.31 inputs, and Q1.31 conversion/rounding helpers.
#![cfg(rtconv_fft_q31)]

use rtconv_simd::dsp::fixed::fft_q31::{
    FixedQ31StagedFftState, MAX_FFT_Q31_SIZE, MIN_FFT_Q31_SIZE, Q31_SCALE_F32, Q31_SCALE_F64,
    Q31_SHIFT, f32_to_q31, f64_to_q31, fft_q31_rom_bytes, fft_q31_staged_steps,
    fft_q31_supports_size, irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch,
    irfft_q31_scratch_len_i32, q31_to_f32, q31_to_f64, rfft_q31_bfp_step_with_scratch,
    rfft_q31_bfp_with_scratch, rfft_q31_scratch_len_i32, round_even_sat_q31_from_i64, sat_q31_sym,
};
use rtconv_simd::{ConvError, FftSize};
use std::f64::consts::PI;

const SUPPORTED_SIZES: [FftSize; 6] = [
    FftSize::N64,
    FftSize::N128,
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
];

fn ref_dft_f64(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bins = n / 2 + 1;
    let mut re = vec![0.0f64; bins];
    let mut im = vec![0.0f64; bins];
    for k in 0..bins {
        let mut r = 0.0;
        let mut i = 0.0;
        for (t, &xt) in x.iter().enumerate() {
            let ang = 2.0 * PI * ((k * t) % n) as f64 / (n as f64);
            r += xt * ang.cos();
            i -= xt * ang.sin();
        }
        re[k] = r;
        im[k] = i;
    }
    (re, im)
}

fn snr_db(reference: &[f64], actual: &[f64]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        sig += r * r;
        let d = r - a;
        err += d * d;
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

fn pseudo_noise(n: usize, seed: &mut u64, amp: f64) -> Vec<i32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let f = ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            f64_to_q31(f * amp)
        })
        .collect()
}

#[test]
fn capability_queries_and_rom_size_contract() {
    assert_eq!(MIN_FFT_Q31_SIZE, 64);
    assert_eq!(MAX_FFT_Q31_SIZE, 2048);
    assert_eq!(Q31_SHIFT, 31);
    assert_eq!(Q31_SCALE_F32, 2_147_483_648.0);
    assert_eq!(Q31_SCALE_F64, 2_147_483_648.0);
    assert_eq!(fft_q31_rom_bytes(), 2_052);

    for &size in &FftSize::ALL {
        let supported = size.len() <= 2048;
        assert_eq!(fft_q31_supports_size(size), supported, "{size:?}");
        assert_eq!(fft_q31_staged_steps(size), size.log2() as usize);
        assert_eq!(rfft_q31_scratch_len_i32(size), size.len() + 2);
        assert_eq!(irfft_q31_scratch_len_i32(size), 2 * size.len() + 2);
    }

    // Re-exports in `dsp::fixed` resolve to identical items.
    assert_eq!(
        rtconv_simd::dsp::fixed::fft_q31_rom_bytes(),
        fft_q31_rom_bytes()
    );
    assert_eq!(rtconv_simd::dsp::fixed::MAX_FFT_Q31_SIZE, MAX_FFT_Q31_SIZE);
}

#[test]
fn oracle_snr_parseval_and_roundtrip_across_all_supported_sizes() {
    let mut seed = 0x51A7_900D_u64;
    let mut min_fwd_full = f64::INFINITY;
    let mut min_rt_full = f64::INFINITY;
    let mut min_fwd_quiet = f64::INFINITY;
    let mut min_rt_quiet = f64::INFINITY;

    for &size in &SUPPORTED_SIZES {
        let n = size.len();
        let bins = size.spectrum_bins();
        let mut spec_re = vec![0i32; bins];
        let mut spec_im = vec![0i32; bins];
        let mut out = vec![0i32; n];
        let mut sc_fwd = vec![0i32; rfft_q31_scratch_len_i32(size)];
        let mut sc_inv = vec![0i32; irfft_q31_scratch_len_i32(size)];

        // Full-scale noise (0 dBFS), quiet noise (-60 dBFS), and multi-tone sine.
        let noise_full = pseudo_noise(n, &mut seed, 0.9);
        let noise_quiet = pseudo_noise(n, &mut seed, 1e-3);
        let multitone: Vec<i32> = (0..n)
            .map(|t| {
                let s = 0.4 * (2.0 * PI * 3.0 * t as f64 / n as f64).sin()
                    + 0.3 * (2.0 * PI * 11.37 * t as f64 / n as f64).cos();
                f64_to_q31(s)
            })
            .collect();

        for (label, sig, is_quiet) in [
            ("noise_0dBFS", &noise_full, false),
            ("noise_-60dBFS", &noise_quiet, true),
            ("multitone", &multitone, false),
        ] {
            let exp = rfft_q31_bfp_with_scratch(size, sig, &mut spec_re, &mut spec_im, &mut sc_fwd)
                .unwrap();
            assert_eq!(spec_im[0], 0, "N={n} {label} DC imag must be 0");
            assert_eq!(spec_im[bins - 1], 0, "N={n} {label} Nyquist imag must be 0");

            let sig_f64: Vec<f64> = sig.iter().map(|&v| q31_to_f64(v)).collect();
            let (ref_re, ref_im) = ref_dft_f64(&sig_f64);
            let scale = 2.0f64.powi(exp);
            let got_re: Vec<f64> = spec_re.iter().map(|&v| q31_to_f64(v) * scale).collect();
            let got_im: Vec<f64> = spec_im.iter().map(|&v| q31_to_f64(v) * scale).collect();

            let mut ref_all = ref_re.clone();
            ref_all.extend_from_slice(&ref_im);
            let mut got_all = got_re.clone();
            got_all.extend_from_slice(&got_im);
            let fwd_snr = snr_db(&ref_all, &got_all);

            // Parseval: sum |x[n]|^2 == (1/N) * (|X[0]|^2 + |X[N/2]|^2 + 2 * sum_{1..N/2} |X[k]|^2)
            let time_energy: f64 = sig_f64.iter().map(|v| v * v).sum();
            let mut freq_energy = got_re[0] * got_re[0] + got_re[bins - 1] * got_re[bins - 1];
            for k in 1..(bins - 1) {
                freq_energy += 2.0 * (got_re[k] * got_re[k] + got_im[k] * got_im[k]);
            }
            freq_energy /= n as f64;
            let parseval_rel = (time_energy - freq_energy).abs() / time_energy.max(1e-30);
            assert!(
                parseval_rel < 1e-6,
                "N={n} {label} Parseval rel error {parseval_rel:.3e}"
            );

            // Inverse roundtrip
            let sats =
                irfft_q31_bfp_with_scratch(size, &spec_re, &spec_im, exp, &mut out, &mut sc_inv)
                    .unwrap();
            assert_eq!(sats, 0, "N={n} {label} unexpected saturation");
            let out_f64: Vec<f64> = out.iter().map(|&v| q31_to_f64(v)).collect();
            let rt_snr = snr_db(&sig_f64, &out_f64);

            println!(
                "fft_q31 public N={n:4} {label:<14}: fwd SNR = {fwd_snr:6.2} dB, rt SNR = {rt_snr:6.2} dB, parseval = {parseval_rel:.2e}"
            );

            if is_quiet {
                min_fwd_quiet = min_fwd_quiet.min(fwd_snr);
                min_rt_quiet = min_rt_quiet.min(rt_snr);
                assert!(fwd_snr >= 155.0, "N={n} {label} fwd SNR {fwd_snr:.2}");
                assert!(rt_snr >= 140.0, "N={n} {label} rt SNR {rt_snr:.2}");
            } else if label == "multitone" {
                min_fwd_full = min_fwd_full.min(fwd_snr);
                min_rt_full = min_rt_full.min(rt_snr);
                assert!(fwd_snr >= 148.0, "N={n} {label} fwd SNR {fwd_snr:.2}");
                assert!(rt_snr >= 142.0, "N={n} {label} rt SNR {rt_snr:.2}");
            } else {
                min_fwd_full = min_fwd_full.min(fwd_snr);
                min_rt_full = min_rt_full.min(rt_snr);
                assert!(fwd_snr >= 158.0, "N={n} {label} fwd SNR {fwd_snr:.2}");
                assert!(rt_snr >= 155.0, "N={n} {label} rt SNR {rt_snr:.2}");
            }
        }
    }
    println!(
        "fft_q31 summary: full min fwd={min_fwd_full:.2} dB / rt={min_rt_full:.2} dB; -60dBFS min fwd={min_fwd_quiet:.2} dB / rt={min_rt_quiet:.2} dB"
    );
}

#[test]
fn burst_and_staged_are_bit_identical_across_all_sizes() {
    let mut seed = 0xBEEF_CAFE_u64;
    for &size in &SUPPORTED_SIZES {
        let n = size.len();
        let bins = size.spectrum_bins();
        let steps = fft_q31_staged_steps(size);

        let noise = pseudo_noise(n, &mut seed, 0.75);
        let quiet = pseudo_noise(n, &mut seed, 1e-4);
        let silence = vec![0i32; n];
        let mut impulse = vec![0i32; n];
        impulse[0] = i32::MAX;

        for (label, sig) in [
            ("noise", &noise),
            ("quiet", &quiet),
            ("silence", &silence),
            ("impulse", &impulse),
        ] {
            let mut re_b = vec![0i32; bins];
            let mut im_b = vec![0i32; bins];
            let mut out_b = vec![0i32; n];
            let mut sc_b = vec![0i32; irfft_q31_scratch_len_i32(size)];

            let exp_b =
                rfft_q31_bfp_with_scratch(size, sig, &mut re_b, &mut im_b, &mut sc_b).unwrap();
            let sats_b =
                irfft_q31_bfp_with_scratch(size, &re_b, &im_b, exp_b, &mut out_b, &mut sc_b)
                    .unwrap();

            // Staged execution: pass empty slices on non-boundary steps to verify contract.
            let mut re_s = vec![0i32; bins];
            let mut im_s = vec![0i32; bins];
            let mut out_s = vec![0i32; n];
            let mut sc_s = vec![0i32; irfft_q31_scratch_len_i32(size)];

            let mut fstate = FixedQ31StagedFftState::new();
            let mut exp_s = None;
            for step in 0..steps {
                let t_in: &[i32] = if step == 0 { sig } else { &[] };
                let (r_out, i_out): (&mut [i32], &mut [i32]) = if step + 1 == steps {
                    (&mut re_s, &mut im_s)
                } else {
                    (&mut [], &mut [])
                };
                let res = rfft_q31_bfp_step_with_scratch(
                    size,
                    step,
                    t_in,
                    r_out,
                    i_out,
                    &mut sc_s,
                    &mut fstate,
                )
                .unwrap();
                if step + 1 == steps {
                    exp_s = res;
                } else {
                    assert_eq!(res, None, "N={n} {label} fwd step {step}");
                }
            }
            assert_eq!(exp_s, Some(exp_b), "N={n} {label} exponent mismatch");
            assert_eq!(re_s, re_b, "N={n} {label} spec_re mismatch");
            assert_eq!(im_s, im_b, "N={n} {label} spec_im mismatch");

            let mut istate = FixedQ31StagedFftState::new();
            let mut sats_s = None;
            for step in 0..steps {
                let (sr, si): (&[i32], &[i32]) = if step == 0 {
                    (&re_s, &im_s)
                } else {
                    (&[], &[])
                };
                let t_out: &mut [i32] = if step + 1 == steps {
                    &mut out_s
                } else {
                    &mut []
                };
                let res = irfft_q31_bfp_step_with_scratch(
                    size,
                    step,
                    sr,
                    si,
                    exp_b,
                    t_out,
                    &mut sc_s,
                    &mut istate,
                )
                .unwrap();
                if step + 1 == steps {
                    sats_s = res;
                } else {
                    assert_eq!(res, None, "N={n} {label} inv step {step}");
                }
            }
            assert_eq!(sats_s, Some(sats_b), "N={n} {label} sat count mismatch");
            assert_eq!(out_s, out_b, "N={n} {label} time_out mismatch");
        }
    }
}

#[test]
fn extreme_values_silence_tiny_bfp_gain_and_saturation() {
    for &size in &[FftSize::N64, FftSize::N256, FftSize::N2048] {
        let n = size.len();
        let bins = size.spectrum_bins();
        let mut re = vec![0i32; bins];
        let mut im = vec![0i32; bins];
        let mut out = vec![0i32; n];
        let mut sc = vec![0i32; irfft_q31_scratch_len_i32(size)];

        // 1. All-zero silence: exact zero spectrum, exp = 0, exact zero output.
        let zeros = vec![0i32; n];
        re.fill(123);
        im.fill(456);
        out.fill(789);
        let exp = rfft_q31_bfp_with_scratch(size, &zeros, &mut re, &mut im, &mut sc).unwrap();
        assert_eq!(exp, 0);
        assert!(re.iter().all(|&v| v == 0));
        assert!(im.iter().all(|&v| v == 0));
        let sats = irfft_q31_bfp_with_scratch(size, &re, &im, exp, &mut out, &mut sc).unwrap();
        assert_eq!(sats, 0);
        assert!(out.iter().all(|&v| v == 0));

        // 2. Single-LSB impulse (1 = 2^-31 = -186 dBFS): BFP input normalization preserves full
        //    precision through forward + inverse with 0 LSB error.
        let mut tiny = vec![0i32; n];
        tiny[0] = 1;
        tiny[n / 2] = -1;
        let exp = rfft_q31_bfp_with_scratch(size, &tiny, &mut re, &mut im, &mut sc).unwrap();
        assert!(exp < 0, "expected negative BFP exponent for 1-LSB input");
        let sats = irfft_q31_bfp_with_scratch(size, &re, &im, exp, &mut out, &mut sc).unwrap();
        assert_eq!(sats, 0);
        assert_eq!(out, tiny, "1-LSB impulse must roundtrip bit-exactly");

        // 3. Full-scale extremes: i32::MIN DC, i32::MAX DC, near-FS DC, alternating Nyquist, i32::MIN impulse.
        let dc_min = vec![i32::MIN; n];
        let dc_max = vec![i32::MAX; n];
        let dc_near_max = vec![i32::MAX - 1024; n];
        let nyq: Vec<i32> = (0..n)
            .map(|t| if t % 2 == 0 { i32::MAX } else { i32::MIN })
            .collect();
        let mut imp_min = vec![0i32; n];
        imp_min[0] = i32::MIN;

        for (label, sig, expect_sat) in [
            ("dc_min", &dc_min, Some(true)), // -1.0 symmetrically saturates to -i32::MAX
            ("dc_max", &dc_max, None), // +(1 - 2^-31): BFP DC rounds to +1.0 -> saturates to i32::MAX
            ("dc_near_max", &dc_near_max, Some(false)), // headroom below +1.0 never saturates
            ("nyquist", &nyq, Some(true)), // odd samples -1.0 saturate to -i32::MAX
            ("imp_min", &imp_min, Some(true)), // sample 0 = -1.0 saturates to -i32::MAX
        ] {
            let exp = rfft_q31_bfp_with_scratch(size, sig, &mut re, &mut im, &mut sc).unwrap();
            let sats = irfft_q31_bfp_with_scratch(size, &re, &im, exp, &mut out, &mut sc).unwrap();
            if let Some(want_sat) = expect_sat {
                assert_eq!(sats > 0, want_sat, "N={n} {label} sats={sats}");
            }
            for (t, (&want, &got)) in sig.iter().zip(&out).enumerate() {
                let want_sym = want.max(-i32::MAX);
                assert!(
                    got.abs_diff(want_sym) <= 2,
                    "N={n} {label} t={t}: want {want_sym} got {got}"
                );
            }
        }

        // 4. Extreme exponents in inverse (i32::MIN -> underflow to 0, i32::MAX -> saturate all)
        //    must never panic or wrap.
        let mut dc_spec = vec![0i32; bins];
        dc_spec[0] = 1 << 28;
        let zero_im = vec![0i32; bins];
        let sats_min =
            irfft_q31_bfp_with_scratch(size, &dc_spec, &zero_im, i32::MIN, &mut out, &mut sc)
                .unwrap();
        assert_eq!(sats_min, 0);
        assert!(out.iter().all(|&v| v == 0));

        let sats_max =
            irfft_q31_bfp_with_scratch(size, &dc_spec, &zero_im, i32::MAX, &mut out, &mut sc)
                .unwrap();
        assert_eq!(sats_max, n as u64);
        assert!(out.iter().all(|&v| v == i32::MAX));

        // Spurious non-zero imaginary DC/Nyquist in caller spectrum are ignored cleanly.
        let mut dirty_im = vec![0i32; bins];
        dirty_im[0] = i32::MAX;
        dirty_im[bins - 1] = i32::MIN;
        let mut clean_out = vec![0i32; n];
        irfft_q31_bfp_with_scratch(size, &dc_spec, &zero_im, 2, &mut clean_out, &mut sc).unwrap();
        irfft_q31_bfp_with_scratch(size, &dc_spec, &dirty_im, 2, &mut out, &mut sc).unwrap();
        assert_eq!(out, clean_out);
    }
}

#[test]
fn typed_errors_for_invalid_sizes_lengths_scratch_and_steps() {
    // Unsupported FFT sizes (N4096..=N16384)
    for &bad in &[FftSize::N4096, FftSize::N8192, FftSize::N16384] {
        let mut sc = vec![0i32; irfft_q31_scratch_len_i32(bad)];
        let mut re = vec![0i32; bad.spectrum_bins()];
        let mut im = vec![0i32; bad.spectrum_bins()];
        let mut time = vec![0i32; bad.len()];
        let mut st = FixedQ31StagedFftState::new();
        assert_eq!(
            rfft_q31_bfp_with_scratch(bad, &time, &mut re, &mut im, &mut sc),
            Err(ConvError::UnsupportedFftSize {
                fft_size: bad.len()
            })
        );
        assert_eq!(
            irfft_q31_bfp_with_scratch(bad, &re, &im, 0, &mut time, &mut sc),
            Err(ConvError::UnsupportedFftSize {
                fft_size: bad.len()
            })
        );
        assert_eq!(
            rfft_q31_bfp_step_with_scratch(bad, 0, &time, &mut re, &mut im, &mut sc, &mut st),
            Err(ConvError::UnsupportedFftSize {
                fft_size: bad.len()
            })
        );
        assert_eq!(
            irfft_q31_bfp_step_with_scratch(bad, 0, &re, &im, 0, &mut time, &mut sc, &mut st),
            Err(ConvError::UnsupportedFftSize {
                fft_size: bad.len()
            })
        );
    }

    let size = FftSize::N64;
    let n = size.len();
    let bins = size.spectrum_bins();
    let time = vec![0i32; n];
    let mut time_out = vec![0i32; n];
    let mut re = vec![0i32; bins];
    let mut im = vec![0i32; bins];
    let mut sc_fwd = vec![0i32; rfft_q31_scratch_len_i32(size)];
    let mut sc_inv = vec![0i32; irfft_q31_scratch_len_i32(size)];
    let mut st = FixedQ31StagedFftState::new();

    // Undersized scratch
    assert_eq!(
        rfft_q31_bfp_with_scratch(size, &time, &mut re, &mut im, &mut sc_fwd[..n + 1]),
        Err(ConvError::WorkspaceTooSmall {
            required: n + 2,
            provided: n + 1
        })
    );
    assert_eq!(
        irfft_q31_bfp_with_scratch(size, &re, &im, 0, &mut time_out, &mut sc_inv[..2 * n + 1]),
        Err(ConvError::WorkspaceTooSmall {
            required: 2 * n + 2,
            provided: 2 * n + 1
        })
    );

    // Mismatched buffer lengths
    assert_eq!(
        rfft_q31_bfp_with_scratch(size, &time[..n - 1], &mut re, &mut im, &mut sc_fwd),
        Err(ConvError::MismatchedBufferLength {
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        rfft_q31_bfp_with_scratch(size, &time, &mut re[..bins - 1], &mut im, &mut sc_fwd),
        Err(ConvError::MismatchedBufferLength {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft_q31_bfp_with_scratch(size, &time, &mut re, &mut im[..bins - 1], &mut sc_fwd),
        Err(ConvError::MismatchedBufferLength {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        irfft_q31_bfp_with_scratch(size, &re[..bins - 1], &im, 0, &mut time_out, &mut sc_inv),
        Err(ConvError::MismatchedBufferLength {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        irfft_q31_bfp_with_scratch(size, &re, &im[..bins - 1], 0, &mut time_out, &mut sc_inv),
        Err(ConvError::MismatchedBufferLength {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        irfft_q31_bfp_with_scratch(size, &re, &im, 0, &mut time_out[..n - 1], &mut sc_inv),
        Err(ConvError::MismatchedBufferLength {
            expected: n,
            actual: n - 1
        })
    );

    // Out-of-range staged steps
    let bad_step = fft_q31_staged_steps(size);
    assert_eq!(
        rfft_q31_bfp_step_with_scratch(
            size,
            bad_step,
            &time,
            &mut re,
            &mut im,
            &mut sc_fwd,
            &mut st
        ),
        Err(ConvError::InvalidStateTransition)
    );
    assert_eq!(
        irfft_q31_bfp_step_with_scratch(
            size,
            bad_step,
            &re,
            &im,
            0,
            &mut time_out,
            &mut sc_inv,
            &mut st
        ),
        Err(ConvError::InvalidStateTransition)
    );
}

#[test]
fn q31_conversion_and_rounding_helpers_contract() {
    // Symmetric saturation
    assert_eq!(sat_q31_sym(i32::MAX as i64), (i32::MAX, false));
    assert_eq!(sat_q31_sym(i32::MAX as i64 + 1), (i32::MAX, true));
    assert_eq!(sat_q31_sym(-(i32::MAX as i64)), (-i32::MAX, false));
    assert_eq!(sat_q31_sym(i32::MIN as i64), (-i32::MAX, true));

    // Q2.62 -> Q1.31 RNE + symmetric saturation
    let half = 1i64 << 30;
    assert_eq!(round_even_sat_q31_from_i64(half), (0, false)); // 0.5 -> 0 (even)
    assert_eq!(round_even_sat_q31_from_i64((1i64 << 31) + half), (2, false)); // 1.5 -> 2 (even)
    assert_eq!(round_even_sat_q31_from_i64((2i64 << 31) + half), (2, false)); // 2.5 -> 2 (even)
    assert_eq!(
        round_even_sat_q31_from_i64(-(1i64 << 62)),
        (-i32::MAX, true)
    );
    assert_eq!(round_even_sat_q31_from_i64(1i64 << 62), (i32::MAX, true));

    // f32 / f64 <-> Q1.31
    assert_eq!(f32_to_q31(0.0), 0);
    assert_eq!(f32_to_q31(-0.0), 0);
    assert_eq!(f32_to_q31(f32::NAN), 0);
    assert_eq!(f32_to_q31(f32::INFINITY), i32::MAX);
    assert_eq!(f32_to_q31(f32::NEG_INFINITY), -i32::MAX);
    assert_eq!(f32_to_q31(1.0), i32::MAX);
    assert_eq!(f32_to_q31(-1.0), -i32::MAX);
    assert_eq!(f32_to_q31(0.5), 1 << 30);
    assert_eq!(f32_to_q31(-0.25), -(1 << 29));

    assert_eq!(f64_to_q31(0.0), 0);
    assert_eq!(f64_to_q31(-0.0), 0);
    assert_eq!(f64_to_q31(f64::NAN), 0);
    assert_eq!(f64_to_q31(f64::INFINITY), i32::MAX);
    assert_eq!(f64_to_q31(f64::NEG_INFINITY), -i32::MAX);
    assert_eq!(f64_to_q31(1.0), i32::MAX);
    assert_eq!(f64_to_q31(-1.0), -i32::MAX);
    assert_eq!(f64_to_q31(0.5 / Q31_SCALE_F64), 0); // tie -> even 0
    assert_eq!(f64_to_q31(1.5 / Q31_SCALE_F64), 2); // tie -> even 2
    assert_eq!(f64_to_q31(-2.5 / Q31_SCALE_F64), -2); // tie -> even -2

    // q31_to_f32 and q31_to_f64 bit-exact vs IEEE float division
    for &q in &[
        i32::MIN,
        -i32::MAX,
        -(1 << 30),
        -1,
        0,
        1,
        (1 << 24) + 1,
        (1 << 25) - 1,
        1 << 30,
        i32::MAX,
    ] {
        assert_eq!(
            q31_to_f32(q).to_bits(),
            (q as f32 / Q31_SCALE_F32).to_bits()
        );
        assert_eq!(
            q31_to_f64(q).to_bits(),
            (q as f64 / Q31_SCALE_F64).to_bits()
        );
        if q != i32::MIN {
            assert_eq!(f64_to_q31(q31_to_f64(q)), q);
        }
    }
}
