// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Host verification suite for `rtconv-kernels-esp-dsp` (ANSI C reference path):
//! differential f64 oracle across all 9 FFT sizes (both radix-2 and radix-4), round-trip scaling,
//! negative/boundary tests, end-to-end convolution engines, and exact-boundary `dotprod_f32`
//! verification (ASan-sensitive against over-reads).

#![cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]

use core::f64::consts::PI;
use rtconv_kernels_esp_dsp::{ESP_DSP_COMPILED, EspDspFft, dotprod_f32};
use rtconv_simd::fft::{Backend, FftEngine, FftSize, MicroFft};
use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformPlan};
use rtconv_simd::{
    ConvError, FilterBank, HybridConfig, HybridConvolver, MimoConfig, MimoConvolver, TailMode,
    UniformConfig, UniformConvolver,
};

fn random_signal(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.max(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        })
        .collect()
}

fn snr_db(reference: &[f64], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let sig: f64 = reference.iter().map(|&r| r * r).sum();
    let err: f64 = reference
        .iter()
        .zip(actual.iter())
        .map(|(&r, &a)| {
            let d = r - f64::from(a);
            d * d
        })
        .sum();
    if err == 0.0 {
        400.0
    } else {
        10.0 * (sig / err).log10()
    }
}

fn dft_f64_reference(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bins = n / 2 + 1;
    let mut re = vec![0.0f64; bins];
    let mut im = vec![0.0f64; bins];
    // Radix-2 Cooley-Tukey in f64 so N up to 16384 finishes in milliseconds.
    let mut cr: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mut ci = vec![0.0f64; n];
    let log2_n = n.trailing_zeros();
    for i in 0..n {
        let j = ((i as u32).reverse_bits() >> (32 - log2_n)) as usize;
        if i < j {
            cr.swap(i, j);
            ci.swap(i, j);
        }
    }
    let mut step = 2;
    while step <= n {
        let half = step / 2;
        let angle = -2.0 * PI / (step as f64);
        for base in (0..n).step_by(step) {
            for k in 0..half {
                let w_re = (angle * k as f64).cos();
                let w_im = (angle * k as f64).sin();
                let u_re = cr[base + k];
                let u_im = ci[base + k];
                let v_re = cr[base + k + half] * w_re - ci[base + k + half] * w_im;
                let v_im = cr[base + k + half] * w_im + ci[base + k + half] * w_re;
                cr[base + k] = u_re + v_re;
                ci[base + k] = u_im + v_im;
                cr[base + k + half] = u_re - v_re;
                ci[base + k + half] = u_im - v_im;
            }
        }
        step <<= 1;
    }
    re.copy_from_slice(&cr[..bins]);
    im.copy_from_slice(&ci[..bins]);
    (re, im)
}

fn direct_convolve_f64(ir: &[f32], x: &[f32]) -> Vec<f64> {
    let mut y = vec![0.0f64; x.len()];
    for (n, yn) in y.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        let kmax = (n + 1).min(ir.len());
        for k in 0..kmax {
            acc += f64::from(ir[k]) * f64::from(x[n - k]);
        }
        *yn = acc;
    }
    y
}

#[test]
fn backend_metadata_and_thread_safety() {
    fn assert_send_sync_copy<T: Send + Sync + Copy>() {}
    assert_send_sync_copy::<EspDspFft>();
    const { assert!(ESP_DSP_COMPILED) };

    let fft = EspDspFft::new();
    assert!(!fft.is_simd_accelerated());
    assert!(fft.name().contains("esp-dsp"));
    for size in FftSize::ALL {
        assert!(fft.supports_size(size));
        assert_eq!(fft.scratch_len_f32(size), size.len() + 3);
    }
}

#[test]
fn differential_forward_and_roundtrip_all_sizes_against_f64_oracle() {
    let fft = EspDspFft::new();
    let micro = MicroFft::new();
    let mut min_fwd_snr = f64::INFINITY;
    let mut min_rt_snr = f64::INFINITY;

    for size in FftSize::ALL {
        let n = size.len();
        let bins = size.spectrum_bins();
        let mut re = vec![0.0f32; bins];
        let mut im = vec![0.0f32; bins];
        let mut out = vec![0.0f32; n];
        let mut scratch = vec![0.0f32; fft.scratch_len_f32(size)];

        let mut impulse = vec![0.0f32; n];
        impulse[0] = 1.0;
        let mut shifted = vec![0.0f32; n];
        shifted[1] = 1.0;
        let dc = vec![0.5f32; n];
        let nyquist: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let tone: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 7.0 * i as f64 / n as f64).sin() as f32)
            .collect();
        let noise = random_signal(0xE59_D590 + n as u64, n);

        for (label, sig) in [
            ("impulse", &impulse),
            ("shifted", &shifted),
            ("dc", &dc),
            ("nyquist", &nyquist),
            ("tone", &tone),
            ("random", &noise),
        ] {
            let (ref_re, ref_im) = dft_f64_reference(sig);
            fft.rfft_forward(size, sig, &mut re, &mut im, &mut scratch)
                .unwrap();

            assert_eq!(im[0], 0.0, "DC im non-zero n={n} {label}");
            assert_eq!(im[bins - 1], 0.0, "Nyquist im non-zero n={n} {label}");

            let mut ref_all = Vec::with_capacity(2 * bins);
            ref_all.extend_from_slice(&ref_re);
            ref_all.extend_from_slice(&ref_im);
            let mut act_all = Vec::with_capacity(2 * bins);
            act_all.extend_from_slice(&re);
            act_all.extend_from_slice(&im);

            let fwd_snr = snr_db(&ref_all, &act_all);
            min_fwd_snr = min_fwd_snr.min(fwd_snr);
            assert!(
                fwd_snr >= 120.0,
                "forward SNR too low: n={n} {label} snr={fwd_snr:.2} dB"
            );

            // Round-trip checks exact 1/N normalization.
            fft.rfft_inverse(size, &re, &im, &mut out, &mut scratch)
                .unwrap();
            let sig_f64: Vec<f64> = sig.iter().map(|&v| f64::from(v)).collect();
            let rt_snr = snr_db(&sig_f64, &out);
            min_rt_snr = min_rt_snr.min(rt_snr);
            assert!(
                rt_snr >= 120.0,
                "round-trip SNR too low: n={n} {label} snr={rt_snr:.2} dB"
            );

            // Cross-check against MicroFft on random signal.
            if label == "random" {
                let mut mre = vec![0.0f32; bins];
                let mut mim = vec![0.0f32; bins];
                let mut msc = vec![0.0f32; micro.scratch_len_f32(size)];
                micro
                    .rfft_forward(size, sig, &mut mre, &mut mim, &mut msc)
                    .unwrap();
                let mut m_all = Vec::with_capacity(2 * bins);
                m_all.extend_from_slice(&mre);
                m_all.extend_from_slice(&mim);
                let micro_snr = snr_db(&ref_all, &m_all);
                eprintln!(
                    "esp-dsp fwd n={n:5} snr={fwd_snr:6.1} dB (micro={micro_snr:6.1} dB) | rt={rt_snr:6.1} dB"
                );
            }
        }
    }
    assert!(min_fwd_snr >= 120.0);
    assert!(min_rt_snr >= 120.0);
}

#[test]
fn negative_bad_lengths_and_short_scratch_leave_outputs_untouched() {
    let fft = EspDspFft::new();
    const SENTINEL: f32 = 42.25;

    for size in [FftSize::N64, FftSize::N128, FftSize::N2048, FftSize::N16384] {
        let n = size.len();
        let bins = size.spectrum_bins();
        let sc_req = fft.scratch_len_f32(size);
        let x = vec![0.5f32; n];
        let mut re = vec![SENTINEL; bins];
        let mut im = vec![SENTINEL; bins];
        let mut out = vec![SENTINEL; n];
        let mut sc = vec![0.0f32; sc_req];

        assert_eq!(
            fft.rfft_forward(size, &x[..n - 1], &mut re, &mut im, &mut sc),
            Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: n - 1,
            })
        );
        assert_eq!(
            fft.rfft_forward(size, &x, &mut re[..bins - 1], &mut im, &mut sc),
            Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: bins - 1,
            })
        );
        assert_eq!(
            fft.rfft_forward(size, &x, &mut re, &mut im[..bins - 1], &mut sc),
            Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: bins - 1,
            })
        );
        assert_eq!(
            fft.rfft_forward(size, &x, &mut re, &mut im, &mut sc[..sc_req - 1]),
            Err(ConvError::WorkspaceTooSmall {
                required: sc_req,
                provided: sc_req - 1,
            })
        );
        assert_eq!(
            fft.rfft_forward(size, &x, &mut re, &mut im, &mut []),
            Err(ConvError::WorkspaceTooSmall {
                required: sc_req,
                provided: 0,
            })
        );
        assert!(re.iter().all(|&v| v == SENTINEL));
        assert!(im.iter().all(|&v| v == SENTINEL));

        assert_eq!(
            fft.rfft_inverse(size, &re[..bins - 1], &im, &mut out, &mut sc),
            Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: bins - 1,
            })
        );
        assert_eq!(
            fft.rfft_inverse(size, &re, &im[..bins - 1], &mut out, &mut sc),
            Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: bins - 1,
            })
        );
        assert_eq!(
            fft.rfft_inverse(size, &re, &im, &mut out[..n - 1], &mut sc),
            Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: n - 1,
            })
        );
        assert_eq!(
            fft.rfft_inverse(size, &re, &im, &mut out, &mut sc[..sc_req - 1]),
            Err(ConvError::WorkspaceTooSmall {
                required: sc_req,
                provided: sc_req - 1,
            })
        );
        assert!(out.iter().all(|&v| v == SENTINEL));

        // Verify unaligned-by-4/8/12-bytes caller scratch slices succeed cleanly (internal 16 B alignment).
        let mut backing = vec![0.0f32; sc_req + 4];
        for shift in 0..4 {
            fft.rfft_forward(
                size,
                &x,
                &mut re,
                &mut im,
                &mut backing[shift..shift + sc_req],
            )
            .unwrap();
            fft.rfft_inverse(
                size,
                &re,
                &im,
                &mut out,
                &mut backing[shift..shift + sc_req],
            )
            .unwrap();
        }
    }
}

#[test]
fn convolution_engines_e2e_match_f64_reference() {
    let simd = Backend::detect_or_baseline();
    let fft = EspDspFft::new();

    // 1. UniformConvolver across both radix-2 (B=32 -> N64, B=128 -> N256) and radix-4 (B=64 -> N128, B=256 -> N512)
    for (b, ir_len) in [(32usize, 500usize), (64, 777), (128, 1200), (256, 2305)] {
        let ir = random_signal(100 + b as u64, ir_len);
        let input = random_signal(200 + b as u64, b * 12);
        let reference = direct_convolve_f64(&ir, &input);
        let cfg = UniformConfig {
            block_size: b,
            max_ir_len: ir_len,
        };
        let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = UniformConvolver::prepare(&ir, cfg, &mut ws, simd, fft).unwrap();
        let mut out = vec![0.0f32; input.len()];
        for (ib, ob) in input.chunks(b).zip(out.chunks_mut(b)) {
            conv.process_block(ib, ob).unwrap();
        }
        let snr = snr_db(&reference, &out);
        assert!(snr >= 120.0, "uniform B={b} SNR={snr:.2} dB");
    }

    // 2. HybridConvolver (burst & spread)
    for spread in [false, true] {
        let ir = random_signal(300, 1500);
        let input = random_signal(301, 2048);
        let reference = direct_convolve_f64(&ir, &input);
        let cfg = HybridConfig {
            head_len: 128,
            tail_block_size: 128,
            max_ir_len: 1500,
            tail_mode: if spread {
                TailMode::Spread
            } else {
                TailMode::Burst
            },
        };
        let req = HybridConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = HybridConvolver::prepare(&ir, cfg, &mut ws, simd, fft).unwrap();
        let mut out = vec![0.0f32; input.len()];
        for (ib, ob) in input.chunks(32).zip(out.chunks_mut(32)) {
            conv.process_block(ib, ob).unwrap();
        }
        let snr = snr_db(&reference, &out);
        assert!(snr >= 120.0, "hybrid spread={spread} SNR={snr:.2} dB");
    }

    // 3. NonUniformConvolver
    {
        let ir = random_signal(400, 2048);
        let input = random_signal(401, 4096);
        let reference = direct_convolve_f64(&ir, &input);
        let plan = NonUniformPlan::default_profile(ir.len(), 32).unwrap();
        let req = NonUniformConvolver::memory_requirements(&plan, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = NonUniformConvolver::prepare(&ir, plan, &mut ws, simd, fft).unwrap();
        let mut out = vec![0.0f32; input.len()];
        for (ib, ob) in input.chunks(32).zip(out.chunks_mut(32)) {
            conv.process_block(ib, ob).unwrap();
        }
        let snr = snr_db(&reference, &out);
        assert!(snr >= 120.0, "nonuniform SNR={snr:.2} dB");
    }

    // 4. MimoConvolver 2x2
    {
        let b = 64usize;
        let ir00 = random_signal(500, 400);
        let ir01 = random_signal(501, 400);
        let ir10 = random_signal(502, 400);
        let ir11 = random_signal(503, 400);
        let x0 = random_signal(510, b * 10);
        let x1 = random_signal(511, b * 10);
        let cfg = MimoConfig {
            inputs: 2,
            outputs: 2,
            block_size: b,
            max_ir_len: 400,
        };
        let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = MimoConvolver::prepare(cfg, &mut ws, simd, fft).unwrap();
        conv.set_path(0, 0, &ir00).unwrap();
        conv.set_path(1, 0, &ir01).unwrap();
        conv.set_path(0, 1, &ir10).unwrap();
        conv.set_path(1, 1, &ir11).unwrap();
        let mut y0 = vec![0.0f32; x0.len()];
        let mut y1 = vec![0.0f32; x1.len()];
        for blk in 0..(x0.len() / b) {
            let s = blk * b;
            let ins = [&x0[s..s + b], &x1[s..s + b]];
            let mut outs = [&mut y0[s..s + b], &mut y1[s..s + b]];
            conv.process_block(&ins, &mut outs).unwrap();
        }
        let r00 = direct_convolve_f64(&ir00, &x0);
        let r01 = direct_convolve_f64(&ir01, &x1);
        let ref0: Vec<f64> = r00.iter().zip(&r01).map(|(a, b)| a + b).collect();
        let r10 = direct_convolve_f64(&ir10, &x0);
        let r11 = direct_convolve_f64(&ir11, &x1);
        let ref1: Vec<f64> = r10.iter().zip(&r11).map(|(a, b)| a + b).collect();
        assert!(snr_db(&ref0, &y0) >= 120.0);
        assert!(snr_db(&ref1, &y1) >= 120.0);
    }

    // 5. FilterBank crossfade
    {
        let b = 64usize;
        let ir_a = random_signal(600, 500);
        let ir_b = random_signal(601, 500);
        let cfg = UniformConfig {
            block_size: b,
            max_ir_len: 500,
        };
        let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = UniformConvolver::prepare(&ir_a, cfg, &mut ws, simd, fft).unwrap();
        let bank_len = FilterBank::workspace_len(cfg, &fft).unwrap();
        let mut bws = vec![0.0f32; bank_len];
        let mut bank = FilterBank::new(cfg, &mut bws, &fft).unwrap();
        bank.prepare(&ir_b, &fft).unwrap();
        let inp = random_signal(602, b);
        let mut out = vec![0.0f32; b];
        conv.process_block_crossfade(&inp, &mut out, &mut bank)
            .unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn dotprod_exact_heap_boundaries_and_negative_checks() {
    // Exact-sized boxed slices catch any +1 element over-read under ASan.
    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 255, 1024, 4096] {
        let a = random_signal(700 + len as u64, len).into_boxed_slice();
        let b = random_signal(800 + len as u64, len).into_boxed_slice();
        let expected: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let actual = dotprod_f32(&a, &b).unwrap();
        let tol = 1e-5 * (len as f64).sqrt().max(1.0);
        assert!(
            (f64::from(actual) - expected).abs() <= tol,
            "dotprod len={len}: actual={actual}, expected={expected}"
        );
    }

    // Mismatched lengths must fail explicitly.
    let a = [1.0f32; 5];
    let b = [1.0f32; 4];
    assert_eq!(
        dotprod_f32(&a, &b),
        Err(ConvError::MismatchedBufferLength {
            expected: 5,
            actual: 4,
        })
    );
    assert_eq!(
        dotprod_f32(&[], &b),
        Err(ConvError::MismatchedBufferLength {
            expected: 0,
            actual: 4,
        })
    );
}
