// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Comprehensive WO-RTCONV-002 validation suite comparing:
//! - `MicroFftBackend` (baseline)
//! - `SimdFixedFftBackend` (no_std SIMD: Scalar, SSE2, AVX2)
//! - `PhastFftBackend` (desktop SIMD, under `--features phastft`)
//! - Independent `f64` DFT & convolution mathematical reference
//!
//! Covers round-trip, Parseval energy theorem, impulses, linear convolution,
//! asymmetric filters, random signals, block boundaries, and `HybridConvolver`
//! time-distributed tail spreading (`tail_spreading = true`).

use rtconv_simd::fft::{FftBackend, FftSize, MicroFftBackend};
use rtconv_simd::{
    HybridConfig, HybridConvolver, SimdBackend, SimdFixedFftBackend, UniformConfig,
    UniformConvolver,
};
use std::f64::consts::PI;

#[cfg(feature = "phastft")]
use rtconv_simd::PhastFftBackend;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32() * scale).collect()
    }
}

/// Direct `O(N)` `f64` DFT evaluation at a single frequency bin `k`.
fn reference_dft_bin_f64(x: &[f32], k: usize) -> (f64, f64) {
    let n = x.len();
    let mut sr = 0.0f64;
    let mut si = 0.0f64;
    for (m, &xm) in x.iter().enumerate() {
        let angle = -2.0 * PI * (k as f64) * (m as f64) / (n as f64);
        sr += (xm as f64) * angle.cos();
        si += (xm as f64) * angle.sin();
    }
    (sr, si)
}

/// Independent `f64` reference DFT (bins 0..=N/2): direct O(N^2) DFT for `N <= 512`, and
/// textbook radix-2 Cooley-Tukey in `f64` cross-checked against direct `O(N)` DFT bins for
/// `N > 512` (so `N = 16384` runs in milliseconds while remaining mathematically anchored to
/// the DFT definition).
fn reference_rfft_f64(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bins = n / 2 + 1;
    if n <= 512 {
        let mut re = vec![0.0f64; bins];
        let mut im = vec![0.0f64; bins];
        for k in 0..bins {
            let (sr, si) = reference_dft_bin_f64(x, k);
            re[k] = sr;
            im[k] = si;
        }
        return (re, im);
    }

    let bits = n.trailing_zeros();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for (i, &v) in x.iter().enumerate() {
        let rev = i.reverse_bits() >> (usize::BITS - bits);
        re[rev] = v as f64;
    }
    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        let angle_step = -2.0 * PI / (step as f64);
        for base in (0..n).step_by(step) {
            for j in 0..half {
                let ang = angle_step * (j as f64);
                let wr = ang.cos();
                let wi = ang.sin();
                let i0 = base + j;
                let i1 = i0 + half;
                let tr = re[i1] * wr - im[i1] * wi;
                let ti = re[i1] * wi + im[i1] * wr;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        half = step;
    }
    re.truncate(bins);
    im.truncate(bins);

    // Anchor the fast f64 oracle directly against the textbook O(N) DFT sum on 8 bins.
    for &k in &[0usize, 1, 7, n / 8, n / 4, n / 3, bins - 2, bins - 1] {
        let (dr, di) = reference_dft_bin_f64(x, k);
        assert!(
            (re[k] - dr).abs() < 1e-9 && (im[k] - di).abs() < 1e-9,
            "f64 FFT oracle diverged from direct DFT at N={n} k={k}"
        );
    }
    (re, im)
}

/// Independent `f64` reference time-domain linear convolution.
fn reference_convolve_f64(ir: &[f32], input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for n in 0..input.len() {
        let mut acc = 0.0f64;
        let max_k = ir.len().min(n + 1);
        for k in 0..max_k {
            acc += (ir[k] as f64) * (input[n - k] as f64);
        }
        out[n] = acc as f32;
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite());
            (x as f64 - y as f64).abs()
        })
        .fold(0.0f64, f64::max)
}

fn snr_db(reference: &[f32], actual: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        sig += (r as f64) * (r as f64);
        let d = r as f64 - a as f64;
        err += d * d;
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

fn spectrum_snr_db(ref_re: &[f64], ref_im: &[f64], got_re: &[f32], got_im: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for k in 0..ref_re.len() {
        let dr = ref_re[k] - got_re[k] as f64;
        let di = ref_im[k] - got_im[k] as f64;
        sig += ref_re[k] * ref_re[k] + ref_im[k] * ref_im[k];
        err += dr * dr + di * di;
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

fn validate_fft_backend<F: FftBackend>(label: &str, fft: &F) {
    let mut rng = Rng::new(0xBEEF_1234_5678);

    for size in FftSize::ALL {
        assert!(
            fft.supports_size(size),
            "{label} missing support for {size:?}"
        );
        let n = size.len();
        let bins = size.spectrum_bins();
        let x = rng.vec_f32(n, 1.0);
        let (ref_re, ref_im) = reference_rfft_f64(&x);

        let mut spec_re = vec![0.0f32; bins];
        let mut spec_im = vec![0.0f32; bins];
        let mut scratch = vec![0.0f32; fft.scratch_len_f32(size)];
        let mut time_out = vec![0.0f32; n];

        // 1. Forward RFFT vs f64 DFT oracle (SNR > 120 dB)
        fft.rfft_forward(size, &x, &mut spec_re, &mut spec_im, &mut scratch)
            .unwrap();
        let spec_snr = spectrum_snr_db(&ref_re, &ref_im, &spec_re, &spec_im);
        assert!(
            spec_snr > 120.0,
            "{label} N={n} forward spectrum SNR={spec_snr:.2} dB <= 120 dB"
        );
        // DC and Nyquist imaginary parts must be ~0
        assert!(spec_im[0].abs() < 1e-5, "{label} N={n} DC imag != 0");
        assert!(
            spec_im[bins - 1].abs() < 1e-5,
            "{label} N={n} Nyq imag != 0"
        );

        // 2. Parseval energy theorem: sum |x[n]|^2 == (1/N) * (|X[0]|^2 + |X[N/2]|^2 + 2*sum_{1..N/2-1} |X[k]|^2)
        let time_energy: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let mut freq_energy = (spec_re[0] as f64).powi(2) + (spec_re[bins - 1] as f64).powi(2);
        for k in 1..(bins - 1) {
            freq_energy += 2.0 * ((spec_re[k] as f64).powi(2) + (spec_im[k] as f64).powi(2));
        }
        freq_energy /= n as f64;
        let rel_parseval = (time_energy - freq_energy).abs() / time_energy.max(1e-12);
        assert!(
            rel_parseval < 1e-5,
            "{label} N={n} Parseval relative error {rel_parseval} >= 1e-5"
        );

        // 3. Round-trip RFFT -> IFFT (SNR > 120 dB)
        fft.rfft_inverse(size, &spec_re, &spec_im, &mut time_out, &mut scratch)
            .unwrap();
        let rt_err = max_abs_diff(&x, &time_out);
        let rt_snr = snr_db(&x, &time_out);
        println!(
            "{label:<24} N={n:<5} fwd_snr={spec_snr:6.2} dB  rt_snr={rt_snr:6.2} dB  rt_err={rt_err:.2e}"
        );
        assert!(
            rt_err < 1e-5 && rt_snr > 120.0,
            "{label} N={n} round-trip err={rt_err:.3e}, snr={rt_snr:.2} dB"
        );
    }
}

fn validate_convolver_with_backend<F: FftBackend + Clone>(label: &str, fft: F) {
    let mut rng = Rng::new(0xFEED_FACE_9999);
    let backend = SimdBackend::detect_or_baseline();

    // Asymmetric mixed-phase IR of non-multiple length (517 taps)
    let ir: Vec<f32> = (0..517)
        .map(|k| {
            let d = k as f32 - 140.0;
            if d < 0.0 {
                0.3 * (d * 0.09).exp() * (0.41 * d).cos()
            } else {
                (-d * 0.025).exp() * (0.27 * d + 0.3).cos()
            }
        })
        .collect();
    let input = rng.vec_f32(1024, 0.8);
    let reference = reference_convolve_f64(&ir, &input);

    // UniformConvolver for B = 32, 64, 128
    for &b in &[32usize, 64, 128] {
        let cfg = UniformConfig {
            block_size: b,
            max_ir_len: ir.len(),
        };
        let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = UniformConvolver::prepare(&ir, cfg, &mut ws, backend, fft.clone()).unwrap();
        assert_eq!(conv.latency_samples(), 0);
        let mut out = vec![0.0f32; input.len()];
        for (ib, ob) in input.chunks_exact(b).zip(out.chunks_exact_mut(b)) {
            conv.process_block(ib, ob).unwrap();
        }
        let err = max_abs_diff(&reference, &out);
        let snr = snr_db(&reference, &out);
        assert!(
            err < 8e-5 && snr > 95.0,
            "{label} Partitioned(B={b}) err={err:.3e}, snr={snr:.2} dB"
        );
    }

    // HybridConvolver (H128/T128, host block = 32): burst AND tail_spreading = true
    for &spread in &[false, true] {
        let cfg = HybridConfig {
            head_len: 128,
            tail_block_size: 128,
            max_ir_len: ir.len(),
        };
        let req = HybridConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv = HybridConvolver::prepare(&ir, cfg, &mut ws, backend, fft.clone()).unwrap();
        conv.set_tail_spreading(spread).unwrap();
        assert_eq!(conv.latency_samples(), 0);
        let mut out = vec![0.0f32; input.len()];
        for (ib, ob) in input
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<32>().0.iter_mut())
        {
            conv.process_block(ib, ob).unwrap();
        }
        let err = max_abs_diff(&reference, &out);
        let snr = snr_db(&reference, &out);
        assert!(
            err < 8e-5 && snr > 95.0,
            "{label} Hybrid(H128/T128, spread={spread}) err={err:.3e}, snr={snr:.2} dB"
        );

        // Verify reset() bit-for-bit reproducibility
        conv.reset();
        let mut out2 = vec![0.0f32; input.len()];
        for (ib, ob) in input
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out2.as_chunks_mut::<32>().0.iter_mut())
        {
            conv.process_block(ib, ob).unwrap();
        }
        assert_eq!(out, out2, "{label} Hybrid(spread={spread}) reset mismatch");
    }
}

#[test]
fn test_microfft_backend_full_validation() {
    let fft = MicroFftBackend::new();
    assert!(!fft.is_simd_accelerated());
    validate_fft_backend("MicroFftBackend", &fft);
    validate_convolver_with_backend("MicroFftBackend", fft);
}

#[test]
fn test_simd_fixed_fft_scalar_sse2_avx2_validation() {
    let scalar_fft = SimdFixedFftBackend::new(SimdBackend::scalar());
    assert!(!scalar_fft.is_simd_accelerated());
    validate_fft_backend("SimdFixedFft(Scalar)", &scalar_fft);
    validate_convolver_with_backend("SimdFixedFft(Scalar)", scalar_fft);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Ok(sse2) = SimdBackend::try_sse2() {
            let fft = SimdFixedFftBackend::new(sse2);
            assert!(fft.is_simd_accelerated());
            validate_fft_backend("SimdFixedFft(SSE2)", &fft);
            validate_convolver_with_backend("SimdFixedFft(SSE2)", fft);
        }
        if let Ok(avx2) = SimdBackend::try_avx2() {
            let fft = SimdFixedFftBackend::new(avx2);
            assert!(fft.is_simd_accelerated());
            validate_fft_backend("SimdFixedFft(AVX2)", &fft);
            validate_convolver_with_backend("SimdFixedFft(AVX2)", fft);
        }
    }
}

#[cfg(feature = "phastft")]
#[test]
fn test_phastft_backend_full_validation() {
    let fft = PhastFftBackend::new();
    assert!(fft.is_simd_accelerated());
    validate_fft_backend("PhastFftBackend", &fft);
    validate_convolver_with_backend("PhastFftBackend", fft);
}

#[test]
fn test_hybrid_tail_spreading_impulse_and_long_ir_boundaries() {
    let mut rng = Rng::new(2026_0002);
    let ir = rng.vec_f32(2051, 0.15); // 128 head + 1923 tail -> 16 tail partitions
    let fft = SimdFixedFftBackend::new(SimdBackend::detect_or_baseline());
    let backend = SimdBackend::detect_or_baseline();

    // Test delayed impulses hitting every callback phase (0, 1, 2, 3) and boundary
    for &delay in &[0usize, 31, 32, 63, 64, 95, 96, 127, 128, 129, 255, 256] {
        let mut input = vec![0.0f32; 2560];
        input[delay] = 1.0;
        let reference = reference_convolve_f64(&ir, &input);

        let cfg = HybridConfig {
            head_len: 128,
            tail_block_size: 128,
            max_ir_len: ir.len(),
        };
        let req = HybridConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws_burst = vec![0.0f32; req.total_f32];
        let mut ws_spread = vec![0.0f32; req.total_f32];

        let mut c_burst = HybridConvolver::prepare(&ir, cfg, &mut ws_burst, backend, fft).unwrap();
        let mut c_spread =
            HybridConvolver::prepare(&ir, cfg, &mut ws_spread, backend, fft).unwrap();
        c_spread.set_tail_spreading(true).unwrap();

        let mut y_burst = vec![0.0f32; input.len()];
        let mut y_spread = vec![0.0f32; input.len()];
        for (i, (ob, os)) in input.as_chunks::<32>().0.iter().zip(
            y_burst
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(y_spread.as_chunks_mut::<32>().0.iter_mut()),
        ) {
            c_burst.process_block(i, ob).unwrap();
            c_spread.process_block(i, os).unwrap();
        }

        let err_ref = max_abs_diff(&reference, &y_spread);
        let err_vs_burst = max_abs_diff(&y_burst, &y_spread);
        assert!(
            err_ref < 5e-5 && err_vs_burst < 1e-6,
            "delay={delay}: err_ref={err_ref:.3e}, err_vs_burst={err_vs_burst:.3e}"
        );
    }
}
