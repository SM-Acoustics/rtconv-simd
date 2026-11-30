// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Spectral measurement of the engines' output, independent of the oracle-null metric
//! (adversarial review, finding F07).
//!
//! `tests/aes17_audio_metrics.rs` measures `SNR = 10 log10(Σref² / Σ(ref − y)²)` against an exact
//! `f64` convolution; its `THD+N` is that same number with the sign changed, and its dynamic
//! range comes from the same residual at -60 dBFS. They are one measurement, not three. This
//! file measures what a spectrum analyzer would, from the engine output alone, with a coherently
//! sampled sine (an integer number of cycles in the analysis window, so no window is needed):
//!
//! - `THD`: harmonics 2..=10 of the fundamental, relative to the fundamental;
//! - `N`: everything that is not DC, the fundamental or those harmonics (noise, spurs, images);
//! - `THD+N`: everything but DC and the fundamental. `THD+N² = THD² + N²` by construction.
//!
//! The analyzer is validated first against signals with a known answer (a cubic nonlinearity with
//! a closed-form third harmonic, a tone in deterministic noise of known power), so a number
//! printed for an engine is not trusted unless the analyzer reproduces the closed forms.
//! Input quantization of the fixed-point stimuli is part of the measured output (it is a
//! property of the format), the engines' own error comes on top.

use std::f64::consts::PI;

/// Analysis window: coherent with the stimulus (`K0` cycles in `M` samples, `gcd = 1`).
const M: usize = 16_384;
const K0: usize = 349; // 349 / 16384 * 48 kHz = 1022.4 Hz, 10th harmonic at 10.2 kHz < Nyquist

#[derive(Clone, Copy, Debug)]
struct Spectrum {
    fundamental_ms: f64,
    thd_db: f64,
    noise_db: f64,
    thd_n_db: f64,
}

/// Spectral metrics of `y[..M]` (coherent window), relative to the fundamental at bin `K0`.
///
/// The fundamental and DC are removed **in the time domain** and the residual power is summed
/// directly, instead of subtracting two large powers: a subtraction of `Σy²` and the fundamental
/// power bottoms out near -155 dB in `f64`, which hides the error of a Q1.31 engine.
fn analyze(y: &[f64]) -> Spectrum {
    assert_eq!(y.len(), M);
    let bin = |v: &[f64], k: usize| -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &s) in v.iter().enumerate() {
            let a = 2.0 * PI * ((k * n) % M) as f64 / M as f64;
            re += s * a.cos();
            im -= s * a.sin();
        }
        (re, im)
    };
    let dc = bin(y, 0).0 / M as f64;
    let (fre, fim) = bin(y, K0);
    let fundamental_ms = 2.0 * (fre * fre + fim * fim) / (M as f64).powi(2);
    let residual: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(n, &s)| {
            let a = 2.0 * PI * ((K0 * n) % M) as f64 / M as f64;
            s - dc - 2.0 / M as f64 * (fre * a.cos() - fim * a.sin())
        })
        .collect();
    let thd_n_ms = residual.iter().map(|v| v * v).sum::<f64>() / M as f64;
    let harmonics_ms: f64 = (2..=10)
        .map(|h| {
            let (re, im) = bin(&residual, h * K0);
            2.0 * (re * re + im * im) / (M as f64).powi(2)
        })
        .sum();
    let noise_ms = (thd_n_ms - harmonics_ms).max(0.0);
    let db = |p: f64| 10.0 * (p / fundamental_ms).max(1e-300).log10();
    Spectrum {
        fundamental_ms,
        thd_db: db(harmonics_ms),
        noise_db: db(noise_ms),
        thd_n_db: db(thd_n_ms),
    }
}

fn sine(amp: f64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|n| amp * (2.0 * PI * ((K0 * n) % M) as f64 / M as f64).sin())
        .collect()
}

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// The analyzer reproduces the closed form of a cubic nonlinearity. `y = x + e·x³` with
/// `x = a sin θ` has `sin³θ = (3 sin θ − sin 3θ) / 4`: fundamental `a + 3 e a³/4`, third
/// harmonic `e a³ / 4`, nothing else.
#[test]
fn the_analyzer_reproduces_a_known_cubic_distortion() {
    for &(a, e) in &[(0.9f64, 1e-3f64), (0.5, 1e-2), (0.9, 1e-5)] {
        let y: Vec<f64> = sine(a, M).iter().map(|&x| x + e * x * x * x).collect();
        let s = analyze(&y);
        let fund = a + 0.75 * e * a.powi(3);
        let h3 = 0.25 * e * a.powi(3);
        let want = 20.0 * (h3 / fund).log10();
        assert!(
            (s.thd_db - want).abs() < 0.01,
            "a={a} e={e}: THD {:.3} dB, closed form {want:.3} dB",
            s.thd_db
        );
        // No noise was added: everything is in the harmonics.
        assert!(s.noise_db < s.thd_db - 100.0, "{s:?}");
        assert!((s.thd_n_db - s.thd_db).abs() < 0.01, "{s:?}");
    }
}

/// A tone in deterministic white noise of known power: `N` equals the noise-to-tone ratio and
/// `THD` stays at the level the harmonic bins pick up from white noise (9 bins out of M/2).
#[test]
fn the_analyzer_reproduces_the_power_of_added_noise() {
    let a = 0.5;
    let sigma = 1e-4; // RMS of the noise
    let mut rng = Lcg(0x1234_5678_9ABC_DEF1);
    let uniform_rms = (1.0f64 / 3.0).sqrt();
    let y: Vec<f64> = sine(a, M)
        .iter()
        .map(|&x| x + sigma * rng.unit() / uniform_rms)
        .collect();
    let s = analyze(&y);
    let want = 10.0 * (sigma * sigma / (a * a / 2.0)).log10();
    assert!(
        (s.noise_db - want).abs() < 0.5,
        "N {:.2} dB, expected {want:.2} dB",
        s.noise_db
    );
    // Independent of the noise: THD+N² = THD² + N² to rounding.
    let lin = |d: f64| 10f64.powf(d / 10.0);
    let sum = lin(s.thd_db) + lin(s.noise_db);
    assert!((10.0 * sum.log10() - s.thd_n_db).abs() < 0.01, "{s:?}");
    // Nine harmonic bins carry about 9 / (M/2) of the white noise power.
    let expected_thd = want + 10.0 * (9.0 / (M as f64 / 2.0)).log10();
    assert!(
        (s.thd_db - expected_thd).abs() < 6.0,
        "THD {:.1} dB, white-noise expectation {expected_thd:.1} dB",
        s.thd_db
    );
}

fn report_and_check(label: &str, level_db: f64, y: &[f64], max_thd_db: f64, max_noise_db: f64) {
    let s = analyze(y);
    println!(
        "SPECTRAL {label:<22} level {level_db:>6.1} dBFS | fundamental {:7.2} dBFS | THD {:7.2} dB | N {:7.2} dB | THD+N {:7.2} dB",
        10.0 * s.fundamental_ms.log10() + 3.0103,
        s.thd_db,
        s.noise_db,
        s.thd_n_db
    );
    assert!(
        s.thd_db < max_thd_db,
        "{label} {level_db} dBFS: THD {:.2} dB",
        s.thd_db
    );
    assert!(
        s.noise_db < max_noise_db,
        "{label} {level_db} dBFS: N {:.2} dB",
        s.noise_db
    );
    let lin = |d: f64| 10f64.powf(d / 10.0);
    assert!(
        (10.0 * (lin(s.thd_db) + lin(s.noise_db)).log10() - s.thd_n_db).abs() < 0.01,
        "{label}: THD+N is not the sum of THD and N"
    );
}

const SKIP: usize = 4096; // past the engine start-up and the filter support
// (level in dBFS, max THD in dB, max N in dB), each about 6 to 15 dB above the value measured on
// the Ryzen host (recorded in the comment of each test) so that only a real regression trips them.

#[test]
fn f32_uniform_engine_spectrum() {
    use rtconv_simd::{FftSize, SimdBackend, SimdFixedFftBackend, UniformConfig, UniformConvolver};
    let fft = SimdFixedFftBackend::new(SimdBackend::detect_or_baseline());
    let b = FftSize::N1024.half_len();
    // Sparse multi-partition filter, DC gain 0.85, delay of 100 samples for the main tap.
    let mut ir = vec![0.0f32; 2 * b + 77];
    ir[100] = 0.60;
    ir[b + 5] = 0.15;
    ir[2 * b + 76] = 0.10;
    let cfg = UniformConfig {
        block_size: b,
        max_ir_len: ir.len(),
    };
    let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
    // Measured: -1 dBFS THD -171.5 N -134.7; -60 dBFS THD -169.5 N -135.5.
    for &(level, max_thd, max_n) in &[(-1.0f64, -150.0f64, -120.0f64), (-60.0, -150.0, -120.0)] {
        let amp = 10f64.powf(level / 20.0);
        let x: Vec<f32> = sine(amp, SKIP + M).iter().map(|&v| v as f32).collect();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut conv =
            UniformConvolver::prepare(&ir, cfg, &mut ws, SimdBackend::detect_or_baseline(), fft)
                .unwrap();
        let mut y = vec![0.0f32; x.len()];
        for (i, o) in x.chunks_exact(b).zip(y.chunks_exact_mut(b)) {
            conv.process_block(i, o).unwrap();
        }
        let y: Vec<f64> = y[SKIP..SKIP + M].iter().map(|&v| v as f64).collect();
        report_and_check("f32 uniform N=2048", level, &y, max_thd, max_n);
    }
}

#[cfg(feature = "fixed-q15")]
#[test]
fn q15_uniform_engine_spectrum() {
    use rtconv_simd::{FixedQ15UniformConfig, FixedQ15UniformConvolver};
    let b = 256usize;
    let mut ir = vec![0i16; 2 * b];
    ir[100] = 20_000;
    ir[b + 5] = 5_000;
    ir[2 * b - 1] = 3_000;
    let cfg = FixedQ15UniformConfig {
        block_size: b,
        max_ir_len: ir.len(),
    };
    let req = FixedQ15UniformConvolver::memory_requirements(cfg).unwrap();
    // Measured: -1 dBFS THD -97.3 N -72.0; -60 dBFS THD -40.4 N -30.3 (16-bit input
    // quantization is part of both).
    for &(level, max_thd, max_n) in &[(-1.0f64, -85.0f64, -65.0f64), (-60.0, -30.0, -25.0)] {
        let amp = 10f64.powf(level / 20.0);
        let x: Vec<i16> = sine(amp, SKIP + M)
            .iter()
            .map(|&v| (v * 32768.0).round().clamp(-32767.0, 32767.0) as i16)
            .collect();
        let mut ws = vec![0i16; req.total_i16];
        let mut conv = FixedQ15UniformConvolver::prepare(&ir, cfg, &mut ws).unwrap();
        let mut y = vec![0i16; x.len()];
        for (i, o) in x.chunks_exact(b).zip(y.chunks_exact_mut(b)) {
            conv.process_block(i, o).unwrap();
        }
        assert_eq!(conv.saturation_count(), 0);
        let y: Vec<f64> = y[SKIP..SKIP + M]
            .iter()
            .map(|&v| v as f64 / 32768.0)
            .collect();
        report_and_check("q15 uniform B=256", level, &y, max_thd, max_n);
    }
}

#[cfg(rtconv_q31)]
#[test]
fn q31_hybrid_engine_spectrum() {
    use rtconv_simd::{FixedQ31HybridConfig, FixedQ31HybridConvolver};
    let b = 128usize;
    let mut ir = vec![0i32; 3 * b + 9];
    ir[40] = (0.60 * 2147483648.0) as i32;
    ir[b + 5] = (0.15 * 2147483648.0) as i32;
    ir[3 * b + 8] = (0.10 * 2147483648.0) as i32;
    let cfg = FixedQ31HybridConfig {
        head_len: b,
        tail_block_size: b,
        max_ir_len: ir.len(),
    };
    let req = FixedQ31HybridConvolver::memory_requirements(cfg).unwrap();
    // Measured: -1 dBFS THD -202.8 N -159.3; -60 dBFS THD -159.0 N -127.0.
    for &(level, max_thd, max_n) in &[(-1.0f64, -150.0f64, -145.0f64), (-60.0, -145.0, -115.0)] {
        let amp = 10f64.powf(level / 20.0);
        let x: Vec<i32> = sine(amp, SKIP + M)
            .iter()
            .map(|&v| {
                (v * 2147483648.0)
                    .round()
                    .clamp(-2147483647.0, 2147483647.0) as i32
            })
            .collect();
        let mut ws = vec![0i32; req.total_i32];
        let mut conv = FixedQ31HybridConvolver::prepare(&ir, cfg, &mut ws).unwrap();
        let mut y = vec![0i32; x.len()];
        conv.process_block(&x, &mut y).unwrap();
        assert_eq!(conv.saturation_count(), 0);
        let y: Vec<f64> = y[SKIP..SKIP + M]
            .iter()
            .map(|&v| v as f64 / 2147483648.0)
            .collect();
        report_and_check("q31 hybrid B=128", level, &y, max_thd, max_n);
    }
}
