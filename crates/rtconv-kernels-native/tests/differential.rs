// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Differential tests: the native (pffft) transforms and spectral product against an `f64`
//! reference, side by side with the two Rust backends of `rtconv-simd` (`MicroFftBackend`, the
//! scalar one, and `SimdFixedFftBackend`, the `fearless_simd` one). Bit equality is not expected
//! and not asserted; the error of each backend is printed (`-- --nocapture`) and the native one is
//! bounded in absolute terms and relative to the scalar Rust backend.

#![cfg(feature = "native-kernels")]

mod common;

use common::*;
use rtconv_kernels_native::{AlignedBuf, Direction, Layout, RealFft, Setup, simd_arch, simd_lanes};
use rtconv_simd::dsp::simd_kernels::cmac_scalar;
use rtconv_simd::{
    FftBackend, FftSize, MicroFftBackend, SimdBackend, SimdFixedFftBackend, UniformConfig,
    UniformConvolver,
};

const POW2: [usize; 9] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
/// Sizes with factors 3 and 5, valid for pffft but not for the repository's engines.
const MIXED: [usize; 8] = [32, 96, 160, 192, 288, 384, 480, 1440];

/// Tolerances, set from measurements (x86-64, pffft `SSE1` path, 110 cases: forward, inverse,
/// round trip, spectral product, circular and partitioned convolution; `-- --nocapture` prints
/// them). The native result had at least 132.8 dB SNR against the `f64` reference (f32 itself
/// gives about 140 dB); the floor leaves 12.8 dB, enough to ignore a platform's rounding but not
/// a wrong scale, a dropped bin or a precision loss ...
const MIN_SNR_DB: f64 = 120.0;
/// ... and the native result was at worst 3.3 dB below the scalar Rust backend (and up to 4.6 dB
/// above it); it must stay within 6 dB.
const MAX_LOSS_VS_SCALAR_DB: f64 = 6.0;

fn rust_simd() -> SimdFixedFftBackend {
    SimdFixedFftBackend::new(SimdBackend::detect_or_baseline())
}

fn native_forward_ordered(x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = x.len();
    let mut fft = RealFft::new(n).unwrap();
    let input = aligned_from(x);
    let mut out = AlignedBuf::zeroed(n).unwrap();
    fft.transform(
        Layout::Ordered,
        Direction::Forward,
        input.as_slice(),
        out.as_mut_slice(),
    )
    .unwrap();
    ordered_to_soa(out.as_slice())
}

fn rust_forward(fft: &impl FftBackend, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let size = FftSize::from_len(x.len()).unwrap();
    let bins = size.spectrum_bins();
    let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
    let mut scratch = vec![0.0; fft.scratch_len_f32(size)];
    fft.rfft_forward(size, x, &mut re, &mut im, &mut scratch)
        .unwrap();
    (re, im)
}

fn rust_inverse(fft: &impl FftBackend, re: &[f32], im: &[f32]) -> Vec<f32> {
    let size = FftSize::from_len(2 * (re.len() - 1)).unwrap();
    let mut time = vec![0.0; size.len()];
    let mut scratch = vec![0.0; fft.scratch_len_f32(size)];
    fft.rfft_inverse(size, re, im, &mut time, &mut scratch)
        .unwrap();
    time
}

fn native_roundtrip(layout: Layout, x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut fft = RealFft::new(n).unwrap();
    let input = aligned_from(x);
    let mut spectrum = AlignedBuf::zeroed(n).unwrap();
    let mut back = AlignedBuf::zeroed(n).unwrap();
    fft.transform(
        layout,
        Direction::Forward,
        input.as_slice(),
        spectrum.as_mut_slice(),
    )
    .unwrap();
    fft.transform(
        layout,
        Direction::Backward,
        spectrum.as_slice(),
        back.as_mut_slice(),
    )
    .unwrap();
    let scale = 1.0 / n as f32;
    back.as_slice().iter().map(|&v| v * scale).collect()
}

#[test]
fn forward_ordered_matches_the_f64_reference_next_to_both_rust_backends() {
    let (micro, simd) = (MicroFftBackend::new(), rust_simd());
    println!(
        "native: pffft {} ({} lanes, C compiler family {}) | rust-simd: {} | scalar: {}",
        simd_arch(),
        simd_lanes(),
        rtconv_kernels_native_sys::C_COMPILER_FAMILY,
        simd.name(),
        micro.name()
    );
    for &n in &POW2 {
        for (name, x) in signals(n) {
            let (rr, ri) = rfft_ref(&x);
            let reference = concat(&rr, &ri);
            let (nr, ni) = native_forward_ordered(&x);
            let (sr, si) = rust_forward(&micro, &x);
            let (vr, vi) = rust_forward(&simd, &x);
            let native = metrics(&spectrum_vec(&nr, &ni), &reference);
            let scalar = metrics(&spectrum_vec(&sr, &si), &reference);
            let simd_m = metrics(&spectrum_vec(&vr, &vi), &reference);
            println!(
                "fwd n={n:5} {name:11} snr dB native {:6.1} scalar {:6.1} simd {:6.1} | max abs native {:.2e} scalar {:.2e} simd {:.2e}",
                native.snr_db,
                scalar.snr_db,
                simd_m.snr_db,
                native.max_abs,
                scalar.max_abs,
                simd_m.max_abs
            );
            assert!(native.snr_db >= MIN_SNR_DB, "n={n} {name}: {native:?}");
            assert!(
                native.snr_db + MAX_LOSS_VS_SCALAR_DB >= scalar.snr_db.min(MIN_SNR_DB + 40.0),
                "n={n} {name}: native {native:?} vs scalar {scalar:?}"
            );
        }
    }
}

#[test]
fn backward_ordered_matches_the_f64_reference_next_to_both_rust_backends() {
    let (micro, simd) = (MicroFftBackend::new(), rust_simd());
    for &n in &POW2 {
        let x = random_signal(100 + n as u64, n);
        let (rr, ri) = rfft_ref(&x);
        // The spectrum every backend is given: the reference rounded to f32, DC/Nyquist real.
        let sr: Vec<f32> = rr.iter().map(|&v| v as f32).collect();
        let mut si: Vec<f32> = ri.iter().map(|&v| v as f32).collect();
        let half = n / 2;
        (si[0], si[half]) = (0.0, 0.0);
        let reference = irfft_ref(&to_f64(&sr), &to_f64(&si));

        let mut fft = RealFft::new(n).unwrap();
        let packed = aligned_from(&soa_to_ordered(&sr, &si));
        let mut out = AlignedBuf::zeroed(n).unwrap();
        fft.transform(
            Layout::Ordered,
            Direction::Backward,
            packed.as_slice(),
            out.as_mut_slice(),
        )
        .unwrap();
        let scale = 1.0 / n as f32;
        let native: Vec<f32> = out.as_slice().iter().map(|&v| v * scale).collect();

        let m_native = metrics(&to_f64(&native), &reference);
        let m_scalar = metrics(&to_f64(&rust_inverse(&micro, &sr, &si)), &reference);
        let m_simd = metrics(&to_f64(&rust_inverse(&simd, &sr, &si)), &reference);
        println!(
            "inv n={n:5} snr dB native {:6.1} scalar {:6.1} simd {:6.1}",
            m_native.snr_db, m_scalar.snr_db, m_simd.snr_db
        );
        assert!(m_native.snr_db >= MIN_SNR_DB, "n={n}: {m_native:?}");
        assert!(
            m_native.snr_db + MAX_LOSS_VS_SCALAR_DB >= m_scalar.snr_db.min(MIN_SNR_DB + 40.0),
            "n={n}: native {m_native:?} vs scalar {m_scalar:?}"
        );
    }
}

#[test]
fn round_trip_recovers_the_signal_in_both_layouts_and_for_mixed_sizes() {
    for layout in [Layout::Ordered, Layout::Unordered] {
        for &n in POW2.iter().chain(&MIXED) {
            let x = random_signal(7 + n as u64, n);
            let y = native_roundtrip(layout, &x);
            let m = metrics(&to_f64(&y), &to_f64(&x));
            println!(
                "roundtrip {layout:?} n={n:5} snr dB {:6.1} max abs {:.2e}",
                m.snr_db, m.max_abs
            );
            assert!(m.snr_db >= MIN_SNR_DB, "{layout:?} n={n}: {m:?}");
        }
    }
}

#[test]
fn sizes_with_factors_three_and_five_match_the_exact_dft() {
    for &n in &MIXED {
        for (name, x) in signals(n) {
            let (rr, ri) = dft_naive(&x);
            let (nr, ni) = native_forward_ordered(&x);
            let m = metrics(&spectrum_vec(&nr, &ni), &concat(&rr, &ri));
            assert!(m.snr_db >= MIN_SNR_DB, "n={n} {name}: {m:?}");
        }
    }
}

#[test]
fn the_reference_fft_agrees_with_the_naive_dft() {
    // Guards the oracle itself.
    for n in [64usize, 256, 1024] {
        let x = random_signal(n as u64, n);
        let (fr, fi) = rfft_ref(&x);
        let (dr, di) = dft_naive(&x);
        let m = metrics(&concat(&fr, &fi), &concat(&dr, &di));
        assert!(m.snr_db > 250.0, "n={n}: {m:?}");
    }
}

#[test]
fn zconvolve_accumulate_matches_the_f64_reference_and_the_scalar_cmac() {
    for &n in &[64usize, 256, 2048] {
        for scaling in [1.0f32, 1.0 / n as f32, 0.37] {
            let setup = Setup::new_real(n).unwrap();
            let mut work = AlignedBuf::zeroed(n).unwrap();
            let (a, b, c) = (
                random_signal(1, n),
                random_signal(2, n),
                random_signal(3, n),
            );
            let mut spectrum = |x: &[f32]| {
                let input = aligned_from(x);
                let mut out = AlignedBuf::zeroed(n).unwrap();
                setup
                    .transform(
                        Layout::Unordered,
                        Direction::Forward,
                        input.as_slice(),
                        out.as_mut_slice(),
                        work.as_mut_slice(),
                    )
                    .unwrap();
                out
            };
            let (ua, ub, mut uab) = (spectrum(&a), spectrum(&b), spectrum(&c));
            setup
                .zconvolve_accumulate(ua.as_slice(), ub.as_slice(), uab.as_mut_slice(), scaling)
                .unwrap();
            let mut ordered = AlignedBuf::zeroed(n).unwrap();
            setup
                .reorder(Direction::Forward, uab.as_slice(), ordered.as_mut_slice())
                .unwrap();
            let (nr, ni) = ordered_to_soa(ordered.as_slice());

            // f64 reference: C + s * A * B, bin by bin (DC and Nyquist are real).
            let ((ar, ai), (br, bi), (cr, ci)) = (rfft_ref(&a), rfft_ref(&b), rfft_ref(&c));
            let s = f64::from(scaling);
            let bins = n / 2 + 1;
            let ref_re: Vec<f64> = (0..bins)
                .map(|k| cr[k] + s * (ar[k] * br[k] - ai[k] * bi[k]))
                .collect();
            let ref_im: Vec<f64> = (0..bins)
                .map(|k| ci[k] + s * (ar[k] * bi[k] + ai[k] * br[k]))
                .collect();
            let reference = concat(&ref_re, &ref_im);

            // Scalar Rust: the repository's `cmac_scalar` on `MicroFftBackend` spectra.
            let micro = MicroFftBackend::new();
            let ((sar, sai), (sbr, sbi), (scr, sci)) = (
                rust_forward(&micro, &a),
                rust_forward(&micro, &b),
                rust_forward(&micro, &c),
            );
            let (mut pr, mut pi) = (vec![0.0f32; bins], vec![0.0f32; bins]);
            cmac_scalar(&mut pr, &mut pi, &sar, &sai, &sbr, &sbi);
            let scalar_re: Vec<f32> = (0..bins).map(|k| scr[k] + scaling * pr[k]).collect();
            let scalar_im: Vec<f32> = (0..bins).map(|k| sci[k] + scaling * pi[k]).collect();

            let native = metrics(&spectrum_vec(&nr, &ni), &reference);
            let scalar = metrics(&spectrum_vec(&scalar_re, &scalar_im), &reference);
            println!(
                "zconv n={n:5} scaling {scaling:.4} snr dB native {:6.1} scalar-cmac {:6.1}",
                native.snr_db, scalar.snr_db
            );
            assert!(native.snr_db >= MIN_SNR_DB, "n={n} s={scaling}: {native:?}");
            assert!(
                native.snr_db + MAX_LOSS_VS_SCALAR_DB >= scalar.snr_db.min(MIN_SNR_DB + 40.0),
                "n={n} s={scaling}: native {native:?} vs scalar {scalar:?}"
            );
        }
    }
}

#[test]
fn circular_convolution_pipeline_matches_the_f64_reference() {
    for &n in &[64usize, 512, 4096] {
        let setup = Setup::new_real(n).unwrap();
        let mut work = AlignedBuf::zeroed(n).unwrap();
        let (x, h) = (random_signal(11, n), random_signal(12, n));
        let mut fwd = |s: &[f32]| {
            let input = aligned_from(s);
            let mut out = AlignedBuf::zeroed(n).unwrap();
            setup
                .transform(
                    Layout::Unordered,
                    Direction::Forward,
                    input.as_slice(),
                    out.as_mut_slice(),
                    work.as_mut_slice(),
                )
                .unwrap();
            out
        };
        let (ux, uh) = (fwd(&x), fwd(&h));
        let mut acc = AlignedBuf::zeroed(n).unwrap();
        // `1 / N` folded into the product: no separate normalization pass.
        setup
            .zconvolve_accumulate(
                ux.as_slice(),
                uh.as_slice(),
                acc.as_mut_slice(),
                1.0 / n as f32,
            )
            .unwrap();
        let mut y = AlignedBuf::zeroed(n).unwrap();
        setup
            .transform(
                Layout::Unordered,
                Direction::Backward,
                acc.as_slice(),
                y.as_mut_slice(),
                work.as_mut_slice(),
            )
            .unwrap();

        let (xr, xi) = rfft_ref(&x);
        let (hr, hi) = rfft_ref(&h);
        let yr: Vec<f64> = (0..xr.len())
            .map(|k| xr[k] * hr[k] - xi[k] * hi[k])
            .collect();
        let yi: Vec<f64> = (0..xr.len())
            .map(|k| xr[k] * hi[k] + xi[k] * hr[k])
            .collect();
        let reference = irfft_ref(&yr, &yi);
        let m = metrics(&to_f64(y.as_slice()), &reference);
        println!("circular n={n:5} snr dB {:6.1}", m.snr_db);
        assert!(m.snr_db >= MIN_SNR_DB, "n={n}: {m:?}");
    }
}

/// The uniform partitioned overlap-save scheme of `UniformConvolver`, built from the native
/// unordered primitives: forward FFT per block, one spectral product per partition accumulated
/// into one spectrum, one inverse FFT. Zero allocation per block (all buffers made up front).
fn native_partitioned(ir: &[f32], x: &[f32], block: usize) -> Vec<f32> {
    let n = 2 * block;
    let partitions = ir.len().div_ceil(block);
    let mut fft = RealFft::new(n).unwrap();
    let scaling = 1.0 / n as f32;
    let mut frame = AlignedBuf::zeroed(n).unwrap();
    let mut time = AlignedBuf::zeroed(n).unwrap();
    let mut acc = AlignedBuf::zeroed(n).unwrap();
    let ir_spec: Vec<AlignedBuf> = (0..partitions)
        .map(|p| {
            let chunk = &ir[p * block..((p + 1) * block).min(ir.len())];
            frame.as_mut_slice().fill(0.0);
            frame.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);
            let mut spec = AlignedBuf::zeroed(n).unwrap();
            fft.transform(
                Layout::Unordered,
                Direction::Forward,
                frame.as_slice(),
                spec.as_mut_slice(),
            )
            .unwrap();
            spec
        })
        .collect();
    let mut fdl: Vec<AlignedBuf> = (0..partitions)
        .map(|_| AlignedBuf::zeroed(n).unwrap())
        .collect();
    let mut prev = vec![0.0f32; block];
    let mut head = 0usize;
    let mut out = Vec::with_capacity(x.len());
    for chunk in x.chunks_exact(block) {
        frame.as_mut_slice()[..block].copy_from_slice(&prev);
        frame.as_mut_slice()[block..].copy_from_slice(chunk);
        prev.copy_from_slice(chunk);
        head = (head + 1) % partitions;
        fft.transform(
            Layout::Unordered,
            Direction::Forward,
            frame.as_slice(),
            fdl[head].as_mut_slice(),
        )
        .unwrap();
        acc.as_mut_slice().fill(0.0);
        for (p, h) in ir_spec.iter().enumerate() {
            let slot = (head + partitions - p) % partitions;
            fft.setup()
                .zconvolve_accumulate(
                    fdl[slot].as_slice(),
                    h.as_slice(),
                    acc.as_mut_slice(),
                    scaling,
                )
                .unwrap();
        }
        fft.transform(
            Layout::Unordered,
            Direction::Backward,
            acc.as_slice(),
            time.as_mut_slice(),
        )
        .unwrap();
        out.extend_from_slice(&time.as_slice()[block..]);
    }
    out
}

fn rust_partitioned(
    ir: &[f32],
    x: &[f32],
    block: usize,
    simd: SimdBackend,
    fft: impl FftBackend,
) -> Vec<f32> {
    let cfg = UniformConfig {
        block_size: block,
        max_ir_len: ir.len(),
    };
    let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut workspace = vec![0.0f32; req.total_f32];
    let mut conv = UniformConvolver::prepare(ir, cfg, &mut workspace, simd, fft).unwrap();
    let mut out = vec![0.0f32; x.len()];
    for (input, output) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
        conv.process_block(input, output).unwrap();
    }
    out
}

#[test]
fn partitioned_convolution_matches_direct_convolution_next_to_both_rust_engines() {
    // (block size, partitions, blocks of input, samples missing from the last partition)
    for (block, partitions, blocks, cut) in [
        (128usize, 24usize, 40usize, 7usize),
        (1024, 8, 16, 100),
        (32, 40, 120, 1),
    ] {
        let ir: Vec<f32> = random_signal(21, partitions * block - cut)
            .iter()
            .enumerate()
            .map(|(i, v)| v * (-(i as f32) / (partitions * block) as f32 * 3.0).exp())
            .collect();
        let x = random_signal(22, blocks * block);
        let reference = direct_conv_f64(&ir, &x, x.len());

        let native = native_partitioned(&ir, &x, block);
        let scalar = rust_partitioned(
            &ir,
            &x,
            block,
            SimdBackend::scalar(),
            MicroFftBackend::new(),
        );
        let simd_backend = SimdBackend::detect_or_baseline();
        let simd = rust_partitioned(
            &ir,
            &x,
            block,
            simd_backend,
            SimdFixedFftBackend::new(simd_backend),
        );

        let m_native = metrics(&to_f64(&native), &reference);
        let m_scalar = metrics(&to_f64(&scalar), &reference);
        let m_simd = metrics(&to_f64(&simd), &reference);
        println!(
            "partitioned B={block:4} P={partitions:2} snr dB native {:6.1} scalar {:6.1} simd {:6.1} | max abs native {:.2e} scalar {:.2e} simd {:.2e}",
            m_native.snr_db,
            m_scalar.snr_db,
            m_simd.snr_db,
            m_native.max_abs,
            m_scalar.max_abs,
            m_simd.max_abs
        );
        assert!(m_native.snr_db >= MIN_SNR_DB, "B={block}: {m_native:?}");
        assert!(
            m_native.snr_db + MAX_LOSS_VS_SCALAR_DB >= m_scalar.snr_db.min(MIN_SNR_DB + 40.0),
            "B={block}: native {m_native:?} vs scalar {m_scalar:?}"
        );
    }
}

#[test]
fn in_place_transform_is_bit_identical_to_out_of_place() {
    for &n in POW2.iter().chain(&MIXED) {
        let setup = Setup::new_real(n).unwrap();
        let mut work = AlignedBuf::zeroed(n).unwrap();
        let x = aligned_from(&random_signal(n as u64 + 50, n));
        for layout in [Layout::Ordered, Layout::Unordered] {
            for direction in [Direction::Forward, Direction::Backward] {
                let mut out = AlignedBuf::zeroed(n).unwrap();
                setup
                    .transform(
                        layout,
                        direction,
                        x.as_slice(),
                        out.as_mut_slice(),
                        work.as_mut_slice(),
                    )
                    .unwrap();
                let mut same = aligned_from(x.as_slice());
                setup
                    .transform_in_place(layout, direction, same.as_mut_slice(), work.as_mut_slice())
                    .unwrap();
                assert!(
                    out.as_slice()
                        .iter()
                        .zip(same.as_slice())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n={n} {layout:?} {direction:?}"
                );
            }
        }
    }
}

/// Pins the documented scale of the raw calls: nothing is normalized, on any path. Only the
/// `NativeFft` adapter applies `1 / N` (`tests/backend_contract.rs`).
#[test]
fn raw_transforms_are_not_normalized_on_any_path() {
    for &n in &[64usize, 1024] {
        let setup = Setup::new_real(n).unwrap();
        let mut real_fft = RealFft::new(n).unwrap();
        let mut work = AlignedBuf::zeroed(n).unwrap();
        let x = random_signal(n as u64, n);
        let expected: Vec<f64> = x.iter().map(|&v| f64::from(v) * n as f64).collect();
        for layout in [Layout::Ordered, Layout::Unordered] {
            let input = aligned_from(&x);
            let mut spectrum = AlignedBuf::zeroed(n).unwrap();
            let mut y = AlignedBuf::zeroed(n).unwrap();

            // Setup, out of place.
            setup
                .transform(
                    layout,
                    Direction::Forward,
                    input.as_slice(),
                    spectrum.as_mut_slice(),
                    work.as_mut_slice(),
                )
                .unwrap();
            setup
                .transform(
                    layout,
                    Direction::Backward,
                    spectrum.as_slice(),
                    y.as_mut_slice(),
                    work.as_mut_slice(),
                )
                .unwrap();
            let m = metrics(&to_f64(y.as_slice()), &expected);
            assert!(m.snr_db >= MIN_SNR_DB, "Setup {layout:?} n={n}: {m:?}");

            // Setup, in place.
            let mut buf = aligned_from(&x);
            for direction in [Direction::Forward, Direction::Backward] {
                setup
                    .transform_in_place(layout, direction, buf.as_mut_slice(), work.as_mut_slice())
                    .unwrap();
            }
            let m = metrics(&to_f64(buf.as_slice()), &expected);
            assert!(m.snr_db >= MIN_SNR_DB, "in place {layout:?} n={n}: {m:?}");

            // RealFft.
            real_fft
                .transform(
                    layout,
                    Direction::Forward,
                    input.as_slice(),
                    spectrum.as_mut_slice(),
                )
                .unwrap();
            real_fft
                .transform(
                    layout,
                    Direction::Backward,
                    spectrum.as_slice(),
                    y.as_mut_slice(),
                )
                .unwrap();
            let m = metrics(&to_f64(y.as_slice()), &expected);
            assert!(m.snr_db >= MIN_SNR_DB, "RealFft {layout:?} n={n}: {m:?}");
        }
    }
}

#[test]
fn special_values_never_crash_and_results_are_deterministic() {
    for n in [64usize, 256, 2048] {
        let mut fft = RealFft::new(n).unwrap();
        let mut run = |x: &[f32]| {
            let input = aligned_from(x);
            let mut out = AlignedBuf::zeroed(n).unwrap();
            fft.transform(
                Layout::Ordered,
                Direction::Forward,
                input.as_slice(),
                out.as_mut_slice(),
            )
            .unwrap();
            out.as_slice().to_vec()
        };
        assert!(run(&vec![0.0; n]).iter().all(|&v| v == 0.0), "zeros n={n}");

        let mut nan = vec![0.25; n];
        nan[5] = f32::NAN;
        assert!(
            run(&nan).iter().any(|v| v.is_nan()),
            "NaN must reach the output, n={n}"
        );

        let mut inf = vec![0.25; n];
        inf[3] = f32::INFINITY;
        assert!(
            run(&inf).iter().any(|v| !v.is_finite()),
            "Inf must reach the output, n={n}"
        );

        // Subnormals are not flushed by pffft (the engines flush at their boundaries).
        assert!(
            run(&vec![1.0e-40; n]).iter().all(|v| v.is_finite()),
            "subnormal n={n}"
        );
        // Overflow to infinity is allowed; a crash is not.
        let _ = run(&vec![f32::MAX; n]);

        let x = random_signal(9, n);
        let (first, second) = (run(&x), run(&x));
        assert!(
            first
                .iter()
                .zip(&second)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "not deterministic, n={n}"
        );
    }
}

#[test]
fn one_setup_shared_by_four_threads_gives_bit_identical_results() {
    let n = 1024;
    let setup = Setup::new_real(n).unwrap();
    let x = random_signal(31, n);
    let transform = |setup: &Setup| {
        let input = aligned_from(&x);
        let mut out = AlignedBuf::zeroed(n).unwrap();
        let mut work = AlignedBuf::zeroed(n).unwrap();
        for _ in 0..200 {
            setup
                .transform(
                    Layout::Ordered,
                    Direction::Forward,
                    input.as_slice(),
                    out.as_mut_slice(),
                    work.as_mut_slice(),
                )
                .unwrap();
        }
        out.as_slice().to_vec()
    };
    let baseline = transform(&setup);
    let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4).map(|_| scope.spawn(|| transform(&setup))).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (t, r) in results.iter().enumerate() {
        assert!(
            r.iter()
                .zip(&baseline)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "thread {t} differs"
        );
    }
}
