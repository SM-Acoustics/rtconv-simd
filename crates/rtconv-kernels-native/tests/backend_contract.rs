// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! The `FftEngine` contract for every backend this build can select, and the selection rules.
//! Builds and runs both with and without `native-kernels`.

mod common;

use common::*;
use rtconv_kernels_native::{
    AnyFft, Backend, BackendChoice, BackendKind, NATIVE_KERNELS_COMPILED, select,
};
use rtconv_simd::ConvError;
use rtconv_simd::fft::{Backend as SimdBackend, FftEngine, FftSize, RtFft};

const SENTINEL: f32 = 7.0;
const MIN_SNR_DB: f64 = 120.0;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn auto_is_rust_simd_whether_or_not_native_is_compiled() {
    // The rule of `BackendChoice`: changing it needs numbers from more than one CPU
    // (`docs/NATIVE_KERNELS.md`).
    let auto = select(BackendChoice::Auto).unwrap();
    let rust_simd = select(BackendChoice::RustSimd).unwrap();
    assert_eq!(auto.fft.kind(), BackendKind::RustSimd);
    assert_eq!(auto.fft.name(), rust_simd.fft.name());
    assert_eq!(auto.simd.name(), rust_simd.simd.name());
    assert_eq!(BackendChoice::default(), BackendChoice::Auto);
}

#[test]
fn native_is_explicit_and_never_falls_back_silently() {
    let expected = if NATIVE_KERNELS_COMPILED {
        Ok(BackendKind::Native)
    } else {
        Err(ConvError::BackendUnavailable)
    };
    assert_eq!(
        select(BackendChoice::Native).map(|backend| backend.fft.kind()),
        expected
    );
}

#[test]
fn scalar_selects_the_scalar_kernels_too() {
    let backend = select(BackendChoice::Scalar).unwrap();
    assert_eq!(backend.fft.kind(), BackendKind::Scalar);
    assert!(backend.simd.is_scalar());
    assert!(!select(BackendChoice::RustSimd).unwrap().simd.is_scalar());
}

#[test]
fn a_backend_can_move_to_the_audio_thread() {
    fn assert_send<T: Send + Sync>() {}
    assert_send::<AnyFft>();
    assert_send::<Backend>();
}

/// Bits of the spectrum after running every forward step of `fft`.
fn staged_forward(fft: &dyn FftEngine, size: FftSize, x: &[f32]) -> [Vec<u32>; 2] {
    let bins = size.bins();
    let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
    let mut scratch = vec![0.0; fft.scratch_len(size)];
    for step in 0..fft.forward_steps(size) {
        fft.forward_step(size, step, x, &mut re, &mut im, &mut scratch)
            .unwrap();
    }
    [bits(&re), bits(&im)]
}

/// Bits of the signal after running every inverse step of `fft`.
fn staged_inverse(fft: &dyn FftEngine, size: FftSize, re: &[f32], im: &[f32]) -> Vec<u32> {
    let (mut re, mut im) = (re.to_vec(), im.to_vec());
    let mut time = vec![0.0; size.len()];
    let mut scratch = vec![0.0; fft.scratch_len(size)];
    for step in 0..fft.inverse_steps(size) {
        fft.inverse_step(size, step, &mut re, &mut im, &mut time, &mut scratch)
            .unwrap();
    }
    bits(&time)
}

/// A default method left unforwarded would silently turn the staged transform off. Both Rust
/// backends are `RtFft` (scalar and SIMD) and stage; pffft does not.
#[test]
fn any_fft_forwards_the_staged_transform_of_the_rust_backends() {
    let simd = RtFft::with_backend(SimdBackend::detect_or_baseline().into());
    let scalar = RtFft::scalar();
    for (any, direct) in [
        (AnyFft::RustSimd(simd), simd),
        (AnyFft::Scalar(scalar), scalar),
    ] {
        assert_any_fft_forwards_staged(&any, &direct);
    }
    for choice in choices() {
        let backend = select(choice).unwrap();
        let staged = matches!(
            backend.fft.kind(),
            BackendKind::RustSimd | BackendKind::Scalar
        );
        assert_eq!(backend.fft.supports_staged(), staged, "{choice:?}");
        if !staged {
            assert_eq!(backend.fft.forward_steps(FftSize::N1024), 1);
            assert_eq!(backend.fft.inverse_steps(FftSize::N1024), 1);
        }
    }
}

fn assert_any_fft_forwards_staged(any: &AnyFft, direct: &RtFft) {
    assert!(any.supports_staged());
    for size in FftSize::ALL {
        let (n, bins) = (size.len(), size.bins());
        assert!(any.forward_steps(size) > 1);
        assert_eq!(any.forward_steps(size), direct.forward_steps(size));
        assert_eq!(any.inverse_steps(size), direct.inverse_steps(size));
        let x = random_signal(size.len() as u64, n);
        assert_eq!(
            staged_forward(any, size, &x),
            staged_forward(direct, size, &x),
            "forward n={n}"
        );
        let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
        let mut scratch = vec![0.0; n];
        direct
            .forward(size, &x, &mut re, &mut im, &mut scratch)
            .unwrap();
        assert_eq!(
            staged_inverse(any, size, &re, &im),
            staged_inverse(direct, size, &re, &im),
            "inverse n={n}"
        );
    }
}

#[test]
fn every_backend_keeps_the_spectrum_layout_and_normalizes_the_inverse() {
    for choice in choices() {
        let fft = select(choice).unwrap().fft;
        for size in FftSize::ALL {
            let (n, bins) = (size.len(), size.bins());
            assert!(fft.supports_size(size), "{choice:?} n={n}");
            let x = random_signal(3 + n as u64, n);
            // Spectrum slices longer than the contract: the tail must stay untouched.
            let (mut re, mut im) = (vec![SENTINEL; bins + 3], vec![SENTINEL; bins + 3]);
            let mut scratch = vec![0.0; fft.scratch_len(size)];
            fft.forward(size, &x, &mut re, &mut im, &mut scratch)
                .unwrap();
            assert_eq!((im[0], im[bins - 1]), (0.0, 0.0), "{choice:?} n={n}");
            assert!(
                re[bins..].iter().chain(&im[bins..]).all(|&v| v == SENTINEL),
                "{choice:?} n={n}: wrote past the last bin"
            );
            let (rr, ri) = rfft_ref(&x);
            let forward = metrics(&spectrum_vec(&re[..bins], &im[..bins]), &concat(&rr, &ri));
            assert!(
                forward.snr_db >= MIN_SNR_DB,
                "{choice:?} n={n}: {forward:?}"
            );

            let mut y = vec![0.0; n];
            fft.inverse(size, &re, &im, &mut y, &mut scratch).unwrap();
            // inverse(forward(x)) = x: a gain of N (unnormalized) would give a negative SNR.
            let roundtrip = metrics(&to_f64(&y), &to_f64(&x));
            assert!(
                roundtrip.snr_db >= MIN_SNR_DB,
                "{choice:?} n={n}: {roundtrip:?}"
            );

            // The imaginary parts of DC and Nyquist are out of the contract and ignored.
            let (mut im_dirty, mut y_dirty) = (im.clone(), vec![0.0; n]);
            (im_dirty[0], im_dirty[bins - 1]) = (123.0, -456.0);
            fft.inverse(size, &re, &im_dirty, &mut y_dirty, &mut scratch)
                .unwrap();
            assert_eq!(bits(&y), bits(&y_dirty), "{choice:?} n={n}");
        }
    }
}

#[test]
fn bad_lengths_get_the_same_errors_as_the_reference_backend() {
    let size = FftSize::N256;
    let (n, bins) = (size.len(), size.bins());
    let reference = RtFft::scalar();
    let x = vec![0.0f32; n + 1];

    // (time length, re length, im length) with one of them wrong.
    let cases = [
        (n - 1, bins, bins),
        (n + 1, bins, bins),
        (n, bins - 1, bins),
        (n, bins, 0),
    ];
    for choice in choices() {
        let fft = select(choice).unwrap().fft;
        for (time_len, re_len, im_len) in cases {
            let (mut re, mut im) = (vec![0.0; re_len], vec![0.0; im_len]);
            let mut scratch = vec![0.0; fft.scratch_len(size)];
            let mut other = vec![0.0; n];
            assert_eq!(
                fft.forward(size, &x[..time_len], &mut re, &mut im, &mut scratch),
                FftEngine::forward(
                    &reference,
                    size,
                    &x[..time_len],
                    &mut re,
                    &mut im,
                    &mut other
                ),
                "forward {choice:?} {time_len} {re_len} {im_len}"
            );
            let mut time = vec![0.0; time_len];
            assert_eq!(
                fft.inverse(size, &re, &im, &mut time, &mut scratch),
                FftEngine::inverse(&reference, size, &re, &im, &mut time, &mut other),
                "inverse {choice:?} {time_len} {re_len} {im_len}"
            );
        }
    }
}

#[test]
fn the_scratch_requirement_does_not_depend_on_where_the_slice_starts() {
    for choice in choices() {
        let fft = select(choice).unwrap().fft;
        for size in [FftSize::N64, FftSize::N1024] {
            let required = fft.scratch_len(size);
            let x = random_signal(9, size.len());
            let (mut re, mut im) = (vec![0.0; size.bins()], vec![0.0; size.bins()]);
            let mut backing = vec![0.0f32; required + 8];
            let mut first = None;
            for offset in 0..8 {
                fft.forward(
                    size,
                    &x,
                    &mut re,
                    &mut im,
                    &mut backing[offset..offset + required],
                )
                .unwrap();
                // Same result wherever the scratch starts.
                assert_eq!(*first.get_or_insert_with(|| bits(&re)), bits(&re));
                assert_eq!(
                    fft.forward(
                        size,
                        &x,
                        &mut re,
                        &mut im,
                        &mut backing[offset..offset + required - 1],
                    ),
                    Err(ConvError::WorkspaceTooSmall {
                        required,
                        provided: required - 1
                    }),
                    "{choice:?} offset {offset}"
                );
            }
        }
    }
}
