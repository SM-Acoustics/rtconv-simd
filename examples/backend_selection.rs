// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Explicit SIMD backend and FFT engine inspection (`Backend` and `RtFft`).
//!
//! Run with: `cargo run --all-features --example backend_selection`

use rtconv_simd::fft::{Backend, FftEngine, FftSize, RtFft};

fn describe<F: FftEngine>(fft: &F) {
    println!(
        "  - {} (simd={}, staged={}, scratch_256={} B, scratch_4096={} B, steps_4096={}+{})",
        fft.name(),
        fft.is_simd(),
        fft.supports_staged(),
        fft.scratch_len(FftSize::N256) * 4,
        fft.scratch_len(FftSize::N4096) * 4,
        fft.forward_steps(FftSize::N4096),
        fft.inverse_steps(FftSize::N4096),
    );
}

fn main() {
    let scalar = Backend::scalar();
    let baseline = Backend::baseline();
    let detected = Backend::auto();

    println!(
        "SIMD backends: scalar={} (active={}), baseline={} (active={}), detected={} (active={})",
        scalar.name(),
        scalar.is_simd(),
        baseline.name(),
        baseline.is_simd(),
        detected.name(),
        detected.is_simd()
    );

    println!("FFT engines:");
    for backend in [scalar, baseline, detected] {
        describe(&RtFft::with_backend(backend.into()));
    }
}
