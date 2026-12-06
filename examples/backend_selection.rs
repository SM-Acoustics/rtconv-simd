// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Explicit SIMD and FFT backend inspection (`Backend`, `RtFft`, and `MicroFft`).
//!
//! Run with: `cargo run --all-features --example backend_selection`

use rtconv_simd::fft::{Backend, FftEngine, FftSize, MicroFft, RtFft};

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

    let micro = MicroFft::new();
    let simd_fft = RtFft::new(detected);
    println!(
        "FFT backends:\n  - {} (simd={}, scratch_256={} B, scratch_4096={} B)\n  - {} (simd={}, scratch_256={} B, scratch_4096={} B)",
        micro.name(),
        micro.is_simd_accelerated(),
        micro.scratch_len_f32(FftSize::N256) * 4,
        micro.scratch_len_f32(FftSize::N4096) * 4,
        simd_fft.name(),
        simd_fft.is_simd_accelerated(),
        simd_fft.scratch_len_f32(FftSize::N256) * 4,
        simd_fft.scratch_len_f32(FftSize::N4096) * 4,
    );
}
