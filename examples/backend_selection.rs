// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Explicit SIMD and FFT backend inspection (`SimdBackend`, `SimdFft`, and `MicroFft`).
//!
//! Run with: `cargo run --all-features --example backend_selection`

use rtconv_simd::{FftBackend, FftSize, MicroFft, SimdBackend, SimdFft};

fn main() {
    let scalar = SimdBackend::scalar();
    let baseline = SimdBackend::baseline();
    let detected = SimdBackend::detect_or_baseline();

    println!(
        "SIMD backends: scalar={} (active={}), baseline={} (active={}), detected={} (active={})",
        scalar.name(),
        scalar.is_simd_active(),
        baseline.name(),
        baseline.is_simd_active(),
        detected.name(),
        detected.is_simd_active()
    );

    let micro = MicroFft::new();
    let simd_fft = SimdFft::new(detected);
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
