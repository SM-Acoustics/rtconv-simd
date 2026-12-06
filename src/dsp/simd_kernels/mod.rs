// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar and `fearless_simd`-vectorized DSP kernels (100% safe, `no_std`).
//!
//! Kernels provided:
//! - Real dot product (FIR inner loop) — scalar reference and SIMD (`S::f32s` + FMA `mul_add`).
//! - Block-dispatched direct FIR loop — dispatches `Level` once per audio block rather than per sample.
//! - Split-complex (SoA) Complex Multiply-Accumulate (CMAC) — scalar reference and SIMD (`mul_add`/`mul_sub`).
//! - Block-dispatched FDL accumulation — dispatches `Level` once per partitioned FFT block.

mod cmac_basic;
mod cmac_fdl_scalar;
mod cmac_fdl_simd;
mod cmac_fdl_tiled;
mod dot;
#[cfg(test)]
mod tests;

pub use cmac_basic::{cmac_scalar, cmac_simd};
pub use cmac_fdl_scalar::{cmac_fdl_range_scalar, cmac_fdl_scalar};
pub use cmac_fdl_simd::{cmac_fdl_range_simd, cmac_fdl_simd};
pub use dot::{
    dot_product_scalar, dot_product_simd, dot_two_segments_simd, fir_block_scalar, fir_block_simd,
};

/// Magnitude below which `f32` input samples and filter coefficients are flushed to zero:
/// `2^-63` (`1.08e-19`, approx. -379 dBFS), ensuring every non-zero product stays normal (`>= 2^-126`).
pub const DENORMAL_GUARD: f32 = f32::from_bits(0x2000_0000);

/// Returns `0.0` when `|x| < DENORMAL_GUARD`, otherwise `x` (`NaN` and infinities pass through).
#[inline(always)]
pub fn flush_tiny(x: f32) -> f32 {
    if x.abs() < DENORMAL_GUARD { 0.0 } else { x }
}

/// Copies `src` into `dst` (up to the shorter length) applying [`flush_tiny`].
#[inline]
pub fn copy_flush_tiny(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = flush_tiny(s);
    }
}

/// Applies [`flush_tiny`] in place (used on coefficients and pre-transformed spectra).
#[inline]
pub fn flush_tiny_in_place(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = flush_tiny(*v);
    }
}
