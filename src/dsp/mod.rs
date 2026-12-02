// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Transforms and kernels the engines are built on; no algorithmic policy lives here.
//!
//! - [`backend`]: [`backend::SimdBackend`], the SIMD level chosen once at preparation time.
//! - [`fft`]: the [`fft::FftBackend`] contract and the portable `microfft` backend.
//! - [`simd_fft`]: the `no_std` SIMD real FFT (`N64..=N16384`) over `fearless_simd`.
//! - [`simd_kernels`]: dot-product and complex multiply-accumulate kernels (scalar and SIMD).
//! - [`fixed`] (feature `fixed-q15`): the Q1.15 / Q1.31 block-floating-point FFT core.
//! - `phastft` (feature `phastft`): optional desktop FFT backend.
//!
//! Capability selection (SIMD level, FPU) comes from the target (`cfg`, build script) or from
//! an optional runtime probe under `std`; never from knowledge of the application.

pub mod backend;
pub mod fft;
#[cfg(feature = "fixed-q15")]
pub mod fixed;
#[cfg(feature = "phastft")]
pub mod phastft;
pub mod simd_fft;
mod simd_fft_stockham;
mod simd_fft_tables;
pub mod simd_kernels;
