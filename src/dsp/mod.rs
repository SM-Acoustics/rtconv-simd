// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Transforms and kernels the engines are built on; no algorithmic policy lives here.
//!
//! - [`backend`]: [`backend::SimdBackend`], the SIMD level chosen once at preparation time.
//! - [`fft`]: the [`fft::FftBackend`] contract and the portable `microfft` backend.
//! - [`simd_fft`]: the `no_std` SIMD real FFT (`N64..=N16384`) over `fearless_simd`.
//! - [`simd_kernels`]: dot-product and complex multiply-accumulate kernels (scalar and SIMD).
//! - [`fixed`] (features `fixed-fft-q31`, `fixed-q31`, `fixed-q15`, `fixed-fft`, or FPU-less
//!   `auto`): the Q1.31 / BFP-32 and opt-in Q1.15 fixed-point transform cores.
//!
//! Capability selection (SIMD level, FPU) comes from the target (`cfg`, build script) or from
//! an optional runtime probe under `std`; never from knowledge of the application.

pub mod backend;
pub mod fft;
#[cfg(any(feature = "fixed-q15", rtconv_fft_q31))]
pub mod fixed;
pub mod simd_fft;
mod simd_fft_stockham;
mod simd_fft_tables;
pub mod simd_kernels;
