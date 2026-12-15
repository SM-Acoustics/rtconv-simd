// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Transforms and kernels the engines are built on; no algorithmic policy lives here.
//!
//! - [`Backend`]: the SIMD instruction set chosen once at preparation time (`rtcore_dsp`).
//! - [`fft`]: the [`fft::FftEngine`] port and its default adapter, `rtfft::RtFft`.
//! - [`simd_kernels`]: dot-product and complex multiply-accumulate kernels (scalar and SIMD).
//! - `fixed` (features `q31`, `q15`, `q15-fft`, or FPU-less `auto`): fixed-point helpers for
//!   the Q1.31 and opt-in Q1.15 engines; their real FFT is `rtfft::q31`.
//!
//! Capability selection (SIMD level, FPU) comes from the target (`cfg`, build script) or from
//! an optional runtime probe under `std`; never from knowledge of the application.

pub mod fft;
#[cfg(any(feature = "q15", rtconv_q31))]
pub mod fixed;
pub mod simd_kernels;

pub use rtcore_dsp::Backend;
