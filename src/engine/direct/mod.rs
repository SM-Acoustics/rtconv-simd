// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Time-domain (direct-form) FIR engines: no transform, zero latency, one file per domain.
//!
//! - [`f32`](mod@f32): `f32` with SIMD dot products from the `rtcore_dsp::simd` port.
//! - `q15` (feature `q15`): Q1.15 with exact `i64` accumulation.
//! - `q31`: exact Q1.31 (FIR Type I folding only where it is faster).
//! - `q31_approx`: **opt-in, not bit-exact** Q1.31 with a bounded, reported error.

pub mod f32;
#[cfg(feature = "q15")]
pub mod q15;
#[cfg(rtconv_q31)]
pub mod q31;
#[cfg(rtconv_q31)]
pub mod q31_approx;

pub use f32::{DirectConfig, DirectConvolver, DirectMemoryReq};
