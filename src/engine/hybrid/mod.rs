// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Zero-latency hybrid: a direct-form head plus a uniform FFT tail, one file per numeric domain.
//!
//! - [`f32`](mod@f32): `f32`, with optional time-distributed tail spreading.
//! - `q31`: Q1.31 on 32-bit integers (burst tail). There is deliberately no Q1.15 hybrid: 16-bit
//!   resolution is not enough for it.

pub mod f32;
#[cfg(rtconv_q31)]
pub mod q31;

pub use f32::{HybridConfig, HybridConvolver, HybridMemoryRequirements};
