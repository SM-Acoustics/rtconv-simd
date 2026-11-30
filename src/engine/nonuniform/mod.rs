// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Non-Uniform Partitioned Convolution (NUPC) engines (`#![no_std]`, zero-alloc, zero-latency),
//! one per numeric domain; the partition plan and its schedule come from [`crate::plan`].
//!
//! Decomposes a causal finite impulse response `h[n]` into ordered regions with increasing
//! partition sizes:
//!
//! `y[n] = sum_{s=0}^{S-1} (x * h_s)[n - D_s]`
//!
//! where each FDL stage satisfies the strict causal zero-latency bound `D_s >= B_s`, and
//! stages with positive slack (`D_s > B_s`) distribute forward RFFT stages, spectral CMAC
//! partitions, and inverse IFFT stages deterministically in sample time via
//! [`crate::plan::NonUniformScheduler`], with deferred execution shrinking each stage's output delay ring
//! to power-of-two `2 * B_s`.

mod stages;

pub mod f32;
#[cfg(feature = "fixed-nonuniform")]
pub mod q15;
#[cfg(rtconv_q31)]
pub mod q31;

pub use f32::NonUniformConvolver;
