// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Integer-only numeric conversions shared by the FIR decoder and the automatic layer.
//!
//! Nothing in this module executes a floating-point operation: IEEE 754 values are decomposed
//! from their bit patterns and decimal text is scaled with exact `u128` integer arithmetic, so
//! FPU-less targets (ESP32-C6 `riscv32imac`, Cortex-M0) link no soft-float routine
//! (`__mulsf3`, `__muldf3`, ...) and no `core::num::dec2flt` table for these paths.

mod decimal;
mod ieee;
#[cfg(test)]
mod tests;

pub(crate) use decimal::Decimal;
pub(crate) use ieee::{Ieee, dyadic_floor, ieee_exceeds_q15_headroom, ieee_to_fixed_rne};
#[cfg(any(test, feature = "auto"))]
pub(crate) use ieee::{f32_to_q31_rne, q31_to_f32_rne};

/// Every magnitude at or above this value is reported as `MAG_CAP`. It exceeds every
/// destination range used by the crate (Q1.15 and Q1.31 saturate at `2^15` and `2^31`).
pub(crate) const MAG_CAP: u64 = 1 << 40;

/// Largest supported scaling exponent `k` (Q1.31 + 1 guard bit for rounding).
pub(crate) const MAX_SCALE_EXP: i32 = 32;

/// Smallest supported scaling exponent `k`.
pub(crate) const MIN_SCALE_EXP: i32 = -64;
