// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Build-time generated Q1.31 quarter-wave twiddle ROM (`2,052 B`) for the 32-bit-mantissa
//! block-floating-point FFT (`N <= 2048`); see `build.rs`.

include!(concat!(env!("OUT_DIR"), "/fft_q31_tables_gen.rs"));

/// Exact ROM size in bytes of the Q1.31 FFT quarter-wave twiddle table (`2,052 B`).
#[cfg(rtconv_fft_q31)]
pub(crate) const FFT_Q31_ROM_BYTES: usize = (Q31_TW_QUARTER + 1) * core::mem::size_of::<i32>();
