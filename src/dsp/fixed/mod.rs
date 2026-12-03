// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Fixed-point transform core (Q1.31 / BFP-32 real FFT and opt-in Q1.15 helpers / BFP FFT).
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, zero C/FFI dependencies. The engines that
//! use it live in [`crate::engine`].

#[cfg(feature = "fixed-fft")]
pub mod block_float;
#[cfg(feature = "fixed-fft")]
pub mod fft_q15;
#[cfg(feature = "fixed-fft")]
mod fft_q15_tables;
#[cfg(rtconv_fft_q31)]
pub mod fft_q31;
#[cfg(all(feature = "fixed-fft", not(rtconv_fft_q31)))]
pub(crate) mod fft_q31;
#[cfg(any(rtconv_fft_q31, feature = "fixed-fft"))]
mod fft_q31_tables;
#[cfg(feature = "fixed-q15")]
pub mod q15;
#[cfg(any(rtconv_q31, feature = "fixed-fft"))]
pub(crate) mod spectral;

/// Convergent (round-to-nearest-even) arithmetic right shift for `i32` (`1 <= shift <= 30`).
/// Overflow-free even at `i32::MAX` and `i32::MIN`.
#[cfg(any(rtconv_fft_q31, feature = "fixed-fft"))]
#[inline(always)]
pub(crate) const fn round_shift_even_i32(v: i32, shift: u32) -> i32 {
    let half = 1i32 << (shift - 1);
    let mask = (1i32 << shift) - 1;
    let q = v >> shift;
    let rem = v & mask;
    if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    }
}

/// Convergent (round-to-nearest-even) arithmetic right shift for `i64` (`1 <= shift <= 62`).
/// Overflow-free even at `i64::MAX` and `i64::MIN`.
#[cfg(any(rtconv_fft_q31, feature = "fixed-fft"))]
#[inline(always)]
pub(crate) const fn round_shift_even_i64(v: i64, shift: u32) -> i64 {
    let half = 1i64 << (shift - 1);
    let mask = (1i64 << shift) - 1;
    let q = v >> shift;
    let rem = v & mask;
    if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    }
}

#[cfg(feature = "fixed-fft")]
pub use fft_q15::{
    FixedStagedFftState, MAX_FIXED_FFT, fixed_fft_rom_bytes, fixed_fft_scratch_len_i32,
    fixed_fft_staged_steps, fixed_fft_supports_size, irfft_q15_bfp,
    irfft_q15_bfp_step_with_scratch, irfft_q15_bfp_with_scratch, rfft_q15_bfp,
    rfft_q15_bfp_step_with_scratch, rfft_q15_bfp_with_scratch,
};
#[cfg(rtconv_fft_q31)]
pub use fft_q31::{
    FixedQ31StagedFftState, MAX_FFT_Q31_SIZE, MIN_FFT_Q31_SIZE, Q31_SCALE_F32, Q31_SCALE_F64,
    Q31_SHIFT, f32_to_q31, f64_to_q31, fft_q31_rom_bytes, fft_q31_staged_steps,
    fft_q31_supports_size, irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch,
    irfft_q31_scratch_len_i32, q31_to_f32, q31_to_f64, rfft_q31_bfp_step_with_scratch,
    rfft_q31_bfp_with_scratch, rfft_q31_scratch_len_i32, round_even_sat_q31_from_i64, sat_q31_sym,
};
#[cfg(feature = "fixed-q15")]
pub use q15::{
    Q15_HALF, Q15_SCALE_F32, Q15_SCALE_F64, Q15_SHIFT, f32_to_q15, f64_to_q15, mul_q15, q15_to_f32,
    q15_to_f64, round_even_sat_q15_from_i64, round_sat_q15_from_i64, sat_i16_from_i32,
};
