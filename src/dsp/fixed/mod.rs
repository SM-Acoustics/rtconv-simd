// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Fixed-point helpers for the Q1.31 and opt-in Q1.15 engines (Q1.15 tap storage, spectral
//! accumulation, conversions).
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, zero C/FFI dependencies. The real FFT these
//! engines run on is the Q1.31 / BFP-32 transform of [`rtfft::q31`]; the engines that use it live
//! in [`crate::engine`].

#[cfg(feature = "q15-fft")]
pub(crate) mod block_float;
#[cfg(feature = "q15")]
pub mod q15;
#[cfg(rtconv_q31)]
pub mod q31;
#[cfg(any(rtconv_q31, feature = "q15-fft"))]
pub(crate) mod spectral;

#[cfg(any(rtconv_q31, feature = "q15-fft"))]
pub(crate) use rtcore_dsp::fixed::round::round_shift_even_i64;

#[cfg(feature = "q15")]
pub use q15::{
    Q15_HALF, Q15_SCALE_F32, Q15_SCALE_F64, Q15_SHIFT, f32_to_q15, f64_to_q15, mul_q15, q15_to_f32,
    q15_to_f64, round_even_sat_q15_from_i64, round_sat_q15_from_i64, sat_i16_from_i32,
};
#[cfg(rtconv_q31)]
pub use q31::{
    Q31_SCALE_F32, Q31_SCALE_F64, Q31_SHIFT, f32_to_q31, f64_to_q31, q31_to_f32, q31_to_f64,
    round_even_sat_q31_from_i64, sat_q31_sym,
};
