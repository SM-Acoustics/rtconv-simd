// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.31 conversion and saturation helpers for the Q1.31 engines, from `rtcore_dsp::fixed::q31`.
//!
//! The Q1.31 / BFP-32 real FFT the engines run on is [`rtfft::q31`].

pub use rtcore_dsp::fixed::q31::{
    Q31_SCALE_F32, Q31_SCALE_F64, Q31_SHIFT, f32_to_q31, f64_to_q31, q31_to_f32, q31_to_f64,
    round_even_sat_q31_from_i64, sat_q31_sym,
};
