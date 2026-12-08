// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Q1.31 conversion and saturation helpers re-exported from [`rtcore_dsp`].

pub use rtcore_dsp::fixed::q31::{
    f32_to_q31, f64_to_q31, q31_to_f32, q31_to_f64, round_even_sat_q31_from_i64, sat_q31_sym,
};
