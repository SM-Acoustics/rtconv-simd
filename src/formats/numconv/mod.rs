// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free IEEE-754 bit-level conversion and decimal ABNT NBR 5891 parser
//! re-exported from [`rtcore_dsp::numconv`].

#[cfg(test)]
mod tests;

#[cfg(test)]
use rtcore_dsp::numconv::{MAG_CAP, decimal, ieee};

pub(crate) use rtcore_dsp::numconv::{
    Decimal, Ieee, dyadic_floor, f32_to_q31_rne, ieee_exceeds_q15_headroom, ieee_to_fixed_rne,
    q31_to_f32_rne,
};
