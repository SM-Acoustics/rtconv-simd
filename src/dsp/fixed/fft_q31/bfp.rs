// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Block-Floating-Point (BFP-32) packing traits and spectrum quantization helpers
//! re-exported from [`rtcore_dsp`].

#[cfg(any(rtconv_q31, feature = "q15-fft", test))]
use super::PAIR_LIMIT_BITS;

#[cfg(any(rtconv_q31, test))]
pub(crate) use rtcore_dsp::fixed::bfp::q31_spectrum_to_i32;
#[cfg(any(feature = "q15-fft", test))]
pub(crate) use rtcore_dsp::fixed::bfp::q31_spectrum_to_q15;
pub(crate) use rtcore_dsp::fixed::bfp::{
    bit_reverse, bitlen32 as bitlen, headroom_shift, rne31, scale_rne_sat, scale_to_fit, shr_rne,
};
pub(crate) use rtcore_dsp::fixed::words::Words32;
#[cfg(any(rtconv_q31, feature = "q15-fft", test))]
pub(crate) use rtcore_dsp::fixed::words::Words64;

/// Packs `2 * bins` `i64` accumulators in-place into Q1.31 BFP spectrum words bounded by
/// `PAIR_LIMIT_BITS`.
#[cfg(any(rtconv_q31, feature = "q15-fft", test))]
#[inline]
pub(crate) fn acc_i64_to_q31_spectrum_in_place<B: Words64 + ?Sized>(
    ws: &mut B,
    bins: usize,
    acc_exp: i32,
) -> Option<i32> {
    rtcore_dsp::fixed::bfp::acc_i64_to_bfp_spectrum_in_place(ws, bins, acc_exp, PAIR_LIMIT_BITS)
}
