// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Block-Floating-Point (BFP-16) helpers re-exported from [`rtcore_dsp`], plus
//! convolution-specific FIR tap source adapters (`TapSource`, `Q31Taps`).

pub(crate) use crate::dsp::fixed::{round_shift_even_i32, round_shift_even_i64};
pub use rtcore_dsp::fixed::bfp::{
    bfp_downscale_i32_stage, bfp_normalize_acc_i64_to_q15, excess_shift_i32,
};
pub(crate) use rtcore_dsp::fixed::words::{load_i64_from_i16, store_i64_to_i16};

/// Rounds a Q1.31 tap to Q1.15 (nearest-even) with saturation.
#[cfg(feature = "q15-nonuniform")]
#[inline]
pub(crate) fn q31_to_q15(v: i32) -> i16 {
    let q = round_shift_even_i64(v as i64, 16);
    q.clamp(i16::MIN as i64, i16::MAX as i64) as i16
}

/// Source of FIR taps for the fixed-point engines' preparation step.
pub(crate) trait TapSource {
    /// Number of taps.
    fn len(&self) -> usize;
    /// Tap `i` rounded to absolute Q1.15 (direct-form stages).
    #[cfg(feature = "q15-nonuniform")]
    fn q15(&self, i: usize) -> i16;
    /// Tap `i` as exact Q1.31 (`value = tap / 2^31`), the input of the partition transforms.
    fn tap_q31(&self, i: usize) -> i32;
}

/// Q1.15 taps used verbatim (bit-exact legacy path).
impl TapSource for &[i16] {
    #[inline]
    fn len(&self) -> usize {
        <[i16]>::len(self)
    }
    #[cfg(feature = "q15-nonuniform")]
    #[inline]
    fn q15(&self, i: usize) -> i16 {
        self[i]
    }
    #[inline]
    fn tap_q31(&self, i: usize) -> i32 {
        (self[i] as i32) << 16
    }
}

/// Q1.31 taps accessed by index.
pub(crate) struct Q31Taps<F: Fn(usize) -> i32> {
    pub len: usize,
    pub tap: F,
}

impl<F: Fn(usize) -> i32> TapSource for Q31Taps<F> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }
    #[cfg(feature = "q15-nonuniform")]
    #[inline]
    fn q15(&self, i: usize) -> i16 {
        q31_to_q15((self.tap)(i))
    }
    #[inline]
    fn tap_q31(&self, i: usize) -> i32 {
        (self.tap)(i)
    }
}
