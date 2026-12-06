// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Block-floating-point word traits, headroom normalization, and spectrum quantization helpers.

#[cfg(any(rtconv_q31, feature = "q15-fft"))]
use super::PAIR_LIMIT_BITS;
#[cfg(any(rtconv_q31, feature = "q15-fft"))]
use super::ZERO_SPECTRUM_EXP;
#[cfg(feature = "q15-fft")]
use crate::dsp::fixed::block_float::{load_i32_from_i16, store_i32_to_i16};
use crate::dsp::fixed::{round_shift_even_i32, round_shift_even_i64};

/// Storage of `i32` words: native `[i32]` or `[i16]` with two big-endian words per value.
pub(crate) trait Words32 {
    /// Loads word `i`.
    fn ld(&self, i: usize) -> i32;
    /// Stores word `i`.
    fn st(&mut self, i: usize, v: i32);
}

impl Words32 for [i32] {
    #[inline(always)]
    fn ld(&self, i: usize) -> i32 {
        self[i]
    }
    #[inline(always)]
    fn st(&mut self, i: usize, v: i32) {
        self[i] = v;
    }
}

#[cfg(feature = "q15-fft")]
impl Words32 for [i16] {
    #[inline(always)]
    fn ld(&self, i: usize) -> i32 {
        load_i32_from_i16(self, 2 * i)
    }
    #[inline(always)]
    fn st(&mut self, i: usize, v: i32) {
        store_i32_to_i16(self, 2 * i, v);
    }
}

/// `i64` accumulators stored in the same buffer (`[i16]`: four big-endian words, `[i32]`: two
/// big-endian words per value).
#[cfg(any(rtconv_q31, feature = "q15-fft"))]
pub(crate) trait Words64: Words32 {
    /// Loads `i64` slot `i`.
    fn ld64(&self, i: usize) -> i64;
}

#[cfg(feature = "q15-fft")]
impl Words64 for [i16] {
    #[inline(always)]
    fn ld64(&self, i: usize) -> i64 {
        crate::dsp::fixed::block_float::load_i64_from_i16(self, 4 * i)
    }
}

#[cfg(rtconv_q31)]
impl Words64 for [i32] {
    #[inline(always)]
    fn ld64(&self, i: usize) -> i64 {
        ((self[2 * i] as i64) << 32) | (self[2 * i + 1] as u32 as i64)
    }
}

#[inline(always)]
pub(super) const fn bitlen(v: u32) -> u32 {
    32 - v.leading_zeros()
}

#[cfg(any(rtconv_q31, feature = "q15-fft"))]
#[inline(always)]
const fn bitlen64(v: u64) -> u32 {
    64 - v.leading_zeros()
}

/// Right shift needed so that values whose OR of magnitudes is `or_abs` satisfy
/// `|v| <= 2^limit` after a round-to-nearest-even shift.
#[inline(always)]
pub(super) const fn headroom_shift(or_abs: u32, limit: u32) -> u32 {
    bitlen(or_abs).saturating_sub(limit)
}

/// `RNE(v / 2^s)` (`s <= 30`), exact for `s = 0`; pure `i32` arithmetic (BFP shifts are
/// at most 4 bits).
#[inline(always)]
pub(super) fn shr_rne(v: i32, s: u32) -> i32 {
    if s == 0 {
        v
    } else {
        round_shift_even_i32(v, s)
    }
}

/// Scales `v` by `2^sh` (`sh > 0`: exact left shift of a value known to fit; `sh < 0`: RNE).
#[inline(always)]
pub(super) fn scale_to_fit(v: i32, sh: i32) -> i32 {
    if sh >= 0 {
        v << sh
    } else {
        shr_rne(v, sh.unsigned_abs())
    }
}

/// `RNE(p / 2^31)` for a complex-product sum `p` (`|p| < 2^62`); the bounds of the callers keep
/// the result inside `i32`.
#[inline(always)]
pub(super) fn rne31(p: i64) -> i32 {
    round_shift_even_i64(p, 31) as i32
}

#[inline(always)]
pub(super) fn bit_reverse(x: usize, bits: u32) -> usize {
    x.reverse_bits() >> (usize::BITS - bits)
}

/// Quantizes a finished forward spectrum (`X(k) = mant·2^e`) to Q1.15 block-floating-point
/// storage with one round-to-nearest-even shift and saturation at `±32767`. Returns the stored
/// exponent `s_exp` with `X(k) ≈ out·2^(s_exp − 15)` (the convention of the Q1.15 engines), or
/// `ZERO_SPECTRUM_EXP` for an all-zero spectrum.
#[cfg(feature = "q15-fft")]
#[inline(never)]
pub(crate) fn q31_spectrum_to_q15<B: Words32 + ?Sized>(
    buf: &B,
    n: usize,
    e: i32,
    out_re: &mut [i16],
    out_im: &mut [i16],
) -> i32 {
    let m = n / 2;
    let im0 = m + 1;
    let mut or_abs = 0u32;
    for k in 0..=m {
        or_abs |= buf.ld(k).unsigned_abs() | buf.ld(im0 + k).unsigned_abs();
    }
    if or_abs == 0 {
        out_re[..=m].fill(0);
        out_im[..=m].fill(0);
        return ZERO_SPECTRUM_EXP;
    }
    let sh = 15 - bitlen(or_abs) as i32;
    let q = |v: i32| -> i16 {
        let r = if sh >= 0 {
            (v as i64) << sh
        } else {
            round_shift_even_i64(v as i64, sh.unsigned_abs())
        };
        r.clamp(-(i16::MAX as i64), i16::MAX as i64) as i16
    };
    for k in 0..=m {
        out_re[k] = q(buf.ld(k));
        out_im[k] = q(buf.ld(im0 + k));
    }
    e - sh + 15
}

/// Converts the per-bin `i64` accumulators of a region (`acc_re` in `i64` slots `0..bins`,
/// `acc_im` in slots `bins..2·bins`) **in place** into the spectrum layout of
/// [`super::q31_irfft_step`] (`i32` word `k` / `bins + k`), normalized to `|mant| <= 2^28` with one
/// round-to-nearest-even shift. Every `i32` word written lies at or before the `i64` slot it
/// comes from, so no unread accumulator is overwritten. `acc` values are `acc·2^acc_exp`;
/// returns the spectrum exponent, or `None` if all accumulators are zero (the region then reads
/// as a zero spectrum).
#[cfg(any(rtconv_q31, feature = "q15-fft"))]
pub(crate) fn acc_i64_to_q31_spectrum_in_place<B: Words64 + ?Sized>(
    ws: &mut B,
    bins: usize,
    acc_exp: i32,
) -> Option<i32> {
    let mut or_abs = 0u64;
    for k in 0..2 * bins {
        or_abs |= ws.ld64(k).unsigned_abs();
    }
    if or_abs == 0 {
        return None;
    }
    let sh = PAIR_LIMIT_BITS as i32 - bitlen64(or_abs) as i32;
    let conv = |v: i64| -> i32 {
        if sh >= 0 {
            (v << sh) as i32
        } else {
            round_shift_even_i64(v, sh.unsigned_abs()) as i32
        }
    };
    for k in 0..2 * bins {
        let v = conv(ws.ld64(k));
        ws.st(k, v);
    }
    Some(acc_exp - sh)
}

/// Quantizes a finished forward spectrum (`X(k) = mant·2^e`) to `i32` block-floating-point
/// storage with `|out| <= 2^bits` (one round-to-nearest-even shift, `bits <= 30`). Returns `s`
/// with `X(k) ≈ out·2^s`, or `ZERO_SPECTRUM_EXP` for an all-zero spectrum.
#[cfg(rtconv_q31)]
#[inline(never)]
pub(crate) fn q31_spectrum_to_i32<B: Words32 + ?Sized>(
    buf: &B,
    n: usize,
    e: i32,
    bits: u32,
    out_re: &mut [i32],
    out_im: &mut [i32],
) -> i32 {
    let m = n / 2;
    let im0 = m + 1;
    let mut or_abs = 0u32;
    for k in 0..=m {
        or_abs |= buf.ld(k).unsigned_abs() | buf.ld(im0 + k).unsigned_abs();
    }
    if or_abs == 0 {
        out_re[..=m].fill(0);
        out_im[..=m].fill(0);
        return ZERO_SPECTRUM_EXP;
    }
    let sh = bits as i32 - bitlen(or_abs) as i32;
    for k in 0..=m {
        out_re[k] = scale_to_fit(buf.ld(k), sh);
        out_im[k] = scale_to_fit(buf.ld(im0 + k), sh);
    }
    e - sh
}

/// `RNE(v·2^sh)` saturated to `[min, max]` (`sh` of either sign), reporting saturation.
#[cfg(any(rtconv_fft_q31, feature = "q15-fft", test))]
#[inline(always)]
pub(crate) fn scale_rne_sat(v: i32, sh: i32, min: i64, max: i64) -> (i64, bool) {
    let r = if sh >= 0 {
        if v == 0 {
            0
        } else if sh >= 32 {
            if v > 0 { i64::MAX } else { i64::MIN }
        } else {
            (v as i64) << sh
        }
    } else if sh <= -40 {
        0
    } else {
        round_shift_even_i64(v as i64, sh.unsigned_abs())
    };
    if r > max {
        (max, true)
    } else if r < min {
        (min, true)
    } else {
        (r, false)
    }
}
