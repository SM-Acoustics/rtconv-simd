// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Q1.31 integer/IEEE-754 sample conversion and saturation helpers.

use super::Q31_SHIFT;
use crate::dsp::fixed::round_shift_even_i64;

/// Saturates a signed `i64` symmetrically to `[-i32::MAX, +i32::MAX]` (`±(2^31 - 1)`),
/// returning `(value, saturated)`.
#[inline(always)]
pub const fn sat_q31_sym(x: i64) -> (i32, bool) {
    if x > i32::MAX as i64 {
        (i32::MAX, true)
    } else if x < -(i32::MAX as i64) {
        (-i32::MAX, true)
    } else {
        (x as i32, false)
    }
}

/// Scales a Q2.62 `i64` accumulator to Q1.31 (`>> 31`) with convergent rounding
/// (round-to-nearest-even, zero DC bias) and symmetric saturation to `±i32::MAX`, returning
/// `(result_q31, saturated)`.
#[inline]
pub const fn round_even_sat_q31_from_i64(acc: i64) -> (i32, bool) {
    sat_q31_sym(round_shift_even_i64(acc, Q31_SHIFT))
}

/// Integer-only `RNE((-1)^neg * mant * 2^(exp + 31))` symmetrically clamped to `±i32::MAX`.
#[inline]
const fn dyadic_rne_q31_sym(neg: bool, mant: u64, exp: i32) -> i32 {
    let sat = if neg { -i32::MAX } else { i32::MAX };
    let shift2 = exp.saturating_add(32);
    let mag: u64 = if shift2 >= 32 {
        return sat;
    } else if shift2 >= 0 {
        let f2 = (mant as u128) << (shift2 as u32);
        if f2 >= (1u128 << 32) {
            return sat;
        }
        let q = (f2 >> 1) as u64;
        if (f2 & 1) == 1 && (q & 1) == 1 {
            q + 1
        } else {
            q
        }
    } else {
        let n = shift2.unsigned_abs();
        if n >= 64 {
            0
        } else {
            let f2 = mant >> n;
            let inexact2 = (mant & ((1u64 << n) - 1)) != 0;
            let q = f2 >> 1;
            if (f2 & 1) == 1 && (inexact2 || (q & 1) == 1) {
                q + 1
            } else {
                q
            }
        }
    };
    if mag >= i32::MAX as u64 {
        sat
    } else if neg {
        -(mag as i32)
    } else {
        mag as i32
    }
}

/// Converts a normalized `f32` in `[-1.0, 1.0)` to Q1.31 (`i32`) using IEEE 754 bit
/// decomposition (FPU-free, `#![no_std]`), round-to-nearest-even, and symmetric saturation to
/// `[-i32::MAX, +i32::MAX]`. `NaN` maps to `0`; `±inf` map to `±i32::MAX`.
#[inline]
pub const fn f32_to_q31(x: f32) -> i32 {
    let bits = x.to_bits();
    let neg = (bits >> 31) != 0;
    let e = ((bits >> 23) & 0xFF) as i32;
    let f = (bits & 0x007F_FFFF) as u64;
    if e == 0xFF {
        if f != 0 {
            0
        } else if neg {
            -i32::MAX
        } else {
            i32::MAX
        }
    } else if e == 0 {
        if f == 0 {
            0
        } else {
            dyadic_rne_q31_sym(neg, f, -149)
        }
    } else {
        dyadic_rne_q31_sym(neg, f | (1 << 23), e - 150)
    }
}

/// Converts a normalized `f64` in `[-1.0, 1.0)` to Q1.31 (`i32`) using IEEE 754 bit
/// decomposition (FPU-free, `#![no_std]`), round-to-nearest-even, and symmetric saturation to
/// `[-i32::MAX, +i32::MAX]`. `NaN` maps to `0`; `±inf` map to `±i32::MAX`.
#[inline]
pub const fn f64_to_q31(x: f64) -> i32 {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let e = ((bits >> 52) & 0x7FF) as i32;
    let f = bits & 0x000F_FFFF_FFFF_FFFF;
    if e == 0x7FF {
        if f != 0 {
            0
        } else if neg {
            -i32::MAX
        } else {
            i32::MAX
        }
    } else if e == 0 {
        if f == 0 {
            0
        } else {
            dyadic_rne_q31_sym(neg, f, -1074)
        }
    } else {
        dyadic_rne_q31_sym(neg, f | (1 << 52), e - 1075)
    }
}

/// Converts a Q1.31 `i32` sample (`x / 2^31`) to `f32` with exact IEEE 754 round-to-nearest-even
/// via integer bit assembly (FPU-free, bit-identical to `x as f32 / 2^31`).
#[inline]
pub const fn q31_to_f32(x: i32) -> f32 {
    if x == 0 {
        return f32::from_bits(0);
    }
    let sign = if x < 0 { 1u32 << 31 } else { 0 };
    let m = (x as i64).unsigned_abs();
    let p = 63 - m.leading_zeros();
    let (mant, exp) = if p <= 23 {
        (m << (23 - p), p as i32 - 31)
    } else {
        let sh = p - 23;
        let q = m >> sh;
        let r = m & ((1u64 << sh) - 1);
        let half = 1u64 << (sh - 1);
        let q = if r > half || (r == half && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        if q == 1 << 24 {
            (1 << 23, p as i32 - 30)
        } else {
            (q, p as i32 - 31)
        }
    };
    let biased = (exp + 127) as u32;
    f32::from_bits(sign | (biased << 23) | (mant as u32 & 0x007F_FFFF))
}

/// Converts a Q1.31 `i32` sample (`x / 2^31`) to `f64` via integer bit assembly (FPU-free,
/// exact for every `i32` including `i32::MIN` = `-1.0`).
#[inline]
pub const fn q31_to_f64(x: i32) -> f64 {
    if x == 0 {
        return f64::from_bits(0);
    }
    let sign = if x < 0 { 1u64 << 63 } else { 0 };
    let m = (x as i64).unsigned_abs();
    let p = 63 - m.leading_zeros();
    let biased = (p as i32 - 31 + 1023) as u64;
    let frac = (m << (52 - p)) & 0x000F_FFFF_FFFF_FFFF;
    f64::from_bits(sign | (biased << 52) | frac)
}
