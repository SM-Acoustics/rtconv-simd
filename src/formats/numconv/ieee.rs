// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! IEEE 754 decomposition and integer-only round-to-nearest-even fixed-point conversions.

use super::MAG_CAP;

/// IEEE 754 value decomposed into `(-1)^neg * mant * 2^exp` (integer `mant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ieee {
    /// `+0` or `-0`.
    Zero,
    /// Finite non-zero value `(-1)^neg * mant * 2^exp`.
    Finite {
        /// Sign bit.
        neg: bool,
        /// Integer significand (implicit bit included for normal numbers).
        mant: u64,
        /// Power of two applied to `mant`.
        exp: i32,
    },
    /// Infinity (`nan == false`) or NaN (`nan == true`) with its sign bit.
    NonFinite {
        /// Sign bit.
        neg: bool,
        /// `true` for NaN.
        nan: bool,
    },
}

impl Ieee {
    /// Decodes IEEE 754-1985 single format fields (§3.2.1).
    #[inline]
    pub(crate) const fn from_f32_bits(bits: u32) -> Self {
        let neg = (bits >> 31) != 0;
        let e = (bits >> 23) & 0xFF;
        let f = (bits & 0x007F_FFFF) as u64;
        if e == 0xFF {
            Self::NonFinite { neg, nan: f != 0 }
        } else if e == 0 {
            if f == 0 {
                Self::Zero
            } else {
                Self::Finite {
                    neg,
                    mant: f,
                    exp: -149,
                }
            }
        } else {
            Self::Finite {
                neg,
                mant: f | (1 << 23),
                exp: e as i32 - 150,
            }
        }
    }

    /// Decodes IEEE 754-1985 double format fields (§3.2.2).
    #[inline]
    pub(crate) const fn from_f64_bits(bits: u64) -> Self {
        let neg = (bits >> 63) != 0;
        let e = ((bits >> 52) & 0x7FF) as i32;
        let f = bits & 0x000F_FFFF_FFFF_FFFF;
        if e == 0x7FF {
            Self::NonFinite { neg, nan: f != 0 }
        } else if e == 0 {
            if f == 0 {
                Self::Zero
            } else {
                Self::Finite {
                    neg,
                    mant: f,
                    exp: -1074,
                }
            }
        } else {
            Self::Finite {
                neg,
                mant: f | (1 << 52),
                exp: e - 1075,
            }
        }
    }
}

/// `(min(floor(mant * 2^exp), MAG_CAP), inexact)`, exact for any `exp`.
#[inline]
pub(crate) const fn dyadic_floor(mant: u64, exp: i32) -> (u64, bool) {
    if mant == 0 {
        return (0, false);
    }
    if exp >= 0 {
        if exp >= 64 {
            return (MAG_CAP, false);
        }
        let v = (mant as u128) << exp;
        let v = if v >= MAG_CAP as u128 {
            MAG_CAP
        } else {
            v as u64
        };
        return (v, false);
    }
    let n = exp.unsigned_abs();
    if n >= 64 {
        return (0, true);
    }
    let q = mant >> n;
    let r = mant & ((1u64 << n) - 1);
    let q = if q >= MAG_CAP { MAG_CAP } else { q };
    (q, r != 0)
}

/// Round to nearest, ties to even, at scale `k` from the floor and inexact flag at `k + 1`.
#[inline]
pub(crate) const fn rne_from_floor2(f2: u64, inexact2: bool) -> u64 {
    let q = f2 >> 1;
    if (f2 & 1) == 1 && (inexact2 || (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// `RNE(mant * 2^exp)` magnitude (capped at about `MAG_CAP`).
#[inline]
pub(crate) const fn dyadic_rne(mant: u64, exp: i32) -> u64 {
    let (f2, nz) = dyadic_floor(mant, exp.saturating_add(1));
    rne_from_floor2(f2, nz)
}

/// Applies `neg` to a rounded magnitude and clamps to `[min, max]`, reporting saturation.
#[inline]
pub(crate) const fn signed_sat(neg: bool, mag: u64, min: i64, max: i64) -> (i64, bool) {
    let v = if neg { -(mag as i64) } else { mag as i64 };
    if v > max {
        (max, true)
    } else if v < min {
        (min, true)
    } else {
        (v, false)
    }
}

/// Converts an IEEE value to `RNE(v * 2^k)` clamped to `[min, max]`.
#[inline]
pub(crate) const fn ieee_to_fixed_rne(v: Ieee, k: i32, min: i64, max: i64) -> Option<(i64, bool)> {
    match v {
        Ieee::Zero => Some((0, false)),
        Ieee::Finite { neg, mant, exp } => Some(signed_sat(
            neg,
            dyadic_rne(mant, exp.saturating_add(k)),
            min,
            max,
        )),
        Ieee::NonFinite { nan: true, .. } => None,
        Ieee::NonFinite { neg, nan: false } => Some(if neg { (min, true) } else { (max, true) }),
    }
}

/// `f32` -> Q1.31 `RNE(x * 2^(31 - shift))` with symmetric-bound saturation, integer-only.
#[cfg(any(test, feature = "auto"))]
#[inline]
pub(crate) const fn f32_to_q31_rne(x: f32, shift: u32) -> Option<(i32, bool)> {
    let k = 31 - (if shift > 31 { 31 } else { shift }) as i32;
    match ieee_to_fixed_rne(
        Ieee::from_f32_bits(x.to_bits()),
        k,
        i32::MIN as i64,
        i32::MAX as i64,
    ) {
        Some((v, sat)) => Some((v as i32, sat)),
        None => None,
    }
}

/// `f32` -> Q1.15 `RNE(x * 2^15)` with saturation (NaN -> `(0, false)`), integer-only.
#[cfg(test)]
#[inline]
pub(crate) const fn f32_to_q15_rne_sat(x: f32) -> (i16, bool) {
    match ieee_to_fixed_rne(
        Ieee::from_f32_bits(x.to_bits()),
        15,
        i16::MIN as i64,
        i16::MAX as i64,
    ) {
        Some((v, sat)) => (v as i16, sat),
        None => (0, false),
    }
}

/// Exact `q / 32768` as `f32`, assembled from IEEE 754 single fields without an FPU.
#[cfg(test)]
#[inline]
pub(crate) const fn q15_to_f32_exact(q: i16) -> f32 {
    if q == 0 {
        return f32::from_bits(0);
    }
    let sign = if q < 0 { 1u32 << 31 } else { 0 };
    let m = (q as i32).unsigned_abs();
    let p = 31 - m.leading_zeros();
    let biased = (p as i32 - 15 + 127) as u32;
    let frac = (m << (23 - p)) & 0x007F_FFFF;
    f32::from_bits(sign | (biased << 23) | frac)
}

/// `RNE(q / 2^31)` as `f32` (24-bit significand), integer-only.
#[cfg(any(test, feature = "auto"))]
#[inline]
pub(crate) const fn q31_to_f32_rne(q: i32) -> f32 {
    if q == 0 {
        return f32::from_bits(0);
    }
    let sign = if q < 0 { 1u32 << 31 } else { 0 };
    let m = (q as i64).unsigned_abs();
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

/// `true` when `|v| > (32767 / 32768) * 2^shift`.
#[inline]
pub(crate) const fn ieee_exceeds_q15_headroom(v: Ieee, shift: u32) -> bool {
    match v {
        Ieee::Zero => false,
        Ieee::NonFinite { .. } => true,
        Ieee::Finite { mant, exp, .. } => {
            let (fl, inexact) = dyadic_floor(mant, exp.saturating_add(15 - shift as i32));
            fl > 32767 || (fl == 32767 && inexact)
        }
    }
}
