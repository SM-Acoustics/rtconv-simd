// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Exact arbitrary-length decimal parser and integer-only RNE fixed-point scaling (ABNT NBR 5891).

use super::ieee::{rne_from_floor2, signed_sat};
use super::{MAG_CAP, MAX_SCALE_EXP, MIN_SCALE_EXP};

/// Bit position (above the integer scale) at which decimal accumulation stops.
const DEC_LIMIT_BITS: u32 = 41;

/// Largest decimal exponent magnitude tracked; `|exp10| > 10^6` saturates every result anyway.
const EXP10_CLAMP: i64 = 1_000_000;

/// `5^k` for `0 <= k <= 32` (`5^32 < 2^75`).
#[inline]
pub(super) const fn pow5(k: u32) -> u128 {
    let mut p = 1u128;
    let mut i = 0;
    while i < k {
        p *= 5;
        i += 1;
    }
    p
}

/// A syntactically valid decimal number borrowed from a text token.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decimal<'a> {
    tok: &'a [u8],
    neg: bool,
    non_finite: bool,
    int: &'a [u8],
    frac: &'a [u8],
    exp10: i64,
}

impl<'a> Decimal<'a> {
    /// Parses a full token; `None` if any byte does not belong to the grammar.
    pub(crate) fn parse(tok: &'a [u8]) -> Option<Self> {
        if tok.is_empty() || (tok.len() > 64 && tok.contains(&b',')) {
            return None;
        }
        let (neg, body) = match tok[0] {
            b'-' => (true, &tok[1..]),
            b'+' => (false, &tok[1..]),
            _ => (false, tok),
        };
        if body.eq_ignore_ascii_case(b"inf")
            || body.eq_ignore_ascii_case(b"infinity")
            || body.eq_ignore_ascii_case(b"nan")
        {
            return Some(Self {
                tok,
                neg,
                non_finite: true,
                int: &[],
                frac: &[],
                exp10: 0,
            });
        }
        let digits_end = |s: &[u8], from: usize| {
            let mut i = from;
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
            }
            i
        };
        let mut i = digits_end(body, 0);
        let int = &body[..i];
        let mut frac: &[u8] = &[];
        if i < body.len() && (body[i] == b'.' || body[i] == b',') {
            let start = i + 1;
            i = digits_end(body, start);
            frac = &body[start..i];
        }
        if int.is_empty() && frac.is_empty() {
            return None;
        }
        let mut exp10 = 0i64;
        if i < body.len() && (body[i] == b'e' || body[i] == b'E') {
            i += 1;
            let eneg = match body.get(i) {
                Some(b'-') => {
                    i += 1;
                    true
                }
                Some(b'+') => {
                    i += 1;
                    false
                }
                _ => false,
            };
            let start = i;
            while i < body.len() && body[i].is_ascii_digit() {
                if exp10 < EXP10_CLAMP {
                    exp10 = exp10 * 10 + (body[i] - b'0') as i64;
                }
                i += 1;
            }
            if i == start {
                return None;
            }
            if eneg {
                exp10 = -exp10;
            }
        }
        if i != body.len() {
            return None;
        }
        Some(Self {
            tok,
            neg,
            non_finite: false,
            int,
            frac,
            exp10,
        })
    }

    /// `true` for `inf` / `infinity` / `nan` spellings.
    #[inline]
    pub(crate) const fn is_non_finite(&self) -> bool {
        self.non_finite
    }

    /// The token exactly as written (used only by the `f32`/`f64` decoding APIs).
    #[inline]
    pub(crate) const fn token(&self) -> &'a [u8] {
        self.tok
    }

    /// `(min(floor(|v| * 2^k), MAG_CAP), inexact)` for `MIN_SCALE_EXP <= k <= MAX_SCALE_EXP`.
    pub(crate) fn floor_scaled(&self, k: i32) -> (u64, bool) {
        debug_assert!(!self.non_finite && (MIN_SCALE_EXP..=MAX_SCALE_EXP).contains(&k));
        let f: i64 = if k > 0 { -(k as i64) } else { 0 };
        let (scale_div, limit) = if k >= 0 {
            let p = pow5(k as u32);
            (p, p << DEC_LIMIT_BITS)
        } else {
            (0, 1u128 << (DEC_LIMIT_BITS + k.unsigned_abs()))
        };
        let mut m: u128 = 0;
        let mut sticky = false;
        let mut place: i64 = self.int.len() as i64 - 1 + self.exp10;
        let mut truncated = false;
        for &c in self.int.iter().chain(self.frac.iter()) {
            let d = (c - b'0') as u128;
            if place >= f {
                if m > limit {
                    return (MAG_CAP, true);
                }
                m = m * 10 + d;
            } else {
                truncated = true;
                if d != 0 {
                    sticky = true;
                    break;
                }
            }
            place -= 1;
        }
        if !truncated {
            while place >= f && m != 0 {
                if m > limit {
                    return (MAG_CAP, true);
                }
                m *= 10;
                place -= 1;
            }
        }
        if m > limit {
            return (MAG_CAP, true);
        }
        let (q, rem_nz) = if k >= 0 {
            (m / scale_div, !m.is_multiple_of(scale_div))
        } else {
            let n = k.unsigned_abs();
            (m >> n, (m & ((1u128 << n) - 1)) != 0)
        };
        let q = if q >= MAG_CAP as u128 {
            MAG_CAP
        } else {
            q as u64
        };
        (q, rem_nz || sticky)
    }

    /// `RNE(v * 2^k)` clamped to `[min, max]` (`MIN_SCALE_EXP <= k < MAX_SCALE_EXP`).
    pub(crate) fn to_fixed_rne(self, k: i32, min: i64, max: i64) -> Option<(i64, bool)> {
        if self.non_finite {
            return None;
        }
        let (f2, nz) = self.floor_scaled(k + 1);
        Some(signed_sat(self.neg, rne_from_floor2(f2, nz), min, max))
    }

    /// `true` when `|v| > (32767 / 32768) * 2^shift` (exact).
    pub(crate) fn exceeds_q15_headroom(&self, shift: u32) -> bool {
        if self.non_finite {
            return true;
        }
        let (fl, inexact) = self.floor_scaled(15 - shift as i32);
        fl > 32767 || (fl == 32767 && inexact)
    }
}
