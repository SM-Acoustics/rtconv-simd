// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

#[cfg(test)]
use super::decimal::pow5;
#[cfg(test)]
use super::ieee::{
    f32_to_q15_rne_sat, f32_to_q31_rne, q15_to_f32_exact, q31_to_f32_rne, rne_from_floor2,
    signed_sat,
};
#[cfg(test)]
use super::*;
#[cfg(test)]
use std::format;
#[cfg(test)]
use std::string::String;
#[cfg(test)]
use std::vec::Vec;

#[cfg(test)]
fn q31_ref_f64(x: f64, shift: u32) -> (i32, bool) {
    let s = x * (2.0f64).powi(31 - shift as i32);
    let r = s.round_ties_even();
    if r > i32::MAX as f64 {
        (i32::MAX, true)
    } else if r < i32::MIN as f64 {
        (i32::MIN, true)
    } else {
        (r as i32, false)
    }
}

#[cfg(test)]
fn dec_q31(tok: &str, shift: u32) -> (i32, bool) {
    let d = Decimal::parse(tok.as_bytes()).unwrap_or_else(|| panic!("parse {tok:?}"));
    let (v, s) = d
        .to_fixed_rne(31 - shift as i32, i32::MIN as i64, i32::MAX as i64)
        .unwrap();
    (v as i32, s)
}

#[cfg(test)]
fn dyadic_decimal(neg: bool, num: u64, p: u32) -> String {
    let scaled = num as u128 * pow5(p);
    let digits = format!("{scaled:0>width$}", width = p as usize + 1);
    let (ip, fp) = digits.split_at(digits.len() - p as usize);
    format!("{}{ip}.{fp}", if neg { "-" } else { "" })
}

#[test]
fn f32_bits_to_q31_matches_f64_reference_rne() {
    let mut bits = 0u32;
    let mut checked = 0u64;
    loop {
        let x = f32::from_bits(bits);
        for shift in [0u32, 1, 3, 17, 31] {
            let got = f32_to_q31_rne(x, shift);
            if x.is_nan() {
                assert_eq!(got, None);
            } else {
                assert_eq!(got, Some(q31_ref_f64(x as f64, shift)), "x={x:e} s={shift}");
            }
        }
        checked += 1;
        match bits.checked_add(0x0000_1F3D) {
            Some(b) => bits = b,
            None => break,
        }
    }
    assert!(checked > 100_000);
    for m in 0..(1u32 << 15) {
        let x = f32::from_bits(0x3B00_0000 | (m << 8) | 0x80);
        assert_eq!(f32_to_q31_rne(x, 0), Some(q31_ref_f64(x as f64, 0)));
    }
}

#[test]
fn f64_bits_to_q31_matches_f64_reference_rne() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..400_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let exp = 1023 - 40 + (state >> 58) % 45;
        let bits = (state & 0x800F_FFFF_FFFF_FFFF) | (exp << 52);
        let x = f64::from_bits(bits);
        for shift in [0u32, 2, 31] {
            let v = Ieee::from_f64_bits(bits);
            let (q, s) =
                ieee_to_fixed_rne(v, 31 - shift as i32, i32::MIN as i64, i32::MAX as i64)
                    .unwrap();
            assert_eq!((q as i32, s), q31_ref_f64(x, shift), "x={x:e}");
        }
    }
}

#[test]
fn q31_to_f32_matches_core_conversion() {
    let mut q = i32::MIN;
    loop {
        assert_eq!(
            q31_to_f32_rne(q).to_bits(),
            (q as f32 / 2_147_483_648.0).to_bits(),
            "q={q}"
        );
        match q.checked_add(0x0000_2B67) {
            Some(n) => q = n,
            None => break,
        }
    }
    for q in [
        i32::MIN,
        i32::MAX,
        -1,
        1,
        (1 << 24) + 1,
        (1 << 25) - 1,
        0x00FF_FFFF,
    ] {
        assert_eq!(
            q31_to_f32_rne(q).to_bits(),
            (q as f32 / 2_147_483_648.0).to_bits()
        );
    }
}

#[test]
fn q15_io_conversions_are_exact() {
    for q in i16::MIN..=i16::MAX {
        let f = q15_to_f32_exact(q);
        assert_eq!(f.to_bits(), (q as f32 / 32768.0).to_bits(), "q={q}");
        assert_eq!(f32_to_q15_rne_sat(f), (q, false));
    }
    assert_eq!(f32_to_q15_rne_sat(f32::NAN), (0, false));
    assert_eq!(f32_to_q15_rne_sat(f32::INFINITY), (i16::MAX, true));
    assert_eq!(f32_to_q15_rne_sat(f32::NEG_INFINITY), (i16::MIN, true));
    assert_eq!(f32_to_q15_rne_sat(1.0), (i16::MAX, true));
    assert_eq!(f32_to_q15_rne_sat(-1.0), (i16::MIN, false));
    assert_eq!(f32_to_q15_rne_sat(0.5 / 32768.0), (0, false));
    assert_eq!(f32_to_q15_rne_sat(1.5 / 32768.0), (2, false));
    assert_eq!(f32_to_q15_rne_sat(-2.5 / 32768.0), (-2, false));
    let below_half = f32::from_bits((0.5f32 / 32768.0).to_bits() - 1);
    assert_eq!(f32_to_q15_rne_sat(below_half), (0, false));
    let mut bits = 0u32;
    loop {
        let x = f32::from_bits(bits);
        if !x.is_nan() {
            let r = (x as f64 * 32768.0).round_ties_even();
            let want = if r > 32767.0 {
                (i16::MAX, true)
            } else if r < -32768.0 {
                (i16::MIN, true)
            } else {
                (r as i16, false)
            };
            assert_eq!(f32_to_q15_rne_sat(x), want, "x={x:e}");
        }
        match bits.checked_add(0x0000_3C1B) {
            Some(b) => bits = b,
            None => break,
        }
    }
}

#[test]
fn decimal_grammar_matches_core_float_parser() {
    let alphabet = b"09+-.eE";
    let mut tok = Vec::new();
    fn rec(alpha: &[u8], tok: &mut Vec<u8>, depth: usize) {
        if !tok.is_empty() {
            let s = core::str::from_utf8(tok).unwrap();
            let ours = Decimal::parse(tok).is_some();
            let core = s.parse::<f64>().is_ok();
            assert_eq!(ours, core, "{s:?}");
        }
        if depth == 0 {
            return;
        }
        for &c in alpha {
            tok.push(c);
            rec(alpha, tok, depth - 1);
            tok.pop();
        }
    }
    rec(alphabet, &mut tok, 5);
    for s in [
        "inf",
        "-INF",
        "+Infinity",
        "nan",
        "-NaN",
        "1e1000000000000",
        "1E-0",
    ] {
        assert_eq!(
            Decimal::parse(s.as_bytes()).is_some(),
            s.parse::<f64>().is_ok()
        );
    }
    for s in [
        "infin", "1e", "e1", ".", ",", "1,2,3", "1.2.3", "--1", "1e+", "0x10",
    ] {
        assert!(Decimal::parse(s.as_bytes()).is_none(), "{s:?}");
    }
}

#[test]
fn decimal_ties_match_exact_f64_reference() {
    let mut state = 0x1234_5678u64;
    for i in 0..20_000u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let q = if i < 64 { i } else { (state >> 33) % (1 << 31) };
        let neg = (state >> 7) & 1 == 1;
        for shift in [0u32, 1, 5] {
            let p = 32 - shift;
            let tie = dyadic_decimal(neg, 2 * q + 1, p);
            let x: f64 = tie.parse().unwrap();
            assert_eq!(dec_q31(&tie, shift), q31_ref_f64(x, shift), "{tie}");
            let above = format!("{tie}000000000000000000001");
            let below = format!("{}4{}", &tie[..tie.len() - 1], "9".repeat(22));
            let (va, _) = dec_q31(&above, shift);
            let (vb, sb) = dec_q31(&below, shift);
            let up = q + 1;
            if neg {
                assert_eq!(va as i64, -(up as i64), "{above}");
            } else if up > i32::MAX as u64 {
                assert_eq!(va, i32::MAX, "{above}");
            } else {
                assert_eq!(va as i64, up as i64, "{above}");
            }
            let want_b = if neg { -(q as i64) } else { q as i64 };
            assert_eq!((vb as i64, sb), (want_b, false), "{below}");
        }
    }
}

#[test]
fn nineteen_digit_truncation_counterexample() {
    assert_eq!(dec_q31("0.00000000069849193096160888671875", 0), (2, false));
    assert_eq!(dec_q31("6.9849193096160888671875e-10", 0), (2, false));
    assert_eq!(dec_q31("6,9849193096160888671875E-10", 0), (2, false));
    assert_eq!(dec_q31("2.3283064365386962890625e-10", 0), (0, false));
    assert_eq!(
        dec_q31("2.32830643653869628906250000000000000000000000001e-10", 0),
        (1, false)
    );
    assert_eq!(
        dec_q31("2.3283064365386962890624999999999999999999e-10", 0),
        (0, false)
    );
    assert_eq!(dec_q31("-2.3283064365386962890625e-10", 0), (0, false));
    assert_eq!(
        dec_q31("-2.32830643653869628906250000000000000000000000001e-10", 0),
        (-1, false)
    );
}

#[test]
fn decimal_saturation_extremes_and_comma() {
    assert_eq!(dec_q31("1", 0), (i32::MAX, true));
    assert_eq!(dec_q31("-1", 0), (i32::MIN, false));
    assert_eq!(
        dec_q31("-1.0000000000000000000000000000001", 0),
        (i32::MIN, false)
    );
    assert_eq!(dec_q31("-1.0000000003", 0), (i32::MIN, true));
    assert_eq!(dec_q31("0.99999999976716935634", 0), (i32::MAX, false));
    assert_eq!(
        dec_q31("0.99999999976716935634613037109375", 0),
        (i32::MAX, true)
    );
    assert_eq!(dec_q31("0.5", 0), (1 << 30, false));
    assert_eq!(dec_q31("0,5", 0), (1 << 30, false));
    assert_eq!(dec_q31("-,25", 0), (-(1 << 29), false));
    assert_eq!(dec_q31("5e-1", 0), (1 << 30, false));
    assert_eq!(dec_q31("0.05E+1", 0), (1 << 30, false));
    assert_eq!(
        dec_q31("1.7", 1),
        ((1.7f64 * (1u64 << 30) as f64).round() as i32, false)
    );
    assert_eq!(dec_q31("1e400", 0), (i32::MAX, true));
    assert_eq!(dec_q31("-1e400", 0), (i32::MIN, true));
    assert_eq!(dec_q31("1e-400", 0), (0, false));
    assert_eq!(dec_q31("-1e-400", 0), (0, false));
    assert_eq!(dec_q31("1e999999999999999999999999", 31), (i32::MAX, true));
    assert_eq!(dec_q31("1e-999999999999999999999999", 0), (0, false));
    assert_eq!(dec_q31("0e999999999", 0), (0, false));
    assert_eq!(
        dec_q31("000000000000000000000000000000000.5", 0),
        (1 << 30, false)
    );
    let s = "0.1234567890123456789012345678901234567890";
    let x: f64 = s.parse().unwrap();
    assert_eq!(dec_q31(s, 0), q31_ref_f64(x, 0));
    let s = "-0,9876543210987654321098765";
    let x: f64 = "-0.9876543210987654321098765".parse().unwrap();
    assert_eq!(dec_q31(s, 0), q31_ref_f64(x, 0));
    assert_eq!(dec_q31("1048575.5", 20), (2_147_482_624, false));
    assert_eq!(dec_q31("1048575.99951171875", 20), (i32::MAX, false));
    assert_eq!(dec_q31("1048576", 20), (i32::MAX, true));
    assert!(
        Decimal::parse(b"nan")
            .unwrap()
            .to_fixed_rne(31, -1, 1)
            .is_none()
    );
}

#[test]
fn decimal_random_against_exact_rational_reference() {
    let mut state = 0xDEAD_BEEFu64;
    for _ in 0..200_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let nd = 1 + (state % 24) as u32;
        let d = (state >> 8) as u128 * 0x1_0000 % 10u128.pow(nd);
        let n = (state >> 40) as u32 % 30;
        let shift = (state >> 50) as u32 % 4;
        let k = 31 - shift;
        let s = {
            let ds = format!("{d:0>width$}", width = n as usize + 1);
            let (a, b) = ds.split_at(ds.len() - n as usize);
            format!("{a}.{b}")
        };
        let num = d << (k + 1);
        let den = 10u128.pow(n);
        let f2 = num / den;
        let nz = !num.is_multiple_of(den);
        let mag = rne_from_floor2(f2.min(MAG_CAP as u128) as u64, nz);
        let want = signed_sat(false, mag, i32::MIN as i64, i32::MAX as i64);
        assert_eq!(
            dec_q31(&s, shift),
            (want.0 as i32, want.1),
            "{s} shift={shift}"
        );
    }
}

#[test]
fn headroom_checks_are_exact() {
    let lim = 32767.0f64 / 32768.0;
    for shift in 0..=4u32 {
        let t = lim * (1u64 << shift) as f64;
        let v = Ieee::from_f64_bits(t.to_bits());
        assert!(!ieee_exceeds_q15_headroom(v, shift));
        let above = Ieee::from_f64_bits(t.to_bits() + 1);
        assert!(ieee_exceeds_q15_headroom(above, shift));
        let s = format!("{t}");
        assert!(
            !Decimal::parse(s.as_bytes())
                .unwrap()
                .exceeds_q15_headroom(shift)
        );
        let s = format!("{t}0000000000000000000001");
        assert!(
            Decimal::parse(s.as_bytes())
                .unwrap()
                .exceeds_q15_headroom(shift)
        );
    }
    assert!(
        !Decimal::parse(b"-0.999969482421875")
            .unwrap()
            .exceeds_q15_headroom(0)
    );
    assert!(Decimal::parse(b"-1").unwrap().exceeds_q15_headroom(0));
    assert!(!Decimal::parse(b"1.7").unwrap().exceeds_q15_headroom(1));
    assert!(Decimal::parse(b"1.7").unwrap().exceeds_q15_headroom(0));
    assert!(ieee_exceeds_q15_headroom(
        Ieee::from_f32_bits(f32::INFINITY.to_bits()),
        31
    ));
}
