// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Unit tests for the C-flag IEEE 754 guard (runs without a C compiler).

#[path = "../build_flags.rs"]
mod build_flags;

#[test]
fn accepts_ieee_precise_and_pie_flags() {
    assert!(
        build_flags::check_c_flags([
            "-O2",
            "-ffp-contract=off",
            "-march=rv32imafc_zicsr_zifencei_xespv_xesploop",
            "-mabi=ilp32f",
        ])
        .is_ok()
    );
    assert!(build_flags::check_c_flags(["/O2", "/fp:precise"]).is_ok());
}

#[test]
fn rejects_fast_math_and_contraction_flags() {
    for bad in [
        "-ffast-math",
        "-Ofast",
        "-fassociative-math",
        "-freciprocal-math",
        "-ffinite-math-only",
        "-funsafe-math-optimizations",
        "/fp:fast",
        "/fp:contract",
        "-ffp-contract=fast",
        "-ffp-contract=on",
        "-ffp-model=fast",
    ] {
        let err = build_flags::check_c_flags(["-O2", "-ffp-contract=off", bad]).unwrap_err();
        assert!(
            err.contains(bad) || err.contains(&bad.to_ascii_lowercase()),
            "expected `{bad}` in error `{err}`"
        );
    }
}

#[test]
fn contraction_follows_last_flag() {
    assert!(build_flags::check_c_flags(["-ffp-contract=fast", "-ffp-contract=off"]).is_ok());
    assert!(build_flags::check_c_flags(["-ffp-contract=off", "-ffp-contract=fast"]).is_err());
}
