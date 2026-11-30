// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Unit tests of the ITU-R BS.1770-5 Annex 2 true-peak helper (issue #31, acceptance criterion 2).
//!
//! The expected values are the properties computed in issue #31 from the Annex 2 table, an oracle
//! independent of this implementation.

mod common;

use common::true_peak::{
    ATTENUATION_DB, PHASES, filter_48, max_overread_db, phase_gain_db, true_peak_db,
};
use std::f64::consts::PI;

#[test]
fn per_phase_dc_gains_match_the_annex_2_table() {
    let dc: Vec<f64> = PHASES.iter().map(|p| p.iter().sum()).collect();
    assert!((dc[0] - 1.00159).abs() < 6e-6, "phase 0: {}", dc[0]);
    assert!((dc[3] - 1.00159).abs() < 6e-6, "phase 3: {}", dc[3]);
    assert!((dc[1] - 0.97302).abs() < 6e-6, "phase 1: {}", dc[1]);
    assert!((dc[2] - 0.97302).abs() < 6e-6, "phase 2: {}", dc[2]);
}

/// A symmetric (linear-phase) interpolator: a single wrong digit in one coefficient breaks it.
#[test]
fn the_48_tap_filter_is_exactly_symmetric() {
    let h = filter_48();
    for j in 0..48 {
        assert_eq!(h[j], h[47 - j], "tap {j}");
    }
}

#[test]
fn per_phase_gain_range_from_20_hz_to_20_khz() {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut f = 20.0;
    while f <= 20_000.0 {
        for p in 0..4 {
            let g = phase_gain_db(p, f, 48_000.0);
            lo = lo.min(g);
            hi = hi.max(g);
        }
        f *= 1.01;
    }
    println!("per-phase gain 20 Hz..20 kHz: {lo:.3} .. {hi:.3} dB");
    assert!((-0.2405..=-0.235).contains(&lo), "min {lo}");
    assert!((0.220..=0.2235).contains(&hi), "max {hi}");
}

#[test]
fn over_read_at_997_hz_is_nine_thousandths_of_a_db() {
    let o = max_overread_db(997.0, 48_000.0);
    println!("max over-read at 997 Hz: {o:.4} dB");
    assert!((0.0085..=0.0095).contains(&o), "{o}");
}

/// A 0 dBFS sine at `fs/4` with phase `pi/4` has a sample peak of -3.01 dBFS; the true peak of
/// the underlying waveform is 0 dBFS. The meter must read inside the window of issue #31,
/// [-0.41, +0.23] dB TP: Annex 2, Attachment 1 under-read for an ideal interpolator
/// (-0.168 dB at `n = 4`, `f_norm = 0.25`) plus the interpolator's per-phase gain range.
#[test]
fn self_test_sine_at_a_quarter_of_the_sampling_rate() {
    let x: Vec<f64> = (0..4000)
        .map(|n| (2.0 * PI * 0.25 * n as f64 + PI / 4.0).sin())
        .collect();
    let sample_peak_db = 20.0 * x.iter().fold(0.0f64, |m, v| m.max(v.abs())).log10();
    let tp = true_peak_db(&x);
    println!("sample peak {sample_peak_db:.3} dBFS, true peak {tp:.3} dB TP");
    assert!((sample_peak_db + 3.01).abs() < 0.01);
    assert!((-0.41..=0.23).contains(&tp), "{tp}");
    assert!(
        (tp - 0.045).abs() < 0.005,
        "computed value in issue #31 is +0.045: {tp}"
    );
}

#[test]
fn silence_has_no_peak_and_the_attenuation_is_twelve_db() {
    assert_eq!(true_peak_db(&[0.0; 64]), f64::NEG_INFINITY);
    assert!((ATTENUATION_DB + 12.04).abs() < 1e-12);
    // A constant 0.5 reads its DC gain (phases 0/3: +0.0138 dB) above 20 log10(0.5).
    let tp = true_peak_db(&[0.5; 200]);
    assert!(
        (tp - (20.0 * (0.5f64 * 1.00159).log10())).abs() < 1e-3,
        "{tp}"
    );
}
