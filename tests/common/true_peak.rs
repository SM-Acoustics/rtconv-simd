// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! True-peak meter of ITU-R BS.1770-5 (11/2023), Annex 2, as a test helper (issue #31).
//!
//! The Annex 2 method: attenuate by 12.04 dB, oversample 4x with the 48-tap, 4-phase
//! interpolating FIR given in the annex (12 coefficients per phase), take the absolute value,
//! convert to dB and add the 12.04 dB back. The result is in dB TP (dBTP).
//!
//! The 48 coefficients below are the table of Annex 2 (factual data, quoted with attribution).
//! They were transcribed without the Recommendation at hand and checked, in
//! `tests/true_peak_meter.rs`, against properties computed independently in issue #31 from the
//! printed table: DC gains 1.00159 (phases 0 and 3) and 0.97302 (phases 1 and 2), per-phase gain
//! range -0.24 to +0.22 dB from 20 Hz to 20 kHz, +0.009 dB maximum over-read at 997 Hz, and a
//! self-test reading of +0.045 dB TP. The filter is also exactly symmetric, `h[j] == h[47 - j]`.
//! A maintainer should still compare the 48 numbers with the Recommendation once.
//!
//! Scope: this is a measurement aid for tests, not a conformance claim. It does not implement
//! Annex 1 (K-weighted loudness, gating, LKFS).

use std::f64::consts::PI;

/// Attenuation applied before the interpolator, dB (Annex 2).
pub const ATTENUATION_DB: f64 = -12.04;

/// Annex 2 interpolating FIR, `PHASES[p][k]` = coefficient of tap `k` of phase `p`
/// (`h[4 k + p]` of the 48-tap filter).
pub const PHASES: [[f64; 12]; 4] = [
    [
        0.0017089843750,
        0.0109863281250,
        -0.0196533203125,
        0.0332031250000,
        -0.0594482421875,
        0.1373291015625,
        0.9721679687500,
        -0.1022949218750,
        0.0476074218750,
        -0.0266113281250,
        0.0148925781250,
        -0.0083007812500,
    ],
    [
        -0.0291748046875,
        0.0292968750000,
        -0.0517578125000,
        0.0891113281250,
        -0.1665039062500,
        0.4650878906250,
        0.7797851562500,
        -0.2003173828125,
        0.1015625000000,
        -0.0582275390625,
        0.0330810546875,
        -0.0189208984375,
    ],
    [
        -0.0189208984375,
        0.0330810546875,
        -0.0582275390625,
        0.1015625000000,
        -0.2003173828125,
        0.7797851562500,
        0.4650878906250,
        -0.1665039062500,
        0.0891113281250,
        -0.0517578125000,
        0.0292968750000,
        -0.0291748046875,
    ],
    [
        -0.0083007812500,
        0.0148925781250,
        -0.0266113281250,
        0.0476074218750,
        -0.1022949218750,
        0.9721679687500,
        0.1373291015625,
        -0.0594482421875,
        0.0332031250000,
        -0.0196533203125,
        0.0109863281250,
        0.0017089843750,
    ],
];

/// The 48-tap filter in time order: `h[4 k + p] = PHASES[p][k]`.
pub fn filter_48() -> [f64; 48] {
    let mut h = [0.0; 48];
    for (p, phase) in PHASES.iter().enumerate() {
        for (k, &c) in phase.iter().enumerate() {
            h[4 * k + p] = c;
        }
    }
    h
}

/// Largest absolute value of the 4x oversampled signal, in the units of `x` (linear).
///
/// Follows Annex 2 literally: the input is attenuated by [`ATTENUATION_DB`], the oversampled
/// samples `y[4 n + p] = sum_k PHASES[p][k] * x[n - k]` are rectified, and the attenuation is
/// removed from the maximum. Only outputs whose whole 12-sample support lies inside `x`
/// (`n >= 11`) are read, so that the start of an excerpt, which the meter would see as a step
/// from silence and read as Gibbs overshoot, does not count. Pass a steady-state excerpt.
pub fn true_peak_linear(x: &[f64]) -> f64 {
    let g = 10f64.powf(ATTENUATION_DB / 20.0);
    let mut peak = 0.0f64;
    for n in (PHASES[0].len() - 1)..x.len() {
        for phase in &PHASES {
            let y: f64 = phase
                .iter()
                .enumerate()
                .map(|(k, &c)| c * g * x[n - k])
                .sum();
            peak = peak.max(y.abs());
        }
    }
    peak / g
}

/// True peak in dB TP relative to full scale `1.0`; `-inf` for silence.
pub fn true_peak_db(x: &[f64]) -> f64 {
    20.0 * true_peak_linear(x).log10()
}

/// Gain in dB of phase `p` of the interpolator at `freq_hz` for sampling rate `fs_hz`.
pub fn phase_gain_db(p: usize, freq_hz: f64, fs_hz: f64) -> f64 {
    let w = 2.0 * PI * freq_hz / fs_hz;
    let (re, im) = PHASES[p]
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(re, im), (k, &c)| {
            (re + c * (w * k as f64).cos(), im - c * (w * k as f64).sin())
        });
    20.0 * re.hypot(im).log10()
}

/// Largest over-read of the interpolator at `freq_hz`: the maximum phase gain in dB.
pub fn max_overread_db(freq_hz: f64, fs_hz: f64) -> f64 {
    (0..4)
        .map(|p| phase_gain_db(p, freq_hz, fs_hz))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Largest sum of absolute coefficients of one interpolator phase (2.0228, phase 1): the meter is
/// linear, so an additive error of at most `e` on the samples moves a reading by at most
/// `error_gain() * e` (linear units).
pub fn error_gain() -> f64 {
    PHASES
        .iter()
        .map(|p| p.iter().map(|c| c.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Reads the true peak (Annex 2 meter) of the steady-state output `out[skip..]` of a sine of
/// `tone_hz` at `level_dbfs` through the filter `ir_exact`, and asserts it stays below
/// `||h||_1 A 10^(delta/20) + G (max|out - reference| + ||h||_1 in_lsb / 2)`.
///
/// The first term bounds the true peak of the exact output for such steady-state stimuli
/// (`||h||_1 A` bounds the sample peak by BIBO and `delta` is the interpolator's largest per-phase
/// gain at `tone_hz`); the second is the largest move the meter can see from errors (it is linear
/// and `G = error_gain()` is its largest sum of absolute coefficients): the engine's own residual
/// against the `f64` oracle, and the rounding of the stimulus to the format's grid (at most
/// `in_lsb / 2`, passed through `h`; zero for `f32`). `||h||_1` does not bound the true peak of
/// arbitrary inputs, only of stimuli like this one.
#[allow(clippy::too_many_arguments)]
pub fn assert_true_peak_bound(
    label: &str,
    level_dbfs: f64,
    tone_hz: f64,
    fs_hz: f64,
    ir_exact: &[f64],
    reference: &[f64],
    out: &[f64],
    skip: usize,
    in_lsb: f64,
) {
    let a = 10.0f64.powf(level_dbfs / 20.0);
    let l1: f64 = ir_exact.iter().map(|v| v.abs()).sum();
    let delta = max_overread_db(tone_hz, fs_hz);
    let err = out[skip..]
        .iter()
        .zip(&reference[skip..])
        .map(|(o, r)| (o - r).abs())
        .fold(0.0f64, f64::max);
    let bound_lin = l1 * a * 10f64.powf(delta / 20.0) + error_gain() * (err + l1 * in_lsb / 2.0);
    let bound = 20.0 * bound_lin.log10();
    let tp = true_peak_db(&out[skip..]);
    println!(
        "TP  {label} level={level_dbfs:>5.1} dBFS | ||h||_1={l1:.3} | TP={tp:7.3} dB TP | bound={bound:7.3} dB TP | max_err={err:.2e}"
    );
    assert!(
        tp <= bound,
        "{label} level={level_dbfs} dBFS: true peak {tp:.4} dB TP above the bound {bound:.4} dB TP"
    );
}
