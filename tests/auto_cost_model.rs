// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! The cost model of the automatic layer against the measurements it was fitted to (issues #30
//! and #24). Nothing is timed here: the recorded rows of the repository are parsed and compared
//! with the predictions of the `SelectionProfile` of the same target, so the test is
//! deterministic and fails when a profile constant or the selection logic drifts away from the
//! evidence.
//!
//! - ESP32-C6, Q1.31, cycles per callback: `hardware/esp32c6-embassy/measurements/
//!   2026-11-29-run6-sweep-lens` (`DEVICE_VERIFIED`).
//! - ESP32-P4 (rev v1.3, 360 MHz), `f32`, cycles per callback:
//!   `hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep` (`DEVICE_VERIFIED`,
//!   fitting sweep + disjoint `HOLDOUT` grid post-PR #55/#61).
//! - x86-64 SSE2, nanoseconds per callback: `docs/measurements/auto_selection_ryzen2300u_sse2_v2.csv`
//!   + `_holdout_v2.csv` (`HOST_ONLY`, AMD Ryzen 3 PRO 2300U under WSL2, post-PR #55/#61).
//! - x86-64 AVX2+FMA, nanoseconds per callback: `docs/measurements/auto_selection_ryzen2300u_avx2.csv`
//!   + `_holdout.csv` (`HOST_ONLY`, AMD Ryzen 3 PRO 2300U under WSL2, post-PR #55/#61).
//! - AArch64 NEON, nanoseconds per callback: `docs/measurements/auto_selection_moto_g53_neon.csv`
//!   + `_holdout.csv` (`DEVICE_VERIFIED`, Motorola Moto G53 5G BIG `cpu7`, post-PR #55/#61).
#![cfg(feature = "auto")]

use rtconv_simd::auto::{Hints, Objective, SelectedEngine, SelectionProfile};
use std::collections::HashMap;

const DEVICE_REPORT: &str =
    include_str!("../hardware/esp32c6-embassy/measurements/2026-11-29-run6-sweep-lens/report.txt");
const P4_REPORT: &str =
    include_str!("../hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep/report.txt");
const HOST_CSV: &str = include_str!("../docs/measurements/auto_selection_ryzen2300u_sse2_v2.csv");
const HOST_HOLDOUT_CSV: &str =
    include_str!("../docs/measurements/auto_selection_ryzen2300u_sse2_holdout_v2.csv");
const HOST_AVX2_CSV: &str = include_str!("../docs/measurements/auto_selection_ryzen2300u_avx2.csv");
const HOST_AVX2_HOLDOUT_CSV: &str =
    include_str!("../docs/measurements/auto_selection_ryzen2300u_avx2_holdout.csv");
const NEON_CSV: &str = include_str!("../docs/measurements/auto_selection_moto_g53_neon.csv");
const NEON_HOLDOUT_CSV: &str =
    include_str!("../docs/measurements/auto_selection_moto_g53_neon_holdout.csv");

/// `(candidate, taps, callback) -> (mean, worst)` in the unit of the source.
type Measured = HashMap<(String, usize, usize), (f64, f64)>;

fn device_rows() -> Measured {
    parse_report(DEVICE_REPORT)
}

/// Rows of a firmware report: `RTCONV|<tag>|engine=<e> taps=<n> block=<L> mean_cycles=<..>
/// max_cycles=<..>`.
fn parse_report_tag(report: &str, tag: &str) -> Measured {
    let prefix = format!("RTCONV|{tag}|engine=");
    let field_prefix = format!("RTCONV|{tag}|engine");
    let mut m = Measured::new();
    for line in report.lines() {
        if !line.contains(&prefix) || line.contains("error") {
            continue;
        }
        let field = |name: &str| -> Option<&str> {
            line.split_whitespace()
                .find_map(|w| w.strip_prefix(&format!("{name}=")))
        };
        let (Some(e), Some(t), Some(l), Some(mean), Some(max)) = (
            field(&field_prefix).or_else(|| {
                line.split("engine=")
                    .nth(1)
                    .and_then(|r| r.split_whitespace().next())
            }),
            field("taps"),
            field("block"),
            field("mean_cycles"),
            field("max_cycles"),
        ) else {
            continue;
        };
        m.insert(
            (e.to_string(), t.parse().unwrap(), l.parse().unwrap()),
            (mean.parse().unwrap(), max.parse().unwrap()),
        );
    }
    m
}

fn parse_report(report: &str) -> Measured {
    parse_report_tag(report, "SWEEP")
}

fn parse_holdout_report(report: &str) -> Measured {
    parse_report_tag(report, "HOLDOUT")
}

/// Host rows in nanoseconds: (tmean, p99).
fn host_rows() -> Measured {
    host_rows_from(HOST_CSV)
}

fn host_rows_from(csv: &str) -> Measured {
    let mut m = Measured::new();
    for line in csv.lines() {
        if line.starts_with('#') || line.starts_with("taps,") || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        let (taps, l): (usize, usize) = (f[0].parse().unwrap(), f[1].parse().unwrap());
        let (mean, p99): (f64, f64) = (f[3].parse().unwrap(), f[5].parse().unwrap());
        m.insert((f[2].to_string(), taps, l), (mean * 1e3, p99 * 1e3));
    }
    m
}

fn rel_err(pred: f64, meas: f64) -> f64 {
    pred / meas - 1.0
}

#[test]
fn the_recorded_rows_parse() {
    let d = device_rows();
    assert!(d.len() > 100, "device rows: {}", d.len());
    assert!(d.contains_key(&("hybrid_64".to_string(), 1024, 64)));
    let h = host_rows();
    assert!(h.len() > 400, "host rows: {}", h.len());
    assert!(h.contains_key(&("Hybrid(128)".to_string(), 8192, 64)));
}

// ------------------------------------------------------------------------------------------
// ESP32-C6, Q1.31
// ------------------------------------------------------------------------------------------

#[test]
fn c6_profile_predicts_the_measured_means() {
    let p = SelectionProfile::ESP32_C6_Q31;
    let rows = device_rows();
    let (mut errs, mut worst_errs) = (Vec::new(), Vec::new());
    for ((e, taps, l), &(mean, max)) in &rows {
        let cost = if e == "direct" {
            p.direct(*taps, *l)
        } else if let Some(b) = e.strip_prefix("hybrid_") {
            let Some(c) = p.hybrid(*taps, b.parse().unwrap(), *l, false) else {
                continue;
            };
            worst_errs.push(rel_err(c.worst_units(), max));
            c
        } else {
            continue; // NUPC rows are checked against the templates below
        };
        errs.push((rel_err(cost.mean_units(), mean), e.clone(), *taps, *l));
    }
    assert!(errs.len() > 90);
    let mean_abs = errs.iter().map(|x| x.0.abs()).sum::<f64>() / errs.len() as f64;
    let max_abs = errs.iter().map(|x| x.0.abs()).fold(0.0, f64::max);
    eprintln!(
        "c6 means: {} rows, mean |error| {mean_abs:.3}, max |error| {max_abs:.3}",
        errs.len()
    );
    assert!(mean_abs <= 0.08, "mean |error| {mean_abs:.3}");
    assert!(max_abs <= 0.25, "max |error| {max_abs:.3}: {errs:?}");
    // The burst structure of the worst callback is predicted too (the measured worst call also
    // holds the first, cold-cache one, so the prediction may sit below it).
    let worst_mean_abs = worst_errs.iter().map(|e| e.abs()).sum::<f64>() / worst_errs.len() as f64;
    assert!(
        worst_mean_abs <= 0.15,
        "worst mean |error| {worst_mean_abs:.3}"
    );
}

#[test]
fn c6_profile_nupc_means_within_a_quarter() {
    let p = SelectionProfile::ESP32_C6_Q31;
    let rows = device_rows();
    let mut n = 0;
    for ((e, taps, l), &(mean, _)) in &rows {
        if e != "nupc_preset" {
            continue;
        }
        let Some(c) = p.nupc(*taps, *l) else { continue };
        n += 1;
        let err = rel_err(c.mean_units(), mean);
        assert!(err.abs() <= 0.30, "nupc taps={taps} L={l}: error {err:.3}");
    }
    assert!(n >= 10, "only {n} NUPC rows were comparable");
}

/// The engine the C6 profile picks has a measured worst callback within 15 % of the best
/// measured candidate (10 % at nine points in ten), over every filter length and callback of the
/// device sweep.
#[test]
fn c6_selection_is_within_the_regret_bound_of_the_measured_best() {
    let p = SelectionProfile::ESP32_C6_Q31;
    let rows = device_rows();
    let mut keys: Vec<(usize, usize)> = rows.keys().map(|(_, t, l)| (*t, *l)).collect();
    keys.sort_unstable();
    keys.dedup();
    let (mut regrets, mut skipped) = (Vec::new(), 0);
    for (taps, l) in keys {
        let hints = Hints::DEFAULT.with_callback_len(l);
        let name = match p.select_q31(taps, &hints) {
            SelectedEngine::Q31Direct => "direct".to_string(),
            SelectedEngine::Q31Hybrid { block_size } => format!("hybrid_{block_size}"),
            SelectedEngine::Q31NonUniform => "nupc_preset".to_string(),
            other => panic!("unexpected {other:?}"),
        };
        let measured: Vec<(&String, f64)> = rows
            .iter()
            .filter(|((e, t, ll), _)| *t == taps && *ll == l && e != "auto")
            .map(|((e, ..), v)| (e, v.1))
            .collect();
        let Some(chosen) = measured.iter().find(|(e, _)| **e == name).map(|x| x.1) else {
            skipped += 1;
            continue;
        };
        let best = measured.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        regrets.push((chosen / best, taps, l, name));
    }
    assert!(
        regrets.len() >= 20 && skipped <= 2,
        "{} compared, {skipped} skipped",
        regrets.len()
    );
    let within10 = regrets.iter().filter(|r| r.0 <= 1.10).count() as f64 / regrets.len() as f64;
    let max = regrets.iter().map(|r| r.0).fold(0.0, f64::max);
    eprintln!(
        "c6 worst objective: {} points, within 10 %: {within10:.3}, max regret {max:.3}",
        regrets.len()
    );
    assert!(max <= 1.15, "max regret {max:.3}: {regrets:?}");
    assert!(within10 >= 0.9, "within 10 %: {within10:.2}: {regrets:?}");
}

// ------------------------------------------------------------------------------------------
// Host, x86-64 SSE2
// ------------------------------------------------------------------------------------------

#[test]
fn host_profile_predicts_the_measured_hybrid_means() {
    let p = SelectionProfile::X86_SSE2;
    let rows = host_rows();
    let mut errs = Vec::new();
    for ((e, taps, l), &(mean, _)) in &rows {
        if let Some(b) = e.strip_prefix("Hybrid(").and_then(|r| r.strip_suffix(')'))
            && let Some(c) = p.hybrid(*taps, b.parse().unwrap(), *l, true)
        {
            errs.push(rel_err(c.mean_units(), mean));
        }
    }
    assert!(errs.len() > 300);
    let mean_abs = errs.iter().map(|e| e.abs()).sum::<f64>() / errs.len() as f64;
    let within = errs.iter().filter(|e| e.abs() <= 0.25).count() as f64 / errs.len() as f64;
    eprintln!(
        "host hybrid means: {} rows, mean |error| {mean_abs:.3}, within 25 %: {within:.3}",
        errs.len()
    );
    assert!(mean_abs <= 0.10, "mean |error| {mean_abs:.3}");
    assert!(within >= 0.97, "within 25 %: {within:.3}");
}

#[test]
fn host_profile_predicts_the_measured_direct_means() {
    let p = SelectionProfile::X86_SSE2;
    let rows = host_rows();
    let mut errs = Vec::new();
    for ((e, taps, l), &(mean, _)) in &rows {
        if e == "Direct" && *taps >= 32 {
            errs.push(rel_err(p.direct(*taps, *l).mean_units(), mean));
        }
    }
    assert!(errs.len() >= 30);
    let max_abs = errs.iter().map(|e| e.abs()).fold(0.0, f64::max);
    assert!(max_abs <= 0.25, "max |error| {max_abs:.3}");
}

/// Measured value of `engine` at a grid point: the non-uniform candidate is the better of the
/// bench's optimizer plan and the plan `Convolver` itself built, when it did.
fn host_value(
    rows: &Measured,
    engine: &SelectedEngine,
    taps: usize,
    l: usize,
    worst: bool,
) -> Option<f64> {
    let pick = |name: &str| {
        rows.get(&(name.to_string(), taps, l))
            .map(|v| if worst { v.1 } else { v.0 })
    };
    match engine {
        SelectedEngine::Direct => pick("Direct"),
        SelectedEngine::Hybrid { block_size } => pick(&format!("Hybrid({block_size})")),
        SelectedEngine::NonUniform => match (pick("NonUniform"), pick("auto:NonUniform")) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        },
        _ => None,
    }
}

fn host_regrets(objective: Objective) -> Vec<(f64, usize, usize, SelectedEngine)> {
    profile_regrets_in(SelectionProfile::X86_SSE2, &host_rows(), objective)
}

fn host_regrets_in(
    rows: &Measured,
    objective: Objective,
) -> Vec<(f64, usize, usize, SelectedEngine)> {
    profile_regrets_in(SelectionProfile::X86_SSE2, rows, objective)
}

fn profile_regrets_in(
    p: SelectionProfile,
    rows: &Measured,
    objective: Objective,
) -> Vec<(f64, usize, usize, SelectedEngine)> {
    let worst = objective == Objective::WorstCallback;
    let mut keys: Vec<(usize, usize)> = rows.keys().map(|(_, t, l)| (*t, *l)).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut out = Vec::new();
    for (taps, l) in keys {
        if taps < 32 {
            continue;
        }
        let hints = Hints::DEFAULT
            .with_callback_len(l)
            .with_objective(objective);
        let chosen = p.select_f32(taps, &hints);
        let Some(c) = host_value(rows, &chosen, taps, l, worst) else {
            continue;
        };
        let mut best = f64::INFINITY;
        let candidates = std::iter::once(SelectedEngine::Direct)
            .chain(
                [32usize, 64, 128, 256, 512, 1024]
                    .map(|b| SelectedEngine::Hybrid { block_size: b }),
            )
            .chain(std::iter::once(SelectedEngine::NonUniform));
        for cand in candidates {
            if let Some(v) = host_value(rows, &cand, taps, l, worst) {
                best = best.min(v);
            }
        }
        out.push((c / best, taps, l, chosen));
    }
    out
}

/// Mean-load objective: the choice has a measured mean within 10 % of the best candidate at 95 %
/// of the grid points and within 25 % at every one.
#[test]
fn host_mean_objective_is_within_the_regret_bound() {
    let r = host_regrets(Objective::MeanLoad);
    assert!(r.len() >= 70, "{} points", r.len());
    let within10 = r.iter().filter(|x| x.0 <= 1.10).count() as f64 / r.len() as f64;
    let max = r.iter().map(|x| x.0).fold(0.0, f64::max);
    eprintln!(
        "host mean objective: {} points, within 10 %: {within10:.3}, max regret {max:.3}",
        r.len()
    );
    assert!(within10 >= 0.95, "within 10 %: {within10:.3}: {r:?}");
    assert!(max <= 1.25, "max regret {max:.3}: {r:?}");
}

/// Worst-callback objective, judged on the measured p99. The p99 of a single candidate on a shared
/// virtual machine is noisy (one hybrid block can sit two to three times above its neighbours with
/// no structural cause), so the bound is looser than for the mean: the median regret is 1 and
/// four points in five are within 10 %.
#[test]
fn host_worst_objective_is_within_the_regret_bound() {
    let r = host_regrets(Objective::WorstCallback);
    assert!(r.len() >= 70, "{} points", r.len());
    let mut sorted: Vec<f64> = r.iter().map(|x| x.0).collect();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let within10 = r.iter().filter(|x| x.0 <= 1.10).count() as f64 / r.len() as f64;
    eprintln!(
        "host worst objective: {} points, median regret {median:.3}, within 10 %: {within10:.3}",
        r.len()
    );
    assert!(median <= 1.01, "median regret {median:.3}");
    assert!(within10 >= 0.80, "within 10 %: {within10:.3}: {r:?}");
}

// ------------------------------------------------------------------------------------------
// ESP32-P4, f32
// ------------------------------------------------------------------------------------------

#[test]
fn p4_profile_predicts_the_measured_means() {
    let p = SelectionProfile::ESP32_P4_F32;
    let rows = parse_report(P4_REPORT);
    assert!(rows.len() > 150, "p4 rows: {}", rows.len());
    let mut errs = Vec::new();
    for ((e, taps, l), &(mean, _)) in &rows {
        let cost = if e == "direct" {
            p.direct(*taps, *l)
        } else if let Some(b) = e.strip_prefix("hybrid_") {
            let Some(c) = p.hybrid(*taps, b.parse().unwrap(), *l, true) else {
                continue;
            };
            c
        } else {
            continue;
        };
        errs.push((rel_err(cost.mean_units(), mean), e.clone(), *taps, *l));
    }
    let mean_abs = errs.iter().map(|x| x.0.abs()).sum::<f64>() / errs.len() as f64;
    let max_abs = errs.iter().map(|x| x.0.abs()).fold(0.0, f64::max);
    eprintln!(
        "p4 means: {} rows, mean |error| {mean_abs:.3}, max |error| {max_abs:.3}",
        errs.len()
    );
    assert!(mean_abs <= 0.05, "mean |error| {mean_abs:.3}");
    assert!(max_abs <= 0.25, "max |error| {max_abs:.3}: {errs:?}");
}

/// The engine the P4 profile picks has a measured mean within 10 % of the best measured candidate
/// at every point, and a measured worst call within 15 % from 512 taps on (below that the first,
/// cold call of a run dominates the maximum).
#[test]
fn p4_selection_is_within_the_regret_bound_of_the_measured_best() {
    let p = SelectionProfile::ESP32_P4_F32;
    let rows = parse_report(P4_REPORT);
    let mut keys: Vec<(usize, usize)> = rows.keys().map(|(_, t, l)| (*t, *l)).collect();
    keys.sort_unstable();
    keys.dedup();
    let (mut mean_regret, mut worst_regret) = (Vec::new(), Vec::new());
    for (taps, l) in keys {
        let hints = Hints::DEFAULT.with_callback_len(l);
        let name = match p.select_f32(taps, &hints) {
            SelectedEngine::Direct => "direct".to_string(),
            SelectedEngine::Hybrid { block_size } => format!("hybrid_{block_size}"),
            SelectedEngine::NonUniform => "nupc_preset".to_string(),
            other => panic!("unexpected {other:?}"),
        };
        let measured: Vec<(&String, (f64, f64))> = rows
            .iter()
            .filter(|((e, t, ll), _)| *t == taps && *ll == l && e != "auto")
            .map(|((e, ..), v)| (e, *v))
            .collect();
        let Some(chosen) = measured.iter().find(|(e, _)| **e == name).map(|x| x.1) else {
            continue;
        };
        let best_mean = measured.iter().map(|x| x.1.0).fold(f64::INFINITY, f64::min);
        let best_max = measured.iter().map(|x| x.1.1).fold(f64::INFINITY, f64::min);
        mean_regret.push((chosen.0 / best_mean, taps, l, name.clone()));
        if taps >= 512 {
            worst_regret.push((chosen.1 / best_max, taps, l, name));
        }
    }
    let m = mean_regret.iter().map(|r| r.0).fold(0.0, f64::max);
    let w = worst_regret.iter().map(|r| r.0).fold(0.0, f64::max);
    eprintln!(
        "p4 selection: {} mean points (max regret {m:.3}), {} worst points (max regret {w:.3})",
        mean_regret.len(),
        worst_regret.len()
    );
    assert!(mean_regret.len() >= 20);
    assert!(m <= 1.10, "mean regret {m:.3}: {mean_regret:?}");
    assert!(w <= 1.15, "worst regret {w:.3}: {worst_regret:?}");
}

// ------------------------------------------------------------------------------------------
// Hold-out (adversarial review F08): points the model was not fitted to
// ------------------------------------------------------------------------------------------

/// The fit is judged on the grid it was fitted to; a model can look good there and fail between
/// the points. This run (`docs/measurements/auto_selection_ryzen2300u_sse2_holdout.csv`) uses
/// taps and callback lengths that are on no fitting grid (callback 256 was never measured).
/// Same machine, so it tests interpolation across the grid, **not** another CPU: that is still
/// open (`docs/ADVERSARIAL-QA.md` H).
#[test]
fn host_holdout_points_are_inside_the_regret_bound() {
    let rows = host_rows_from(HOST_HOLDOUT_CSV);
    let fit = host_rows();
    assert!(
        rows.keys()
            .all(|(_, t, l)| !fit.contains_key(&("Direct".to_string(), *t, *l)) || *t < 32),
        "a hold-out point is also a fitting point"
    );
    let r = host_regrets_in(&rows, Objective::MeanLoad);
    assert!(r.len() >= 20, "{} hold-out points", r.len());
    let within10 = r.iter().filter(|x| x.0 <= 1.10).count() as f64 / r.len() as f64;
    let max = r.iter().map(|x| x.0).fold(0.0, f64::max);
    eprintln!(
        "host hold-out, mean objective: {} points, within 10 %: {within10:.3}, max regret {max:.3}",
        r.len()
    );
    for x in r.iter().filter(|x| x.0 > 1.10) {
        eprintln!(
            "  above 10 %: regret {:.3} at taps {} callback {} ({:?})",
            x.0, x.1, x.2, x.3
        );
    }
    // The bounds of the fitted grid (`host_mean_objective_is_within_the_regret_bound`). Measured
    // out of sample: 24 of 24 points within 10 %, max regret 1.053 (fitted grid: 98.7 % within
    // 10 %, max 1.155). The end-to-end `Convolver` rows of the same run, which carry the
    // engine's own overhead, are at most 12.7 % above the best candidate (23 of 24 within 10 %).
    assert!(max <= 1.25, "max regret {max:.3}: {r:?}");
    assert!(within10 >= 0.95, "within 10 %: {within10:.3}: {r:?}");
}

/// Adversarial review R2 (finding F12): when `L >= B` is not a multiple of `B`, the worst
/// callback executes `ceil(L / B)` tail steps, not `L / B` (the mean). Verified against a
/// deterministic alignment trace of the staging state machine across `(L, B)` pairs.
#[test]
fn hybrid_worst_callback_for_non_multiple_l_ge_b_bounds_actual_steps() {
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    // Use ESP32_C6_Q31 (`w_hybrid = 1000`, burst tail) so `cost.worst` equals `worst_structure`
    // directly with no jitter multiplier masking the structural step count.
    let p = SelectionProfile::ESP32_C6_Q31;
    let taps = 2048usize;
    for l in [48usize, 96, 100, 160] {
        for b in [32usize, 64, 128] {
            if l < b {
                continue;
            }
            // Exact periodic trace of `Q31HybridConvolver::process_block` /
            // `HybridConvolver::process_block` staging loop over a full period `b / gcd(l, b)`.
            let period = b / gcd(l, b);
            let mut tail_pos = 0usize;
            let mut max_steps = 0usize;
            for _ in 0..period {
                let mut done = 0usize;
                let mut steps = 0usize;
                while done < l {
                    let chunk = (l - done).min(b - tail_pos);
                    tail_pos += chunk;
                    done += chunk;
                    if tail_pos == b {
                        steps += 1;
                        tail_pos = 0;
                    }
                }
                max_steps = max_steps.max(steps);
            }
            assert_eq!(tail_pos, 0, "full cycle must return to initial alignment");
            assert_eq!(
                max_steps,
                l.div_ceil(b),
                "L={l} B={b}: actual max tail steps per callback must equal ceil(L/B)"
            );

            let c = p.hybrid(taps, b, l, false).unwrap();
            // Reference head and single-step cost from the exact aligned case `L = b`:
            // at `L = b`, `mean == head(b) + step`, while `direct` + `hybrid_call` gives `head`.
            let head = p.engine.direct_call
                + p.engine.hybrid_call
                + l as u64 * (p.engine.direct_sample + b as u64 * p.kernels.direct_mac);
            // Since `mean = head + (l * step) / b`, reconstruct `step` from `L = b`:
            let c_b = p.hybrid(taps, b, b, false).unwrap();
            let head_b = p.engine.direct_call
                + p.engine.hybrid_call
                + b as u64 * (p.engine.direct_sample + b as u64 * p.kernels.direct_mac);
            let step = c_b.mean - head_b;
            let expected_worst = head + max_steps as u64 * step;
            assert!(
                c.worst >= expected_worst,
                "F12 L={l} B={b}: predicted worst {} < structural bound {} (mean {}, max_steps {})",
                c.worst,
                expected_worst,
                c.mean,
                max_steps
            );
            if !l.is_multiple_of(b) {
                assert!(
                    c.worst > c.mean,
                    "F12 L={l} B={b}: non-multiple L >= B must have worst > mean"
                );
            } else {
                assert_eq!(
                    c.worst, c.mean,
                    "L={l} B={b}: exact multiple has worst == mean"
                );
            }
        }
    }
}

/// Adversarial review R2 (finding F13): hold-out validation for `Objective::WorstCallback`
/// on `docs/measurements/auto_selection_ryzen2300u_sse2_holdout.csv` (using the same p99 metric
/// and bounds as the fitted-grid test `host_worst_objective_is_within_the_regret_bound`).
#[test]
fn host_holdout_worst_callback_is_within_the_regret_bound() {
    let rows = host_rows_from(HOST_HOLDOUT_CSV);
    let r = host_regrets_in(&rows, Objective::WorstCallback);
    assert!(r.len() >= 20, "{} hold-out points", r.len());
    let mut sorted: Vec<f64> = r.iter().map(|x| x.0).collect();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let within10 = r.iter().filter(|x| x.0 <= 1.10).count() as f64 / r.len() as f64;
    let max = sorted.last().copied().unwrap_or(0.0);
    eprintln!(
        "host hold-out, worst objective: {} points, median regret {median:.3}, within 10 %: {within10:.3}, max regret {max:.3}",
        r.len()
    );
    for x in r.iter().filter(|x| x.0 > 1.10) {
        eprintln!(
            "  above 10 %: regret {:.3} at taps {} callback {} ({:?})",
            x.0, x.1, x.2, x.3
        );
    }
    // Same bounds as the fitted grid (`host_worst_objective_is_within_the_regret_bound`):
    // median <= 1.01 and at least 80 % of points within 10 % of the best measured p99.
    assert!(median <= 1.01, "median regret {median:.3}");
    assert!(within10 >= 0.80, "within 10 %: {within10:.3}: {r:?}");
}

// ------------------------------------------------------------------------------------------
// Host, x86-64 AVX2+FMA (post-PR #55/#61 dedicated engine calibration + disjoint hold-out)
// ------------------------------------------------------------------------------------------

#[test]
fn avx2_profile_predicts_measured_means_and_regret_bounds() {
    let p = SelectionProfile::X86_AVX2;
    let fit = host_rows_from(HOST_AVX2_CSV);
    let holdout = host_rows_from(HOST_AVX2_HOLDOUT_CSV);
    assert!(fit.len() > 400, "avx2 fit rows: {}", fit.len());
    assert!(
        holdout
            .keys()
            .all(|(_, t, l)| !fit.contains_key(&("Direct".to_string(), *t, *l)) || *t < 32),
        "an AVX2 hold-out point is also a fitting point"
    );

    let mut hybrid_errs = Vec::new();
    let mut direct_errs = Vec::new();
    for ((e, taps, l), &(mean, _)) in &fit {
        if e == "Direct" && *taps >= 32 {
            direct_errs.push(rel_err(p.direct(*taps, *l).mean_units(), mean));
        } else if let Some(b) = e.strip_prefix("Hybrid(").and_then(|r| r.strip_suffix(')'))
            && let Some(c) = p.hybrid(*taps, b.parse().unwrap(), *l, true)
        {
            hybrid_errs.push(rel_err(c.mean_units(), mean));
        }
    }
    assert!(hybrid_errs.len() > 300);
    assert!(direct_errs.len() >= 30);
    let mean_abs = hybrid_errs.iter().map(|e| e.abs()).sum::<f64>() / hybrid_errs.len() as f64;
    let within25 =
        hybrid_errs.iter().filter(|e| e.abs() <= 0.25).count() as f64 / hybrid_errs.len() as f64;
    let direct_max = direct_errs.iter().map(|e| e.abs()).fold(0.0, f64::max);
    eprintln!(
        "avx2 fit: {} hybrid rows (mean |err| {mean_abs:.3}, within 25 %: {within25:.3}), direct max |err| {direct_max:.3}",
        hybrid_errs.len()
    );
    assert!(mean_abs <= 0.10, "avx2 hybrid mean |error| {mean_abs:.3}");
    assert!(within25 >= 0.97, "avx2 hybrid within 25 %: {within25:.3}");
    assert!(
        direct_max <= 0.25,
        "avx2 direct max |error| {direct_max:.3}"
    );

    for (label, rows, min_pts, worst_within10_min) in [
        ("avx2 fit", &fit, 70usize, 0.75f64),
        // WSL2 VM p99 jitter on short taps (e.g., Hybrid(32) spikes) gives slightly looser
        // single-run p99 bounds on the 24-point hold-out while median regret remains 1.000.
        ("avx2 hold-out", &holdout, 20usize, 0.70f64),
    ] {
        let rm = profile_regrets_in(p, rows, Objective::MeanLoad);
        assert!(rm.len() >= min_pts, "{label}: {} mean points", rm.len());
        let within10_m = rm.iter().filter(|x| x.0 <= 1.10).count() as f64 / rm.len() as f64;
        let max_m = rm.iter().map(|x| x.0).fold(0.0, f64::max);
        eprintln!(
            "{label} mean: {} pts, within 10 %: {within10_m:.3}, max {max_m:.3}",
            rm.len()
        );
        assert!(
            within10_m >= 0.95,
            "{label} mean within 10 %: {within10_m:.3}: {rm:?}"
        );
        assert!(max_m <= 1.25, "{label} mean max regret {max_m:.3}: {rm:?}");

        let rw = profile_regrets_in(p, rows, Objective::WorstCallback);
        assert!(rw.len() >= min_pts, "{label}: {} worst points", rw.len());
        let mut sorted: Vec<f64> = rw.iter().map(|x| x.0).collect();
        sorted.sort_by(f64::total_cmp);
        let median_w = sorted[sorted.len() / 2];
        let within10_w = rw.iter().filter(|x| x.0 <= 1.10).count() as f64 / rw.len() as f64;
        eprintln!(
            "{label} worst: {} pts, median {median_w:.3}, within 10 %: {within10_w:.3}",
            rw.len()
        );
        assert!(median_w <= 1.01, "{label} worst median {median_w:.3}");
        assert!(
            within10_w >= worst_within10_min,
            "{label} worst within 10 %: {within10_w:.3}: {rw:?}"
        );
    }
}

// ------------------------------------------------------------------------------------------
// AArch64 NEON, Motorola Moto G53 5G BIG cpu7 (DEVICE_VERIFIED + disjoint hold-out)
// ------------------------------------------------------------------------------------------

#[test]
fn neon_profile_predicts_measured_means_and_regret_bounds() {
    let p = SelectionProfile::AARCH64_NEON;
    let fit = host_rows_from(NEON_CSV);
    let holdout = host_rows_from(NEON_HOLDOUT_CSV);
    assert!(fit.len() > 400, "neon fit rows: {}", fit.len());
    assert!(
        holdout
            .keys()
            .all(|(_, t, l)| !fit.contains_key(&("Direct".to_string(), *t, *l)) || *t < 32),
        "a NEON hold-out point is also a fitting point"
    );

    let mut hybrid_errs = Vec::new();
    let mut direct_errs = Vec::new();
    for ((e, taps, l), &(mean, _)) in &fit {
        if e == "Direct" && *taps >= 32 {
            direct_errs.push(rel_err(p.direct(*taps, *l).mean_units(), mean));
        } else if let Some(b) = e.strip_prefix("Hybrid(").and_then(|r| r.strip_suffix(')'))
            && let Some(c) = p.hybrid(*taps, b.parse().unwrap(), *l, true)
        {
            hybrid_errs.push(rel_err(c.mean_units(), mean));
        }
    }
    assert!(hybrid_errs.len() >= 250);
    assert!(direct_errs.len() >= 30);
    let mean_abs = hybrid_errs.iter().map(|e| e.abs()).sum::<f64>() / hybrid_errs.len() as f64;
    let within25 =
        hybrid_errs.iter().filter(|e| e.abs() <= 0.25).count() as f64 / hybrid_errs.len() as f64;
    let direct_max = direct_errs.iter().map(|e| e.abs()).fold(0.0, f64::max);
    eprintln!(
        "neon fit: {} hybrid rows (mean |err| {mean_abs:.3}, within 25 %: {within25:.3}), direct max |err| {direct_max:.3}",
        hybrid_errs.len()
    );
    assert!(mean_abs <= 0.10, "neon hybrid mean |error| {mean_abs:.3}");
    assert!(within25 >= 0.95, "neon hybrid within 25 %: {within25:.3}");
    assert!(
        direct_max <= 0.25,
        "neon direct max |error| {direct_max:.3}"
    );

    for (label, rows, min_pts) in [("neon fit", &fit, 60usize), ("neon hold-out", &holdout, 20)] {
        let rm = profile_regrets_in(p, rows, Objective::MeanLoad);
        assert!(rm.len() >= min_pts, "{label}: {} mean points", rm.len());
        let within10_m = rm.iter().filter(|x| x.0 <= 1.10).count() as f64 / rm.len() as f64;
        let max_m = rm.iter().map(|x| x.0).fold(0.0, f64::max);
        eprintln!(
            "{label} mean: {} pts, within 10 %: {within10_m:.3}, max {max_m:.3}",
            rm.len()
        );
        assert!(
            within10_m >= 0.95,
            "{label} mean within 10 %: {within10_m:.3}: {rm:?}"
        );
        assert!(max_m <= 1.15, "{label} mean max regret {max_m:.3}: {rm:?}");

        let rw = profile_regrets_in(p, rows, Objective::WorstCallback);
        assert!(rw.len() >= min_pts, "{label}: {} worst points", rw.len());
        let mut sorted: Vec<f64> = rw.iter().map(|x| x.0).collect();
        sorted.sort_by(f64::total_cmp);
        let median_w = sorted[sorted.len() / 2];
        let within10_w = rw.iter().filter(|x| x.0 <= 1.10).count() as f64 / rw.len() as f64;
        eprintln!(
            "{label} worst: {} pts, median {median_w:.3}, within 10 %: {within10_w:.3}",
            rw.len()
        );
        assert!(median_w <= 1.01, "{label} worst median {median_w:.3}");
        assert!(
            within10_w >= 0.85,
            "{label} worst within 10 %: {within10_w:.3}: {rw:?}"
        );
    }
}

// ------------------------------------------------------------------------------------------
// ESP32-P4, f32 disjoint hold-out (DEVICE_VERIFIED, L in {48, 96})
// ------------------------------------------------------------------------------------------

#[test]
fn p4_holdout_points_are_inside_the_regret_bound() {
    let p = SelectionProfile::ESP32_P4_F32;
    let fit = parse_report(P4_REPORT);
    let holdout = parse_holdout_report(P4_REPORT);
    assert!(holdout.len() >= 80, "p4 holdout rows: {}", holdout.len());
    assert!(
        holdout.keys().all(
            |(_, t, l)| !fit.contains_key(&("direct".to_string(), *t, *l))
                && !fit.contains_key(&("hybrid_64".to_string(), *t, *l))
        ),
        "a P4 hold-out point overlaps the fitting sweep"
    );

    let mut errs = Vec::new();
    for ((e, taps, l), &(mean, _)) in &holdout {
        let cost = if e == "direct" {
            p.direct(*taps, *l)
        } else if let Some(b) = e.strip_prefix("hybrid_") {
            let Some(c) = p.hybrid(*taps, b.parse().unwrap(), *l, true) else {
                continue;
            };
            c
        } else {
            continue;
        };
        errs.push(rel_err(cost.mean_units(), mean));
    }
    let mean_abs = errs.iter().map(|e| e.abs()).sum::<f64>() / errs.len() as f64;
    let max_abs = errs.iter().map(|e| e.abs()).fold(0.0, f64::max);
    eprintln!(
        "p4 hold-out means: {} rows, mean |error| {mean_abs:.3}, max |error| {max_abs:.3}",
        errs.len()
    );
    assert!(mean_abs <= 0.05, "p4 hold-out mean |error| {mean_abs:.3}");
    assert!(max_abs <= 0.25, "p4 hold-out max |error| {max_abs:.3}");

    let mut keys: Vec<(usize, usize)> = holdout.keys().map(|(_, t, l)| (*t, *l)).collect();
    keys.sort_unstable();
    keys.dedup();
    let (mut mean_regret, mut worst_regret) = (Vec::new(), Vec::new());
    for (taps, l) in keys {
        let measured: Vec<(&String, (f64, f64))> = holdout
            .iter()
            .filter(|((e, t, ll), _)| *t == taps && *ll == l && e != "auto")
            .map(|((e, ..), v)| (e, *v))
            .collect();
        let best_mean = measured.iter().map(|x| x.1.0).fold(f64::INFINITY, f64::min);
        let best_max = measured.iter().map(|x| x.1.1).fold(f64::INFINITY, f64::min);
        let name_of = |engine: SelectedEngine| match engine {
            SelectedEngine::Direct => "direct".to_string(),
            SelectedEngine::Hybrid { block_size } => format!("hybrid_{block_size}"),
            SelectedEngine::NonUniform => "nupc_preset".to_string(),
            other => panic!("unexpected {other:?}"),
        };

        let mean_name = name_of(
            p.select_f32(
                taps,
                &Hints::DEFAULT
                    .with_callback_len(l)
                    .with_objective(Objective::MeanLoad),
            ),
        );
        if let Some(chosen) = measured.iter().find(|(e, _)| **e == mean_name).map(|x| x.1) {
            mean_regret.push((chosen.0 / best_mean, taps, l, mean_name));
        }

        let worst_name = name_of(p.select_f32(taps, &Hints::DEFAULT.with_callback_len(l)));
        if taps >= 512
            && let Some(chosen) = measured
                .iter()
                .find(|(e, _)| **e == worst_name)
                .map(|x| x.1)
        {
            worst_regret.push((chosen.1 / best_max, taps, l, worst_name));
        }
    }
    let m = mean_regret.iter().map(|r| r.0).fold(0.0, f64::max);
    let w = worst_regret.iter().map(|r| r.0).fold(0.0, f64::max);
    let w_within10 =
        worst_regret.iter().filter(|r| r.0 <= 1.10).count() as f64 / worst_regret.len() as f64;
    eprintln!(
        "p4 hold-out selection: {} mean pts (max {m:.3}), {} worst pts (within 10 %: {w_within10:.3}, max {w:.3})",
        mean_regret.len(),
        worst_regret.len()
    );
    assert!(mean_regret.len() >= 12);
    assert!(m <= 1.10, "p4 hold-out mean regret {m:.3}: {mean_regret:?}");
    assert!(
        w <= 1.20 && w_within10 >= 0.80,
        "p4 hold-out worst regret max {w:.3}, within 10 % {w_within10:.3}: {worst_regret:?}"
    );
}
