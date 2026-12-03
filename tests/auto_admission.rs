// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Deadline-constrained selection (`select_*_within`, adversarial review F04). The automatic
//! layer never promised a deadline (its cost model predicts, it does not bound), but it used to
//! return the cheapest engine even when every engine misses the budget. The constrained variant
//! returns `None` instead: "no configuration is predicted to fit".
#![cfg(feature = "auto")]

use rtconv_simd::auto::{AutoHints, AutoObjective, COST_SCALE, SelectionProfile};

const PROFILES: [SelectionProfile; 6] = [
    SelectionProfile::X86_SSE2,
    SelectionProfile::X86_AVX2,
    SelectionProfile::AARCH64_NEON,
    SelectionProfile::GENERIC_F32,
    SelectionProfile::ESP32_C6_Q31,
    SelectionProfile::ESP32_P4_F32,
];
const TAPS: [usize; 12] = [
    16, 100, 256, 700, 1024, 2048, 4000, 8192, 20_000, 65_536, 200_000, 1_000_000,
];
const CALLBACKS: [usize; 6] = [32, 48, 64, 96, 128, 256];

/// With no deadline the constrained selection is the plain selection, for every profile, domain,
/// length, callback and objective.
#[test]
fn an_unbounded_deadline_gives_the_plain_selection() {
    for p in PROFILES {
        for taps in TAPS {
            for l in CALLBACKS {
                for objective in [AutoObjective::MeanLoad, AutoObjective::WorstCallback] {
                    let hints = AutoHints::DEFAULT
                        .with_callback_len(l)
                        .with_objective(objective);
                    assert_eq!(
                        p.select_f32_within(taps, &hints, u64::MAX),
                        Some(p.select_f32(taps, &hints)),
                        "{} f32 taps {taps} cb {l}",
                        p.name
                    );
                    assert_eq!(
                        p.select_q31_within(taps, &hints, u64::MAX),
                        Some(p.select_q31(taps, &hints)),
                        "{} q31 taps {taps} cb {l}",
                        p.name
                    );
                }
            }
        }
    }
}

/// Relaxing the deadline never loses a feasible configuration, a returned engine really has a
/// predicted worst callback inside the deadline, and a tight enough deadline gives `None`.
#[test]
fn the_deadline_is_monotone_and_honored_by_the_prediction() {
    let hints = AutoHints::DEFAULT
        .with_callback_len(64)
        .with_objective(AutoObjective::WorstCallback);
    for p in PROFILES {
        for taps in TAPS {
            let mut feasible_before = false;
            // From 1 unit to ~1e12 units, factor 2 per step.
            for k in 0..40 {
                let d = 1u64 << k;
                let r = p.select_f32_within(taps, &hints, d);
                if feasible_before {
                    assert!(
                        r.is_some(),
                        "{} taps {taps}: lost feasibility at {d}",
                        p.name
                    );
                }
                feasible_before |= r.is_some();
            }
            assert!(
                feasible_before,
                "{} taps {taps}: nothing fits 2^39 units",
                p.name
            );
            assert!(
                p.select_f32_within(taps, &hints, 0).is_none(),
                "{} taps {taps}: a zero deadline cannot be met",
                p.name
            );
        }
    }
    // The predicted worst callback of the engine chosen under `d` is at most `d`.
    let p = SelectionProfile::ESP32_P4_F32;
    for taps in [256usize, 1024, 4096] {
        let d = 400_000u64;
        if let Some(engine) = p.select_f32_within(taps, &hints, d) {
            use rtconv_simd::auto::AutoEngine;
            let worst = match engine {
                AutoEngine::Direct => p.direct(taps, 64).worst,
                AutoEngine::Hybrid { block_size } => {
                    p.hybrid(taps, block_size, 64, true).unwrap().worst
                }
                AutoEngine::NonUniform => p.nupc(taps, 64).unwrap().worst,
                other => panic!("unexpected {other:?}"),
            };
            assert!(
                worst <= d * COST_SCALE,
                "taps {taps}: {engine:?} worst {worst}"
            );
        }
    }
}

/// The reason the API exists: the ESP32-C6 Q1.31 profile at 64-sample callbacks and 48 kHz has a
/// budget of `160e6 * 64 / 48000 = 213,333` cycles. A short filter fits, a long one is refused
/// instead of being handed the cheapest engine that misses the deadline (the measured C6 misses
/// the budget from 1,024 taps, `docs/BENCHMARKS.md`).
#[test]
fn the_c6_refuses_a_filter_it_cannot_run_in_real_time() {
    let p = SelectionProfile::ESP32_C6_Q31;
    let budget = 160_000_000u64 * 64 / 48_000;
    let hints = AutoHints::DEFAULT
        .with_callback_len(64)
        .with_objective(AutoObjective::WorstCallback);
    assert!(p.select_q31_within(128, &hints, budget).is_some());
    assert!(
        p.select_q31_within(4096, &hints, budget).is_none(),
        "4096 taps at 64-sample callbacks must be refused on the C6"
    );
    // The plain selection still returns an engine for the same filter: that is the old behavior
    // the constrained call fixes.
    let _ = p.select_q31(4096, &hints);
}

/// Adversarial review R2 (finding F11): every public `SelectionProfile` API must be overflow-free
/// in both debug and release builds for extreme `taps`, `callback_len`, and `deadline_units`.
/// `select_*_within` must refuse `taps > AUTO_MAX_TAPS` even for `deadline_units == u64::MAX`,
/// and must never admit a saturated cost (`u64::MAX`) against a finite deadline.
#[test]
fn selection_profile_apis_are_overflow_free_and_enforce_auto_max_taps() {
    use rtconv_simd::auto::AUTO_MAX_TAPS;

    let extreme_hints = [
        AutoHints::DEFAULT,
        AutoHints::DEFAULT.with_callback_len(0),
        AutoHints::DEFAULT.with_callback_len(usize::MAX),
        AutoHints::DEFAULT
            .with_callback_len(0)
            .with_objective(AutoObjective::MeanLoad),
        AutoHints::DEFAULT
            .with_callback_len(usize::MAX)
            .with_objective(AutoObjective::MeanLoad),
    ];
    let extreme_taps = [0usize, 1, AUTO_MAX_TAPS, AUTO_MAX_TAPS + 1, usize::MAX];
    let extreme_deadlines = [0u64, 1, 100_000, u64::MAX - 1, u64::MAX];

    for p in PROFILES {
        // Direct cost/query APIs must never panic or wrap for extreme inputs.
        for &taps in &extreme_taps {
            for &l in &[0usize, 1, 64, 8192, usize::MAX] {
                let d = p.direct(taps, l);
                assert!(d.worst >= d.mean || p.engine.w_direct < 1000);
                let _ = p.hybrid(taps, 64, l, true);
                let _ = p.hybrid(taps, 64, l, false);
                let _ = p.nupc(taps, l);
            }
        }
        // Selection APIs across extreme hints, taps and deadlines.
        for hints in &extreme_hints {
            for &taps in &extreme_taps {
                let plain_f32 = p.select_f32(taps, hints);
                let plain_q31 = p.select_q31(taps, hints);
                if taps > AUTO_MAX_TAPS {
                    assert_eq!(plain_f32, p.select_f32(AUTO_MAX_TAPS, hints));
                    assert_eq!(plain_q31, p.select_q31(AUTO_MAX_TAPS, hints));
                }
                for &d in &extreme_deadlines {
                    let rf = p.select_f32_within(taps, hints, d);
                    let rq = p.select_q31_within(taps, hints, d);
                    if taps > AUTO_MAX_TAPS {
                        assert_eq!(
                            rf, None,
                            "{} f32 taps={taps} d={d} must return None above AUTO_MAX_TAPS",
                            p.name
                        );
                        assert_eq!(
                            rq, None,
                            "{} q31 taps={taps} d={d} must return None above AUTO_MAX_TAPS",
                            p.name
                        );
                    } else if d == u64::MAX {
                        assert_eq!(rf, Some(plain_f32));
                        assert_eq!(rq, Some(plain_q31));
                    }
                }
            }
        }
    }

    // Saturated cost contract: a custom profile whose direct/hybrid/nupc costs saturate to
    // `u64::MAX` must NEVER be admitted under any finite deadline (even `u64::MAX - 1`).
    let mut extreme = SelectionProfile::X86_SSE2;
    extreme.kernels.direct_mac = u64::MAX / 2;
    extreme.kernels.fft = [u64::MAX / 2; 9];
    extreme.kernels.ifft = [u64::MAX / 2; 9];
    extreme.kernels.cmul = [u64::MAX / 2; 9];
    extreme.kernels.cmac = [u64::MAX / 2; 9];
    let hints = AutoHints::DEFAULT.with_callback_len(64);
    assert_eq!(extreme.direct(100, 64).worst, u64::MAX);
    assert_eq!(
        extreme.select_f32_within(100, &hints, u64::MAX - 1),
        None,
        "saturated cost must never be admitted under a finite deadline"
    );
    assert_eq!(
        extreme.select_q31_within(100, &hints, u64::MAX - 1),
        None,
        "saturated cost must never be admitted under a finite deadline (q31)"
    );
    assert!(
        extreme.select_f32_within(100, &hints, u64::MAX).is_some(),
        "unbounded deadline admits taps <= AUTO_MAX_TAPS"
    );
}
