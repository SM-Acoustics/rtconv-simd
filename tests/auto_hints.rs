// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Environment hints of the automatic layer (`AutoHints`): the callback length and the objective
//! change the engine where the cost model says so, the stream rate is checked against the
//! artifact's, invalid hints are refused, and the `const fn` workspace bounds cover every engine
//! the selection can pick (issue #30).
#![cfg(feature = "auto")]

use rtconv_simd::ConvError;
use rtconv_simd::auto::{
    AutoConvolver, AutoEngine, AutoHints, AutoObjective, DEFAULT_CALLBACK_LEN, MAX_CALLBACK_LEN,
    NativeElem, SelectionProfile, engine_len_f32_with, engine_len_q31_with, select_f32_with,
    select_q31_with, workspace_len_f32_with, workspace_len_q31_with, workspace_len_with,
};

/// Mono PCM32 WAV at `rate` Hz holding an impulse followed by `taps - 1` small taps.
fn wav_pcm32(taps: usize, rate: u32) -> Vec<u8> {
    let data = 4 * taps as u32;
    let mut b = Vec::with_capacity(44 + 4 * taps);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for k in 0..taps {
        let v: i32 = if k == 0 { 1 << 29 } else { 1 << 12 };
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn default_hints_are_the_documented_defaults() {
    let d = AutoHints::DEFAULT;
    assert_eq!(d.callback_len, DEFAULT_CALLBACK_LEN);
    assert_eq!(d.callback_len, 64);
    assert_eq!(d.stream_rate, None);
    assert_eq!(d.objective, AutoObjective::WorstCallback);
    assert_eq!(AutoHints::default(), d);
    let h = d
        .with_callback_len(128)
        .with_stream_rate(44_100)
        .with_objective(AutoObjective::MeanLoad);
    assert_eq!(
        (h.callback_len, h.stream_rate, h.objective),
        (128, Some(44_100), AutoObjective::MeanLoad)
    );
}

#[test]
fn invalid_callback_lengths_are_refused() {
    let ir = [0.5f32, 0.25];
    let mut ws = vec![NativeElem::default(); workspace_len_with(ir.len(), &AutoHints::DEFAULT)];
    for bad in [0usize, MAX_CALLBACK_LEN + 1] {
        let hints = AutoHints::DEFAULT.with_callback_len(bad);
        assert_eq!(
            AutoConvolver::prepare_f32_with(&ir, &mut ws, &hints).err(),
            Some(ConvError::InvalidBlockSize { block_size: bad }),
            "callback_len={bad}"
        );
    }
    let ok = AutoHints::DEFAULT.with_callback_len(MAX_CALLBACK_LEN);
    assert!(AutoConvolver::prepare_f32_with(&ir, &mut ws, &ok).is_ok());
}

#[test]
fn a_stream_rate_that_differs_from_the_artifact_is_an_error() {
    let bytes = wav_pcm32(8, 44_100);
    let hints = AutoHints::DEFAULT;
    let mut ws = vec![NativeElem::default(); workspace_len_with(8, &hints)];

    // Known and different: refused, with both rates in the error.
    assert_eq!(
        AutoConvolver::from_bytes_with(&bytes, 0, &mut ws, &hints.with_stream_rate(48_000)).err(),
        Some(ConvError::SampleRateMismatch {
            artifact_hz: 44_100,
            stream_hz: 48_000
        })
    );
    // Same rate, or no stream rate: accepted (and the zero-configuration call is unchanged).
    for h in [hints.with_stream_rate(44_100), hints] {
        let c = AutoConvolver::from_bytes_with(&bytes, 0, &mut ws, &h).unwrap();
        assert_eq!(c.info().sample_rate, Some(44_100));
    }
    assert!(AutoConvolver::from_bytes(&bytes, 0, &mut ws).is_ok());
    // The message names both rates.
    let msg = ConvError::SampleRateMismatch {
        artifact_hz: 44_100,
        stream_hz: 48_000,
    }
    .to_string();
    assert!(msg.contains("44100") && msg.contains("48000"), "{msg}");
}

/// The callback length decides how much of the tail can run between callbacks. On the ESP32-C6
/// (measured, `hardware/esp32c6-embassy/measurements/2026-11-29-run6-sweep-lens`) the Q1.31
/// hybrid has its best block equal to the callback (a longer block runs its whole tail step in
/// one callback, a burst), up to the length where its cost per partition overtakes the
/// non-uniform engine.
#[test]
fn q31_hybrid_block_follows_the_callback_length() {
    for (l, want) in [(32usize, 32usize), (64, 64), (128, 128)] {
        let hints = AutoHints::DEFAULT.with_callback_len(l);
        assert_eq!(
            select_q31_with(1024, &hints),
            AutoEngine::FixedQ31Hybrid { block_size: want },
            "callback {l}"
        );
    }
    // Short filters are direct for every callback; the hybrid starts where it overtakes it.
    for l in [32usize, 64, 128] {
        let hints = AutoHints::DEFAULT.with_callback_len(l);
        assert_eq!(select_q31_with(128, &hints), AutoEngine::FixedQ31Direct);
    }
}

#[test]
fn the_objective_changes_the_f32_choice_where_worst_and_mean_disagree() {
    // On the measured host the non-uniform engine has the lower mean from about 24k taps but a
    // far worse worst callback: the default keeps the hybrid, the mean objective switches.
    let worst = AutoHints::DEFAULT.with_callback_len(32);
    let mean = worst.with_objective(AutoObjective::MeanLoad);
    let at = |taps: usize, h: &AutoHints| select_f32_with(taps, h);
    // Where both agree, both agree: short filters are direct, medium ones are hybrid.
    assert_eq!(at(64, &worst), AutoEngine::Direct);
    assert!(matches!(at(8192, &worst), AutoEngine::Hybrid { .. }));
    assert!(matches!(at(8192, &mean), AutoEngine::Hybrid { .. }));
    // The worst-callback objective never abandons the hybrid for the non-uniform engine
    // earlier than the mean-load objective does.
    let first_nupc = |h: &AutoHints| {
        (129..=262_144usize)
            .step_by(61)
            .find(|&t| at(t, h) == AutoEngine::NonUniform)
    };
    let (w, m) = (first_nupc(&worst), first_nupc(&mean));
    assert!(m.is_some(), "mean objective never reaches the NUPC");
    assert!(
        w.is_none_or(|w| w >= m.unwrap()),
        "worst {w:?} before mean {m:?}"
    );
}

/// `workspace_len_*_with(n)` must hold the engine selected for every length `<= n`: static
/// buffers are sized once for the longest filter and reused for shorter ones.
#[test]
fn workspace_bounds_cover_every_selected_engine() {
    for l in [32usize, 64, 128, 256] {
        for objective in [AutoObjective::WorstCallback, AutoObjective::MeanLoad] {
            let hints = AutoHints::DEFAULT
                .with_callback_len(l)
                .with_objective(objective);
            let (mut run_f32, mut run_q31) = (0usize, 0usize);
            for n in 1..=20_000usize {
                run_f32 = run_f32.max(engine_len_f32_with(n, &hints));
                run_q31 = run_q31.max(engine_len_q31_with(n, &hints));
                // Every length up to 4,096, then every 7th (the whole range is walked above).
                if n <= 4096 || n % 7 == 0 {
                    assert!(
                        workspace_len_f32_with(n, &hints) - n >= run_f32,
                        "f32 L={l} {objective:?} n={n}: bound {} < need {run_f32}",
                        workspace_len_f32_with(n, &hints) - n
                    );
                    assert!(
                        workspace_len_q31_with(n, &hints) - n >= run_q31,
                        "q31 L={l} {objective:?} n={n}: bound {} < need {run_q31}",
                        workspace_len_q31_with(n, &hints) - n
                    );
                }
            }
            // Spot checks up to 131,072 taps, on the same running maximum.
            for n in [24_576usize, 32_768, 49_152, 65_536, 98_304, 131_072] {
                let need = (1..=n)
                    .step_by(31)
                    .chain([n])
                    .map(|t| engine_len_f32_with(t, &hints))
                    .max()
                    .unwrap();
                assert!(
                    workspace_len_f32_with(n, &hints) - n >= need,
                    "f32 L={l} {objective:?} n={n}"
                );
            }
        }
    }
}

/// With hints, the engine that runs is the one `select_*_with` names, and its workspace is the
/// size `engine_len_*_with` promises (exact for direct and hybrid).
#[cfg(not(rtconv_no_fpu))]
#[test]
fn hinted_preparation_runs_the_selected_engine_in_the_promised_workspace() {
    for l in [32usize, 64, 256] {
        for taps in [200usize, 1500, 6000, 20_000] {
            let hints = AutoHints::DEFAULT.with_callback_len(l);
            let ir: Vec<f32> = (0..taps)
                .map(|k| 0.1 * (-(k as f32) / taps as f32).exp() * (0.3 * k as f32).sin())
                .collect();
            let mut ws = vec![0.0f32; engine_len_f32_with(taps, &hints)];
            let mut c = AutoConvolver::prepare_f32_with(&ir, &mut ws, &hints).unwrap();
            assert_eq!(c.info().engine, select_f32_with(taps, &hints));
            let x = vec![0.25f32; l];
            let mut y = vec![0.0f32; l];
            for _ in 0..8 {
                c.process_f32(&x, &mut y).unwrap();
            }
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }
}

/// The sizing leaves the non-uniform requirement out below `nupc_gate`; that is only sound if the
/// selection never returns the non-uniform engine there, for any callback length.
#[test]
fn the_non_uniform_engine_is_never_selected_below_its_gate() {
    let callbacks = [
        1usize, 2, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096, 8192,
    ];
    // Every profile, not only the one of the compilation target: the sizing of each target relies
    // on its own gate.
    let f32_profiles = [
        SelectionProfile::X86_SSE2,
        SelectionProfile::X86_AVX2,
        SelectionProfile::AARCH64_NEON,
        SelectionProfile::GENERIC_F32,
        SelectionProfile::ESP32_P4_F32,
    ];
    let q31_profile = SelectionProfile::ESP32_C6_Q31;
    for &l in &callbacks {
        for objective in [AutoObjective::WorstCallback, AutoObjective::MeanLoad] {
            let hints = AutoHints::DEFAULT
                .with_callback_len(l)
                .with_objective(objective);
            let lengths = (1..=20_000usize).chain(
                core::iter::successors(Some(20_000usize), |&t| Some(t + t / 50 + 1))
                    .take_while(|&t| t <= 262_144),
            );
            for taps in lengths {
                for p in &f32_profiles {
                    if taps < p.nupc_gate(objective) {
                        assert_ne!(
                            p.select_f32(taps, &hints),
                            AutoEngine::NonUniform,
                            "{} f32 L={l} {objective:?} taps={taps}",
                            p.name
                        );
                    }
                }
                if taps < q31_profile.nupc_gate(objective) {
                    assert_ne!(
                        q31_profile.select_q31(taps, &hints),
                        AutoEngine::FixedQ31NonUniform,
                        "q31 L={l} {objective:?} taps={taps}"
                    );
                }
            }
        }
    }
}
