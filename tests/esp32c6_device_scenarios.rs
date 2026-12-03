// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Host side of the ESP32-C6 on-device verification (`hardware/esp32c6-embassy`).
//!
//! Runs the same integer-only scenarios as the firmware and pins their output hashes in
//! `scenarios::EXPECTED`; the firmware recomputes them on the silicon. Needs `auto` and the
//! Q1.31 engines (`fixed-q31`, `native-q31` or `--all-features` on the host) and `fixed-nonuniform`
//! for the manual Q1.15 comparison scenarios.
#![cfg(all(rtconv_q31, feature = "auto", feature = "fixed-nonuniform"))]
#![allow(dead_code)]

#[path = "../hardware/esp32c6-embassy/src/scenarios.rs"]
mod scenarios;

use scenarios::{EXPECTED, NoClock, SCENARIOS, Scenario, WS_I16_WORDS, WS_I32_WORDS, wav_bytes};

fn outcomes() -> Vec<(Scenario, scenarios::Outcome)> {
    let mut wav = vec![0u8; wav_bytes(scenarios::LONG_TAPS)];
    let mut ws32 = vec![0i32; WS_I32_WORDS];
    let mut ws16 = vec![0i16; WS_I16_WORDS];
    SCENARIOS
        .iter()
        .map(|&s| {
            let o = scenarios::run(s, &NoClock, &mut wav, &mut ws32, &mut ws16)
                .unwrap_or_else(|e| panic!("{}: {e:?}", s.label()));
            (s, o)
        })
        .collect()
}

#[test]
fn device_scenarios_match_pinned_hashes() {
    let got = outcomes();
    for (s, o) in &got {
        println!(
            "{:<24} hash 0x{:016x} saturations {}",
            s.label(),
            o.hash,
            o.saturations
        );
    }
    for ((s, o), &want) in got.iter().zip(&EXPECTED) {
        assert_eq!(o.saturations, 0, "{} saturated", s.label());
        assert_eq!(o.hash, want, "{} hash changed", s.label());
    }
}

#[test]
fn folded_and_unfolded_crossover_are_bit_identical() {
    let got = outcomes();
    let hash = |s: Scenario| got.iter().find(|(x, _)| *x == s).unwrap().1.hash;
    assert_eq!(
        hash(Scenario::XoverQ31Folded),
        hash(Scenario::XoverQ31Unfolded)
    );
}

#[test]
fn shared_workspaces_fit_every_scenario_and_stay_in_sram_budget() {
    // Statics of the firmware: i32 + i16 workspaces + WAV artifact, well inside the 512 KB of
    // HP SRAM (ESP32-C6 datasheet v1.6, "CPU and Memory").
    let bytes = 4 * WS_I32_WORDS + 2 * WS_I16_WORDS + wav_bytes(scenarios::LONG_TAPS);
    assert!(bytes < 256 * 1024, "{bytes} B of static workspaces");
}

#[test]
fn approximate_crossover_hash_is_pinned_and_differs_from_the_exact_one() {
    let mut ws32 = vec![0i32; WS_I32_WORDS];
    let o = scenarios::run_approx(&NoClock, &mut ws32).unwrap();
    println!("approx crossover hash 0x{:016x}", o.hash);
    assert_eq!(o.saturations, 0);
    assert_eq!(o.hash, scenarios::EXPECTED_APPROX, "approx hash changed");
    // The engine is opt-in and approximate: it must not silently equal the exact output.
    assert_ne!(o.hash, EXPECTED[1]);
}

/// With `approx-q31-direct`, `AutoConvolver` (the production dispatch) must pick the approximate
/// engine for the Type I artifact, and its output must equal the direct engine's pinned hash (the
/// artifact loader applies no gain shift to this filter).
#[cfg(feature = "approx-q31-direct")]
#[test]
fn auto_layer_picks_the_approximate_engine_with_a_pinned_hash() {
    let mut wav = vec![0u8; wav_bytes(scenarios::LONG_TAPS)];
    let mut ws32 = vec![0i32; WS_I32_WORDS];
    let o = scenarios::run_auto_approx(&NoClock, &mut wav, &mut ws32).unwrap();
    println!("auto approx crossover hash 0x{:016x}", o.hash);
    assert_eq!(o.saturations, 0);
    assert_eq!(
        o.hash,
        scenarios::EXPECTED_APPROX,
        "auto approx hash changed"
    );
}
