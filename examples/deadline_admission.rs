// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Real-time deadline admission with `SelectionProfile::select_f32_within` and `select_q31_within`.
//!
//! Shows how to ask the calibrated cost models whether any engine is predicted to fit a concrete
//! per-callback time or cycle budget, receiving `None` explicitly when the filter exceeds it.
//!
//! Run with: `cargo run --example deadline_admission`

#[cfg(feature = "auto")]
fn main() {
    use rtconv_simd::auto::SelectionProfile;
    use rtconv_simd::{Hints, Objective};

    // 64 samples @ 48 kHz = 1,333.33 us callback deadline.
    let hints = Hints::DEFAULT
        .with_callback_len(64)
        .with_objective(Objective::WorstCallback);

    // 1. ESP32-C6 (160 MHz, Q1.31): 64-sample budget = 213,333 cycles.
    let c6 = SelectionProfile::ESP32_C6_Q31;
    let c6_budget_cycles = 160_000_000u64 * 64 / 48_000;
    println!("=== {} (budget = {} cycles) ===", c6.name, c6_budget_cycles);
    for taps in [128usize, 512, 1024, 4096] {
        match c6.select_q31_within(taps, &hints, c6_budget_cycles) {
            Some(eng) => println!("  {taps:5} taps -> ADMITTED: {eng:?}"),
            None => {
                println!("  {taps:5} taps -> REFUSED (predicted worst callback exceeds budget)")
            }
        }
    }
    assert!(
        c6.select_q31_within(128, &hints, c6_budget_cycles)
            .is_some()
    );
    assert!(
        c6.select_q31_within(4096, &hints, c6_budget_cycles)
            .is_none()
    );

    // 2. ESP32-P4 rev v1.3 (360 MHz, f32): 64-sample budget = 480,000 cycles.
    let p4 = SelectionProfile::ESP32_P4_F32;
    let p4_budget_cycles = 360_000_000u64 * 64 / 48_000;
    println!("=== {} (budget = {} cycles) ===", p4.name, p4_budget_cycles);
    for taps in [256usize, 2048, 8192, 65_536] {
        match p4.select_f32_within(taps, &hints, p4_budget_cycles) {
            Some(eng) => println!("  {taps:5} taps -> ADMITTED: {eng:?}"),
            None => println!("  {taps:5} taps -> REFUSED (exceeds budget)"),
        }
    }

    // 3. AArch64 NEON (Moto G53 BIG cpu7, nanoseconds): tight 20 us (20,000 ns) budget.
    let neon = SelectionProfile::AARCH64_NEON;
    let tight_ns = 20_000u64;
    println!("=== {} (tight budget = {} ns) ===", neon.name, tight_ns);
    for taps in [256usize, 8192, 65_536] {
        match neon.select_f32_within(taps, &hints, tight_ns) {
            Some(eng) => println!("  {taps:5} taps -> ADMITTED: {eng:?}"),
            None => println!("  {taps:5} taps -> REFUSED (exceeds 20 us budget)"),
        }
    }
}

#[cfg(not(feature = "auto"))]
fn main() {
    println!("Enable the `auto` feature (default) to run this example.");
}
