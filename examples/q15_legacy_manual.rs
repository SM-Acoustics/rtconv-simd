// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Opt-in legacy manual Q1.15 direct FIR convolution (`--features q15`).
//!
//! Q1.15 engines are kept strictly for explicit manual use on RAM-constrained targets and are
//! never compiled or selected by `auto` (which uses 24/32-bit Q1.31 on FPU-less targets).
//!
//! Run with: `cargo run --example q15_legacy_manual --features q15`

#[cfg(feature = "q15")]
fn main() {
    use rtconv_simd::dsp::fixed::{f32_to_q15, q15_to_f32};
    use rtconv_simd::q15::{Q15DirectConfig, Q15DirectConvolver};

    let ir = [
        f32_to_q15(0.5),
        f32_to_q15(-0.25),
        f32_to_q15(0.125),
        f32_to_q15(0.0625),
    ];
    let cfg = Q15DirectConfig { max_ir_len: 32 };
    let req = Q15DirectConvolver::memory_requirements(cfg).expect("requirements");
    let mut ws = [0i16; 64];

    let mut conv =
        Q15DirectConvolver::prepare(&ir, cfg, &mut ws[..req.total_i16]).expect("prepare");
    let mut input = [0i16; 32];
    input[0] = f32_to_q15(0.5);
    let mut output = [0i16; 32];
    conv.process_block(&input, &mut output).expect("process");

    assert!((q15_to_f32(output[0]) - 0.25).abs() < 1e-3);
    println!(
        "Q15Direct (legacy opt-in): taps={}, ws={} B, y[0..4]=[{:.4}, {:.4}, {:.4}, {:.4}], sat={}",
        ir.len(),
        req.total_bytes,
        q15_to_f32(output[0]),
        q15_to_f32(output[1]),
        q15_to_f32(output[2]),
        q15_to_f32(output[3]),
        conv.saturation_count()
    );
}

#[cfg(not(feature = "q15"))]
fn main() {
    println!("Run with `--features q15` to execute the opt-in legacy Q1.15 example.");
}
