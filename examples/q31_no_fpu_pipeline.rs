// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Complete FPU-less 24/32-bit Q1.31 pipeline (`--features q31`):
//! - `Q31DirectConvolver` (time-domain exact `i64` accumulator)
//! - `Q31HybridConvolver` (zero-latency direct head + BFP-32 uniform tail)
//! - `Q31NonUniformConvolver` (zero-latency NUPC with `preset_esp32_c6_q31`)
//!
//! The engines run on the Q1.31 / BFP-32 real FFT of `rtfft::q31`.
//!
//! Run with: `cargo run --release --example q31_no_fpu_pipeline --features q31`

#[cfg(feature = "q31")]
fn main() {
    use rtconv_simd::nonuniform::preset_esp32_c6_q31;
    use rtconv_simd::q31::{
        Q31DirectConfig, Q31DirectConvolver, Q31HybridConfig, Q31HybridConvolver,
        Q31NonUniformConvolver, f32_to_q31, q31_to_f32,
    };

    // 1. Q31DirectConvolver on a short FIR.
    let short_ir = [
        f32_to_q31(0.5),
        f32_to_q31(-0.25),
        f32_to_q31(0.125),
        f32_to_q31(0.0625),
    ];
    let dcfg = Q31DirectConfig { max_ir_len: 32 };
    let dreq = Q31DirectConvolver::memory_requirements(dcfg).expect("direct req");
    let mut dws = vec![0i32; dreq.total_i32];
    let mut direct = Q31DirectConvolver::prepare(&short_ir, dcfg, &mut dws).expect("direct");
    let mut impulse = [0i32; 64];
    impulse[0] = f32_to_q31(0.5);
    let mut y_direct = [0i32; 64];
    direct
        .process_block(&impulse, &mut y_direct)
        .expect("direct block");
    println!(
        "Q31Direct: ws={} B, y[0..2]=[{:.4}, {:.4}]",
        dreq.total_bytes,
        q31_to_f32(y_direct[0]),
        q31_to_f32(y_direct[1])
    );

    // 2. Q31HybridConvolver and Q31NonUniformConvolver on a 1,024-tap decaying IR.
    let long_ir: Vec<i32> = (0..1024)
        .map(|k| {
            let v = if k == 0 {
                0.4
            } else {
                0.05 * (-0.004 * k as f32).exp() * (0.17 * k as f32).sin()
            };
            f32_to_q31(v)
        })
        .collect();

    let hcfg = Q31HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: long_ir.len(),
    };
    let hreq = Q31HybridConvolver::memory_requirements(hcfg).expect("hybrid req");
    let mut hws = vec![0i32; hreq.total_i32];
    let mut hybrid = Q31HybridConvolver::prepare(&long_ir, hcfg, &mut hws).expect("hybrid");
    let mut y_hybrid = [0i32; 64];
    hybrid
        .process_block(&impulse, &mut y_hybrid)
        .expect("hybrid block");

    let plan = preset_esp32_c6_q31(long_ir.len(), 64).expect("c6 preset");
    let nreq = Q31NonUniformConvolver::memory_requirements(&plan).expect("nupc req");
    let mut nws = vec![0i32; nreq.total_i32];
    let mut nupc = Q31NonUniformConvolver::prepare(&long_ir, plan, &mut nws).expect("nupc");
    let mut y_nupc = [0i32; 64];
    nupc.process_block(&impulse, &mut y_nupc)
        .expect("nupc block");

    let max_diff = y_hybrid
        .iter()
        .zip(&y_nupc)
        .map(|(&a, &b)| (a as i64 - b as i64).abs())
        .max()
        .unwrap_or(0);
    println!(
        "Q31Hybrid (ws={} B) vs Q31NonUniform (ws={} B): y[0]={:.4}, max_diff={} LSB",
        hreq.total_bytes,
        nreq.total_bytes,
        q31_to_f32(y_hybrid[0]),
        max_diff
    );
}

#[cfg(not(feature = "q31"))]
fn main() {
    println!("Run with `--features q31` to execute the FPU-less Q1.31 pipeline example.");
}
