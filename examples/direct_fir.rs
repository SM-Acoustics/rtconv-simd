// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Direct time-domain `f32` FIR convolution (`DirectConvolver`, 4-way scalar / SIMD kernels).
//!
//! Run with: `cargo run --example direct_fir`

use rtconv_simd::{DirectConfig, DirectConvolver, SimdBackend};

fn main() {
    let ir = [0.5f32, 0.25, -0.125, 0.0625];
    let cfg = DirectConfig {
        max_ir_len: ir.len(),
    };
    let req = DirectConvolver::memory_requirements(cfg).expect("valid config");
    let mut workspace = vec![0.0f32; req.total_f32];

    let backend = SimdBackend::detect_or_baseline();
    let mut conv = DirectConvolver::prepare(&ir, cfg, &mut workspace, backend).expect("prepare");

    let mut input = [0.0f32; 32];
    input[0] = 1.0;
    let mut output = [0.0f32; 32];
    conv.process_block(&input, &mut output).expect("process");

    assert!((output[0] - 0.5).abs() < 1e-6);
    assert!((output[1] - 0.25).abs() < 1e-6);
    assert!((output[2] + 0.125).abs() < 1e-6);
    assert!((output[3] - 0.0625).abs() < 1e-6);

    println!(
        "DirectConvolver ({}, simd={}) ws={} B, first 6: {:?}",
        backend.name(),
        backend.is_simd_active(),
        req.total_bytes,
        &output[..6]
    );
}
