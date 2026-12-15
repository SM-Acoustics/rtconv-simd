// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-latency hybrid FIR convolution (`HybridConvolver`) with FDL tail spreading (`TailMode::Spread`)
//! and `RtFft`.
//!
//! Run with: `cargo run --example hybrid_convolution`

use rtconv_simd::fft::{Backend, RtFft};
use rtconv_simd::{HybridConfig, HybridConvolver, TailMode};

fn main() {
    let ir: Vec<f32> = (0..1024)
        .map(|k| (-0.008 * k as f32).exp() * (0.21 * k as f32).cos() * 0.25)
        .collect();

    let backend = Backend::auto();
    let fft = RtFft::with_backend(backend.into());
    let cfg = HybridConfig {
        head_len: 128,
        tail_block_size: 128,
        max_ir_len: ir.len(),
        tail_mode: TailMode::Spread,
    };
    let req = HybridConvolver::memory_requirements(cfg, &fft).expect("memory requirements");
    let mut workspace = vec![0.0f32; req.total_f32];

    let mut conv =
        HybridConvolver::prepare(&ir, cfg, &mut workspace, backend, fft).expect("prepare");

    let mut input = [0.0f32; 32];
    let mut output = [0.0f32; 32];
    input[0] = 1.0;
    conv.process_block(&input, &mut output).expect("block 0");
    assert_eq!(conv.latency_samples(), 0);
    assert!((output[0] - ir[0]).abs() < 1e-6);

    println!(
        "HybridConvolver (backend={}, latency={} smp, tail_mode={:?}, mem={} B) first 4: {:?}",
        backend.name(),
        conv.latency_samples(),
        conv.tail_mode(),
        req.total_bytes,
        &output[..4]
    );
}
