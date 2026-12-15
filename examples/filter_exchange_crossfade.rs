// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Glitch-free live filter exchange via `UniformConvolver`, `FilterBank`, and
//! `process_block_crossfade` (single-block sin^2 frequency-domain crossfade).
//!
//! Run with: `cargo run --example filter_exchange_crossfade`

use rtconv_simd::fft::{Backend, RtFft};
use rtconv_simd::{FilterBank, UniformConfig, UniformConvolver};

fn main() {
    let block = 64usize;
    let ir_a = [0.5f32, 0.25, 0.125, 0.0625];
    let ir_b = [1.0f32, -0.5, 0.25, -0.125];

    let backend = Backend::auto();
    let fft = RtFft::with_backend(backend.into());
    let cfg = UniformConfig {
        block_size: block,
        max_ir_len: 128,
    };

    let req = UniformConvolver::memory_requirements(cfg, &fft).expect("memory requirements");
    let mut ws = vec![0.0f32; req.total_f32];
    let mut bank_ws = vec![0.0f32; FilterBank::workspace_len(cfg, &fft).expect("bank size")];

    let mut conv = UniformConvolver::prepare(&ir_a, cfg, &mut ws, backend, fft).expect("prepare");
    let mut bank = FilterBank::new(cfg, &mut bank_ws, &fft).expect("bank");

    // Constant DC input = 1.0: steady-state output is sum(ir_a) = 0.9375, then sum(ir_b) = 0.625.
    let input = vec![1.0f32; block];
    let mut out_before = vec![0.0f32; block];
    let mut out_xfade = vec![0.0f32; block];
    let mut out_after = vec![0.0f32; block];

    conv.process_block(&input, &mut out_before)
        .expect("block 0");
    conv.process_block(&input, &mut out_before)
        .expect("block 1");

    // Prepare the replacement filter off-path into the caller-owned FilterBank, then swap live.
    bank.prepare(&ir_b, &fft).expect("bank prepare");
    assert!(bank.is_ready());
    conv.process_block_crossfade(&input, &mut out_xfade, &mut bank)
        .expect("crossfade");
    assert!(!bank.is_ready(), "bank now holds the retired filter");

    conv.process_block(&input, &mut out_after).expect("block 3");

    let max_step = out_xfade
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0f32, f32::max);
    assert!(max_step < 0.02, "unexpected discontinuity: {max_step}");

    println!(
        "Filter exchange (B={block}): before={:.4}, xfade=[{:.4} .. {:.4} .. {:.4}], after={:.4}, max_step={:.5}",
        out_before[block - 1],
        out_xfade[0],
        out_xfade[block / 2],
        out_xfade[block - 1],
        out_after[block - 1],
        max_step
    );
}
