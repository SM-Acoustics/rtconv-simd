// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure `#![no_std]`-style zero-heap static buffer patterns:
//! 1. `AutoWorkspace::<{ workspace_len(MAX_TAPS) }>` with `AutoConvolver::from_bytes`
//! 2. Manual `HybridConvolver` + `SimdFft` in a stack-allocated `[f32; 2048]` workspace
//!
//! Run with: `cargo run --example no_std_static`

use rtconv_simd::{HybridConfig, HybridConvolver, SimdBackend, SimdFft};

const MAX_IR: usize = 256;
const BLOCK: usize = 32;

fn main() {
    // 1. Static `AutoWorkspace` (works in both f32 and FPU-less Q1.31 native domains).
    #[cfg(feature = "auto")]
    {
        use rtconv_simd::auto::{AutoConvolver, AutoWorkspace, workspace_len};

        let fir_txt: &[u8] = b"0.5\n0.25\n-0.125\n0.0625\n";
        let mut auto_ws = AutoWorkspace::<{ workspace_len(64) }>::new();
        let mut auto_conv =
            AutoConvolver::from_bytes(fir_txt, 0, auto_ws.as_mut_slice()).expect("auto prepare");
        let mut auto_in = [0.0f32; 8];
        auto_in[0] = 1.0;
        let mut auto_out = [0.0f32; 8];
        auto_conv
            .process_f32(&auto_in, &mut auto_out)
            .expect("auto process");
        assert!((auto_out[0] - 0.5).abs() < 1e-3);
        println!(
            "AutoWorkspace ({} elems): info={:?}, y[0..2]=[{:.4}, {:.4}]",
            workspace_len(64),
            auto_conv.info(),
            auto_out[0],
            auto_out[1]
        );
    }

    // 2. Manual `HybridConvolver` + `SimdFft` in a fixed stack buffer (zero heap).
    let ir = [0.5f32, 0.25, -0.125, 0.0625];
    let mut input = [0.0f32; BLOCK];
    input[0] = 1.0;
    let mut output = [0.0f32; BLOCK];

    let backend = SimdBackend::baseline();
    let fft = SimdFft::new(backend);
    let cfg = HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: MAX_IR,
    };
    let req = HybridConvolver::memory_requirements(cfg, &fft).expect("valid config");
    assert!(req.total_f32 <= 2048);

    let mut workspace = [0.0f32; 2048];
    let mut conv =
        HybridConvolver::prepare(&ir, cfg, &mut workspace[..req.total_f32], backend, fft)
            .expect("prepare");
    conv.set_tail_spreading(true).expect("tail spreading");
    conv.process_block(&input, &mut output).expect("process");

    assert!((output[0] - 0.5).abs() < 1e-6);
    assert!((output[1] - 0.25).abs() < 1e-6);
    assert!((output[2] + 0.125).abs() < 1e-6);
    assert!((output[3] - 0.0625).abs() < 1e-6);
    println!(
        "Manual static HybridConvolver (SimdFft, {} B) first 4: {:?}",
        req.total_bytes,
        &output[..4]
    );
}
