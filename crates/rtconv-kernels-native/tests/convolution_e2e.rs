// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! End to end: every generic partitioned engine of `rtconv_simd` (uniform, hybrid with and without
//! tail spreading, non-uniform, MIMO, filter exchange) with every backend this build can select,
//! against direct convolution in `f64`. `-- --nocapture` prints the table. Builds with and without
//! `native-kernels`.

mod common;

use core::f64::consts::PI;

use common::*;
use rtconv_kernels_native::{AnyFft, BackendChoice, select};
use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformPlan};
use rtconv_simd::{
    FilterBank, HybridConfig, HybridConvolver, MimoConfig, MimoConvolver, TailMode, UniformConfig,
    UniformConvolver,
};

/// Tolerances, set from measurements on x86-64 (11 scenarios x 4 backends): the worst SNR against
/// the `f64` oracle was 132.0 dB and the worst loss against the scalar backend on the same scenario
/// 0.9 dB (native: 0.2 dB). Every engine and backend must reach this SNR ...
const MIN_SNR_DB: f64 = 120.0;
/// ... and must not be worse than the scalar backend on the same scenario by more than this.
const MAX_LOSS_VS_SCALAR_DB: f64 = 6.0;

/// A decaying noise impulse response.
fn impulse_response(seed: u64, len: usize) -> Vec<f32> {
    random_signal(seed, len)
        .iter()
        .enumerate()
        .map(|(i, v)| v * (-(i as f32) / len as f32 * 3.0).exp())
        .collect()
}

/// Host block sizes that do not divide the internal ones.
const HOST_BLOCKS: [usize; 6] = [32, 64, 100, 1, 480, 37];

fn in_host_blocks(x: &[f32], mut process: impl FnMut(&[f32], &mut [f32])) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let (mut at, mut k) = (0usize, 0usize);
    while at < x.len() {
        let len = HOST_BLOCKS[k % HOST_BLOCKS.len()].min(x.len() - at);
        process(&x[at..at + len], &mut out[at..at + len]);
        at += len;
        k += 1;
    }
    out
}

fn uniform(choice: BackendChoice, ir: &[f32], x: &[f32], block: usize) -> Vec<f32> {
    let backend = select(choice).unwrap();
    let config = UniformConfig {
        block_size: block,
        max_ir_len: ir.len(),
    };
    let req = UniformConvolver::memory_requirements(config, &backend.fft).unwrap();
    let mut workspace = vec![0.0f32; req.total_f32];
    let mut conv =
        UniformConvolver::prepare(ir, config, &mut workspace, backend.simd, backend.fft).unwrap();
    let mut out = vec![0.0f32; x.len()];
    for (input, output) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
        conv.process_block(input, output).unwrap();
    }
    out
}

fn hybrid(choice: BackendChoice, ir: &[f32], x: &[f32], block: usize, spread: bool) -> Vec<f32> {
    let backend = select(choice).unwrap();
    let config = HybridConfig {
        head_len: block,
        tail_block_size: block,
        max_ir_len: ir.len(),
        tail_mode: if spread {
            TailMode::Spread
        } else {
            TailMode::Burst
        },
    };
    let req = HybridConvolver::memory_requirements(config, &backend.fft).unwrap();
    let mut workspace = vec![0.0f32; req.total_f32];
    let mut conv =
        HybridConvolver::prepare(ir, config, &mut workspace, backend.simd, backend.fft).unwrap();
    in_host_blocks(x, |input, output| {
        conv.process_block(input, output).unwrap()
    })
}

fn nonuniform(choice: BackendChoice, ir: &[f32], x: &[f32]) -> Vec<f32> {
    let backend = select(choice).unwrap();
    let plan = NonUniformPlan::default_profile(ir.len(), 32).unwrap();
    let req = NonUniformConvolver::<AnyFft>::memory_requirements(&plan, &backend.fft).unwrap();
    let mut workspace = vec![0.0f32; req.total_f32];
    let mut conv =
        NonUniformConvolver::prepare(ir, plan, &mut workspace, backend.simd, backend.fft).unwrap();
    let out = in_host_blocks(x, |input, output| {
        conv.process_block(input, output).unwrap()
    });
    assert_eq!(conv.deadline_misses(), 0, "{choice:?}");
    out
}

/// 2 inputs, 2 outputs: `out[q] = sum_p h[p][q] * in[p]`.
fn mimo(choice: BackendChoice, h: &[Vec<f32>; 4], x: &[Vec<f32>; 2], block: usize) -> Vec<f32> {
    let backend = select(choice).unwrap();
    let config = MimoConfig {
        block_size: block,
        inputs: 2,
        outputs: 2,
        max_ir_len: h[0].len(),
    };
    let req = MimoConvolver::memory_requirements(config, &backend.fft).unwrap();
    let mut workspace = vec![0.0f32; req.total_f32];
    let mut conv =
        MimoConvolver::prepare(config, &mut workspace, backend.simd, backend.fft).unwrap();
    for p in 0..2 {
        for q in 0..2 {
            conv.set_path(p, q, &h[2 * p + q]).unwrap();
        }
    }
    let len = x[0].len();
    let (mut y0, mut y1) = (vec![0.0f32; len], vec![0.0f32; len]);
    for at in (0..len).step_by(block) {
        let inputs = [&x[0][at..at + block], &x[1][at..at + block]];
        let mut outputs = [&mut y0[at..at + block], &mut y1[at..at + block]];
        conv.process_block(&inputs, &mut outputs).unwrap();
    }
    y0.extend_from_slice(&y1);
    y0
}

/// Runs `old`, then exchanges it for `new` during block `at_block`.
fn exchange(
    choice: BackendChoice,
    old: &[f32],
    new: &[f32],
    x: &[f32],
    block: usize,
    at_block: usize,
) -> Vec<f32> {
    let backend = select(choice).unwrap();
    // The bank's spectra are prepared off the audio thread with their own transform instance.
    let bank_fft = select(choice).unwrap().fft;
    let config = UniformConfig {
        block_size: block,
        max_ir_len: old.len(),
    };
    let req = UniformConvolver::memory_requirements(config, &backend.fft).unwrap();
    let mut workspace = vec![0.0f32; req.total_f32];
    let mut bank_workspace = vec![0.0f32; FilterBank::workspace_len(config, &bank_fft).unwrap()];
    let mut bank = FilterBank::new(config, &mut bank_workspace, &bank_fft).unwrap();
    bank.prepare(new, &bank_fft).unwrap();
    let mut conv =
        UniformConvolver::prepare(old, config, &mut workspace, backend.simd, backend.fft).unwrap();
    let mut out = vec![0.0f32; x.len()];
    for (k, (input, output)) in x
        .chunks_exact(block)
        .zip(out.chunks_exact_mut(block))
        .enumerate()
    {
        if k == at_block {
            conv.process_block_crossfade(input, output, &mut bank)
                .unwrap();
        } else {
            conv.process_block(input, output).unwrap();
        }
    }
    out
}

/// Runs a scenario with every backend and checks each against the oracle and against scalar.
fn check(scenario: &str, oracle: &[f64], run: impl Fn(BackendChoice) -> Vec<f32>) {
    let scalar = metrics(&to_f64(&run(BackendChoice::Scalar)), oracle);
    for choice in choices() {
        let m = metrics(&to_f64(&run(choice)), oracle);
        println!(
            "e2e {scenario:32} {:9} snr dB {:6.1} | max abs {:.2e}",
            format!("{choice:?}"),
            m.snr_db,
            m.max_abs
        );
        assert!(m.snr_db >= MIN_SNR_DB, "{scenario} {choice:?}: {m:?}");
        assert!(
            m.snr_db + MAX_LOSS_VS_SCALAR_DB >= scalar.snr_db,
            "{scenario} {choice:?}: {m:?} vs scalar {scalar:?}"
        );
    }
}

#[test]
fn uniform_engine_matches_direct_convolution_with_every_backend() {
    // (block, taps, blocks of input)
    for (block, taps, blocks) in [
        (32, 32 * 40 - 5, 120),
        (256, 256 * 9 + 1, 24),
        (1024, 4000, 10),
    ] {
        let ir = impulse_response(1, taps);
        let x = random_signal(2, block * blocks);
        let oracle = direct_conv_f64(&ir, &x, x.len());
        check(&format!("uniform B={block} L={taps}"), &oracle, |c| {
            uniform(c, &ir, &x, block)
        });
    }
}

#[test]
fn hybrid_engine_matches_direct_convolution_with_every_backend() {
    for (block, taps) in [(64, 2000), (256, 5000)] {
        let ir = impulse_response(3, taps);
        let x = random_signal(4, 8192);
        let oracle = direct_conv_f64(&ir, &x, x.len());
        for spread in [false, true] {
            check(
                &format!("hybrid B={block} L={taps} spread={spread}"),
                &oracle,
                |c| hybrid(c, &ir, &x, block, spread),
            );
        }
    }
}

#[test]
fn nonuniform_engine_matches_direct_convolution_with_every_backend() {
    for taps in [700, 4096] {
        let ir = impulse_response(5, taps);
        let x = random_signal(6, 8192);
        let oracle = direct_conv_f64(&ir, &x, x.len());
        check(&format!("nonuniform L={taps}"), &oracle, |c| {
            nonuniform(c, &ir, &x)
        });
    }
}

#[test]
fn mimo_engine_matches_direct_convolution_with_every_backend() {
    let (block, taps) = (128, 900);
    let h = [10, 11, 12, 13].map(|seed| impulse_response(seed, taps));
    let x = [random_signal(14, block * 32), random_signal(15, block * 32)];
    let len = x[0].len();
    let mut oracle = Vec::with_capacity(2 * len);
    for q in 0..2 {
        let a = direct_conv_f64(&h[q], &x[0], len);
        let b = direct_conv_f64(&h[2 + q], &x[1], len);
        oracle.extend(a.iter().zip(&b).map(|(a, b)| a + b));
    }
    check("mimo 2x2 B=128 L=900", &oracle, |c| mimo(c, &h, &x, block));
}

#[test]
fn filter_exchange_matches_the_crossfade_formula_with_every_backend() {
    let (block, taps, blocks, at_block) = (128, 1500, 40, 17);
    let (old, new) = (impulse_response(20, taps), impulse_response(21, taps));
    let x = random_signal(22, block * blocks);
    let y_old = direct_conv_f64(&old, &x, x.len());
    let y_new = direct_conv_f64(&new, &x, x.len());
    // `(1 - g) y_old + g y_new` with `g(j) = sin^2(pi j / 2B)` during the exchanged block.
    let oracle: Vec<f64> = (0..x.len())
        .map(|n| {
            let (k, j) = (n / block, n % block);
            let g = match k.cmp(&at_block) {
                core::cmp::Ordering::Less => 0.0,
                core::cmp::Ordering::Greater => 1.0,
                core::cmp::Ordering::Equal => (PI * j as f64 / (2 * block) as f64).sin().powi(2),
            };
            (1.0 - g) * y_old[n] + g * y_new[n]
        })
        .collect();
    check("filter exchange B=128 L=1500", &oracle, |c| {
        exchange(c, &old, &new, &x, block, at_block)
    });
}
