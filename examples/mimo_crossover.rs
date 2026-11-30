// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! One input, three crossover ways: the input block is transformed once and each way is
//! inverse-transformed once (`MimoConvolver`), against three independent mono convolvers that
//! transform every block three times in each direction.

use rtconv_simd::{
    MimoConfig, MimoConvolver, SimdBackend, SimdFixedFftBackend, UniformConfig, UniformConvolver,
};
use std::time::Instant;

fn main() {
    let (block, taps, ways) = (64usize, 2048usize, 3usize);
    let filters: Vec<Vec<f32>> = (0..ways)
        .map(|w| {
            (0..taps)
                .map(|k| (-0.004 * k as f32).exp() * (0.05 * (w + 1) as f32 * k as f32).sin() * 0.1)
                .collect()
        })
        .collect();
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);

    let cfg = MimoConfig {
        block_size: block,
        inputs: 1,
        outputs: ways,
        max_ir_len: taps,
    };
    let req = MimoConvolver::memory_requirements(cfg, &fft).expect("memory requirements");
    let mut ws = vec![0.0f32; req.total_f32];
    let mut mimo = MimoConvolver::prepare(cfg, &mut ws, backend, fft).expect("prepare");
    for (w, h) in filters.iter().enumerate() {
        mimo.set_path(0, w, h).expect("path");
    }

    let ucfg = UniformConfig {
        block_size: block,
        max_ir_len: taps,
    };
    let ureq = UniformConvolver::memory_requirements(ucfg, &fft).expect("memory requirements");
    let mut uws: Vec<Vec<f32>> = (0..ways).map(|_| vec![0.0f32; ureq.total_f32]).collect();
    let mut singles: Vec<_> = filters
        .iter()
        .zip(uws.iter_mut())
        .map(|(h, w)| UniformConvolver::prepare(h, ucfg, w, backend, fft).expect("prepare"))
        .collect();

    let x: Vec<f32> = (0..block)
        .map(|i| ((i * 7919) % 101) as f32 / 400.0 - 0.125)
        .collect();
    let mut y = vec![vec![0.0f32; block]; ways];
    let blocks = 20_000;

    let t = Instant::now();
    for _ in 0..blocks {
        let [y0, y1, y2] = &mut y[..] else {
            unreachable!()
        };
        mimo.process_block(&[&x], &mut [y0, y1, y2]).expect("block");
    }
    let shared = t.elapsed().as_secs_f64() * 1e9 / blocks as f64;

    let t = Instant::now();
    for _ in 0..blocks {
        for (c, out) in singles.iter_mut().zip(y.iter_mut()) {
            c.process_block(&x, out).expect("block");
        }
    }
    let independent = t.elapsed().as_secs_f64() * 1e9 / blocks as f64;

    println!(
        "1 input x {ways} ways, B = {block}, {taps} taps, {} B of workspace (independent: {} B)",
        req.total_bytes,
        ways * ureq.total_bytes
    );
    println!(
        "shared transforms: {shared:.0} ns per block; independent instances: {independent:.0} ns per block ({:.2}x)",
        independent / shared
    );
}
