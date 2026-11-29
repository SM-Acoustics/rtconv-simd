// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Cost of the frequency-domain filter exchange (issue #17): the exchanged block against a static
//! block of the same engine, `f32`, block sizes 64 and 128, 1 to 64 partitions.
//!
//! Static and exchanged blocks alternate, each preceded by an (untimed) `FilterBank::prepare`, so
//! both run with a comparable cache state. Prints one CSV row per configuration:
//! `block,partitions,static_median_ns,exchange_median_ns,overhead_pct,static_p99_ns,exchange_p99_ns`.
//! Pin the process (`taskset -c N`) for stable numbers. `HOST_ONLY`: one machine, not a WCET.

use rtconv_simd::{FilterBank, SimdBackend, SimdFixedFftBackend, UniformConfig, UniformConvolver};
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 2000;

fn pct(sorted: &[u64], q: f64) -> u64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn main() {
    println!(
        "block,partitions,static_median_ns,exchange_median_ns,overhead_pct,static_p99_ns,exchange_p99_ns"
    );
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);
    for block in [64usize, 128] {
        for partitions in [1usize, 2, 4, 8, 16, 64] {
            let taps = partitions * block;
            let h: Vec<f32> = (0..taps)
                .map(|k| ((k as f32 * 0.37).sin() * (-(k as f32) / taps as f32).exp()) * 0.05)
                .collect();
            let x: Vec<f32> = (0..block)
                .map(|n| ((n as f32) * 0.11).sin() * 0.5)
                .collect();
            let cfg = UniformConfig {
                block_size: block,
                max_ir_len: taps,
            };
            let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
            let mut ws = vec![0.0f32; req.total_f32];
            let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(cfg, &fft).unwrap()];
            let mut conv = UniformConvolver::prepare(&h, cfg, &mut ws, backend, fft).unwrap();
            let mut bank = FilterBank::new(cfg, &mut ws_bank, &fft).unwrap();
            let mut y = vec![0.0f32; block];

            // Warm-up.
            for _ in 0..200 {
                conv.process_block(&x, &mut y).unwrap();
            }
            // Timer overhead (back-to-back reads), subtracted from every sample.
            let mut over: Vec<u64> = (0..SAMPLES)
                .map(|_| {
                    let t = Instant::now();
                    black_box(&y);
                    t.elapsed().as_nanos() as u64
                })
                .collect();
            over.sort_unstable();
            let timer = pct(&over, 0.5);

            let (mut st, mut ex) = (Vec::with_capacity(SAMPLES), Vec::with_capacity(SAMPLES));
            for _ in 0..SAMPLES {
                bank.prepare(&h, &fft).unwrap();
                let t = Instant::now();
                conv.process_block(black_box(&x), &mut y).unwrap();
                st.push((t.elapsed().as_nanos() as u64).saturating_sub(timer));
                black_box(&y);

                bank.prepare(&h, &fft).unwrap();
                let t = Instant::now();
                conv.process_block_crossfade(black_box(&x), &mut y, &mut bank)
                    .unwrap();
                ex.push((t.elapsed().as_nanos() as u64).saturating_sub(timer));
                black_box(&y);
            }
            st.sort_unstable();
            ex.sort_unstable();
            let (ms, me) = (pct(&st, 0.5), pct(&ex, 0.5));
            println!(
                "{block},{partitions},{ms},{me},{:.1},{},{}",
                (me as f64 / ms as f64 - 1.0) * 100.0,
                pct(&st, 0.99),
                pct(&ex, 0.99)
            );
        }
    }
}
