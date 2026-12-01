// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Scalar Rust vs Rust SIMD (`fearless_simd`) vs pffft, on this host.
//!
//! Sections: transform pair, spectral multiply-accumulate, FFI boundary, per-callback latency of
//! `UniformConvolver` and `NonUniformConvolver`. `pffft Tier 2` is a **reference loop only**
//! (unordered spectra + `pffft_zconvolve_accumulate`), not an engine of this repository.
//!
//! Times are empirical observations on a non-real-time OS, not a WCET proof. Before a scenario is
//! timed, every path is checked to compute the same output as the scalar backend.
//!
//! `cargo bench -p rtconv-kernels-native --features native-kernels --bench native_bench`

use std::hint::black_box;
use std::time::Instant;

use rtconv_kernels_native::{
    AlignedBuf, AnyFft, BackendChoice, Direction, Layout, NativeFft, Setup, select, simd_arch,
    simd_lanes,
};
use rtconv_kernels_native_sys as ffi;
use rtconv_simd::nonuniform::{
    ClearancePolicy, CostModel, OptimizerScratchCell, optimizer_scratch_len,
};
use rtconv_simd::simd_kernels::{
    cmac_fdl_scalar, cmac_fdl_simd, copy_flush_tiny, flush_tiny_in_place,
};
use rtconv_simd::{
    FftBackend, FftSize, MicroFftBackend, NonUniformConfig, NonUniformConvolver, NonUniformPlan,
    NonUniformStageConfig, SimdBackend, SimdFixedFftBackend, UniformConfig, UniformConvolver,
};

const SAMPLE_RATE_HZ: f64 = 48_000.0;
/// Host callback of the non-uniform scenarios.
const NUPC_HOST_BLOCK: usize = 32;
/// Interleaved rounds per scenario, so that clock drift hits every path alike.
const ROUNDS: usize = 20;
/// Lowest output SNR against the scalar backend for a path to be timed.
const MIN_AGREEMENT_DB: f64 = 100.0;

fn noise(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 23) as f32) - 1.0
        })
        .collect()
}

fn decaying_ir(len: usize) -> Vec<f32> {
    noise(len, 0x5EED)
        .iter()
        .enumerate()
        .map(|(i, v)| v * (-5.0 * i as f32 / len as f32).exp() * 0.1)
        .collect()
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    percentile(&v, 0.5)
}

/// Nanoseconds per call of `f`: the median of `ROUNDS` batches of at least 2 ms each.
fn ns_per_call(mut f: impl FnMut()) -> f64 {
    let mut batch = 1u32;
    loop {
        let start = Instant::now();
        for _ in 0..batch {
            f();
        }
        if start.elapsed().as_micros() >= 2_000 || batch >= 1 << 24 {
            break;
        }
        batch *= 2;
    }
    median(
        (0..ROUNDS)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..batch {
                    f();
                }
                start.elapsed().as_secs_f64() * 1e9 / f64::from(batch)
            })
            .collect(),
    )
}

/// The best level below AVX2, to separate vector width from implementation.
fn four_lane_backend() -> Option<SimdBackend> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return SimdBackend::try_sse4_2().ok();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return None;
}

// ---------------------------------------------------------------- transforms

/// One forward plus one inverse through the `FftBackend` contract.
fn contract_pair(fft: &dyn FftBackend, size: FftSize) -> f64 {
    let (n, bins) = (size.len(), size.spectrum_bins());
    let x = noise(n, 1);
    let (mut re, mut im, mut y) = (vec![0.0; bins], vec![0.0; bins], vec![0.0; n]);
    let mut scratch = vec![0.0; fft.scratch_len_f32(size)];
    ns_per_call(|| {
        fft.rfft_forward(size, black_box(&x), &mut re, &mut im, &mut scratch)
            .unwrap();
        fft.rfft_inverse(size, &re, &im, black_box(&mut y), &mut scratch)
            .unwrap();
    })
}

/// One forward plus one backward of raw pffft (no split-complex copies, no `1 / N`).
fn raw_pair(setup: &Setup, layout: Layout) -> f64 {
    let n = setup.size();
    let mut x = AlignedBuf::zeroed(n).unwrap();
    x.as_mut_slice().copy_from_slice(&noise(n, 1));
    let mut spec = AlignedBuf::zeroed(n).unwrap();
    let mut y = AlignedBuf::zeroed(n).unwrap();
    let mut work = AlignedBuf::zeroed(n).unwrap();
    ns_per_call(|| {
        setup
            .transform(
                layout,
                Direction::Forward,
                black_box(x.as_slice()),
                spec.as_mut_slice(),
                work.as_mut_slice(),
            )
            .unwrap();
        setup
            .transform(
                layout,
                Direction::Backward,
                spec.as_slice(),
                black_box(y.as_mut_slice()),
                work.as_mut_slice(),
            )
            .unwrap();
    })
}

fn transforms(simd: SimdBackend) {
    println!("\n## Transform pair (forward + inverse), ns\n");
    println!(
        "| N | scalar | rust-simd | rust-simd 4 lanes | native Tier 1 | pffft ordered | pffft unordered |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let native = NativeFft::new().unwrap();
    for size in [
        FftSize::N64,
        FftSize::N256,
        FftSize::N1024,
        FftSize::N4096,
        FftSize::N16384,
    ] {
        let setup = Setup::new_real(size.len()).unwrap();
        let four = four_lane_backend().map_or(f64::NAN, |b| {
            contract_pair(&SimdFixedFftBackend::new(b), size)
        });
        println!(
            "| {} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} |",
            size.len(),
            contract_pair(&MicroFftBackend::new(), size),
            contract_pair(&SimdFixedFftBackend::new(simd), size),
            four,
            contract_pair(&native, size),
            raw_pair(&setup, Layout::Ordered),
            raw_pair(&setup, Layout::Unordered),
        );
    }
}

// ---------------------------------------------------------------- spectral multiply-accumulate

fn spectral_mac(simd: SimdBackend) {
    const PARTITIONS: usize = 32;
    println!("\n## Spectral multiply-accumulate, ns per partition ({PARTITIONS} partitions)\n");
    println!("| N | scalar | rust-simd | rust-simd 4 lanes | pffft zconvolve_accumulate |");
    println!("| ---: | ---: | ---: | ---: | ---: |");
    for n in [64usize, 256, 1024, 4096, 16384] {
        let bins = n / 2 + 1;
        let plane = PARTITIONS * bins;
        let (xr, xi) = (noise(plane, 2), noise(plane, 3));
        let (hr, hi) = (noise(plane, 4), noise(plane, 5));
        let (mut ar, mut ai) = (vec![0.0f32; bins], vec![0.0f32; bins]);
        let mut split = |level: Option<SimdBackend>| {
            ns_per_call(|| {
                ar.fill(0.0);
                ai.fill(0.0);
                match level {
                    None => cmac_fdl_scalar(
                        &mut ar,
                        &mut ai,
                        black_box(&xr),
                        &xi,
                        &hr,
                        &hi,
                        PARTITIONS,
                        bins,
                        0,
                    ),
                    Some(b) => cmac_fdl_simd(
                        b.level(),
                        &mut ar,
                        &mut ai,
                        black_box(&xr),
                        &xi,
                        &hr,
                        &hi,
                        PARTITIONS,
                        bins,
                        0,
                    ),
                }
                black_box(&mut ar);
            }) / PARTITIONS as f64
        };
        let scalar = split(None);
        let wide = split(Some(simd));
        let four = four_lane_backend().map_or(f64::NAN, |b| split(Some(b)));

        let setup = Setup::new_real(n).unwrap();
        let mut a = AlignedBuf::zeroed(PARTITIONS * n).unwrap();
        a.as_mut_slice().copy_from_slice(&noise(PARTITIONS * n, 2));
        let mut b = AlignedBuf::zeroed(PARTITIONS * n).unwrap();
        b.as_mut_slice().copy_from_slice(&noise(PARTITIONS * n, 4));
        let mut acc = AlignedBuf::zeroed(n).unwrap();
        let native = ns_per_call(|| {
            acc.as_mut_slice().fill(0.0);
            for (x, h) in a
                .as_slice()
                .chunks_exact(n)
                .zip(b.as_slice().chunks_exact(n))
            {
                setup
                    .zconvolve_accumulate(black_box(x), h, acc.as_mut_slice(), 1.0)
                    .unwrap();
            }
            black_box(acc.as_mut_slice());
        }) / PARTITIONS as f64;
        println!("| {n} | {scalar:.0} | {wide:.0} | {four:.0} | {native:.0} |");
    }
}

// ---------------------------------------------------------------- FFI boundary

/// The same N = 64 forward transform through the checked wrapper and through the raw binding.
fn ffi_boundary() {
    const N: usize = 64;
    let setup = Setup::new_real(N).unwrap();
    let mut x = AlignedBuf::zeroed(N).unwrap();
    x.as_mut_slice().copy_from_slice(&noise(N, 1));
    let mut y = AlignedBuf::zeroed(N).unwrap();
    let mut work = AlignedBuf::zeroed(N).unwrap();
    // SAFETY: 64 is a valid real size; the result is checked for null below.
    let raw_setup = unsafe { ffi::pffft_new_setup(N as i32, ffi::pffft_transform_t::PFFFT_REAL) };
    assert!(!raw_setup.is_null());
    // Alternated, so that a clock change does not land on one side only.
    let pairs: Vec<(f64, f64)> = (0..9)
        .map(|_| {
            let wrapped = ns_per_call(|| {
                setup
                    .transform(
                        Layout::Ordered,
                        Direction::Forward,
                        black_box(x.as_slice()),
                        y.as_mut_slice(),
                        work.as_mut_slice(),
                    )
                    .unwrap();
            });
            let raw = ns_per_call(|| {
                let input = black_box(x.as_slice());
                // SAFETY: a live real setup of N points; `input`, `y` and `work` are distinct
                // `AlignedBuf`s of exactly N elements, 64-byte aligned.
                unsafe {
                    ffi::pffft_transform_ordered(
                        raw_setup,
                        input.as_ptr(),
                        y.as_mut_slice().as_mut_ptr(),
                        work.as_mut_slice().as_mut_ptr(),
                        ffi::pffft_direction_t::PFFFT_FORWARD,
                    );
                }
            });
            (wrapped, raw)
        })
        .collect();
    // SAFETY: created above, destroyed once, not used afterwards.
    unsafe { ffi::pffft_destroy_setup(raw_setup) };
    let differences: Vec<f64> = pairs.iter().map(|(w, r)| w - r).collect();
    println!("\n## FFI boundary (N = {N}, one ordered forward transform, 9 alternated pairs)\n");
    println!(
        "checked wrapper {:.1} ns, raw binding {:.1} ns, difference: median {:.1} ns, range {:.1} to {:.1} ns",
        median(pairs.iter().map(|p| p.0).collect()),
        median(pairs.iter().map(|p| p.1).collect()),
        median(differences.clone()),
        differences.iter().copied().fold(f64::INFINITY, f64::min),
        differences
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max),
    );
}

// ---------------------------------------------------------------- callbacks

/// One path of a scenario: processes one callback.
type Process<'a> = Box<dyn FnMut(&[f32], &mut [f32]) + 'a>;

/// Reference only, not an engine: overlap-save with unordered pffft spectra and
/// `pffft_zconvolve_accumulate`, with the same flush-to-zero passes as `UniformConvolver`.
struct Tier2 {
    setup: Setup,
    n: usize,
    partitions: usize,
    head: usize,
    ir: AlignedBuf,
    fdl: AlignedBuf,
    prev: Vec<f32>,
    time: AlignedBuf,
    acc: AlignedBuf,
    work: AlignedBuf,
}

impl Tier2 {
    fn new(ir: &[f32], block: usize) -> Self {
        let n = 2 * block;
        let setup = Setup::new_real(n).unwrap();
        let partitions = ir.len().div_ceil(block);
        let buf = |len| AlignedBuf::zeroed(len).unwrap();
        let (mut spectra, mut time, mut work) = (buf(partitions * n), buf(n), buf(n));
        for (part, out) in ir
            .chunks(block)
            .zip(spectra.as_mut_slice().chunks_exact_mut(n))
        {
            time.as_mut_slice().fill(0.0);
            time.as_mut_slice()[..part.len()].copy_from_slice(part);
            setup
                .transform(
                    Layout::Unordered,
                    Direction::Forward,
                    time.as_slice(),
                    out,
                    work.as_mut_slice(),
                )
                .unwrap();
            flush_tiny_in_place(out);
        }
        Self {
            setup,
            n,
            partitions,
            head: 0,
            ir: spectra,
            fdl: buf(partitions * n),
            prev: vec![0.0; block],
            time,
            acc: buf(n),
            work,
        }
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let (n, block) = (self.n, input.len());
        let time = self.time.as_mut_slice();
        time[..block].copy_from_slice(&self.prev);
        copy_flush_tiny(&mut time[block..], input);
        self.prev.copy_from_slice(&time[block..]);

        self.head = (self.head + 1) % self.partitions;
        let slot = &mut self.fdl.as_mut_slice()[self.head * n..(self.head + 1) * n];
        self.setup
            .transform(
                Layout::Unordered,
                Direction::Forward,
                self.time.as_slice(),
                slot,
                self.work.as_mut_slice(),
            )
            .unwrap();
        flush_tiny_in_place(slot);

        let acc = self.acc.as_mut_slice();
        acc.fill(0.0);
        let scaling = 1.0 / n as f32;
        for (p, h) in self.ir.as_slice().chunks_exact(n).enumerate() {
            let at = (self.head + self.partitions - p) % self.partitions;
            let x = &self.fdl.as_slice()[at * n..(at + 1) * n];
            self.setup.zconvolve_accumulate(x, h, acc, scaling).unwrap();
        }
        flush_tiny_in_place(acc);
        self.setup
            .transform(
                Layout::Unordered,
                Direction::Backward,
                self.acc.as_slice(),
                self.time.as_mut_slice(),
                self.work.as_mut_slice(),
            )
            .unwrap();
        copy_flush_tiny(output, &self.time.as_slice()[block..]);
    }
}

const CHOICES: [(&str, BackendChoice); 3] = [
    ("scalar", BackendChoice::Scalar),
    ("rust-simd", BackendChoice::RustSimd),
    ("native Tier 1", BackendChoice::Native),
];

fn agreement_db(actual: &[f32], reference: &[f32]) -> f64 {
    let (mut signal, mut error) = (0.0f64, 0.0f64);
    for (&a, &r) in actual.iter().zip(reference) {
        signal += f64::from(r).powi(2);
        error += (f64::from(a) - f64::from(r)).powi(2);
    }
    10.0 * (signal / error.max(f64::MIN_POSITIVE)).log10()
}

/// Checks that the paths agree, then times them in interleaved rounds and prints one row each.
///
/// `period` is the number of callbacks after which the scheduled work repeats. The "worst phase"
/// column is the largest, over the phases of that period, of the median time of the phase: the
/// scheduled worst case with the operating system's preemptions filtered out.
fn run(
    scenario: &str,
    host_block: usize,
    period: usize,
    per_round: usize,
    mut paths: Vec<(&str, Process<'_>)>,
) {
    let input = noise(host_block * 257, 7);
    let blocks: Vec<&[f32]> = input.chunks_exact(host_block).collect();
    let mut out = vec![0.0f32; host_block];

    // Every path starts from silence here, so the outputs are comparable.
    let check_blocks = (2 * period).max(64);
    let mut reference = Vec::new();
    for (name, process) in &mut paths {
        let mut all = Vec::with_capacity(check_blocks * host_block);
        for i in 0..check_blocks {
            process(blocks[i % blocks.len()], &mut out);
            all.extend_from_slice(&out);
        }
        if reference.is_empty() {
            reference = all;
        } else {
            let db = agreement_db(&all, &reference);
            assert!(db >= MIN_AGREEMENT_DB, "{scenario} {name}: only {db:.1} dB");
        }
    }

    // Every path processes the same number of callbacks, so each keeps its own phase.
    let mut counts = vec![check_blocks; paths.len()];
    let mut samples: Vec<Vec<(usize, f64)>> = paths
        .iter()
        .map(|_| Vec::with_capacity(ROUNDS * per_round))
        .collect();
    for round in 0..ROUNDS {
        for k in 0..paths.len() {
            // Rotate the order so that no path always runs after the same neighbour.
            let k = (k + round) % paths.len();
            let process = &mut paths[k].1;
            let warmup = period.max(32);
            for i in 0..warmup + per_round {
                let at = counts[k];
                let block = blocks[at % blocks.len()];
                let start = Instant::now();
                process(black_box(block), black_box(&mut out));
                let micros = start.elapsed().as_secs_f64() * 1e6;
                counts[k] += 1;
                if i >= warmup {
                    samples[k].push((at % period, micros));
                }
            }
        }
    }

    let deadline = host_block as f64 / SAMPLE_RATE_HZ * 1e6;
    for ((name, _), taken) in paths.iter().zip(&samples) {
        let mut sorted: Vec<f64> = taken.iter().map(|s| s.1).collect();
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        sorted.sort_by(f64::total_cmp);
        let worst_phase = if period == 1 {
            String::from("-")
        } else {
            let mut phases = vec![Vec::new(); period];
            for &(phase, t) in taken {
                phases[phase].push(t);
            }
            let worst = phases
                .into_iter()
                .filter(|v| !v.is_empty())
                .map(median)
                .fold(0.0, f64::max);
            format!("{worst:.1}")
        };
        println!(
            "| {scenario} | {name} | {:.2} | {:.1} | {:.1} | {:.1} | {worst_phase} | {:.1} | {:.2} % |",
            mean,
            percentile(&sorted, 0.50),
            percentile(&sorted, 0.95),
            percentile(&sorted, 0.99),
            sorted[sorted.len() - 1],
            percentile(&sorted, 0.99) / deadline * 100.0,
        );
    }
}

fn table_header(title: &str) {
    println!("\n## {title}\n");
    println!(
        "| scenario | path | mean µs | median µs | P95 µs | P99 µs | worst phase µs | max µs | P99 / deadline |"
    );
    println!("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
}

fn uniform_scenarios() {
    table_header("UniformConvolver, one block per callback (48 kHz)");
    for (block, partitions) in [
        (32usize, 4usize),
        (32, 256),
        (128, 4),
        (128, 128),
        (1024, 4),
        (1024, 64),
        (8192, 4),
        (8192, 16),
    ] {
        let ir = decaying_ir(block * partitions);
        let config = UniformConfig {
            block_size: block,
            max_ir_len: ir.len(),
        };
        let mut backends: Vec<_> = CHOICES
            .iter()
            .map(|(name, choice)| (*name, select(*choice).unwrap()))
            .collect();
        let mut workspaces: Vec<Vec<f32>> = backends
            .iter()
            .map(|(_, b)| {
                let req = UniformConvolver::memory_requirements(config, &b.fft).unwrap();
                vec![0.0; req.total_f32]
            })
            .collect();
        let mut paths: Vec<(&str, Process<'_>)> = Vec::new();
        for ((name, backend), workspace) in backends.drain(..).zip(&mut workspaces) {
            let mut conv =
                UniformConvolver::prepare(&ir, config, workspace, backend.simd, backend.fft)
                    .unwrap();
            paths.push((
                name,
                Box::new(move |i, o| conv.process_block(i, o).unwrap()),
            ));
        }
        let mut tier2 = Tier2::new(&ir, block);
        paths.push(("pffft Tier 2", Box::new(move |i, o| tier2.process(i, o))));
        let per_round = (400_000 / (block * partitions / 16 + block)).clamp(200, 2000);
        run(
            &format!("B={block} P={partitions}"),
            block,
            1,
            per_round,
            paths,
        );
    }
}

/// A plan from `(ir_offset, block_size)` stage starts; each stage ends where the next one begins.
fn plan_from(ir_len: usize, starts: &[(usize, usize)]) -> NonUniformPlan {
    let stages: Vec<_> = starts
        .iter()
        .enumerate()
        .map(|(i, &(ir_offset, block_size))| NonUniformStageConfig {
            ir_offset,
            ir_len: starts.get(i + 1).map_or(ir_len, |next| next.0) - ir_offset,
            block_size,
        })
        .collect();
    NonUniformPlan::validate(NonUniformConfig {
        max_ir_len: ir_len,
        host_block_max: NUPC_HOST_BLOCK,
        stages: &stages,
    })
    .unwrap()
}

/// The default profile; the large-FFT plans of `benches/nonuniform_bench.rs` (`large`: most
/// stages start at `offset == block`, so they have no slack and their transforms run inside one
/// callback whatever the backend); plans with `offset == 2 * block` (`slack`), where the
/// scheduler can spread a staged transform over many callbacks; and the optimizer's plan.
fn plans() -> Vec<(&'static str, NonUniformPlan)> {
    let default = |len| NonUniformPlan::default_profile(len, NUPC_HOST_BLOCK).unwrap();
    let large = |len, last| {
        plan_from(
            len,
            &[
                (0, 1),
                (32, 32),
                (128, 128),
                (512, 512),
                (2048, 2048),
                (8192, last),
            ],
        )
    };
    let slack = [
        (0, 1),
        (64, 32),
        (256, 128),
        (1024, 512),
        (4096, 2048),
        (16384, 8192),
    ];
    let optimized = {
        let len = 65_536;
        let model = CostModel::for_backend_f32(SimdBackend::detect_or_baseline());
        let mut scratch = vec![OptimizerScratchCell::ZERO; optimizer_scratch_len(len, 8192)];
        NonUniformPlan::optimize(
            len,
            NUPC_HOST_BLOCK,
            &model,
            ClearancePolicy::Strategy2,
            &mut scratch,
        )
        .unwrap()
        .0
    };
    vec![
        ("16k default", default(16_384)),
        ("16k large, N ≤ 8192", large(16_384, 4096)),
        ("16k slack, N ≤ 4096", plan_from(16_384, &slack[..5])),
        ("64k default", default(65_536)),
        ("64k large, N ≤ 16384", large(65_536, 8192)),
        ("64k slack, N ≤ 16384", plan_from(65_536, &slack)),
        ("64k optimizer Strategy2", optimized),
    ]
}

fn nonuniform_scenarios() {
    table_header("NonUniformConvolver, 32-sample callbacks (48 kHz, deadline 666.7 µs)");
    let mut layouts = Vec::new();
    for (label, plan) in plans() {
        let ir = decaying_ir(plan.max_ir_len());
        let stages: Vec<String> = plan
            .stages()
            .iter()
            .map(|s| match s.num_partitions {
                0 => format!("direct {}", s.ir_len),
                p => format!("B{}×{p} slack {}", s.block_size, s.slack_samples),
            })
            .collect();
        layouts.push(format!("- {label}: {}", stages.join(", ")));
        let largest = plan.stages().iter().map(|s| s.block_size).max().unwrap();
        let period = (largest / NUPC_HOST_BLOCK).max(1);
        let mut backends: Vec<_> = CHOICES
            .iter()
            .map(|(name, choice)| (*name, select(*choice).unwrap()))
            .collect();
        let mut workspaces: Vec<Vec<f32>> = backends
            .iter()
            .map(|(_, b)| {
                let req =
                    NonUniformConvolver::<AnyFft>::memory_requirements(&plan, &b.fft).unwrap();
                vec![0.0; req.total_f32]
            })
            .collect();
        let mut paths: Vec<(&str, Process<'_>)> = Vec::new();
        for ((name, backend), workspace) in backends.drain(..).zip(&mut workspaces) {
            let mut conv =
                NonUniformConvolver::prepare(&ir, plan, workspace, backend.simd, backend.fft)
                    .unwrap();
            paths.push((
                name,
                Box::new(move |i, o| conv.process_block(i, o).unwrap()),
            ));
        }
        let per_round = (4 * period).max(1000);
        run(label, NUPC_HOST_BLOCK, period, per_round, paths);
    }
    println!("\nStages (block × partitions):\n{}", layouts.join("\n"));
}

fn main() {
    let simd = SimdBackend::detect_or_baseline();
    let tick = (0..10_000)
        .map(|_| {
            let start = Instant::now();
            let mut elapsed = start.elapsed();
            while elapsed.is_zero() {
                elapsed = start.elapsed();
            }
            elapsed.as_nanos()
        })
        .min()
        .unwrap();
    println!("# Native kernel benchmark");
    println!(
        "target {}-{}, rust-simd = {}, pffft = {} ({} lanes, built by {}, asserts {}), timer step {tick} ns",
        std::env::consts::ARCH,
        std::env::consts::OS,
        simd.name(),
        simd_arch(),
        simd_lanes(),
        ffi::C_COMPILER_FAMILY,
        ffi::C_ASSERTS_ENABLED,
    );
    // `-- --callbacks` skips the micro benchmarks.
    if !std::env::args().any(|a| a == "--callbacks") {
        transforms(simd);
        spectral_mac(simd);
        ffi_boundary();
    }
    uniform_scenarios();
    nonuniform_scenarios();
}
