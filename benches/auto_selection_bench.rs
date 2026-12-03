// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Auto-selection calibration bench (issues #30 and #24), `HOST_ONLY`.
//!
//! For every `(taps, callback length)` of a grid it times each candidate engine
//! (`Direct`, `Hybrid(B)` with tail spreading, cost-optimized `NonUniform`) and
//! `AutoConvolver::prepare_f32` itself, then prints one CSV row per candidate and a regret table:
//! `regret = auto / best - 1` for the mean and for the p99 callback. A negative or zero regret
//! means `AutoConvolver` picked the best candidate of the grid point.
//!
//! The timer overhead (two `Instant::now()` around an empty callback) is measured once and
//! subtracted from every sample, so the numbers are the cost of the call itself.
//!
//! Statistics are per-callback `tmean`, `p50`, `p99`, `p99.9` and `max` of `RUNS` independent runs
//! (warm-up, then `TIMED` callbacks each); the reported value of each statistic is the **median
//! of the runs**. `tmean` is the mean after dropping the slowest 0.5 % of the callbacks: on a
//! shared or virtualized host a single scheduler preemption (milliseconds) would otherwise move
//! the mean of 20,000 callbacks by more than the effect being measured. `p99.9` and `max` keep
//! those outliers visible. Pin the process (`taskset -c N`) for stable numbers. Empirical host
//! timing only, not a formal WCET proof.
//!
//! ```text
//! cargo bench --bench auto_selection_bench -- [--quick] [--runs N] [--lens 32,64] [--taps 100,700]
//! ```
//!
//! The CSV goes to stdout (`#`-prefixed lines are comments), so
//! `... > auto_bench.csv` keeps both the data and its provenance.

/// The `f32` engines exist only where the native domain is `f32` (a hardware FPU, without
/// `native-q31`); elsewhere the bench has nothing to measure.
#[cfg(not(rtconv_no_fpu))]
mod bench {
    use rtconv_simd::auto::{AutoConvolver, AutoHints, engine_len_f32_with};
    use rtconv_simd::nonuniform::{ClearancePolicy, CostModel, OptimizerScratchCell};
    use rtconv_simd::{
        DirectConfig, DirectConvolver, HybridConfig, HybridConvolver, NonUniformConvolver,
        NonUniformPlan, SimdBackend, SimdFixedFftBackend,
    };
    use std::hint::black_box;
    use std::time::Instant;

    /// Warm-up callbacks and bounds of the timed callbacks of one run. The number of timed callbacks
    /// adapts to the cost of the candidate so that heavy ones (hundreds of microseconds per callback)
    /// do not take minutes, while light ones still cover many scheduler hyper-periods.
    const WARMUP_MAX: usize = 3_000;
    const TIMED_MIN: usize = 4_096;
    const TIMED_MAX: usize = 20_000;
    /// Target wall time of the timed part of one run.
    const RUN_SECONDS: f64 = 0.4;

    const TAPS_FULL: &[usize] = &[
        16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120, 5121,
        6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 131072,
    ];
    const TAPS_QUICK: &[usize] = &[64, 256, 1024, 4096, 5121, 8192, 16384, 32768, 65536];

    /// Statistics of one run of timed callbacks, in microseconds.
    #[derive(Clone, Copy, Default)]
    struct Stats {
        mean: f64,
        p50: f64,
        p99: f64,
        p999: f64,
        max: f64,
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    fn combine(runs: &[Stats]) -> Stats {
        let pick = |f: fn(&Stats) -> f64| median(&mut runs.iter().map(f).collect::<Vec<_>>());
        Stats {
            mean: pick(|s| s.mean),
            p50: pick(|s| s.p50),
            p99: pick(|s| s.p99),
            p999: pick(|s| s.p999),
            max: pick(|s| s.max),
        }
    }

    /// Median cost of `Instant::now()` pair around nothing, in nanoseconds.
    fn timer_overhead_ns() -> f64 {
        let mut v: Vec<f64> = (0..20_000)
            .map(|_| {
                let t0 = Instant::now();
                black_box(());
                t0.elapsed().as_nanos() as f64
            })
            .collect();
        median(&mut v)
    }

    fn one_run<F: FnMut(&[f32], &mut [f32])>(
        f: &mut F,
        input: &[f32],
        out: &mut [f32],
        overhead_ns: f64,
    ) -> Stats {
        // Probe the cost of a callback to size the run.
        let t0 = Instant::now();
        for _ in 0..200 {
            f(input, out);
        }
        let probe_ns = t0.elapsed().as_nanos() as f64 / 200.0;
        let timed = ((RUN_SECONDS * 1e9 / probe_ns.max(1.0)) as usize).clamp(TIMED_MIN, TIMED_MAX);
        let warmup = (timed / 4).clamp(1_000, WARMUP_MAX);
        for _ in 0..warmup {
            f(input, out);
        }
        let mut ns = Vec::with_capacity(timed);
        for _ in 0..timed {
            let t0 = Instant::now();
            f(black_box(input), black_box(&mut *out));
            ns.push((t0.elapsed().as_nanos() as f64 - overhead_ns).max(0.0));
        }
        ns.sort_by(|a, b| a.total_cmp(b));
        let kept = &ns[..ns.len() - ns.len() / 200];
        let mean = kept.iter().sum::<f64>() / kept.len() as f64;
        let at = |q: f64| ns[(((ns.len() - 1) as f64) * q).round() as usize];
        Stats {
            mean: mean / 1e3,
            p50: at(0.50) / 1e3,
            p99: at(0.99) / 1e3,
            p999: at(0.999) / 1e3,
            max: ns[ns.len() - 1] / 1e3,
        }
    }

    /// Deterministic broadband input (an LCG, so no subnormals and no all-equal data).
    fn make_input(len: usize) -> Vec<f32> {
        let mut s = 0x2545_F491u32;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
            })
            .collect()
    }

    /// The synthetic decaying impulse response of the #30 report.
    fn make_ir(taps: usize) -> Vec<f32> {
        (0..taps)
            .map(|k| {
                let k = k as f32;
                0.3 * (-4.0 * k / taps as f32).exp() * (0.37 * k).sin()
            })
            .collect()
    }

    struct Row {
        taps: usize,
        cb: usize,
        label: String,
        is_auto: bool,
        stats: Stats,
    }

    fn bench_all(
        taps: usize,
        cb: usize,
        runs: usize,
        ovh: f64,
        backend: SimdBackend,
        rows: &mut Vec<Row>,
    ) {
        let ir = make_ir(taps);
        let input = make_input(cb);
        let mut out = vec![0.0f32; cb];
        let mut push = |label: String, is_auto: bool, stats: Stats| {
            rows.push(Row {
                taps,
                cb,
                label,
                is_auto,
                stats,
            });
        };

        // auto (told the callback length of the row)
        {
            let hints = AutoHints::DEFAULT.with_callback_len(cb);
            let mut ws = vec![0.0f32; engine_len_f32_with(taps, &hints)];
            match AutoConvolver::prepare_f32_with(&ir, &mut ws, &hints) {
                Ok(mut a) => {
                    let eng = format!("{:?}", a.info().engine).replace(' ', "");
                    if a.process_f32(&input, &mut out).is_ok() {
                        let r: Vec<Stats> = (0..runs)
                            .map(|_| {
                                one_run(
                                    &mut |x: &[f32], y: &mut [f32]| a.process_f32(x, y).unwrap(),
                                    &input,
                                    &mut out,
                                    ovh,
                                )
                            })
                            .collect();
                        push(format!("auto:{eng}"), true, combine(&r));
                    }
                }
                Err(e) => println!("# auto taps={taps} cb={cb}: {e}"),
            }
        }

        // Direct
        if taps <= 2048 {
            let cfg = DirectConfig { max_ir_len: taps };
            if let Ok(req) = DirectConvolver::memory_requirements(cfg) {
                let mut ws = vec![0.0f32; req.total_f32];
                if let Ok(mut d) = DirectConvolver::prepare(&ir, cfg, &mut ws, backend) {
                    let r: Vec<Stats> = (0..runs)
                        .map(|_| {
                            one_run(
                                &mut |x: &[f32], y: &mut [f32]| d.process_block(x, y).unwrap(),
                                &input,
                                &mut out,
                                ovh,
                            )
                        })
                        .collect();
                    push("Direct".into(), false, combine(&r));
                }
            }
        }

        // Hybrid(B), SPREAD
        for b in [32usize, 64, 128, 256, 512, 1024] {
            // Hybrid(32) and (64) at tens of thousands of taps run thousands of partitions per
            // block and are an order of magnitude behind; timing them only costs minutes.
            if b >= taps || (b < 128 && taps >= 32_768) {
                continue;
            }
            let fft = SimdFixedFftBackend::new(backend);
            let cfg = HybridConfig {
                head_len: b,
                tail_block_size: b,
                max_ir_len: taps,
            };
            let Ok(req) = HybridConvolver::memory_requirements(cfg, &fft) else {
                continue;
            };
            let mut ws = vec![0.0f32; req.total_f32];
            let Ok(mut h) =
                HybridConvolver::prepare_with_tail_spreading(&ir, cfg, &mut ws, backend, fft, true)
            else {
                continue;
            };
            let r: Vec<Stats> = (0..runs)
                .map(|_| {
                    one_run(
                        &mut |x: &[f32], y: &mut [f32]| h.process_block(x, y).unwrap(),
                        &input,
                        &mut out,
                        ovh,
                    )
                })
                .collect();
            push(format!("Hybrid({b})"), false, combine(&r));
        }

        // NonUniform, cost-optimized for this backend and callback length
        if taps > 128 {
            let fft = SimdFixedFftBackend::new(backend);
            let model = CostModel::for_backend_f32(backend);
            let max_block = {
                let cap = (taps / 4).clamp(32, 8192);
                1usize << cap.ilog2()
            };
            let mut sc = vec![
                OptimizerScratchCell::ZERO;
                rtconv_simd::nonuniform::optimizer_scratch_len(taps, max_block)
            ];
            if let Ok((plan, _)) = NonUniformPlan::optimize_with_max_block_size(
                taps,
                cb,
                max_block,
                &model,
                ClearancePolicy::Strategy2,
                &mut sc,
            ) && let Ok(req) = NonUniformConvolver::memory_requirements(&plan, &fft)
            {
                let mut ws = vec![0.0f32; req.total_f32];
                if let Ok(mut n) = NonUniformConvolver::prepare(&ir, plan, &mut ws, backend, fft) {
                    let r: Vec<Stats> = (0..runs)
                        .map(|_| {
                            one_run(
                                &mut |x: &[f32], y: &mut [f32]| n.process_block(x, y).unwrap(),
                                &input,
                                &mut out,
                                ovh,
                            )
                        })
                        .collect();
                    push("NonUniform".into(), false, combine(&r));
                }
            }
        }
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().collect();
        let quick = args.iter().any(|a| a == "--quick");
        let arg_val = |name: &str| {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1))
        };
        let runs: usize = arg_val("--runs").and_then(|v| v.parse().ok()).unwrap_or(5);
        let lens: Vec<usize> = arg_val("--lens")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| vec![32, 64, 128, 256]);
        // `--taps` replaces the fitting grid: used for the hold-out run, which measures points the
        // cost model was not fitted to (issue #30, adversarial review F08).
        let grid: Vec<usize> = arg_val("--taps")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| if quick { TAPS_QUICK } else { TAPS_FULL }.to_vec());

        let backend = SimdBackend::detect_or_baseline();
        println!(
            "# rtconv-simd auto_selection_bench; HOST_ONLY; backend={}",
            backend.name()
        );
        let ovh = timer_overhead_ns();
        println!(
            "# timed callbacks per run: {TIMED_MIN}..{TIMED_MAX} (about {RUN_SECONDS} s), runs={runs} (median of runs); timer overhead {ovh:.0} ns subtracted; times in microseconds"
        );
        println!("taps,callback,candidate,tmean_us,p50_us,p99_us,p999_us,max_us");

        let mut rows = Vec::new();
        for &cb in &lens {
            for &taps in &grid {
                let start = rows.len();
                bench_all(taps, cb, runs, ovh, backend, &mut rows);
                for r in &rows[start..] {
                    println!(
                        "{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3}",
                        r.taps,
                        r.cb,
                        r.label,
                        r.stats.mean,
                        r.stats.p50,
                        r.stats.p99,
                        r.stats.p999,
                        r.stats.max
                    );
                }
            }
        }

        println!("#");
        println!("# regret of AutoConvolver (auto / best candidate - 1); 'best' is per statistic");
        println!("# taps,callback,auto_engine,tmean_regret_pct,best_tmean,p99_regret_pct,best_p99");
        for &cb in &lens {
            for &taps in &grid {
                let at: Vec<&Row> = rows
                    .iter()
                    .filter(|r| r.taps == taps && r.cb == cb)
                    .collect();
                let Some(auto) = at.iter().find(|r| r.is_auto) else {
                    continue;
                };
                let best = |f: fn(&Stats) -> f64| {
                    at.iter()
                        .filter(|r| !r.is_auto)
                        .min_by(|a, b| f(&a.stats).total_cmp(&f(&b.stats)))
                };
                let (Some(bm), Some(bp)) = (best(|s| s.mean), best(|s| s.p99)) else {
                    continue;
                };
                let regret = |a: f64, b: f64| 100.0 * (a / b.min(a) - 1.0);
                println!(
                    "# {},{},{},{:.1},{}:{:.3},{:.1},{}:{:.3}",
                    taps,
                    cb,
                    auto.label,
                    regret(auto.stats.mean, bm.stats.mean),
                    bm.label,
                    bm.stats.mean,
                    regret(auto.stats.p99, bp.stats.p99),
                    bp.label,
                    bp.stats.p99
                );
            }
        }
    }
}

#[cfg(not(rtconv_no_fpu))]
fn main() {
    bench::main();
}

#[cfg(rtconv_no_fpu)]
fn main() {
    println!(
        "auto_selection_bench measures the f32 engines; the native domain of this build is fixed point"
    );
}
