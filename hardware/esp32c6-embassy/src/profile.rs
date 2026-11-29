// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! CPU-clock check, cycle-accurate timing and per-stage profiling (`RTCONV|CLOCK|`, `CYCLES`,
//! `PLAN`, `STAGE` lines).
//!
//! Everything is measured with the cycle counter of [`crate::cycles`], so no CPU frequency is
//! assumed: the clock is first measured against the 16 MHz system timer. Stage costs come from
//! public engines used as isolated stages (the Q1.31 FFT and CMAC kernels are crate-private):
//! `FixedQ31DirectConvolver` for the direct head and `FixedQ31UniformConvolver` for the
//! FDL with a varying block size `B` and partition count `P`, so the per-call cost splits into
//! a fixed part (FFT + IFFT + overlap-save copies) and a part per partition (CMAC).

use core::cell::Cell;

use esp_hal::time::Instant;
use esp_println::println;
use rtconv_simd::{
    ConvError, FixedQ31ApproxDirectConfig, FixedQ31ApproxDirectConvolver, FixedQ31DirectConfig,
    FixedQ31DirectConvolver, FixedQ31UniformConfig, FixedQ31UniformConvolver,
    preset_esp32_c6_q15,
};

use crate::cycles;
use crate::scenarios::{self, BLOCK, BLOCKS, Clock, EXPECTED, LONG_TAPS, MEDIUM_TAPS, Noise};

/// Repetitions of every scenario (spread between runs is part of the report).
const TIMING_RUNS: usize = 3;

fn sys_us() -> u64 {
    Instant::now().duration_since_epoch().as_micros()
}

/// Clock whose "microseconds" are CPU cycles, widened to 64 bits: `scenarios::run` only
/// subtracts and sums the values, so its `max_us` / `total_us` come back in cycles.
struct CycleClock {
    last: Cell<u32>,
    wraps: Cell<u32>,
}

impl CycleClock {
    fn new() -> Self {
        Self {
            last: Cell::new(cycles::now()),
            wraps: Cell::new(0),
        }
    }
}

impl Clock for CycleClock {
    fn now_us(&self) -> u64 {
        let c = cycles::now();
        if c < self.last.get() {
            self.wraps.set(self.wraps.get() + 1);
        }
        self.last.set(c);
        (u64::from(self.wraps.get()) << 32) | u64::from(c)
    }
}

/// Counts cycles over 10 ms of the system timer, three times; returns the median in kHz.
fn clock_check() -> Option<u64> {
    if !cycles::ensure_running() {
        println!("RTCONV|CLOCK|counter=not_running");
        return None;
    }
    let mut khz = [0u64; 3];
    for (i, k) in khz.iter_mut().enumerate() {
        let t0 = sys_us();
        let c0 = cycles::now();
        while sys_us() - t0 < 10_000 {}
        let c1 = cycles::now();
        let us = sys_us() - t0;
        let cyc = c1.wrapping_sub(c0);
        *k = u64::from(cyc) * 1000 / us;
        println!("RTCONV|CLOCK|run={} cycles={cyc} us={us} khz={}", i + 1, *k);
    }
    khz.sort_unstable();
    Some(khz[1])
}

/// Mean and worst cycles of `calls` calls of `f(x, y)` on `b`-sample noise blocks.
pub(crate) fn bench(
    b: usize,
    calls: usize,
    mut f: impl FnMut(&[i32], &mut [i32]) -> Result<(), ConvError>,
) -> Option<(u32, u32)> {
    let mut noise = Noise::new(0x0BAD_5EED);
    let (mut x, mut y) = ([0i32; 256], [0i32; 256]);
    let (mut max, mut total) = (0u32, 0u64);
    for _ in 0..calls {
        for v in &mut x[..b] {
            *v = noise.next_q31();
        }
        let t0 = cycles::now();
        f(&x[..b], &mut y[..b]).ok()?;
        let dt = cycles::now().wrapping_sub(t0);
        max = max.max(dt);
        total += u64::from(dt);
    }
    Some((max, (total / calls as u64) as u32))
}

fn direct_line(kind: &str, taps: usize, r: Option<(u32, u32)>) {
    match r {
        Some((max, mean)) => println!(
            "RTCONV|STAGE|direct_{kind}|taps={taps} block={BLOCK} mean_cycles={mean} \
             max_cycles={max} mcycles_per_tap_sample={}",
            u64::from(mean) * 1000 / (BLOCK * taps) as u64
        ),
        None => println!("RTCONV|STAGE|direct_{kind}|taps={taps} error"),
    }
}

/// Direct head: cycles per block for several lengths, folded and unfolded (Type I filter).
fn direct_stage(ws32: &mut [i32]) {
    for taps in [33usize, 65, 129, 255] {
        let cfg = FixedQ31DirectConfig { max_ir_len: taps };
        let (ir, ws) = ws32.split_at_mut(taps);
        for (k, h) in ir.iter_mut().enumerate() {
            *h = ((k.min(taps - 1 - k) as i32) + 1) << 17;
        }
        let folded = FixedQ31DirectConvolver::prepare_folded(ir, cfg, &mut *ws)
            .ok()
            .and_then(|mut c| bench(BLOCK, BLOCKS, |x, y| c.process_block(x, y)));
        direct_line("folded", taps, folded);
        let unfolded = FixedQ31DirectConvolver::prepare_unfolded(ir, cfg, ws)
            .ok()
            .and_then(|mut c| bench(BLOCK, BLOCKS, |x, y| c.process_block(x, y)));
        direct_line("unfolded", taps, unfolded);
    }
    // The production path (`prepare_with`, as `AutoConvolver` calls it): which kernel it picks.
    let cfg = FixedQ31DirectConfig { max_ir_len: 255 };
    let tap = |k: usize| ((k.min(254 - k) as i32) + 1) << 17;
    let default = FixedQ31DirectConvolver::prepare_with(255, tap, cfg, ws32)
        .ok()
        .and_then(|mut c| {
            let sym = c.capabilities().symmetry;
            bench(BLOCK, BLOCKS, |x, y| c.process_block(x, y)).map(|r| (r, sym))
        });
    match default {
        Some(((max, mean), sym)) => println!(
            "RTCONV|STAGE|direct_default|taps=255 symmetry={sym:?} mean_cycles={mean} max_cycles={max}"
        ),
        None => println!("RTCONV|STAGE|direct_default|taps=255 error"),
    }
}

/// The opt-in approximate engine: pinned hash, cycles over `TIMING_RUNS` runs and its error
/// against the exact engine measured on the device. Returns the number of failed checks.
fn approx_stage(ws32: &mut [i32]) -> u32 {
    let mut failures = 0;
    for run in 1..=TIMING_RUNS {
        let clk = CycleClock::new();
        match scenarios::run_approx(&clk, ws32) {
            Ok(o) => {
                let same = o.hash == scenarios::EXPECTED_APPROX && o.saturations == 0;
                failures += u32::from(!same);
                println!(
                    "RTCONV|APPROX|run={run} hash_equals_host={} max_cycles={} mean_cycles={}",
                    if same { "yes" } else { "NO" },
                    o.max_us,
                    o.total_us / BLOCKS as u64
                );
            }
            Err(e) => {
                failures += 1;
                println!("RTCONV|APPROX|run={run} error={e:?}");
            }
        }
    }
    failures + approx_error(ws32)
}

/// Error of the approximate engine against the exact one on the same noise (device-side).
fn approx_error(ws32: &mut [i32]) -> u32 {
    let (ir, rest) = ws32.split_at_mut(scenarios::XOVER_TAPS);
    for (k, h) in ir.iter_mut().enumerate() {
        *h = scenarios::type1_tap(k);
    }
    let ir: &[i32] = ir;
    let (we, wa) = rest.split_at_mut(3 * scenarios::XOVER_TAPS);
    let exact_cfg = FixedQ31DirectConfig {
        max_ir_len: scenarios::XOVER_TAPS,
    };
    let approx_cfg = FixedQ31ApproxDirectConfig {
        max_ir_len: scenarios::XOVER_TAPS,
    };
    let (Ok(mut ex), Ok(mut ap)) = (
        FixedQ31DirectConvolver::prepare_unfolded(ir, exact_cfg, we),
        FixedQ31ApproxDirectConvolver::prepare(ir, approx_cfg, wa),
    ) else {
        println!("RTCONV|APPROX|error vs exact: prepare failed");
        return 1;
    };
    let bound = ap.capabilities().error_bound_lsb as i64;
    let mut noise = Noise::new(0x0A99_0001);
    let (mut x, mut ye, mut ya) = ([0i32; BLOCK], [0i32; BLOCK], [0i32; BLOCK]);
    let (mut max, mut sum, mut n) = (0i64, 0i64, 0i64);
    for _ in 0..BLOCKS {
        for v in &mut x {
            *v = noise.next_q31();
        }
        if ex.process_block(&x, &mut ye).is_err() || ap.process_block(&x, &mut ya).is_err() {
            println!("RTCONV|APPROX|error vs exact: processing failed");
            return 1;
        }
        for (&a, &e) in ya.iter().zip(&ye) {
            let d = i64::from(a) - i64::from(e);
            max = max.max(d.abs());
            sum += d;
            n += 1;
        }
    }
    let ok = max <= bound && ap.saturation_count() == 0;
    println!(
        "RTCONV|APPROX|error vs exact: max_lsb={max} mean_lsb_x100={} bound_lsb={bound} samples={n} within={}",
        sum * 100 / n,
        if ok { "yes" } else { "NO" }
    );
    u32::from(!ok)
}

/// Production dispatch: with `approx-q31-direct`, `AutoConvolver` on a 255-tap Type I WAV artifact
/// must run the approximate engine and reproduce its pinned hash. Returns the failed checks.
#[cfg(feature = "approx-q31-direct")]
fn auto_approx_stage(wav: &mut [u8], ws32: &mut [i32]) -> u32 {
    let mut failures = 0;
    for run in 1..=TIMING_RUNS {
        let clk = CycleClock::new();
        match scenarios::run_auto_approx(&clk, wav, ws32) {
            Ok(o) => {
                let same = o.hash == scenarios::EXPECTED_APPROX && o.saturations == 0;
                failures += u32::from(!same);
                println!(
                    "RTCONV|AUTOAPPROX|run={run} engine=FixedQ31ApproxDirect hash_equals_host={} \
                     max_cycles={} mean_cycles={}",
                    if same { "yes" } else { "NO" },
                    o.max_us,
                    o.total_us / BLOCKS as u64
                );
            }
            Err(e) => {
                failures += 1;
                println!("RTCONV|AUTOAPPROX|run={run} error={e:?}");
            }
        }
    }
    failures
}

/// Cost of the approximate engine per length, comparable with `direct_stage`.
fn approx_direct_stage(ws32: &mut [i32]) {
    for taps in [33usize, 65, 129, 255] {
        let (ir, ws) = ws32.split_at_mut(taps);
        for (k, h) in ir.iter_mut().enumerate() {
            *h = ((k.min(taps - 1 - k) as i32) + 1) << 17;
        }
        let cfg = FixedQ31ApproxDirectConfig { max_ir_len: taps };
        let r = FixedQ31ApproxDirectConvolver::prepare(ir, cfg, ws)
            .ok()
            .and_then(|mut c| bench(BLOCK, BLOCKS, |x, y| c.process_block(x, y)));
        direct_line("approx", taps, r);
    }
}

/// Uniform FDL: cycles per `process_block(B)` for several `(B, P)`.
fn fdl_stage(ws32: &mut [i32]) {
    const CASES: [(usize, usize); 14] = [
        (32, 1),
        (32, 2),
        (32, 5),
        (32, 10),
        (32, 20),
        (32, 30),
        (64, 1),
        (64, 5),
        (64, 10),
        (128, 1),
        (128, 5),
        (256, 1),
        (256, 4),
        (256, 7),
    ];
    for (b, p) in CASES {
        let len = b * p;
        let cfg = FixedQ31UniformConfig {
            block_size: b,
            max_ir_len: len,
        };
        let calls = BLOCKS * BLOCK / b;
        let r = FixedQ31UniformConvolver::prepare_with(
            len,
            |k| scenarios::rephase_tap(len, k),
            cfg,
            &mut *ws32,
        )
        .ok()
        .and_then(|mut c| bench(b, calls, |x, y| c.process_block(x, y)));
        match r {
            Some((max, mean)) => println!(
                "RTCONV|STAGE|fdl|B={b} N={} P={p} calls={calls} mean_cycles_call={mean} \
                 max_cycles_call={max} mean_cycles_64={}",
                2 * b,
                u64::from(mean) * BLOCK as u64 / b as u64
            ),
            None => println!("RTCONV|STAGE|fdl|B={b} P={p} error"),
        }
    }
}

/// The stage composition chosen by the planner for the two IR lengths of the scenarios.
fn plan_lines() {
    for len in [MEDIUM_TAPS, LONG_TAPS] {
        let Ok(plan) = preset_esp32_c6_q15(len, BLOCK) else {
            println!("RTCONV|PLAN|len={len} error");
            continue;
        };
        println!(
            "RTCONV|PLAN|len={len} direct_sample_ops={} est_worst_ops_callback={}",
            plan.direct_sample_ops(),
            plan.estimated_worst_ops_per_callback()
        );
        for (i, s) in plan.stages().iter().enumerate() {
            println!(
                "RTCONV|PLAN|len={len} stage={i} kind={:?} ir_offset={} ir_len={} block={} \
                 fft={} partitions={} spread_steps={}",
                s.kind,
                s.ir_offset,
                s.ir_len,
                s.block_size,
                s.fft_size,
                s.num_partitions,
                s.spread_steps
            );
        }
    }
}

/// Runs the whole profile; the shared workspaces are reused as scratch. Returns the number of
/// failed checks (counted as errors in the summary).
pub fn run(wav: &mut [u8], ws32: &mut [i32], ws16: &mut [i16]) -> u32 {
    println!(
        "RTCONV|INFO|features approx_q31_direct={}",
        if cfg!(feature = "approx-q31-direct") {
            "on"
        } else {
            "off"
        }
    );
    let khz = clock_check();
    if let Some(khz) = khz {
        println!(
            "RTCONV|CLOCK|measured_khz={khz} configured_khz={} budget_cycles={}",
            crate::CPU_MHZ * 1000,
            crate::BLOCK_BUDGET_NS * khz / 1_000_000
        );
    } else {
        return 1;
    }
    for (&s, &want) in scenarios::SCENARIOS.iter().zip(&EXPECTED) {
        for run in 1..=TIMING_RUNS {
            let clk = CycleClock::new();
            match scenarios::run(s, &clk, wav, ws32, ws16) {
                Ok(o) => println!(
                    "RTCONV|CYCLES|{}|run={run} bit_exact={} max_cycles={} mean_cycles={}",
                    s.label(),
                    if o.hash == want && o.saturations == 0 {
                        "yes"
                    } else {
                        "NO"
                    },
                    o.max_us,
                    o.total_us / BLOCKS as u64
                ),
                Err(e) => println!("RTCONV|CYCLES|{}|run={run} error={e:?}", s.label()),
            }
        }
    }
    plan_lines();
    direct_stage(ws32);
    let failures = approx_stage(ws32);
    #[cfg(feature = "approx-q31-direct")]
    let failures = failures + auto_approx_stage(wav, ws32);
    approx_direct_stage(ws32);
    fdl_stage(ws32);
    #[cfg(feature = "sweep")]
    crate::sweep::run(wav, ws32);
    failures
}
