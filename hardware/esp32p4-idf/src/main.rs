// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! On-device calibration of `rtconv-simd` on ESP32-P4 (Rust `std` on ESP-IDF through `esp-idf-sys`),
//! for issues #24 and #30. The board's chip is a revision v1.3: ESP-IDF builds for revisions below
//! 3.0 (`CONFIG_ESP32P4_SELECTS_REV_LESS_V3`) and from 3.0 on are mutually exclusive, and `esp-hal`
//! targets only the latter. The P4 has a hardware FPU, so `AutoConvolver` runs its native `f32` domain on the scalar
//! backend (no RVV / PIE SIMD is used by the crate).
//!
//! Prints a line-oriented report (`RTCONV|...`) on the console:
//!
//! 1. **Clock**: cycles of the CPU counter against 10 ms of the system timer.
//! 2. **Sweep** (`RTCONV|SWEEP|`): cycles per callback of the `f32` direct engine, the hybrid with
//!    tail spreading (`B = 32..=512`), the non-uniform engine on `preset_esp32_p4_f32`, and
//!    `AutoConvolver` told the callback length, for callbacks of 32, 64 and 128 samples. Same
//!    protocol as `hardware/esp32c6-embassy` (`sweep` feature): every engine runs the same noise
//!    for the same number of samples, the worst call includes the first, cold one.
//! 3. **Agreement** (`RTCONV|P4|agree`): the other engines against the direct one on the same noise
//!    (the floating-point results of different algorithms agree to rounding, they are not bit
//!    identical).
//! 4. **Subnormals** (`RTCONV|P4|subnormal`): the cost of a multiply-accumulate loop on normal and
//!    on subnormal operands (issue #24: RISC-V `F` performance on subnormals is implementation
//!    defined), and of the crate's direct engine on subnormal input (it flushes them).
//!
//! The report repeats every 10 s so a monitor attached late still sees it. No radio, no flash
//! writes; the engines run in buffers allocated once on the heap before measuring.

use std::hint::black_box;
use std::time::Duration;

use rtconv_simd::auto::{AutoConvolver, AutoHints, engine_len_f32_with};
use rtconv_simd::{
    ConvError, DirectConfig, DirectConvolver, HybridConfig, HybridConvolver, NonUniformConvolver,
    SimdBackend, SimdFixedFftBackend, preset_esp32_p4_f32,
};

/// Longest filter of the sweep.
const MAX_TAPS: usize = 8192;
/// Words of the shared engine workspace (the hybrid needs about `4.2 * taps`, the non-uniform
/// bound about `6 * taps`).
const WS_WORDS: usize = 64 * 1024;
/// Samples every engine processes per measurement (96 blocks of 64).
const SAMPLES: usize = 96 * 64;
/// Callback lengths of the sweep.
const LENS: [usize; 3] = [64, 32, 128];
/// Filter lengths at `L = 64` and at the other callback lengths.
const TAPS_64: [usize; 14] = [
    64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
];
const TAPS_OTHER: [usize; 7] = [128, 256, 512, 1024, 2048, 4096, 8192];


/// CPU cycle counter of the HP core: the standard RISC-V `cycle` CSR, as `rv_utils_get_cycle_count`
/// reads it on the P4 (this chip has no `SOC_CPU_HAS_CSR_PC`: the Espressif performance-counter
/// CSRs 0x7E0..0x7E2 of the ESP32-C6 do not exist here and trap). 32 bits are read: only differences
/// of nearby reads are used.
mod cycles {
    #[inline(always)]
    pub fn now() -> u32 {
        let c: u32;
        // SAFETY: reads the `cycle` CSR (read-only, as ESP-IDF does on this chip); no memory access.
        unsafe { core::arch::asm!("csrr {0}, cycle", out(reg) c, options(nomem, nostack)) };
        c
    }

    pub fn ensure_running() -> bool {
        now() != now()
    }
}

/// Interrupt-masked timing windows: the FreeRTOS tick and any other interrupt would otherwise land
/// inside a measured callback and show up in its worst case. Every window is one callback (at most
/// a few milliseconds, far below the 300 ms interrupt watchdog); interrupts are enabled again
/// before anything is printed.
mod irq {
    #[inline(always)]
    pub fn masked<R>(f: impl FnOnce() -> R) -> R {
        // SAFETY: FreeRTOS' interrupt-mask pair (`portSET_INTERRUPT_MASK_FROM_ISR`): raises the
        // interrupt threshold of this core to the maximum and restores the previous one; always
        // paired, nestable, and it needs no spinlock (the plain `vPortEnterCritical` aborts on a
        // multi-core target).
        let prev = unsafe { esp_idf_sys::xPortSetInterruptMaskFromISR() };
        let r = f();
        // SAFETY: restores the level returned above.
        unsafe { esp_idf_sys::vPortClearInterruptMaskFromISR(prev) };
        r
    }
}

fn sys_us() -> u64 {
    // SAFETY: reads the 64-bit microsecond system timer.
    unsafe { esp_idf_sys::esp_timer_get_time() as u64 }
}

/// xorshift32 noise in `[-0.5, 0.5)`.
struct Noise(u32);
impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.0 - 0.5
    }
}

/// Decaying broadband filter (`|h| < 0.01`, only `+ - * /`).
fn fill_ir(ir: &mut [f32]) {
    let mut n = Noise(0x1234_5678);
    for (k, h) in ir.iter_mut().enumerate() {
        *h = 0.02 * n.next() / (1.0 + k as f32 / 256.0);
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

/// Mean and worst cycles of `SAMPLES / l` calls of `f(x, y)` on `l`-sample noise blocks.
fn bench(
    l: usize,
    mut f: impl FnMut(&[f32], &mut [f32]) -> Result<(), ConvError>,
) -> Option<(u32, u32)> {
    let mut noise = Noise(0x0BAD_5EED);
    let (mut x, mut y) = ([0.0f32; 128], [0.0f32; 128]);
    let (mut max, mut total) = (0u32, 0u64);
    let calls = SAMPLES / l;
    for _ in 0..calls {
        for v in &mut x[..l] {
            *v = noise.next();
        }
        let (r, dt) = irq::masked(|| {
            let t0 = cycles::now();
            let r = f(&x[..l], &mut y[..l]);
            (r, cycles::now().wrapping_sub(t0))
        });
        r.ok()?;
        max = max.max(dt);
        total += u64::from(dt);
    }
    Some((max, (total / calls as u64) as u32))
}

fn line(engine: &str, taps: usize, l: usize, ws_words: usize, r: Option<(u32, u32)>) {
    match r {
        Some((max, mean)) => println!(
            "RTCONV|SWEEP|engine={engine} taps={taps} block={l} mean_cycles={mean} \
             max_cycles={max} ws_words={ws_words}"
        ),
        None => println!("RTCONV|SWEEP|engine={engine} taps={taps} block={l} error"),
    }
}

fn sweep_point(ir: &[f32], taps: usize, l: usize, ws: &mut [f32]) {
    // Let the idle task and the other IDF tasks run between points.
    std::thread::sleep(Duration::from_millis(20));
    let ir = &ir[..taps];
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);

    if taps <= 2048 {
        let cfg = DirectConfig { max_ir_len: taps };
        if let Ok(req) = DirectConvolver::memory_requirements(cfg) {
            let r = DirectConvolver::prepare(ir, cfg, &mut ws[..req.total_f32], backend)
                .ok()
                .and_then(|mut c| bench(l, |x, y| c.process_block(x, y)));
            line("direct", taps, l, req.total_f32, r);
        }
    }
    for b in [32usize, 64, 128, 256, 512] {
        if taps <= b {
            continue;
        }
        let cfg = HybridConfig {
            head_len: b,
            tail_block_size: b,
            max_ir_len: taps,
        };
        let Ok(req) = HybridConvolver::memory_requirements(cfg, &fft) else {
            continue;
        };
        if req.total_f32 > ws.len() {
            continue;
        }
        let r = HybridConvolver::prepare_with_tail_spreading(
            ir,
            cfg,
            &mut ws[..req.total_f32],
            backend,
            fft,
            true,
        )
        .ok()
        .and_then(|mut c| bench(l, |x, y| c.process_block(x, y)));
        line(&format!("hybrid_{b}"), taps, l, req.total_f32, r);
    }
    if taps > 160
        && let Ok(plan) = preset_esp32_p4_f32(taps, l)
        && let Ok(req) = NonUniformConvolver::memory_requirements(&plan, &fft)
        && req.total_f32 <= ws.len()
    {
        let r = NonUniformConvolver::prepare(ir, plan, &mut ws[..req.total_f32], backend, fft)
            .ok()
            .and_then(|mut c| bench(l, |x, y| c.process_block(x, y)));
        line("nupc_preset", taps, l, req.total_f32, r);
    }
    // `AutoConvolver`, told the callback length of the row.
    let hints = AutoHints::DEFAULT.with_callback_len(l);
    let need = engine_len_f32_with(taps, &hints);
    if need <= ws.len() {
        match AutoConvolver::prepare_f32_with(ir, &mut ws[..need], &hints) {
            Ok(mut c) => {
                let engine = c.info().engine;
                let m = bench(l, |x, y| c.process_f32(x, y));
                println!("RTCONV|SWEEP|auto_engine taps={taps} block={l} selected={engine:?}");
                line("auto", taps, l, need, m);
            }
            Err(e) => println!("RTCONV|SWEEP|engine=auto taps={taps} block={l} error={e:?}"),
        }
    }
}

fn sweep(ir: &[f32], ws: &mut [f32]) {
    println!("RTCONV|SWEEP|begin lens={} samples={SAMPLES}", LENS.len());
    for l in LENS {
        let taps_list: &[usize] = if l == 64 { &TAPS_64 } else { &TAPS_OTHER };
        for &taps in taps_list {
            sweep_point(ir, taps, l, ws);
        }
    }
    println!("RTCONV|SWEEP|end");
}

/// The other engines against the direct one on the same noise (2,048 taps, 64-sample blocks).
fn agreement(ir: &[f32], ws: &mut [f32], out_ref: &mut [f32], out_test: &mut [f32]) -> u32 {
    let (taps, l) = (2048usize, 64usize);
    let ir = &ir[..taps];
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);
    let run = |f: &mut dyn FnMut(&[f32], &mut [f32]) -> Result<(), ConvError>,
               out: &mut [f32]|
     -> bool {
        let mut noise = Noise(0xA6EE_0001);
        let mut x = [0.0f32; 64];
        for blk in out.chunks_mut(l) {
            for v in &mut x {
                *v = noise.next();
            }
            if f(&x, blk).is_err() {
                return false;
            }
        }
        true
    };
    let cfg = DirectConfig { max_ir_len: taps };
    let Ok(dreq) = DirectConvolver::memory_requirements(cfg) else {
        return 1;
    };
    let Ok(mut d) = DirectConvolver::prepare(ir, cfg, &mut ws[..dreq.total_f32], backend) else {
        return 1;
    };
    if !run(&mut |x, y| d.process_block(x, y), out_ref) {
        return 1;
    }
    let peak = out_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut failures = 0;
    let mut report = |name: &str, ok: bool, out: &[f32]| {
        let diff = out_ref
            .iter()
            .zip(out)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let ppb = (diff * 1.0e9) as u32;
        let rel_ppm = (diff / peak * 1.0e6) as u32;
        let pass = ok && rel_ppm < 100;
        failures += u32::from(!pass);
        println!(
            "RTCONV|P4|agree engine={name} taps={taps} max_abs_diff_e9={ppb} \
             rel_to_peak_ppm={rel_ppm} within={}",
            if pass { "yes" } else { "NO" }
        );
    };
    let hcfg = HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: taps,
    };
    if let Ok(req) = HybridConvolver::memory_requirements(hcfg, &fft)
        && let Ok(mut c) = HybridConvolver::prepare_with_tail_spreading(
            ir,
            hcfg,
            &mut ws[..req.total_f32],
            backend,
            fft,
            true,
        )
    {
        let ok = run(&mut |x, y| c.process_block(x, y), out_test);
        report("hybrid_64_spread", ok, out_test);
    }
    if let Ok(plan) = preset_esp32_p4_f32(taps, l)
        && let Ok(req) = NonUniformConvolver::memory_requirements(&plan, &fft)
        && let Ok(mut c) =
            NonUniformConvolver::prepare(ir, plan, &mut ws[..req.total_f32], backend, fft)
    {
        let ok = run(&mut |x, y| c.process_block(x, y), out_test);
        report("nupc_preset", ok, out_test);
    }
    let hints = AutoHints::DEFAULT;
    let need = engine_len_f32_with(taps, &hints);
    if let Ok(mut c) = AutoConvolver::prepare_f32_with(ir, &mut ws[..need], &hints) {
        let ok = run(&mut |x, y| c.process_f32(x, y), out_test);
        report("auto", ok, out_test);
    }
    failures
}

/// Cycles of a multiply-accumulate loop on normal and on subnormal operands, and of the crate's
/// direct engine fed subnormal input.
fn subnormal(ws: &mut [f32]) {
    const N: usize = 1024;
    const REPS: usize = 64;
    let mut x = [0.0f32; N];
    let mut h = [0.0f32; N];
    for (i, v) in h.iter_mut().enumerate() {
        *v = 0.25 + (i % 7) as f32 * 0.01;
    }
    let mut run = |label: &str, fill: f32| {
        for v in &mut x {
            *v = fill;
        }
        let (acc, dt) = irq::masked(|| {
            let t0 = cycles::now();
            let mut acc = 0.0f32;
            for _ in 0..REPS {
                for i in 0..N {
                    acc += black_box(x[i]) * black_box(h[i]);
                }
            }
            (acc, cycles::now().wrapping_sub(t0))
        });
        black_box(acc);
        println!(
            "RTCONV|P4|subnormal loop={label} macs={} cycles={dt} cycles_per_mac_x100={}",
            N * REPS,
            u64::from(dt) * 100 / (N * REPS) as u64
        );
    };
    run("normal", 0.5);
    run("subnormal", 1.0e-40);
    run("zero", 0.0);
    // The crate's direct engine flushes subnormals: its cost must not depend on them.
    let backend = SimdBackend::detect_or_baseline();
    let mut ir = [0.0f32; 255];
    fill_ir(&mut ir);
    let cfg = DirectConfig { max_ir_len: 255 };
    for (label, fill) in [("direct_normal", 0.3f32), ("direct_subnormal", 1.0e-40)] {
        let r = DirectConvolver::prepare(&ir, cfg, &mut ws[..510], backend)
            .ok()
            .and_then(|mut c| {
                let xs = [fill; 64];
                let mut ys = [0.0f32; 64];
                let (mut max, mut total) = (0u32, 0u64);
                for _ in 0..96 {
                    let (r, dt) = irq::masked(|| {
                        let t0 = cycles::now();
                        let r = c.process_block(&xs, &mut ys);
                        (r, cycles::now().wrapping_sub(t0))
                    });
                    r.ok()?;
                    max = max.max(dt);
                    total += u64::from(dt);
                }
                Some((max, (total / 96) as u32))
            });
        match r {
            Some((max, mean)) => println!(
                "RTCONV|P4|subnormal engine={label} taps=255 block=64 mean_cycles={mean} \
                 max_cycles={max}"
            ),
            None => println!("RTCONV|P4|subnormal engine={label} error"),
        }
    }
}

fn main() {
    esp_idf_sys::link_patches();
    let ir = &mut *Box::leak(vec![0.0f32; MAX_TAPS].into_boxed_slice());
    let ws = &mut *Box::leak(vec![0.0f32; WS_WORDS].into_boxed_slice());
    let out_ref = &mut *Box::leak(vec![0.0f32; SAMPLES].into_boxed_slice());
    let out_test = &mut *Box::leak(vec![0.0f32; SAMPLES].into_boxed_slice());
    fill_ir(ir);

    // Give a freshly attached monitor time to open the port.
    std::thread::sleep(Duration::from_secs(2));
    let mut runs = 0u32;
    loop {
        runs += 1;
        println!("RTCONV|BEGIN|rtconv-simd on-device calibration (ESP32-P4 v1.3, ESP-IDF)");
        println!(
            "RTCONV|INFO|domain=f32 backend={} max_taps={MAX_TAPS} ws_words={WS_WORDS}",
            SimdBackend::detect_or_baseline().name()
        );
        let mut errors = 0u32;
        match clock_check() {
            Some(khz) => println!("RTCONV|CLOCK|measured_khz={khz}"),
            None => errors += 1,
        }
        if runs == 1 {
            sweep(ir, ws);
            errors += agreement(ir, ws, out_ref, out_test);
            subnormal(ws);
        }
        println!("RTCONV|END");
        println!(
            "RTCONV|SUMMARY|run={runs} errors={errors} RESULT={}",
            if errors == 0 { "PASS" } else { "FAIL" }
        );
        std::thread::sleep(Duration::from_secs(10));
    }
}
