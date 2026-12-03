// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! On-device verification of `rtconv-simd` on ESP32-C6 (pure Rust: esp-hal + esp-rtos/embassy).
//!
//! Prints a line-oriented report (`RTCONV|...`) on the USB-Serial-JTAG / UART console:
//!
//! 1. **Bit-exactness**: every scenario of `scenarios.rs` (auto Q1.31 and Q1.15 from a
//!    2,048-tap PCM32 WAV artifact, 255-tap Type I crossover folded/unfolded, 1,024 / 2,048-tap
//!    non-uniform Q1.31 vs Q1.15) hashes its output; the hash must equal the host value pinned
//!    by `tests/esp32c6_device_scenarios.rs`.
//! 2. **Timing**: worst and mean microseconds per 64-sample block (system timer), the cycle
//!    estimate at the configured CPU clock and the share of the 48 kHz block budget (1,333 µs).
//! 3. **Peak stack**: the real high-water mark of each processing call, measured by painting
//!    the free stack below the caller and scanning it after the call (interrupts masked).
//!
//! The report repeats every 10 s so a monitor attached late still sees it. No radio, no flash
//! writes, no heap.

#![no_std]
#![no_main]

mod cycles;
mod profile;
mod scenarios;
#[cfg(feature = "sweep")]
mod sweep;

use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use embassy_executor::Spawner;
use embassy_time::{Duration, Timer};
use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::time::Instant;
use esp_hal::timer::timg::TimerGroup;
use esp_println::println;
use rtconv_simd::auto::{AutoConvolver, AutoStereoConvolver, NATIVE_DOMAIN, NumericDomain};
use rtconv_simd::{
    FixedQ15NonUniformConvolver, FixedQ31DirectConfig, FixedQ31DirectConvolver, preset_esp32_c6_q15,
};
use scenarios::{
    BLOCK, Clock, EXPECTED, LONG_TAPS, MEDIUM_TAPS, Outcome, SCENARIOS, WS_I16_WORDS, WS_I32_WORDS,
    XOVER_TAPS, wav_bytes,
};
use static_cell::ConstStaticCell;

esp_bootloader_esp_idf::esp_app_desc!();

/// CPU clock used for the cycle estimates (`CpuClock::max()` = 160 MHz on ESP32-C6).
const CPU_MHZ: u64 = 160;
/// 64 samples at 48 kHz, in microseconds (×1000 for integer arithmetic).
const BLOCK_BUDGET_NS: u64 = BLOCK as u64 * 1_000_000_000 / 48_000;
/// Stack budget of the processing callbacks (the project invariant, not a silicon limit).
const STACK_BUDGET: usize = 512;

static WAV: ConstStaticCell<[u8; wav_bytes(LONG_TAPS)]> =
    ConstStaticCell::new([0; wav_bytes(LONG_TAPS)]);
/// Longest filter of the optional `sweep` feature (engine x taps cycle sweep, #24 / #30).
#[cfg(feature = "sweep")]
pub const SWEEP_MAX_TAPS: usize = 4096;
/// Words of the shared `i32` workspace: the scenarios' need, or the sweep's when that is larger.
const WS32_WORDS: usize = if cfg!(feature = "sweep") && WS_I32_WORDS < SWEEP_WORDS {
    SWEEP_WORDS
} else {
    WS_I32_WORDS
};
#[cfg(feature = "sweep")]
const SWEEP_WORDS: usize = rtconv_simd::auto::workspace_len_q31(SWEEP_MAX_TAPS);
#[cfg(not(feature = "sweep"))]
const SWEEP_WORDS: usize = 0;
static WS32: ConstStaticCell<[i32; WS32_WORDS]> = ConstStaticCell::new([0; WS32_WORDS]);
static WS16: ConstStaticCell<[i16; WS_I16_WORDS]> = ConstStaticCell::new([0; WS_I16_WORDS]);

/// Report run counter (the report repeats).
static RUNS: AtomicU32 = AtomicU32::new(0);

struct SysTimer;
impl Clock for SysTimer {
    fn now_us(&self) -> u64 {
        Instant::now().duration_since_epoch().as_micros()
    }
}

#[esp_rtos::main]
async fn main(_spawner: Spawner) {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    let timg0 = TimerGroup::new(p.TIMG0);
    esp_rtos::start(timg0.timer0, p.FROM_CPU_INTR0);

    let wav = WAV.take();
    let ws32 = WS32.take();
    let ws16 = WS16.take();

    // Give a freshly attached monitor time to open the port.
    Timer::after(Duration::from_secs(2)).await;
    let mut summary = Summary::default();
    run_all(wav, ws32, ws16, &mut summary);
    loop {
        summary.print();
        Timer::after(Duration::from_secs(10)).await;
    }
}

#[derive(Default)]
struct Summary {
    hashes_ok: u32,
    hashes_total: u32,
    stack_ok: u32,
    stack_total: u32,
    errors: u32,
}

impl Summary {
    fn print(&self) {
        let pass = self.errors == 0
            && self.hashes_ok == self.hashes_total
            && self.stack_ok == self.stack_total;
        println!(
            "RTCONV|SUMMARY|run={} hashes={}/{} stack<={}B:{}/{} errors={} RESULT={}",
            RUNS.load(Ordering::Relaxed),
            self.hashes_ok,
            self.hashes_total,
            STACK_BUDGET,
            self.stack_ok,
            self.stack_total,
            self.errors,
            if pass { "PASS" } else { "FAIL" }
        );
    }
}

fn run_all(wav: &mut [u8], ws32: &mut [i32], ws16: &mut [i16], summary: &mut Summary) {
    RUNS.fetch_add(1, Ordering::Relaxed);
    println!("RTCONV|BEGIN|rtconv-simd on-device verification (esp-hal + embassy)");
    println!(
        "RTCONV|INFO|cpu_mhz={CPU_MHZ} native_domain={} block={BLOCK} blocks={} budget_us={}.{:03}",
        domain_label(NATIVE_DOMAIN),
        scenarios::BLOCKS,
        BLOCK_BUDGET_NS / 1000,
        BLOCK_BUDGET_NS % 1000
    );
    println!(
        "RTCONV|INFO|static_bytes ws_i32={} ws_i16={} wav={}",
        4 * WS32_WORDS,
        2 * WS_I16_WORDS,
        wav_bytes(LONG_TAPS)
    );

    // 1 + 2: bit-exactness and timing.
    for (&s, &want) in SCENARIOS.iter().zip(&EXPECTED) {
        summary.hashes_total += 1;
        match scenarios::run(s, &SysTimer, wav, ws32, ws16) {
            Ok(o) => {
                let ok = o.hash == want && o.saturations == 0;
                summary.hashes_ok += ok as u32;
                report_timing(s.label(), &o, want, ok);
            }
            Err(e) => {
                summary.errors += 1;
                println!("RTCONV|SCENARIO|{}|error={e:?}", s.label());
            }
        }
    }

    // Measured CPU clock, cycle-accurate timing and per-stage profile (cycle counter).
    summary.errors += profile::run(wav, ws32, ws16);

    // 3: peak stack of each processing call (real high-water mark on the device).
    stack_reports(wav, ws32, ws16, summary);
    println!("RTCONV|END");
}

fn domain_label(d: NumericDomain) -> &'static str {
    match d {
        NumericDomain::Float32 => "f32",
        NumericDomain::FixedQ31 => "q31",
    }
}

fn report_timing(label: &str, o: &Outcome, want: u64, ok: bool) {
    let mean_ns = o.total_us * 1000 / scenarios::BLOCKS as u64;
    println!(
        "RTCONV|SCENARIO|{label}|hash=0x{:016x} expected=0x{want:016x} bit_exact={} \
         max_us={} mean_us={}.{:03} cycles_mean~{} load_mean={}.{}%",
        o.hash,
        if ok { "yes" } else { "NO" },
        o.max_us,
        mean_ns / 1000,
        mean_ns % 1000,
        mean_ns * CPU_MHZ / 1000,
        mean_ns * 100 / BLOCK_BUDGET_NS,
        (mean_ns * 1000 / BLOCK_BUDGET_NS) % 10
    );
}

/// Bytes painted below the measuring frame (well inside the main stack, which the linker
/// guarantees to be at least `ESP_HAL_CONFIG_ENSURE_MAIN_STACK_MINIMUM` = 32 KiB).
const PAINT_BYTES: usize = 8 * 1024;
const PAINT: u32 = 0x5AA5_C33C;

unsafe extern "C" {
    static _stack_end_cpu0: u32;
}

/// Peak stack, in bytes below this function's stack pointer, used while `f` runs.
///
/// Paints `PAINT_BYTES` of free stack below the current stack pointer, runs `f` with
/// interrupts masked (no trap frame can land in the painted region), and scans for the
/// deepest overwritten word. The result includes the call into `f` itself, so it is an upper
/// bound on what the measured processing call needs.
#[inline(never)]
fn peak_stack_bytes(f: &mut dyn FnMut()) -> Option<usize> {
    critical_section::with(|_| {
        let sp: usize;
        // SAFETY: copies the stack pointer register into a general register; no memory access.
        unsafe { core::arch::asm!("mv {0}, sp", out(reg) sp) };
        let bottom = (&raw const _stack_end_cpu0) as usize;
        let lo = sp.checked_sub(PAINT_BYTES)? & !3;
        if lo <= bottom + 256 {
            return None;
        }
        let mut a = lo;
        while a < sp {
            // SAFETY: `[lo, sp)` lies inside the main stack (checked against its linker-defined
            // bottom above) and below every live frame; interrupts are masked on this single
            // core, and this loop calls no function, so nothing else uses that memory.
            unsafe { core::ptr::write_volatile(a as *mut u32, PAINT) };
            a += 4;
        }
        f();
        let mut a = lo;
        // SAFETY: same region as above, read back after `f` returned.
        while a < sp && unsafe { core::ptr::read_volatile(a as *const u32) } == PAINT {
            a += 4;
        }
        Some(sp - a)
    })
}

/// Stack bytes of the measurement itself (frames of the measuring loop closure), measured with
/// an empty block of the same shape and subtracted from every path.
static STACK_BASELINE: AtomicUsize = AtomicUsize::new(0);

fn report_stack(summary: &mut Summary, label: &str, bytes: Option<(usize, usize)>, ok: bool) {
    summary.stack_total += 1;
    match bytes {
        Some((lo, hi)) if ok => {
            let base = STACK_BASELINE.load(Ordering::Relaxed);
            let net = hi.saturating_sub(base);
            let within = net <= STACK_BUDGET;
            summary.stack_ok += within as u32;
            println!(
                "RTCONV|STACK|{label}|peak_bytes={hi} min_bytes={lo} baseline={base} net_bytes={net} \
                 budget={STACK_BUDGET} within={}",
                if within { "yes" } else { "NO" }
            );
        }
        _ => {
            summary.errors += 1;
            println!("RTCONV|STACK|{label}|error (processing failed or stack region unavailable)");
        }
    }
}

/// Repetitions of every stack measurement (the report shows the spread).
const STACK_REPEATS: usize = 3;

/// Runs `BLOCKS` blocks of a processing call under [`peak_stack_bytes`], `STACK_REPEATS` times.
/// Returns the (min, max) peak over the repeats and whether every call succeeded.
fn measure_blocks(mut block: impl FnMut() -> bool) -> (Option<(usize, usize)>, bool) {
    let mut ok = true;
    let (mut lo, mut hi) = (usize::MAX, 0);
    for _ in 0..STACK_REPEATS {
        let peak = peak_stack_bytes(&mut || {
            for _ in 0..scenarios::BLOCKS {
                ok &= block();
            }
        });
        let Some(p) = peak else { return (None, ok) };
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (Some((lo, hi)), ok)
}

/// Empty processing call: a real (non-inlined) function, so the measuring closure has the same
/// shape as for the real paths and its frame is what the baseline measures.
#[inline(never)]
fn empty_call(x: &[i32], y: &mut [i32]) -> bool {
    core::hint::black_box(x.len() + y.len()) != 0
}

fn stack_reports(wav: &mut [u8], ws32: &mut [i32], ws16: &mut [i16], summary: &mut Summary) {
    let mut x32 = [0i32; BLOCK];
    let mut y32 = [0i32; BLOCK];
    let mut x16 = [0i16; BLOCK];
    let mut y16 = [0i16; BLOCK];
    x32[0] = 1 << 30;
    x16[0] = 1 << 14;

    let baseline = measure_blocks(|| empty_call(&x32, &mut y32))
        .0
        .map_or(0, |(_, hi)| hi);
    STACK_BASELINE.store(baseline, Ordering::Relaxed);
    println!(
        "RTCONV|STACK|baseline|peak_bytes={baseline} (empty call: the measurement's own frames)"
    );

    scenarios::write_rephase_wav(LONG_TAPS, wav);
    // Native Q1.31 path (FPU-less default): AutoConvolver::process_i32, 2,048 taps.
    if let Ok(mut c) = AutoConvolver::from_bytes(wav, 0, &mut *ws32) {
        let (b, ok) = measure_blocks(|| c.process_i32(&x32, &mut y32).is_ok());
        report_stack(summary, "auto_q31_process_i32_2048", b, ok);
        let (b, ok) = measure_blocks(|| c.process_i16(&x16, &mut y16).is_ok());
        report_stack(summary, "auto_q31_process_i16_2048", b, ok);
        let xf = [0.5f32; BLOCK];
        let mut yf = [0.0f32; BLOCK];
        let (b, ok) = measure_blocks(|| c.process_f32(&xf, &mut yf).is_ok());
        report_stack(summary, "auto_q31_process_f32_2048", b, ok);
    } else {
        report_stack(summary, "auto_q31_2048", None, false);
    }
    // Manual Q1.15 NUPC: FixedQ15NonUniformConvolver::process_block, 2,048 taps.
    if let Ok(plan) = preset_esp32_c6_q15(LONG_TAPS, BLOCK)
        && let Ok(mut c) = FixedQ15NonUniformConvolver::prepare_q31_with(
            LONG_TAPS,
            |k| scenarios::rephase_tap(LONG_TAPS, k),
            plan,
            None,
            &mut *ws16,
        )
    {
        let (b, ok) = measure_blocks(|| c.process_block(&x16, &mut y16).is_ok());
        report_stack(summary, "nupc_q15_process_block_2048", b, ok);
    } else {
        report_stack(summary, "nupc_q15_2048", None, false);
    }
    // 255-tap Type I crossover, folded.
    let cfg = FixedQ31DirectConfig {
        max_ir_len: XOVER_TAPS,
    };
    if let Ok(mut c) =
        FixedQ31DirectConvolver::prepare_with(XOVER_TAPS, scenarios::type1_tap, cfg, &mut *ws32)
    {
        let (b, ok) = measure_blocks(|| c.process_block(&x32, &mut y32).is_ok());
        report_stack(summary, "q31_direct_255_default", b, ok);
    } else {
        report_stack(summary, "q31_direct_255_default", None, false);
    }
    // Stereo I2S path: interleaved Q1.31 frames, 2 x 1,024 taps.
    scenarios::write_rephase_wav(MEDIUM_TAPS, &mut wav[..wav_bytes(MEDIUM_TAPS)]);
    if let Ok(mut st) = AutoStereoConvolver::from_bytes(&wav[..wav_bytes(MEDIUM_TAPS)], &mut *ws32)
    {
        let mut frames = [0i32; 2 * BLOCK];
        frames[0] = 1 << 30;
        frames[1] = 1 << 29;
        let (b, ok) = measure_blocks(|| st.process_interleaved_i32(&mut frames).is_ok());
        report_stack(summary, "auto_stereo_interleaved_i32_1024", b, ok);
    } else {
        report_stack(summary, "auto_stereo_interleaved_i32_1024", None, false);
    }
}
