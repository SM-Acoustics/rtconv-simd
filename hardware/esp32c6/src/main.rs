// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone `#![no_std]` ESP32-C6 (`riscv32imac-unknown-none-elf`) synthetic DSP harness.
//!
//! - **Default (`auto-q31`)**: exercises `FixedQ31DirectConvolver`, `FixedQ31UniformConvolver`,
//!   and the zero-configuration `AutoConvolver` loading a raw `f32` `.bin` FIR artifact in its
//!   native Q1.31 domain (`FixedQ31HybridConvolver` at 300 taps, `process_i32`), with zero Q1.15
//!   and zero soft-float symbols linked (guarded in CI).
//! - **`manual-q15`** (`--no-default-features --features manual-q15`): exercises the opt-in
//!   manual Q1.15 engines (`FixedQ15DirectConvolver`, `FixedQ15UniformConvolver`,
//!   `FixedQ15NonUniformConvolver`) directly, with zero Q1.31 engine and zero soft-float symbols
//!   linked (guarded in CI).
//! - **`soft-float-baseline`**: adds the deliberate `f32` `DirectConvolver` comparison workload.
//! - **`q31-bench`**: adds `bench` with Q1.31 vs Q1.15 `mcycle` benchmarks.
//!
//! Flashing and physical cycle measurement (`DEVICE_VERIFIED`) require explicit owner
//! authorization and a connected ESP32-C6 board; do not flash automatically.

#![no_std]
#![no_main]

#[cfg(feature = "q31-bench")]
pub mod bench;

use core::panic::PanicInfo;
#[cfg(feature = "auto-q31")]
use rtconv_simd::auto::{
    AutoConvolver, AutoEngine, AutoWorkspace, HAS_HARDWARE_FPU, NATIVE_DOMAIN, NumericDomain,
    workspace_len,
};
#[cfg(feature = "soft-float-baseline")]
use rtconv_simd::{DirectConfig, DirectConvolver, SimdBackend};
#[cfg(feature = "manual-q15")]
use rtconv_simd::{
    FixedQ15DirectConfig, FixedQ15DirectConvolver, FixedQ15NonUniformConvolver,
    FixedQ15UniformConfig, FixedQ15UniformConvolver, preset_esp32_c6_q15,
};
#[cfg(feature = "auto-q31")]
use rtconv_simd::{
    FixedQ31DirectConfig, FixedQ31DirectConvolver, FixedQ31UniformConfig, FixedQ31UniformConvolver,
};

/// Taps of the embedded synthetic FIR artifact (past the direct engine in Q1.31: about 230
/// taps by the cost model of the C6).
#[cfg(any(feature = "auto-q31", feature = "manual-q15"))]
const FIR_TAPS: usize = 300;

// The default build must measure the Q1.31 auto path (the FPU-less default); a wrong domain
// fails the build instead of silently measuring another path.
#[cfg(feature = "auto-q31")]
const _: () = assert!(matches!(NATIVE_DOMAIN, NumericDomain::FixedQ31));

/// Raw little-endian `f32` mono FIR (rePhase `.bin` layout) built at compile time:
/// `h[0] = 0.5`, `h[200] = -0.25`, zeros elsewhere.
#[cfg(feature = "auto-q31")]
const FIR_BIN: [u8; FIR_TAPS * 4] = {
    let mut out = [0u8; FIR_TAPS * 4];
    let mut k = 0;
    while k < FIR_TAPS {
        let v: f32 = if k == 0 {
            0.5
        } else if k == 200 {
            -0.25
        } else {
            0.0
        };
        let b = v.to_le_bytes();
        out[4 * k] = b[0];
        out[4 * k + 1] = b[1];
        out[4 * k + 2] = b[2];
        out[4 * k + 3] = b[3];
        k += 1;
    }
    out
};

/// Result summary produced by a synthetic benchmark/validation pass on ESP32-C6.
#[derive(Clone, Copy, Debug)]
pub struct HarnessReport {
    /// Non-zero if all synthetic impulse checks matched expected taps.
    pub impulse_ok: bool,
    /// Saturation count observed in Direct FIR.
    pub direct_sats: u64,
    /// Saturation count observed in Uniform FDL.
    pub fdl_sats: u64,
    /// Total samples processed per engine.
    pub samples_processed: usize,
    /// `true` if the long-FIR workload (`AutoConvolver` Q1.31 in default builds, or manual
    /// `FixedQ15NonUniformConvolver` under `manual-q15`) reproduced the impulse response.
    pub auto_ok: bool,
}

/// Executes the synthetic DSP validation workload at 32-sample blocks (`48 kHz` nominal budget =
/// `666.67 us` / ~`106,667` cycles @ 160 MHz).
pub fn run_synthetic_suite() -> HarnessReport {
    let mut report = HarnessReport {
        impulse_ok: true,
        direct_sats: 0,
        fdl_sats: 0,
        samples_processed: 32,
        auto_ok: true,
    };

    #[cfg(feature = "auto-q31")]
    run_auto_q31_suite(
        &mut report.impulse_ok,
        &mut report.direct_sats,
        &mut report.fdl_sats,
        &mut report.auto_ok,
    );

    #[cfg(feature = "manual-q15")]
    run_manual_q15_suite(
        &mut report.impulse_ok,
        &mut report.direct_sats,
        &mut report.fdl_sats,
        &mut report.auto_ok,
    );

    #[cfg(feature = "soft-float-baseline")]
    soft_float_baseline(&mut report.impulse_ok);

    report
}

#[cfg(feature = "auto-q31")]
fn run_auto_q31_suite(
    impulse_ok: &mut bool,
    direct_sats: &mut u64,
    fdl_sats: &mut u64,
    auto_ok: &mut bool,
) {
    // 1. Q1.31 Direct FIR (64 taps, 32-sample block)
    let mut ir_q31 = [0i32; 64];
    ir_q31[0] = 1 << 30; // +0.5
    ir_q31[15] = -(1 << 29); // -0.25
    let mut in_q31 = [0i32; 32];
    in_q31[0] = 1 << 30; // +0.5
    let mut out_q31 = [0i32; 32];

    let qcfg = FixedQ31DirectConfig { max_ir_len: 64 };
    let mut qws = [0i32; 192];
    if let Ok(mut qconv) = FixedQ31DirectConvolver::prepare(&ir_q31, qcfg, &mut qws) {
        if qconv.process_block(&in_q31, &mut out_q31).is_ok() {
            if out_q31[0].abs_diff(1 << 29) > 1 || out_q31[15].abs_diff(-(1 << 28)) > 1 {
                *impulse_ok = false;
            }
        } else {
            *impulse_ok = false;
        }
        *direct_sats = qconv.saturation_count();
    } else {
        *impulse_ok = false;
    }

    // 2. Q1.31 BFP Partitioned FDL (B = 32 / N64, 64 taps = 2 partitions)
    let pcfg = FixedQ31UniformConfig {
        block_size: 32,
        max_ir_len: 64,
    };
    let mut pws = [0i32; 600];
    if let Ok(mut pconv) = FixedQ31UniformConvolver::prepare(&ir_q31, pcfg, &mut pws) {
        if pconv.process_block(&in_q31, &mut out_q31).is_ok() {
            if out_q31[0].abs_diff(1 << 29) > 4 || out_q31[15].abs_diff(-(1 << 28)) > 4 {
                *impulse_ok = false;
            }
        } else {
            *impulse_ok = false;
        }
        *fdl_sats = pconv.saturation_count();
    } else {
        *impulse_ok = false;
    }

    // 3. Zero-configuration AutoConvolver from the embedded raw f32 artifact, native Q1.31 domain.
    *auto_ok &= !HAS_HARDWARE_FPU;
    let mut ws = AutoWorkspace::<{ workspace_len(FIR_TAPS) }>::new();
    match AutoConvolver::from_bytes(&FIR_BIN, 0, ws.as_mut_slice()) {
        Ok(mut conv) => {
            *auto_ok &= conv.info().engine == AutoEngine::FixedQ31Hybrid { block_size: 32 };
            let mut x = [0i32; 32];
            let mut y = [0i32; 32];
            x[0] = 1 << 30;
            for block in 0..8 {
                if conv.process_i32(&x, &mut y).is_err() {
                    *auto_ok = false;
                }
                x[0] = 0;
                // Expected: y[0] = +0.25 and y[200] = -0.125 (within 1 LSB of Q1.31).
                if block == 0 && y[0].abs_diff(1 << 29) > 1 {
                    *auto_ok = false;
                }
                if block == 6 && y[200 - 192].abs_diff(-(1 << 28)) > 1 {
                    *auto_ok = false;
                }
            }
        }
        Err(_) => *auto_ok = false,
    }
}

#[cfg(feature = "manual-q15")]
fn run_manual_q15_suite(
    impulse_ok: &mut bool,
    direct_sats: &mut u64,
    fdl_sats: &mut u64,
    auto_ok: &mut bool,
) {
    // 1. Q1.15 Direct FIR (64 taps, 32-sample block)
    let mut ir_q15 = [0i16; 64];
    ir_q15[0] = 16384; // +0.5
    ir_q15[15] = -8192; // -0.25
    let mut in_q15 = [0i16; 32];
    in_q15[0] = 16384; // +0.5
    let mut out_q15 = [0i16; 32];

    let qcfg = FixedQ15DirectConfig { max_ir_len: 64 };
    let mut qws = [0i16; 128];
    if let Ok(mut qconv) = FixedQ15DirectConvolver::prepare(&ir_q15, qcfg, &mut qws) {
        if qconv.process_block(&in_q15, &mut out_q15).is_ok() {
            if (out_q15[0] - 8192).abs() > 1 || (out_q15[15] + 4096).abs() > 1 {
                *impulse_ok = false;
            }
        } else {
            *impulse_ok = false;
        }
        *direct_sats = qconv.saturation_count();
    } else {
        *impulse_ok = false;
    }

    // 2. Q1.15 BFP Partitioned FDL (B = 32 / N64, 64 taps = 2 partitions)
    let pcfg = FixedQ15UniformConfig {
        block_size: 32,
        max_ir_len: 64,
    };
    let mut pws = [0i16; 1024];
    if let Ok(mut pconv) = FixedQ15UniformConvolver::prepare(&ir_q15, pcfg, &mut pws) {
        if pconv.process_block(&in_q15, &mut out_q15).is_ok() {
            if (out_q15[0] - 8192).abs() > 8 || (out_q15[15] + 4096).abs() > 8 {
                *impulse_ok = false;
            }
        } else {
            *impulse_ok = false;
        }
        *fdl_sats = pconv.saturation_count();
    } else {
        *impulse_ok = false;
    }

    // 3. Manual Q1.15 Non-Uniform Partitioned Convolver (300 taps, 32-sample blocks)
    let mut long_ir = [0i16; FIR_TAPS];
    long_ir[0] = 16384;
    long_ir[200] = -8192;
    let mut nws = [0i16; 4096];
    if let Ok(plan) = preset_esp32_c6_q15(FIR_TAPS, 32) {
        if let Ok(mut nconv) = FixedQ15NonUniformConvolver::prepare(&long_ir, plan, &mut nws) {
            let mut x = [0i16; 32];
            let mut y = [0i16; 32];
            x[0] = 16384;
            for block in 0..8 {
                if nconv.process_block(&x, &mut y).is_err() {
                    *auto_ok = false;
                }
                x[0] = 0;
                if block == 0 && (y[0] - 8192).abs() > 2 {
                    *auto_ok = false;
                }
                if block == 6 && (y[200 - 192] + 4096).abs() > 2 {
                    *auto_ok = false;
                }
            }
        } else {
            *auto_ok = false;
        }
    } else {
        *auto_ok = false;
    }
}

/// Opt-in soft-float baseline: `f32` `DirectConvolver` (64 taps, 32-sample block).
#[cfg(feature = "soft-float-baseline")]
fn soft_float_baseline(impulse_ok: &mut bool) {
    let mut ir_f32 = [0.0f32; 64];
    ir_f32[0] = 0.5;
    ir_f32[15] = -0.25;
    let mut in_f32 = [0.0f32; 32];
    in_f32[0] = 0.5;
    let mut out_f32 = [0.0f32; 32];
    let dcfg = DirectConfig { max_ir_len: 64 };
    let mut dws = [0.0f32; 128];
    match DirectConvolver::prepare(&ir_f32, dcfg, &mut dws, SimdBackend::baseline()) {
        Ok(mut dconv) => {
            if dconv.process_block(&in_f32, &mut out_f32).is_err()
                || (out_f32[0] - 0.25).abs() > 1e-5
                || (out_f32[15] + 0.125).abs() > 1e-5
            {
                *impulse_ok = false;
            }
        }
        Err(_) => *impulse_ok = false,
    }
}

/// Bare-metal entry symbol for cross-compilation verification (`riscv32imac-unknown-none-elf`).
/// When integrating with `esp-hal` on physical hardware, call `run_synthetic_suite()` inside
/// `#[esp_hal::main]` and wrap each block with `mcycle` CSR reads.
#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let _report = core::hint::black_box(run_synthetic_suite());
    #[cfg(feature = "q31-bench")]
    let _bench = core::hint::black_box(bench::run_benchmarks());
    loop {
        core::hint::spin_loop();
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
