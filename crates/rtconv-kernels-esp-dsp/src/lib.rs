// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Safe, `#![no_std]`, zero-allocation wrapper over a vendored, pinned subset of
//! [espressif/esp-dsp](https://github.com/espressif/esp-dsp) v1.8.2 (`f32` FFT and dot product).
//!
//! - **ESP32-P4 (`feature = "esp-dsp-pie"`)**: calls the stateless `*_arp4.S` assembly kernels
//!   directly with `.rodata` twiddle tables (zero `malloc`, zero mutable global state). On
//!   ESP32-P4, 128-bit `xespv` SIMD is integer-only; these `f32` kernels accelerate via hardware
//!   zero-overhead loops (`xesploop` `esp.lp.setup`) and hand-scheduled RV32F pipelines.
//! - **Host / CI (`feature = "esp-dsp-ansi"`)**: calls the unpatched `*_ansi.c` reference kernels
//!   so FFI contracts, packing, scaling, and numerical accuracy are verified on x86-64 / ARM64
//!   without an ESP toolchain.
//! - **Without either feature**: zero `unsafe` (`#![forbid(unsafe_code)]`), no C compiled.

#![no_std]
#![cfg_attr(
    not(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie")),
    forbid(unsafe_code)
)]
#![deny(missing_docs)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/esp_dsp_tables.rs"));
}

#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
mod dotprod;
#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
mod fft;

#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
pub use dotprod::dotprod_f32;
#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
pub use fft::EspDspFft;

/// `true` when either `esp-dsp-ansi` or `esp-dsp-pie` compiled the vendored kernels.
pub const ESP_DSP_COMPILED: bool = cfg!(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"));

/// `true` when the ESP32-P4 `*_arp4.S` assembly kernels (`xesploop` + RV32F) are active.
pub const ESP_DSP_PIE_ACTIVE: bool = cfg!(feature = "esp-dsp-pie");
