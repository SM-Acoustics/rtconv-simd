// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Raw `#![no_std]` FFI to a vendored, pinned subset of
//! [espressif/esp-dsp](https://github.com/espressif/esp-dsp) v1.8.2 (`f32` radix-2/4 FFT and dot
//! product kernels).
//!
//! **Internal**: every function here is `unsafe` with strict preconditions (power-of-two/power-of-4
//! sizes, buffer lengths, and the upstream `+1` element over-read hazard in `dsps_dotprod_f32_arp4`
//! mitigated by `rtconv-kernels-esp-dsp`). Provenance: `docs/PROVENANCE.md`, `THIRD-PARTY-NOTICES.md`.
//!
//! Without `esp-dsp-ansi` or `esp-dsp-pie`, this crate is empty and compiles no C or assembly.

#![no_std]
#![deny(missing_docs)]

#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    dead_code,
    clippy::all,
    clippy::pedantic
)]
mod bindings {
    include!("bindings.rs");
}
#[cfg(any(feature = "esp-dsp-ansi", feature = "esp-dsp-pie"))]
pub use bindings::*;
