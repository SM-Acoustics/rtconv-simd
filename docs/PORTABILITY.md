<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Portability Matrix (`docs/PORTABILITY.md`)

Compilation, MSRV, cross-compilation, host testing, and hardware execution are tracked separately per `SM-ENG-004` (*Proposed v1*). Conditional `#[cfg]` code is never reported as verified target support.

| Platform / Target Triple | Compile (`--no-default-features` & `--all-features`) | Link / Test | Hardware Execution | SIMD / Numeric Path |
| :--- | :--- | :--- | :--- | :--- |
| Windows x86-64 GNU (`x86_64-pc-windows-gnu`) | `PROVEN` (`MSRV_VERIFIED` `1.89.0` + `1.100.0`) | `HOST_TESTED` | `HOST_TESTED` (Ryzen 3 PRO 2300U; sections 1-9 of `BENCHMARKS.md`) | SSE2, SSE4.2, AVX2+FMA + Q1.15/BFP |
| Windows x86-64 MSVC (`x86_64-pc-windows-msvc`) | `CI_VERIFIED` (`ci.yml`, `windows-latest`) | `CI_VERIFIED` (incl. `no_alloc_rt`) | `CI_HOST_ONLY` | SSE2, SSE4.2, AVX2+FMA + Q1.15/BFP |
| Linux x86-64 (`x86_64-unknown-linux-gnu`) | `CI_VERIFIED` (`stable` + MSRV `1.89.0`, `ubuntu-latest`) | `CI_VERIFIED` (incl. `no_alloc_rt`) | `CI_HOST_ONLY`; `HOST_ONLY` cost-model calibration and exchange cost on the Ryzen 3 PRO 2300U under WSL2 (`docs/measurements/`, `BENCHMARKS.md` sections 10-11) | SSE2, SSE4.2, AVX2+FMA + Q1.15/BFP |
| macOS Apple Silicon (`aarch64-apple-darwin`) | `CI_VERIFIED` (`ci.yml`, `macos-latest`) | `CI_VERIFIED` (incl. standalone `no_alloc_rt`) | `CI_HOST_ONLY` | NEON via `fearless_simd` + Q1.15/BFP |
| ARM64 bare-metal (`aarch64-unknown-none`) | `CROSS_COMPILE_VERIFIED` (`embedded.yml`) | `OPEN` | `OPEN` (`DEVICE_VERIFIED: NO`) | NEON via `fearless_simd` |
| WebAssembly (`wasm32-unknown-unknown`) | `CROSS_COMPILE_VERIFIED` (`embedded.yml`) | `OPEN` | `OPEN` (`DEVICE_VERIFIED: NO`) | SIMD128 (`-C target-feature=+simd128`) or fallback |
| Cortex-M4F/M7F (`thumbv7em-none-eabihf`) | `CROSS_COMPILE_VERIFIED` (`embedded.yml`) | `OPEN` | `OPEN` (`DEVICE_VERIFIED: NO`) | Scalar fallback / Q1.15/BFP |
| RISC-V / ESP32-C6 (`riscv32imac-unknown-none-elf`) | `CROSS_COMPILE_VERIFIED` (`embedded.yml`: core, default `auto`, `fixed-nonuniform`, `-D warnings`; `hardware/esp32c6/` harness and `hardware/esp32c6-embassy/` firmware, size guards) | host mirror (`tests/auto_convolver.rs::esp32c6_harness_scenario_on_host`); 8/8 scenarios bit-exact on silicon | `DEVICE_VERIFIED` for **one board** (esp-hal + Embassy, 160 MHz, cycle counter): numerics, Q1.31 cycle sweeps (runs 5-8), stack high-water marks; real-time at 48 kHz with 64-sample callbacks holds up to about 600 taps and fails at 2,048 (`BENCHMARKS.md` section 10, `docs/ESP32C6-DEVICE-RUN-2.md`); the Q1.15 engines were not swept again | `auto` → Q1.31/BFP (Q1.15 only with `native-q15`); explicit scalar fallback for `f32` engines |
| RISC-V / ESP32-P4 (`riscv32imafc-unknown-none-elf`) | `CROSS_COMPILE_VERIFIED` (`embedded.yml`: core, default `auto`, `fixed-nonuniform`, `-D warnings`) | `hardware/esp32p4-idf` (Rust `std` on ESP-IDF v6.1, built locally: it needs an ESP-IDF installation; not built by CI) | `DEVICE_VERIFIED` for **one chip, revision v1.3 at 360 MHz** (Waveshare ESP32-P4-WIFI6-POE-ETH; `cycle` CSR, interrupts masked around each timed callback): numerics (0 ppm of the peak), cycle sweep, subnormal cost; a revision 3.0 chip (400 MHz) is another part and is not measured; `esp-hal` does not support revision 1.x | `auto` → `f32` (hardware single-precision FPU, scalar; PIE SIMD unused) |
| Cortex-M0/M0+ (`thumbv6m-none-eabi`) | `CROSS_COMPILE_VERIFIED` (`embedded.yml`) | `OPEN` | `OPEN`; its selection profile is an `Estimate` (nothing measured on Cortex-M) | `auto` → Q1.31/BFP |

## Automatic Numeric Domain (`auto::NativeElem`)

`build.rs` emits `cfg(rtconv_no_fpu)` when `f32` would be software-emulated. On stable Rust, `cfg(target_feature = "f")` is **not** exposed for RISC-V, so `riscv32imac` and `riscv32imafc` have identical cfgs. The ISA letters of the target triple are therefore parsed (`f`, `d` or `g` ⇒ FPU). For ARM the rule is the `eabihf` ABI or VFP features; ESP32-S2, AVR and MSP430 are treated as FPU-less. Classification was probed with `cargo build -vv` for `riscv32imac`, `riscv32imafc` (`f32`), `thumbv6m`, `thumbv7em-none-eabihf` (`f32`) and `x86_64` (`f32`). FPU-less targets get `cfg(rtconv_native_q31)` (Q1.31 native domain) and `cfg(rtconv_q31)` (Q1.31 engines compiled for `auto`). The `native-q15` feature selects the compact Q1.15 profile on any target (no Q1.31 engine unless `fixed-q31`); `native-q31` forces the Q1.31 domain (and the no-FPU code path) on any target and wins over `native-q15`.

## RISC-V / ESP32-C6 / ESP32-P4 Note

- `fearless_simd 1.3.0` does **not** implement RISC-V Vector (RVV) or ESP32-P4 PIE SIMD intrinsics. On RISC-V targets, the `f32` path explicitly selects the scalar fallback (`Capabilities::simd_active == false`, `fft_is_simd == false`). No RVV acceleration is claimed.
- On FPU-less `RV32IMAC` targets (such as ESP32-C6), `auto` runs the FPU-free Q1.31 / Block Floating Point engines by default, and the `fixed-q15`, `fixed-fft`, and `fixed-nonuniform` features provide the Q1.15 stack (compact profile); both cross-compile cleanly (`CROSS_COMPILE_VERIFIED`). The Q1.31 path was measured on a board (8 runs, `hardware/esp32c6-embassy/measurements/`, `DEVICE_VERIFIED` for that board and build); the Q1.15 path has device numbers only from the first two runs (stack, `AutoConvolver` from the embedded artifact).
- **ESP32-P4 revisions.** ESP-IDF builds the P4 for revision < 3.0 or >= 3.0, never both (`CONFIG_ESP32P4_SELECTS_REV_LESS_V3`), and `esp-hal` supports only revision >= 3.0. The measured chip is revision v1.3 (ROM `eco2`, 360 MHz); its numbers do not carry over to a revision 3.0 chip without a new run.
- **Evidence labels** (SM-ENG-004, *Proposed v1*): `PROVEN` here means a compile or MSRV check that passed, nothing about run-time behavior; `HOST_TESTED`/`HOST_ONLY`: executed on a general-purpose host (one CPU, no WCET); `DEVICE_VERIFIED`: read from the target's own counter on the named board, chip revision and build, with the raw logs in `hardware/*/measurements/`.
