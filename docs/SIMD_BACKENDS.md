<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# SIMD & FFT Backends (`docs/SIMD_BACKENDS.md`)

## Explicit Distinction of SIMD Scope

`Capabilities` exposes two independent flags so integrators never confuse CMAC vectorization with FFT vectorization:

- `Capabilities::simd_active`: `true` when `DirectConvolver` dot products and `UniformConvolver` FDL CMAC execute vector SIMD instructions (`false` for `Backend::scalar()` or the `fallback` ISA of `rtcore_dsp`).
- `Capabilities::fft_is_simd`: `true` only when the FFT/IFFT transform itself uses SIMD (`false` for `RtFft(Scalar/Fallback)` and engines that report no SIMD; `true` for `RtFft(SSE2/AVX2/NEON/WASM)`).

## Backend Architecture

The engines own one FFT port, the `FftEngine` trait in `rtconv_simd::fft`; FFT crates plug in by implementing it. The SIMD instruction set of the spectral kernels is `rtcore_dsp::Backend`, chosen once at setup; no SIMD library type appears in this crate.

1. **`RtFft`** (the default engine, from `rtfft`, written against `rtcore_dsp::simd`): `#![no_std]` split-complex SoA FFT for `N = 64..=16384` running an `N/2`-point CFFT for **both** R2C and C2R: zero-extra-scratch Stockham auto-sort Radix-4/8 with vectorized R2C/C2R untangling and fused output interleaving for monolithic transforms, plus cache-friendly SIMD in-place DIT stages (`log2(N) - 1` steps, `0 B` extra RAM) for staged NUPC transforms. The `rtfft` crate ships it with (`AoSoA-4` Stockham + 64 B-aligned `f64`-derived IEEE 754 RNE `static` ROM: `163,616 B` default, or `16,388 B` quarter-wave ROM under `compact-fft-rom`) with `0 B` bit-reversal ROM.

## Disassembly Verification (`PROVEN`, `HOST_ONLY`)

Inspecting `cargo rustc --lib --release -- --emit=asm` on `x86_64-pc-windows-gnu` (pre-publication baseline) confirmed **`96` hardware FMA (`vfmadd`/`vfmsub`/`vfnmadd`), `527` 256-bit `ymm`, and `5,251` 128-bit `xmm`** references emitted directly inside `librtconv_simd` (up from `FMA=0, YMM=0` before `RtFft` existed, when only `MicroFft` was built). On RISC-V (ESP32-C6, ESP32-P4) the `f32` path is the scalar fallback; the ESP32-P4 numbers in `docs/BENCHMARKS.md` section 10.4 are for that scalar path (PIE SIMD unused).
