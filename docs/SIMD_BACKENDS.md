<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# SIMD & FFT Backends (`docs/SIMD_BACKENDS.md`)

## Explicit Distinction of SIMD Scope

`Capabilities` exposes two independent flags so integrators never confuse CMAC vectorization with FFT vectorization:

- `Capabilities::simd_active`: `true` when `DirectConvolver` dot products and `UniformConvolver` FDL CMAC execute vector SIMD instructions (`false` for `SimdBackend::scalar()` or `fearless_simd::Fallback`).
- `Capabilities::fft_is_simd`: `true` only when the FFT/IFFT transform itself uses SIMD (`false` for `MicroFftBackend` and `SimdFixedFftBackend(Scalar/Fallback)`; `true` for `SimdFixedFftBackend(SSE2/AVX2/NEON/WASM)` and `PhastFftBackend`).

## Backend Architecture

1. **`MicroFftBackend`** ([`microfft 0.6.0`](https://docs.rs/microfft/0.6.0), `features = ["size-16384"]`): `#![no_std]` scalar radix-2 RFFT (`N/2` CFFT) for `N = 64..=16384` (`16,380 B` sine ROM) and zero-stack Hermitian real-FFT inverse (`rfft` on time-reversed real-symmetric input inside the caller's `N`-float external scratch; `< 256 B` peak stack).
2. **`SimdFixedFftBackend`** ([`fearless_simd 1.3.0`](https://docs.rs/fearless_simd/1.3.0)): `#![no_std]` split-complex SoA FFT for `N = 64..=16384` running an `N/2`-point CFFT for **both** R2C and C2R: zero-extra-scratch Stockham auto-sort Radix-4/8 with vectorized R2C/C2R untangling and fused output interleaving for monolithic transforms, plus cache-friendly SIMD in-place DIT stages (`log2(N) - 1` steps, `0 B` extra RAM) for staged NUPC transforms. Uses contiguous per-stage `f64`-derived IEEE 754 RNE `static` ROM (`65,504 B`, or `16,388 B` quarter-wave ROM under `compact-fft-rom`) with `0 B` bit-reversal ROM.
3. **`PhastFftBackend`** ([`phastft 0.4.1`](https://docs.rs/phastft), `--features phastft`): Desktop-only SIMD R2C/C2R for `N = 64..=16384` with pre-initialized `PlannerR2c32` and `default-features = false` (no `rayon`). Internally uses `fearless_simd 0.5.0` side-by-side with the core crate's `fearless_simd 1.3.0`.

## Disassembly Verification (`PROVEN`, `HOST_ONLY`)

Inspecting `cargo rustc --lib --release -- --emit=asm` on `x86_64-pc-windows-gnu` (pre-publication `0.2.0` milestone as baseline) confirmed **`96` hardware FMA (`vfmadd`/`vfmsub`/`vfnmadd`), `527` 256-bit `ymm`, and `5,251` 128-bit `xmm`** references emitted directly inside `librtconv_simd` (up from `FMA=0, YMM=0` before `SimdFixedFftBackend` existed, when only `MicroFftBackend` was built). On RISC-V (ESP32-C6, ESP32-P4) the `f32` path is the scalar fallback; the ESP32-P4 numbers in `docs/BENCHMARKS.md` section 10.4 are for that scalar path (PIE SIMD unused).
