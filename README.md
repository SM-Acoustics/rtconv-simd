<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# RTConv SIMD (`rtconv-simd`)

**A zero-latency, zero-allocation convolution engine in pure Rust, from AVX2/NEON desktops to FPU-less RISC-V microcontrollers. Hand it coefficients from anywhere (a slice, a generator, a measurement, a file) and it delivers what the platform it runs on can sustain.**

`#![no_std]` · `#![forbid(unsafe_code)]` · no heap (`alloc` is never used) · MSRV `1.89.0` · `MPL-2.0`

`rtconv-simd` (library crate `rtconv_simd`) is a real-time FIR convolution **engine**: the part of an audio product that turns an impulse response into samples, and nothing else. It provides:

- direct, uniformly partitioned, hybrid and multi-stage non-uniform (NUPC) engines, in `f32`, Q1.31 and Q1.15,
- caller-owned workspaces and pluggable SIMD FFT backends,
- Q1.31 and Q1.15 block-floating-point (BFP) fixed-point stacks for chips without an FPU,
- a partition planner shared by every non-uniform engine,
- an optional `auto` layer that picks engine, numeric domain and partition size for the target, and an optional `formats` adapter that decodes FIR files (WAV, raw `.bin`, text) into coefficients.

## Scope

It is a building block for **any** convolution job: a speaker-correction filter, a crossover, a room or cabinet IR, a parametric EQ whose FIR you designed elsewhere. It does not know what embeds it.

| In scope | Out of scope (belongs to the application that uses the engine) |
| :--- | :--- |
| convolution engines, planner, FFT and SIMD kernels, fixed-point stacks | plugin formats (CLAP, VST3, AU), host and DAW integration |
| workspace sizing, latency and capability reporting | graphical interfaces, audio device I/O, presets and state persistence |
| optional adapters that turn files into coefficients | filter design (EQ band synthesis, minimum or linear phase), threading and workers, a clock or OS services |

The engine never reads a clock, never allocates, never spawns a thread and never touches a file; capability differences (FPU, SIMD level) come from the target, the enabled features and, with `std`, a one-time CPU probe, never from the caller. The layering and its dependency rules are in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md).

---

## Why RTConv SIMD?

- **No configuration**: `AutoConvolver::from_bytes(include_bytes!("filter.wav"), 0, ws)` parses a filter file (one input among others: `AutoConvolver::prepare_*` takes plain coefficients) and chooses everything else:
  - the numeric domain, at compile time: `f32` where the target has a hardware FPU, Q1.31 / BFP-32 where it does not;
  - the engine and partition size, from a per-target cost model fitted to measurements on the Ryzen host, the ESP32-C6 and the ESP32-P4 (see [How `AutoConvolver` chooses](#quick-start-automatic));
  - fixed-point gain headroom, applied automatically.
- **Strict real-time core**: `#![no_std]`, `#![forbid(unsafe_code)]`, no heap at all.
  - Every buffer is a caller slice, sized by checked arithmetic (or by a `const fn` usable in `static`s).
  - A standalone `GlobalAlloc` harness checks for **0 allocations** in artifact parsing, `prepare()`, `process_*()` and `reset()`, including the filter exchange.
  - Library code has no `unwrap`/`expect`/`panic!` outside unit tests (a source scan in CI), and the public API is driven with absurd lengths, non-finite and subnormal data and hostile files in `tests/absurd_use_cases.rs`.
- **Zero algorithmic latency on long IRs**: a direct-form head is combined with partitioned FFT tails (Gardner 1995), either in `HybridConvolver` (with time-distributed `SPREAD`) or in the multi-stage `NonUniformConvolver`.
- **Desktop SIMD and FPU-less MCUs**:
  - `f32` is accelerated with `fearless_simd 1.3.0` (SSE2, SSE4.2, AVX2+FMA, NEON, WASM SIMD128) using Stockham Radix-4/8 FFTs, negative-FMA CMAC (`fmls`/`vfnmadd`), and cache-tiled FDL accumulation; on scalar FPU cores (ESP32-P4 RV32F), 4-way unrolled dot products beat hand-written assembly (`4.79` vs `6.07 cycles/MAC`).
  - Without an FPU, the default **Q1.31 / BFP-32** stack (`fft_q31`, 24/32-bit audio, zero soft-float, `2,052 B` ROM) delivers **`158.8–163.5 dB`** forward SNR at `0 dBFS`, **`143.3–161.9 dB`** round-trip SNR, bit-exact reconstruction at `−60 dBFS`, and Parseval error `<= 3.62e-9`. Legacy opt-in **Q1.15 / BFP** engines remain available for manual use behind explicit feature flags.
- **Phase-agnostic and bit-honest**: any finite causal FIR is processed as given. Tap order, gain, phase and delay are preserved, with no hidden normalization or windowing. The one exception is that magnitudes below `2^-63` (≈ −379 dBFS) are flushed to zero, an application-level substitution outside the arithmetic (which stays IEEE 754 conforming), to stay out of subnormal arithmetic (see [Real-Time Guarantees](#real-time-guarantees-and-limits)).
- **Evidence-labelled claims**: `HOST_TESTED`, `CI_VERIFIED`, `CROSS_COMPILE_VERIFIED` and `DEVICE_VERIFIED` are kept separate. Cycle counts are read from the device's own counter on the boards named below or not claimed, and there are no WCET promises.

---

## Quick Start: automatic

```rust
use rtconv_simd::auto::{AutoConvolver, AutoWorkspace, workspace_len};

// rePhase export: WAV (PCM 16/24/32, IEEE 32/64, mono/stereo), raw .bin (f32/f64) or text.
let fir: &[u8] = b"0.5\n0.25\n-0.125\n"; // e.g. include_bytes!("speaker_correction.wav")

// One const-sized workspace in the target's native element type (f32 or i32).
let mut ws = AutoWorkspace::<{ workspace_len(4096) }>::new();
let mut conv = AutoConvolver::from_bytes(fir, 0, ws.as_mut_slice()).unwrap();

let input = [1.0f32, 0.0, 0.0, 0.0];
let mut output = [0.0f32; 4];
conv.process_f32(&input, &mut output).unwrap(); // or process_i32 / process_i16 for I2S PCM
assert!((output[1] - 0.25).abs() < 1e-3);
println!("{:?}", conv.info()); // domain, engine, taps, latency = 0, gain shift, sample rate
```

Stereo artifacts use `AutoStereoConvolver` (planar `process_f32` / `process_i16` / `process_i32`, or `process_interleaved_i16` / `process_interleaved_i32` for I2S DMA buffers). A mono artifact is applied to both channels. See [`examples/auto_from_artifact.rs`](./examples/auto_from_artifact.rs).

| Target | Example chips | Native domain | Engines selected |
| :--- | :--- | :--- | :--- |
| `riscv32imac-unknown-none-elf` | **ESP32-C6**, ESP32-H2 | Q1.31 / BFP-32 (no FPU) | `FixedQ31Direct` (to about 230 taps; Type I folding is off on RV32, where it is slower), `FixedQ31Hybrid` (to about 4,400 taps at 64-sample callbacks, block = callback length) or cost-optimized `FixedQ31NonUniform` (`B ≤ 1024`) beyond; all constants measured on the board (`DEVICE_VERIFIED`); opt-in and never selected automatically: the approximate `FixedQ31ApproxDirect` ([docs](./docs/Q31-APPROX-DIRECT.md)) |
| `riscv32imafc-unknown-none-elf` | **ESP32-P4** | `f32` (hardware FPU, scalar) | `Direct`, `Hybrid` (`B` = 32..=8192), or cost-optimized `NonUniform` |
| `thumbv6m-none-eabi`, `thumbv7m-none-eabi` | Cortex-M0/M3 | Q1.31 / BFP-32 | as ESP32-C6 |
| `thumbv7em-none-eabihf` | Cortex-M4F/M7 | `f32` | as ESP32-P4 |
| x86-64 / AArch64 / WASM | desktop, mobile, web | `f32` + SIMD | as ESP32-P4 |

**How `AutoConvolver` chooses an engine.** For every candidate (direct, hybrid with a block `B`, cost-optimized non-uniform; in Q1.31 the burst hybrid) a per-target cost model predicts the mean cost of a callback and the cost of its **worst** callback, and by default it minimizes the worst one: that is what a real-time deadline sees, and a partitioned engine that is cheaper on average but concentrates its FFTs in a few callbacks misses deadlines first. The inputs are the filter length, the numeric domain, the compilation target (each target has a profile of constants fitted to measurements and labelled `DeviceVerified`, `HostOnly` or `Estimate`) and, optionally, `AutoHints`: the host callback length (default 64), the objective (`WorstCallback`, or `MeanLoad` for deeply buffered systems) and the stream sample rate (checked against the artifact's). `AutoConvolver::from_artifact_with`, `prepare_f32_with` and the `*_with` sizing functions take the hints; the calls without them behave as before. Measured, not assumed: on the ESP32-C6 the Q1.31 hybrid keeps a 256-to-600-tap filter inside the 64-sample, 48 kHz budget where the non-uniform engine did not (`docs/BENCHMARKS.md`, section 10), and on an AMD Ryzen 3 PRO 2300U the hybrid has the lower p99 callback up to about 128k taps.

The FPU is detected by `build.rs` from the target ISA string. Stable Rust does not expose the RISC-V `F` extension as a `cfg`. Without an FPU the native domain is Q1.31 (`NativeElem = i32`): 24/32-bit audio, 150–191 dB against an `f64` oracle. `native-q31` forces Q1.31 on any target; passing an `&mut [i32]` workspace with `fixed-q31` selects Q1.31 per instance on FPU hosts. Legacy Q1.15 engines (`FixedQ15*`, `dsp::fixed::fft_q15`) remain available for explicit manual use behind the opt-in `fixed-q15` / `fixed-fft` / `fixed-nonuniform` features and are never compiled or selected by `auto`. FPU-less `auto` builds link no `f32` engine, no Q1.15 engine, no soft-float routine and no decimal-to-float table (CI-guarded on the ESP32-C6 harness).

---

## Convolution Engines

All core engines are mono; use one instance per channel, or the `auto` stereo wrapper.

| Engine | Feature | Numeric format | Latency | Best for |
| :--- | :--- | :--- | :---: | :--- |
| **`AutoConvolver` / `AutoStereoConvolver`** | `auto` (default) | `f32` with an FPU, Q1.31 / BFP-32 without | `0` | Loading FIR artifacts with zero configuration |
| **`DirectConvolver`** | core | `f32` (SIMD / scalar) | `0` | Short FIRs (≲ 128 taps by the cost model), crossovers |
| **`UniformConvolver`** | core | `f32` (uniform 50 % overlap-save FDL; glitch-free filter exchange by frequency-domain crossfade through `FilterBank`) | `0`¹ | Block-aligned FFT convolution (`B ∈ {32..=8192}`); switching presets without a click |
| **`MimoConvolver`** | core | `f32` (`P` inputs x `Q` outputs, shared transforms; `auto::crossover_from_artifact` loads one way per channel of a multi-channel artifact) | `0`¹ | Crossovers (1 input, N ways from a multi-channel artifact), binaural, true stereo; 1 forward FFT per input and 1 inverse per output instead of `P x Q` of each |
| **`HybridConvolver`** | core | `f32` (direct head + FDL tail, `SPREAD`) | `0` | Medium/long IRs on desktop and FPU MCUs (`B ∈ {32..=8192}`) |
| **`FixedQ31DirectConvolver`** | `fixed-q31` | Q1.31 (`i32`, exact `i64` acc; Type I folding) | `0` | Short 24/32-bit FIRs on FPU-less MCUs |
| **`FixedQ31UniformConvolver`** | `fixed-q31` | Q1.31 + BFP-32 FFT/FDL | `0`¹ | Block-aligned 24/32-bit FFT convolution (`B ∈ {32..=1024}`) |
| **`FixedQ31HybridConvolver`** | `fixed-q31` | Q1.31 (`i32`; exact direct head + BFP-32 FFT tail, burst) | `0` | 24/32-bit audio on FPU-less MCUs and desktop (`B ∈ {32..=1024}`); no Q1.15 hybrid by design |
| **`FixedQ31NonUniformConvolver`** | `fixed-q31` | Q1.31 + BFP-32 NUPC | `0` | Zero-latency long 24/32-bit FIRs on FPU-less MCUs (`B ∈ {32..=1024}`) |
| **`NonUniformConvolver`** | `nonuniform` | `f32` (up to 8 causal stages) | `0` | Long IRs with cost-optimized schedules (`NonUniformPlan::optimize`, `B ∈ {32..=8192}`) |
| **`FixedQ15DirectConvolver`** | `fixed-q15` *(opt-in)* | Q1.15 (`i64` accumulator) | `0` | Legacy manual Q1.15 direct FIR, half the RAM of `f32` |
| **`FixedQ15UniformConvolver`** | `fixed-fft` *(opt-in)* | Q1.15 + BFP FFT/FDL | `0`¹ | Legacy manual Q1.15 uniform FDL (`B ∈ {32..=1024}`) |
| **`FixedQ15NonUniformConvolver`** | `fixed-nonuniform` *(opt-in)* | Q1.15 + BFP NUPC | `0` | Legacy manual Q1.15 NUPC (`B ∈ {32..=1024}`) |

¹ The output for an input block is produced in the same call. A host that delivers fewer than `B` samples per callback adds `B` samples of framing delay, which is why the hybrid and NUPC engines exist.

> **Large FFTs, Viterbi optimizer & time-distributed transforms (#14, #15, #16, #23)**: every `f32` FFT backend supports `N ∈ {64..=16384}` (`B ∈ {32..=8192}`), `fft_q31` (default FPU-less) and `fft_q15` (legacy opt-in) support `N ∈ {64..=2048}` (`B ∈ {32..=1024}`), `NonUniformPlan::optimize` finds globally optimal causal NUPC schedules under `CostModel` and `ClearancePolicy` with zero heap allocation, and `SimdFixedFftBackend` / `fft_q31` / `fft_q15` time-distribute RFFT/CMAC/IFFT across each stage's causal clearance with power-of-two `2 * B_s` output delay rings. Remaining roadmap tracks (#17–#24) are documented in [`docs/ROADMAP.md`](./docs/ROADMAP.md).

---

## FIR Artifacts (`artifact` module, always available)

`FirArtifact::parse(bytes)` is zero-copy and borrows the slice. It detects the container and decodes on demand into `&mut [f32]` (`decode_f32`), `&mut [i16]` (`decode_q15`) or `&mut [i32]` (`decode_q31`). Integer PCM is converted to fixed point with integer arithmetic only, so no FPU is needed.

| Container | Encodings | Channels |
| :--- | :--- | :--- |
| RIFF/WAVE (`PCM`, `IEEE_FLOAT`, `WAVE_FORMAT_EXTENSIBLE`) | PCM `u8`/`i16`/`i24`/`i32`, IEEE `f32`/`f64` | any (interleaved) |
| Raw binary (`.bin`) | `f32`/`f64` auto-detected under `RawFloatPolicy::Strict` **when the bytes allow only one reading**; ambiguous bytes are refused (`ArtifactError::AmbiguousRaw`). For explicit tie-breaking, use `FirArtifact::parse_raw_float_with_policy(bytes, policy)` with `RawFloatPolicy::{Strict, PreferF32, PreferF64}`; explicit `i16`/`i24`/`i32`/`f32`/`f64` via `parse_raw` | explicit (rePhase writes mono) |
| Text (`.txt`/`.csv`) | decimal point or decimal comma; `#`, `*`, `%` and header lines skipped | columns = channels |

Typed errors (`ArtifactError`) cover truncation, unsupported formats, non-finite samples and misalignment. rePhase's export dialog is not formally specified. Every listed format is tested against fixtures synthesized from the RIFF specification (`tests/artifact_formats.rs`); no real rePhase file was available for testing.

---

## Feature Flags

| Feature | Enables | Adds `std`? |
| :--- | :--- | :---: |
| `auto` *(default)* | `AutoConvolver`, `AutoStereoConvolver`, `AutoWorkspace`; implies `nonuniform` (and Q1.31 / `fft_q31` automatically on FPU-less targets, zero Q1.15) | No |
| `fixed-fft-q31` | Public 32-bit-mantissa Q1.31 / BFP-32 real FFT (`dsp::fixed::fft_q31`, `N64..=N2048`, `2,052 B` ROM, burst & staged) and Q1.31 helpers; zero Q1.15 dependency | No |
| `fixed-q31` | `FixedQ31DirectConvolver` (FIR Type I folding), `FixedQ31UniformConvolver`, `FixedQ31HybridConvolver`, `FixedQ31NonUniformConvolver`, `AutoElem for i32`; implies `nonuniform` and `fixed-fft-q31` (zero Q1.15 dependency) | No |
| `native-q31` | Forces the Q1.31 auto domain on any target (already the FPU-less default) | No |
| `approx-q31-direct` | **Opt-in, not bit-exact**: in the Q1.31 domain `AutoConvolver` runs the approximate `FixedQ31ApproxDirect` engine (about 2.7x faster on the ESP32-C6) for Type I filters up to 256 taps that it accepts; reported in `info().engine`. Features unify across a dependency graph, so a library should not enable it for its users ([docs](./docs/Q31-APPROX-DIRECT.md)) | No |
| `compact-fft-rom` | Replaces `SimdFixedFftBackend`'s default `65,504 B` contiguous per-stage twiddle ROM with a `16,388 B` quarter-wave ROM for Flash-constrained FPU MCUs | No |
| `nonuniform` | `NonUniformConvolver`, `NonUniformPlan`, `NonUniformBudget`, `NonUniformScheduler` | No |
| `fixed-q15` | *(Legacy opt-in)* `FixedQ15DirectConvolver` and Q1.15 helpers (manual use only) | No |
| `fixed-fft` | *(Legacy opt-in)* BFP `rfft_q15_bfp_with_scratch` / `irfft_q15_bfp_with_scratch` (`N64..=N2048`, `1,026 B` ROM) and `FixedQ15UniformConvolver` (manual use only) | No |
| `fixed-nonuniform` | *(Legacy opt-in)* `FixedQ15NonUniformConvolver` (manual use only) | No |
| `std` | Runtime CPU detection (`SimdBackend::detect()`) | Yes |

`--no-default-features` gives the minimal core (`Direct`, `Uniform`, `Hybrid`, the FFT backends and `artifact`). Every feature except `std` is `no_std` with no `alloc`.

```toml
[dependencies]
rtconv-simd = { git = "https://github.com/SM-Acoustics/rtconv-simd", branch = "main" }
# once published on crates.io: rtconv-simd = "0.1"
```

> **Planned work**: [`docs/ROADMAP.md`](./docs/ROADMAP.md) and issue [#13](https://github.com/SM-Acoustics/rtconv-simd/issues/13).

---

## Manual Engines

### Zero-latency hybrid (`f32` with tail spreading)

```rust
use rtconv_simd::{HybridConfig, HybridConvolver, SimdBackend, SimdFixedFftBackend};

let ir = [0.5f32, 0.25, -0.125, 0.0625];
let backend = SimdBackend::detect_or_baseline();
let fft = SimdFixedFftBackend::new(backend);
let cfg = HybridConfig { head_len: 64, tail_block_size: 64, max_ir_len: 128 };
let req = HybridConvolver::memory_requirements(cfg, &fft).unwrap();
let mut workspace = vec![0.0f32; req.total_f32];
let mut conv =
    HybridConvolver::prepare_with_tail_spreading(&ir, cfg, &mut workspace, backend, fft, true)
        .unwrap();
let mut input = [0.0f32; 32];
input[0] = 1.0;
let mut output = [0.0f32; 32];
conv.process_block(&input, &mut output).unwrap();
assert!((output[0] - 0.5).abs() < 1e-6);
```

### Zero-latency hybrid in Q1.31 (`fixed-q31`)

`FixedQ31HybridConvolver` is the same head-plus-tail structure on `i32` taps and workspace: an exact `FixedQ31DirectConvolver` head and a `FixedQ31UniformConvolver` tail (`B = head_len = tail_block_size ∈ {32..=1024}`), 0 samples of latency for any host block size, output independent of how the host fragments the stream. Head and tail are each rounded once to a wide value and added before a **single** saturation (a partial sum outside the range cannot clip an in-range total), so the result is within 1 LSB of the tail transform error of the uniform engine (≥ 121 dB SNR at −40 dBFS in `tests/fixed_q31_hybrid.rs`). The tail runs as one burst per `B` samples (no `SPREAD`; use `FixedQ31NonUniformConvolver` where the per-callback deadline matters). There is no Q1.15 hybrid by design. `AutoConvolver` selects it by the cost model of the target (see below). A compiled example is in the type's rustdoc.

### Zero-latency non-uniform convolution (`nonuniform`)

```rust
use rtconv_simd::{NonUniformConvolver, NonUniformPlan, SimdBackend, SimdFixedFftBackend};

let ir: Vec<f32> = (0..2048).map(|k| if k == 0 { 0.5 } else { 1e-4 }).collect();
let plan = NonUniformPlan::default_profile(ir.len(), 64).unwrap();
let backend = SimdBackend::detect_or_baseline();
let fft = SimdFixedFftBackend::new(backend);
let req = NonUniformConvolver::memory_requirements(&plan, &fft).unwrap();
let mut ws = vec![0.0f32; req.total_f32];
let mut conv = NonUniformConvolver::prepare(&ir, plan, &mut ws, backend, fft).unwrap();
let mut out = [0.0f32; 64];
conv.process_block(&[0.25f32; 64], &mut out).unwrap();
assert_eq!(conv.latency_samples(), 0);
```

For FPU-less MCUs without `f32`, use `FixedQ31NonUniformConvolver` (`--features fixed-q31`, 24/32-bit audio) or the legacy opt-in `FixedQ15NonUniformConvolver` (`--features fixed-nonuniform`).

More: [`examples/`](./examples) (`direct_fir`, `hybrid_convolution`, `nonuniform_convolution --features nonuniform`, `fixed_q15_direct --features fixed-q15`, `backend_selection --all-features`, `auto_from_artifact`).

---

## FFT Backends

| Backend | Crate / Feature | Precision | Supported `N` | SIMD transform | External scratch | ROM / Peak stack |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`MicroFftBackend`** | `rtconv-simd` (core) | `f32` | `64..=16384` | No (radix-2 + Hermitian inverse) | `N` `f32` (`256 B`–`64 KiB`) | `16,380 B` ROM / `< 256 B` stack |
| **`SimdFixedFftBackend`** | `rtconv-simd` (core) | `f32` | `64..=16384` | Yes (`fearless_simd`, Stockham Radix-4/8; scalar on RISC-V) | `N` `f32` (`256 B`–`64 KiB`) | `65,504 B` ROM (`16,388 B` with `compact-fft-rom`) / `< 256 B` stack |
| **`fft_q31` (BFP-32 real-packed)** | `rtconv-simd` (`fixed-fft-q31`) | Q1.31 `i32` mantissa + `i32` exp | `64..=2048` | No (FPU-free `i32×i32→i64` butterflies) | `N + 2` fwd / `2N + 2` inv `i32` | `2,052 B` ROM / `< 512 B` stack |
| **`fft_q15` (BFP radix-2)** | `rtconv-simd` (`fixed-fft`, opt-in) | Q1.15 mantissa + `i8` exp | `64..=2048` | No (FPU-free `i32` butterflies) | `2N` `i32` / `4N` `i16` (`in ws`) | `1,026 B` ROM / `< 512 B` stack (engines) |
| **`NativeFft`** | `rtconv-kernels-native` (`native-kernels`, opt-in workspace crate) | `f32` | `64..=16384` | Yes (vendored `pffft v1.3.2`, x86-64 SSE + AArch64/NEON) | `2N + 3` `f32` | ~128 KB setup (`malloc`) / 0 allocs in audio callback (`Linux glibc` verified on x86-64 & `ubuntu-24.04-arm`) |
| **`EspDspFft`** | `rtconv-kernels-esp-dsp` (`esp-dsp-pie` / `esp-dsp-ansi`, opt-in `#![no_std]` workspace crate) | `f32` | `64..=16384` | No (`xesploop` + RV32F; ESP32-P4 `xespv` is integer-only) | `N + 3` `f32` | `72 KiB` `.rodata` / `0 B` heap (`#![no_std]`, zero-alloc) |

---

## Optional Native Kernels (`rtconv-kernels-native` & `rtconv-kernels-esp-dsp`)

Two opt-in pairs of native backend crates live in the workspace so the `rtconv-simd` crate itself stays 100% pure Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, with zero C and zero `alloc`:

| Crate | Role | `unsafe` | Compiles C / ASM |
| :--- | :--- | :--- | :--- |
| `rtconv-simd` | Core engines, `FftBackend`, Rust SIMD/fixed-point backends | forbidden | never |
| `crates/rtconv-kernels-native` | Safe wrapper, `NativeFft`, `select(BackendChoice)` | forbidden without `native-kernels` | never itself |
| `crates/rtconv-kernels-native-sys` | `build.rs`, vendored `pffft v1.3.2`, pre-generated FFI bindings | FFI declarations | only with `native-kernels` |
| `crates/rtconv-kernels-esp-dsp` | `#![no_std]` zero-alloc wrapper (`EspDspFft`, `dotprod_f32`), `.rodata` twiddles | forbidden without features | never itself |
| `crates/rtconv-kernels-esp-dsp-sys` | `build.rs`, vendored `espressif/esp-dsp v1.8.2` (Apache-2.0), committed bindings | FFI declarations | only with `esp-dsp-ansi` or `esp-dsp-pie` |

- **`rtconv-kernels-native` (`pffft v1.3.2`, x86-64 SSE + AArch64/NEON):**
  - **Explicit opt-in (`Auto` stays `RustSimd`):** `select(BackendChoice::Native)` returns `NativeFft` when `native-kernels` is enabled and `Err(BackendUnavailable)` otherwise (never a silent fallback). `BackendChoice::Auto` always selects `RustSimd` so Cargo feature unification cannot silently change numerics or setup-time allocation for other crates.
  - **Platform & safety scope:** `CI_VERIFIED` on `ubuntu-latest`, `ubuntu-24.04-arm`, and `windows-latest` (MSVC, gcc, clang) with IEEE 754 semantics enforced (`-ffp-contract=off` / `/fp:precise`, fast-math rejected in `build.rs`), and `DEVICE_VERIFIED` on AArch64/NEON silicon (Motorola Moto G53 5G / `penang`). Setup allocates ~128 KB via C `malloc`; zero C/Rust allocations in audio processing are verified on Linux glibc (`tests/no_c_alloc.rs`, x86-64 + ARM64 CI).
  - **Measured standing post-PR #55/#61:** pure-Rust `SimdFixedFftBackend` (Stockham Radix-4/8 + FMLS/cache-tiled FDL) beats `NativeFft` Tier 1 at all measured transform sizes on x86-64 (`HOST_ONLY`) and matches/beats it on ARM64/NEON (`DEVICE_VERIFIED`, Moto G53) while cutting scheduled NUPC worst-phase peaks by ~2× via staged FFT (`42.0–44.8 µs` vs `84.3–88.5 µs` on Moto G53 BIG) — confirming why `BackendChoice::Auto` stays `RustSimd`.
- **`rtconv-kernels-esp-dsp` (`espressif/esp-dsp v1.8.2`, Apache-2.0, `#![no_std]`, zero-alloc):**
  - **Scope:** `esp-dsp-ansi` runs on host CI (`ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`, `CI_VERIFIED`) for differential `f64` oracle testing; `esp-dsp-pie` is `DEVICE_VERIFIED` on ESP32-P4 rev v1.3 (`0 ppm` agreement, `12/12` NaN-sentinel guard around `dsps_dotprod_f32_arp4`'s `+4 B` over-read).
  - **Honest ISA & silicon standing:** ESP32-P4's 128-bit `xespv` PIE extension is **integer-only**; `f32` `*_arp4.S` kernels emit zero `esp.v*` instructions and accelerate via hardware loops (`xesploop`) + RV32F. On ESP32-P4 rev v1.3 silicon, pure-Rust `SimdFixedFftBackend` (PR #55 Stockham) beats `EspDspFft` at all 8 sizes (`1.07×–1.92×` faster) and PR #61's 4-way `dot_product_scalar` (`4.79 cycles/MAC` at `len = 1024`) beats `dsps_dotprod_f32_arp4.S` (`6.07 cycles/MAC`, `1.27×–1.31×` faster).
- Full details, safety invariants, benchmarks, and third-party license provenance: [`docs/NATIVE_KERNELS.md`](./docs/NATIVE_KERNELS.md), [`docs/PROVENANCE.md`](./docs/PROVENANCE.md), and [`THIRD-PARTY-NOTICES.md`](./THIRD-PARTY-NOTICES.md).

---

## Benchmarks & Numerical Verification

### Efficiency at a glance

One 64-sample callback at 48 kHz (a budget of 1.333 ms), post-PR #55/#61 recalibration, on the four platforms measured for this crate. Full tables (including AVX2+FMA and disjoint hold-out validation), raw data, commands and limits: [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) sections 10 and 11.

| Taps | Ryzen 3 PRO 2300U (`HOST_ONLY`, SSE2, WSL2, pinned): best candidate, mean (p99) | Moto G53 5G (`DEVICE_VERIFIED`, AArch64 NEON, BIG `cpu7`): best candidate, mean (p99) | ESP32-C6, Q1.31, 160 MHz (`DEVICE_VERIFIED`, one board): mean (worst) cycles, share of 213k budget | ESP32-P4 **rev v1.3**, `f32`, 360 MHz (`DEVICE_VERIFIED`, one chip): mean (worst) cycles, share of 480k budget |
| ---: | :--- | :--- | :--- | :--- |
| 256 | 2.08 µs (2.25) = 0.16 % | 2.48 µs (2.97) = 0.19 % | 165k (167k) = 77 % (78 %) | 50.6k (75.0k) = 11 % (16 %) |
| 1,024 | 2.77 µs (6.02) = 0.21 % | 2.84 µs (3.39) = 0.21 % | 249k (259k) = 117 % (121 %): **over budget** | 68.8k (70.7k) = 14 % (15 %) |
| 2,048 | 3.14 µs (4.55) = 0.24 % | 3.28 µs (3.80) = 0.25 % | 350k (391k) = 164 % (183 %): **over budget** | 86.3k (89.1k) = 18 % (19 %) |
| 4,096 | 3.54 µs (7.23) = 0.27 % | 4.11 µs (4.58) = 0.31 % | 488k (654k) = 229 %: **over budget** (`hybrid_64`; `auto` run up to 2,048) | 106.0k (126.0k) = 22 % (26 %) |
| 8,192 | 4.19 µs (7.70) = 0.31 % | 5.76 µs (6.51) = 0.43 % | not measured | 150.6k (183.4k) = 31 % (38 %) |

How to read it. The ESP32-C6 has no FPU and 160 MHz: with 64-sample callbacks its exact Q1.31 engines hold the 48 kHz budget up to about 600 taps and miss it from 1,024 (a callback of 128 samples or a lower sample rate moves the limit). The ESP32-P4 figures are for chip revision v1.3 with interrupts masked around each timed callback (`run4`, post-PR #55/#61), so they exclude interrupt, RTOS-tick and second-core interference; a revision 3.0 chip (400 MHz) is another part and was not measured. The Moto G53 figures are for one Cortex-A76 BIG core (`cpu7`, `schedutil` untouched, `SelectionProfile::AARCH64_NEON`). The host `p99` comes from a shared virtual machine and can move by 2×. None of this is a WCET proof.

**Post-PR #55 / #57 / #60 / #61 kernel highlights:**

- **x86-64 AVX2+FMA (`HOST_ONLY`, Ryzen 3 PRO 2300U):** Stockham Radix-4/8 `SimdFixedFftBackend` runs **`2.47×–4.47×` faster** than `MicroFftBackend` across `N = 64..=16384` and beats `NativeFft` Tier 1 at all measured sizes; PR #61 accelerates `dot_product_scalar` by **`3.49×`** (`11.3 ns` at 64 taps), `cmac_fdl_simd` by up to `1.60×`, and makes `UniformConvolver` (`B=32 P=256`: `3.0 µs`; `B=128 P=128`: `5.9 µs`) beat `pffft Tier 2` (`4.4 µs` / `8.3 µs`).
- **AArch64/NEON (`DEVICE_VERIFIED`, Motorola Moto G53 5G / `SM4350-AC`, 5-run BIG `cpu7` median):** `SimdFixedFftBackend(NEON)` runs **`2.65×–3.27×` faster** than `MicroFftBackend`, cuts scheduled NUPC worst-phase peaks by **`1.98×–2.01×`** vs `NativeFft` Tier 1 (`64k slack` `44.8` vs `88.5 µs`; `64k optimizer` `42.0` vs `84.3 µs`), and post-PR #61 `cmac_fdl_simd` beats `cmac_scalar` at every size (`1.02×–1.53×`, up to `2.53×` over pre-PR #61 NEON) so `UniformConvolver` (`B=32 P=256`: `7.0` / `6.9 µs`; `B=128 P=128`: `15.7` / `15.5 µs`) beats `pffft Tier 2` (`7.9` / `16.1 µs`).
- **ESP32-P4 rev v1.3 (`DEVICE_VERIFIED`, 360 MHz, interrupts masked):** Stockham `SimdFixedFftBackend` beats `EspDspFft` (`*_arp4.S`) by **`1.07×–1.92×`** across `N = 64..=8192`; PR #61's 4-way `dot_product_scalar` achieves **`4.79 cycles/MAC`** at `len = 1024` (`2.30×` over baseline and **`1.27×–1.31×` faster** than `dsps_dotprod_f32_arp4.S`'s `6.07 cycles/MAC`), cutting `Direct` by `4.1%–9.6%` (`4.60 cyc/MAC`), `Uniform(B=64)` by `5.0%–8.0%`, and `Hybrid` by `2.1%–11.3%`.
- **Filter exchange (`HOST_ONLY`) & historical baselines:** the exchanged block costs `+26 %` to `+29 %` over a static block at 1–2 partitions, up to about `+75 %` at 64 partitions ([`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) §11); earlier Windows and Xeon snapshots stay in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) §§1–9.

### Numerical accuracy (`HOST_TESTED`)

Measured with `tests/fft_backends_suite.rs`, `tests/fixed_fft_q31.rs`, `tests/adversarial_reference.rs`, `tests/aes17_audio_metrics.rs`, and `tests/auto_convolver.rs`.

- **`f32` FFT `f64` DFT oracle (`N64..=N16384`, all `f32` backends):** forward SNR **`132.5–143.0 dB`**, roundtrip SNR **`131.9–140.1 dB`** (`> 120 dB` gate).
- **Q1.31 / BFP-32 `fft_q31` (`N64..=N2048`, FPU-less default):** forward SNR **`158.8–163.5 dB`** at `0 dBFS`, roundtrip SNR **`143.3–161.9 dB`**, **bit-exact** at `−60 dBFS`, Parseval relative error **`<= 3.62e-9`**; `FixedQ31HybridConvolver` reaches `>= 154 dB` at `0 dBFS` and `>= 121 dB` at `−40 dBFS` with wide intermediate staging (`±2^61`) preventing partial-sum saturation.
- **`f32` engines** (all backends, IR lengths `1..=131,072`, random host fragmentation `1..3·B`): SNR **`> 100 dB`** against an independent `f64` oracle (`131.77 dB` on 131,072-tap NUPC up to `N16384`).
- **AES17-style stimulus (`997 Hz` @ `48 kHz`; oracle-null residual, not an AES17 conformance claim) with the ITU-R BS.1770-5 Annex 2 true peak read by a test meter**:
  - `f32` (`N512..=N16384`): SNR/THD+N **`127.9–135.9 dB`** across `−60 / −1 / 0 dBFS`, DR **`193.4–201.8 dB`** at `−60 dBFS`, zero overshoot.
  - Legacy opt-in `Q1.15` (`N64..=N2048`): at `−60 dBFS`, input-block BFP preserves **`97.87–98.65 dB` DR** (`0.00 dB` loss vs Q1.15 ceiling). Backed by the shared 32-bit-mantissa `fft_q31` core (issue #23), at `−1 dBFS` a pure tone is limited by the 16-bit BFP storage of the partition spectra (`81.89 dB` unity impulse at `N=64`, previously `76.72 dB`), and a 4,096-tap rePhase-style FIR on noise reaches **`82.36 dB`** against an `85.18 dB` output-rounding ceiling (previously `72.00 dB`).
- **Legacy opt-in `FixedQ15Uniform` / `FixedQ15NonUniform`** (decaying 1,500-tap IR):

  | Input level | Partitioned | NonUniform | Q1.15 output-rounding ceiling |
  | :--- | ---: | ---: | ---: |
  | 0 dBFS | 68.75 dB | 69.58 dB | 70.38 dB |
  | −20 dBFS | 50.38 dB | 50.40 dB | 50.40 dB |
  | −40 dBFS | 30.53 dB | 30.53 dB | 30.53 dB |

---

## Real-Time Guarantees and Limits

- **Verified invariants (`HOST_TESTED`)**:
  - `#![no_std]` and `#![forbid(unsafe_code)]`.
  - 0 heap allocations or deallocations (standalone `harness = false` `GlobalAlloc` binary with a positive control), covering every `f32` (`N64..=N16384`), Q1.15 (`N64..=N2048`) and Q1.31 engine, `MimoConvolver`, the filter exchange, artifact parsing, and `AutoConvolver` with hints.
  - No locks, threads or I/O in the engines; bounded loops; typed `ConvError` / `ArtifactError` rejections. No `unwrap`/`expect`/`panic!` in library code outside unit tests (`tests/panic_free_source.rs`); absurd lengths, non-finite and subnormal data and hostile files are driven through the public API in debug and release builds (`tests/absurd_use_cases.rs`).
  - **Stack.** Static call-graph bounds of the callbacks are below 512 B for the Q1.31 and Q1.15 engines (compile-only). Measured high-water marks on the ESP32-C6 are a separate fact: the native Q1.31 paths meet a 512 B budget (net `q31_direct_255` `144 B`, `auto_q31_process_i32` `440 B`, stereo interleaved `process_interleaved_i32` `488 B`), while the Q1.31 conversion wrappers `process_i16` (`568 B`) and `process_f32` (`840 B`) exceed 512 B ([`docs/REALTIME_CONTRACT.md`](./docs/REALTIME_CONTRACT.md)).
  - **IEEE 754 subnormal guard.** Every `f32` engine flushes values below `simd_kernels::DENORMAL_GUARD = 2^-63` (≈ −379 dBFS) at its boundaries: inputs, coefficients, spectra, FDL slots, accumulators and outputs (`tests/denormal_guard.rs`, up to `N16384`, and `tests/absurd_use_cases.rs`). It is a value substitution around the arithmetic, which stays conforming (IEEE Std 754-1985 §4 and §3.2.1 deliver denormalized numbers; §7.4 only governs when underflow is signaled); why `2^-63` and the clause numbers are in the contract.
    - Without the guard, on x86 without FTZ/DAZ, decaying or near-silent signals made `DirectConvolver` up to 80× slower and `HybridConvolver` up to 50× slower, and an f64 FIR with a deep tail made it 15× slower permanently. With the guard, every case runs at the normal-signal cost (`benches/denormal_bench.rs`, [`docs/BENCHMARKS.md` §6](./docs/BENCHMARKS.md)).
    - On the ESP32-P4 FPU (rev v1.3) subnormal operands cost +10 % on a multiply-accumulate loop and +2.3 % in the direct engine, which flushes: that FPU has no large penalty and the engines do not depend on it. The ESP32-C6 engines are integer-only.
- **Limits**:
  - Host benchmarks and the device cycle counts are not WCET certifications; the P4 numbers are taken with interrupts masked, so they exclude interrupt, RTOS and second-core interference.
  - **Trusted input.** The engines do not scan their input: a `NaN` or infinity poisons the output for `P + 1` blocks (uniform engine) or `L` samples (direct engine) and then heals; `reset()` clears it at once. Non-finite coefficients are refused by `prepare`.
  - **Sizes & overflow-free selection.** `AutoConvolver` sizes and selects up to `AUTO_MAX_TAPS = 2^22` taps; above it the `const fn` sizes are `usize::MAX`. All public `SelectionProfile` methods (`direct`, `hybrid`, `nupc`, `select_*`, `select_*_within`) use overflow-free saturating arithmetic: `select_*_within` returns `None` for `taps > AUTO_MAX_TAPS` (even when `deadline_units == u64::MAX`), refuses any saturated cost (`u64::MAX`) under a finite deadline (`deadline_units < u64::MAX`), and `hybrid` bounds worst-callback tail steps for `l >= b` by `ceil(L / B)`.
  - `NonUniformBudget` is an operation-count admission model, not a timing proof. `FixedQ15NonUniformConvolver` keeps its per-stage `i64` accumulators and FFT scratch inside the caller `&mut [i16]` workspace (`instance_bytes < 4 KiB`, included in the admission).
  - The exchanged block of a filter exchange is the engine's worst callback (about +26 % to +75 % over a static block).
  - See [`docs/REALTIME_CONTRACT.md`](./docs/REALTIME_CONTRACT.md) and [`docs/MEMORY_MODEL.md`](./docs/MEMORY_MODEL.md).

---

## Platform Support & Verification Status

| Target | Build | Tests | Hardware | Numeric path |
| :--- | :--- | :--- | :---: | :--- |
| **Linux x86-64** | `CI_VERIFIED` (stable + MSRV 1.89.0, incl. `rtconv-kernels-native` & `esp-dsp-ansi`) | `CI_VERIFIED` | `CI_HOST_ONLY`; cost-model calibration, Stockham/PR #61 benches and exchange cost `HOST_ONLY` on a Ryzen 3 PRO 2300U under WSL2 | SSE2/SSE4.2/AVX2+FMA + Q1.31/BFP-32 (+ opt-in manual Q1.15) |
| **Linux / Android AArch64 (NEON)** | `CI_VERIFIED` (`ubuntu-24.04-arm`, core NEON + `rtconv-kernels-native` + `esp-dsp-ansi`) | `CI_VERIFIED` (incl. `no_alloc_rt` & `no_c_alloc`) + `DEVICE_VERIFIED` | `DEVICE_VERIFIED` on Motorola Moto G53 5G (`SM4350-AC`, Cortex-A76 BIG `cpu7` + Cortex-A55 LITTLE): Stockham NEON, FMLS CMAC, cache-tiled FDL, `NativeFft` Tier 1 | NEON + Q1.31/BFP-32 (+ opt-in manual Q1.15) |
| **Windows x86-64** (MSVC & GNU) | `CI_VERIFIED` + `HOST_TESTED` | `CI_VERIFIED` + `HOST_TESTED` | `HOST_ONLY` | SSE2/SSE4.2/AVX2+FMA + Q1.31/BFP-32 (+ opt-in manual Q1.15) |
| **macOS Apple Silicon** | `CI_VERIFIED` | `CI_VERIFIED` | `CI_HOST_ONLY` | NEON + Q1.31/BFP-32 (+ opt-in manual Q1.15) |
| **ESP32-C6** (`riscv32imac-unknown-none-elf`) | `CROSS_COMPILE_VERIFIED` (core, all `no_std` features, `hardware/esp32c6` harness: `62,124 B` `auto-q31` / `32,056 B` `manual-q15` vs `81,196 B` budget, 0 soft-float, `hardware/esp32c6-embassy` firmware) | host mirror; 7 current scenarios in `esp32c6-embassy` (`AutoQ15Long` removed in PR #59; 8/8 pre-PR #59 scenarios bit-exact on silicon, 1 board, 8 runs) | `DEVICE_VERIFIED` for **one board**: numerics, Q1.31 cycle sweeps, stack marks. Real time at 48 kHz with 64-sample callbacks: met up to about 600 taps, **missed** at 1,024 and above (2,048 taps: 1.64× the budget on average, 1.83× worst; [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) §10) | Q1.31/BFP-32 auto domain (zero Q1.15 in `auto`; opt-in `manual-q15` harness) |
| **ESP32-P4** (`riscv32imafc-unknown-none-elf`) | `CROSS_COMPILE_VERIFIED` (core, all `no_std` features); `hardware/esp32p4-idf` firmware builds locally (ESP-IDF v6.1, incl. `esp-dsp-pie`), not in CI | engines agree on silicon (`0 ppm` of peak, incl. `EspDspFft` R2/R4 & `12/12` `dotprod` NaN-sentinel guard) | `DEVICE_VERIFIED` on **one chip, revision v1.3, 360 MHz** (Waveshare ESP32-P4-WIFI6-POE-ETH; interrupts masked; PR #60 `esp-dsp` & PR #61 4-way scalar dot `4.79 cyc/MAC`, `Direct`/`Uniform`/`Hybrid` speedups); rev 3.0 (400 MHz) `NOT_VERIFIED`; `SelectionProfile::ESP32_P4_F32` awaits post-PR #55/#61 recalibration | `f32` scalar (dual-issue RV32F; no `f32` PIE/RVV; optional `EspDspFft` via `xesploop`) |
| **Cortex-M4F/M7** (`thumbv7em-none-eabihf`) | `CROSS_COMPILE_VERIFIED` | `OPEN` | `NOT_VERIFIED` | `f32` scalar |
| **Cortex-M0** (`thumbv6m-none-eabi`) | `CROSS_COMPILE_VERIFIED` | `OPEN` | `NOT_VERIFIED` (selection profile is an `Estimate`) | Q1.31/BFP-32 |
| **ARM64 bare-metal / WASM** | `CROSS_COMPILE_VERIFIED` | `OPEN` | `NOT_VERIFIED` | NEON / SIMD128 or fallback |

See [`docs/PORTABILITY.md`](./docs/PORTABILITY.md) and [`hardware/esp32c6/README.md`](./hardware/esp32c6/README.md).

---

## Documentation

- **Architecture & Backends**: [`ARCHITECTURE`](./docs/ARCHITECTURE.md) · [`MEMORY_MODEL`](./docs/MEMORY_MODEL.md) · [`SIMD_BACKENDS`](./docs/SIMD_BACKENDS.md) · [`NATIVE_KERNELS`](./docs/NATIVE_KERNELS.md)
- **Limits & Benchmarks**: [`REALTIME_CONTRACT`](./docs/REALTIME_CONTRACT.md) · [`PORTABILITY`](./docs/PORTABILITY.md) · [`BENCHMARKS`](./docs/BENCHMARKS.md) · [`Q31-APPROX-DIRECT`](./docs/Q31-APPROX-DIRECT.md)
- **Roadmap & Licensing**: [`ROADMAP`](./docs/ROADMAP.md) · [`CHANGELOG`](./CHANGELOG.md) · [`LICENSING`](./docs/LICENSING.md) · [`PROVENANCE`](./docs/PROVENANCE.md) · [`THIRD-PARTY-NOTICES`](./THIRD-PARTY-NOTICES.md) · [`CLA`](./CLA.md)
- **Contributing**: [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md) · [`SECURITY.md`](./SECURITY.md)

## License

Licensed under the Mozilla Public License, version 2.0 ([`MPL-2.0`](./LICENSE)), a file-level copyleft: you may use `rtconv-simd` in any product, open or closed; if you distribute it you tell recipients where to get the source of its files, and if you modify one of its files you publish that modified file under the MPL. Files of your own that only use the crate stay yours.

**Trademark Notice:** This license applies exclusively to the source code and does not grant any rights to use the name, acronym, logo, or visual identity of **SM Acoustics**. Derivative projects (*forks*) must use their own names and visual identities, and may not imply an official connection or endorsement without prior written authorization.

Copyright© 2026 Salatiel Mangabeira Barbosa (SM Acoustics). External contributions are governed by [`CLA.md`](./CLA.md). Every file carries an SPDX header and the repository follows the [REUSE](https://reuse.software) specification (`reuse lint` runs in CI).
