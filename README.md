<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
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
  - the numeric domain, at compile time: `f32` where the target has a hardware FPU, Q1.31/BFP where it does not (Q1.15 in the compact `native-q15` profile);
  - the engine and partition size, from an operation-count cost model;
  - fixed-point gain headroom, applied automatically.
- **Strict real-time core**: `#![no_std]`, `#![forbid(unsafe_code)]`, no heap at all.
  - Every buffer is a caller slice, sized by checked arithmetic (or by a `const fn` usable in `static`s).
  - A standalone `GlobalAlloc` harness checks for **0 allocations** in artifact parsing, `prepare()`, `process_*()` and `reset()`.
- **Zero algorithmic latency on long IRs**: a direct-form head is combined with partitioned FFT tails (Gardner 1995), either in `HybridConvolver` (with time-distributed `SPREAD`) or in the multi-stage `NonUniformConvolver`.
- **Desktop SIMD and FPU-less MCUs**:
  - `f32` is accelerated with `fearless_simd 1.3.0` (SSE2, SSE4.2, AVX2+FMA, NEON, WASM SIMD128).
  - The Q1.15 stack uses true block-floating-point FFTs. Its SNR stays within about 2 dB of the Q1.15 output-rounding limit across input levels (see [benchmarks](#numerical-accuracy-host_tested)).
- **Phase-agnostic and bit-honest**: any finite causal FIR is processed as given. Tap order, gain, phase and delay are preserved, with no hidden normalization or windowing. The one exception is that magnitudes below `2^-63` (≈ −379 dBFS) are flushed to zero to stay out of IEEE 754 subnormal arithmetic (see [Real-Time Guarantees](#real-time-guarantees-and-limits)).
- **Evidence-labelled claims**: `HOST_TESTED`, `CI_VERIFIED`, `CROSS_COMPILE_VERIFIED` and `DEVICE_VERIFIED` are kept separate. There are no synthetic cycle counts and no WCET promises. See the [adversarial review](./docs/REVIEW-2026-11-ADVERSARIAL.md).

---

## Quick Start: automatic

```rust
use rtconv_simd::auto::{AutoConvolver, AutoWorkspace, workspace_len};

// rePhase export: WAV (PCM 16/24/32, IEEE 32/64, mono/stereo), raw .bin (f32/f64) or text.
let fir: &[u8] = b"0.5\n0.25\n-0.125\n"; // e.g. include_bytes!("speaker_correction.wav")

// One const-sized workspace in the target's native element type (f32 or i16).
let mut ws = AutoWorkspace::<{ workspace_len(4096) }>::new();
let mut conv = AutoConvolver::from_bytes(fir, 0, ws.as_mut_slice()).unwrap();

let input = [1.0f32, 0.0, 0.0, 0.0];
let mut output = [0.0f32; 4];
conv.process_f32(&input, &mut output).unwrap(); // or process_i16 for I2S PCM
assert!((output[1] - 0.25).abs() < 1e-3);
println!("{:?}", conv.info()); // domain, engine, taps, latency = 0, gain shift, sample rate
```

Stereo artifacts use `AutoStereoConvolver` (planar `process_f32` / `process_i16` / `process_i32`, or `process_interleaved_i16` / `process_interleaved_i32` for I2S DMA buffers). A mono artifact is applied to both channels. See [`examples/auto_from_artifact.rs`](./examples/auto_from_artifact.rs).

| Target | Example chips | Native domain | Engines selected |
| :--- | :--- | :--- | :--- |
| `riscv32imac-unknown-none-elf` | **ESP32-C6**, ESP32-H2 | Q1.31 / BFP (no FPU) | `FixedQ31Direct` (to about 230 taps; Type I folding is off on RV32, where it is slower), `FixedQ31Hybrid` (to about 4,400 taps at 64-sample callbacks, block = callback length) or cost-optimized `FixedQ31NonUniform` (`B ≤ 1024`) beyond; all constants measured on the board (`DEVICE_VERIFIED`); opt-in and never selected automatically: the approximate `FixedQ31ApproxDirect` ([docs](./docs/Q31-APPROX-DIRECT.md)) |
| `riscv32imafc-unknown-none-elf` | **ESP32-P4** | `f32` (hardware FPU, scalar) | `Direct`, `Hybrid` (`B` = 32..=8192), or cost-optimized `NonUniform` |
| `thumbv6m-none-eabi`, `thumbv7m-none-eabi` | Cortex-M0/M3 | Q1.31 / BFP | as ESP32-C6 |
| any target with `native-q15` | compact profile | Q1.15 / BFP | `FixedQ15Direct` (≤ 128 taps) or cost-optimized `FixedQ15NonUniform` (`B ≤ 1024`) |
| `thumbv7em-none-eabihf` | Cortex-M4F/M7 | `f32` | as ESP32-P4 |
| x86-64 / AArch64 / WASM | desktop, mobile, web | `f32` + SIMD | as ESP32-P4 |

**How `AutoConvolver` chooses an engine.** For every candidate (direct, hybrid with a block `B`, cost-optimized non-uniform; in Q1.31 the burst hybrid) a per-target cost model predicts the mean cost of a callback and the cost of its **worst** callback, and by default it minimizes the worst one: that is what a real-time deadline sees, and a partitioned engine that is cheaper on average but concentrates its FFTs in a few callbacks misses deadlines first. The inputs are the filter length, the numeric domain, the compilation target (each target has a profile of constants fitted to measurements and labelled `DeviceVerified`, `HostOnly` or `Estimate`) and, optionally, `AutoHints`: the host callback length (default 64), the objective (`WorstCallback`, or `MeanLoad` for deeply buffered systems) and the stream sample rate (checked against the artifact's). `AutoConvolver::from_artifact_with`, `prepare_f32_with` and the `*_with` sizing functions take the hints; the calls without them behave as before. Measured, not assumed: on the ESP32-C6 the Q1.31 hybrid keeps a 256-to-600-tap filter inside the 64-sample, 48 kHz budget where the non-uniform engine did not (`docs/BENCHMARKS.md`, section 10), and on an AMD Ryzen 3 PRO 2300U the hybrid has the lower p99 callback up to about 128k taps.

The FPU is detected by `build.rs` from the target ISA string. Stable Rust does not expose the RISC-V `F` extension as a `cfg`. Without an FPU the native domain is Q1.31 (`NativeElem = i32`): 24/32-bit audio, 150–191 dB against an `f64` oracle. The `native-q15` feature selects the compact Q1.15 profile instead (`NativeElem = i16`, about half the workspace bytes, but 16-bit dynamic range, about 98 dB at best: not for professional audio); `native-q31` forces Q1.31 on any target. The numeric domain of an instance is the element type of its workspace (`f32`, `i32` or `i16`), so the user can always choose per instance; Q1.15 is never a default. FPU-less builds link no `f32` engine, no soft-float routine and no decimal-to-float table in the automatic layer (CI-guarded on the ESP32-C6 harness, both profiles).

---

## Convolution Engines

All core engines are mono; use one instance per channel, or the `auto` stereo wrapper.

| Engine | Feature | Numeric format | Latency | Best for |
| :--- | :--- | :--- | :---: | :--- |
| **`AutoConvolver` / `AutoStereoConvolver`** | `auto` (default) | `f32` with an FPU, Q1.31 without (Q1.15 only with `native-q15`) | `0` | Loading FIR artifacts with zero configuration |
| **`DirectConvolver`** | core | `f32` (SIMD / scalar) | `0` | Short FIRs (≲ 128 taps by the cost model), crossovers |
| **`UniformConvolver`** | core | `f32` (uniform 50 % overlap-save FDL) | `0`¹ | Block-aligned FFT convolution (`B ∈ {32..=8192}`) |
| **`MimoConvolver`** | core | `f32` (`P` inputs x `Q` outputs, shared transforms; `auto::crossover_from_artifact` loads one way per channel of a multi-channel artifact) | `0`¹ | Crossovers (1 input, N ways from a multi-channel artifact), binaural, true stereo; 1 forward FFT per input and 1 inverse per output instead of `P x Q` of each |
| **`HybridConvolver`** | core | `f32` (direct head + FDL tail, `SPREAD`) | `0` | Medium/long IRs on desktop and FPU MCUs (`B ∈ {32..=8192}`) |
| **`FixedQ31HybridConvolver`** | `fixed-q31` | Q1.31 (`i32`; exact direct head + BFP FFT tail, burst) | `0` | 24/32-bit audio on FPU-less MCUs and desktop (`B ∈ {32..=1024}`); no Q1.15 hybrid by design |
| **`NonUniformConvolver`** | `nonuniform` | `f32` (up to 8 causal stages) | `0` | Long IRs with cost-optimized schedules (`NonUniformPlan::optimize`, `B ∈ {32..=8192}`) |
| **`FixedQ15DirectConvolver`** | `fixed-q15` | Q1.15 (`i64` accumulator) | `0` | FPU-less MCUs, ≤ 1 LSB error, half the RAM of `f32` |
| **`FixedQ15UniformConvolver`** | `fixed-fft` | Q1.15 + BFP FFT/FDL | `0`¹ | Medium/long FIRs on FPU-less MCUs (`B ∈ {32..=1024}`) |
| **`FixedQ15NonUniformConvolver`** | `fixed-nonuniform` | Q1.15 + BFP NUPC | `0` | Zero-latency long FIRs on FPU-less MCUs (`B ∈ {32..=1024}`) |

¹ The output for an input block is produced in the same call. A host that delivers fewer than `B` samples per callback adds `B` samples of framing delay, which is why the hybrid and NUPC engines exist.

> **Large FFTs, Viterbi optimizer & time-distributed transforms (#14, #15, #16)**: every `f32` FFT backend supports `N ∈ {64..=16384}` (`B ∈ {32..=8192}`), `fft_q15` supports `N ∈ {64..=2048}` (`B ∈ {32..=1024}`), `NonUniformPlan::optimize` finds globally optimal causal NUPC schedules under `CostModel` and `ClearancePolicy` with zero heap allocation, and `SimdFixedFftBackend` / `fft_q15` time-distribute RFFT/CMAC/IFFT across each stage's causal clearance with power-of-two `2 * B_s` output delay rings. Remaining roadmap tracks (#17–#24) are documented in [`docs/ROADMAP.md`](./docs/ROADMAP.md).

---

## FIR Artifacts (`artifact` module, always available)

`FirArtifact::parse(bytes)` is zero-copy and borrows the slice. It detects the container and decodes on demand into `&mut [f32]` (`decode_f32`), `&mut [i16]` (`decode_q15`) or `&mut [i32]` (`decode_q31`). Integer PCM is converted to fixed point with integer arithmetic only, so no FPU is needed.

| Container | Encodings | Channels |
| :--- | :--- | :--- |
| RIFF/WAVE (`PCM`, `IEEE_FLOAT`, `WAVE_FORMAT_EXTENSIBLE`) | PCM `u8`/`i16`/`i24`/`i32`, IEEE `f32`/`f64` | any (interleaved) |
| Raw binary (`.bin`) | `f32`/`f64` auto-detected; explicit `i16`/`i24`/`i32`/`f32`/`f64` via `parse_raw` | explicit (rePhase writes mono) |
| Text (`.txt`/`.csv`) | decimal point or decimal comma; `#`, `*`, `%` and header lines skipped | columns = channels |

Typed errors (`ArtifactError`) cover truncation, unsupported formats, non-finite samples and misalignment. rePhase's export dialog is not formally specified. Every listed format is tested against fixtures synthesized from the RIFF specification (`tests/artifact_formats.rs`); no real rePhase file was available for testing.

---

## Feature Flags

| Feature | Enables | Adds `std`? |
| :--- | :--- | :---: |
| `auto` *(default)* | `AutoConvolver`, `AutoStereoConvolver`, `AutoWorkspace`; implies `fixed-nonuniform` | No |
| `native-q15` | Compact Q1.15 profile: forces the Q1.15 auto domain on any target, including FPU-less ones (half the RAM, 16-bit dynamic range; no Q1.31 engine compiled unless `fixed-q31`) | No |
| `native-q31` | Forces the Q1.31 auto domain on any target (already the FPU-less default; takes precedence over `native-q15`) | No |
| `approx-q31-direct` | **Opt-in, not bit-exact**: in the Q1.31 domain `AutoConvolver` runs the approximate `FixedQ31ApproxDirect` engine (about 2.7x faster on the ESP32-C6) for Type I filters up to 256 taps that it accepts; reported in `info().engine`. Features unify across a dependency graph, so a library should not enable it for its users ([docs](./docs/Q31-APPROX-DIRECT.md)) | No |
| `nonuniform` | `NonUniformConvolver`, `NonUniformPlan`, `NonUniformBudget`, `NonUniformScheduler` | No |
| `fixed-q15` | `FixedQ15DirectConvolver` and Q1.15 helpers | No |
| `fixed-fft` | BFP `rfft_q15_bfp_with_scratch` / `irfft_q15_bfp_with_scratch` (`N64..=N2048`, `1,026 B` ROM) and `FixedQ15UniformConvolver` | No |
| `fixed-nonuniform` | `FixedQ15NonUniformConvolver` | No |
| `fixed-q31` | `FixedQ31DirectConvolver` (FIR Type I folding), `FixedQ31UniformConvolver`, `FixedQ31HybridConvolver`, `FixedQ31NonUniformConvolver` on the 32-bit-mantissa BFP FFT core; `AutoElem for i32`, `AutoConvolver::process_i32` | No |
| `std` | Runtime CPU detection (`SimdBackend::detect()`) | Yes |
| `phastft` | Optional desktop `PhastFftBackend` (`phastft 0.4.1`, `N64..=N16384`) | Yes |

`--no-default-features` gives the minimal core (`Direct`, `Uniform`, `Hybrid`, the FFT backends and `artifact`). Every feature except `std`/`phastft` is `no_std` with no `alloc`.

```toml
[dependencies]
rtconv-simd = { git = "https://github.com/SM-Acoustics/rtconv-simd", branch = "main" }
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

`FixedQ31HybridConvolver` is the same head-plus-tail structure on `i32` taps and workspace: an exact `FixedQ31DirectConvolver` head and a `FixedQ31UniformConvolver` tail (`B = head_len = tail_block_size ∈ {32..=1024}`), 0 samples of latency for any host block size, output independent of how the host fragments the stream. Head and tail are each rounded once and summed with saturation, so the result is within 1 LSB of the tail transform error of the uniform engine (≥ 121 dB SNR at −40 dBFS in `tests/fixed_q31_hybrid.rs`). The tail runs as one burst per `B` samples (no `SPREAD`; use `FixedQ31NonUniformConvolver` where the per-callback deadline matters). There is no Q1.15 hybrid by design. `AutoConvolver` selects it by the cost model of the target (see below). A compiled example is in the type's rustdoc.

### Fixed-point NUPC from high-precision taps (FPU-less MCUs)

```rust
use rtconv_simd::{FixedQ15NonUniformConvolver, NonUniformPlan};

let ir_q31: Vec<i32> = (0..2048).map(|k| if k == 0 { i32::MAX / 2 } else { 1 << 16 }).collect();
let plan = NonUniformPlan::default_profile(ir_q31.len(), 32).unwrap();
let req = FixedQ15NonUniformConvolver::memory_requirements(&plan).unwrap();
let mut ws = vec![0i16; req.total_i16];
// Each FFT partition keeps its own block exponent (precise low-level tails).
let mut conv = FixedQ15NonUniformConvolver::prepare_q31(&ir_q31, plan, None, &mut ws).unwrap();
let mut out = [0i16; 32];
conv.process_block(&[1000i16; 32], &mut out).unwrap();
assert_eq!(conv.latency_samples(), 0);
```

More: [`examples/`](./examples) (`direct_fir`, `hybrid_convolution`, `nonuniform_convolution --features nonuniform`, `fixed_q15_direct --features fixed-q15`, `backend_selection --all-features`, `auto_from_artifact`).

---

## FFT Backends

| Backend | Feature | Precision | Supported `N` | SIMD transform | External scratch | ROM / Peak stack |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`MicroFftBackend`** | core | `f32` | `64..=16384` | No (radix-2 + Hermitian inverse) | `N` `f32` (`256 B`–`64 KiB`) | `16,380 B` ROM / `< 256 B` stack |
| **`SimdFixedFftBackend`** | core | `f32` | `64..=16384` | Yes (`fearless_simd`; scalar on RISC-V) | `N` `f32` (`256 B`–`64 KiB`) | `16,388 B` ROM / `< 256 B` stack |
| **`PhastFftBackend`** | `phastft` (`std`) | `f32` | `64..=16384` | Yes (`phastft 0.4.1`) | `N` `f32` (`256 B`–`64 KiB`) | precomputed planner / `< 256 B` stack |
| **`fft_q15` (BFP radix-2)** | `fixed-fft` | Q1.15 mantissa + `i8` exp | `64..=2048` | No (FPU-free `i32` butterflies) | `2N` `i32` / `4N` `i16` (`in ws`) | `1,026 B` ROM / `< 512 B` stack (engines) |

---

## Benchmarks & Numerical Verification

### Timing (`HOST_ONLY`)

Measured at 48 kHz, 32-sample blocks (`666.67 µs` budget); full GUM Type A uncertainty (`k = 2`) and tail percentile tables in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

- **Windows 11 / AMD Ryzen 3 PRO 2300U (pre-publication `0.2.0` milestone as baseline, `N ≤ 256`)**: `Hybrid(H128/T128) SPREAD` at 16,383 taps worst-phase p99 = **5.20 µs (0.78 % of budget)**.
- **Linux x86-64 / Intel Xeon 2.30 GHz (PR-A/B/C `#14`–`#16`, `N64..=N16384`, `SimdFixedFftBackend`, `n = 4096`)**:
  - `65,536` taps (`H = 32`, time-distributed NUPC): `NUPC optimized (Strategy1)` achieves **`8.78 ± 0.30 µs`** (`p95 = 15.12 µs`, `p99 = 39.79 µs` = `5.97%` of budget) on SSE2 — beating `Hybrid(H512/T512) SPREAD` (`8.84 ± 0.20 µs`, `p95 = 17.59 µs`) — and **`9.75 ± 0.38 µs`** (`p99 = 48.02 µs`) on AVX2+FMA; at `16,384` taps AVX2+FMA, `NUPC Strategy1` achieves **`p99 = 15.25 µs`** (`2.29%` of budget, beating `Hybrid(H512)` `15.62 µs`).
  - Deterministic sliding-window op-trace (`tests/time_distributed_fft.rs`): `Strategy1` peak/mean op ratio stays **`1.21×–1.76×`** across `4k–64k` taps (`2.69×` lower peak ops than monolithic at `64k`), while `2 * B_s` bitmask rings save `−21` to `−37 KiB` on large `f32` plans and `−16 KiB` scratch + `−75%` delay rings on high-offset `Q1.15` plans.
  - Isolated `RFFT + IFFT` (`N = 128..=8192`): `SimdFixedFft(AVX2)` reaches up to **`1.28×`** over zero-stack `MicroFftBackend` (`PhastFftBackend` reaches **`3.25×`**).

### Numerical accuracy (`HOST_TESTED`)

Measured with `tests/fft_backends_suite.rs`, `tests/adversarial_reference.rs`, `tests/aes17_audio_metrics.rs`, and `tests/auto_convolver.rs`.

- **FFT `f64` DFT oracle (`N64..=N16384`, all `f32` backends)**: forward SNR **`132.5–143.0 dB`**, roundtrip SNR **`131.9–140.1 dB`** (`> 120 dB` gate).
- **`f32` engines** (all backends, IR lengths `1..=131,072`, random host fragmentation `1..3·B`): SNR **`> 100 dB`** against an independent `f64` oracle (`131.77 dB` on 131,072-tap NUPC up to `N16384`).
- **AES17 (`997 Hz` @ `48 kHz`)**:
  - `f32` (`N512..=N16384`): SNR/THD+N **`127.9–135.9 dB`** across `−60 / −1 / 0 dBFS`, DR **`193.4–201.8 dB`** at `−60 dBFS`, zero overshoot.
  - `Q1.15` (`N64..=N2048`): at `−60 dBFS`, input-block BFP preserves **`97.87–98.65 dB` DR** (`0.00 dB` loss vs Q1.15 ceiling). Since issue #23 the engines transform with 32-bit mantissas (`fft_q31` core, ≥ `155 dB` oracle SNR); at `−1 dBFS` a pure tone is now limited by the 16-bit BFP storage of the partition spectra (`81.89 dB` unity impulse at `N=64`, previously `76.72 dB`), and a 4,096-tap rePhase-style FIR on noise reaches `82.36 dB` against an `85.18 dB` output-rounding ceiling (previously `72.00 dB`).
- **`FixedQ15Uniform` / `FixedQ15NonUniform`** (decaying 1,500-tap IR):

  | Input level | Partitioned | NonUniform | Q1.15 output-rounding ceiling |
  | :--- | ---: | ---: | ---: |
  | 0 dBFS | 68.75 dB | 69.58 dB | 70.38 dB |
  | −20 dBFS | 50.38 dB | 50.40 dB | 50.40 dB |
  | −40 dBFS | 30.53 dB | 30.53 dB | 30.53 dB |

- **4,096-tap linear-phase (rePhase-style) FIR, Q1.15 NUPC**: **`72.00 dB`** with `prepare_q31` per-partition coefficient exponents and convergent RNE rounding, vs. `64.56 dB` with Q1.15 taps. Reaching `> 90 dB` at large `N` in fixed point requires 32-bit BFP mantissas (#23).

---

## Real-Time Guarantees and Limits

- **Verified invariants (`HOST_ONLY`)**:
  - `#![no_std]` and `#![forbid(unsafe_code)]`.
  - 0 heap allocations or deallocations (standalone `harness = false` `GlobalAlloc` binary with a positive control), covering every `f32` (`N64..=N16384`) and Q1.15 (`N64..=N2048`) engine, artifact parsing, and `AutoConvolver`.
  - No locks, threads or I/O; bounded loops; typed `ConvError` / `ArtifactError` rejections; `< 512 B` peak stack across all engines.
  - **IEEE 754 subnormal guard.** Every `f32` engine flushes values below `simd_kernels::DENORMAL_GUARD = 2^-63` (≈ −379 dBFS) at its boundaries: inputs, coefficients, spectra, FDL slots, accumulators and outputs (`tests/denormal_guard.rs`, up to `N16384`).
    - Without the guard, on x86 without FTZ/DAZ, decaying or near-silent signals made `DirectConvolver` up to 80× slower and `HybridConvolver` up to 50× slower, and an f64 FIR with a deep tail made it 15× slower permanently.
    - With the guard, every case runs at the normal-signal cost (`benches/denormal_bench.rs`, [`docs/ROADMAP.md` §4](./docs/ROADMAP.md)).
- **Limits**:
  - Host benchmarks are not WCET certifications.
  - `NonUniformBudget` is an operation-count admission model, not a timing proof.
  - `FixedQ15NonUniformConvolver` now keeps its per-stage `i64` accumulators and FFT scratch inside the caller `&mut [i16]` workspace, keeping `instance_bytes` compact (`< 4 KiB`, still included in `NonUniformBudget` admission).
  - See [`docs/REALTIME_CONTRACT.md`](./docs/REALTIME_CONTRACT.md) and [`docs/MEMORY_MODEL.md`](./docs/MEMORY_MODEL.md).

---

## Platform Support & Verification Status

| Target | Build | Tests | Hardware | Numeric path |
| :--- | :--- | :--- | :---: | :--- |
| **Linux x86-64** | `CI_VERIFIED` (stable + MSRV 1.89.0) | `CI_VERIFIED` | `CI_HOST_ONLY` | SSE2/SSE4.2/AVX2+FMA + Q1.15/BFP |
| **Windows x86-64** (MSVC & GNU) | `CI_VERIFIED` + `HOST_TESTED` | `CI_VERIFIED` + `HOST_TESTED` | `HOST_ONLY` | as above |
| **macOS Apple Silicon** | `CI_VERIFIED` | `CI_VERIFIED` | `CI_HOST_ONLY` | NEON + Q1.15/BFP |
| **ESP32-C6** (`riscv32imac-unknown-none-elf`) | `CROSS_COMPILE_VERIFIED` (core, all no_std features, `hardware/esp32c6` harness, `hardware/esp32c6-embassy` firmware) | host mirror; 8/8 scenarios bit-exact on silicon (1 board, 2 runs) | numerics `DEVICE_VERIFIED`; real-time performance `FAIL` (2,048 taps: 2.2× the block budget on average, 2.9× worst block; [`docs/ESP32C6-DEVICE-RUN-2.md`](./docs/ESP32C6-DEVICE-RUN-2.md)) | Q1.31/BFP auto domain (Q1.15 compact profile) |
| **ESP32-P4** (`riscv32imafc-unknown-none-elf`) | `CROSS_COMPILE_VERIFIED` (core, all no_std features); `hardware/esp32p4-idf` firmware builds locally (ESP-IDF v6.1) | engines agree on silicon (0 ppm of the peak); `AutoConvolver` within 1.02 of the best measured candidate (cycles) | numerics and cycle counts `DEVICE_VERIFIED` on **one chip rev v1.3, 360 MHz** (Waveshare ESP32-P4-WIFI6-POE-ETH): a rev 3 chip (400 MHz) is another part; selection profile `DeviceVerified` | `f32` scalar (no PIE/RVV) |
| **Cortex-M4F/M7** (`thumbv7em-none-eabihf`) | `CROSS_COMPILE_VERIFIED` | `OPEN` | `NO` | `f32` scalar |
| **Cortex-M0** (`thumbv6m-none-eabi`) | `CROSS_COMPILE_VERIFIED` | `OPEN` | `NO` | Q1.15/BFP |
| **ARM64 bare-metal / WASM** | `CROSS_COMPILE_VERIFIED` | `OPEN` | `NO` | NEON / SIMD128 or fallback |

See [`docs/PORTABILITY.md`](./docs/PORTABILITY.md) and [`hardware/esp32c6/README.md`](./hardware/esp32c6/README.md).

---

## Documentation

- **Guides**: [`ARCHITECTURE`](./docs/ARCHITECTURE.md) · [`MEMORY_MODEL`](./docs/MEMORY_MODEL.md) · [`SIMD_BACKENDS`](./docs/SIMD_BACKENDS.md) · [`REALTIME_CONTRACT`](./docs/REALTIME_CONTRACT.md) · [`BENCHMARKS`](./docs/BENCHMARKS.md) · [`PORTABILITY`](./docs/PORTABILITY.md)
- **Review**: [`docs/REVIEW-2026-11-ADVERSARIAL.md`](./docs/REVIEW-2026-11-ADVERSARIAL.md) (findings, fixes, literature, residual risks)
- **History**: [`ROADMAP`](./docs/ROADMAP.md) · [`CHANGELOG`](./CHANGELOG.md) · work-order reports `docs/WO-RTCONV-004*.md`
- **Contributing**: [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md) · [`SECURITY.md`](./SECURITY.md)

## License

Licensed under the Mozilla Public License, version 2.0 ([`MPL-2.0`](./LICENSE)), a file-level copyleft: you may use `rtconv-simd` in any product, open or closed; if you distribute it you tell recipients where to get the source of its files, and if you modify one of its files you publish that modified file under the MPL. Files of your own that only use the crate stay yours.

Copyright 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors. Every file carries an SPDX header and the repository follows the [REUSE](https://reuse.software) specification (`reuse lint` runs in CI). The commits from 2026-11-22 to 2026-11-24 (the pre-publication milestones numbered 0.1.0 and 0.2.0) were `MIT OR Apache-2.0`; whoever cloned the repository then keeps those terms. The history, the authorship record and the basis for this change are in [`docs/LICENSING.md`](docs/LICENSING.md).
