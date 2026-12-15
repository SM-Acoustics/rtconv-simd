<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Architecture (`docs/ARCHITECTURE.md`)

## 1. What this crate is

`rtconv-simd` is a real-time FIR convolution **engine**. It turns an impulse response and a stream of samples into a stream of samples, with caller-owned memory and no knowledge of what embeds it. It is not a plugin, an equalizer, a file player or a framework; those are applications built on top of it.

In the SM-Acoustics layered model (`SM-ENG-001`, *Proposed v1*) the crate sits at **L1 (Portable DSP Algorithms)**: no dependency on ESP-IDF, FreeRTOS, a HAL, OS audio drivers, MIDI, USB, networking, file I/O or GUI frameworks. The optional bare-metal validation harness and firmware live in independent packages under `hardware/`.

## 2. Scope

| In scope | Out of scope: it belongs to the application that uses the engine |
| :--- | :--- |
| convolution engines (direct, uniform, hybrid, non-uniform) in `f32`, Q1.31 and Q1.15 | plugin formats (CLAP, VST3, AU) and host or DAW integration |
| the partition planner and its cost models | graphical interfaces, audio device I/O, presets and state persistence |
| FFT backends, SIMD kernels, block-floating-point fixed-point cores | filter design (EQ band synthesis, minimum or linear phase) |
| workspace sizing, latency and capability reporting | threads, workers, lock-free queues, a clock, any OS service |
| optional adapters that decode filter files into coefficients | deciding *when* a filter changes and how a change is faded in the product |

**What a product does with the engine.** A parametric FIR equalizer, for example, designs its FIR itself (with whatever method it prefers), hands the coefficients to an engine through `prepare` on a control thread, runs `process_block` on the audio thread, reads `Capabilities::latency_samples` to report latency to its host, and owns the policy for swapping filters. The engine contributes the convolution and the guarantees around it (zero allocation, bounded work, reported latency); it contributes nothing about plugins or interfaces.

## 3. Layers and dependency rules

```
        auto            optional zero-config policy (feature `auto`)
         |
       engine           algorithm x numeric domain
        /    \
     plan     \         partition planning shared by the non-uniform engines
        \      \
          dsp           transforms, kernels, SIMD backend selection
           |
         error          ConvError

   formats              optional file adapters, used only by `auto`
```

An arrow means "may import". The rules are checked in CI by [`scripts/check-layering.py`](../scripts/check-layering.py), whose `--self-test` proves that it rejects upward imports, root-facade imports and legacy-path imports:

1. `dsp` imports only `error`; `plan` imports `dsp` and `error`; `engine` imports `plan`, `dsp` and `error`; `auto` may import everything; `formats` imports nothing.
2. Internal code imports from the canonical layer module, never through the crate-root facade (`crate::ConvError`) or a legacy path (`crate::fixed`, `crate::nonuniform`). `lib.rs` contains no logic: it is the public facade.
3. Nothing below `auto` reads a clock, spawns a thread, touches a file or allocates. This is enforced by `#![no_std]`, the absence of `alloc` and the `no_alloc_rt` harness; the library has no `std::time`, `std::thread` or `std::fs` use outside `#[cfg(test)]`.

### How the engine stays unaware of where it runs

It delivers results according to the ecosystem it was built for or detects, never according to an application's instructions:

- **Compile time**: `build.rs` classifies the target (`cfg(rtconv_no_fpu)`, `cfg(rtconv_q31)`) from the target ISA string and Cargo features, so the automatic numeric domain follows the hardware and the user's configuration: `f32` with an FPU, Q1.31 (`i32`) without one or under `auto-q31`. Legacy Q1.15 engines are opt-in only via their explicit manual constructors (`q15` / `q15-fft` / `q15-nonuniform`) and are never compiled into `auto`. `tests/default_domain.rs` pins this policy.
- **Features**: `nonuniform`, `fixed-*`, `q31-approx-direct` add code; none changes what another layer is allowed to know.
- **Run time, optional**: with `std`, `Backend::auto()` probes the CPU once at preparation time (`rtcore_dsp::Backend::auto()`); without it the compile-time baseline is used. The probe is made by the caller at setup and never inside `process_*`.
- **Memory**: every buffer is a caller slice sized by checked arithmetic or by a `const fn`; the caller decides whether it is static, stack or heap.
- **Cost models are data**: `plan::optimizer::CostModel` presets describe a core (ESP32-C6, ESP32-P4, x86); selecting one is the caller's or `auto`'s decision.

## 4. Crate layout

```
src/
├── lib.rs                facade: crate docs, root re-exports, and `fft`/`q31`/`q15`/`nonuniform` modules
├── error.rs              ConvError
├── engine/               ALGORITHM x NUMERIC DOMAIN
│   ├── mod.rs            EngineKind, Capabilities
│   ├── direct/           f32.rs  q15.rs  q31.rs  q31_approx.rs
│   ├── uniform/          f32/{mod,exchange,process}.rs  mimo/{mod,process}.rs  q15.rs  q31.rs
│   ├── hybrid/           f32.rs  q31.rs
│   └── nonuniform/       f32.rs  stages/{mod,fdl}.rs  q15/{mod,layout,process}.rs  q31/{mod,layout,process}.rs
├── plan/                 spec/{mod,budget}.rs  optimizer/{mod,cost_model,cost_models,dp,block_mode,f32_scratch,integer_model,presets}.rs  scheduler.rs  memory.rs
├── dsp/                  fft/mod.rs  simd_kernels/{mod,lane,dot,cmac_basic,cmac_fdl_scalar,cmac_fdl_simd,cmac_fdl_tiled}.rs
│   └── fixed/            q15.rs  q31.rs  block_float.rs  spectral.rs
├── auto/                 mod.rs  elem.rs  workspace.rs  convolver.rs  process.rs  in_place.rs  stereo.rs  crossover.rs  select/
└── formats/              artifact/{mod,error,decode,raw,text,wav}.rs  numconv/{mod,decimal,ieee}.rs
```

The two axes of the crate are the **algorithm** (the folder under `engine/`) and the **numeric domain** (the file: `f32.rs`, `q15.rs`, `q31.rs`). Adding a domain to an algorithm is adding a file; adding an algorithm is adding a folder.

### Component notes

- `build.rs`: FPU classification plus build-time generation of the twiddle ROMs (IEEE 754 round-to-nearest-even from `f64`): Q1.15 `[i16; 513]` (`1,026 B`) and Q1.31 `[i32; 513]` (`2,052 B`).
- `error.rs`: typed `ConvError` implementing `core::error::Error`; `UnsupportedFilter` is the typed refusal of engines that will not degrade silently.
- `dsp::Backend`: re-export of `rtcore_dsp::Backend`, the SIMD instruction set chosen once at setup (`scalar`, `baseline`, `auto()`, explicit `try_sse2/sse4_2/avx2/avx512`).
- `dsp/simd_kernels/`: modularized scalar and SIMD dot-product (`dot.rs`) and split-complex (SoA) CMAC kernels (`cmac_basic.rs`, `cmac_fdl_scalar.rs`, `cmac_fdl_simd.rs`, `cmac_fdl_tiled.rs`), written once as `rtcore_dsp::simd::Kernel`s over the sealed `Isa` / `FloatVec` port (`lane.rs` holds the native-width helpers), so no SIMD library type appears in this crate.
- `dsp/fft/`: the `FftEngine` port the engines own (optional zero-extra-RAM staged transforms; method names follow `rtfft`), `size_for_block`, and its implementation for `rtfft::RtFft`; `FftSize` (`N64..=N16384`) and `RtFft` are re-exported from `rtfft`.
- `RtFft` (from `rtfft`, `N64..=N16384`): `N/2`-point complex FFT for real input; zero-extra-scratch Stockham auto-sort Radix-4/8 with fused output interleaving for monolithic transforms, and cache-friendly SIMD in-place DIT staged steps (`log2(N) - 1` per transform, `0 B` extra RAM, SNR > 125 dB agreement with monolithic and bit-exact determinism within each path). ROM (`163,616 B` default AoSoA-4/packed ROM or `16,388 B` compact quarter-wave ROM under `compact-fft-rom`).
- `dsp/fixed/`: no FFT of its own since 0.2. The fixed-point engines call `rtfft::q31::raw` (`rtfft` feature `q31`, enabled by `q31`, `auto` and `q15-fft`): radix-4 BFP-32, `i32` mantissas × Q1.31 twiddles, one RNE per product, per-pass headroom detection, real-input packing, staged in `floor(log2(N) / 2) + 1` steps, over `[i32]` and packed `[i16]` words. This module keeps `spectral.rs` (shared partition transform, guard-bit exact `i64` CMAC, in-place accumulator normalization), `block_float.rs` (crate-private block-floating-point primitives and per-partition tap quantization), `q31.rs` (Q1.31 conversion helpers re-exported from `rtcore_dsp::fixed::q31`) and the opt-in `q15.rs` (`q15`).
- `engine/direct/`: `f32` reverse-indexed circular buffer with unit-stride SIMD dot product (and zero-alloc `process_in_place`); `q15` with an `i64` accumulator; `q31` exact (FIR Type I folding only where it is faster, not on `riscv32`); `q31_approx` opt-in, not bit-exact (`docs/Q31-APPROX-DIRECT.md`).
- `engine/uniform/mimo/` (`f32`): the same FDL generalized to `P` inputs and `Q` outputs, one spectral delay line per input and one spectrum set per path, so every input block is transformed once and every output block once (a single-input crossover is bit-identical to independent instances); `MimoConfig::workspace_len` is the `const fn` sizing.
- `engine/uniform/`: 50 % overlap-save uniform FDL, `block_size` in `32..=8192` (`f32`) or `32..=1024` (fixed point), plus zero-alloc `process_in_place`; the time-distributed helpers are what the non-uniform engines build on.
- `engine/hybrid/`: direct head plus uniform FFT tail with `head_len == tail_block_size`, 0-sample latency. `f32` has optional `TailMode::{Burst, Spread}` and `process_in_place`; `q31` (feature `q31`) is burst-only; head and tail are each rounded once to a wide value, added, and saturated once, so the sum is within 1 LSB of the uniform engine's own error and a partial sum outside the range cannot clip an in-range total. There is deliberately no `q15` hybrid (16-bit resolution); `auto` selects the Q1.31 hybrid by the cost model of the target (fitted to the ESP32-C6 sweep).
- `plan/` (feature `nonuniform`): see the three planes below.
- `auto/` (feature `auto`): see the automatic layer below (`Convolver`, `StereoConvolver`, `Workspace`, `Hints`, `Objective`, `Domain`, `SelectedEngine`, `ConvolverInfo`).
- `formats/`: zero-copy `Fir` over RIFF/WAVE, raw binary and text (`artifact/`), decoding to `f32`, Q1.15 or Q1.31 with integer-only paths (`numconv/`).

## 5. Naming conventions

- Folder under `engine/` = the **algorithm**: `direct`, `uniform`, `hybrid`, `nonuniform`. *Uniform* and *non-uniform* are the two partitioning families; `partitioned` was the old name of the uniform one and is not used any more.
- File = the **numeric domain**: `f32.rs`, `q15.rs`, `q31.rs`, plus a suffix for a variant of the same domain (`q31_approx.rs`).
- Public types: `<Algorithm>Convolver` for `f32` (`DirectConvolver`, `UniformConvolver`, `HybridConvolver`, `NonUniformConvolver`) and `<Domain><Algorithm>Convolver` for fixed point (`Q31UniformConvolver`, `Q15DirectConvolver`), with companions `...Config`, `...Capabilities`, `...MemoryReq`; FFT backends and low-level modules live under `rtconv_simd::{fft, q31, q15, nonuniform}` (`RtFft`); the fixed-point FFTs and their staged states (`Q31StagedFftState`, `Q15StagedFftState`) live in `rtfft::{q31, q15}`, reserving `Native` strictly for FFI crates.
- The crate root focuses on common everyday types (`Convolver`, `StereoConvolver`, `Workspace`, `Fir`, `FirError`, `DirectConvolver`, `UniformConvolver`, `HybridConvolver`, `NonUniformConvolver`, `MimoConvolver`, `FilterBank`, `ConvError`), while domain/low-level namespaces sit cleanly in `rtconv_simd::{fft, q31, q15, nonuniform}`.
- Exactness is part of the name: an engine that is not bit-exact says so (`...Approx...`) and is never chosen implicitly (only the `q31-approx-direct` feature lets `auto` pick it).

## 6. Features by layer

| Feature | Adds | Layer |
| :--- | :--- | :--- |
| *(none)* | `f32` direct, uniform and hybrid engines, the `FftEngine` port over `rtfft::RtFft`, `formats` | `engine`, `dsp`, `formats` |
| `nonuniform` | `f32` non-uniform engine and the whole `plan` layer | `plan`, `engine` |
| `q31` | Q1.31 engines (`Q31*`) and Q1.31 helpers; implies `nonuniform`, `rtfft/q31` (enabled automatically on FPU-less targets by `auto`, zero Q1.15 dependency) | `engine`, `dsp::fixed` |
| `q15`, `q15-fft`, `q15-nonuniform` | Manual Q1.15 direct, uniform and non-uniform engines (`Q15*`); `q15-fft` enables `rtfft/q31` for their transforms (the standalone Q1.15 FFT is `rtfft::q15`) | `engine`, `dsp::fixed` |
| `auto` *(default)* | `Convolver`, `StereoConvolver`, `Workspace` (`f32` with FPU, Q1.31 without FPU); implies `nonuniform` and `rtfft/q31` (Cargo cannot select a feature by FPU, so FPU builds compile but never link the Q1.31 FFT; zero Q1.15 dependency) | `auto` |
| `auto-q31` | force Q1.31 as the native domain of `auto` on FPU hosts | `auto` |
| `q31-approx-direct` | `auto` may pick the approximate Q1.31 direct engine | `auto` |
| `std` | runtime CPU probe | `dsp` |

## 7. Three-plane non-uniform architecture

`NonUniformConvolver` (`f32`), `Q15NonUniformConvolver` and `Q31NonUniformConvolver` share the same planning and streaming contracts with no logic duplication:

1. **Planning plane (`plan/spec.rs`, `plan/optimizer.rs`)**: representation-independent stage validation (`1..=8` contiguous stages), strict zero-latency causality (`D_s >= B_s` for every FDL stage), `NonUniformBudget` admission control (`WithinKnownBounds` / `Exceeded` / `Unverified`), the default multi-stage profile, and the zero-allocation Garcia/Wefers Viterbi partition optimizer (`CostModel`, `ClearancePolicy`, `NonUniformPlan::optimize`, `optimize_block_mode`, zero-scratch MCU presets `preset_esp32_p4_f32` and `preset_esp32_c6_q31`).
2. **Streaming plane (`plan/scheduler.rs`)**: sample-time `NonUniformScheduler` with clearance deferral (`defer_s = slack_s.saturating_sub(B_s - 1)`), periodic ceiling distribution across RFFT stages, CMAC partition ranges and IFFT stages (`StageWorkItem`), deterministic per-item operation accounting (`stage_work_item_ops`), power-of-two `2 * B_s` output delay rings, one shared real input history ring and `deadline_misses()` telemetry.
3. **Numeric plane (`engine/nonuniform/`)**: `f32.rs` and `stages/` (direct head plus `FftEngine` overlap-save FDL stages, in-place staged RFFT/IFFT through `RtFft`, monolithic fallback for the other backends); `q15/` (`i64`-accumulated Q1.15 head, time-distributed in-place BFP FFT/IFFT from `rtfft::q31`, exponent-aligned `i64` CMAC, Q1.23 output rings, one convergent rounding); `q31/` (the same on Q1.31).

`plan::memory` sizes the workspace of a plan (`NonUniformMemoryReq`).

## 8. Automatic layer (`auto/`)

1. **Domain plane (`build.rs` -> `cfg(rtconv_no_fpu)`)**: compile-time FPU classification from the target ISA string (stable Rust does not expose RISC-V `F` as a cfg).
2. **Policy plane** (`auto/select/`): one `SelectionProfile` per target, built on the kernel tables of `CostModel` plus engine-level terms (affine direct cost, hybrid per-callback overhead, the NUPC scheduler's per-sample cost, a per-partition correction). Every candidate (`Direct`, `Hybrid(B)`, Strategy-2 `NonUniform`; for Q1.31 the burst `Q31Hybrid`) gets a predicted **mean** and **worst-callback** cost per host callback; the default objective is the worst callback (`Objective::WorstCallback`), `MeanLoad` is the alternative. Optional `Hints` (callback length, objective, stream rate) refine it; the defaults reproduce the zero-configuration behavior. Each profile carries a `Provenance` (`DeviceVerified`, `HostOnly`, `Estimate`) and `tests/auto_cost_model.rs` checks its predictions against the recorded measurements, not against timing. Planning runs in place inside the caller's workspace.
3. **Sizing**: `const fn` workspace sizes (`workspace_len`, `engine_len_*`, `workspace_len_*`, and the `*_with(hints)` forms): exact for the direct and hybrid engines and an upper bound by construction for the non-uniform ones (verified exhaustively up to 20,000 taps, not proved formally). `workspace_len_*(n)` covers every engine the selection can pick for a filter of up to `n` taps (sampled at about 3 % steps, and checked exhaustively up to 20,000 taps in `tests/auto_hints.rs`), so one `static` array fits any choice.
4. **Input**: `Convolver::prepare_*` take plain coefficients; `Convolver::from_bytes` additionally decodes a filter file through `formats`.

## 9. Migration map (removed legacy paths and pre-1.0 renames)

`src/legacy.rs` and `EngineKind::Partitioned` have been removed ahead of 1.0. Use only the canonical crate-root re-exports and canonical layer paths below:

| Removed / Former | Canonical |
| :--- | :--- |
| `partitioned` (module), `PartitionedConvolver`, `PartitionedConfig`, `*MemoryRequirements` | `engine::uniform::f32`, `UniformConvolver`, `UniformConfig`, `*MemoryReq` (also re-exported at root) |
| `fixed::partitioned`, `FixedQ15Partitioned*`, `FixedQ15*` | `rtconv_simd::q15::{Q15Uniform*, Q15*}` |
| `fixed::q31_partitioned`, `FixedQ31Partitioned*`, `FixedQ31*` | `rtconv_simd::q31::{Q31Uniform*, Q31*}` |
| `SimdFixedFftBackend`, `SimdFft`, `MicroFftBackend`, `FixedQ31StagedFftState`, `FixedStagedFftState` | `rtconv_simd::fft::RtFft` (from `rtfft`), `rtfft::q31::Q31StagedFftState`, `rtfft::q15::Q15StagedFftState` |
| `AutoConvolver`, `AutoStereoConvolver`, `AutoWorkspace`, `AutoHints`, `AutoObjective`, `AutoInfo`, `NumericDomain`, `AutoEngine` | `Convolver`, `StereoConvolver`, `Workspace`, `Hints`, `Objective`, `ConvolverInfo`, `Domain`, `SelectedEngine` |
| `FirArtifact`, `ArtifactError`, `prepare_with_tail_spreading` | `Fir`, `FirError`, `prepare_with_tail_mode(..., TailMode::{Burst, Spread})` |
| `preset_esp32_c6_q15`, `CostModel::esp32_c6_q15_estimate` | `preset_esp32_c6_q31`, `CostModel::esp32_c6_q31_estimate` |
| Features `fixed-fft-q31`, `fixed-q31`, `native-q31`, `approx-q31-direct`, `fixed-q15`, `fixed-fft`, `fixed-nonuniform` | `q31-fft` (removed in 0.2), `q31`, `auto-q31`, `q31-approx-direct`, `q15`, `q15-fft`, `q15-nonuniform` |
| `EngineKind::Partitioned` | `EngineKind::Uniform` |
| `direct`, `hybrid` | `engine::direct::f32`, `engine::hybrid::f32` |
| `fixed::direct`, `fixed::q31_direct`, `fixed::q31_direct_approx` | `engine::direct::q15`, `engine::direct::q31`, `engine::direct::q31_approx` |
| `fixed::nonuniform`, `fixed::q31_nonuniform` | `engine::nonuniform::q15`, `engine::nonuniform::q31` |
| `nonuniform::{plan, optimizer, scheduler, memory}` | `plan::{spec, optimizer, scheduler, memory}` |
| `nonuniform::NonUniformConvolver` | `engine::nonuniform::NonUniformConvolver` |
| `fft`, `simd_fft`, `simd_kernels` | `dsp::fft`, `dsp::simd_kernels` |
| `MicroFft`, `RtFftPlan`, `fft::Level`, `dsp::backend`, `dsp::simd_fft`, `FftSize::from_block_size`, `FftEngine::rfft_*` / `staged_*_steps` / `scratch_len_f32` / `is_simd_accelerated` (0.2) | the scalar `RtFft` (`RtFft::scalar()`), `rtfft::RtFftPlan`, `Backend`, `dsp::Backend`, `rtfft`, `fft::size_for_block`, `FftEngine::{forward, inverse, forward_step, inverse_step, forward_steps, inverse_steps, scratch_len, is_simd}` |
| `fixed::{q15, block_float, fft_q15}` | `dsp::fixed::q15` (`block_float` is crate-private and `fft_q15` was removed in 0.2) |
| `q31::fft`, `q15::fft`, `dsp::fixed::{fft_q31, fft_q15}`, feature `q31-fft`, `cfg(rtconv_fft_q31)` (0.2) | `rtfft::q31` / `rtfft::q15` (radix-4 Q1.31; the engines use `rtfft::q31::raw`), Q1.31 helpers in `rtconv_simd::q31` |
| `artifact` | `formats::artifact` (`Fir`, `FirError`) |
| `SimdBackend`, `Capabilities`, `EngineKind` | `fft::Backend` / `dsp::Backend` (`rtcore_dsp::Backend`), `engine::{Capabilities, EngineKind}` |

## 10. Known debts and proposed next phases

These are **proposals**, not commitments; each one is a separate change.

1. **Phase 2: make `formats` truly optional.** `ConvError::Artifact(ArtifactError)` makes the core error type know the file-format layer (the one allowed edge in `check-layering.py`). Gate that variant and `formats` behind a feature that `auto` implies, so `--no-default-features` is a pure engine with no file parsing.
2. **Phase 2: owned storage behind `alloc`.** The engines borrow a `&'a mut` workspace, so a consumer that wants a self-contained engine must build a self-referential struct with `unsafe` (a downstream FIR-EQ prototype did exactly that, with an `unsafe impl Send`). A safe `Owned*` facade under an `alloc` feature would fix this once, upstream, and keep the `no_std` core untouched.
3. **Phase 3: latency-aware filter exchange.** Replacing a filter while streaming needs an engine-level primitive that knows each engine's `latency_samples` and aligns paths of different latency before fading (issue #17). The same downstream prototype mixed a linear-phase and a minimum-phase path without aligning them. This belongs in the engine because only the engine knows its own latency; the *policy* (when, how long) stays with the product.
4. **Independent audit of any `unsafe` a consumer adds around the engines.** The library itself is `#![forbid(unsafe_code)]`.
