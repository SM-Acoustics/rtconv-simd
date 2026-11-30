<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Design: a convolution crate for any filter, in any environment

**Status**: proposal with an assessment of the code as it is (2026-11-30). Nothing here changes behavior except where it says "done". It answers one question: *does `rtconv-simd` already behave as a plug-and-play convolution backend that does not know where it is embedded, or only as a consumer of FIR files?*

## 1. The answer, in one table

| Requirement | Verdict | Evidence |
| :--- | :--- | :--- |
| The backend does not know where it runs (desktop, MCU) | **Mostly yes**, one named exception | `#![no_std]`, no `alloc`, no clock, no thread, no I/O in `src/engine` and `src/dsp/fixed`; all memory is the caller's (`&mut [T]` workspaces); the SIMD level is a value (`SimdBackend`) passed in, never probed inside an engine. `tests/layering.rs` now fails if an engine, a fixed-point kernel or a parser names a CPU family, an operating system or a board. **The exception**: `FOLD_BY_DEFAULT` in `src/engine/direct/q31.rs` picks the default of `prepare` from `target_arch = "riscv32"` (folding a symmetric filter measured slower on the ESP32-C6); `prepare_folded` already takes the decision as a parameter |
| It delivers results according to the ecosystem | **Yes, through one layer** | `auto` (`SelectionProfile`, `AutoHints`) holds every platform-specific number as data: host SSE2/AVX2, ESP32-C6 Q1.31, ESP32-P4 `f32`, a generic profile. `build.rs` sets the native numeric domain from capabilities (`rtconv_no_fpu`, `rtconv_q31`), not from board names |
| Any source of coefficients, not only FIR files | **Partly** | The engines take `prepare_with(len, \|i\| tap(i), ..)` (a closure per tap) and `AutoConvolver::prepare_*_with` does too, so a generator works. But there is **no design layer**: nothing turns a parametric specification (bands, Q, gain) into taps, and no named abstraction for "a source of taps" |
| One interface for generic host code (an EQ plug-in written once) | **No** | There is no common trait for the engines. Each has its own `process_block` with its own sample type; `AutoConvolver` is an enum wrapper that hides them for the native domain only. Code that wants "any convolver over `f32`" cannot be written |
| Live parameter changes without a click (the knob of a parametric EQ) | **Only for one engine** | `FilterBank` + `UniformConvolver::process_block_crossfade` (`f32`, uniform engine). Hybrid, non-uniform, direct and every fixed-point engine have no exchange (issue #17) |
| The selection respects the caller's constraints | **Partly** | The cost model picks the cheapest engine by mean or worst callback; it did not refuse a filter that misses a deadline. `select_*_within` (done, `tests/auto_admission.rs`) now returns `None`; memory is already a typed refusal at `prepare` (`WorkspaceTooSmall`); latency and error bounds are not constraints yet |
| The files are one input among several | **Yes in code, no in the README** | `formats` is a separate module with no dependency on an engine; the README and the examples lead with files |

So: the **engine side satisfies the proposal**; the **input side (design, sources) and the generic-interface side do not exist yet**. The crate is a good backend and a thin front end.

## 2. A note on what a "parametric FIR EQ" asks of a convolution backend

A minimum-order IIR biquad cascade realizes a parametric EQ at a few multiplications per sample. A FIR EQ is chosen for what the biquads cannot give: **linear phase** (no phase distortion, no ringing asymmetry), exact magnitude on a measured target, or a response that is not rational (a room-correction target, a crossover with a prescribed phase). The price is length: resolving a 30 Hz band at 48 kHz asks for on the order of `fs / bandwidth` taps, thousands, and a linear-phase filter of `N` taps has a group delay of `(N − 1) / 2` samples that no engine can remove. Three consequences for the design:

1. **Design is a control-rate task, convolution an audio-rate task.** Designing taps needs FFTs, logs and scratch memory; it runs off the audio thread and hands the result over. The convolution engine must never call it.
2. **The latency of the filter belongs to the designer, the latency of the engine to the engine.** Both must be reported and added by the host. Today `latency_samples()` reports only the engine.
3. **The platform decides whether a FIR EQ is possible at all.** On the ESP32-C6 the Q1.31 engines miss the 48 kHz budget from 1,024 taps at 64-sample callbacks (`docs/BENCHMARKS.md`), so a 3,000-tap EQ is not a configuration there; the admission check above says so instead of discovering it as an underrun.

## 3. Proposed organization

Dependencies point only downward. Each layer is a module today (feature-gated where it is optional) and can become a crate later without changing the rule.

```text
  host adapters (never in the crate)     cpal / ASIO / JACK / ESP-IDF / Embassy / a DAW plug-in
        |   own: the thread, the clock, the hand-off, the sample format of the device
        v
  L3  sources     formats (FirArtifact: WAV, raw, text)        design (new): parametric EQ, crossover, shelves
        |   produce: a FilterSource (len + tap(i)) in the caller's scratch, off the audio thread
        v
  L2  selection   auto: SelectionProfile (data) + Constraints (deadline, memory, latency)  ->  Plan or Infeasible
        |   consumes: a profile it is given; the built-in profiles are data tables, not logic
        v
  L1  engines     Direct, Uniform, Hybrid, NUPC, MIMO, FilterBank, fixed-point twins    +   BlockProcessor<T>
        |   consume: a FilterSource, a workspace, a SimdBackend, a FftBackend
        v
  L0  kernels     SimdBackend, FftBackend (SIMD, microfft, phastft), fixed FFT, flush_tiny
```

### Rules (each one has, or gets, a test)

| Rule | Check |
| :--- | :--- |
| L0 and L1 do not name a CPU family, an OS or a board; platform differences arrive as a value or a capability cfg | `tests/layering.rs` (done; one listed exception) |
| Only L2 (and `plan`) mention a built-in profile | `tests/layering.rs` (done) |
| No allocation, no clock, no I/O, no panic reachable from the audio path | `tests/no_alloc_rt.rs`, `tests/panic_free_source.rs` (done) |
| A design call never runs inside `process_block` | by signature: designers take `&mut` scratch and no engine reference |
| Every constraint a caller states has a typed refusal | `WorkspaceTooSmall` (done), `select_*_within` (done), latency and error bound (open) |

### The three small interfaces that are missing

These are sketches to agree on, not committed names.

```rust
/// A source of `len()` taps. No allocation, no I/O; may compute on demand.
pub trait FilterSource {
    fn len(&self) -> usize;
    fn tap(&self, i: usize) -> f32;          // Q1.31 / Q1.15 twins by adapter, as `prepare_with` does today
    fn latency_samples(&self) -> usize { 0 } // group delay of the filter itself ((N-1)/2 when linear phase)
}

/// What a host needs to run any engine without knowing which.
pub trait BlockProcessor<T: Copy> {
    fn process_block(&mut self, input: &[T], output: &mut [T]) -> Result<(), ConvError>;
    fn reset(&mut self);
    fn latency_samples(&self) -> usize;
}

/// What a platform adds to a request. `profile` is data; `simd` is a capability.
pub struct Environment<'p> {
    pub simd: SimdBackend,
    pub profile: &'p SelectionProfile,
    pub deadline_units: Option<u64>,     // in the profile's unit (ns or cycles)
    pub workspace_words: Option<usize>,
    pub max_latency_samples: Option<usize>,
}
```

`prepare_with(len, |i| ..)` is already the closure form of `FilterSource`; the trait names it, lets `FirArtifact`, a designer and a plain slice implement it, and gives the selection layer one thing to size. `BlockProcessor` is a trait over the existing methods; it adds no code to an engine, so it costs nothing on the ESP32-C6 (whose size budget has 286 bytes of margin, `docs/RELEASE_READINESS.md`).

### The design layer (new, optional, off by default)

`design::parametric_eq(bands, fs, &mut taps, &mut scratch)`:

1. Each band (peaking, low/high shelf, high/low pass) gives a magnitude from the closed form of its analog prototype mapped to the digital grid; the cascade multiplies them (closed form, needs only `libm`).
2. Linear phase: sample the target magnitude on an `N`-point grid, inverse real FFT with the `FftBackend` the caller supplies, window (Kaiser or Hann), keep `N` taps. Minimum phase (lower latency, asymmetric ringing): the cepstral method, two more FFTs and a `log`.
3. The caller supplies the scratch (`&mut [f32]`), the function returns the filter's own latency, the result is a `FilterSource`.
4. The accuracy claim is a test: the magnitude of the designed taps, measured by an exact DFT, against the analytic target, with the error bound stated.

### Live parameter changes

The path exists for one engine and is the model for the rest: a control thread designs into a spare buffer, `FilterBank::prepare` computes the spectra, the audio callback calls `process_block_crossfade`, and after the exchanged block the bank holds the previous filter. Extending it (issue #17) in the order that serves an EQ: the hybrid (short head cross-fades in the time domain, the tail as today), then the direct engine (two instances, twice the cost, trivially correct), then the Q1.31 uniform engine. Until then the documentation must say that a live EQ on a fixed-point or hybrid configuration needs two instances and a host-side cross-fade.

## 4. What I would not do now

- **Split into several crates before 0.1.0 is published.** Nobody uses the crate yet and a split is easy to do later; the layering rule and its test give the same protection today. The split that matters is the licensing one, and it follows the same line: L0-L3 stay `MPL-2.0` in the public crate, and anything commercial lives in a separate product that depends on it (`docs/LICENSING.md`).
- **Add a design layer to the default build.** It must be off by default and absent from the ESP32-C6 harness: the C6 size budget has 286 bytes of margin.
- **Make the engines generic over a platform trait.** The platform is already data (a profile) and a capability (a cfg); a trait would put a vtable or a generic parameter where today there is a table.

## 5. Order of work

Each step is a pull request that adds no behavior to the audio path and can be reverted alone.

1. `tests/layering.rs` and this page (**done**).
2. `select_*_within` (**done**) and an `Environment`-style wrapper if the three-field constraint set proves right.
3. `BlockProcessor<T>` for every engine; `FilterSource` for slices, closures and `FirArtifact` channels; `AutoConvolver::prepare_from(source)`.
4. Move `FOLD_BY_DEFAULT` into the selection profile (the `prepare` default for `riscv32` must keep its measured behavior; verify on the C6 guards).
5. `design` module, parametric EQ first, with the exact-DFT test.
6. Filter exchange for the hybrid and the direct engine (issue #17).
7. README: lead with "a convolution backend", show the EQ path, keep the file path as one source among several.

## 6. Decisions for the maintainer

- Names and shape of `FilterSource`, `BlockProcessor`, `Environment` (this page proposes, it does not decide).
- Whether the design layer is a module behind a feature or a second crate from the start.
- Whether `FOLD_BY_DEFAULT` stays as a listed exception until after 0.1.0 (it is the only place where a portable layer names a target).
