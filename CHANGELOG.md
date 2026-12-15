<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Changelog

All notable changes to `rtconv-simd` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - unreleased

The FFT and the numeric primitives leave the convolution engine: SIMD comes from the `rtcore-dsp 0.2` port and transforms from `rtfft`, both behind contracts this crate owns. Breaking, by design (pre-1.0).

### Changed
- **One FFT port, owned by the engines:** `fft::FftEngine` keeps its shape and takes the method names of `rtfft`: `rfft_forward` → `forward`, `rfft_inverse` → `inverse`, `rfft_forward_step` / `rfft_inverse_step` → `forward_step` / `inverse_step`, `supports_staged_fft` → `supports_staged`, `staged_forward_steps` / `staged_inverse_steps` → `forward_steps` / `inverse_steps`, `scratch_len_f32` → `scratch_len`, `is_simd_accelerated` → `is_simd`. It is implemented directly for `rtfft::RtFft` (no wrapper type).
- **`RtFft` and `FftSize` are `rtfft`'s own types**, re-exported from `fft`: `RtFft::new(backend)` → `RtFft::with_backend(backend.into())`, `RtFft::auto()` → `RtFft::new()`, `RtFft::rom_table_bytes()` → `RtFft::rom_bytes()`, `FftSize::spectrum_bins()` → `FftSize::bins()`, `FftSize::from_block_size(b)` → `fft::size_for_block(b)`.
- **`fft::Backend` is `rtcore_dsp::Backend`** (same constructors: `scalar`, `baseline`, `auto`, `detect_or_baseline`, `try_sse2` … `try_avx512`). The SIMD kernels (`dot_product_simd`, `cmac_simd`, `cmac_fdl_simd`, `cmac_fdl_range_simd`, …) take a `Backend` instead of a `fearless_simd::Level`, and are written once as `rtcore_dsp::simd::Kernel`s; outputs are bit-identical to `0.1.0` with the same `rtfft` (all `f32` engines, scalar and SIMD backends, `tests` plus a dump of every engine compared byte for byte).
- `ConvError` is `#[non_exhaustive]` and implements `From<rtfft::FftError>`.
- `rtconv-kernels-native::AnyFft::Scalar` holds the scalar `RtFft`.
- MSRV 1.93 (that of `rtcore-dsp 0.2` and `rtfft`).
- **The fixed-point engines run on `rtfft::q31`** (radix-4 BFP-32, the same `2,052 B` quarter-wave ROM): `Q31*`, `Q15UniformConvolver`, `Q15NonUniformConvolver` and the FPU-less `Convolver` call `rtfft::q31::raw` instead of the in-crate radix-2 core. Their outputs change at the last bits (a radix-4 pass rounds differently), so the pinned ESP32-C6 scenario hashes were regenerated (4 of 7 changed: `auto_q31_2048_i32`, `nupc_q31_1024`, `nupc_q31_2048`, `nupc_q15_2048`; the `Q31ApproxDirect` hash is unchanged). The new hashes have not been reproduced on the device yet, and the transform costs of `SelectionProfile::ESP32_C6_Q31` are still the radix-2 measurements (probably an over-estimate: `rtfft` measures 16–36 % lower radix-4 latency on three hosts, not on the C6) until the device sweep is repeated. Every SNR and dynamic-range threshold in `tests/` still passes.
- **Time-distributed fixed-point transforms take `floor(log2(N) / 2) + 1` steps** (radix-4) instead of `log2(N)`. The scheduler reads the count from the transform, and the NUPC worst-case bound (`plan::spec::budget`) now uses the fixed-point step count, checked at compile time against `rtfft::q31::raw::q31_fft_steps`.
- Features: `q31` and `q15-fft` enable `rtfft/q31`; `auto` enables it too, because Cargo cannot select a feature by FPU (FPU builds compile the Q1.31 FFT but never link it).

### Removed
- The in-crate fixed-point FFTs and their ROM tables: `q31::fft`, `q15::fft`, `dsp::fixed::{fft_q31, fft_q15}`, the `generate_fft_tables` step of `build.rs`, `cfg(rtconv_fft_q31)` and the `q31-fft` feature. Use `rtfft::q31` (Q1.31 BFP-32) and `rtfft::q15` (Q1.15 BFP-16), which keep the same function signatures. The Q1.31 conversion helpers stay in `rtconv_simd::q31` (from `rtcore_dsp::fixed::q31`); `dsp::fixed::block_float` is now crate-private.
- `tests/fixed_fft_q31_reference.rs` and `tests/fixed_fft_reference.rs` (the transforms are verified in `rtfft`), and the public-FFT section of `examples/q31_no_fpu_pipeline.rs`.
- `MicroFft` and the `microfft` dependency (the scalar `RtFft` is the reference transform), `RtFftPlan` from `fft` (use `rtfft::RtFftPlan`), `fft::Level`, `dsp::backend`, `dsp::simd_fft`, and the `fearless_simd` / `fearless_simd_macros` dependencies.

### Added
- `fft::size_for_block`, `dsp::simd_kernels::native_f32_lanes`.
- `scripts/check-layering.py` rejects any SIMD library or intrinsics path in `src/` and any `fearless_simd` / `microfft` dependency, so vector code stays behind `rtcore_dsp::simd`.

## [0.1.0] - unreleased

The crate has never been published before (no release tags). Pre-publication commits prior to 2026-11-25 were under `MIT OR Apache-2.0`; this entire first release is numbered `0.1.0` under `MPL-2.0` (see `docs/LICENSING.md`).

### Added
- **Human-ergonomic pre-1.0 public API & zero-alloc in-place processing:**
  - Concise automatic-layer names at crate root: `Convolver`, `StereoConvolver`, `Workspace` (implementing `AsRef<[T]>` / `AsMut<[T]>`), `Hints`, `Objective`, `ConvolverInfo`, `Domain`, `SelectedEngine`, and `workspace_len` / `prepare_auto` / `prepare_auto_with` (replacing verbose `Auto*` / `NumericDomain` prefixes).
  - Decoupled, concise FFT and FIR artifact names: `fft::{Backend, FftEngine, RtFft, RtFftPlan, MicroFft}` (with `FftSize`), `Fir` / `FirError` (with `Convolver::from_fir` / `from_fir_with`), `TailMode::{Burst, Spread}` in `HybridConvolver::prepare_with_tail_mode`, and `*MemoryReq` across all engine config/memory structs.
  - Organized crate namespaces into cohesive submodules (`fft`, `q31`, `q15`, `nonuniform`) while keeping the primary `f32` and `auto` workflow concise at crate root.
  - Zero-allocation in-place processing (`process_in_place`, `process_f32_in_place`, `process_i16_in_place`, `process_i32_in_place`) on `Convolver`, `StereoConvolver`, `DirectConvolver`, `UniformConvolver`, and `HybridConvolver` (verified bit-identical to out-of-place processing in `tests/in_place_equivalence.rs` and 0-alloc in `tests/no_alloc_rt.rs`).
- **Institutional code-quality guardrails (`scripts/agentic_guard.py`):** enforces the `<= 500` LoC per-`.rs`-file anti-monolith limit, SPDX `MPL-2.0` headers, and zero internal leaks in CI with self-tests.

### Changed
- **Synchronized `rtfft` dependency to cleaned `main` (`aed8514c2cc0eaed0572901dfc48c12542970426`):** pulls in `pass0_r8` x86 register-spill reduction (PR #5), scalar Radix-4 twiddle tiling across `kt >= 2` blocks (PR #6), AVX2 AoSoA-8 vs AoSoA-4+FMA A/B benchmark isolation (PR #7), and modularization of `rtfft` into cohesive `tables/`, `arch_policy`, and `engines/{scalar,aosoa,soa_wide,staged}/` modules (PR #8) with `RtFft::rom_table_bytes()` unchanged (`163,616 B` default / `16,388 B` `compact-fft-rom`).
- **Modularized oversized source modules (`<= 450` LoC/file):** split `src/auto/`, `src/formats/artifact/`, `src/dsp/simd_kernels/`, `src/dsp/fft/`, `src/engine/uniform/{f32,mimo}/`, `src/engine/nonuniform/{stages,q15,q31}/`, and `src/plan/{spec,optimizer}/` into cohesive single-responsibility files with zero behavioral change.

### Changed (earlier pre-1.0 cleanups)
- **Clean unambiguous pre-1.0 naming (zero `Fixed` in public types/features; `Native` reserved for FFI crates):**
  - FFT backends & staged state: `SimdFixedFftBackend` → `SimdFft`, `MicroFftBackend` → `MicroFft`, `FixedQ31StagedFftState` → `Q31StagedFftState`, `FixedStagedFftState` → `Q15StagedFftState`.
  - Fixed-point engines (plus `*Config`, `*Capabilities`, `*MemoryRequirements`): `FixedQ31*` → `Q31*` (`FixedQ31Symmetry` → `Q31Symmetry`), `FixedQ15*` → `Q15*`.
  - Automatic layer & planner: `NumericDomain::FixedQ31` → `NumericDomain::Q31`, `AutoEngine::FixedQ31*` → `AutoEngine::Q31*`, `preset_esp32_c6_q15` → `preset_esp32_c6_q31`, `CostModel::esp32_c6_q15_estimate` → `CostModel::esp32_c6_q31_estimate`.
  - Cargo features: `fixed-fft-q31` → `q31-fft`, `fixed-q31` → `q31`, `native-q31` → `auto-q31`, `approx-q31-direct` → `q31-approx-direct`, `fixed-q15` → `q15`, `fixed-fft` → `q15-fft`, `fixed-nonuniform` → `q15-nonuniform`.
  - Updated FPU-less binary symbol guards (`scripts/check-no-fpu-binary.sh`, `.github/workflows/embedded.yml`) to track the renamed symbols (`SimdFft`, `Q15Direct`/`Q15Uniform`/`Q15NonUniform`/`fft_q15`, `Q31Direct`/`Q31Uniform`/`Q31Hybrid`/`Q31NonUniform`/`q31_nonuniform`/`q31_direct`).
- **Modernized `examples/` catalog (11 examples compiled & smoke-run in CI):** added `deadline_admission`, `filter_exchange_crossfade`, and `q31_no_fpu_pipeline`; updated `auto_from_artifact`, `direct_fir`, `hybrid_convolution`, `nonuniform_convolution` (Viterbi DP), `mimo_crossover`, `no_std_static`, `backend_selection`; renamed `fixed_q15_direct` → `q15_legacy_manual`; removed redundant `all_engines` and `multiple_instances`.

### Removed (pre-1.0 breaking change)
- **Removed legacy compatibility layer:** deleted `src/legacy.rs`, `tests/legacy_paths.rs`, and the deprecated `EngineKind::Partitioned` alias; all workspace crates, tests, benches, examples, and hardware harnesses now import exclusively through canonical crate-root or layer paths (`formats::artifact`, `dsp::*`, `engine::*`, `plan::*`, `auto::*`).

### Added
- **`fixed-fft-q31` feature and public BFP-32 real FFT API (`dsp::fixed::fft_q31`)**: promoted the `#![no_std]`, `#![forbid(unsafe_code)]`, zero-allocation Q1.31 block-floating-point real FFT (`N = 64..=2048`, `2,052 B` quarter-wave ROM) to a standalone public API with zero Q1.15 dependency. Exposes burst (`rfft_q31_bfp_with_scratch`, `irfft_q31_bfp_with_scratch`) and bit-identical staged (`rfft_q31_bfp_step_with_scratch`, `irfft_q31_bfp_step_with_scratch`, `FixedQ31StagedFftState`) paths, capability/scratch/ROM queries (`fft_q31_supports_size`, `fft_q31_rom_bytes`, `fft_q31_staged_steps`, `rfft_q31_scratch_len_i32`, `irfft_q31_scratch_len_i32`), `const fn` FPU-free Q1.31 conversion/rounding helpers (`sat_q31_sym`, `round_even_sat_q31_from_i64`, `f32_to_q31`, `f64_to_q31`, `q31_to_f32`, `q31_to_f64`), typed `ConvError` validation, and saturating block-exponent updates in `q31_irfft_step` for extreme exponents (`i32::MIN` / `i32::MAX`).

### Changed
- **Decoupled `auto` and `fixed-q31` from `fixed-q15`**: `fixed-q31 = ["nonuniform", "fixed-fft-q31"]` and `auto = ["nonuniform"]` no longer pull `fixed-nonuniform` → `fixed-fft` → `fixed-q15`, while sharing the single internal `fft_q31` core and `TWIDDLE_COS_Q31_2048` table with `fixed-fft` under `--all-features`. On ESP32-C6 (`riscv32imac-unknown-none-elf`), the default `auto-q31` harness shrinks by `19,146 B` (`81,294 B` → `62,148 B` `.text + .rodata`, with `EXTRA_FORBIDDEN="FixedQ15 fft_q15"` enforced in CI), and the former `compact-q15` profile is replaced by `manual-q15` (`32,072 B`).

### Removed (pre-1.0 breaking change)
- **Removed Q1.15 from automatic selection (`auto`)**: removed the `native-q15` feature, `NumericDomain::FixedQ15`, `AutoElem for i16`, `AutoEngine::{FixedDirect, FixedNonUniform}`, `select_q15`, `engine_len_q15*`, `workspace_len_q15*`, `prepare_q15*`, and `AutoQ15Long` in `hardware/esp32c6-embassy`. `AutoConvolver` and `AutoStereoConvolver` now target exclusively `f32` (hardware FPU) and Q1.31 / BFP-32 (FPU-less targets or `native-q31`), keeping `process_i16` / `process_interleaved_i16` as 16-bit PCM I/O adapters. The manual Q1.15 engines (`FixedQ15DirectConvolver`, `FixedQ15UniformConvolver`, `FixedQ15NonUniformConvolver`) and `dsp::fixed::fft_q15` remain intact and tested behind the opt-in features `fixed-q15` / `fixed-fft` / `fixed-nonuniform`.
- Removed the optional `phastft` feature, `PhastFftBackend` (`src/dsp/phastft.rs`), legacy re-export `phastft_backend`, and optional `phastft 0.4.1` dependency (along with the duplicate `fearless_simd 0.5.0` entry in `Cargo.lock`). After PR #55's Stockham Radix-4/8 implementation, the pure-Rust `#![no_std]` `#![forbid(unsafe_code)]` `SimdFixedFftBackend` outperforms `PhastFftBackend` in 8 of 9 FFT sizes (`1.05×–3.39×` faster) with higher SNR, zero setup heap allocation, and staged FFT support.

Planned work is tracked in `docs/ROADMAP.md` and issue #13 (sub-issues #14–#24).

### External adversarial review (findings F01 to F08, 2026-11-30)

Each finding was reproduced or refuted before anything changed; the verdicts and the evidence are in `docs/ADVERSARIAL-QA.md` H.

- **F01, Q1.31 hybrid saturated its parts before adding them (fixed).** `FixedQ31HybridConvolver` clipped the head and the tail to Q1.31 separately and then summed, so a head that overshoots full scale and a tail that cancels it gave a wrong, clipped result (error of about 1.07e9 LSB in the counterexample, 0.90 instead of 1.0 in the randomized test). The head and the tail are now kept wide (rounded once, not saturated), added in 64 bits and saturated once. **Behavior change** for any filter whose partial sums leave the range; results for in-range partial sums are unchanged (`equals_the_exact_composition_of_its_head_and_tail` still passes). **Workspace**: the staging area grows from `2 * B` to `3 * B` words (`FixedQ31HybridMemoryRequirements::staging_i32`, `auto::engine_len_q31` follows). `saturation_count` now counts the output samples the single final saturation clipped. The non-uniform Q1.31 engine already summed in a wide ring and needed no change.
- **F02 and F03, raw artifact parsing (fixed).** `FirArtifact::parse_raw` multiplied `channels * bytes` without a check: a panic in debug builds and, in release builds, a wrapped frame size that accepted a 64-byte buffer as `2^63 + 32` channels of `i16`. The product is checked (`ArtifactError::InvalidChannelCount`). Headerless bytes that are valid as both `f32` and `f64` (`f32` `[0.0, 1.0]` is the `f64` `0.0078125`; exact-valued `f64` data such as a Dirac has the same signature as an `f32` file with every even tap zero) used to be read silently as `f64`; they are now `ArtifactError::AmbiguousRaw` (**new variant**), and `parse_raw` with the known encoding is the way to open them. A WAV whose `data` chunk declares more bytes than the file holds, or whose `data` size is not a multiple of the block alignment, is refused (`Truncated`, `MalformedWav`) instead of becoming a shorter filter; the streamed-writer size `0xFFFF_FFFF` is still accepted.
- **F04, deadline (new API, model unchanged).** `SelectionProfile::select_f32_within` and `select_q31_within` return `None` when no candidate is predicted to fit a worst-callback deadline, instead of the cheapest engine that misses it. `select_*` is the same code with an unbounded deadline (checked over every profile, length, callback and objective in `tests/auto_admission.rs`). The prediction is not a WCET.
- **F06, the subnormal guard is not linear (documented and bounded).** `docs/REALTIME_CONTRACT.md` states it and the bound `2^-63 (3 ||h||_1 + 3)`; two tests measure it (`tests/denormal_guard.rs`). There is still no switch to disable the guard.
- **F07, SNR, THD+N and dynamic range were one measurement.** `tests/spectral_distortion.rs` measures THD (harmonics 2 to 10), noise and THD+N from the output spectrum alone, with an analyzer validated against the closed form of a cubic distortion (within 0.01 dB) and against added noise of known power (within 0.5 dB), for the `f32`, Q1.15 and Q1.31 engines.
- **F08, the cost model was judged on its own fitting grid.** A hold-out run on the same Ryzen host with taps and callback lengths on no fitting grid (`docs/measurements/auto_selection_ryzen2300u_sse2_holdout.csv`, `benches/auto_selection_bench.rs --taps`): 24 of 24 points within 10 % of the best candidate, max regret 1.053 for the model's choice; the end-to-end `AutoConvolver` rows are at most 12.7 % above the best. Same machine: another CPU is still open.
- **Architecture.** `docs/DESIGN-PLUG-AND-PLAY.md` assesses whether the crate is a backend that does not know where it runs and proposes the organization (sources, selection, engines, kernels); `tests/layering.rs` fails if an engine, a fixed-point kernel or a parser names a CPU family, an operating system or a board (one listed exception: `FOLD_BY_DEFAULT`).
- **Corrections.** IEEE Std 754-1985 section 7.4 was cited for a behavior it does not describe (issue #31): the clause numbers are now the ones read from the standard (sections 3.1, 3.2.1, 4, 4.1, 5.3, 7.4). The 48 BS.1770-5 Annex 2 coefficients were compared with the Recommendation: identical.

### Documentation review, adversarial questions, absurd-case tests and issue #31

- **Absurd and hostile uses** (`tests/absurd_use_cases.rs`, 11 tests, debug and release): sizing and selection at lengths up to `usize::MAX`, absurd configurations, one-element-short workspaces, empty / all-zero / one-tap / non-finite / largest-magnitude filters, non-finite input (bounded poisoning window, then self-healing), subnormal storms, calls after an error, 1-sample callbacks, and 440 hostile or corrupted artifacts. **Found and fixed:** the `const fn` sizing and selection functions of `auto` overflowed for absurd lengths (panic in debug builds, silent wrap in release builds); they are now bounded by the new `auto::AUTO_MAX_TAPS = 2^22`, above which the sizes are `usize::MAX`. `tests/panic_free_source.rs` fails on `unwrap()`, `expect(`, `panic!`, `unreachable!`, `todo!` or `unimplemented!` in library code outside unit tests.
- **Issue #31 (normative citations).** BS.1770-5 Annex 2 true-peak meter as a test helper (`tests/common/true_peak.rs`, 6 unit tests that reproduce the properties computed independently in the issue: DC gains 1.00159 and 0.97302, gain range −0.24 to +0.22 dB, +0.009 dB over-read at 997 Hz, +0.045 dB TP self-test); `aes17_audio_metrics` and `time_distributed_fft` now read and assert the true peak against `||h||_1 A 10^(δ/20) + G (max|err| + ||h||_1 lsb/2)`. IEEE 754-1985 clause numbers (§3.1 Table 1, §3.2.1, §4, §4.1, §5.3; §7.4 only for when underflow is signaled) in `build.rs`, `simd_kernels.rs` and the real-time contract, which now states that the subnormal guard is an application-level substitution and that the standard says nothing about speed. The clauses were checked against the standard's text; the first draft of this wording, taken from the issue, attributed the delivery of denormalized results to §7.4, which is wrong (that is §4 with §3.2.1). Wording corrected: "AES17-style" instead of "AES17 & BS.1770-5 suite", "zero Q1.15 saturation" instead of "zero BS.1770-5 clipping", "upper bound by construction, verified exhaustively" instead of "mathematically proven" for the workspace bounds, "exhaustive check" instead of "proof" for the brute-force and `c = 1` tests, `HOST_ONLY` instead of `PROVEN` for the calibrated x86 cost models, the Wefers A.2 preset flagged as agreeing by construction.
- **Documentation aligned with the measurements** on the Ryzen host, the ESP32-C6 and the ESP32-P4 rev v1.3 (README, `docs/BENCHMARKS.md` measurement index and efficiency table, `docs/PORTABILITY.md`, `docs/REALTIME_CONTRACT.md` with the per-target subnormal cost and the scope of every measurement, `docs/ROADMAP.md`, `docs/COMPETITIVE_ANALYSIS.md`, the hardware READMEs). New `docs/ADVERSARIAL-QA.md`; `docs/RELEASE_READINESS.md` rewritten from the real state. Stale claims removed: a published GitHub release and tags that never existed, "C6 awaits a run on a board", "Cortex-M0 uses Q1.15", `< 512 B` stack for every path.
- **Work orders and hand-offs** (`docs/WO-RTCONV-004*.md`, `docs/HANDOFF-ESP32C6-DEVICE-RUN-1.md`, `RT_AUDIT.md`, `VALIDATION.md`) are working documents and are no longer tracked; they stay in the maintainer's clone, and `.gitignore` keeps them local. Their still-true content moved into the real-time contract and the benchmarks.

### Breaking changes since the pre-publication milestones

No release was ever published, so no user is affected; recorded for the history and for anyone who built on the milestones. `MicroFftBackend` needs `N` floats of external scratch (`scratch_len_f32` was `0`, now `size.len()`): callers that pass an empty scratch to `rfft_*` directly, or sized `static` workspaces by hand, fail with `ConvError::WorkspaceTooSmall`. `AutoConvolver` selects Q1.31 on FPU-less targets and the Q1.15 engines only with `native-q15` or an `i16` workspace. The `partitioned` names became `uniform` (the old names remain as deprecated aliases). The `const fn` sizing functions return `usize::MAX` above `AUTO_MAX_TAPS`. The license is `MPL-2.0`.

### Glitch-free filter exchange for `UniformConvolver` (#17, first part)

- **`FilterBank`** and **`UniformConvolver::process_block_crossfade`**: a new filter is prepared off the audio callback (`FilterBank::prepare`, Class B, own scratch and FFT instance, no allocation) and adopted in the callback by a frequency-domain crossfade (Wefers 2015, §4.4.2, variant 3): the block is processed with both filters on the same input history, the outputs are faded with `sin²`/`cos²` over exactly that block (`f_out + f_in = 1`) by a 3-tap operator on the spectra, and **one** inverse FFT yields the block. The new filter is adopted by swapping two slice references (O(1)); the bank then holds the previous filter. `process_block` is unchanged (its input stage moved into a private `push_input`).
- Limits, stated in the module docs: the fade is one block of `sin²` shape; the new filter may be shorter than the active one but not need more partitions (`ConvError::IrTooLong`); new `ConvError::FilterBankMismatch` for a bank built for another configuration.
- Tests (`tests/filter_exchange.rs`): equal filters give output bit-identical to static filtering (B = 32, 64, 128, repeated exchanges); two exchanges match the exact `f64` crossfade of the two outputs (133 dB SNR on the whole stream and on each exchanged block); a step moves from `G0` to `G1` with a largest step of 0.03039 against the analytic bound 0.03053 (an unfaded switch would jump by 1.239); a sine obeys the exact step identity bound; the exchanged block costs one forward and one inverse transform, like a static block; errors are typed and leave the engine untouched. `tests/no_alloc_rt.rs` covers bank construction, preparation and the exchanged block.
- Measured (`benches/exchange_bench.rs`, `HOST_ONLY`, section 11 of `docs/BENCHMARKS.md`): the exchanged block costs +26-29 % over a static block for 1-2 partitions, +32-42 % for 4-8, +49-52 % for 16 and about +75 % for 64, so it is inside the +17-34 % of the thesis only for short filters.
- **Not part of this change** (still open in #17): the exchange for the non-uniform and hybrid engines (coherent and asynchronous strategies, time-domain fade of the direct head), the fixed-point engines, `AutoConvolver::exchange_artifact`, and the cost model's knowledge of the exchanged block.

### Contributor License and Assignment Agreement (CLA)

- **Replaced DCO with `CLA.md`** (removed `DCO`, `LICENSES/LicenseRef-DCO-1.1.txt`, `scripts/check_dco.py`, and the `dco` CI job): external contributions are governed by [`CLA.md`](CLA.md) (`CONTRIBUTING.md` section 7, `.github/pull_request_template.md`, `docs/LICENSING.md`), combining a gratuitous copyright assignment with a fallback broad, irrevocable license grant (including relicensing rights for `AGPL-3.0-or-later`, dual-licensing, or commercial/proprietary products) to **Salatiel Mangabeira Barbosa (SM Acoustics)**, with a license back to contributors for their own contributions.

### License: `MPL-2.0`, SPDX headers on every file, REUSE compliance

- **License change `GPL-3.0-or-later` → `MPL-2.0`** (`Cargo.toml` of the crate and of the three hardware crates, `LICENSE`, `LICENSES/MPL-2.0.txt`). The `GPL-3.0-or-later` state existed only on `main` between 2026-11-25 and this change: no tag and no crates.io release was ever made under it. The pre-publication commits prior to 2026-11-25 were `MIT OR Apache-2.0`. The README no longer offers a commercial dual license, which the new terms make unnecessary for use in closed products.
- **SPDX headers** (`SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors`, `SPDX-License-Identifier: MPL-2.0`) in every source, script, workflow, TOML and Markdown file; `REUSE.toml` covers what cannot carry a comment (license text, lockfiles, recorded logs and hashes, measurement data parsed by tests, ignore files, the PR template). `reuse lint` is a CI step (`reuse==6.3.0`, pinned by version, not by hash).
- **`docs/LICENSING.md`**: license history, authorship record from git, the preserved `MIT` and `Apache-2.0` notices, the basis for the change and the points that need the rights holders' confirmation. `CONTRIBUTING.md` section 7 states the terms for contributions.
- Not part of this change: any contributor agreement (CLA or DCO), the product-level license of the integrated engine, and any change to the code.

### `MimoConvolver`: frequency-domain MIMO with shared transforms (#18, first part)

- **New `MimoConvolver` as a runtime `P x Q` engine** (`engine::uniform::mimo`, with `MimoConfig`, `MimoMemoryRequirements`, the `const fn` `MimoConfig::workspace_len`, and the new `ConvError::PathOutOfRange`): `P` inputs and `Q` outputs joined by up to `P x Q` FIR paths, one spectral delay line per input, one accumulator reused per output, caller-owned workspace, no allocation. Each input block is transformed **once** and each output block **once** (independent instances need `P x Q` of each); only the spectral multiply-accumulates are per path. `set_path` / `set_path_with` (Class B) load a filter; `auto::crossover_from_artifact` (feature `auto`, the engine layer does not read files) builds the single-input crossover from a multi-channel artifact (one way per channel). True stereo is the `2 x 2` configuration.
- **Tests** (`tests/mimo.rs`, plus a case in `tests/no_alloc_rt.rs`): a single input with three ways of different lengths is **bit-identical** to independent `UniformConvolver`s; `2 x 2` matches the exact `f64` sum of its paths above 100 dB SNR; a counting FFT backend shows exactly `P` forward and `Q` inverse transforms per block; typed errors; reset; `const` sizing equals the checked requirements; the crossover helper against the `f64` oracle. Example: `examples/mimo_crossover.rs`.
- **Not done (still open in #18)**: the non-uniform (NUPC) MIMO with a common partition and per-segment frequency-domain accumulation, the Q1.15/Q1.31 counterparts, and the dual-channel single-complex-FFT fast path of `AutoStereoConvolver` (it needs a complex FFT kernel the crate does not have, and the thesis' gain is 1.56x at `N <= 128` falling to 1.03x at `N >= 16k`).

### `AutoConvolver`: measured, engine-level selection with worst-callback objective and hints (#30, #24)

- **Why**: on the measured host the old operation-count model sent filters of 5,121 to 16,384 taps to the non-uniform engine, 50-80 % slower on average and about twice as slow in the p99 callback than the best hybrid (reproduced on an AMD Ryzen 3 PRO 2300U; reported on a Xeon in #30). On the ESP32-C6 the Q1.31 hybrid, which `AutoConvolver` did not know, beats the non-uniform engine at every length from 256 to 4,096 taps.
- **New selection** (`auto/select.rs`): one `SelectionProfile` per target (kernel tables plus engine-level terms: affine direct cost, hybrid and NUPC per-callback and per-sample overheads, a per-partition correction) predicts for every candidate the **mean** and the **worst callback** of the schedule, and the default objective is the worst callback (`AutoObjective::WorstCallback`; `MeanLoad` is the alternative). Profiles carry a `Provenance`: `DeviceVerified` (ESP32-C6, Q1.31), `HostOnly` (x86-64 SSE2/AVX2, AMD Ryzen 3 PRO 2300U), `Estimate` (everything else, to be replaced by measurements).
- **`AutoHints`** (all optional, defaults reproduce the zero-configuration call): `callback_len` (replaces the fixed 64-sample planning chunk; the Q1.31 hybrid's block follows it), `objective`, and `stream_rate`, checked against the artifact's (`ConvError::SampleRateMismatch`). New `*_with(hints)` forms of the constructors and of the `const fn` selection and sizing functions (`select_f32_with`, `engine_len_q31_with`, `workspace_len_with`, `AutoStereoConvolver::from_artifact_with`, ...).
- **New `AutoEngine::FixedQ31Hybrid { block_size }`**: `AutoConvolver` runs `FixedQ31HybridConvolver` in the Q1.31 domain between the direct engine (to about 230 taps on the C6) and the non-uniform engine (beyond about 4,400 taps at 64-sample callbacks). With the `approx-q31-direct` feature the direct family still covers up to 256 taps.
- **Evidence**: `benches/auto_selection_bench.rs` (grid of 27 lengths x 4 callback lengths, per-callback mean/p50/p99/p99.9/max, median of 5 runs, timer overhead subtracted); `docs/measurements/auto_selection_ryzen2300u_sse2.csv`; `hardware/esp32c6-embassy` feature `sweep` and `measurements/2026-11-29-run5-sweep`, `run6-sweep-lens` and `run7-auto-hybrid` (cycles per callback of every Q1.31 candidate and of `AutoConvolver`, `DEVICE_VERIFIED`); `tests/auto_cost_model.rs` checks the profiles against those recorded rows (no timing), `tests/auto_hints.rs` the hints and the sizing bounds.
- **On the board** (ESP32-C6, run 7): `hashes=8/8`, the new pinned hash of `auto_q31_2048_i32` (now the hybrid) reproduced bit for bit; that scenario costs 346k cycles per 64-sample block (was 462k) with a 386k worst block (was 621k); `auto` is within 1.00-1.08 of the best measured candidate from 128 to 2,048 taps. The stack criterion is unchanged at `3/6`: the native `i32` path needs 440 B (was 460), the interleaved stereo path 488 B (was 524, now inside the 512 B budget), the Q1.15 `i16` path 524 B (was 508, now outside it).
- **ESP32-P4 measured** (#24): `hardware/esp32p4-idf` (Rust `std` on ESP-IDF v6.1; the board's chip is a revision v1.3 at 360 MHz, which `esp-hal` does not support) runs the `f32` sweep, an engine-agreement check and a subnormal-cost test on the board. New `SelectionProfile::ESP32_P4_F32` (`DeviceVerified`, used for `riscv32` targets with an FPU): model mean error 1.0 % over 135 rows, `AutoConvolver` within 1.016 of the best measured candidate on the board. An 8,192-tap filter costs 35 % of the 48 kHz budget of one core (direct: 139 % at 2,048 taps). The P4 FPU costs 10 % more on subnormal operands; the direct engine, which flushes them, 2.3 %. Valid for that chip revision only.
- **Not done**: Q1.15 selection is unchanged (#23); the optional prepare-time `calibrate` mode of #30 is not implemented; the AVX2 profile reuses the SSE2 engine-level terms; the Cortex-M and AArch64 profiles stay `Estimate` (no hardware); other x86 CPUs and a revision 3 ESP32-P4 are not measured; the C6 Q1.15 sweep of #24 is not repeated; the P4 firmware is not built in CI (it needs an ESP-IDF installation).

### `fearless_simd` 1.3.0 and the Q1.31 hybrid engine

- **`fearless_simd` 1.2 → 1.3.0** (latest release): `Cargo.toml` and the three lockfiles (the ESP32-C6 firmware is built with `--locked`). No source change was needed; clippy, tests and the six `no_std` targets are unchanged.
- **New `FixedQ31HybridConvolver`** (`engine::hybrid::q31`, feature `fixed-q31`, with `FixedQ31HybridConfig`, `FixedQ31HybridMemoryRequirements`, `FixedQ31HybridCapabilities`): zero-latency direct head plus FFT tail in Q1.31, composed from the existing exact `FixedQ31DirectConvolver` and `FixedQ31UniformConvolver`, `B = head_len = tail_block_size ∈ {32..=1024}`, caller-owned `&mut [i32]` workspace. Burst tail only (no `SPREAD`). Head and tail are each rounded once (RNE, symmetric saturation) and summed with saturation: within 1 LSB of the tail transform error. Tested against an `f64` oracle for every block size and several lengths (SNR ≥ 154 dB at 0 dBFS, ≥ 121 dB at −40 dBFS), bit-exact under any host fragmentation, equal to the exact composition of its head and tail, and mutation-checked. **No Q1.15 hybrid, by decision** (16-bit resolution). `auto::select_q31` is unchanged: the Q1.31 hybrid is a manual engine until it is measured on the target.
- **Default numeric domain, documented and tested** (`tests/default_domain.rs`): `f32` with a hardware FPU, Q1.31 (32-bit integers) on FPU-less targets, `native-q31` forces Q1.31, Q1.15 only on request (`native-q15`, or an `i16` workspace). The README and crate docs said "Q1.15 without an FPU", which no longer matched the build (Q1.31 is the FPU-less default); corrected.

### Crate layout: engines by algorithm and domain, planner and DSP layers, `partitioned` renamed `uniform`

No behaviour change: the same engines, the same output (every pinned device and host hash is unchanged). The source tree was reorganized around what the crate is, a convolution engine with no knowledge of what embeds it; the rules are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

- **New layout** (`git mv`, history preserved): `src/engine/{direct, uniform, hybrid, nonuniform}/{f32, q15, q31, ...}.rs` (algorithm x numeric domain), `src/plan/` (the partition planner shared by every non-uniform engine, formerly inside `nonuniform/`), `src/dsp/` (`fft`, `simd_fft`, `simd_kernels`, `phastft`, the new `backend`, and `dsp/fixed/` for the Q1.15 / Q1.31 transform core), `src/formats/` (`artifact`, `numconv`) and `src/auto/`. `lib.rs` is now a pure facade: `SimdBackend`, `Capabilities` and `EngineKind` moved to `dsp::backend` and `engine`, and the crate-root re-exports are unchanged.
- **`partitioned` is now `uniform`**, matching the existing `nonuniform`: `UniformConvolver`, `UniformConfig`, `UniformMemoryRequirements`, `FixedQ15Uniform*`, `FixedQ31Uniform*`, `EngineKind::Uniform`, modules `engine::uniform::{f32, q15, q31}`. The old names and paths **still compile** as deprecated compatibility aliases (`src/legacy.rs`, removed before the clean API release), and every other former module path (`rtconv_simd::direct`, `fixed::q31_direct`, `nonuniform::plan`, `artifact`, ...) keeps resolving, hidden from the documentation. `tests/legacy_paths.rs` proves the aliases are the same types. Migration map: `docs/ARCHITECTURE.md`, section 9.
- **Layering is enforced**: `scripts/check-layering.py` (run, with its `--self-test`, in the `Format, Clippy & Docs` CI job) fails on upward imports and on imports through the root facade or a legacy path. One known debt is listed in the script: `ConvError::Artifact` makes `error` know `formats`.
- **Scope stated**: the README and the architecture document say what the crate is and is not (engine, not plugin: no plugin formats, GUI, audio I/O, filter design or clock). The README no longer presents the crate as a consumer of FIR files; `AutoConvolver::from_bytes` is one input among others.
- Documentation: `ARCHITECTURE.md` rewritten (layers, naming, features, migration map, debts and proposed phases); live reference documents updated to the new type names and paths. Historical records (`CHANGELOG`, `WO-*`, reviews) are left as written.

### `approx-q31-direct`: `AutoConvolver` selects the approximate engine (opt-in feature)

- **New Cargo feature `approx-q31-direct`** (implies `auto` and `fixed-q31`; off by default): in the Q1.31 domain `AutoConvolver` runs `FixedQ31ApproxDirectConvolver` instead of the exact direct engine for filters of up to 256 taps that it accepts (odd length, exactly even-symmetric, `‖h‖₁` below about 4.0), through the new `FixedQ31ApproxDirectConvolver::check_filter`. **Not bit-exact**; every other filter and every build without the feature keep the exact engines (checked bit for bit).
- **New `AutoEngine::FixedQ31ApproxDirect`** reports the choice in `info().engine` (only ever produced with the feature; the variant exists in every build). `select_q31` still answers by length only. `engine_len_q31` / `workspace_len_q31` grow with the feature so one workspace fits either engine; without it they are unchanged.
- **Feature unification caveat**: enabling the feature anywhere in a dependency graph changes the numerics of every `AutoConvolver` in that build; only applications should enable it.
- **Stack with the feature on** (device, firmware measuring closures inline the public dispatch): the measured peaks of the `AutoConvolver` paths are 16 B higher (Q1.31 native 496 B, Q1.15 compact 544 B); no library function with a symbol changed its frame, and the default build is identical (all 181 function frames). See `docs/Q31-APPROX-DIRECT.md`.
- Tests: `tests/auto_approx.rs` (selection, bound, exact fallbacks bit for bit, sizing for every short length, WAV artifact path, saturation, reset) and `tests/auto_default_exact.rs` (default build unchanged); the sizing test of `tests/auto_convolver.rs` states the feature's exact sizing. On the device: firmware feature `approx-q31-direct` and `RTCONV|AUTOAPPROX|` check the production dispatch and its pinned hash. Details: [`docs/Q31-APPROX-DIRECT.md`](docs/Q31-APPROX-DIRECT.md).

### Opt-in approximate Q1.31 direct engine (`FixedQ31ApproxDirectConvolver`)

- **New, opt-in and not bit-exact**: `FixedQ31ApproxDirectConvolver` for odd-length, even-symmetric (FIR Type I) filters. The input is pre-scaled to Q1.30, each tap pair costs one `mulh` and one 32-bit add (four outputs over two taps per iteration), and the output is **saturated** (counted) instead of wrapping. `FixedQ31DirectConvolver` stays the exact default and `AutoConvolver` never selects the new engine.
- **Typed refusals**: new `ConvError::UnsupportedFilter { reason }` for an even length, a filter that is not exactly even-symmetric, and `‖h‖₁` of about 4.0 or more (it could overflow the accumulator). `capabilities().error_bound_lsb` reports the guaranteed bound against the exact engine, `4·(L/2 + 1) + ⌈‖h‖₁⌉ + 1` Q1.31 LSB while nothing saturates; the floors also bias the output by about `−2·(L/2 + 1)` LSB once a signal is present.
- **Measured on the ESP32-C6** (one board): the 255-tap crossover takes 62,508 cycles per 64-sample block (29.3 % of the 48 kHz budget) against 169,579 for the exact unfolded kernel (2.7× faster, 3.8 vs 10.4 cycles per tap and sample); the output hash pinned on the host is reproduced on the device; error on the device: max 307 LSB, mean −253.6 LSB (bound 514). Static stack 208 B.
- **Tests** (`tests/fixed_q31_approx.rs`, debug build): bound against an independent `i128` oracle, documented bias, silence, block-partition invariance, saturation instead of wrap, accumulator headroom at `‖h‖₁ = 3.99`, refusals. New device scenario `run_approx` with its own pinned hash. Details: [`docs/Q31-APPROX-DIRECT.md`](docs/Q31-APPROX-DIRECT.md).

### ESP32-C6 device run 2: measured clock and cycle profile, no Type I folding on RV32, stack measurement fix

- **`FixedQ31DirectConvolver::prepare` / `prepare_with` no longer fold FIR Type I filters on `riscv32`** (and so neither does `AutoConvolver`): folding saves one `mul`/`mulh` pair per tap pair but adds the exact 33-bit pair split, and on the ESP32-C6 it measured 16.5 cycles per tap and sample against 10.6 unfolded. The 255-tap crossover went from 269,799 to 173,351 cycles per 64-sample block (126 % → 81 % of the 48 kHz budget); the output is bit-identical (same pinned hash). Other targets keep folding (not measured). **New `prepare_folded`** folds whenever exact on every target; the folded-versus-unfolded tests and the device scenario use it.
- **`hardware/esp32c6-embassy`**: the CPU clock is measured against the system timer (159,976 kHz median of three 10 ms windows: the 160 MHz assumption holds), every scenario is timed in CPU cycles over 3 runs (`src/cycles.rs`, Espressif `mpccr` CSR), and `RTCONV|PLAN|` / `RTCONV|STAGE|` report the planner's stages and the cost of the direct head and of the uniform FDL per block size and partition count. The stack report subtracts the measurement's own frames (`baseline`) and shows the spread of 3 repeats (zero on every path).
- **`scripts/riscv-stack-depth.py` fixed**: `llvm-objdump` local labels (`<.L0 >:`) were taken as function starts, cutting every body at its first label and dropping the calls after it. That explained the "224 B unexplained" gap of the `process_f32` path in run 1: the corrected static bound is 832 B and the device measured 864 B (the 32 B difference is the measurement's frame).
- Evidence and analysis: [`docs/ESP32C6-DEVICE-RUN-2.md`](docs/ESP32C6-DEVICE-RUN-2.md), `hardware/esp32c6-embassy/measurements/2026-11-28-run2/`. `DEVICE_VERIFIED`: numerics yes (1 board); real-time performance `FAIL` (2,048 taps: worst block 624,675 cycles against a 213,301-cycle budget).

### Q1.31 Is the FPU-less Default; Q1.15 Becomes the Compact Profile (**breaking**)

Maintainer decision (PR #34 review): Q1.15 cannot reach professional-audio dynamic range (16-bit samples, about 98 dB at best; 82.4 dB measured on a 4,096-tap rePhase correction), so FPU-less targets now run Q1.31 by default.

- **`auto::NativeElem = i32` without an FPU** (ESP32-C6 `riscv32imac`, Cortex-M0/M3, …): `AutoWorkspace`, `workspace_len`, `prepare_f32` and `NATIVE_DOMAIN` follow (`NumericDomain::FixedQ31`). The build script emits `cfg(rtconv_native_q31)` and compiles the Q1.31 engines for `auto` on those targets (`cfg(rtconv_q31)`), so no feature is needed. Targets with an FPU are unchanged (`f32`, no Q1.31 code unless `fixed-q31`).
- **`native-q15` = compact Q1.15 profile** for extremely limited targets: `NativeElem = i16` on any target, about half the workspace bytes (1.86× less from 1,024 taps), and no Q1.31 engine is compiled unless `fixed-q31` is also enabled. `native-q31` still wins when both are on. An explicit `i16` workspace keeps selecting Q1.15 on every target.
- **Stack of the native paths kept under 512 B**: the conversion paths of `AutoConvolver` (`f32`/`i16` I/O on the Q1.31 engines, `i32`/`f32` I/O on the Q1.15 engines) moved out of line, so `process_i32` on the Q1.31 engines no longer carries their stack buffers (static RV32 bound 448 B, was about 800 B through the converting frame); Q1.31 conversion chunks are 8 samples. Conversion paths: 560–624 B static on the device build (to be measured on silicon).
- **`AutoStereoConvolver::process_i32` and `process_interleaved_i32`** (32-bit I2S slots, e.g. 24-bit codecs MSB-aligned): native for the Q1.31 engines; the interleaved form processes one channel at a time through two 32-byte buffers.
- **On-device verification firmware `hardware/esp32c6-embassy`** (esp-hal 1.2 + esp-rtos/embassy, pure Rust, compile-checked in CI): bit-exactness of eight scenarios against hashes pinned by `tests/esp32c6_device_scenarios.rs`, block timing from the system timer and the real stack high-water mark of each processing call; `device-run.sh` backs up and verifies the whole flash (MD5 computed by the chip) before flashing. `DEVICE_VERIFIED = NO` until it runs on a board.
- `hardware/esp32c6` harness: the default build runs the Q1.31 auto path (68,236 B `.text + .rodata`, budget 81,196 B; native domain asserted at compile time); `--features compact-q15` builds the Q1.15 profile (53,472 B) and CI checks that it links no Q1.31 engine (`EXTRA_FORBIDDEN` in `scripts/check-no-fpu-binary.sh`).
- Migration: code that sized `&mut [i16]` workspaces with `workspace_len` on FPU-less targets must switch to `AutoWorkspace`/`NativeElem` (now `i32`) or enable `native-q15`.

### Q1.31 Engine Family for 24/32-bit Audio on FPU-less MCUs (PR 3)

#### Added
- **Features `fixed-q31` and `native-q31`** (`no_std`, no `std`): `fixed-q31` enables the Q1.31 engines; `native-q31` makes `auto::NativeElem = i32` on any target (implies the FPU-less code path; takes precedence over `native-q15` when both are on, e.g. `--all-features`). All existing features are unchanged.
- **`FixedQ31DirectConvolver`** (`&[i32]` / `&mut [i32]`, caller workspace `3 * max_ir_len` words, `const fn memory_requirements`): exact `i64` accumulation of Q2.62 products (overflow excluded from `‖h‖₁` at prepare; product pre-shift only for `‖h‖₁ >= 2`), one round-to-nearest-even per output and symmetric saturation to `±(2^31 − 1)`. Automatic **FIR Type I folding** (odd length, `h[k] = h[L−1−k]`, `‖h‖₁ < 2`): each pair shares one coefficient, 255 taps = 128 multiplies/sample; the 33-bit pair sum is split exactly as `a + b = 2·⌊(a+b)/2⌋ + parity` so every pair is one `i32 × i32` product (`mul` + `mulh` on RV32IM, verified in the disassembly) plus a masked add, **bit-identical** to the unfolded sum (`prepare_unfolded` kept as the reference; extremes test with `i32::MIN`/`MAX` and odd pairs). Linear double-buffered history: the MAC loops zip contiguous slices, no modulo and no per-tap branch.
- **`FixedQ31PartitionedConvolver`** and **`FixedQ31NonUniformConvolver`** on the 32-bit-mantissa BFP real FFT core of PR 2: FDL spectra stored as `i32` mantissas with one exponent per partition (`|mant| <= 2^b`, `b = min(27, ⌊(62 − bitlen(P))/2⌋)` so all aligned products accumulate in `i64`), exact `i64` accumulators normalized in place for the inverse, all in the caller `&mut [i32]` workspace (instance `88 B` / `1,776 B` on `riscv32imac`). The non-uniform engine shares `NonUniformPlan` (`default_profile`, `optimize`, presets), `NonUniformBudget` and the time-distributed scheduler, keeps `latency_samples() == 0`, sums head (exact) and stages in `i64` Q16.47 rings and rounds once per sample.
- **`AutoConvolver` Q1.31 domain**: `NumericDomain::FixedQ31`, `AutoEngine::{FixedQ31Direct, FixedQ31NonUniform}`, `AutoElem for i32` (pass an `i32` workspace to select Q1.31 explicitly), `select_q31` / `engine_len_q31` / `workspace_len_q31` (`const fn`), `Q31_DIRECT_MAX_TAPS = 256` (covers the 255-tap crossover), `AutoConvolver::prepare_q31_domain`, and **`AutoConvolver::process_i32`** on every domain (`process_i16` / `process_f32` convert with integer arithmetic on the Q1.31 engines). The Q1.31 planner runs the integer DP in the `i32` workspace (`DpWord` storage abstraction, identical plans to the `i16` scratch). Memory criterion: about twice the workspace bytes of Q1.15, so Cortex-M0-class parts keep Q1.15 by default.
- **`hardware/esp32c6` `q31-bench` feature** (`src/bench.rs`, compile-only): `mcycle` cases A (255-tap Type I `FixedQ31DirectConvolver`, `B = 64`, folded vs unfolded) and B (1,024 / 2,048-tap IR, `FixedQ31NonUniformConvolver` vs `FixedQ15NonUniformConvolver`, same plan, worst/mean cycles per block, workspace bytes). CI builds it and runs the soft-float guard on it (`.text + .rodata = 80,200 B`, `.bss = 0`, reported without the Q1.15 budget).

#### Changed
- `AutoConvolver::prepare_f32` takes `&mut [NativeElem]` on every build (unchanged `&mut [f32]` with an FPU, `&mut [i16]` FPU-less, `&mut [i32]` with `native-q31`). Breaking only for exhaustive `match`es on `NumericDomain` / `AutoEngine` (new variants).
- CI: `embedded.yml` cross-builds `fixed-q31` and `native-q31` for every no-`std` target; `ci.yml` runs the full suite under `native-q31`.

#### Evidence (`HOST_TESTED`, `CROSS_COMPILE_VERIFIED`, `DEVICE_VERIFIED = NO`)
- `tests/fixed_q31_reference.rs` (`f64` oracle, random host-block fragmentation, `‖h‖₁ = 0.85`): direct `169.5–191.1 dB` at 0 dBFS / `129.5–151.2 dB` at −40 dBFS; partitioned (`B = 32..=1024`) `150.4–155.1 / 121.9–137.5 dB`; non-uniform (default and optimized plans, 300–4,096 taps) `154.2–166.4 / 121.2–133.0 dB` (criteria 120 / 95 dB); Type I 255-tap crossover folded = unfolded bit for bit, `177.7 dB`.
- `tests/aes17_audio_metrics.rs` (997 Hz @ 48 kHz, −60 / −1 / 0 dBFS): DR `159.2–194.5 dB`, THD+N `−131.4` to `−191.5 dB` for direct (255 taps), partitioned (1,024 taps) and non-uniform (2,048 taps) (criterion > 115 dB).
- `tests/no_alloc_rt.rs`: every Q1.31 engine and the Q1.31 `AutoConvolver` prepare/process/reset with 0 allocations.
- Static call-graph stack bound on `riscv32imac` (panic paths excluded): Q1.31 direct `process_block` 160 B; non-uniform `process_sample` + worst step runner 368 B (`process_block` is `#[inline]` into the caller).

### 32-bit-Mantissa BFP FFT Core with Q1.31 Twiddles and Real-Input Packing — Issue #23 (PR 2)

#### Added
- **`fft_q31` core (`src/fixed/fft_q31.rs`, internal, `fixed-fft`)**: `i32` mantissas × Q1.31 twiddles from one quarter-wave ROM (`[i32; 513]`, `2,052 B`, generated in `build.rs` with RNE), products in `i64` (`mul` + `mulh` on RV32IM) rounded once to nearest even; exact unit twiddles; per-pass headroom detection that shifts only when an input could overflow (`|v| <= 2^29` before a radix-2 stage, `<= 2^28` before the doubled (un)tangling pass), every shift in the block exponent; inputs normalized to full headroom. Real-input packing per Sorensen, Jones, Heideman & Burrus (IEEE Trans. ASSP 35(6), 1987, §II, Eqs. 6–9): `N/2`-point complex FFT + untangling (forward) and tangling + `N/2`-point inverse (with `1/N`), layout and scale of `SimdFixedFftBackend` (`X(0..=N/2)`). Staged in `log2(N)` bounded steps for the NUPC scheduler (burst = steps back to back, bit-identical by construction); generic over native `[i32]` and packed `[i16]` storage, so a Q1.31 engine family can reuse it.
- **Evidence (unit tests in `fft_q31`)**: `f64` DFT oracle for `N = 64..=2048`, Q1.31 full scale, −60 dBFS and Q1.15 input: forward SNR `158.0–165.8 dB`, forward+inverse roundtrip `154.9–163.8 dB` (criterion ≥ 120 dB); extremes (`i32::MIN` DC, Nyquist alternation, impulses) without overflow; deterministic operation counter: the packed transforms perform exactly half the butterflies of the former `N`-point complex transform of real data (`N/4·log2 N` vs `N/2·log2 N`, e.g. 5,632 vs 11,264 at `N2048`) and fewer than half the complex multiplications.

#### Changed
- **`FixedQ15PartitionedConvolver` and `FixedQ15NonUniformConvolver` run on the new core** (`src/fixed/spectral.rs`): partition spectra stay Q1.15 block-floating-point (`i16` + exponent, unchanged storage budget) but are rounded to 16 bits exactly once from ~29-bit transforms; the partition products are accumulated exactly in `i64` with guard bits (`G = 31 − bitlen(P)`, round-to-nearest-even only for products more than `G` bits below the block maximum, instead of truncating every aligned product); the accumulators are normalized in place to `i32` mantissas and inverse-transformed without the former 16-bit requantization; IR partitions are transformed from exact Q1.31 taps. Empty FDL slots carry a sentinel exponent so silence never sets the alignment.
- **Measured**: `tests/adversarial_reference.rs` rePhase-style 4,096 taps: `82.36 dB` vs `85.18 dB` output-rounding ceiling (was `72.00 dB`; the test now asserts `>= ceiling − 3 dB`); level sweep at 0 dBFS: partitioned `70.24 dB`, NUPC `70.31 dB` vs ceiling `70.38 dB` (was `68.75 / 69.58 dB`); AES17-style 997 Hz at −1 dBFS: unity impulse `N=64` `81.89 dB` (was `76.72 dB`), `l1_fir` `85.73 dB` (was `76.73 dB`). Pure tones are now limited by the 16-bit spectrum storage (≈ `86 − 10·log10(N/64)` dB), not by the butterflies.
- **Workspace shrinks** (no public API change): partitioned drops the temporary 16-bit spectrum (`2·bins`) and time scratch (`N`) and its forward buffer is `2N + 4` instead of `4N` words; NUPC `scratch_i16` is `max_fft` instead of `2·max_bins + max_fft` (`tests/time_distributed_fft.rs` pins the new exact value).
- **Stack** (static call-graph bound on `riscv32imac`, compile-only: sum of `addi sp, sp, -N` frames along the deepest direct-call path, diverging panic paths excluded): partitioned `process_block` 448 → 288 B, NUPC `process_block` 624 → 464 B, through `AutoConvolver::process_i16` 672 → 480 B. The NUPC frames shrank because the step runners no longer copy the whole stage layout (~100 B on RV32) onto the stack, no longer return an always-`Ok` `Result`, the per-step transform functions are inlined into their callers and `process_block` is `#[inline]`.
- `hardware/esp32c6` default build: `.text + .rodata` 50,018 → 53,478 B (Q1.31 twiddle ROM and 64-bit products; still within the 81,196 B budget, no soft-float).
- Removed the now unused internal 16-bit workspace transforms (`rfft_q15_bfp_ws*`, `irfft_q15_bfp_ws`, `irfft_q15_bfp_wide_ws_step`, `bfp_normalize_acc_i16ws_to_q15`, `quantize_block_q31`). The public `fft_q15` API (`rfft_q15_bfp*`, `irfft_q15_bfp*`, staged variants, `FixedStagedFftState`) is unchanged.

### FPU-less Code Size: no `f32` auto path, no soft-float, no `dec2flt` — Issue #32 (PR 1)

#### Breaking (FPU-less builds only: `cfg(rtconv_no_fpu)`, i.e. RV32 without `F`, soft-float ARM, and any build with `native-q15`, including `--all-features`)
- **`AutoConvolver` links only the Q1.15 family.** `Engine::{Direct, Hybrid, NonUniform}` and their `prepare`/`process`/`reset` arms are compiled out; `AutoElem` is implemented for `i16` only (passing an `&mut [f32]` workspace is a compile-time error instead of silently running soft-float `f32` engines).
- **`AutoConvolver::prepare_f32(ir: &[f32], workspace: &mut [i16])`** on FPU-less builds: taps are decomposed from `f32::to_bits()` (IEEE Std 754-1985 §3.2.1), the headroom shift is found by exact integer comparison and the taps are rounded to Q1.31 with round-to-nearest-even (§4.1, §5.4) before `prepare_q31_with`. Needs `engine_len_q15(taps)` `i16` words; bit-identical to `from_artifact` on a raw `f32` artifact with the same taps (`tests/auto_convolver.rs::no_fpu_prepare_f32_matches_from_artifact_bit_exactly`). Hardware-FPU builds keep the `f32` signature and behaviour unchanged.
- The explicit engines (`DirectConvolver`, `HybridConvolver`, `NonUniformConvolver`, `SimdFixedFftBackend`) remain public on every target for deliberate soft-float use.

#### Changed
- **Integer-only artifact decoding (`src/artifact.rs`, new `src/numconv.rs`).** Parsing, `q15_headroom_shift`, `decode_q15`, `decode_q31` and the auto-layer Q1.31 load execute no floating-point operation for any container. `f32`/`f64` samples are decoded from their bit patterns; raw-float auto-detection compares bit patterns (identical decisions). Only `decode_f32` and `peak` produce floats and are linked only when called.
- **Text decoder without `str::parse::<f64>` on the fixed-point path.** Grammar `[+-]? (D+ ([.,] D*)? | [.,] D+) ([eE] [+-]? D+)?` plus `inf`/`infinity`/`nan` (same accepted set as `core`'s parser over `.`-tokens, verified exhaustively up to 5 characters). Values are scaled exactly in `u128` and rounded to nearest even with a sticky bit, for **any** number of digits. Note on the 19-digit design: a `u64` mantissa of 19 significant digits plus a sticky flag cannot round Q1.31 ties exactly, because ties `(2q+1)·2^-32` have up to 32 significant digits — `3·2^-32 = 6.9849193096160888671875e-10` would come out `1` instead of `2`; the decoder therefore truncates at the `10^(s-32)` decimal place, where every rounding boundary lies, which is exact (proof in `src/numconv.rs`, counterexample pinned in `numconv::tests::nineteen_digit_truncation_counterexample`).
- **Rounding of IEEE and text sources into Q1.15 / Q1.31 is now round-half-to-even** (IEEE Std 754-1985 §4.1; ABNT NBR 5891:2014 §2.2–§2.4) instead of half-away-from-zero through `f64`. Results differ only on exact ties (±1 LSB). Integer PCM keeps its half-away-from-zero rule (pinned by `pcm_to_q15_is_integer_exact`).
- **Q1.15-domain `AutoConvolver::process_f32`** converts with integer arithmetic on every target (bit-identical host/MCU): input `RNE(x·2^15)` with saturation, output exactly `q/2^15`. This also removes a double-rounding artefact of the former `x * 32768 + 0.5` (e.g. the largest `f32` below half an LSB rounded up).
- **Integer Q1.15 NUPC planner (`src/nonuniform/optimizer.rs`).** The auto layer's in-workspace Viterbi DP for `FixedQ15NonUniformConvolver` now runs on `IntegerCostModel`, an exact compile-time image of `CostModel::esp32_c6_q15_estimate()` (costs × 8192, all integers), with saturating `u32` costs in the same `i16` scratch layout. Unit tests show identical plans to the former `f32` DP for every length `1..=6000`, a sweep to `300,000` taps, `2,000,000` taps, and other stage limits, caps and policies.
- **`hardware/esp32c6`**: the `f32` `DirectConvolver` soft-float comparison moved behind the harness feature `soft-float-baseline` (off by default).
- **CI (`.github/workflows/embedded.yml`, `scripts/check-no-fpu-binary.sh`)**: after `cargo build --release` of the C6 harness, the job fails if `llvm-nm` finds `TW_COS_Q`, `SimdFixedFftBackend`, `POWER_OF_FIVE_128`, `__mulsf3`, `__muldf3` or any other soft-float routine, or if `.text + .rodata` exceeds the 81,196 B baseline budget; `llvm-size -A` sections are written to the job summary. `ci.yml` now runs the full suite under `native-q15`.

#### Measured (`CROSS_COMPILE_VERIFIED`, `rustc 1.97.0`, `hardware/esp32c6` profile)
| Tree | `.text` | `.rodata` | `.text + .rodata` |
| :--- | ---: | ---: | ---: |
| before (`caa0581`) | 82,076 | 37,528 | 119,604 |
| after | 43,362 | 6,656 | **50,018** (budget 81,196) |

### License Transition (2026-11-25, pre-publication)

#### Changed
- **Pre-publication license transition on `main`**: Changed package license from `MIT OR Apache-2.0` to `GPL-3.0-or-later` (with optional commercial dual-licensing via SM Acoustics; later superseded by `MPL-2.0` above before any publication) by sole copyright holder decision, aligning `rtconv-simd` with the SM Acoustics organization licensing policy. No tag or crates.io release was ever created under those pre-publication revisions.

### Time-Distributed FFT/IFFT & Clearance Deferral — Issue #16 (PR-C)

#### Added
- **Non-breaking staged FFT extension on `FftBackend` (`src/fft.rs`)**: `supports_staged_fft(&self) -> bool`, `staged_forward_steps`, `staged_inverse_steps`, `rfft_forward_step`, and `rfft_inverse_step` with monolithic defaults so `MicroFftBackend`, `PhastFftBackend`, and external backends keep full backward compatibility.
- **Bit-exact zero-extra-RAM staged `f32` transforms (`src/simd_fft.rs`)**: `SimdFixedFftBackend` decomposes `N64..=N16384` forward/inverse RFFTs into `log2(N) - 1` (`5..=13`) radix-2 butterfly stages executing in-place inside each FDL stage's newest FDL slot / accumulator (`0 B` extra scratch, bit-identical `to_bits()` output across `Scalar` and `AVX2+FMA`).
- **Bit-exact zero-extra-RAM staged `Q1.15` BFP transforms (`src/fixed/fft_q15.rs`, `src/fixed/mod.rs`)**: `fixed_fft_staged_steps`, `FixedStagedFftState`, `rfft_q15_bfp_step_with_scratch`, and `irfft_q15_bfp_step_with_scratch` (`N64..=N2048`, `log2(N)` = `6..=11` steps), plus workspace-backed `rfft_q15_bfp_ws_step` / `irfft_q15_bfp_wide_ws_step` running in-place inside each stage's `8 * (B_s + 1) >= 4 * N_s` `i64` accumulator buffer.
- **Unified periodic-ceiling scheduler & clearance deferral (`src/nonuniform/scheduler.rs`)**: extended `StageWorkItem` (`RfftSteps`, `ContinueCmac`, `IfftSteps`, `CombinedSlice`, `starts_block`, `commits_output`), added `on_fdl_sample_with_steps`, `stage_work_item_ops`, clearance deferral `defer_s = slack_s.saturating_sub(B_s - 1)`, and periodic-ceiling distribution `target(slot) = ceil((slot + 1) * U / span)` across `[t_start(k), t_fin(k)]` eliminating boundary double-spikes.
- **Backend-aware admission bounds (`src/nonuniform/plan.rs`)**: `direct_sample_ops()`, `estimated_worst_ops_for_backend(&fft)`, and `check_budget_for_backend(budget, bytes, &fft)` using the proven alignment-independent callback bound `q * U + min(U, ceil(rem * U / span))` (`100.0%` tight on Strategy 1 `4k`/`16k`, `2.69×` worst-ops reduction on `64k` Strategy 1, `3.10×` admission-bound tightening on `64k` Strategy 2).
- **Comprehensive verification (`tests/time_distributed_fft.rs`)**: bit-exactness (`SimdFixedFftBackend` `N64..=N16384` Scalar/SIMD, `fft_q15` `N64..=N2048`, full `NonUniformConvolver` vs monolithic wrapper + `f64` oracle `SNR > 100 dB`), deterministic sliding-window op-trace proofs (`1.21×–1.76×` peak/mean on Strategy 1), RAM reduction proofs, fragmented-block zero-deadline-miss tests, Q1.15 AES17 `997 Hz` tests (`91.13 / 90.83 dB` @ `−1 dBFS`, `0` saturations), plus new coverage in `tests/denormal_guard.rs` and `tests/no_alloc_rt.rs`.

#### Changed
- **Shared real input history ring & power-of-two `2 * B_s` output delay rings (`src/nonuniform/{memory,stages}.rs`, `src/fixed/nonuniform.rs`)**: replaced all per-stage `2 * B_s` overlap input buffers with a single shared input ring (`max_s(max(2 * B_s, D_s + 1))`), shrank every FDL output delay ring from `D_s + B_s` to power-of-two `2 * B_s` (`4 * B_s` `i16` words in Q1.23) with branchless bitmask wrap (`pos & delay_ring_mask`, zero integer division in the hot loop), and eliminated the separate `4 * max_fft` Q1.15 shared FFT scratch (`−16.00 KiB` at `N2048`, `−56.9%` to `−75.2%` delay-ring RAM on high-offset plans).
- **Tightened `AutoConvolver` `const fn` NUPC workspace upper bounds (`src/auto.rs`)**: updated `nupc_upper_bound_f32` and `nupc_upper_bound_q15` for `2 * B_s` / `4 * B_s` rings and shared input ring (verified in `tests/auto_convolver.rs` up to `workspace_len(131_072)`).

### Cost-Model NUPC Partition Optimizer — Issue #15 (PR-B)

#### Added
- **Separable `CostModel` (`src/nonuniform/optimizer.rs`)**: `t_fft`, `t_ifft`, `t_cmul`, `t_cmac`, `t_add`, `t_direct_mac` (Wefers 2015 Eq. 6.12, 6.14, 6.43–6.45) with 6 presets: `theoretical()` (Table 7.2), `x86_sse2_calibrated()` / `x86_avx2_calibrated()` (`HOST_ONLY` Xeon PR-A calibration), `wefers_2015_test_system()` (reproducing Ch. 6/Appendix A.2 within `0.15` cycles/sample), `esp32_p4_f32_estimate()` / `esp32_c6_q15_estimate()` (explicitly labelled `INFERRED`, `DEVICE_VERIFIED = NO`), plus `for_target_f32()` and `for_backend_f32(SimdBackend)`.
- **Configurable `ClearancePolicy` with formal `c = 1` sample-time derivation**: `MinLoad`, `Strategy1` (`offset(i) - B_i >= B_i - 1`, derived formally from `NonUniformScheduler`'s `W_eff = min(slack, B_s - 1)` single-block-in-flight contract and verified on boundary `D_s = 2B - 1` vs `2B - 2`), `Strategy2` (host-block-scaled `2/4/8`-cycle spans + bounded direct head), and `Custom { min_slack_samples }`.
- **Zero-allocation `#![no_std]` Viterbi DP (`NonUniformPlan::optimize`, `optimize_with_max_block_size`, `optimizer_scratch_len`, `OptimizerScratchCell`, `OptimizationReport`)**: exact level-by-level Bellman/Viterbi solver in caller-supplied scratch (`0 B` heap, `< 512 B` stack), verified against exhaustive brute-force DFS for small `N`, guaranteeing cost `<= default_profile` and `100%` `NonUniformPlan::validate` compliance.
- **Block-mode Wefers (2015) validator (`optimize_block_mode`, `BlockModePolicy`, `block_mode_scratch_len`)**: reproduces §6.5.3 (`<= 4` segments, uniform optimal up to `~20–30·B`), §6.12 & Appendix A.2.5 `(128^2 256^4 1024^8 8192^10)` at `240.3` vs `240.4` cycles/sample for `88,200` taps (`B = 128`), A.2.1 `(128^7 1024^7 8192^10)` at `204.0` vs `204.1`, A.2.4 `(128^22 1024^21 8192^8)`, and §6.5.4 prose Strategy 1.
- **Zero-scratch MCU presets**: `preset_esp32_p4_f32` and `preset_esp32_c6_q15` (`0 B` optimizer scratch, `B <= 1024 / N2048` on C6).
- **Tests & Benchmarks**: `tests/nupc_optimizer.rs` (validation, exhaustive brute-force optimality check, `default_profile` dominance, `c = 1` boundary check, Wefers §6.5.3/§6.12/A.2.5 reproduction (for the `wefers_2015_test_system` preset the A.2 agreement holds by construction, its constants being taken from the A.2 rows, so it is not an independent validation), `f64` oracle `SNR > 100 dB` up to 64k, AES17 997 Hz @ `−60` / `−1 dBFS`), zero-alloc coverage in `tests/no_alloc_rt.rs`, and `benches/optimizer_prediction_bench.rs` (Wefers Figs. 7.5 & 7.6 analogue with GUM Type A and ISO 80000-1 / NBR 5891 statistics).

#### Changed
- **`AutoConvolver` (`src/auto.rs`)**: added `AutoEngine::NonUniform`; `select_f32` and `prepare_f32` now select cost-optimized `NonUniformConvolver` automatically whenever Strategy-2 NUPC beats `Hybrid`, running the Viterbi DP in-place inside the caller's `&mut [f32]` workspace with zero extra RAM; `prepare_q15` / `prepare_q31_with` likewise optimize `FixedQ15NonUniformConvolver` (`B <= 1024`) in-place inside `&mut [i16]`. `engine_len_f32` / `engine_len_q15` / `workspace_len*` remain `const fn` (exact for `Direct`/`Hybrid`/`FixedDirect`, mathematically proven upper bound for cost-optimized NUPC, verified at `workspace_len(131_072)` in `const` generics).

### Large FFT Sizes `N512`–`N16384` (`f32`) & up to `N2048` (`Q1.15`) — Issue #14 (PR-A)

#### Added
- **`FftSize` extended to `N512`, `N1024`, `N2048`, `N4096`, `N8192`, `N16384`** (`block_size` `32..=8192`), plus `FftSize::ALL` and `FftSize::log2()`.
- **Build-time single quarter-wave twiddle ROMs (`build.rs`)**: `TW_COS_Q: [f32; 4097]` (`16,388 B`, `f64` → `f32` IEEE 754 RNE) shared across `N64..=N16384` in `SimdFixedFftBackend` (`0 B` bit-reversal ROM via `usize::reverse_bits()`) and `TWIDDLE_COS_Q_2048: [i16; 513]` (`1,026 B`, `f64::round_ties_even`) shared across `N64..=N2048` in `fft_q15`.
- **Zero-stack Q1.15 BFP FFT scratch API (`src/fixed/fft_q15.rs`)**: `rfft_q15_bfp_with_scratch` / `irfft_q15_bfp_with_scratch`, `fixed_fft_scratch_len_i32`, `fixed_fft_supports_size`, `fixed_fft_rom_bytes`, and convergent round-to-nearest-even (`round_even_sat_q15_from_i64`, `round_shift_even_i32/i64`).
- **AES17-style audio verification suite (`tests/aes17_audio_metrics.rs`; 997 Hz stimuli with an oracle-null residual metric, not an AES17 or BS.1770 loudness conformance claim; since issue #31 it also reads the ITU-R BS.1770-5 Annex 2 true peak)**: 997 Hz tone at `−60 dBFS`, `−1 dBFS`, and `0 dBFS` across `f32` (`N512..=N16384`, SNR `127.9–135.9 dB`, DR `193.4–201.8 dB`) and `Q1.15` (`N64..=N2048`, reporting exact `~2.7 dB/stage` BFP degradation vs the 98.09 dB Q1.15 sine ceiling and `0.00 dB` DR loss at `−60 dBFS`).
- **131,072-tap adversarial `f64` oracle sweep (`tests/adversarial_reference.rs`)**: NUPC up to `N16384` (`SNR = 131.77 dB`, `max_abs = 6.122e-6`, `deadline_misses = 0`), plus large-FFT coverage in `tests/fft_backends_suite.rs` (`> 131.9 dB` across all backends), `tests/denormal_guard.rs`, `tests/no_alloc_rt.rs`, and `tests/auto_convolver.rs` (`workspace_len(131_072)` in `const` generics).
- **GUM Type A + ISO 80000-1 / ABNT NBR 5891 benchmarks (`benches/nonuniform_bench.rs`, `benches/fft_backends_bench.rs`)**: 16k and 64k taps NUPC vs Hybrid (`HOST_ONLY`) and isolated FFT/CMAC/DOT calibration timings for Issue #15.

#### Changed
- **`MicroFftBackend`**: enabled `microfft` `size-16384` (`16,380 B` sine ROM) and replaced stack-allocated `[f32; N]` / `[Complex32; N]` arrays with caller-supplied `N`-float external scratch (`scratch_len_f32 == size.len()`) and a zero-stack Hermitian real-FFT inverse identity (`< 256 B` peak stack across `N64..=N16384`).
- **`SimdFixedFftBackend` & `PhastFftBackend`**: generalized to `N64..=N16384`; `SimdFixedFftBackend` adds register-hoisted `half = 8` and branchless Q1/Q2 `S::f32s` butterflies.
- **`PartitionedConfig`, `HybridConfig`, `NonUniformPlan::validate`, `auto::select_f32`**: extended to `block_size` `32..=8192`; `auto::worst_engine_len_f32` uses O(1) analytical regime endpoints so `workspace_len(131_072)` evaluates cleanly in `const` generics.
- **`FixedQ15PartitionedConvolver` & `FixedQ15NonUniformConvolver`**: extended to `block_size <= 1024` (`N2048`), rejecting `> 1024` with `ConvError::UnsupportedFftSize`; moved per-stage `i64` spectral accumulators and FFT `re`/`im` work arrays into the caller `&mut [i16]` workspace (peak stack `< 512 B`, `FixedQ15NonUniformConvolver::instance_bytes < 4 KiB`, single convergent RNE rounding at final output). Legacy stack-based `rfft_q15_bfp` / `irfft_q15_bfp` remain capped at `N <= 256` and return `Err(ConvError::UnsupportedFftSize)` for `N > 256`.

### IEEE 754 subnormal guard (2026-11-23, pre-publication)

#### Fixed
- **Subnormal (denormal) slowdowns in every `f32` engine.** New `simd_kernels::DENORMAL_GUARD = 2^-63`, with
  `flush_tiny` / `copy_flush_tiny` / `flush_tiny_in_place`.
  - What is flushed: input samples, IR coefficients, pre-transformed IR spectra, FDL input slots, spectral
    accumulators and outputs, whenever `|v| < 2^-63` (≈ −379 dBFS).
  - Why `2^-63`: every non-zero product of two guarded values is `≥ 2^-126`, i.e. normal.
  - Measured on x86-64 without FTZ/DAZ (`benches/denormal_bench.rs`, 1024 taps):
    - `DirectConvolver`: 346 → 4.3 µs per 32-sample block for 1e-37 inputs, and 67 → 4.2 µs for an IR whose
      f64 deep tail decoded to subnormal `f32` taps.
    - `HybridConvolver`: 48 → 0.9 µs.
  - No measurable cost for normal signals.
  - Q1.15 engines are integer-only and unchanged.
- Tests: `tests/denormal_guard.rs` checks that tiny or subnormal inputs and coefficients are bit-identical to
  their flushed counterparts, that no output is subnormal, and that a decaying input drains to exact zeros,
  for every engine.

#### Added
- `benches/denormal_bench.rs`.
- `docs/ROADMAP.md` rewritten around Wefers 2015 (*Partitioned convolution algorithms for real-time
  auralization*), heterogeneous CPU/GPU execution, AES69 (SOFA), ISO 3382-1 and IEEE 754. GitHub issues
  #13–#24 opened, each with scope and acceptance criteria.

### Adversarial DSP review (2026-11-23) — see `docs/REVIEW-2026-11-ADVERSARIAL.md`

#### Fixed
- **Q1.15 FFT is now true block floating point** (`rfft_q15_bfp` / `irfft_q15_bfp`): quiet blocks are
  normalized to the full mantissa (negative block exponent) before the per-stage conditional
  down-scaling. `FixedQ15PartitionedConvolver` SNR at 0 / −20 / −40 dBFS input: 47.8 / 46.0 / 30.5 dB →
  **68.7 / 50.4 / 30.5 dB**, within 1.7 dB of the Q1.15 output-rounding ceiling.
- **`FixedQ15NonUniformConvolver` single rounding**: FDL stage outputs are carried at Q1.23 in the delay rings
  (the ring now uses 2 `i16` words per sample) and the direct head is summed at Q2.30, with one final rounding.
  SNR 47.7 / 43.0 / 25.8 dB → **69.4 / 50.4 / 30.5 dB**. The direct head is no longer saturated on its own
  before the sum.
- **Exact unit twiddles** (`W^0`, `W^{N/4}`) in the Q1.15 butterflies (previously `32767/32768`).
- **`NonUniformPlan::estimated_worst_ops_per_callback` is now an actual upper bound.** It counts `ceil(H/B)`
  block triggers per callback, both FFT transforms, and spread completions; before, it counted one block
  whatever the host block size.
- **`FixedQ15NonUniformMemoryRequirements::instance_bytes`** discloses the ~16.5 KiB of `i64` accumulators held
  inside the convolver value. It is included in `NonUniformBudget` memory admission.
- **`NonUniformConvolver` (`f32`) direct head now uses the selected SIMD backend** (it was ignored before).
- Documentation claims corrected: partitioned latency, `fft_q15` stack usage, the competitive matrix,
  harness coverage, and CI scope.

#### Added
- **`artifact` module** (always available, `no_std`, zero-copy, no allocation): `FirArtifact` decodes RIFF/WAVE
  (PCM `u8`/`i16`/`i24`/`i32`, IEEE `f32`/`f64`, `WAVE_FORMAT_EXTENSIBLE`, any channel count), raw `.bin`
  (`f32`/`f64` auto-detected, explicit integer layouts), and numeric text (decimal point or comma, multi-column).
  It decodes to `f32`, Q1.15, or Q1.31; integer→fixed conversion uses integer arithmetic only.
  `ConvError::Artifact(ArtifactError)` added.
- **`auto` module (default feature)**: `AutoConvolver` / `AutoStereoConvolver` / `AutoWorkspace`.
  - The numeric domain is chosen at compile time by `build.rs` from the target ISA: ESP32-C6 `riscv32imac` → Q1.15;
    ESP32-P4 `riscv32imafc` → `f32`. Stable Rust does not expose RISC-V `F` as a cfg.
  - The engine and partition size come from a cost model; Q1.15 gain headroom is automatic.
  - Workspace sizing is a `const fn`, and `f32` / `i16` I/O works in both domains.
- **`native-q15` feature** forces the Q1.15 auto domain on FPU targets.
- **Per-partition BFP coefficients**: `FixedQ15PartitionedConvolver::prepare_q31`, `FixedQ15NonUniformConvolver::prepare_q31`
  / `prepare_q31_with`. A 4096-tap linear-phase FIR measured 62.6 dB before the review, and now 64.2 dB
  (Q1.15 taps) or **70.4 dB** (Q1.31 taps).
- Tests: `tests/adversarial_reference.rs` (cross-engine `f64` oracle sweep), `tests/artifact_formats.rs`,
  `tests/auto_convolver.rs`, `auto` coverage in `tests/no_alloc_rt.rs`, and README code blocks run as doctests.
- `examples/auto_from_artifact.rs`. The ESP32-C6 harness now exercises `AutoConvolver` on a raw `.bin` artifact.
- CI: ESP32-P4 (`riscv32imafc`) and Cortex-M0 (`thumbv6m`) targets; feature builds with `-D warnings` on every
  embedded target; ESP32-C6 harness build; default-feature and `native-q15` test runs.

#### Changed
- `default = ["auto"]` (was `[]`). Every default feature is still `no_std` with no `alloc`; `--no-default-features`
  gives the previous minimal core.

### Added (work orders `WO-RTCONV-004*`)
- **Multi-Stage Non-Uniform Partitioned Convolution (`--features nonuniform`)**: `NonUniformConvolver`, `NonUniformPlan`, `NonUniformStageConfig`, `NonUniformBudget`, `BudgetVerdict`, and sample-time `NonUniformScheduler` supporting up to `MAX_NONUNIFORM_STAGES = 8` causal zero-latency stages (`D_s >= B_s`), `SPREAD` work distribution, and admission-control validation (`#6`).
- **Fixed-Point Q1.15 Direct FIR (`--features fixed-q15`)**: `FixedQ15DirectConvolver` with `i16` caller-managed workspace (50% RAM vs `f32`), `i64` accumulation, round-half-up `(acc + 16384) >> 15`, symmetric saturation, and `saturation_count()` telemetry (`#7`).
- **Fixed-Point Q1.15 / Block Floating Point FFT & FDL (`--features fixed-fft`)**: Conditional per-stage BFP radix-2 FFT (`rfft_q15_bfp` / `irfft_q15_bfp` for `N64/N128/N256`, `512 B` twiddle ROM) and two-pass exponent-aligned `FixedQ15PartitionedConvolver` (`#8`).
- **Integrated Fixed-Point NUPC (`--features fixed-nonuniform`)**: `FixedQ15NonUniformConvolver` reusing `NonUniformPlan`, `NonUniformBudget`, and `NonUniformScheduler` verbatim with Q1.15/BFP numeric stages (`#9`).
- **ESP32-C6 Bare-Metal Validation Harness**: Independent `#![no_std]` `#![no_main]` crate under `hardware/esp32c6/` (`riscv32imac-unknown-none-elf`, excluded from `.crate`), `CROSS_COMPILE_VERIFIED` (`#10`).
- **Agentic Software Assurance Policy & Guard**: `.github/workflows/agentic-assurance.yml`, `scripts/agentic_guard.py`, and `docs/AGENTIC-ASSURANCE.md` (`#4`).
- **Engineering Audit Reports (`WO-RTCONV-004`)**: `docs/WO-RTCONV-004A-CI-AUDIT.md` through `docs/WO-RTCONV-004F-ESP32C6.md` and consolidated `docs/WO-RTCONV-004-FINAL-REPORT.md`.

### Fixed & Changed
- Refactored `tests/no_alloc_rt.rs` to a standalone single-threaded `harness = false` binary with positive allocation control, resolving the macOS `libtest` concurrency flake while preserving Rust `1.89.0` compatibility (`#5`).
- Pinned `dtolnay/rust-toolchain` by commit SHA with explicit `toolchain:` inputs across CI workflows and added a Dependabot `ignore` rule so MSRV `1.89.0` is never auto-bumped (`#5`).
- Upgraded GitHub Actions `actions/checkout` from `v4` to `v7` across all four workflows (`#2`).

### Initial pre-publication core (2026-11-22, `MIT OR Apache-2.0`, never published)

### Added
- Pure Rust `#![no_std]`, `#![forbid(unsafe_code)]` FIR convolution core (`rtconv_simd`) with zero heap allocation in `prepare` and audio processing (`#1`).
- Three convolution engines: `DirectConvolver`, `PartitionedConvolver` (uniform 50% overlap-save FDL), and zero-latency `HybridConvolver`.
- Time-distributed FDL tail spreading in `HybridConvolver` (`prepare_with_tail_spreading`, `set_tail_spreading`) with `ConvError::InvalidStateTransition` protection against mid-cycle mode changes.
- Pluggable `FftBackend` trait with `MicroFftBackend` (`microfft 0.6.0`), `SimdFixedFftBackend` (`fearless_simd 1.2.0`, `no_std`, `N = 64, 128, 256`), and optional desktop `PhastFftBackend` (`phastft 0.4.1`, `--features phastft`).
- Explicit `Capabilities::simd_active` and `SimdBackend::is_simd_active()` distinguishing active vector SIMD from scalar fallback.
- Comprehensive validation suite against an independent `f64` reference, serialized zero-allocation `GlobalAlloc` tests, separated and integrated benchmarks, examples, and GitHub Actions CI workflows.
