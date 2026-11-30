<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Adversarial questions and answers (`docs/ADVERSARIAL-QA.md`)

The questions a hostile reviewer asks of a real-time convolution engine, each answered with what the repository can show, where, and what it cannot show. Labels follow `docs/PORTABILITY.md`: `HOST_TESTED` (executed on a general-purpose host), `HOST_ONLY` (measured there, no WCET), `DEVICE_VERIFIED` (read from the named board and chip revision), `OPEN` (not done). The earlier findings-and-fixes review is `docs/REVIEW-2026-11-ADVERSARIAL.md`; this page is the question list.

## A. Is the output right?

**Is the arithmetic correct?** `f32` engines agree with an independent `f64` convolution at SNR above 100 dB for impulse responses of 1 to 131,072 taps and random host fragmentation (`tests/adversarial_reference.rs`, `fft_backends_suite.rs`, `nonuniform_reference.rs`; 131.77 dB on the 131,072-tap non-uniform case). Q1.31 engines: about 150 to 191 dB at 0 dBFS and 129 to 151 dB at −40 dBFS against the oracle (`tests/fixed_q31_reference.rs`, whose assertion floors are 120 dB and 95 dB; measured values in `CHANGELOG.md`). Q1.15: within about 2 dB of the Q1.15 output-rounding ceiling at 0 to −40 dBFS (README table). `HOST_TESTED`. The oracle is computed by the test, not by the code under test; pinned output hashes on the board (8/8 on the ESP32-C6) catch regressions but are not an independent oracle.

**Does the output stay below full scale, and what is its true peak?** For stimuli like the test sines, `||h||_1` bounds the sample peak and the output's ITU-R BS.1770-5 Annex 2 true peak is read with a test meter and asserted below `||h||_1 A 10^(δ/20) + G (max|err| + ||h||_1 lsb/2)` (`tests/aes17_audio_metrics.rs`, `time_distributed_fft.rs`, `tests/common/true_peak.rs`; meter validated in `tests/true_peak_meter.rs`). Limits: `||h||_1` does not bound the true peak of arbitrary input; the suite does not measure BS.1770 loudness (Annex 1), and "AES17" names a stimulus style, not conformance. `HOST_TESTED`.

**Is Q1.15 good enough for professional audio?** No, and the documents say so: about 98 dB at best (16 bits). At −1 dBFS the block-floating-point FFT error grows with the transform: for a unity impulse the largest residual is 2.2e-4 (N = 64) to 6.4e-4 (N = 2048), about 7 to 21 LSB (`BENCHMARKS.md` 7.3). Q1.31 is the FPU-less default; Q1.15 is the compact profile (`native-q15`).

**Are rounding and conversion defined?** Taps are rounded to Q1.15 and Q1.31 with round-to-nearest-even (IEEE Std 754-1985 §4.1, §5.4) using integer arithmetic only on the FPU-less path; the gain headroom is applied automatically and reported in `AutoConvolver::info()`. A filter whose declared sample rate differs from the stream's is a typed error when the caller states the rate (`ConvError::SampleRateMismatch`, `AutoHints::stream_rate`).

## B. Subnormals and non-finite numbers

**Do subnormals slow it down?** Not with the guard: every `f32` engine flushes magnitudes below `2^-63` at its boundaries. Without it, on x86 without FTZ/DAZ, a 1,024-tap direct engine took 346 µs instead of 4.3 µs per 32-sample block (`benches/denormal_bench.rs`, `BENCHMARKS.md` 6, `HOST_ONLY`). On the ESP32-P4 FPU (rev v1.3) subnormal operands cost +10 % on a multiply-accumulate loop and +2.3 % in the direct engine; the ESP32-C6 engines are integer-only (`DEVICE_VERIFIED`, one chip). Per-target table and clause numbers: `docs/REALTIME_CONTRACT.md`.

**Is flushing IEEE 754 conforming?** The arithmetic is untouched; the guard substitutes values around it. IEEE Std 754-1985 §7.4 delivers denormalized results by default, so flush-to-zero *in* the arithmetic would not be a conforming default, and the standard says nothing about speed. The threshold comes from §3.1 Table 1 (`E_min = −126`) and §3.2.1: `2^-63 · 2^-63 = 2^-126`, the smallest normal number. The flushed values are about 380 dB below full scale. Limit: this is a design decision about accuracy, not a conformance claim for the whole engine.

**Does a decaying tail leave subnormals in the output?** No: it drains to exact zeros and no output sample is ever subnormal (`tests/denormal_guard.rs` to `N16384`; `tests/absurd_use_cases.rs::subnormal_storms_are_flushed_and_never_reach_the_output`). `HOST_TESTED`.

**What happens with `NaN` or infinity in the input?** The engines trust their input (no scan in Class A). A non-finite sample poisons the output for a bounded window and the engine then heals without `reset()`: `P + 1` blocks for the uniform engine, `L` samples for the direct engine; `reset()` clears it at once (`tests/absurd_use_cases.rs::a_non_finite_sample_poisons_a_bounded_window_and_then_heals`). A caller that cannot trust its input must sanitize it. Non-finite *coefficients* are refused by `prepare`. `HOST_TESTED`.

## C. Absurd uses

**Lengths near `usize::MAX`?** Found and fixed by the absurd-use-case tests: the `const fn` sizing and selection functions overflowed above about 2^32 taps (a panic in debug builds, a silent wrap to a tiny size in release builds). They are now bounded by `auto::AUTO_MAX_TAPS = 2^22`: above it the sizes are `usize::MAX` (a `static` array of that size fails to compile, `vec![0; n]` fails) and the selection treats the filter as `AUTO_MAX_TAPS` long. The manual engines return typed `ConvError`s for absurd block sizes and lengths (the test asserts that they are errors, not which variant). `tests/absurd_use_cases.rs`, debug and release.

**Empty, all-zero, one-tap, non-finite or maximum-magnitude filters?** Empty: `EmptyIr`. Non-finite: `NonFiniteCoefficient { index }`. All-zero: exact zeros. One tap: a gain. Coefficients and input at `f32::MAX`: the result overflows to infinity (no panic, no wrapped garbage). The fixed-point engines saturate symmetrically and count the saturations (`tests/fixed_q31_reference.rs`, `fixed_q15_reference.rs`, `fixed_q31_hybrid.rs`).

**Hostile or corrupted files?** 440 inputs (truncated headers, zero or 65,535 channels, zero or odd bit depths, lying chunk lengths, `NaN` and infinity samples, 200 kB text lines, 60,000-line text, 400 randomly corrupted WAVs): 166 parsed, 274 refused with typed errors, none panicked, and no parsed file reports more than 2^24 frames (`tests/absurd_use_cases.rs::hostile_artifacts_are_typed_errors_never_panics`). Limit: a fuzzer run for hours would find more than a deterministic list; none was run.

**What after an error, or with 1-sample callbacks?** A refused call changes nothing and the stream continues exactly (`a_refused_call_leaves_the_stream_intact`); 1-sample callbacks equal one big call on the hybrid engine (`one_sample_callbacks_equal_one_big_call`). Zero-length slices are refused by the block engines.

## D. Real time

**Does it allocate?** Not in `prepare`, `process_*` or `reset`, for the `f32`, Q1.15 and Q1.31 engines, `MimoConvolver`, `FilterBank` and the crossfaded block, artifact parsing and `AutoConvolver` with hints (`tests/no_alloc_rt.rs`: standalone `GlobalAlloc` counter with a positive control). `HOST_TESTED`. Limit: this counts Rust allocations of the host process; the dependencies' allocation behavior is read from their sources (`docs/REALTIME_CONTRACT.md`), and on a device nothing equivalent was instrumented.

**Locks, threads, I/O, panics?** None in the engines. Library code has no `unwrap`, `expect`, `panic!`, `unreachable!`, `todo!` or `unimplemented!` outside unit tests (`tests/panic_free_source.rs`); what remains are `debug_assert!`, compile-time `const` assertions and `assert!` in `const fn` on built-in presets. Indexing is protected by the typed length checks at every entry point, which no tool proves exhaustive; `microfft`, `phastft` and `fearless_simd` keep internal length assertions that those checks make unreachable.

**Is `#![forbid(unsafe_code)]` the whole story?** It covers this crate only. The dependencies contain `unsafe`: counted in the sources, `fearless_simd 1.3.0` has 113 occurrences (SIMD intrinsics), `libm 0.2.16` 60, `microfft 0.6.0` 1 and `num-complex 0.4.6` 2. They are not audited here. The ESP32-P4 firmware shell has 4 `unsafe` sites (cycle CSR, an interrupt-mask pair, a timer read), each with a `SAFETY` comment, outside the library.

**What is the worst-case execution time?** Unknown, and no document claims one. What exists: host means and tails on a shared machine (`HOST_ONLY`); ESP32-C6 cycle means and observed worst call of finite runs, the worst including the first cold-cache call (`DEVICE_VERIFIED`, one board); ESP32-P4 cycle means and worst call with interrupts masked, which excludes interrupt, RTOS-tick and second-core interference (`DEVICE_VERIFIED`, one chip, revision v1.3). The admission model of the non-uniform engine is an operation count, not time.

**Mean or worst case?** `AutoConvolver` minimizes the worst callback by default (`AutoObjective::WorstCallback`), because a partitioned engine that is cheaper on average but concentrates its FFTs in a few callbacks misses deadlines first. The filter exchange is the counter-example to remember: the exchanged block costs +26 % to +29 % over a static block at 1-2 partitions and about +75 % at 64, so it is the worst callback of that engine (`BENCHMARKS.md` section 11).

**Stack?** Static call-graph bounds of the callbacks are below 512 B for the Q1.15 and Q1.31 engines. Measured on the ESP32-C6 (runs 7 and 8): net 440 B for `process_i32` and 488 B for stereo interleaved pass a 512 B budget; the Q1.15 compact `process_i16` path measures 524 B (508 B before the hybrid selection), the Q1.31 `process_i16` 568 B and `process_f32` 840 B (conversion wrappers) do not. The 512 B scope and criterion are the maintainer's decision; nothing was changed to meet them.

**Is "zero latency" honest?** The output for an input block is produced in the same call (`latency_samples() == 0`). A host that delivers fewer than `B` samples per callback to a uniform engine adds `B` samples of framing delay; the direct, hybrid and non-uniform engines exist for that case. The filter exchange adds no latency: it crossfades over one block.

## E. Efficiency

**How fast is it?** One 64-sample callback at 48 kHz (budget 1,333 µs): on the Ryzen 3 PRO 2300U, 3.3 µs at 256 taps to 7.0 µs at 8,192 (best candidate, `HOST_ONLY`); on one ESP32-P4 rev v1.3, 12 % of the budget at 256 taps up to 36 % at 8,192 (worst call 50 %); on one ESP32-C6, 77 % at 256 taps and **over budget from 1,024 taps** (117 % mean, 121 % worst; 164 % and 183 % at 2,048). Table, sources and caveats: README and `docs/BENCHMARKS.md`. So the C6 cannot run long exact filters at this rate, and the documents say so.

**Is the cost model right?** It reproduces its own data: C6 mean error 3.1 % (largest 17 %), P4 1.0 % (6.6 %), host hybrid means 6.2 %; the model's choice has regret at most 1.046 (C6, worst callback), 1.015 (P4, mean) and 1.155 (host, mean objective), with 98.7 % of the host points within 1.10 for the mean objective and 87 % for the worst-callback objective. Limits: not every host point is within 1.10 as the text of issue #30 asked (it stays open for that reason); the AVX2 profile reuses the SSE2 engine terms; Cortex-M and AArch64 profiles are estimates; host `p99` rows come from a shared virtual machine; the model is fitted to the same data it is checked on (`tests/auto_cost_model.rs` is not a held-out test).

**Is SIMD really used?** On x86-64 the emitted code contains FMA and 256-bit instructions inside the FFT (disassembly counts in `docs/SIMD_BACKENDS.md`, `HOST_ONLY`). On RISC-V the `f32` path is the scalar fallback (`Capabilities::simd_active == false`); no RVV or PIE acceleration is claimed. NEON and WASM SIMD128 are compiled but were not executed on hardware.

**Does it beat other crates?** There is no such claim: `docs/COMPETITIVE_ANALYSIS.md` compares architecture from the other crates' public READMEs and contains no performance comparison.

## F. Process, supply chain and law

**What do the dependencies carry?** Twelve normal dependencies including transitive ones (fourteen with `phastft`), all `MIT`, `Apache-2.0`, `MIT OR Apache-2.0` or `Unicode-3.0`; MPL-2.0 is compatible with all of them. `microfft` and `libm` are MIT: a binary distributor must carry their notices. `cargo-deny` and an advisory scan were not run for this document.

**Is the code AI-generated, and who owns it?** A large part was written with an AI assistant under the maintainer's direction (about a quarter to a third of the surviving lines are committed by `Claude`, and other contributions were AI-assisted). What backs the code is the independent oracle, the tests above and the device runs, not the author. Whether copyright subsists in purely generated parts is unsettled and no indemnity applies; the repository states the rights holder, the contributor confirmation, the `MPL-2.0` terms and the DCO in `docs/LICENSING.md`. No independent legal review has been done.

**Is the device evidence general?** No. One ESP32-C6 board, one ESP32-P4 chip of revision v1.3 (360 MHz, ROM `eco2`; `esp-hal` does not support it, ESP-IDF treats it as a separate build), one Ryzen host. A revision 3.0 P4, other boards and any Cortex-M are not measured.

**Can I reproduce it?** The commands, toolchains and raw logs are in the measurement directories and in `docs/BENCHMARKS.md` (measurement index); the lockfiles pin the crates; the ESP-IDF tree and the Espressif GCC are recorded but not pinned by Cargo (`hardware/esp32p4-idf/README.md`). Pinned firmware hashes are in each run's `fw.sha256`.

**Has anyone else reviewed it?** No independent reviewer has, which the organization's rules require before a release (SM-ENG-005: no agent approves its own changes); the maintainer merged the pull requests after hosted CI. That review and the first publication are the maintainer's decision.

## G. What is not done

Filter exchange for the non-uniform and hybrid engines, the fixed-point engines and `AutoConvolver::exchange_artifact` (#17); non-uniform and fixed-point MIMO and the dual-channel complex FFT (#18); the Q1.15 sweep on the ESP32-C6; a prepare-time `calibrate` mode, the AVX2 profile measurement and the regret target of #30; Cortex-M and AArch64 measurements; any WCET analysis; a contributor license agreement; an independent code and legal review; the crates.io publication.
