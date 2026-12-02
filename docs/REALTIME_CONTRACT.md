<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Real-Time Contract (`docs/REALTIME_CONTRACT.md`)

Aligned with `SM-ENG-002` (*Proposed v1*): `prepare()` belongs to **Class B** (off-callback bounded preparation); `process_sample()`, `process_block()`, and `reset()` belong to **Class A** (hard-deadline audio processing).

## Class A Invariants (`HOST_TESTED`)

1. **Zero heap activity**: Verified via serialized `GlobalAlloc` (`tests/no_alloc_rt.rs`) for `DirectConvolver`, `UniformConvolver` (`N64..=N16384`), `HybridConvolver` (`BURST` and `SPREAD`), `NonUniformConvolver` (up to `N16384`, including staged `rfft_forward_step` / `rfft_inverse_step`), `NonUniformPlan::optimize`, `optimize_block_mode`, `preset_esp32_*`, `FixedQ15DirectConvolver`, `FixedQ15UniformConvolver` (`N64..=N2048`), `FixedQ15NonUniformConvolver` (up to `N2048`, including staged `rfft_q15_bfp_step_with_scratch` / `irfft_q15_bfp_step_with_scratch`), `AutoConvolver` (including `AutoEngine::NonUniform` in-place DP), `MicroFftBackend`, `SimdFixedFftBackend`, and `PhastFftBackend` (with pre-initialized planners up to `N16384`). Also covered since: the Q1.31 engines, `MimoConvolver` (`prepare`, `set_path`, `process_block`, `reset`), `FilterBank` (construction and `prepare`) with `process_block_crossfade`, and `AutoConvolver` with hints (the hybrid and, at 98,304 taps, the non-uniform engine).
2. **Zero blocking operations**: No mutexes, channels, threads, syscalls, file I/O, or logging in `src/`.
3. **Zero runtime CPUID, partition optimization, or FFT planning in callback**: `SimdBackend`, `NonUniformPlan::optimize` (Class B), and `PhastFftBackend` planners are resolved once prior to streaming.
4. **Bounded per-callback work**:
   - `DirectConvolver`: `O(B · L)` multiply-adds per block of `B` samples and IR length `L`.
   - `UniformConvolver`: `1 RFFT(2B) + P · (B + 1)` CMACs `+ 1 IFFT(2B)` per `B`-sample block (`P = ceil(L / B)`).
   - `HybridConvolver (BURST)`: `O(B_host · B_tail)` direct work every callback + 1 `UniformConvolver(B_tail)` every `B_tail / B_host` callbacks.
   - `HybridConvolver (SPREAD)`: `O(B_host · B_tail)` direct work + `ceil((P - 1) / (B_tail / B_host - 1))` past-partition CMACs on pre-completion callbacks, and `RFFT + 1 CMAC(p=0) + IFFT` on the completion callback.
   - `NonUniformConvolver` & `FixedQ15NonUniformConvolver` (time-distributed, Issue #16): each FDL stage subdivides its block into `U = rfft_steps + P + ifft_steps` atomic work units (`log2(B)` steps/transform in `SimdFixedFftBackend`, `log2(2B)` in `fft_q15`, `1` in monolithic backends) distributed via the periodic ceiling schedule `target(slot) = ceil((slot + 1) * U / span)` over `span = min(slack_s, B_s - 1) + 1` samples with deferral `defer_s = slack_s.saturating_sub(B_s - 1)`. Any contiguous `H`-sample callback (`H = q * B_s + rem`, regardless of alignment) executes at most `q * U + min(U, ceil(rem * U / span))` units, with zero integer division in the per-sample loop (power-of-two `2 * B_s` output delay rings).
5. **State transition safety**: `HybridConvolver::set_tail_spreading()` returns `Err(ConvError::InvalidStateTransition)` if called mid-cycle (`tail_pos != 0 || acc_primed`). Out-of-range staged transform steps likewise return `Err(ConvError::InvalidStateTransition)`.
6. **Panic freedom**: All buffer lengths, indices, and workspace sizes are validated via typed `ConvError` returns; `#![forbid(unsafe_code)]` is enforced at crate root. What is checked, and how:
   - `tests/panic_free_source.rs` scans `src/` and fails on `unwrap()`, `expect(`, `panic!`, `unreachable!`, `todo!` or `unimplemented!` outside unit-test modules (none today). What remains are `debug_assert!` (compiled out of release builds), compile-time `const` assertions, and `assert!` inside `const fn` run on the built-in cost-model presets (a compile error, not a run-time event).
   - `tests/absurd_use_cases.rs` drives the public API with lengths near `usize::MAX`, empty, all-zero, non-finite and subnormal filters and input, hostile file bytes (440 cases, 274 refused with typed errors, none panicking) and calls after an error, in debug builds too (the MSRV job), where integer overflow panics.
   - Found and fixed by that test: the `const fn` sizing and selection functions of `auto` overflowed for absurd lengths (a panic in debug builds, a silent wrap in release builds). They are now bounded by `auto::AUTO_MAX_TAPS = 2^22` taps: above it the sizes are `usize::MAX` and `select_*` treats the filter as `AUTO_MAX_TAPS` long. All public `SelectionProfile` methods (`direct`, `hybrid`, `nupc`, `select_*`, `select_*_within`) likewise use overflow-free saturating arithmetic: `select_*_within` returns `None` for `taps > AUTO_MAX_TAPS` (including `deadline_units == u64::MAX`) and never admits a saturated cost (`u64::MAX`) under a finite deadline (`deadline_units < u64::MAX`), and `hybrid` bounds worst-callback tail steps for `l >= b` by `ceil(l / b)`.
   - Indexing and slicing are protected by the typed length checks at every entry point; no tool proves their absence of panics, and `microfft` and `fearless_simd` keep internal length assertions that the callers' checks make unreachable (see "Transitive dependencies").
7. **Trusted input (documented behavior, not validated in the callback)**: the engines do not scan their input for `NaN` or infinities (Class A has no time for it). A non-finite sample poisons the output for a bounded time and the engine then heals by itself, without `reset()`: `P + 1` blocks for the uniform engine (`P` partitions: the spectrum stays in the delay line for `P` blocks and the overlap-save frame carries it into the next), `L` samples for the direct engine; `reset()` clears it at once (`tests/absurd_use_cases.rs`). An application that cannot trust its input must sanitize it before the engine; non-finite *coefficients* are refused by `prepare` (`ConvError::NonFiniteCoefficient`).
8. **Filter exchange (`FilterBank`, issue #17)**: `FilterBank::prepare` is Class B (FFTs, own scratch, may run on another thread); `UniformConvolver::process_block_crossfade` is Class A and costs one forward and one inverse transform like a static block plus a second multiply-accumulate pass, so the exchanged block is the engine's worst callback: +26 % to +29 % at 1-2 partitions up to about +75 % at 64 (`BENCHMARKS.md` section 11, `HOST_ONLY`). Budget for it, not for the static block.

## IEEE 754 Subnormal Guard

`f32` engines flush every magnitude below `simd_kernels::DENORMAL_GUARD = 2^-63` (≈ `1.08e-19`, ≈ −379 dBFS) to zero, at these points:

- input samples;
- IR coefficients and their partition spectra (at `prepare`);
- each FDL input slot after its forward FFT completes;
- the spectral accumulators before the inverse FFT starts;
- the output samples.

Guarding both inputs and coefficients at `2^-63` means every non-zero product is `≥ 2^-126`, a normal number. The slot, accumulator and output flushes remove subnormal residues left by cancellation. A decaying input therefore drains to exact zeros (`tests/denormal_guard.rs`, covering all sizes up to `N16384` and time-distributed Strategy-1 NUPC; `tests/absurd_use_cases.rs` re-checks it through the public API for tiny, subnormal and decaying inputs and coefficients).

**Standard and policy (IEEE Std 754-1985).** The guard is an application-level value substitution made around the arithmetic, not a change of it. Under IEEE Std 754-1985 every operation is performed as if it first produced a result correct to infinite precision and unbounded range and then rounded it (§4; §4.1: the nearest representable value), and the single format includes the denormalized numbers (§3.2.1, item 4), so a result below `2^E_min` is delivered as the nearest denormalized number or zero, not flushed: flush-to-zero in the arithmetic would depart from the default behavior of the standard. §7.4 concerns only when underflow is *signaled* (by default only when both tininess and loss of accuracy are detected; the delivered result "might be zero, denormalized, or ±2^E_min"), and the standard says nothing about speed. The `f32` operations in this crate therefore stay conforming, and the slowdown the guard avoids is a property of the implementation (x86 microcode assists), not of the standard. Why `2^-63`: the single format has `p = 24` and `E_min = −126` (§3.1, Table 1); a number with biased exponent 0 and a non-zero fraction is denormalized (§3.2.1, item 4; the term is "subnormal" in IEEE 754-2008 and 2019), and `2^-63 · 2^-63 = 2^-126` is the smallest normal number. Flushing is an accuracy decision, not a conformance one: the substituted values are about 380 dB below full scale, far under the 24-bit noise floor (−144 dBFS).

**Measured cost, per target.**

| Target | Without the guard | With the guard | Evidence |
| :--- | :--- | :--- | :--- |
| x86-64 (Ryzen-class, SSE2), no FTZ/DAZ | 1,024-tap `DirectConvolver`: 346 µs per 32-sample block for 1e-37 inputs instead of 4.3 µs (52 % of a 666 µs budget); up to 80× slower direct, 50× slower hybrid, 15× slower permanently with a deep-tail `f64` design | normal-signal cost in every case | `benches/denormal_bench.rs`, `BENCHMARKS.md` section 6, `HOST_ONLY` |
| ESP32-P4 FPU (rev v1.3, 360 MHz) | a multiply-accumulate loop costs 19.0 cycles per MAC on normal operands and 21.0 on subnormal ones (+10 %); the crate's direct engine, which flushes, costs +2.3 % on subnormal input (91.9k → 94.1k cycles per block at 255 taps) | the P4 FPU has no large subnormal penalty and the engines do not depend on it | `hardware/esp32p4-idf/measurements/`, `BENCHMARKS.md` section 10.4, `DEVICE_VERIFIED` for that chip |
| ESP32-C6 (no FPU) | not applicable: the Q1.15 and Q1.31 engines are integer-only | not applicable | by construction |

**The guard is not linear (adversarial review, F06).** Replacing small values by zero is a non-linear map `g`: `engine(x1 + x2)` is not exactly `engine(x1) + engine(x2)` when each of two sub-guard inputs is flushed alone and their sum is not (`tests/denormal_guard.rs`, `the_guard_is_not_strictly_linear_but_the_violation_is_one_guard_wide`). The deviation is bounded: every flushed value is off by less than `2^-63`, an input flush reaches an output scaled by `|h[k]|`, an output flush is off by less than `2^-63`, so for the superposition of two signals `|engine(x1 + x2) − engine(x1) − engine(x2)| ≤ 2^-63 (3 ‖h‖₁ + 3)` (about −358 dBFS for `‖h‖₁ = 2.8`; the measured worst case in the test is −370 dBFS, `HOST_TESTED`). The property is irrelevant for audio at 16 to 32 bits, but it matters to anyone using the engine inside a procedure that assumes exact linearity or exact homomorphism (system identification, a null test against a reference below −350 dBFS, an adaptive filter whose gradient assumes linearity), and the crate has **no switch to turn the guard off** (open: a build-time feature is the cheap way, the guard is a constant `2^-63` in `simd_kernels`). The fixed-point engines are not affected: they have no subnormals.

Hosts may still enable FTZ/DAZ in their audio thread for complete coverage; the crate cannot do it itself under `#![forbid(unsafe_code)]`.

## Transitive dependencies in the audio path

Read from the dependency sources (not machine-checked); the callers' length checks make every panic path below unreachable.

- `microfft 0.6.0`: `rfft_*` calls `.try_into().unwrap()` on fixed-size arrays of compile-time length `N/2` (infallible); no heap.
- `phastft 0.4.1` (feature `phastft`, desktop only): its `r2c_fft_f32_with_planner_and_opts` and `c2r_fft_f32_with_planner_and_opts` contain `assert_eq!` length checks; `PhastFftBackend` validates every length first and returns `Err(ConvError)`. `PlannerR2c32::new()` allocates twiddles **only at setup**, before streaming. `default-features = false`: no `rayon`, no threads.
- `fearless_simd 1.3.0`: `from_slice`/`store_slice` panic only when a slice is shorter than the lane count; every caller guards its loop with `i + lanes <= n` or an exact power-of-two `half % lanes == 0`.

Stack and scratch of the FFT backends are in `docs/MEMORY_MODEL.md` and `docs/SIMD_BACKENDS.md`.

## Admission-Control Model (`NonUniformBudget`)

`NonUniformPlan::estimated_worst_ops_per_callback` (and backend-specific `estimated_worst_ops_for_backend` / `check_budget_for_backend`) is an alignment-independent **operation count**, not a cycle count. For any contiguous host callback of `H` samples (`H = q * B_s + rem`) it sums:

- the direct-head MACs (`L_0 · H`);
- for each FDL stage, `q` full blocks (`2 * transform_ops + P * 4 * (B_s + 1)`, with `transform_ops = 5 * N * log2 N`) plus the worst-case operation cost of `u_rem = min(U, ceil(rem * U / span))` subdivided units (assigning highest-cost transform steps before CMAC partitions).

Deterministic per-sample op-count traces (`tests/time_distributed_fft.rs`, using `stage_work_item_ops`) verify that every sliding `H`-sample window across all alignments satisfies `actual_callback_ops <= estimated_worst_ops_per_callback()` (and `<= estimated_worst_ops_for_backend(&fft)` for monolithic backends such as `MicroFftBackend`), achieving `peak/mean = 1.21×–1.76×` on Strategy-1 plans (`4k`–`64k` taps, `H = 64`).

Memory admission for `FixedQ15NonUniformConvolver` includes both workspace bytes (shared Q1.15 input ring, power-of-two `2 * B_s` Q1.23 output rings, per-stage `i64` accumulators also serving as in-place FFT buffers) and `instance_bytes` (`< 4 KiB`).

## Empirical Measurements vs. Formal WCET

Nothing in this repository is a worst-case execution time proof (`TARGET_RT_VALIDATED = OPEN`); the measurements below say what was observed, on what, and what they leave out.

| Source | What is measured | What it leaves out |
| :--- | :--- | :--- |
| Host benchmarks (`HOST_ONLY`: Windows Ryzen 3 PRO 2300U for sections 1-6 of `BENCHMARKS.md`, a shared Linux container for 7-9, the same Ryzen under WSL2 with the process pinned for 10-11) | GUM Type A mean ± expanded uncertainty (`k = 2`), median, `p95`, `p99`, `p99.9` and observed maximum per callback, timer overhead subtracted | OS scheduler preemption and a shared virtual machine inflate tails (a single `p99` can move by 2×); observed maxima are not WCET |
| ESP32-C6 (`DEVICE_VERIFIED`, one board, 160 MHz) | cycles from the CPU's own counter (Espressif performance-counter CSRs), mean and worst of a fixed number of calls; the worst call includes the first, cold-cache one; stack high-water marks by painting | interrupts, DMA and RTOS/HAL overhead of a real application share the core; a finite run is not a bound |
| ESP32-P4 (`DEVICE_VERIFIED`, **one chip, revision v1.3, 360 MHz**) | cycles from the standard `cycle` CSR with interrupts masked around every timed callback (`xPortSetInterruptMaskFromISR`) and the other core idle | by masking interrupts it **excludes** interference from interrupts, the FreeRTOS tick, Ethernet and the second core; flash/PSRAM cache effects of a loaded system are not exercised. A revision 3.0 chip is another part |

Stack. The static call-graph bounds of the audio callbacks (sum of frame sizes along the deepest direct-call path, compile-only, panic paths excluded) and the measured high-water marks on the C6 are different things and both are reported (`hardware/esp32c6/README.md`, run reports). The 512 B stack criterion of the C6 firmware is met by 3 of 6 measured paths in runs 7 and 8: net `process_i32` 440 B and the stereo interleaved path 488 B pass; the Q1.15 compact `process_i16` path measures 524 B (508 B before run 7), the Q1.31 `process_i16` 568 B and `process_f32` 840 B (conversion wrappers) do not. Formal hard-RT certification requires target-specific static timing analysis, cache and interrupt modeling and hardware-in-the-loop stress testing.
