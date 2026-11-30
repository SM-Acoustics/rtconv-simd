<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Handoff: ESP32-C6 device run 1 (2026-11-28) — audit and next steps

Audience: the agent working on the owner's PC with the board attached. Written by the cloud
session that built the firmware (it cannot reach USB). Everything below marked **measured**
comes from the device report; **static** from disassembly; **hypothesis** is unverified and
must be tested before it drives a code change.

Read first: `AGENTS.md`, `docs/AGENTIC-ASSURANCE.md`, `hardware/esp32c6-embassy/README.md`.

## 0. Ground rules for this work

- Invariants (owner's brief, non-negotiable): library `#![no_std]`, `#![forbid(unsafe_code)]`,
  zero heap (no `alloc`), MSRV 1.89.0, no `// TODO`, no mocks, no CI weakening. "Stack peak
  < 512 B" is also from the owner's brief; it is **not** a silicon limit (HP SRAM is 512 KB).
  Which call paths it covers is an **open owner decision** (§5).
- The owner authorized flashing this board with pure-Rust firmware (esp-hal + embassy) after a
  verified full-flash backup (`device-run.sh` does both). Never commit `device-runs/`
  (the backup may hold Wi-Fi credentials / NVS data). Restore the original firmware with:
  `espflash write-bin --chip esp32c6 0x0 hardware/esp32c6-embassy/device-runs/20261128-201128/flash-backup.bin`
  (backup MD5 `5be983ea…`, verified against the chip's own MD5).
- Work on a branch, open a PR, do not merge, report what was actually verified. The owner
  decides on merges and on the open questions in §5.
- `run.log` printed by espflash contains the board MAC; redact it before committing logs
  (the copy in `measurements/2026-11-28-run1/` is redacted).

## 1. Project state at handoff (main = `11a79dd`, PR #34 merged)

- FPU-less targets (ESP32-C6 `riscv32imac`) now default to **Q1.31** in `AutoConvolver`
  (`NativeElem = i32`, `build.rs` emits `cfg(rtconv_native_q31)` / `cfg(rtconv_q31)`).
  `native-q15` = compact Q1.15 profile for extremely limited targets (owner decision: Q1.15
  is not professional-audio quality).
- Engines: `FixedQ31DirectConvolver` (`src/fixed/q31_direct.rs`, FIR Type I folding),
  `FixedQ31NonUniformConvolver` (`src/fixed/q31_nonuniform.rs`), `FixedQ15NonUniformConvolver`
  (`src/fixed/nonuniform.rs`), shared 32-bit-mantissa BFP FFT `src/fixed/fft_q31.rs`, spectral
  CMAC `src/fixed/spectral.rs`, auto layer `src/auto.rs` (`Q31_DIRECT_MAX_TAPS = 256`).
- Planner: `preset_esp32_c6_q15` / integer Viterbi DP with `ESP32_C6_Q15_INTEGER_MODEL`
  (`src/nonuniform/optimizer.rs`). The cost model is **uncalibrated** (issue #24) and is also
  used for Q1.31 plans.
- Firmware `hardware/esp32c6-embassy` (esp-hal 1.2.3, esp-rtos 0.4 / embassy, esp-println):
  `src/scenarios.rs` (8 integer-only scenarios, shared with `tests/esp32c6_device_scenarios.rs`,
  which pins `EXPECTED` hashes on the host), `src/main.rs` (timing with the 16 MHz system
  timer at µs resolution, stack paint/scan under `critical_section`), `device-run.sh`.
- Static stack tool: `scripts/riscv-stack-depth.py` (usage and limitations in its header).

## 2. Run 1 results (measured, `measurements/2026-11-28-run1/report.txt`)

Board: ESP32-C6 rev v0.2, 40 MHz crystal, 16 MB flash, Secure Boot / Flash Encryption off,
USB-Serial-JTAG `COM4` (VID 303A:PID 1001). Bootloader: ESP-IDF v6.1 2nd stage, flash
**DIO @ 80 MHz**; the app runs from flash through the cache (segment at `0x42010020`, 134,924 B
mapped; `.rwtext` only 4.6 KB). CPU clock **assumed** 160 MHz (`CpuClock::max()`), not measured.

| Scenario (64-sample blocks, 96 blocks) | mean µs | max µs | load mean / max (budget 1,333 µs) | bit-exact |
| :--- | ---: | ---: | :--- | :---: |
| auto Q1.31, 2,048 taps, `process_i32` | 2,898 | 3,903 | 217 % / 293 % | yes |
| auto Q1.15, 2,048 taps, `process_i16` | 3,057 | 4,289 | 229 % / 322 % | yes |
| Q1.31 direct 255 taps **folded** | 1,688 | 1,756 | 127 % / 132 % | yes |
| Q1.31 direct 255 taps unfolded | 1,084 | 1,098 | 81 % / 82 % | yes |
| NUPC Q1.31 1,024 taps | 2,921 | 3,063 | 219 % / 230 % | yes |
| NUPC Q1.15 1,024 taps | 2,852 | 2,985 | 214 % / 224 % | yes |
| NUPC Q1.31 2,048 taps | 2,896 | 3,902 | 217 % / 293 % | yes |
| NUPC Q1.15 2,048 taps | 3,053 | 4,294 | 229 % / 322 % | yes |

| Stack path (device high-water mark) | measured | static (same build, incl. wrapper) | budget 512 B |
| :--- | ---: | ---: | :--- |
| auto Q1.31 `process_i32` (native) | 480 | 48 + 432 = 480 | pass |
| auto Q1.31 `process_i16` (conversion) | 608 | 48 + 560 = 608 | fail |
| auto Q1.31 `process_f32` (conversion) | **880** | 32 + 624 = 656 | fail, **224 B unexplained** |
| auto Q1.15 `process_i16` (native, compact) | 528 | ≤ 48 + 496 = 544 | fail as reported |
| Q1.31 direct 255 folded `process_block` | 164 | 32 + 128 = 160 | pass |
| stereo `process_interleaved_i32` 2×1,024 | 544 | ≤ 160 + 432 = 592 | fail |

`RESULT=FAIL` comes only from the stack criterion (2/6 within); hashes 8/8, errors 0.

## 3. Findings (ranked)

### F1 — Real time not met for 1,024–2,048 taps at 48 kHz (blocking for the product)
- **Measured**: 2–3.2× over budget; the worst block (what real time must meet) is 293 % for
  Q1.31 2,048 taps.
- **Measured anomaly**: 1,024 taps cost the same as 2,048 taps (2,921 vs 2,896 µs mean). So the
  cost is not proportional to IR length: it is dominated by fixed per-sample/per-block work.
- **Static (host)**: the presets are
  - 1,024 taps: direct head 64 taps + FDL `B=32, N=64`, **30 partitions**;
  - 2,048 taps: head 64 + FDL `B=32, N=64`, 10 partitions + FDL `B=256, N=512`, 7 partitions.
  Small-`B` stages with many partitions are expensive per sample; the plan comes from the
  uncalibrated model (#24).
- **Measured**: Q1.15 is not faster than Q1.31 on this core (2,048 taps: 3,053 vs 2,896 µs),
  which supports the Q1.31 default.
- **Hypotheses to test, in this order**:
  1. CPU clock is not 160 MHz. Check first: count cycles with the Espressif performance
     counter (`mpcer` 0x7E0 = 1 to count cycles, `mpcmr` 0x7E1 = 1 to enable, read `mpccr`
     0x7E2; this is what ESP-IDF's `esp_cpu_get_cycle_count` uses on C6-class cores) over a
     10 ms system-timer interval. The standard `mcycle` CSR may not exist on this core;
     probe it in a guarded way only. Record cycles/µs.
  2. Plan choice (cost model #24): profile per stage on the device (direct head per sample;
     FFT/IFFT N=64 and N=512 per step; CMAC per partition; untangle/tangle) with the cycle
     counter, feed the numbers into `ESP32_C6_Q15_INTEGER_MODEL` (and a Q1.31 variant), and
     re-plan. Rough paper estimate (**hypothesis**, verify on device): a 64-tap head plus a
     uniform `B=64, N=128` FDL for 2,048 taps is of the order of 150k cycles per 64-sample
     block, below the 213k-cycle budget at 160 MHz.
  3. Instruction cache / XIP: hot code runs from flash (DIO 80 MHz) through a 32 KB cache.
     Measure the same scenario with the rtconv hot functions in RAM (`.rwtext`) or with QIO
     flash mode, and compare. With fat LTO the library objects are merged, so a linker-script
     filter needs `lto = false` / per-crate objects; do it in the firmware only (the library
     must stay free of `unsafe`, and `#[unsafe(link_section)]` would violate that).
  4. Inner-loop codegen: exact `i64` accumulation costs `mul` + `mulh` + carry
     (`add`/`sltu`/`add`) per product on RV32IMAC. Remove bounds checks and extra induction
     variables in hot loops (see F2). A `mulh`-only (non-exact, truncating) MAC path would
     roughly halve the multiply work but changes the exactness contract: **owner decision**.
- **Acceptance**: worst block ≤ 100 % (ideally ≤ 70 % to leave headroom for I2S/DMA and
  other tasks) for the target IR length, bit-exact against new pinned host hashes, measured
  over ≥ 3 runs.

### F2 — FIR Type I folding is slower than unfolded on this core
- **Measured**: folded 1,688 µs vs unfolded 1,084 µs (same hash, so both are exact).
- **Static** (`FixedQ31DirectConvolver::process_block` in the firmware build): the folded inner
  loop is **30 instructions per tap pair** (3 loads; `(a & b) + ((a ^ b) >> 1)`; `mul` + `mulh`;
  two `i64` accumulators with carries; a masked parity add; an extra bounds check and four
  induction variables). The exact-split trick from commit `236345e` saves one multiply but adds
  more ALU work than it saves on this core.
- `AutoConvolver` selects the folded form for symmetric filters up to 256 taps, so the
  production path is pessimized today.
- **Options**: (a) disable folding on RV32 targets (keep it where the multiplier is the
  bottleneck); (b) rewrite the folded loop with one accumulator and no per-iteration bounds
  check, then re-measure; (c) choose folded or unfolded at `prepare` time from a measured
  per-target cost. Keep the host test that folded and unfolded are bit-identical.
- **Also check**: the C reference "~56,000 cycles per 64-sample block" for the 255-tap folded
  crossover is about 3.4 cycles per tap, which is not reachable with exact 64-bit accumulation
  on RV32IMAC (at least load + `mul` + `mulh` + 3 carry ops per tap). Confirm with the owner
  what that reference computed (sample format, accumulator width, rounding) before using it
  as a target.

### F3 — Stack: two measurement issues and one real overrun class
- **Measurement overhead**: the firmware measures from inside `peak_stack_bytes`, so the
  wrapper closures of `measure_blocks` (32–160 B, static) are counted. Calibrate by also
  measuring an empty block closure and report `measured − baseline`, or measure from the
  closure itself. With the wrapper removed, the native paths are ≈ 432 B (Q1.31 `process_i32`)
  and ≤ 496 B (Q1.15 `process_i16`), inside 512 B.
- **Unexplained**: `process_f32` on the Q1.31 engine measured 880 B, against a static 656 B
  (only `process_f32_on_q31` → `process_q31_engine` → NUPC; no second stack adjustment, no
  ROM calls on that path). Hypotheses: (1) an interrupt still runs during the measurement
  (check how esp-hal/esp-rtos implement `critical_section` on RISC-V: global MIE vs priority
  threshold; read `mstatus` inside the section, or count interrupts during it); (2) something
  outside the analyzed call graph. Repeat the measurement several times and report min/max.
- **Real overruns** (if the budget applies to them): conversion paths (`process_i16` /
  `process_f32` on the Q1.31 engines; `process_i32` / `process_f32` on Q1.15 engines, whose
  64-sample `i16` buffers alone are 256 B) and the stereo interleaved wrapper. Options: smaller
  or zero conversion buffers (per-sample conversion through the non-uniform engine, which
  works sample by sample anyway), or a budget that applies to native paths only (**owner
  decision**). `prepare` is far above 512 B (static: `<i32 as AutoElem>::prepare` 3,168 B
  of frames); it is not a real-time path but sizes the task stack.

### F4 — Measurement methodology gaps (fix before drawing conclusions)
- Timing uses `Instant` at µs resolution with interrupts enabled; cycles are `µs × 160`
  (assumed clock). Use the cycle counter (F1.1) and also count retired instructions
  (performance counter event) to get CPI.
- One run only; report mean, max, and spread over ≥ 3 runs.
- Real time is decided by the worst block; report `max` as the primary figure.
- No per-stage breakdown; add it (F1.2).

### F5 — Reporting and status
- Bit-exactness on RV32IMAC is now verified on silicon (8/8 against host hashes); speed and
  stack are not. When updating `README.md` / `hardware/esp32c6-embassy/README.md`, mark
  numerics `DEVICE_VERIFIED`, performance `FAIL (run 1)`, and link this file.
- The flash backup and the MD5 check worked from Git Bash on Windows; the non-interactive
  monitor capture worked (the concern before the run).

## 4. Suggested order of work

1. Reproduce run 1 (`./device-run.sh`; it re-reads the flash each time, so a later run backs
   up the test firmware, not the original one: keep `device-runs/20261128-201128/`).
2. Add a cycle-counter clock check and per-stage profiling to the firmware (firmware-only
   `unsafe`, audited, as the existing paint/scan).
3. Fix the stack measurement baseline; investigate the 224 B `process_f32` gap.
4. F2 folding: measure options, pick per target.
5. F1 plan/cost model: calibrate #24 from step 2, re-plan, re-measure; consider IRAM/QIO.
6. Every change: `cargo test --release` (default, `native-q15`, `native-q31`, `fixed-q31`,
   `--all-features`, `--no-default-features`), `cargo clippy --all-targets --all-features --
   -D warnings` **with the current stable toolchain** (CI uses stable; clippy 1.100 added
   `chunks_exact_to_as_chunks`), MSRV 1.89.0 (`cargo +1.89.0 test --all-features`), the
   harness and firmware builds, and re-pin `EXPECTED` hashes only when output intentionally
   changes (explain why in the commit).

## 5. Open decisions for the owner

1. Scope of the 512 B stack budget: every public processing call, or native-domain paths
   only (conversion helpers and `prepare` documented separately)?
2. Is a non-exact `mulh`-only Q1.31 MAC acceptable (error well below 24-bit LSB on average,
   but not bit-exact to the current `i64` path), or must Q1.31 stay exact?
3. Target workload: IR length(s), channels, sample rate and how much CPU the convolver may
   use per block (with I2S, control and possibly radio running).
4. What the 56,000-cycle C reference measured (F2).

## 6. Commands

```bash
# Board (Git Bash on the PC with the ESP32-C6)
cd hardware/esp32c6-embassy && ./device-run.sh          # ESPFLASH_PORT=COM4 if needed
espflash write-bin --chip esp32c6 0x0 device-runs/20261128-201128/flash-backup.bin  # restore

# Static stack of a path in the firmware build
llvm-objdump -d -C --no-show-raw-insn target/riscv32imac-unknown-none-elf/release/rtconv-esp32c6-embassy > fw.dis
python3 ../../scripts/riscv-stack-depth.py fw.dis 'AutoConvolver>::process_q31_engine'

# Host checks
cargo test --release --features fixed-q31 --test esp32c6_device_scenarios -- --nocapture
cargo +1.89.0 test --all-features
```
