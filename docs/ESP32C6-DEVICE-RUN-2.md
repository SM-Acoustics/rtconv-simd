<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-C6 device run 2 (2026-11-28): measured clock, cycle profile, stack

Follow-up to the first device run (`hardware/esp32c6-embassy/measurements/2026-11-28-run1`): the
measured clock, the cycle profile and the stack. This report is the state of 2026-11-28 (before the
Q1.31 hybrid was selected automatically): for the later runs and the current numbers see
`docs/BENCHMARKS.md` section 10 and `hardware/esp32c6-embassy/measurements/`. **Measured** = read from the device report
(`hardware/esp32c6-embassy/measurements/2026-11-28-run2/report.txt`); **static** = from the
disassembly of the flashed ELF; **model** = arithmetic on measured numbers, not measured end to end.

## 1. What was run

| Item | Value |
| :--- | :--- |
| Firmware | `hardware/esp32c6-embassy` built from commit `48cdf76`, `rustc 1.100.1` (the CI toolchain), ELF SHA-256 `45570b17…` (`firmware.sha256`) |
| Board | ESP32-C6 rev v0.2, 40 MHz crystal, 16 MB flash, Secure Boot and Flash Encryption off (same board as run 1) |
| Flashing | `espflash 4.7.0` on the Windows side, COM4, from a WSL shell (the repo and the toolchain live in WSL). The flash had been restored to the original firmware and verified by MD5 before this session; `device-run.sh` was **not** re-run, so no new backup of the test firmware exists. |
| Runs | One boot; every scenario is timed 3 times and every stack path measured 3 times inside it. |
| Hashes | 8/8 equal to the host values in all runs (`bit_exact=yes`). Numerics are `DEVICE_VERIFIED` for this board. |
| `RESULT` | `FAIL` (stack criterion, §6; hashes and errors pass). |

## 2. CPU clock (hypothesis F1.1: refuted)

Cycles of the Espressif performance counter (`mpccr`, CSR `0x7E2`, the one `esp-hal` reads in its RNG)
counted over 10 ms of the 16 MHz system timer, three times: **159,846 / 159,975 / 159,975 kHz**,
median 159,975 kHz against the 160,000 kHz configured. The 160 MHz assumption of run 1 was right;
the real-time shortfall is not a clock problem. The counter advances; the report does not show whether the bootloader
had started it or `ensure_running` did (the code writes the control CSRs only if two back-to-back
reads are equal).

Budget of one 64-sample block at 48 kHz: **213,299 cycles** (3,333 cycles per sample).

## 3. Cycles per block (measured, 3 runs)

| Scenario | Mean cycles (runs 2–3) | % of budget | Worst block (3 runs) | % of budget | Spread of means |
| :--- | ---: | ---: | ---: | ---: | ---: |
| auto Q1.31, 2,048 taps | 462,096 | 216.6 % | 621,868 | **291.5 %** | 0.12 % |
| auto Q1.15, 2,048 taps | 488,180 | 228.9 % | 686,054 | 321.6 % | 0.12 % |
| Q1.31 direct 255 taps, folded | 269,799 | 126.5 % | 280,018 | 131.3 % | 0.04 % |
| Q1.31 direct 255 taps, unfolded | 173,351 | **81.3 %** | 174,819 | 82.0 % | 0.01 % |
| NUPC Q1.31, 1,024 taps | 462,916 | 217.0 % | 485,608 | 227.7 % | 0.16 % |
| NUPC Q1.15, 1,024 taps | 455,610 | 213.6 % | 477,564 | 223.9 % | 0.13 % |
| NUPC Q1.31, 2,048 taps | 461,898 | 216.5 % | 621,755 | 291.5 % | 0.12 % |
| NUPC Q1.15, 2,048 taps | 487,868 | 228.7 % | 686,872 | 322.0 % | 0.12 % |

The worst block is identical in the three runs (the schedule is deterministic); the two 255-tap
worst values include the cold-cache first run (steady state 269,847 and 173,399). The cycle numbers
agree with run 1's microsecond timing at 160 MHz (e.g. 2,898 µs ↔ 463k cycles).
Per sample: 3,333 available, 7,217 used on average, 9,717 in the worst block.

## 4. Where the cycles go

**Plans** (`RTCONV|PLAN|`, as `preset_esp32_c6_q15` builds them): 1,024 taps = direct head 64 + FDL
`B=32, N=64`, 30 partitions; 2,048 taps = head 64 + FDL `B=32`, 10 partitions + FDL `B=256, N=512`,
7 partitions.

**Direct head** (`RTCONV|STAGE|direct_*`, one 64-sample block): unfolded 10.6 cycles per tap and
sample at 255 taps (14.5 at 33: a fixed part of about 9.5k cycles per block), folded 16.5 at 255
(20.1 at 33). Unfolded is faster at every length.

**Uniform FDL**, built from the public `FixedQ31PartitionedConvolver` (the Q1.31 FFT and CMAC are
crate-private), linear fit of cycles per `process_block(B)` against the partition count `P`:

| `B` | fixed per call (FFT + IFFT + copies) | per partition (CMAC) | fixed per 64 samples | CMAC per partition per 64 samples |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 37,734 | 3,902 | 75,467 | 7,803 |
| 64 | 81,251 | 7,705 | 81,251 | 7,705 |
| 128 | 176,154 | 15,050 | 88,077 | 7,525 |
| 256 | 393,742 | 26,742 | 98,436 | 6,686 |

A complex multiply-accumulate bin (4 real products) costs 104 to 119 cycles; the FFT/IFFT pair
of an FDL stage costs 75k to 98k cycles per 64 samples whatever `B` is.

**2,048-tap plan, mean 461.9k cycles** (model: isolated stages + measured): direct head 51k (11 %),
FFT/IFFT of the two FDL stages 174k (38 %), CMAC 125k (27 %), **112k (24 %) outside the isolated
stages** (the non-uniform engine's per-sample scheduling and ring handling; not itemized).

**The "1,024 taps cost the same as 2,048" anomaly of run 1 is a coincidence of the plans**, not
fixed per-sample work: 30 partitions at `B=32` (310k per 64 samples in the stage model) cost about
as much as 10 at `B=32` plus 7 at `B=256` (299k); with the engine overhead of 100k to 110k that
adds in both cases, the totals are 463k and 462k.

**Re-planning cannot close the gap** (model, isolated stages only, 64-sample blocks; the shipped
plan is 349.9k): the best alternatives built from the same measured costs are head 128 + `B=128`×15
at 292.4k (−16 %), head 64 + `B=64`×3 + `B=256`×7 at 300.8k (−14 %), head 255 + `B=256`×7 at 318.6k
(−9 %). All stay above 137 % of the budget before adding the engine overhead, so the planner is not
the main lever. Changing a plan also changes the pinned hashes, so no plan was changed here. To
bring the worst block to 100 % the cost must fall by 2.9×, to 70 % by 4.2×: it needs cheaper
kernels (the exact `i64` product is `mul` + `mulh` + carry), a smaller or slower target workload,
or the non-exact MAC of owner decision 2.

## 5. Folding (F2: confirmed and fixed)

Folded is 1.4 to 1.6× slower than unfolded at 33, 65, 129 and 255 taps. `prepare` / `prepare_with`
no longer fold on `riscv32` (so `AutoConvolver` does not either); the device confirms the
production path now runs the unfolded kernel (`RTCONV|STAGE|direct_default|… symmetry=None`,
173,356 cycles) with the same hash. `prepare_folded` keeps the folded kernel reachable and tested
on every target. Other targets are unchanged (not measured).

## 6. Stack (F3)

`peak` is the device high-water mark; `net` is `peak` minus `baseline` (20 B, an empty call through
the same measuring closure); the spread over 3 repeats is **0 B on every path** (deterministic).
`static` comes from `scripts/riscv-stack-depth.py` on the same ELF after fixing its parsing.

| Path | static | peak | net | 512 B |
| :--- | ---: | ---: | ---: | :---: |
| Q1.31 native `process_i32` | 448 | 480 | 460 | yes |
| Q1.15 compact `process_i16` | 496 | 528 | 508 | yes |
| Q1.31 direct 255, default path | 144 | 164 | 144 | yes |
| stereo interleaved `i32`, 2×1,024 | inlined, no symbol | 544 | 524 | **no, 12 B over** |
| `process_i16` on Q1.31 (conversion) | 576 | 608 | 588 | no |
| `process_f32` on Q1.31 (conversion) | 848 | 880 | 860 | no |

* **The 224 B "unexplained" gap of run 1 was a bug of the static tool**, not an interrupt:
  `llvm-objdump` prints local labels (`<.L0 >:`) inside function bodies, and the tool took each as
  a new function, cutting the body at its first label and losing the calls after it
  (`process_f32_on_q31` showed 400 B and no callee; fixed it is 848 B). With it fixed,
  `static + 32 B = peak` on the three Auto paths and on Q1.15 (the 32 B is the measuring closure's
  frame). Interrupts are masked during the measurement (`critical_section` clears `mstatus.MIE` on
  RISC-V) and the spread is zero.
* `net` over-estimates by about 12 B on those paths (the empty-call baseline is 20 B, the real
  closure frame 32 B). So the two conversion paths fail by far (576 and 848 B), the three native
  paths pass, and **the stereo path is at the limit**: with a 32 B frame it is 512 B, which passes
  `<= 512` and fails the brief's `< 512`. It cannot be settled from this measurement.
* **The stack depends on the compiler**: the same sources built with `rustc 1.99.1` measured 464 /
  592 / 864 / 512 / 164 / 528 B (stereo passing); with `1.100.1` (the CI toolchain, and the one of
  run 1) 480 / 608 / 880 / 528 / 164 / 544 B. A 512 B budget has no margin on two paths.

## 7. Handoff hypotheses, scorecard

| Hypothesis | Result |
| :--- | :--- |
| F1.1 CPU clock is not 160 MHz | **Refuted** (159,975 kHz measured). |
| F1 "1,024 = 2,048 taps because of fixed per-sample work" | **Revised**: coincidence of two plans of equal cost; 24 % of the cycles are engine overhead outside the stages. |
| F1.2 plan / cost model | Data collected (§4); re-planning gains at most about 16 % in the model; not applied. The cost model of #24 was **not** recalibrated in code. |
| F1.3 instruction cache / XIP | **Not tested** (needs a linker-script change or QIO mode). The direct loop runs at CPI ≈ 1 (10.6 cycles for about 10 instructions per tap), so it is not cache-bound; the FFT code was not checked. |
| F1.4 inner-loop codegen | Only the folding part (F2). The FFT and CMAC loops were not rewritten. |
| F2 folding slower | **Confirmed and fixed** (§5). The "56,000-cycle C reference" question is still open (owner decision 4). |
| F3 stack: wrapper overhead | **Confirmed**: 20 to 32 B, now subtracted and reported. |
| F3 stack: `process_f32` 224 B gap | **Explained**: static-tool bug (§6), fixed. |
| F4 spread over 3 runs, cycle counter | Done. Retired-instruction count (CPI) **not** done: the Espressif counter counts one event at a time and its event encoding was not verified. |

## 8. Open decisions for the owner (§5 of the handoff, with the new data)

1. **Scope of the 512 B budget.** Native paths: 448 / 496 / 144 B pass, stereo is at 512 B; the two
   conversion paths (576, 848 B) fail. Build-to-build (compiler) variation is 16 B.
2. **Non-exact `mulh`-only MAC.** The data cannot size its effect; it needs a prototype. Exact
   Q1.31 alone cannot get the 2,048-tap plan under 100 % (§4).
3. **Target workload.** With the exact kernels the 2,048-tap, 48 kHz, 64-sample plan needs 2.9× to
   4.2× fewer cycles; what fits today is the 255-tap direct crossover (81 % of the budget alone).
4. **What the 56,000-cycle C reference measured.** The unfolded exact kernel takes 173k cycles for
   the same 255-tap block.

## 9. Not done / limits

One board, one boot (three timed repetitions inside it). No re-run of `device-run.sh`. No IRAM/QIO
experiment, no retired-instruction counter, no change to the planner or its cost model, no change to
the FFT/CMAC kernels. The stage costs come from public engines used as isolated stages: they omit
the non-uniform engine's own overhead (24 % here). The flash currently holds the test firmware; the
original firmware is restored with the command in the handoff (verified backup MD5 `5be983ea…`).

## 10. Reproduce

```bash
cd hardware/esp32c6-embassy
RUSTUP_TOOLCHAIN=1.100.1 cargo build --release --locked
# the board's COM port is on Windows: flash with the Windows espflash, capture until RTCONV|SUMMARY
llvm-objdump -d -C --no-show-raw-insn target/riscv32imac-unknown-none-elf/release/rtconv-esp32c6-embassy > fw.dis
python3 ../../scripts/riscv-stack-depth.py fw.dis 'AutoConvolver>::process_q31_engine'
```
