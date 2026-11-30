<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-C6 on-device verification (`hardware/esp32c6-embassy`)

Pure-Rust firmware (esp-hal 1.2 + esp-rtos/embassy, `riscv32imac-unknown-none-elf`) that runs
`rtconv-simd` on the silicon and prints a line-oriented report (`RTCONV|...`) on the console
(USB-Serial-JTAG or UART). Not part of the published crate.

| Check | How |
| :--- | :--- |
| Bit-exactness | 8 integer-only scenarios (`src/scenarios.rs`): auto Q1.31 and Q1.15 from a 2,048-tap PCM32 WAV artifact, 255-tap Type I crossover folded/unfolded, 1,024 / 2,048-tap non-uniform Q1.31 vs Q1.15. Output hashes must equal the host values pinned by `tests/esp32c6_device_scenarios.rs`. |
| Timing | Worst and mean µs per 64-sample block (system timer), cycle estimate at 160 MHz, share of the 48 kHz block budget (1,333 µs). |
| Clock and cycles | `RTCONV\|CLOCK\|`: CPU cycles counted over 10 ms of the system timer (the clock is measured, not assumed). `RTCONV\|CYCLES\|`: worst and mean cycles per block of every scenario, 3 runs (cycle counter, `src/cycles.rs`). |
| Approximate engine | `RTCONV\|APPROX\|`: the opt-in `FixedQ31ApproxDirectConvolver` on the 255-tap crossover: its pinned host hash reproduced on the device, cycles over 3 runs, and its error against the exact engine measured on the device (`max_lsb`, `mean_lsb_x100`, `bound_lsb`). A failed check counts as an error in the summary. See `docs/Q31-APPROX-DIRECT.md`. |
| Stage profile | `RTCONV\|PLAN\|` (stages chosen by the planner) and `RTCONV\|STAGE\|` (direct head per length, folded and unfolded; uniform FDL per block size and partition count), in cycles. |
| Stack | Real high-water mark of each processing call: the free stack below the caller is painted, the call runs with interrupts masked, and the deepest overwritten word is found. Reported raw, minus the measurement's own frames (`baseline`, an empty call), as `net_bytes`, over 3 repeats; `within` uses `net_bytes` against the 512 B project budget. |

The report ends with `RTCONV|SUMMARY|... RESULT=PASS|FAIL` and repeats every 10 s.

## Run (on the computer the board is plugged into)

```bash
rustup target add riscv32imac-unknown-none-elf
cargo install espflash --locked          # espflash >= 4
cd hardware/esp32c6-embassy
./device-run.sh                          # ESPFLASH_PORT=COM5 / /dev/ttyACM0 if several ports
```

`device-run.sh`:

1. `espflash board-info`: stops unless the chip is an ESP32-C6 with Secure Boot and Flash
   Encryption disabled.
2. Reads the whole flash into `device-runs/<timestamp>/flash-backup.bin` and compares its MD5
   with the MD5 computed by the chip over the same region; stops before writing anything if
   they differ.
3. Builds, flashes (`espflash flash --monitor`) and saves `run.log` / `report.txt`.
4. Prints the restore command: `espflash write-bin --chip esp32c6 0x0 <backup>`.

`device-runs/` is git-ignored: the backup may contain Wi-Fi credentials or other NVS data of
the previous firmware.

## Status

- `CROSS_COMPILE_VERIFIED`: `YES` (CI `embedded.yml`, `esp32c6-harness` job).
- `DEVICE_VERIFIED`: numerics `YES` (8/8 hashes equal the host values on one board, runs 1 and 2,
  `measurements/`); real-time performance `FAIL`: the worst 64-sample block of the 2,048-tap plan
  takes 624,675 cycles against a 213,301-cycle budget (see
  [`docs/ESP32C6-DEVICE-RUN-2.md`](../../docs/ESP32C6-DEVICE-RUN-2.md)). Stack: the native paths are
  within 512 B, the two conversion paths are not (scope of the budget is an open owner decision).
- `unsafe`: only in `main.rs` for the stack measurement (read `sp`, paint and scan free stack);
  the library stays `#![forbid(unsafe_code)]`.
