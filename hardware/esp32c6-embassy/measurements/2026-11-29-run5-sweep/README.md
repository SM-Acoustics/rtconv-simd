<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Run 5: engine x taps cycle sweep (2026-11-29)

Raw data for issues #24 and #30: cycles per 64-sample block of every Q1.31 candidate that
`AutoConvolver` could pick on the ESP32-C6, for 64..4096 taps.

| Item | Value |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for the cycle counts of this board and build; not a WCET proof (the worst block is the maximum of 96 blocks, including the first, cold-cache one) |
| Firmware | `hardware/esp32c6-embassy` with `--features sweep`, built from commit `371aece` (crate `rtconv-simd` of that tree), `rustc 1.100.1`, release profile of the crate, ELF SHA-256 in `fw.sha256` |
| Board | ESP32-C6 rev v0.2, 40 MHz crystal, 16 MB flash, Secure Boot and Flash Encryption off, CPU 160 MHz (measured 159,975 kHz in run 2) |
| Command | `RUSTUP_TOOLCHAIN=1.100.1 FEATURES=sweep RUN_SECONDS=420 flash-run.sh <dir>` (`espflash 4.7.0` on the Windows side, COM4); the original firmware is backed up and verified (16 MB, MD5) outside the repository |
| Stimulus | the same xorshift32 noise (about -6 dBFS) for every engine, filter taps from `scenarios::rephase_tap`, 96 blocks of 64 samples |
| Numerics | the 8 pinned scenario hashes equal the host values (`hashes=8/8`, `errors=0`) |
| Stack criterion | unchanged from run 2: `stack<=512B:3/6`, `RESULT=FAIL` (the processing paths outside the native `i32` I/O exceed the 512 B budget; not touched here) |

`report.txt` holds every `RTCONV|` line; `run.log` the raw monitor output. The `RTCONV|SWEEP|`
lines are `engine=<name> taps=<N> block=64 mean_cycles=<..> max_cycles=<..> ws_words=<..>`;
`ws_words` is the engine workspace in `i32` words where the engine reports it (`0` = not
reported by the sweep). Budget of one 64-sample block at 48 kHz: 213,299 cycles.
