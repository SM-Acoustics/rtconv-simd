<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-P4 run 1: engine x taps cycle sweep (2026-11-29)

Raw data for issues #24 and #30: cycles per callback of the `f32` engines on the ESP32-P4, for
64..8,192 taps and callbacks of 32, 64 and 128 samples.

| Item | Value |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for the cycle counts of this board and build; not a WCET proof (the worst call of a run is its maximum over 96 blocks of 64 samples, the first call, with cold caches, included) |
| Board | Waveshare ESP32-P4-WIFI6-POE-ETH (board rev 2.0), **chip revision v1.3** (ROM `eco2`), 40 MHz crystal, 32 MB flash, Secure Boot and Flash Encryption off. A revision 3 chip (400 MHz) is another part: ESP-IDF treats revisions below 3.0 and from 3.0 on as mutually exclusive builds, and `esp-hal` supports only the latter, which is why this run uses ESP-IDF |
| Clock | **359,958 kHz** measured (cycle counter against 10 ms of the system timer, three runs: 359,977 / 359,797 / 359,958; `CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_360`) |
| Firmware | `hardware/esp32p4-idf` (Rust `std` on ESP-IDF through `esp-idf-sys 0.39.0`), ESP-IDF v6.1 with `CONFIG_ESP32P4_SELECTS_REV_LESS_V3`, newlib, `nightly-2026-09-10` (`rustc 1.100.0-nightly`), `-Zbuild-std`, release profile of the crate; ELF SHA-256 in `fw.sha256` |
| Backend | `fearless_simd::Fallback` (scalar `f32`; no PIE SIMD) |
| Cycle counter | the standard RISC-V `cycle` CSR (this chip has no `SOC_CPU_HAS_CSR_PC`: the Espressif performance CSRs 0x7E0..0x7E2 of the ESP32-C6 trap here) |
| Procedure | every timed callback runs with the core's interrupts masked (`xPortSetInterruptMaskFromISR`, restored before anything is printed), a 20 ms sleep between points, the task watchdog off (`CONFIG_ESP_TASK_WDT_INIT=n`); same noise stimulus and number of samples for every engine, as the ESP32-C6 sweep |
| Numerics | `RTCONV\|P4\|agree`: hybrid `B = 64`, the non-uniform engine and `AutoConvolver` agree with the direct engine to 0 ppm of the peak over 6,144 samples at 2,048 taps (a floating-point comparison, not a hash) |
| Subnormals | a multiply-accumulate loop costs 19.0 cycles per MAC on normal operands, 21.0 on subnormal ones (+10 %), 18.1 on zeros; the crate's direct engine (which flushes subnormals) costs 91.9k cycles per 64-sample block of 255 taps on normal input and 94.1k (+2.3 %) on subnormal input |
| Result | `RTCONV\|SUMMARY\|run=1 errors=0 RESULT=PASS` |

`report.txt` holds every `RTCONV|` line of the first run; `run.log` the raw console of the session
(bootloader, several runs). Used by `tests/auto_cost_model.rs`, which checks the ESP32-P4 profile of
the automatic layer against these rows.

Budget of one 64-sample block at 48 kHz: 480,000 cycles. The direct engine needs 668k at 2,048 taps
(139 %); the hybrid needs 102k (21 %), and `AutoConvolver` runs an 8,192-tap filter in 170k (35 %).
