# ESP32-C6 on-device verification (`hardware/esp32c6-embassy`)

Pure-Rust firmware (esp-hal 1.2 + esp-rtos/embassy, `riscv32imac-unknown-none-elf`) that runs
`rtconv-simd` on the silicon and prints a line-oriented report (`RTCONV|...`) on the console
(USB-Serial-JTAG or UART). Not part of the published crate.

| Check | How |
| :--- | :--- |
| Bit-exactness | 8 integer-only scenarios (`src/scenarios.rs`): auto Q1.31 and Q1.15 from a 2,048-tap PCM32 WAV artifact, 255-tap Type I crossover folded/unfolded, 1,024 / 2,048-tap non-uniform Q1.31 vs Q1.15. Output hashes must equal the host values pinned by `tests/esp32c6_device_scenarios.rs`. |
| Timing | Worst and mean µs per 64-sample block (system timer), cycle estimate at 160 MHz, share of the 48 kHz block budget (1,333 µs). |
| Stack | Real high-water mark of each processing call: the free stack below the caller is painted, the call runs with interrupts masked, and the deepest overwritten word is found. Compared with the 512 B project budget. |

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
- `DEVICE_VERIFIED`: `NO` until a report from a board is recorded.
- `unsafe`: only in `main.rs` for the stack measurement (read `sp`, paint and scan free stack);
  the library stays `#![forbid(unsafe_code)]`.
