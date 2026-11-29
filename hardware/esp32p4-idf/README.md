# ESP32-P4 calibration firmware (Rust `std` on ESP-IDF)

Measures `rtconv-simd` on a real ESP32-P4 for issues #24 and #30: the `f32` direct, hybrid, non-uniform
and `AutoConvolver` engines (cycles per callback at 32, 64 and 128 samples, 64..8,192 taps), their
agreement, and the cost of subnormal operands. Output is `RTCONV|...` lines on the console;
`measurements/` holds the recorded runs.

**Why ESP-IDF and not `esp-hal`**: the board these runs came from carries a chip revision **v1.3**.
`esp-hal` targets revision 3.0 and later; a build with it loads but never reaches `main` on a v1.3
chip, and `espflash` refuses the image (minimum revision 3.0). ESP-IDF supports the older silicon with
`CONFIG_ESP32P4_SELECTS_REV_LESS_V3` (see `sdkconfig.defaults`), at 360 MHz.

## Build

```text
source ~/.espressif/tools/activate_idf_v6.1.sh          # an ESP-IDF v6.1 installed with EIM
export PATH="$IDF_PATH/tools:$PATH"                     # the EIM idf.py is a shim; esp-idf-sys compares it with $IDF_PATH
cd hardware/esp32p4-idf && cargo build --release
```

Needs the `nightly-2026-09-10` toolchain with `rust-src` (`rust-toolchain.toml`: the target
`riscv32imafc-esp-espidf` is tier 3 and built with `-Zbuild-std`), `ldproxy`, and about 1 GB of build
directory. The first build compiles ESP-IDF for the P4 (minutes). `ESP_IDF_TOOLS_INSTALL_DIR=fromenv`
(`.cargo/config.toml`) makes `esp-idf-sys` use that installation instead of downloading one.

## Flash and run (WSL driving a Windows `espflash`)

Back up the flash first (32 MiB at 921600 baud, then compare the file's MD5 with
`espflash checksum-md5 0x0 0x2000000`), then `flash-run.sh <output-dir>` writes the application at
`0x10000` and captures the console until the first `RTCONV|SUMMARY` line. It does not touch the
bootloader or the partition table. Restore with `espflash write-bin 0x0 <backup>`.

CI does not build this crate (it needs an ESP-IDF installation); the C6 and host tests do not depend
on it.
