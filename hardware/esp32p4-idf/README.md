<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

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

## Third-party components of the build (SM-ENG-005 supply chain)

What the recorded runs were built from, as read on the build machine on 2026-11-29 (the ELF hash of
each run is in its `fw.sha256`):

| Component | Version / commit | License (SPDX) | Origin and use |
| :--- | :--- | :--- | :--- |
| ESP-IDF | `v6.1`, commit `fff9895c82d744c7237be8847347bdd1b07c6643` | `Apache-2.0` (its `LICENSE`; the bundled components carry their own notices, not audited here) | Espressif, installed with EIM; compiled from source into the image (FreeRTOS, newlib, drivers). Not modified. |
| `riscv32-esp-elf` GCC | `esp-15.2.0_20251204` | GPL-3.0-or-later with the GCC runtime exception (toolchain, not linked into the image except its runtime libraries) | Espressif IDF tools, used by ESP-IDF's CMake build. |
| `esp-idf-sys` | `0.39.0` | `MIT OR Apache-2.0` | crates.io; bindings and build driver. |
| `embuild` | `0.33.7` | `MIT OR Apache-2.0` | crates.io; build dependency of `esp-idf-sys`. |
| `bindgen`, `cc`, `libc` | `0.72.1`, `1.12.0`, `0.2.191` | see `Cargo.lock` | crates.io, locked. |
| Rust | `nightly-2026-09-10` (`rustc 1.100.0-nightly (a36d05efa 2026-09-09)`) with `rust-src` and `-Zbuild-std` | `MIT OR Apache-2.0` | rustup. |
| `rtconv-simd` | this repository, `default-features = false`, feature `auto` | `MPL-2.0` | linked into the image. |

`Cargo.lock` pins the crates; the ESP-IDF tree and the cross toolchain are not pinned by Cargo, so a
rebuild on another machine needs the same ESP-IDF tag (and ideally commit). The crate is `MPL-2.0` and
ESP-IDF is `Apache-2.0`; they combine in one image, the MPL files staying under the MPL with their source
available. Nothing here is published or released.

## Flash and run (WSL driving a Windows `espflash`)

Back up the flash first (32 MiB at 921600 baud, then compare the file's MD5 with
`espflash checksum-md5 0x0 0x2000000`), then `flash-run.sh <output-dir>` writes the application at
`0x10000` and captures the console until the first `RTCONV|SUMMARY` line. It does not touch the
bootloader or the partition table. Restore with `espflash write-bin 0x0 <backup>`.

CI does not build this crate (it needs an ESP-IDF installation); the C6 and host tests do not depend
on it.
