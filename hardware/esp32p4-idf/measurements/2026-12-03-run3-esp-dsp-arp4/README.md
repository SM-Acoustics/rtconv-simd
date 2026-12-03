<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-P4 run 3: `rtconv-kernels-esp-dsp` (`*_arp4.S`) vs `SimdFixedFftBackend` and `MicroFftBackend` (2026-12-03)

Same board, chip revision and ESP-IDF v6.1 toolchain as [run 1](../2026-11-29-run1-sweep/README.md) and
[run 2](../2026-11-29-run2-profile/README.md) (`esp32p4` rev v1.3, MAC `e8:f6:0a:e4:1d:bf`, `359,951 kHz`
measured, `hardware/esp32p4-idf`, `riscv32-esp-elf-gcc esp-15.2.0_20251204`, Rust `nightly-2026-09-10`),
extended with `rtconv-kernels-esp-dsp` (`features = ["esp-dsp-pie"]`, `espressif/esp-dsp v1.8.2`).

## Flash safety & procedure

1. Verified the connected board's 32 MiB flash MD5 (`espflash checksum-md5 0x0 0x2000000` ->
   `7322c97d2bbc02038326b1367f2e91f7`) matched the existing verified 32 MiB full backup on disk before writing.
2. The board's original 2nd-stage bootloader (`0x2000`) reads its partition table at `0x10000` (`nvs`
   `0x11000`, `phy_init` `0x17000`, `factory` `0x20000`, size `0x177000` = 1.5 MiB). The calibration
   application (`724,272 B`, ELF SHA-256 `21bc330dcac3c3e6907fb6e674568ce5c017a98addb1a5a84508b2dd95f01cae`)
   was written only to the `factory` partition at `0x20000` with the original `0x10000..0x20000` partition
   table / NVS / `phy_init` intact and the bootloader untouched.

## Summary (`DEVICE_VERIFIED`)

| Item | Result |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for this ESP32-P4 rev v1.3 silicon and build; not a WCET proof |
| Overall run | `RTCONV\|SUMMARY\|run=1 errors=0 RESULT=PASS` (all existing sweep + agreement + new `P4_PIE` checks passed) |
| Radix-2 ASM (`dsps_fft2r_fc32_arp4_`, `N = 64, 256, 1024, 4096`) | `spec_rel_ppm = 0` at all 4 sizes; `spec_snr = 137.4–142.7 dB`; `rt_snr = 134.8–138.6 dB` |
| Radix-4 ASM (`dsps_fft4r_fc32_arp4_`, `N = 128, 512, 2048, 8192`) | `spec_rel_ppm = 0` at all 4 sizes (confirms `wind_step = 4096 / M` and `TW_R4_LINEAR` on silicon); `spec_snr = 135.2–139.9 dB`; `rt_snr = 135.0–137.3 dB` |
| End-to-end `HybridConvolver(64)` + `EspDspFft` (`2048` taps) | `rel_to_peak_ppm = 0`, `within = yes` against `DirectConvolver` |
| `dotprod_f32` NaN guard (`len = 0, 1, 2, 3, 4, 5, 15, 63, 64, 256, 257, 1024`) | `nan_guard=PASS` (`12/12` lengths with `f32::NAN` immediately at `buf[len]`, `max_diff_e9 = 59`): proves the `len - 1` mitigation prevents the upstream `+4 B` over-read on rev v1.3 silicon |

### Isolated RFFT + IFFT pair (median cycles, 32 repetitions, interrupt-masked)

| `N` | `esp-dsp` kernel | `MicroFftBackend` | `SimdFixedFftBackend` (PR #55) | `EspDspFft` (`*_arp4.S`) | `EspDsp` vs `microfft` | `SimdFixedFft` vs `EspDsp` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 64 | `fft2r_arp4` | 7,600 | **4,897** | 9,426 | 0.81× | **1.92× faster** |
| 128 | `fft4r_arp4` | 17,556 | **11,881** | 16,753 | 1.05× | **1.41× faster** |
| 256 | `fft2r_arp4` | 38,297 | **25,681** | 42,961 | 0.89× | **1.67× faster** |
| 512 | `fft4r_arp4` | 83,477 | **58,410** | 73,962 | 1.13× | **1.27× faster** |
| 1024 | `fft2r_arp4` | 180,923 | **122,119** | 196,891 | 0.92× | **1.61× faster** |
| 2048 | `fft4r_arp4` | 389,589 | **287,533** | 331,697 | 1.17× | **1.15× faster** |
| 4096 | `fft2r_arp4` | 848,436 | **605,560** | 896,554 | 0.95× | **1.48× faster** |
| 8192 | `fft4r_arp4` | 1,814,082 | **1,372,868** | 1,465,772 | 1.24× | **1.07× faster** |

### End-to-end convolution (`2048` taps, cycles per callback)

| Engine | `SimdFixedFftBackend` mean / max | `EspDspFft` (`*_arp4.S`) mean / max |
| :--- | ---: | ---: |
| `Uniform(B = 64)` (`N = 128`, R4) | **59,433** / 102,909 | 64,309 / **88,239** |
| `Uniform(B = 128)` (`N = 256`, R2) | **78,422** / **85,619** | 94,418 / 99,207 |
| `Hybrid(B = 64)` (`N = 128`, R4) | **92,609** / 172,887 | 96,937 / **134,207** |

### `dotprod_f32` (median cycles, 32 repetitions, interrupt-masked)

| `len` | `dot_product_scalar` | `esp_dsp_dotprod_f32` (`arp4`) | Cycles/MAC (scalar -> `arp4`) | Speedup | `diff_e9` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 735 | **448** | 11.48 -> **7.00** | **1.64×** | 0 |
| 256 | 2,847 | **1,600** | 11.12 -> **6.25** | **1.78×** | 119 |
| 1024 | 11,295 | **6,208** | 11.03 -> **6.06** | **1.82×** | 238 |

### Engineering conclusion

1. **`dotprod_f32` (`dsps_dotprod_f32_arp4`) is a real, silicon-verified win (`1.64×–1.82×` faster, `6.06 cycles/MAC`)**
   because `esp.lp.setup` + 4-way unrolled RV32F FMA removes loop overhead with zero auxiliary passes.
2. **For `f32` FFT on ESP32-P4, pure safe Rust `SimdFixedFftBackend` (PR #55 Stockham Radix-4/8) outperforms
   `espressif/esp-dsp` `*_arp4.S` at all 8 sizes (`1.07×–1.92×` faster median)** because ESP32-P4's 128-bit
   `xespv` PIE extension is integer-only (zero `esp.v*` instructions in `f32` `*_arp4.S`), while Stockham
   Radix-4/8 eliminates bit-reversal passes and keeps higher cache locality than `esp-dsp`'s Cooley-Tukey R2/R4
   + bit-reversal + Sorensen real-FFT passes. Keep `SimdFixedFftBackend` as the default `f32` FFT on ESP32-P4.

`fw.sha256` is the ELF; `report.txt` the `RTCONV|` lines of the first run; `run.log` the raw console.
