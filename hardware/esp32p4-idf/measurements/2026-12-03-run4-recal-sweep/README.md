<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-P4 run 4: post-PR #55/#61 cost-model recalibration sweep + disjoint hold-out (2026-12-03)

Same board, chip revision and ESP-IDF v6.1 toolchain as [run 1](../2026-11-29-run1-sweep/README.md) and
[run 3](../2026-12-03-run3-esp-dsp-arp4/README.md) (`esp32p4` rev v1.3, `359,961 kHz` measured,
`hardware/esp32p4-idf`, Rust `nightly-2026-09-10`, `-Zbuild-std`, `opt-level = 3`, `lto = "thin"`),
built on `origin/main` (`55f1749`, including PR #55 Stockham Radix-4/8 FFT and PR #61 4-way scalar
`dot_product_scalar` + cache-tiled FDL CMAC) with an added strictly disjoint `RTCONV|HOLDOUT|` sweep
(`block ∈ {48, 96}` × `taps ∈ {100, 300, 700, 1300, 2500, 3700, 5500}`).

## Flash safety & procedure

1. Verified the connected board's 32 MiB flash backup (`7322c97d2bbc02038326b1367f2e91f7`) was already
   preserved intact on disk.
2. Wrote the calibration application image (`765,520 B < 1,536,000 B`, ELF SHA-256
   `d383cc73c0ce4432b8609473e3ac44a3ebb46621fb7d96ac429274fdb3f6123b`) **only** to the `factory`
   partition at `0x20000`, keeping the original 2nd-stage bootloader (`0x2000`) and partition table
   (`0x10000`) untouched.

## Summary (`DEVICE_VERIFIED`)

| Item | Result |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for this ESP32-P4 rev v1.3 silicon and build; not a WCET proof (interrupts masked around each timed callback; excludes RTOS/ISR/second-core interference; does not transfer to rev 3.0 400 MHz chips) |
| Overall run | `RTCONV\|SUMMARY\|run=1 errors=0 RESULT=PASS` (`187` `SWEEP` rows + `96` `HOLDOUT` rows + agreement + `P4_PIE` + subnormal checks) |
| Clock | `359,961 kHz` measured (median of 3 runs: `359,955 / 359,961 / 359,980`) |
| Numerics | `hybrid_64_spread`, `nupc_preset`, `auto`, and `hybrid_64_esp_dsp` all agree with `DirectConvolver` to `rel_to_peak_ppm = 0` at `2,048` taps |
| `dot_product_scalar` (PR #61) | `len = 64 / 256 / 1024`: `353 / 1,266 / 4,908` cycles (`4.79` cycles/MAC at `1024`, `1.27×` faster than `dsps_dotprod_f32_arp4`) |

### Fitting sweep (`L = 64`, 48 kHz budget = 480,000 cycles)

| Taps | Direct | Hybrid `B = 32` | `B = 64` | `B = 128` | `B = 256` | NUPC (preset) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 84.7k | **50.6k** | 55.5k | 70.9k | n/a | 80.0k |
| 1,024 | 306.5k | 76.5k | **68.8k** | 78.3k | 112.2k | 122.0k |
| 2,048 | 603.5k | 112.0k | **86.3k** | 87.2k | 117.3k | 167.0k |
| 4,096 | n/a | 186.3k | 123.2k | **106.0k** | 127.5k | 137.0k |
| 8,192 | n/a | 383.3k | 224.2k | 151.5k | **150.6k** | 160.3k |

### Cost-model recalibration (`SelectionProfile::ESP32_P4_F32`)

- **Fitting grid (`RTCONV|SWEEP|`, 135 direct/hybrid rows, 28 points):** mean `|error| = 2.0 %` (max
  `10.3 %`), `MeanLoad` regret `28/28 <= 10 %` (max `1.009`), `WorstCallback` regret (`taps >= 512`)
  `19/19 <= 10 %` (max `1.046`).
- **Disjoint hold-out (`RTCONV|HOLDOUT|`, 70 direct/hybrid rows, 14 points, never used in fitting):**
  mean `|error| = 1.9 %` (max `7.6 %`), `MeanLoad` regret `14/14 <= 10 %` (max `1.032`),
  `WorstCallback` regret (`taps >= 512`) `8/10 <= 10 %` (max `1.169`).

`fw.sha256` is the ELF SHA-256; `report.txt` holds every `RTCONV|` line of run 1; `run.log` is the raw
serial capture. Checked deterministically by `tests/auto_cost_model.rs`.
