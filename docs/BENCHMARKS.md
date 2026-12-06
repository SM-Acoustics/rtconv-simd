<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Benchmarks (`docs/BENCHMARKS.md`)

**Provenance**: `HOST_ONLY` for the host sections, `DEVICE_VERIFIED` (for the named board, chip revision and build) for the device sections. Empirical measurements on general-purpose hosts and on two boards: **not** formal WCET proofs.

## Measurement index

Every number in this repository comes from one of these sets. The raw data of the 2026-11-29 sets is in the repository, with the commands and toolchains in its README or header.

| Set | Platform | Tool and method | Raw data | Label | Sections |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Windows host | AMD Ryzen 3 PRO 2300U, Windows 11 Pro, `x86_64-pc-windows-gnu` | `cargo bench` (`rtconv_bench`, `fft_backends_bench`, `nonuniform_bench`, `fixed_q15_bench`, `denormal_bench`) | tables in this file | `HOST_ONLY` | 1-5 and the Windows numbers of the README |
| Linux container | shared virtualized x86-64 host, Intel Xeon 2.30 GHz | the same benches for issues #14-#16 | tables in this file | `HOST_ONLY` | 6-9 |
| Ryzen under WSL2 (SSE2 / AVX2, post-PR #55/#61) | Ryzen 3 PRO 2300U, WSL2 Linux 6.18, pinned (`taskset -c 3`), median of 5 runs (SSE2) / 3 runs (AVX2 + hold-outs) | `benches/auto_selection_bench.rs`: 27 lengths x callbacks of 32/64/128 samples + disjoint hold-out (48/96/256), timer overhead subtracted | `docs/measurements/auto_selection_ryzen2300u_{sse2_v2,sse2_holdout_v2,avx2,avx2_holdout}.csv` | `HOST_ONLY` | 10 |
| Moto G53 5G (AArch64 NEON, post-PR #55/#61) | Motorola Moto G53 5G (`penang`, Cortex-A76 BIG `cpu7`, `taskset 80`, governor `schedutil` untouched) | `benches/auto_selection_bench.rs`: 24 lengths x 32/64/128 + disjoint hold-out (48/96/256), median of 3 runs, timer overhead subtracted | `docs/measurements/auto_selection_moto_g53_neon{,_holdout}.csv` | `DEVICE_VERIFIED` (this device and build) | 10.2, 10.5 |
| Ryzen under WSL2 (exchange) | same Ryzen WSL2 host | `benches/exchange_bench.rs`, 3 runs of 2,000 blocks | `docs/measurements/filter_exchange_ryzen2300u.csv` | `HOST_ONLY` | 11 |
| ESP32-C6 | one board, `riscv32imac`, 160 MHz, esp-hal + Embassy firmware | CPU cycle counter, worst call includes the first (cold) one; stack high-water by painting; 8 runs | `hardware/esp32c6-embassy/measurements/` | `DEVICE_VERIFIED` (this board and build) | 10, `ESP32C6-DEVICE-RUN-2.md` |
| ESP32-P4 | **one chip, revision v1.3**, `riscv32imafc`, 360 MHz, Rust `std` on ESP-IDF v6.1 | standard `cycle` CSR, interrupts masked around each timed callback; sweep + disjoint hold-out (`run4`) | `hardware/esp32p4-idf/measurements/` | `DEVICE_VERIFIED` (this chip revision and build) | 10.4 |

The `auto:` rows of the original `auto_selection_ryzen2300u_sse2.csv` are the engine the selection ran **before** the cost model of #30 replaced it; the post-PR #55/#61 profiles are checked against the measured candidates (fitting + strictly disjoint hold-outs) by `tests/auto_cost_model.rs`.

## Efficiency at a glance

One 64-sample callback at 48 kHz is 1,333 µs (213,299 cycles at the measured 160 MHz of the ESP32-C6, about 480,000 at 360 MHz on the ESP32-P4). Post-PR #55 (Stockham Radix-4/8) and PR #61 (4-way scalar dot, FMLS CMAC, cache-tiled FDL): the desktop and ARM64 columns show the best measured candidate (model choice within 1.10 of it at 97.4 % SSE2 / 100 % NEON of the fitting grid and 100 % on both hold-outs for `MeanLoad`, section 10.2); ESP32-C6 Q1.31 is unchanged.

| Taps | Ryzen SSE2 (`HOST_ONLY`) mean (p99) | Moto G53 NEON (`DEVICE_VERIFIED`) mean (p99) | ESP32-C6 Q1.31 (`DEVICE_VERIFIED`) mean (worst) cycles, % budget | ESP32-P4 rev v1.3 `f32` (`DEVICE_VERIFIED`) mean (worst) cycles, % budget |
| ---: | :--- | :--- | :--- | :--- |
| 256 | 2.08 µs (2.25) | 2.48 µs (2.97) | 165,072 (167,093) = 77 % (78 %) | 50,580 (74,996) = 11 % (16 %) |
| 1,024 | 2.77 µs (6.02) | 2.84 µs (3.39) | 248,882 (258,930) = 117 % (121 %) | 68,804 (70,731) = 14 % (15 %) |
| 2,048 | 3.14 µs (4.55) | 3.28 µs (3.80) | 350,218 (390,957) = 164 % (183 %) | 86,296 (89,081) = 18 % (19 %) |
| 4,096 | 3.54 µs (7.23) | 4.11 µs (4.58) | `hybrid_64`: 487,501 (654,323) = 229 % (307 %) | 106,002 (125,994) = 22 % (26 %) |
| 8,192 | 4.19 µs (7.70) | 5.76 µs (6.51) | not measured | 150,609 (183,359) = 31 % (38 %) |

Sources: Ryzen SSE2 `docs/measurements/auto_selection_ryzen2300u_sse2_v2.csv`, Moto G53 NEON `docs/measurements/auto_selection_moto_g53_neon.csv`, C6 `hardware/esp32c6-embassy/measurements/2026-11-29-run8-auto-hints/report.txt` (`auto` rows; 4,096 taps is `hybrid_64`), P4 `hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep/report.txt` (callback 64).

What it says: on both Ryzen and Moto G53 (Cortex-A76), every length up to 8,192 taps costs under 0.5 % of the 48 kHz budget (and up to 65,536–131,072 taps stays around 1 % or less); on the ESP32-P4 rev v1.3 (hardware FPU, post-PR #55/#61), 8,192 taps drop from 36 % / 50 % down to **31 % mean / 38 % worst** of one core's budget; the ESP32-C6 (no FPU, 160 MHz) holds exact Q1.31 inside the budget only up to about 600 taps at this callback length. What it does not say: a worst case. The P4 numbers exclude interrupt and RTOS interference (interrupts are masked), the C6 and Moto G53 numbers come from one device each, the host tails come from a shared VM, and the P4 numbers do not transfer to a revision 3.0 chip.

## Host Environment of sections 1-5 (Windows)

- **CPU**: AMD Ryzen 3 PRO 2300U w/ Radeon Vega Mobile Gfx (4C/4T, x86-64 Zen 1; SSE2, SSE4.2, AVX2, FMA)
- **OS**: Microsoft Windows 11 Pro `10.0.26300` (64-bit)
- **Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, host `x86_64-pc-windows-gnu` (`rustup` default `stable-x86_64-pc-windows-gnu`), `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`
- **Nominal Audio Budget**: `48,000 Hz`, `32` samples/block -> **`666.67 µs` deadline**
- **Commands**:
  - `cargo bench --bench rtconv_bench --all-features`
  - `cargo bench --bench fft_backends_bench --all-features`
  - `cargo bench --bench nonuniform_bench --features nonuniform`
  - `cargo bench --bench fixed_q15_bench --features q15`

## 1. Isolated FFT Transforms (`RFFT + IFFT`, ns/call)

| Backend | `N = 64` (Total / vs Micro) | `N = 128` (Total / vs Micro) | `N = 256` (Total / vs Micro) |
| :--- | ---: | ---: | ---: |
| `MicroFft` | 715.6 ns (1.00x) | 1,578.1 ns (1.00x) | 3,071.9 ns (1.00x) |
| `SimdFixedFft(Scalar)` | 490.6 ns (1.46x) | 1,012.5 ns (1.56x) | 1,937.5 ns (1.59x) |
| `SimdFixedFft(SSE2)` | **343.8 ns (2.08x)** | 784.4 ns (2.01x) | 1,287.5 ns (2.39x) |
| `SimdFixedFft(AVX2)` | 362.5 ns (1.97x) | **553.1 ns (2.85x)** | **1,225.0 ns (2.51x)** |
| `PhastFftBackend` *(historical, removed)* | 496.9 ns (1.44x) | 556.2 ns (2.84x) | 1,365.6 ns (2.25x) |

## 2. `Hybrid(H128/T128)` @ 32-Sample Host Blocks (4-Phase Cycle: BURST vs SPREAD)

| FFT Backend | IR Taps | Mode | Med P0..P3 (µs) | p99 P0..P3 (µs) | Worst p99 / 666.67 µs |
| :--- | ---: | :--- | :--- | :--- | ---: |
| `MicroFft` | 16,383 | BURST | `1.30 / 1.30 / 1.30 / 13.40` | `3.00 / 2.90 / 2.90 / 30.10` | 4.52% |
| `MicroFft` | 16,383 | SPREAD | `4.70 / 4.70 / 4.70 / 5.80` | `6.90 / 7.00 / 7.10 / 8.70` | 1.30% |
| `SimdFixedFft(SSE2)` | 16,383 | BURST | `1.00 / 1.00 / 1.00 / 8.80` | `1.70 / 1.60 / 1.70 / 16.90` | 2.54% |
| **`SimdFixedFft(SSE2)`** | **16,383** | **SPREAD** | **`3.20 / 3.20 / 3.20 / 2.50`** | **`5.20 / 5.10 / 4.90 / 4.00`** | **0.78%** |
| `SimdFixedFft(AVX2)` | 16,383 | SPREAD | `3.20 / 3.20 / 3.20 / 2.60` | `5.20 / 5.00 / 5.20 / 4.20` | **0.78%** |
| `PhastFftBackend` *(historical, removed)* | 16,383 | SPREAD | `3.40 / 3.40 / 3.40 / 2.50` | `6.60 / 5.90 / 8.60 / 4.70` | 1.29% |

## 3. Multi-Stage NUPC vs `Hybrid` (`f32`, `SimdFixedFft(SSE2)`, 32-Sample Blocks)

| Engine | IR Taps | Mean (µs) | p95 (µs) | p99 (µs) | p99 / 666.67 µs | Workspace |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hybrid(H128/T128) BURST` | 2,048 | 1.71 | 3.70 | 3.70 | 0.56% | 36,600 B |
| `Hybrid(H128/T128) SPREAD` | 2,048 | 2.55 | 3.80 | 4.70 | 0.71% | 36,600 B |
| `NonUniform(D32/32/64/128)` | 2,048 | 6.27 | 10.00 | 10.50 | 1.57% | 44,744 B |
| `Hybrid(H128/T128) BURST` | 16,383 | 5.70 | 18.70 | 20.20 | 3.03% | 267,768 B |
| `Hybrid(H128/T128) SPREAD` | 16,383 | 5.92 | 6.00 | 8.30 | 1.25% | 267,768 B |
| `NonUniform(D32/32/64/128)` | 16,383 | 8.91 | 13.60 | 20.50 | 3.08% | 275,912 B |

**Honest Interpretation**: While the core FFT ceiling remains `N = 256` (`B = 128`), `Hybrid(H128/T128) SPREAD` stays faster than `NonUniform(D32/32/64/128)` on x86-64 because both share the same tail partition size (`B = 128`) while NUPC runs two additional intermediate stages (`B = 32`, `B = 64`). Unlocking NUPC throughput wins on long IRs requires `N512`/`N1024+` FFT sizes (tracked in `docs/ROADMAP.md`).

## 4. Fixed-Point Q1.15 Direct FIR vs `f32` Direct (32-Sample Blocks, x86-64 with HW FPU)

| Taps | Q15 Direct (µs / % budget) | Q15 RAM | `f32` Scalar (µs) | `f32` SIMD (µs) | `f32` RAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.35 µs (0.20%) | 128 B | 0.61 µs | 0.65 µs | 256 B |
| 64 | 2.53 µs (0.38%) | 256 B | 1.17 µs | 0.77 µs | 512 B |
| 128 | 5.83 µs (0.87%) | 512 B | 3.77 µs | 1.14 µs | 1,024 B |
| 256 | 9.80 µs (1.47%) | 1,024 B | 8.43 µs | 2.15 µs | 2,048 B |
| 512 | 19.34 µs (2.90%) | 2,048 B | 17.45 µs | 4.21 µs | 4,096 B |

*Note*: On x86-64 with hardware FPU/SSE2, `f32` SIMD wins in throughput while Q1.15 cuts workspace RAM in half (`50%`). Q1.15 compute speedups target FPU-less microcontrollers (e.g., RV32IMAC ESP32-C6), where software `f32` emulation is expensive.

## 5. Isolated FIR Dot Product & CMAC Notes

- `dot_product`: AVX2+FMA reaches **8.83x** over scalar at 1,024 taps (`882.8 ns -> 100.0 ns`); at 32–64 taps on Zen 1, SSE2 (`7.8–10.9 ns`) outperforms AVX2 (`10.9–14.1 ns`).
- `cmac_fdl`: Because LLVM auto-vectorizes `cmac_scalar` into SSE2 at `opt-level = 3`, explicit AVX2 beats scalar at `N=128` (`1.53x`) but shows slight overhead at `N=64` (`0.73x`) and `N=256` (`0.81x`) on Zen 1.

## 6. IEEE 754 Subnormal Robustness (`cargo bench --bench denormal_bench`)

On devices: the ESP32-C6 engines are integer-only (nothing to measure); on the ESP32-P4 FPU a multiply-accumulate loop costs 19.0 cycles per MAC on normal operands and 21.0 on subnormal ones (+10 %), and the direct engine, which flushes, costs +2.3 % on subnormal input (section 10.4). The policy and the IEEE 754-1985 clauses are in `docs/REALTIME_CONTRACT.md`.

Linux x86-64 container (`fearless_simd::Sse2`), 1024 taps, 32-sample blocks, µs per block, `HOST_ONLY`. "Before" is `main` at `bdb3589`; "after" adds `DENORMAL_GUARD`.

| Case | Direct before | Direct after | Hybrid before | Hybrid after |
| :--- | ---: | ---: | ---: | ---: |
| Normal IR, input 0.1 | 4.57 | 4.29 | 0.93 | 1.01 |
| Normal IR, input 1e-35 (subnormal products) | 142.75 | 4.11 | 1.57 | 1.02 |
| Normal IR, input 1e-37 (subnormal products) | 346.30 | 4.33 | 48.08 | 0.92 |
| Normal IR, input 1e-39 (subnormal input) | 342.04 | 4.15 | 47.66 | 0.96 |
| Deep-tail IR (subnormal `f32` taps), input 0.1 | 67.37 | 4.15 | 1.07 | 0.92 |

---

## 7. Large FFTs (`N512`–`N16384`) & 16k / 64k Taps NUPC vs Hybrid — PR-A (`#14`, `HOST_ONLY`)

**Provenance**: `HOST_ONLY`. Empirical measurements on a shared virtualized Linux host — **not** formal WCET proofs (`DEVICE_VERIFIED = NO`).

### Host Environment & Metrology Hygiene (GUM ISO/IEC Guide 98-3 & Wefers Ch. 7)

- **CPU**: 2 vCPU `Intel(R) Xeon(R) CPU @ 2.30GHz` (`x86_64`, SSE2, SSE4.2, AVX2, FMA)
- **OS**: Linux `6.18.57` (`Ubuntu 24.04` VM)
- **Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `x86_64-unknown-linux-gnu`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`
- **Nominal Audio Budget**: `48,000 Hz`, `32` samples/block → **`666.67 µs` deadline**
- **GUM Type A & Outlier Policy**: Each series discards an explicit warm-up transient (`200` / `64` calls in `fft_backends_bench`, `512` blocks in `nonuniform_bench`; Wefers §7.3.4) and retains **all** $n$ steady-state samples (`0` outliers trimmed) so tail percentiles (`p50`, `p95`, `p99`, `max`) honestly reflect both periodic monolithic FFT bursts and OS scheduling jitter. Expanded uncertainty is reported at $k = 2$ ($\approx 95\%$ coverage, $U = 2 u_A = 2 s / \sqrt{n}$), rounded half-to-even to 2 significant digits of $U$ with the mean aligned to the same decimal place (**ISO 80000-1 Annex B / ABNT NBR 5891**).
- **Commands**:
  - `cargo +1.100.0 bench --bench fft_backends_bench --all-features`
  - `cargo +1.100.0 bench --bench nonuniform_bench --features nonuniform` (SSE2 baseline)
  - `cargo +1.100.0 bench --bench nonuniform_bench --features "nonuniform std"` (AVX2+FMA)
  - `cargo +1.100.0 test --release --all-features --test aes17_audio_metrics -- --nocapture`

### 7.1 Isolated FFT Transforms `N = 64 ..= 16384` (`RFFT + IFFT`, ns/call)

| `N` | `n` | `MicroFft` med (`mean ± U`) | `SimdFixed(Scalar)` med (`mean ± U`) | `SimdFixed(SSE2)` med (`mean ± U`) | `SimdFixed(AVX2)` med (`mean ± U`) | `PhastFft` *(historical, removed)* med (`mean ± U`) | Scratch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2000 | 590.5 (`785 ± 17`) | 984.3 (`1235 ± 21`) | 609.7 (`735 ± 16`) | 635.0 (`874 ± 24`) | 736.7 (`942 ± 22`) | 256 B |
| 128 | 2000 | 1,253.5 (`1333 ± 15`) | 2,325.5 (`2454 ± 20`) | 1,272.0 (`1359 ± 16`) | **1,234.0** (`1850 ± 210`) | **573.0** (`704 ± 15`) | 512 B |
| 256 | 2000 | 2,625.8 (`2898 ± 67`) | 4,887.8 (`5231 ± 32`) | 2,656.7 (`3062 ± 38`) | **2,492.0** (`2710 ± 33`) | **1,029.5** (`1290 ± 23`) | 1,024 B |
| 512 | 2000 | 5,393.6 (`5954 ± 55`) | 10,976.8 (`12010 ± 130`) | 5,532.7 (`5926 ± 37`) | **5,101.8** (`5691 ± 51`) | **1,992.7** (`2348 ± 29`) | 2,048 B |
| 1024 | 2000 | 11,591.6 (`13240 ± 150`) | 24,121.8 (`26650 ± 230`) | **11,476.4** (`12660 ± 540`) | **10,432.5** (`11149 ± 94`) | **3,790.1** (`4162 ± 99`) | 4,096 B |
| 2048 | 2000 | 24,964.9 (`26390 ± 120`) | 53,492.9 (`56440 ± 370`) | **23,851.0** (`25300 ± 140`) | **21,454.9** (`22960 ± 170`) | **7,869.8** (`8371 ± 76`) | 8,192 B |
| 4096 | 512 | 54,161.5 (`69500 ± 2900`) | 114,414.5 (`133900 ± 5600`) | **49,640.5** (`54300 ± 2100`) | **43,819.5** (`47700 ± 1700`) | **16,816.0** (`18180 ± 610`) | 16,384 B |
| 8192 | 512 | 118,206.0 (`130800 ± 2800`) | 248,908.5 (`270900 ± 3700`) | **106,512.0** (`125600 ± 2900`) | **92,539.0** (`101500 ± 1700`) | **36,360.0** (`38850 ± 730`) | 32,768 B |
| 16384 | 512 | 245,519.0 (`257200 ± 1600`) | 561,526.0 (`595900 ± 9400`) | 319,409.0 (`351100 ± 5000`) | 248,884.0 (`282200 ± 7000`) | **77,178.5** (`92000 ± 2800`) | 65,536 B |

*Notes*:
- `MicroFft` gained ~2× on `rfft_inverse` after switching from a stack-allocated `N`-point complex IFFT to the zero-stack Hermitian real-FFT identity, while preserving `< 256 B` stack across all sizes.
- `SimdFixedFft(AVX2)` (in this pre-PR #55 snapshot) outperformed `MicroFft` across `N = 128..=8192` (up to `1.28×` at `N = 8192`) with `0 B` heap and a single `16,388 B` quarter-wave ROM. The historical `PhastFftBackend` column reached `3.18×–3.25×` at `N = 4096..16384` before PR #55's Stockham Radix-4/8 `SimdFft` surpassed it; `PhastFftBackend` and the `phastft` feature have since been removed.
- Isolated CMAC calibration (`fft_backends_bench`): `CMAC AVX2` runs at `0.296–0.393 ns/bin` for `bins <= 1025` (L1 cache resident) and steps up to `0.479–0.488 ns/bin` for `bins = 2049..8193` (L1 cache boundary, matching Wefers Table 7.2); `DOT AVX2 (64 taps) = 0.234 ns/tap`, `DOT SSE2 = 0.240 ns/tap`, `DOT Scalar = 0.907 ns/tap`.

### 7.2 16,384-Tap and 65,536-Tap NUPC vs Hybrid (32-Sample Host Blocks, `RtFft`)

#### SSE2 Baseline (`--features nonuniform`, `n = 4096`, `warmup = 512`, `k = 2`)

| IR Taps | Engine | `mean ± U` (µs) | `s` (µs) | `u_A` (µs) | `p50` (µs) | `p95` (µs) | `p99` (µs / % budget) | `max` (µs) | Workspace |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | `Hybrid(H128/T128) BURST` | `6.19 ± 0.35` | 11.18 | 0.17 | 1.59 | 17.39 | 29.28 (4.39%) | 395.88 | 261.49 KiB |
| 16,384 | `Hybrid(H128/T128) SPREAD` | `6.29 ± 0.42` | 13.58 | 0.21 | 5.50 | 6.21 | 29.46 (4.42%) | 602.40 | 261.49 KiB |
| 16,384 | `Hybrid(H256/T256) SPREAD` | **`5.44 ± 0.20`** | 6.31 | 0.10 | 4.32 | 9.02 | **14.78 (2.22%)** | 216.32 | 263.99 KiB |
| 16,384 | `Hybrid(H512/T512) SPREAD` | `6.40 ± 0.16` | 5.24 | 0.08 | 5.20 | 17.42 | 22.62 (3.39%) | 102.19 | 270.49 KiB |
| 16,384 | `NUPC default (D32/32/64/128)` | `10.38 ± 0.22` | 7.05 | 0.11 | 9.71 | 15.30 | 40.39 (6.06%) | 137.71 | 269.45 KiB |
| 16,384 | `NUPC large (D32/32/128/512/2k/4k)` | `10.05 ± 0.90` | 28.70 | 0.45 | 4.49 | 26.38 | 135.69 (20.35%) | 477.64 | 495.76 KiB |
| 65,536 | `Hybrid(H128/T128) BURST` | `19.0 ± 2.3` | 72.63 | 1.13 | 1.61 | 60.60 | 100.82 (15.12%) | 2244.31 | 1,035.49 KiB |
| 65,536 | `Hybrid(H128/T128) SPREAD` | `16.64 ± 0.34` | 11.01 | 0.17 | 18.07 | 23.61 | 63.44 (9.52%) | 201.82 | 1,035.49 KiB |
| 65,536 | `Hybrid(H256/T256) SPREAD` | `10.90 ± 0.32` | 10.10 | 0.16 | 9.91 | 11.12 | 42.26 (6.34%) | 462.70 | 1,034.99 KiB |
| 65,536 | `Hybrid(H512/T512) SPREAD` | **`9.15 ± 0.26`** | 8.38 | 0.13 | 7.67 | 17.62 | **39.96 (5.99%)** | 278.76 | 1,039.99 KiB |
| 65,536 | `NUPC default (D32/32/64/128)` | `24.12 ± 0.62` | 19.74 | 0.31 | 20.89 | 40.41 | 95.12 (14.27%) | 509.01 | 1,043.45 KiB |
| 65,536 | `NUPC large (D32/32/128/512/2k/4k)` | `10.49 ± 0.74` | 23.56 | 0.37 | 4.56 | 26.48 | 137.79 (20.67%) | 314.08 | 1,263.95 KiB |
| 65,536 | `NUPC large (D32/32/128/512/2k/8k)` | `10.6 ± 1.4` | 43.69 | 0.68 | **4.25** | 26.16 | 105.08 (15.76%) | 732.70 | 1,407.84 KiB |

#### AVX2+FMA (`--features "nonuniform std"`, `n = 4096`, `warmup = 512`, `k = 2`)

| IR Taps | Engine | `mean ± U` (µs) | `s` (µs) | `u_A` (µs) | `p50` (µs) | `p95` (µs) | `p99` (µs / % budget) | `max` (µs) | Workspace |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | `Hybrid(H128/T128) BURST` | `5.64 ± 0.36` | 11.40 | 0.18 | 1.66 | 12.62 | 62.99 (9.45%) | 339.12 | 261.49 KiB |
| 16,384 | `Hybrid(H128/T128) SPREAD` | `5.6 ± 1.1` | 35.87 | 0.56 | 4.21 | 4.87 | 36.02 (5.40%) | 2273.93 | 261.49 KiB |
| 16,384 | `Hybrid(H256/T256) SPREAD` | **`4.20 ± 0.18`** | 5.65 | 0.09 | 3.13 | 8.28 | **9.10 (1.36%)** | 142.25 | 263.99 KiB |
| 16,384 | `Hybrid(H512/T512) SPREAD` | `4.88 ± 0.14` | 4.62 | 0.07 | 3.81 | 15.63 | 16.30 (2.44%) | 78.69 | 270.49 KiB |
| 16,384 | `NUPC default (D32/32/64/128)` | `9.38 ± 0.18` | 5.64 | 0.09 | 8.81 | 13.63 | 35.34 (5.30%) | 87.53 | 269.45 KiB |
| 16,384 | `NUPC large (D32/32/128/512/2k/4k)` | `9.12 ± 0.72` | 22.92 | 0.36 | 4.61 | 23.65 | 92.29 (13.84%) | 296.42 | 495.76 KiB |
| 65,536 | `Hybrid(H128/T128) BURST` | `11.40 ± 0.56` | 17.99 | 0.28 | 1.66 | 37.92 | 74.33 (11.15%) | 178.58 | 1,035.49 KiB |
| 65,536 | `Hybrid(H128/T128) SPREAD` | `12.13 ± 0.25` | 8.10 | 0.13 | 12.98 | 14.29 | 50.48 (7.57%) | 166.80 | 1,035.49 KiB |
| 65,536 | `Hybrid(H256/T256) SPREAD` | `7.77 ± 0.16` | 5.27 | 0.08 | 6.92 | 8.76 | 41.06 (6.16%) | 126.53 | 1,034.99 KiB |
| 65,536 | `Hybrid(H512/T512) SPREAD` | **`6.72 ± 0.18`** | 5.64 | 0.09 | 5.50 | 15.88 | **37.86 (5.68%)** | 96.08 | 1,039.99 KiB |
| 65,536 | `NUPC default (D32/32/64/128)` | `17.82 ± 0.32` | 10.12 | 0.16 | 16.28 | 25.68 | 63.87 (9.58%) | 148.29 | 1,043.45 KiB |
| 65,536 | `NUPC large (D32/32/128/512/2k/4k)` | `9.72 ± 0.58` | 18.56 | 0.29 | 4.61 | 23.75 | 97.57 (14.64%) | 184.02 | 1,263.95 KiB |
| 65,536 | `NUPC large (D32/32/128/512/2k/8k)` | `10.8 ± 1.3` | 42.86 | 0.67 | **4.46** | 23.55 | 91.86 (13.78%) | 1589.08 | 1,407.84 KiB |

**Honest Interpretation**:
- Unlocking `N512..=N16384` immediately cuts `Hybrid SPREAD` mean latency at 65,536 taps by `1.8×` (`16.64 → 9.15 µs` SSE2; `12.13 → 6.72 µs` AVX2+FMA) and cuts NUPC mean latency at 65,536 taps by `1.8×–2.3×` (`24.12 → 10.49 µs` SSE2; `17.82 → 9.72 µs` AVX2+FMA) with `p50` dropping to **`4.25–4.46 µs`** (beats every Hybrid configuration at median).
- Two bottlenecks remain visible in the PR-A data and directly motivate the next two stacked PRs:
  1. The hand-picked 6-stage Gardner schedule opens 5 FDL stages whose FFT overhead exceeds the optimal 3–4-stage partition (solved by Issue #15 / PR-B's cost-model Viterbi optimizer).
  2. Monolithic `N8192` / `N16384` transforms fire inside a single callback, producing `p99 = 91.9–137.8 µs` and requiring `85.25 KiB` of `D_s + B_s` delay rings (solved by Issue #16 / PR-C's time-distributed FFT/IFFT and clearance-based ring reduction).

### 7.3 AES17-style stimuli, oracle-null residual and true peak (`997 Hz` @ `48 kHz`, `tests/aes17_audio_metrics.rs`, `HOST_TESTED`)

- **Reference ceiling (16-bit Q1.15 full-scale sine)**: $\mathrm{SNR}_q = 6.02 \cdot 15 + 10.8 - 20 \log_{10}(\sqrt{2}) = 98.09\text{ dB}$ (`97.34 dB` at `−1 dBFS`).
- **Headroom and true peak (ITU-R BS.1770-5 Annex 2)**: the filtered test IRs are $\ell_1$-normalized ($\|h\|_1 \le 0.85$, a sample-peak bound) and verified for zero saturation, zero wrap-around and `peak_out <= 1.0`. The **true peak** of every steady-state output is read with the Annex 2 meter (`tests/common/true_peak.rs`: −12.04 dB, 4× oversampling with the 48-tap, 4-phase interpolator, rectify) and asserted below $\|h\|_1 A\,10^{\delta/20} + G(\max|\text{err}| + \|h\|_1\,\text{lsb}/2)$, with $\delta = +0.009$ dB the interpolator's largest per-phase gain at 997 Hz and $G = 2.02$ its largest sum of absolute coefficients. Typical readings: `f32`, 0.85 L1, 0 dBFS, N = 512: −5.5 dB TP against a bound of −1.4; Q1.15 unity impulse at −1 dBFS: −0.991 dB TP (N = 64) to −0.987 dB TP (N = 2048, where the BFP error reaches 6.4e-4) against bounds of −0.987 to −0.979. $\|h\|_1$ bounds the true peak only for stimuli like these, not for arbitrary input. This suite does not measure BS.1770 loudness (Annex 1).

| Format / Engine | `N` (`log2 N`) | Level | Measured SNR / THD+N | AES17 DR | Ideal Q1.15 Ceiling (Loss) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `f32` `SimdFixedFft(AVX2)` | `512`–`16384` | `−60 dBFS` | `129.92`–`135.30 dB` | `195.38`–`201.80 dB` | — (24-bit significand) |
| `f32` `SimdFixedFft(AVX2)` | `512`–`16384` | `−1 / 0 dBFS` | `129.41`–`135.25 dB` | `136.11`–`142.29 dB` | — (zero overshoot) |
| `f32` `MicroFft` | `512`–`16384` | `−60 / −1 / 0 dBFS` | `129.07`–`135.61 dB` | `194.56`–`200.95 dB` (`−60`) | — |
| `f32` `PhastFftBackend` *(historical, removed)* | `512`–`16384` | `−60 / −1 / 0 dBFS` | `127.93`–`134.80 dB` | `195.80`–`200.28 dB` (`−60`) | — |
| `Q1.15` `Partitioned` (`unity_imp`) | `64` (`6`) | `−1 dBFS` | `76.72 dB` | `77.72 dB` | `97.34 dB` (`−20.62 dB`) |
| `Q1.15` `Partitioned` (`unity_imp`) | `128` (`7`) | `−1 dBFS` | `73.79 dB` | `74.79 dB` | `97.35 dB` (`−23.55 dB`) |
| `Q1.15` `Partitioned` (`unity_imp`) | `256` (`8`) | `−1 dBFS` | `70.74 dB` | `71.74 dB` | `97.34 dB` (`−26.61 dB`) |
| `Q1.15` `Partitioned` (`unity_imp`) | `512` (`9`) | `−1 dBFS` | `67.45 dB` | `68.45 dB` | `97.35 dB` (`−29.90 dB`) |
| `Q1.15` `Partitioned` (`unity_imp`) | `1024` (`10`) | `−1 dBFS` | `64.96 dB` | `65.97 dB` | `97.34 dB` (`−32.38 dB`) |
| `Q1.15` `Partitioned` (`unity_imp`) | `2048` (`11`) | `−1 dBFS` | `63.21 dB` | `64.21 dB` | `97.34 dB` (`−34.14 dB`) |
| `Q1.15` `Partitioned` (`l1_fir`) | `64`–`2048` | `−60 dBFS` | `34.67`–`36.34 dB` | `97.87`–`98.65 dB` | `97.87`–`98.65 dB` (`0.00 dB`) |
| `Q1.15` `Partitioned` (`l1_fir`) | `2048` (`11`) | `−1 dBFS` | `69.31 dB` | `73.72 dB` | `93.70 dB` (`−24.38 dB`) |
| `Q1.15` `NonUniform` (up to `N2048`) | `64..=2048` | `−60 dBFS` | `34.90 dB` | `98.35 dB` | `98.35 dB` (`0.00 dB`) |
| `Q1.15` `NonUniform` (up to `N2048`) | `64..=2048` | `−1 dBFS` | `81.56 dB` | `86.02 dB` | `93.55 dB` (`−11.99 dB`) |

**Honest Numerical Note (`Q1.15` BFP scaling loss)**: Across `N = 64 → 2048` (`log2(N) = 6 → 11`), `Q1.15` `unity_imp` loses `13.51 dB` over 5 additional radix-2 stages (`~2.7 dB/stage`, matching the expected `~0.5 bit/stage` BFP butterfly truncation/rounding budget across forward + inverse transforms in 16-bit mantissas). At `−60 dBFS`, input-block BFP normalization preserves the full `~98 dB` 16-bit output dynamic range (`0.00 dB` loss vs the Q1.15 output ceiling). Reaching `> 90 dB` THD+N at `-1 dBFS` for `N = 2048` in fixed point requires 32-bit BFP mantissas (tracked in Issue #23).

---

## 8. PR-B (Issue #15): Cost-Model Prediction vs Measurement (`HOST_ONLY`)

- **Command**: `cargo +1.100.0 bench --bench optimizer_prediction_bench --features "nonuniform std"` and `cargo +1.100.0 bench --bench nonuniform_bench --features "nonuniform std"`
- **Environment**: Same Linux x86-64 Intel Xeon 2.30 GHz container (`rustc 1.100.0`, `HOST_ONLY`, `DEVICE_VERIFIED = NO`).
- **Methodology**: GUM (ISO/IEC Guide 98-3) Type A (`warmup = 512` blocks, `n = 4096` blocks of `H = 64` samples, `k = 2`), relative prediction error `(T_meas - T_pred) / T_meas`, tail percentiles (`p50`/`p95`/`p99`/`max` per callback in µs), and ISO 80000-1 Annex B / ABNT NBR 5891 half-to-even rounding.

### 8.1 UPOLS Predicted vs Measured (`L = 16,384` taps, Wefers Fig. 7.5 Analogue)

| Backend / Model | `B` (`P`) | Predicted (ns/smp) | Measured `mean ± U` (ns/smp) | `s` / `u_A` (ns/smp) | Rel. Error | Callback `p50` / `p99` (µs) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `AVX2+FMA` (`x86_avx2_calibrated`) | `128` (`128`) | 65.3 | `91.8 ± 3.3` | 75.5 / 1.67 | +28.9% | 10.50 / 62.64 |
| `AVX2+FMA` (`x86_avx2_calibrated`) | `256` (`64`) | 39.5 | `55.5 ± 1.8` | 28.6 / 0.89 | +28.8% | 13.00 / 41.49 |
| `AVX2+FMA` (`x86_avx2_calibrated`) | `512` (`32`) | 29.6 | `44.2 ± 2.6` | 29.1 / 1.28 | +33.1% | 19.57 / 85.82 |
| `AVX2+FMA` (`x86_avx2_calibrated`) | `1024` (`16`) | 26.0 | `35.8 ± 1.1` | 8.7 / 0.54 | +27.3% | 34.49 / 66.50 |
| `AVX2+FMA` (`x86_avx2_calibrated`) | `2048` (`8`) | 25.4 | `32.6 ± 1.1` | 8.9 / 0.55 | +22.2% | 60.90 / 126.67 |
| `AVX2+FMA` (`x86_avx2_calibrated`) | `4096` (`4`) | 24.7 | `31.22 ± 0.70` | 5.6 / 0.35 | +20.8% | 119.20 / 222.72 |
| `SSE2` (`x86_sse2_calibrated`) | `128` (`128`) | 97.0 | `123.9 ± 2.6` | 58.1 / 1.28 | +21.7% | 14.71 / 45.77 |
| `SSE2` (`x86_sse2_calibrated`) | `256` (`64`) | 57.9 | `71.3 ± 1.3` | 20.6 / 0.64 | +18.8% | 17.31 / 46.72 |
| `SSE2` (`x86_sse2_calibrated`) | `512` (`32`) | 40.9 | `51.2 ± 2.4` | 27.1 / 1.20 | +20.1% | 23.81 / 73.85 |
| `SSE2` (`x86_sse2_calibrated`) | `1024` (`16`) | 32.4 | `42.4 ± 2.8` | 22.7 / 1.42 | +23.6% | 39.23 / 87.47 |
| `SSE2` (`x86_sse2_calibrated`) | `2048` (`8`) | 28.9 | `38.6 ± 3.2` | 25.9 / 1.62 | +25.1% | 69.54 / 140.66 |
| `SSE2` (`x86_sse2_calibrated`) | `4096` (`4`) | 28.5 | `36.46 ± 0.78` | 6.2 / 0.39 | +21.9% | 138.15 / 226.83 |

### 8.2 Optimized NUPC vs `Hybrid` and `default_profile` (`H = 64`, Wefers Fig. 7.6 Analogue)

| Backend | IR Taps | Engine / Optimized Partition | Pred (ns/smp) | Meas `mean ± U` (ns/smp) | Rel. Err | Callback `p50` / `p95` / `p99` / `max` (µs) | DP Setup |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `AVX2+FMA` | 4,096 | `Hybrid(H128/T128) SPREAD` | 60.7 | `93.0 ± 1.7` | +34.8% | 6.18 / 6.26 / 12.22 / 74.46 | — |
| `AVX2+FMA` | 4,096 | `NUPC default_profile` | 86.6 | `219.2 ± 3.2` | +60.5% | 14.88 / 15.13 / 45.26 / 146.45 | — |
| `AVX2+FMA` | 4,096 | `NUPC Strategy2 [D63 32^10 256^15]` | 67.1 | `155.6 ± 3.4` | +56.9% | 7.02 / 15.71 / 39.42 / 166.10 | 198 µs |
| `AVX2+FMA` | 16,384 | `Hybrid(H128/T128) SPREAD` | 94.9 | `143.3 ± 3.0` | +33.8% | 10.48 / 10.69 / 39.67 / 112.97 | — |
| `AVX2+FMA` | 16,384 | `NUPC default_profile` | 120.8 | `292.6 ± 7.2` | +58.7% | 19.42 / 22.52 / 74.94 / 591.15 | — |
| `AVX2+FMA` | 16,384 | `NUPC MinLoad [D64 64^7 512^31]` | 67.3 | `153.5 ± 4.5` | +56.2% | 6.46 / 27.94 / 39.31 / 186.95 | 533 µs |
| `AVX2+FMA` | 16,384 | `NUPC Strategy1 [D64 32^14 256^62]` | 84.6 | `189.9 ± 4.3` | +55.4% | 9.63 / 18.17 / 45.61 / 234.60 | 1.01 ms |
| `AVX2+FMA` | 16,384 | `NUPC Strategy2 [D63 32^22 512^31]` | 80.9 | `176.1 ± 3.4` | +54.1% | 8.12 / 17.99 / 41.39 / 126.35 | 1.07 ms |
| `AVX2+FMA` | 65,536 | `Hybrid(H256/T256) SPREAD` | 157.3 | `242.7 ± 5.5` | +35.2% | 15.04 / 18.46 / 53.98 / 319.00 | — |
| `AVX2+FMA` | 65,536 | `NUPC default_profile` | 257.6 | `553.9 ± 6.5` | +53.5% | 38.97 / 58.57 / 83.86 / 286.49 | — |
| `AVX2+FMA` | 65,536 | `NUPC MinLoad [D64 64^15 1024^63]` | 82.4 | `186.4 ± 9.0` | +55.8% | **6.77** / 71.14 / 80.07 / 232.63 | 1.50 ms |
| `AVX2+FMA` | 65,536 | `NUPC Strategy1 [D64 32^6 128^14 1024^62]` | 104.4 | `248.8 ± 6.1` | +58.0% | 12.86 / 48.45 / 61.53 / 142.13 | 3.63 ms |
| `AVX2+FMA` | 65,536 | `NUPC Strategy2 [D63 32^10 256^16 4096^15]` | 97.5 | **`221.4 ± 8.5`** | +56.0% | **8.04** / 24.96 / 86.99 / 327.77 | 3.02 ms |
| `SSE2` | 16,384 | `Hybrid(H256/T256) SPREAD` | 118.8 | `166.0 ± 4.5` | +28.5% | 9.44 / 11.42 / 34.59 / 518.52 | — |
| `SSE2` | 16,384 | `NUPC default_profile` | 152.7 | `296.4 ± 3.8` | +48.5% | 20.25 / 24.39 / 49.65 / 158.39 | — |
| `SSE2` | 16,384 | `NUPC Strategy2 [D63 32^22 512^31]` | 91.9 | `168.2 ± 3.1` | +45.4% | **7.37** / 17.94 / 34.19 / 133.89 | 900 µs |
| `SSE2` | 65,536 | `Hybrid(H512/T512) SPREAD` | 217.9 | `290.8 ± 5.1` | +25.1% | 16.28 / 24.69 / 51.29 / 324.56 | — |
| `SSE2` | 65,536 | `NUPC default_profile` | 380.7 | `654.9 ± 7.3` | +41.9% | 45.92 / 61.57 / 91.33 / 327.99 | — |
| `SSE2` | 65,536 | `NUPC MinLoad [D32 32^7 256^15 4096^15]` | 97.3 | `202 ± 14` | +51.8% | **6.37** / 17.71 / `206.72` / 615.40 | 1.52 ms |
| `SSE2` | 65,536 | `NUPC Strategy1 [D64 32^14 256^14 2048^30]` | 116.3 | `228.5 ± 7.7` | +49.1% | 8.56 / 25.34 / **87.79** / 162.86 | 3.02 ms |
| `SSE2` | 65,536 | `NUPC Strategy2 [D63 32^10 256^16 4096^15]` | 107.6 | **`216.1 ± 9.6`** | +50.2% | **7.10** / 27.50 / 91.64 / 543.09 | 2.97 ms |

**Honest Interpretation (Wefers Ch. 7 Validation)**:
- **Ranking accuracy**: The calibrated `CostModel` predicts the exact empirical ranking across every UPOLS block size (`B = 128..=4096`) and every NUPC policy (`default_profile > Strategy1 > Strategy2 > MinLoad`) on both AVX2 and SSE2.
- **Measured speedup**: At 65,536 taps, `NUPC Strategy2` cuts mean latency by **`3.03×` vs `default_profile`** and **`1.35×` vs best `Hybrid SPREAD`** on SSE2 (`216.1` vs `290.8 ns/smp`), and by **`2.50×` vs `default_profile`** while beating `Hybrid(H256)` on AVX2 (`221.4` vs `242.7 ns/smp`, `1.87×` faster median). On `nonuniform_bench` (`H = 32`), `NUPC Strategy2` also beats the hand-picked 6-stage Gardner schedule at 16k (`5.85 ± 0.26` vs `9.76 ± 0.82 µs`, `1.67×` faster, `44%` less RAM: `279.64` vs `495.76 KiB`).
- **Empirical confirmation of Wefers §6.5.3–§6.5.4**: On SSE2 64k, `MinLoad` suffers `p99 = 206.72 µs` because zero-clearance segments burst synchronously, whereas `Strategy1` (`p99 = 87.79 µs`) and `Strategy2` (`p99 = 91.64 µs`) cut `p99` by `2.3×` for only `+7–13%` average load.
- **Honest residual analysis**: UPOLS exhibits a consistent `+19%–33%` memory-streaming overhead over isolated L1-hot primitive timings (mirroring Wefers §7.3.2). `NonUniformConvolver` adds a further `~28–30 ns/stage/sample` fixed overhead (`+45%–60%` total) from sample-wise `read_pos % delay_ring_len` integer divisions and per-sample `on_fdl_sample` calls; PR-C (Issue #16) replaces arbitrary `D_s + B_s` rings with power-of-two `2 * B_s` bitmask rings and subdivides RFFT/IFFT transforms.

---

## 9. PR-C (Issue #16): Time-Distributed FFT/IFFT, Peak Flattening & Power-of-Two Delay Rings

- **Commands**:
  - `cargo +1.100.0 test --release --all-features --test time_distributed_fft -- --nocapture` (deterministic op-trace & bit-exactness proofs)
  - `cargo +1.100.0 bench --bench nonuniform_bench --features "nonuniform std"` (AVX2+FMA) and `--features nonuniform` (SSE2)
  - `cargo +1.100.0 bench --bench optimizer_prediction_bench --features "nonuniform std"`
- **Environment**: Same Linux x86-64 Intel Xeon 2.30 GHz container (`rustc 1.100.0`, `HOST_ONLY`, `DEVICE_VERIFIED = NO`).
- **Bit-Exactness (`HOST_TESTED`)**: Staged `RtFft` (`N64..=N16384`, both `Scalar` and `AVX2+FMA`), staged `fft_q15` BFP (`N64..=N2048`), and full multi-stage `NonUniformConvolver` are **bit-for-bit identical** (`to_bits()` equality) to monolithic execution while holding `SNR > 100 dB` against an independent `f64` oracle (`tests/time_distributed_fft.rs`).

### 9.1 Deterministic Operation-Count Flattening & Admission Bound Tightness (`HOST_TESTED`, exact under the crate's operation-count model)

Every sliding `H`-sample callback window across `lcm(B_max, H)` samples was traced via `stage_work_item_ops` against `NonUniformPlan::estimated_worst_ops_for_backend` (`tests/time_distributed_fft.rs`):

| Case (`IR`, `H`) | Staged Max Ops | Staged Peak/Mean | Staged Bound (Tightness) | Monolithic Max Ops | Mono Peak/Mean | Mono Bound | Peak Ops Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Strategy1` (`4k`, `H=64`) | `37,970` | **`1.21×`** | `37,970` (`100.0%`) | `41,064` | `1.31×` | `41,064` | `1.08×` |
| `Strategy1` (`16k`, `H=64`) | `65,664` | **`1.53×`** | `65,664` (`100.0%`) | `75,944` | `1.77×` | `75,944` | `1.16×` |
| `Strategy1` (`16k`, `H=32`) | `36,536` | **`1.70×`** | `36,536` (`100.0%`) | `59,984` | `2.79×` | `59,984` | **`1.64×`** |
| `Strategy1` (`64k`, `H=64`) | `100,479` | **`1.76×`** | `101,426` (`99.1%`) | `270,416` | `4.73×` | `270,416` | **`2.69×`** |
| `Strategy2` (`16k`, `H=64`) | `76,929` | **`2.01×`** | `91,477` (`84.1%`) | `85,136` | `2.22×` | `134,284` | `1.11×` (`1.47×` bound) |
| `Strategy2` (`64k`, `H=64`) | `356,234` | **`7.06×`** | `371,050` (`96.0%`) | `610,872` | `12.10×` | `1,148,976` | **`1.71×`** (**`3.10×`** bound) |
| `Strategy2` (`16k`, `H=128`) | `119,073` | `1.56×` | `151,806` (`78.4%`) | `119,072` | `1.56×` | `168,220` | `1.00×` (`1.11×` bound) |
| `Strategy2` (`64k`, `H=128`) | `507,672` | **`4.93×`** | `520,636` (`97.5%`) | `665,736` | `6.46×` | `1,198,216` | **`1.31×`** (**`2.30×`** bound) |

*Why Strategy 1 reaches `1.21×–1.76×` while Strategy 2 at `64k, H=64` has floor `~7×`*: Strategy 1 enforces full block-length slack (`span = B_s`, duty cycle `1.0×`), allowing periodic-ceiling scheduling `target(slot) = ceil((slot + 1) * U / span)` to spread every RFFT, CMAC, and IFFT uniformly across the entire period. Strategy 2 intentionally caps tail slack to `6 * H = 384` samples out of `B = 4096` (`10.67×` duty cycle) to minimize total average CPU; staged execution still cuts its peak ops by `1.71×` and tightens the admission bound by `3.10×`.

### 9.2 Host Timing & Workspace Reduction (`nonuniform_bench`, `H = 32`, `budget = 666.67 µs`, `n = 4096`, `k = 2`, `HOST_ONLY`)

#### AVX2+FMA (`--features "nonuniform std"`)

| IR Taps | Engine | `mean ± U` (µs) | `s` / `u_A` (µs) | `p50` (µs) | `p95` (µs) | `p99` (µs / % budget) | `max` (µs) | Workspace (vs PR-A) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | `Hybrid(H256/T256) SPREAD` | `4.03 ± 0.12` | 3.95 / 0.06 | 3.12 | 8.02 | 9.56 (1.43%) | 98.09 | 263.99 KiB |
| 16,384 | `Hybrid(H512/T512) SPREAD` | `4.78 ± 0.14` | 4.41 / 0.07 | 3.79 | 15.14 | 15.62 (2.34%) | 94.14 | 270.49 KiB |
| 16,384 | `NUPC default (D32/32/64/128)` | `10.00 ± 0.18` | 5.83 / 0.09 | 9.79 | 10.38 | 40.37 (6.06%) | 157.39 | 267.45 KiB (`−2.00`) |
| 16,384 | `NUPC large (D32..4k)` | `9.16 ± 0.43` | 13.83 / 0.22 | 4.49 | 21.09 | **76.92** (11.54%, `−16.7%`) | 200.44 | 458.51 KiB (**`−37.25`**) |
| 16,384 | `NUPC optimized (Strategy1)` | **`7.33 ± 0.15`** | 4.84 / 0.08 | 6.21 | **9.05** | **15.25 (2.29%)** | 172.24 | **267.21 KiB** |
| 16,384 | `NUPC optimized (Strategy2)` | `7.59 ± 0.23` | 7.40 / 0.12 | 5.35 | 14.86 | 33.78 (5.07%) | 324.08 | 278.77 KiB |
| 65,536 | `Hybrid(H512/T512) SPREAD` | `6.71 ± 0.22` | 6.91 / 0.11 | 5.48 | 15.36 | 27.76 (4.16%) | 245.62 | 1,039.99 KiB |
| 65,536 | `NUPC default (D32/32/64/128)` | `19.70 ± 0.47` | 15.17 / 0.24 | 17.55 | 25.43 | 81.51 (12.23%) | 430.97 | 1,041.45 KiB (`−2.00`) |
| 65,536 | `NUPC large (D32..4k)` | `9.43 ± 0.47` | 15.07 / 0.24 | 4.89 | 24.17 | **77.88** (11.68%, `−20.2%`) | 301.23 | 1,226.70 KiB (**`−37.25`**) |
| 65,536 | `NUPC large (D32..8k)` | **`8.87 ± 0.97`** | 30.95 / 0.48 | **4.34** | 20.63 | **76.88** (11.53%, `−16.3%`) | 549.52 | 1,386.59 KiB (**`−21.25`**) |
| 65,536 | `NUPC optimized (Strategy1)` | `9.75 ± 0.38` | 12.30 / 0.19 | 8.10 | **17.12** | **48.02 (7.20%)** | 499.23 | **1,067.31 KiB** |
| 65,536 | `NUPC optimized (Strategy2)` | `10.58 ± 0.64` | 20.32 / 0.32 | 7.40 | 23.70 | 59.39 (8.91%) | 1002.91 | 1,194.66 KiB |

#### SSE2 Baseline (`--features nonuniform`)

| IR Taps | Engine | `mean ± U` (µs) | `s` / `u_A` (µs) | `p50` (µs) | `p95` (µs) | `p99` (µs / % budget) | `max` (µs) | Workspace (vs PR-A) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | `Hybrid(H256/T256) SPREAD` | `5.08 ± 0.14` | 4.47 / 0.07 | 4.08 | 8.94 | 14.45 (2.17%) | 124.12 | 263.99 KiB |
| 16,384 | `Hybrid(H512/T512) SPREAD` | `6.18 ± 0.15` | 4.74 / 0.07 | 5.08 | 17.28 | 18.31 (2.75%) | 101.25 | 270.49 KiB |
| 16,384 | `NUPC default (D32/32/64/128)` | `10.77 ± 0.25` | 7.87 / 0.12 | 9.74 | 13.04 | 39.52 (5.93%) | 167.60 | 267.45 KiB (`−2.00`) |
| 16,384 | `NUPC large (D32..4k)` | `9.70 ± 0.53` | 16.96 / 0.27 | 4.26 | 24.45 | **97.56** (14.63%, **`−28.1%`**) | 254.39 | 458.51 KiB (**`−37.25`**) |
| 16,384 | `NUPC optimized (Strategy1)` | **`7.49 ± 0.23`** | 7.23 / 0.11 | 5.89 | **12.47** | **20.66 (3.10%)** | 153.99 | **276.96 KiB** |
| 16,384 | `NUPC optimized (Strategy2)` | `7.71 ± 0.25` | 8.11 / 0.13 | 4.94 | 15.05 | 28.39 (4.26%) | 185.77 | 278.77 KiB |
| 65,536 | `Hybrid(H512/T512) SPREAD` | `8.84 ± 0.20` | 6.55 / 0.10 | 7.56 | 17.59 | 34.33 (5.15%) | 169.94 | 1,039.99 KiB |
| 65,536 | `NUPC default (D32/32/64/128)` | `23.08 ± 0.57` | 18.34 / 0.29 | 20.39 | 28.09 | 94.60 (14.19%) | 584.97 | 1,041.45 KiB (`−2.00`) |
| 65,536 | `NUPC large (D32..4k)` | `9.31 ± 0.46` | 14.69 / 0.23 | 4.45 | 25.11 | **86.67** (13.00%, **`−37.1%`**) | 221.85 | 1,226.70 KiB (**`−37.25`**) |
| 65,536 | `NUPC large (D32..8k)` | `9.5 ± 1.3` | 40.76 / 0.64 | **4.07** | 21.57 | **95.05** (14.26%, `−9.5%`) | 814.25 | 1,386.59 KiB (**`−21.25`**) |
| 65,536 | `NUPC optimized (Strategy1)` | **`8.78 ± 0.30`** | 9.74 / 0.15 | **7.43** | **15.12** | **39.79 (5.97%)** | 461.40 | **1,108.93 KiB** |
| 65,536 | `NUPC optimized (Strategy2)` | `9.32 ± 0.30` | 9.61 / 0.15 | 7.03 | 22.33 | **48.24 (7.24%)** | 264.46 | 1,194.66 KiB |

### 9.3 Q1.15 Staged NUPC AES17-style Stimuli & RAM Verification (`tests/time_distributed_fft.rs`, `HOST_TESTED`)

- **AES17-style stimulus (`997 Hz @ 48 kHz`, $\ell_1 \le 0.85$ echo FIR, zero saturations, `deadline_misses == 0`, Annex 2 true peak asserted as in 7.3)**:
  - `default_profile` (`2,048` taps): **`91.13 dB`** SNR at `−1 dBFS`, **`32.37 dB`** SNR at `−60 dBFS`.
  - `preset_esp32_c6_q31` (`4,096` taps): **`90.83 dB`** SNR at `−1 dBFS`, **`31.99 dB`** SNR at `−60 dBFS`.
- **Workspace savings (`Q15NonUniformConvolver`)**:
  - High-offset `B = 1024 @ 8192` plan: `delay_i16` drops `21,184 → 5,248` `i16` (**`−75.2%`**), and eliminating the redundant shared `4 * max_fft` scratch saves an extra **`16.00 KiB`** at `N2048` because staged BFP FFT/IFFT runs in-place inside each stage's `8 * (B_s + 1) >= 4 * N_s` accumulator slice.

### 9.4 Honest Interpretation & Cache-Locality Tradeoff (`HOST_ONLY`)

- **Real tail-latency & RAM wins at `H = 32`**: Staged execution plus bitmask `2 * B_s` rings cut `p99` by **`16.3%–37.1%`** on large 6-stage Gardner NUPC schedules and `−21` to `−37 KiB` workspace RAM (`−56.9%` delay-ring RAM on high-offset `f32` plans; `−75.2%` on `Q1.15`). On `65,536` taps SSE2, `NUPC optimized (Strategy1)` (`8.78 ± 0.30 µs`, `p95 = 15.12 µs`, `p99 = 39.79 µs`) now beats `Hybrid(H512/T512) SPREAD` (`8.84 ± 0.20 µs`, `p95 = 17.59 µs`) on mean, median, and `p95` simultaneously. On `16,384` taps AVX2, `NUPC Strategy1` achieves **`p99 = 15.25 µs` (`2.29%` of budget)**, beating `Hybrid(H512/T512)` (`15.62 µs`).
- **Honest mean-cost tradeoff at `H = 64` (`optimizer_prediction_bench`)**: Re-running `optimizer_prediction_bench` (`H = 64`) under PR-C showed `p95` on `64k AVX2 Strategy1` dropping by **`2.0×`** (`48.45 → 24.34 µs`), `p99` on `16k SSE2 Strategy1` dropping to `41.82 µs`, and `p99` on `64k AVX2 Strategy2` dropping from `86.99 → 78.43 µs`. However, mean `ns/smp` on `H = 64` increased modestly (`248.8 → 297.6 ns/smp` AVX2 64k Strategy1, `221.4 → 302.6 ns/smp` Strategy2; note the unmodified `Hybrid(H256)` reference in the same run also shifted `242.7 → 295 ± 16 ns/smp` due to shared-VM scheduling jitter). Beyond VM noise, splitting each `N`-point transform into `log2(N) - 1` separate calls interleaved with other stages trades a real microarchitectural cost — L1/L2 cache reload of the spectrum buffer and repeated `fearless_simd::dispatch!` overhead on tiny stages like `N = 64` — in exchange for guaranteed worst-case callback peak flattening (`1.21×–1.76×` peak/mean ops). Coalescing all steps of small FFTs (`N <= 128`) or caching SIMD dispatch tokens across steps is a natural future optimization (outside PR-C scope).

## 10. `Convolver` selection: measured cost model (#30, #24)

**Provenance**: the ESP32-C6 numbers are `DEVICE_VERIFIED` for the board and build they were read from; the x86 numbers are `HOST_ONLY` (one CPU under WSL2). Neither is a WCET proof. Raw data, with the exact commands and toolchains: `hardware/esp32c6-embassy/measurements/2026-11-29-run5-sweep` and `run6-sweep-lens` (cycles per callback of every Q1.31 candidate, 64-4096 taps, callbacks of 32, 64 and 128 samples; feature `sweep` of the firmware) and `docs/measurements/auto_selection_ryzen2300u_sse2.csv` (`benches/auto_selection_bench.rs`: 27 filter lengths x callbacks of 32, 64 and 128 samples, per-callback mean/p50/p99/p99.9/max, median of 5 runs, process pinned, timer overhead subtracted). The repository's `tests/auto_cost_model.rs` checks the profiles against those recorded rows (no timing), `tests/auto_hints.rs` the hints and the workspace bounds.

### 10.1 What was wrong

The operation-count model chose the non-uniform engine from 5,121 taps. Measured on the Ryzen (callbacks of 32 samples, mean, 5,121-16,384 taps): the best hybrid is 40-60 % cheaper than the non-uniform engine, and its p99 callback is lower by about a factor of two (reproduces the Xeon measurement reported in #30). On the ESP32-C6 the Q1.31 hybrid (which `AutoConvolver` did not know) beats the non-uniform engine at every length from 256 to 4,096 taps with 64-sample callbacks:

| Taps | Direct | Hybrid `B = 64` | NUPC (the old choice above 256 taps) |
| ---: | ---: | ---: | ---: |
| 256 | 168.6k | 156.8k | 276.8k |
| 512 | 328.4k | **187.8k** | 343.0k |
| 1,024 | 647.9k | **245.8k** | 463.4k |
| 2,048 | n/a | 345.9k | 462.1k |
| 4,096 | n/a | 481.5k | 494.8k |

(cycles per 64-sample block, mean, ESP32-C6 at 160 MHz; budget at 48 kHz is 213,299). The hybrid's cost grows with the filter length, the NUPC's does not, so the NUPC wins again above about 4,400 taps (mean) or 5,600 (worst callback) at 64-sample callbacks, and earlier for 32-sample ones.

### 10.2 Accuracy of the recalibrated models (post-PR #55/#61) against fitting and strictly disjoint hold-out grids

Every recalibrated profile below was fitted exclusively on its fitting grid (`L ∈ {32, 64, 128}`) and evaluated out-of-sample on a strictly disjoint hold-out grid (`L ∈ {48, 96, 256}` on desktop/ARM64, `L ∈ {48, 96}` on ESP32-P4) whose points were never touched during fitting (`tests/auto_cost_model.rs` asserts disjointness explicitly):

| Profile | Provenance | Fitting grid (mean `|err|`, `MeanLoad`, `WorstCallback`) | Strictly disjoint hold-out (`MeanLoad`, `WorstCallback`) |
| :--- | :--- | :--- | :--- |
| `ESP32_C6_Q31` (cycles, untouched) | `DEVICE_VERIFIED` | 99 rows: 3.1 % (max 17.0 %); worst 24/24 ≤ 10 % (max 1.046) | n/a (unchanged since #30) |
| `X86_SSE2` (ns, `sse2_v2`) | `HOST_ONLY` | 336 hybrid rows: 4.3 % (100 % ≤ 25 %); mean 97.4 % ≤ 10 % (max 1.186); worst med 1.000, 83.3 % ≤ 10 % | 24 pts: mean **100 %** ≤ 10 % (max 1.078); worst med 1.000, **87.5 %** ≤ 10 % |
| `X86_AVX2` (ns, dedicated terms) | `HOST_ONLY` | 336 hybrid rows: 4.9 % (99.7 % ≤ 25 %); mean 97.4 % ≤ 10 % (max 1.147); worst med 1.000, 79.5 % ≤ 10 % | 24 pts: mean **95.8 %** ≤ 10 % (max 1.101); worst med 1.000, 70.8 % ≤ 10 % |
| `AARCH64_NEON` (ns, Moto G53 BIG `cpu7`) | `DEVICE_VERIFIED` | 288 hybrid rows: 6.9 % (96.9 % ≤ 25 %); mean **100 %** ≤ 10 % (max 1.050); worst med 1.000, **94.2 %** ≤ 10 % | 24 pts: mean **100 %** ≤ 10 % (max 1.021); worst med 1.000, **87.5 %** ≤ 10 % |
| `ESP32_P4_F32` (cycles, rev v1.3, `run4`) | `DEVICE_VERIFIED` | 135 rows: 2.0 % (max 10.3 %); mean **28/28** ≤ 10 % (max 1.009); worst **19/19** ≤ 10 % (max 1.046) | 70 rows (1.9 % mean `|err|`): mean **14/14** ≤ 10 % (max 1.032); worst 8/10 ≤ 10 % (max 1.169) |

The `p99` of a single candidate on a shared WSL2 virtual machine is noisy (single short-tap hybrid blocks can sit 2× above neighbours with no structural cause), which explains why the WSL2 `WorstCallback` fraction (70.8–87.5 %) is looser than on bare silicon (Moto G53 `87.5–94.2 %`, ESP32-P4 `80–100 %`) while median regret stays `1.000` on every profile. `X86_AVX2` now carries its own measured engine-level terms rather than reusing `X86_SSE2`; `AARCH64_NEON` replaces `GENERIC_F32` as the default `aarch64` `f32` profile (`CostModel::for_target_f32` and `SelectionProfile::for_target_f32`); Cortex-M and WASM remain `Estimate`.

### 10.3 Reproduce

```text
cargo bench --bench auto_selection_bench -- --runs 5 > auto_bench.csv     # host SSE2 (pin: taskset -c N)
cargo bench --features std --bench auto_selection_bench -- --runs 3       # host AVX2+FMA
cd hardware/esp32c6-embassy && FEATURES=sweep flash-run.sh <dir>          # ESP32-C6 (feature `sweep`)
cargo test --release --test auto_cost_model --test auto_hints             # all 5 profiles vs recorded rows
```

### 10.4 ESP32-P4 (`f32`, scalar), measured post-PR #55/#61

**Provenance**: `DEVICE_VERIFIED` for **one chip, revision v1.3 at 359,961 kHz** (Waveshare ESP32-P4-WIFI6-POE-ETH; a revision 3 chip at 400 MHz is another part). Firmware `hardware/esp32p4-idf` (Rust `std` on ESP-IDF v6.1), interrupts masked around every timed callback, `hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep` (post-PR #55 Stockham FFT + PR #61 4-way scalar dot product + cache-tiled FDL CMAC, including the disjoint `HOLDOUT` grid at `L ∈ {48, 96}`).

Cycles per 64-sample block, mean (budget at 48 kHz: 480,000):

| Taps | Direct | Hybrid `B = 32` | `B = 64` | `B = 128` | `B = 256` | NUPC (preset) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 84.7k | **50.6k** | 55.5k | 70.9k | n/a | 80.0k |
| 1,024 | 306.5k | 76.5k | **68.8k** | 78.3k | 112.2k | 122.0k |
| 2,048 | 603.5k | 112.0k | **86.3k** | 87.2k | 117.3k | 167.0k |
| 4,096 | n/a | 186.3k | 123.2k | **106.0k** | 127.5k | 137.0k |
| 8,192 | n/a | 383.3k | 224.2k | 151.5k | **150.6k** | 160.3k |

Post-PR #55/#61 cuts `Direct` at `2,048` taps from `668k` to `603.5k`, `Hybrid(64)` at `2,048` taps from `100.7k` to `86.3k` (`−14.3 %`), and `Hybrid(256)` at `8,192` taps from `170k` to `150.6k` (`31 %` of one core's 48 kHz budget, `38 %` worst call). The recalibrated cost model fits the P4 to `2.0 %` mean error on the 135-row fitting sweep (`0.7 %` max direct error; `28/28` mean regret ≤ 1.009, `19/19` worst regret ≤ 1.046) and `1.9 %` mean error on the 70-row disjoint hold-out (`14/14` mean regret ≤ 1.032, `8/10` worst regret ≤ 1.10, max `1.169`).

Subnormals (issue #24): a multiply-accumulate loop costs 19.0 cycles per MAC on normal operands and 21.0 on subnormal ones (+10 %); the crate's direct engine, which flushes subnormals, costs 84.4k cycles per block of 255 taps on normal input and 85.9k (+1.8 %) on subnormal input (run 4). The P4 FPU has no large subnormal penalty, and the engines do not depend on it.

### 10.5 AArch64 NEON (Motorola Moto G53 5G) & x86-64 AVX2+FMA

- **Motorola Moto G53 5G (`DEVICE_VERIFIED`, Snapdragon 480+ SM4350-AC, BIG `cpu7` Cortex-A76, `taskset 80`, governor `schedutil` untouched):** `docs/measurements/auto_selection_moto_g53_neon.csv` (24 filter lengths `16..65,536` × `L ∈ {32, 64, 128}`) + `_holdout.csv` (`L ∈ {48, 96, 256}`). With PR #55 Stockham and PR #61 FMLS CMAC + 2-segment FDL accumulation, `AARCH64_NEON` achieves `100 %` of points within 10 % of the best measured candidate for `MeanLoad` on both fitting (`max 1.050`) and hold-out (`max 1.021`), and `94.2 %` (fit) / `87.5 %` (hold-out) within 10 % for `WorstCallback` (median `1.000`).
- **AMD Ryzen 3 PRO 2300U AVX2+FMA (`HOST_ONLY`, `--features std`, `taskset -c 3`):** `docs/measurements/auto_selection_ryzen2300u_avx2.csv` + `_holdout.csv`. Dedicated `X86_AVX2` engine-level terms (`direct_call`, `hybrid_call`, per-`B` and per-`P` scales) replace the previous SSE2 reuse, reaching `4.9 %` hybrid mean error (`99.7 % ≤ 25 %`), `97.4 %` fit / `95.8 %` hold-out within 10 % for `MeanLoad`, and median `1.000` for `WorstCallback`.

## 11. Filter exchange: cost of the exchanged block (#17, `HOST_ONLY`)

**Provenance**: one AMD Ryzen 3 PRO 2300U under WSL2 (Linux 6.18), `rustc 1.100.1`, release, process pinned with `taskset -c 2`, three runs of `benches/exchange_bench.rs` (2,000 static and 2,000 exchanged blocks per row, timer overhead subtracted, each timed block preceded by an untimed `FilterBank::prepare`). Raw rows: `docs/measurements/filter_exchange_ryzen2300u.csv`. Not a WCET proof, and no device was measured.

The exchanged block runs the same FFT and IFFT as a static block (`tests/filter_exchange.rs` counts them) plus a second multiply-accumulate pass over the `P` partitions and an `O(N)` spectral pass, so its overhead grows with `P`. Median per block over the three runs (the overhead is the ratio inside each run; the three runs agree within 1-2 points, the absolute nanoseconds move more between runs on this shared machine):

| Block `B` | `P` = 1 | 2 | 4 | 8 | 16 | 64 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | +28 % | +29 % | +35 % | +42 % | +52 % | +76 % |
| 128 | +26 % | +27 % | +32 % | +39 % | +49 % | +74 % |

Wefers (2015, §4.4.2) reports +17-34 % for this method. The measured overhead is inside that range for `P <= 2` (`B = 64`) and `P <= 4` (`B = 128`) and **above it for longer filters**, where the second accumulation dominates (about +75 % at 64 partitions). The exchanged block is also the worst callback of the engine: a deadline must be met by it, not by the static block. The cost model of `Convolver` does not know about exchange yet.

---

## 12. Post-Refactor Multi-Host Verification (2026-12-06, `rtfft` `aed8514c`)

Measured after the human-API redesign, modular split (`<= 450` LoC/file), and `rtfft` synchronization (`aed8514c2cc0eaed0572901dfc48c12542970426`) with zero algorithm regressions.

### 12.1 Isolated `RFFT + IFFT` Pairs (`fft_backends_bench`, median ns/call, `RtFft` vs `MicroFft`)

| `N` | Ryzen 3 PRO 2300U (`AVX2+FMA`, `HOST_ONLY`) | Moto G53 5G (`NEON` BIG `cpu7`, `DEVICE_VERIFIED`) | ARM64 Cortex-A78 (`NEON` BIG `cpu7`, `DEVICE_VERIFIED`) |
| ---: | ---: | ---: | ---: |
| 64 | `281.2` (`1.48×` vs `MicroFft`) | `257.1` (`2.79×`) | `189.9` (`2.89×`) |
| 128 | `481.2` (`1.86×`) | `496.4` (`2.99×`) | `353.4` (`3.14×`) |
| 256 | `912.5` (`2.11×`) | `950.5` (`3.31×`) | `692.3` (`3.39×`) |
| 512 | `1,912.5` (`2.08×`) | `2,032.9` (`3.27×`) | `1,478.4` (`3.47×`) |
| 1024 | `3,825.0` (`2.33×`) | `4,153.6` (`3.53×`) | `3,067.4` (`3.55×`) |
| 2048 | `8,225.0` (`2.29×`) | `9,160.2` (`3.40×`) | `6,644.2` (`3.54×`) |
| 4096 | `17,150.0` (`2.29×`) | `19,115.0` (`3.54×`) | `13,961.5` (`3.65×`) |
| 8192 | `38,950.0` (`2.11×`) | `42,734.5` (`3.40×`) | `30,500.0` (`3.55×`) |
| 16384 | `82,000.0` (`2.08×`) | `97,525.5` (`3.19×`) | `68,307.5` (`3.35×`) |

### 12.2 Real-Time Engines & Native Kernel Standing (`48 kHz`, `Blk = 32` deadline `666.67 µs`)

- **AMD Ryzen 3 PRO 2300U (`x86_64-pc-windows-msvc`, CPU 2 affinity, `HOST_ONLY`):**
  - `Hybrid(H128/T128) Spread`, 16,383 taps: `p99 = 2.50–2.70 µs` (**0.41 %** of deadline).
  - `native_bench`: pure-Rust `RtFft` (`rust-simd`) beats `native Tier 1` at all 5 sizes (`N = 64..16384`: `211` vs `263`, `581` vs `785`, `2,156` vs `2,775`, `9,661` vs `12,878`, `45,055` vs `58,525 ns`), beats `pffft ordered` at all 5 sizes, beats `pffft zconvolve_accumulate` at all 5 CMAC sizes (`10..3,921` vs `19..4,370 ns/part`), and `NonUniformConvolver 64k optimizer Strategy2` reaches `P99 = 16.8 µs` (**2.52 %** of deadline, worst phase `21.5 µs`) vs `native Tier 1` `22.0 µs`.
- **Motorola Moto G53 5G (`aarch64-unknown-linux-musl`, `SM4350-AC` BIG `cpu7`, `DEVICE_VERIFIED`):**
  - `Direct(SIMD)` (`B = 32`): `0.78 µs` (64 taps, `2.07×`), `1.77 µs` (256 taps, `3.53×`), `5.73 µs` (1,024 taps, `4.34×`).
  - `UniformConvolver(RtFft NEON)`: 2,048 taps (`B = 64`) `1.61 µs` med / `1.72 µs` p99 (`0.13 %`); 16,383 taps (`B = 128`) `15.31 µs` med / `16.67 µs` p99 (`0.63 %`).
  - `Hybrid(H128/T128) Spread`, 16,383 taps: `p99 = 3.07–7.19 µs` (**1.08 %** of deadline).
- **ARM64 Cortex-A78 (`aarch64-linux-android`, BIG `cpu7`, `DEVICE_VERIFIED`):**
  - `Hybrid(H128/T128) Spread`, 16,383 taps: `p99 = 2.15–4.54 µs` (**0.68 %** of deadline).
  - `native_bench`: `rust-simd` beats `native Tier 1` at `N = 64, 256, 4096, 16384` (`189` vs `225`, `710` vs `778`, `13,982` vs `14,901`, `69,661` vs `79,846 ns`) and matches at `N = 1024` (`3,071` vs `3,066 ns`).
- **ESP32-C6 (`riscv32imac-unknown-none-elf`, `hardware/esp32c6` release ELF audit):**
  - Default `auto-q31`: `.text = 53,712 B`, `.rodata = 8,726 B`, **`.text + .rodata = 62,438 B`** (`<= 81,196 B` budget; 0 soft-float, 0 Q1.15).
  - Opt-in `manual-q15`: `.text = 27,534 B`, `.rodata = 4,652 B`, **`.text + .rodata = 32,186 B`** (`<= 81,196 B` budget; 0 soft-float, 0 Q31, 0 `rtconv_simd::auto::`).
