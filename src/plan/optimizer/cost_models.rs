// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Hardware-calibrated, theoretical, and MCU-estimated [`CostModel`] constructors.

use super::{CostModel, OPTIMIZER_BLOCK_SIZES};

impl CostModel {
    /// Theoretical arithmetic operation counts (Wefers 2015, Table 7.2):
    /// `T_FFT(N) = T_IFFT(N) = 1.68 * N * log2(N)`, `T_CMUL = 6 * bins`, `T_CMAC = 8 * bins`,
    /// `T_ADD = 1 * B`, `t_direct_mac = 2.0` (1 real multiply + 1 real add per tap).
    pub const fn theoretical() -> Self {
        let mut t_fft = [0.0; 9];
        let mut t_ifft = [0.0; 9];
        let mut t_cmul = [0.0; 9];
        let mut t_cmac = [0.0; 9];
        let mut t_add = [0.0; 9];
        let mut k = 0;
        while k < 9 {
            let b = OPTIMIZER_BLOCK_SIZES[k];
            let n = 2 * b;
            let log2_n = (k + 6) as f64;
            let bins = (b + 1) as f64;
            let fft = 1.68 * (n as f64) * log2_n;
            t_fft[k] = fft;
            t_ifft[k] = fft;
            t_cmul[k] = 6.0 * bins;
            t_cmac[k] = 8.0 * bins;
            t_add[k] = b as f64;
            k += 1;
        }
        Self {
            t_fft,
            t_ifft,
            t_cmul,
            t_cmac,
            t_add,
            t_direct_mac: 2.0,
        }
    }

    /// Host-calibrated `x86-64` SSE2 cost model in **nanoseconds** (`HOST_ONLY`, post-PR #55/#61).
    ///
    /// Calibrated from `benches/fft_backends_bench.rs` and `docs/measurements/auto_selection_ryzen2300u_sse2_v2.csv`
    /// on AMD Ryzen 3 PRO 2300U (WSL2, pinned `cpu3`, `SimdFft(SSE2)` Stockham Radix-4/8,
    /// `rustc 1.99.1`, `opt-level = 3`, `lto = "thin"`).
    /// Because `rtconv-simd` zeroes the spectral accumulator and runs `cmac_simd` for all `P`
    /// partitions, `t_cmul == t_cmac`.
    pub const fn x86_sse2_calibrated() -> Self {
        let t_cmac = [
            25.0, 30.7, 54.3, 101.4, 205.5, 394.5, 819.1, 1_618.1, 4_209.0,
        ];
        Self {
            t_fft: [
                129.0, 185.7, 321.8, 677.2, 1_278.6, 2_820.4, 8_976.5, 27_240.5, 42_760.0,
            ],
            t_ifft: [
                91.8, 270.8, 319.7, 668.7, 1_274.9, 2_880.2, 5_931.0, 17_953.5, 53_885.5,
            ],
            t_cmul: t_cmac,
            t_cmac,
            t_add: [
                274.8, 318.5, 364.9, 734.0, 1_118.0, 862.0, 1_374.0, 2_398.0, 4_446.0,
            ],
            t_direct_mac: 0.1449,
        }
    }

    /// Host-calibrated `x86-64` AVX2+FMA cost model in **nanoseconds** (`HOST_ONLY`, post-PR #55/#61).
    ///
    /// Calibrated from `benches/fft_backends_bench.rs` and `docs/measurements/auto_selection_ryzen2300u_avx2.csv`
    /// on AMD Ryzen 3 PRO 2300U (WSL2, pinned `cpu3`, `SimdFft(AVX2)` Stockham Radix-4/8,
    /// `rustc 1.99.1`).
    pub const fn x86_avx2_calibrated() -> Self {
        let t_cmac = [
            27.8, 31.7, 50.8, 88.8, 169.1, 325.6, 896.0, 1_730.2, 2_857.2,
        ];
        Self {
            t_fft: [
                84.2, 174.1, 356.8, 614.3, 1_122.0, 2_518.9, 5_542.5, 18_278.5, 37_784.5,
            ],
            t_ifft: [
                107.1, 165.6, 314.2, 604.2, 1_178.8, 2_599.8, 7_607.5, 13_720.5, 39_460.5,
            ],
            t_cmul: t_cmac,
            t_cmac,
            t_add: [
                274.1, 446.0, 391.4, 270.7, 1_118.0, 862.0, 1_374.0, 2_398.0, 4_446.0,
            ],
            t_direct_mac: 0.1150,
        }
    }

    /// Silicon-calibrated `AArch64` NEON cost model in **nanoseconds** (`DEVICE_VERIFIED`, post-PR #55/#61).
    ///
    /// Calibrated from `benches/fft_backends_bench.rs` and `docs/measurements/auto_selection_moto_g53_neon.csv`
    /// on Motorola Moto G53 5G (`SM4350-AC`, Cortex-A76 BIG `cpu7`, `schedutil` untouched,
    /// `SimdFft(NEON)` Stockham Radix-4/8 + FMLS CMAC, `rustc 1.99.1`). Captures the
    /// L1/L2 working-set step in `cmac_simd` between `bins = 2049` and `bins = 4097`.
    pub const fn aarch64_neon_calibrated() -> Self {
        let t_cmac = [
            23.6, 37.4, 64.3, 118.0, 227.9, 442.8, 944.0, 4_056.0, 9_010.4,
        ];
        Self {
            t_fft: [
                144.9, 286.5, 529.0, 1_142.6, 2_291.6, 5_097.6, 10_521.0, 24_140.5, 54_974.0,
            ],
            t_ifft: [
                126.9, 268.5, 491.6, 1_124.7, 2_207.0, 5_026.1, 10_416.5, 23_828.0, 51_041.5,
            ],
            t_cmul: t_cmac,
            t_cmac,
            t_add: [
                196.0, 221.4, 72.7, 16.0, 574.4, 862.0, 1_374.0, 2_398.0, 4_446.0,
            ],
            t_direct_mac: 0.1591,
        }
    }

    /// Wefers (2015) test-system cost model in **CPU cycles** (Intel Core2 Quad Q6600 @ 2.405 GHz,
    /// Intel IPP 7.0 + FFTW 3.3.3; Ch. 7 Table 7.2 & Appendix A.2).
    ///
    /// Intended for reproducing Wefers §6.5.3, §6.12 (`88,200` taps at `B = 128`), and Appendix A.2
    /// optimal partitions. Per-segment open/repeat costs match A.2.1–A.2.5 within `0.15` cycles/sample
    /// **by construction**: the per-sample constants are taken from the A.2 rows, so agreement with A.2
    /// is not an independent validation (the tests that compare with A.2 check the optimizer, not the
    /// constants; an independent check would build the model from Table 7.2 only).
    pub const fn wefers_2015_test_system() -> Self {
        let open_per_sample = [
            54.0,  // B=32 (N=64, extrapolated from Table 7.4)
            47.5,  // B=64 (N=128, extrapolated from Table 7.4)
            43.00, // B=128 (A.2.1 row 128)
            40.00, // B=256 (A.2.2 row 256)
            40.90, // B=512 (A.2.3 row 512)
            43.00, // B=1024 (A.2.1/A.2.5)
            50.20, // B=2048 (A.2.1/A.2.5, L1->L2 boundary)
            54.90, // B=4096 (A.2.2/A.2.5)
            54.90, // B=8192 (A.2.1/A.2.5)
        ];
        let step_per_sample = [
            3.10,  // B=32
            2.95,  // B=64
            2.863, // B=128
            2.686, // B=256
            2.620, // B=512
            2.563, // B=1024
            3.360, // B=2048 (Table 7.2 cache jump)
            3.389, // B=4096
            3.390, // B=8192
        ];
        let mut t_fft = [0.0; 9];
        let mut t_ifft = [0.0; 9];
        let mut t_cmul = [0.0; 9];
        let mut t_cmac = [0.0; 9];
        let mut t_add = [0.0; 9];
        let mut k = 0;
        while k < 9 {
            let b = OPTIMIZER_BLOCK_SIZES[k] as f64;
            let add = (if k <= 5 { 0.69 } else { 1.17 }) * b;
            let cmul = (if k <= 5 { 2.16 } else { 2.82 }) * (b + 1.0);
            let cmac = step_per_sample[k] * b;
            let open_total = open_per_sample[k] * b;
            let transforms = open_total - cmul - add;
            t_fft[k] = 0.5 * transforms;
            t_ifft[k] = 0.5 * transforms;
            t_cmul[k] = cmul;
            t_cmac[k] = cmac;
            t_add[k] = add;
            k += 1;
        }
        Self {
            t_fft,
            t_ifft,
            t_cmul,
            t_cmac,
            t_add,
            t_direct_mac: 1.17,
        }
    }

    /// **ESTIMATE ONLY (`INFERRED`, `DEVICE_VERIFIED = NO`)**: heuristic scalar `f32` cycle model
    /// for ESP32-P4 (`riscv32imafc-unknown-none-elf`, hardware FPU without vector SIMD).
    ///
    /// Replace with measured on-device `mcycle` timings once Issue #24 runs on physical hardware.
    pub const fn esp32_p4_f32_estimate() -> Self {
        let mut t_fft = [0.0; 9];
        let mut t_ifft = [0.0; 9];
        let mut t_cmul = [0.0; 9];
        let mut t_cmac = [0.0; 9];
        let mut t_add = [0.0; 9];
        let mut k = 0;
        while k < 9 {
            let b = OPTIMIZER_BLOCK_SIZES[k];
            let n = 2 * b;
            let log2_n = (k + 6) as f64;
            let bins = (b + 1) as f64;
            let fft = 5.5 * (n as f64) * log2_n;
            t_fft[k] = fft;
            t_ifft[k] = fft;
            t_cmul[k] = 14.0 * bins;
            t_cmac[k] = 14.0 * bins;
            t_add[k] = 2.0 * (b as f64);
            k += 1;
        }
        Self {
            t_fft,
            t_ifft,
            t_cmul,
            t_cmac,
            t_add,
            t_direct_mac: 3.0,
        }
    }

    /// **ESTIMATE ONLY (`INFERRED`, `DEVICE_VERIFIED = NO`)**: heuristic integer Q1.15/BFP cycle
    /// model for ESP32-C6 (`riscv32imac-unknown-none-elf`, FPU-less).
    ///
    /// Captures the higher integer BFP per-stage scaling and `i64` workspace-packed CMAC cost.
    /// When optimizing for `Q15NonUniformConvolver`, pass `max_block_size = 1024` (`N2048`).
    /// Replace with measured on-device `mcycle` timings once Issue #24 runs on physical hardware.
    pub const fn esp32_c6_q31_estimate() -> Self {
        let mut t_fft = [0.0; 9];
        let mut t_ifft = [0.0; 9];
        let mut t_cmul = [0.0; 9];
        let mut t_cmac = [0.0; 9];
        let mut t_add = [0.0; 9];
        let mut k = 0;
        while k < 9 {
            let b = OPTIMIZER_BLOCK_SIZES[k];
            let n = 2 * b;
            let log2_n = (k + 6) as f64;
            let bins = (b + 1) as f64;
            let fft = 18.0 * (n as f64) * log2_n;
            t_fft[k] = fft;
            t_ifft[k] = fft;
            t_cmul[k] = 28.0 * bins;
            t_cmac[k] = 28.0 * bins;
            t_add[k] = 3.0 * (b as f64);
            k += 1;
        }
        Self {
            t_fft,
            t_ifft,
            t_cmul,
            t_cmac,
            t_add,
            t_direct_mac: 6.0,
        }
    }
}
