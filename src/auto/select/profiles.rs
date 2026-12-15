// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Hardware-calibrated and silicon-verified target [`SelectionProfile`] constants.

use super::{COST_SCALE, EngineCosts, KernelCosts, Provenance, SelectionProfile};
use crate::plan::CostModel;

const X86_SSE2_P_SCALE: [u64; 14] = [
    2200, 2200, 1680, 1470, 1240, 1120, 1070, 1120, 1190, 1390, 1390, 1390, 1390, 1390,
];
const X86_SSE2_B_SCALE: [u64; 9] = [560, 900, 1080, 1310, 1410, 1920, 1000, 1000, 1000];

const X86_AVX2_P_SCALE: [u64; 14] = [
    1800, 1650, 1440, 1020, 990, 900, 860, 900, 980, 1060, 1060, 1060, 1060, 1060,
];
const X86_AVX2_B_SCALE: [u64; 9] = [480, 830, 1110, 1400, 1610, 2500, 1000, 1000, 1000];

const AARCH64_NEON_P_SCALE: [u64; 14] = [
    2270, 2270, 2270, 1650, 1390, 1510, 1750, 2210, 2270, 2270, 2270, 2270, 2270, 2270,
];
const AARCH64_NEON_B_SCALE: [u64; 9] = [510, 730, 1100, 1470, 1660, 2420, 1000, 1000, 1000];

const ESP32_P4_P_SCALE: [u64; 14] = [
    1400, 1400, 1330, 1060, 960, 930, 950, 1020, 1000, 1000, 1000, 1000, 1000, 1000,
];
const ESP32_C6_P_SCALE: [u64; 14] = [
    1360, 1170, 1070, 1010, 930, 760, 700, 650, 650, 650, 650, 650, 650, 650,
];

const fn esp32_c6_q31_kernels() -> KernelCosts {
    const FIXED: [u64; 9] = [
        37_734, 81_251, 176_154, 393_742, 866_000, 1_890_000, 4_100_000, 8_800_000, 18_800_000,
    ];
    const PER_PARTITION: [u64; 9] = [
        3_902, 7_705, 15_050, 26_742, 52_000, 104_000, 208_000, 416_000, 832_000,
    ];
    let mut fft = [0u64; 9];
    let mut cmac = [0u64; 9];
    let mut k = 0;
    while k < 9 {
        fft[k] = FIXED[k] * COST_SCALE / 2;
        cmac[k] = PER_PARTITION[k] * COST_SCALE;
        k += 1;
    }
    KernelCosts {
        fft,
        ifft: fft,
        cmul: cmac,
        cmac,
        add: [0; 9],
        direct_mac: 97_500,
    }
}

const P4_FIXED: [f64; 9] = [
    8_262.1,
    20_015.3,
    42_821.6,
    93_899.1,
    192_085.9,
    423_000.0,
    931_000.0,
    2_048_000.0,
    4_506_000.0,
];
const P4_PER_PARTITION: [f64; 9] = [
    657.0, 1_323.4, 2_581.4, 5_435.1, 11_024.2, 22_000.0, 44_000.0, 88_000.0, 176_000.0,
];
const P4_DIRECT_MAC: f64 = 4.5224;

const fn esp32_p4_cost_model() -> CostModel {
    let mut half = [0.0f64; 9];
    let mut k = 0;
    while k < 9 {
        half[k] = P4_FIXED[k] / 2.0;
        k += 1;
    }
    CostModel {
        t_fft: half,
        t_ifft: half,
        t_cmul: P4_PER_PARTITION,
        t_cmac: P4_PER_PARTITION,
        t_add: [0.0; 9],
        t_direct_mac: P4_DIRECT_MAC,
    }
}

impl SelectionProfile {
    /// x86-64 with SSE2.
    pub const X86_SSE2: Self = Self {
        name: "x86-64 SSE2",
        provenance: Provenance::HostOnly,
        kernels: KernelCosts::from_model(&CostModel::x86_sse2_calibrated()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 130_319,
            w_direct: 1650,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 1_138_699,
            nupc_scale: 1000,
            w_hybrid: 1850,
            b_scale: X86_SSE2_B_SCALE,
            w_nupc: [2600, 3100],
            p_scale: X86_SSE2_P_SCALE,
            nupc_min_taps: [98_304, 65_536],
            nupc_last_block: 4096,
        },
    };

    /// x86-64 with AVX2 and FMA.
    pub const X86_AVX2: Self = Self {
        name: "x86-64 AVX2",
        provenance: Provenance::HostOnly,
        kernels: KernelCosts::from_model(&CostModel::x86_avx2_calibrated()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 167_738,
            w_direct: 1650,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 1_235_361,
            nupc_scale: 1000,
            w_hybrid: 1750,
            b_scale: X86_AVX2_B_SCALE,
            w_nupc: [2500, 2900],
            p_scale: X86_AVX2_P_SCALE,
            nupc_min_taps: [131_072, 65_536],
            nupc_last_block: 4096,
        },
    };

    /// AArch64 with NEON (`DEVICE_VERIFIED`, Moto G53 5G).
    pub const AARCH64_NEON: Self = Self {
        name: "AArch64 NEON",
        provenance: Provenance::DeviceVerified,
        kernels: KernelCosts::from_model(&CostModel::aarch64_neon_calibrated()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 134_759,
            w_direct: 1100,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 1_323_813,
            nupc_scale: 1000,
            w_hybrid: 1100,
            b_scale: AARCH64_NEON_B_SCALE,
            w_nupc: [1300, 2900],
            p_scale: AARCH64_NEON_P_SCALE,
            nupc_min_taps: [98_304, 65_536],
            nupc_last_block: 4096,
        },
    };

    /// Targets with an FPU for which nothing was measured.
    pub const GENERIC_F32: Self = Self {
        name: "generic f32 (estimate)",
        provenance: Provenance::Estimate,
        kernels: KernelCosts::from_model(&CostModel::esp32_p4_f32_estimate()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 0,
            w_direct: 1000,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 0,
            nupc_scale: 1000,
            w_hybrid: 1000,
            b_scale: [1000; 9],
            w_nupc: [1600, 3400],
            p_scale: [1000; 14],
            nupc_min_taps: [49_152, 24_576],
            nupc_last_block: 4096,
        },
    };

    /// ESP32-C6 (`riscv32imac`, 160 MHz, no FPU), Q1.31.
    ///
    /// The transform costs (`FIXED`) were measured with the 0.1 in-crate radix-2 Q1.31 FFT. Since
    /// 0.2 the engines run the radix-4 `rtfft::q31` (26–32 % fewer complex multiplications and
    /// 16–36 % lower latency on the three hosts `rtfft` measured, not yet measured on the C6), so
    /// these constants probably over-estimate the transform cost until the device sweep is
    /// repeated.
    pub const ESP32_C6_Q31: Self = Self {
        name: "ESP32-C6 Q1.31",
        provenance: Provenance::DeviceVerified,
        kernels: esp32_c6_q31_kernels(),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 1_380_000,
            w_direct: 1000,
            hybrid_call: 2_000_000,
            nupc_call: 0,
            nupc_sample: 17_500_000,
            nupc_scale: 1000,
            w_hybrid: 1000,
            b_scale: [1000; 9],
            w_nupc: [1300, 1500],
            p_scale: ESP32_C6_P_SCALE,
            nupc_min_taps: [2048, 4096],
            nupc_last_block: 1024,
        },
    };

    /// ESP32-P4 (`riscv32imafc`, scalar `f32`, 360 MHz rev v1.3).
    pub const ESP32_P4_F32: Self = Self {
        name: "ESP32-P4 f32",
        provenance: Provenance::DeviceVerified,
        kernels: KernelCosts::from_model(&esp32_p4_cost_model()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 1_637_454,
            w_direct: 1030,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 7_130_906,
            nupc_scale: 1000,
            w_hybrid: 1050,
            b_scale: [1000; 9],
            w_nupc: [1450, 1500],
            p_scale: ESP32_P4_P_SCALE,
            nupc_min_taps: [16_384, 12_288],
            nupc_last_block: 4096,
        },
    };

    /// Profile of the compilation target for the `f32` domain.
    pub const fn for_target_f32() -> Self {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2"
        ))]
        {
            Self::X86_AVX2
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2")
        ))]
        {
            Self::X86_SSE2
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::AARCH64_NEON
        }
        #[cfg(target_arch = "riscv32")]
        {
            Self::ESP32_P4_F32
        }
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv32"
        )))]
        {
            Self::GENERIC_F32
        }
    }

    /// Profile of the compilation target for the Q1.31 domain.
    pub const fn for_target_q31() -> Self {
        Self::ESP32_C6_Q31
    }
}

#[cfg(not(rtconv_no_fpu))]
pub(crate) fn planner_model_f32() -> CostModel {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2"
    ))]
    {
        CostModel::x86_avx2_calibrated()
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "avx2")
    ))]
    {
        CostModel::x86_sse2_calibrated()
    }
    #[cfg(target_arch = "aarch64")]
    {
        CostModel::aarch64_neon_calibrated()
    }
    #[cfg(target_arch = "riscv32")]
    {
        esp32_p4_cost_model()
    }
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv32"
    )))]
    {
        CostModel::esp32_p4_f32_estimate()
    }
}
