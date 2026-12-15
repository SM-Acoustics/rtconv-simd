// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cost model definition, validation, target selection, and plan evaluation.

use crate::dsp::fft::FftSize;
use crate::error::ConvError;
use crate::plan::spec::{NonUniformPlan, NonUniformStageKind};

/// Separable per-operation computational cost model (Wefers 2015, Eq. 6.12, 6.14, 6.43–6.45,
/// Ch. 7).
///
/// Every entry is indexed by `FftSize` level `0..9` corresponding to
/// `block_size = 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192` (`N = 64..=16384`).
/// Costs may be expressed in any consistent positive unit (arithmetic operations, CPU cycles, or
/// nanoseconds); only relative ratios affect the optimal partition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    /// Forward real-to-complex FFT cost `T_FFT(2 * B_k)` for one block of `B_k` samples.
    pub t_fft: [f64; 9],
    /// Inverse complex-to-real FFT cost `T_IFFT(2 * B_k)` for one block of `B_k` samples.
    pub t_ifft: [f64; 9],
    /// First-partition spectral multiply cost `T_CMUL(B_k + 1)` (Wefers Eq. 6.45).
    pub t_cmul: [f64; 9],
    /// Repeat-partition spectral multiply-accumulate cost `T_CMAC(B_k + 1)` (Wefers Eq. 6.44).
    pub t_cmac: [f64; 9],
    /// Overlap-add / delay-ring commit cost `T_ADD(B_k)` for one block of `B_k` samples.
    pub t_add: [f64; 9],
    /// Per-tap cost of the sample-wise direct FIR head (cost of `L_0` taps = `L_0 * t_direct_mac`).
    pub t_direct_mac: f64,
}

#[inline]
pub(super) const fn block_size_index(block_size: usize) -> Option<usize> {
    match block_size {
        32 => Some(0),
        64 => Some(1),
        128 => Some(2),
        256 => Some(3),
        512 => Some(4),
        1024 => Some(5),
        2048 => Some(6),
        4096 => Some(7),
        8192 => Some(8),
        _ => None,
    }
}

#[inline]
const fn fft_size_index(fft: FftSize) -> usize {
    match fft {
        FftSize::N64 => 0,
        FftSize::N128 => 1,
        FftSize::N256 => 2,
        FftSize::N512 => 3,
        FftSize::N1024 => 4,
        FftSize::N2048 => 5,
        FftSize::N4096 => 6,
        FftSize::N8192 => 7,
        FftSize::N16384 => 8,
    }
}

impl CostModel {
    /// Default compile-time `f32` cost model for the current compilation target.
    ///
    /// Uses the host-calibrated x86-64 AVX2 model when compiled with `avx2`, the host-calibrated
    /// x86-64 SSE2 model on baseline x86/x86-64, the silicon-calibrated AArch64 NEON model on
    /// `aarch64`, the ESP32-P4 scalar estimate on RISC-V/ARM targets, and [`Self::theoretical`]
    /// elsewhere.
    pub const fn for_target_f32() -> Self {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2"
        ))]
        {
            Self::x86_avx2_calibrated()
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2")
        ))]
        {
            Self::x86_sse2_calibrated()
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::aarch64_neon_calibrated()
        }
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64", target_arch = "arm"))]
        {
            Self::esp32_p4_f32_estimate()
        }
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "arm"
        )))]
        {
            Self::theoretical()
        }
    }

    /// Runtime-matched `f32` cost model for a detected [`crate::dsp::Backend`].
    ///
    /// On x86/x86-64 selects [`Self::x86_avx2_calibrated`] when AVX2 or AVX-512 is active and
    /// [`Self::x86_sse2_calibrated`] otherwise; falls back to [`Self::for_target_f32`] on other
    /// architectures.
    pub fn for_backend_f32(backend: crate::dsp::Backend) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            // On x86 a native width of 8 or more `f32` lanes is the AVX2 or AVX-512 tier.
            if crate::dsp::simd_kernels::native_f32_lanes(backend) >= 8 {
                return Self::x86_avx2_calibrated();
            }
            Self::x86_sse2_calibrated()
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = backend;
            Self::for_target_f32()
        }
    }

    /// Validates that every entry in the cost model is finite and non-negative, with strictly
    /// positive transform/CMAC/direct costs.
    pub fn validate(&self) -> Result<(), ConvError> {
        if !self.t_direct_mac.is_finite() || self.t_direct_mac <= 0.0 {
            return Err(ConvError::InvalidNonUniformConfig);
        }
        for k in 0..9 {
            let vals = [
                self.t_fft[k],
                self.t_ifft[k],
                self.t_cmul[k],
                self.t_cmac[k],
                self.t_add[k],
            ];
            for v in vals {
                if !v.is_finite() || v < 0.0 {
                    return Err(ConvError::InvalidNonUniformConfig);
                }
            }
            if self.t_fft[k] + self.t_ifft[k] + self.t_cmul[k] <= 0.0 {
                return Err(ConvError::InvalidNonUniformConfig);
            }
        }
        Ok(())
    }

    /// Forward RFFT cost for `size`.
    #[inline]
    pub const fn t_fft_for(&self, size: FftSize) -> f64 {
        self.t_fft[fft_size_index(size)]
    }

    /// Inverse IFFT cost for `size`.
    #[inline]
    pub const fn t_ifft_for(&self, size: FftSize) -> f64 {
        self.t_ifft[fft_size_index(size)]
    }

    /// First-partition CMUL cost for `size`.
    #[inline]
    pub const fn t_cmul_for(&self, size: FftSize) -> f64 {
        self.t_cmul[fft_size_index(size)]
    }

    /// Repeat-partition CMAC cost for `size`.
    #[inline]
    pub const fn t_cmac_for(&self, size: FftSize) -> f64 {
        self.t_cmac[fft_size_index(size)]
    }

    /// Block overlap-add cost for `size`.
    #[inline]
    pub const fn t_add_for(&self, size: FftSize) -> f64 {
        self.t_add[fft_size_index(size)]
    }

    /// Per-sample cost of opening a new FDL segment of length `block_size` with `P = 1` partition
    /// (Wefers Eq. 6.45): `(T_FFT(2B) + T_CMUL(B+1) + T_IFFT(2B) + T_ADD(B)) / B`.
    #[inline]
    pub const fn segment_open_cost_per_sample(&self, block_size: usize) -> Option<f64> {
        let Some(k) = block_size_index(block_size) else {
            return None;
        };
        Some((self.t_fft[k] + self.t_cmul[k] + self.t_ifft[k] + self.t_add[k]) / block_size as f64)
    }

    /// Per-sample cost of adding one additional FDL partition (`P -> P + 1`) to a segment of
    /// length `block_size` (Wefers Eq. 6.44): `T_CMAC(B+1) / B`.
    #[inline]
    pub const fn segment_repeat_cost_per_sample(&self, block_size: usize) -> Option<f64> {
        let Some(k) = block_size_index(block_size) else {
            return None;
        };
        Some(self.t_cmac[k] / block_size as f64)
    }

    /// Total per-sample cost of one FDL segment of `block_size` with `partitions` partitions
    /// (Wefers Eq. 5.6 + Eq. 6.12).
    #[inline]
    pub const fn segment_cost_per_sample(
        &self,
        block_size: usize,
        partitions: usize,
    ) -> Option<f64> {
        if partitions == 0 {
            return Some(0.0);
        }
        let Some(open) = self.segment_open_cost_per_sample(block_size) else {
            return None;
        };
        let Some(rep) = self.segment_repeat_cost_per_sample(block_size) else {
            return None;
        };
        Some(open + (partitions - 1) as f64 * rep)
    }

    /// Direct-form FIR cost per output sample for `ir_len` taps.
    #[inline]
    pub const fn direct_cost_per_sample(&self, ir_len: usize) -> f64 {
        ir_len as f64 * self.t_direct_mac
    }

    /// Zero-latency `HybridConvolver` cost per output sample (`head_len = tail_block_size = B`).
    #[inline]
    pub const fn hybrid_cost_per_sample(&self, ir_len: usize, block_size: usize) -> Option<f64> {
        if ir_len <= block_size {
            return Some(self.direct_cost_per_sample(ir_len));
        }
        let tail_parts = (ir_len - block_size).div_ceil(block_size);
        let Some(tail) = self.segment_cost_per_sample(block_size, tail_parts) else {
            return None;
        };
        Some(self.direct_cost_per_sample(block_size) + tail)
    }

    /// Evaluates the separable per-sample cost (Wefers Eq. 6.12 / 6.14) of any validated
    /// [`NonUniformPlan`].
    pub fn plan_cost_per_sample(&self, plan: &NonUniformPlan) -> Result<f64, ConvError> {
        let mut total = 0.0f64;
        for st in plan.stages() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    total += self.direct_cost_per_sample(st.ir_len);
                }
                NonUniformStageKind::Fdl => {
                    let c = self
                        .segment_cost_per_sample(st.block_size, st.num_partitions)
                        .ok_or(ConvError::UnsupportedFftSize {
                            fft_size: st.fft_size,
                        })?;
                    total += c;
                }
            }
        }
        Ok(total)
    }
}
