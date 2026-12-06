// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Integrated Fixed-Point Q1.15/BFP Non-Uniform Partitioned Convolver (`Q15NonUniformConvolver`).
//!
//! Shares the exact representation-independent `Planning Plane` ([`NonUniformPlan`],
//! [`NonUniformBudget`]) and `Streaming Plane` ([`NonUniformScheduler`]) from `crate::plan`,
//! paired with the Q1.15/BFP `Numeric Plane` from `crate::dsp::fixed`.

mod layout;
mod process;

use crate::dsp::fixed::fft_q31::{Q31FftState, ZERO_SPECTRUM_EXP};
use crate::dsp::fixed::spectral::exp_to_word;
#[cfg(doc)]
use crate::plan::NonUniformBudget;
use crate::plan::{BudgetVerdict, MAX_NONUNIFORM_STAGES, NonUniformPlan, NonUniformScheduler};

/// Extra fractional bits carried by FDL stage outputs in the causal delay rings (`Q1.23` in
/// `i32`, stored as two `i16` words). All stage contributions and the direct head are summed
/// at this precision and rounded to Q1.15 exactly once per output sample (convergent RNE),
/// instead of rounding every stage separately (which costs ~`10*log10(stages)` dB of SNR).
const RING_FRAC_BITS: u32 = 8;

#[inline(always)]
fn ring_load(ws: &[i16], off: usize) -> i32 {
    ((ws[off] as i32) << 16) | (ws[off + 1] as u16 as i32)
}

#[inline(always)]
fn ring_store(ws: &mut [i16], off: usize, v: i32) {
    ws[off] = (v >> 16) as i16;
    ws[off + 1] = v as i16;
}

/// Explicit memory breakdown for [`Q15NonUniformConvolver`] in `i16` elements and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q15NonUniformMemoryRequirements {
    /// Time-domain state buffers (`i16`: direct FIR history + coefficients, plus the single
    /// shared Q1.15 real input history ring for all FDL stages).
    pub state_i16: usize,
    /// Frequency-domain BFP spectra, exponents, and per-stage `i64` accumulators (`i16`;
    /// each stage's `8 * (B_s + 1) = 4 * N_s + 8` accumulator words also host the in-place
    /// staged 32-bit-mantissa FFT (`2 * N_s + 4` words) and IFFT (`4 * N_s + 4` words)).
    pub spectral_i16: usize,
    /// Per-stage power-of-two causal output delay rings (`4 * B_s` `i16` words per FDL stage;
    /// `2 * B_s` samples in `Q1.23` stored as two `i16` words each).
    pub delay_i16: usize,
    /// Shared overlap-save time window of the largest FDL stage (`max N_s` `i16` words).
    pub scratch_i16: usize,
    /// Total required `&mut [i16]` elements.
    pub total_i16: usize,
    /// Total required workspace size in bytes (`total_i16 * 2`).
    pub total_bytes: usize,
    /// Size in bytes of the [`Q15NonUniformConvolver`] value itself.
    /// Per-stage `i64` spectral accumulators and FFT scratch live in the caller workspace, so
    /// the instance holds only stage metadata and scheduler state; it is still included in
    /// budget admission checks.
    pub instance_bytes: usize,
}

/// Runtime capabilities for [`Q15NonUniformConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q15NonUniformCapabilities {
    /// Number of active NUPC stages.
    pub stage_count: usize,
    /// Maximum configured impulse response length.
    pub max_ir_len: usize,
    /// Active impulse response length.
    pub active_ir_len: usize,
    /// Algorithmic latency in samples (always `0`).
    pub latency_samples: usize,
    /// Admission-control budget verdict.
    pub budget_verdict: BudgetVerdict,
}

#[derive(Clone, Copy, Debug, Default)]
struct FixedStageLayout {
    kind: u8,
    direct_coeffs_off: usize,
    direct_hist_off: usize,
    direct_len: usize,
    direct_active_len: usize,
    direct_head: usize,
    ir_re_off: usize,
    ir_im_off: usize,
    fdl_re_off: usize,
    fdl_im_off: usize,
    ir_exp_off: usize,
    fdl_exp_off: usize,
    acc_re_off: usize,
    acc_im_off: usize,
    delay_ring_off: usize,
    delay_ring_len: usize,
    delay_ring_mask: usize,
    defer_samples: usize,
    fft_steps: usize,
    fdl_head: usize,
    block_size: usize,
    fft_size: usize,
    bins: usize,
    num_partitions: usize,
    active_partitions: usize,
}

/// Zero-latency, caller-allocated Fixed-Point Q1.15/BFP Non-Uniform Partitioned Convolver.
///
/// Supports FDL stage FFT sizes `N64` through `N2048` (`block_size` `32..=1024`) with
/// time-distributed BFP FFT/CMAC/IFFT execution and power-of-two `2 * B_s` Q1.23 output rings.
/// Plans with larger FDL FFT stages return [`crate::error::ConvError::UnsupportedFftSize`].
pub struct Q15NonUniformConvolver<'a> {
    plan: NonUniformPlan,
    shared_in_off: usize,
    shared_in_len: usize,
    shared_in_write_pos: usize,
    stages: [FixedStageLayout; MAX_NONUNIFORM_STAGES],
    stage_count: usize,
    scheduler: NonUniformScheduler,
    workspace: &'a mut [i16],
    acc_max_exp: [i32; MAX_NONUNIFORM_STAGES],
    rfft_state: [Q31FftState; MAX_NONUNIFORM_STAGES],
    ifft_state: [Q31FftState; MAX_NONUNIFORM_STAGES],
    time_scratch_off: usize,
    active_ir_len: usize,
    saturation_count: u64,
    budget_verdict: BudgetVerdict,
}

impl<'a> Q15NonUniformConvolver<'a> {
    /// Deterministically resets all delay lines, FDL rings, shared input history, scheduler
    /// cursors, and saturation counter.
    pub fn reset(&mut self) {
        if self.shared_in_len > 0 {
            self.workspace[self.shared_in_off..self.shared_in_off + self.shared_in_len].fill(0);
            self.shared_in_write_pos = 0;
        }
        for idx in 0..self.stage_count {
            let st = &mut self.stages[idx];
            if st.kind == 0 {
                self.workspace[st.direct_hist_off..st.direct_hist_off + st.direct_len].fill(0);
                st.direct_head = 0;
            } else {
                let part_bins = st.num_partitions * st.bins;
                self.workspace[st.fdl_re_off..st.fdl_re_off + part_bins].fill(0);
                self.workspace[st.fdl_im_off..st.fdl_im_off + part_bins].fill(0);
                self.workspace[st.fdl_exp_off..st.fdl_exp_off + st.num_partitions]
                    .fill(exp_to_word(ZERO_SPECTRUM_EXP));
                self.workspace[st.acc_re_off..st.acc_re_off + 4 * st.bins].fill(0);
                self.workspace[st.acc_im_off..st.acc_im_off + 4 * st.bins].fill(0);
                self.workspace[st.delay_ring_off..st.delay_ring_off + 2 * st.delay_ring_len]
                    .fill(0);
                st.fdl_head = 0;
            }
            self.acc_max_exp[idx] = i32::MIN;
            self.rfft_state[idx] = Q31FftState::new();
            self.ifft_state[idx] = Q31FftState::new();
        }
        self.scheduler.reset(&self.plan);
        self.saturation_count = 0;
    }

    /// Algorithmic latency in samples (always `0`).
    #[inline]
    pub const fn latency_samples(&self) -> usize {
        0
    }

    /// Total scheduler deadline misses (always `0` for valid causal plans).
    #[inline]
    pub fn deadline_misses(&self) -> u64 {
        self.scheduler.total_deadline_misses()
    }

    /// Cumulative saturation events observed since `prepare()` or `reset()`.
    #[inline]
    pub const fn saturation_count(&self) -> u64 {
        self.saturation_count
    }

    /// Runtime capabilities metadata.
    #[inline]
    pub const fn capabilities(&self) -> Q15NonUniformCapabilities {
        Q15NonUniformCapabilities {
            stage_count: self.stage_count,
            max_ir_len: self.plan.max_ir_len(),
            active_ir_len: self.active_ir_len,
            latency_samples: 0,
            budget_verdict: self.budget_verdict,
        }
    }
}
