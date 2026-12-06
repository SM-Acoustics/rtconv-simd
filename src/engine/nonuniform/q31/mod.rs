// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Integrated Q1.31 Non-Uniform Partitioned Convolver (`Q31NonUniformConvolver`) for
//! 24/32-bit audio on FPU-less MCUs.
//!
//! Shares the representation-independent planning plane ([`NonUniformPlan`],
//! [`NonUniformBudget`], `NonUniformPlan::optimize`) and streaming plane
//! ([`NonUniformScheduler`]: time-distributed transform steps, CMAC slices, clearance deferral,
//! zero algorithmic latency) with the `f32` and Q1.15 engines, paired with a Q1.31 numeric
//! plane:
//! - the direct head multiplies Q1.31 samples by Q1.31 taps exactly in `i64` (product
//!   pre-shift only when `‖h_head‖₁ >= 2`, as in `crate::engine::direct::q31`);
//! - FDL stages transform with the 32-bit-mantissa BFP real FFT core (`crate::dsp::fixed::fft_q31`)
//!   and keep the spectra as `i32` mantissas with one exponent per partition, bounded
//!   (`|mant| <= 2^b`, `b = min(27, ⌊(62 − bitlen(P))/2⌋)`) so the aligned products of all `P`
//!   partitions accumulate in `i64` without overflow;
//! - stage outputs land in power-of-two `2·B_s` delay rings as `i64` with 47 fractional bits;
//!   head and rings are summed and rounded to Q1.31 **once** per sample (round to nearest
//!   even, symmetric saturation to `±(2^31 − 1)`).
//!
//! All buffers live in one caller-owned `&mut [i32]` workspace; the value itself holds only
//! stage metadata and scheduler state.

mod layout;
mod process;

use crate::dsp::fixed::fft_q31::{Q31FftState, ZERO_SPECTRUM_EXP};
#[cfg(doc)]
use crate::plan::NonUniformBudget;
use crate::plan::{BudgetVerdict, MAX_NONUNIFORM_STAGES, NonUniformPlan, NonUniformScheduler};

/// Fractional bits of the `i64` stage-output rings (`Q16.47`): 16 bits below the Q1.31 LSB so
/// head and stages are rounded to the output grid exactly once.
const RING_FRAC_BITS: u32 = 47;

#[inline(always)]
fn ring_load(ws: &[i32], off: usize) -> i64 {
    ((ws[off] as i64) << 32) | (ws[off + 1] as u32 as i64)
}

#[inline(always)]
fn ring_store(ws: &mut [i32], off: usize, v: i64) {
    ws[off] = (v >> 32) as i32;
    ws[off + 1] = v as i32;
}

/// Explicit memory breakdown for [`Q31NonUniformConvolver`] in `i32` words and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q31NonUniformMemoryRequirements {
    /// Time-domain state (direct-head coefficients + history, plus the single shared Q1.31
    /// input ring of all FDL stages).
    pub state_i32: usize,
    /// `i32` BFP spectra, exponents and per-stage `i64` accumulators (`4 * (B_s + 1)` words per
    /// stage, which also host the in-place staged FFT (`N_s + 2`) and IFFT (`2 * N_s + 2`)).
    pub spectral_i32: usize,
    /// Power-of-two causal output delay rings (`2 * B_s` `i64` samples = `4 * B_s` words per
    /// FDL stage).
    pub delay_i32: usize,
    /// Shared overlap-save time window of the largest FDL stage (`max N_s` words).
    pub scratch_i32: usize,
    /// Total required `&mut [i32]` words.
    pub total_i32: usize,
    /// Total workspace bytes (`total_i32 * 4`).
    pub total_bytes: usize,
    /// Size in bytes of the [`Q31NonUniformConvolver`] value itself (included in budget
    /// admission checks).
    pub instance_bytes: usize,
}

/// Runtime capabilities for [`Q31NonUniformConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q31NonUniformCapabilities {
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
struct Q31StageLayout {
    kind: u8,
    direct_coeffs_off: usize,
    direct_hist_off: usize,
    direct_len: usize,
    direct_active_len: usize,
    direct_head: usize,
    direct_shift: u32,
    ir_re_off: usize,
    ir_im_off: usize,
    fdl_re_off: usize,
    fdl_im_off: usize,
    ir_exp_off: usize,
    fdl_exp_off: usize,
    acc_off: usize,
    delay_ring_off: usize,
    delay_ring_len: usize,
    delay_ring_mask: usize,
    defer_samples: usize,
    fft_steps: usize,
    fdl_head: usize,
    block_size: usize,
    fft_size: usize,
    bins: usize,
    bits: u32,
    num_partitions: usize,
    active_partitions: usize,
}

/// Zero-latency, caller-allocated Q1.31 non-uniform partitioned convolver.
///
/// FDL stage FFT sizes `N64` through `N2048` (`block_size` `32..=1024`); plans with larger
/// stages return [`crate::error::ConvError::UnsupportedFftSize`].
pub struct Q31NonUniformConvolver<'a> {
    plan: NonUniformPlan,
    shared_in_off: usize,
    shared_in_len: usize,
    shared_in_write_pos: usize,
    stages: [Q31StageLayout; MAX_NONUNIFORM_STAGES],
    stage_count: usize,
    scheduler: NonUniformScheduler,
    workspace: &'a mut [i32],
    acc_max_exp: [i32; MAX_NONUNIFORM_STAGES],
    rfft_state: [Q31FftState; MAX_NONUNIFORM_STAGES],
    ifft_state: [Q31FftState; MAX_NONUNIFORM_STAGES],
    time_scratch_off: usize,
    active_ir_len: usize,
    saturation_count: u64,
    budget_verdict: BudgetVerdict,
}

impl<'a> Q31NonUniformConvolver<'a> {
    /// Clears every delay line, FDL ring, the shared input history, scheduler cursors and the
    /// saturation counter, keeping the filter.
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
                self.workspace[st.fdl_re_off..st.fdl_re_off + 2 * part_bins].fill(0);
                self.workspace[st.fdl_exp_off..st.fdl_exp_off + st.num_partitions]
                    .fill(ZERO_SPECTRUM_EXP);
                self.workspace[st.acc_off..st.acc_off + 4 * st.bins].fill(0);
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

    /// Output samples clipped by saturation since `prepare` or [`Self::reset`].
    #[inline]
    pub const fn saturation_count(&self) -> u64 {
        self.saturation_count
    }

    /// Runtime capabilities metadata.
    #[inline]
    pub const fn capabilities(&self) -> Q31NonUniformCapabilities {
        Q31NonUniformCapabilities {
            stage_count: self.stage_count,
            max_ir_len: self.plan.max_ir_len(),
            active_ir_len: self.active_ir_len,
            latency_samples: 0,
            budget_verdict: self.budget_verdict,
        }
    }
}
