// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Operation-count bounds and admission-control budget verification for [`NonUniformPlan`].

use super::{BudgetVerdict, NonUniformBudget, NonUniformPlan, NonUniformStageKind};
use crate::dsp::fft::{FftEngine, FftSize};
use crate::error::ConvError;

/// Operation count model constants for one FDL stage of block size `B` (`N = 2 * B`):
/// - One `N`-point real transform is bounded by `5 * N * log2(N)`.
/// - One CMAC partition costs `4 * (B + 1)` real multiply-accumulate equivalents.
#[inline]
pub(crate) fn fdl_stage_op_weights(
    block_size: usize,
    rfft_steps: usize,
    ifft_steps: usize,
) -> Result<(usize, usize, usize), ConvError> {
    let overflow = ConvError::ArithmeticOverflow;
    let n = block_size.checked_mul(2).ok_or(overflow)?;
    let log2_n = n.trailing_zeros() as usize;
    let transform_ops = n
        .checked_mul(log2_n)
        .and_then(|v| v.checked_mul(5))
        .ok_or(overflow)?;
    let r = rfft_steps.max(1);
    let i = ifft_steps.max(1);
    let rfft_step_ops = transform_ops.div_ceil(r);
    let ifft_step_ops = transform_ops.div_ceil(i);
    let partition_ops = block_size
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or(overflow)?;
    Ok((rfft_step_ops, ifft_step_ops, partition_ops))
}

/// Exact, alignment-independent upper bound on real multiply-accumulate-equivalent operations
/// that one time-distributed FDL stage can execute inside ANY contiguous `host_block`-sample
/// callback under the periodic floor schedule `target(slot) = ((slot + 1) * U) / span`.
///
/// Proof of soundness (all `H >= 1`, `B >= 1`, `1 <= span <= B`, `U = R + P + I`):
/// - Write `H = q * B + rem` (`q = H / B`, `rem = H % B`).
/// - Every `B` consecutive samples execute exactly `U` units (`full_block_ops`).
/// - Over the remaining `rem` samples (whether inside one active window or straddling the tail
///   of block `k` and the head of block `k + 1`), the schedule executes at most
///   `u_rem = min(U, ceil(rem * U / span))` units because
///   `ceil(L_1 * U / span) + floor(L_2 * U / span) <= ceil((L_1 + L_2) * U / span)`.
/// - Assigning those `u_rem` units to the highest-cost unit types first (RFFT/IFFT steps before
///   CMAC partitions) produces an airtight upper bound on actual callback operations.
pub(crate) fn fdl_stage_worst_ops_for_steps(
    block_size: usize,
    num_partitions: usize,
    slack_samples: usize,
    host_block: usize,
    rfft_steps: usize,
    ifft_steps: usize,
) -> Result<usize, ConvError> {
    let overflow = ConvError::ArithmeticOverflow;
    let r = rfft_steps.max(1);
    let i = ifft_steps.max(1);
    let (rfft_step_ops, ifft_step_ops, partition_ops) = fdl_stage_op_weights(block_size, r, i)?;

    let total_units = r
        .checked_add(num_partitions)
        .and_then(|v| v.checked_add(i))
        .ok_or(overflow)?;
    let full_block_ops = r
        .checked_mul(rfft_step_ops)
        .and_then(|v| v.checked_add(i.checked_mul(ifft_step_ops)?))
        .and_then(|v| v.checked_add(num_partitions.checked_mul(partition_ops)?))
        .ok_or(overflow)?;

    let w_eff = slack_samples.min(block_size.saturating_sub(1));
    let span = w_eff.checked_add(1).ok_or(overflow)?;

    let full_periods = host_block / block_size;
    let rem = host_block % block_size;

    let rem_ops = if rem == 0 {
        0
    } else {
        let u_rem = rem
            .checked_mul(total_units)
            .ok_or(overflow)?
            .div_ceil(span)
            .min(total_units);
        let (hi_ops, hi_cnt, lo_ops, lo_cnt) = if rfft_step_ops >= ifft_step_ops {
            (rfft_step_ops, r, ifft_step_ops, i)
        } else {
            (ifft_step_ops, i, rfft_step_ops, r)
        };
        let take_hi = u_rem.min(hi_cnt);
        let after_hi = u_rem - take_hi;
        let take_lo = after_hi.min(lo_cnt);
        let take_cmac = after_hi - take_lo;
        take_hi
            .checked_mul(hi_ops)
            .and_then(|v| v.checked_add(take_lo.checked_mul(lo_ops)?))
            .and_then(|v| v.checked_add(take_cmac.checked_mul(partition_ops)?))
            .ok_or(overflow)?
    };

    full_periods
        .checked_mul(full_block_ops)
        .and_then(|v| v.checked_add(rem_ops))
        .ok_or(overflow)
}

/// Staged steps of one `N`-point Q1.31 / BFP-32 real transform of `rtfft::q31` (radix-4:
/// `floor(log2(N) / 2) + 1`), shared by the Q1.31 and Q1.15 engines.
///
/// Kept here so the plan bound does not depend on whether a fixed-point engine is compiled; a
/// compile-time check below pins it to `rtfft::q31::raw::q31_fft_steps` whenever one is.
#[inline]
pub(crate) const fn fixed_point_fft_steps(fft_size: usize) -> usize {
    (fft_size.trailing_zeros() as usize / 2) + 1
}

#[cfg(any(rtconv_q31, feature = "q15-fft"))]
const _: () = {
    let mut n = rtfft::q31::MIN_FFT_Q31_SIZE;
    while n <= rtfft::q31::MAX_FFT_Q31_SIZE {
        assert!(fixed_point_fft_steps(n) == rtfft::q31::raw::q31_fft_steps(n));
        n *= 2;
    }
};

/// Conservative time-distributed upper bound across both native staged engines: `f32`
/// (`RtFft`: `log2(B)` steps) and fixed point (`rtfft::q31`: [`fixed_point_fft_steps`] of
/// `2 * B`).
pub(super) fn fdl_stage_worst_ops(
    block_size: usize,
    num_partitions: usize,
    slack_samples: usize,
    host_block: usize,
) -> Result<usize, ConvError> {
    let f32_steps = block_size.trailing_zeros() as usize;
    let fixed_steps = fixed_point_fft_steps(block_size.saturating_mul(2));
    let ops_f32 = fdl_stage_worst_ops_for_steps(
        block_size,
        num_partitions,
        slack_samples,
        host_block,
        f32_steps,
        f32_steps,
    )?;
    let ops_fixed = fdl_stage_worst_ops_for_steps(
        block_size,
        num_partitions,
        slack_samples,
        host_block,
        fixed_steps,
        fixed_steps,
    )?;
    Ok(ops_f32.max(ops_fixed))
}

impl NonUniformPlan {
    /// Exact alignment-independent worst-case per-callback operation bound for a specific
    /// [`FftEngine`] (reflecting its actual [`FftEngine::forward_steps`] and
    /// [`FftEngine::inverse_steps`], including `1` for monolithic engines that keep the
    /// trait's default steps).
    pub fn estimated_worst_ops_for_backend<F: FftEngine>(
        &self,
        fft: &F,
    ) -> Result<usize, ConvError> {
        let mut worst_ops = 0usize;
        for st in self.stages() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    let ops = st
                        .ir_len
                        .checked_mul(self.host_block_max)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    worst_ops = worst_ops
                        .checked_add(ops)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                }
                NonUniformStageKind::Fdl => {
                    let fft_enum = FftSize::from_len(st.fft_size)?;
                    let r_steps = fft.forward_steps(fft_enum);
                    let i_steps = fft.inverse_steps(fft_enum);
                    let stage_ops = fdl_stage_worst_ops_for_steps(
                        st.block_size,
                        st.num_partitions,
                        st.slack_samples,
                        self.host_block_max,
                        r_steps,
                        i_steps,
                    )?;
                    worst_ops = worst_ops
                        .checked_add(stage_ops)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                }
            }
        }
        Ok(worst_ops)
    }

    fn check_budget_with_ops(
        &self,
        budget: NonUniformBudget,
        workspace_bytes: usize,
        worst_ops: usize,
    ) -> BudgetVerdict {
        if budget.safety_margin_percent > 90
            || budget.sample_rate_hz == 0
            || budget.max_frames_per_callback == 0
        {
            return BudgetVerdict::Exceeded;
        }
        if self.host_block_max > budget.max_frames_per_callback {
            return BudgetVerdict::Exceeded;
        }
        let mut checked_any = false;
        if budget.max_memory_bytes > 0 {
            checked_any = true;
            if workspace_bytes > budget.max_memory_bytes {
                return BudgetVerdict::Exceeded;
            }
        }
        if budget.max_ops_per_callback > 0 {
            checked_any = true;
            let usable = budget
                .max_ops_per_callback
                .saturating_mul(100 - budget.safety_margin_percent as usize)
                / 100;
            if worst_ops > usable {
                return BudgetVerdict::Exceeded;
            }
        }
        if checked_any {
            BudgetVerdict::WithinKnownBounds
        } else {
            BudgetVerdict::Unverified
        }
    }

    /// Evaluates this plan and a computed workspace size in bytes against a [`NonUniformBudget`].
    pub fn check_budget(&self, budget: NonUniformBudget, workspace_bytes: usize) -> BudgetVerdict {
        self.check_budget_with_ops(
            budget,
            workspace_bytes,
            self.estimated_worst_ops_per_callback,
        )
    }

    /// Evaluates this plan against a [`NonUniformBudget`] using the exact worst-case operation
    /// bound for `fft` (accounting for monolithic vs. time-distributed transform backends).
    pub fn check_budget_for_backend<F: FftEngine>(
        &self,
        budget: NonUniformBudget,
        workspace_bytes: usize,
        fft: &F,
    ) -> Result<BudgetVerdict, ConvError> {
        let worst_ops = self.estimated_worst_ops_for_backend(fft)?;
        Ok(self.check_budget_with_ops(budget, workspace_bytes, worst_ops))
    }
}
