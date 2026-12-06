// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cost-model NUPC partition optimizer (García 2002 / Wefers 2015 DAG + Viterbi DP).
//!
//! Solves the separable minimum-cost non-uniform partitioning problem (Wefers 2015, §6.4–§6.5,
//! Eq. 6.12, 6.14, 6.40–6.46) in `#![no_std]` with **zero heap allocation**, operating
//! strictly inside caller-supplied scratch memory during Class B (`prepare`) setup.
//!
//! ## Formal Derivation of Sample-Time Clearance Offset `c = 1`
//!
//! In `rtconv-simd`, [`crate::plan::NonUniformScheduler`] executes sample-by-sample with zero
//! algorithmic latency and at most **one block in flight per FDL stage**. For an FDL stage `s`
//! with starting tap offset `D_s = ir_offset >= B_s`, block size `B_s`, and causal slack
//! `slack_s = D_s - B_s`:
//!
//! 1. Input block `k >= 0` spans samples `[k * B_s, (k + 1) * B_s - 1]`. Its final sample
//!    arrives at `t_avail(k) = (k + 1) * B_s - 1`, where `on_fdl_sample` triggers
//!    `StartBlockAndCmac` (`samples_since_ready = 0`) — sample `1` of the execution span.
//! 2. In [`crate::engine::nonuniform::NonUniformConvolver::process_sample`] (and fixed-point
//!    counterparts), the stage's delay ring is read at the start of sample `t` **before**
//!    `on_fdl_sample` runs. Block `k`'s first output sample is read at global sample
//!    `n_due(k) = k * B_s + D_s`, so the block's IFFT + delay-ring commit must complete no later
//!    than sample `t_last_due(k) = k * B_s + D_s - 1`, giving at most
//!    `t_last_due(k) - t_avail(k) = D_s - B_s = slack_s` follow-up samples.
//! 3. Single-block-in-flight requires block `k` to finish strictly before block `k + 1` arrives
//!    at `t_avail(k + 1) = (k + 2) * B_s - 1`, capping follow-up samples at `B_s - 1`.
//! 4. Combining (2) and (3) gives the scheduler's exact follow-up window
//!    `W_eff = min(slack_s, B_s - 1)` (`scheduler.rs`) and inclusive computation timespan
//!    `timespan_eff(s) = W_eff + 1 = min(D_s - B_s + 1, B_s)`.
//! 5. Enforcing Wefers §6.5.4 Strategy 1 — granting every segment an admissible computation
//!    timespan at least equal to its block length `L_i = B_s` — yields:
//!
//!    ```text
//!    timespan_eff(s) >= B_s
//!      <=> min(D_s - B_s + 1, B_s) >= B_s
//!      <=> D_s - B_s + 1 >= B_s
//!      <=> D_s - B_s >= B_s - 1       (i.e. offset(i) - L_i >= L_i - c  with  c = 1)
//!      <=> offset(i) >= 2 * L_i - 1.
//!    ```
//!
//!    Contrast with Wefers' block-mode formulation (Eq. 6.24, 6.41–6.42, framing latency `B`),
//!    where `timespan = (offset - L_i)/B + 2 >= L_i/B <=> offset >= 2 * L_i - 2 * B` (`c_block = 2B`).
//!    At `D_s = 2 * B_s - 1` (`slack_s = B_s - 1`), block `k` spans `[B_s - 1, 2 * B_s - 2]`
//!    (exactly `B_s` samples), finishes at `t = D_s - 1`, is read at `t = D_s`, and has zero
//!    overlap with block `k + 1` arriving at `t = 2 * B_s - 1` (`deadline_misses() == 0`).
//!    At `D_s = 2 * B_s - 2` (`slack_s = B_s - 2`), only `B_s - 1 < B_s` samples are available.
//!
//! ## Note on Wefers (2015) Thesis §6.12 vs Appendix A.2.4 / A.2.5
//!
//! Primary-source verification against Wefers (2015) revealed two subtle labeling discrepancies
//! between prose and generated tables in the thesis:
//! - §6.12 (p. 191) labels `(128^2 256^4 1024^8 8192^10)` (`240.4` cycles/sample, clearances
//!   `(0, 1, 3, 11)`) as "strategy 1", whereas Appendix A.2.5 (p. 245, row `91392`) confirms it
//!   is **practical variant 2** (`P_0 = 2` for multi-segment partitions, `timespan >= 2` for
//!   `{2B, 4B}`, `>= 4` for `{8B, 16B, 32B}`, `>= 8` for `>= 64B`).
//! - Appendix A.2.4 ("variant 1", row `89856`: `(128^22 1024^21 8192^8)`, clearances
//!   `(0, 15, 127)`, `276.2` cycles/sample) enforced `clearance >= 2 * L_i / B - 1`, whereas
//!   §6.5.4 prose (p. 171) states `clearance >= L_i / B - 1` (which gives `(128^14 1024^14 8192^9)`
//!   at `238.6` cycles/sample with clearances `(0, 7, 63)`).
//!
//! [`optimize_block_mode`] exposes all variants explicitly via [`BlockModePolicy`] so tests
//! can verify both the thesis prose equations and the exact Appendix A.2 tables honestly.

mod block_mode;
mod cost_model;
mod cost_models;
mod dp;
#[cfg(all(feature = "auto", not(rtconv_no_fpu)))]
mod f32_scratch;
#[cfg(all(feature = "auto", any(test, rtconv_q31)))]
mod integer_model;
mod presets;
#[cfg(all(test, feature = "auto"))]
mod tests;

use crate::plan::spec::MAX_NONUNIFORM_STAGES;

pub use block_mode::{
    BlockModePartition, BlockModePolicy, BlockModeSegment, block_mode_scratch_len,
    optimize_block_mode,
};
pub use cost_model::CostModel;
pub use dp::optimizer_scratch_len;
#[cfg(feature = "auto")]
pub(crate) use f32_compat::{optimizer_scratch_len_f32, optimizer_scratch_len_i32};
#[cfg(all(feature = "auto", not(rtconv_no_fpu)))]
pub(crate) use f32_scratch::optimize_in_f32_scratch;
#[cfg(all(feature = "auto", any(test, rtconv_q31)))]
pub(crate) use integer_model::{ESP32_C6_FIXED_INTEGER_MODEL, optimize_in_i32_scratch};
pub use presets::{preset_esp32_c6_q31, preset_esp32_p4_f32};

/// Supported power-of-two FDL block sizes (`32..=8192`, corresponding to `N64..=N16384`).
pub const OPTIMIZER_BLOCK_SIZES: [usize; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

/// Maximum number of FDL stages allowed alongside a direct head (`MAX_NONUNIFORM_STAGES - 1 = 7`).
pub const MAX_OPTIMIZER_FDL_STAGES: usize = MAX_NONUNIFORM_STAGES - 1;

/// Granularity unit in samples for sample-time DP offsets (equals the smallest FDL block size).
const UNIT_SAMPLES: usize = 32;

/// Sentinel value indicating no back-pointer / skipped stage.
const SKIP_MARK: u32 = u32::MAX;

/// Opaque 8-byte scratch cell supplied by callers to [`crate::plan::NonUniformPlan::optimize`] and
/// [`optimize_block_mode`] so the Viterbi DP executes with zero heap allocation in `#![no_std]`.
///
/// Size your slice with [`optimizer_scratch_len`] (or [`block_mode_scratch_len`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct OptimizerScratchCell(u64);

impl OptimizerScratchCell {
    /// Zero-initialized scratch cell usable in `const`/`static` array initializers.
    pub const ZERO: Self = Self(0);

    #[inline(always)]
    pub(super) fn from_f64(v: f64) -> Self {
        Self(v.to_bits())
    }

    #[inline(always)]
    pub(super) fn as_f64(self) -> f64 {
        f64::from_bits(self.0)
    }

    #[inline(always)]
    pub(super) fn from_u32_pair(a: u32, b: u32) -> Self {
        Self(((a as u64) << 32) | (b as u64))
    }

    #[inline(always)]
    pub(super) fn as_u32_pair(self) -> (u32, u32) {
        ((self.0 >> 32) as u32, self.0 as u32)
    }
}

/// Minimum-clearance constraint policy enforced during sample-time partition optimization.
///
/// See module documentation for the formal derivation of `c = 1` under
/// [`crate::plan::NonUniformScheduler`]'s zero-latency sample-time execution model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClearancePolicy {
    /// Strict causality only (`offset(i) >= B_i`, i.e. `slack >= 0`).
    ///
    /// Produces the theoretical minimum average load (analogous to Wefers §6.5.3), typically
    /// leaving zero scheduling clearance on segments.
    MinLoad,
    /// Sample-time Strategy 1 (Gardner/Wefers §6.5.4 principle): every FDL segment receives an
    /// admissible computation span equal to its full block length `B_i`:
    /// `timespan_eff(i) = min(slack_i, B_i - 1) + 1 >= B_i  <=>  offset(i) - B_i >= B_i - 1`
    /// (`c = 1`).
    Strategy1,
    /// Sample-time Strategy 2 (practical Wefers §6.5.4 heuristic adapted to host callback size `H`):
    /// - `B_i <= 4 * H`: `timespan_eff >= min(B_i, 2 * H)`
    /// - `8 * H <= B_i <= 64 * H`: `timespan_eff >= min(B_i, 4 * H)`
    /// - `B_i > 64 * H`: `timespan_eff >= min(B_i, 8 * H)`
    ///
    /// Always less restrictive than (or equal to) [`Self::Strategy1`], while bounding the leading
    /// direct head so the callback stays lightweight when FDL stages are present.
    Strategy2,
    /// Custom minimum slack (`offset(i) - B_i >= min_slack_samples`) for every FDL stage.
    Custom {
        /// Minimum causal slack `D_s - B_s` in samples required for every FDL stage.
        min_slack_samples: usize,
    },
}

impl ClearancePolicy {
    /// Minimum required causal slack `D_s - B_s` in samples for an FDL stage of size `block_size`
    /// under callback size `host_block_max`.
    #[inline]
    pub const fn min_slack_samples(&self, block_size: usize, host_block_max: usize) -> usize {
        let h = if host_block_max == 0 {
            1
        } else {
            host_block_max
        };
        match *self {
            ClearancePolicy::MinLoad => 0,
            ClearancePolicy::Strategy1 => block_size.saturating_sub(1),
            ClearancePolicy::Strategy2 => {
                let cycles = if block_size <= 4 * h {
                    2usize
                } else if block_size <= 64 * h {
                    4usize
                } else {
                    8usize
                };
                let target_span = cycles.saturating_mul(h);
                let eff_span = if target_span < block_size {
                    target_span
                } else {
                    block_size
                };
                eff_span.saturating_sub(1)
            }
            ClearancePolicy::Custom { min_slack_samples } => min_slack_samples,
        }
    }

    /// Minimum required tap offset `D_s = block_size + min_slack_samples` for an FDL stage.
    #[inline]
    pub const fn min_offset_samples(&self, block_size: usize, host_block_max: usize) -> usize {
        block_size.saturating_add(self.min_slack_samples(block_size, host_block_max))
    }

    /// Maximum direct head length `L_0` permitted when at least one FDL stage is present
    /// (`usize::MAX` = unbounded).
    #[inline]
    pub(super) const fn max_direct_head_with_fdl(&self, host_block_max: usize) -> usize {
        match *self {
            ClearancePolicy::Strategy2 => {
                let h = if host_block_max < 32 {
                    32
                } else {
                    host_block_max
                };
                // Mirror Wefers §6.5.4 `2 <= P_0 <= 4` leading-segment cap (at least 128 taps so
                // B=64/B=128 first FDL stages remain reachable when H=32).
                let cap = h.saturating_mul(4);
                if cap < 128 { 128 } else { cap }
            }
            _ => usize::MAX,
        }
    }
}

/// Summary report returned alongside an optimized [`crate::plan::NonUniformPlan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimizationReport {
    /// Predicted average computational cost per output sample under the supplied [`CostModel`].
    pub predicted_cost_per_sample: f64,
    /// Conservative worst-case operation count per callback (`plan.estimated_worst_ops_per_callback()`).
    pub predicted_worst_ops_per_callback: usize,
    /// Exact impulse response length covered (`plan.max_ir_len()`).
    pub covered_ir_len: usize,
    /// Length of the leading direct FIR head (`0` if none; always `>= 1` for causal sample-time plans).
    pub direct_head_len: usize,
    /// Number of FDL stages in the optimized plan (`0..=7`).
    pub fdl_stage_count: usize,
}

#[inline]
pub(super) const fn num_levels_for_max_block(max_block_size: usize) -> usize {
    let mut k = 0;
    while k < OPTIMIZER_BLOCK_SIZES.len() && OPTIMIZER_BLOCK_SIZES[k] <= max_block_size {
        k += 1;
    }
    k
}

#[inline]
pub(super) const fn u_max_for_sample_dp(ir_len: usize, max_block_size: usize) -> usize {
    if ir_len == 0 {
        return 0;
    }
    let u_target = ir_len.div_ceil(UNIT_SAMPLES);
    // Allow over-covering by less than one full partition of the largest usable FDL block size
    // (capped at `min(max_block_size, ir_len)` rounded up to a power of two).
    let usable_max_b = if max_block_size < UNIT_SAMPLES {
        UNIT_SAMPLES
    } else if max_block_size > 8192 {
        8192
    } else {
        max_block_size
    };
    let max_step = usable_max_b / UNIT_SAMPLES;
    u_target + max_step
}

#[inline(always)]
pub(super) fn read_packed_u32(cells: &[OptimizerScratchCell], idx: usize) -> u32 {
    let (hi, lo) = cells[idx / 2].as_u32_pair();
    if idx & 1 == 0 { hi } else { lo }
}

#[inline(always)]
pub(super) fn write_packed_u32(cells: &mut [OptimizerScratchCell], idx: usize, val: u32) {
    let (hi, lo) = cells[idx / 2].as_u32_pair();
    cells[idx / 2] = if idx & 1 == 0 {
        OptimizerScratchCell::from_u32_pair(val, lo)
    } else {
        OptimizerScratchCell::from_u32_pair(hi, val)
    };
}

#[cfg(feature = "auto")]
mod f32_compat {
    use super::{UNIT_SAMPLES, num_levels_for_max_block, u_max_for_sample_dp};

    /// Required `&mut [f32]` scratch elements for `optimize_in_f32_scratch`.
    pub(crate) const fn optimizer_scratch_len_f32(
        ir_len: usize,
        max_block_size: usize,
        max_fdl_stages: usize,
    ) -> usize {
        if ir_len < UNIT_SAMPLES || max_block_size < UNIT_SAMPLES {
            return 0;
        }
        let levels = num_levels_for_max_block(max_block_size);
        if levels == 0 {
            return 0;
        }
        let cols = u_max_for_sample_dp(ir_len, max_block_size) + 1;
        // dp[(S+1)*cols] + f_val[cols] + f_start[cols] + bp[levels * S * cols] (all stored as f32;
        // integers up to 2^24 are exact in binary32, and cols <= 4353 << 2^24).
        (max_fdl_stages + 1) * cols + 2 * cols + levels * max_fdl_stages * cols
    }

    /// Required `&mut [i32]` scratch elements for `optimize_in_i32_scratch`.
    pub(crate) const fn optimizer_scratch_len_i32(
        ir_len: usize,
        max_block_size: usize,
        max_fdl_stages: usize,
    ) -> usize {
        if ir_len < UNIT_SAMPLES || max_block_size < UNIT_SAMPLES {
            return 0;
        }
        let levels = num_levels_for_max_block(max_block_size);
        if levels == 0 {
            return 0;
        }
        let cols = u_max_for_sample_dp(ir_len, max_block_size) + 1;
        // dp: (S+1)*cols i32, f_val: cols i32, f_start: cols i32, bp: levels*S*cols i32
        (max_fdl_stages + 1) * cols + 2 * cols + levels * max_fdl_stages * cols
    }
}
