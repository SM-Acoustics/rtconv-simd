// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free integer cost model and zero-stack `i32`-scratch Viterbi DP for FPU-less MCUs.

use super::{
    ClearancePolicy, CostModel, MAX_OPTIMIZER_FDL_STAGES, OPTIMIZER_BLOCK_SIZES, UNIT_SAMPLES,
    num_levels_for_max_block,
};
use crate::error::ConvError;
use crate::plan::spec::{
    MAX_NONUNIFORM_STAGES, NonUniformConfig, NonUniformPlan, NonUniformStageConfig,
};

/// Exact integer image of a [`CostModel`] whose entries are non-negative integers (cycle
/// counts), used by the FPU-less Q1.31 planner so the Viterbi DP runs without floating point.
///
/// Per-sample costs are scaled by [`IntegerCostModel::SCALE`] `= 8192` (the largest optimizer
/// block), so `open(B) = (t_fft + t_cmul + t_ifft + t_add) * 8192 / B`,
/// `repeat(B) = t_cmac * 8192 / B` and `direct(L) = L * t_direct_mac * 8192` are exact
/// integers. Construction is `const` and rejects (at compile time when used in a `const`)
/// models with fractional, negative or oversized entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IntegerCostModel {
    pub(super) open: [u32; 9],
    pub(super) repeat: [u32; 9],
    direct_mac: u32,
}

impl IntegerCostModel {
    /// Fixed-point scale of every per-sample cost.
    pub(crate) const SCALE: u64 = 8192;

    const fn exact_u32(v: f64) -> u32 {
        assert!(v >= 0.0 && v < 4_294_967_296.0, "cost out of integer range");
        let i = v as u64;
        assert!(i as f64 == v, "cost model entry is not an integer");
        i as u32
    }

    /// Converts `model` exactly; panics (a compile error in `const` context) if any entry is
    /// not a non-negative integer or a scaled cost does not fit `u32`.
    pub(crate) const fn from_integral(model: &CostModel) -> Self {
        let mut open = [0u32; 9];
        let mut repeat = [0u32; 9];
        let mut k = 0;
        while k < 9 {
            let mul = Self::SCALE / OPTIMIZER_BLOCK_SIZES[k] as u64;
            let o = Self::exact_u32(model.t_fft[k]) as u64
                + Self::exact_u32(model.t_cmul[k]) as u64
                + Self::exact_u32(model.t_ifft[k]) as u64
                + Self::exact_u32(model.t_add[k]) as u64;
            assert!(o > 0, "transform cost must be positive");
            let o = o * mul;
            let r = Self::exact_u32(model.t_cmac[k]) as u64 * mul;
            assert!(
                o <= u32::MAX as u64 && r <= u32::MAX as u64,
                "scaled cost overflow"
            );
            open[k] = o as u32;
            repeat[k] = r as u32;
            k += 1;
        }
        let d = Self::exact_u32(model.t_direct_mac) as u64 * Self::SCALE;
        assert!(
            d > 0 && d <= u32::MAX as u64,
            "direct MAC cost out of range"
        );
        Self {
            open,
            repeat,
            direct_mac: d as u32,
        }
    }

    /// Scaled direct-FIR cost of `taps` taps (exact, `u64`).
    #[inline]
    pub(super) const fn direct(&self, taps: usize) -> u64 {
        taps as u64 * self.direct_mac as u64
    }
}

/// [`CostModel::esp32_c6_q31_estimate`] as an exact [`IntegerCostModel`] (evaluated at compile
/// time; the planner never touches `f64` at run time).
pub(crate) const ESP32_C6_FIXED_INTEGER_MODEL: IntegerCostModel =
    IntegerCostModel::from_integral(&CostModel::esp32_c6_q31_estimate());

/// Runs the fixed-point auto planner's Viterbi DP inside a caller `&mut [i32]` buffer with
/// **integer arithmetic only** (Q1.31 integration, `#![forbid(unsafe_code)]`,
/// zero stack arrays, one `i32` word per cost or back-pointer cell).
///
/// Costs are exact multiples of `1 / IntegerCostModel::SCALE` cycles per sample, added with
/// saturation (`u32::MAX` = unreachable). Equal costs keep the first candidate found, in the
/// same loop order as the floating-point DP it replaces.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_in_i32_scratch(
    ir_len: usize,
    host_block_max: usize,
    max_block_size: usize,
    max_fdl_stages: usize,
    cost_model: &IntegerCostModel,
    policy: ClearancePolicy,
    scratch: &mut [i32],
) -> Result<NonUniformPlan, ConvError> {
    if ir_len == 0 || host_block_max == 0 || max_fdl_stages == 0 {
        return Err(ConvError::InvalidNonUniformConfig);
    }

    let max_fdl = max_fdl_stages.min(MAX_OPTIMIZER_FDL_STAGES);
    let mut best_stages = [NonUniformStageConfig {
        ir_offset: 0,
        ir_len: 0,
        block_size: 1,
    }; MAX_NONUNIFORM_STAGES];
    best_stages[0] = NonUniformStageConfig {
        ir_offset: 0,
        ir_len,
        block_size: 1,
    };
    let mut best_count = 1usize;
    let best_cost = cost_model.direct(ir_len);

    let levels = num_levels_for_max_block(max_block_size);
    let mut active_levels = 0usize;
    while active_levels < levels
        && policy.min_offset_samples(OPTIMIZER_BLOCK_SIZES[active_levels], host_block_max) < ir_len
    {
        active_levels += 1;
    }

    if ir_len >= UNIT_SAMPLES && active_levels > 0 {
        let u_target = ir_len.div_ceil(UNIT_SAMPLES);
        let max_b = OPTIMIZER_BLOCK_SIZES[active_levels - 1];
        let u_max = u_target + max_b / UNIT_SAMPLES;
        let cols = u_max + 1;
        if u_max >= u16::MAX as usize {
            return Err(ConvError::ArithmeticOverflow);
        }
        let dp_words = (max_fdl + 1) * cols;
        let f_val_words = cols;
        let f_start_words = cols;
        let bp_words = active_levels * max_fdl * cols;
        let needed = dp_words + f_val_words + f_start_words + bp_words;
        if scratch.len() < needed {
            return Err(ConvError::WorkspaceTooSmall {
                required: needed,
                provided: scratch.len(),
            });
        }

        const INF: u32 = u32::MAX;
        const SKIP: i32 = u16::MAX as i32;

        let (dp, rest) = scratch.split_at_mut(dp_words);
        let (f_val, rest) = rest.split_at_mut(f_val_words);
        let (f_start, rest) = rest.split_at_mut(f_start_words);
        let bp = &mut rest[..bp_words];

        let max_l0_fdl = policy.max_direct_head_with_fdl(host_block_max);

        dp.fill(INF as i32);
        for (u, slot) in dp[..cols].iter_mut().enumerate() {
            let l0 = u * UNIT_SAMPLES;
            if l0 > 0 && l0 <= max_l0_fdl {
                let c = cost_model.direct(l0);
                *slot = (if c >= INF as u64 { INF } else { c as u32 }) as i32;
            }
        }

        for (k, &b) in OPTIMIZER_BLOCK_SIZES.iter().enumerate().take(active_levels) {
            let step = b / UNIT_SAMPLES;
            let open_c = cost_model.open[k];
            let rep_c = cost_model.repeat[k];
            let min_off = policy.min_offset_samples(b, host_block_max);
            let u0_min = min_off.div_ceil(UNIT_SAMPLES);

            for s in (1..=max_fdl).rev() {
                let bp_base = (k * max_fdl + (s - 1)) * cols;
                f_val.fill(INF as i32);
                f_start.fill(SKIP);
                bp[bp_base..bp_base + cols].fill(SKIP);

                let prev_row = (s - 1) * cols;
                let cur_row = s * cols;
                for u in step..=u_max {
                    let u_prev = u - step;
                    let mut best_c = INF;
                    let mut best_st = SKIP;
                    if u_prev >= u0_min {
                        let pv = dp[prev_row + u_prev] as u32;
                        if pv != INF {
                            let cand = pv.saturating_add(open_c);
                            if cand < best_c {
                                best_c = cand;
                                best_st = u_prev as i32;
                            }
                        }
                    }
                    let fv = f_val[u_prev] as u32;
                    if fv != INF {
                        let cand = fv.saturating_add(rep_c);
                        if cand < best_c {
                            best_c = cand;
                            best_st = f_start[u_prev];
                        }
                    }
                    f_val[u] = best_c as i32;
                    f_start[u] = best_st;
                    if best_c < dp[cur_row + u] as u32 {
                        dp[cur_row + u] = best_c as i32;
                        bp[bp_base + u] = best_st;
                    }
                }
            }
        }

        let mut best_c = INF;
        let mut best_s = 0usize;
        let mut best_u = 0usize;
        for s in 1..=max_fdl {
            let row = s * cols;
            for u in u_target..=u_max {
                let c = dp[row + u] as u32;
                if c < best_c {
                    best_c = c;
                    best_s = s;
                    best_u = u;
                }
            }
        }

        if best_c != INF && (best_c as u64) < best_cost {
            let mut fdl_rev = [(0usize, 0usize, 0usize); MAX_OPTIMIZER_FDL_STAGES];
            let mut fdl_count = 0usize;
            let mut u = best_u;
            let mut s = best_s;
            for k in (0..active_levels).rev() {
                if s == 0 {
                    break;
                }
                let bp_base = (k * max_fdl + (s - 1)) * cols;
                let st = bp[bp_base + u] as u16;
                if st != u16::MAX {
                    let u0 = st as usize;
                    fdl_rev[fdl_count] = (
                        u0 * UNIT_SAMPLES,
                        u * UNIT_SAMPLES,
                        OPTIMIZER_BLOCK_SIZES[k],
                    );
                    fdl_count += 1;
                    u = u0;
                    s -= 1;
                }
            }
            let l0 = u * UNIT_SAMPLES;
            if l0 > 0 && l0 < ir_len && fdl_count > 0 {
                let mut stages = [NonUniformStageConfig {
                    ir_offset: 0,
                    ir_len: 0,
                    block_size: 1,
                }; MAX_NONUNIFORM_STAGES];
                stages[0] = NonUniformStageConfig {
                    ir_offset: 0,
                    ir_len: l0,
                    block_size: 1,
                };
                let mut count = 1usize;
                for i in (0..fdl_count).rev() {
                    let (off, end_u, b) = fdl_rev[i];
                    if off < ir_len {
                        stages[count] = NonUniformStageConfig {
                            ir_offset: off,
                            ir_len: end_u.min(ir_len) - off,
                            block_size: b,
                        };
                        count += 1;
                    }
                }
                best_stages = stages;
                best_count = count;
            }
        }
    }

    NonUniformPlan::validate(NonUniformConfig {
        max_ir_len: ir_len,
        host_block_max,
        stages: &best_stages[..best_count],
    })
}
