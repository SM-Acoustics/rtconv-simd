// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-stack `f32`-scratch Viterbi DP optimizer used by the hardware-FPU automatic convolver.

use super::dp::CandidatePlan;
use super::{
    ClearancePolicy, CostModel, MAX_OPTIMIZER_FDL_STAGES, OPTIMIZER_BLOCK_SIZES, UNIT_SAMPLES,
    num_levels_for_max_block,
};
use crate::error::ConvError;
use crate::plan::spec::{
    MAX_NONUNIFORM_STAGES, NonUniformConfig, NonUniformPlan, NonUniformStageConfig,
};

/// Runs the exact same Viterbi DP inside an `&mut [f32]` caller buffer (`AutoConvolver` /
/// `Convolver` zero-alloc integration, `#![forbid(unsafe_code)]`, zero stack arrays). Hardware-FPU
/// builds only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_in_f32_scratch(
    ir_len: usize,
    host_block_max: usize,
    max_block_size: usize,
    max_fdl_stages: usize,
    cost_model: &CostModel,
    policy: ClearancePolicy,
    scratch: &mut [f32],
) -> Result<(NonUniformPlan, f64), ConvError> {
    if ir_len == 0 || host_block_max == 0 || max_fdl_stages == 0 {
        return Err(ConvError::InvalidNonUniformConfig);
    }
    cost_model.validate()?;

    let max_fdl = max_fdl_stages.min(MAX_OPTIMIZER_FDL_STAGES);
    let mut best = CandidatePlan {
        cost: cost_model.direct_cost_per_sample(ir_len),
        stages: [NonUniformStageConfig {
            ir_offset: 0,
            ir_len: 0,
            block_size: 1,
        }; MAX_NONUNIFORM_STAGES],
        count: 1,
    };
    best.stages[0] = NonUniformStageConfig {
        ir_offset: 0,
        ir_len,
        block_size: 1,
    };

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
        let needed = (max_fdl + 1) * cols + 2 * cols + active_levels * max_fdl * cols;
        if scratch.len() < needed {
            return Err(ConvError::WorkspaceTooSmall {
                required: needed,
                provided: scratch.len(),
            });
        }

        let (dp, rest) = scratch.split_at_mut((max_fdl + 1) * cols);
        let (f_val, rest) = rest.split_at_mut(cols);
        let (f_start, rest) = rest.split_at_mut(cols);
        let bp = &mut rest[..active_levels * max_fdl * cols];

        const F32_SKIP: f32 = -1.0;
        let max_l0_fdl = policy.max_direct_head_with_fdl(host_block_max);

        dp.fill(f32::INFINITY);
        for (u, slot) in dp[..cols].iter_mut().enumerate() {
            let l0 = u * UNIT_SAMPLES;
            if l0 > 0 && l0 <= max_l0_fdl {
                *slot = cost_model.direct_cost_per_sample(l0) as f32;
            }
        }

        for (k, &b) in OPTIMIZER_BLOCK_SIZES.iter().enumerate().take(active_levels) {
            let step = b / UNIT_SAMPLES;
            let open_c = ((cost_model.t_fft[k]
                + cost_model.t_cmul[k]
                + cost_model.t_ifft[k]
                + cost_model.t_add[k])
                / (b as f64)) as f32;
            let rep_c = (cost_model.t_cmac[k] / (b as f64)) as f32;
            let min_off = policy.min_offset_samples(b, host_block_max);
            let u0_min = min_off.div_ceil(UNIT_SAMPLES);

            for s in (1..=max_fdl).rev() {
                let bp_base = (k * max_fdl + (s - 1)) * cols;
                f_val.fill(f32::INFINITY);
                f_start.fill(F32_SKIP);
                bp[bp_base..bp_base + cols].fill(F32_SKIP);

                let prev_row = (s - 1) * cols;
                let cur_row = s * cols;
                for u in step..=u_max {
                    let u_prev = u - step;
                    let mut best_c = f32::INFINITY;
                    let mut best_st = F32_SKIP;
                    if u_prev >= u0_min && dp[prev_row + u_prev].is_finite() {
                        let cand = dp[prev_row + u_prev] + open_c;
                        if cand < best_c {
                            best_c = cand;
                            best_st = u_prev as f32;
                        }
                    }
                    if f_val[u_prev].is_finite() {
                        let cand = f_val[u_prev] + rep_c;
                        if cand < best_c {
                            best_c = cand;
                            best_st = f_start[u_prev];
                        }
                    }
                    f_val[u] = best_c;
                    f_start[u] = best_st;
                    if best_c < dp[cur_row + u] {
                        dp[cur_row + u] = best_c;
                        bp[bp_base + u] = best_st;
                    }
                }
            }
        }

        let mut best_c = f32::INFINITY;
        let mut best_s = 0usize;
        let mut best_u = 0usize;
        for s in 1..=max_fdl {
            let row = s * cols;
            for u in u_target..=u_max {
                if dp[row + u] < best_c {
                    best_c = dp[row + u];
                    best_s = s;
                    best_u = u;
                }
            }
        }

        if best_c.is_finite() && (best_c as f64) < best.cost {
            let mut fdl_rev = [(0usize, 0usize, 0usize); MAX_OPTIMIZER_FDL_STAGES];
            let mut fdl_count = 0usize;
            let mut u = best_u;
            let mut s = best_s;
            for k in (0..active_levels).rev() {
                if s == 0 {
                    break;
                }
                let bp_base = (k * max_fdl + (s - 1)) * cols;
                let st = bp[bp_base + u];
                if st >= 0.0 {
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
                best.stages = stages;
                best.count = count;
            }
        }
    }

    let plan = NonUniformPlan::validate(NonUniformConfig {
        max_ir_len: ir_len,
        host_block_max,
        stages: &best.stages[..best.count],
    })?;
    let exact_cost = cost_model.plan_cost_per_sample(&plan)?;
    Ok((plan, exact_cost))
}
