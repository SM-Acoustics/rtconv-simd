// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Sample-time Viterbi/Bellman DP partition optimizer backed by [`OptimizerScratchCell`].

use super::{
    ClearancePolicy, CostModel, MAX_OPTIMIZER_FDL_STAGES, OPTIMIZER_BLOCK_SIZES,
    OptimizationReport, OptimizerScratchCell, SKIP_MARK, UNIT_SAMPLES, num_levels_for_max_block,
    read_packed_u32, u_max_for_sample_dp, write_packed_u32,
};
use crate::error::ConvError;
use crate::plan::spec::{
    MAX_NONUNIFORM_STAGES, NonUniformConfig, NonUniformPlan, NonUniformStageConfig,
    NonUniformStageKind,
};

/// Exact number of [`OptimizerScratchCell`] elements required by
/// [`NonUniformPlan::optimize_with_max_block_size`] (and [`NonUniformPlan::optimize`] with
/// `max_block_size = 8192`).
///
/// Layout inside `&mut [OptimizerScratchCell]` (`cols = u_max + 1`, `levels <= 9`,
/// `S = MAX_OPTIMIZER_FDL_STAGES = 7`):
/// - `dp[(S + 1) * cols]` (`f64` costs, 1 cell each),
/// - `f_val[cols]` (`f64` running minimum, 1 cell each),
/// - `f_start[cols]` (`u32` packed 2 per cell -> `cols.div_ceil(2)` cells),
/// - `backptr[levels * S * cols]` (`u32` packed 2 per cell -> `(levels * S * cols).div_ceil(2)` cells).
pub const fn optimizer_scratch_len(ir_len: usize, max_block_size: usize) -> usize {
    if ir_len < UNIT_SAMPLES {
        return 0;
    }
    let levels = num_levels_for_max_block(max_block_size);
    if levels == 0 {
        return 0;
    }
    let cols = u_max_for_sample_dp(ir_len, max_block_size) + 1;
    let dp_cells = (MAX_OPTIMIZER_FDL_STAGES + 1) * cols;
    let f_val_cells = cols;
    let f_start_cells = cols.div_ceil(2);
    let bp_entries = levels * MAX_OPTIMIZER_FDL_STAGES * cols;
    let bp_cells = bp_entries.div_ceil(2);
    dp_cells + f_val_cells + f_start_cells + bp_cells
}

/// Candidate stage list reconstructed from one DP pass.
#[derive(Clone, Copy)]
pub(super) struct CandidatePlan {
    pub(super) cost: f64,
    pub(super) stages: [NonUniformStageConfig; MAX_NONUNIFORM_STAGES],
    pub(super) count: usize,
}

impl CandidatePlan {
    const fn inf() -> Self {
        Self {
            cost: f64::INFINITY,
            stages: [NonUniformStageConfig {
                ir_offset: 0,
                ir_len: 0,
                block_size: 1,
            }; MAX_NONUNIFORM_STAGES],
            count: 0,
        }
    }
}

/// Executes one exact level-by-level Bellman/Viterbi DP pass for direct head residue `rem`
/// (`L_0 = 32 * u0 + rem` for `u0 >= 0`, or `L_0 = 32 * u0 - 1` represented as `rem = 31` with
/// `u0 >= 1`), storing all state inside `scratch`.
#[allow(clippy::too_many_arguments)]
fn run_sample_dp_pass(
    ir_len: usize,
    host_block_max: usize,
    levels: usize,
    max_fdl_stages: usize,
    cost_model: &CostModel,
    policy: ClearancePolicy,
    rem: usize,
    scratch: &mut [OptimizerScratchCell],
) -> CandidatePlan {
    debug_assert!(rem < UNIT_SAMPLES);
    debug_assert!(max_fdl_stages <= MAX_OPTIMIZER_FDL_STAGES);

    let u_target = if ir_len <= rem {
        0
    } else {
        (ir_len - rem).div_ceil(UNIT_SAMPLES)
    };
    let max_b = OPTIMIZER_BLOCK_SIZES[levels - 1];
    let u_max = u_target + max_b / UNIT_SAMPLES;
    let cols = u_max + 1;

    let dp_len = (max_fdl_stages + 1) * cols;
    let f_val_len = cols;
    let f_start_cells = cols.div_ceil(2);
    let bp_cells = (levels * max_fdl_stages * cols).div_ceil(2);

    let (dp_cells, rest) = scratch.split_at_mut(dp_len);
    let (f_val_cells, rest) = rest.split_at_mut(f_val_len);
    let (f_start_slice, rest) = rest.split_at_mut(f_start_cells);
    let bp_slice = &mut rest[..bp_cells];

    let max_l0_fdl = policy.max_direct_head_with_fdl(host_block_max);
    for c in dp_cells.iter_mut() {
        *c = OptimizerScratchCell::from_f64(f64::INFINITY);
    }
    for (u, cell) in dp_cells[..=u_max].iter_mut().enumerate() {
        let l0 = u * UNIT_SAMPLES + rem;
        if l0 > 0 && l0 <= max_l0_fdl {
            *cell = OptimizerScratchCell::from_f64(cost_model.direct_cost_per_sample(l0));
        }
    }

    for (k, &b) in OPTIMIZER_BLOCK_SIZES.iter().enumerate().take(levels) {
        let step = b / UNIT_SAMPLES;
        let open_c = (cost_model.t_fft[k]
            + cost_model.t_cmul[k]
            + cost_model.t_ifft[k]
            + cost_model.t_add[k])
            / (b as f64);
        let rep_c = cost_model.t_cmac[k] / (b as f64);

        let min_off = policy.min_offset_samples(b, host_block_max);
        let u0_min = if min_off <= rem {
            0
        } else {
            (min_off - rem).div_ceil(UNIT_SAMPLES)
        };

        for s in (1..=max_fdl_stages).rev() {
            let bp_base = (k * max_fdl_stages + (s - 1)) * cols;
            for (u, cell) in f_val_cells[..cols].iter_mut().enumerate() {
                *cell = OptimizerScratchCell::from_f64(f64::INFINITY);
                write_packed_u32(f_start_slice, u, SKIP_MARK);
                write_packed_u32(bp_slice, bp_base + u, SKIP_MARK);
            }

            let prev_row = (s - 1) * cols;
            let cur_row = s * cols;

            for u in step..=u_max {
                let u_prev = u - step;
                let mut best = f64::INFINITY;
                let mut best_start = SKIP_MARK;

                if u_prev >= u0_min {
                    let prev_cost = dp_cells[prev_row + u_prev].as_f64();
                    if prev_cost.is_finite() {
                        let cand = prev_cost + open_c;
                        if cand < best {
                            best = cand;
                            best_start = u_prev as u32;
                        }
                    }
                }

                let f_prev = f_val_cells[u_prev].as_f64();
                if f_prev.is_finite() {
                    let cand = f_prev + rep_c;
                    if cand < best {
                        best = cand;
                        best_start = read_packed_u32(f_start_slice, u_prev);
                    }
                }

                f_val_cells[u] = OptimizerScratchCell::from_f64(best);
                write_packed_u32(f_start_slice, u, best_start);

                let cur_cost = dp_cells[cur_row + u].as_f64();
                if best < cur_cost {
                    dp_cells[cur_row + u] = OptimizerScratchCell::from_f64(best);
                    write_packed_u32(bp_slice, bp_base + u, best_start);
                }
            }
        }
    }

    let mut best_cost = f64::INFINITY;
    let mut best_s = 0usize;
    let mut best_u = 0usize;
    for s in 1..=max_fdl_stages {
        let row = s * cols;
        for u in u_target..=u_max {
            let c = dp_cells[row + u].as_f64();
            if c < best_cost {
                best_cost = c;
                best_s = s;
                best_u = u;
            }
        }
    }

    if !best_cost.is_finite() {
        return CandidatePlan::inf();
    }

    let mut fdl_rev = [(0usize, 0usize, 0usize); MAX_OPTIMIZER_FDL_STAGES];
    let mut fdl_count = 0usize;
    let mut u = best_u;
    let mut s = best_s;
    for k in (0..levels).rev() {
        if s == 0 {
            break;
        }
        let bp_base = (k * max_fdl_stages + (s - 1)) * cols;
        let u0 = read_packed_u32(bp_slice, bp_base + u);
        if u0 != SKIP_MARK {
            let u0 = u0 as usize;
            let off = u0 * UNIT_SAMPLES + rem;
            let end = u * UNIT_SAMPLES + rem;
            fdl_rev[fdl_count] = (off, end, OPTIMIZER_BLOCK_SIZES[k]);
            fdl_count += 1;
            u = u0;
            s -= 1;
        }
    }

    let l0 = u * UNIT_SAMPLES + rem;
    if l0 == 0 || l0 >= ir_len || fdl_count == 0 {
        return CandidatePlan::inf();
    }

    let mut cand = CandidatePlan {
        cost: best_cost,
        stages: [NonUniformStageConfig {
            ir_offset: 0,
            ir_len: 0,
            block_size: 1,
        }; MAX_NONUNIFORM_STAGES],
        count: 0,
    };
    cand.stages[0] = NonUniformStageConfig {
        ir_offset: 0,
        ir_len: l0,
        block_size: 1,
    };
    cand.count = 1;

    for i in (0..fdl_count).rev() {
        let (off, end_uncapped, b) = fdl_rev[i];
        if off >= ir_len {
            continue;
        }
        let end = end_uncapped.min(ir_len);
        cand.stages[cand.count] = NonUniformStageConfig {
            ir_offset: off,
            ir_len: end - off,
            block_size: b,
        };
        cand.count += 1;
    }

    cand
}

impl NonUniformPlan {
    /// Computes the globally optimal causal sample-time NUPC partition under `cost_model` and
    /// `policy` across all supported `f32` FDL block sizes (`32..=8192`, `N64..=N16384`).
    ///
    /// Runs in Class B (`prepare`) with **zero heap allocation**, using caller-provided `scratch`
    /// of at least [`optimizer_scratch_len`]`(ir_len, 8192)` cells.
    pub fn optimize(
        ir_len: usize,
        host_block_max: usize,
        cost_model: &CostModel,
        policy: ClearancePolicy,
        scratch: &mut [OptimizerScratchCell],
    ) -> Result<(Self, OptimizationReport), ConvError> {
        Self::optimize_with_max_block_size(
            ir_len,
            host_block_max,
            8192,
            cost_model,
            policy,
            scratch,
        )
    }

    /// Computes the globally optimal causal sample-time NUPC partition with an explicit upper cap
    /// `max_block_size` (e.g. `1024` for [`crate::Q15NonUniformConvolver`], whose FFT ceiling
    /// is `N2048`, or `8192` for [`crate::engine::nonuniform::NonUniformConvolver`]).
    ///
    /// Uses caller-provided `scratch` of at least
    /// [`optimizer_scratch_len`]`(ir_len, max_block_size)` cells.
    pub fn optimize_with_max_block_size(
        ir_len: usize,
        host_block_max: usize,
        max_block_size: usize,
        cost_model: &CostModel,
        policy: ClearancePolicy,
        scratch: &mut [OptimizerScratchCell],
    ) -> Result<(Self, OptimizationReport), ConvError> {
        Self::optimize_internal(
            ir_len,
            host_block_max,
            max_block_size,
            MAX_OPTIMIZER_FDL_STAGES,
            cost_model,
            policy,
            scratch,
        )
    }

    pub(crate) fn optimize_internal(
        ir_len: usize,
        host_block_max: usize,
        max_block_size: usize,
        max_fdl_stages: usize,
        cost_model: &CostModel,
        policy: ClearancePolicy,
        scratch: &mut [OptimizerScratchCell],
    ) -> Result<(Self, OptimizationReport), ConvError> {
        if ir_len == 0 || host_block_max == 0 || max_fdl_stages == 0 {
            return Err(ConvError::InvalidNonUniformConfig);
        }
        cost_model.validate()?;

        let max_fdl = max_fdl_stages.min(MAX_OPTIMIZER_FDL_STAGES);

        let direct_cost = cost_model.direct_cost_per_sample(ir_len);
        let mut best = CandidatePlan {
            cost: direct_cost,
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
        if ir_len >= UNIT_SAMPLES && levels > 0 {
            let mut active_levels = 0usize;
            while active_levels < levels && OPTIMIZER_BLOCK_SIZES[active_levels] < ir_len {
                active_levels += 1;
            }
            if active_levels > 0 {
                let required = optimizer_scratch_len(ir_len, max_block_size);
                if scratch.len() < required {
                    return Err(ConvError::WorkspaceTooSmall {
                        required,
                        provided: scratch.len(),
                    });
                }

                let mut rems = [0usize; 3];
                let mut rem_count = 1usize;
                let r_exact = ir_len % UNIT_SAMPLES;
                if r_exact != 0 {
                    rems[rem_count] = r_exact;
                    rem_count += 1;
                }
                if !matches!(policy, ClearancePolicy::MinLoad) && r_exact != UNIT_SAMPLES - 1 {
                    rems[rem_count] = UNIT_SAMPLES - 1;
                    rem_count += 1;
                }

                for &rem in &rems[..rem_count] {
                    let cand = run_sample_dp_pass(
                        ir_len,
                        host_block_max,
                        active_levels,
                        max_fdl,
                        cost_model,
                        policy,
                        rem,
                        scratch,
                    );
                    if cand.cost < best.cost {
                        best = cand;
                    }
                }
            }
        }

        let plan = NonUniformPlan::validate(NonUniformConfig {
            max_ir_len: ir_len,
            host_block_max,
            stages: &best.stages[..best.count],
        })?;
        let exact_cost = cost_model.plan_cost_per_sample(&plan)?;
        let direct_head_len = plan
            .stages()
            .first()
            .filter(|s| s.kind == NonUniformStageKind::Direct)
            .map_or(0, |s| s.ir_len);
        let fdl_stage_count = plan.stage_count() - usize::from(direct_head_len > 0);
        let report = OptimizationReport {
            predicted_cost_per_sample: exact_cost,
            predicted_worst_ops_per_callback: plan.estimated_worst_ops_per_callback(),
            covered_ir_len: plan.max_ir_len(),
            direct_head_len,
            fdl_stage_count,
        };
        Ok((plan, report))
    }
}
