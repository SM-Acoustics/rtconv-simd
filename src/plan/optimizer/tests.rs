// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

#[cfg(test)]
use super::dp::CandidatePlan;
#[cfg(test)]
use super::integer_model::{ESP32_C6_FIXED_INTEGER_MODEL, optimize_in_i32_scratch};
#[cfg(test)]
use super::{
    ClearancePolicy, CostModel, MAX_OPTIMIZER_FDL_STAGES, OPTIMIZER_BLOCK_SIZES, UNIT_SAMPLES,
    num_levels_for_max_block, optimizer_scratch_len_i32,
};
#[cfg(test)]
use crate::error::ConvError;
#[cfg(test)]
use crate::plan::spec::{
    MAX_NONUNIFORM_STAGES, NonUniformConfig, NonUniformPlan, NonUniformStageConfig,
};
#[cfg(test)]
use std::vec;

/// Test oracle: the `f32` Viterbi DP that `optimize_in_i32_scratch` replaced (IEEE `f32` bits
/// packed as 2 `i16` words). Kept only to prove that the integer DP selects identical plans.
#[allow(clippy::too_many_arguments)]
fn optimize_in_i16_scratch_f32_reference(
    ir_len: usize,
    host_block_max: usize,
    max_block_size: usize,
    max_fdl_stages: usize,
    cost_model: &CostModel,
    policy: ClearancePolicy,
    scratch: &mut [i16],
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
        if u_max >= u16::MAX as usize {
            return Err(ConvError::ArithmeticOverflow);
        }
        let dp_words = (max_fdl + 1) * cols * 2;
        let f_val_words = cols * 2;
        let f_start_words = cols;
        let bp_words = active_levels * max_fdl * cols;
        let needed = dp_words + f_val_words + f_start_words + bp_words;
        if scratch.len() < needed {
            return Err(ConvError::WorkspaceTooSmall {
                required: needed,
                provided: scratch.len(),
            });
        }

        #[inline(always)]
        fn load_f32(buf: &[i16], idx: usize) -> f32 {
            let hi = buf[2 * idx] as u16 as u32;
            let lo = buf[2 * idx + 1] as u16 as u32;
            f32::from_bits((hi << 16) | lo)
        }
        #[inline(always)]
        fn store_f32(buf: &mut [i16], idx: usize, v: f32) {
            let bits = v.to_bits();
            buf[2 * idx] = (bits >> 16) as u16 as i16;
            buf[2 * idx + 1] = bits as u16 as i16;
        }

        let (dp, rest) = scratch.split_at_mut(dp_words);
        let (f_val, rest) = rest.split_at_mut(f_val_words);
        let (f_start, rest) = rest.split_at_mut(f_start_words);
        let bp = &mut rest[..bp_words];

        const U16_SKIP: i16 = -1;
        let max_l0_fdl = policy.max_direct_head_with_fdl(host_block_max);

        for i in 0..((max_fdl + 1) * cols) {
            store_f32(dp, i, f32::INFINITY);
        }
        for u in 0..cols {
            let l0 = u * UNIT_SAMPLES;
            if l0 > 0 && l0 <= max_l0_fdl {
                store_f32(dp, u, cost_model.direct_cost_per_sample(l0) as f32);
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
                for u in 0..cols {
                    store_f32(f_val, u, f32::INFINITY);
                }
                f_start.fill(U16_SKIP);
                bp[bp_base..bp_base + cols].fill(U16_SKIP);

                let prev_row = (s - 1) * cols;
                let cur_row = s * cols;
                for u in step..=u_max {
                    let u_prev = u - step;
                    let mut best_c = f32::INFINITY;
                    let mut best_st = U16_SKIP;
                    if u_prev >= u0_min {
                        let pv = load_f32(dp, prev_row + u_prev);
                        if pv.is_finite() {
                            let cand = pv + open_c;
                            if cand < best_c {
                                best_c = cand;
                                best_st = (u_prev as u16) as i16;
                            }
                        }
                    }
                    let fv = load_f32(f_val, u_prev);
                    if fv.is_finite() {
                        let cand = fv + rep_c;
                        if cand < best_c {
                            best_c = cand;
                            best_st = f_start[u_prev];
                        }
                    }
                    store_f32(f_val, u, best_c);
                    f_start[u] = best_st;
                    if best_c < load_f32(dp, cur_row + u) {
                        store_f32(dp, cur_row + u, best_c);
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
                let c = load_f32(dp, row + u);
                if c < best_c {
                    best_c = c;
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
                if st != U16_SKIP {
                    let u0 = (st as u16) as usize;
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

fn auto_cap(taps: usize, ceiling: usize) -> usize {
    let cap = ceiling.min(32usize.max(taps / 4));
    let mut best = 0;
    for b in OPTIMIZER_BLOCK_SIZES {
        if b <= cap && ClearancePolicy::Strategy2.min_offset_samples(b, 64) < taps {
            best = b;
        }
    }
    best
}

fn both(
    taps: usize,
    max_b: usize,
    fdl: usize,
    policy: ClearancePolicy,
) -> (NonUniformPlan, NonUniformPlan) {
    let len32 = optimizer_scratch_len_i32(taps, max_b, fdl).max(1);
    let len16 = len32 * 2;
    let mut a = vec![0i32; len32];
    let mut b = vec![0i16; len16];
    let int = optimize_in_i32_scratch(
        taps,
        64,
        max_b,
        fdl,
        &ESP32_C6_FIXED_INTEGER_MODEL,
        policy,
        &mut a,
    )
    .unwrap();
    let (flt, _) = optimize_in_i16_scratch_f32_reference(
        taps,
        64,
        max_b,
        fdl,
        &CostModel::esp32_c6_q31_estimate(),
        policy,
        &mut b,
    )
    .unwrap();
    (int, flt)
}

#[test]
fn integer_model_is_exact_image_of_esp32_c6_estimate() {
    let m = CostModel::esp32_c6_q31_estimate();
    for (k, &b) in OPTIMIZER_BLOCK_SIZES.iter().enumerate() {
        let b = b as f64;
        let open = (m.t_fft[k] + m.t_cmul[k] + m.t_ifft[k] + m.t_add[k]) / b;
        let rep = m.t_cmac[k] / b;
        assert_eq!(ESP32_C6_FIXED_INTEGER_MODEL.open[k] as f64, open * 8192.0);
        assert_eq!(ESP32_C6_FIXED_INTEGER_MODEL.repeat[k] as f64, rep * 8192.0);
    }
    assert_eq!(
        ESP32_C6_FIXED_INTEGER_MODEL.direct(1) as f64,
        m.t_direct_mac * 8192.0
    );
}

#[test]
fn integer_q15_planner_selects_the_same_plans_as_the_f32_dp() {
    let lengths = (1..=6_000)
        .chain((6_001..=300_000).step_by(131))
        .chain([524_288, 1_000_000, 2_000_000]);
    let mut fdl_plans = 0usize;
    for taps in lengths {
        let max_b = auto_cap(taps, 1024);
        if max_b == 0 {
            continue;
        }
        let (int, flt) = both(taps, max_b, 3, ClearancePolicy::Strategy2);
        assert_eq!(int, flt, "taps={taps}");
        fdl_plans += usize::from(int.stage_count() > 1);
    }
    assert!(fdl_plans > 2_000);
    for taps in (64..=20_000).step_by(37) {
        for (max_b, fdl) in [(32, 1), (128, 2), (1024, 7), (8192, 4)] {
            for policy in [ClearancePolicy::Strategy1, ClearancePolicy::Strategy2] {
                let (int, flt) = both(taps, max_b, fdl, policy);
                assert_eq!(int, flt, "taps={taps} max_b={max_b} fdl={fdl} {policy:?}");
            }
        }
    }
}
