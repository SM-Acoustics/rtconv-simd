// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Workspace sizing, layout planning, and IR preparation for [`Q31NonUniformConvolver`].

use super::{
    Q31NonUniformConvolver, Q31NonUniformMemoryRequirements, Q31StageLayout,
};
use crate::dsp::fft::FftSize;
use crate::dsp::fixed::fft_q31::{
    Q31FftState, ZERO_SPECTRUM_EXP, fft_q31_supports_size, q31_fft_steps,
};
use crate::dsp::fixed::spectral::{prepare_partition_q31, q31_storage_bits};
use crate::engine::direct::q31::q31_product_shift_with;
use crate::error::ConvError;
use crate::plan::memory::{shared_input_ring_len, stage_delay_ring_len};
use crate::plan::{
    BudgetVerdict, MAX_NONUNIFORM_STAGES, NonUniformBudget, NonUniformPlan, NonUniformScheduler,
    NonUniformStageKind,
};

impl<'a> Q31NonUniformConvolver<'a> {
    /// Exact `&mut [i32]` workspace requirements for a validated [`NonUniformPlan`].
    pub fn memory_requirements(
        plan: &NonUniformPlan,
    ) -> Result<Q31NonUniformMemoryRequirements, ConvError> {
        let ovf = ConvError::ArithmeticOverflow;
        let mut state = shared_input_ring_len(plan)?;
        let mut spectral = 0usize;
        let mut delay = 0usize;
        let mut max_fft = 0usize;
        for st in plan.stages() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    state = state
                        .checked_add(st.ir_len.checked_mul(2).ok_or(ovf)?)
                        .ok_or(ovf)?;
                }
                NonUniformStageKind::Fdl => {
                    let fft = FftSize::from_len(st.fft_size)?;
                    if !fft_q31_supports_size(fft) {
                        return Err(ConvError::UnsupportedFftSize {
                            fft_size: st.fft_size,
                        });
                    }
                    let bins = fft.spectrum_bins();
                    let part_bins = st.num_partitions.checked_mul(bins).ok_or(ovf)?;
                    let stage_spec = part_bins
                        .checked_mul(4)
                        .and_then(|v| v.checked_add(st.num_partitions.checked_mul(2)?))
                        .and_then(|v| v.checked_add(bins.checked_mul(4)?))
                        .ok_or(ovf)?;
                    spectral = spectral.checked_add(stage_spec).ok_or(ovf)?;
                    let dlen = stage_delay_ring_len(st.block_size)?;
                    delay = delay
                        .checked_add(dlen.checked_mul(2).ok_or(ovf)?)
                        .ok_or(ovf)?;
                    max_fft = max_fft.max(st.fft_size);
                }
            }
        }
        let total_i32 = state
            .checked_add(spectral)
            .and_then(|v| v.checked_add(delay))
            .and_then(|v| v.checked_add(max_fft))
            .ok_or(ovf)?;
        Ok(Q31NonUniformMemoryRequirements {
            state_i32: state,
            spectral_i32: spectral,
            delay_i32: delay,
            scratch_i32: max_fft,
            total_i32,
            total_bytes: total_i32.checked_mul(4).ok_or(ovf)?,
            instance_bytes: core::mem::size_of::<Q31NonUniformConvolver<'static>>(),
        })
    }

    /// Prepares the convolver from Q1.31 taps `ir` (`tap / 2^31`).
    pub fn prepare(
        ir: &[i32],
        plan: NonUniformPlan,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        Self::prepare_with(ir.len(), |i| ir[i], plan, None, workspace)
    }

    /// Prepares while enforcing an optional [`NonUniformBudget`] (memory includes
    /// `instance_bytes`).
    pub fn prepare_with_budget(
        ir: &[i32],
        plan: NonUniformPlan,
        budget: Option<NonUniformBudget>,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        Self::prepare_with(ir.len(), |i| ir[i], plan, budget, workspace)
    }

    /// Prepares from `len` Q1.31 taps supplied by index (`tap(i)`), e.g. decoded on the fly
    /// from a FIR artifact.
    pub fn prepare_with<F: Fn(usize) -> i32>(
        len: usize,
        tap: F,
        plan: NonUniformPlan,
        budget: Option<NonUniformBudget>,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        if len == 0 {
            return Err(ConvError::EmptyIr);
        }
        if len > plan.max_ir_len() {
            return Err(ConvError::IrTooLong {
                ir_len: len,
                max_ir_len: plan.max_ir_len(),
            });
        }
        let req = Self::memory_requirements(&plan)?;
        let budget_verdict = match budget {
            Some(b) => {
                let v = plan.check_budget(b, req.total_bytes.saturating_add(req.instance_bytes));
                if v == BudgetVerdict::Exceeded {
                    return Err(ConvError::InvalidNonUniformConfig);
                }
                v
            }
            None => BudgetVerdict::Unverified,
        };
        if workspace.len() < req.total_i32 {
            return Err(ConvError::WorkspaceTooSmall {
                required: req.total_i32,
                provided: workspace.len(),
            });
        }

        let shared_in_off = 0usize;
        let shared_in_len = shared_input_ring_len(&plan)?;
        let mut stages = [Q31StageLayout::default(); MAX_NONUNIFORM_STAGES];
        let mut cursor = shared_in_len;
        let mut max_fft = 0usize;
        for (idx, st) in plan.stages().iter().enumerate() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    let coeffs_off = cursor;
                    cursor += st.ir_len;
                    let hist_off = cursor;
                    cursor += st.ir_len;
                    let active = len.saturating_sub(st.ir_offset).min(st.ir_len);
                    let shift = q31_product_shift_with(active, |k| tap(st.ir_offset + k));
                    stages[idx] = Q31StageLayout {
                        kind: 0,
                        direct_coeffs_off: coeffs_off,
                        direct_hist_off: hist_off,
                        direct_len: st.ir_len,
                        direct_active_len: active,
                        direct_shift: shift,
                        ..Q31StageLayout::default()
                    };
                }
                NonUniformStageKind::Fdl => {
                    let bins = st.fft_size / 2 + 1;
                    let part_bins = st.num_partitions * bins;
                    let dlen = stage_delay_ring_len(st.block_size)?;
                    let stage_active = len.saturating_sub(st.ir_offset).min(st.ir_len);
                    let active_partitions = stage_active.div_ceil(st.block_size);
                    let ir_re_off = cursor;
                    let ir_im_off = ir_re_off + part_bins;
                    let fdl_re_off = ir_im_off + part_bins;
                    let fdl_im_off = fdl_re_off + part_bins;
                    let ir_exp_off = fdl_im_off + part_bins;
                    let fdl_exp_off = ir_exp_off + st.num_partitions;
                    let acc_off = fdl_exp_off + st.num_partitions;
                    let delay_ring_off = acc_off + 4 * bins;
                    cursor = delay_ring_off + 2 * dlen;
                    max_fft = max_fft.max(st.fft_size);
                    stages[idx] = Q31StageLayout {
                        kind: 1,
                        ir_re_off,
                        ir_im_off,
                        fdl_re_off,
                        fdl_im_off,
                        ir_exp_off,
                        fdl_exp_off,
                        acc_off,
                        delay_ring_off,
                        delay_ring_len: dlen,
                        delay_ring_mask: dlen - 1,
                        defer_samples: st
                            .slack_samples
                            .saturating_sub(st.block_size.saturating_sub(1)),
                        fft_steps: q31_fft_steps(st.fft_size),
                        block_size: st.block_size,
                        fft_size: st.fft_size,
                        bins,
                        bits: q31_storage_bits(active_partitions.max(1)),
                        num_partitions: st.num_partitions,
                        active_partitions,
                        ..Q31StageLayout::default()
                    };
                }
            }
        }
        let time_scratch_off = cursor;
        cursor += max_fft;
        workspace[..cursor].fill(0);

        for (idx, st_plan) in plan.stages().iter().enumerate() {
            let st = stages[idx];
            if st.kind == 0 {
                for k in 0..st.direct_active_len {
                    workspace[st.direct_coeffs_off + k] = tap(st_plan.ir_offset + k);
                }
                continue;
            }
            let (b, n, bins) = (st.block_size, st.fft_size, st.bins);
            for p in 0..st.active_partitions {
                let start = st_plan.ir_offset + p * b;
                let end = (start + b).min(st_plan.ir_offset + st_plan.ir_len).min(len);
                let (lo, from_im) = workspace.split_at_mut(st.ir_im_off);
                let (im_region, from_acc) = from_im.split_at_mut(st.acc_off - st.ir_im_off);
                let e = prepare_partition_q31(
                    &tap,
                    start,
                    end.saturating_sub(start),
                    n,
                    st.bits,
                    &mut from_acc[..4 * bins],
                    &mut lo[st.ir_re_off + p * bins..st.ir_re_off + (p + 1) * bins],
                    &mut im_region[p * bins..(p + 1) * bins],
                );
                workspace[st.ir_exp_off + p] = e;
            }
            workspace[st.acc_off..st.acc_off + 4 * bins].fill(0);
            workspace[st.fdl_exp_off..st.fdl_exp_off + st.num_partitions].fill(ZERO_SPECTRUM_EXP);
        }

        let scheduler = NonUniformScheduler::new(&plan);
        Ok(Self {
            plan,
            shared_in_off,
            shared_in_len,
            shared_in_write_pos: 0,
            stages,
            stage_count: plan.stage_count(),
            scheduler,
            workspace,
            acc_max_exp: [i32::MIN; MAX_NONUNIFORM_STAGES],
            rfft_state: [Q31FftState::new(); MAX_NONUNIFORM_STAGES],
            ifft_state: [Q31FftState::new(); MAX_NONUNIFORM_STAGES],
            time_scratch_off,
            active_ir_len: len,
            saturation_count: 0,
            budget_verdict,
        })
    }
}
