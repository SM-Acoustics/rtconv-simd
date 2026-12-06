// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Workspace sizing, layout planning, and IR preparation for [`Q15NonUniformConvolver`].

use super::{FixedStageLayout, Q15NonUniformConvolver, Q15NonUniformMemoryRequirements};
use crate::dsp::fft::FftSize;
use crate::dsp::fixed::block_float::{Q31Taps, TapSource};
use crate::dsp::fixed::fft_q15::fixed_fft_supports_size;
use crate::dsp::fixed::fft_q31::{Q31FftState, ZERO_SPECTRUM_EXP, q31_fft_steps};
use crate::dsp::fixed::spectral::{exp_to_word, prepare_partition};
use crate::error::ConvError;
use crate::plan::memory::{shared_input_ring_len, stage_delay_ring_len};
use crate::plan::{
    BudgetVerdict, MAX_NONUNIFORM_STAGES, NonUniformBudget, NonUniformPlan, NonUniformScheduler,
    NonUniformStageKind,
};

impl<'a> Q15NonUniformConvolver<'a> {
    /// Computes the exact `&mut [i16]` workspace requirements for a validated [`NonUniformPlan`].
    pub fn memory_requirements(
        plan: &NonUniformPlan,
    ) -> Result<Q15NonUniformMemoryRequirements, ConvError> {
        let mut state_i16 = shared_input_ring_len(plan)?;
        let mut spectral_i16 = 0usize;
        let mut delay_i16 = 0usize;
        let mut max_fft = 0usize;
        let mut max_bins = 0usize;

        for st in plan.stages() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    let needed = st
                        .ir_len
                        .checked_mul(2)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    state_i16 = state_i16
                        .checked_add(needed)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                }
                NonUniformStageKind::Fdl => {
                    let fft = FftSize::from_len(st.fft_size)?;
                    if !fixed_fft_supports_size(fft) {
                        return Err(ConvError::UnsupportedFftSize {
                            fft_size: st.fft_size,
                        });
                    }
                    let bins = fft.spectrum_bins();
                    let part_bins = st
                        .num_partitions
                        .checked_mul(bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let stage_spec = part_bins
                        .checked_mul(4)
                        .and_then(|v| v.checked_add(st.num_partitions.checked_mul(2)?))
                        .and_then(|v| v.checked_add(bins.checked_mul(8)?))
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    spectral_i16 = spectral_i16
                        .checked_add(stage_spec)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let dlen = stage_delay_ring_len(st.block_size)?;
                    delay_i16 = delay_i16
                        .checked_add(dlen.checked_mul(2).ok_or(ConvError::ArithmeticOverflow)?)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    max_fft = max_fft.max(st.fft_size);
                    max_bins = max_bins.max(bins);
                }
            }
        }

        let _ = max_bins;
        let scratch_i16 = max_fft;
        let total_i16 = state_i16
            .checked_add(spectral_i16)
            .and_then(|v| v.checked_add(delay_i16))
            .and_then(|v| v.checked_add(scratch_i16))
            .ok_or(ConvError::ArithmeticOverflow)?;
        let total_bytes = total_i16
            .checked_mul(core::mem::size_of::<i16>())
            .ok_or(ConvError::ArithmeticOverflow)?;

        Ok(Q15NonUniformMemoryRequirements {
            state_i16,
            spectral_i16,
            delay_i16,
            scratch_i16,
            total_i16,
            total_bytes,
            instance_bytes: core::mem::size_of::<Q15NonUniformConvolver<'static>>(),
        })
    }

    /// Prepares a [`Q15NonUniformConvolver`] from Q1.15 impulse response `ir`,
    /// validated [`NonUniformPlan`], and caller-supplied `&'a mut [i16]` workspace.
    pub fn prepare(
        ir: &[i16],
        plan: NonUniformPlan,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        Self::prepare_with_budget(ir, plan, None, workspace)
    }

    /// Prepares a [`Q15NonUniformConvolver`] while enforcing an optional [`NonUniformBudget`].
    pub fn prepare_with_budget(
        ir: &[i16],
        plan: NonUniformPlan,
        budget: Option<NonUniformBudget>,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        Self::prepare_from(&ir, plan, budget, workspace)
    }

    /// Prepares from Q1.31 taps (`tap / 2^31`, e.g. 24/32-bit PCM or float FIR files).
    ///
    /// The direct head is rounded to Q1.15; every FDL partition is normalized to the full Q1.15
    /// mantissa before its FFT and keeps its own block exponent, so low-level IR tails retain
    /// ~15 significant bits instead of a few LSBs of the absolute Q1.15 grid.
    pub fn prepare_q31(
        ir: &[i32],
        plan: NonUniformPlan,
        budget: Option<NonUniformBudget>,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        Self::prepare_q31_with(ir.len(), |i| ir[i], plan, budget, workspace)
    }

    /// Like [`Self::prepare_q31`] with taps supplied by index (`tap(i)` for `i < len`), so they
    /// can be decoded from any storage without an intermediate `&[i32]`.
    pub fn prepare_q31_with<F: Fn(usize) -> i32>(
        len: usize,
        tap: F,
        plan: NonUniformPlan,
        budget: Option<NonUniformBudget>,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        Self::prepare_from(&Q31Taps { len, tap }, plan, budget, workspace)
    }

    fn prepare_from<S: TapSource>(
        ir: &S,
        plan: NonUniformPlan,
        budget: Option<NonUniformBudget>,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        if ir.len() == 0 {
            return Err(ConvError::EmptyIr);
        }
        if ir.len() > plan.max_ir_len() {
            return Err(ConvError::IrTooLong {
                ir_len: ir.len(),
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
        if workspace.len() < req.total_i16 {
            return Err(ConvError::WorkspaceTooSmall {
                required: req.total_i16,
                provided: workspace.len(),
            });
        }

        let shared_in_off = 0usize;
        let shared_in_len = shared_input_ring_len(&plan)?;
        let mut stages = [FixedStageLayout::default(); MAX_NONUNIFORM_STAGES];
        let mut cursor = shared_in_len;
        let mut max_fft = 0usize;
        let mut max_bins = 0usize;

        for (idx, st) in plan.stages().iter().enumerate() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    let coeffs_off = cursor;
                    cursor += st.ir_len;
                    let hist_off = cursor;
                    cursor += st.ir_len;
                    let active = ir.len().saturating_sub(st.ir_offset).min(st.ir_len);
                    stages[idx] = FixedStageLayout {
                        kind: 0,
                        direct_coeffs_off: coeffs_off,
                        direct_hist_off: hist_off,
                        direct_len: st.ir_len,
                        direct_active_len: active,
                        direct_head: 0,
                        ..FixedStageLayout::default()
                    };
                }
                NonUniformStageKind::Fdl => {
                    let fft = FftSize::from_len(st.fft_size)?;
                    let bins = fft.spectrum_bins();
                    let part_bins = st.num_partitions * bins;
                    let dlen = stage_delay_ring_len(st.block_size)?;
                    let defer_samples = st
                        .slack_samples
                        .saturating_sub(st.block_size.saturating_sub(1));
                    let fft_steps = q31_fft_steps(fft.len());

                    let ir_re_off = cursor;
                    cursor += part_bins;
                    let ir_im_off = cursor;
                    cursor += part_bins;
                    let fdl_re_off = cursor;
                    cursor += part_bins;
                    let fdl_im_off = cursor;
                    cursor += part_bins;
                    let ir_exp_off = cursor;
                    cursor += st.num_partitions;
                    let fdl_exp_off = cursor;
                    cursor += st.num_partitions;
                    let acc_re_off = cursor;
                    cursor += 4 * bins;
                    let acc_im_off = cursor;
                    cursor += 4 * bins;
                    let delay_ring_off = cursor;
                    cursor += 2 * dlen;

                    let stage_active = ir.len().saturating_sub(st.ir_offset).min(st.ir_len);
                    let active_partitions = if stage_active == 0 {
                        0
                    } else {
                        stage_active.div_ceil(st.block_size)
                    };
                    max_fft = max_fft.max(st.fft_size);
                    max_bins = max_bins.max(bins);

                    stages[idx] = FixedStageLayout {
                        kind: 1,
                        ir_re_off,
                        ir_im_off,
                        fdl_re_off,
                        fdl_im_off,
                        ir_exp_off,
                        fdl_exp_off,
                        acc_re_off,
                        acc_im_off,
                        delay_ring_off,
                        delay_ring_len: dlen,
                        delay_ring_mask: dlen - 1,
                        defer_samples,
                        fft_steps,
                        fdl_head: 0,
                        block_size: st.block_size,
                        fft_size: st.fft_size,
                        bins,
                        num_partitions: st.num_partitions,
                        active_partitions,
                        ..FixedStageLayout::default()
                    };
                }
            }
        }

        let _ = max_bins;
        let time_scratch_off = cursor;
        cursor += max_fft;
        workspace[..cursor].fill(0);

        for (idx, st_plan) in plan.stages().iter().enumerate() {
            let st = &stages[idx];
            match st_plan.kind {
                NonUniformStageKind::Direct => {
                    for k in 0..st.direct_active_len {
                        workspace[st.direct_coeffs_off + k] = ir.q15(st_plan.ir_offset + k);
                    }
                }
                NonUniformStageKind::Fdl => {
                    let b = st.block_size;
                    let n = st.fft_size;
                    let bins = st.bins;
                    for p in 0..st.active_partitions {
                        let start = st_plan.ir_offset + p * b;
                        let end = (start + b)
                            .min(st_plan.ir_offset + st_plan.ir_len)
                            .min(ir.len());
                        let len = end.saturating_sub(start);
                        let (before_im, from_im) = workspace.split_at_mut(st.ir_im_off);
                        let (im_region, from_acc) =
                            from_im.split_at_mut(st.acc_re_off - st.ir_im_off);
                        let re_slot =
                            &mut before_im[st.ir_re_off + p * bins..st.ir_re_off + (p + 1) * bins];
                        let im_slot = &mut im_region[p * bins..(p + 1) * bins];
                        let e = prepare_partition(
                            ir,
                            start,
                            len,
                            n,
                            &mut from_acc[..8 * bins],
                            re_slot,
                            im_slot,
                        );
                        workspace[st.ir_exp_off + p] = exp_to_word(e);
                    }
                    workspace[st.acc_re_off..st.acc_re_off + 8 * bins].fill(0);
                    workspace[st.fdl_exp_off..st.fdl_exp_off + st.num_partitions]
                        .fill(exp_to_word(ZERO_SPECTRUM_EXP));
                }
            }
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
            active_ir_len: ir.len(),
            saturation_count: 0,
            budget_verdict,
        })
    }
}
