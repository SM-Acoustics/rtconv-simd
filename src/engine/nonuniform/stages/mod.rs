// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Stage storage offsets and `f32` numeric execution kernels for [`crate::engine::nonuniform::NonUniformConvolver`].

mod fdl;

use crate::dsp::backend::SimdBackend;
use crate::dsp::fft::{FftBackend, FftSize};
use crate::dsp::simd_kernels;
use crate::error::ConvError;
use crate::plan::memory::{shared_input_ring_len, stage_delay_ring_len};
use crate::plan::spec::{MAX_NONUNIFORM_STAGES, NonUniformPlan, NonUniformStageKind};

pub(crate) use fdl::{fdl_stage_run_cmac, fdl_stage_run_ifft_steps, fdl_stage_run_rfft_steps};

/// Pre-computed slice offsets into the caller's flat `&mut [f32]` workspace for one stage.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StageLayout {
    pub kind: u8, // 0 = Direct, 1 = Fdl
    // Direct FIR slices
    pub direct_coeffs_off: usize,
    pub direct_hist_off: usize,
    pub direct_len: usize,
    pub direct_active_len: usize,
    pub direct_head: usize,
    // FDL slices
    pub ir_re_off: usize,
    pub ir_im_off: usize,
    pub fdl_re_off: usize,
    pub fdl_im_off: usize,
    pub acc_re_off: usize,
    pub acc_im_off: usize,
    pub delay_ring_off: usize,
    pub delay_ring_len: usize,
    pub delay_ring_mask: usize,
    pub defer_samples: usize,
    pub rfft_steps: usize,
    pub ifft_steps: usize,
    pub fdl_head: usize,
    pub block_size: usize,
    pub fft_size: usize,
    pub bins: usize,
    pub num_partitions: usize,
    pub active_partitions: usize,
}

/// Complete workspace layout for shared input ring, all stages, and shared FFT scratch slices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkspaceLayout {
    pub shared_in_off: usize,
    pub shared_in_len: usize,
    pub shared_in_write_pos: usize,
    pub stages: [StageLayout; MAX_NONUNIFORM_STAGES],
    pub stage_count: usize,
    pub time_scratch_off: usize,
    pub fft_scratch_off: usize,
    pub max_fft_scratch: usize,
    pub total_f32: usize,
}

impl WorkspaceLayout {
    pub fn build<F: FftBackend>(
        plan: &NonUniformPlan,
        active_ir_len: usize,
        fft: &F,
    ) -> Result<Self, ConvError> {
        let mut stages = [StageLayout::default(); MAX_NONUNIFORM_STAGES];
        let shared_in_off = 0usize;
        let shared_in_len = shared_input_ring_len(plan)?;
        let mut cursor = shared_in_len;
        let mut max_fft_size = 0usize;
        let mut max_fft_scratch = 0usize;

        for (idx, st) in plan.stages().iter().enumerate() {
            match st.kind {
                NonUniformStageKind::Direct => {
                    let coeffs_off = cursor;
                    cursor = cursor
                        .checked_add(st.ir_len)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let hist_off = cursor;
                    cursor = cursor
                        .checked_add(st.ir_len)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let stage_active = active_ir_len.saturating_sub(st.ir_offset).min(st.ir_len);
                    stages[idx] = StageLayout {
                        kind: 0,
                        direct_coeffs_off: coeffs_off,
                        direct_hist_off: hist_off,
                        direct_len: st.ir_len,
                        direct_active_len: stage_active,
                        direct_head: 0,
                        ..StageLayout::default()
                    };
                }
                NonUniformStageKind::Fdl => {
                    let fft_enum = FftSize::from_len(st.fft_size)?;
                    if !fft.supports_size(fft_enum) {
                        return Err(ConvError::UnsupportedFftSize {
                            fft_size: st.fft_size,
                        });
                    }
                    let bins = st.block_size + 1;
                    let part_bins = st
                        .num_partitions
                        .checked_mul(bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let dlen = stage_delay_ring_len(st.block_size)?;
                    let defer_samples = st
                        .slack_samples
                        .saturating_sub(st.block_size.saturating_sub(1));
                    let rfft_steps = fft.staged_forward_steps(fft_enum).max(1);
                    let ifft_steps = fft.staged_inverse_steps(fft_enum).max(1);

                    let ir_re_off = cursor;
                    cursor = cursor
                        .checked_add(part_bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let ir_im_off = cursor;
                    cursor = cursor
                        .checked_add(part_bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let fdl_re_off = cursor;
                    cursor = cursor
                        .checked_add(part_bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let fdl_im_off = cursor;
                    cursor = cursor
                        .checked_add(part_bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let acc_re_off = cursor;
                    cursor = cursor
                        .checked_add(bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let acc_im_off = cursor;
                    cursor = cursor
                        .checked_add(bins)
                        .ok_or(ConvError::ArithmeticOverflow)?;
                    let delay_ring_off = cursor;
                    cursor = cursor
                        .checked_add(dlen)
                        .ok_or(ConvError::ArithmeticOverflow)?;

                    let stage_active = active_ir_len.saturating_sub(st.ir_offset).min(st.ir_len);
                    let active_partitions = if stage_active == 0 {
                        0
                    } else {
                        stage_active.div_ceil(st.block_size)
                    };

                    if st.fft_size > max_fft_size {
                        max_fft_size = st.fft_size;
                    }
                    let sc = fft.scratch_len_f32(fft_enum);
                    if sc > max_fft_scratch {
                        max_fft_scratch = sc;
                    }

                    stages[idx] = StageLayout {
                        kind: 1,
                        ir_re_off,
                        ir_im_off,
                        fdl_re_off,
                        fdl_im_off,
                        acc_re_off,
                        acc_im_off,
                        delay_ring_off,
                        delay_ring_len: dlen,
                        delay_ring_mask: dlen - 1,
                        defer_samples,
                        rfft_steps,
                        ifft_steps,
                        fdl_head: 0,
                        block_size: st.block_size,
                        fft_size: st.fft_size,
                        bins,
                        num_partitions: st.num_partitions,
                        active_partitions,
                        ..StageLayout::default()
                    };
                }
            }
        }

        let time_scratch_off = cursor;
        cursor = cursor
            .checked_add(max_fft_size)
            .ok_or(ConvError::ArithmeticOverflow)?;
        let fft_scratch_off = cursor;
        cursor = cursor
            .checked_add(max_fft_scratch)
            .ok_or(ConvError::ArithmeticOverflow)?;

        Ok(Self {
            shared_in_off,
            shared_in_len,
            shared_in_write_pos: 0,
            stages,
            stage_count: plan.stage_count(),
            time_scratch_off,
            fft_scratch_off,
            max_fft_scratch,
            total_f32: cursor,
        })
    }
}

/// Processes one sample through a Direct FIR stage using the selected `SimdBackend`.
///
/// Uses the same reverse-indexed circular history as [`crate::DirectConvolver`]: the newest
/// sample is written at a decrementing cursor so that both coefficient and history segments are
/// traversed forward with unit stride, which lets the dot product use the `fearless_simd`
/// kernels (`dot_two_segments_simd`) instead of a scalar reversed loop.
#[inline]
pub(crate) fn direct_stage_process_sample(
    ws: &mut [f32],
    st: &mut StageLayout,
    x: f32,
    backend: SimdBackend,
) -> f32 {
    let active = st.direct_active_len;
    if active == 0 {
        return 0.0;
    }
    let pos = if st.direct_head == 0 {
        active - 1
    } else {
        st.direct_head - 1
    };
    st.direct_head = pos;
    ws[st.direct_hist_off + pos] = x;

    let coeffs = &ws[st.direct_coeffs_off..st.direct_coeffs_off + active];
    let hist = &ws[st.direct_hist_off..st.direct_hist_off + active];
    let first_len = active - pos;
    if backend.is_scalar() {
        simd_kernels::dot_product_scalar(&coeffs[..first_len], &hist[pos..])
            + simd_kernels::dot_product_scalar(&coeffs[first_len..], &hist[..pos])
    } else {
        simd_kernels::dot_two_segments_simd(
            backend.level(),
            &coeffs[..first_len],
            &hist[pos..],
            &coeffs[first_len..],
            &hist[..pos],
        )
    }
}
