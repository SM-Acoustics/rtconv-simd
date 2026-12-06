// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Frequency-Domain Delay Line (FDL) staged RFFT, CMAC, and IFFT execution helpers.

use super::StageLayout;
use crate::dsp::backend::SimdBackend;
use crate::dsp::fft::{FftBackend, FftSize};
use crate::dsp::simd_kernels;
use crate::error::ConvError;

/// Copies the `n = 2 * B_s` overlap-save input window ending `defer_samples` before
/// `in_write_pos` from the shared real input ring into `time_scratch[0..n]` (zero division).
#[inline]
fn copy_shared_input_window(
    ws: &mut [f32],
    shared_in_off: usize,
    shared_in_len: usize,
    in_write_pos: usize,
    defer_samples: usize,
    n: usize,
    time_scratch_off: usize,
) {
    let window_age = (n - 1) + defer_samples;
    let start = if in_write_pos >= window_age {
        in_write_pos - window_age
    } else {
        in_write_pos + shared_in_len - window_age
    };
    let first = (shared_in_len - start).min(n);
    ws.copy_within(
        shared_in_off + start..shared_in_off + start + first,
        time_scratch_off,
    );
    if first < n {
        ws.copy_within(
            shared_in_off..shared_in_off + (n - first),
            time_scratch_off + first,
        );
    }
}

/// Executes forward RFFT steps `step_start..step_end` in-place inside `fdl_re/im[fdl_head]`.
///
/// On `step_start == 0`, advances `fdl_head` and captures the `2 * B_s` overlap-save window
/// from the shared real input ring. On `finish_rfft`, flushes subnormals on the finished FDL
/// spectrum and zeroes the stage spectral accumulators for CMAC.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fdl_stage_run_rfft_steps<F: FftBackend>(
    ws: &mut [f32],
    st: &mut StageLayout,
    shared_in_off: usize,
    shared_in_len: usize,
    in_write_pos: usize,
    time_scratch_off: usize,
    fft_scratch_off: usize,
    max_fft_scratch: usize,
    step_start: usize,
    step_end: usize,
    finish_rfft: bool,
    fft: &F,
) -> Result<(), ConvError> {
    if st.active_partitions == 0 || step_start >= step_end {
        return Ok(());
    }

    let n = st.fft_size;
    let bins = st.bins;
    let p_total = st.num_partitions;
    let fft_enum = FftSize::from_len(n)?;

    if step_start == 0 {
        st.fdl_head = if st.fdl_head + 1 == p_total {
            0
        } else {
            st.fdl_head + 1
        };
        copy_shared_input_window(
            ws,
            shared_in_off,
            shared_in_len,
            in_write_pos,
            st.defer_samples,
            n,
            time_scratch_off,
        );
    }

    let slot_re_off = st.fdl_re_off + st.fdl_head * bins;
    let slot_im_off = st.fdl_im_off + st.fdl_head * bins;

    // Disjoint mutable borrows: fdl_re_off < fdl_im_off < time_scratch_off <= fft_scratch_off.
    let (before_im, from_im) = ws.split_at_mut(st.fdl_im_off);
    let (from_im_part, from_time) = from_im.split_at_mut(time_scratch_off - st.fdl_im_off);
    let (time_slice, fft_sc_slice) = from_time.split_at_mut(fft_scratch_off - time_scratch_off);

    let out_re = &mut before_im[slot_re_off..slot_re_off + bins];
    let out_im = &mut from_im_part[slot_im_off - st.fdl_im_off..slot_im_off - st.fdl_im_off + bins];
    let time_in = &time_slice[..n];
    let sc = &mut fft_sc_slice[..max_fft_scratch];

    if step_start == 0 && finish_rfft {
        fft.rfft_forward(fft_enum, time_in, out_re, out_im, sc)?;
    } else {
        for step in step_start..step_end {
            fft.rfft_forward_step(fft_enum, step, time_in, out_re, out_im, sc)?;
        }
    }

    if finish_rfft {
        // Cancellation can leave subnormal bins; they would be re-multiplied for P blocks.
        simd_kernels::flush_tiny_in_place(out_re);
        simd_kernels::flush_tiny_in_place(out_im);
        ws[st.acc_re_off..st.acc_re_off + bins].fill(0.0);
        ws[st.acc_im_off..st.acc_im_off + bins].fill(0.0);
    }

    Ok(())
}

/// Accumulates CMAC partitions `part_start..part_end` into `acc_re/im`.
#[inline]
pub(crate) fn fdl_stage_run_cmac(
    ws: &mut [f32],
    st: &StageLayout,
    part_start: usize,
    part_end: usize,
    backend: SimdBackend,
) {
    let bins = st.bins;
    let p_total = st.num_partitions;
    let p_end = part_end.min(st.active_partitions);

    if part_start >= p_end || p_total == 0 {
        return;
    }

    let total = p_total * bins;
    let ring_start = if st.fdl_head >= part_start {
        st.fdl_head - part_start
    } else {
        st.fdl_head + p_total - part_start
    };

    // Disjoint slices: ir_re < ir_im < fdl_re < fdl_im < acc_re < acc_im.
    let (s_before_acc, s_from_acc) = ws.split_at_mut(st.acc_re_off);
    let (acc_re_region, acc_im_region) = s_from_acc.split_at_mut(st.acc_im_off - st.acc_re_off);
    let acc_re = &mut acc_re_region[..bins];
    let acc_im = &mut acc_im_region[..bins];
    let fdl_re = &s_before_acc[st.fdl_re_off..st.fdl_re_off + total];
    let fdl_im = &s_before_acc[st.fdl_im_off..st.fdl_im_off + total];
    let ir_re = &s_before_acc[st.ir_re_off..st.ir_re_off + total];
    let ir_im = &s_before_acc[st.ir_im_off..st.ir_im_off + total];

    if backend.is_scalar() {
        simd_kernels::cmac_fdl_range_scalar(
            acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, p_total, bins, ring_start, part_start,
            p_end,
        );
    } else {
        simd_kernels::cmac_fdl_range_simd(
            backend.level(),
            acc_re,
            acc_im,
            fdl_re,
            fdl_im,
            ir_re,
            ir_im,
            p_total,
            bins,
            ring_start,
            part_start,
            p_end,
        );
    }
}

/// Executes inverse IFFT steps `step_start..step_end` in-place inside `acc_re/im` and, when
/// `commit_output` is `true`, commits the valid OLS second half `[B_s..2*B_s]` into the
/// power-of-two `2 * B_s` output delay ring using branchless bitmask indexing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fdl_stage_run_ifft_steps<F: FftBackend>(
    ws: &mut [f32],
    st: &StageLayout,
    time_scratch_off: usize,
    fft_scratch_off: usize,
    max_fft_scratch: usize,
    step_start: usize,
    step_end: usize,
    commit_output: bool,
    delay_write_pos: &mut usize,
    fft: &F,
) -> Result<(), ConvError> {
    if step_start >= step_end {
        return Ok(());
    }

    let b = st.block_size;
    let n = st.fft_size;
    let bins = st.bins;
    let mask = st.delay_ring_mask;

    if st.active_partitions == 0 {
        if commit_output {
            for k in 0..b {
                let idx = (*delay_write_pos + k) & mask;
                ws[st.delay_ring_off + idx] = 0.0;
            }
            *delay_write_pos += b;
        }
        return Ok(());
    }

    let fft_enum = FftSize::from_len(n)?;
    if step_start == 0 {
        simd_kernels::flush_tiny_in_place(&mut ws[st.acc_re_off..st.acc_re_off + bins]);
        simd_kernels::flush_tiny_in_place(&mut ws[st.acc_im_off..st.acc_im_off + bins]);
    }

    // Disjoint mutable borrows: acc_re < acc_im < time_scratch <= fft_scratch.
    let (before_im, from_im) = ws.split_at_mut(st.acc_im_off);
    let (im_region, from_time) = from_im.split_at_mut(time_scratch_off - st.acc_im_off);
    let (time_slice, fft_sc_slice) = from_time.split_at_mut(fft_scratch_off - time_scratch_off);
    let acc_re = &mut before_im[st.acc_re_off..st.acc_re_off + bins];
    let acc_im = &mut im_region[..bins];
    let time_out = &mut time_slice[..n];
    let sc = &mut fft_sc_slice[..max_fft_scratch];

    if step_start == 0 && commit_output {
        fft.rfft_inverse(fft_enum, acc_re, acc_im, time_out, sc)?;
    } else {
        for step in step_start..step_end {
            fft.rfft_inverse_step(fft_enum, step, acc_re, acc_im, time_out, sc)?;
        }
    }

    if commit_output {
        for k in 0..b {
            let sample = ws[time_scratch_off + b + k];
            let idx = (*delay_write_pos + k) & mask;
            ws[st.delay_ring_off + idx] = sample;
        }
        *delay_write_pos += b;
    }

    Ok(())
}
