// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Real-time streaming execution (`process_sample`, `process_block`, staged FDL steps)
//! for [`Q15NonUniformConvolver`].

use super::{Q15NonUniformConvolver, RING_FRAC_BITS, ring_load, ring_store};
use crate::dsp::fixed::fft_q31::{
    Q31FftState, acc_i64_to_q31_spectrum_in_place, q31_irfft_sample, q31_irfft_step, q31_rfft_step,
    q31_spectrum_to_q15, scale_rne_sat,
};
use crate::dsp::fixed::q15::round_even_sat_q15_from_i64;
use crate::dsp::fixed::spectral::{cmac_guard_bits, cmac_partition, exp_to_word};
use crate::error::ConvError;
use crate::plan::StageWorkItem;

/// Runs forward-transform `steps` of one FDL stage in place inside its accumulator region
/// (`acc_off`, `8 * bins` words) from the shared overlap-save window at `time_off`, and on the
/// last step stores the Q1.15 BFP spectrum at `re_off` / `im_off`, returning its exponent.
/// Inlined into the caller, which keeps only the offsets it needs live (no stage-layout copy),
/// so the per-sample call chain stays shallow on RV32.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rfft_steps_into_slot(
    ws: &mut [i16],
    state: &mut Q31FftState,
    n: usize,
    steps: core::ops::Range<usize>,
    time_off: usize,
    acc_off: usize,
    re_off: usize,
    im_off: usize,
) -> Option<i32> {
    let bins = n / 2 + 1;
    let mut finished = None;
    for step in steps {
        let (head, from_acc) = ws.split_at_mut(acc_off);
        let (acc, from_time) = from_acc.split_at_mut(time_off - acc_off);
        let time_in = &from_time[..n];
        if let Some(e) = q31_rfft_step(
            n,
            step,
            |i| time_in[i] as i32,
            -15,
            &mut acc[..8 * bins],
            state,
        ) {
            let (lo, hi) = head.split_at_mut(im_off);
            finished = Some(q31_spectrum_to_q15(
                &acc[..8 * bins],
                n,
                e,
                &mut lo[re_off..re_off + bins],
                &mut hi[..bins],
            ));
        }
    }
    finished
}

impl<'a> Q15NonUniformConvolver<'a> {
    /// Processes an arbitrary-length block of Q1.15 samples (`input.len() == output.len()`).
    #[inline]
    pub fn process_block(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        if input.len() != output.len() {
            return Err(ConvError::MismatchedBufferLength {
                expected: input.len(),
                actual: output.len(),
            });
        }
        for (&x, y) in input.iter().zip(output.iter_mut()) {
            *y = self.process_sample(x)?;
        }
        Ok(())
    }

    /// Processes a single Q1.15 sample with zero algorithmic latency.
    pub fn process_sample(&mut self, x: i16) -> Result<i16, ConvError> {
        let in_write_pos = self.shared_in_write_pos;
        if self.shared_in_len > 0 {
            self.workspace[self.shared_in_off + in_write_pos] = x;
        }

        // Accumulate every stage at Q2.30 and round to Q1.15 exactly once (convergent RNE).
        let mut sum: i64 = 0;

        for idx in 0..self.stage_count {
            if self.stages[idx].kind == 0 {
                let st = &mut self.stages[idx];
                if st.direct_active_len > 0 {
                    let len = st.direct_len;
                    let active = st.direct_active_len;
                    let head = st.direct_head;
                    self.workspace[st.direct_hist_off + head] = x;

                    let first_seg = (head + 1).min(active);
                    let mut acc = 0i64;
                    for k in 0..first_seg {
                        acc += (self.workspace[st.direct_coeffs_off + k] as i64)
                            * (self.workspace[st.direct_hist_off + head - k] as i64);
                    }
                    let rem = active - first_seg;
                    if rem > 0 {
                        let mut h_idx = len - 1;
                        for k in first_seg..active {
                            acc += (self.workspace[st.direct_coeffs_off + k] as i64)
                                * (self.workspace[st.direct_hist_off + h_idx] as i64);
                            h_idx = h_idx.saturating_sub(1);
                        }
                    }
                    st.direct_head = if head + 1 == len { 0 } else { head + 1 };
                    sum += acc;
                }
            } else {
                let read_pos = self.scheduler.stage_state(idx).delay_read_pos;
                let ring_idx = read_pos & self.stages[idx].delay_ring_mask;
                let off = self.stages[idx].delay_ring_off + 2 * ring_idx;
                let y_stage = ring_load(self.workspace, off);
                ring_store(self.workspace, off, 0);
                self.scheduler.stage_state_mut(idx).delay_read_pos = read_pos + 1;
                sum += (y_stage as i64) << (15 - RING_FRAC_BITS);

                let steps = self.stages[idx].fft_steps;
                let work = self
                    .scheduler
                    .on_fdl_sample_with_steps(idx, &self.plan, steps, steps);
                match work {
                    StageWorkItem::None => {}
                    StageWorkItem::RfftSteps {
                        step_start,
                        step_end,
                        finish_rfft,
                    } => {
                        self.fdl_run_rfft_steps(
                            idx,
                            in_write_pos,
                            step_start,
                            step_end,
                            finish_rfft,
                        );
                    }
                    StageWorkItem::ContinueCmac {
                        part_start,
                        part_end,
                        finish_ifft,
                    } => {
                        self.fdl_run_cmac(idx, part_start, part_end);
                        if finish_ifft {
                            self.fdl_run_ifft_steps(idx, 0, steps, true);
                        }
                    }
                    StageWorkItem::IfftSteps {
                        step_start,
                        step_end,
                        commit_output,
                    } => {
                        self.fdl_run_ifft_steps(idx, step_start, step_end, commit_output);
                    }
                    StageWorkItem::CombinedSlice {
                        rfft_start,
                        rfft_end,
                        finish_rfft,
                        cmac_start,
                        cmac_end,
                        ifft_start,
                        ifft_end,
                        commit_output,
                    } => {
                        if rfft_start < rfft_end {
                            self.fdl_run_rfft_steps(
                                idx,
                                in_write_pos,
                                rfft_start,
                                rfft_end,
                                finish_rfft,
                            );
                        }
                        if cmac_start < cmac_end {
                            self.fdl_run_cmac(idx, cmac_start, cmac_end);
                        }
                        if ifft_start < ifft_end {
                            self.fdl_run_ifft_steps(idx, ifft_start, ifft_end, commit_output);
                        }
                    }
                }
            }
        }

        if self.shared_in_len > 0 {
            let next = in_write_pos + 1;
            self.shared_in_write_pos = if next == self.shared_in_len { 0 } else { next };
        }
        self.scheduler.advance_sample();
        let (y, sat) = round_even_sat_q15_from_i64(sum);
        if sat {
            self.saturation_count = self.saturation_count.saturating_add(1);
        }
        Ok(y)
    }

    #[inline]
    fn copy_shared_input_window(&mut self, in_write_pos: usize, defer_samples: usize, n: usize) {
        let len = self.shared_in_len;
        let off = self.shared_in_off;
        let window_age = (n - 1) + defer_samples;
        let start = if in_write_pos >= window_age {
            in_write_pos - window_age
        } else {
            in_write_pos + len - window_age
        };
        let first = (len - start).min(n);
        self.workspace
            .copy_within(off + start..off + start + first, self.time_scratch_off);
        if first < n {
            self.workspace
                .copy_within(off..off + (n - first), self.time_scratch_off + first);
        }
    }

    fn fdl_run_rfft_steps(
        &mut self,
        idx: usize,
        in_write_pos: usize,
        step_start: usize,
        step_end: usize,
        finish_rfft: bool,
    ) {
        let active_p = self.stages[idx].active_partitions;
        if active_p == 0 || step_start >= step_end {
            return;
        }

        let n = self.stages[idx].fft_size;
        let bins = self.stages[idx].bins;
        let p_total = self.stages[idx].num_partitions;
        let defer_samples = self.stages[idx].defer_samples;

        if step_start == 0 {
            let next_head = if self.stages[idx].fdl_head + 1 == p_total {
                0
            } else {
                self.stages[idx].fdl_head + 1
            };
            self.stages[idx].fdl_head = next_head;
            self.copy_shared_input_window(in_write_pos, defer_samples, n);
        }

        let slot = self.stages[idx].fdl_head;
        let fdl_re_off = self.stages[idx].fdl_re_off;
        let fdl_exp_off = self.stages[idx].fdl_exp_off;
        let acc_off = self.stages[idx].acc_re_off;

        let finished_exp = rfft_steps_into_slot(
            self.workspace,
            &mut self.rfft_state[idx],
            n,
            step_start..step_end,
            self.time_scratch_off,
            acc_off,
            fdl_re_off + slot * bins,
            self.stages[idx].fdl_im_off + slot * bins,
        );

        if finish_rfft {
            if let Some(x_exp) = finished_exp {
                self.workspace[fdl_exp_off + slot] = exp_to_word(x_exp);
            }
            let ir_exp_off = self.stages[idx].ir_exp_off;
            let mut max_exp = i32::MIN;
            for p in 0..active_p {
                let s = if slot >= p {
                    slot - p
                } else {
                    slot + p_total - p
                };
                let pe = (self.workspace[fdl_exp_off + s] as i32)
                    + (self.workspace[ir_exp_off + p] as i32);
                if pe > max_exp {
                    max_exp = pe;
                }
            }
            self.acc_max_exp[idx] = max_exp;
            self.workspace[acc_off..acc_off + 8 * bins].fill(0);
        }
    }

    fn fdl_run_cmac(&mut self, idx: usize, part_start: usize, part_end: usize) {
        let st = self.stages[idx];
        let bins = st.bins;
        let p_total = st.num_partitions;
        let max_exp = self.acc_max_exp[idx];
        let p_end = part_end.min(st.active_partitions);

        if max_exp == i32::MIN || part_start >= p_end {
            return;
        }

        let guard = cmac_guard_bits(st.active_partitions) as i32;
        for p in part_start..p_end {
            let s = if st.fdl_head >= p {
                st.fdl_head - p
            } else {
                st.fdl_head + p_total - p
            };
            let pe = (self.workspace[st.fdl_exp_off + s] as i32)
                + (self.workspace[st.ir_exp_off + p] as i32);
            cmac_partition(
                self.workspace,
                st.acc_re_off,
                bins,
                st.fdl_re_off + s * bins,
                st.fdl_im_off + s * bins,
                st.ir_re_off + p * bins,
                st.ir_im_off + p * bins,
                guard - (max_exp - pe),
            );
        }
    }

    fn fdl_run_ifft_steps(
        &mut self,
        idx: usize,
        step_start: usize,
        step_end: usize,
        commit_output: bool,
    ) {
        if step_start >= step_end {
            return;
        }

        let st = self.stages[idx];
        let b = st.block_size;
        let n = st.fft_size;
        let bins = st.bins;
        let mask = st.delay_ring_mask;
        let max_exp = self.acc_max_exp[idx];
        let wp = self.scheduler.stage_state(idx).delay_write_pos;

        if max_exp == i32::MIN || st.active_partitions == 0 {
            if commit_output {
                for k in 0..b {
                    let r = (wp + k) & mask;
                    ring_store(self.workspace, st.delay_ring_off + 2 * r, 0);
                }
                self.scheduler.stage_state_mut(idx).delay_write_pos = wp + b;
            }
            return;
        }

        let (before_ring, from_ring) = self.workspace.split_at_mut(st.delay_ring_off);
        let acc = &mut before_ring[st.acc_re_off..st.acc_re_off + 8 * bins];
        let delay_ring = &mut from_ring[..2 * st.delay_ring_len];
        let mut e_x = 0;
        if step_start == 0 {
            let guard = cmac_guard_bits(st.active_partitions) as i32;
            e_x = acc_i64_to_q31_spectrum_in_place(acc, bins, max_exp - 30 - guard).unwrap_or(0);
        }

        let mut total_sats = 0u64;
        for step in step_start..step_end {
            if let Some(e_t) = q31_irfft_step(n, step, e_x, acc, &mut self.ifft_state[idx]) {
                let sh = e_t + 15 + RING_FRAC_BITS as i32;
                for k in 0..b {
                    let (v, sat) = scale_rne_sat(
                        q31_irfft_sample(acc, n, b + k),
                        sh,
                        i32::MIN as i64,
                        i32::MAX as i64,
                    );
                    total_sats += sat as u64;
                    let r = (wp + k) & mask;
                    ring_store(delay_ring, 2 * r, v as i32);
                }
                break;
            }
        }
        self.saturation_count = self.saturation_count.saturating_add(total_sats);

        if commit_output {
            self.scheduler.stage_state_mut(idx).delay_write_pos = wp + b;
        }
    }
}
