// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Real-time streaming execution (`process_sample`, `process_block`, staged FDL steps)
//! for [`Q31NonUniformConvolver`].

use super::{Q31NonUniformConvolver, RING_FRAC_BITS, ring_load, ring_store};
use crate::dsp::fixed::fft_q31::{
    acc_i64_to_q31_spectrum_in_place, q31_irfft_sample, q31_irfft_step, q31_rfft_step,
    q31_spectrum_to_i32, scale_rne_sat,
};
use crate::dsp::fixed::round_shift_even_i64;
use crate::dsp::fixed::spectral::cmac_partition_q31;
use crate::engine::direct::q31::round_sat_q31_sym;
use crate::error::ConvError;
use crate::plan::StageWorkItem;

impl<'a> Q31NonUniformConvolver<'a> {
    /// Processes an arbitrary-length block of Q1.31 samples (`input.len() == output.len()`).
    #[inline]
    pub fn process_block(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), ConvError> {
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

    /// Direct-head contribution in ring units (`2^-47`), exact `i64` MAC over the two
    /// contiguous history segments (no per-tap branch).
    #[inline]
    fn direct_stage(&mut self, idx: usize, x: i32) -> i64 {
        let st = &mut self.stages[idx];
        if st.direct_active_len == 0 {
            return 0;
        }
        let (len, active, head) = (st.direct_len, st.direct_active_len, st.direct_head);
        let (c_off, h_off, g) = (st.direct_coeffs_off, st.direct_hist_off, st.direct_shift);
        st.direct_head = if head + 1 == len { 0 } else { head + 1 };
        self.workspace[h_off + head] = x;
        let coeffs = &self.workspace[c_off..c_off + active];
        let hist = &self.workspace[h_off..h_off + len];
        let first = (head + 1).min(active);
        let mut acc = 0i64;
        for (&c, &v) in coeffs[..first].iter().zip(hist[..=head].iter().rev()) {
            acc += (c as i64 * v as i64) >> g;
        }
        for (&c, &v) in coeffs[first..].iter().zip(hist[head + 1..].iter().rev()) {
            acc += (c as i64 * v as i64) >> g;
        }
        let sh = 62 - g as i32 - RING_FRAC_BITS as i32;
        if sh > 0 {
            round_shift_even_i64(acc, sh as u32)
        } else {
            acc << (-sh) as u32
        }
    }

    /// Processes one Q1.31 sample with zero algorithmic latency.
    pub fn process_sample(&mut self, x: i32) -> Result<i32, ConvError> {
        let in_write_pos = self.shared_in_write_pos;
        if self.shared_in_len > 0 {
            self.workspace[self.shared_in_off + in_write_pos] = x;
        }
        let mut sum: i64 = 0;
        for idx in 0..self.stage_count {
            if self.stages[idx].kind == 0 {
                sum = sum.saturating_add(self.direct_stage(idx, x));
                continue;
            }
            let read_pos = self.scheduler.stage_state(idx).delay_read_pos;
            let off =
                self.stages[idx].delay_ring_off + 2 * (read_pos & self.stages[idx].delay_ring_mask);
            sum = sum.saturating_add(ring_load(self.workspace, off));
            ring_store(self.workspace, off, 0);
            self.scheduler.stage_state_mut(idx).delay_read_pos = read_pos + 1;

            let steps = self.stages[idx].fft_steps;
            match self
                .scheduler
                .on_fdl_sample_with_steps(idx, &self.plan, steps, steps)
            {
                StageWorkItem::None => {}
                StageWorkItem::RfftSteps {
                    step_start,
                    step_end,
                    finish_rfft,
                } => self.fdl_run_rfft_steps(idx, in_write_pos, step_start, step_end, finish_rfft),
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
                } => self.fdl_run_ifft_steps(idx, step_start, step_end, commit_output),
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
        if self.shared_in_len > 0 {
            let next = in_write_pos + 1;
            self.shared_in_write_pos = if next == self.shared_in_len { 0 } else { next };
        }
        self.scheduler.advance_sample();
        let (y, sat) = round_sat_q31_sym(sum, RING_FRAC_BITS - 31);
        self.saturation_count += sat as u64;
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
        if step_start == 0 {
            self.stages[idx].fdl_head = if self.stages[idx].fdl_head + 1 == p_total {
                0
            } else {
                self.stages[idx].fdl_head + 1
            };
            let defer = self.stages[idx].defer_samples;
            self.copy_shared_input_window(in_write_pos, defer, n);
        }
        let slot = self.stages[idx].fdl_head;
        let re_off = self.stages[idx].fdl_re_off + slot * bins;
        let im_off = self.stages[idx].fdl_im_off + slot * bins;
        let acc_off = self.stages[idx].acc_off;
        let fdl_exp_off = self.stages[idx].fdl_exp_off;
        let bits = self.stages[idx].bits;

        let mut finished = None;
        for step in step_start..step_end {
            let (head, from_acc) = self.workspace.split_at_mut(acc_off);
            let (acc, from_time) = from_acc.split_at_mut(self.time_scratch_off - acc_off);
            let time_in = &from_time[..n];
            let buf = &mut acc[..4 * bins];
            if let Some(e) =
                q31_rfft_step(n, step, |i| time_in[i], -31, buf, &mut self.rfft_state[idx])
            {
                let (lo, hi) = head.split_at_mut(im_off);
                finished = Some(q31_spectrum_to_i32(
                    buf,
                    n,
                    e,
                    bits,
                    &mut lo[re_off..re_off + bins],
                    &mut hi[..bins],
                ));
            }
        }

        if finish_rfft {
            if let Some(e) = finished {
                self.workspace[fdl_exp_off + slot] = e;
            }
            let ir_exp_off = self.stages[idx].ir_exp_off;
            let mut max_exp = i32::MIN;
            for p in 0..active_p {
                let s = if slot >= p {
                    slot - p
                } else {
                    slot + p_total - p
                };
                max_exp =
                    max_exp.max(self.workspace[fdl_exp_off + s] + self.workspace[ir_exp_off + p]);
            }
            self.acc_max_exp[idx] = max_exp;
            self.workspace[acc_off..acc_off + 4 * bins].fill(0);
        }
    }

    fn fdl_run_cmac(&mut self, idx: usize, part_start: usize, part_end: usize) {
        let st = &self.stages[idx];
        let (bins, p_total, slot) = (st.bins, st.num_partitions, st.fdl_head);
        let max_exp = self.acc_max_exp[idx];
        let p_end = part_end.min(st.active_partitions);
        if max_exp == i32::MIN || part_start >= p_end {
            return;
        }
        let (acc_off, fdl_exp_off, ir_exp_off) = (st.acc_off, st.fdl_exp_off, st.ir_exp_off);
        let (fdl_re, fdl_im, ir_re, ir_im) =
            (st.fdl_re_off, st.fdl_im_off, st.ir_re_off, st.ir_im_off);
        for p in part_start..p_end {
            let s = if slot >= p {
                slot - p
            } else {
                slot + p_total - p
            };
            let pe = self.workspace[fdl_exp_off + s] + self.workspace[ir_exp_off + p];
            cmac_partition_q31(
                self.workspace,
                acc_off,
                bins,
                fdl_re + s * bins,
                fdl_im + s * bins,
                ir_re + p * bins,
                ir_im + p * bins,
                (max_exp - pe) as u32,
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
        let st = &self.stages[idx];
        let (b, n, bins, mask) = (st.block_size, st.fft_size, st.bins, st.delay_ring_mask);
        let (acc_off, ring_off, ring_len) = (st.acc_off, st.delay_ring_off, st.delay_ring_len);
        let active = st.active_partitions;
        let max_exp = self.acc_max_exp[idx];
        let wp = self.scheduler.stage_state(idx).delay_write_pos;

        if max_exp == i32::MIN || active == 0 {
            if commit_output {
                for k in 0..b {
                    ring_store(self.workspace, ring_off + 2 * ((wp + k) & mask), 0);
                }
                self.scheduler.stage_state_mut(idx).delay_write_pos = wp + b;
            }
            return;
        }

        let (before_ring, from_ring) = self.workspace.split_at_mut(ring_off);
        let acc = &mut before_ring[acc_off..acc_off + 4 * bins];
        let ring = &mut from_ring[..2 * ring_len];
        let mut e_x = 0;
        if step_start == 0 {
            e_x = acc_i64_to_q31_spectrum_in_place(acc, bins, max_exp).unwrap_or(0);
        }
        let mut sats = 0u64;
        for step in step_start..step_end {
            if let Some(e_t) = q31_irfft_step(n, step, e_x, acc, &mut self.ifft_state[idx]) {
                let sh = e_t + RING_FRAC_BITS as i32;
                for k in 0..b {
                    let (v, sat) =
                        scale_rne_sat(q31_irfft_sample(acc, n, b + k), sh, i64::MIN, i64::MAX);
                    sats += sat as u64;
                    ring_store(ring, 2 * ((wp + k) & mask), v);
                }
                break;
            }
        }
        self.saturation_count = self.saturation_count.saturating_add(sats);
        if commit_output {
            self.scheduler.stage_state_mut(idx).delay_write_pos = wp + b;
        }
    }
}
