// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wefers (2015) Block-Mode Viterbi Optimizer (§6.5 / §6.12 / Appendix A.2 validation).

use super::cost_model::block_size_index;
use super::{
    CostModel, OPTIMIZER_BLOCK_SIZES, OptimizerScratchCell, SKIP_MARK, read_packed_u32,
    write_packed_u32,
};
use crate::error::ConvError;
use crate::plan::spec::MAX_NONUNIFORM_STAGES;

/// Block-mode clearance restriction policy matching Wefers (2015) §6.5.3–§6.5.4 and Appendix A.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockModePolicy {
    /// Minimal-load causal partitions (`clearance(i) >= 0`, Eq. 6.41–6.42; Appendix A.2.1–A.2.3).
    MinLoad,
    /// §6.5.4 prose Strategy 1 (`clearance(i) >= L_i / B - 1`, i.e. `timespan(i) >= L_i / B`).
    Strategy1Prose,
    /// Appendix A.2.4 table variant 1 (`clearance(i) >= 2 * L_i / B - 1`).
    Strategy1TableA24,
    /// §6.5.4 prose Strategy 2 (`2 <= P_0 <= 4` when `N > 4B`, `timespan >= 2 / 4 / 8` for
    /// `{2B, 4B}` / `{8B..=64B}` / `> 64B`).
    Strategy2Prose,
    /// Appendix A.2.5 & §6.12 table variant 2 (`P_0 = 2` for multi-segment partitions `N > 4B`,
    /// `timespan >= 2 / 4 / 8` for `{2B, 4B}` / `{8B, 16B, 32B}` / `>= 64B`). Reproduces
    /// `(128^2 256^4 1024^8 8192^10)` at `240.4` cycles/sample for `N = 88,200, B = 128`.
    Strategy2TableA25,
}

/// One segment in a block-mode NUPOLS partition (Wefers Eq. 6.1–6.4, 6.24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockModeSegment {
    /// Sub-filter length `L_i = B_i`.
    pub block_size: usize,
    /// Partition multiplicity `P_i >= 1`.
    pub partitions: usize,
    /// Starting tap offset `offset(i)` in samples.
    pub offset_samples: usize,
    /// Block-mode clearance in stream cycles `offset(i)/B - L_i/B + 1` (Eq. 6.24, 6.41).
    pub clearance_cycles: usize,
}

/// Result of [`optimize_block_mode`] (stack-allocated, zero heap).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockModePartition {
    segments: [BlockModeSegment; MAX_NONUNIFORM_STAGES],
    segment_count: usize,
    /// Total impulse response taps covered (`>= target_ir_len`).
    pub covered_len: usize,
    /// Stream block length `B`.
    pub stream_block_size: usize,
    /// Total cost per output sample under the supplied [`CostModel`] (Wefers Eq. 6.12).
    pub cost_per_sample: f64,
}

impl BlockModePartition {
    /// Optimal ordered segments `P_opt = (L_0^{P_0}, ..., L_{M-1}^{P_{M-1}})`.
    #[inline]
    pub fn segments(&self) -> &[BlockModeSegment] {
        &self.segments[..self.segment_count]
    }
}

/// Exact number of [`OptimizerScratchCell`] elements required by [`optimize_block_mode`].
pub const fn block_mode_scratch_len(
    ir_len: usize,
    stream_block_size: usize,
    max_block_size: usize,
) -> usize {
    if ir_len == 0 || stream_block_size == 0 || max_block_size < stream_block_size {
        return 0;
    }
    let Some(base_idx) = block_size_index(stream_block_size) else {
        return 0;
    };
    let Some(max_idx) = block_size_index(max_block_size) else {
        return 0;
    };
    let levels = max_idx - base_idx + 1;
    let u_target = ir_len.div_ceil(stream_block_size);
    let u_max = u_target + max_block_size / stream_block_size;
    let cols = u_max + 1;
    3 * cols + cols.div_ceil(2) + (levels * cols).div_ceil(2)
}

/// Solves Wefers' (2015) block-mode NUPOLS optimization problem (§6.5.2–§6.5.4, Eq. 6.40–6.46)
/// with stream block length `B = stream_block_size` (framing latency `B`), zero heap allocation.
pub fn optimize_block_mode(
    ir_len: usize,
    stream_block_size: usize,
    max_block_size: usize,
    cost_model: &CostModel,
    policy: BlockModePolicy,
    scratch: &mut [OptimizerScratchCell],
) -> Result<BlockModePartition, ConvError> {
    if ir_len == 0 || max_block_size < stream_block_size {
        return Err(ConvError::InvalidNonUniformConfig);
    }
    let base_idx = block_size_index(stream_block_size).ok_or(ConvError::UnsupportedFftSize {
        fft_size: stream_block_size.saturating_mul(2),
    })?;
    let max_idx = block_size_index(max_block_size).ok_or(ConvError::UnsupportedFftSize {
        fft_size: max_block_size.saturating_mul(2),
    })?;
    cost_model.validate()?;

    let levels = max_idx - base_idx + 1;
    let u_target = ir_len.div_ceil(stream_block_size);
    let u_max = u_target + max_block_size / stream_block_size;
    let cols = u_max + 1;

    let required = block_mode_scratch_len(ir_len, stream_block_size, max_block_size);
    if scratch.len() < required {
        return Err(ConvError::WorkspaceTooSmall {
            required,
            provided: scratch.len(),
        });
    }

    let (dp, rest) = scratch.split_at_mut(cols);
    let (new_dp, rest) = rest.split_at_mut(cols);
    let (f_val, rest) = rest.split_at_mut(cols);
    let (f_start, rest) = rest.split_at_mut(cols.div_ceil(2));
    let bp = &mut rest[..(levels * cols).div_ceil(2)];

    for c in dp.iter_mut() {
        *c = OptimizerScratchCell::from_f64(f64::INFINITY);
    }
    for u in 0..cols {
        write_packed_u32(bp, u, SKIP_MARK);
    }

    let open_0 = (cost_model.t_fft[base_idx]
        + cost_model.t_cmul[base_idx]
        + cost_model.t_ifft[base_idx]
        + cost_model.t_add[base_idx])
        / (stream_block_size as f64);
    let rep_0 = cost_model.t_cmac[base_idx] / (stream_block_size as f64);

    let (p0_min, p0_max) = match policy {
        BlockModePolicy::Strategy2Prose if ir_len > 4 * stream_block_size => (2, 4.min(u_max)),
        BlockModePolicy::Strategy2TableA25 if ir_len > 4 * stream_block_size => (2, 2.min(u_max)),
        BlockModePolicy::Strategy2Prose | BlockModePolicy::Strategy2TableA25 => (1, 4.min(u_max)),
        _ => (1, u_max),
    };
    for (offset, cell) in dp[p0_min..=p0_max].iter_mut().enumerate() {
        let p = p0_min + offset;
        *cell = OptimizerScratchCell::from_f64(open_0 + (p - 1) as f64 * rep_0);
        write_packed_u32(bp, p, 0);
    }

    for rel in 1..levels {
        let k = base_idx + rel;
        let l_k = OPTIMIZER_BLOCK_SIZES[k];
        let step = l_k / stream_block_size;
        let open_c = (cost_model.t_fft[k]
            + cost_model.t_cmul[k]
            + cost_model.t_ifft[k]
            + cost_model.t_add[k])
            / (l_k as f64);
        let rep_c = cost_model.t_cmac[k] / (l_k as f64);

        let c_min = match policy {
            BlockModePolicy::MinLoad => 0,
            BlockModePolicy::Strategy1Prose => step - 1,
            BlockModePolicy::Strategy1TableA24 => 2 * step - 1,
            BlockModePolicy::Strategy2Prose => {
                if step <= 4 {
                    1
                } else if step <= 64 {
                    3
                } else {
                    7
                }
            }
            BlockModePolicy::Strategy2TableA25 => {
                if step <= 4 {
                    1
                } else if step <= 32 {
                    3
                } else {
                    7
                }
            }
        };
        let u0_min = c_min + step - 1;

        new_dp.copy_from_slice(dp);
        let bp_base = rel * cols;
        for (u, cell) in f_val[..cols].iter_mut().enumerate() {
            *cell = OptimizerScratchCell::from_f64(f64::INFINITY);
            write_packed_u32(f_start, u, SKIP_MARK);
            write_packed_u32(bp, bp_base + u, SKIP_MARK);
        }

        for u in step..=u_max {
            let u_prev = u - step;
            let mut best = f64::INFINITY;
            let mut best_st = SKIP_MARK;

            if u_prev >= u0_min {
                let pv = dp[u_prev].as_f64();
                if pv.is_finite() {
                    let cand = pv + open_c;
                    if cand < best {
                        best = cand;
                        best_st = u_prev as u32;
                    }
                }
            }
            let fv = f_val[u_prev].as_f64();
            if fv.is_finite() {
                let cand = fv + rep_c;
                if cand < best {
                    best = cand;
                    best_st = read_packed_u32(f_start, u_prev);
                }
            }

            f_val[u] = OptimizerScratchCell::from_f64(best);
            write_packed_u32(f_start, u, best_st);

            if best < new_dp[u].as_f64() {
                new_dp[u] = OptimizerScratchCell::from_f64(best);
                write_packed_u32(bp, bp_base + u, best_st);
            }
        }
        dp.copy_from_slice(new_dp);
    }

    let mut best_u = u_target;
    let mut best_cost = f64::INFINITY;
    for (offset, cell) in dp[u_target..=u_max].iter().enumerate() {
        let c = cell.as_f64();
        if c < best_cost {
            best_cost = c;
            best_u = u_target + offset;
        }
    }
    if !best_cost.is_finite() {
        return Err(ConvError::InvalidNonUniformConfig);
    }

    let mut rev_segs = [BlockModeSegment {
        block_size: 0,
        partitions: 0,
        offset_samples: 0,
        clearance_cycles: 0,
    }; MAX_NONUNIFORM_STAGES];
    let mut count = 0usize;
    let mut u = best_u;
    for rel in (0..levels).rev() {
        let u0 = read_packed_u32(bp, rel * cols + u);
        if u0 != SKIP_MARK {
            let u0 = u0 as usize;
            let l_k = OPTIMIZER_BLOCK_SIZES[base_idx + rel];
            let step = l_k / stream_block_size;
            if count >= MAX_NONUNIFORM_STAGES {
                return Err(ConvError::InvalidNonUniformConfig);
            }
            rev_segs[count] = BlockModeSegment {
                block_size: l_k,
                partitions: (u - u0) / step,
                offset_samples: u0 * stream_block_size,
                clearance_cycles: u0 + 1 - step,
            };
            count += 1;
            u = u0;
        }
    }

    let mut segments = [BlockModeSegment {
        block_size: 0,
        partitions: 0,
        offset_samples: 0,
        clearance_cycles: 0,
    }; MAX_NONUNIFORM_STAGES];
    for i in 0..count {
        segments[i] = rev_segs[count - 1 - i];
    }

    Ok(BlockModePartition {
        segments,
        segment_count: count,
        covered_len: best_u * stream_block_size,
        stream_block_size,
        cost_per_sample: best_cost,
    })
}
