// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Planning Plane for Non-Uniform Partitioned Convolution (NUPC).
//!
//! Representation-independent (`f32` and fixed-point `Q15` share this exact planner).
//! Validates causal zero-latency stage alignment (`ir_offset >= block_size` for FDL stages),
//! contiguity, FFT block sizes, slack windows, and admission-control budgets before streaming.

mod budget;

use crate::dsp::fft::FftSize;
use crate::error::ConvError;

pub(crate) use budget::fdl_stage_op_weights;
use budget::fdl_stage_worst_ops;

/// Maximum number of stages supported in a single [`NonUniformPlan`] (stack-allocated, zero heap).
pub const MAX_NONUNIFORM_STAGES: usize = 8;

/// Algorithm executed by a single NUPC stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonUniformStageKind {
    /// Time-domain direct FIR convolution (must start at `ir_offset == 0`, `block_size == 1`).
    Direct,
    /// Frequency-Domain Delay Line (50% overlap-save uniform partitions of length `block_size`).
    Fdl,
}

/// Caller-provided description of one impulse-response region in a NUPC plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonUniformStageConfig {
    /// Starting tap index `D_s` in the full impulse response `h[n]`.
    pub ir_offset: usize,
    /// Number of taps `L_s` covered by this stage.
    pub ir_len: usize,
    /// Partition block size `B_s`: `1` for Direct FIR head, or a supported power-of-two FDL
    /// block size in `32..=8192` (corresponding to FFT sizes `N64` through `N16384`).
    /// Note that fixed-point Q1.15 engines accept FDL block sizes up to `1024` (`N2048`).
    pub block_size: usize,
}

/// Top-level configuration for validating and building a [`NonUniformPlan`].
#[derive(Clone, Copy, Debug)]
pub struct NonUniformConfig<'a> {
    /// Maximum impulse response length supported by this plan.
    pub max_ir_len: usize,
    /// Maximum number of samples processed per host callback (used for budget and spread planning).
    pub host_block_max: usize,
    /// Contiguous, ordered list of IR stages covering `0..total_ir_len`.
    pub stages: &'a [NonUniformStageConfig],
}

/// Admission-control budget contract evaluated prior to streaming.
///
/// Estimates are deterministic upper bounds on memory and operation counts, **not**
/// formal hardware WCET proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonUniformBudget {
    /// Audio sample rate in Hz (e.g. `48_000`).
    pub sample_rate_hz: u32,
    /// Maximum frames processed per audio callback.
    pub max_frames_per_callback: usize,
    /// Nominal callback deadline in microseconds (informational; not a hardware WCET proof).
    pub deadline_us: u32,
    /// Maximum workspace memory in bytes permitted by the integrator (`0` = unchecked).
    pub max_memory_bytes: usize,
    /// Maximum estimated MAC/CMAC operations permitted per callback (`0` = unchecked).
    pub max_ops_per_callback: usize,
    /// Integrator-defined safety margin percentage (`0..=90`).
    pub safety_margin_percent: u8,
}

/// Result of evaluating a [`NonUniformPlan`] against an optional [`NonUniformBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetVerdict {
    /// All checked memory and operation bounds are within the declared budget.
    WithinKnownBounds,
    /// One or more checked limits exceed the declared budget (configuration rejected).
    Exceeded,
    /// No hard budget bounds were supplied or timing cannot be proved without hardware measurement.
    Unverified,
}

/// Validated, immutable description of a single NUPC stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonUniformStagePlan {
    /// Direct FIR or FDL stage.
    pub kind: NonUniformStageKind,
    /// Starting tap index `D_s` in `h[n]`.
    pub ir_offset: usize,
    /// Maximum tap count `L_s` allocated for this stage.
    pub ir_len: usize,
    /// Block size `B_s` (`1` for Direct, power-of-two `32..=8192` for FDL).
    pub block_size: usize,
    /// FFT size `N_s = 2 * B_s` (`0` for Direct).
    pub fft_size: usize,
    /// Number of uniform partitions `ceil(L_s / B_s)` (`0` for Direct).
    pub num_partitions: usize,
    /// Causal slack `D_s - B_s` in samples (`0` for Direct).
    /// Output produced at `t_ready = k * B_s` is read at `t_due = k * B_s + slack_samples`.
    pub slack_samples: usize,
    /// Number of spread sub-steps across which FDL CMAC work can be distributed (`>= 1`).
    pub spread_steps: usize,
}

impl NonUniformStagePlan {
    const fn empty() -> Self {
        Self {
            kind: NonUniformStageKind::Direct,
            ir_offset: 0,
            ir_len: 0,
            block_size: 1,
            fft_size: 0,
            num_partitions: 0,
            slack_samples: 0,
            spread_steps: 1,
        }
    }
}

/// Validated, stack-allocated NUPC execution plan shared by `f32` and fixed-point engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonUniformPlan {
    stages: [NonUniformStagePlan; MAX_NONUNIFORM_STAGES],
    stage_count: usize,
    max_ir_len: usize,
    host_block_max: usize,
    estimated_worst_ops_per_callback: usize,
}

impl NonUniformPlan {
    /// Validates a caller-provided [`NonUniformConfig`] and builds a [`NonUniformPlan`].
    ///
    /// Enforces:
    /// - `1..=MAX_NONUNIFORM_STAGES` stages, `max_ir_len > 0`, `host_block_max > 0`.
    /// - Contiguous coverage starting at `ir_offset == 0` with zero gaps or overlaps.
    /// - Strict zero-latency causality: every FDL stage requires `ir_offset >= block_size`.
    /// - Supported FDL block sizes: powers of two in `32..=8192` (`N64` through `N16384`).
    pub fn validate(config: NonUniformConfig<'_>) -> Result<Self, ConvError> {
        if config.max_ir_len == 0
            || config.host_block_max == 0
            || config.stages.is_empty()
            || config.stages.len() > MAX_NONUNIFORM_STAGES
        {
            return Err(ConvError::InvalidNonUniformConfig);
        }

        let mut stages = [NonUniformStagePlan::empty(); MAX_NONUNIFORM_STAGES];
        let mut cursor = 0usize;
        let mut worst_ops = 0usize;

        for (idx, st) in config.stages.iter().enumerate() {
            if st.ir_len == 0 || st.ir_offset != cursor {
                return Err(ConvError::InvalidNonUniformConfig);
            }
            let end = cursor
                .checked_add(st.ir_len)
                .ok_or(ConvError::ArithmeticOverflow)?;
            if end > config.max_ir_len {
                return Err(ConvError::InvalidNonUniformConfig);
            }

            let plan = if st.block_size == 1 {
                if st.ir_offset != 0 || idx != 0 {
                    return Err(ConvError::InvalidNonUniformConfig);
                }
                let ops = st
                    .ir_len
                    .checked_mul(config.host_block_max)
                    .ok_or(ConvError::ArithmeticOverflow)?;
                worst_ops = worst_ops
                    .checked_add(ops)
                    .ok_or(ConvError::ArithmeticOverflow)?;
                NonUniformStagePlan {
                    kind: NonUniformStageKind::Direct,
                    ir_offset: 0,
                    ir_len: st.ir_len,
                    block_size: 1,
                    fft_size: 0,
                    num_partitions: 0,
                    slack_samples: 0,
                    spread_steps: 1,
                }
            } else {
                let fft = FftSize::from_block_size(st.block_size)?;
                // Strict causal zero-latency condition: D_s >= B_s.
                if st.ir_offset < st.block_size {
                    return Err(ConvError::InvalidNonUniformConfig);
                }
                let fft_size = fft.len();
                let num_partitions = st.ir_len.div_ceil(st.block_size);
                let slack_samples = st.ir_offset - st.block_size;

                // Active time-distributed work slots per block across `W_eff + 1` samples
                // (`1` when `slack == 0`, up to `min(2 * log2(B) + P, W_eff + 1)` otherwise).
                let w_eff = slack_samples.min(st.block_size.saturating_sub(1));
                let span = w_eff + 1;
                let r_steps = st.block_size.trailing_zeros() as usize;
                let total_units = 2 * r_steps + num_partitions;
                let spread_steps = if slack_samples > 0 {
                    total_units.min(span).max(1)
                } else {
                    1
                };

                worst_ops = worst_ops
                    .checked_add(fdl_stage_worst_ops(
                        st.block_size,
                        num_partitions,
                        slack_samples,
                        config.host_block_max,
                    )?)
                    .ok_or(ConvError::ArithmeticOverflow)?;

                NonUniformStagePlan {
                    kind: NonUniformStageKind::Fdl,
                    ir_offset: st.ir_offset,
                    ir_len: st.ir_len,
                    block_size: st.block_size,
                    fft_size,
                    num_partitions,
                    slack_samples,
                    spread_steps,
                }
            };

            stages[idx] = plan;
            cursor = end;
        }

        if cursor == 0 {
            return Err(ConvError::InvalidNonUniformConfig);
        }

        Ok(Self {
            stages,
            stage_count: config.stages.len(),
            max_ir_len: config.max_ir_len,
            host_block_max: config.host_block_max,
            estimated_worst_ops_per_callback: worst_ops,
        })
    }

    /// Builds the recommended multi-stage NUPC profile using the crate's verified FFT sizes
    /// (`Direct 0..32`, `FDL B=32 / N64 32..256`, `FDL B=64 / N128 256..1024`,
    /// `FDL B=128 / N256 1024..max_ir_len`), clipped cleanly to `max_ir_len`.
    pub fn default_profile(max_ir_len: usize, host_block_max: usize) -> Result<Self, ConvError> {
        if max_ir_len == 0 || host_block_max == 0 {
            return Err(ConvError::InvalidNonUniformConfig);
        }
        let mut cfgs = [NonUniformStageConfig {
            ir_offset: 0,
            ir_len: 0,
            block_size: 1,
        }; 4];
        let mut count = 0usize;

        let head = max_ir_len.min(32);
        cfgs[count] = NonUniformStageConfig {
            ir_offset: 0,
            ir_len: head,
            block_size: 1,
        };
        count += 1;

        if max_ir_len > 32 {
            let end = max_ir_len.min(256);
            cfgs[count] = NonUniformStageConfig {
                ir_offset: 32,
                ir_len: end - 32,
                block_size: 32,
            };
            count += 1;
        }
        if max_ir_len > 256 {
            let end = max_ir_len.min(1024);
            cfgs[count] = NonUniformStageConfig {
                ir_offset: 256,
                ir_len: end - 256,
                block_size: 64,
            };
            count += 1;
        }
        if max_ir_len > 1024 {
            cfgs[count] = NonUniformStageConfig {
                ir_offset: 1024,
                ir_len: max_ir_len - 1024,
                block_size: 128,
            };
            count += 1;
        }

        Self::validate(NonUniformConfig {
            max_ir_len,
            host_block_max,
            stages: &cfgs[..count],
        })
    }

    /// Validated stages in ascending `ir_offset` order.
    #[inline]
    pub fn stages(&self) -> &[NonUniformStagePlan] {
        &self.stages[..self.stage_count]
    }

    /// Number of active stages in the plan.
    #[inline]
    pub const fn stage_count(&self) -> usize {
        self.stage_count
    }

    /// Configured maximum impulse response length.
    #[inline]
    pub const fn max_ir_len(&self) -> usize {
        self.max_ir_len
    }

    /// Maximum host callback block size planned for.
    #[inline]
    pub const fn host_block_max(&self) -> usize {
        self.host_block_max
    }

    /// Direct FIR multiply-accumulate operations executed per input sample (`0` if no direct stage).
    #[inline]
    pub const fn direct_sample_ops(&self) -> usize {
        if self.stage_count > 0 && matches!(self.stages[0].kind, NonUniformStageKind::Direct) {
            self.stages[0].ir_len
        } else {
            0
        }
    }

    /// Conservative upper-bound estimate of real multiply-accumulate-equivalent operations
    /// (direct MACs, time-distributed FFT/IFFT stage operations and 4 MACs per complex MAC)
    /// that a single host callback of up to `host_block_max` samples can execute on the native
    /// staged engines (`SimdFft` / `RtFft` and fixed-point staged engines).
    /// This is an operation count, not a cycle count or a WCET proof.
    #[inline]
    pub const fn estimated_worst_ops_per_callback(&self) -> usize {
        self.estimated_worst_ops_per_callback
    }
}
