// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Engine selection of the automatic layer: one cost model per target, evaluated in `const fn`.
//!
//! For a filter of `taps` coefficients and a host callback of `L` samples, every candidate engine
//! gets two predictions, both per callback and in the time unit of its [`SelectionProfile`]
//! (nanoseconds on desktop profiles, CPU cycles on microcontroller profiles; only ratios matter):
//!
//! - the **mean** cost of a callback, and
//! - the **worst** callback of the schedule, which is what a real-time deadline sees.
//!
//! Costs are integers in `1 / COST_SCALE` of that unit and every factor is per-mille: the selection
//! runs on integer arithmetic only (the `f64` kernel tables are converted at compile time), so a
//! target without an FPU links no soft-float routine for it.

mod eval;
mod profiles;

use crate::plan::CostModel;

pub(crate) use eval::hybrid_block_cap;
#[cfg(not(rtconv_no_fpu))]
pub(crate) use profiles::planner_model_f32;

/// Callback length assumed when the caller gives no hint.
pub const DEFAULT_CALLBACK_LEN: usize = 64;
/// Longest callback accepted by [`Hints::callback_len`].
pub const MAX_CALLBACK_LEN: usize = 8192;

/// What the automatic layer minimizes when it picks an engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// Minimize the predicted worst callback (ties within 5 % go to the lower mean). The default:
    /// it is the quantity a real-time deadline depends on.
    WorstCallback,
    /// Minimize the predicted mean cost per callback. For systems with deep buffering or other
    /// work to interleave, where a late callback is absorbed.
    MeanLoad,
}

/// Optional facts about the environment the engine will run in. Every field has a default that
/// reproduces the zero-configuration behavior, so a caller that knows nothing passes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hints {
    /// Longest callback the host delivers, in samples (`1..=`[`MAX_CALLBACK_LEN`]). It decides how
    /// much work an engine can hide between callbacks and the causal clearance of the non-uniform
    /// plans. Default [`DEFAULT_CALLBACK_LEN`].
    pub callback_len: usize,
    /// Sample rate of the real-time stream, when known. If the FIR artifact declares a different
    /// rate, preparation fails with [`crate::ConvError::SampleRateMismatch`].
    pub stream_rate: Option<u32>,
    /// What to minimize. Default [`Objective::WorstCallback`].
    pub objective: Objective,
}

impl Hints {
    /// No hints: 64-sample callbacks, unknown stream rate, worst-callback objective.
    pub const DEFAULT: Self = Self {
        callback_len: DEFAULT_CALLBACK_LEN,
        stream_rate: None,
        objective: Objective::WorstCallback,
    };

    /// Same hints with the callback length set.
    pub const fn with_callback_len(mut self, callback_len: usize) -> Self {
        self.callback_len = callback_len;
        self
    }

    /// Same hints with the stream sample rate set.
    pub const fn with_stream_rate(mut self, hz: u32) -> Self {
        self.stream_rate = Some(hz);
        self
    }

    /// Same hints with the objective set.
    pub const fn with_objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self
    }

    /// `callback_len` clamped into the supported range (`0` becomes `1`).
    pub(crate) const fn callback(&self) -> usize {
        if self.callback_len == 0 {
            1
        } else if self.callback_len > MAX_CALLBACK_LEN {
            MAX_CALLBACK_LEN
        } else {
            self.callback_len
        }
    }

    /// `true` if the hints are inside the supported range.
    pub(crate) const fn is_valid(&self) -> bool {
        self.callback_len >= 1 && self.callback_len <= MAX_CALLBACK_LEN
    }
}

impl Default for Hints {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Evidence behind the constants of a [`SelectionProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// Measured on the target silicon (cycle counter), recorded in `hardware/*/measurements/`.
    DeviceVerified,
    /// Measured on a development host only, recorded in `docs/measurements/`; not a claim about
    /// other CPUs of the same ISA level.
    HostOnly,
    /// Derived from operation counts or from another target; not measured on this one.
    Estimate,
}

/// Fixed-point scale of every cost and every factor of a profile.
pub const COST_SCALE: u64 = 10_000;

/// Kernel costs per block size `32, 64, ..., 8192` in `1 / COST_SCALE` of the time unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelCosts {
    /// Forward real FFT of `2B` points.
    pub fft: [u64; 9],
    /// Inverse real FFT of `2B` points.
    pub ifft: [u64; 9],
    /// First-partition spectral multiply.
    pub cmul: [u64; 9],
    /// Further-partition spectral multiply-accumulate.
    pub cmac: [u64; 9],
    /// Overlap-add or output commit of `B` samples.
    pub add: [u64; 9],
    /// One multiply-accumulate of the direct engine.
    pub direct_mac: u64,
}

const fn scaled(v: f64) -> u64 {
    (v * COST_SCALE as f64 + 0.5) as u64
}

const fn scaled_table(t: &[f64; 9]) -> [u64; 9] {
    let mut out = [0u64; 9];
    let mut k = 0;
    while k < 9 {
        out[k] = scaled(t[k]);
        k += 1;
    }
    out
}

impl KernelCosts {
    /// Integer image of `model`, evaluated at compile time.
    pub const fn from_model(model: &CostModel) -> Self {
        Self {
            fft: scaled_table(&model.t_fft),
            ifft: scaled_table(&model.t_ifft),
            cmul: scaled_table(&model.t_cmul),
            cmac: scaled_table(&model.t_cmac),
            add: scaled_table(&model.t_add),
            direct_mac: scaled(model.t_direct_mac),
        }
    }
}

/// Costs of the engines as wholes, beyond the isolated kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineCosts {
    /// Fixed cost of one direct-engine call (per callback).
    pub direct_call: u64,
    /// Cost per output sample of the direct engine beyond its multiply-accumulates.
    pub direct_sample: u64,
    /// Worst callback / mean ratio of the direct engine.
    pub w_direct: u64,
    /// Fixed cost of one hybrid callback beyond its head and tail.
    pub hybrid_call: u64,
    /// Fixed cost of one NUPC callback.
    pub nupc_call: u64,
    /// Cost per output sample of the NUPC scheduler and rings.
    pub nupc_sample: u64,
    /// Ratio of the measured NUPC cost to the closed-form template cost.
    pub nupc_scale: u64,
    /// Worst / predicted-worst ratio of the hybrid engines.
    pub w_hybrid: u64,
    /// Correction of the hybrid tail cost per block size (`32, 64, ..., 8192`).
    pub b_scale: [u64; 9],
    /// Worst callback / mean ratio of the NUPC with two and with three FDL stages.
    pub w_nupc: [u64; 2],
    /// Correction of the spectral multiply-accumulate cost of a hybrid tail with `P` partitions.
    pub p_scale: [u64; 14],
    /// Shortest filter for which the non-uniform engine is a candidate.
    pub nupc_min_taps: [usize; 2],
    /// Block size of the last FDL stage of the three-stage NUPC template.
    pub nupc_last_block: usize,
}

/// The cost model of one target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionProfile {
    /// Short label.
    pub name: &'static str,
    /// How far the constants can be trusted.
    pub provenance: Provenance,
    /// Kernel costs per block size.
    pub kernels: KernelCosts,
    /// Engine-level terms.
    pub engine: EngineCosts,
}

/// Predicted cost of one candidate, per callback of `L` samples, in `1 / COST_SCALE` units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    /// Mean cost of a callback.
    pub mean: u64,
    /// Cost of the worst callback of the schedule.
    pub worst: u64,
}

impl Cost {
    /// Mean cost in the profile's time unit.
    pub fn mean_units(&self) -> f64 {
        self.mean as f64 / COST_SCALE as f64
    }

    /// Worst-callback cost in the profile's time unit.
    pub fn worst_units(&self) -> f64 {
        self.worst as f64 / COST_SCALE as f64
    }
}
