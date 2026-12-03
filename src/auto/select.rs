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
//! Costs are integers in `1 / COST_SCALE` of that unit and every factor is per-mille: the selection runs on
//! integer arithmetic only (the `f64` kernel tables are converted at compile time), so a target
//! without an FPU links no soft-float routine for it (checked by the binary guard of the ESP32-C6
//! harness).
//!
//! The objective ([`AutoObjective`]) decides which of the two is minimized. The default is the
//! worst callback: a partitioned engine that is cheaper on average but concentrates its FFTs in a
//! few callbacks (non-uniform partitions, a hybrid whose tail block is longer than the callback)
//! misses a deadline long before its mean load says it should.
//!
//! ## Candidates and their cost structure
//!
//! - **Direct**: `call + L * taps * t_mac` (affine: the fixed per-call part is measurable and not
//!   negligible below a few hundred taps).
//! - **Hybrid(`B`)** (`head_len = tail_block_size = B`): the direct head of `B` taps every
//!   callback, plus one tail step (`FFT + IFFT + first partition + P - 1` partitions) every `B`
//!   samples. With `B <= L` each callback runs `L / B` steps on average and up to `ceil(L / B)`
//!   whole steps in the worst callback (identical when `L` is a multiple of `B`).
//!   With `B > L` one callback in `B / L` runs the step: the `f32` engine spreads the extra
//!   partitions over the block (tail spreading) so that callback pays the transforms and one
//!   slice; the Q1.31 engine has no spreading, so that callback pays the whole step (a burst).
//! - **NUPC**: the two Strategy-2 templates of the optimizer evaluated in closed form, plus the
//!   measured per-sample cost of the scheduler and rings that the isolated kernels do not see.
//!   The last stage of the three-stage template is `4096` samples for `f32` and `1024` for Q1.31.
//!
//! The constants of each profile are fitted to measurements; [`Provenance`] says how far each
//! one can be trusted. `tests/auto_cost_model.rs` checks the predictions against the recorded
//! measurements (`docs/measurements/`, `hardware/*/measurements/`), not against timing.

use super::{AUTO_MAX_TAPS, AutoEngine};
use crate::plan::CostModel;

/// Callback length assumed when the caller gives no hint (the former fixed chunk).
pub const DEFAULT_CALLBACK_LEN: usize = 64;
/// Longest callback accepted by [`AutoHints::callback_len`].
pub const MAX_CALLBACK_LEN: usize = 8192;

/// What the automatic layer minimizes when it picks an engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoObjective {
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
pub struct AutoHints {
    /// Longest callback the host delivers, in samples (`1..=`[`MAX_CALLBACK_LEN`]). It decides how
    /// much work an engine can hide between callbacks and the causal clearance of the non-uniform
    /// plans. Default [`DEFAULT_CALLBACK_LEN`].
    pub callback_len: usize,
    /// Sample rate of the real-time stream, when known. If the FIR artifact declares a different
    /// rate, preparation fails with [`crate::ConvError::SampleRateMismatch`]: a filter run at
    /// another rate has every frequency feature scaled by the ratio of the rates.
    pub stream_rate: Option<u32>,
    /// What to minimize. Default [`AutoObjective::WorstCallback`].
    pub objective: AutoObjective,
}

impl AutoHints {
    /// No hints: 64-sample callbacks, unknown stream rate, worst-callback objective.
    pub const DEFAULT: Self = Self {
        callback_len: DEFAULT_CALLBACK_LEN,
        stream_rate: None,
        objective: AutoObjective::WorstCallback,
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
    pub const fn with_objective(mut self, objective: AutoObjective) -> Self {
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

impl Default for AutoHints {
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

/// Fixed-point scale of every cost and every factor of a profile: costs are integers in
/// `1 / COST_SCALE` of the profile's time unit (nanoseconds on a host profile, CPU cycles on a
/// microcontroller profile), factors are per-mille. The selection runs on integers only, so a
/// target without an FPU links no soft-float routine for it.
pub const COST_SCALE: u64 = 10_000;

/// Kernel costs per block size `32, 64, ..., 8192` in `1 / COST_SCALE` of the time unit: the
/// integer image of a [`CostModel`], computed at compile time by [`Self::from_model`].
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
    /// Integer image of `model`, evaluated at compile time (the conversion uses `f64`, the
    /// selection that reads the result does not).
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

/// Costs of the engines as wholes, beyond the isolated kernels. Times are in `1 / COST_SCALE` of
/// the profile's unit, factors are per-mille (`1000` = 1.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineCosts {
    /// Fixed cost of one direct-engine call (per callback).
    pub direct_call: u64,
    /// Cost per output sample of the direct engine beyond its multiply-accumulates (history
    /// write, loop control): the direct cost of a callback is
    /// `direct_call + L * (direct_sample + taps * direct_mac)`.
    pub direct_sample: u64,
    /// Worst callback / mean ratio of the direct engine (measurement jitter on a host, `1000` on
    /// a core without an operating system).
    pub w_direct: u64,
    /// Fixed cost of one hybrid callback beyond its head and tail (staging, bookkeeping).
    pub hybrid_call: u64,
    /// Fixed cost of one NUPC callback.
    pub nupc_call: u64,
    /// Cost per output sample of the NUPC scheduler and rings (not in the isolated kernels).
    pub nupc_sample: u64,
    /// Ratio of the measured NUPC cost to the closed-form template cost (kernel-level costs
    /// miss integration effects; `1000` when the kernels already account for them).
    pub nupc_scale: u64,
    /// Worst / predicted-worst ratio of the hybrid engines (jitter the structure does not show).
    pub w_hybrid: u64,
    /// Correction of the hybrid tail cost per block size (`32, 64, ..., 8192`), for what the
    /// kernel table of one block size gets wrong inside the whole engine.
    pub b_scale: [u64; 9],
    /// Worst callback / mean ratio of the NUPC with two and with three FDL stages.
    pub w_nupc: [u64; 2],
    /// Correction of the spectral multiply-accumulate cost of a hybrid tail with `P` partitions,
    /// indexed by `floor(log2 P)` (`P >= 1`; larger `P` use the last entry). The kernel tables
    /// are measured at a few partitions; the cost per partition is not constant over thousands
    /// of them (it falls on the ESP32-C6 as the per-bin overhead amortizes, and rises on a host
    /// as the spectra outgrow the caches).
    pub p_scale: [u64; 14],
    /// Shortest filter for which the non-uniform engine is a candidate, under the
    /// worst-callback and the mean-load objective. Below it the closed-form templates and the
    /// measurements agree that its per-sample overhead cannot pay off (for any callback length);
    /// the bound also lets the workspace sizing leave the (larger) non-uniform requirement out
    /// for the filters that can never select it. `tests/auto_hints.rs` checks that the selection
    /// never returns the non-uniform engine below it.
    pub nupc_min_taps: [usize; 2],
    /// Block size of the last FDL stage of the three-stage NUPC template (`4096` for the `f32`
    /// engine, `1024` for the Q1.31 one, whose blocks stop at `1024`).
    pub nupc_last_block: usize,
}

/// The cost model of one target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionProfile {
    /// Short label (appears in documentation and test output).
    pub name: &'static str,
    /// How far the constants can be trusted.
    pub provenance: Provenance,
    /// Kernel costs per block size (FFT, IFFT, spectral multiply-accumulate, overlap-add,
    /// direct MAC): the integer image of the table the NUPC optimizer uses.
    pub kernels: KernelCosts,
    /// Engine-level terms.
    pub engine: EngineCosts,
}

/// Predicted cost of one candidate, per callback of `L` samples, in `1 / COST_SCALE` of the
/// profile's time unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    /// Mean cost of a callback.
    pub mean: u64,
    /// Cost of the worst callback of the schedule.
    pub worst: u64,
}

impl Cost {
    /// Mean cost in the profile's time unit (for reports and tests; the selection does not use
    /// floating point).
    pub fn mean_units(&self) -> f64 {
        self.mean as f64 / COST_SCALE as f64
    }

    /// Worst-callback cost in the profile's time unit.
    pub fn worst_units(&self) -> f64 {
        self.worst as f64 / COST_SCALE as f64
    }
}

const BLOCKS: [usize; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

const fn block_index(b: usize) -> Option<usize> {
    let mut i = 0;
    while i < BLOCKS.len() {
        if BLOCKS[i] == b {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Largest hybrid block the selection considers for a filter of `taps` taps:
/// `floor_pow2(taps / (6 + taps / 2048))`, at least 32. The hybrid's own overhead grows with `B`
/// (head, staging, transform buffers) while it needs several tail partitions to amortize the
/// transforms; the measured optimum is at or below this bound for every length (it is about
/// `taps / 8` for short filters and `taps / 64` for long ones). The bound makes the workspace of
/// the hybrid a monotone function of the filter length, which the sizing relies on.
pub(crate) const fn hybrid_block_cap(taps: usize) -> usize {
    let limit = taps / (6 + taps / 2048);
    let mut cap = 32;
    while cap * 2 <= limit && cap < 8192 {
        cap *= 2;
    }
    cap
}

const fn min_usize(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

const fn max_u64(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// `ceil(a / 2^shift)` without division or overflow, for `1 <= shift <= 31`.
#[inline(always)]
const fn ceil_div_pow2(a: usize, shift: u32) -> usize {
    let mask = (1usize << shift) - 1;
    (a >> shift) + if (a & mask) != 0 { 1 } else { 0 }
}

/// Out-of-line saturating `u64` addition so 32-bit targets keep a single copy instead of
/// expanding carry-and-clamp sequences at every call site.
#[inline(never)]
const fn sat_add(a: u64, b: u64) -> u64 {
    a.saturating_add(b)
}

/// Out-of-line saturating `u64` multiply-add (`base + a * b`), collapsing the common
/// `sat_add(base, sat_mul(a, b))` pair into a single call on 32-bit targets.
#[inline(never)]
const fn sat_fma(base: u64, a: u64, b: u64) -> u64 {
    base.saturating_add(a.saturating_mul(b))
}

/// `x * per_mille / 1000`, rounded to nearest, saturating at `u64::MAX`.
///
/// Exact pure-`u64` identity using symmetry `(hi, lo)` so `r * lo + 500` never overflows `u64`
/// (`r < 1000` and `lo <= u64::MAX / 1000`), avoiding `__udivti3` on 32-bit targets.
#[inline(never)]
const fn pm(x: u64, per_mille: u64) -> u64 {
    let (hi, lo) = if x < per_mille {
        (per_mille, x)
    } else {
        (x, per_mille)
    };
    if lo > u64::MAX / 1000 {
        return u64::MAX;
    }
    let q = hi / 1000;
    let r = hi % 1000;
    sat_fma((r * lo + 500) / 1000, q, lo)
}

/// `floor(l * step / 2^shift)`, saturating at `u64::MAX`, for `1 <= shift <= 31`.
#[inline(never)]
const fn mul_div_pow2(l: usize, step: u64, shift: u32) -> u64 {
    let s = shift & 31;
    let p = ((l as u128) * (step as u128)) >> s;
    if p > u64::MAX as u128 {
        u64::MAX
    } else {
        p as u64
    }
}

impl SelectionProfile {
    /// Direct engine: affine in `taps`.
    #[inline(always)]
    pub const fn direct(&self, taps: usize, l: usize) -> Cost {
        let e = &self.engine;
        let per_sample = sat_fma(e.direct_sample, taps as u64, self.kernels.direct_mac);
        let c = sat_fma(e.direct_call, l as u64, per_sample);
        Cost {
            mean: c,
            worst: pm(c, e.w_direct),
        }
    }

    /// Hybrid with `head_len = tail_block_size = b`. `spread` is the `f32` engine's tail
    /// spreading; without it the tail runs as one burst per `b` samples. `None` if `b` is not a
    /// supported block size, `l == 0`, or `taps <= b` (that filter is the direct engine).
    #[inline(never)]
    pub const fn hybrid(&self, taps: usize, b: usize, l: usize, spread: bool) -> Option<Cost> {
        if taps <= b || l == 0 {
            return None;
        }
        let Some(k) = block_index(b) else {
            return None;
        };
        let sh = k as u32 + 5;
        let k_ = &self.kernels;
        let e = &self.engine;
        let p = ceil_div_pow2(taps - b, sh);
        let scale = pm(e.p_scale[min_usize(p.ilog2() as usize, 13)], e.b_scale[k]);
        let fixed = sat_add(sat_add(k_.fft[k], k_.ifft[k]), k_.add[k]);
        let rep = pm(k_.cmac[k], scale);
        // Transforms plus the first partition (`cmul`) plus the other `p - 1` partitions.
        let open = sat_add(fixed, pm(k_.cmul[k], scale));
        let step = sat_fma(open, p as u64 - 1, rep);
        let head_per_sample = sat_fma(e.direct_sample, b as u64, k_.direct_mac);
        let head = sat_fma(
            sat_add(e.direct_call, e.hybrid_call),
            l as u64,
            head_per_sample,
        );
        let mean = sat_add(head, mul_div_pow2(l, step, sh));
        let worst_structure = if l >= b {
            // Every callback crosses at most `ceil(l / b)` tail block boundaries (exact for burst
            // hybrids and for exact multiples `l % b == 0`; conservative upper bound for SPREAD).
            sat_fma(head, ceil_div_pow2(l, sh) as u64, step)
        } else if spread {
            // The `f32` engine runs the past partitions in the first `n - 1` callbacks of a
            // block of `n = ceil(b / l)` callbacks and the transforms plus the first partition
            // in the last one, so the worst callback is the larger of the two.
            let n = ceil_div(b, l);
            let slice = sat_fma(0, ceil_div(p - 1, n - 1) as u64, rep);
            sat_add(head, max_u64(open, slice))
        } else {
            sat_add(head, step)
        };
        let worst = pm(worst_structure, e.w_hybrid);
        Some(Cost {
            mean,
            worst: max_u64(worst, mean),
        })
    }

    /// Cost of one FDL segment of `b` samples with `p` partitions, per callback of `l` samples
    /// (`l / b` runs of: transforms, first partition, `p - 1` more partitions).
    const fn segment(&self, b: usize, p: usize, l: usize) -> Option<u64> {
        let Some(k) = block_index(b) else {
            return None;
        };
        if p == 0 {
            return Some(0);
        }
        let k_ = &self.kernels;
        let step = sat_fma(
            sat_add(
                sat_add(k_.fft[k], k_.cmul[k]),
                sat_add(k_.ifft[k], k_.add[k]),
            ),
            p as u64 - 1,
            k_.cmac[k],
        );
        Some(mul_div_pow2(l, step, k as u32 + 5))
    }

    /// Cost per callback and FDL stage count of the better of the two Strategy-2 NUPC templates
    /// (`D64 | 32 x P1 | 256 x P2` and `D64 | 32 x P1 | 256 x 16 | last x P3`), with the
    /// first-stage partition count `P1` taken from the clearance for callbacks of `l` samples.
    /// `None` if no template applies to `taps`.
    #[inline(always)]
    const fn nupc_template(&self, taps: usize, l: usize) -> Option<(u64, usize)> {
        let d64 = sat_fma(0, sat_fma(0, l as u64, 64), self.kernels.direct_mac);
        // For `block_size == 256`, Strategy2 saturates `eff_span` at 256 for any `l >= 256`;
        // clamping `l` avoids `4 * h` overflow inside `min_slack_samples` for extreme `l`.
        let min_off_256 =
            crate::plan::ClearancePolicy::Strategy2.min_offset_samples(256, min_usize(l, 256));
        if min_off_256 <= 64 {
            return None;
        }
        let p1 = ceil_div(min_off_256 - 64, 32);
        let offset = 64 + 32 * p1;
        let Some(s32) = self.segment(32, p1, l) else {
            return None;
        };
        let mut best: Option<(u64, usize)> = None;
        if taps > offset {
            let p2 = ceil_div(taps - offset, 256);
            if let Some(s256) = self.segment(256, p2, l) {
                best = Some((sat_add(sat_add(d64, s32), s256), 2));
            }
        }
        let mid = offset + 256 * 16;
        let last = self.engine.nupc_last_block;
        if taps > mid && last > 0 {
            let p3 = ceil_div(taps - mid, last);
            if let (Some(s256), Some(s_last)) =
                (self.segment(256, 16, l), self.segment(last, p3, l))
            {
                let c = sat_add(sat_add(d64, s32), sat_add(s256, s_last));
                let better = match best {
                    Some((b, _)) => c < b,
                    None => true,
                };
                if better {
                    best = Some((c, 3));
                }
            }
        }
        best
    }

    /// Cost-optimized non-uniform engine, from the closed-form templates.
    #[inline(never)]
    pub const fn nupc(&self, taps: usize, l: usize) -> Option<Cost> {
        let Some((per_callback, stages)) = self.nupc_template(taps, l) else {
            return None;
        };
        let e = &self.engine;
        let mean = sat_fma(
            sat_add(e.nupc_call, pm(per_callback, e.nupc_scale)),
            l as u64,
            e.nupc_sample,
        );
        Some(Cost {
            mean,
            worst: pm(mean, e.w_nupc[stages - 2]),
        })
    }

    /// Shortest filter for which the non-uniform engine is a candidate under `objective`.
    pub const fn nupc_gate(&self, objective: AutoObjective) -> usize {
        match objective {
            AutoObjective::WorstCallback => self.engine.nupc_min_taps[0],
            AutoObjective::MeanLoad => self.engine.nupc_min_taps[1],
        }
    }

    /// Score of a candidate under `objective`.
    const fn score(c: Cost, objective: AutoObjective) -> u64 {
        match objective {
            AutoObjective::WorstCallback => c.worst,
            AutoObjective::MeanLoad => c.mean,
        }
    }

    /// Picks the engine for the `f32` domain (hybrid with tail spreading).
    pub const fn select_f32(&self, taps: usize, hints: &AutoHints) -> AutoEngine {
        self.select(taps, hints, Domain::F32)
    }

    /// Picks the engine for the Q1.31 domain (burst hybrid, tail blocks up to 1,024 samples).
    pub const fn select_q31(&self, taps: usize, hints: &AutoHints) -> AutoEngine {
        self.select(taps, hints, Domain::Q31)
    }

    /// Like [`select_f32`](Self::select_f32), but only among the candidates whose **predicted
    /// worst callback** is at most `deadline_units` of the profile's time unit (nanoseconds on a
    /// host profile, CPU cycles on a device profile); `None` means that `taps > AUTO_MAX_TAPS` or
    /// that no configuration is predicted to fit (a saturated cost `u64::MAX` is never admitted
    /// under a finite deadline `deadline_units < u64::MAX`), which is the answer a caller with a
    /// hard deadline needs instead of the cheapest engine that misses it.
    ///
    /// The prediction is the cost model, not a worst-case execution time: it is fitted to
    /// measurements of one machine per profile (`docs/REALTIME_CONTRACT.md`), so leave the margin
    /// the profile's [`Provenance`] and the regret table of `docs/BENCHMARKS.md` call for.
    pub const fn select_f32_within(
        &self,
        taps: usize,
        hints: &AutoHints,
        deadline_units: u64,
    ) -> Option<AutoEngine> {
        self.select_within(taps, hints, Domain::F32, deadline_units)
    }

    /// [`select_f32_within`](Self::select_f32_within) for the Q1.31 domain.
    pub const fn select_q31_within(
        &self,
        taps: usize,
        hints: &AutoHints,
        deadline_units: u64,
    ) -> Option<AutoEngine> {
        self.select_within(taps, hints, Domain::Q31, deadline_units)
    }

    #[inline(always)]
    const fn select(&self, taps: usize, hints: &AutoHints, domain: Domain) -> AutoEngine {
        let clamped = if taps > AUTO_MAX_TAPS {
            AUTO_MAX_TAPS
        } else {
            taps
        };
        match self.select_within(clamped, hints, domain, u64::MAX) {
            Some(e) => e,
            // Unreachable: the direct engine is always admitted by an unbounded deadline.
            None => match domain {
                Domain::F32 => AutoEngine::Direct,
                Domain::Q31 => AutoEngine::FixedQ31Direct,
            },
        }
    }

    /// `true` when `worst` fits within `deadline_units`: under an unbounded deadline (`u64::MAX`)
    /// any candidate fits; under a finite deadline a saturated cost (`u64::MAX`) is never admitted.
    #[inline(always)]
    const fn fits_deadline(worst: u64, deadline_units: u64, deadline: u64) -> bool {
        deadline_units == u64::MAX || (worst < u64::MAX && worst <= deadline)
    }

    #[inline(never)]
    const fn select_within(
        &self,
        taps: usize,
        hints: &AutoHints,
        domain: Domain,
        deadline_units: u64,
    ) -> Option<AutoEngine> {
        if taps > AUTO_MAX_TAPS {
            return None;
        }
        let l = hints.callback();
        let objective = hints.objective;
        let deadline = sat_fma(0, deadline_units, COST_SCALE);
        let (spread, max_block) = match domain {
            Domain::F32 => (true, 8192),
            Domain::Q31 => (false, 1024),
        };
        let mut best: Option<(Candidate, Cost)> = None;
        Self::consider(
            &mut best,
            Candidate::Direct,
            self.direct(taps, l),
            objective,
            deadline_units,
            deadline,
        );
        let limit = min_usize(max_block, hybrid_block_cap(taps));
        let mut b = 32usize;
        while b <= limit {
            if let Some(c) = self.hybrid(taps, b, l, spread) {
                Self::consider(
                    &mut best,
                    Candidate::Hybrid(b),
                    c,
                    objective,
                    deadline_units,
                    deadline,
                );
            }
            b <<= 1;
        }
        if taps >= self.nupc_gate(objective)
            && let Some(c) = self.nupc(taps, l)
        {
            Self::consider(
                &mut best,
                Candidate::NonUniform,
                c,
                objective,
                deadline_units,
                deadline,
            );
        }
        let Some((candidate, _)) = best else {
            return None;
        };
        Some(match (domain, candidate) {
            (Domain::F32, Candidate::Direct) => AutoEngine::Direct,
            (Domain::F32, Candidate::Hybrid(b)) => AutoEngine::Hybrid { block_size: b },
            (Domain::F32, Candidate::NonUniform) => AutoEngine::NonUniform,
            (Domain::Q31, Candidate::Direct) => AutoEngine::FixedQ31Direct,
            (Domain::Q31, Candidate::Hybrid(b)) => AutoEngine::FixedQ31Hybrid { block_size: b },
            (Domain::Q31, Candidate::NonUniform) => AutoEngine::FixedQ31NonUniform,
        })
    }

    /// Admits `cand` if it fits `deadline_units` and replaces `best` under [`better`](Self::better).
    #[inline(never)]
    const fn consider(
        best: &mut Option<(Candidate, Cost)>,
        cand: Candidate,
        c: Cost,
        objective: AutoObjective,
        deadline_units: u64,
        deadline: u64,
    ) {
        if !Self::fits_deadline(c.worst, deadline_units, deadline) {
            return;
        }
        let replace = match *best {
            None => true,
            Some((_, ref inc)) => Self::better(&c, inc, objective),
        };
        if replace {
            *best = Some((cand, c));
        }
    }

    /// `c` replaces `incumbent` if it is clearly better under `objective` (more than 5 %), or,
    /// within the noise of the predictions (5 %), if it has the lower mean load.
    ///
    /// Exact integer identity over all `u64`: `sc * 100 < si * 95 <=> sc < si - floor(si / 20)`
    /// and `sc * 100 <= si * 105 <=> sc <= sat_add(si, floor(si / 20))`.
    #[inline(always)]
    const fn better(c: &Cost, incumbent: &Cost, objective: AutoObjective) -> bool {
        let (sc, si) = (
            Self::score(*c, objective),
            Self::score(*incumbent, objective),
        );
        let margin = si / 20;
        sc < si - margin || (sc <= sat_add(si, margin) && c.mean < incumbent.mean)
    }
}

#[derive(Clone, Copy)]
enum Domain {
    F32,
    Q31,
}

#[derive(Clone, Copy)]
enum Candidate {
    Direct,
    Hybrid(usize),
    NonUniform,
}

// ------------------------------------------------------------------------------------------
// Profiles
// ------------------------------------------------------------------------------------------

/// [`EngineCosts::p_scale`] of the x86-64 SSE2 profile, fitted strictly on
/// `docs/measurements/auto_selection_ryzen2300u_sse2_v2.csv`.
const X86_SSE2_P_SCALE: [u64; 14] = [
    2200, 2200, 1680, 1470, 1240, 1120, 1070, 1120, 1190, 1390, 1390, 1390, 1390, 1390,
];

/// [`EngineCosts::b_scale`] of the x86-64 SSE2 profile, fitted jointly with [`X86_SSE2_P_SCALE`].
const X86_SSE2_B_SCALE: [u64; 9] = [560, 900, 1080, 1310, 1410, 1920, 1000, 1000, 1000];

/// [`EngineCosts::p_scale`] of the x86-64 AVX2+FMA profile, fitted strictly on
/// `docs/measurements/auto_selection_ryzen2300u_avx2.csv`.
const X86_AVX2_P_SCALE: [u64; 14] = [
    1800, 1650, 1440, 1020, 990, 900, 860, 900, 980, 1060, 1060, 1060, 1060, 1060,
];

/// [`EngineCosts::b_scale`] of the x86-64 AVX2+FMA profile, fitted jointly with [`X86_AVX2_P_SCALE`].
const X86_AVX2_B_SCALE: [u64; 9] = [480, 830, 1110, 1400, 1610, 2500, 1000, 1000, 1000];

/// [`EngineCosts::p_scale`] of the AArch64 NEON profile, fitted strictly on
/// `docs/measurements/auto_selection_moto_g53_neon.csv` (Motorola Moto G53 5G BIG `cpu7`).
const AARCH64_NEON_P_SCALE: [u64; 14] = [
    2270, 2270, 2270, 1650, 1390, 1510, 1750, 2210, 2270, 2270, 2270, 2270, 2270, 2270,
];

/// [`EngineCosts::b_scale`] of the AArch64 NEON profile, fitted jointly with [`AARCH64_NEON_P_SCALE`].
const AARCH64_NEON_B_SCALE: [u64; 9] = [510, 730, 1100, 1470, 1660, 2420, 1000, 1000, 1000];

/// [`EngineCosts::p_scale`] of the ESP32-P4 profile, fitted strictly on
/// `hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep/report.txt` (`SWEEP` lines only).
const ESP32_P4_P_SCALE: [u64; 14] = [
    1400, 1400, 1330, 1060, 960, 930, 950, 1020, 1000, 1000, 1000, 1000, 1000, 1000,
];

/// [`EngineCosts::p_scale`] of the ESP32-C6, fitted to the device sweep (the cost per partition
/// of the Q1.31 tail falls from 1.36 times the fitted value at one partition to 0.7 at 64).
const ESP32_C6_P_SCALE: [u64; 14] = [
    1360, 1170, 1070, 1010, 930, 760, 700, 650, 650, 650, 650, 650, 650, 650,
];

/// Q1.31 kernel costs of the ESP32-C6 in CPU cycles, per FDL block size. `fixed` is the cost of one
/// `FixedQ31UniformConvolver` call without partitions (forward FFT, inverse FFT and the
/// overlap-save copies) and `per_partition` that of one spectral multiply-accumulate, both
/// measured on the board (`docs/ESP32C6-DEVICE-RUN-2.md`, linear fit over the partition count).
/// Blocks of 512 and above are extrapolated (`N log N` for the transforms, linear for the
/// multiply-accumulate): the hybrid and the planner never reach them with the callback lengths
/// of an MCU, and the profile says so in its provenance.
const fn esp32_c6_q31_kernels() -> KernelCosts {
    const FIXED: [u64; 9] = [
        37_734, 81_251, 176_154, 393_742, 866_000, 1_890_000, 4_100_000, 8_800_000, 18_800_000,
    ];
    const PER_PARTITION: [u64; 9] = [
        3_902, 7_705, 15_050, 26_742, 52_000, 104_000, 208_000, 416_000, 832_000,
    ];
    let mut fft = [0u64; 9];
    let mut cmac = [0u64; 9];
    let mut k = 0;
    while k < 9 {
        // `segment` adds one multiply-accumulate to the transforms of a block.
        fft[k] = FIXED[k] * COST_SCALE / 2;
        cmac[k] = PER_PARTITION[k] * COST_SCALE;
        k += 1;
    }
    KernelCosts {
        fft,
        ifft: fft,
        cmul: cmac,
        cmac,
        add: [0; 9],
        direct_mac: 97_500, // 9.75 cycles per tap and sample
    }
}

/// `f32` kernel costs of the ESP32-P4 rev v1.3 in CPU cycles (post-PR #55/#61), per FDL block size:
/// `fixed` is the cost of one tail step without partitions (Stockham forward/inverse FFT plus
/// overlap-save copies) and `per_partition` that of one spectral multiply-accumulate, fitted
/// strictly to the `SWEEP` grid of `hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep/`
/// (callbacks of 32, 64 and 128 samples; `HOLDOUT` points were never used in the fit). Blocks of
/// 1,024 and above are extrapolated (`~2.2×` per doubling for transforms, `2×` for CMAC).
const P4_FIXED: [f64; 9] = [
    8_262.1,
    20_015.3,
    42_821.6,
    93_899.1,
    192_085.9,
    423_000.0,
    931_000.0,
    2_048_000.0,
    4_506_000.0,
];
const P4_PER_PARTITION: [f64; 9] = [
    657.0, 1_323.4, 2_581.4, 5_435.1, 11_024.2, 22_000.0, 44_000.0, 88_000.0, 176_000.0,
];
/// One multiply-accumulate of the direct engine on the P4 (post-PR #61, fitted: 4.5224).
const P4_DIRECT_MAC: f64 = 4.5224;

/// The P4 kernel table as the `f64` [`CostModel`] the non-uniform optimizer takes.
const fn esp32_p4_cost_model() -> CostModel {
    let mut half = [0.0f64; 9];
    let mut k = 0;
    while k < 9 {
        // `segment` adds one multiply-accumulate to the transforms of a block.
        half[k] = P4_FIXED[k] / 2.0;
        k += 1;
    }
    CostModel {
        t_fft: half,
        t_ifft: half,
        t_cmul: P4_PER_PARTITION,
        t_cmac: P4_PER_PARTITION,
        t_add: [0.0; 9],
        t_direct_mac: P4_DIRECT_MAC,
    }
}

impl SelectionProfile {
    /// x86-64 with SSE2: the baseline of every x86-64 build, and what
    /// `SimdBackend::detect_or_baseline()` returns without the `std` feature.
    ///
    /// Kernel tables of [`CostModel::x86_sse2_calibrated`] and engine-level terms fitted strictly to
    /// `docs/measurements/auto_selection_ryzen2300u_sse2_v2.csv` (AMD Ryzen 3 PRO 2300U, Zen 1,
    /// WSL2, post-PR #55/#61): hybrid means are predicted within ~4.4 % on the fitting grid and
    /// ~4.5 % on the disjoint hold-out (`auto_selection_ryzen2300u_sse2_holdout_v2.csv`).
    pub const X86_SSE2: Self = Self {
        name: "x86-64 SSE2",
        provenance: Provenance::HostOnly,
        kernels: KernelCosts::from_model(&CostModel::x86_sse2_calibrated()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 130_319,
            w_direct: 1650,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 1_138_699,
            nupc_scale: 1000,
            w_hybrid: 1850,
            b_scale: X86_SSE2_B_SCALE,
            w_nupc: [2600, 3100],
            p_scale: X86_SSE2_P_SCALE,
            nupc_min_taps: [98_304, 65_536],
            nupc_last_block: 4096,
        },
    };

    /// x86-64 with AVX2 and FMA (runtime-detected with the `std` feature, or compiled with
    /// `-C target-cpu`). Kernel tables of [`CostModel::x86_avx2_calibrated`] and dedicated
    /// engine-level terms fitted strictly to `docs/measurements/auto_selection_ryzen2300u_avx2.csv`
    /// (`HostOnly`, verified out-of-sample on `auto_selection_ryzen2300u_avx2_holdout.csv`).
    pub const X86_AVX2: Self = Self {
        name: "x86-64 AVX2",
        provenance: Provenance::HostOnly,
        kernels: KernelCosts::from_model(&CostModel::x86_avx2_calibrated()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 167_738,
            w_direct: 1650,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 1_235_361,
            nupc_scale: 1000,
            w_hybrid: 1750,
            b_scale: X86_AVX2_B_SCALE,
            w_nupc: [2500, 2900],
            p_scale: X86_AVX2_P_SCALE,
            nupc_min_taps: [131_072, 65_536],
            nupc_last_block: 4096,
        },
    };

    /// AArch64 with NEON (`DEVICE_VERIFIED`, post-PR #55/#61): kernel tables of
    /// [`CostModel::aarch64_neon_calibrated`] and engine-level terms fitted strictly to
    /// `docs/measurements/auto_selection_moto_g53_neon.csv` on a Motorola Moto G53 5G
    /// (`SM4350-AC`, Cortex-A76 BIG `cpu7`, `schedutil` untouched), verified out-of-sample on the
    /// strictly disjoint hold-out `docs/measurements/auto_selection_moto_g53_neon_holdout.csv`.
    pub const AARCH64_NEON: Self = Self {
        name: "AArch64 NEON",
        provenance: Provenance::DeviceVerified,
        kernels: KernelCosts::from_model(&CostModel::aarch64_neon_calibrated()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 134_759,
            w_direct: 1100,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 1_323_813,
            nupc_scale: 1000,
            w_hybrid: 1100,
            b_scale: AARCH64_NEON_B_SCALE,
            w_nupc: [1300, 2900],
            p_scale: AARCH64_NEON_P_SCALE,
            nupc_min_taps: [98_304, 65_536],
            nupc_last_block: 4096,
        },
    };

    /// Targets with an FPU for which nothing was measured (Cortex-M4F/M7, WebAssembly):
    /// the ESP32-P4 scalar estimate for the kernels and no engine-level terms. `Estimate`: replace with a measurement (#24).
    pub const GENERIC_F32: Self = Self {
        name: "generic f32 (estimate)",
        provenance: Provenance::Estimate,
        kernels: KernelCosts::from_model(&CostModel::esp32_p4_f32_estimate()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 0,
            w_direct: 1000,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 0,
            nupc_scale: 1000,
            w_hybrid: 1000,
            b_scale: [1000; 9],
            w_nupc: [1600, 3400],
            p_scale: [1000; 14],
            nupc_min_taps: [49_152, 24_576],
            nupc_last_block: 4096,
        },
    };

    /// ESP32-C6 (`riscv32imac`, 160 MHz, no FPU), Q1.31, in CPU cycles: every constant measured
    /// on the board (`hardware/esp32c6-embassy/measurements/`, runs 2 and 6). `DeviceVerified`
    /// for 32, 64 and 128-sample callbacks and filters up to 4,096 taps; the kernels of blocks
    /// of 512 and above are extrapolated. Used for every target without an FPU: other cores
    /// have other constants (`Estimate` there).
    pub const ESP32_C6_Q31: Self = Self {
        name: "ESP32-C6 Q1.31",
        provenance: Provenance::DeviceVerified,
        kernels: esp32_c6_q31_kernels(),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 1_380_000,
            w_direct: 1000,
            hybrid_call: 2_000_000,
            nupc_call: 0,
            nupc_sample: 17_500_000,
            nupc_scale: 1000,
            w_hybrid: 1000,
            b_scale: [1000; 9],
            w_nupc: [1300, 1500],
            p_scale: ESP32_C6_P_SCALE,
            nupc_min_taps: [2048, 4096],
            nupc_last_block: 1024,
        },
    };

    /// ESP32-P4 (`riscv32imafc`, scalar `f32`, no PIE SIMD), in CPU cycles: every constant fitted
    /// strictly to the `SWEEP` grid of `hardware/esp32p4-idf/measurements/2026-12-03-run4-recal-sweep/`
    /// (post-PR #55/#61) and verified out-of-sample on the disjoint `HOLDOUT` sweep of the same run.
    /// The chip was a revision v1.3 at 360 MHz (Waveshare ESP32-P4-WIFI6-POE-ETH); a revision 3 chip
    /// at 400 MHz is another part ("huge hardware difference") and the cycle counts, not the clock,
    /// are the claim. `DeviceVerified` for 32..128-sample callbacks and filters up to 8,192 taps;
    /// the kernels of blocks of 1,024 and above are extrapolated.
    pub const ESP32_P4_F32: Self = Self {
        name: "ESP32-P4 f32",
        provenance: Provenance::DeviceVerified,
        kernels: KernelCosts::from_model(&esp32_p4_cost_model()),
        engine: EngineCosts {
            direct_call: 0,
            direct_sample: 1_637_454,
            w_direct: 1030,
            hybrid_call: 0,
            nupc_call: 0,
            nupc_sample: 7_130_906,
            nupc_scale: 1000,
            w_hybrid: 1050,
            b_scale: [1000; 9],
            w_nupc: [1450, 1500],
            p_scale: ESP32_P4_P_SCALE,
            nupc_min_taps: [16_384, 12_288],
            nupc_last_block: 4096,
        },
    };

    /// Profile of the compilation target for the `f32` domain, when no runtime probe applies.
    pub const fn for_target_f32() -> Self {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2"
        ))]
        {
            Self::X86_AVX2
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2")
        ))]
        {
            Self::X86_SSE2
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::AARCH64_NEON
        }
        #[cfg(target_arch = "riscv32")]
        {
            Self::ESP32_P4_F32
        }
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv32"
        )))]
        {
            Self::GENERIC_F32
        }
    }

    /// Profile of the compilation target for the Q1.31 domain.
    pub const fn for_target_q31() -> Self {
        Self::ESP32_C6_Q31
    }
}

/// The kernel costs the non-uniform optimizer uses for the `f32` engines on this target, as the
/// `f64` [`CostModel`] it takes. Only targets with an FPU run the `f32` planner, so this is the
/// one place the profile needs `f64`.
#[cfg(not(rtconv_no_fpu))]
pub(crate) fn planner_model_f32() -> CostModel {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2"
    ))]
    {
        CostModel::x86_avx2_calibrated()
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "avx2")
    ))]
    {
        CostModel::x86_sse2_calibrated()
    }
    #[cfg(target_arch = "aarch64")]
    {
        CostModel::aarch64_neon_calibrated()
    }
    #[cfg(target_arch = "riscv32")]
    {
        esp32_p4_cost_model()
    }
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv32"
    )))]
    {
        CostModel::esp32_p4_f32_estimate()
    }
}
