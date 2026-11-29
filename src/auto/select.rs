//! Engine selection of the automatic layer: one cost model per target, evaluated in `const fn`.
//!
//! For a filter of `taps` coefficients and a host callback of `L` samples, every candidate engine
//! gets two predictions, both per callback and in the time unit of its [`SelectionProfile`]
//! (nanoseconds on desktop profiles, CPU cycles on microcontroller profiles; only ratios matter):
//!
//! - the **mean** cost of a callback, and
//! - the **worst** callback of the schedule, which is what a real-time deadline sees.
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
//!   samples. With `B <= L` each callback runs `L / B` whole steps, so mean and worst coincide.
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

use super::AutoEngine;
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

/// Costs of the engines as wholes, beyond the isolated kernels of [`CostModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineCosts {
    /// Fixed cost of one direct-engine call (per callback).
    pub direct_call: f64,
    /// Cost per output sample of the direct engine beyond its multiply-accumulates (history
    /// write, loop control): the direct cost of a callback is
    /// `direct_call + L * (direct_sample + taps * t_direct_mac)`.
    pub direct_sample: f64,
    /// Worst callback / mean ratio of the direct engine (measurement jitter on a host, `1.0` on
    /// a core without an operating system).
    pub w_direct: f64,
    /// Fixed cost of one hybrid callback beyond its head and tail (staging, bookkeeping).
    pub hybrid_call: f64,
    /// Fixed cost of one NUPC callback.
    pub nupc_call: f64,
    /// Cost per output sample of the NUPC scheduler and rings (not in the isolated kernels).
    pub nupc_sample: f64,
    /// Ratio of the measured NUPC cost to the closed-form template cost (kernel-level costs
    /// miss integration effects; `1.0` when the kernels already account for them).
    pub nupc_scale: f64,
    /// Worst / predicted-worst ratio of the hybrid engines (jitter the structure does not show).
    pub w_hybrid: f64,
    /// Correction of the hybrid tail cost per block size (`32, 64, ..., 8192`), for what the
    /// kernel table of one block size gets wrong inside the whole engine.
    pub b_scale: [f64; 9],
    /// Worst callback / mean ratio of the NUPC with two and with three FDL stages.
    pub w_nupc: [f64; 2],
    /// Correction of the spectral multiply-accumulate cost of a hybrid tail with `P` partitions,
    /// indexed by `floor(log2 P)` (`P >= 1`; larger `P` use the last entry). The kernel tables
    /// are measured at a few partitions; the cost per partition is not constant over thousands
    /// of them (it falls on the ESP32-C6 as the per-bin overhead amortizes, and rises on a host
    /// as the spectra outgrow the caches).
    pub p_scale: [f64; 14],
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionProfile {
    /// Short label (appears in documentation and test output).
    pub name: &'static str,
    /// How far the constants can be trusted.
    pub provenance: Provenance,
    /// Kernel costs per block size (FFT, IFFT, spectral multiply-accumulate, overlap-add,
    /// direct MAC), the same table the NUPC optimizer uses.
    pub kernels: CostModel,
    /// Engine-level terms.
    pub engine: EngineCosts,
}

/// Predicted cost of one candidate, per callback of `L` samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    /// Mean cost of a callback.
    pub mean: f64,
    /// Cost of the worst callback of the schedule.
    pub worst: f64,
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

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

impl SelectionProfile {
    /// Direct engine: affine in `taps`.
    pub const fn direct(&self, taps: usize, l: usize) -> Cost {
        let e = &self.engine;
        let c =
            e.direct_call + l as f64 * (e.direct_sample + taps as f64 * self.kernels.t_direct_mac);
        Cost {
            mean: c,
            worst: c * e.w_direct,
        }
    }

    /// Hybrid with `head_len = tail_block_size = b`. `spread` is the `f32` engine's tail
    /// spreading; without it the tail runs as one burst per `b` samples. `None` if `b` is not a
    /// supported block size or `taps <= b` (that filter is the direct engine).
    pub const fn hybrid(&self, taps: usize, b: usize, l: usize, spread: bool) -> Option<Cost> {
        if taps <= b {
            return None;
        }
        let Some(k) = block_index(b) else {
            return None;
        };
        let k_ = &self.kernels;
        let e = &self.engine;
        let p = ceil_div(taps - b, b);
        let scale = e.p_scale[min_usize(p.ilog2() as usize, 13)] * e.b_scale[k];
        let fixed = k_.t_fft[k] + k_.t_ifft[k] + k_.t_add[k];
        let rep = k_.t_cmac[k] * scale;
        // Transforms plus the first partition (`cmul`) plus the other `p - 1` partitions.
        let open = fixed + k_.t_cmul[k] * scale;
        let step = open + (p - 1) as f64 * rep;
        let head = e.direct_call
            + e.hybrid_call
            + l as f64 * (e.direct_sample + b as f64 * k_.t_direct_mac);
        let mean = head + (l as f64 / b as f64) * step;
        let worst_structure = if l >= b {
            // Every callback runs `l / b` whole tail steps: nothing to hide or spread.
            mean
        } else if spread {
            // The `f32` engine runs the past partitions in the first `n - 1` callbacks of a
            // block of `n = ceil(b / l)` callbacks and the transforms plus the first partition
            // in the last one, so the worst callback is the larger of the two.
            let n = ceil_div(b, l);
            let slice = ceil_div(p - 1, n - 1) as f64 * rep;
            head + if open > slice { open } else { slice }
        } else {
            head + step
        };
        let worst = worst_structure * e.w_hybrid;
        Some(Cost {
            mean,
            worst: if worst > mean { worst } else { mean },
        })
    }

    /// Cost per output sample and FDL stage count of the better of the two Strategy-2 NUPC
    /// templates (`D64 | 32 x P1 | 256 x P2` and `D64 | 32 x P1 | 256 x 16 | last x P3`), with
    /// the first-stage partition count `P1` taken from the clearance for callbacks of `l`
    /// samples. `None` if no template applies to `taps`.
    const fn nupc_template(&self, taps: usize, l: usize) -> Option<(f64, usize)> {
        let k_ = &self.kernels;
        let d64 = k_.direct_cost_per_sample(64);
        let min_off_256 = crate::plan::ClearancePolicy::Strategy2.min_offset_samples(256, l);
        if min_off_256 <= 64 {
            return None;
        }
        let p1 = ceil_div(min_off_256 - 64, 32);
        let offset = 64 + 32 * p1;
        let Some(s32) = k_.segment_cost_per_sample(32, p1) else {
            return None;
        };
        let mut best: Option<(f64, usize)> = None;
        if taps > offset {
            let p2 = ceil_div(taps - offset, 256);
            if let Some(s256) = k_.segment_cost_per_sample(256, p2) {
                best = Some((d64 + s32 + s256, 2));
            }
        }
        let mid = offset + 256 * 16;
        if taps > mid {
            let last = self.engine.nupc_last_block;
            let p3 = ceil_div(taps - mid, last);
            if let (Some(s256), Some(s_last)) = (
                k_.segment_cost_per_sample(256, 16),
                k_.segment_cost_per_sample(last, p3),
            ) {
                let c = d64 + s32 + s256 + s_last;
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
    pub const fn nupc(&self, taps: usize, l: usize) -> Option<Cost> {
        let Some((per_sample, stages)) = self.nupc_template(taps, l) else {
            return None;
        };
        let e = &self.engine;
        let mean = e.nupc_call + l as f64 * (per_sample * e.nupc_scale + e.nupc_sample);
        Some(Cost {
            mean,
            worst: mean * e.w_nupc[stages - 2],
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
    const fn score(c: Cost, objective: AutoObjective) -> f64 {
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

    const fn select(&self, taps: usize, hints: &AutoHints, domain: Domain) -> AutoEngine {
        let l = hints.callback();
        let objective = hints.objective;
        let (spread, max_block) = match domain {
            Domain::F32 => (true, 8192),
            Domain::Q31 => (false, 1024),
        };
        let mut best = Candidate::Direct;
        let mut best_cost = self.direct(taps, l);
        let cap = hybrid_block_cap(taps);
        let mut i = 0;
        while i < BLOCKS.len() {
            let b = BLOCKS[i];
            if b <= max_block && b <= cap {
                if let Some(c) = self.hybrid(taps, b, l, spread) {
                    if Self::better(c, best_cost, objective) {
                        best_cost = c;
                        best = Candidate::Hybrid(b);
                    }
                }
            }
            i += 1;
        }
        if taps >= self.nupc_gate(objective)
            && let Some(c) = self.nupc(taps, l)
            && Self::better(c, best_cost, objective)
        {
            best = Candidate::NonUniform;
        }
        match (domain, best) {
            (Domain::F32, Candidate::Direct) => AutoEngine::Direct,
            (Domain::F32, Candidate::Hybrid(b)) => AutoEngine::Hybrid { block_size: b },
            (Domain::F32, Candidate::NonUniform) => AutoEngine::NonUniform,
            (Domain::Q31, Candidate::Direct) => AutoEngine::FixedQ31Direct,
            (Domain::Q31, Candidate::Hybrid(b)) => AutoEngine::FixedQ31Hybrid { block_size: b },
            (Domain::Q31, Candidate::NonUniform) => AutoEngine::FixedQ31NonUniform,
        }
    }

    /// `c` replaces `incumbent` if it is clearly better under `objective`, or, within the noise of
    /// the predictions (5 %), if it has the lower mean load.
    const fn better(c: Cost, incumbent: Cost, objective: AutoObjective) -> bool {
        let (sc, si) = (Self::score(c, objective), Self::score(incumbent, objective));
        if sc < si * 0.95 {
            return true;
        }
        sc <= si * 1.05 && c.mean < incumbent.mean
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

/// [`EngineCosts::p_scale`] of the host profiles, fitted to the Ryzen sweep.
const HOST_P_SCALE: [f64; 14] = [
    1.02, 1.05, 1.04, 1.09, 1.08, 1.08, 1.11, 1.13, 1.17, 1.27, 1.1, 1.1, 1.1, 1.1,
];

/// [`EngineCosts::b_scale`] of the host profiles, fitted jointly with [`HOST_P_SCALE`]; entries
/// for blocks of 1,024 and above stay `1.0` (too few measurements).
const HOST_B_SCALE: [f64; 9] = [0.94, 0.94, 1.01, 1.14, 1.23, 1.0, 1.0, 1.0, 1.0];

/// [`EngineCosts::p_scale`] of the ESP32-C6, fitted to the device sweep (the cost per partition
/// of the Q1.31 tail falls from 1.36 times the fitted value at one partition to 0.7 at 64).
const ESP32_C6_P_SCALE: [f64; 14] = [
    1.36, 1.17, 1.07, 1.01, 0.93, 0.76, 0.7, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65,
];

/// Q1.31 kernel costs of the ESP32-C6 in CPU cycles, per FDL block size. `fixed` is the cost of one
/// `FixedQ31UniformConvolver` call without partitions (forward FFT, inverse FFT and the
/// overlap-save copies) and `per_partition` that of one spectral multiply-accumulate, both
/// measured on the board (`docs/ESP32C6-DEVICE-RUN-2.md`, linear fit over the partition count).
/// Blocks of 512 and above are extrapolated (`N log N` for the transforms, linear for the
/// multiply-accumulate): the hybrid and the planner never reach them with the callback lengths
/// of an MCU, and the profile says so in its provenance.
const fn esp32_c6_q31_kernels() -> CostModel {
    const FIXED: [f64; 9] = [
        37_734.0,
        81_251.0,
        176_154.0,
        393_742.0,
        866_000.0,
        1_890_000.0,
        4_100_000.0,
        8_800_000.0,
        18_800_000.0,
    ];
    const PER_PARTITION: [f64; 9] = [
        3_902.0, 7_705.0, 15_050.0, 26_742.0, 52_000.0, 104_000.0, 208_000.0, 416_000.0, 832_000.0,
    ];
    let mut t_fft = [0.0; 9];
    let mut t_ifft = [0.0; 9];
    let mut k = 0;
    while k < 9 {
        // `segment_open_cost_per_sample` adds one multiply-accumulate to the transforms.
        t_fft[k] = FIXED[k] / 2.0;
        t_ifft[k] = FIXED[k] / 2.0;
        k += 1;
    }
    CostModel {
        t_fft,
        t_ifft,
        t_cmul: PER_PARTITION,
        t_cmac: PER_PARTITION,
        t_add: [0.0; 9],
        t_direct_mac: 9.75,
    }
}

impl SelectionProfile {
    /// x86-64 with SSE2: the baseline of every x86-64 build, and what
    /// `SimdBackend::detect_or_baseline()` returns without the `std` feature.
    ///
    /// Kernel tables of [`CostModel::x86_sse2_calibrated`]; the direct term and the engine-level
    /// terms fitted to `docs/measurements/auto_selection_ryzen2300u_sse2.csv` (AMD Ryzen 3 PRO
    /// 2300U, Zen 1, WSL2): the hybrid means are predicted within about 20 % over 48..131,072
    /// taps. Another CPU shifts the constants (a Xeon in #30 measured about half the direct cost
    /// per MAC) and, by less, the choice near a crossover.
    pub const X86_SSE2: Self = Self {
        name: "x86-64 SSE2",
        provenance: Provenance::HostOnly,
        kernels: CostModel {
            t_direct_mac: 0.1755,
            ..CostModel::x86_sse2_calibrated()
        },
        engine: EngineCosts {
            direct_call: 0.0,
            direct_sample: 13.7,
            w_direct: 1.5,
            hybrid_call: 0.0,
            nupc_call: 0.0,
            nupc_sample: 81.0,
            nupc_scale: 1.0,
            w_hybrid: 1.65,
            b_scale: HOST_B_SCALE,
            w_nupc: [3.0, 4.3],
            p_scale: HOST_P_SCALE,
            nupc_min_taps: [49_152, 24_576],
            nupc_last_block: 4096,
        },
    };

    /// x86-64 with AVX2 and FMA (runtime-detected with the `std` feature, or compiled with
    /// `-C target-cpu`). Kernel tables of [`CostModel::x86_avx2_calibrated`]; the engine-level
    /// terms are those of [`Self::X86_SSE2`] (see its note): `HostOnly` on the same CPU.
    pub const X86_AVX2: Self = Self {
        name: "x86-64 AVX2",
        provenance: Provenance::HostOnly,
        kernels: CostModel {
            t_direct_mac: 0.1755,
            ..CostModel::x86_avx2_calibrated()
        },
        engine: Self::X86_SSE2.engine,
    };

    /// Targets with an FPU for which nothing was measured (ESP32-P4, Cortex-M4F/M7, AArch64,
    /// WebAssembly, RISC-V with `F`): the ESP32-P4 scalar estimate for the kernels and the x86
    /// engine-level terms. `Estimate`: replace with a measurement (#24).
    pub const GENERIC_F32: Self = Self {
        name: "generic f32 (estimate)",
        provenance: Provenance::Estimate,
        kernels: CostModel::esp32_p4_f32_estimate(),
        engine: EngineCosts {
            direct_call: 0.0,
            direct_sample: 0.0,
            w_direct: 1.0,
            hybrid_call: 0.0,
            nupc_call: 0.0,
            nupc_sample: 0.0,
            nupc_scale: 1.0,
            w_hybrid: 1.0,
            b_scale: [1.0; 9],
            w_nupc: [1.6, 3.4],
            p_scale: [1.0; 14],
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
            direct_call: 0.0,
            direct_sample: 138.0,
            w_direct: 1.0,
            hybrid_call: 200.0,
            nupc_call: 0.0,
            nupc_sample: 1_750.0,
            nupc_scale: 1.0,
            w_hybrid: 1.0,
            b_scale: [1.0; 9],
            w_nupc: [1.3, 1.5],
            p_scale: ESP32_C6_P_SCALE,
            nupc_min_taps: [2048, 4096],
            nupc_last_block: 1024,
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
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            Self::GENERIC_F32
        }
    }

    /// Profile of the compilation target for the Q1.31 domain.
    pub const fn for_target_q31() -> Self {
        Self::ESP32_C6_Q31
    }
}
