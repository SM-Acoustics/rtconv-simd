// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Domain detection, const-fn engine selection, workspace sizing, and [`Workspace`].

use super::convolver::Convolver;
use super::select::{self, Hints, SelectionProfile};
use crate::error::ConvError;
use crate::formats::artifact::Fir;
#[cfg(rtconv_q31)]
use crate::formats::numconv::{Ieee, f32_to_q31_rne, ieee_exceeds_q15_headroom};
use crate::plan::optimizer::{optimizer_scratch_len_f32, optimizer_scratch_len_i32};
use crate::plan::{ClearancePolicy, OPTIMIZER_BLOCK_SIZES};

/// `true` when the compilation target executes `f32` arithmetic in hardware.
///
/// Decided by the build script from the target triple and cfgs: FPU-less for RISC-V ISAs
/// without `F`/`D`/`G` (e.g. ESP32-C6 `riscv32imac`, ESP32-C3 `riscv32imc`), 32-bit ARM with
/// a soft-float ABI and no VFP (Cortex-M0/M3, `thumbv7em-none-eabi`), Xtensa ESP32-S2, AVR,
/// and MSP430; hardware FPU otherwise (x86/x86-64, AArch64, WASM, `eabihf` ARM such as
/// Cortex-M4F/M7, RISC-V `imafc`/`gc` such as ESP32-P4). Stable Rust does not expose the RISC-V
/// `F` extension as `cfg(target_feature)`, which is why a build script is used. The `auto-q31`
/// feature forces the Q1.31 domain on any target.
pub const HAS_HARDWARE_FPU: bool = !cfg!(rtconv_no_fpu);

/// Workspace element of the native numeric domain: `f32` with a hardware FPU, `i32` (Q1.31)
/// without one or under `auto-q31`. See [`HAS_HARDWARE_FPU`].
#[cfg(not(rtconv_no_fpu))]
pub type NativeElem = f32;

/// Workspace element of the native numeric domain: `i32` (Q1.31) on FPU-less targets and with
/// the `auto-q31` feature on any target. See [`HAS_HARDWARE_FPU`].
#[cfg(rtconv_no_fpu)]
pub type NativeElem = i32;

/// Numeric domain a [`Convolver`] runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    /// IEEE `f32` engines (direct / hybrid / non-uniform, `fearless_simd` where available).
    Float32,
    /// Q1.31 fixed-point engines for 24/32-bit audio: native on FPU-less targets and with
    /// `auto-q31`, available elsewhere with `q31`.
    Q31,
}

/// Native numeric domain for the compilation target.
pub const NATIVE_DOMAIN: Domain = if HAS_HARDWARE_FPU {
    Domain::Float32
} else {
    Domain::Q31
};

/// Engine chosen by the automatic planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectedEngine {
    /// `f32` direct FIR ([`DirectConvolver`](crate::DirectConvolver)).
    Direct,
    /// `f32` zero-latency hybrid with spread tail ([`HybridConvolver`](crate::HybridConvolver)),
    /// head = partition = `B`.
    Hybrid {
        /// Head length and tail partition size `B`.
        block_size: usize,
    },
    /// `f32` zero-latency cost-optimized non-uniform convolver
    /// ([`NonUniformConvolver`](crate::engine::nonuniform::NonUniformConvolver)).
    NonUniform,
    /// Q1.31 direct FIR (`Q31DirectConvolver`, FIR Type I folding when symmetric, except on
    /// `riscv32`).
    Q31Direct,
    /// Q1.31 **approximate** direct FIR (`Q31ApproxDirectConvolver`, not bit-exact): only
    /// ever chosen with the `q31-approx-direct` feature, for filters of up to
    /// [`Q31_DIRECT_MAX_TAPS`] taps that it accepts (odd length, exactly even-symmetric, sum of
    /// magnitudes below about 4.0). Every other filter keeps the exact engines.
    Q31ApproxDirect,
    /// Q1.31 zero-latency hybrid (`Q31HybridConvolver`): exact direct head plus FFT tail,
    /// head = partition = `B` (burst tail, no spreading).
    Q31Hybrid {
        /// Head length and tail partition size `B`.
        block_size: usize,
    },
    /// Q1.31 zero-latency cost-optimized non-uniform convolver (`Q31NonUniformConvolver`).
    Q31NonUniform,
}

pub(super) const AUTO_F32_MAX_FDL_STAGES: usize = 4;
pub(super) const AUTO_Q31_MAX_FDL_STAGES: usize = 3;
pub(super) const AUTO_F32_MAX_BLOCK: usize = 8192;
pub(super) const AUTO_Q31_MAX_BLOCK: usize = 1024;

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

const fn min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// Largest usable FDL block size for `Convolver` at `taps`, capped at `min(ceiling, max(32, taps / 4))`
/// and obeying `Strategy2` causal clearance for callbacks of `callback` samples.
pub(super) const fn auto_max_block(taps: usize, ceiling: usize, callback: usize) -> usize {
    let quarter = max(32, taps / 4);
    let cap = min(ceiling, quarter);
    let mut best = 0;
    let mut i = 0;
    while i < OPTIMIZER_BLOCK_SIZES.len() {
        let b = OPTIMIZER_BLOCK_SIZES[i];
        if b <= cap && ClearancePolicy::Strategy2.min_offset_samples(b, callback) < taps {
            best = b;
        }
        i += 1;
    }
    best
}

/// Longest filter, in taps, that the automatic layer sizes and selects for: `2^22` (4,194,304 taps,
/// 16 MiB of `f32`, about 87 s at 48 kHz).
pub const AUTO_MAX_TAPS: usize = 1 << 22;

const fn clamp_taps(taps: usize) -> usize {
    if taps > AUTO_MAX_TAPS {
        AUTO_MAX_TAPS
    } else {
        taps
    }
}

/// Selects the `f32` engine for `taps` coefficients with no hints (64-sample callbacks,
/// worst-callback objective), from the cost model of the compilation target
/// ([`SelectionProfile::for_target_f32`]).
pub const fn select_f32(taps: usize) -> SelectedEngine {
    select_f32_with(taps, &Hints::DEFAULT)
}

/// [`select_f32`] for a given callback length and objective ([`Hints`]).
pub const fn select_f32_with(taps: usize, hints: &Hints) -> SelectedEngine {
    SelectionProfile::for_target_f32().select_f32(clamp_taps(taps), hints)
}

const fn nupc_upper_bound_f32(taps: usize, callback: usize) -> usize {
    if taps == 0 {
        return 0;
    }
    let b_max = auto_max_block(taps, AUTO_F32_MAX_BLOCK, callback);
    if b_max == 0 {
        return 2 * taps;
    }
    let mut eligible_count = 0usize;
    let mut i = 0;
    while i < OPTIMIZER_BLOCK_SIZES.len() {
        let b = OPTIMIZER_BLOCK_SIZES[i];
        if b <= b_max && ClearancePolicy::Strategy2.min_offset_samples(b, callback) < taps {
            eligible_count += 1;
        }
        i += 1;
    }
    let s_eff = min(AUTO_F32_MAX_FDL_STAGES, eligible_count);
    let b_cap = OPTIMIZER_BLOCK_SIZES[eligible_count - 1];
    let mut sum_b = 0usize;
    let mut j = 0;
    while j < s_eff {
        sum_b += OPTIMIZER_BLOCK_SIZES[eligible_count - 1 - j];
        j += 1;
    }
    let shared_in = max(2 * b_cap, taps);
    let state_spec =
        4 * taps + shared_in + 4 * (b_cap - 1) + 4 * (taps / 32 + s_eff) + 2 * sum_b + 2 * s_eff;
    let delay = 2 * sum_b;
    let scratch = 4 * b_cap;
    let engine_ub = state_spec + delay + scratch;
    let opt_sc = optimizer_scratch_len_f32(taps, b_cap, AUTO_F32_MAX_FDL_STAGES);
    max(engine_ub, opt_sc)
}

const fn nupc_upper_bound_q31(taps: usize, callback: usize) -> usize {
    let b_max = auto_max_block(taps, AUTO_Q31_MAX_BLOCK, callback);
    if b_max == 0 {
        return 3 * taps;
    }
    let mut eligible_count = 0usize;
    let mut i = 0;
    while i < OPTIMIZER_BLOCK_SIZES.len() {
        let b = OPTIMIZER_BLOCK_SIZES[i];
        if b <= b_max && ClearancePolicy::Strategy2.min_offset_samples(b, callback) < taps {
            eligible_count += 1;
        }
        i += 1;
    }
    let s_eff = min(AUTO_Q31_MAX_FDL_STAGES, eligible_count);
    let b_cap = OPTIMIZER_BLOCK_SIZES[eligible_count - 1];
    let mut sum_b = 0usize;
    let mut j = 0;
    while j < s_eff {
        sum_b += OPTIMIZER_BLOCK_SIZES[eligible_count - 1 - j];
        j += 1;
    }
    let shared_in = max(2 * b_cap, taps);
    let state_spec =
        4 * taps + shared_in + 4 * (b_cap - 1) + 6 * (taps / 32 + s_eff) + 8 * sum_b + 8 * s_eff;
    let delay = 4 * sum_b;
    let scratch = 4 * b_cap + 2;
    let engine_ub = state_spec + delay + scratch;
    let opt_sc = optimizer_scratch_len_i32(taps, b_cap, AUTO_Q31_MAX_FDL_STAGES);
    max(engine_ub, opt_sc)
}

const fn hybrid_len_f32(taps: usize, b: usize) -> usize {
    let head = if taps < b { taps } else { b };
    let mut total = 2 * head + 2 * b;
    if taps > b {
        let p = (taps - b).div_ceil(b);
        total += 4 * p * (b + 1) + b + 2 * b + 2 * (b + 1) + 2 * b;
    }
    total
}

/// Engine workspace (`f32` elements) required by [`select_f32`]`(taps)` with
/// [`RtFft`](crate::dsp::simd_fft::RtFft).
pub const fn engine_len_f32(taps: usize) -> usize {
    engine_len_f32_with(taps, &Hints::DEFAULT)
}

/// [`engine_len_f32`] for the engine [`select_f32_with`] picks under `hints`.
pub const fn engine_len_f32_with(taps: usize, hints: &Hints) -> usize {
    if taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    match select_f32_with(taps, hints) {
        SelectedEngine::Hybrid { block_size: b } => hybrid_len_f32(taps, b),
        SelectedEngine::NonUniform => nupc_upper_bound_f32(taps, hints.callback()),
        _ => 2 * taps,
    }
}

const fn worst_engine_len_f32(max_taps: usize, hints: &Hints) -> usize {
    let profile = SelectionProfile::for_target_f32();
    let mut worst = 2 * max_taps;
    let cap = select::hybrid_block_cap(max_taps);
    if max_taps > cap {
        worst = max(worst, hybrid_len_f32(max_taps, cap));
    }
    if max_taps >= profile.nupc_gate(hints.objective) {
        worst = max(worst, nupc_upper_bound_f32(max_taps, hints.callback()));
    }
    worst
}

/// Total `f32` workspace for any IR of up to `max_taps` taps in the `f32` domain.
pub const fn workspace_len_f32(max_taps: usize) -> usize {
    workspace_len_f32_with(max_taps, &Hints::DEFAULT)
}

/// [`workspace_len_f32`] for the engines [`select_f32_with`] picks under `hints`.
pub const fn workspace_len_f32_with(max_taps: usize, hints: &Hints) -> usize {
    if max_taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    worst_engine_len_f32(max_taps, hints) + max_taps
}

/// Longest filter that the opt-in approximate Q1.31 direct engine accepts.
pub const Q31_DIRECT_MAX_TAPS: usize = 256;

/// Selects the Q1.31 engine for `taps` coefficients, by length only, with no hints.
pub const fn select_q31(taps: usize) -> SelectedEngine {
    select_q31_with(taps, &Hints::DEFAULT)
}

/// [`select_q31`] for a given callback length and objective ([`Hints`]).
pub const fn select_q31_with(taps: usize, hints: &Hints) -> SelectedEngine {
    let taps = clamp_taps(taps);
    #[cfg(feature = "q31-approx-direct")]
    if taps <= Q31_DIRECT_MAX_TAPS {
        return SelectedEngine::Q31Direct;
    }
    SelectionProfile::for_target_q31().select_q31(taps, hints)
}

const fn direct_len_q31(taps: usize) -> usize {
    #[cfg(feature = "q31-approx-direct")]
    {
        max(
            3 * taps,
            crate::engine::direct::q31_approx::Q31ApproxDirectConvolver::workspace_len(taps),
        )
    }
    #[cfg(not(feature = "q31-approx-direct"))]
    {
        3 * taps
    }
}

const fn hybrid_len_q31(taps: usize, b: usize) -> usize {
    let head = if taps < b { taps } else { b };
    let mut total = 3 * head + 3 * b;
    if taps > b {
        let p = (taps - b).div_ceil(b);
        total += 4 * p * (b + 1) + 2 * p + 8 * b + 6;
    }
    total
}

/// Engine workspace (`i32` words) required by [`select_q31`]`(taps)`.
pub const fn engine_len_q31(taps: usize) -> usize {
    engine_len_q31_with(taps, &Hints::DEFAULT)
}

/// [`engine_len_q31`] for the engine [`select_q31_with`] picks under `hints`.
pub const fn engine_len_q31_with(taps: usize, hints: &Hints) -> usize {
    if taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    match select_q31_with(taps, hints) {
        SelectedEngine::Q31Hybrid { block_size: b } => hybrid_len_q31(taps, b),
        SelectedEngine::Q31NonUniform => nupc_upper_bound_q31(taps, hints.callback()),
        _ => direct_len_q31(taps),
    }
}

const fn worst_engine_len_q31(max_taps: usize, hints: &Hints) -> usize {
    let profile = SelectionProfile::for_target_q31();
    let mut worst = direct_len_q31(max_taps);
    let cap = min(select::hybrid_block_cap(max_taps), 1024);
    if max_taps > cap {
        worst = max(worst, hybrid_len_q31(max_taps, cap));
    }
    if max_taps >= profile.nupc_gate(hints.objective) {
        worst = max(worst, nupc_upper_bound_q31(max_taps, hints.callback()));
    }
    worst
}

/// Total `i32` workspace for any IR of up to `max_taps` taps in the Q1.31 domain.
pub const fn workspace_len_q31(max_taps: usize) -> usize {
    workspace_len_q31_with(max_taps, &Hints::DEFAULT)
}

/// [`workspace_len_q31`] for the engines [`select_q31_with`] picks under `hints`.
pub const fn workspace_len_q31_with(max_taps: usize, hints: &Hints) -> usize {
    if max_taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    let direct = if max_taps < Q31_DIRECT_MAX_TAPS {
        max_taps
    } else {
        Q31_DIRECT_MAX_TAPS
    };
    max(
        worst_engine_len_q31(max_taps, hints),
        direct_len_q31(direct),
    ) + max_taps
}

/// Workspace elements ([`NativeElem`]) for one channel of up to `max_taps` taps on the
/// compilation target.
pub const fn workspace_len(max_taps: usize) -> usize {
    workspace_len_with(max_taps, &Hints::DEFAULT)
}

/// [`workspace_len`] for the engines selected under `hints`.
pub const fn workspace_len_with(max_taps: usize, hints: &Hints) -> usize {
    if HAS_HARDWARE_FPU {
        workspace_len_f32_with(max_taps, hints)
    } else {
        workspace_len_q31_with(max_taps, hints)
    }
}

/// Statically sized, zero-initialized workspace in the native element type.
///
/// Place it in a `static` (e.g. via a `StaticCell`) on embedded targets; for long IRs it is
/// too large for a typical task stack.
pub struct Workspace<const N: usize> {
    buf: [NativeElem; N],
}

impl<const N: usize> Workspace<N> {
    /// Creates a zeroed workspace (usable in `const`/`static` initializers).
    pub const fn new() -> Self {
        Self {
            buf: [0 as NativeElem; N],
        }
    }

    /// Mutable view passed to [`Convolver::from_fir`] / [`Convolver::from_bytes`].
    pub fn as_mut_slice(&mut self) -> &mut [NativeElem] {
        &mut self.buf
    }
}

impl<const N: usize> AsRef<[NativeElem]> for Workspace<N> {
    fn as_ref(&self) -> &[NativeElem] {
        &self.buf
    }
}

impl<const N: usize> AsMut<[NativeElem]> for Workspace<N> {
    fn as_mut(&mut self) -> &mut [NativeElem] {
        &mut self.buf
    }
}

impl<const N: usize> Default for Workspace<N> {
    fn default() -> Self {
        Self::new()
    }
}

mod sealed {
    pub trait Sealed {}
    #[cfg(not(rtconv_no_fpu))]
    impl Sealed for f32 {}
    #[cfg(rtconv_q31)]
    impl Sealed for i32 {}
}

/// Workspace element type selecting the numeric domain (`f32` or `i32` = Q1.31). Sealed.
pub trait AutoElem: sealed::Sealed + Copy + 'static {
    /// Domain selected by this element type.
    const DOMAIN: Domain;

    #[doc(hidden)]
    fn prepare<'a>(
        fir: &Fir<'_>,
        channel: usize,
        workspace: &'a mut [Self],
        hints: &Hints,
    ) -> Result<Convolver<'a>, ConvError>;

    #[doc(hidden)]
    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [Self],
        hints: &Hints,
    ) -> Result<Convolver<'a>, ConvError>;
}

/// Exact integer headroom shift for `f32` taps (smallest `s <= 31` with
/// `max|h|·2^-s <= 32767/32768`), rejecting non-finite taps.
#[cfg(rtconv_q31)]
pub(super) fn f32_taps_headroom(ir: &[f32]) -> Result<u32, ConvError> {
    let mut shift = 0u32;
    for (index, &h) in ir.iter().enumerate() {
        let v = Ieee::from_f32_bits(h.to_bits());
        if matches!(v, Ieee::NonFinite { .. }) {
            return Err(ConvError::NonFiniteCoefficient { index });
        }
        while shift < 31 && ieee_exceeds_q15_headroom(v, shift) {
            shift += 1;
        }
    }
    Ok(shift)
}

#[cfg(not(rtconv_no_fpu))]
impl AutoElem for f32 {
    const DOMAIN: Domain = Domain::Float32;

    fn prepare<'a>(
        fir: &Fir<'_>,
        channel: usize,
        workspace: &'a mut [f32],
        hints: &Hints,
    ) -> Result<Convolver<'a>, ConvError> {
        let taps = fir.frames();
        let engine_len = engine_len_f32_with(taps, hints);
        let need = engine_len.saturating_add(taps);
        if workspace.len() < need {
            return Err(ConvError::WorkspaceTooSmall {
                required: need,
                provided: workspace.len(),
            });
        }
        let (engine_ws, scratch) = workspace.split_at_mut(engine_len);
        let ir = &mut scratch[..taps];
        fir.decode_f32(channel, ir)?;
        Self::prepare_f32_taps(ir, engine_ws, hints).map(|c| c.with_rate(fir.sample_rate()))
    }

    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [f32],
        hints: &Hints,
    ) -> Result<Convolver<'a>, ConvError> {
        Convolver::prepare_f32_engines(ir, workspace, hints)
    }
}

#[cfg(rtconv_q31)]
impl AutoElem for i32 {
    const DOMAIN: Domain = Domain::Q31;

    fn prepare<'a>(
        fir: &Fir<'_>,
        channel: usize,
        workspace: &'a mut [i32],
        hints: &Hints,
    ) -> Result<Convolver<'a>, ConvError> {
        let taps = fir.frames();
        let engine_len = engine_len_q31_with(taps, hints);
        let need = engine_len.saturating_add(taps);
        if workspace.len() < need {
            return Err(ConvError::WorkspaceTooSmall {
                required: need,
                provided: workspace.len(),
            });
        }
        let shift = fir.q15_headroom_shift(channel)?;
        let (engine_ws, scratch) = workspace.split_at_mut(engine_len);
        let ir = &mut scratch[..taps];
        fir.decode_q31(channel, shift, ir)?;
        let ir = &*ir;
        Convolver::prepare_q31_domain_with(taps, |i| ir[i], shift, engine_ws, hints)
            .map(|c| c.with_rate(fir.sample_rate()))
    }

    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [i32],
        hints: &Hints,
    ) -> Result<Convolver<'a>, ConvError> {
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let shift = f32_taps_headroom(ir)?;
        let tap = |i: usize| f32_to_q31_rne(ir[i], shift).map_or(0, |(v, _)| v);
        Convolver::prepare_q31_domain_with(ir.len(), tap, shift, workspace, hints)
    }
}
