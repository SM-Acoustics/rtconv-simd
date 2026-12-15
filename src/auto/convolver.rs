// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! [`Convolver`] preparation, configuration inspection, and reset.

use super::elem::AutoElem;
#[cfg(not(rtconv_no_fpu))]
use super::select;
use super::select::Hints;
#[cfg(not(rtconv_no_fpu))]
use super::workspace::{AUTO_F32_MAX_BLOCK, AUTO_F32_MAX_FDL_STAGES, select_f32_with};
#[cfg(rtconv_q31)]
use super::workspace::{AUTO_Q31_MAX_BLOCK, AUTO_Q31_MAX_FDL_STAGES, select_q31_with};
use super::workspace::{Domain, NativeElem, SelectedEngine};
#[cfg(not(rtconv_no_fpu))]
use crate::dsp::Backend;
#[cfg(not(rtconv_no_fpu))]
use crate::dsp::fft::RtFft;
#[cfg(not(rtconv_no_fpu))]
use crate::engine::direct::f32::{DirectConfig, DirectConvolver};
#[cfg(not(rtconv_no_fpu))]
use crate::engine::hybrid::f32::{HybridConfig, HybridConvolver, TailMode};
#[cfg(not(rtconv_no_fpu))]
use crate::engine::nonuniform::NonUniformConvolver;
use crate::error::ConvError;
use crate::formats::artifact::Fir;
#[cfg(any(not(rtconv_no_fpu), rtconv_q31))]
use crate::plan::ClearancePolicy;
#[cfg(not(rtconv_no_fpu))]
use crate::plan::optimizer::optimize_in_f32_scratch;
#[cfg(rtconv_q31)]
use crate::plan::optimizer::{ESP32_C6_FIXED_INTEGER_MODEL, optimize_in_i32_scratch};

/// Runtime description of the configuration chosen by [`Convolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvolverInfo {
    /// Numeric domain.
    pub domain: Domain,
    /// Selected engine.
    pub engine: SelectedEngine,
    /// FIR length in taps.
    pub taps: usize,
    /// Algorithmic latency in samples (always `0`).
    pub latency_samples: usize,
    /// Fixed-point load-time attenuation `2^-gain_shift` compensated at the output (`0` for
    /// `f32`).
    pub gain_shift: u32,
    /// Sample rate declared by the artifact (WAV only).
    pub sample_rate: Option<u32>,
}

/// Engines reachable from the automatic layer.
#[allow(clippy::large_enum_variant, clippy::enum_variant_names)]
pub(super) enum Engine<'a> {
    #[cfg(not(rtconv_no_fpu))]
    Direct(DirectConvolver<'a>),
    #[cfg(not(rtconv_no_fpu))]
    Hybrid(HybridConvolver<'a, RtFft>),
    #[cfg(not(rtconv_no_fpu))]
    NonUniform(NonUniformConvolver<'a, RtFft>),
    #[cfg(rtconv_q31)]
    Q31Direct(crate::engine::direct::q31::Q31DirectConvolver<'a>),
    #[cfg(feature = "q31-approx-direct")]
    Q31ApproxDirect(crate::engine::direct::q31_approx::Q31ApproxDirectConvolver<'a>),
    #[cfg(rtconv_q31)]
    Q31Hybrid(crate::engine::hybrid::q31::Q31HybridConvolver<'a>),
    #[cfg(rtconv_q31)]
    Q31NonUniform(crate::engine::nonuniform::q31::Q31NonUniformConvolver<'a>),
}

/// Zero-latency, zero-allocation convolver that configures itself from the FIR it is given.
///
/// All signal buffers, FDL spectra, and Q1.31 accumulators live inside the caller-supplied
/// workspace; the `Convolver` value itself holds only compact engine metadata and scheduler
/// state.
pub struct Convolver<'a> {
    pub(super) engine: Engine<'a>,
    pub(super) info: ConvolverInfo,
    pub(super) conversion_saturations: u64,
}

pub(super) fn check_hints(hints: &Hints) -> Result<(), ConvError> {
    if hints.is_valid() {
        Ok(())
    } else {
        Err(ConvError::InvalidBlockSize {
            block_size: hints.callback_len,
        })
    }
}

impl<'a> Convolver<'a> {
    /// Parses `bytes` with [`Fir::parse`] and prepares `channel` (see [`Self::from_fir`]).
    pub fn from_bytes<E: AutoElem>(
        bytes: &[u8],
        channel: usize,
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        Self::from_bytes_with(bytes, channel, workspace, &Hints::DEFAULT)
    }

    /// [`Self::from_bytes`] with environment hints ([`Hints`]).
    pub fn from_bytes_with<E: AutoElem>(
        bytes: &[u8],
        channel: usize,
        workspace: &'a mut [E],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        let fir = Fir::parse(bytes)?;
        Self::from_fir_with(&fir, channel, workspace, hints)
    }

    /// Prepares `channel` of `fir` in the numeric domain of `E` (use [`NativeElem`] /
    /// [`Workspace`](super::Workspace) for the target's natural domain).
    pub fn from_fir<E: AutoElem>(
        fir: &Fir<'_>,
        channel: usize,
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        Self::from_fir_with(fir, channel, workspace, &Hints::DEFAULT)
    }

    /// [`Self::from_fir`] with environment hints ([`Hints`]).
    ///
    /// # Errors
    /// [`ConvError::InvalidBlockSize`] if `hints.callback_len` is `0` or above
    /// [`MAX_CALLBACK_LEN`](super::MAX_CALLBACK_LEN); [`ConvError::SampleRateMismatch`] if the
    /// stream rate is known, the FIR declares one, and they differ.
    pub fn from_fir_with<E: AutoElem>(
        fir: &Fir<'_>,
        channel: usize,
        workspace: &'a mut [E],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        check_hints(hints)?;
        if let (Some(stream_hz), Some(fir_hz)) = (hints.stream_rate, fir.sample_rate())
            && stream_hz != fir_hz
        {
            return Err(ConvError::SampleRateMismatch {
                artifact_hz: fir_hz,
                stream_hz,
            });
        }
        E::prepare(fir, channel, workspace, hints)
    }

    /// Prepares the native domain ([`NativeElem`]) from `f32` taps.
    pub fn prepare_f32(ir: &[f32], workspace: &'a mut [NativeElem]) -> Result<Self, ConvError> {
        Self::prepare_f32_with(ir, workspace, &Hints::DEFAULT)
    }

    /// [`Self::prepare_f32`] with environment hints ([`Hints`]); the workspace must hold
    /// [`engine_len_f32_with`](super::engine_len_f32_with) /
    /// [`engine_len_q31_with`](super::engine_len_q31_with) words.
    pub fn prepare_f32_with(
        ir: &[f32],
        workspace: &'a mut [NativeElem],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        check_hints(hints)?;
        NativeElem::prepare_f32_taps(ir, workspace, hints)
    }

    /// `f32` engines from `f32` taps (hardware-FPU builds).
    #[cfg(not(rtconv_no_fpu))]
    pub(super) fn prepare_f32_engines(
        ir: &[f32],
        workspace: &'a mut [f32],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let taps = ir.len();
        let backend = Backend::detect_or_baseline();
        let engine_kind = select_f32_with(taps, hints);
        let engine = match engine_kind {
            SelectedEngine::Hybrid { block_size } => {
                let fft = RtFft::with_backend(backend.into());
                let cfg = HybridConfig {
                    head_len: block_size,
                    tail_block_size: block_size,
                    max_ir_len: taps,
                    tail_mode: TailMode::Spread,
                };
                Engine::Hybrid(HybridConvolver::prepare(ir, cfg, workspace, backend, fft)?)
            }
            SelectedEngine::NonUniform => {
                let fft = RtFft::with_backend(backend.into());
                let model = select::planner_model_f32();
                let (plan, _) = optimize_in_f32_scratch(
                    taps,
                    hints.callback(),
                    super::workspace::auto_max_block(taps, AUTO_F32_MAX_BLOCK, hints.callback()),
                    AUTO_F32_MAX_FDL_STAGES,
                    &model,
                    ClearancePolicy::Strategy2,
                    workspace,
                )?;
                Engine::NonUniform(NonUniformConvolver::prepare(
                    ir, plan, workspace, backend, fft,
                )?)
            }
            _ => Engine::Direct(DirectConvolver::prepare(
                ir,
                DirectConfig { max_ir_len: taps },
                workspace,
                backend,
            )?),
        };
        Ok(Self {
            engine,
            info: ConvolverInfo {
                domain: Domain::Float32,
                engine: engine_kind,
                taps,
                latency_samples: 0,
                gain_shift: 0,
                sample_rate: None,
            },
            conversion_saturations: 0,
        })
    }

    /// Prepares the **Q1.31** domain from `taps` Q1.31 taps (`tap(i) / 2^31`, scaled by `2^-gain_shift`).
    #[cfg(rtconv_q31)]
    pub fn prepare_q31_domain<F: Fn(usize) -> i32>(
        taps: usize,
        tap: F,
        gain_shift: u32,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        Self::prepare_q31_domain_with(taps, tap, gain_shift, workspace, &Hints::DEFAULT)
    }

    /// [`Self::prepare_q31_domain`] with environment hints ([`Hints`]).
    #[cfg(rtconv_q31)]
    pub fn prepare_q31_domain_with<F: Fn(usize) -> i32>(
        taps: usize,
        tap: F,
        gain_shift: u32,
        workspace: &'a mut [i32],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        use crate::engine::direct::q31::{Q31DirectConfig, Q31DirectConvolver};
        use crate::engine::hybrid::q31::{Q31HybridConfig, Q31HybridConvolver};
        use crate::engine::nonuniform::q31::Q31NonUniformConvolver;
        check_hints(hints)?;
        if taps == 0 {
            return Err(ConvError::EmptyIr);
        }
        let engine_kind = select_q31_with(taps, hints);
        #[cfg(feature = "q31-approx-direct")]
        let engine_kind = if engine_kind == SelectedEngine::Q31Direct
            && crate::engine::direct::q31_approx::Q31ApproxDirectConvolver::check_filter(taps, &tap)
                .is_ok()
        {
            SelectedEngine::Q31ApproxDirect
        } else {
            engine_kind
        };
        let engine = match engine_kind {
            #[cfg(feature = "q31-approx-direct")]
            SelectedEngine::Q31ApproxDirect => Engine::Q31ApproxDirect(
                crate::engine::direct::q31_approx::Q31ApproxDirectConvolver::prepare_with(
                    taps,
                    tap,
                    crate::engine::direct::q31_approx::Q31ApproxDirectConfig { max_ir_len: taps },
                    workspace,
                )?,
            ),
            SelectedEngine::Q31Direct => Engine::Q31Direct(Q31DirectConvolver::prepare_with(
                taps,
                tap,
                Q31DirectConfig { max_ir_len: taps },
                workspace,
            )?),
            SelectedEngine::Q31Hybrid { block_size } => {
                Engine::Q31Hybrid(Q31HybridConvolver::prepare_with(
                    taps,
                    tap,
                    Q31HybridConfig {
                        head_len: block_size,
                        tail_block_size: block_size,
                        max_ir_len: taps,
                    },
                    workspace,
                )?)
            }
            _ => {
                let plan = optimize_in_i32_scratch(
                    taps,
                    hints.callback(),
                    super::workspace::auto_max_block(taps, AUTO_Q31_MAX_BLOCK, hints.callback()),
                    AUTO_Q31_MAX_FDL_STAGES,
                    &ESP32_C6_FIXED_INTEGER_MODEL,
                    ClearancePolicy::Strategy2,
                    workspace,
                )?;
                Engine::Q31NonUniform(Q31NonUniformConvolver::prepare_with(
                    taps, tap, plan, None, workspace,
                )?)
            }
        };
        Ok(Self::fixed_q31(engine, engine_kind, taps, gain_shift))
    }

    #[cfg(rtconv_q31)]
    fn fixed_q31(
        engine: Engine<'a>,
        engine_kind: SelectedEngine,
        taps: usize,
        gain_shift: u32,
    ) -> Self {
        Self {
            engine,
            info: ConvolverInfo {
                domain: Domain::Q31,
                engine: engine_kind,
                taps,
                latency_samples: 0,
                gain_shift: gain_shift.min(31),
                sample_rate: None,
            },
            conversion_saturations: 0,
        }
    }

    pub(super) fn with_rate(mut self, rate: Option<u32>) -> Self {
        self.info.sample_rate = rate;
        self
    }

    /// Configuration chosen at preparation time.
    #[inline]
    pub const fn info(&self) -> ConvolverInfo {
        self.info
    }

    /// Output samples clipped by fixed-point saturation or I/O format conversion since
    /// preparation or [`Self::reset`].
    pub fn saturation_count(&self) -> u64 {
        let engine: u64 = match &self.engine {
            #[cfg(rtconv_q31)]
            Engine::Q31Direct(c) => c.saturation_count(),
            #[cfg(feature = "q31-approx-direct")]
            Engine::Q31ApproxDirect(c) => c.saturation_count(),
            #[cfg(rtconv_q31)]
            Engine::Q31Hybrid(c) => c.saturation_count(),
            #[cfg(rtconv_q31)]
            Engine::Q31NonUniform(c) => c.saturation_count(),
            #[cfg(not(rtconv_no_fpu))]
            Engine::Direct(_) | Engine::Hybrid(_) | Engine::NonUniform(_) => 0,
        };
        engine.saturating_add(self.conversion_saturations)
    }

    /// Clears all signal state (history, FDL rings, delay lines) keeping the filter.
    pub fn reset(&mut self) {
        match &mut self.engine {
            #[cfg(not(rtconv_no_fpu))]
            Engine::Direct(c) => c.reset(),
            #[cfg(not(rtconv_no_fpu))]
            Engine::Hybrid(c) => c.reset(),
            #[cfg(not(rtconv_no_fpu))]
            Engine::NonUniform(c) => c.reset(),
            #[cfg(rtconv_q31)]
            Engine::Q31Direct(c) => c.reset(),
            #[cfg(feature = "q31-approx-direct")]
            Engine::Q31ApproxDirect(c) => c.reset(),
            #[cfg(rtconv_q31)]
            Engine::Q31Hybrid(c) => c.reset(),
            #[cfg(rtconv_q31)]
            Engine::Q31NonUniform(c) => c.reset(),
        }
        self.conversion_saturations = 0;
    }
}
