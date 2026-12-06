// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Domain dispatch trait ([`AutoElem`]) and Q1.31 tap headroom calculation.

use super::convolver::Convolver;
use super::select::Hints;
use super::workspace::Domain;
#[cfg(not(rtconv_no_fpu))]
use super::workspace::engine_len_f32_with;
#[cfg(rtconv_q31)]
use super::workspace::engine_len_q31_with;
use crate::error::ConvError;
use crate::formats::artifact::Fir;
#[cfg(rtconv_q31)]
use crate::formats::numconv::{Ieee, f32_to_q31_rne, ieee_exceeds_q15_headroom};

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
