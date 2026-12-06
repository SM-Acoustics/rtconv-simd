// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Single-input crossover from a multi-channel FIR artifact.

use crate::dsp::backend::Backend;
use crate::dsp::fft::FftEngine;
use crate::engine::uniform::mimo::{MimoConfig, MimoConvolver};
use crate::error::ConvError;
use crate::formats::artifact::Fir;

/// Builds the crossover of a multi-channel [`Fir`]: channel `c` of `fir` is the filter of way
/// `c`, so the result has `1` input and `fir.channels()` outputs, with the input transformed
/// once per block however many ways there are ([`MimoConvolver`]).
///
/// The workspace must hold [`MimoConvolver::memory_requirements`] words **plus**
/// `fir.frames()` words, whose tail is used as decode scratch during preparation.
pub fn crossover_from_fir<'a, F: FftEngine>(
    fir: &Fir<'_>,
    block_size: usize,
    workspace: &'a mut [f32],
    backend: Backend,
    fft: F,
) -> Result<MimoConvolver<'a, F>, ConvError> {
    let frames = fir.frames();
    let config = MimoConfig {
        block_size,
        inputs: 1,
        outputs: fir.channels(),
        max_ir_len: frames,
    };
    let req = MimoConvolver::memory_requirements(config, &fft)?;
    let need = req.total_f32 + frames;
    if workspace.len() < need {
        return Err(ConvError::WorkspaceTooSmall {
            required: need,
            provided: workspace.len(),
        });
    }
    let (engine_ws, scratch) = workspace.split_at_mut(req.total_f32);
    let mut conv = MimoConvolver::prepare(config, engine_ws, backend, fft)?;
    let ir = &mut scratch[..frames];
    for way in 0..config.outputs {
        fir.decode_f32(way, ir)?;
        conv.set_path(0, way, ir)?;
    }
    Ok(conv)
}
