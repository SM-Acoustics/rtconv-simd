// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Single-input crossover from a multi-channel FIR artifact.

use crate::dsp::backend::SimdBackend;
use crate::dsp::fft::FftBackend;
use crate::engine::uniform::mimo::{MimoConfig, MimoConvolver};
use crate::error::ConvError;
use crate::formats::artifact::FirArtifact;

/// Builds the crossover of a multi-channel artifact: channel `c` of `artifact` is the filter of way
/// `c`, so the result has `1` input and `artifact.channels()` outputs, with the input transformed
/// once per block however many ways there are ([`MimoConvolver`]). rePhase writes one file per
/// way; a multi-channel WAV with one channel per way is the same thing in one file.
///
/// The workspace must hold [`MimoConvolver::memory_requirements`] words **plus**
/// `artifact.frames()` words, whose tail is used as decode scratch during preparation.
///
/// # Errors
/// [`ConvError::WorkspaceTooSmall`] if the workspace is shorter, the errors of
/// [`MimoConvolver::memory_requirements`] for an unsupported `block_size`, and
/// [`ConvError::Artifact`] if a channel cannot be decoded.
pub fn crossover_from_artifact<'a, F: FftBackend>(
    artifact: &FirArtifact<'_>,
    block_size: usize,
    workspace: &'a mut [f32],
    backend: SimdBackend,
    fft: F,
) -> Result<MimoConvolver<'a, F>, ConvError> {
    let frames = artifact.frames();
    let config = MimoConfig {
        block_size,
        inputs: 1,
        outputs: artifact.channels(),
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
        artifact.decode_f32(way, ir)?;
        conv.set_path(0, way, ir)?;
    }
    Ok(conv)
}
