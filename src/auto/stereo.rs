// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Stereo wrapper around two [`Convolver`] channels.

use super::IO_CHUNK;
#[cfg(rtconv_q31)]
use super::IO_CHUNK_Q31;
use super::convolver::Convolver;
use super::elem::AutoElem;
use super::select::Hints;
use super::workspace::{workspace_len, workspace_len_with};
use crate::error::ConvError;
use crate::formats::artifact::Fir;

/// Two independent [`Convolver`]s for a stereo FIR artifact (`L/R`), or the same mono FIR
/// applied to both channels (dual mono).
pub struct StereoConvolver<'a> {
    left: Convolver<'a>,
    right: Convolver<'a>,
}

/// Workspace elements ([`NativeElem`](super::NativeElem)) for a stereo pair of up to `max_taps`
/// taps per channel.
pub const fn stereo_workspace_len(max_taps: usize) -> usize {
    workspace_len(max_taps).saturating_mul(2)
}

/// [`stereo_workspace_len`] for the engines selected under `hints`.
pub const fn stereo_workspace_len_with(max_taps: usize, hints: &Hints) -> usize {
    workspace_len_with(max_taps, hints).saturating_mul(2)
}

impl<'a> StereoConvolver<'a> {
    /// Prepares channels 0/1 of a stereo FIR, or channel 0 twice for a mono FIR.
    /// The workspace is split in two equal halves.
    pub fn from_fir<E: AutoElem>(fir: &Fir<'_>, workspace: &'a mut [E]) -> Result<Self, ConvError> {
        Self::from_fir_with(fir, workspace, &Hints::DEFAULT)
    }

    /// [`Self::from_fir`] with environment hints ([`Hints`]); each channel gets half of the
    /// workspace, sized with [`stereo_workspace_len_with`].
    pub fn from_fir_with<E: AutoElem>(
        fir: &Fir<'_>,
        workspace: &'a mut [E],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        let half = workspace.len() / 2;
        let (wl, wr) = workspace.split_at_mut(half);
        let right_ch = if fir.channels() >= 2 { 1 } else { 0 };
        Ok(Self {
            left: Convolver::from_fir_with(fir, 0, wl, hints)?,
            right: Convolver::from_fir_with(fir, right_ch, wr, hints)?,
        })
    }

    /// Parses `bytes` and prepares a stereo pair (see [`Self::from_fir`]).
    pub fn from_bytes<E: AutoElem>(
        bytes: &[u8],
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        let fir = Fir::parse(bytes)?;
        Self::from_fir(&fir, workspace)
    }

    /// [`Self::from_bytes`] with environment hints ([`Hints`]).
    pub fn from_bytes_with<E: AutoElem>(
        bytes: &[u8],
        workspace: &'a mut [E],
        hints: &Hints,
    ) -> Result<Self, ConvError> {
        let fir = Fir::parse(bytes)?;
        Self::from_fir_with(&fir, workspace, hints)
    }

    /// Left channel convolver.
    pub fn left(&mut self) -> &mut Convolver<'a> {
        &mut self.left
    }

    /// Right channel convolver.
    pub fn right(&mut self) -> &mut Convolver<'a> {
        &mut self.right
    }

    /// Processes planar `f32` stereo blocks.
    pub fn process_f32(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<(), ConvError> {
        self.left.process_f32(in_l, out_l)?;
        self.right.process_f32(in_r, out_r)
    }

    /// Processes planar Q1.15 stereo blocks.
    pub fn process_i16(
        &mut self,
        in_l: &[i16],
        in_r: &[i16],
        out_l: &mut [i16],
        out_r: &mut [i16],
    ) -> Result<(), ConvError> {
        self.left.process_i16(in_l, out_l)?;
        self.right.process_i16(in_r, out_r)
    }

    /// Processes planar Q1.31 / 24- or 32-bit stereo blocks.
    pub fn process_i32(
        &mut self,
        in_l: &[i32],
        in_r: &[i32],
        out_l: &mut [i32],
        out_r: &mut [i32],
    ) -> Result<(), ConvError> {
        self.left.process_i32(in_l, out_l)?;
        self.right.process_i32(in_r, out_r)
    }

    /// Processes planar `f32` stereo channels in place, zero allocation.
    pub fn process_f32_in_place(
        &mut self,
        ch0: &mut [f32],
        ch1: &mut [f32],
    ) -> Result<(), ConvError> {
        Convolver::check_len(ch0.len(), ch1.len())?;
        self.left.process_f32_in_place(ch0)?;
        self.right.process_f32_in_place(ch1)
    }

    /// Processes planar Q1.15 stereo channels in place, zero allocation.
    pub fn process_i16_in_place(
        &mut self,
        ch0: &mut [i16],
        ch1: &mut [i16],
    ) -> Result<(), ConvError> {
        Convolver::check_len(ch0.len(), ch1.len())?;
        self.left.process_i16_in_place(ch0)?;
        self.right.process_i16_in_place(ch1)
    }

    /// Processes planar Q1.31 stereo channels in place, zero allocation.
    pub fn process_i32_in_place(
        &mut self,
        ch0: &mut [i32],
        ch1: &mut [i32],
    ) -> Result<(), ConvError> {
        Convolver::check_len(ch0.len(), ch1.len())?;
        self.left.process_i32_in_place(ch0)?;
        self.right.process_i32_in_place(ch1)
    }

    /// Processes interleaved `L R L R ...` Q1.31 frames in place (32-bit I2S slots).
    #[cfg(rtconv_q31)]
    pub fn process_interleaved_i32(&mut self, frames: &mut [i32]) -> Result<(), ConvError> {
        if !frames.len().is_multiple_of(2) {
            return Err(ConvError::MismatchedBufferLength {
                expected: frames.len() + 1,
                actual: frames.len(),
            });
        }
        let mut x = [0i32; IO_CHUNK_Q31];
        let mut y = [0i32; IO_CHUNK_Q31];
        let (pairs, _) = frames.as_chunks_mut::<2>();
        for chunk in pairs.chunks_mut(IO_CHUNK_Q31) {
            let n = chunk.len();
            for (offset, conv) in [(0, &mut self.left), (1, &mut self.right)] {
                for (d, frame) in x[..n].iter_mut().zip(chunk.iter()) {
                    *d = frame[offset];
                }
                conv.process_i32(&x[..n], &mut y[..n])?;
                for (frame, &v) in chunk.iter_mut().zip(&y[..n]) {
                    frame[offset] = v;
                }
            }
        }
        Ok(())
    }

    /// Processes interleaved `L R L R ...` Q1.15 frames (typical I2S DMA layout) in place.
    pub fn process_interleaved_i16(&mut self, frames: &mut [i16]) -> Result<(), ConvError> {
        if !frames.len().is_multiple_of(2) {
            return Err(ConvError::MismatchedBufferLength {
                expected: frames.len() + 1,
                actual: frames.len(),
            });
        }
        let mut l = [0i16; IO_CHUNK];
        let mut r = [0i16; IO_CHUNK];
        let mut lo = [0i16; IO_CHUNK];
        let mut ro = [0i16; IO_CHUNK];
        for chunk in frames.chunks_mut(2 * IO_CHUNK) {
            let n = chunk.len() / 2;
            for i in 0..n {
                l[i] = chunk[2 * i];
                r[i] = chunk[2 * i + 1];
            }
            self.left.process_i16(&l[..n], &mut lo[..n])?;
            self.right.process_i16(&r[..n], &mut ro[..n])?;
            for i in 0..n {
                chunk[2 * i] = lo[i];
                chunk[2 * i + 1] = ro[i];
            }
        }
        Ok(())
    }

    /// Resets both channels.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }
}
