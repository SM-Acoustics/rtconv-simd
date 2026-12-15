// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! A monolithic [`FftEngine`] for the tests: the scalar `rtfft` transform behind only the
//! required trait methods, so the staged-step defaults (one step per transform) are exercised
//! the way an external backend without staging would use them.

use rtconv_simd::error::ConvError;
use rtconv_simd::fft::{FftEngine, FftSize, RtFft};

/// Scalar `rtfft` transform reported as one monolithic step per direction.
#[derive(Clone, Copy, Debug)]
pub struct MonolithicFft(RtFft);

impl MonolithicFft {
    /// Engine over [`RtFft::scalar`].
    pub const fn new() -> Self {
        Self(RtFft::scalar())
    }
}

impl Default for MonolithicFft {
    fn default() -> Self {
        Self::new()
    }
}

impl FftEngine for MonolithicFft {
    fn name(&self) -> &'static str {
        "monolithic-scalar"
    }

    fn is_simd(&self) -> bool {
        false
    }

    fn supports_size(&self, size: FftSize) -> bool {
        FftEngine::supports_size(&self.0, size)
    }

    fn scratch_len(&self, size: FftSize) -> usize {
        FftEngine::scratch_len(&self.0, size)
    }

    fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        FftEngine::forward(&self.0, size, time_in, spec_re, spec_im, scratch)
    }

    fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        FftEngine::inverse(&self.0, size, spec_re, spec_im, time_out, scratch)
    }
}
