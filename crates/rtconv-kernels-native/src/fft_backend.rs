// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! pffft as an `rtconv_simd` [`FftEngine`].

use rtconv_simd::ConvError;
use rtconv_simd::fft::{FftEngine, FftSize};

use crate::aligned::align_mut;
use crate::error::NativeError;
use crate::setup::{Direction, Layout, Setup, simd_arch};

/// The pffft transform behind the [`FftEngine`] contract of `rtconv_simd`, so that every generic
/// engine (`UniformConvolver`, `HybridConvolver`, `NonUniformConvolver`, `MimoConvolver`,
/// `FilterBank`) can run it. Only the transforms are native: the spectral multiply-accumulate of
/// those engines stays the Rust kernel selected by their [`Backend`](rtconv_simd::fft::Backend).
///
/// ## Contract, as for the Rust backends
/// - Spectra are split-complex, `N / 2 + 1` bins, with zero imaginary part at DC and Nyquist.
///   pffft's ordered layout is converted to and from it (one extra pass over the data).
/// - `rfft_inverse` **is** normalized by `1 / N` (exact in `f32`, `N` being a power of two), unlike
///   the raw [`Setup::transform`].
/// - Errors are the same `ConvError` values `MicroFft` returns for the same bad lengths.
/// - After [`NativeFft::new`], a transform neither allocates (C included, see `tests/no_c_alloc.rs`)
///   nor panics.
///
/// ## What differs
/// - The scratch is `2 N + 3` words (an aligned `N`-word buffer plus pffft's `N`-word work area;
///   the engines' workspaces are only 4-byte aligned), against `N` for the Rust backends.
/// - No staged (time-distributed) transform: `NonUniformConvolver` gets the same output, but runs
///   each large transform within a single callback, however much slack its stage has. Measured
///   effect: `docs/NATIVE_KERNELS.md`.
#[derive(Debug)]
pub struct NativeFft {
    setups: Vec<Setup>,
}

impl NativeFft {
    /// Creates the setup of every [`FftSize`] (`64..=16384`). Setup-time only: it allocates.
    // shortcut: all nine sizes are built (about 128 KB of twiddles) so any engine and any NUPC plan
    // works; add a size-selective constructor if a host needs less.
    pub fn new() -> Result<Self, NativeError> {
        let setups = FftSize::ALL
            .iter()
            .map(|size| Setup::new_real(size.len()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { setups })
    }

    fn setup(&self, size: FftSize) -> Option<&Setup> {
        self.setups.iter().find(|setup| setup.size() == size.len())
    }

    /// The setup for `size` and two aligned `N`-word windows of `scratch`.
    fn buffers<'s>(
        &self,
        size: FftSize,
        scratch: &'s mut [f32],
    ) -> Result<(&Setup, &'s mut [f32], &'s mut [f32]), ConvError> {
        let setup = self.setup(size).ok_or(ConvError::UnsupportedFftSize {
            fft_size: size.len(),
        })?;
        let required = self.scratch_len_f32(size);
        let provided = scratch.len();
        // Checked against the worst case, so that acceptance never depends on where the caller's
        // slice happens to start.
        let too_small = ConvError::WorkspaceTooSmall { required, provided };
        if provided < required {
            return Err(too_small);
        }
        let window = align_mut(scratch, 2 * size.len()).map_err(|_| too_small)?;
        let (buf, work) = window.split_at_mut(size.len());
        Ok((setup, buf, work))
    }
}

fn check_len(expected: usize, actual: usize) -> Result<(), ConvError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ConvError::MismatchedBufferLength { expected, actual })
    }
}

fn check_bins(bins: usize, spec_re: &[f32], spec_im: &[f32]) -> Result<(), ConvError> {
    let actual = spec_re.len().min(spec_im.len());
    if actual >= bins {
        Ok(())
    } else {
        Err(ConvError::MismatchedBufferLength {
            expected: bins,
            actual,
        })
    }
}

impl FftEngine for NativeFft {
    fn name(&self) -> &'static str {
        "pffft-1.3.2 (native)"
    }

    fn is_simd_accelerated(&self) -> bool {
        // pffft's scalar builds report "Scalar" or "4xScalar".
        !simd_arch().contains("Scalar")
    }

    fn supports_size(&self, size: FftSize) -> bool {
        self.setup(size).is_some()
    }

    fn scratch_len_f32(&self, size: FftSize) -> usize {
        // Two `N`-word windows, plus up to 3 words skipped to reach a 16-byte boundary.
        2 * size.len() + 3
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let half = size.half_len();
        check_len(size.len(), time_in.len())?;
        check_bins(size.spectrum_bins(), spec_re, spec_im)?;
        let (setup, buf, work) = self.buffers(size, scratch)?;
        buf.copy_from_slice(time_in);
        setup
            .transform_in_place(Layout::Ordered, Direction::Forward, buf, work)
            .map_err(|_| ConvError::BackendUnavailable)?;

        // Packed (DC and Nyquist share entry 0) to split-complex.
        spec_re[0] = buf[0];
        spec_im[0] = 0.0;
        spec_re[half] = buf[1];
        spec_im[half] = 0.0;
        for ((re, im), pair) in spec_re[1..half]
            .iter_mut()
            .zip(&mut spec_im[1..half])
            .zip(buf[2..].as_chunks::<2>().0)
        {
            *re = pair[0];
            *im = pair[1];
        }
        Ok(())
    }

    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let half = size.half_len();
        check_len(size.len(), time_out.len())?;
        check_bins(size.spectrum_bins(), spec_re, spec_im)?;
        let (setup, buf, work) = self.buffers(size, scratch)?;

        // Split-complex to packed; the imaginary parts of DC and Nyquist have no slot (ignored, as
        // by the other backends).
        buf[0] = spec_re[0];
        buf[1] = spec_re[half];
        for (pair, (re, im)) in buf[2..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(spec_re[1..half].iter().zip(&spec_im[1..half]))
        {
            pair[0] = *re;
            pair[1] = *im;
        }
        setup
            .transform_in_place(Layout::Ordered, Direction::Backward, buf, work)
            .map_err(|_| ConvError::BackendUnavailable)?;

        let inv_n = 1.0 / size.len() as f32;
        for (out, value) in time_out.iter_mut().zip(buf.iter()) {
            *out = *value * inv_n;
        }
        Ok(())
    }
}
