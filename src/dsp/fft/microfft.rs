// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Portable scalar fallback [`MicroFft`] powered by `microfft 0.6.0`.

use super::{FftEngine, FftSize};
use crate::error::ConvError;
use microfft::Complex32;

/// Primary `no_std`, allocation-free scalar FFT fallback backed by `microfft 0.6.0`.
///
/// Supports all sizes `N64` through `N16384` using `microfft`'s in-place real-input
/// transforms (`microfft::real::rfft_*`, requiring feature `size-16384` -> `16,380 B` sine ROM
/// so `rfft_16384`'s real-recombination stride stays in-bounds) operating exclusively inside the
/// caller-supplied `scratch` slice (`N` `f32` elements) with zero large stack buffers.
///
/// For `rfft_inverse`, a Hermitian-symmetric spectrum `X[k] = R[k] + j*I[k]` is mapped to the
/// real sequence `u[k] = R[k] + I[k]`, `u[N - k] = R[k] - I[k]`. Because `R` is even and `I`
/// is odd, the forward real DFT `U = RFFT(u)` satisfies:
/// `Re(U[n]) = sum R[k] cos(2*pi*k*n/N)` and `Im(U[n]) = -sum I[k] sin(2*pi*k*n/N)`, so
/// `x[n] = (Re(U[n]) + Im(U[n])) / N` and `x[N - n] = (Re(U[n]) - Im(U[n])) / N`.
/// This computes the inverse transform via an `N/2`-point inner CFFT (halving work compared
/// to `microfft::inverse::ifft_*`) while keeping peak stack usage minimal (`O(log N)` frames).
#[derive(Clone, Copy, Debug, Default)]
pub struct MicroFft;

impl MicroFft {
    /// Creates a new `MicroFft` instance.
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

#[inline]
fn unpack_microfft_rfft<const HALF: usize>(
    packed: &[Complex32; HALF],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
) {
    spec_re[0] = packed[0].re;
    spec_im[0] = 0.0;
    spec_re[HALF] = packed[0].im;
    spec_im[HALF] = 0.0;

    let mut k = 1;
    while k < HALF {
        spec_re[k] = packed[k].re;
        spec_im[k] = packed[k].im;
        k += 1;
    }
}

#[inline]
fn pack_hermitian_real(spec_re: &[f32], spec_im: &[f32], buf: &mut [f32], n: usize) {
    let half = n / 2;
    buf[0] = spec_re[0];
    buf[half] = spec_re[half];
    let mut k = 1;
    while k < half {
        let re = spec_re[k];
        let im = spec_im[k];
        buf[k] = re + im;
        buf[n - k] = re - im;
        k += 1;
    }
}

#[inline]
fn unpack_inverse_from_rfft<const HALF: usize>(packed: &[Complex32; HALF], time_out: &mut [f32]) {
    let n = HALF * 2;
    let inv_n = 1.0 / (n as f32);
    time_out[0] = packed[0].re * inv_n;
    time_out[HALF] = packed[0].im * inv_n;
    let mut k = 1;
    while k < HALF {
        let re = packed[k].re;
        let im = packed[k].im;
        time_out[k] = (re + im) * inv_n;
        time_out[n - k] = (re - im) * inv_n;
        k += 1;
    }
}

macro_rules! dispatch_microfft_forward {
    ($size:expr, $scratch:expr, $spec_re:expr, $spec_im:expr, $( $var:ident => ($n:expr, $half:expr, $func:ident) ),+ $(,)?) => {
        match $size {
            $(
                FftSize::$var => {
                    let Ok(buf): Result<&mut [f32; $n], _> = (&mut $scratch[..$n]).try_into() else {
                        return Err(ConvError::WorkspaceTooSmall {
                            required: $n,
                            provided: $scratch.len(),
                        });
                    };
                    let packed = microfft::real::$func(buf);
                    unpack_microfft_rfft::<$half>(packed, $spec_re, $spec_im);
                }
            )+
        }
    };
}

macro_rules! dispatch_microfft_inverse {
    ($size:expr, $scratch:expr, $time_out:expr, $( $var:ident => ($n:expr, $half:expr, $func:ident) ),+ $(,)?) => {
        match $size {
            $(
                FftSize::$var => {
                    let Ok(buf): Result<&mut [f32; $n], _> = (&mut $scratch[..$n]).try_into() else {
                        return Err(ConvError::WorkspaceTooSmall {
                            required: $n,
                            provided: $scratch.len(),
                        });
                    };
                    let packed = microfft::real::$func(buf);
                    unpack_inverse_from_rfft::<$half>(packed, $time_out);
                }
            )+
        }
    };
}

impl FftEngine for MicroFft {
    #[inline]
    fn name(&self) -> &'static str {
        "microfft-0.6.0 (radix-2 scalar)"
    }

    #[inline]
    fn is_simd_accelerated(&self) -> bool {
        false
    }

    #[inline]
    fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

    #[inline]
    fn scratch_len_f32(&self, size: FftSize) -> usize {
        size.len()
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let bins = size.spectrum_bins();
        if time_in.len() != n {
            return Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: time_in.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(ConvError::WorkspaceTooSmall {
                required: n,
                provided: scratch.len(),
            });
        }

        scratch[..n].copy_from_slice(time_in);
        dispatch_microfft_forward!(
            size,
            scratch,
            spec_re,
            spec_im,
            N64 => (64, 32, rfft_64),
            N128 => (128, 64, rfft_128),
            N256 => (256, 128, rfft_256),
            N512 => (512, 256, rfft_512),
            N1024 => (1024, 512, rfft_1024),
            N2048 => (2048, 1024, rfft_2048),
            N4096 => (4096, 2048, rfft_4096),
            N8192 => (8192, 4096, rfft_8192),
            N16384 => (16384, 8192, rfft_16384),
        );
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
        let n = size.len();
        let bins = size.spectrum_bins();
        if time_out.len() != n {
            return Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: time_out.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(ConvError::WorkspaceTooSmall {
                required: n,
                provided: scratch.len(),
            });
        }

        pack_hermitian_real(spec_re, spec_im, &mut scratch[..n], n);
        dispatch_microfft_inverse!(
            size,
            scratch,
            time_out,
            N64 => (64, 32, rfft_64),
            N128 => (128, 64, rfft_128),
            N256 => (256, 128, rfft_256),
            N512 => (512, 256, rfft_512),
            N1024 => (1024, 512, rfft_1024),
            N2048 => (2048, 1024, rfft_2048),
            N4096 => (4096, 2048, rfft_4096),
            N8192 => (8192, 4096, rfft_8192),
            N16384 => (16384, 8192, rfft_16384),
        );
        Ok(())
    }
}
