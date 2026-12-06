// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Safe `#![no_std]` `FftEngine` over `espressif/esp-dsp` v1.8.2 `f32` radix-2 and radix-4 FFTs.

use crate::tables::{TW_R2_BITREV, TW_R4_LINEAR, TW_R4_TABLE_SIZE, TW_REAL_Q};
use core::ffi::c_int;
use rtconv_kernels_esp_dsp_sys as ffi;
use rtconv_simd::ConvError;
use rtconv_simd::fft::{FftEngine, FftSize};

/// `#![no_std]`, zero-allocation `FftEngine` powered by `espressif/esp-dsp` v1.8.2.
///
/// Supports all `FftSize` values (`N64..=N16384`) with `scratch_len_f32(size) == size.len() + 3`
/// (3 words of internal padding so the caller slice is aligned to 16 bytes for `fc32_t`) and
/// zero per-instance RAM (`Send + Sync + Copy`). Twiddle tables live in `.rodata`; neither setup
/// nor processing allocates.
///
/// Dispatch by complex length `M = N / 2`:
/// - Powers of 4 (`M ∈ {64, 256, 1024, 4096}`, i.e. `N ∈ {128, 512, 2048, 8192}`): radix-4 DIF
///   (`dsps_fft4r_fc32_{arp4,ansi}_`).
/// - Odd powers of 2 (`M ∈ {32, 128, 512, 2048, 8192}`, i.e. `N ∈ {64, 256, 1024, 4096, 16384}`):
///   radix-2 DIF (`dsps_fft2r_fc32_{arp4,ansi}_`).
#[derive(Debug, Default, Clone, Copy)]
pub struct EspDspFft;

impl EspDspFft {
    /// Creates a handle to the stateless `esp-dsp` FFT backend (zero allocation, zero setup work).
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

/// Bit-reversal for `0 <= k < 2^log2_m`.
#[inline(always)]
const fn rev2(k: usize, log2_m: u32) -> usize {
    ((k as u32).reverse_bits() >> (32 - log2_m)) as usize
}

/// Base-4 digit reversal for `0 <= k < 4^(log2_m / 2)` (`log2_m` even).
#[inline(always)]
const fn rev4(k: usize, log2_m: u32) -> usize {
    let r = (k as u32).reverse_bits();
    let swapped = ((r & 0xAAAA_AAAA) >> 1) | ((r & 0x5555_5555) << 1);
    (swapped >> (32 - log2_m)) as usize
}

#[inline(always)]
const fn uses_radix4(m: usize) -> bool {
    let log2_m = m.trailing_zeros();
    (log2_m & 1) == 0 && m <= TW_R4_TABLE_SIZE
}

/// Extra `f32` padding elements needed in `scratch` to guarantee a 16-byte-aligned `N`-float
/// window inside any 4-byte-aligned `&mut [f32]` (satisfies C `fc32_t`'s 8-byte alignment in
/// `dsps_fft4r_fc32_ansi.c` and 16-byte SIMD alignment).
const SCRATCH_ALIGN_PAD: usize = 3;

/// Returns a 16-byte-aligned `n`-float sub-slice of `scratch` (`scratch.len() >= n + 3`).
#[inline]
fn aligned_scratch_mut(scratch: &mut [f32], n: usize) -> Result<&mut [f32], ConvError> {
    let required = n + SCRATCH_ALIGN_PAD;
    if scratch.len() < required {
        return Err(ConvError::WorkspaceTooSmall {
            required,
            provided: scratch.len(),
        });
    }
    let addr = scratch.as_ptr() as usize;
    let misalign_f32 = (addr >> 2) & 3;
    let offset = (4 - misalign_f32) & 3;
    Ok(&mut scratch[offset..offset + n])
}

/// Runs the `M`-point complex DIF FFT in-place on `buf[0..2*M]` (must be >= 8-byte aligned).
/// Returns `true` if radix-4 (digit-4 reversed output) was used, `false` for radix-2 (bit-reversed).
fn complex_fft_in_place(buf: &mut [f32], m: usize) -> Result<bool, ConvError> {
    if !m.is_power_of_two() || !(16..=8192).contains(&m) {
        return Err(ConvError::UnsupportedFftSize { fft_size: m * 2 });
    }
    if buf.len() < 2 * m {
        return Err(ConvError::WorkspaceTooSmall {
            required: 2 * m,
            provided: buf.len(),
        });
    }
    debug_assert_eq!((buf.as_ptr() as usize) % 16, 0);

    #[cfg(all(feature = "esp-dsp-ansi", not(feature = "esp-dsp-pie")))]
    {
        // SAFETY: host ANSI-only helper sets two `uint8_t` flags (`dsps_fft2r_initialized`,
        // `dsps_fft4r_initialized`) to `1` so unpatched `*_ansi_` accepts our `.rodata` tables
        // without calling `dsps_fft*_init_fc32` or `malloc`. Idempotent write of constant `1`.
        unsafe { ffi::rtconv_esp_dsp_ansi_mark_initialized() };
    }

    if uses_radix4(m) {
        // C prototypes take `*mut f32`, but both `dsps_fft4r_fc32_arp4.S` and
        // `dsps_fft4r_fc32_ansi.c` only read `table` (verified in docs/PROVENANCE.md).
        let table_ptr = TW_R4_LINEAR.0.as_ptr().cast_mut();

        #[cfg(feature = "esp-dsp-pie")]
        let rc = {
            let wind_step = TW_R4_TABLE_SIZE / m;
            // SAFETY: `m` is an even power of 2 in `16..=4096` (power of 4), so `t6` and `a1` in
            // `dsps_fft4r_fc32_arp4.S` terminate cleanly without `esp.lp.setup 0, 0`. `buf` holds
            // at least `2 * m` valid 16-byte-aligned `f32`s. `TW_R4_LINEAR` holds 3072 complex
            // pairs (16-byte aligned), exceeding the maximum loaded index
            // `3 * (m/4 - 1) * wind_step < 3072`, and is read-only. No global state or
            // callee-saved registers are mutated.
            unsafe {
                ffi::dsps_fft4r_fc32_arp4_(
                    buf.as_mut_ptr(),
                    m as c_int,
                    table_ptr,
                    wind_step as c_int,
                )
            }
        };

        #[cfg(all(feature = "esp-dsp-ansi", not(feature = "esp-dsp-pie")))]
        // SAFETY: `buf` and `TW_R4_LINEAR` are 16-byte aligned (satisfying `fc32_t` 8-byte union
        // alignment in `dsps_fft4r_fc32_ansi.c`); note `dsps_fft4r_fc32_ansi_` takes `table_size`
        // (4096) rather than `wind_step` (it computes `table_size / m` internally).
        let rc = unsafe {
            ffi::dsps_fft4r_fc32_ansi_(
                buf.as_mut_ptr(),
                m as c_int,
                table_ptr,
                TW_R4_TABLE_SIZE as c_int,
            )
        };

        if rc != 0 {
            return Err(ConvError::UnsupportedFftSize { fft_size: m * 2 });
        }
        Ok(true)
    } else {
        // C prototypes take `*mut f32`, but both `dsps_fft2r_fc32_arp4.S` and
        // `dsps_fft2r_fc32_ansi.c` only read `w` (verified in docs/PROVENANCE.md).
        let w_ptr = TW_R2_BITREV.0.as_ptr().cast_mut();

        #[cfg(feature = "esp-dsp-pie")]
        // SAFETY: `m` is a power of two in `16..=8192`, `buf` has at least `2 * m` valid `f32`s,
        // and `TW_R2_BITREV` has 4096 complex pairs (`>= m / 2`) in bit-reversed prefix-invariant
        // order and is strictly read-only. Assembly clobbers only caller-saved registers.
        let rc = unsafe { ffi::dsps_fft2r_fc32_arp4_(buf.as_mut_ptr(), m as c_int, w_ptr) };

        #[cfg(all(feature = "esp-dsp-ansi", not(feature = "esp-dsp-pie")))]
        // SAFETY: same length/read-only invariants for `dsps_fft2r_fc32_ansi_`.
        let rc = unsafe { ffi::dsps_fft2r_fc32_ansi_(buf.as_mut_ptr(), m as c_int, w_ptr) };

        if rc != 0 {
            return Err(ConvError::UnsupportedFftSize { fft_size: m * 2 });
        }
        Ok(false)
    }
}

impl FftEngine for EspDspFft {
    fn name(&self) -> &'static str {
        #[cfg(feature = "esp-dsp-pie")]
        {
            "esp-dsp-1.8.2 (ESP32-P4 RV32F + xesploop)"
        }
        #[cfg(all(feature = "esp-dsp-ansi", not(feature = "esp-dsp-pie")))]
        {
            "esp-dsp-1.8.2 (ANSI C reference)"
        }
    }

    fn is_simd_accelerated(&self) -> bool {
        // Honest reporting: ESP32-P4 PIE 128-bit `xespv` is integer-only; the `f32` `*_arp4.S`
        // kernels use scalar RV32F + `xesploop` hardware loops, not vector SIMD.
        false
    }

    fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

    fn scratch_len_f32(&self, size: FftSize) -> usize {
        size.len() + SCRATCH_ALIGN_PAD
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        input: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let m = n / 2;
        let bins = size.spectrum_bins();
        if input.len() != n {
            return Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: input.len(),
            });
        }
        let min_bins = out_re.len().min(out_im.len());
        if min_bins < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: min_bins,
            });
        }
        let buf = aligned_scratch_mut(scratch, n)?;
        buf.copy_from_slice(input);
        let is_r4 = complex_fft_in_place(buf, m)?;

        let log2_m = m.trailing_zeros();
        let rev = |k: usize| -> usize {
            if is_r4 {
                rev4(k, log2_m)
            } else {
                rev2(k, log2_m)
            }
        };

        // DC and Nyquist (rev(0) == 0).
        let z0_re = buf[0];
        let z0_im = buf[1];
        out_re[0] = z0_re + z0_im;
        out_im[0] = 0.0;
        out_re[m] = z0_re - z0_im;
        out_im[m] = 0.0;

        // Midpoint bin k = M/2.
        let half_m = m / 2;
        let r_mid = rev(half_m);
        out_re[half_m] = buf[2 * r_mid];
        out_im[half_m] = -buf[2 * r_mid + 1];

        // Paired bins k = 1..M/2 with fused permutation + real-FFT untangling.
        let step = 8192 / m;
        for k in 1..half_m {
            let rk = rev(k);
            let rmk = rev(m - k);
            let ar = buf[2 * rk];
            let ai = buf[2 * rk + 1];
            let br = buf[2 * rmk];
            let bi = buf[2 * rmk + 1];

            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let or = 0.5 * (ai + bi);
            let oi = 0.5 * (br - ar);

            let idx = k * step;
            let c = TW_REAL_Q[idx];
            let s = TW_REAL_Q[4096 - idx];
            let tr = or * c + oi * s;
            let ti = oi * c - or * s;

            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[m - k] = er - tr;
            out_im[m - k] = ti - ei;
        }
        Ok(())
    }

    fn rfft_inverse(
        &self,
        size: FftSize,
        in_re: &[f32],
        in_im: &[f32],
        output: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let m = n / 2;
        let bins = size.spectrum_bins();
        let min_bins = in_re.len().min(in_im.len());
        if min_bins < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: min_bins,
            });
        }
        if output.len() != n {
            return Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: output.len(),
            });
        }
        let buf = aligned_scratch_mut(scratch, n)?;
        let inv_n = 1.0f32 / (n as f32);

        // Pack conj(Z[k]) / M = conj(2 * Z[k]) / N into `buf`.
        buf[0] = (in_re[0] + in_re[m]) * inv_n;
        buf[1] = -(in_re[0] - in_re[m]) * inv_n;

        let half_m = m / 2;
        buf[2 * half_m] = 2.0 * in_re[half_m] * inv_n;
        buf[2 * half_m + 1] = 2.0 * in_im[half_m] * inv_n;

        let step = 8192 / m;
        for k in 1..half_m {
            let xr_k = in_re[k];
            let xi_k = in_im[k];
            let xr_mk = in_re[m - k];
            let xi_mk = in_im[m - k];

            let ar = xr_k + xr_mk;
            let ai = xi_k - xi_mk;
            let dr = xr_k - xr_mk;
            let di = xi_k + xi_mk;

            let idx = k * step;
            let c = TW_REAL_Q[idx];
            let s = TW_REAL_Q[4096 - idx];
            let tr = c * dr - s * di;
            let ti = s * dr + c * di;

            buf[2 * k] = (ar - ti) * inv_n;
            buf[2 * k + 1] = -(ai + tr) * inv_n;
            buf[2 * (m - k)] = (ar + ti) * inv_n;
            buf[2 * (m - k) + 1] = (ai - tr) * inv_n;
        }

        let is_r4 = complex_fft_in_place(buf, m)?;

        let log2_m = m.trailing_zeros();
        if is_r4 {
            for n_idx in 0..m {
                let r = rev4(n_idx, log2_m);
                output[2 * n_idx] = buf[2 * r];
                output[2 * n_idx + 1] = -buf[2 * r + 1];
            }
        } else {
            for n_idx in 0..m {
                let r = rev2(n_idx, log2_m);
                output[2 * n_idx] = buf[2 * r];
                output[2 * n_idx + 1] = -buf[2 * r + 1];
            }
        }
        Ok(())
    }
}
