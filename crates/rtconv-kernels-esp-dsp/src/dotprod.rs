// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Safe `#![no_std]` dot-product wrapper over `espressif/esp-dsp` `dsps_dotprod_f32_{arp4,ansi}`.

use core::ffi::c_int;
use rtconv_kernels_esp_dsp_sys as ffi;
use rtconv_simd::ConvError;

/// Computes the `f32` inner product `sum_i a[i] * b[i]` using `esp-dsp`.
///
/// # Upstream over-read mitigation
/// `dsps_dotprod_f32_arp4.S` (v1.8.2, lines 44–57) pre-loads element 0 and executes `len` loop
/// iterations each loading the next element, which reads 1 `f32` (+4 B) past the end of `src1` and
/// `src2` (and loops indefinitely when `len <= 0`). To preserve Rust slice soundness without
/// patching vendored assembly:
/// - `len < 4` runs a pure-Rust scalar loop;
/// - `len >= 4` passes `len - 1` to the C/assembly kernel (highest loaded element is `len - 1`,
///   strictly inside both slices) and adds `a[len - 1] * b[len - 1]` in Rust.
pub fn dotprod_f32(a: &[f32], b: &[f32]) -> Result<f32, ConvError> {
    if a.len() != b.len() {
        return Err(ConvError::MismatchedBufferLength {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let len = a.len();
    if len > c_int::MAX as usize {
        return Err(ConvError::ArithmeticOverflow);
    }
    if len < 4 {
        let mut acc = 0.0f32;
        for i in 0..len {
            acc += a[i] * b[i];
        }
        return Ok(acc);
    }

    let safe_n = (len - 1) as c_int;
    let mut partial = 0.0f32;

    #[cfg(feature = "esp-dsp-pie")]
    // SAFETY: `a` and `b` are valid `&[f32]` slices of length `len >= 4` (4-byte aligned, matching
    // RV32F `flw`). Passing `safe_n = len - 1 >= 3` ensures the pre-load + `esp.lp.setup` loop in
    // `dsps_dotprod_f32_arp4.S` reads indices `0..=safe_n` = `0..=(len - 1)`, never past the end.
    // `partial` is a valid aligned `&mut f32`. The assembly clobbers only caller-saved registers
    // and touches no global state.
    let rc = unsafe { ffi::dsps_dotprod_f32_arp4(a.as_ptr(), b.as_ptr(), &mut partial, safe_n) };

    #[cfg(all(feature = "esp-dsp-ansi", not(feature = "esp-dsp-pie")))]
    // SAFETY: `a` and `b` have length `len > safe_n as usize`; `dsps_dotprod_f32_ansi` reads only
    // `0..safe_n` and writes `partial`. No global state or heap allocation.
    let rc = unsafe { ffi::dsps_dotprod_f32_ansi(a.as_ptr(), b.as_ptr(), &mut partial, safe_n) };

    if rc != 0 {
        return Err(ConvError::InvalidStateTransition);
    }
    Ok(partial + a[len - 1] * b[len - 1])
}
