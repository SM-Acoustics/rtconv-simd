// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Native-width `f32` lane helpers shared by the kernels, written against the
//! [`rtcore_dsp::simd`] port so no SIMD library type appears in this crate.

use rtcore_dsp::simd::{Backend, FloatVec, Isa, Kernel};

/// Lanes of the native `f32` vector of `I`.
#[inline(always)]
pub(super) const fn lanes<I: Isa>() -> usize {
    <I::F32 as FloatVec<I>>::LANES
}

/// All lanes set to `value`.
#[inline(always)]
pub(super) fn splat<I: Isa>(isa: I, value: f32) -> I::F32 {
    <I::F32 as FloatVec<I>>::splat(isa, value)
}

/// Loads the first [`lanes`] elements of `src`.
///
/// Every caller slices exactly one vector; a shorter `src` (unreachable) reads as zeros instead
/// of panicking inside the audio callback.
#[inline(always)]
pub(super) fn ld<I: Isa>(isa: I, src: &[f32]) -> I::F32 {
    match <I::F32 as FloatVec<I>>::split_load(isa, src) {
        Some((v, _)) => v,
        None => splat(isa, 0.0),
    }
}

/// Stores `v` into the first [`lanes`] elements of `dst` (nothing is written if `dst` is
/// shorter than one vector, which no caller does).
#[inline(always)]
pub(super) fn st<I: Isa>(v: I::F32, dst: &mut [f32]) {
    let _ = v.split_store(dst);
}

struct NativeLanes;

impl Kernel for NativeLanes {
    type Output = usize;
    #[inline(always)]
    fn run<I: Isa>(self, _isa: I) -> usize {
        lanes::<I>()
    }
}

/// Native `f32` vector width of `backend`'s instruction set (`1` for [`Backend::scalar`]).
#[inline]
pub fn native_f32_lanes(backend: Backend) -> usize {
    if backend.is_scalar() {
        1
    } else {
        backend.dispatch(NativeLanes)
    }
}
