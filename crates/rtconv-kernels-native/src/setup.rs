// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

use core::ffi::{CStr, c_int};
use core::ptr::NonNull;

use rtconv_kernels_native_sys as ffi;

use crate::aligned::{AlignedBuf, REQUIRED_ALIGN_BYTES, is_aligned};
use crate::error::{Buffer, NativeError};

/// Largest transform size accepted: its twiddle tables take `4 * N` bytes (4 MiB), which keeps
/// a typo from asking the C allocator for gigabytes. The repository's engines stop at 16384.
pub const MAX_SIZE: usize = 1 << 20;

/// Direction of a transform or of a reorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Time to frequency (reorder: unordered spectrum to ordered).
    Forward,
    /// Frequency to time, **not** normalized: the result is `N` times the signal (reorder:
    /// ordered spectrum to unordered).
    Backward,
}

/// Spectral layout of a real transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Canonical: `N / 2` interleaved complex values (`re[k], im[k]`), with the real DC value in
    /// the real part of entry 0 and the real Nyquist value in its imaginary part (the same packing
    /// as `microfft`). Costs a reorder pass inside pffft.
    Ordered,
    /// pffft's internal SIMD-friendly order: opaque, only meaningful to
    /// [`Setup::zconvolve_accumulate`], [`Setup::reorder`] and the backward unordered transform.
    Unordered,
}

type CTransform = unsafe extern "C" fn(
    *const ffi::PFFFT_Setup,
    *const f32,
    *mut f32,
    *mut f32,
    ffi::pffft_direction_t,
);

fn c_transform(layout: Layout) -> CTransform {
    match layout {
        Layout::Ordered => ffi::pffft_transform_ordered,
        Layout::Unordered => ffi::pffft_transform,
    }
}

fn c_direction(direction: Direction) -> ffi::pffft_direction_t {
    match direction {
        Direction::Forward => ffi::pffft_direction_t::PFFFT_FORWARD,
        Direction::Backward => ffi::pffft_direction_t::PFFFT_BACKWARD,
    }
}

/// An owned pffft setup for real transforms of one size: the precomputed twiddle tables.
///
/// RAII: dropping it calls `pffft_destroy_setup`. It is read-only after creation and can be shared
/// between threads (see the `Send`/`Sync` justification below).
#[derive(Debug)]
pub struct Setup {
    ptr: NonNull<ffi::PFFFT_Setup>,
    n: usize,
}

// SAFETY: a `PFFFT_Setup` is written only by `pffft_new_setup`; afterwards every pffft function
// takes it as `const PFFFT_Setup *` and writes nothing through it. Checked in the vendored v1.3.2
// (the only stores to the setup are in `pffft_new_setup`; there is no file-scope mutable state;
// `docs/PROVENANCE.md`, "Audit findings that the safe wrapper relies on") and documented upstream ("this struct can be
// shared by many threads as it contains only read-only data", `pffft.h`). `pffft_destroy_setup`
// runs once, in `Drop`, which has exclusive access. Moving the owner to another thread and
// sharing `&Setup` are therefore sound.
unsafe impl Send for Setup {}
// SAFETY: see the `Send` justification above; `&Setup` only allows read-only calls.
unsafe impl Sync for Setup {}

impl Drop for Setup {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from a successful `pffft_new_setup`, is owned by `self` alone and has
        // not been destroyed (`Drop` runs once).
        unsafe { ffi::pffft_destroy_setup(self.ptr.as_ptr()) }
    }
}

impl Setup {
    /// Creates a setup for real transforms of `n` points. Setup-time only: it allocates.
    ///
    /// `n` must be a size pffft supports (`pffft_is_valid_size`) and at most [`MAX_SIZE`].
    pub fn new_real(n: usize) -> Result<Self, NativeError> {
        if n > MAX_SIZE {
            return Err(NativeError::InvalidSize { n });
        }
        let c_n = c_int::try_from(n).map_err(|_| NativeError::InvalidSize { n })?;
        // SAFETY: a pure function of its two integer arguments; it touches no memory.
        let valid = unsafe { ffi::pffft_is_valid_size(c_n, ffi::pffft_transform_t::PFFFT_REAL) };
        if valid == 0 {
            return Err(NativeError::InvalidSize { n });
        }
        // SAFETY: `c_n` is a valid size for a real transform (checked just above), so the call
        // only allocates and fills the tables; it returns `NULL` when an allocation fails.
        let raw = unsafe { ffi::pffft_new_setup(c_n, ffi::pffft_transform_t::PFFFT_REAL) };
        let ptr = NonNull::new(raw).ok_or(NativeError::SetupAllocationFailed)?;
        Ok(Self { ptr, n })
    }

    /// Transform size `N`: the length of every time-domain and spectral buffer.
    #[inline]
    pub fn size(&self) -> usize {
        self.n
    }

    fn check(&self, what: Buffer, buf: &[f32]) -> Result<(), NativeError> {
        if buf.len() != self.n {
            return Err(NativeError::LengthMismatch {
                what,
                expected: self.n,
                actual: buf.len(),
            });
        }
        if !is_aligned(buf.as_ptr()) {
            return Err(NativeError::Misaligned {
                what,
                required: REQUIRED_ALIGN_BYTES,
            });
        }
        Ok(())
    }

    fn check_work(&self, work: &[f32]) -> Result<(), NativeError> {
        if work.len() < self.n {
            return Err(NativeError::ScratchTooSmall {
                required: self.n,
                provided: work.len(),
            });
        }
        if !is_aligned(work.as_ptr()) {
            return Err(NativeError::Misaligned {
                what: Buffer::Work,
                required: REQUIRED_ALIGN_BYTES,
            });
        }
        Ok(())
    }

    /// Real transform of `input` into `output` (both `N` elements, 16-byte aligned) using the
    /// caller's pre-allocated, aligned `work` (at least `N` elements).
    ///
    /// `work` is mandatory: pffft is never given `NULL`, so it never falls back to its stack
    /// allocation. Backward transforms are not normalized (see [`Direction::Backward`]).
    ///
    /// Nothing is called, and `output` is untouched, when a precondition fails.
    pub fn transform(
        &self,
        layout: Layout,
        direction: Direction,
        input: &[f32],
        output: &mut [f32],
        work: &mut [f32],
    ) -> Result<(), NativeError> {
        self.check(Buffer::Input, input)?;
        self.check(Buffer::Output, output)?;
        self.check_work(work)?;
        let call = c_transform(layout);
        // SAFETY: `self.ptr` is a live setup for real transforms of `self.n` points. `input` and
        // `output` have exactly `self.n` elements and `work` at least `self.n` (the size pffft
        // documents for a real transform); the three are 16-byte aligned (checked above), which is
        // what its `VALIGNED` assert and its vector loads need, and `work` is non-null because it
        // holds at least `self.n >= 32` elements. `input` is shared and `output` and `work` are
        // exclusive borrows of distinct slices, so no written range overlaps another buffer.
        unsafe {
            call(
                self.ptr.as_ptr(),
                input.as_ptr(),
                output.as_mut_ptr(),
                work.as_mut_ptr(),
                c_direction(direction),
            );
        }
        Ok(())
    }

    /// [`Setup::transform`] with one buffer as input and output, which `pffft.h` allows for both
    /// transforms ("input and output may alias"). Same preconditions, same (absent) scaling.
    pub fn transform_in_place(
        &self,
        layout: Layout,
        direction: Direction,
        buf: &mut [f32],
        work: &mut [f32],
    ) -> Result<(), NativeError> {
        self.check(Buffer::Input, buf)?;
        self.check_work(work)?;
        let data = buf.as_mut_ptr();
        let call = c_transform(layout);
        // SAFETY: `self.ptr` is a live real setup of `self.n` points; `data` points to exactly
        // `self.n` elements and `work` to at least `self.n`, both 16-byte aligned (checked above).
        // Input and output are the same buffer, which pffft documents as allowed; both pointers
        // derive from one exclusive borrow, and `work` is a different exclusive borrow.
        unsafe {
            call(
                self.ptr.as_ptr(),
                data,
                data,
                work.as_mut_ptr(),
                c_direction(direction),
            );
        }
        Ok(())
    }

    /// Converts between the unordered and the ordered layout (`Forward`: unordered to ordered).
    /// `input` and `output` are `N` elements, 16-byte aligned, and cannot alias.
    pub fn reorder(
        &self,
        direction: Direction,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), NativeError> {
        self.check(Buffer::Input, input)?;
        self.check(Buffer::Output, output)?;
        // SAFETY: `self.ptr` is a live real setup; `input` and `output` have exactly `self.n`
        // elements and are 16-byte aligned (checked above); `output` is an exclusive borrow, so it
        // does not overlap `input` (pffft requires that for a reorder).
        unsafe {
            ffi::pffft_zreorder(
                self.ptr.as_ptr(),
                input.as_ptr(),
                output.as_mut_ptr(),
                c_direction(direction),
            );
        }
        Ok(())
    }

    /// `ab += (a * b) * scaling`, bin by bin, on **unordered** spectra of this setup (from
    /// `transform(Layout::Unordered, Direction::Forward, ..)`, not reordered). DC and Nyquist are
    /// real values and are multiplied as such. All three buffers are `N` elements, 16-byte
    /// aligned. Pass `1.0 / N` as `scaling` to fold the inverse transform's normalization in.
    pub fn zconvolve_accumulate(
        &self,
        a: &[f32],
        b: &[f32],
        ab: &mut [f32],
        scaling: f32,
    ) -> Result<(), NativeError> {
        self.check(Buffer::SpectrumA, a)?;
        self.check(Buffer::SpectrumB, b)?;
        self.check(Buffer::SpectrumAb, ab)?;
        // SAFETY: `self.ptr` is a live real setup; `a`, `b` and `ab` have exactly `self.n`
        // elements and are 16-byte aligned (checked above). `a` and `b` are only read (they may be
        // the same slice); `ab` is an exclusive borrow, so it overlaps neither (pffft would allow
        // aliasing, this wrapper does not need it).
        unsafe {
            ffi::pffft_zconvolve_accumulate(
                self.ptr.as_ptr(),
                a.as_ptr(),
                b.as_ptr(),
                ab.as_mut_ptr(),
                scaling,
            );
        }
        Ok(())
    }
}

/// A [`Setup`] with its own pre-allocated, aligned scratch: the form to use when the caller owns
/// aligned buffers and wants the scratch handled for it. `work` is owned here, allocated once in
/// [`RealFft::new`] and never `NULL`, so a transform cannot reach pffft's stack fallback.
#[derive(Debug)]
pub struct RealFft {
    setup: Setup,
    work: AlignedBuf,
}

impl RealFft {
    /// Creates the setup and its scratch. Setup-time only: it allocates.
    pub fn new(n: usize) -> Result<Self, NativeError> {
        let setup = Setup::new_real(n)?;
        let work = AlignedBuf::zeroed(n)?;
        Ok(Self { setup, work })
    }

    /// The underlying setup (for [`Setup::zconvolve_accumulate`] and [`Setup::reorder`]).
    #[inline]
    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// Like [`Setup::transform`], with the internal scratch. Does not allocate.
    ///
    /// **Nothing is scaled**, in either layout or direction: `Backward(Forward(x)) = N * x`, and
    /// the caller multiplies by `1 / N`. Only the [`NativeFft`](crate::NativeFft) adapter
    /// normalizes, because the `FftBackend` contract of `rtconv_simd` requires it.
    pub fn transform(
        &mut self,
        layout: Layout,
        direction: Direction,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), NativeError> {
        self.setup
            .transform(layout, direction, input, output, self.work.as_mut_slice())
    }
}

/// Name of the SIMD code path pffft was **compiled** with (`"SSE1"`, `"NEON"`, `"4xScalar"`, ...).
/// pffft's float code has no run-time dispatch, so this is the path every transform takes.
pub fn simd_arch() -> &'static str {
    // SAFETY: `pffft_simd_arch` takes no arguments and returns the address of a NUL-terminated
    // string literal (`VARCH`) with static storage duration, never `NULL`.
    let name = unsafe { CStr::from_ptr(ffi::pffft_simd_arch()) };
    name.to_str().unwrap_or("unknown")
}

/// Vector width, in `f32` lanes, of the compiled code path (4, or 1 for the scalar build).
pub fn simd_lanes() -> usize {
    // SAFETY: a pure function without arguments.
    let lanes = unsafe { ffi::pffft_simd_size() };
    usize::try_from(lanes).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Setup>();
        assert_send_sync::<AlignedBuf>();
    }

    #[test]
    fn c_asserts_follow_the_build_profile() {
        // Debug builds keep pffft's `assert()` (alignment); release builds compile them out
        // (`NDEBUG`) unless the `c-asserts` feature asks otherwise. Either way the wrapper
        // validates alignment first.
        let expected = cfg!(debug_assertions) || cfg!(feature = "c-asserts");
        assert_eq!(ffi::C_ASSERTS_ENABLED, expected);
    }

    #[test]
    fn simd_path_is_reported() {
        assert!(!simd_arch().is_empty());
        assert!(matches!(simd_lanes(), 1 | 4), "{}", simd_lanes());
    }
}
