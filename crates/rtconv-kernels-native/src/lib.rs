// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Safe Rust wrapper over the optional native (C) DSP kernels of `rtconv-simd`: today the
//! single-precision real FFT and spectral multiply-accumulate of the vendored
//! [pffft](https://github.com/marton78/pffft) v1.3.2 (provenance: `docs/PROVENANCE.md`), plus the
//! choice between it and the Rust backends.
//!
//! ## Choosing a backend
//! [`select`] turns a [`BackendChoice`] (`Scalar`, `RustSimd`, `Native`, `Auto`) into the
//! `SimdBackend` and `FftBackend` that the generic engines of `rtconv_simd` take, at setup time.
//! The `Auto` rule is on [`BackendChoice`]: it never picks `Native`.
//!
//! ## What is, and is not, promised
//! - **Opt-in.** Without the `native-kernels` feature this crate holds only the selection between
//!   the Rust backends, contains no C and `forbid(unsafe_code)` applies;
//!   [`NATIVE_KERNELS_COMPILED`] tells whether `Native` can be chosen. With it, the only `unsafe`
//!   in the workspace outside tests is here and in `rtconv-kernels-native-sys`.
//! - **Not `no_std`, not `no_alloc`.** Setting up a transform allocates (`malloc` inside pffft,
//!   `Vec` for [`AlignedBuf`]) and the C library needs a C runtime. Running a transform does not
//!   allocate, lock, call the OS or panic: every precondition is checked in safe Rust first and
//!   reported as a [`NativeError`]. Choose the backend and build all plans at setup, never inside
//!   the audio callback.
//! - **Alignment.** pffft's `f32` code needs 16-byte aligned buffers ([`REQUIRED_ALIGN_BYTES`]); its
//!   own `assert` aborts the process otherwise (and it does not even check the work buffer).
//!   Every call here validates the alignment of each buffer first. [`AlignedBuf`] allocates 64-byte
//!   aligned buffers and [`align_mut`] carves an aligned window out of a caller's slice.
//! - **Scale.** The raw calls ([`Setup`], [`RealFft`]) are not normalized, in either layout or
//!   direction: backward(forward(x)) = N * x. Normalize with `1 / N`, which is exact in `f32` for
//!   every power-of-two size, or pass it as `scaling` to [`Setup::zconvolve_accumulate`]. The
//!   [`NativeFft`] adapter is the exception, on purpose: the `FftBackend` contract requires a
//!   normalized inverse, and it applies `1 / N` there and nowhere else.
//! - **Numerics.** IEEE 754 single precision, no fast-math (the build refuses it) and no FMA
//!   contraction. Results are *not* bit-identical to the Rust backends; the differential tests
//!   state the measured error.

#![cfg_attr(not(feature = "native-kernels"), forbid(unsafe_code))]
// The docs link to items that only exist with the feature; the build with it checks every link.
#![cfg_attr(
    not(feature = "native-kernels"),
    allow(rustdoc::broken_intra_doc_links)
)]
#![cfg_attr(
    feature = "native-kernels",
    deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)
)]
#![warn(missing_docs)]

/// `true` when this build contains the native backend (feature `native-kernels`).
pub const NATIVE_KERNELS_COMPILED: bool = cfg!(feature = "native-kernels");

mod select;
pub use select::{AnyFft, Backend, BackendChoice, BackendKind, select};

#[cfg(feature = "native-kernels")]
mod aligned;
#[cfg(feature = "native-kernels")]
mod error;
#[cfg(feature = "native-kernels")]
mod fft_backend;
#[cfg(feature = "native-kernels")]
mod setup;

#[cfg(feature = "native-kernels")]
pub use aligned::{AlignedBuf, BUFFER_ALIGN_BYTES, REQUIRED_ALIGN_BYTES, align_mut, is_aligned};
#[cfg(feature = "native-kernels")]
pub use error::{Buffer, NativeError};
#[cfg(feature = "native-kernels")]
pub use fft_backend::NativeFft;
#[cfg(feature = "native-kernels")]
pub use setup::{Direction, Layout, MAX_SIZE, RealFft, Setup, simd_arch, simd_lanes};
