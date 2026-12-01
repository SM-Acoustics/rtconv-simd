// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

use core::fmt;

/// The buffer an error is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buffer {
    /// Time-domain or spectral input of a transform or reorder.
    Input,
    /// Output of a transform or reorder.
    Output,
    /// Scratch of a transform.
    Work,
    /// First operand of a spectral product.
    SpectrumA,
    /// Second operand of a spectral product.
    SpectrumB,
    /// Accumulator of a spectral product.
    SpectrumAb,
}

/// Why a native call was refused or could not be set up. Nothing here is raised after the C
/// library has started running: every variant means pffft was **not** called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeError {
    /// `n` is not a real-transform size pffft supports (`32 * 2^a * 3^b * 5^c` for the 4-lane
    /// code) or is above [`MAX_SIZE`](crate::MAX_SIZE).
    InvalidSize {
        /// The requested size.
        n: usize,
    },
    /// pffft could not allocate its twiddle tables (`pffft_new_setup` returned `NULL`).
    SetupAllocationFailed,
    /// A buffer could not be allocated.
    OutOfMemory,
    /// A buffer does not have the length the setup needs.
    LengthMismatch {
        /// The offending buffer.
        what: Buffer,
        /// Required length in `f32` elements.
        expected: usize,
        /// Length passed.
        actual: usize,
    },
    /// A buffer is not aligned to [`REQUIRED_ALIGN_BYTES`](crate::REQUIRED_ALIGN_BYTES).
    Misaligned {
        /// The offending buffer.
        what: Buffer,
        /// Required alignment in bytes.
        required: usize,
    },
    /// The scratch is shorter than the transform needs.
    ScratchTooSmall {
        /// Required length in `f32` elements.
        required: usize,
        /// Length passed.
        provided: usize,
    },
}

impl fmt::Display for NativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSize { n } => write!(f, "unsupported native real FFT size {n}"),
            Self::SetupAllocationFailed => f.write_str("pffft could not allocate its setup"),
            Self::OutOfMemory => f.write_str("could not allocate a native buffer"),
            Self::LengthMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what:?} has {actual} elements, {expected} needed"),
            Self::Misaligned { what, required } => {
                write!(f, "{what:?} is not aligned to {required} bytes")
            }
            Self::ScratchTooSmall { required, provided } => {
                write!(f, "scratch has {provided} elements, {required} needed")
            }
        }
    }
}

impl std::error::Error for NativeError {}
