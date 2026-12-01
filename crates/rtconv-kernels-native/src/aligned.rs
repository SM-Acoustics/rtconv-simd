// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

use crate::error::NativeError;

/// Alignment, in bytes, pffft's `f32` code requires of every buffer it is given (`VALIGNED`: 16
/// bytes for SSE, RVV and the 4-lane scalar fallback; the NEON and WASM builds check only 4, so 16
/// is the safe common value). The 32-byte alignment of pffft's AVX path belongs to its `double`
/// API, which is not vendored.
pub const REQUIRED_ALIGN_BYTES: usize = 16;

/// Alignment of the buffers [`AlignedBuf`] allocates: a cache line, a multiple of
/// [`REQUIRED_ALIGN_BYTES`].
pub const BUFFER_ALIGN_BYTES: usize = 64;

const F32_BYTES: usize = core::mem::size_of::<f32>();

const _: () = assert!(
    REQUIRED_ALIGN_BYTES.is_power_of_two()
        && BUFFER_ALIGN_BYTES.is_power_of_two()
        && BUFFER_ALIGN_BYTES >= REQUIRED_ALIGN_BYTES
);

/// `true` if `ptr` is aligned to [`REQUIRED_ALIGN_BYTES`] (a power of two, so a mask test).
#[inline]
pub fn is_aligned(ptr: *const f32) -> bool {
    (ptr as usize) & (REQUIRED_ALIGN_BYTES - 1) == 0
}

/// A heap buffer of `f32` whose first element is [`BUFFER_ALIGN_BYTES`]-aligned.
///
/// Built in safe Rust: the `Vec` is over-allocated by up to 15 elements and the window starts at
/// the first aligned element. The heap block never moves (the `Vec` is never resized), and every
/// native call re-validates the address anyway.
#[derive(Debug)]
pub struct AlignedBuf {
    storage: Vec<f32>,
    offset: usize,
    len: usize,
}

impl AlignedBuf {
    /// Allocates `len` zeroed elements. Setup-time only: it allocates.
    pub fn zeroed(len: usize) -> Result<Self, NativeError> {
        let pad = BUFFER_ALIGN_BYTES / F32_BYTES - 1;
        let total = len.checked_add(pad).ok_or(NativeError::OutOfMemory)?;
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(total)
            .map_err(|_| NativeError::OutOfMemory)?;
        storage.resize(total, 0.0);
        let misalign = (storage.as_ptr() as usize) % BUFFER_ALIGN_BYTES;
        let offset = if misalign == 0 {
            0
        } else {
            (BUFFER_ALIGN_BYTES - misalign) / F32_BYTES
        };
        Ok(Self {
            storage,
            offset,
            len,
        })
    }

    /// Number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` when the buffer has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The aligned window.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.storage
            .get(self.offset..self.offset + self.len)
            .unwrap_or_default()
    }

    /// The aligned window, mutable.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.storage
            .get_mut(self.offset..self.offset + self.len)
            .unwrap_or_default()
    }
}

/// Carves a [`REQUIRED_ALIGN_BYTES`]-aligned window of exactly `len` elements out of `scratch`.
///
/// The slices a caller hands to an engine (a workspace cut from one `&mut [f32]`) are only
/// 4-byte aligned; this skips at most 3 leading elements. `scratch` must therefore hold
/// `len + 3` elements in the worst case.
pub fn align_mut(scratch: &mut [f32], len: usize) -> Result<&mut [f32], NativeError> {
    let provided = scratch.len();
    let misalign = (scratch.as_ptr() as usize) % REQUIRED_ALIGN_BYTES;
    let skip = if misalign == 0 {
        0
    } else {
        (REQUIRED_ALIGN_BYTES - misalign) / F32_BYTES
    };
    scratch
        .get_mut(skip..)
        .and_then(|tail| tail.get_mut(..len))
        .ok_or(NativeError::ScratchTooSmall {
            required: len.saturating_add(REQUIRED_ALIGN_BYTES / F32_BYTES - 1),
            provided,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_is_aligned_for_every_length_and_zeroed() {
        for len in [0usize, 1, 3, 4, 15, 16, 17, 64, 1000, 16384] {
            let buf = AlignedBuf::zeroed(len).unwrap();
            assert_eq!(buf.len(), len);
            assert_eq!(buf.as_slice().len(), len);
            assert_eq!(buf.is_empty(), len == 0);
            assert!(is_aligned(buf.as_slice().as_ptr()), "len {len}");
            assert_eq!((buf.as_slice().as_ptr() as usize) % BUFFER_ALIGN_BYTES, 0);
            assert!(buf.as_slice().iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn aligned_buf_refuses_absurd_lengths_without_aborting() {
        assert_eq!(
            AlignedBuf::zeroed(usize::MAX).unwrap_err(),
            NativeError::OutOfMemory
        );
        assert_eq!(
            AlignedBuf::zeroed(usize::MAX / 2).unwrap_err(),
            NativeError::OutOfMemory
        );
    }

    #[test]
    fn align_mut_finds_an_aligned_window_from_every_4_byte_offset() {
        let mut backing = AlignedBuf::zeroed(256).unwrap();
        for start in 0..8 {
            let window = align_mut(&mut backing.as_mut_slice()[start..], 100).unwrap();
            assert_eq!(window.len(), 100);
            assert!(is_aligned(window.as_ptr()), "start {start}");
        }
    }

    #[test]
    fn align_mut_reports_the_worst_case_requirement() {
        let mut backing = AlignedBuf::zeroed(64).unwrap();
        // Misaligned by one element: needs 3 elements of padding on top of `len`.
        let err = align_mut(&mut backing.as_mut_slice()[1..11], 10).unwrap_err();
        assert_eq!(
            err,
            NativeError::ScratchTooSmall {
                required: 13,
                provided: 10
            }
        );
        assert!(align_mut(&mut [], 1).is_err());
        assert!(align_mut(&mut [], usize::MAX).is_err());
    }
}
