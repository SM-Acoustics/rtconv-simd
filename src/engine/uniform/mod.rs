// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Uniformly partitioned frequency-domain convolution (50 % overlap-save delay line), one file
//! per numeric domain. The non-uniform counterpart is [`crate::engine::nonuniform`].

pub mod f32;
pub mod mimo;
#[cfg(feature = "fixed-fft")]
pub mod q15;
#[cfg(rtconv_q31)]
pub mod q31;

pub use f32::{FilterBank, UniformConfig, UniformConvolver, UniformMemoryRequirements};
pub use mimo::{MimoConfig, MimoConvolver, MimoMemoryRequirements};
