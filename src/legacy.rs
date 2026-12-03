// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Former module paths, kept so existing code keeps compiling.
//!
//! The canonical layout is `engine::{direct, uniform, hybrid, nonuniform}`, `plan`, `dsp`,
//! `formats` and `auto` (see `docs/ARCHITECTURE.md`, section "Migration map"). Everything here is
//! hidden from the documentation and re-exports the canonical items; the paths that used the
//! word `partitioned` (renamed `uniform`) and the type names derived from it are deprecated.

#![allow(deprecated)]

#[doc(hidden)]
pub mod artifact {
    pub use crate::formats::artifact::*;
}
#[doc(hidden)]
pub mod direct {
    pub use crate::engine::direct::f32::*;
}
#[doc(hidden)]
pub mod fft {
    pub use crate::dsp::fft::*;
}
#[doc(hidden)]
pub mod hybrid {
    pub use crate::engine::hybrid::f32::*;
}
#[doc(hidden)]
pub mod simd_fft {
    pub use crate::dsp::simd_fft::*;
}
#[doc(hidden)]
pub mod simd_kernels {
    pub use crate::dsp::simd_kernels::*;
}

/// Former name of [`crate::UniformConvolver`].
#[deprecated(since = "0.1.0", note = "renamed to `UniformConvolver`")]
pub type PartitionedConvolver<'a, F = crate::MicroFftBackend> = crate::UniformConvolver<'a, F>;
/// Former name of [`crate::UniformConfig`].
#[deprecated(since = "0.1.0", note = "renamed to `UniformConfig`")]
pub type PartitionedConfig = crate::UniformConfig;
/// Former name of [`crate::UniformMemoryRequirements`].
#[deprecated(since = "0.1.0", note = "renamed to `UniformMemoryRequirements`")]
pub type PartitionedMemoryRequirements = crate::UniformMemoryRequirements;

#[cfg(feature = "fixed-fft")]
mod q15_renamed {
    /// Former name of [`crate::FixedQ15UniformConvolver`].
    #[deprecated(since = "0.1.0", note = "renamed to `FixedQ15UniformConvolver`")]
    pub type FixedQ15PartitionedConvolver<'a> = crate::FixedQ15UniformConvolver<'a>;
    /// Former name of [`crate::FixedQ15UniformConfig`].
    #[deprecated(since = "0.1.0", note = "renamed to `FixedQ15UniformConfig`")]
    pub type FixedQ15PartitionedConfig = crate::FixedQ15UniformConfig;
    /// Former name of [`crate::FixedQ15UniformCapabilities`].
    #[deprecated(since = "0.1.0", note = "renamed to `FixedQ15UniformCapabilities`")]
    pub type FixedQ15PartitionedCapabilities = crate::FixedQ15UniformCapabilities;
    /// Former name of [`crate::FixedQ15UniformMemoryRequirements`].
    #[deprecated(
        since = "0.1.0",
        note = "renamed to `FixedQ15UniformMemoryRequirements`"
    )]
    pub type FixedQ15PartitionedMemoryRequirements = crate::FixedQ15UniformMemoryRequirements;
}
#[cfg(feature = "fixed-fft")]
pub use q15_renamed::*;

#[cfg(rtconv_q31)]
mod q31_renamed {
    /// Former name of [`crate::FixedQ31UniformConvolver`].
    #[deprecated(since = "0.1.0", note = "renamed to `FixedQ31UniformConvolver`")]
    pub type FixedQ31PartitionedConvolver<'a> = crate::FixedQ31UniformConvolver<'a>;
    /// Former name of [`crate::FixedQ31UniformConfig`].
    #[deprecated(since = "0.1.0", note = "renamed to `FixedQ31UniformConfig`")]
    pub type FixedQ31PartitionedConfig = crate::FixedQ31UniformConfig;
    /// Former name of [`crate::FixedQ31UniformCapabilities`].
    #[deprecated(since = "0.1.0", note = "renamed to `FixedQ31UniformCapabilities`")]
    pub type FixedQ31PartitionedCapabilities = crate::FixedQ31UniformCapabilities;
    /// Former name of [`crate::FixedQ31UniformMemoryRequirements`].
    #[deprecated(
        since = "0.1.0",
        note = "renamed to `FixedQ31UniformMemoryRequirements`"
    )]
    pub type FixedQ31PartitionedMemoryRequirements = crate::FixedQ31UniformMemoryRequirements;
}
#[cfg(rtconv_q31)]
pub use q31_renamed::*;

/// Former module of the `f32` uniform engine (renamed `engine::uniform`).
#[deprecated(
    since = "0.1.0",
    note = "renamed to `engine::uniform` (`rtconv_simd::UniformConvolver`)"
)]
#[doc(hidden)]
pub mod partitioned {
    pub use super::{PartitionedConfig, PartitionedConvolver, PartitionedMemoryRequirements};
    pub use crate::engine::uniform::f32::*;
}

#[cfg(feature = "nonuniform")]
#[doc(hidden)]
pub mod nonuniform {
    pub use crate::engine::nonuniform::NonUniformConvolver;
    pub use crate::plan::spec as plan;
    pub use crate::plan::*;
}

#[cfg(any(feature = "fixed-q15", rtconv_fft_q31, rtconv_q31))]
#[doc(hidden)]
pub mod fixed {
    #[cfg(rtconv_fft_q31)]
    pub use crate::dsp::fixed::fft_q31;
    #[cfg(feature = "fixed-q15")]
    pub use crate::dsp::fixed::q15;
    pub use crate::dsp::fixed::*;
    #[cfg(feature = "fixed-fft")]
    pub use crate::dsp::fixed::{block_float, fft_q15};
    #[cfg(feature = "fixed-q15")]
    pub use crate::engine::direct::q15 as direct;
    #[cfg(feature = "fixed-nonuniform")]
    pub use crate::engine::nonuniform::q15 as nonuniform;
    #[cfg(rtconv_q31)]
    pub use crate::engine::{
        direct::q31 as q31_direct, direct::q31_approx as q31_direct_approx,
        nonuniform::q31 as q31_nonuniform,
    };

    #[cfg(feature = "fixed-q15")]
    pub use crate::engine::direct::q15::{
        FixedQ15DirectCapabilities, FixedQ15DirectConfig, FixedQ15DirectConvolver,
        FixedQ15DirectMemoryRequirements,
    };
    #[cfg(feature = "fixed-nonuniform")]
    pub use crate::engine::nonuniform::q15::{
        FixedQ15NonUniformCapabilities, FixedQ15NonUniformConvolver,
        FixedQ15NonUniformMemoryRequirements,
    };
    #[cfg(feature = "fixed-fft")]
    pub use crate::engine::uniform::q15::{
        FixedQ15UniformCapabilities, FixedQ15UniformConfig, FixedQ15UniformConvolver,
        FixedQ15UniformMemoryRequirements,
    };
    #[cfg(rtconv_q31)]
    pub use crate::{
        FixedQ31ApproxDirectCapabilities, FixedQ31ApproxDirectConfig,
        FixedQ31ApproxDirectConvolver, FixedQ31DirectCapabilities, FixedQ31DirectConfig,
        FixedQ31DirectConvolver, FixedQ31DirectMemoryRequirements, FixedQ31NonUniformCapabilities,
        FixedQ31NonUniformConvolver, FixedQ31NonUniformMemoryRequirements, FixedQ31Symmetry,
        FixedQ31UniformCapabilities, FixedQ31UniformConfig, FixedQ31UniformConvolver,
        FixedQ31UniformMemoryRequirements,
    };

    /// Former module of the Q1.15 uniform engine (renamed `engine::uniform::q15`).
    #[cfg(feature = "fixed-fft")]
    #[deprecated(since = "0.1.0", note = "renamed to `engine::uniform::q15`")]
    pub mod partitioned {
        pub use crate::engine::uniform::q15::*;
        pub use crate::{
            FixedQ15PartitionedCapabilities, FixedQ15PartitionedConfig,
            FixedQ15PartitionedConvolver, FixedQ15PartitionedMemoryRequirements,
        };
    }
    /// Former module of the Q1.31 uniform engine (renamed `engine::uniform::q31`).
    #[cfg(rtconv_q31)]
    #[deprecated(since = "0.1.0", note = "renamed to `engine::uniform::q31`")]
    pub mod q31_partitioned {
        pub use crate::engine::uniform::q31::*;
        pub use crate::{
            FixedQ31PartitionedCapabilities, FixedQ31PartitionedConfig,
            FixedQ31PartitionedConvolver, FixedQ31PartitionedMemoryRequirements,
        };
    }
}
