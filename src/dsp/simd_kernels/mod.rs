// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar and SIMD-port DSP kernels (100% safe, `no_std`, generic over [`rtcore_dsp::simd::Isa`]),
//! re-exporting denormal guards and dot-product primitives from [`rtcore_dsp`].

mod cmac_basic;
mod cmac_fdl_scalar;
mod cmac_fdl_simd;
mod cmac_fdl_tiled;
mod dot;
mod lane;
#[cfg(test)]
mod tests;

pub use cmac_basic::{cmac_scalar, cmac_simd};
pub use cmac_fdl_scalar::{cmac_fdl_range_scalar, cmac_fdl_scalar};
pub use cmac_fdl_simd::{cmac_fdl_range_simd, cmac_fdl_simd};
pub use dot::{
    dot_product_scalar, dot_product_simd, dot_two_segments_simd, fir_block_scalar, fir_block_simd,
};
pub use lane::native_f32_lanes;
pub use rtcore_dsp::guard::{DENORMAL_GUARD, copy_flush_tiny, flush_tiny, flush_tiny_in_place};
