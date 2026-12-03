// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Former module paths and the former `partitioned` names keep compiling and mean the same
//! types as their canonical replacements (docs/ARCHITECTURE.md, "Migration map").
//!
//! Compile-time identity is checked with `fn(Old) -> New` coercions: they only type-check when
//! the alias is exactly the new type.
#![allow(deprecated, unused_imports)]

#[test]
fn renamed_f32_uniform_names_are_aliases() {
    use rtconv_simd::{
        EngineKind, PartitionedConfig, PartitionedConvolver, PartitionedMemoryRequirements,
    };
    use rtconv_simd::{UniformConfig, UniformConvolver, UniformMemoryRequirements};

    let _: fn(PartitionedConfig) -> UniformConfig = |c| c;
    let _: fn(PartitionedMemoryRequirements) -> UniformMemoryRequirements = |m| m;
    fn convolver<'a>(c: PartitionedConvolver<'a>) -> UniformConvolver<'a> {
        c
    }
    let _ = convolver;
    // The old variant name is the new one, usable in expressions and in patterns.
    assert_eq!(EngineKind::Partitioned, EngineKind::Uniform);
    assert!(matches!(EngineKind::Uniform, EngineKind::Partitioned));
}

#[test]
fn former_module_paths_still_resolve() {
    use rtconv_simd::artifact::FirArtifact;
    use rtconv_simd::direct::{DirectConfig, DirectConvolver};
    use rtconv_simd::fft::{FftBackend, FftSize, MicroFftBackend};
    use rtconv_simd::hybrid::{HybridConfig, HybridConvolver};
    use rtconv_simd::partitioned::{PartitionedConfig, PartitionedConvolver};
    use rtconv_simd::simd_fft::SimdFixedFftBackend;
    use rtconv_simd::simd_kernels::DENORMAL_GUARD;

    // The same constant through the former and the canonical path.
    assert_eq!(
        DENORMAL_GUARD,
        rtconv_simd::dsp::simd_kernels::DENORMAL_GUARD
    );
    let _: fn(DirectConfig) -> rtconv_simd::engine::direct::f32::DirectConfig = |c| c;
    let _: fn(HybridConfig) -> rtconv_simd::engine::hybrid::f32::HybridConfig = |c| c;
}

#[cfg(feature = "nonuniform")]
#[test]
fn former_nonuniform_paths_still_resolve() {
    use rtconv_simd::nonuniform::optimizer::{ClearancePolicy, CostModel};
    use rtconv_simd::nonuniform::plan::{NonUniformPlan, NonUniformStageKind};
    use rtconv_simd::nonuniform::scheduler::NonUniformScheduler;
    use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformMemoryRequirements};

    let _: fn(rtconv_simd::nonuniform::NonUniformPlan) -> rtconv_simd::plan::NonUniformPlan = |p| p;
    let _: fn(NonUniformPlan) -> rtconv_simd::plan::spec::NonUniformPlan = |p| p;
}

#[cfg(feature = "fixed-q15")]
#[test]
fn former_fixed_paths_still_resolve() {
    use rtconv_simd::fixed::q15::Q15_SHIFT;
    use rtconv_simd::fixed::{FixedQ15DirectConfig, FixedQ15DirectConvolver, mul_q15};

    assert_eq!(Q15_SHIFT, rtconv_simd::dsp::fixed::q15::Q15_SHIFT);
    let _: fn(
        rtconv_simd::fixed::direct::FixedQ15DirectConfig,
    ) -> rtconv_simd::FixedQ15DirectConfig = |c| c;
}

#[cfg(feature = "fixed-fft")]
#[test]
fn former_fixed_fft_and_partitioned_names_still_resolve() {
    use rtconv_simd::fixed::block_float::excess_shift_i32;
    use rtconv_simd::fixed::fft_q15::MAX_FIXED_FFT;
    use rtconv_simd::fixed::partitioned::FixedQ15PartitionedConfig as ViaModule;
    use rtconv_simd::{FixedQ15PartitionedConfig, FixedQ15PartitionedConvolver};
    use rtconv_simd::{FixedQ15UniformConfig, FixedQ15UniformConvolver};

    let _: fn(FixedQ15PartitionedConfig) -> FixedQ15UniformConfig = |c| c;
    let _: fn(ViaModule) -> FixedQ15UniformConfig = |c| c;
    fn convolver<'a>(c: FixedQ15PartitionedConvolver<'a>) -> FixedQ15UniformConvolver<'a> {
        c
    }
    let _ = convolver;
    assert_eq!(MAX_FIXED_FFT, rtconv_simd::dsp::fixed::MAX_FIXED_FFT);
}

#[cfg(rtconv_fft_q31)]
#[test]
fn fixed_fft_q31_resolves_via_canonical_and_legacy_paths() {
    use rtconv_simd::dsp::fixed::fft_q31::MAX_FFT_Q31_SIZE;
    assert_eq!(
        MAX_FFT_Q31_SIZE,
        rtconv_simd::fixed::fft_q31::MAX_FFT_Q31_SIZE
    );
    assert_eq!(
        rtconv_simd::dsp::fixed::fft_q31_rom_bytes(),
        rtconv_simd::fixed::fft_q31_rom_bytes()
    );
}

#[cfg(rtconv_q31)]
#[test]
fn former_q31_paths_and_names_still_resolve() {
    use rtconv_simd::fixed::q31_direct::FixedQ31DirectConvolver as ViaDirect;
    use rtconv_simd::fixed::q31_direct_approx::FixedQ31ApproxDirectConvolver as ViaApprox;
    use rtconv_simd::fixed::q31_nonuniform::FixedQ31NonUniformConvolver as ViaNonUniform;
    use rtconv_simd::fixed::q31_partitioned::FixedQ31PartitionedConfig as ViaPartitioned;
    use rtconv_simd::{FixedQ31PartitionedConfig, FixedQ31PartitionedConvolver};
    use rtconv_simd::{FixedQ31UniformConfig, FixedQ31UniformConvolver};

    let _: fn(FixedQ31PartitionedConfig) -> FixedQ31UniformConfig = |c| c;
    let _: fn(ViaPartitioned) -> FixedQ31UniformConfig = |c| c;
    fn convolver<'a>(c: FixedQ31PartitionedConvolver<'a>) -> FixedQ31UniformConvolver<'a> {
        c
    }
    let _ = convolver;
    let _: fn(ViaDirect<'static>) -> rtconv_simd::FixedQ31DirectConvolver<'static> = |c| c;
    let _: fn(ViaApprox<'static>) -> rtconv_simd::FixedQ31ApproxDirectConvolver<'static> = |c| c;
    let _: fn(ViaNonUniform<'static>) -> rtconv_simd::FixedQ31NonUniformConvolver<'static> = |c| c;
}
