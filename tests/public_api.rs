// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public API surface, `Capabilities`, submodules, and feature-flag contract tests.

mod common;

use common::monolithic::MonolithicFft;
use rtconv_simd::fft::{Backend, FftEngine, FftSize, RtFft, size_for_block};
use rtconv_simd::{
    Capabilities, ConvError, DirectConfig, DirectConvolver, EngineKind, FilterBank, Fir, FirError,
    HybridConfig, HybridConvolver, MimoConfig, MimoConvolver, TailMode, UniformConfig,
    UniformConvolver,
};

#[test]
fn test_capabilities_distinguish_scalar_vs_simd_and_fft_simd() {
    let ir = [1.0f32, 0.5, 0.25];
    let scalar = Backend::scalar();
    assert!(scalar.is_scalar());
    assert!(!scalar.is_simd());
    assert_eq!(scalar.name(), "scalar-reference");

    let dcfg = DirectConfig { max_ir_len: 8 };
    let mut dws = [0.0f32; 16];
    let dconv = DirectConvolver::prepare(&ir, dcfg, &mut dws, scalar).unwrap();
    let dcaps: Capabilities = dconv.capabilities();
    assert_eq!(dcaps.engine, EngineKind::Direct);
    assert!(!dcaps.simd_active);
    assert!(!dcaps.fft_is_simd);
    assert_eq!(dcaps.latency_samples, 0);

    let micro = MonolithicFft::new();
    assert!(!micro.is_simd());
    assert_eq!(micro.scratch_len(FftSize::N64), 64);
    for size in FftSize::ALL {
        assert!(micro.supports_size(size));
        assert_eq!(micro.scratch_len(size), size.len());
    }

    let pcfg = UniformConfig {
        block_size: 32,
        max_ir_len: 64,
    };
    let preq = UniformConvolver::memory_requirements(pcfg, &micro).unwrap();
    let mut pws = vec![0.0f32; preq.total_f32];
    let pconv = UniformConvolver::prepare(&ir, pcfg, &mut pws, scalar, micro).unwrap();
    let pcaps = pconv.capabilities();
    assert_eq!(pcaps.engine, EngineKind::Uniform);
    assert!(!pcaps.simd_active);
    assert!(!pcaps.fft_is_simd);
    assert_eq!(pcaps.block_size, Some(32));
    assert_eq!(pcaps.fft_size, Some(64));

    let fixed_sc = RtFft::with_backend(scalar.into());
    assert!(!fixed_sc.is_simd());
    assert_eq!(fixed_sc.scratch_len(FftSize::N64), 64);
    #[cfg(feature = "compact-fft-rom")]
    assert_eq!(RtFft::rom_bytes(), 16_388);
    #[cfg(not(feature = "compact-fft-rom"))]
    assert_eq!(RtFft::rom_bytes(), 163_616);
    for size in FftSize::ALL {
        assert!(fixed_sc.supports_size(size));
        assert_eq!(fixed_sc.scratch_len(size), size.len());
    }

    let hcfg = HybridConfig::new(64, 128);
    assert_eq!(hcfg.tail_mode, TailMode::Spread);
    let hreq = HybridConvolver::memory_requirements(hcfg, &fixed_sc).unwrap();
    assert_eq!(
        HybridConvolver::workspace_len(hcfg).unwrap(),
        hreq.total_f32
    );
    let mut hws = vec![0.0f32; hreq.total_f32];
    let hconv = HybridConvolver::prepare(&ir, hcfg, &mut hws, scalar, fixed_sc).unwrap();
    let hcaps = hconv.capabilities();
    assert_eq!(hcaps.engine, EngineKind::Hybrid);
    assert_eq!(hconv.tail_mode(), TailMode::Spread);
    assert_eq!(hcaps.latency_samples, 0);
}

#[test]
fn test_ergonomic_constructors_and_submodules() {
    let fft = RtFft::new();
    let plan = fft.plan(FftSize::N64);
    assert_eq!(size_for_block(32), Ok(FftSize::N64));
    assert_eq!(size_for_block(8192), Ok(FftSize::N16384));
    assert_eq!(
        size_for_block(48),
        Err(ConvError::InvalidBlockSize { block_size: 48 })
    );
    assert_eq!(
        size_for_block(usize::MAX),
        Err(ConvError::InvalidBlockSize {
            block_size: usize::MAX
        })
    );
    assert_eq!(plan.size(), FftSize::N64);
    assert_eq!(plan.bins(), 33);
    let mut time = [0.0f32; 64];
    time[0] = 1.0;
    let (mut re, mut im) = ([0.0f32; 33], [0.0f32; 33]);
    let mut scratch = vec![0.0f32; plan.scratch_len()];
    plan.forward(&time, &mut re, &mut im, &mut scratch).unwrap();
    let mut rt = [0.0f32; 64];
    plan.inverse(&re, &im, &mut rt, &mut scratch).unwrap();
    assert!((rt[0] - 1.0).abs() < 1e-6);

    let ir = [0.5f32, 0.25, -0.125, 0.0625];
    let mut dws = vec![0.0f32; DirectConvolver::workspace_len(ir.len()).unwrap()];
    let mut dc = DirectConvolver::prepare_auto(&ir, ir.len(), &mut dws).unwrap();
    let mut buf = [1.0f32, 0.0, 0.0, 0.0];
    dc.process_block_in_place(&mut buf).unwrap();
    assert!((buf[0] - 0.5).abs() < 1e-6);

    let ucfg = UniformConfig {
        block_size: 32,
        max_ir_len: 64,
    };
    let mut uws = vec![0.0f32; UniformConvolver::workspace_len(ucfg).unwrap()];
    let _uc = UniformConvolver::prepare_auto(&ir, ucfg, &mut uws).unwrap();
    let _fb_len = FilterBank::workspace_len(ucfg, &fft).unwrap();

    let hcfg = HybridConfig::new(64, 128);
    let mut hws = vec![0.0f32; HybridConvolver::workspace_len(hcfg).unwrap()];
    let _hc = HybridConvolver::prepare_auto(&ir, hcfg, &mut hws).unwrap();

    let mcfg = MimoConfig {
        block_size: 32,
        inputs: 1,
        outputs: 2,
        max_ir_len: 64,
    };
    let mut mws = vec![0.0f32; MimoConvolver::workspace_len(mcfg).unwrap()];
    let _mc = MimoConvolver::prepare_auto(mcfg, &mut mws).unwrap();

    let _fir = Fir::parse(b"0.5\n0.25\n").unwrap();
    assert!(matches!(Fir::parse(b""), Err(FirError::Empty)));

    #[cfg(feature = "auto")]
    {
        use rtconv_simd::{
            Convolver, ConvolverInfo, Domain, Hints, Objective, SelectedEngine, StereoConvolver,
            Workspace, stereo_workspace_len, stereo_workspace_len_with, workspace_len,
            workspace_len_with,
        };
        let mut ws = Workspace::<{ workspace_len(64) }>::new();
        let _: &[rtconv_simd::auto::NativeElem] = ws.as_ref();
        let _: &mut [rtconv_simd::auto::NativeElem] = ws.as_mut();
        let conv = Convolver::from_bytes(b"0.5\n0.25\n", 0, ws.as_mut()).unwrap();
        let info: ConvolverInfo = conv.info();
        let _: Domain = info.domain;
        let _: SelectedEngine = info.engine;
        let _ = Hints::DEFAULT.with_objective(Objective::MeanLoad);
        let _ = workspace_len_with(64, &Hints::DEFAULT);
        let _ = stereo_workspace_len(64);
        let _ = stereo_workspace_len_with(64, &Hints::DEFAULT);
        let _ = core::any::TypeId::of::<StereoConvolver<'static>>();
    }

    #[cfg(feature = "nonuniform")]
    {
        use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformPlan};
        let plan = NonUniformPlan::default_profile(256, 32).unwrap();
        let n_len = NonUniformConvolver::workspace_len(&plan).unwrap();
        let mut nws = vec![0.0f32; n_len];
        let _nc = NonUniformConvolver::prepare_auto(&ir, plan, &mut nws).unwrap();
    }

    #[cfg(feature = "q31")]
    {
        use rtconv_simd::q31::{Q31DirectConfig, Q31DirectConvolver, Q31HybridConvolver};
        let _ = core::any::TypeId::of::<Q31DirectConfig>();
        let _ = core::any::TypeId::of::<Q31DirectConvolver<'static>>();
        let _ = core::any::TypeId::of::<Q31HybridConvolver<'static>>();
    }

    #[cfg(feature = "q15")]
    {
        use rtconv_simd::q15::{Q15DirectConfig, Q15DirectConvolver};
        let _ = core::any::TypeId::of::<Q15DirectConfig>();
        let _ = core::any::TypeId::of::<Q15DirectConvolver<'static>>();
    }
}

#[test]
fn test_checked_arithmetic_overflow_fails_cleanly() {
    let err = DirectConvolver::memory_requirements(DirectConfig {
        max_ir_len: usize::MAX,
    })
    .unwrap_err();
    assert_eq!(err, ConvError::ArithmeticOverflow);

    let fft = MonolithicFft::new();
    let err = UniformConvolver::memory_requirements(
        UniformConfig {
            block_size: 64,
            max_ir_len: usize::MAX,
        },
        &fft,
    )
    .unwrap_err();
    assert_eq!(err, ConvError::ArithmeticOverflow);
}
