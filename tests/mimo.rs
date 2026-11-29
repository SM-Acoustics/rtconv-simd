// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Frequency-domain MIMO convolution with shared transforms (issue #18): outputs equal those of
//! independent instances, the transform count is `P` forward plus `Q` inverse per block, errors
//! are typed, and the crossover helper loads one way per artifact channel.

use rtconv_simd::{
    ConvError, FftBackend, FftSize, MimoConfig, MimoConvolver, SimdBackend, SimdFixedFftBackend,
    UniformConfig, UniformConvolver,
};
use std::cell::Cell;
use std::rc::Rc;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
    }
}

fn noise(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.next()).collect()
}

fn ir(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|k| rng.next() * (-3.0 * k as f32 / n as f32).exp() * 0.5)
        .collect()
}

/// `FftBackend` that counts transforms and delegates to the SIMD backend.
#[derive(Clone)]
struct Counting {
    inner: SimdFixedFftBackend,
    fwd: Rc<Cell<usize>>,
    inv: Rc<Cell<usize>>,
}

impl Counting {
    fn new(backend: SimdBackend) -> Self {
        Self {
            inner: SimdFixedFftBackend::new(backend),
            fwd: Rc::new(Cell::new(0)),
            inv: Rc::new(Cell::new(0)),
        }
    }
}

impl FftBackend for Counting {
    fn name(&self) -> &'static str {
        "counting"
    }
    fn is_simd_accelerated(&self) -> bool {
        self.inner.is_simd_accelerated()
    }
    fn supports_size(&self, size: FftSize) -> bool {
        self.inner.supports_size(size)
    }
    fn scratch_len_f32(&self, size: FftSize) -> usize {
        self.inner.scratch_len_f32(size)
    }
    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.fwd.set(self.fwd.get() + 1);
        self.inner
            .rfft_forward(size, time_in, spec_re, spec_im, scratch)
    }
    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inv.set(self.inv.get() + 1);
        self.inner
            .rfft_inverse(size, spec_re, spec_im, time_out, scratch)
    }
}

fn oracle(h: &[f32], x: &[f32]) -> Vec<f64> {
    (0..x.len())
        .map(|n| {
            (0..h.len().min(n + 1))
                .map(|k| h[k] as f64 * x[n - k] as f64)
                .sum()
        })
        .collect()
}

fn snr_db(reference: &[f64], got: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut e) = (0.0f64, 0.0f64);
    for (r, g) in reference.iter().zip(got) {
        s += r * r;
        e += (r - g) * (r - g);
    }
    10.0 * (s / e.max(1e-300)).log10()
}

/// One input, three ways of different lengths: every output is bit-identical to an independent
/// `UniformConvolver` on the same filter.
#[test]
fn simo_matches_independent_instances_bit_exactly() {
    let backend = SimdBackend::detect_or_baseline();
    for block in [32usize, 64, 128] {
        let mut rng = Rng(0x9E3779B97F4A7C15 ^ block as u64);
        let ways = [
            ir(&mut rng, 3 * block + 5),
            ir(&mut rng, 7 * block),
            ir(&mut rng, block / 2 + 1),
        ];
        let max_ir_len = ways.iter().map(Vec::len).max().unwrap();
        let fft = SimdFixedFftBackend::new(backend);
        let cfg = MimoConfig {
            block_size: block,
            inputs: 1,
            outputs: 3,
            max_ir_len,
        };
        let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut mimo = MimoConvolver::prepare(cfg, &mut ws, backend, fft).unwrap();
        for (o, h) in ways.iter().enumerate() {
            mimo.set_path(0, o, h).unwrap();
        }

        let mut singles_ws: Vec<Vec<f32>> = Vec::new();
        for h in &ways {
            let c = UniformConfig {
                block_size: block,
                max_ir_len: h.len(),
            };
            let r = UniformConvolver::memory_requirements(c, &fft).unwrap();
            singles_ws.push(vec![0.0f32; r.total_f32]);
        }
        let mut singles: Vec<UniformConvolver<'_, SimdFixedFftBackend>> = Vec::new();
        for (h, w) in ways.iter().zip(singles_ws.iter_mut()) {
            let c = UniformConfig {
                block_size: block,
                max_ir_len: h.len(),
            };
            singles.push(UniformConvolver::prepare(h, c, w, backend, fft).unwrap());
        }

        for _ in 0..40 {
            let x = noise(&mut rng, block);
            let mut ys = [vec![0.0f32; block], vec![0.0; block], vec![0.0; block]];
            {
                let [y0, y1, y2] = &mut ys;
                mimo.process_block(&[&x], &mut [y0, y1, y2]).unwrap();
            }
            for (o, c) in singles.iter_mut().enumerate() {
                let mut want = vec![0.0f32; block];
                c.process_block(&x, &mut want).unwrap();
                assert_eq!(ys[o], want, "B={block} way {o}");
            }
        }
    }
}

/// True stereo `2 x 2`: `y_o = sum_i h_io * x_i`, against the exact `f64` sum.
#[test]
fn true_stereo_matches_the_exact_sum_of_its_paths() {
    let backend = SimdBackend::detect_or_baseline();
    let block = 64;
    let mut rng = Rng(0xC0FFEE);
    let h = [
        [ir(&mut rng, 700), ir(&mut rng, 300)],
        [ir(&mut rng, 450), ir(&mut rng, 900)],
    ];
    let fft = SimdFixedFftBackend::new(backend);
    let cfg = MimoConfig {
        block_size: block,
        inputs: 2,
        outputs: 2,
        max_ir_len: 900,
    };
    let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut mimo = MimoConvolver::prepare(cfg, &mut ws, backend, fft).unwrap();
    for (i, row) in h.iter().enumerate() {
        for (o, filter) in row.iter().enumerate() {
            mimo.set_path(i, o, filter).unwrap();
        }
    }
    let n = 40 * block;
    let x = [noise(&mut rng, n), noise(&mut rng, n)];
    let mut y = [vec![0.0f32; n], vec![0.0f32; n]];
    for b in 0..n / block {
        let r = b * block..(b + 1) * block;
        let (y0, y1) = y.split_at_mut(1);
        mimo.process_block(
            &[&x[0][r.clone()], &x[1][r.clone()]],
            &mut [&mut y0[0][r.clone()], &mut y1[0][r]],
        )
        .unwrap();
    }
    for o in 0..2 {
        let a = oracle(&h[0][o], &x[0]);
        let b = oracle(&h[1][o], &x[1]);
        let reference: Vec<f64> = a.iter().zip(&b).map(|(p, q)| p + q).collect();
        let snr = snr_db(&reference, y[o].iter().map(|&v| v as f64));
        assert!(snr > 100.0, "output {o}: SNR {snr:.1} dB");
    }
}

/// The saving of the shared transforms: `P` forward and `Q` inverse per block, against `P x Q`
/// of each for independent instances.
#[test]
fn transforms_are_shared_across_paths() {
    let backend = SimdBackend::detect_or_baseline();
    let block = 64;
    let mut rng = Rng(7);
    for (inputs, outputs) in [(1usize, 3usize), (2, 2), (1, 2), (3, 1)] {
        let fft = Counting::new(backend);
        let cfg = MimoConfig {
            block_size: block,
            inputs,
            outputs,
            max_ir_len: 300,
        };
        let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let (fwd, inv) = (fft.fwd.clone(), fft.inv.clone());
        let mut mimo = MimoConvolver::prepare(cfg, &mut ws, backend, fft).unwrap();
        for i in 0..inputs {
            for o in 0..outputs {
                mimo.set_path(i, o, &ir(&mut rng, 300)).unwrap();
            }
        }
        // Setting the paths ran `inputs * outputs * partitions` forward transforms.
        let setup = inputs * outputs * 300usize.div_ceil(block);
        assert_eq!(fwd.get(), setup);
        let x: Vec<Vec<f32>> = (0..inputs).map(|_| noise(&mut rng, block)).collect();
        let mut y: Vec<Vec<f32>> = (0..outputs).map(|_| vec![0.0; block]).collect();
        let blocks = 10;
        for _ in 0..blocks {
            let xi: Vec<&[f32]> = x.iter().map(Vec::as_slice).collect();
            let mut yo: Vec<&mut [f32]> = y.iter_mut().map(Vec::as_mut_slice).collect();
            mimo.process_block(&xi, &mut yo).unwrap();
        }
        assert_eq!(
            fwd.get() - setup,
            blocks * inputs,
            "{inputs}x{outputs} forward"
        );
        assert_eq!(inv.get(), blocks * outputs, "{inputs}x{outputs} inverse");
        // Independent instances would have run `inputs * outputs` of each per block.
        assert!(inputs * outputs >= inputs.max(outputs));
    }
}

#[test]
fn bad_paths_and_buffers_are_typed_errors() {
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);
    let cfg = MimoConfig {
        block_size: 32,
        inputs: 2,
        outputs: 1,
        max_ir_len: 64,
    };
    let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    assert!(matches!(
        MimoConvolver::prepare(cfg, &mut ws[..10], backend, fft),
        Err(ConvError::WorkspaceTooSmall { .. })
    ));
    let mut m = MimoConvolver::prepare(cfg, &mut ws, backend, fft).unwrap();
    assert_eq!(
        m.set_path(2, 0, &[1.0]),
        Err(ConvError::PathOutOfRange {
            input: 2,
            output: 0
        })
    );
    assert_eq!(
        m.set_path(0, 1, &[1.0]),
        Err(ConvError::PathOutOfRange {
            input: 0,
            output: 1
        })
    );
    assert_eq!(m.set_path(0, 0, &[]), Err(ConvError::EmptyIr));
    assert_eq!(
        m.set_path(0, 0, &[0.0; 65]),
        Err(ConvError::IrTooLong {
            ir_len: 65,
            max_ir_len: 64
        })
    );
    assert_eq!(
        m.set_path(0, 0, &[1.0, f32::NAN]),
        Err(ConvError::NonFiniteCoefficient { index: 1 })
    );
    let (x, mut y) = ([0.0f32; 32], [0.0f32; 32]);
    let short = [0.0f32; 16];
    assert!(matches!(
        m.process_block(&[&x], &mut [&mut y]),
        Err(ConvError::MismatchedBufferLength { .. })
    ));
    assert!(matches!(
        m.process_block(&[&x, &short], &mut [&mut y]),
        Err(ConvError::MismatchedBufferLength { .. })
    ));
    assert!(matches!(
        m.process_block(&[&x, &x], &mut [&mut y, &mut [0.0; 32]]),
        Err(ConvError::MismatchedBufferLength { .. })
    ));
    for bad in [
        MimoConfig { inputs: 0, ..cfg },
        MimoConfig { outputs: 0, ..cfg },
    ] {
        assert!(MimoConvolver::memory_requirements(bad, &fft).is_err());
    }
}

#[test]
fn reset_clears_the_history_but_keeps_the_filters() {
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);
    let cfg = MimoConfig {
        block_size: 32,
        inputs: 1,
        outputs: 1,
        max_ir_len: 100,
    };
    let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut m = MimoConvolver::prepare(cfg, &mut ws, backend, fft).unwrap();
    let mut rng = Rng(3);
    m.set_path(0, 0, &ir(&mut rng, 100)).unwrap();
    let x = noise(&mut rng, 32);
    let mut first = [0.0f32; 32];
    m.process_block(&[&x], &mut [&mut first]).unwrap();
    let mut other = [0.0f32; 32];
    m.process_block(&[&noise(&mut rng, 32)], &mut [&mut other])
        .unwrap();
    m.reset();
    let mut again = [0.0f32; 32];
    m.process_block(&[&x], &mut [&mut again]).unwrap();
    assert_eq!(first, again);
}

/// `workspace_len` is the `const fn` image of the checked requirements.
#[test]
fn const_workspace_len_matches_the_checked_requirements() {
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);
    for (inputs, outputs, block, taps) in [(1usize, 3usize, 64usize, 1000usize), (2, 2, 128, 4096)]
    {
        let cfg = MimoConfig {
            block_size: block,
            inputs,
            outputs,
            max_ir_len: taps,
        };
        let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
        let size = FftSize::from_block_size(block).unwrap();
        assert_eq!(cfg.workspace_len(fft.scratch_len_f32(size)), req.total_f32);
    }
    const LEN: usize = MimoConfig {
        block_size: 64,
        inputs: 1,
        outputs: 4,
        max_ir_len: 2048,
    }
    .workspace_len(256);
    const _: () = assert!(LEN > 0);
}

#[cfg(feature = "auto")]
/// Multi-channel float WAV: channel `c` holds a different decaying filter.
fn wav_multichannel(channels: usize, frames: usize) -> (Vec<u8>, Vec<Vec<f32>>) {
    let mut rng = Rng(0xABCDEF);
    let filters: Vec<Vec<f32>> = (0..channels).map(|_| ir(&mut rng, frames)).collect();
    let data = (4 * channels * frames) as u32;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    b.extend_from_slice(&(channels as u16).to_le_bytes());
    b.extend_from_slice(&48_000u32.to_le_bytes());
    b.extend_from_slice(&(48_000 * 4 * channels as u32).to_le_bytes());
    b.extend_from_slice(&(4 * channels as u16).to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for k in 0..frames {
        for f in &filters {
            b.extend_from_slice(&f[k].to_le_bytes());
        }
    }
    (b, filters)
}

#[cfg(feature = "auto")]
#[test]
fn crossover_loads_one_way_per_artifact_channel() {
    use rtconv_simd::FirArtifact;
    use rtconv_simd::auto::crossover_from_artifact;
    let backend = SimdBackend::detect_or_baseline();
    let fft = SimdFixedFftBackend::new(backend);
    let (bytes, filters) = wav_multichannel(3, 500);
    let artifact = FirArtifact::parse(&bytes).unwrap();
    let cfg = MimoConfig {
        block_size: 64,
        inputs: 1,
        outputs: 3,
        max_ir_len: 500,
    };
    let req = MimoConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32 + 500];
    let mut xo = crossover_from_artifact(&artifact, 64, &mut ws, backend, fft).unwrap();
    assert_eq!((xo.inputs(), xo.outputs(), xo.block_size()), (1, 3, 64));
    let mut rng = Rng(11);
    let n = 20 * 64;
    let x = noise(&mut rng, n);
    let mut y = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for b in 0..n / 64 {
        let r = b * 64..(b + 1) * 64;
        let [y0, y1, y2] = &mut y;
        xo.process_block(
            &[&x[r.clone()]],
            &mut [&mut y0[r.clone()], &mut y1[r.clone()], &mut y2[r]],
        )
        .unwrap();
    }
    for (way, h) in filters.iter().enumerate() {
        let snr = snr_db(&oracle(h, &x), y[way].iter().map(|&v| v as f64));
        assert!(snr > 100.0, "way {way}: SNR {snr:.1} dB");
    }
    // A workspace without the decode scratch is refused.
    let mut short = vec![0.0f32; req.total_f32];
    assert!(matches!(
        crossover_from_artifact(&artifact, 64, &mut short, backend, fft),
        Err(ConvError::WorkspaceTooSmall { .. })
    ));
}
