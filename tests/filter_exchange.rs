// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Glitch-free filter exchange by frequency-domain crossfade (issue #17, `UniformConvolver`):
//! equal filters give bit-identical output, an exchange matches the exact `f64` crossfade of the
//! two filters' outputs and is continuous (step and sine) within the analytic bound, the exchanged
//! block costs the transforms of a static block, and errors leave the engine untouched.

use rtconv_simd::{
    ConvError, FftBackend, FftSize, FilterBank, SimdBackend, SimdFixedFftBackend, UniformConfig,
    UniformConvolver,
};
use std::cell::Cell;
use std::f64::consts::PI;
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

/// Transforms counted, work delegated to the SIMD backend.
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

/// Exact (`f64`) linear convolution of `x` with `h`, same length as `x`.
fn oracle(h: &[f32], x: &[f32]) -> Vec<f64> {
    (0..x.len())
        .map(|n| {
            (0..h.len().min(n + 1))
                .map(|k| h[k] as f64 * x[n - k] as f64)
                .sum()
        })
        .collect()
}

/// The envelope of the exchange for sample `j` of the exchanged block: `sin²(π j / 2B)`.
fn fade_in(j: usize, b: usize) -> f64 {
    (PI * j as f64 / (2 * b) as f64).sin().powi(2)
}

fn snr_db(reference: &[f64], got: &[f32]) -> f64 {
    let (mut s, mut e) = (0.0f64, 0.0f64);
    for (r, g) in reference.iter().zip(got) {
        s += r * r;
        e += (r - *g as f64) * (r - *g as f64);
    }
    10.0 * (s / e.max(1e-300)).log10()
}

/// Equal to the bit, treating the two zeros as equal.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

struct Setup {
    cfg: UniformConfig,
    backend: SimdBackend,
    fft: SimdFixedFftBackend,
}

fn setup(block: usize, max_ir_len: usize) -> Setup {
    let backend = SimdBackend::detect_or_baseline();
    Setup {
        cfg: UniformConfig {
            block_size: block,
            max_ir_len,
        },
        backend,
        fft: SimdFixedFftBackend::new(backend),
    }
}

/// With `h0 == h1` the crossfade is the identity: the output is bit-identical to static filtering,
/// at every exchange, however often the bank is reused.
#[test]
fn equal_filters_are_bit_identical_to_static_filtering() {
    for block in [32usize, 64, 128] {
        let mut rng = Rng(0xA5A5_1234_9E37_79B9 ^ block as u64);
        let h = ir(&mut rng, 9 * block + 3);
        let s = setup(block, h.len());
        let req = UniformConvolver::memory_requirements(s.cfg, &s.fft).unwrap();
        let mut ws_a = vec![0.0f32; req.total_f32];
        let mut ws_b = vec![0.0f32; req.total_f32];
        let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(s.cfg, &s.fft).unwrap()];
        let mut stat = UniformConvolver::prepare(&h, s.cfg, &mut ws_a, s.backend, s.fft).unwrap();
        let mut conv = UniformConvolver::prepare(&h, s.cfg, &mut ws_b, s.backend, s.fft).unwrap();
        let mut bank = FilterBank::new(s.cfg, &mut ws_bank, &s.fft).unwrap();

        for blk in 0..60 {
            let x = noise(&mut rng, block);
            let (mut want, mut got) = (vec![0.0f32; block], vec![0.0f32; block]);
            stat.process_block(&x, &mut want).unwrap();
            if blk % 15 == 7 {
                bank.prepare(&h, &s.fft).unwrap();
                conv.process_block_crossfade(&x, &mut got, &mut bank)
                    .unwrap();
                assert!(!bank.is_ready(), "the bank holds the old filter afterwards");
            } else {
                conv.process_block(&x, &mut got).unwrap();
            }
            assert!(
                want.iter().zip(&got).all(|(a, b)| same(*a, *b)),
                "B={block} block {blk}"
            );
        }
    }
}

/// Two exchanges (to a shorter, then back to a long, different filter) against the exact `f64`
/// crossfade: `y0` before, `(1 - g) y0 + g y1` in the exchanged block, `y1` after, with the input
/// history shared across the exchange.
#[test]
fn exchange_matches_the_exact_crossfade_of_the_two_outputs() {
    let block = 64usize;
    let mut rng = Rng(0x1357_9BDF_2468_ACE0);
    let (h0, h1, h2) = (ir(&mut rng, 1000), ir(&mut rng, 300), ir(&mut rng, 1000));
    let s = setup(block, 1000);
    let req = UniformConvolver::memory_requirements(s.cfg, &s.fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(s.cfg, &s.fft).unwrap()];
    let mut conv = UniformConvolver::prepare(&h0, s.cfg, &mut ws, s.backend, s.fft).unwrap();
    let mut bank = FilterBank::new(s.cfg, &mut ws_bank, &s.fft).unwrap();

    let (blocks, first, second) = (60usize, 20usize, 40usize);
    let x = noise(&mut rng, blocks * block);
    let mut y = vec![0.0f32; x.len()];
    for blk in 0..blocks {
        let (xi, yo) = (
            &x[blk * block..(blk + 1) * block],
            &mut y[blk * block..(blk + 1) * block],
        );
        match blk {
            b if b == first || b == second => {
                bank.prepare(if b == first { &h1 } else { &h2 }, &s.fft)
                    .unwrap();
                conv.process_block_crossfade(xi, yo, &mut bank).unwrap();
            }
            _ => conv.process_block(xi, yo).unwrap(),
        }
    }

    let (o0, o1, o2) = (oracle(&h0, &x), oracle(&h1, &x), oracle(&h2, &x));
    let expect: Vec<f64> = (0..x.len())
        .map(|n| {
            let (blk, j) = (n / block, n % block);
            let (old, new) = match blk {
                b if b < first => (&o0, &o0),
                b if b == first => (&o0, &o1),
                b if b < second => (&o1, &o1),
                b if b == second => (&o1, &o2),
                _ => (&o2, &o2),
            };
            let g = if blk == first || blk == second {
                fade_in(j, block)
            } else {
                0.0
            };
            (1.0 - g) * old[n] + g * new[n]
        })
        .collect();
    let snr = snr_db(&expect, &y);
    println!("exchange vs exact crossfade: SNR {snr:.1} dB");
    assert!(snr > 100.0, "SNR {snr:.1} dB");
    // The windows themselves, not only the whole stream.
    for blk in [first, second] {
        let r = blk * block..(blk + 1) * block;
        let snr = snr_db(&expect[r.clone()], &y[r]);
        assert!(snr > 100.0, "exchanged block {blk}: SNR {snr:.1} dB");
    }
    // After the second exchange the bank holds `h1` and is not ready.
    assert!(!bank.is_ready());
    assert_eq!(bank.ir_len(), h1.len());
}

/// A step through the exchange: the output moves from `G0` to `G1` without a jump larger than the
/// envelope's steepest slope allows (`|G1 - G0| * pi / 2B`), where an unfaded switch would jump
/// by `|G1 - G0|`.
#[test]
fn step_is_continuous_across_the_exchange() {
    let block = 64usize;
    let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
    let h0 = ir(&mut rng, 200);
    let h1: Vec<f32> = ir(&mut rng, 130).iter().map(|v| v + 0.01).collect();
    let (g0, g1): (f64, f64) = (
        h0.iter().map(|&v| v as f64).sum(),
        h1.iter().map(|&v| v as f64).sum(),
    );
    assert!((g1 - g0).abs() > 0.2, "the test needs distinct DC gains");
    let s = setup(block, 200);
    let req = UniformConvolver::memory_requirements(s.cfg, &s.fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(s.cfg, &s.fft).unwrap()];
    let mut conv = UniformConvolver::prepare(&h0, s.cfg, &mut ws, s.backend, s.fft).unwrap();
    let mut bank = FilterBank::new(s.cfg, &mut ws_bank, &s.fft).unwrap();

    let at = 12usize;
    let ones = vec![1.0f32; block];
    let mut y = Vec::new();
    for blk in 0..(at + 8) {
        let mut out = vec![0.0f32; block];
        if blk == at {
            bank.prepare(&h1, &s.fft).unwrap();
            conv.process_block_crossfade(&ones, &mut out, &mut bank)
                .unwrap();
        } else {
            conv.process_block(&ones, &mut out).unwrap();
        }
        y.extend(out);
    }
    // Settled values before and after the window.
    for (n, v) in y.iter().enumerate().take(at * block).skip(6 * block) {
        assert!((*v as f64 - g0).abs() < 1e-4, "before: n={n}");
    }
    for (n, v) in y.iter().enumerate().skip((at + 1) * block) {
        assert!((*v as f64 - g1).abs() < 1e-4, "after: n={n}");
    }
    // No jump beyond the envelope's slope, including the edges of the window.
    let d = (g1 - g0).abs();
    let bound = d * PI / (2 * block) as f64 * 1.001 + 1e-4;
    let max_step = (at * block - 1..(at + 1) * block + 1)
        .map(|n| (y[n + 1] as f64 - y[n] as f64).abs())
        .fold(0.0, f64::max);
    println!("step: |G1-G0| = {d:.3}, largest step {max_step:.5}, bound {bound:.5}");
    assert!(max_step <= bound, "step {max_step} > bound {bound}");
    assert!(max_step < d / 20.0, "an unfaded switch would jump by {d}");
}

/// A sine through the exchange: the exact identity
/// `z[n+1] - z[n] = (1 - g[n+1]) dy0 + g[n+1] dy1 + (g[n+1] - g[n]) (y1[n] - y0[n])`
/// bounds every step by the larger input step plus `pi / 2B` times the filters' difference.
#[test]
fn sine_is_continuous_across_the_exchange() {
    let block = 64usize;
    let mut rng = Rng(0x0F0F_1234_5678_9ABC);
    let h0 = ir(&mut rng, 256);
    // The new filter may not need more partitions than the active one (4 at B = 64).
    let h1 = ir(&mut rng, 250);
    let s = setup(block, 256);
    let req = UniformConvolver::memory_requirements(s.cfg, &s.fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(s.cfg, &s.fft).unwrap()];
    let mut conv = UniformConvolver::prepare(&h0, s.cfg, &mut ws, s.backend, s.fft).unwrap();
    let mut bank = FilterBank::new(s.cfg, &mut ws_bank, &s.fft).unwrap();

    let (at, blocks) = (14usize, 22usize);
    let x: Vec<f32> = (0..blocks * block)
        .map(|n| (2.0 * PI * n as f64 / 16.0).sin() as f32 * 0.5)
        .collect();
    let mut y = vec![0.0f32; x.len()];
    for blk in 0..blocks {
        let (xi, yo) = (
            &x[blk * block..(blk + 1) * block],
            &mut y[blk * block..(blk + 1) * block],
        );
        if blk == at {
            bank.prepare(&h1, &s.fft).unwrap();
            conv.process_block_crossfade(xi, yo, &mut bank).unwrap();
        } else {
            conv.process_block(xi, yo).unwrap();
        }
    }
    let (y0, y1) = (oracle(&h0, &x), oracle(&h1, &x));
    let lo = at * block - 1;
    let hi = (at + 1) * block;
    let dmax = (lo..=hi).map(|n| (y1[n] - y0[n]).abs()).fold(0.0, f64::max);
    let dstep = (lo..hi)
        .map(|n| (y0[n + 1] - y0[n]).abs().max((y1[n + 1] - y1[n]).abs()))
        .fold(0.0, f64::max);
    let bound = dstep + dmax * PI / (2 * block) as f64 * 1.001 + 1e-4;
    let max_step = (lo..hi)
        .map(|n| (y[n + 1] as f64 - y[n] as f64).abs())
        .fold(0.0, f64::max);
    println!("sine: largest step {max_step:.5}, bound {bound:.5}, |y1-y0| max {dmax:.3}");
    assert!(max_step <= bound, "step {max_step} > bound {bound}");
}

/// The exchanged block runs one forward and one inverse transform, as a static block does
/// (the second filter costs a multiply-accumulate pass, not a transform).
#[test]
fn exchanged_block_costs_the_transforms_of_a_static_block() {
    let block = 64usize;
    let mut rng = Rng(0x7777_AAAA_5555_3333);
    let h = ir(&mut rng, 640);
    let backend = SimdBackend::detect_or_baseline();
    let fft = Counting::new(backend);
    let cfg = UniformConfig {
        block_size: block,
        max_ir_len: 640,
    };
    let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(cfg, &fft).unwrap()];
    let mut conv = UniformConvolver::prepare(&h, cfg, &mut ws, backend, fft.clone()).unwrap();
    let mut bank = FilterBank::new(cfg, &mut ws_bank, &fft).unwrap();
    bank.prepare(&h, &fft).unwrap();

    let x = noise(&mut rng, block);
    let mut y = vec![0.0f32; block];
    let (f0, i0) = (fft.fwd.get(), fft.inv.get());
    conv.process_block(&x, &mut y).unwrap();
    let static_cost = (fft.fwd.get() - f0, fft.inv.get() - i0);
    let (f1, i1) = (fft.fwd.get(), fft.inv.get());
    conv.process_block_crossfade(&x, &mut y, &mut bank).unwrap();
    let exchange_cost = (fft.fwd.get() - f1, fft.inv.get() - i1);
    assert_eq!(static_cost, (1, 1));
    assert_eq!(exchange_cost, static_cost);
}

/// Errors are typed and change nothing: after each one the engine still equals a reference that
/// never saw the failed call, and the next valid exchange works.
#[test]
fn errors_leave_the_engine_untouched() {
    let block = 64usize;
    let mut rng = Rng(0x4242_4242_1357_2468);
    let h = ir(&mut rng, 100); // 2 partitions
    let s = setup(block, 512);
    let req = UniformConvolver::memory_requirements(s.cfg, &s.fft).unwrap();
    let (mut ws_a, mut ws_b) = (vec![0.0f32; req.total_f32], vec![0.0f32; req.total_f32]);
    let mut ws_bank = vec![0.0f32; FilterBank::workspace_len(s.cfg, &s.fft).unwrap()];
    let mut conv = UniformConvolver::prepare(&h, s.cfg, &mut ws_a, s.backend, s.fft).unwrap();
    let mut reference = UniformConvolver::prepare(&h, s.cfg, &mut ws_b, s.backend, s.fft).unwrap();
    let mut bank = FilterBank::new(s.cfg, &mut ws_bank, &s.fft).unwrap();

    let step = |conv: &mut UniformConvolver<'_, SimdFixedFftBackend>,
                reference: &mut UniformConvolver<'_, SimdFixedFftBackend>,
                rng: &mut Rng| {
        let x = noise(rng, block);
        let (mut a, mut b) = (vec![0.0f32; block], vec![0.0f32; block]);
        conv.process_block(&x, &mut a).unwrap();
        reference.process_block(&x, &mut b).unwrap();
        assert!(a.iter().zip(&b).all(|(p, q)| same(*p, *q)));
    };
    step(&mut conv, &mut reference, &mut rng);

    let x = noise(&mut rng, block);
    let mut y = vec![0.0f32; block];
    // Bank not prepared.
    assert_eq!(
        conv.process_block_crossfade(&x, &mut y, &mut bank),
        Err(ConvError::EmptyIr)
    );
    // Wrong buffer length.
    bank.prepare(&h, &s.fft).unwrap();
    assert_eq!(
        conv.process_block_crossfade(&x[..block - 1], &mut y, &mut bank),
        Err(ConvError::MismatchedBufferLength {
            expected: block,
            actual: block - 1
        })
    );
    assert!(bank.is_ready(), "a refused call keeps the bank ready");
    // New filter needs more partitions than the engine keeps (2).
    let long = ir(&mut rng, 500);
    bank.prepare(&long, &s.fft).unwrap();
    assert_eq!(
        conv.process_block_crossfade(&x, &mut y, &mut bank),
        Err(ConvError::IrTooLong {
            ir_len: 500,
            max_ir_len: 2 * block
        })
    );
    // Bank built for another block size.
    let other = setup(128, 512);
    let mut ws_other = vec![0.0f32; FilterBank::workspace_len(other.cfg, &other.fft).unwrap()];
    let mut other_bank = FilterBank::new(other.cfg, &mut ws_other, &other.fft).unwrap();
    other_bank.prepare(&h, &other.fft).unwrap();
    // The two banks have different lifetimes only through their buffers; this one is `'a`-compatible.
    assert_eq!(
        conv.process_block_crossfade(&x, &mut y, &mut other_bank),
        Err(ConvError::FilterBankMismatch)
    );
    // Preparation errors leave the bank not ready.
    assert_eq!(bank.prepare(&[], &s.fft), Err(ConvError::EmptyIr));
    assert!(!bank.is_ready());
    assert_eq!(
        bank.prepare(&vec![0.0; 513], &s.fft),
        Err(ConvError::IrTooLong {
            ir_len: 513,
            max_ir_len: 512
        })
    );
    assert_eq!(
        bank.prepare(&[1.0, f32::NAN], &s.fft),
        Err(ConvError::NonFiniteCoefficient { index: 1 })
    );

    // None of the refused calls consumed input: the engine still tracks the reference.
    step(&mut conv, &mut reference, &mut rng);
    // And a valid exchange to a filter with <= 2 partitions works.
    bank.prepare(&h[..70], &s.fft).unwrap();
    conv.process_block_crossfade(&x, &mut y, &mut bank).unwrap();
}
