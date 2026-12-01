// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Shared helpers of the integration tests: a deterministic generator, an `f64` reference FFT (the
//! oracle every backend is measured against), layout conversions and error metrics.

#![allow(dead_code)]

use core::f64::consts::PI;
#[cfg(feature = "native-kernels")]
use rtconv_kernels_native::AlignedBuf;
use rtconv_kernels_native::{BackendChoice, NATIVE_KERNELS_COMPILED};

/// Every choice this build can satisfy.
pub fn choices() -> Vec<BackendChoice> {
    let mut all = vec![
        BackendChoice::Scalar,
        BackendChoice::RustSimd,
        BackendChoice::Auto,
    ];
    if NATIVE_KERNELS_COMPILED {
        all.push(BackendChoice::Native);
    }
    all
}

/// xorshift64*: deterministic, no dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn random_signal(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.unit()).collect()
}

#[cfg(feature = "native-kernels")]
pub fn aligned_from(data: &[f32]) -> AlignedBuf {
    let mut buf = AlignedBuf::zeroed(data.len()).expect("allocate");
    buf.as_mut_slice().copy_from_slice(data);
    buf
}

pub fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// In-place iterative radix-2 FFT in `f64` (`n` a power of two); the inverse is not normalized.
pub fn fft_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let step = sign * 2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (step * k as f64).sin_cos();
                let (ur, ui) = (re[start + k], im[start + k]);
                let (xr, xi) = (re[start + k + len / 2], im[start + k + len / 2]);
                let (vr, vi) = (xr * c - xi * s, xr * s + xi * c);
                re[start + k] = ur + vr;
                im[start + k] = ui + vi;
                re[start + k + len / 2] = ur - vr;
                im[start + k + len / 2] = ui - vi;
            }
        }
        len <<= 1;
    }
}

/// Naive `O(n^2)` DFT of a real signal, bins `0..=n/2`; any `n`. The angle is reduced modulo `n`
/// in integers so the reference does not lose precision.
pub fn dft_naive(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bins = n / 2 + 1;
    let mut re = vec![0.0; bins];
    let mut im = vec![0.0; bins];
    for k in 0..bins {
        for (m, &v) in x.iter().enumerate() {
            let angle = 2.0 * PI * ((k * m) % n) as f64 / n as f64;
            re[k] += f64::from(v) * angle.cos();
            im[k] -= f64::from(v) * angle.sin();
        }
    }
    (re, im)
}

/// Reference spectrum of a real signal, bins `0..=n/2` (the exact DFT for non powers of two).
pub fn rfft_ref(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    if !n.is_power_of_two() {
        return dft_naive(x);
    }
    let mut re = to_f64(x);
    let mut im = vec![0.0; n];
    fft_f64(&mut re, &mut im, false);
    re.truncate(n / 2 + 1);
    im.truncate(n / 2 + 1);
    (re, im)
}

/// Reference inverse: Hermitian spectrum bins `0..=n/2` to a real signal, normalized by `1 / n`.
/// DC and Nyquist imaginary parts are ignored.
pub fn irfft_ref(re: &[f64], im: &[f64]) -> Vec<f64> {
    let half = re.len() - 1;
    let n = 2 * half;
    let mut full_re = vec![0.0; n];
    let mut full_im = vec![0.0; n];
    for k in 0..=half {
        full_re[k] = re[k];
        full_im[k] = if k == 0 || k == half { 0.0 } else { im[k] };
    }
    for k in 1..half {
        full_re[n - k] = re[k];
        full_im[n - k] = -im[k];
    }
    if n.is_power_of_two() {
        fft_f64(&mut full_re, &mut full_im, true);
        return full_re.iter().map(|v| v / n as f64).collect();
    }
    (0..n)
        .map(|m| {
            let mut acc = 0.0;
            for k in 0..n {
                let angle = 2.0 * PI * ((k * m) % n) as f64 / n as f64;
                acc += full_re[k] * angle.cos() - full_im[k] * angle.sin();
            }
            acc / n as f64
        })
        .collect()
}

/// pffft ordered layout (`n / 2` interleaved complex, DC in `re[0]`, Nyquist in `im[0]`) to the
/// split-complex layout of `FftBackend` (`n / 2 + 1` bins).
pub fn ordered_to_soa(packed: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let half = packed.len() / 2;
    let mut re = vec![0.0; half + 1];
    let mut im = vec![0.0; half + 1];
    re[0] = packed[0];
    re[half] = packed[1];
    for k in 1..half {
        re[k] = packed[2 * k];
        im[k] = packed[2 * k + 1];
    }
    (re, im)
}

/// The inverse of [`ordered_to_soa`].
pub fn soa_to_ordered(re: &[f32], im: &[f32]) -> Vec<f32> {
    let half = re.len() - 1;
    let mut packed = vec![0.0; 2 * half];
    packed[0] = re[0];
    packed[1] = re[half];
    for k in 1..half {
        packed[2 * k] = re[k];
        packed[2 * k + 1] = im[k];
    }
    packed
}

pub fn concat(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().chain(b).copied().collect()
}

pub fn spectrum_vec(re: &[f32], im: &[f32]) -> Vec<f64> {
    concat(&to_f64(re), &to_f64(im))
}

/// Error of a result against the `f64` reference.
#[derive(Clone, Copy, Debug)]
pub struct Metrics {
    /// Largest absolute difference.
    pub max_abs: f64,
    /// `max_abs` over the largest reference magnitude.
    pub rel_max: f64,
    /// `10 log10(sum ref^2 / sum err^2)`, capped at 400 dB when the error is exactly zero.
    pub snr_db: f64,
}

pub fn metrics(actual: &[f64], reference: &[f64]) -> Metrics {
    assert_eq!(actual.len(), reference.len());
    let (mut max_abs, mut peak, mut energy, mut err_energy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &r) in actual.iter().zip(reference) {
        let e = a - r;
        max_abs = max_abs.max(e.abs());
        peak = peak.max(r.abs());
        energy += r * r;
        err_energy += e * e;
    }
    let snr_db = if err_energy == 0.0 {
        400.0
    } else {
        (10.0 * (energy / err_energy).log10()).min(400.0)
    };
    Metrics {
        max_abs,
        rel_max: if peak > 0.0 { max_abs / peak } else { max_abs },
        snr_db,
    }
}

/// Direct linear convolution in `f64`, first `out_len` samples.
pub fn direct_conv_f64(ir: &[f32], x: &[f32], out_len: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; out_len];
    for (n, out) in y.iter_mut().enumerate() {
        let lo = n.saturating_sub(x.len() - 1);
        let hi = n.min(ir.len() - 1);
        for k in lo..=hi {
            *out += f64::from(ir[k]) * f64::from(x[n - k]);
        }
    }
    y
}

pub fn impulse(n: usize, at: usize) -> Vec<f32> {
    let mut v = vec![0.0; n];
    v[at] = 1.0;
    v
}

/// The signals every transform is exercised with: noise, impulses, DC, Nyquist and a bin-centred
/// tone.
pub fn signals(n: usize) -> Vec<(&'static str, Vec<f32>)> {
    vec![
        ("random", random_signal(n as u64, n)),
        ("impulse", impulse(n, 0)),
        ("impulse_mid", impulse(n, n / 3)),
        ("dc", vec![0.5; n]),
        (
            "nyquist",
            (0..n)
                .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
                .collect(),
        ),
        (
            "tone",
            (0..n)
                .map(|i| (2.0 * PI * (n / 8 + 1) as f64 * i as f64 / n as f64).cos() as f32)
                .collect(),
        ),
    ]
}
