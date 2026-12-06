// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Split-complex (SoA) single-partition and 2-partition CMAC kernels plus tiled FDL building blocks.

use fearless_simd::{Level, Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Scalar reference split-complex (SoA) complex multiply-accumulate.
#[inline]
pub fn cmac_scalar(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(x_re.len())
        .min(x_im.len())
        .min(h_re.len())
        .min(h_im.len());
    let mut k = 0;
    while k < n {
        let xr = x_re[k];
        let xi = x_im[k];
        let hr = h_re[k];
        let hi = h_im[k];
        acc_re[k] += xr * hr - xi * hi;
        acc_im[k] += xr * hi + xi * hr;
        k += 1;
    }
}

/// SIMD-generic split-complex (SoA) CMAC inner loop (2x unrolled, negative FMA).
#[inline(always)]
pub(super) fn cmac_vec<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(x_re.len())
        .min(x_im.len())
        .min(h_re.len())
        .min(h_im.len());
    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    for (((((ar, ai), xr), xi), hr), hi) in acc_re[..main_len]
        .chunks_exact_mut(two_lanes)
        .zip(acc_im[..main_len].chunks_exact_mut(two_lanes))
        .zip(x_re[..main_len].chunks_exact(two_lanes))
        .zip(x_im[..main_len].chunks_exact(two_lanes))
        .zip(h_re[..main_len].chunks_exact(two_lanes))
        .zip(h_im[..main_len].chunks_exact(two_lanes))
    {
        let (ar0_s, ar1_s) = ar.split_at_mut(lanes);
        let (ai0_s, ai1_s) = ai.split_at_mut(lanes);
        let (xr0_s, xr1_s) = xr.split_at(lanes);
        let (xi0_s, xi1_s) = xi.split_at(lanes);
        let (hr0_s, hr1_s) = hr.split_at(lanes);
        let (hi0_s, hi1_s) = hi.split_at(lanes);

        let xr0 = S::f32s::from_slice(simd, xr0_s);
        let xi0 = S::f32s::from_slice(simd, xi0_s);
        let hr0 = S::f32s::from_slice(simd, hr0_s);
        let hi0 = S::f32s::from_slice(simd, hi0_s);
        let ar0 = S::f32s::from_slice(simd, ar0_s);
        let ai0 = S::f32s::from_slice(simd, ai0_s);

        let xr1 = S::f32s::from_slice(simd, xr1_s);
        let xi1 = S::f32s::from_slice(simd, xi1_s);
        let hr1 = S::f32s::from_slice(simd, hr1_s);
        let hi1 = S::f32s::from_slice(simd, hi1_s);
        let ar1 = S::f32s::from_slice(simd, ar1_s);
        let ai1 = S::f32s::from_slice(simd, ai1_s);

        let r0 = (-xi0).mul_add(hi0, xr0.mul_add(hr0, ar0));
        let i0 = xi0.mul_add(hr0, xr0.mul_add(hi0, ai0));
        let r1 = (-xi1).mul_add(hi1, xr1.mul_add(hr1, ar1));
        let i1 = xi1.mul_add(hr1, xr1.mul_add(hi1, ai1));

        r0.store_slice(ar0_s);
        i0.store_slice(ai0_s);
        r1.store_slice(ar1_s);
        i1.store_slice(ai1_s);
    }

    let mut k = main_len;
    if k + lanes <= n {
        let xr = S::f32s::from_slice(simd, &x_re[k..k + lanes]);
        let xi = S::f32s::from_slice(simd, &x_im[k..k + lanes]);
        let hr = S::f32s::from_slice(simd, &h_re[k..k + lanes]);
        let hi = S::f32s::from_slice(simd, &h_im[k..k + lanes]);
        let ar = S::f32s::from_slice(simd, &acc_re[k..k + lanes]);
        let ai = S::f32s::from_slice(simd, &acc_im[k..k + lanes]);

        let new_re = (-xi).mul_add(hi, xr.mul_add(hr, ar));
        let new_im = xi.mul_add(hr, xr.mul_add(hi, ai));

        new_re.store_slice(&mut acc_re[k..k + lanes]);
        new_im.store_slice(&mut acc_im[k..k + lanes]);
        k += lanes;
    }

    for (((((ar, ai), &xr), &xi), &hr), &hi) in acc_re[k..n]
        .iter_mut()
        .zip(&mut acc_im[k..n])
        .zip(&x_re[k..n])
        .zip(&x_im[k..n])
        .zip(&h_re[k..n])
        .zip(&h_im[k..n])
    {
        *ar += xr * hr - xi * hi;
        *ai += xr * hi + xi * hr;
    }
}

#[simd]
fn cmac_simd_impl<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    cmac_vec(simd, acc_re, acc_im, x_re, x_im, h_re, h_im);
}

/// Dispatched SIMD split-complex CMAC.
#[inline]
pub fn cmac_simd(
    level: Level,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    dispatch!(
        level,
        simd => cmac_simd_impl(simd, acc_re, acc_im, x_re, x_im, h_re, h_im)
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmac_vec_2p<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    xr_blk: &[f32],
    xi_blk: &[f32],
    hr_blk: &[f32],
    hi_blk: &[f32],
    bins: usize,
) {
    let n = acc_re.len().min(acc_im.len()).min(bins);
    let (xr1, xr0) = xr_blk.split_at(bins);
    let (xi1, xi0) = xi_blk.split_at(bins);
    let (hr0, hr1) = hr_blk.split_at(bins);
    let (hi0, hi1) = hi_blk.split_at(bins);

    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    for (((((((((ar, ai), x0r), x0i), h0r), h0i), x1r), x1i), h1r), h1i) in acc_re[..main_len]
        .chunks_exact_mut(two_lanes)
        .zip(acc_im[..main_len].chunks_exact_mut(two_lanes))
        .zip(xr0[..main_len].chunks_exact(two_lanes))
        .zip(xi0[..main_len].chunks_exact(two_lanes))
        .zip(hr0[..main_len].chunks_exact(two_lanes))
        .zip(hi0[..main_len].chunks_exact(two_lanes))
        .zip(xr1[..main_len].chunks_exact(two_lanes))
        .zip(xi1[..main_len].chunks_exact(two_lanes))
        .zip(hr1[..main_len].chunks_exact(two_lanes))
        .zip(hi1[..main_len].chunks_exact(two_lanes))
    {
        let (ar0_s, ar1_s) = ar.split_at_mut(lanes);
        let (ai0_s, ai1_s) = ai.split_at_mut(lanes);

        let mut ar0 = S::f32s::from_slice(simd, ar0_s);
        let mut ai0 = S::f32s::from_slice(simd, ai0_s);
        let mut ar1 = S::f32s::from_slice(simd, ar1_s);
        let mut ai1 = S::f32s::from_slice(simd, ai1_s);

        for (xr, xi, hr, hi) in [(x0r, x0i, h0r, h0i), (x1r, x1i, h1r, h1i)] {
            let (xr_a, xr_b) = xr.split_at(lanes);
            let (xi_a, xi_b) = xi.split_at(lanes);
            let (hr_a, hr_b) = hr.split_at(lanes);
            let (hi_a, hi_b) = hi.split_at(lanes);

            let vxr0 = S::f32s::from_slice(simd, xr_a);
            let vxi0 = S::f32s::from_slice(simd, xi_a);
            let vhr0 = S::f32s::from_slice(simd, hr_a);
            let vhi0 = S::f32s::from_slice(simd, hi_a);

            let vxr1 = S::f32s::from_slice(simd, xr_b);
            let vxi1 = S::f32s::from_slice(simd, xi_b);
            let vhr1 = S::f32s::from_slice(simd, hr_b);
            let vhi1 = S::f32s::from_slice(simd, hi_b);

            ar0 = (-vxi0).mul_add(vhi0, vxr0.mul_add(vhr0, ar0));
            ai0 = vxi0.mul_add(vhr0, vxr0.mul_add(vhi0, ai0));
            ar1 = (-vxi1).mul_add(vhi1, vxr1.mul_add(vhr1, ar1));
            ai1 = vxi1.mul_add(vhr1, vxr1.mul_add(vhi1, ai1));
        }

        ar0.store_slice(ar0_s);
        ai0.store_slice(ai0_s);
        ar1.store_slice(ar1_s);
        ai1.store_slice(ai1_s);
    }

    let mut k = main_len;
    if k + lanes <= n {
        let mut ar = S::f32s::from_slice(simd, &acc_re[k..k + lanes]);
        let mut ai = S::f32s::from_slice(simd, &acc_im[k..k + lanes]);
        for (xr, xi, hr, hi) in [(xr0, xi0, hr0, hi0), (xr1, xi1, hr1, hi1)] {
            let vxr = S::f32s::from_slice(simd, &xr[k..k + lanes]);
            let vxi = S::f32s::from_slice(simd, &xi[k..k + lanes]);
            let vhr = S::f32s::from_slice(simd, &hr[k..k + lanes]);
            let vhi = S::f32s::from_slice(simd, &hi[k..k + lanes]);
            ar = (-vxi).mul_add(vhi, vxr.mul_add(vhr, ar));
            ai = vxi.mul_add(vhr, vxr.mul_add(vhi, ai));
        }
        ar.store_slice(&mut acc_re[k..k + lanes]);
        ai.store_slice(&mut acc_im[k..k + lanes]);
        k += lanes;
    }

    while k < n {
        let mut ar = acc_re[k];
        let mut ai = acc_im[k];
        ar += xr0[k] * hr0[k] - xi0[k] * hi0[k];
        ai += xr0[k] * hi0[k] + xi0[k] * hr0[k];
        ar += xr1[k] * hr1[k] - xi1[k] * hi1[k];
        ai += xr1[k] * hi1[k] + xi1[k] * hr1[k];
        acc_re[k] = ar;
        acc_im[k] = ai;
        k += 1;
    }
}
