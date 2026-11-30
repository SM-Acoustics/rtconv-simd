// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Engine x taps cycle sweep for the auto-selection calibration (issues #24 and #30).
//!
//! Compiled only with the `sweep` feature. For every filter length of [`TAPS`] it measures, in
//! cycles of the CPU counter ([`crate::cycles`]), the cost of one 64-sample block of every Q1.31
//! candidate that `AutoConvolver` could pick on this target:
//!
//! - `direct`: `FixedQ31DirectConvolver` (unfolded, the faster kernel on RV32), up to 1,024 taps;
//! - `hybrid_B`: `FixedQ31HybridConvolver` with `B = head_len = tail_block_size`;
//! - `nupc_preset`: `FixedQ31NonUniformConvolver` on `preset_esp32_c6_q15`;
//! - `auto`: what `AutoConvolver::from_bytes_with` selects and runs when told the callback
//!   length of the row (artifact path, up to 2,048 taps).
//!
//! Each line is `RTCONV|SWEEP|engine=<..> taps=<..> block=<L> mean_cycles=<..> max_cycles=<..>
//! ws_words=<..>`: the mean and the worst call of `BLOCKS * 64 / L` calls of `L` samples (the same
//! noise stimulus and the same number of samples for every engine). The worst call includes the
//! first, cold-cache one. `L = 64` is swept over [`TAPS`]; `L = 32` and `L = 128` (the callback
//! length of the auto-selection hints) over the shorter [`TAPS_OTHER_BLOCKS`].

use esp_println::println;
use rtconv_simd::auto::{AutoConvolver, AutoHints};
use rtconv_simd::{
    ConvError, FixedQ31DirectConfig, FixedQ31DirectConvolver, FixedQ31HybridConfig,
    FixedQ31HybridConvolver, FixedQ31NonUniformConvolver, preset_esp32_c6_q15,
};

use crate::profile::bench;
use crate::scenarios::{BLOCK, BLOCKS, rephase_tap, wav_bytes, write_rephase_wav};

/// Filter lengths of the sweep.
const TAPS: [usize; 12] = [
    64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
];
/// Filter lengths swept at the other callback lengths.
const TAPS_OTHER_BLOCKS: [usize; 6] = [128, 256, 512, 1024, 2048, 4096];
/// Callback lengths of the sweep (samples).
const BLOCK_LENS: [usize; 3] = [64, 32, 128];
/// Longest filter run by the exact direct engine (about 11 cycles per tap and sample).
const DIRECT_MAX: usize = 1024;
/// Longest filter run through the WAV artifact path (the shared buffer holds 2,048 taps).
const AUTO_MAX: usize = 2048;

fn line(engine: &str, taps: usize, l: usize, ws_words: usize, r: Option<(u32, u32)>) {
    match r {
        Some((max, mean)) => println!(
            "RTCONV|SWEEP|engine={engine} taps={taps} block={l} mean_cycles={mean} \
             max_cycles={max} ws_words={ws_words}"
        ),
        None => println!("RTCONV|SWEEP|engine={engine} taps={taps} block={l} error"),
    }
}

/// Calls of `l` samples that cover the same samples as [`BLOCKS`] blocks of [`BLOCK`].
const fn calls(l: usize) -> usize {
    BLOCKS * BLOCK / l
}

fn direct(taps: usize, l: usize, ws32: &mut [i32]) {
    let cfg = FixedQ31DirectConfig { max_ir_len: taps };
    let (ir, ws) = ws32.split_at_mut(taps);
    for (k, h) in ir.iter_mut().enumerate() {
        *h = rephase_tap(taps, k);
    }
    let r = FixedQ31DirectConvolver::prepare_unfolded(ir, cfg, ws)
        .ok()
        .and_then(|mut c| bench(l, calls(l), |x, y| c.process_block(x, y)));
    line("direct", taps, l, 3 * taps, r);
}

fn hybrid(b: usize, taps: usize, l: usize, ws32: &mut [i32]) {
    let cfg = FixedQ31HybridConfig {
        head_len: b,
        tail_block_size: b,
        max_ir_len: taps,
    };
    let Ok(req) = FixedQ31HybridConvolver::memory_requirements(cfg) else {
        return;
    };
    let r = FixedQ31HybridConvolver::prepare_with(taps, |k| rephase_tap(taps, k), cfg, ws32)
        .ok()
        .and_then(|mut c| bench(l, calls(l), |x, y| c.process_block(x, y)));
    let mut label = [0u8; 12];
    let name = fmt_hybrid(b, &mut label);
    line(name, taps, l, req.total_i32, r);
}

/// `hybrid_<B>` without allocation.
fn fmt_hybrid(b: usize, buf: &mut [u8; 12]) -> &str {
    let prefix = b"hybrid_";
    buf[..prefix.len()].copy_from_slice(prefix);
    let mut n = prefix.len();
    let digits = if b >= 1000 { 4 } else if b >= 100 { 3 } else { 2 };
    let mut v = b;
    for i in (0..digits).rev() {
        buf[n + i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    n += digits;
    core::str::from_utf8(&buf[..n]).unwrap_or("hybrid")
}

fn nupc(taps: usize, l: usize, ws32: &mut [i32]) {
    let r = preset_esp32_c6_q15(taps, l)
        .and_then(|plan| {
            FixedQ31NonUniformConvolver::prepare_with(
                taps,
                |k| rephase_tap(taps, k),
                plan,
                None,
                ws32,
            )
        })
        .ok()
        .and_then(|mut c| bench(l, calls(l), |x, y| c.process_block(x, y)));
    line("nupc_preset", taps, l, 0, r);
}

fn auto(taps: usize, l: usize, wav: &mut [u8], ws32: &mut [i32]) {
    write_rephase_wav(taps, &mut wav[..wav_bytes(taps)]);
    // The callback length of the row is the hint: this is what `AutoConvolver` does when the
    // application tells it how long its callbacks are.
    let hints = AutoHints::DEFAULT.with_callback_len(l);
    let r: Result<_, ConvError> =
        AutoConvolver::from_bytes_with(&wav[..wav_bytes(taps)], 0, ws32, &hints);
    match r {
        Ok(mut c) => {
            let engine = c.info().engine;
            let m = bench(l, calls(l), |x, y| c.process_i32(x, y));
            println!("RTCONV|SWEEP|auto_engine taps={taps} block={l} selected={engine:?}");
            line("auto", taps, l, 0, m);
        }
        Err(e) => println!("RTCONV|SWEEP|engine=auto taps={taps} block={l} error={e:?}"),
    }
}

/// Runs the whole sweep; `wav` and `ws32` are shared scratch.
pub fn run(wav: &mut [u8], ws32: &mut [i32]) {
    println!(
        "RTCONV|SWEEP|begin lens={} blocks_of_64={BLOCKS}",
        BLOCK_LENS.len()
    );
    for l in BLOCK_LENS {
        let taps_list: &[usize] = if l == BLOCK { &TAPS } else { &TAPS_OTHER_BLOCKS };
        for &taps in taps_list {
            if taps <= DIRECT_MAX {
                direct(taps, l, ws32);
            }
            for b in [32usize, 64, 128, 256] {
                if taps > b {
                    hybrid(b, taps, l, ws32);
                }
            }
            if taps > 128 {
                nupc(taps, l, ws32);
            }
            if taps <= AUTO_MAX {
                auto(taps, l, wav, ws32);
            }
        }
    }
    println!("RTCONV|SWEEP|end");
}
