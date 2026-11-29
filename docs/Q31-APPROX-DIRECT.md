<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Opt-in approximate Q1.31 direct FIR (`FixedQ31ApproxDirectConvolver`)

A separate, **opt-in and not bit-exact** engine for odd-length, even-symmetric (FIR Type I)
filters such as a linear-phase crossover. `FixedQ31DirectConvolver` stays the exact default and
`AutoConvolver` never selects this engine. Source: `src/engine/direct/q31_approx.rs`; tests:
`tests/fixed_q31_approx.rs`; device scenario: `hardware/esp32c6-embassy` (`run_approx`).

Evidence labels: `HOST_TESTED` (tests below), `CROSS_COMPILE_VERIFIED` (RV32IMAC builds),
`DEVICE_VERIFIED` for the hash and the cycle numbers on **one** ESP32-C6, one boot.

## Why it exists

On RV32IMAC an exact `i64` multiply-accumulate costs `mul` + `mulh` + a carry per product: the
exact unfolded kernel needs 10.4 cycles per tap and sample, 169,579 cycles for 255 taps in a
64-sample block (79.5 % of the 48 kHz budget of 213.3k cycles, the whole core). An older C
firmware reached about 56k cycles for the same filter with a `mulh`-only kernel in Q1.29; this
engine is that idea with a documented error bound, saturation instead of wrap-around and typed
refusals.

## Contract

- Input `x` (Q1.31) → `p = x >> 1` (Q1.30), so the pair sum `p_a + p_b` fits `i32`.
- Per tap pair: `mulh(p_a + p_b, h_k)` (high 32 bits, floor, Q1.29); centre tap `mulh(p, h_c)`;
  accumulation in `i32` (Q1.29); output `acc << 2` **saturated** symmetrically to `±(2^31 − 1)`
  and counted by `saturation_count()` (the C kernel it derives from wrapped silently).
- Error against the exact engine, while nothing saturates:
  `|Δ| ≤ error_bound_lsb = 4·(L/2 + 1) + ⌈‖h‖₁⌉ + 1` Q1.31 LSB, reported by `capabilities()`.
  The floors bias the output downward by about `2·(L/2 + 1)` LSB (256 LSB = one 24-bit LSB for
  255 taps) once a signal is present; silence stays exactly 0.
- `prepare` **refuses** with `ConvError::UnsupportedFilter` an even length, a filter that is not
  exactly even-symmetric, and a filter with `‖h‖₁` of about 4.0 or more (it could overflow the
  accumulator). It never degrades silently.
- The result does not depend on how the stream is split into blocks.

```rust,ignore
let cfg = FixedQ31ApproxDirectConfig { max_ir_len: 255 };
let mut ws = [0i32; FixedQ31ApproxDirectConvolver::workspace_len(255)];
let mut lp = FixedQ31ApproxDirectConvolver::prepare(&taps_q31, cfg, &mut ws)?;
lp.process_block(&input_q31, &mut output_q31)?;
```

## Using it from `AutoConvolver`: feature `approx-q31-direct`

With the Cargo feature `approx-q31-direct` (implies `auto` and `fixed-q31`), `AutoConvolver` in
the Q1.31 domain runs this engine instead of the exact direct engine **when the filter qualifies**:
at most 256 taps (`Q31_DIRECT_MAX_TAPS`) and accepted by
`FixedQ31ApproxDirectConvolver::check_filter` (odd length, exactly even-symmetric, `‖h‖₁` below
about 4.0). The choice depends on the tap values, so read it from `info().engine`
(`AutoEngine::FixedQ31ApproxDirect`); `select_q31(taps)` keeps answering by length only.

- Filters that do not qualify, filters above 256 taps and every build without the feature keep
  the exact engines unchanged (`tests/auto_approx.rs` checks the exact output bit for bit;
  `tests/auto_default_exact.rs` checks the default build).
- `engine_len_q31` and `workspace_len_q31` grow with the feature so that one workspace fits
  whichever engine is chosen (the approximate engine keeps its own history).
- **Feature unification:** Cargo enables a feature for the whole dependency graph, so turning it
  on anywhere changes the numerics of every `AutoConvolver` in that build. Only an application
  should enable it, never a library on behalf of its users.
- On the device the firmware feature `approx-q31-direct` checks the production dispatch:
  `AutoConvolver::from_bytes` on a 255-tap Type I WAV artifact must report the approximate engine
  and reproduce the pinned hash (`RTCONV|AUTOAPPROX|`).

### Device check of the production dispatch and its stack cost (`measurements/2026-11-29-run4-auto-approx/`)

Firmware built with the feature: `AutoConvolver::from_bytes` on the 255-tap Type I WAV artifact
reports `FixedQ31ApproxDirect`, reproduces the pinned hash of the direct engine in all 3 runs and
takes 62,574 cycles per 64-sample block (the direct engine alone: 62,492).

**Stack with the feature on:** the measured peaks of every `AutoConvolver` path are 16 B higher
(Q1.31 native `process_i32` 496 raw / 476 net; `process_i16` 624; `process_f32` 896; the Q1.15
compact `process_i16` 544 raw / 524 net, which leaves the 512 B budget it met at 508 without the
feature). Cause, from the disassembly of both builds: the library functions that carry a symbol
did not change (`process_q31_engine` 64 B, static path bounds 448 / 576 / 848 B are identical); what
grew is the frame of the firmware's measuring closures, 32 → 48 B, which inline the public
`process_*` dispatch of `AutoConvolver`. Its own `process_block` frame went from 192 to 224 B.
The default build (feature off) is unchanged: all 181 function frames are identical to the
previous build. The scope of the 512 B budget is still an open owner decision.

## Measured on the ESP32-C6 (160 MHz, 213,317-cycle block budget; `measurements/2026-11-29-run3-approx/`)

| 255-tap Type I crossover, 64-sample block | Cycles (mean) | % of budget | Per tap and sample |
| :--- | ---: | ---: | ---: |
| exact, unfolded (the default path on RV32) | 169,579 | 79.5 % | 10.4 |
| exact, folded (`prepare_folded`) | 261,675 | 122.7 % | 16.0 |
| **approximate (this engine)** | **62,508** | **29.3 %** | **3.8** |

- Speed-up over the exact default: **2.7×**. About 12 % above the 56k-cycle figure of the old C
  kernel (safe Rust, code in flash through the cache; the C code ran from IRAM).
- The hash of its output is pinned on the host (`0xef9a53990c2be59b`) and the device reproduced
  it in all 3 runs (`hash_equals_host=yes`).
- Error measured **on the device** against the exact engine on 6,144 noise samples: max 307 LSB,
  mean −253.6 LSB (bound 514, `within=yes`, no saturation). The same bias (−256 LSB) and a maximum
  of 316 LSB were measured on the host for the C kernel with the factory filter.
- Cost per length (cycles per 64-sample block): 33 taps 10,241; 65 taps 17,789; 129 taps 32,893;
  255 taps 62,500 (`RTCONV|STAGE|direct_approx|`).
- Stack: `process_block` has a static bound of **208 B** (`scripts/riscv-stack-depth.py` on the
  flashed ELF); it was not measured dynamically.
- The exact unfolded kernel measured 173,351 cycles in the previous build and 169,579 here: a 2 %
  build-to-build difference at the same source.

## Host tests (`tests/fixed_q31_approx.rs`, debug build, overflow checks on)

Error within the reported bound against an independent `i128` oracle for lengths 1 to 255; the
documented downward bias; silence stays 0; identical output for 10 block sizes; symmetric
saturation instead of wrap-around (equal to the exact engine's clipping); accumulator headroom at
`‖h‖₁ = 3.99` with constant full-scale input of both signs; typed refusals; `reset`.

## Limits and what is not done

- Type I filters only; no unfolded (asymmetric) variant, no complementary high-pass output
  (`delayed input − low-pass` is one subtraction). `AutoStereoConvolver` inherits the choice per
  channel through `AutoConvolver`.
- Not bit-exact by design; the DC bias above is part of the contract.
- One board, one boot; build-to-build code layout moves the numbers by about 2 %.
- How to handle the 1 LSB (24-bit) bias is open, and whether a per-instance opt-in (instead of a
  build-wide feature) is wanted for libraries.
