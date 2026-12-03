<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Optional native kernels

An opt-in native FFT (the vendored pffft v1.3.2, [`PROVENANCE.md`](PROVENANCE.md)) next to the Rust
backends. The `rtconv-simd` crate is unchanged: still pure Rust, `no_std`, `forbid(unsafe_code)`.

Built and tested on:

- **x86-64**: Windows with MSVC, Linux with gcc and clang (host + CI).
- **AArch64 / NEON (`DEVICE_VERIFIED`)**: real ARM64 silicon (Motorola Moto G53 5G / `penang`, Snapdragon 480+ `SM4350-AC`, cross-compiled static-PIE `aarch64-unknown-linux-gnu` with `aarch64-linux-gnu-gcc 13.3` and `rustc 1.99.1`), plus native ARM64 CI (`ubuntu-24.04-arm`). `no_c_alloc` on AArch64 was verified locally under `qemu-aarch64` (`QEMU_VERIFIED`, dynamic glibc) and runs natively in ARM64 CI.

Other architectures and ISAs (`ARMv7`, `Helium`, `RVV 1.0`, `WASM`, `AltiVec`, `i686`, `macOS`) are `NOT_VERIFIED` and no claim of support is made for them.

## Layers

| Crate | Contents | `unsafe` | Builds C |
| :--- | :--- | :--- | :--- |
| `rtconv-simd` | engines, `FftBackend`, Rust backends | forbidden | never |
| `crates/rtconv-kernels-native` | safe wrapper, `NativeFft`, backend selection | forbidden without `native-kernels` | never itself |
| `crates/rtconv-kernels-native-sys` | `build.rs`, vendored pffft, pre-generated bindings | FFI declarations | only with `native-kernels` |

## Use

```toml
# Not published to crates.io: depend on it by path or git revision.
rtconv-kernels-native = { path = "crates/rtconv-kernels-native", features = ["native-kernels"] }
```

```rust,ignore
// Setup (control thread): detects the CPU and allocates.
let backend = select(BackendChoice::Native)?;
let req = UniformConvolver::memory_requirements(config, &backend.fft)?;
let mut workspace = vec![0.0; req.total_f32];
let mut conv = UniformConvolver::prepare(&ir, config, &mut workspace, backend.simd, backend.fft)?;
// Audio callback: no allocation, lock, system call or panic.
conv.process_block(input, output)?;
```

`NativeFft` can also be passed directly to any engine generic over `FftBackend`: uniform, hybrid,
non-uniform, MIMO and `FilterBank`. `auto::AutoConvolver` does not take a custom backend and keeps using
`SimdFixedFftBackend`. Only the transforms are native: the spectral multiply-accumulate of the engines is the
Rust kernel (`fearless_simd`, or scalar with `BackendChoice::Scalar`).

## Selection and the `auto` rule

| Choice | Transform | Without `native-kernels` | With `native-kernels` |
| :--- | :--- | :--- | :--- |
| `Scalar` | `MicroFftBackend` (and scalar spectral kernels) | same | same |
| `RustSimd` | `SimdFixedFftBackend` | same | same |
| `Native` | pffft | error `BackendUnavailable` (never a silent fallback) | `NativeFft` |
| `Auto` (default) | **`RustSimd`** | `RustSimd` | **`RustSimd`** |

**`Auto` stays `RustSimd` on both x86-64 and AArch64/NEON.** On x86-64 (measured prior to PR #55's Stockham
Radix-4/8 SIMD FFT, nine runs on AMD Zen 1), `Native` led `RustSimd` in median and P99 callback time across
scenarios and tied on the staged 16384-point plan. On real AArch64/NEON silicon (Moto G53 5G, measured after
PR #55, five BIG-core runs plus one LITTLE-core reference), pure-Rust `RustSimd` (`SimdFixedFftBackend`
Stockham Radix-4/8 with `fearless_simd::Neon`) **matches or beats `Native Tier 1`** on transform pairs
(winning at `N = 64, 256, 16384`; within 5–9 % at `N = 1024, 4096`), ties on uniform convolution (`1.00x`–`1.07x`),
and **beats `Native Tier 1` by 1.61x–1.71x on the BIG core (2.24x–2.30x on the LITTLE core)** in scheduled
worst-phase latency on staged non-uniform plans (`64k slack`, `64k optimizer`). Keeping `Auto` on `RustSimd`
holds because:

- on AArch64/NEON, `RustSimd` delivers lower worst-phase real-time peaks on staged plans with zero `unsafe`,
  zero C allocations and `no_std` portability;
- Cargo unifies features: if `Auto` followed `native-kernels`, one dependency enabling it would change the
  numerics, the workspace sizes and the setup-time allocation of every `Auto` user in the build;
- x86-64 measurements are still from one first-generation AMD Zen CPU (pre-PR #55), with no Intel or later Zen
  number yet.

Where your own measurements agree (for example large non-staged transforms on x86-64), ask for `Native`
explicitly. The rule is pinned by `auto_is_rust_simd_whether_or_not_native_is_compiled`.

## Scale (`1 / N`)

| Call | Normalized? |
| :--- | :--- |
| `Setup::transform`, `Setup::transform_in_place`, `RealFft::transform`, either layout, either direction | **no**: `Backward(Forward(x)) = N * x` |
| `Setup::zconvolve_accumulate` | multiplies by the `scaling` argument, nothing else |
| `NativeFft::rfft_inverse` (the `FftBackend` contract) | **yes**, `1 / N`, as every Rust backend |
| `NativeFft::rfft_forward` | no, as every Rust backend |

Tests: `raw_transforms_are_not_normalized_on_any_path`,
`every_backend_keeps_the_spectrum_layout_and_normalizes_the_inverse`.

## What differs from the Rust backends

- **Setup allocates**: `NativeFft::new` builds the nine sizes (about 128 KB of twiddles) with C `malloc`, and
  needs a C runtime. The engines' workspaces are still caller-supplied.
- **Scratch**: `2 N + 3` words per transform size instead of `N` (an aligned buffer plus pffft's work area;
  engine workspaces are only 4-byte aligned, pffft needs 16). Size workspaces with `memory_requirements` for
  the backend you use.
- **Copies**: split-complex to pffft's packed ordered layout and back around every transform, plus pffft's own
  reorder pass. The unordered layout with `zconvolve_accumulate` is available on `Setup` but no engine uses it.
- **No staged transform**: `NonUniformConvolver` spreads large transforms of `SimdFixedFftBackend` over
  several callbacks; with pffft each runs whole. `deadline_misses()` counts scheduling in samples, not time, so
  it does not see this. `NonUniformPlan::check_budget_for_backend` counts operations, so it rates the native
  worst callback as heavier even where the measured time is lower: it is not a time prediction.

## Allocation in processing

`tests/no_c_alloc.rs` replaces `malloc`, `calloc`, `realloc`, `free`, `memalign`, `aligned_alloc` and
`posix_memalign` in its own process, so allocations by pffft's C code and by Rust are both counted (the
existing `tests/no_alloc_rt.rs` only sees Rust). It first shows that the counters see pffft's setup and a Rust
`Vec`, then requires zero allocations **and zero frees** from the first block on, for every engine with the
scalar, Rust SIMD and native backends, filter exchange, `reset`, the raw calls and a refused call. It runs on
Linux with glibc in a normal build; elsewhere (Windows, macOS, sanitizer builds) it prints `NOT_TESTED` and
succeeds, so a green run there proves nothing about allocation. Run:

```sh
cargo test -p rtconv-kernels-native --features native-kernels --test no_c_alloc
```

## Numerical agreement

Results are not bit-identical to the Rust backends. Against an `f64` reference (11 end-to-end scenarios x 4
choices, `tests/convolution_e2e.rs`):

- **x86-64 (`SSE1`, no FMA)**: every combination at 132.0 dB SNR or better; `Native` at most 0.2 dB below
  `Scalar` on the same scenario.
- **AArch64/NEON (`DEVICE_VERIFIED`, Moto G53 5G, baseline ARMv8.0-A FMA)**: every combination at 132.1 dB SNR
  or better (`Native` 132.7 dB or better); `Native` at most 0.3 dB below `Scalar` (`uniform B=32 L=1275`) and
  up to 1.7 dB above `Scalar` (`hybrid B=256 L=5000 spread=true`).

Tests require 120 dB and at most 6 dB below scalar.

## Benchmarks

```sh
cargo bench -p rtconv-kernels-native --features native-kernels --bench native_bench
```

### Method and environment

- AMD Ryzen 3 PRO 2300U (4 cores, 2.0 GHz base, laptop on mains, Windows "Balanced" power plan). Three
  set-ups, three runs each, 2026-12-01: Windows 11 with MSVC (rustc 1.100.1), process pinned to one core at
  high priority; WSL2 Ubuntu 24.04 with gcc 13.3 and with clang 18 (rustc 1.99.1), `taskset`.
- `rust-simd` is `fearless_simd::Avx2+FMA` (run-time detection); pffft is its 4-lane SSE path, no AVX.
- Every path of a scenario processes the same input, is first checked against the scalar output (at least
  100 dB), and is timed per callback in 20 interleaved rounds.
- **Worst phase** (non-uniform only): the scheduled work repeats with a period; this is the largest, over the
  phases of that period, of the median time of the phase. It keeps the scheduled worst case and drops the
  operating system's preemptions. The raw maximum is dominated by those preemptions (up to 4 ms on Windows and
  27 ms in WSL, on every path) and is not used to compare: native's was below `rust-simd`'s in 79 of 135
  scenario-runs, close to a coin flip.
- `pffft Tier 2` is a **reference loop inside the benchmark** (unordered spectra and
  `pffft_zconvolve_accumulate`), not an engine.
- All nine raw outputs: [`native-kernels-bench-2026-12-01.txt`](native-kernels-bench-2026-12-01.txt). The
  tables below are the first Windows run; the win counts cover all nine.

These are host observations on an operating system without real-time guarantees, not a WCET proof.

### Where the time goes

Transform pair (forward and inverse), ns:

| N | scalar | rust-simd | rust-simd 4 lanes | native Tier 1 | pffft ordered | pffft unordered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 432 | 486 | 505 | 297 | 228 | 234 |
| 256 | 2158 | 1914 | 2428 | 865 | 773 | 815 |
| 1024 | 10147 | 7628 | 11011 | 3505 | 2700 | 2317 |
| 4096 | 45452 | 32184 | 33377 | 15350 | 12708 | 11341 |
| 16384 | 190031 | 179425 | 248238 | 76586 | 59119 | 53647 |

Spectral multiply-accumulate, ns per partition (32 partitions):

| N | scalar | rust-simd | rust-simd 4 lanes | pffft zconvolve_accumulate |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 18 | 18 | 24 | 21 |
| 256 | 61 | 57 | 75 | 66 |
| 1024 | 246 | 213 | 286 | 240 |
| 4096 | 975 | 932 | 1203 | 1152 |
| 16384 | 4912 | 4734 | 5615 | 5679 |

Across the three set-ups:

- Tier 1 (with its copies) is 1.3x to 3.0x faster than `rust-simd` per transform pair.
- The split-complex copies and `1 / N` scaling take 0 to 35 % of the Tier 1 time (mostly 11 to 33 %);
  pffft's reorder pass takes up to 22 % and is below the noise at some sizes.
- The gap is not vector width: pffft unordered is 1.6x to 6.2x faster than `rust-simd` held to SSE4.2, also
  4 lanes. `SimdFixedFftBackend` measured only 0.7x to 1.5x as fast as the scalar `microfft` on this CPU (the
  repository's `benches/fft_backends_bench.rs` agrees, run with `--features std`: 0.93x at N = 16384; without
  that feature its "AVX2" rows run the SSE2 baseline).
- The Rust multiply-accumulate is as fast as pffft's or faster in all cells but one (pffft's time is 0.82x to
  1.24x the Rust one). This is why Tier 1, native transform plus Rust kernel, is the integration.
- FFI boundary (checked wrapper against the raw binding, N = 64, about 105 ns per transform): median
  difference 0.8 ns on Windows (range -2.9 to 15.9 ns). WSL could not resolve it (medians of -2 to +29 ns over
  repeats, single pairs from -38 to +69 ns).

### Uniform convolver, µs per callback

| block, partitions | path | median | P95 | P99 | max observed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 32, 4 | scalar | 0.7 | 0.7 | 0.8 | 13.2 |
|  | rust-simd | 0.7 | 0.7 | 0.7 | 26.6 |
|  | native Tier 1 | 0.5 | 0.5 | 0.6 | 11.3 |
|  | pffft Tier 2 | 0.4 | 0.4 | 0.4 | 12.4 |
| 32, 256 | scalar | 5.3 | 5.9 | 6.6 | 17.6 |
|  | rust-simd | 5.0 | 5.8 | 6.5 | 40.3 |
|  | native Tier 1 | 4.8 | 5.5 | 6.1 | 34.6 |
|  | pffft Tier 2 | 5.5 | 6.3 | 6.5 | 35.7 |
| 128, 4 | scalar | 2.6 | 3.2 | 3.2 | 452.2 |
|  | rust-simd | 2.5 | 3.0 | 3.1 | 24.1 |
|  | native Tier 1 | 1.5 | 1.8 | 1.8 | 12.8 |
|  | pffft Tier 2 | 1.0 | 1.2 | 1.3 | 12.3 |
| 128, 128 | scalar | 10.2 | 13.3 | 14.5 | 48.2 |
|  | rust-simd | 9.8 | 12.7 | 12.9 | 63.7 |
|  | native Tier 1 | 8.6 | 11.4 | 13.0 | 41.8 |
|  | pffft Tier 2 | 9.0 | 12.8 | 12.9 | 58.8 |
| 1024, 4 | scalar | 24.1 | 29.4 | 34.6 | 71.8 |
|  | rust-simd | 20.4 | 25.2 | 29.5 | 877.2 |
|  | native Tier 1 | 10.0 | 13.0 | 13.4 | 49.9 |
|  | pffft Tier 2 | 7.9 | 9.8 | 10.4 | 38.8 |
| 1024, 64 | scalar | 55.2 | 83.3 | 95.1 | 939.8 |
|  | rust-simd | 48.6 | 74.4 | 89.3 | 935.1 |
|  | native Tier 1 | 37.9 | 57.5 | 73.6 | 962.5 |
|  | pffft Tier 2 | 38.0 | 57.2 | 70.3 | 272.0 |
| 8192, 4 | scalar | 222.6 | 326.9 | 368.8 | 1600.4 |
|  | rust-simd | 252.3 | 363.2 | 396.3 | 1067.8 |
|  | native Tier 1 | 91.8 | 127.4 | 148.5 | 1479.2 |
|  | pffft Tier 2 | 81.3 | 124.1 | 138.2 | 1426.7 |
| 8192, 16 | scalar | 301.9 | 425.0 | 482.0 | 1294.1 |
|  | rust-simd | 324.0 | 436.5 | 520.9 | 1498.9 |
|  | native Tier 1 | 155.7 | 217.5 | 252.3 | 927.7 |
|  | pffft Tier 2 | 142.4 | 209.3 | 252.3 | 1108.7 |

### Non-uniform convolver, 32-sample callbacks, µs

| plan | path | median | P95 | P99 | worst phase | max observed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 16k default | scalar | 9.6 | 11.8 | 20.9 | 10.1 | 566.9 |
|  | rust-simd | 9.8 | 11.8 | 13.8 | 9.9 | 257.4 |
|  | native Tier 1 | 8.4 | 10.0 | 10.8 | 8.4 | 863.9 |
| 16k large, N ≤ 8192 | scalar | 4.0 | 21.2 | 81.1 | 81.6 | 191.1 |
|  | rust-simd | 4.1 | 19.2 | 70.4 | 70.8 | 585.9 |
|  | native Tier 1 | 3.8 | 11.4 | 36.2 | 36.5 | 253.2 |
| 16k slack, N ≤ 4096 | scalar | 6.5 | 14.5 | 37.9 | 37.5 | 883.5 |
|  | rust-simd | 6.9 | 12.4 | 20.2 | 20.1 | 180.7 |
|  | native Tier 1 | 4.8 | 8.5 | 17.3 | 17.2 | 125.4 |
| 64k default | scalar | 16.4 | 23.8 | 39.0 | 17.6 | 1925.3 |
|  | rust-simd | 15.8 | 23.3 | 36.6 | 16.1 | 1375.8 |
|  | native Tier 1 | 15.0 | 21.7 | 34.8 | 15.5 | 207.7 |
| 64k large, N ≤ 16384 | scalar | 3.3 | 16.8 | 65.8 | 312.5 | 396.6 |
|  | rust-simd | 3.4 | 15.3 | 57.8 | 354.6 | 1326.7 |
|  | native Tier 1 | 3.1 | 9.1 | 30.2 | 160.9 | 221.3 |
| 64k slack, N ≤ 16384 | scalar | 5.7 | 15.6 | 40.9 | 124.2 | 878.9 |
|  | rust-simd | 6.2 | 16.9 | 33.0 | 54.2 | 92.6 |
|  | native Tier 1 | 4.3 | 11.2 | 23.4 | 53.2 | 1766.8 |
| 64k optimizer Strategy2 | scalar | 4.7 | 8.9 | 52.7 | 56.9 | 182.7 |
|  | rust-simd | 5.1 | 13.0 | 25.8 | 31.7 | 75.1 |
|  | native Tier 1 | 3.9 | 7.8 | 24.9 | 25.4 | 504.3 |

`default` is `NonUniformPlan::default_profile`; `large` are the plans of `benches/nonuniform_bench.rs`, whose
large stages mostly have no slack, so every backend runs them whole; `slack` start every stage at twice its
block size, so that `rust-simd` can spread its transforms. The raw output lists the stages.

### Native Tier 1 against rust-simd, all nine runs

Ratio is `rust-simd` time over native time (above 1, native is faster), median over the runs; in parentheses,
the number of runs of nine in which native was strictly faster.

| scenario | median | P99 | worst phase |
| :--- | :--- | :--- | :--- |
| uniform 32, 4 | 1.50 (9) | 1.50 (9) | |
| uniform 32, 256 | 1.04 (8) | 1.04 (6) | |
| uniform 128, 4 | 1.77 (9) | 1.80 (9) | |
| uniform 128, 128 | 1.14 (9) | 1.31 (8) | |
| uniform 1024, 4 | 2.02 (9) | 1.99 (9) | |
| uniform 1024, 64 | 1.29 (9) | 1.24 (8) | |
| uniform 8192, 4 | 2.74 (9) | 2.55 (9) | |
| uniform 8192, 16 | 2.12 (9) | 1.99 (9) | |
| 16k default | 1.17 (9) | 1.27 (8) | 1.18 (9) |
| 16k large | 1.10 (9) | 1.82 (9) | 1.89 (9) |
| 16k slack | 1.49 (9) | 1.19 (9) | 1.19 (9) |
| 64k default | 1.06 (7) | 1.05 (9) | 1.06 (6) |
| 64k large | 1.07 (9) | 1.78 (9) | 2.28 (9) |
| 64k slack | 1.48 (9) | 1.23 (7) | **1.00 (5)** |
| 64k optimizer | 1.37 (9) | 1.25 (9) | 1.31 (9) |

### What this shows, and what it does not

- Native wins most where the transform dominates (few partitions, large blocks): up to 2.7x. The more
  partitions, the more the shared Rust multiply-accumulate dominates and the smaller the gap (median ratio
  from 1.50 to 1.04 at 32-sample blocks, from 2.02 to 1.29 at 1024).
- The missing staged transform did not make the native worst callback worse in these plans: a whole pffft
  transform is cheap enough. The one tie, `64k slack` (a 16384-point transform with 8192 samples of slack), is
  where staging pays. A slower C compiler or a faster staged Rust transform could turn the tie around.
- Tier 2 takes 13 to 25 % less time than Tier 1 with 4 partitions (median), 9 % less with 16 partitions of
  8192, and the same or up to 8 % more with 64 or more. That does not justify a second engine.
- Not measured on x86-64: other x86 CPUs, post-PR #55 Stockham Radix-4/8 on x86-64, hybrid, MIMO and
  filter-exchange callbacks, setup time, cache pressure from other work, and a real audio callback.
- Windows timer steps are 100 ns, so sub-microsecond medians are coarse.

### AArch64 / NEON (real silicon: Moto G53 5G, post-PR #55)

- **Device (`DEVICE_VERIFIED`)**: Motorola Moto G53 5G (`penang`, Snapdragon 480+ `SM4350-AC` / `holi`, Android 14,
  kernel `5.4.295-moto`, timer step 52 ns). Static-PIE `aarch64-unknown-linux-gnu` (`rustc 1.99.1`,
  `aarch64-linux-gnu-gcc 13.3.0`), measured 2026-12-02 after PR #55 (Stockham Radix-4/8 SIMD FFT).
- **Pinning & governor**: 5 runs pinned to BIG core `cpu7` (Kryo 460 Gold / Cortex-A76 derivative, max 2.208 GHz,
  `taskset 80`) plus 1 reference run on LITTLE core `cpu0` (Kryo 460 Silver / Cortex-A55 derivative, max 1.901 GHz,
  `taskset 01`). Governor `schedutil` left untouched (read-only `scaling_cur_freq` logged before/after every run).
- `rust-simd` is `fearless_simd::Neon` (4 lanes, ARMv8.0-A baseline); `pffft` is its `NEON` path (4 lanes, 183
  explicit `fmla`/`fmls` instructions via `vfmaq_f32`/`vfmsq_f32`).
- All raw outputs (`native_bench` 5 BIG + 1 LITTLE, `fft_backends_bench --features std` BIG + LITTLE):
  [`native-kernels-bench-aarch64-moto-g53-2026-12-02.txt`](native-kernels-bench-aarch64-moto-g53-2026-12-02.txt).

Transform pair (forward + inverse, ns; BIG = 5-run median on `cpu7`, LITTLE = 1 run on `cpu0`):

| N | BIG scalar | BIG rust-simd | BIG native Tier 1 | BIG pffft ordered | BIG pffft unordered | LITTLE rust-simd | LITTLE native Tier 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 711 | **268** | 292 | 237 | 206 | **908** | 1082 |
| 256 | 3159 | **1024** | 1042 | 808 | 712 | **3521** | 4031 |
| 1024 | 14842 | 4532 | **4159** | 3465 | 3113 | **16025** | 16171 |
| 4096 | 68623 | 21096 | **20090** | 16417 | 14867 | 88744 | **88548** |
| 16384 | 317643 | **107205** | 109644 | 93761 | 86447 | 904167 | **625260** |

Spectral multiply-accumulate (5-run BIG median, ns per partition, 32 partitions):

| N | scalar | rust-simd (NEON) | pffft zconvolve_accumulate | pffft / rust-simd |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 31 | 38 | **28** | 0.74x |
| 256 | 109 | 130 | **90** | 0.69x |
| 1024 | 510 | 562 | **359** | 0.64x |
| 4096 | 2017 | 2250 | **1457** | 0.65x |
| 16384 | 14225 | 13987 | **8947** | 0.64x |

`Native Tier 1` against `rust-simd` on BIG core `cpu7` (5 runs; ratio = `rust-simd / native`, > 1 means native is
faster, < 1 means `rust-simd` is faster; parentheses = runs of 5 where native was strictly faster):

| scenario | rust-simd med / wp (µs) | native Tier 1 med / wp (µs) | pffft Tier 2 med (µs) | ratio med | ratio P99 | ratio worst phase |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| uniform 32, 4 | 0.6 / - | 0.6 / - | 0.4 | 1.00 (0/5) | 1.00 (0/5) | |
| uniform 32, 256 | 10.4 / - | 10.3 / - | 7.9 | 1.01 (4/5) | 1.00 (2/5) | |
| uniform 128, 4 | 1.9 / - | 1.9 / - | 1.4 | 1.00 (0/5) | 1.00 (0/5) | |
| uniform 128, 128 | 19.1 / - | 19.0 / - | 15.9 | 1.01 (3/5) | 1.01 (3/5) | |
| uniform 1024, 4 | 18.2 / - | 17.0 / - | 12.6 | 1.07 (5/5) | 1.07 (5/5) | |
| uniform 1024, 64 | 97.6 / - | 96.0 / - | 71.0 | 1.02 (4/5) | 1.03 (4/5) | |
| uniform 8192, 4 | 205.5 / - | 197.7 / - | 136.1 | 1.04 (5/5) | 1.03 (5/5) | |
| uniform 8192, 16 | 429.7 / - | 430.1 / - | 255.6 | 1.00 (2/5) | 1.01 (3/5) | |
| 16k default | 8.8 / 8.9 | 8.3 / 8.6 | - | 1.05 (5/5) | 1.05 (5/5) | 1.03 (5/5) |
| 16k large, N ≤ 8192 | 3.2 / 48.3 | 3.2 / 45.6 | - | 1.00 (0/5) | 1.05 (5/5) | 1.05 (5/5) |
| 16k slack, N ≤ 4096 | 6.1 / **19.4** | 4.6 / 20.5 | - | 1.32 (5/5) | **0.95 (0/5)** | **0.95 (0/5)** |
| 64k default | 21.1 / 21.5 | 20.8 / 21.1 | - | 1.02 (5/5) | 1.02 (4/5) | 1.02 (5/5) |
| 64k large, N ≤ 16384 | 3.0 / 304.7 | 3.0 / 293.4 | - | 1.00 (0/5) | 1.04 (5/5) | 1.04 (5/5) |
| 64k slack, N ≤ 16384 | 6.8 / **55.8** | 5.1 / 89.7 | - | 1.33 (5/5) | **0.84 (0/5)** | **0.62 (0/5)** |
| 64k optimizer Strategy2 | 6.2 / **52.1** | 4.5 / 89.2 | - | 1.36 (5/5) | 1.10 (4/5) | **0.61 (0/5)** |

Key ARM64/NEON takeaways:

- **Stockham Radix-4/8 NEON closes the Tier 1 gap**: on the BIG core, `SimdFixedFftBackend(NEON)` runs
  2.65x–3.27x faster than scalar `microfft` across `N = 64..16384` (confirmed independently in
  `fft_backends_bench`: 2.60x–3.23x), matching or beating `Native Tier 1` at `N = 64, 256, 16384` and staying
  within 5–9 % at `N = 1024, 4096`. On the LITTLE core (32 KiB L1D), `rust-simd` leads at `N = 64..1024`, ties at
  `4096`, and trails at `16384` (`904 µs` vs `625 µs`) due to out-of-place working-set pressure.
- **Staged FFT wins decisively in real-time peaks**: on non-uniform plans with slack (`64k slack`, `64k optimizer`),
  `rust-simd` cuts worst-phase callback latency by **1.61x–1.71x** on BIG (`55.8` vs `89.7 µs`; `52.1` vs `89.2 µs`)
  and **2.24x–2.30x** on LITTLE (`224.2` vs `502.2 µs`; `203.8` vs `468.4 µs`).
- **FFI boundary (N = 64)**: median `0.7`–`1.0 ns` on BIG (`107.1–108.0 ns` checked vs `106.5–107.0 ns` raw;
  `4.5 ns` on LITTLE).
- **`pffft Tier 2` vs Rust `cmac_simd` on ARM64**: unlike x86-64, `pffft_zconvolve_accumulate` is 0.64x–0.74x of
  Rust `cmac_simd` on NEON (where `cmac_simd` is slightly slower than `cmac_scalar` for `N ≤ 4096`), giving the
  reference `pffft Tier 2` loop a 1.20x–1.68x advantage in uniform convolution (`B=8192 P=16`: `255.6 µs` vs
  `429.7 µs`). Optimizing `simd_kernels::cmac_simd` for NEON would benefit both `RustSimd` and `Native Tier 1`
  without introducing a second engine.

## Safety invariants of the FFI boundary

All `unsafe` of the library code is in `crates/rtconv-kernels-native/src/setup.rs` (calls) and the generated
declarations of the `-sys` crate. Each block carries a `// SAFETY:` comment;
`clippy::undocumented_unsafe_blocks` is denied.

| Site | C function | Invariant required | Established by |
| :--- | :--- | :--- | :--- |
| `Send`, `Sync` for `Setup` | all | the setup is never written after creation, and is destroyed once | audit of the vendored v1.3.2 ([`PROVENANCE.md`](PROVENANCE.md)), upstream `pffft.h`; exclusive ownership |
| `Drop for Setup` | `pffft_destroy_setup` | pointer from a successful `new_setup`, not yet destroyed | `NonNull` field, set only in `new_real`; no `Clone` |
| `Setup::new_real` | `pffft_is_valid_size` | none (pure function of two integers) | `n <= MAX_SIZE` and fits `c_int` first |
| `Setup::new_real` | `pffft_new_setup` | size valid for a real transform; result may be `NULL` | `is_valid_size`; `NULL` becomes `SetupAllocationFailed` |
| `Setup::transform` | `pffft_transform`, `pffft_transform_ordered` | live setup; input and output `N` words, work at least `N`, all 16-byte aligned, work not `NULL`; written ranges do not overlap | `check`, `check_work` before the call; `&` and `&mut` borrows |
| `Setup::transform_in_place` | same | same, with input and output the same buffer, which `pffft.h` allows | one `&mut` borrow gives both pointers; work is another borrow |
| `Setup::reorder` | `pffft_zreorder` | `N` words, aligned, input and output distinct | `check`; `&` and `&mut` borrows |
| `Setup::zconvolve_accumulate` | `pffft_zconvolve_accumulate` | three buffers of `N` words, aligned; `ab` not read through `a` or `b` | `check`; `ab` is the only `&mut` |
| `simd_arch` | `pffft_simd_arch`, `CStr::from_ptr` | non-null, NUL-terminated, static | the C function returns a string literal |
| `simd_lanes` | `pffft_simd_size` | none | pure function without arguments |

The bindings pass `PFFFT_Setup` as an opaque type, and the C enums are `repr(transparent)` integers, so no
value returned by C can be an invalid Rust value. No pffft function unwinds or calls back into Rust. A failed
C `assert` would abort; the wrapper's checks come first, and `NDEBUG` removes the asserts in release builds
unless `c-asserts` is set. Test and benchmark code also holds `unsafe`: `tests/no_c_alloc.rs` (replaces the C
allocator) and `benches/native_bench.rs` (one raw call, to measure the boundary).

## Build and instruction set

- Without `native-kernels` nothing needs a C compiler. With it, the `cc` crate compiles pffft; `libclang` is
  never needed (bindings are committed; regenerate and check with `scripts/regen-bindings.sh`).
- No ISA-widening flag is passed: pffft is built for the target's baseline (x86-64: SSE, reported as `SSE1`),
  never for the host, and has no run-time dispatch. The one target flag the build adds is `-mno-fma`, on x86
  gcc and clang (next point). A wider ISA needs its own translation unit and its own gate.
  `RUSTFLAGS=-C target-cpu=native` does not reach the C compiler, but `-C target-feature` does (the `cc` crate
  maps it to `-m` flags). With `+avx2` the object also contains `ymm` instructions (8 with gcc, 40 with clang,
  counted with `objdump`), while the SSE1 code path stays the one selected and `simd_arch()` keeps reporting
  `SSE1`. The independent review found the outputs of pffft bit-identical over 110
  sizes with `-mavx2 -mno-fma` and with `-march=haswell -mno-fma`; no test in this repository repeats that.
- FMA policy differs by target baseline:
  - **x86-64 (`SSE1` baseline)**: FMA is an optional extension and is kept off, because it changes the numbers.
    With `__FMA__` defined (`-mfma`, `-march=haswell`, or `cl`'s `/arch:AVX2`) pffft uses explicit fused
    multiply-add intrinsics, which `-ffp-contract=off` does not stop. On x86 gcc and clang the build adds
    `-mno-fma`, which overrides `+fma` inherited from `RUSTFLAGS`; flags that turn FMA on after it
    (`CFLAGS=-mfma`, `-mavx512f`) fail the build, and so does any FMA-enabling flag for `cl`.
  - **AArch64 (`NEON` baseline)**: FMA is mandatory in ARMv8.0-A Advanced SIMD, and vendored `pf_neon_float.h`
    unconditionally expands `VMADD`/`VMSUB` to explicit `vfmaq_f32`/`vfmsq_f32` intrinsics whenever `__aarch64__`
    is defined (`121 fmla` + `62 fmls` = 183 FMA vector instructions confirmed via `aarch64-linux-gnu-objdump -d`
    with `-O2 -ffp-contract=off`). `-ffp-contract=off` remains enabled to prevent implicit compiler contraction
    outside those intrinsics, and `vendor/pffft/` is kept unpatched.
- IEEE 754: `-ffp-contract=off` or `/fp:precise`. The build checks the final argument list, `CFLAGS` and `cl`'s
  `CL` and `_CL_` included, and fails on fast-math flags (`-ffast-math`, `-Ofast`, `-fassociative-math`,
  `-freciprocal-math`, `/fp:fast`, ...), on `-ffp-contract` other than `off`, `/fp:contract` and `-ffp-model`.
  The rule is `build_flags.rs`, unit-tested without a C compiler.
- **Limits of that rule.** It reads the argument list that the `cc` crate builds, so it protects against an
  accidental configuration, not against a deliberate one. It does not see: a response file (`CFLAGS=@file`,
  `_CL_=@file`), flags inside the compiler variable (`CC="gcc -ffast-math"`), compiler-specific pass-through
  (clang's `-Xclang -target-feature -Xclang +fma`, `CCC_OVERRIDE_OPTIONS`, clang-cl's `/clang:`; the last one was
  not tried), and flags it does not list (`-mfpmath=387`, `-fno-honor-nans`, `-fno-honor-infinities`). A build made
  that way is outside what this repository tests, and nothing checks the effect (that `__FMA__` and
  `__FAST_MATH__` are undefined); a probe that compiles a small file with the same flags would. The review
  reproduced 193 to 196 FMA instructions through a response file and through `-Xclang`.
- Targets without an operating system (`target_os = "none"`) are refused: pffft needs `malloc` and `libm`.

## Embedded `#![no_std]` ESP32-P4 backend (`rtconv-kernels-esp-dsp`)

For microcontrollers without `std` or `malloc`, a separate `#![no_std]` / zero-allocation pair of
workspace crates wraps a pinned subset of **`espressif/esp-dsp` v1.8.2** (Apache-2.0,
[`PROVENANCE.md`](PROVENANCE.md#espressifesp-dsp-v182-rtconv-kernels-esp-dsp-sys)):

| Crate | Contents | `unsafe` | Compiles C / ASM |
| :--- | :--- | :--- | :--- |
| `crates/rtconv-kernels-esp-dsp` | `#![no_std]` safe wrapper (`EspDspFft`, `dotprod_f32`), `.rodata` twiddles | forbidden without features | never itself |
| `crates/rtconv-kernels-esp-dsp-sys` | `build.rs`, vendored `esp-dsp`, committed `bindings.rs` | FFI declarations | only with `esp-dsp-ansi` or `esp-dsp-pie` |

- **Honest ISA scope on ESP32-P4:** ESP32-P4's 128-bit PIE SIMD extension (`xespv`) is **integer-only**
  (`s8`/`u8`/`s16`/`u16`/`sc16`). Every `f32` `*_arp4.S` kernel in `esp-dsp v1.8.2` emits `0` `esp.v*`
  instructions and accelerates via hardware zero-overhead loops (`xesploop`: `esp.lp.setup`) plus
  hand-scheduled RV32F (`flw`/`fmadd.s`/`fnmsub.s`/`fsw`). Consequently `EspDspFft::is_simd_accelerated()`
  returns `false`. Q1.15/`sc16` PIE is deliberately excluded because 16-bit audio does not meet this
  repository's precision targets.
- **Zero global state & zero `malloc` on ESP32-P4 (`esp-dsp-pie`):** calls `dsps_fft2r_fc32_arp4_`,
  `dsps_fft4r_fc32_arp4_` and `dsps_dotprod_f32_arp4` directly with 16-byte-aligned `.rodata` twiddle
  tables (`32 KiB` bit-reversed radix-2 + `24 KiB` linear radix-4 + `16 KiB` quarter-wave real untangle),
  `scratch_len_f32(size) == size.len() + 3` (guarantees internal 16-byte alignment for any 4-byte-aligned
  caller slice, satisfying C `fc32_t`'s 8-byte union alignment under UBSan), and `0 B` per instance
  (`Send + Sync + Copy`). `esp-dsp-pie` is refused on any target whose `target_arch != "riscv32"` and
  uses `-march=rv32imafc_zicsr_zifencei_xespv_xesploop -mabi=ilp32f -ffp-contract=off`.
- **Host / CI reference (`esp-dsp-ansi`):** compiles the unpatched `*_ansi.c` reference kernels on host
  platforms (`x86_64` / `aarch64`) for differential `f64` oracle testing (136.9–143.1 dB SNR across
  `N = 64..=16384`), negative/alignment tests, end-to-end engine tests, and ASan/UBSan.

### Safety invariants of `rtconv-kernels-esp-dsp`

All `unsafe` is restricted to `crates/rtconv-kernels-esp-dsp/src/{fft,dotprod}.rs` (`clippy::undocumented_unsafe_blocks`
denied) and generated declarations in `crates/rtconv-kernels-esp-dsp-sys/src/bindings.rs`.

| Site | C / ASM symbol | Invariant required | Established by |
| :--- | :--- | :--- | :--- |
| `fft::complex_fft_in_place` (R4) | `dsps_fft4r_fc32_{arp4,ansi}_` | `m` is an even power of 2 in `16..=4096` (odd powers underflow `a1` into `esp.lp.setup 0, 0`); `buf` holds `2 * m` valid `f32`s aligned to ≥ 8 B (`fc32_t` union); `table` holds ≥ 3072 complex pairs aligned to ≥ 8 B and read-only; 4th arg is `wind_step = 4096 / m` for `arp4` vs `table_size = 4096` for `ansi` | `uses_radix4(m)`, `aligned_scratch_mut` (16 B), `#[repr(C, align(16))]` `.rodata` `TW_R4_LINEAR` |
| `fft::complex_fft_in_place` (R2) | `dsps_fft2r_fc32_{arp4,ansi}_` | `m` is a power of 2 in `16..=8192`; `buf` holds `2 * m` valid `f32`s; `w` holds ≥ `m / 2` bit-reversed complex pairs (read-only) | `m.is_power_of_two()` + range check, `aligned_scratch_mut`, `TW_R2_BITREV` (4096 pairs, prefix-invariant) |
| `fft::complex_fft_in_place` (host ANSI only) | `rtconv_esp_dsp_ansi_mark_initialized` | idempotent write of constant `1` to `dsps_fft{2,4}r_initialized` so unpatched `*_ansi_` accepts `.rodata` tables without `malloc` | compiled only under `esp-dsp-ansi` (never on ESP32-P4) |
| `dotprod::dotprod_f32` | `dsps_dotprod_f32_{arp4,ansi}` | `dsps_dotprod_f32_arp4.S` (v1.8.2 L44–57) speculatively loads 1 `f32` (+4 B) past `len` and loops on `len <= 0`; `src1`/`src2` must hold at least `safe_n + 1` readable `f32`s | `len < 4` runs pure Rust; `len >= 4` passes `safe_n = len - 1` and adds `a[len - 1] * b[len - 1]` in safe Rust |

### ESP32-P4 rev v1.3 real-silicon measurements (`DEVICE_VERIFIED`, 2026-12-03)

Measured on the project's ESP32-P4 rev v1.3 board (`359,951 kHz`, ESP-IDF v6.1, `riscv32-esp-elf-gcc 15.2.0`,
interrupt-masked `cycle` CSR windows; raw logs in
[`hardware/esp32p4-idf/measurements/2026-12-03-run3-esp-dsp-arp4/`](../hardware/esp32p4-idf/measurements/2026-12-03-run3-esp-dsp-arp4/README.md),
`RTCONV|SUMMARY|run=1 errors=0 RESULT=PASS`):

- **Numerical agreement on silicon:** all 8 sizes (`N = 64..=8192`, covering both `dsps_fft2r_fc32_arp4_` and
  `dsps_fft4r_fc32_arp4_`) matched `MicroFftBackend` to `0 ppm` (`spec_snr = 135.2–142.7 dB`,
  `rt_snr = 134.8–138.6 dB`); `HybridConvolver(64)` + `EspDspFft` (`2048` taps) matched `DirectConvolver` to
  `0 ppm`; `dotprod_f32` passed the `f32::NAN` sentinel guard placed immediately at `buf[len]` across all 12
  boundary lengths (`0..=1024`, `max_diff_e9 = 59`).
- **`dotprod_f32` (`dsps_dotprod_f32_arp4`):** **`1.64×–1.82×` faster** than Rust scalar
  (`448` vs `735` cycles at `len = 64`; `1,600` vs `2,847` at `len = 256`; `6,208` vs `11,295` at `len = 1024`,
  `6.06` vs `11.03 cycles/MAC`).
- **Real FFT + IFFT (`N = 64..=8192`) and convolution (`2048` taps):** `EspDspFft` beats `MicroFftBackend` on
  all four Radix-4 sizes (`1.05×–1.24×`), while **pure safe Rust `SimdFixedFftBackend` (PR #55 Stockham
  Radix-4/8) outperforms `EspDspFft` (`*_arp4.S`) at every size (`1.07×–1.92×` faster median)** and on mean
  convolution cost (`Uniform(B=64)` `59,433` vs `64,309` cycles; `Uniform(B=128)` `78,422` vs `94,418`;
  `Hybrid(B=64)` `92,609` vs `96,937`), because ESP32-P4 PIE (`xespv`) has no `f32` SIMD and Stockham avoids
  separate bit-reversal and Sorensen passes. `SimdFixedFftBackend` therefore remains the recommended default
  `f32` FFT on ESP32-P4.

| `N` | `esp-dsp` kernel | `MicroFft` med | `SimdFixedFft` (PR #55) med | `EspDspFft` (`*_arp4.S`) med | `SimdFixedFft` vs `EspDsp` |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 64 | `fft2r_arp4` | 7,600 | **4,897** | 9,426 | **1.92× faster** |
| 128 | `fft4r_arp4` | 17,556 | **11,881** | 16,753 | **1.41× faster** |
| 256 | `fft2r_arp4` | 38,297 | **25,681** | 42,961 | **1.67× faster** |
| 512 | `fft4r_arp4` | 83,477 | **58,410** | 73,962 | **1.27× faster** |
| 1024 | `fft2r_arp4` | 180,923 | **122,119** | 196,891 | **1.61× faster** |
| 2048 | `fft4r_arp4` | 389,589 | **287,533** | 331,697 | **1.15× faster** |
| 4096 | `fft2r_arp4` | 848,436 | **605,560** | 896,554 | **1.48× faster** |
| 8192 | `fft4r_arp4` | 1,814,082 | **1,372,868** | 1,465,772 | **1.07× faster** |

## Plugging in another native backend (for example `CMSIS-DSP`)

The pattern to repeat, keeping the isolation:

1. **License and provenance first.** Permissive only (both are published as Apache-2.0: confirm at the commit
   you pin). Vendor only the files needed, at an explicit commit SHA, headers untouched; add `LICENSES/`,
   `THIRD-PARTY-NOTICES.md`, `PROVENANCE.md`, `REUSE.toml` entries and extend `scripts/verify-vendored.py`.
2. **Its own `-sys` crate** (own `links` key), with C built only behind a feature, bindings generated by a
   script with an allowlist, and committed.
3. **Answer from the library's source before writing any `SAFETY` comment:** spectrum packing; where it
   scales; whether it overwrites its input; whether buffers may alias; alignment; work memory; global mutable
   state (for example shared twiddle tables) and thread safety; allocation during processing; supported sizes;
   run-time dispatch. Probe packing and scaling with a test; do not assume them.
4. **A safe layer that implements `FftBackend`:** split-complex, `N / 2 + 1` bins, zero imaginary part at DC
   and Nyquist, inverse normalized by `1 / N`, a scratch size that does not depend on the slice's alignment,
   the same `ConvError` values, no allocation or panic after setup. Give it its own `BackendChoice` and
   `AnyFft` variants; do not change what `Native` means.
5. **Embedded targets need a separate `no_std` wrapper crate.** This one uses `std` (`Vec` in `AlignedBuf`,
   run-time detection); a microcontroller backend needs caller-supplied memory for tables and work, and must
   not add `std` to the core.
6. **Repeat the evidence on the real target:** differential tests against the `f64` oracle, negative tests, the
   scaling probe, `backend_contract`, end to end, an allocation proof, and a path in the benchmark. A cross
   build is not support.
