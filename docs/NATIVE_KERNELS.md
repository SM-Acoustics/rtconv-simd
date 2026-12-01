<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Optional native kernels

An opt-in native FFT (the vendored pffft v1.3.2, [`PROVENANCE.md`](PROVENANCE.md)) next to the Rust
backends. The `rtconv-simd` crate is unchanged: still pure Rust, `no_std`, `forbid(unsafe_code)`.

Built and tested on x86-64 only (Windows with MSVC, Linux with gcc and clang). No other architecture or
instruction set is claimed to work.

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

**`Auto` stays `RustSimd` although pffft measured faster here.** Over nine runs the [results](#benchmarks)
put `Native` ahead of `RustSimd` (median of the runs) in median and P99 callback time in every scenario, and
in the scheduled worst case of every non-uniform plan but one, where they tie. It is still not the default
because:

- the evidence is one CPU, a first-generation AMD Zen that executes 256-bit AVX2 as two 128-bit halves; there
  is no Intel, later Zen or ARM number;
- Cargo unifies features: if `Auto` followed `native-kernels`, one dependency enabling it would change the
  numerics, the workspace sizes and the setup-time allocation of every `Auto` user in the build;
- on the one plan with a staged 16384-point transform the worst callback is a tie, so the margin is not
  guaranteed to hold for every plan.

Where your own measurements agree, ask for `Native` explicitly. The rule is pinned by
`auto_is_rust_simd_whether_or_not_native_is_compiled`.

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

Results are not bit-identical to the Rust backends. Against an `f64` reference (x86-64, 11 end-to-end
scenarios x 4 choices, `tests/convolution_e2e.rs`): every combination at 132.0 dB SNR or better; the native one
at most 0.2 dB below scalar on the same scenario. Tests require 120 dB and at most 6 dB below scalar.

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
- Not measured: other CPUs, ARM, hybrid, MIMO and filter-exchange callbacks, setup time, cache pressure from
  other work, and a real audio callback.
- Windows timer steps are 100 ns, so sub-microsecond medians are coarse.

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
- FMA is kept off, because it changes the numbers: with `__FMA__` defined (`-mfma`, `-march=haswell`, or `cl`'s
  `/arch:AVX2`) pffft uses explicit fused multiply-add intrinsics, which `-ffp-contract=off` does not stop. On x86
  gcc and clang the build adds `-mno-fma`, which overrides `+fma` inherited from `RUSTFLAGS`; flags that turn FMA
  on after it (`CFLAGS=-mfma`, `-mavx512f`) fail the build, and so does any FMA-enabling flag for `cl`.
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

## Plugging in another native backend (for example `esp-dsp` or `CMSIS-DSP`)

Neither is integrated or tested. The pattern to repeat, keeping the isolation:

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
