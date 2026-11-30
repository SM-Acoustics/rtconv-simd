<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Release readiness: `rtconv-simd` 0.1.0 (first crates.io release)

**Status**: **not published**. Nothing was uploaded to crates.io, no tag was created and no GitHub release exists (checked with the GitHub API on 2026-11-29: zero tags, zero releases). Publishing is irreversible (`cargo yank` hides a version, it does not delete it), so it needs the maintainer's order, an independent review (SM-ENG-005: no agent approves its own changes) and a registry token supplied through an environment variable.

This page replaces an earlier release report that described a GitHub release and tag `v0.1.0` that were never public; the numbers `0.1.0` and `0.2.0` of the git history were pre-publication milestones (see `docs/LICENSING.md`).

## 1. Identification

| Field | Value |
| :--- | :--- |
| Package / library | `rtconv-simd` / `rtconv_simd`, version `0.1.0`, edition 2024, MSRV `1.89.0` |
| License | `MPL-2.0` (REUSE-compliant; history and rights holders in `docs/LICENSING.md`) |
| Repository | https://github.com/SM-Acoustics/rtconv-simd (public since 2026-11-22) |
| Name on crates.io | free: `crates.io/api/v1/crates/rtconv-simd` answers "does not exist" (re-checked on 2026-11-30) |
| History | `main` was rewritten once to fix 31 placeholder author identities (trees identical): `docs/HISTORY-REWRITE.md` |

## 2. Gates

| Gate | Status | Evidence and limits |
| :--- | :--- | :--- |
| **G0** history and branch hygiene | **PASS** | one rewrite, every tree compared; hosted CI green on the rewritten `main` (`CI` and `Embedded & Cross-Target Compilation` on `0cb5b26` and `a889b55`) |
| **G1** Cargo metadata | **PASS** | `license`, `repository`, `documentation`, `readme`, `keywords`, `categories`, `rust-version`, `exclude` set in `Cargo.toml` |
| **G2** `#![no_std]`, no `alloc`, `#![forbid(unsafe_code)]`, MSRV 1.89.0 | **PASS** | `cargo check --lib --no-default-features` and `cargo check --all-features` on 1.89.0 and stable (hosted jobs `MSRV (Rust 1.89.0)` and `Build & Test`); `forbid(unsafe_code)` covers this crate only: the dependencies contain `unsafe` (`docs/ADVERSARIAL-QA.md` F) |
| **G3** format and lints | **PASS** | `cargo fmt --check`, `cargo clippy --lib --no-default-features -- -D warnings`, `cargo clippy --all-targets --all-features -- -D warnings` (hosted job `Format, Clippy & Docs`) |
| **G4** tests | **PASS** | hosted `Build & Test` on Linux, macOS and Windows plus the MSRV job; absurd and hostile inputs (`tests/absurd_use_cases.rs`), structured parser fuzzing (`tests/parser_fuzz.rs`), panic-source scan (`tests/panic_free_source.rs`), layering rule (`tests/layering.rs`), f64-oracle suites, an `i128` bit-exact oracle for the Q1.31 direct engine (`tests/fixed_q31_exact_oracle.rs`), independent spectral THD/noise measurement (`tests/spectral_distortion.rs`), cost-model hold-out (`tests/auto_cost_model.rs`), device-scenario host mirror |
| **G5** zero heap activity | **PASS** (`HOST_TESTED`) | `tests/no_alloc_rt.rs` (`GlobalAlloc` counter, positive control) over every engine, `MimoConvolver`, `FilterBank`, `AutoConvolver`; nothing equivalent on a device |
| **G6** runnable examples | **PASS** | all ten examples of `examples/` ran with exit code 0 in release mode with all features |
| **G7** API docs | **PASS** | `RUSTDOCFLAGS=-D warnings cargo doc --no-deps --all-features`; the README code blocks are doctests |
| **G8** performance evidence without overclaiming | **PASS with limits** | `docs/BENCHMARKS.md` (measurement index, efficiency table, device data); no WCET claim anywhere; device numbers are for one ESP32-C6 board and one ESP32-P4 chip of revision v1.3; the C6 misses the 48 kHz budget from 1,024 taps at 64-sample callbacks |
| **G9** license and supply chain | **PARTIAL** | `MPL-2.0` headers on every file, `reuse lint` in CI; twelve normal dependencies (fourteen with `phastft`), all `MIT`, `Apache-2.0`, `MIT OR Apache-2.0` or `Unicode-3.0`, compatible with the MPL; `microfft` and `libm` are `MIT` (binary distributors carry their notices). **Not run:** `cargo-deny` / RustSec advisory scan, an SBOM |
| **G10** package | **PASS** (dry run) | `cargo publish --dry-run`: 145 files, 1.7 MiB (443.1 KiB compressed), the verification build of the package passes, upload aborted by the dry run; section 3 |
| **G11** consumer validation | **PASS** | a fresh crate depending on the unpacked `.crate` ran `AutoConvolver` (text artifact) and a manual `HybridConvolver` in release mode: `CONSUMER_OK`, `simd_active=true` |
| **G12** remote CI | **PASS** | all hosted checks of the last merged pull request (14 of 14) and of `main` after the history rewrite; `Release Candidate Verification` (manual, dry-run only) not yet dispatched for the release commit |
| **G13** rights and contributions | **PARTIAL** | rights holder declared, contributor confirmation posted (PR #42), DCO sign-off enforced from 2026-11-30. **Open:** independent legal review, copyright in AI-assisted code (unsettled, no indemnity), no CLA |
| **G14** independent code review | **OPEN** | no reviewer other than the maintainer and the authoring assistant has read the code; the organization's rules ask for one before a release. A colleague's adversarial analysis (made with a language model, 2026-11-30) raised eight findings; seven were reproduced and acted on, one was already documented (`docs/ADVERSARIAL-QA.md` H). That analysis is not the independent code review the rule asks for |
| **G15** owner approval, tag and `cargo publish` | **OPEN** | the maintainer's explicit order, the registry token in `CARGO_REGISTRY_TOKEN`, the date in `CHANGELOG.md` `[0.1.0]`, the tag `v0.1.0` |

## 3. Packaging check

Run on 2026-11-30 on the tree of the pull request that carries this page (toolchain 1.100.1, WSL2), with a target directory of its own:

- `cargo publish --dry-run`: `Packaged 145 files, 1.7MiB (443.1KiB compressed)`, `Verifying rtconv-simd v0.1.0` passes, `aborting upload due to dry run`. **Nothing was uploaded.**
- `tests/auto_cost_model.rs` and `tests/esp32c6_device_scenarios.rs` are excluded from the package (they read recorded device reports under `hardware/`); every other test, bench and example is packaged, and all of them compile from the unpacked package in an empty target directory (checked on the 0.1.0 package of the license work: `cargo test --release --no-run --all-features`, 5 min 16 s).
- Consumer crate (path dependency on the unpacked `.crate`): `AutoConvolver::from_bytes` on a three-tap text artifact and a manual `HybridConvolver` produce the expected samples; `CONSUMER_OK engine=Direct simd_active=true`.
- The count changes with every documentation edit; the release needs the same command, without `--allow-dirty`, on a clean checkout of the release commit.

## 4. Known limitations to read before publishing

- Device evidence is not general: one ESP32-C6 board, one ESP32-P4 chip of revision v1.3 (`esp-hal` does not support it), one Ryzen host; no Cortex-M, no AArch64 run, no revision 3.0 P4.
- `AutoConvolver`'s cost model: not every host grid point is within 1.10 of the best candidate (issue #30 stays open for that), the AVX2 profile reuses the SSE2 engine terms, the Cortex-M and AArch64 profiles are estimates.
- Stack: the Q1.15 compact `process_i16` path measures 524 B on the C6 against a 512 B budget; the budget is the maintainer's decision.
- Not done: filter exchange for the non-uniform, hybrid and fixed-point engines (#17), non-uniform and fixed-point MIMO (#18), a prepare-time `calibrate` mode, any WCET analysis.
- `src/legacy.rs` keeps deprecated aliases (`partitioned` names) for a release that no user ever had: dropping it before the first publication is an option for the maintainer.
- Input is trusted: a non-finite sample poisons the output for a bounded time (`docs/REALTIME_CONTRACT.md`).
- Open after the external review (`docs/ADVERSARIAL-QA.md` H): device runs with interrupts, DMA and cache pressure (F05); a switch to turn the subnormal guard off, which is not linear (F06); IMD, error PSD and DC in the spectral measurement (F07); the cost model on another CPU, compiler or device, it was tested out of sample only on the Ryzen host (F08); cargo-fuzz coverage-guided fuzzing of the parsers; comparison with CMSIS-DSP, FFTW, RustFFT and zita-convolver; replication on more boards.
- The Q1.31 hybrid changed behavior in the review (a head or tail partial sum outside the range no longer clips the total) and its staging grew from `2 * B` to `3 * B` words: nothing was published with the old behavior.

## 5. Publication procedure (for the maintainer)

1. Merge what must be in the release; make sure `main` is green.
2. Dispatch `Release Candidate Verification` (Actions, manual) on `main`.
3. Set the date of `[0.1.0]` in `CHANGELOG.md` and the install line in `README.md` (`rtconv-simd = "0.1"`) in a pull request.
4. On a clean checkout of that commit: `cargo publish --dry-run`.
5. Tag `v0.1.0` on that commit and push the tag.
6. `CARGO_REGISTRY_TOKEN=... cargo publish` (the token comes from the environment, never from a command line or a file in the repository).
7. Check the crates.io page and the docs.rs build (`all-features` is set in `[package.metadata.docs.rs]`).
