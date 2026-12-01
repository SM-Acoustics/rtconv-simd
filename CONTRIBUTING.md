<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Contributing to `rtconv-simd`

Thank you for your interest in contributing to `rtconv-simd`. This crate is maintained under the SM-Acoustics organization as an independent L1 DSP library (aligned with the proposed organization standards in [`SM-Acoustics/.github`](https://github.com/SM-Acoustics/.github), currently *Proposed v1*).

## 1. Rust Setup

- Install stable Rust **1.89 or newer** (`rustup toolchain install stable`) with `rustfmt` and `clippy`.
- Optional embedded targets for compile checks:
  ```bash
  rustup target add thumbv7em-none-eabihf riscv32imac-unknown-none-elf aarch64-unknown-none wasm32-unknown-unknown
  ```

## 2. Running Tests

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo check --lib --no-default-features
cargo test --release --no-default-features
cargo test --release --all-features
cargo test --release --all-features --test no_alloc_rt -- --test-threads=1
```

Where code goes is described in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): engines by algorithm and numeric domain under `src/engine/`, the planner in `src/plan/`, transforms and kernels in `src/dsp/`, file adapters in `src/formats/`. The dependency rules between those layers are checked by:

```bash
python3 scripts/check-layering.py --self-test && python3 scripts/check-layering.py
```

## 3. Running Benchmarks

```bash
cargo bench --bench rtconv_bench --all-features
cargo bench --bench fft_backends_bench --all-features
```

Always report CPU/MCU model, OS/RTOS, `rustc --version`, target triple, profile/flags, and whether evidence is `HOST_ONLY` or `DEVICE_VERIFIED`.

## 4. Reproducing Numerical Issues

Include:
1. Exact impulse response (or deterministic seed/generator) and input length.
2. Engine, block size, `FftBackend`, `SimdBackend`, and `tail_spreading` setting.
3. Measured `max_abs`, RMS, and SNR against the independent `f64` reference.

## 5. Proposing SIMD Optimizations & Hardware Evidence

- Preserve `#![no_std]` and `#![forbid(unsafe_code)]` in the core library.
- Benchmark **before and after** across both SSE2 and AVX2 (or target ISA) and inspect generated assembly (`cargo rustc --lib --release -- --emit=asm`).
- Do not promote an optimization to default if it regresses latency, memory, or p99 predictability on representative targets.
- Never claim SIMD support for an architecture (such as RISC-V RVV) without real implementation and target evidence.

## 6. Pull Requests & ADR Criteria

- Work on a scoped branch (`fix/...`, `feat/...`, `docs/...`) targeting `main`.
- Fill out the PR checklist with reproducible commands and provenance labels (`PROVEN`, `INFERRED`, `OPEN`).
- An Architecture Decision Record (ADR) is required for breaking public API changes, changes to workspace ownership/layout semantics, new mandatory core dependencies, or any proposal to relax `#![forbid(unsafe_code)]` or `#![no_std]`.

## 7. Licensing of contributions and CLA

- The crate is distributed under [`MPL-2.0`](LICENSE).
- **Contributor License and Assignment Agreement ([`CLA.md`](CLA.md)):** All external contributions are subject to `CLA.md`. By submitting a pull request and checking the CLA confirmation box in the pull request template (or confirming in the PR conversation), you assign copyright in your contribution — and grant a broad, irrevocable fallback license with full relicensing rights (including under `AGPL-3.0-or-later`, dual licensing, or commercial/proprietary terms) — to **Salatiel Mangabeira Barbosa (SM Acoustics)**, while receiving a license back to use your own contribution.
- **AI-assisted contributions:** If an AI assistant helped write any part of your pull request, you remain personally responsible for its compliance with `CLA.md` and must disclose the AI assistance in the pull request.
- Every new file starts with the two-line SPDX header (`SPDX-FileCopyrightText: <year> Salatiel Mangabeira Barbosa (SM Acoustics)` and `SPDX-License-Identifier: MPL-2.0`; `//` in Rust, `#` in scripts and TOML, an HTML comment in Markdown). Files that cannot carry one are listed in `REUSE.toml`. CI runs `reuse lint`.
- Do not submit code copied from a source whose license is incompatible with `MPL-2.0` or with the relicensing rights granted under `CLA.md` (for example GPL, LGPL, or AGPL code, proprietary code, or code without a license). State in the pull request where any third-party code or data came from and under which license.
