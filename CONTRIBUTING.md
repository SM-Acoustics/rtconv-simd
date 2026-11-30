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

## 7. Licensing of contributions and sign-off

- The crate is licensed under [`MPL-2.0`](LICENSE). A contribution is licensed under the same terms as the file it adds or changes, and you keep the copyright in what you write.
- **Sign off every commit** (`git commit -s`, which adds `Signed-off-by: Name <email>`). The sign-off certifies the [Developer Certificate of Origin 1.1](DCO): that you wrote the contribution or are entitled to submit it under the license of the file. `scripts/check_dco.py` runs on every pull request and fails on a commit without a sign-off carrying the author's email (merge commits and bots are exempt; commits authored before 2026-11-30 are outside the policy). Use the name you contribute under; the GitHub noreply address is accepted. The sign-off and the identity are public and permanent (DCO clause d).
- The sign-off is a personal certification. If an AI assistant helped write a commit, you still certify it; say so in the pull request.
- Every new file starts with the two-line SPDX header used everywhere else (`SPDX-FileCopyrightText: <year> Salatiel Mangabeira Barbosa (SM Acoustics) and contributors` and `SPDX-License-Identifier: MPL-2.0`; `//` in Rust, `#` in scripts and TOML, an HTML comment in Markdown). Files that cannot carry one are listed in `REUSE.toml`. CI runs `reuse lint`.
- Do not submit code copied from a source whose license does not allow it to be redistributed under the MPL (GPL, LGPL and AGPL code, proprietary code, code without a license). Say in the pull request where any third-party code or data came from and under which license.
- The DCO attests the right to submit; it grants the maintainer no right to relicense your contribution, and there is no contributor license agreement (CLA).
