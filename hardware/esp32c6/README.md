<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-C6 Embedded Harness (`hardware/esp32c6`)

Independent `#![no_std]` bare-metal harness targeting **ESP32-C6 (`riscv32imac-unknown-none-elf`)**, excluded from the `crates.io` package (`Cargo.toml` `exclude = [..., "hardware/*"]`).

## Verification Status

- **`CROSS_COMPILE_VERIFIED`**: `YES` (`cargo build --release`, run in CI by `embedded.yml` job `esp32c6-harness` with `-D warnings`).
- **Workloads**:
  - **Default (`auto-q31`)**: `FixedQ31DirectConvolver`, `FixedQ31UniformConvolver`, and `AutoConvolver` loading a compile-time raw `f32` `.bin` FIR artifact in its native Q1.31 domain (`FixedQ31HybridConvolver` at 300 taps, `process_i32`), with zero Q1.15 symbols linked (`EXTRA_FORBIDDEN="FixedQ15 fft_q15"`).
  - **`manual-q15`** (`cargo build --release --no-default-features --features manual-q15`): opt-in manual Q1.15 engines (`FixedQ15DirectConvolver`, `FixedQ15UniformConvolver`, `FixedQ15NonUniformConvolver`) with zero Q1.31 engine and zero `AutoConvolver` symbols linked (`EXTRA_FORBIDDEN="FixedQ31 q31_nonuniform q31_direct AutoConvolver"`).
  - **`soft-float-baseline`**: deliberate `f32` `DirectConvolver` soft-float comparison (`cargo build --release --features soft-float-baseline`).
- **Measured sizes (`rustc 1.99.1`, `llvm-size -A`, `riscv32imac-unknown-none-elf`)**:
  - Default (`auto-q31`, Q1.31 auto without Q1.15): `.text` 53,674 B + `.rodata` 8,474 B = **62,148 B** (reduced from 81,294 B on `fa6e018` before decoupling Q1.15 from `auto`; budget 81,196 B).
  - `manual-q15` (legacy manual Q1.15 engines without `auto`): `.text` 27,512 B + `.rodata` 4,560 B = **32,072 B** (compared to 53,986 B for the former `compact-q15` auto profile on `fa6e018`).
  - `q31-bench` (Q1.31 + Q1.15 `mcycle` benchmarks): `.text` 77,798 B + `.rodata` 10,058 B = **87,856 B** (no soft-float routines).
- **On-device run**: see `../esp32c6-embassy` (esp-hal + embassy firmware with flash backup, bit-exactness, timing and measured stack high-water marks).
- **No soft-float, no dead `f32` path** (issue #32): the default build links none of `TW_COS_Q`, `SimdFixedFftBackend`, `POWER_OF_FIVE_128`, `__mulsf3`, `__muldf3` or any other soft-float routine, and `.text + .rodata` stays within the 0.2.0 regression guard (81,196 B — distinct from the physical silicon flash capacity: on the connected ESP32-C6 rev v0.2 board, `espflash board-info` reports **16 MiB** flash and the `factory` app partition at `0x10000` is **1,048,576 B = 1 MiB**, so the harness occupies ~7.8 % of the real app partition). CI enforces both with `scripts/check-no-fpu-binary.sh` and writes `llvm-size -A` to the job summary. Measured (`rustc 1.97.0`): 119,604 B before issue #32, 50,018 B after it (`.text` 43,362 + `.rodata` 6,656), and 53,478 B (`.text` 46,362 + `.rodata` 7,116, `.bss` 0) with the 32-bit-mantissa FFT core of issue #23 (its `2,052 B` Q1.31 twiddle ROM included).
- **Stack**: the `AutoConvolver` value (1,728 B on `riscv32imac`; the NUPC `i64` accumulators live in the workspace since #14) and its workspace live on the `_start` stack in this compile-only harness. On a device, move the workspace into `static` storage (for example `static_cell`) and confirm the stack high-water mark. Static call-graph bound of the DSP callbacks (sum of `addi sp,sp,-N` frames along the deepest direct-call path, compile-only, not a WCET/HWM measurement): `FixedQ15UniformConvolver::process_block` 288 B, `FixedQ15NonUniformConvolver::process_block` 464 B, through `AutoConvolver::process_i16` 480 B (pre-#23: 448 / 624 / 672 B; panic paths excluded); Q1.31 (`q31-bench`): direct 160 B, non-uniform 368 B + caller.
- **`DEVICE_VERIFIED`** for **this compile-only harness**: `NO` (it was never flashed). The board was exercised by the separate firmware in `../esp32c6-embassy` (`DEVICE_VERIFIED` there, for one board and build, with the owner's authorization to flash; raw data in its `measurements/`).
- **`REALTIME_MEASURED`** (this harness): `NO`; real-time measurements exist for the firmware in `../esp32c6-embassy` (`docs/BENCHMARKS.md` section 10).
- **`HARD_RT_CERTIFIED`**: `NO`.

## Q1.31 `mcycle` benchmarks (`--features q31-bench`)

`src/bench.rs` (compile-only in CI, `DEVICE_VERIFIED = NO`): case A runs a 255-tap linear-phase FIR Type I in `FixedQ31DirectConvolver` at `B = 64` (folded: 128 MACs/sample, and unfolded for comparison); case B runs 1,024- and 2,048-tap rePhase-style IRs through `FixedQ31NonUniformConvolver` and `FixedQ15NonUniformConvolver` on the same `preset_esp32_c6_q15(len, 64)` plan, reporting worst/mean `mcycle` per 64-sample block over 64 blocks plus workspace bytes (Q1.31 `18,148 / 48,056 B`, Q1.15 `9,338 / 26,348 B`). The reference to beat is the C build on the target board: ~56,000 cycles/block for the folded 255-tap crossover. Cycle counts use the standard `mcycle`/`mcycleh` CSRs (one audited `unsafe` `csrr` block in the harness, never in the library); if the silicon only exposes the Espressif `mpccr` counter, adapt `bench::mcycle`. The variant links no soft-float routine (CI guard, size reported without the Q1.15-path budget): `.text + .rodata` = 80,200 B, `.bss` 0 (workspaces are local arrays).

```bash
cd hardware/esp32c6
cargo build --release --features q31-bench
```

## Reference Budget (`48 kHz`, `32`-sample block, `160 MHz` CPU clock)

- Block period: `32 / 48,000 = 666.67 µs`
- Gross cycle budget: `~106,667` cycles (shared with interrupts, DMA, and RTOS/HAL overhead).

## Cross-Compile Check

```bash
rustup target add riscv32imac-unknown-none-elf
rustup component add llvm-tools
cd hardware/esp32c6
cargo build --release   # target set in .cargo/config.toml
bin="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin"
LLVM_NM="$bin/llvm-nm" LLVM_SIZE="$bin/llvm-size" \
  ../../scripts/check-no-fpu-binary.sh target/riscv32imac-unknown-none-elf/release/rtconv-esp32c6-harness
```
