// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! CPU cycle counter of the ESP32-C6 HP core: the Espressif machine performance counter.
//!
//! CSR `mpccr` (0x7E2) counts the event selected by `mpcer` (0x7E0, bit 0 = cycles) while
//! `mpcmr` (0x7E1, bit 0) is set. `esp-hal` itself reads 0x7E2 on every Espressif RISC-V core
//! with `soc_cpu_has_csr_pc` (`esp-hal/src/rng/ll.rs`). The standard `mcycle` CSR is not used:
//! its presence on this core is unverified and an absent CSR traps. The counter is 32 bits
//! wide (wraps every 26.8 s at 160 MHz): only use differences of nearby reads.

/// Current value of the cycle counter.
#[inline(always)]
pub fn now() -> u32 {
    let c: u32;
    // SAFETY: reads a read-only performance counter CSR (0x7E2, present on this core, see the
    // module docs); no memory access, no side effect.
    unsafe { core::arch::asm!("csrr {0}, 0x7e2", out(reg) c, options(nomem, nostack)) };
    c
}

/// Makes sure the counter counts CPU cycles; returns `false` if it still does not advance.
///
/// Two back-to-back reads differ when the counter runs. Only when they do not, `mpcer` and
/// `mpcmr` are written (cycle event, counting on), so a counter left running by the
/// bootloader is not disturbed.
pub fn ensure_running() -> bool {
    if now() != now() {
        return true;
    }
    // SAFETY: writes the Espressif performance-counter control CSRs 0x7E0 / 0x7E1 (present
    // on this core: they sit next to `mpccr`); they only select and start the counter and
    // affect no memory.
    unsafe { core::arch::asm!("csrwi 0x7e0, 1", "csrwi 0x7e1, 1", options(nomem, nostack)) };
    now() != now()
}
