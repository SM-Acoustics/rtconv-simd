/* SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) */
/* SPDX-License-Identifier: MPL-2.0 */

/*
 * Host ANSI-only helper (never compiled under `esp-dsp-pie`):
 * Unpatched `dsps_fft2r_fc32_ansi_` and `dsps_fft4r_fc32_ansi_` check the module's
 * `initialized` flag even when the caller supplies an explicit twiddle table. Marking the flags
 * directly lets host tests exercise the exact unpatched ANSI kernels with caller-supplied `.rodata`
 * tables and zero `malloc`.
 */
#include <stdint.h>

extern uint8_t dsps_fft2r_initialized;
extern uint8_t dsps_fft4r_initialized;

void rtconv_esp_dsp_ansi_mark_initialized(void)
{
    dsps_fft2r_initialized = 1;
    dsps_fft4r_initialized = 1;
}
