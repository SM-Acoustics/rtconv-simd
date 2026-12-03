/* SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) */
/* SPDX-License-Identifier: MPL-2.0 */

/* Input to scripts/regen-esp-dsp-bindings.sh (bindgen-cli). */
#include "dsps_fft2r.h"
#include "dsps_fft4r.h"
#include "dsps_dotprod.h"

void rtconv_esp_dsp_ansi_mark_initialized(void);
