/* SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) */
/* SPDX-License-Identifier: MPL-2.0 */

#ifndef RTCONV_ESP_DSP_SHIM_SDKCONFIG_H
#define RTCONV_ESP_DSP_SHIM_SDKCONFIG_H

#define CONFIG_DSP_MAX_FFT_SIZE 16384

#ifdef RTCONV_ESP_DSP_PIE
#define CONFIG_IDF_TARGET_ESP32P4 1
#define CONFIG_DSP_OPTIMIZED 1
#endif

#endif
