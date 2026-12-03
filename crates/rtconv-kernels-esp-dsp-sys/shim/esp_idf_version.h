/* SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) */
/* SPDX-License-Identifier: MPL-2.0 */

#ifndef RTCONV_ESP_DSP_SHIM_ESP_IDF_VERSION_H
#define RTCONV_ESP_DSP_SHIM_ESP_IDF_VERSION_H

#define ESP_IDF_VERSION_VAL(major, minor, patch) (((major) << 16) | ((minor) << 8) | (patch))
#define ESP_IDF_VERSION ESP_IDF_VERSION_VAL(6, 1, 0)

#endif
