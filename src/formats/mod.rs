// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Optional adapters from FIR **file formats** to coefficients (WAV, raw float/PCM, text).
//!
//! The engines never see these types: they take coefficient slices or an index closure. This
//! layer exists for applications that load filters from files, and is used only by
//! [`crate::auto`] (`AutoConvolver::from_bytes`).

pub mod artifact;
pub(crate) mod numconv;
