// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Numeric text (`.txt` / `.csv`) parser for [`Fir`].

use super::{Container, Fir, FirError, Payload};
use crate::formats::numconv::Decimal;

#[inline]
pub(super) fn is_data_line(line: &str) -> bool {
    match line.trim_start().as_bytes().first() {
        Some(c) => c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.'),
        None => false,
    }
}

/// Splits a text line into numeric tokens.
///
/// Columns are separated by whitespace, `;`, or tabs. A `,` separates columns when the line
/// also contains `.` (CSV with decimal points); otherwise it is read as a decimal comma.
#[inline]
pub(super) fn for_each_token<'t, F: FnMut(&'t str) -> bool>(line: &'t str, mut f: F) {
    let comma_is_sep = line.contains('.');
    for tok in line.split(|c: char| c.is_whitespace() || c == ';' || (comma_is_sep && c == ',')) {
        if tok.is_empty() {
            continue;
        }
        if !f(tok) {
            return;
        }
    }
}

pub(super) fn looks_like_text(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|&b| b == b'\n' || b == b'\r' || b == b'\t' || (0x20..0x7F).contains(&b))
        && bytes.iter().any(|b| b.is_ascii_digit())
}

impl<'a> Fir<'a> {
    /// Parses numeric text: one frame per line, columns are channels. Lines that do not start
    /// with a digit, sign, or `.` (headers, `#`/`*`/`%` comments) are skipped.
    pub fn parse_text(text: &'a str) -> Result<Self, FirError> {
        let mut channels = 0usize;
        let mut frames = 0usize;
        for (idx, line) in text.lines().enumerate() {
            if !is_data_line(line) {
                continue;
            }
            let mut cols = 0usize;
            let mut ok = true;
            for_each_token(line, |tok| {
                if Decimal::parse(tok.as_bytes()).is_some() {
                    cols += 1;
                    true
                } else {
                    ok = false;
                    false
                }
            });
            if !ok || cols == 0 || (channels != 0 && cols != channels) {
                return Err(FirError::InvalidText { line: idx + 1 });
            }
            channels = cols;
            frames += 1;
        }
        if frames == 0 {
            return Err(FirError::Empty);
        }
        Ok(Self {
            payload: Payload::Text(text),
            container: Container::Text,
            channels,
            frames,
            sample_rate: None,
        })
    }
}
