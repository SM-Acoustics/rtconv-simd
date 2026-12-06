// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! RIFF/WAVE container parser for [`Fir`].

use super::{Container, Fir, FirError, Payload, SampleEncoding};

const KSDATAFORMAT_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[inline]
fn le_u16(b: &[u8], at: usize) -> Result<u16, FirError> {
    match b.get(at..at + 2) {
        Some(s) => Ok(u16::from_le_bytes([s[0], s[1]])),
        None => Err(FirError::Truncated),
    }
}

#[inline]
fn le_u32(b: &[u8], at: usize) -> Result<u32, FirError> {
    match b.get(at..at + 4) {
        Some(s) => Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]])),
        None => Err(FirError::Truncated),
    }
}

impl<'a> Fir<'a> {
    /// Parses a RIFF/WAVE file (`WAVE_FORMAT_PCM`, `WAVE_FORMAT_IEEE_FLOAT`, or
    /// `WAVE_FORMAT_EXTENSIBLE` with the PCM / IEEE_FLOAT `SubFormat` GUIDs).
    pub fn parse_wav(bytes: &'a [u8]) -> Result<Self, FirError> {
        if bytes.len() < 12 {
            return Err(FirError::Truncated);
        }
        if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(FirError::MalformedWav);
        }
        // Chunk walk. A RIFF size larger than the slice is tolerated (streamed writers).
        let riff_end = (le_u32(bytes, 4)? as usize)
            .saturating_add(8)
            .min(bytes.len());
        let mut pos = 12usize;
        let mut fmt: Option<(u16, u16, u32, u16, u16)> = None;
        let mut data: Option<&'a [u8]> = None;
        let mut data_size_declared = true;
        while pos + 8 <= riff_end {
            let id = &bytes[pos..pos + 4];
            let size = le_u32(bytes, pos + 4)? as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(size).min(riff_end);
            let body = &bytes[body_start..body_end];
            if id == b"fmt " {
                if body.len() < 16 {
                    return Err(FirError::Truncated);
                }
                let mut tag = le_u16(body, 0)?;
                let channels = le_u16(body, 2)?;
                let rate = le_u32(body, 4)?;
                let align = le_u16(body, 12)?;
                let bits = le_u16(body, 14)?;
                if tag == 0xFFFE {
                    if body.len() < 40 {
                        return Err(FirError::Truncated);
                    }
                    let sub = le_u16(body, 24)?;
                    if body[26..40] != KSDATAFORMAT_TAIL {
                        return Err(FirError::UnsupportedWavFormat {
                            format_tag: 0xFFFE,
                            bits_per_sample: bits,
                        });
                    }
                    tag = sub;
                }
                fmt = Some((tag, channels, rate, align, bits));
            } else if id == b"data" {
                data_size_declared = size != u32::MAX as usize;
                if data_size_declared && body.len() < size {
                    return Err(FirError::Truncated);
                }
                data = Some(body);
            }
            pos = body_start.saturating_add(size).saturating_add(size & 1);
        }

        let (tag, channels, rate, align, bits) = fmt.ok_or(FirError::MalformedWav)?;
        let data = data.ok_or(FirError::MalformedWav)?;
        let encoding = match (tag, bits) {
            (1, 8) => SampleEncoding::PcmU8,
            (1, 16) => SampleEncoding::PcmI16,
            (1, 24) => SampleEncoding::PcmI24,
            (1, 32) => SampleEncoding::PcmI32,
            (3, 32) => SampleEncoding::F32,
            (3, 64) => SampleEncoding::F64,
            _ => {
                return Err(FirError::UnsupportedWavFormat {
                    format_tag: tag,
                    bits_per_sample: bits,
                });
            }
        };
        let channels = channels as usize;
        if channels == 0 || align as usize != channels * encoding.bytes() {
            return Err(FirError::MalformedWav);
        }
        if data_size_declared && !data.len().is_multiple_of(align as usize) {
            return Err(FirError::MalformedWav);
        }
        let frames = data.len() / align as usize;
        if frames == 0 {
            return Err(FirError::Empty);
        }
        Ok(Self {
            payload: Payload::Binary(&data[..frames * align as usize], encoding),
            container: Container::Wav,
            channels,
            frames,
            sample_rate: Some(rate),
        })
    }
}
