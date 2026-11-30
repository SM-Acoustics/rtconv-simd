// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Structured, deterministic fuzzing of the artifact parsers (adversarial review, protocol item
//! P0: "overflow, truncated files, inconsistent metadata and extreme values").
//!
//! No engine is involved. For three seed files (WAV, raw, text) every truncation length and every
//! single-byte mutation of the header region is parsed, then a stream of random byte strings and
//! random numeric text. The properties, in debug builds too (where integer overflow panics):
//! nothing panics; an accepted file is consistent (`frames > 0`, `channels > 0`, the bytes it
//! claims fit in the input) and decodes without panicking into every supported format.

use rtconv_simd::artifact::{ArtifactError, FirArtifact, SampleEncoding};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn wav(
    tag: u16,
    bits: u16,
    channels: u16,
    frames: usize,
    payload: impl FnMut(usize) -> u8,
) -> Vec<u8> {
    let align = channels * bits / 8;
    let data_len = frames * align as usize;
    let mut v = Vec::new();
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&tag.to_le_bytes());
    v.extend_from_slice(&channels.to_le_bytes());
    v.extend_from_slice(&48_000u32.to_le_bytes());
    v.extend_from_slice(&(48_000 * align as u32).to_le_bytes());
    v.extend_from_slice(&align.to_le_bytes());
    v.extend_from_slice(&bits.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&(data_len as u32).to_le_bytes());
    v.extend((0..data_len).map(payload));
    v
}

/// If the parser accepts `bytes`, the artifact must be consistent and fully decodable.
fn check(bytes: &[u8]) {
    let Ok(art) = FirArtifact::parse(bytes) else {
        return;
    };
    assert!(art.channels() > 0, "accepted a file with no channels");
    assert!(art.frames() > 0, "accepted a file with no frames");
    if let Some(enc) = art.encoding() {
        let claimed = art
            .frames()
            .checked_mul(art.channels())
            .and_then(|v| v.checked_mul(enc.bytes()))
            .expect("claimed size overflows");
        assert!(
            claimed <= bytes.len(),
            "claims {claimed} bytes of a {}-byte input",
            bytes.len()
        );
    }
    // Decoding must not panic for any channel the artifact claims, nor for one past it. Only the
    // first few channels are decoded so that an absurd channel count cannot make this loop long.
    let mut f32s = vec![0.0f32; art.frames()];
    let mut q15 = vec![0i16; art.frames()];
    let mut q31 = vec![0i32; art.frames()];
    for ch in (0..art.channels().min(4)).chain([art.channels()]) {
        let _ = art.decode_f32(ch, &mut f32s);
        let _ = art.decode_q15(ch, 0, &mut q15);
        let _ = art.decode_q31(ch, 0, &mut q31);
    }
}

fn seeds() -> Vec<Vec<u8>> {
    let mut rng = Rng(0x5EED_5EED);
    let mut noise = |_: usize| rng.next() as u8;
    vec![
        wav(3, 32, 1, 40, &mut noise),
        wav(1, 16, 2, 40, |i| (i * 7) as u8),
        wav(1, 24, 1, 33, |i| (i * 13) as u8),
        wav(1, 8, 1, 50, |i| (i * 3) as u8),
        wav(3, 64, 1, 20, |i| (i * 5) as u8),
    ]
}

#[test]
fn every_truncation_of_a_valid_wav_is_handled() {
    for seed in seeds() {
        for len in 0..=seed.len() {
            let cut = &seed[..len];
            check(cut);
            // A truncated WAV must not be accepted with more data than the input holds, and a
            // file cut inside the data chunk is refused (not turned into a shorter filter).
            if len < seed.len() && len >= 44 {
                assert!(
                    FirArtifact::parse_wav(cut).is_err(),
                    "a WAV cut at {len} of {} bytes was accepted",
                    seed.len()
                );
            }
        }
        assert!(FirArtifact::parse(&seed).is_ok());
    }
}

#[test]
fn every_single_byte_mutation_of_the_wav_header_is_handled() {
    for seed in seeds() {
        for pos in 0..seed.len().min(64) {
            for value in [0x00u8, 0x01, 0x02, 0x07, 0x7F, 0x80, 0xFE, 0xFF] {
                let mut m = seed.clone();
                m[pos] = value;
                check(&m);
            }
        }
        // Whole 32-bit size fields set to extreme values: RIFF size, fmt size, data size.
        for field in [4usize, 16, 40] {
            for value in [
                0u32,
                1,
                15,
                16,
                36,
                0x7FFF_FFFF,
                0x8000_0000,
                0xFFFF_FFFE,
                0xFFFF_FFFF,
            ] {
                let mut m = seed.clone();
                m[field..field + 4].copy_from_slice(&value.to_le_bytes());
                check(&m);
            }
        }
        // Channel count and block alignment extremes.
        for value in [0u16, 1, 2, 255, 256, 0x7FFF, 0x8000, 0xFFFF] {
            let mut m = seed.clone();
            m[22..24].copy_from_slice(&value.to_le_bytes());
            check(&m);
            let mut m = seed.clone();
            m[32..34].copy_from_slice(&value.to_le_bytes());
            check(&m);
        }
    }
}

#[test]
fn random_bytes_and_random_numeric_text_are_handled() {
    let mut rng = Rng(0xFA57_F00D);
    for _ in 0..4000 {
        let len = rng.below(400);
        let bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        check(&bytes);
        // Random bytes with a RIFF/WAVE preamble, so the WAV path is exercised.
        let mut riff = b"RIFF\x24\x00\x00\x00WAVE".to_vec();
        riff.extend_from_slice(&bytes);
        check(&riff);
    }
    let alphabet = b"0123456789.eE+-\n #,\t\r";
    for _ in 0..4000 {
        let len = rng.below(300);
        let text: Vec<u8> = (0..len)
            .map(|_| alphabet[rng.below(alphabet.len())])
            .collect();
        check(&text);
        if let Ok(s) = core::str::from_utf8(&text) {
            let _ = FirArtifact::parse_text(s).map(|a| {
                let mut o = vec![0.0f32; a.frames()];
                let _ = a.decode_f32(0, &mut o);
            });
        }
    }
}

#[test]
fn raw_layouts_with_hostile_frame_sizes_never_wrap() {
    let bytes = vec![0u8; 96];
    let mut rng = Rng(0xC0FF_EE11);
    for _ in 0..5000 {
        let channels = match rng.below(4) {
            0 => rng.below(10),
            1 => usize::MAX - rng.below(100),
            2 => (usize::MAX >> rng.below(63)) ^ rng.below(1000),
            _ => rng.next() as usize,
        };
        for enc in [
            SampleEncoding::PcmU8,
            SampleEncoding::PcmI16,
            SampleEncoding::PcmI24,
            SampleEncoding::PcmI32,
            SampleEncoding::F32,
            SampleEncoding::F64,
        ] {
            match FirArtifact::parse_raw(&bytes, enc, channels) {
                Ok(art) => {
                    assert_eq!(art.channels(), channels);
                    let claimed = art
                        .frames()
                        .checked_mul(channels)
                        .and_then(|v| v.checked_mul(enc.bytes()))
                        .expect("overflow in the accepted layout");
                    assert_eq!(claimed, bytes.len(), "{enc:?} {channels:#x}");
                }
                Err(
                    ArtifactError::InvalidChannelCount
                    | ArtifactError::MisalignedRaw { .. }
                    | ArtifactError::Empty,
                ) => {}
                Err(e) => panic!("{enc:?} {channels:#x}: unexpected {e:?}"),
            }
        }
    }
}
