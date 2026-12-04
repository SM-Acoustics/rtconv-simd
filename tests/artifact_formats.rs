// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FIR artifact decoding: every WAV encoding (PCM 8/16/24/32, IEEE 32/64, EXTENSIBLE),
//! mono/stereo, raw `.bin` float auto-detection, explicit raw integers, text/CSV variants, and
//! negative cases. Fixtures are synthesized byte-for-byte from the RIFF specification.

use rtconv_simd::formats::artifact::{
    ArtifactError, Container, FirArtifact, RawFloatPolicy, SampleEncoding,
};

const PCM: u16 = 1;
const FLOAT: u16 = 3;

fn coeffs(len: usize, ch: usize) -> Vec<f64> {
    // Decaying, sign-alternating, channel-distinct taps within (-1, 1).
    (0..len)
        .map(|k| {
            let env = (-(k as f64) * 0.01).exp();
            let s = if k % 2 == 0 { 1.0 } else { -1.0 };
            s * env * (0.9 - 0.3 * ch as f64) * (0.5 + 0.5 * ((k as f64) * 0.37).cos())
        })
        .collect()
}

fn encode(v: f64, enc: SampleEncoding, out: &mut Vec<u8>) {
    match enc {
        SampleEncoding::PcmU8 => {
            out.push(((v * 128.0).round().clamp(-128.0, 127.0) as i32 + 128) as u8)
        }
        SampleEncoding::PcmI16 => out.extend_from_slice(
            &((v * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes(),
        ),
        SampleEncoding::PcmI24 => {
            let q = (v * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            out.extend_from_slice(&q.to_le_bytes()[..3]);
        }
        SampleEncoding::PcmI32 => out.extend_from_slice(
            &((v * 2_147_483_648.0)
                .round()
                .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32)
                .to_le_bytes(),
        ),
        SampleEncoding::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
        SampleEncoding::F64 => out.extend_from_slice(&v.to_le_bytes()),
    }
}

fn interleave(chans: &[Vec<f64>], enc: SampleEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    for f in 0..chans[0].len() {
        for c in chans {
            encode(c[f], enc, &mut out);
        }
    }
    out
}

fn tag_bits(enc: SampleEncoding) -> (u16, u16) {
    match enc {
        SampleEncoding::PcmU8 => (PCM, 8),
        SampleEncoding::PcmI16 => (PCM, 16),
        SampleEncoding::PcmI24 => (PCM, 24),
        SampleEncoding::PcmI32 => (PCM, 32),
        SampleEncoding::F32 => (FLOAT, 32),
        SampleEncoding::F64 => (FLOAT, 64),
    }
}

fn wav(chans: &[Vec<f64>], enc: SampleEncoding, extensible: bool, junk_chunk: bool) -> Vec<u8> {
    let (tag, bits) = tag_bits(enc);
    let nch = chans.len() as u16;
    let align = nch * bits / 8;
    let data = interleave(chans, enc);
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&(if extensible { 0xFFFEu16 } else { tag }).to_le_bytes());
    fmt.extend_from_slice(&nch.to_le_bytes());
    fmt.extend_from_slice(&48_000u32.to_le_bytes());
    fmt.extend_from_slice(&(48_000u32 * align as u32).to_le_bytes());
    fmt.extend_from_slice(&align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.extend_from_slice(&(if nch == 2 { 3u32 } else { 4u32 }).to_le_bytes());
        fmt.extend_from_slice(&tag.to_le_bytes());
        fmt.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
        ]);
    }
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(&fmt);
    if junk_chunk {
        // Odd-sized LIST chunk exercises the RIFF pad byte rule.
        body.extend_from_slice(b"LIST");
        body.extend_from_slice(&5u32.to_le_bytes());
        body.extend_from_slice(b"INFOx\0");
    }
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
    body.extend_from_slice(&data);
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn tolerance(enc: SampleEncoding) -> f64 {
    match enc {
        SampleEncoding::PcmU8 => 1.0 / 128.0,
        SampleEncoding::PcmI16 => 1.0 / 32768.0,
        SampleEncoding::PcmI24 => 1.0 / 8_388_608.0,
        SampleEncoding::PcmI32 | SampleEncoding::F32 => 1e-7,
        SampleEncoding::F64 => 1e-12,
    }
}

const ALL: [SampleEncoding; 6] = [
    SampleEncoding::PcmU8,
    SampleEncoding::PcmI16,
    SampleEncoding::PcmI24,
    SampleEncoding::PcmI32,
    SampleEncoding::F32,
    SampleEncoding::F64,
];

#[test]
fn wav_every_encoding_mono_and_stereo_plain_and_extensible() {
    for enc in ALL {
        for nch in [1usize, 2] {
            for extensible in [false, true] {
                let chans: Vec<Vec<f64>> = (0..nch).map(|c| coeffs(257, c)).collect();
                let bytes = wav(&chans, enc, extensible, true);
                let art = FirArtifact::parse(&bytes).unwrap();
                assert_eq!(art.container(), Container::Wav);
                assert_eq!(art.encoding(), Some(enc));
                assert_eq!(art.channels(), nch);
                assert_eq!(art.frames(), 257);
                assert_eq!(art.sample_rate(), Some(48_000));
                for (c, expected) in chans.iter().enumerate() {
                    let mut out = vec![0.0f32; 257];
                    assert_eq!(art.decode_f32(c, &mut out).unwrap(), 257);
                    for (k, (&e, &o)) in expected.iter().zip(&out).enumerate() {
                        assert!(
                            (e - o as f64).abs() <= tolerance(enc) * 1.01 + 1e-7,
                            "{enc:?} ch={c} ext={extensible} k={k}: {e} vs {o}"
                        );
                    }
                    let mut q = vec![0i16; 257];
                    assert_eq!(art.decode_q15(c, 0, &mut q).unwrap(), 0);
                    for (&e, &o) in expected.iter().zip(&q) {
                        let err = (e - o as f64 / 32768.0).abs();
                        assert!(
                            err <= tolerance(enc).max(0.5 / 32768.0) + 1e-9,
                            "{enc:?} q15 err {err}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn pcm_to_q15_is_integer_exact() {
    // i16 PCM must round-trip bit-exactly; i24/i32 must round to nearest.
    let taps: Vec<i16> = vec![i16::MIN, -1, 0, 1, 12345, i16::MAX];
    let mut data = Vec::new();
    for &t in &taps {
        data.extend_from_slice(&t.to_le_bytes());
    }
    let art = FirArtifact::parse_raw(&data, SampleEncoding::PcmI16, 1).unwrap();
    let mut q = [0i16; 6];
    art.decode_q15(0, 0, &mut q).unwrap();
    assert_eq!(&q[..], &taps[..]);

    // 24-bit: 0x000080 (=128/2^23) rounds to 1 LSB of Q15 (= 256/2^23); 0x00007F rounds to 0.
    let raw24 = [0x80, 0x00, 0x00, 0x7F, 0x00, 0x00, 0x80, 0xFF, 0xFF];
    let art = FirArtifact::parse_raw(&raw24, SampleEncoding::PcmI24, 1).unwrap();
    let mut q = [0i16; 3];
    art.decode_q15(0, 0, &mut q).unwrap();
    assert_eq!(q, [1, 0, -1]);
}

#[test]
fn raw_float_auto_detection_f32_and_f64() {
    let taps = coeffs(1024, 0);
    let f32_bytes = interleave(std::slice::from_ref(&taps), SampleEncoding::F32);
    let art = FirArtifact::parse(&f32_bytes).unwrap();
    assert_eq!(art.container(), Container::Raw);
    assert_eq!(art.encoding(), Some(SampleEncoding::F32));
    assert_eq!(art.frames(), 1024);

    let f64_bytes = interleave(std::slice::from_ref(&taps), SampleEncoding::F64);
    let art = FirArtifact::parse(&f64_bytes).unwrap();
    assert_eq!(art.encoding(), Some(SampleEncoding::F64));
    assert_eq!(art.frames(), 1024);
    let mut out = vec![0.0f32; 1024];
    art.decode_f32(0, &mut out).unwrap();
    assert!((out[10] as f64 - taps[10]).abs() < 1e-7);

    // Exact-valued f64 Dirac: low mantissa words are zero, so the bytes are also a valid f32
    // file. Detection refuses to guess (F02); the explicit encoding settles it.
    let mut dirac = vec![0.0f64; 64];
    dirac[3] = 1.0;
    let bytes = interleave(&[dirac], SampleEncoding::F64);
    assert_eq!(
        FirArtifact::parse(&bytes).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );
    let art = FirArtifact::parse_raw(&bytes, SampleEncoding::F64, 1).unwrap();
    assert_eq!(art.encoding(), Some(SampleEncoding::F64));
    assert_eq!(art.frames(), 64);

    // Random bytes are rejected instead of silently decoded as garbage.
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let junk: Vec<u8> = (0..4096)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8 | 0x80
        })
        .collect();
    assert_eq!(
        FirArtifact::parse(&junk).unwrap_err(),
        ArtifactError::UnrecognizedBinary
    );
}

#[test]
fn raw_explicit_stereo_and_misalignment() {
    let chans = vec![coeffs(33, 0), coeffs(33, 1)];
    let bytes = interleave(&chans, SampleEncoding::PcmI32);
    let art = FirArtifact::parse_raw(&bytes, SampleEncoding::PcmI32, 2).unwrap();
    assert_eq!((art.channels(), art.frames()), (2, 33));
    let mut right = vec![0.0f32; 33];
    art.decode_f32(1, &mut right).unwrap();
    assert!((right[5] as f64 - chans[1][5]).abs() < 1e-7);
    assert!(matches!(
        FirArtifact::parse_raw(&bytes[..bytes.len() - 1], SampleEncoding::PcmI32, 2),
        Err(ArtifactError::MisalignedRaw { .. })
    ));
    assert_eq!(
        FirArtifact::parse_raw(&bytes, SampleEncoding::F32, 0).unwrap_err(),
        ArtifactError::InvalidChannelCount
    );
}

#[test]
fn text_variants() {
    let cases: &[(&str, usize, usize, f32)] = &[
        ("0.5\n-0.25\n0.125\n", 1, 3, -0.25),
        (
            "# rePhase export\n* header\n0.5\r\n-0.25\r\n1e-3\r\n",
            1,
            3,
            -0.25,
        ),
        ("0.5,0.1\n-0.25,0.2\n", 2, 2, -0.25),
        ("0.5, 0.1\n-0.25, 0.2\n", 2, 2, -0.25),
        ("0,5;0,1\n-0,25;0,2\n", 2, 2, -0.25),
        ("0,5\t0,1\n-0,25\t0,2\n", 2, 2, -0.25),
        ("0,5\n-0,25\n", 1, 2, -0.25),
    ];
    for &(text, ch, frames, second) in cases {
        let art = FirArtifact::parse(text.as_bytes()).unwrap();
        assert_eq!(art.container(), Container::Text, "{text:?}");
        assert_eq!((art.channels(), art.frames()), (ch, frames), "{text:?}");
        let mut out = vec![0.0f32; frames];
        art.decode_f32(0, &mut out).unwrap();
        assert_eq!(out[1], second, "{text:?}");
    }
    assert_eq!(
        FirArtifact::parse(b"0.5\n0.1 0.2\n").unwrap_err(),
        ArtifactError::InvalidText { line: 2 }
    );
    assert_eq!(
        FirArtifact::parse(b"0.5\n0.1x\n").unwrap_err(),
        ArtifactError::InvalidText { line: 2 }
    );
}

#[test]
fn q15_headroom_for_gain_above_unity() {
    let taps = vec![0.1f64, 1.7, -0.4];
    let bytes = interleave(std::slice::from_ref(&taps), SampleEncoding::F32);
    let art = FirArtifact::parse_raw(&bytes, SampleEncoding::F32, 1).unwrap();
    let shift = art.q15_headroom_shift(0).unwrap();
    assert_eq!(shift, 1);
    let mut q = [0i16; 3];
    assert_eq!(art.decode_q15(0, shift, &mut q).unwrap(), 0);
    assert!(((q[1] as f64) / 32768.0 * 2.0 - 1.7).abs() < 1e-4);
    // Without headroom the 1.7 tap saturates and is reported.
    assert_eq!(art.decode_q15(0, 0, &mut q).unwrap(), 1);
}

#[test]
fn negative_cases() {
    assert_eq!(FirArtifact::parse(&[]).unwrap_err(), ArtifactError::Empty);
    let good = wav(&[coeffs(16, 0)], SampleEncoding::F32, false, false);
    // Truncated before the fmt chunk body.
    assert!(FirArtifact::parse_wav(&good[..20]).is_err());
    // Unsupported 12-bit PCM.
    let mut bad = good.clone();
    bad[34] = 12;
    assert!(matches!(
        FirArtifact::parse(&bad),
        Err(ArtifactError::UnsupportedWavFormat { .. })
    ));
    // NaN sample is reported with its frame index.
    let mut nan = Vec::new();
    for v in [0.5f32, f32::NAN, 0.25] {
        nan.extend_from_slice(&v.to_le_bytes());
    }
    let art = FirArtifact::parse_raw(&nan, SampleEncoding::F32, 1).unwrap();
    let mut out = [0.0f32; 3];
    assert_eq!(
        art.decode_f32(0, &mut out).unwrap_err(),
        ArtifactError::NonFiniteSample { frame: 1 }
    );
    let art = FirArtifact::parse(&good).unwrap();
    let mut small = [0.0f32; 4];
    assert!(matches!(
        art.decode_f32(0, &mut small),
        Err(ArtifactError::OutputTooSmall { .. })
    ));
    assert!(matches!(
        art.decode_f32(1, &mut [0.0f32; 16]),
        Err(ArtifactError::ChannelOutOfRange { .. })
    ));
}

/// Q1.31 decode of text with `f64` reference: `RNE(x * 2^(31 - shift))`, saturating.
fn q31_ref(x: f64, shift: u32) -> i32 {
    let r = (x * (2.0f64).powi(31 - shift as i32)).round_ties_even();
    r.clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

fn text_q31(text: &str, shift: u32) -> (Vec<i32>, usize) {
    let art = FirArtifact::parse(text.as_bytes()).unwrap();
    assert_eq!(art.container(), Container::Text);
    let mut q = vec![0i32; art.frames()];
    let sat = art.decode_q31(0, shift, &mut q).unwrap();
    (q, sat)
}

/// Text artifacts decode to Q1.31 with integer arithmetic only (no `str::parse::<f64>` on the
/// fixed-point path), correctly rounded to nearest even for any number of digits.
#[test]
fn text_to_q31_integer_decoder_matches_f64_reference() {
    // Decimal comma, exponent forms, signs: all exactly representable, so the f64 reference
    // (`str::parse` is correctly rounded) is exact.
    let (q, sat) = text_q31("0,5\n-0,25\n+1,25e-1\n-6.25E-2\n.5e-1\n5.\n-0\n", 0);
    let want = [0.5, -0.25, 0.125, -0.0625, 0.05, 5.0, 0.0];
    assert_eq!(sat, 1, "5.0 saturates");
    for (got, &x) in q.iter().zip(&want) {
        assert_eq!(*got, q31_ref(x, 0), "{x}");
    }

    // Extreme exponents: underflow to 0 below 2^-32 and saturation above 1.0.
    let (q, sat) = text_q31(
        "1e-400\n-1e-400\n2.3e-10\n1e400\n-1e400\n1e-999999999999\n",
        0,
    );
    assert_eq!(q, [0, 0, 0, i32::MAX, i32::MIN, 0]);
    assert_eq!(sat, 2);

    // Mantissas with 19 and more significant digits (f64 reference far from ties here).
    for tok in [
        "0.1234567890123456789",
        "-0.98765432109876543210987654321",
        "0.000000001234567890123456789012345678901234567890",
        "0.33333333333333333333333333333333333333333333333333333333333333",
    ] {
        let x: f64 = tok.parse().unwrap();
        let (q, _) = text_q31(&format!("{tok}\n"), 0);
        assert_eq!(q[0], q31_ref(x, 0), "{tok}");
    }

    // Exact ties (2q+1) * 2^-32 are representable in f64: the reference is exact.
    // 2^-32 -> 0 (even), 3 * 2^-32 -> 2 (even, 23 significant digits), 5 * 2^-32 -> 2.
    let ties = "2.3283064365386962890625e-10\n\
                6.9849193096160888671875e-10\n\
                1.16415321826934814453125e-9\n\
                -6.9849193096160888671875e-10\n";
    let (q, _) = text_q31(ties, 0);
    assert_eq!(q, [0, 2, 2, -2]);
    for (tok, got) in ties.lines().zip(&q) {
        let x: f64 = tok.trim().parse().unwrap();
        assert_eq!(*got, q31_ref(x, 0), "{tok}");
    }
    // One non-zero digit far past the tie breaks it upwards (ABNT NBR 5891:2014 §2.2).
    let (q, _) = text_q31("2.32830643653869628906250000000000000000000000001e-10\n", 0);
    assert_eq!(q, [1]);

    // Headroom shift: the exact decimal value decides the shift (1.7 needs s = 1).
    let art = FirArtifact::parse(b"0.1\n1.7\n-0.4\n").unwrap();
    assert_eq!(art.q15_headroom_shift(0).unwrap(), 1);
    let mut q = [0i32; 3];
    assert_eq!(art.decode_q31(0, 1, &mut q).unwrap(), 0);
    assert_eq!(q[1], q31_ref(1.7, 1));
    // Non-finite text is reported with its frame on the fixed-point path too.
    let art = FirArtifact::parse(b"0.5\n-inf\n").unwrap();
    assert_eq!(
        art.decode_q31(0, 0, &mut q).unwrap_err(),
        ArtifactError::NonFiniteSample { frame: 1 }
    );
    assert_eq!(
        art.q15_headroom_shift(0).unwrap_err(),
        ArtifactError::NonFiniteSample { frame: 1 }
    );
}

/// The Q1.15 text path rounds the exact decimal value once (no detour through f64).
#[test]
fn text_to_q15_rounds_ties_to_even() {
    // 0.5 LSB -> 0, 1.5 LSB -> 2, 2.5 LSB -> 2 (Q1.15 LSB = 2^-15).
    let art =
        FirArtifact::parse(b"0.0000152587890625\n0.0000457763671875\n7.62939453125e-5\n").unwrap();
    let mut q = [0i16; 3];
    assert_eq!(art.decode_q15(0, 0, &mut q).unwrap(), 0);
    assert_eq!(q, [0, 2, 2]);
}

// ---- adversarial review, findings F02 and F03 ------------------------------------------------

/// F03: the frame size of a raw layout is a checked product. A huge channel count used to
/// overflow `channels * bytes` (a panic in debug builds, a wrapped frame size in release builds
/// that could make a misaligned file look aligned).
#[test]
fn raw_with_an_absurd_channel_count_is_refused_not_wrapped() {
    let bytes = [0u8; 64];
    for channels in [usize::MAX, usize::MAX / 2 + 1, usize::MAX / 4 + 1, 1 << 62] {
        for enc in [
            SampleEncoding::PcmU8,
            SampleEncoding::PcmI16,
            SampleEncoding::PcmI24,
            SampleEncoding::PcmI32,
            SampleEncoding::F32,
            SampleEncoding::F64,
        ] {
            let r = FirArtifact::parse_raw(&bytes, enc, channels);
            assert!(
                matches!(
                    r,
                    Err(ArtifactError::MisalignedRaw { .. } | ArtifactError::InvalidChannelCount)
                ),
                "channels {channels:#x} {enc:?}: {r:?}"
            );
        }
    }
    // Wrap-around witnesses: a channel count whose product with the sample width wraps to
    // exactly the buffer length (64) made a 64-byte buffer look like an aligned file of
    // `channels` channels and one frame in release builds (and panicked in debug builds).
    for enc in [
        SampleEncoding::PcmU8,
        SampleEncoding::PcmI16,
        SampleEncoding::PcmI24,
        SampleEncoding::PcmI32,
        SampleEncoding::F32,
        SampleEncoding::F64,
    ] {
        let w = enc.bytes() as u128;
        if w == 1 {
            continue; // a one-byte sample cannot overflow the product
        }
        let wrap = 1u128 << usize::BITS;
        let channels = (1..=w)
            .map(|k| (k * wrap + bytes.len() as u128, w))
            .find(|(total, w)| total % w == 0 && total / w < wrap)
            .map(|(total, w)| (total / w) as usize)
            .unwrap();
        assert_eq!(channels.wrapping_mul(w as usize), bytes.len());
        let r = FirArtifact::parse_raw(&bytes, enc, channels);
        assert!(
            r.is_err(),
            "{enc:?} with {channels:#x} channels wrapped to the buffer length and was accepted"
        );
    }
}

/// F02: the same bytes are a valid `f32` file and a valid `f64` file. `[0.0f32, 1.0]` is the
/// `f64` `0.0078125`; an echo pattern with every even tap zero and odd taps of similar size is the same situation (a decaying half-band filter is not: its tiny taps make the f64 reading implausible). The
/// automatic detection must not pick one silently.
#[test]
fn raw_bytes_that_are_valid_as_f32_and_as_f64_are_reported_as_ambiguous() {
    // f32 [0.0, 1.0] == f64 [0.0078125]
    let mut f32_bytes = Vec::new();
    for v in [0.0f32, 1.0] {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let as_f64 = FirArtifact::parse_raw(&f32_bytes, SampleEncoding::F64, 1).unwrap();
    let mut one = [0.0f32; 1];
    as_f64.decode_f32(0, &mut one).unwrap();
    assert_eq!(one[0], 0.0078125, "the byte-level coincidence is real");
    assert_eq!(
        FirArtifact::parse(&f32_bytes).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );

    // An f32 echo pattern: odd taps in [0.5, 1) (0.99^k), even taps zero.
    let taps: Vec<f32> = (0..64)
        .map(|k| if k % 2 == 1 { 0.99f32.powi(k) } else { 0.0 })
        .collect();
    let mut hb = Vec::new();
    for v in &taps {
        hb.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(
        FirArtifact::parse(&hb).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );
    // The explicit entry point settles it, and gives all 64 taps.
    let art = FirArtifact::parse_raw(&hb, SampleEncoding::F32, 1).unwrap();
    assert_eq!(art.frames(), 64);

    // Exact-valued f64 data is the mirror image: ambiguous, resolved by the explicit encoding.
    let mut dirac = vec![0.0f64; 64];
    dirac[3] = 1.0;
    let bytes = interleave(&[dirac], SampleEncoding::F64);
    assert_eq!(
        FirArtifact::parse(&bytes).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );
    assert_eq!(
        FirArtifact::parse_raw(&bytes, SampleEncoding::F64, 1)
            .unwrap()
            .frames(),
        64
    );
    // All-zero bytes carry no evidence of either encoding or of the length.
    assert_eq!(
        FirArtifact::parse(&[0u8; 64]).unwrap_err(),
        ArtifactError::UnrecognizedBinary
    );
}

/// A WAV whose `data` chunk declares more bytes than the file holds is a cut-off file: it must
/// not become a shorter filter without a word. Only the streamed-writer size `0xFFFF_FFFF` is
/// accepted, as before.
#[test]
fn a_wav_cut_inside_the_data_chunk_is_refused() {
    let good = wav(&[coeffs(64, 0)], SampleEncoding::F32, false, false);
    assert_eq!(FirArtifact::parse(&good).unwrap().frames(), 64);
    // Cut in the middle of the data chunk, header sizes left as written.
    let cut = &good[..good.len() - 40];
    assert_eq!(
        FirArtifact::parse_wav(cut).unwrap_err(),
        ArtifactError::Truncated
    );
    // Cut inside a frame.
    let cut = &good[..good.len() - 1];
    assert!(FirArtifact::parse_wav(cut).is_err());
    // Streamed writer: RIFF and data sizes are 0xFFFFFFFF, the file just ends.
    let mut streamed = good.clone();
    streamed[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let data_at = streamed.windows(4).position(|w| w == b"data").unwrap();
    streamed[data_at + 4..data_at + 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(FirArtifact::parse(&streamed).unwrap().frames(), 64);
}

/// Adversarial review R2 (finding F10): `00 00 00 3F 00 00 00 3F` is plausible both as
/// `f32 = [0.5, 0.5]` and as `f64 = [3.0517585287270776e-5]` (90.31 dB DC difference) without
/// having zero low 32-bit words. `parse()` / `parse_raw_float_auto()` / `Strict` must refuse it
/// as `ArtifactError::AmbiguousRaw`, while `PreferF32` / `PreferF64` resolve ties explicitly.
#[test]
fn raw_float_ambiguous_without_zero_low_words_is_refused() {
    let witness: [u8; 8] = [0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x3F];
    assert_eq!(
        FirArtifact::parse(&witness).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );
    assert_eq!(
        FirArtifact::parse_raw_float_auto(&witness).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );
    assert_eq!(
        FirArtifact::parse_raw_float_with_policy(&witness, RawFloatPolicy::Strict).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );

    // Explicit tie-breaking policies decode the witness to the exact chosen representation.
    let as_f32 =
        FirArtifact::parse_raw_float_with_policy(&witness, RawFloatPolicy::PreferF32).unwrap();
    assert_eq!(as_f32.encoding(), Some(SampleEncoding::F32));
    assert_eq!(as_f32.frames(), 2);
    let mut out32 = [0.0f32; 2];
    as_f32.decode_f32(0, &mut out32).unwrap();
    assert_eq!(out32, [0.5, 0.5]);

    let as_f64 =
        FirArtifact::parse_raw_float_with_policy(&witness, RawFloatPolicy::PreferF64).unwrap();
    assert_eq!(as_f64.encoding(), Some(SampleEncoding::F64));
    assert_eq!(as_f64.frames(), 1);
    let mut out64 = [0.0f32; 1];
    as_f64.decode_f32(0, &mut out64).unwrap();
    let expected_f64 = f64::from_le_bytes(witness);
    assert!((out64[0] as f64 - expected_f64).abs() < 1e-11);

    // F02 witness ([0.0f32, 1.0f32] == f64 0.0078125): Strict refuses, Prefer* resolves.
    let mut f02_bytes = Vec::new();
    for v in [0.0f32, 1.0] {
        f02_bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(
        FirArtifact::parse_raw_float_with_policy(&f02_bytes, RawFloatPolicy::Strict).unwrap_err(),
        ArtifactError::AmbiguousRaw
    );
    assert_eq!(
        FirArtifact::parse_raw_float_with_policy(&f02_bytes, RawFloatPolicy::PreferF32)
            .unwrap()
            .encoding(),
        Some(SampleEncoding::F32)
    );
    assert_eq!(
        FirArtifact::parse_raw_float_with_policy(&f02_bytes, RawFloatPolicy::PreferF64)
            .unwrap()
            .encoding(),
        Some(SampleEncoding::F64)
    );

    // Unambiguous long real filters keep their true encoding under every policy.
    let long_taps = coeffs(1024, 0);
    let long_f32 = interleave(std::slice::from_ref(&long_taps), SampleEncoding::F32);
    let long_f64 = interleave(std::slice::from_ref(&long_taps), SampleEncoding::F64);
    for policy in [
        RawFloatPolicy::Strict,
        RawFloatPolicy::PreferF32,
        RawFloatPolicy::PreferF64,
    ] {
        let a32 = FirArtifact::parse_raw_float_with_policy(&long_f32, policy).unwrap();
        assert_eq!(a32.encoding(), Some(SampleEncoding::F32));
        assert_eq!(a32.frames(), 1024);
        let a64 = FirArtifact::parse_raw_float_with_policy(&long_f64, policy).unwrap();
        assert_eq!(a64.encoding(), Some(SampleEncoding::F64));
        assert_eq!(a64.frames(), 1024);
    }

    // All-zeros, subnormals, truncated lengths, and NaN/Inf are refused under every policy.
    let mut sub_f32 = Vec::new();
    for _ in 0..8 {
        sub_f32.extend_from_slice(&(f32::MIN_POSITIVE / 2.0).to_le_bytes());
    }
    let mut sub_f64 = Vec::new();
    for _ in 0..8 {
        sub_f64.extend_from_slice(&(f64::MIN_POSITIVE / 2.0).to_le_bytes());
    }
    let mut nan_inf_f32 = Vec::new();
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5] {
        nan_inf_f32.extend_from_slice(&v.to_le_bytes());
    }
    let mut nan_inf_f64 = Vec::new();
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5] {
        nan_inf_f64.extend_from_slice(&v.to_le_bytes());
    }
    for bad in [
        &[][..],
        &[0x3F][..],
        &[0x00, 0x3F][..],
        &[0x00, 0x00, 0x3F][..],
        &[0x00, 0x00, 0x00, 0x3F, 0x00][..],
        &[0x00; 8][..],
        &[0x00; 64][..],
        &sub_f32[..],
        &sub_f64[..],
        &nan_inf_f32[..],
        &nan_inf_f64[..],
    ] {
        for policy in [
            RawFloatPolicy::Strict,
            RawFloatPolicy::PreferF32,
            RawFloatPolicy::PreferF64,
        ] {
            assert_eq!(
                FirArtifact::parse_raw_float_with_policy(bad, policy).unwrap_err(),
                ArtifactError::UnrecognizedBinary,
                "bad len={} policy={policy:?}",
                bad.len()
            );
        }
    }

    // Structured deterministic fuzzing: policy consistency and panic freedom across 256 buffers.
    let mut seed = 0xF10_A11B_C0DEu64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..256usize {
        let mut buf = Vec::new();
        match case % 4 {
            0 => {
                // Short random f32 taps (frequent ambiguity zone).
                let n = 2 + (next() as usize % 16);
                for _ in 0..n {
                    let v = ((next() >> 40) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            1 => {
                // Random f64 taps.
                let n = 1 + (next() as usize % 16);
                for _ in 0..n {
                    let v = ((next() >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            2 => {
                // Raw byte perturbations including 0, 0x3F, 0x7F, 0xFF.
                let n = (next() as usize % 40) + 1;
                for _ in 0..n {
                    buf.push((next() & 0xFF) as u8);
                }
            }
            _ => {
                // Mixed finite + occasional subnormal / zero / extreme exponent words.
                let n = 2 * (1 + (next() as usize % 8));
                for _ in 0..n {
                    let w: u32 = match next() % 5 {
                        0 => 0,
                        1 => 0x3F00_0000,
                        2 => 0x0000_0001,
                        3 => 0x7F80_0000,
                        _ => (next() & 0xFFFF_FFFF) as u32,
                    };
                    buf.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        let s = FirArtifact::parse_raw_float_with_policy(&buf, RawFloatPolicy::Strict);
        let p32 = FirArtifact::parse_raw_float_with_policy(&buf, RawFloatPolicy::PreferF32);
        let p64 = FirArtifact::parse_raw_float_with_policy(&buf, RawFloatPolicy::PreferF64);
        match s {
            Ok(art) => {
                assert_eq!(p32.unwrap().encoding(), art.encoding());
                assert_eq!(p64.unwrap().encoding(), art.encoding());
            }
            Err(ArtifactError::AmbiguousRaw) => {
                assert_eq!(p32.unwrap().encoding(), Some(SampleEncoding::F32));
                assert_eq!(p64.unwrap().encoding(), Some(SampleEncoding::F64));
            }
            Err(ArtifactError::UnrecognizedBinary) => {
                assert_eq!(p32.unwrap_err(), ArtifactError::UnrecognizedBinary);
                assert_eq!(p64.unwrap_err(), ArtifactError::UnrecognizedBinary);
            }
            Err(other) => panic!("unexpected error {other:?}"),
        }
    }
}
