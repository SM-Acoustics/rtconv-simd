// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-configuration stereo convolution from FIR artifacts (WAV and raw binary).
//!
//! Demonstrates `FirArtifact::parse`, `FirArtifact::parse_raw_float_with_policy` with
//! `RawFloatPolicy::Strict`, `AutoHints` (callback length + stream sample-rate guard), and
//! `AutoStereoConvolver::from_artifact_with`.
//!
//! Run with: `cargo run --release --example auto_from_artifact`

#[cfg(feature = "auto")]
fn main() {
    use rtconv_simd::HAS_HARDWARE_FPU;
    use rtconv_simd::auto::{
        AutoHints, AutoObjective, AutoStereoConvolver, NativeElem, stereo_workspace_len_with,
    };
    use rtconv_simd::formats::artifact::{FirArtifact, RawFloatPolicy};

    const TAPS: usize = 2048;

    // 1. Strict raw-float parsing refuses ambiguous bytes unless a single encoding is valid.
    let raw_f32_bytes: Vec<u8> = [0.5f32, 0.25, -0.125, 0.0625]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let raw = FirArtifact::parse_raw_float_with_policy(&raw_f32_bytes, RawFloatPolicy::Strict);
    println!(
        "strict raw parse ({} B): {}",
        raw_f32_bytes.len(),
        match raw {
            Ok(a) => format!("{:?} ({} taps)", a.encoding(), a.frames()),
            Err(e) => format!("explicitly refused ({e})"),
        }
    );

    // 2. Synthesize a stereo 24-bit PCM WAV FIR (stand-in for `include_bytes!("filter.wav")`).
    let mut data = Vec::with_capacity(TAPS * 6);
    for k in 0..TAPS {
        let d = (k as f64 - (TAPS / 2) as f64).abs();
        let left = if k == TAPS / 2 {
            0.8
        } else {
            0.02 * (-d / 200.0).exp() * (k as f64 * 0.37).sin()
        };
        let right = 0.5 * left;
        for v in [left, right] {
            let q = (v * 8_388_608.0).round() as i32;
            data.extend_from_slice(&q.to_le_bytes()[..3]);
        }
    }
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
    wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 6).to_le_bytes());
    wav.extend_from_slice(&6u16.to_le_bytes());
    wav.extend_from_slice(&24u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);

    let artifact = FirArtifact::parse(&wav).expect("valid WAV");
    let hints = AutoHints::DEFAULT
        .with_callback_len(64)
        .with_stream_rate(48_000)
        .with_objective(AutoObjective::WorstCallback);

    // On an MCU this would be a static `AutoWorkspace<{ stereo_workspace_len_with(TAPS, &hints) }>`.
    let mut workspace: Vec<NativeElem> =
        vec![Default::default(); stereo_workspace_len_with(TAPS, &hints)];
    let workspace_bytes = core::mem::size_of_val(workspace.as_slice());
    let mut stereo = AutoStereoConvolver::from_artifact_with(&artifact, &mut workspace, &hints)
        .expect("prepare");

    println!(
        "artifact: {:?} {:?}, {} ch x {} taps @ {:?} Hz",
        artifact.container(),
        artifact.encoding(),
        artifact.channels(),
        artifact.frames(),
        artifact.sample_rate()
    );
    println!(
        "hardware FPU: {HAS_HARDWARE_FPU}; selected: {:?}; workspace: {} B",
        stereo.left().info(),
        workspace_bytes
    );

    // Stream interleaved 16-bit frames (typical I2S DMA buffer layout).
    let mut frames = vec![0i16; 2 * 64];
    frames[0] = 16384;
    frames[1] = 16384;
    for _ in 0..(TAPS / 64 + 1) {
        stereo
            .process_interleaved_i16(&mut frames)
            .expect("process");
        frames.fill(0);
    }
    println!(
        "streamed {} taps with 0 latency, saturations L/R = {}/{}",
        TAPS,
        stereo.left().saturation_count(),
        stereo.right().saturation_count()
    );
}

#[cfg(not(feature = "auto"))]
fn main() {
    println!("Enable the `auto` feature (default) to run this example.");
}
