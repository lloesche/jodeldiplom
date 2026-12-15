//! The GPU separator against the authors' PyTorch reference
//! (`rhythm/tests/fixtures/stems.txt`); skipped (with a note) where there
//! is no usable GPU.

use std::f64::consts::PI;
use std::time::Instant;

use jodel_gpu::GpuSeparator;
use jodel_rhythm::stems::{self, Separator, BAND_BINS, CHUNK, FRAME, RATE, STEMS};

/// `seconds` of stereo: bass, a tone each side, kicks every half second.
fn clip(seconds: f64) -> (Vec<f32>, Vec<f32>) {
    let n = (seconds * f64::from(RATE)) as usize;
    let sr = f64::from(RATE);
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / sr;
        let k = t % 0.5;
        let kick = 0.6 * (2.0 * PI * 60.0 * k).sin() * (-k / 0.08).exp();
        let bass = 0.3 * (2.0 * PI * 110.0 * t).sin();
        left.push((bass + kick + 0.2 * (2.0 * PI * 440.0 * t).sin()) as f32);
        right.push((bass + kick + 0.2 * (2.0 * PI * 554.37 * t).sin()) as f32);
    }
    (left, right)
}

/// The clip of the PyTorch reference run (`rhythm/tests/fixtures/stems.txt`):
/// 3 s of bass, a tone on each side, kicks every half second and hi-hat noise
/// between them.
fn reference_clip() -> (Vec<f32>, Vec<f32>) {
    let n = 3 * RATE as usize;
    let sr = f64::from(RATE);
    let mut seed: u64 = 0x1234_5678;
    let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        seed = (seed * 1_664_525 + 1_013_904_223) % (1 << 32);
        let noise = (seed >> 8) as f64 / (1u64 << 24) as f64 - 0.5;
        let t = i as f64 / sr;
        let kick_t = t % 0.5;
        let kick = 0.6 * (2.0 * PI * 60.0 * kick_t).sin() * (-kick_t / 0.08).exp();
        let hat_t = (t - 0.25).rem_euclid(0.5);
        let hat = if t >= 0.25 {
            0.4 * noise * (-hat_t / 0.02).exp()
        } else {
            0.0
        };
        let bass = 0.3 * (2.0 * PI * 110.0 * t).sin();
        left.push((bass + kick + hat + 0.2 * (2.0 * PI * 440.0 * t).sin()) as f32);
        right.push((bass + kick + hat + 0.2 * (2.0 * PI * 554.37 * t + 0.5).sin()) as f32);
    }
    (left, right)
}

/// Each stem's masked magnitude summed per frame and per band, as in
/// `rhythm/tests/fixtures/stems.txt`.
fn summary(frames: usize, packed: &[f32], masks: &[f32]) -> Vec<(Vec<f64>, Vec<f64>)> {
    let bins = FRAME / 4;
    (0..STEMS)
        .map(|s| {
            let mask = &masks[s * frames * FRAME..][..frames * FRAME];
            let mut per_frame = vec![0.0f64; frames];
            let mut per_bin = vec![0.0f64; bins];
            for (t, frame_sum) in per_frame.iter_mut().enumerate() {
                for (f, bin_sum) in per_bin.iter_mut().enumerate() {
                    for c in 0..2 {
                        let at = t * FRAME + (f * 2 + c) * 2;
                        let (xr, xi) = (f64::from(packed[at]), f64::from(packed[at + 1]));
                        let (mr, mi) = (f64::from(mask[at]), f64::from(mask[at + 1]));
                        let v = (xr * mr - xi * mi).hypot(xr * mi + xi * mr);
                        *frame_sum += v;
                        *bin_sum += v;
                    }
                }
            }
            let mut per_band = Vec::new();
            let mut start = 0;
            for &b in &BAND_BINS {
                per_band.push(per_bin[start..start + b].iter().sum());
                start += b;
            }
            (per_frame, per_band)
        })
        .collect()
}

/// Every stem's masked magnitude per frame and per band against the
/// authors' PyTorch code on the same 3 s clip, within 0.1 % (of each
/// stem's largest value).
#[test]
fn the_stems_match_the_reference() {
    let Some(gpu) = GpuSeparator::shared() else {
        jodel_testkit::needs::no_gpu("no separator set up");
        return;
    };
    let text = include_str!("../../../rhythm/tests/fixtures/stems.txt");
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let frames: usize = lines
        .next()
        .unwrap()
        .strip_prefix("frames ")
        .unwrap()
        .parse()
        .unwrap();
    let numbers = |line: &str, word: &str| -> Vec<f64> {
        line.strip_prefix(word)
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let (left, right) = reference_clip();
    let (got_frames, packed) = stems::packed_stft(&left, &right);
    assert_eq!(got_frames, frames);
    let started = Instant::now();
    let masks = gpu.masks(frames, &packed).unwrap();
    eprintln!(
        "{}: {frames} frames in {:.3} s",
        gpu.name(),
        started.elapsed().as_secs_f64()
    );
    for (s, (per_frame, per_band)) in summary(frames, &packed, &masks).iter().enumerate() {
        let want_frame = numbers(lines.next().unwrap(), "frame ");
        let want_band = numbers(lines.next().unwrap(), "band ");
        for (got, want) in [(per_frame, &want_frame), (per_band, &want_band)] {
            assert_eq!(got.len(), want.len());
            let top = want.iter().fold(0.0f64, |m, v| m.max(*v));
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 0.001 * top,
                    "stem {s} #{i}: {g} vs {w} (top {top})"
                );
            }
        }
    }
}

#[test]
fn kicks_go_to_the_drums_and_a_chord_to_the_tonal_part() {
    let Some(gpu) = GpuSeparator::shared() else {
        jodel_testkit::needs::no_gpu("no separator set up");
        return;
    };
    // 6 s: a kick every half second over a held chord.
    let n = CHUNK;
    let sr = f64::from(RATE);
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let k = t % 0.5;
            let kick =
                0.7 * (2.0 * PI * (50.0 + 100.0 * (-k / 0.04).exp()) * k).sin() * (-k / 0.12).exp();
            let chord: f64 = [220.0, 277.18, 329.63]
                .iter()
                .map(|f| 0.08 * (2.0 * PI * f * t).sin())
                .sum();
            (kick + chord) as f32
        })
        .collect();
    let parts = stems::parts(gpu, &x, &x).unwrap();
    let energy =
        |mel: &jodel_rhythm::frontend::Mel, lo: f64, hi: f64, frames: &dyn Fn(usize) -> bool| {
            let bands = mel.bands_between(lo, hi);
            let (mut sum, mut count) = (0.0, 0.0);
            for t in (0..mel.frames()).filter(|&t| frames(t)) {
                for b in bands.clone() {
                    sum += f64::from(mel.frame(t)[b]);
                    count += 1.0;
                }
            }
            sum / count
        };
    // Right on the kicks (100 frames a second, a kick every 50), low down.
    let on_kicks = |t: usize| t > 50 && t % 50 < 3;
    let between = |t: usize| t > 50 && (20..30).contains(&(t % 50));
    let kick_drums = energy(&parts.drums, 40.0, 120.0, &on_kicks);
    let kick_tonal = energy(&parts.tonal, 40.0, 120.0, &on_kicks);
    assert!(
        kick_drums > kick_tonal,
        "kick: drums {kick_drums} tonal {kick_tonal}"
    );
    let chord_tonal = energy(&parts.tonal, 200.0, 350.0, &between);
    let chord_drums = energy(&parts.drums, 200.0, 350.0, &between);
    assert!(
        chord_tonal > chord_drums,
        "chord: tonal {chord_tonal} drums {chord_drums}"
    );
}

/// A thread marked as doing background work gets the background
/// separator, any other the shared one; and the background one separates
/// as the shared one does.
#[test]
fn each_thread_gets_its_kind_of_separator() {
    let Some(shared) = GpuSeparator::shared() else {
        jodel_testkit::needs::no_gpu("no separator set up");
        return;
    };
    let address = |s: Option<&'static GpuSeparator>| s.map(|s| s as *const GpuSeparator as usize);
    assert_eq!(
        address(GpuSeparator::for_this_thread()),
        address(Some(shared))
    );
    let on_background = std::thread::spawn(move || {
        jodel_gpu::pace::background();
        address(GpuSeparator::for_this_thread())
    })
    .join()
    .unwrap();
    let background = GpuSeparator::background();
    assert_eq!(on_background, address(background));
    let (left, right) = clip(1.0);
    let (frames, packed) = stems::packed_stft(&left, &right);
    assert_eq!(
        background.unwrap().masks(frames, &packed).unwrap(),
        shared.masks(frames, &packed).unwrap()
    );
}

#[test]
#[ignore = "timing measurement; run via make bench-checks"]
fn a_full_chunk_is_quick() {
    let Some(gpu) = GpuSeparator::shared() else {
        jodel_testkit::needs::no_gpu("no separator set up");
        return;
    };
    let (left, right) = clip(6.0);
    let (frames, packed) = stems::packed_stft(&left, &right);
    gpu.masks(frames, &packed).unwrap();
    let started = Instant::now();
    for _ in 0..3 {
        gpu.masks(frames, &packed).unwrap();
    }
    let each = started.elapsed().as_secs_f64() / 3.0;
    eprintln!("{}: a 6 s chunk in {each:.3} s", gpu.name());
}
