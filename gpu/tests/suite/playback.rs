//! The engine's stems with the separator on the GPU: kicks over a held
//! chord played on an output of lanes, the drums' part and the other
//! stem's beside the file. Skipped without a GPU.

#![allow(
    clippy::disallowed_methods,
    reason = "tests: a WAV track in a temporary folder"
)]

use std::f64::consts::PI;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use jodel_gpu::GpuSeparator;
use jodel_output::{Capabilities, SampleFormat, SimClock, StreamFormat};
use jodel_playback::stems::{lane, Separator, Stem, STEMS};
use jodel_playback::{Event, MakeStems, MemoryTarget, Player, PlayerOptions};

const RATE: u32 = 44_100;
const SECONDS: usize = 8;

fn gpu() -> Option<&'static dyn Separator> {
    GpuSeparator::shared().map(|g| g as &dyn Separator)
}

/// A WAV file the test plays, under the build's own temporary folder
/// (never the system's), gone with the test.
struct Track(PathBuf);

impl Drop for Track {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A kick every half second over a held A major chord, 24-bit stereo:
/// made in memory, then written whole.
fn kicks_and_chord() -> Track {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("jodel-gpu-playback-{}.wav", std::process::id()));
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: RATE,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
    for n in 0..SECONDS * RATE as usize {
        let t = n as f64 / f64::from(RATE);
        let k = t % 0.5;
        let kick = 0.6 * (2.0 * PI * 55.0 * k).sin() * (-k / 0.06).exp();
        let chord: f64 = [220.0, 277.18, 329.63]
            .iter()
            .map(|f| 0.1 * (2.0 * PI * f * t).sin())
            .sum();
        let v = ((kick + chord) * 8_388_607.0) as i32;
        writer.write_sample(v).unwrap();
        writer.write_sample(v).unwrap();
    }
    writer.finalize().unwrap();
    durable::write_atomic(&path, wav.get_ref()).unwrap();
    Track(path)
}

/// The left channel of each stem's part as played beside the file, full
/// scale ±1, in [`jodel_playback::stems::LANES`]' order.
fn played(path: &Path) -> Vec<Vec<f64>> {
    let mut caps = Capabilities::new();
    caps.insert(StreamFormat::new(RATE, 2, SampleFormat::S24In32Low));
    let target = MemoryTarget::with_lanes(caps, SimClock::Instant, 1 + STEMS as u16);
    let captures = target.captures();
    let options = PlayerOptions {
        separator: Some(gpu),
        // The parts waited for, however long the GPU takes.
        offline: true,
        ..PlayerOptions::default()
    };
    let (player, events) = Player::new(Box::new(target), options);
    player.make_stems(MakeStems::Separate).unwrap();
    player.load(vec![path.to_path_buf()]).unwrap();
    player.play(0).unwrap();
    loop {
        match events.recv_timeout(Duration::from_secs(60)).unwrap() {
            Event::Error { error, .. } => panic!("{error}"),
            Event::Notice { message, .. } => panic!("{message}"),
            Event::PartsStopped { reason, .. } => panic!("the stems stopped: {reason}"),
            Event::QueueEnded => break,
            _ => {}
        }
    }
    drop(player);
    // Each frame: main and the four parts (stereo, 24 bits in the top of
    // 32), then the control word.
    let bytes = captures.list().remove(0).sink.bytes();
    let words: Vec<i32> = bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b) >> 8)
        .collect();
    let width = 2 * (1 + STEMS) + 1;
    (0..STEMS)
        .map(|k| {
            words
                .chunks_exact(width)
                .map(|f| f64::from(f[2 * (1 + k)]) / 8_388_608.0)
                .collect()
        })
        .collect()
}

/// The energy right on the kicks over the energy between them.
fn on_kicks_over_between(left: &[f64]) -> f64 {
    let half = RATE as usize / 2;
    let (mut on, mut off) = (0.0, 0.0);
    for (n, x) in left.iter().enumerate().skip(half) {
        let k = n % half;
        if k < half / 8 {
            on += x * x;
        } else if k > half / 2 && k < half * 7 / 8 {
            off += x * x;
        }
    }
    on / off.max(1e-12)
}

#[test]
fn the_drums_keep_the_kicks_and_the_other_stem_the_chord() {
    if gpu().is_none() {
        jodel_testkit::needs::no_gpu("no separator set up");
        return;
    }
    let track = kicks_and_chord();
    let started = Instant::now();
    let parts = played(&track.0);
    let took = started.elapsed();
    let part = |stem: Stem| &parts[lane(stem)];
    let (drums, other) = (part(Stem::Drums), part(Stem::Other));
    assert_eq!(drums.len(), SECONDS * RATE as usize);
    assert_eq!(other.len(), drums.len());
    let (d, o) = (on_kicks_over_between(drums), on_kicks_over_between(other));
    eprintln!("drums {d:.1}, other {o:.1}; {SECONDS} s separated and played in {took:?}");
    assert!(d > 10.0 * o, "drums {d}, other {o}");
}
