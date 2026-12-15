//! Test support for the stem lanes ([`jodel_playback::MakeStems`]): precomputed
//! stem stores, a lane stream captured and read back ([`Wide`]), pacing a
//! device, and stores of kept stems.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use jodel_output::lanes::ending_frames;
use jodel_output::{Capabilities, SampleFormat, SimClock, StreamFormat};
use jodel_playback::stems::{PerStem, StereoFeed};
use jodel_playback::{
    Captures, Event, MakeStems, MemoryTarget, Player, PlayerOptions, Source, StemFile, StemStore,
    StemWriter,
};

use super::*;

pub const RATE: u32 = 44_100;

/// Writes a precomputed `StemFile` at `stems` for audio file `track`,
/// giving each of the four stems a quarter of the decoded stereo mix.
pub fn write_quarter_stems(track: &Path, stems: &Path) {
    let mut source = Source::open(track).unwrap();
    let channels = usize::from(source.info().channels).max(1);
    let source_rate = source.info().rate;
    let mut feed = StereoFeed::new(source_rate);
    let mut writer = StemWriter::create(stems, source_rate, "quarter").unwrap();
    let mut block = Vec::new();
    let mut put = |left: Vec<f32>, right: Vec<f32>| {
        let l: Vec<f32> = left.into_iter().map(|x| x * 0.25).collect();
        let r: Vec<f32> = right.into_iter().map(|x| x * 0.25).collect();
        writer.push(PerStem::from_fn(|_| [&l[..], &r[..]])).unwrap();
    };
    loop {
        block.clear();
        if source.read_unquantized(&mut block).unwrap() == 0 {
            break;
        }
        feed.push(&block, channels, &mut put);
    }
    feed.finish(&mut put);
    writer.finish().unwrap();
}

/// Writes a `StemFile` whose header and index are valid (so `StemFile::open`
/// succeeds) but whose first block header is corrupt (so `StemFile::read`
/// fails with an error).
pub fn write_corrupt_stems(stems: &Path) {
    let mut writer = StemWriter::create(stems, RATE, "corrupt").unwrap();
    let zeros = vec![0.0f32; 4_096];
    writer
        .push(PerStem::from_fn(|_| [&zeros[..], &zeros[..]]))
        .unwrap();
    writer.finish().unwrap();
    let mut bytes = std::fs::read(stems).unwrap();
    // Header: 8 magic + 4 version + 4 rate + 4 source_rate + 8 frames + 1 name_len + 7 "corrupt" = 36 bytes.
    let header_end = 8 + 4 + 4 + 4 + 8 + 1 + "corrupt".len();
    bytes[header_end..header_end + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    durable::write_atomic(stems, &bytes).unwrap();
}

/// A [`StemStore`] that precomputes (once per track, in its own temporary
/// folder) a [`StemFile`] where every stem is a quarter of the mix.
pub struct QuarterStore {
    dir: jodel_testkit::TempDir,
    written: Mutex<HashMap<PathBuf, PathBuf>>,
    next: AtomicUsize,
}

impl QuarterStore {
    pub fn shared() -> Arc<dyn StemStore> {
        Arc::new(QuarterStore {
            dir: jodel_testkit::TempDir::new("quarter-stems"),
            written: Mutex::new(HashMap::new()),
            next: AtomicUsize::new(0),
        })
    }
}

impl StemStore for QuarterStore {
    fn open(&self, path: &Path) -> Option<StemFile> {
        let stems = {
            let mut map = self.written.lock().unwrap();
            if let Some(existing) = map.get(path) {
                existing.clone()
            } else {
                let id = self.next.fetch_add(1, Ordering::Relaxed);
                let out = self.dir.path().join(format!("track-{id}.stems"));
                write_quarter_stems(path, &out);
                map.insert(path.to_path_buf(), out.clone());
                out
            }
        };
        StemFile::open(&stems).ok()
    }
}

/// A [`StemStore`] whose `StemFile`s always fail when read.
pub struct CorruptStore {
    _dir: jodel_testkit::TempDir,
    stems: PathBuf,
}

impl CorruptStore {
    pub fn shared() -> Arc<dyn StemStore> {
        let dir = jodel_testkit::TempDir::new("corrupt-stems");
        let stems = dir.path().join("corrupt.stems");
        write_corrupt_stems(&stems);
        Arc::new(CorruptStore { _dir: dir, stems })
    }
}

impl StemStore for CorruptStore {
    fn open(&self, _path: &Path) -> Option<StemFile> {
        StemFile::open(&self.stems).ok()
    }
}

/// A [`StemStore`] that serves quarter stems for normal tracks and corrupt
/// stems for tracks matching `bad` (so reading them emits `PartsStopped`).
pub struct FailingStore {
    good: Arc<dyn StemStore>,
    bad: Arc<dyn StemStore>,
    fails: Vec<PathBuf>,
}

impl FailingStore {
    pub fn for_tracks(fails: Vec<PathBuf>) -> Arc<dyn StemStore> {
        Arc::new(FailingStore {
            good: QuarterStore::shared(),
            bad: CorruptStore::shared(),
            fails,
        })
    }
}

impl StemStore for FailingStore {
    fn open(&self, path: &Path) -> Option<StemFile> {
        if self.fails.iter().any(|p| p == path) {
            self.bad.open(path)
        } else {
            self.good.open(path)
        }
    }
}

pub fn quarter_store() -> Arc<dyn StemStore> {
    QuarterStore::shared()
}

pub fn corrupt_store() -> Arc<dyn StemStore> {
    CorruptStore::shared()
}

pub fn options(offline: bool, store: Arc<dyn StemStore>) -> PlayerOptions {
    PlayerOptions {
        position_interval: Duration::from_millis(1),
        stem_store: Some(store),
        offline,
        ..PlayerOptions::default()
    }
}

/// Within this many 24-bit steps the parts add up to main: kept at 16 bits
/// per block, four stems and four requantizations against main's one.
pub const CLOSE: i64 = 4 * 256;

/// A device's 24-bit samples (`S24In32Low`).
pub fn device_samples(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) << 8) >> 8)
        .collect()
}

pub fn caps_of(rates: &[u32], channels: u16) -> Capabilities {
    let mut caps = Capabilities::new();
    for &rate in rates {
        caps.insert(StreamFormat::new(rate, channels, SampleFormat::S24In32Low));
    }
    caps
}

/// A lane stream as captured: main, the four parts, the control words.
pub struct Wide {
    pub rate: u32,
    pub channels: usize,
    pub main: Vec<i32>,
    pub parts: Vec<Vec<i32>>,
    pub control: Vec<i32>,
}

impl Wide {
    /// The one stream captured.
    pub fn of(captures: &Captures) -> Wide {
        assert_eq!(captures.list().len(), 1, "one stream");
        Wide::nth(captures, 0)
    }

    /// Stream `n` of those captured.
    pub fn nth(captures: &Captures, n: usize) -> Wide {
        let list = captures.list();
        let channels = usize::from(list[n].format.channels);
        let (mut lanes, control) = lanes_of(&list[n].sink.bytes(), channels, 5);
        let parts = lanes.split_off(1);
        Wide {
            rate: list[n].format.rate,
            channels,
            main: lanes.remove(0),
            parts,
            control,
        }
    }

    pub fn frames(&self) -> usize {
        self.control.len()
    }

    /// The largest step between main and the parts' sum on the frames
    /// `range` whose parts are there (and how many those are).
    pub fn worst(&self, range: std::ops::Range<usize>) -> (i64, usize) {
        let ch = self.channels;
        let mut worst = (0i64, 0usize);
        for f in range {
            if self.control[f] == 0 {
                continue;
            }
            worst.1 += 1;
            for c in 0..ch {
                let i = f * ch + c;
                let sum: i64 = self.parts.iter().map(|p| i64::from(p[i])).sum();
                worst.0 = worst.0.max((sum - i64::from(self.main[i])).abs());
            }
        }
        worst
    }

    /// Whether the control words keep their promise: after `Present` the
    /// parts end with `Ending` for a mixer's switch's length before `None`
    /// (unless at one of the frames `gaps`, where the stream starts again
    /// or main cuts to a new track: there it may go straight to `None`).
    pub fn keeps_the_promise(&self, gaps: &[usize]) -> Result<(), String> {
        let e = ending_frames(self.rate) as usize;
        let mut ending = 0;
        for (i, &w) in self.control.iter().enumerate() {
            if w == 0 && i > 0 && !gaps.contains(&i) {
                match self.control[i - 1] {
                    1 => return Err(format!("None right after Present at {i}")),
                    2 if ending < e => {
                        return Err(format!("None after {ending} frames of Ending at {i}"))
                    }
                    _ => {}
                }
            }
            ending = if w == 2 { ending + 1 } else { 0 };
        }
        Ok(())
    }

    /// The frames whose word is `word`.
    pub fn saying(&self, word: i32) -> Vec<usize> {
        (0..self.frames())
            .filter(|&f| self.control[f] == word)
            .collect()
    }
}

/// A lane target taking `caps` (a memory device keeping the lane stream),
/// gated, and its captures.
pub fn wide_target(caps: Capabilities) -> (GatedTarget, Captures, std::sync::Arc<Gate>) {
    wide_target_on(caps, SimClock::Instant)
}

/// [`wide_target`] on a device of `clock`: [`SimClock::Paced`] for one
/// that plays what it holds no faster than real time, its ring filled
/// ahead as a device's is (an instant one never holds anything: a player
/// on a device takes it for one about to run dry).
pub fn wide_target_on(
    caps: Capabilities,
    clock: SimClock,
) -> (GatedTarget, Captures, std::sync::Arc<Gate>) {
    let device = MemoryTarget::with_lanes(caps, clock, 5);
    let captures = device.captures();
    let (target, gate) = GatedTarget::around(Box::new(device));
    (target, captures, gate)
}

/// Plays `files` on a lane target to the end, offline (the parts waited
/// for), with stems made; returns the capture and the events.
pub fn play_wide(
    caps: Capabilities,
    files: Vec<PathBuf>,
    options: PlayerOptions,
) -> (Wide, Vec<Event>) {
    let (target, captures, gate) = wide_target(caps);
    let (player, events) = Player::new(Box::new(target), options);
    player.make_stems(MakeStems::Kept).unwrap();
    gate.allow_all();
    player.load(files).unwrap();
    player.play(0).unwrap();
    let seen = until_queue_end(&events);
    drop(player);
    let wide = Wide::of(&captures);
    wide.keeps_the_promise(&track_starts(&seen)).unwrap();
    (wide, seen)
}

/// The output frames tracks started on.
pub fn track_starts(seen: &[Event]) -> Vec<usize> {
    seen.iter()
        .filter_map(|e| match e {
            Event::TrackStarted(s) => Some(s.output_frame as usize),
            _ => None,
        })
        .collect()
}

pub fn tone_file(dir: &Path, name: &str, rate: u32, frames: usize) -> PathBuf {
    let path = dir.join(name);
    write_wav(&path, rate, 2, &tones(rate, frames));
    path
}

pub fn output_frames(from: u32, to: u32, n: u64) -> u64 {
    jodel_playback::resample::output_frames(from, to, n)
}

/// Every event `events` gives within the next `tick`, waiting out the
/// whole tick however many come (the engine reports by the frames it
/// plays, so a pace that waited only for the next event would run as fast
/// as it lets frames through).
fn events_for(events: &Receiver<Event>, tick: Duration) -> Vec<Event> {
    let until = Instant::now() + tick;
    let mut out = Vec::new();
    while let Some(left) = until.checked_duration_since(Instant::now()) {
        match events.recv_timeout(left) {
            Ok(event) => out.push(event),
            Err(_) => break,
        }
    }
    out
}

/// Lets frames through `step` at a time every couple of milliseconds until
/// the queue has ended, as a device would, many times faster.
pub fn pace(gate: &Gate, events: &Receiver<Event>, step: u64) -> Vec<Event> {
    let deadline = Instant::now() + TIMEOUT;
    let mut seen = Vec::new();
    loop {
        assert!(Instant::now() < deadline, "no end; seen: {seen:#?}");
        gate.allow(gate.written() + step);
        let batch = events_for(events, Duration::from_millis(2));
        let end = batch.iter().any(|e| matches!(e, Event::QueueEnded));
        seen.extend(batch);
        if end {
            return seen;
        }
    }
}

/// Lets frames through in real time (after a first `step`) until a frame
/// captured says the parts are there, as a device would while the
/// separator or the store gives them in its own time; then as [`pace`]
/// does, to the end. Returns the events.
pub fn pace_once_present(
    gate: &Gate,
    events: &Receiver<Event>,
    captures: &Captures,
    step: u64,
) -> Vec<Event> {
    let deadline = Instant::now() + TIMEOUT;
    let start = Instant::now();
    let mut seen = Vec::new();
    loop {
        assert!(
            Instant::now() < deadline,
            "no parts in {} frames; seen: {seen:#?}",
            gate.written()
        );
        let present = captures.list().first().is_some_and(|c| {
            let channels = usize::from(c.format.channels);
            let bytes = c.sink.bytes();
            let frame = (channels * 5 + 1) * 4;
            let whole = bytes.len() / frame * frame;
            whole > 0 && lanes_of(&bytes[whole - frame..whole], channels, 5).1[0] == 1
        });
        if present {
            seen.extend(pace(gate, events, step));
            return seen;
        }
        let real = (start.elapsed().as_secs_f64() * f64::from(RATE)) as u64;
        gate.allow(step + real);
        for event in events_for(events, Duration::from_millis(5)) {
            let end = matches!(event, Event::QueueEnded);
            seen.push(event);
            assert!(!end, "the queue ended without the parts; seen: {seen:#?}");
        }
    }
}

/// [`pace`] until `frames` have gone through.
pub fn pace_to(gate: &Gate, events: &Receiver<Event>, step: u64, frames: u64) -> Vec<Event> {
    let deadline = Instant::now() + TIMEOUT;
    let mut seen = Vec::new();
    while gate.written() < frames {
        assert!(Instant::now() < deadline, "only {} frames", gate.written());
        gate.allow(gate.written() + step);
        seen.extend(events_for(events, Duration::from_millis(2)));
    }
    gate.allow(gate.written());
    seen
}

/// A store with one track's stems kept.
pub struct Kept {
    track: PathBuf,
    stems: PathBuf,
}

impl StemStore for Kept {
    fn open(&self, path: &Path) -> Option<StemFile> {
        (path == self.track)
            .then(|| StemFile::open(&self.stems).ok())
            .flatten()
    }
}

/// Stems of `samples` (stereo at [`RATE`]) kept for `track`: a quarter
/// each.
pub fn kept(dir: &Path, track: &Path, samples: &[i32]) -> std::sync::Arc<dyn StemStore> {
    let stems = dir.join("kept.stems");
    let mut w = StemWriter::create(&stems, RATE, "quarter").unwrap();
    let full = f32::powi(2.0, 23);
    let side = |c: usize| -> Vec<f32> {
        samples
            .iter()
            .skip(c)
            .step_by(2)
            .map(|&s| s as f32 / full / 4.0)
            .collect()
    };
    let (l, r) = (side(0), side(1));
    w.push(jodel_playback::stems::PerStem::from_fn(|_| {
        [&l[..], &r[..]]
    }))
    .unwrap();
    w.finish().unwrap();
    std::sync::Arc::new(Kept {
        track: track.to_path_buf(),
        stems,
    })
}

/// Two stores asked in turn.
pub struct Both(
    pub std::sync::Arc<dyn StemStore>,
    pub std::sync::Arc<dyn StemStore>,
);

impl StemStore for Both {
    fn open(&self, path: &Path) -> Option<StemFile> {
        self.0.open(path).or_else(|| self.1.open(path))
    }
}
