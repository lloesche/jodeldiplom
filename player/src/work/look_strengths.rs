//! Precomputed look strengths ([`jodel_looks::guard::strength`]) for a song,
//! measured in background preparation and persisted in the song's folder via
//! `durable` (`look-strengths.txt`), so Karaoke playback only loads and draws
//! without spawning CPU shader-emulation threads or resizing full-res covers on
//! the UI thread.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread;

use jodel_looks::render::Image;
use jodel_looks::{Curves, Look};
use jodel_rhythm::waveform::Waveform;
use jodel_rhythm::Analysis;
use xxhash_rust::xxh3::Xxh3;

use crate::core::{Action, LookStrengthAsk};
use crate::store::mover;
use crate::store::song::Songs;
use crate::work::art;
use crate::work::outbox::Outbox;
use crate::work::story::worker::LyricsOf;
use crate::work::Queue;

/// The file in a song's folder holding precomputed look strengths.
pub const FILE: &str = "look-strengths.txt";

/// The size of a song's picture made small for look guard measurement.
pub const MEASURED: (usize, usize) = (48, 27);

/// What [`FILE`]'s header is named.
const HEADER_NAME: &str = "jodeldiplom-look-strengths ";
/// [`FILE`]'s header, with its format's version.
const HEADER: &str = "jodeldiplom-look-strengths 1";

/// Content-addressed lookup key for a measured strength:
/// `(look_hash, picture_hash, curves_hash)`.
pub type StrengthKey = (u64, u64, u64);

/// Precomputed look strengths for one song, keyed by content fingerprints of
/// the look, the small picture under it, and the song's analysis/waveform.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LookStrengths {
    entries: BTreeMap<StrengthKey, (f32, String)>,
}

impl LookStrengths {
    /// Whether no strengths are recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many strengths are recorded.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The precomputed strength for an exact `(look_hash, picture_hash, curves_hash)` key.
    pub fn get(&self, key: StrengthKey) -> Option<f32> {
        self.entries.get(&key).map(|&(s, _)| s)
    }

    /// Whether every look in `looks` has a precomputed entry for `curves_hash`
    /// (matching `picture_hash` when `Some`, or sharing a single common
    /// `picture_hash` across all required looks when `None`).
    pub fn covers(&self, looks: &[Look], picture_hash: Option<u64>, curves_hash: u64) -> bool {
        if looks.is_empty() {
            return true;
        }
        match picture_hash {
            Some(pic) => looks
                .iter()
                .all(|l| self.get((look_hash(l), pic, curves_hash)).is_some()),
            None => {
                let first_lk = look_hash(&looks[0]);
                self.entries
                    .keys()
                    .filter(|&&(lk, _, cv)| lk == first_lk && cv == curves_hash)
                    .map(|&(_, pic, _)| pic)
                    .any(|pic| {
                        looks[1..]
                            .iter()
                            .all(|l| self.get((look_hash(l), pic, curves_hash)).is_some())
                    })
            }
        }
    }

    /// Inserts or updates a strength for `key`. Returns `true` if the stored
    /// value changed.
    pub fn insert(&mut self, key: StrengthKey, strength: f32, look_id: String) -> bool {
        if !strength.is_finite() {
            return false;
        }
        let strength = strength.clamp(0.0, 1.0);
        if self
            .entries
            .get(&key)
            .is_some_and(|&(was, _)| was == strength)
        {
            return false;
        }
        self.entries.insert(key, (strength, look_id));
        true
    }

    /// Serialises the table as plain text with its versioned header.
    pub fn to_text(&self) -> String {
        let mut out = String::from(HEADER);
        out.push('\n');
        for (&(lk, pic, cv), (strength, id)) in &self.entries {
            let safe_id = id.replace(['\r', '\n'], " ");
            let _ = writeln!(
                out,
                "{lk:016x} {pic:016x} {cv:016x} {strength:.6} {safe_id}"
            );
        }
        out
    }

    /// The table [`FILE`]'s `text` holds ([`Read`]): each line that reads
    /// taken, one that does not left out (measured again); none where its
    /// header is not one this player writes.
    pub fn from_text(text: &str) -> Read {
        let mut lines = text.lines();
        match lines.next() {
            Some(HEADER) => {}
            Some(other) if other.starts_with(HEADER_NAME) => return Read::Newer,
            _ => return Read::Broken,
        }
        let mut out = LookStrengths::default();
        for line in lines {
            let mut parts = line.splitn(5, ' ');
            let hex = |p: Option<&str>| p.and_then(|p| u64::from_str_radix(p, 16).ok());
            let (Some(lk), Some(pic), Some(cv)) =
                (hex(parts.next()), hex(parts.next()), hex(parts.next()))
            else {
                continue;
            };
            let Some(strength) = parts.next().and_then(|s| s.parse::<f32>().ok()) else {
                continue;
            };
            if strength.is_finite() && (0.0..=1.0).contains(&strength) {
                let id = parts.next().unwrap_or_default().to_owned();
                out.entries.insert((lk, pic, cv), (strength, id));
            }
        }
        Read::Table(out)
    }
}

/// What a song's [`FILE`] holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Read {
    /// Its table (none kept: an empty one).
    Table(LookStrengths),
    /// A newer player's: left as it is, nothing measured into it.
    Newer,
    /// Not one this player reads (not text, or another header): broken.
    Broken,
}
/// Content hash of every field of `look` (and [`jodel_looks::GUARD_VERSION`])
/// that affects `Look::check()` and `guard::strength()`.
pub fn look_hash(look: &Look) -> u64 {
    let mut h = Xxh3::new();
    h.update(b"look-v1\0");
    h.update(&jodel_looks::GUARD_VERSION.to_le_bytes());
    h.update(&(look.id.len() as u64).to_le_bytes());
    h.update(look.id.as_bytes());
    h.update(&(look.layers.len() as u64).to_le_bytes());
    for layer in &look.layers {
        h.update(&(layer.pass.len() as u64).to_le_bytes());
        h.update(layer.pass.as_bytes());
        h.update(&layer.mix.to_bits().to_le_bytes());
        h.update(&[u8::from(layer.keep)]);
        h.update(&(layer.knobs.len() as u64).to_le_bytes());
        for (name, &val) in &layer.knobs {
            h.update(&(name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&val.to_bits().to_le_bytes());
        }
        match &layer.drive {
            None => h.update(&[0]),
            Some(drives) => {
                h.update(&[1]);
                h.update(&(drives.len() as u64).to_le_bytes());
                for d in drives {
                    h.update(&(d.knob.len() as u64).to_le_bytes());
                    h.update(d.knob.as_bytes());
                    let by = d.by.name();
                    h.update(&(by.len() as u64).to_le_bytes());
                    h.update(by.as_bytes());
                    h.update(&d.amount.to_bits().to_le_bytes());
                }
            }
        }
    }
    h.digest()
}

/// Content hash of a small guard-measurement image.
pub fn picture_hash(image: &Image) -> u64 {
    let mut h = Xxh3::new();
    h.update(b"pic-v1\0");
    h.update(&(image.w as u64).to_le_bytes());
    h.update(&(image.h as u64).to_le_bytes());
    for p in &image.px {
        h.update(&p.x.to_bits().to_le_bytes());
        h.update(&p.y.to_bits().to_le_bytes());
        h.update(&p.z.to_bits().to_le_bytes());
    }
    h.digest()
}

/// Content hash of the analysis, waveform, and sung lines that build a
/// song's `jodel_looks::Curves`: the lines only where the waveform has a
/// melody (playback builds the singing's notes only then).
pub fn curves_hash(a: &Analysis, waveform: Option<&Waveform>, sung_lines: &[(f64, f64)]) -> u64 {
    let sung_lines = match waveform.is_some_and(|w| w.melody.is_some()) {
        true => sung_lines,
        false => &[],
    };
    let mut h = Xxh3::new();
    h.update(b"curves-v2\0");
    // `1`: an analysis there (its hash kept as when it could be none).
    h.update(&[1]);
    h.update(&a.duration.to_bits().to_le_bytes());
    h.update(&a.confidence.to_bits().to_le_bytes());
    h.update(&(a.beats.len() as u64).to_le_bytes());
    for &b in &a.beats {
        h.update(&b.to_bits().to_le_bytes());
    }
    h.update(&(a.downbeats.len() as u64).to_le_bytes());
    for &d in &a.downbeats {
        h.update(&(d as u64).to_le_bytes());
    }
    match a.key {
        None => h.update(&[0]),
        Some(k) => h.update(&[1, k.class]),
    }
    match waveform {
        None => h.update(&[0]),
        Some(w) => {
            h.update(&[1]);
            let feed_lane = |h: &mut Xxh3, lane: &jodel_rhythm::waveform::Lane| {
                h.update(&(lane.peak.len() as u64).to_le_bytes());
                h.update(&lane.peak);
                h.update(&(lane.rms.len() as u64).to_le_bytes());
                h.update(&lane.rms);
            };
            feed_lane(&mut h, &w.mix);
            match &w.stems {
                None => h.update(&[0]),
                Some(stems) => {
                    h.update(&[1]);
                    for lane in stems {
                        feed_lane(&mut h, lane);
                    }
                }
            }
            match &w.melody {
                None => h.update(&[0]),
                Some(m) => {
                    h.update(&[1]);
                    h.update(&(m.cents.len() as u64).to_le_bytes());
                    for &c in &m.cents {
                        h.update(&c.to_le_bytes());
                    }
                    h.update(&m.sure);
                }
            }
        }
    }
    h.update(&(sung_lines.len() as u64).to_le_bytes());
    for &(start, end) in sung_lines {
        h.update(&start.to_bits().to_le_bytes());
        h.update(&end.to_bits().to_le_bytes());
    }
    h.digest()
}

/// The mid-grey fallback picture used when a song has no cover art, cached once.
pub fn grey_picture() -> &'static (Arc<Image>, u64) {
    static GREY: OnceLock<(Arc<Image>, u64)> = OnceLock::new();
    GREY.get_or_init(|| {
        let img = Image::flat(MEASURED.0, MEASURED.1, jodel_looks::math::s3(0.3));
        let hash = picture_hash(&img);
        (Arc::new(img), hash)
    })
}

/// The built-in Shader tab sample picture shrunk to [`MEASURED`], cached once.
pub fn built_in_picture() -> &'static (Arc<Image>, u64) {
    static BUILT_IN: OnceLock<(Arc<Image>, u64)> = OnceLock::new();
    BUILT_IN.get_or_init(|| {
        let sample = art::sample_cover(512);
        let img = art::small_from_rgb(&sample);
        let hash = picture_hash(&img);
        (Arc::new(img), hash)
    })
}

/// What the song's folder `song` keeps of its look strengths ([`Read`]):
/// none kept, or not read now, is an empty table.
pub fn read(song: &Path) -> Read {
    let Ok(bytes) = mover::read(&song.join(FILE)) else {
        return Read::Table(LookStrengths::default());
    };
    match std::str::from_utf8(&bytes) {
        Ok(text) => LookStrengths::from_text(text),
        Err(_) => Read::Broken,
    }
}

/// The look strengths kept in a song's folder (empty if none, not read, a
/// newer player's or broken).
pub fn load(song: &Path) -> LookStrengths {
    match read(song) {
        Read::Table(table) => table,
        Read::Newer | Read::Broken => LookStrengths::default(),
    }
}
/// Persists `strengths` into `song`'s folder atomically via `durable`.
pub fn save(song: &Path, strengths: &LookStrengths) -> io::Result<()> {
    let path = mover::current(&song.join(FILE));
    durable::write_atomic(&path, strengths.to_text().as_bytes())
}

/// Zero-clone iterator over distinct look ids named by `active` or any built-in
/// theme (`Theme::look`), resolved from `book`.
fn theme_look_refs<'a>(
    active: &'a crate::theme::Theme,
    book: &'a crate::core::book::LookBook,
) -> Vec<&'a Look> {
    let mut out: Vec<&'a Look> = Vec::new();
    for id in active
        .look
        .into_iter()
        .chain(crate::theme::THEMES.iter().filter_map(|t| t.look))
    {
        if out.iter().any(|l| l.id == id) {
            continue;
        }
        if let Some(look) = book.stored(id) {
            out.push(look);
        }
    }
    out
}

/// Every distinct look named by `active` or any built-in theme (`Theme::look`),
/// resolved from `book` (kept looks over built-in presets, matching `State::look()`).
pub fn theme_looks_of(
    active: &crate::theme::Theme,
    book: &crate::core::book::LookBook,
) -> Vec<Look> {
    theme_look_refs(active, book).into_iter().cloned().collect()
}

/// Zero-clone content fingerprint of the resolved theme looks (`None` when no
/// theme defines a look), including [`jodel_looks::GUARD_VERSION`] via
/// [`look_hash`].
pub fn theme_looks_fingerprint(
    active: &crate::theme::Theme,
    book: &crate::core::book::LookBook,
) -> Option<u64> {
    let looks = theme_look_refs(active, book);
    if looks.is_empty() {
        return None;
    }
    let mut h = Xxh3::new();
    h.update(b"looks-set-v1\0");
    h.update(&jodel_looks::GUARD_VERSION.to_le_bytes());
    h.update(&(looks.len() as u64).to_le_bytes());
    for look in looks {
        h.update(&look_hash(look).to_le_bytes());
    }
    Some(h.digest())
}

/// Probes cover art from `audio_path` on a background thread and returns its
/// [`MEASURED`] small image and hash (falling back to [`grey_picture`] when the
/// track has no cover).
pub fn small_picture_of(audio_path: &Path) -> (Arc<Image>, u64) {
    let decoded = jodel_playback::source::probe(audio_path)
        .ok()
        .and_then(|info| info.cover)
        .and_then(|cover| art::decode(&cover.data));
    match decoded {
        Some(rgb) => {
            let small = art::small_from_rgb(&rgb);
            let hash = picture_hash(&small);
            (Arc::new(small), hash)
        }
        None => {
            let (img, hash) = grey_picture();
            (Arc::clone(img), *hash)
        }
    }
}

/// The curves a song's look strengths are measured against, in their
/// hash: its `analysis` with its grid fixed by hand (kept in its folder
/// `song`), its `waveform`, and its `lyrics`' sung lines (where it has a
/// melody: [`curves_hash`]). The checker's way to them from what it read.
pub fn curves_of(
    song: &Path,
    analysis: &Analysis,
    waveform: &Waveform,
    lyrics: Option<&jodel_lyrics::Lyrics>,
) -> u64 {
    let gridded = crate::store::grids::load(song).map(|g| g.apply(analysis));
    let lines = lyrics
        .map(crate::core::singing::sung_lines_of)
        .unwrap_or_default();
    curves_hash(gridded.as_ref().unwrap_or(analysis), Some(waveform), &lines)
}

/// Whether the look strengths kept in the song's folder `song` cover each
/// of `looks` for its curves `curves` ([`curves_hash`]) and its picture
/// `picture` (none: the one picture whatever it is, as the checker, which
/// reads no audio file, knows it): the one rule of a song's looks
/// measured, the worker's and the checker's alike.
pub fn stands(song: &Path, looks: &[Look], picture: Option<u64>, curves: u64) -> bool {
    match read(song) {
        Read::Table(table) => table.covers(looks, picture, curves),
        Read::Newer | Read::Broken => looks.is_empty(),
    }
}
/// Ensures every look in `looks` has a precomputed strength for the song in
/// `song` (`audio_path`, `analysis`, `waveform`, `sung_lines`), measuring only
/// missing entries on the calling background thread and persisting atomically
/// via `durable`. Propagates any disk persistence error cleanly.
pub fn prepare(
    song: &Path,
    audio_path: &Path,
    analysis: &Analysis,
    waveform: Option<&Waveform>,
    sung_lines: &[(f64, f64)],
    looks: &[Look],
) -> io::Result<LookStrengths> {
    let (picture, pic_hash) = small_picture_of(audio_path);
    prepare_with_picture(
        song,
        (&picture, pic_hash),
        analysis,
        waveform,
        sung_lines,
        looks,
    )
}

fn prepare_with_picture(
    song: &Path,
    (picture, pic_hash): (&Image, u64),
    analysis: &Analysis,
    waveform: Option<&Waveform>,
    sung_lines: &[(f64, f64)],
    looks: &[Look],
) -> io::Result<LookStrengths> {
    let (mut strengths, broken) = match read(song) {
        Read::Table(table) => (table, false),
        // A newer player's: left as it is.
        Read::Newer => return Ok(LookStrengths::default()),
        Read::Broken => (LookStrengths::default(), true),
    };
    let cv_hash = curves_hash(analysis, waveform, sung_lines);
    // What [stands] reads it by.
    if !broken && strengths.covers(looks, Some(pic_hash), cv_hash) {
        return Ok(strengths);
    }
    let missing: Vec<(u64, &Look)> = looks
        .iter()
        .map(|l| (look_hash(l), l))
        .filter(|&(lk, _)| strengths.get((lk, pic_hash, cv_hash)).is_none())
        .collect();
    if missing.is_empty() {
        if broken {
            save(song, &strengths)?;
        }
        return Ok(strengths);
    }
    let bars: Vec<f64> = analysis
        .downbeats
        .iter()
        .filter_map(|&i| analysis.beats.get(i).copied())
        .collect();
    let sections = waveform.map_or_else(Vec::new, |w| {
        crate::gui::backdrop::music::sections(&w.mix, &bars)
    });
    let melody = waveform.and_then(|w| w.melody.as_ref()).is_some();
    let lines = if melody { sung_lines } else { &[] };
    let curves = Curves::new(analysis, waveform, &sections, lines);
    let mut changed = false;
    for (lk, look) in missing {
        let checked = look.check();
        let s = jodel_looks::guard::strength(&checked, picture, Some(&curves));
        changed |= strengths.insert((lk, pic_hash, cv_hash), s, look.id.clone());
    }
    if changed || broken {
        save(song, &strengths)?;
    }
    Ok(strengths)
}

/// Cap on the in-memory small-picture cache held by [`LookStrengthsWorker`]
/// so re-measuring after look edits, re-grids, or lyric edits avoids re-probing
/// audio files on disk/NAS.
const PIC_CACHE_CAP: usize = 256;

#[derive(Default)]
struct Wanted {
    asks: VecDeque<LookStrengthAsk>,
    looks: Arc<[Look]>,
}

/// Background CPU worker that precomputes and persists theme look strengths
/// (`look-strengths.txt`) once a song's analysis and lyrics are ready, and
/// re-measures automatically whenever looks, beat grids, or lyrics change.
pub struct LookStrengthsWorker {
    queue: Arc<Queue<Wanted>>,
}

impl LookStrengthsWorker {
    /// Starts the worker thread backed by `songs` and offline settled lyrics
    /// lookup `lyrics`.
    pub fn new(songs: Songs, lyrics: LyricsOf, outbox: Outbox) -> LookStrengthsWorker {
        let queue = Arc::new(Queue::new(Wanted::default()));
        let worker = Arc::clone(&queue);
        thread::Builder::new()
            .name("look-strengths".into())
            .spawn(move || run(&worker, &songs, &lyrics, &outbox))
            .expect("a thread for look strengths");
        LookStrengthsWorker { queue }
    }

    /// Replaces the pending queue with `asks` measured against `looks`, in
    /// priority order.
    pub fn want(&self, asks: Vec<LookStrengthAsk>, looks: Vec<Look>) {
        let looks: Arc<[Look]> = looks.into();
        self.queue.change(|w| {
            w.asks = asks.into();
            w.looks = looks;
        });
    }
}

impl Drop for LookStrengthsWorker {
    fn drop(&mut self) {
        self.queue.stop();
    }
}

fn run(queue: &Queue<Wanted>, songs: &Songs, lyrics: &LyricsOf, outbox: &Outbox) {
    let mut pic_cache: HashMap<PathBuf, (Arc<Image>, u64)> = HashMap::new();
    while let Some((ask, looks)) = queue.next(|w| {
        let ask = w.asks.pop_front()?;
        Some((ask, Arc::clone(&w.looks)))
    }) {
        let strengths = compute_one(&ask, &looks, songs, lyrics, &mut pic_cache);
        if !outbox.send(Action::LookStrengths {
            path: ask.path,
            stamp: ask.stamp,
            strengths: Arc::new(strengths),
        }) {
            return;
        }
    }
}

fn compute_one(
    ask: &LookStrengthAsk,
    looks: &[Look],
    songs: &Songs,
    lyrics: &LyricsOf,
    pic_cache: &mut HashMap<PathBuf, (Arc<Image>, u64)>,
) -> LookStrengths {
    let Some(song) = songs.folder(&ask.path) else {
        return LookStrengths::default();
    };
    let (analysis, waveform) = match (&ask.analysis, &ask.waveform) {
        (Some(a), w) => (Arc::clone(a), w.clone()),
        (None, _) => {
            let Some((a, w)) = crate::work::rhythm::load(&song, &ask.stamp.recipe) else {
                return load(&song);
            };
            let adjusted = crate::store::grids::load(&song).map(|g| g.apply(&a));
            (Arc::new(adjusted.unwrap_or(a)), Some(Arc::new(w)))
        }
    };
    let has_melody = waveform.as_ref().is_some_and(|w| w.melody.is_some());
    let sung_lines = if !has_melody {
        Vec::new()
    } else if let Some(lines) = &ask.sung_lines {
        lines.clone()
    } else {
        lyrics(&ask.path)
            .ok()
            .flatten()
            .map(|l| crate::core::singing::sung_lines_of(&l))
            .unwrap_or_default()
    };
    let (pic, pic_hash) = match pic_cache.get(&ask.path) {
        Some((img, h)) => (Arc::clone(img), *h),
        None => {
            let pair = small_picture_of(&ask.path);
            if pic_cache.len() >= PIC_CACHE_CAP {
                pic_cache.clear();
            }
            pic_cache.insert(ask.path.clone(), (Arc::clone(&pair.0), pair.1));
            pair
        }
    };
    match prepare_with_picture(
        &song,
        (&pic, pic_hash),
        &analysis,
        waveform.as_deref(),
        &sung_lines,
        looks,
    ) {
        Ok(strengths) => strengths,
        Err(e) => {
            crate::trace::note(format_args!(
                "look-strengths: {}: not kept: {e}",
                song.display()
            ));
            load(&song)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_text_and_durable_persistence() {
        let dir = jodel_testkit::TempDir::new("look-strengths-io");
        let mut table = LookStrengths::default();
        assert!(table.insert((0x11, 0x22, 0x33), 0.8, "noir".into()));
        assert!(!table.insert((0x11, 0x22, 0x33), 0.8, "noir".into()));
        assert!(table.insert((0x44, 0x55, 0x66), 0.45, "crt-dream".into()));
        assert!(!table.insert((0x77, 0x88, 0x99), f32::NAN, "bad".into()));
        save(dir.path(), &table).unwrap();
        let loaded = load(dir.path());
        assert_eq!(loaded.get((0x11, 0x22, 0x33)), Some(0.8));
        assert_eq!(loaded.get((0x44, 0x55, 0x66)), Some(0.45));
        assert_eq!(loaded.get((0x77, 0x88, 0x99)), None);
        assert_eq!(loaded.len(), 2);
    }

    #[test]
    fn fingerprints_distinguish_looks_pictures_and_curves() {
        let a = jodel_looks::presets::all()[0].clone();
        let mut b = a.clone();
        b.layers[0].mix = 0.25;
        assert_ne!(look_hash(&a), look_hash(&b));
        assert_eq!(look_hash(&a), look_hash(&a));

        let (_, grey_h) = grey_picture();
        let (_, built_h) = built_in_picture();
        assert_ne!(*grey_h, *built_h);

        let song_a = jodel_looks::demo::Song::new(10.0, 120.0);
        let song_b = jodel_looks::demo::Song::new(10.0, 128.0);
        assert_ne!(
            curves_hash(&song_a.analysis, Some(&song_a.waveform), &[]),
            curves_hash(&song_b.analysis, Some(&song_b.waveform), &[])
        );
        // Sung lines alter the curves hash only with a melody (as playback
        // sings only then).
        let melody = song_a.waveform.melody.is_some();
        assert_eq!(
            melody,
            curves_hash(&song_a.analysis, Some(&song_a.waveform), &[])
                != curves_hash(&song_a.analysis, Some(&song_a.waveform), &[(1.0, 3.5)])
        );
    }

    #[test]
    fn prepare_measures_and_persists_strengths_in_background() {
        let dir = jodel_testkit::TempDir::new("look-strengths-prep");
        let song_dir = dir.join("song");
        durable::create_dir_all(&song_dir).unwrap();
        let audio = dir.join("missing.wav");
        let demo = jodel_looks::demo::Song::new(12.0, 120.0);
        let look = jodel_looks::presets::all()[0].clone();
        let lines = [(1.0, 4.0), (5.0, 9.0)];

        let strengths = prepare(
            &song_dir,
            &audio,
            &demo.analysis,
            Some(&demo.waveform),
            &lines,
            std::slice::from_ref(&look),
        )
        .unwrap();
        assert_eq!(strengths.len(), 1);
        let (_, grey_h) = grey_picture();
        let effective = if demo.waveform.melody.is_some() {
            &lines[..]
        } else {
            &[]
        };
        let key = (
            look_hash(&look),
            *grey_h,
            curves_hash(&demo.analysis, Some(&demo.waveform), effective),
        );
        let measured = strengths.get(key).expect("strength measured");
        assert!((0.0..=1.0).contains(&measured));
        assert!(song_dir.join(FILE).is_file(), "persisted via durable");

        // Reloading returns the exact persisted value.
        assert_eq!(load(&song_dir).get(key), Some(measured));
    }

    #[test]
    fn stands_follows_grid_edits_missing_looks_and_the_picture() {
        let dir = jodel_testkit::TempDir::new("look-strengths-ready");
        let song_dir = crate::store::song::SongKey(42).folder(&dir.join("songs"));
        durable::create_dir_all(&song_dir).unwrap();
        let audio = dir.join("missing.wav");

        let recipe = crate::core::RhythmRecipe {
            methods: vec![jodel_rhythm::Method::Flux],
            stems: false,
        };
        let mut demo = jodel_looks::demo::Song::new(12.0, 120.0);
        demo.analysis.methods = vec![jodel_rhythm::Method::Flux];
        demo.analysis.stems = false;
        crate::work::rhythm::store(&song_dir, &demo.analysis, &demo.waveform).unwrap();

        let looks = jodel_looks::presets::all();
        let look_a = looks[0].clone();
        let look_b = looks[1].clone();
        let ready = |looks: &[Look], picture: Option<u64>| {
            let (a, w) = crate::work::rhythm::load(&song_dir, &recipe).unwrap();
            stands(
                &song_dir,
                looks,
                picture,
                curves_of(&song_dir, &a, &w, None),
            )
        };
        // Nothing kept yet: owed.
        assert!(!ready(std::slice::from_ref(&look_a), None));
        // Measured: done whatever the picture, and for the grey one.
        let (kept_a, kept_w) = crate::work::rhythm::load(&song_dir, &recipe).unwrap();
        let one = std::slice::from_ref(&look_a);
        prepare(&song_dir, &audio, &kept_a, Some(&kept_w), &[], one).unwrap();
        assert!(ready(one, None));
        let (_, grey_h) = grey_picture();
        assert!(ready(one, Some(*grey_h)));
        assert!(!ready(one, Some(grey_h.wrapping_add(1))));
        // A look not measured yet: owed.
        assert!(!ready(&[look_a.clone(), look_b], None));
        // A grid fixed by hand: other curves, owed.
        let mut shifted_beats = kept_a.beats.clone();
        if let Some(first) = shifted_beats.first_mut() {
            *first += 0.15;
        }
        let grid = crate::core::grid::Grid {
            beats: shifted_beats,
            downbeats: kept_a.downbeats.clone(),
        };
        crate::store::grids::save(&song_dir, &grid).unwrap();
        assert!(
            !ready(one, None),
            "grid.txt edit must invalidate curves_hash"
        );
    }

    /// A line that does not read is left out (measured again), the rest
    /// kept; a newer player's file is left as it is; only a file that is not
    /// one of them is broken.
    #[test]
    fn a_bad_line_costs_that_line_alone() {
        let good = "0000000000000011 0000000000000022 0000000000000033 0.500000 noir";
        let text = format!("{HEADER}\n{good}\nnot a line\n0 0 0 7.0 too strong\n");
        let Read::Table(table) = LookStrengths::from_text(&text) else {
            panic!("read");
        };
        assert_eq!(table.len(), 1);
        assert_eq!(table.get((0x11, 0x22, 0x33)), Some(0.5));
        let newer = format!("{HEADER_NAME}2\n{good}\n");
        assert_eq!(LookStrengths::from_text(&newer), Read::Newer);
        assert_eq!(LookStrengths::from_text("something else\n"), Read::Broken);
    }
    #[test]
    fn prepare_propagates_save_error() {
        let dir = jodel_testkit::TempDir::new("look-strengths-save-err");
        let song_dir = dir.join("song");
        // Block look-strengths.txt with a directory so durable::write_atomic fails.
        durable::create_dir_all(&song_dir.join(FILE)).unwrap();
        let audio = dir.join("missing.wav");
        let demo = jodel_looks::demo::Song::new(12.0, 120.0);
        let look = jodel_looks::presets::all()[0].clone();
        let res = prepare(
            &song_dir,
            &audio,
            &demo.analysis,
            Some(&demo.waveform),
            &[],
            std::slice::from_ref(&look),
        );
        assert!(res.is_err(), "save error must be propagated, not swallowed");
    }
}
