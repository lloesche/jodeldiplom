//! Precomputed look strengths ([`jodel_looks::guard::strength`]) for a song,
//! measured in background preparation and persisted in the song's folder via
//! `durable` (`look-strengths.txt`), so Karaoke playback only loads and draws
//! without spawning CPU shader-emulation threads or resizing full-res covers on
//! the UI thread.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use jodel_looks::render::Image;
use jodel_looks::{Curves, Look};
use jodel_rhythm::waveform::Waveform;
use jodel_rhythm::Analysis;
use xxhash_rust::xxh3::Xxh3;

use crate::store::mover;
use crate::work::art;

/// The file in a song's folder holding precomputed look strengths.
pub const FILE: &str = "look-strengths.txt";

/// The size of a song's picture made small for look guard measurement.
pub const MEASURED: (usize, usize) = (48, 27);

/// Header prefix and format version of [`FILE`].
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

    /// Any precomputed strength for `look_hash` and `curves_hash` (used while a
    /// song's cover art is still decoding on frame 0 so Karaoke playback does
    /// not dip or spawn measurement threads).
    pub fn get_for_look(&self, look: u64, curves: u64) -> Option<f32> {
        self.entries
            .iter()
            .find(|&(&(l, _, c), _)| l == look && c == curves)
            .map(|(_, &(s, _))| s)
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

    /// Parses [`FILE`] text. Returns an empty table on unknown version or
    /// malformed header, and skips any malformed lines.
    pub fn from_text(text: &str) -> LookStrengths {
        let mut lines = text.lines();
        if lines.next() != Some(HEADER) {
            return LookStrengths::default();
        }
        let mut out = LookStrengths::default();
        for line in lines {
            let mut parts = line.splitn(5, ' ');
            let (Some(lk), Some(pic), Some(cv), Some(strength)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let id = parts.next().unwrap_or_default();
            let (Ok(lk), Ok(pic), Ok(cv), Ok(strength)) = (
                u64::from_str_radix(lk, 16),
                u64::from_str_radix(pic, 16),
                u64::from_str_radix(cv, 16),
                strength.parse::<f32>(),
            ) else {
                continue;
            };
            if strength.is_finite() && (0.0..=1.0).contains(&strength) {
                out.entries.insert((lk, pic, cv), (strength, id.to_owned()));
            }
        }
        out
    }
}

/// Content hash of every field of `look` that affects `Look::check()` and
/// `guard::strength()`.
pub fn look_hash(look: &Look) -> u64 {
    let mut h = Xxh3::new();
    h.update(b"look-v1\0");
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

/// Content hash of the analysis and waveform inputs that build a song's
/// `jodel_looks::Curves`.
pub fn curves_hash(analysis: Option<&Analysis>, waveform: Option<&Waveform>) -> u64 {
    let mut h = Xxh3::new();
    h.update(b"curves-v1\0");
    match analysis {
        None => h.update(&[0]),
        Some(a) => {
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
                Some(k) => {
                    h.update(&[1, k.class]);
                }
            }
        }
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

/// Loads persisted look strengths from a song's folder (empty if missing or
/// unreadable).
pub fn load(song: &Path) -> LookStrengths {
    let Ok(bytes) = mover::read(&song.join(FILE)) else {
        return LookStrengths::default();
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return LookStrengths::default();
    };
    LookStrengths::from_text(text)
}

/// Persists `strengths` into `song`'s folder atomically via `durable`.
pub fn save(song: &Path, strengths: &LookStrengths) -> io::Result<()> {
    let path = mover::current(&song.join(FILE));
    durable::write_atomic(&path, strengths.to_text().as_bytes())
}

/// Every distinct look named by any theme (`Theme::look`), resolved from the
/// user's kept looks in `looks_dir` (if any) over the built-in presets.
pub fn theme_looks(looks_dir: Option<&Path>) -> Vec<Look> {
    let ids: Vec<&str> = crate::theme::THEMES.iter().filter_map(|t| t.look).collect();
    if ids.is_empty() {
        return Vec::new();
    }
    let kept = looks_dir
        .map(crate::store::looks::load_all)
        .unwrap_or_default();
    let presets = jodel_looks::presets::all();
    let mut out = Vec::new();
    for id in ids {
        if out.iter().any(|l: &Look| l.id == id) {
            continue;
        }
        if let Some(look) = kept
            .iter()
            .find(|l| l.id == id)
            .or_else(|| presets.iter().find(|l| l.id == id))
        {
            out.push(look.clone());
        }
    }
    out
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

/// Ensures every look in `looks` has a precomputed strength for the song in
/// `song` (`audio_path`, `analysis`, `waveform`), measuring only missing
/// entries on the calling background thread and persisting atomically via
/// `durable`.
pub fn prepare(
    song: &Path,
    audio_path: &Path,
    analysis: &Analysis,
    waveform: Option<&Waveform>,
    looks: &[Look],
) -> LookStrengths {
    let mut strengths = load(song);
    if looks.is_empty() {
        return strengths;
    }
    let (picture, pic_hash) = small_picture_of(audio_path);
    let cv_hash = curves_hash(Some(analysis), waveform);
    let missing: Vec<(u64, &Look)> = looks
        .iter()
        .map(|l| (look_hash(l), l))
        .filter(|&(lk, _)| strengths.get((lk, pic_hash, cv_hash)).is_none())
        .collect();
    if missing.is_empty() {
        return strengths;
    }
    let bars: Vec<f64> = analysis
        .downbeats
        .iter()
        .filter_map(|&i| analysis.beats.get(i).copied())
        .collect();
    let sections = waveform.map_or_else(Vec::new, |w| {
        crate::gui::backdrop::music::sections(&w.mix, &bars)
    });
    let curves = Curves::new(analysis, waveform, &sections, &[]);
    let mut changed = false;
    for (lk, look) in missing {
        let checked = look.check();
        let s = jodel_looks::guard::strength(&checked, &picture, Some(&curves));
        changed |= strengths.insert((lk, pic_hash, cv_hash), s, look.id.clone());
    }
    if changed {
        if let Err(e) = save(song, &strengths) {
            crate::trace::note(format_args!(
                "look-strengths: {}: not kept: {e}",
                song.display()
            ));
        }
    }
    strengths
}

/// Records one measured strength into `song`'s persisted table atomically via
/// `durable`.
pub fn record(song: &Path, key: StrengthKey, strength: f32, look_id: &str) {
    let mut strengths = load(song);
    if strengths.insert(key, strength, look_id.to_owned()) {
        let _ = save(song, &strengths);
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
        assert_eq!(loaded.get_for_look(0x11, 0x33), Some(0.8));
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
            curves_hash(Some(&song_a.analysis), Some(&song_a.waveform)),
            curves_hash(Some(&song_b.analysis), Some(&song_b.waveform))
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

        let strengths = prepare(
            &song_dir,
            &audio,
            &demo.analysis,
            Some(&demo.waveform),
            std::slice::from_ref(&look),
        );
        assert_eq!(strengths.len(), 1);
        let (_, grey_h) = grey_picture();
        let key = (
            look_hash(&look),
            *grey_h,
            curves_hash(Some(&demo.analysis), Some(&demo.waveform)),
        );
        let measured = strengths.get(key).expect("strength measured");
        assert!((0.0..=1.0).contains(&measured));
        assert!(song_dir.join(FILE).is_file(), "persisted via durable");

        // Reloading returns the exact persisted value.
        assert_eq!(load(&song_dir).get(key), Some(measured));
    }
}
