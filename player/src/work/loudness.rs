//! Each song's loudness as the karaoke plays it, for the game's sounds to
//! follow ([`crate::sfx::conductor::calibration`]): measured once, on a
//! thread of its own (never the audio's, never holding up play), when a
//! song is sung with the game on and has none kept, and kept in the song's
//! folder ([`crate::store::song::LOUDNESS`], [`crate::store::cache::LOUDNESS`]).
//! Nothing else is analysed again for it.
//!
//! What the karaoke plays is the song's stems, the voice at the Karaoke
//! tab's default level (the instrumental) where they are kept; else the
//! file as it is, which is what plays without stems. It is measured as
//! ITU-R BS.1770 has it ([`jodel_rhythm::loudness`]): the kept stems at
//! their rate, else the file at its own (a mono one on both sides). In the
//! same pass: its integrated loudness and its short-term loudness over
//! time (EBU Tech 3341, a window of 3 s every 100 ms), the course the
//! game's sounds follow made of both as the song is found
//! ([`crate::sfx::conductor::calibration::Course`]). One measured from the
//! file is measured again once the song's stems are kept, and one from
//! the stems again when the voice's default level is another; a file kept
//! in another schema version (version 1 had no short-term curve) is
//! measured again and written over.
//!
//! The file, after its header: `lufs <integrated, or none>`, `from <what
//! was measured>`, `short <count>`, then the short-term values, LUFS to a
//! tenth (`-` for silence), ten to a line (a second each). It is read
//! only whole: every line there, the count matching, each value a
//! number or `-`, nothing after.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_playback::stems::{Stem, RATE};
use jodel_rhythm::loudness::Meter;

use crate::sfx::conductor::calibration::Course;
use crate::store::cache::LOUDNESS as SCHEMA;
use crate::store::pieces::registry::{self, LOUDNESS, LOUDNESS_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, single};
use crate::store::song::Songs;
use crate::work::outbox::Notify;
use crate::work::Latest;

/// What a song's loudness was measured from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Played {
    /// Its stems, the voice at this level (dB).
    Stems {
        /// The voice's level.
        voice_db: f64,
    },
    /// The file as it is.
    File,
}

/// A song's loudness as measured.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// Its integrated loudness, LUFS (none: silent).
    pub lufs: Option<f64>,
    /// Its short-term loudness, LUFS, one a step from its start
    /// ([`Meter::short_term`]; minus infinity: silence).
    pub short: Vec<f64>,
    /// What it was measured from.
    pub from: Played,
}

impl Measured {
    /// The course the game's sounds follow over the song.
    pub fn course(&self) -> Course {
        Course::of(self.lufs, &self.short)
    }
}

/// Short-term values a line of the file (a second's).
const A_LINE: usize = 10;

/// The voice's level the karaoke plays a song at as it starts: the Karaoke
/// tab's default (dB).
pub fn default_voice_db() -> f64 {
    crate::core::sliders::voice_db(crate::config::Config::default().karaoke_voice)
}

/// `measured` as the file holds it, its header in front.
pub fn to_text(measured: &Measured) -> String {
    let lufs = measured
        .lufs
        .map_or_else(|| "none".to_owned(), |l| format!("{l:.3}"));
    let from = match measured.from {
        Played::Stems { voice_db } => format!("stems voice {voice_db}"),
        Played::File => "file".to_owned(),
    };
    let mut body = format!("lufs {lufs}\nfrom {from}\nshort {}\n", measured.short.len());
    for line in measured.short.chunks(A_LINE) {
        for (k, l) in line.iter().enumerate() {
            let sep = if k == 0 { "" } else { " " };
            // Writing to a string cannot fail.
            let _ = if l.is_finite() {
                write!(body, "{sep}{l:.1}")
            } else {
                write!(body, "{sep}-")
            };
        }
        body.push('\n');
    }
    SCHEMA.wrap(&body)
}

/// The loudness in a file's `text`: none for another schema version, or
/// one not read whole (a line missing or more, a count not the values', a
/// value neither a number nor `-`).
pub fn from_text(text: &str) -> Option<Measured> {
    let mut lines = SCHEMA.body(text)?.lines();
    let lufs = match lines.next()?.strip_prefix("lufs ")? {
        "none" => None,
        l => Some(l.parse().ok().filter(|l: &f64| l.is_finite())?),
    };
    let from = match lines.next()?.strip_prefix("from ")? {
        "file" => Played::File,
        stems => Played::Stems {
            voice_db: stems.strip_prefix("stems voice ")?.parse().ok()?,
        },
    };
    let count: usize = lines.next()?.strip_prefix("short ")?.parse().ok()?;
    let mut short = Vec::with_capacity(count.min(1 << 20));
    for _ in 0..count.div_ceil(A_LINE) {
        let line = lines.next()?;
        let before = short.len();
        for v in line.split(' ') {
            short.push(match v {
                "-" => f64::NEG_INFINITY,
                v => v.parse().ok().filter(|l: &f64| l.is_finite())?,
            });
        }
        if short.len() - before != A_LINE.min(count - before) {
            return None;
        }
    }
    if lines.next().is_some() {
        return None;
    }
    Some(Measured { lufs, short, from })
}

/// The loudness kept in the song's folder `song` where it stands by its
/// manifest (its stems and voice level as now; one kept before manifests:
/// by its own stamps, [`current`]), with whether it was kept before
/// manifests (to be taken over); an error where it cannot be read now.
fn kept(song: &Path) -> std::io::Result<Option<(Measured, bool)>> {
    let before = crate::store::song::LOUDNESS;
    let world = SongWorld::of(song);
    let Some(kept) = single::standing(
        song,
        registry::piece(LOUDNESS),
        &LOUDNESS_FILE,
        before,
        &world,
    )?
    else {
        return Ok(None);
    };
    let measured = from_text(&String::from_utf8_lossy(&kept.bytes));
    Ok(measured.map(|m| (m, kept.manifest.is_none())))
}

/// The loudness kept in the song's folder `song`, where there is one of
/// this version that stands.
pub fn load(song: &Path) -> Option<Measured> {
    kept(song).ok().flatten().map(|(m, _)| m)
}

/// `measured` kept in the song's folder `song`, durably: committed as the
/// song's piece (taken over as `adopted` says, if it was).
fn commit(song: &Path, measured: &Measured, adopted: Option<&str>) -> std::io::Result<()> {
    let digests = check::digests(registry::piece(LOUDNESS), &SongWorld::of(song))?;
    let text = to_text(measured);
    let before = (crate::store::song::LOUDNESS, adopted);
    single::write(
        song,
        registry::piece(LOUDNESS),
        &LOUDNESS_FILE,
        &digests,
        text.as_bytes(),
        before,
    )
}

/// `measured` kept in the song's folder `song`, durably.
pub fn store(song: &Path, measured: &Measured) -> std::io::Result<()> {
    commit(song, measured, None)
}
/// Whether `kept` still says what the karaoke plays of the song: measured
/// from its stems at the voice's default level, or from the file while no
/// stems are kept.
fn current(kept: &Measured, stems_kept: bool) -> bool {
    match kept.from {
        Played::Stems { voice_db } => voice_db == default_voice_db(),
        Played::File => !stems_kept,
    }
}

/// The loudness of the stems in `file`, the voice at `voice` (a gain).
fn of_stems(
    file: &mut jodel_playback::stem_file::StemFile,
    voice: f32,
) -> Result<Measured, String> {
    let mut meter = Meter::new(RATE);
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < file.frames() {
        let stems = file
            .read(at, RATE as usize * 10)
            .map_err(|e| e.to_string())?;
        let n = stems[Stem::Bass][0].len();
        if n == 0 {
            break;
        }
        at += n as u64;
        for (side, out) in [&mut left, &mut right].into_iter().enumerate() {
            out.clear();
            out.resize(n, 0.0);
            for (s, stem) in stems.iter() {
                let gain = if s == Stem::Vocals { voice } else { 1.0 };
                for (o, x) in out.iter_mut().zip(&stem[side]) {
                    *o += gain * x;
                }
            }
        }
        meter.push(&left, &right);
    }
    Ok(Measured {
        lufs: meter.integrated(),
        short: meter.short_term(),
        from: Played::Stems {
            voice_db: default_voice_db(),
        },
    })
}

/// The loudness of the file `path` as it is, at its own rate, read from
/// `input`.
fn of_file(path: &Path, input: jodel_playback::Input) -> Result<Measured, String> {
    let mut source = jodel_playback::Source::open_input(path, input).map_err(|e| e.to_string())?;
    source.make_stereo();
    let mut meter = Meter::new(source.info().rate);
    // The decoder's samples are in 24-bit units.
    let scale = 1.0 / jodel_dsp::FULL_SCALE;
    let (mut block, mut left, mut right) = (Vec::new(), Vec::new(), Vec::new());
    loop {
        block.clear();
        let frames = source
            .read_unquantized(&mut block)
            .map_err(|e| e.to_string())?;
        if frames == 0 {
            break;
        }
        left.clear();
        right.clear();
        for frame in block.as_chunks::<2>().0 {
            left.push((frame[0] * scale) as f32);
            right.push((frame[1] * scale) as f32);
        }
        meter.push(&left, &right);
    }
    Ok(Measured {
        lufs: meter.integrated(),
        short: meter.short_term(),
        from: Played::File,
    })
}

/// The loudness of `path` as the karaoke plays it: kept in its folder in
/// the songs' folder `songs` while it still says so ([`current`]), else
/// measured and kept (none: nothing kept, no stems read).
pub fn loudness_of(songs: Option<&Songs>, path: &Path) -> Result<Measured, String> {
    // A song the index does not know: read once, its bytes kept (in
    // `input`) only while the file itself may be measured.
    let found = songs.and_then(|s| s.find_for_work(path));
    let (song, input) = found.unzip();
    let song = song.as_deref();
    let stems_kept = song.is_some_and(crate::store::stems::is_kept);
    // Not read now: not measured again for that.
    let found = (song.map(kept).transpose())
        .map_err(|e| format!("its loudness could not be read now: {e}"))?;
    if let (Some((measured, before)), Some(song)) = (found.flatten(), song) {
        if current(&measured, stems_kept) {
            if before {
                let world = SongWorld::of(song);
                let file = (&LOUDNESS_FILE, crate::store::song::LOUDNESS);
                let how = "loudness.txt kept before manifests";
                let stands = |b: &[u8]| from_text(&String::from_utf8_lossy(b)).is_some();
                if let Err(e) =
                    single::adopt(song, registry::piece(LOUDNESS), file, &world, stands, how)
                {
                    crate::trace::note(format!(
                        "loudness: not taken over for {}: {e}",
                        path.display()
                    ));
                }
            }
            return Ok(measured);
        }
    }
    let kept_stems = song.and_then(|s| crate::store::stems::open_waiting(s, path));
    let measured = match kept_stems {
        Some(mut file) => {
            drop(input);
            let voice = crate::core::desk::taper::gain(default_voice_db()) as f32;
            of_stems(&mut file, voice)?
        }
        None => of_file(path, input.unwrap_or_default())?,
    };
    if let Some(song) = song {
        if let Err(e) = store(song, &measured) {
            crate::trace::note(format!("loudness: not kept for {}: {e}", path.display()));
        }
    }
    Ok(measured)
}
/// A song's loudness found, as the course the game's sounds follow over
/// it (flat at the reference: silent, or not read).
pub struct Found {
    /// The song.
    pub path: PathBuf,
    /// The course over it.
    pub course: Arc<Course>,
}

/// The thread measuring songs' loudness, the last asked for at a time
/// ([`Latest`]).
pub struct LoudnessWorker(Latest<PathBuf, Found>);

impl LoudnessWorker {
    /// A worker reading and keeping in the songs' folders in `songs` (none:
    /// nothing kept), calling `notify` as each is done.
    pub fn new(songs: Option<Songs>, notify: Notify) -> LoudnessWorker {
        LoudnessWorker(Latest::new(
            move || move |path| measure(songs.as_ref(), path),
            notify,
        ))
    }

    /// The loudness wanted for `path` (asked once in a row).
    pub fn want(&mut self, path: &Path) {
        self.0.want(|a| a == path, || path.to_owned());
    }

    /// A loudness found since the last call, if one was.
    pub fn take(&self) -> Option<Found> {
        self.0.take()
    }
}

/// `path`'s loudness, read or measured and kept in its folder in `songs`.
fn measure(songs: Option<&Songs>, path: PathBuf) -> Found {
    let started = std::time::Instant::now();
    let course = match loudness_of(songs, &path) {
        Ok(m) => {
            let range = jodel_rhythm::loudness::range(&m.short).map_or_else(
                || "no range".to_owned(),
                |(low, high)| format!("{low:.1} to {high:.1} LUFS short-term"),
            );
            crate::trace::note(format!(
                "loudness: {} at {} as played, {range} ({:?}), in {:.1} s",
                path.display(),
                m.lufs
                    .map_or_else(|| "silence".to_owned(), |l| format!("{l:.1} LUFS")),
                m.from,
                started.elapsed().as_secs_f64()
            ));
            m.course()
        }
        Err(e) => {
            crate::trace::note(format!("loudness: none for {}: {e}", path.display()));
            Course::flat(None)
        }
    };
    Found {
        path,
        course: Arc::new(course),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kept loudness reads back as it was written (its curve to a tenth
    /// of a LU, silence as silence), at any count of values, a line short
    /// or full; one not whole, or of version 1 (no curve), is not read.
    #[test]
    fn a_kept_loudness_reads_back_and_says_what_it_was_measured_from() {
        let ninf = f64::NEG_INFINITY;
        let curve = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|k| {
                    if k % 7 == 3 {
                        ninf
                    } else {
                        (k as f64 - 300.0) / 10.0
                    }
                })
                .collect()
        };
        for n in [0, 1, 9, 10, 11, 20, 1_234] {
            for measured in [
                Measured {
                    lufs: Some(-14.96),
                    short: curve(n),
                    from: Played::Stems { voice_db: ninf },
                },
                Measured {
                    lufs: None,
                    short: curve(n),
                    from: Played::File,
                },
            ] {
                assert_eq!(from_text(&to_text(&measured)), Some(measured));
            }
        }
        let tenths = Measured {
            lufs: Some(-9.0),
            short: vec![-12.34, -12.36],
            from: Played::File,
        };
        let read = from_text(&to_text(&tenths)).unwrap();
        assert_eq!(read.short, [-12.3, -12.4]);
        assert_eq!(from_text("lufs -9.0\nfrom file\n"), None);
        let v1 = crate::store::cache::Schema::cache("loudness", 1);
        assert_eq!(from_text(&v1.wrap("lufs -9.000\nfrom file\n")), None);
        // Not whole: a value missing, one more, a line too many, a word.
        let text = to_text(&Measured {
            short: curve(12),
            ..tenths
        });
        for broken in [
            text.replace(" -28.9\n", "\n"),
            text.replace("-29.1", "-29.1 -1.0"),
            format!("{text}-3.0\n"),
            text.replace("-29.5", "loud"),
            text.replace("short 12", "short 13"),
            text.replace("short 12", "short 11"),
            text.replace("-29.5", "NaN"),
        ] {
            assert_ne!(broken, text);
            assert_eq!(from_text(&broken), None, "{broken}");
        }
    }

    /// A loudness kept in version 1 (no curve) is measured again, its
    /// curve with it, and written over in this version.
    #[test]
    fn a_loudness_of_the_old_version_is_measured_again() {
        let dir = jodel_testkit::TempDir::new("loudness-v1");
        let song = dir.join("noise.wav");
        let samples: Vec<i16> = (0..5 * 48_000)
            .map(|i| ((i * 7919) % 2001 - 1000) as i16)
            .collect();
        durable::write_atomic(&song, &jodel_dsp::wav::pcm16(48_000, 1, &samples)).unwrap();
        let songs = Songs::open(dir.join("songs"));
        let folder = songs.folder(&song).unwrap();
        let v1 = crate::store::cache::Schema::cache("loudness", 1);
        let legacy = folder.join(crate::store::song::LOUDNESS);
        durable::write_atomic(&legacy, v1.wrap("lufs -10.000\nfrom file\n").as_bytes()).unwrap();
        let m = loudness_of(Some(&songs), &song).unwrap();
        assert_ne!(m.lufs, Some(-10.0), "measured again");
        // Five seconds: 50 steps, 21 windows of 3 s.
        assert_eq!(m.short.len(), 21);
        let kept = load(&folder).unwrap();
        assert_eq!(kept.short.len(), 21);
        assert!((kept.lufs.unwrap() - m.lufs.unwrap()).abs() < 1e-3);
    }

    /// One from the file holds while no stems are kept; one from the stems
    /// while the voice's default level is the one it was measured at.
    #[test]
    fn a_kept_loudness_is_measured_again_when_it_no_longer_says_what_plays() {
        let file = Measured {
            lufs: Some(-9.0),
            short: Vec::new(),
            from: Played::File,
        };
        assert!(current(&file, false));
        assert!(!current(&file, true));
        let stems = |voice_db| Measured {
            lufs: Some(-11.0),
            short: Vec::new(),
            from: Played::Stems { voice_db },
        };
        assert!(current(&stems(default_voice_db()), true));
        assert!(!current(&stems(-6.0), true));
    }

    /// A song is measured from its file (no stems kept), kept, and read
    /// back from its file in the folder after.
    #[test]
    fn a_song_is_measured_once_and_kept() {
        let dir = jodel_testkit::TempDir::new("loudness");
        let song = dir.join("sine.wav");
        // Five seconds of a stereo sine at 1 kHz peaking at -20 dBFS, as
        // 16-bit WAV.
        let frames: u32 = 5 * 48_000;
        let samples: Vec<i16> = (0..frames)
            .flat_map(|i| {
                let x = 0.1 * (std::f64::consts::TAU * 1_000.0 * f64::from(i) / 48_000.0).sin();
                let s = (x * 32_767.0).round() as i16;
                [s, s]
            })
            .collect();
        durable::write_atomic(&song, &jodel_dsp::wav::pcm16(48_000, 2, &samples)).unwrap();
        let songs = Songs::open(dir.join("songs"));
        // Read once, for its key and its measuring: gone right after.
        songs.after_read(|path| std::fs::remove_file(path).unwrap());
        let m = loudness_of(Some(&songs), &song).unwrap();
        assert!(!song.exists());
        assert_eq!(m.from, Played::File);
        assert!((m.lufs.unwrap() + 20.0).abs() < 0.05, "{m:?}");
        let [(_, key)] = songs.known()[..] else {
            panic!("one song known");
        };
        let kept = load(&songs.folder_of(key)).unwrap();
        assert_eq!(kept.from, m.from);
        assert!(
            (kept.lufs.unwrap() - m.lufs.unwrap()).abs() < 1e-3,
            "{kept:?}"
        );
    }
    /// The karaoke's voice level other than the loudness was measured at:
    /// the loudness alone is measured again; the yardstick beside it stays
    /// as it was, byte for byte.
    #[test]
    fn voice_level_remeasures_only_loudness() {
        use crate::store::pieces::commit::manifest_path;
        use crate::store::pieces::registry::{LOUDNESS as PIECE, SHINE};
        let dir = jodel_testkit::TempDir::new("loudness-voice");
        let song = dir.join("noise.wav");
        let samples: Vec<i16> = (0..48_000)
            .map(|i| ((i * 7919) % 2001 - 1000) as i16)
            .collect();
        durable::write_atomic(&song, &jodel_dsp::wav::pcm16(48_000, 1, &samples)).unwrap();
        let songs = Songs::open(dir.join("songs"));
        let m = loudness_of(Some(&songs), &song).unwrap();
        let folder = songs.folder(&song).unwrap();
        let reference = crate::core::shine::Reference {
            phrases: vec![None],
        };
        crate::work::shine::store(&folder, "k", &reference).unwrap();
        let shine = std::fs::read_to_string(manifest_path(&folder, SHINE)).unwrap();
        assert!(load(&folder).is_some());
        // As the setting changed would leave it: measured at another level.
        let file = manifest_path(&folder, PIECE);
        let text = std::fs::read_to_string(&file).unwrap();
        let mut other = crate::store::pieces::Manifest::from_text(&text).unwrap();
        let level = other
            .inputs
            .iter_mut()
            .find(|i| i.view == "voice-db/1")
            .unwrap();
        level.digest = crate::store::pieces::Digest::Xxh3(crate::store::pieces::Hash::of(b"-6"));
        durable::write_atomic(&file, other.to_text().as_bytes()).unwrap();
        assert!(load(&folder).is_none(), "to be measured again");
        let again = loudness_of(Some(&songs), &song).unwrap();
        assert_eq!(again.lufs.map(f64::to_bits), m.lufs.map(f64::to_bits));
        assert!(load(&folder).is_some());
        assert_eq!(
            std::fs::read_to_string(manifest_path(&folder, SHINE)).unwrap(),
            shine
        );
        assert!(crate::work::shine::load(&folder, "k").is_some());
    }

    /// A loudness kept before manifests that still says what plays is
    /// taken over as it is (not measured again), under its hash's name.
    #[test]
    fn loudness_kept_before_manifests_is_taken_over() {
        use crate::store::pieces::commit;
        use crate::store::pieces::registry::LOUDNESS as PIECE;
        let dir = jodel_testkit::TempDir::new("loudness-before");
        let song = dir.join("noise.wav");
        let samples: Vec<i16> = (0..48_000)
            .map(|i| ((i * 7919) % 2001 - 1000) as i16)
            .collect();
        durable::write_atomic(&song, &jodel_dsp::wav::pcm16(48_000, 1, &samples)).unwrap();
        let songs = Songs::open(dir.join("songs"));
        let folder = songs.folder(&song).unwrap();
        let before = Measured {
            lufs: Some(-10.0),
            short: vec![-10.0; 3],
            from: Played::File,
        };
        let legacy = folder.join(crate::store::song::LOUDNESS);
        durable::write_atomic(&legacy, to_text(&before).as_bytes()).unwrap();
        let m = loudness_of(Some(&songs), &song).unwrap();
        assert_eq!(m.lufs, Some(-10.0), "not measured again");
        let kept = commit::read(&folder, PIECE).unwrap().unwrap();
        assert!(kept.adopted.is_some());
        assert!(!legacy.exists());
        assert_eq!(load(&folder).map(|m| m.lufs), Some(Some(-10.0)));
    }
}
