//! Each song's loudness as the karaoke plays it, for the game's sounds to
//! follow ([`crate::sfx::conductor::calibration`]): measured as the song is
//! prepared, in the step that takes it apart (its stems, [`Heard::Stems`]
//! told only once it is kept), and kept in the song's folder
//! ([`crate::store::song::LOUDNESS`], [`crate::store::cache::LOUDNESS`]).
//! A song is ready to sing only once it is, so the karaoke reads it in as
//! the song is sung ([`LoudnessReader`]) and never measures it there.
//!
//! What the karaoke plays is the song's stems, the voice at the Karaoke
//! tab's default level (the instrumental). It is measured as ITU-R BS.1770
//! has it ([`jodel_rhythm::loudness`]), the stems at their rate, as they
//! are separated ([`Feed`]: the analysis's stems thread,
//! `crate::work::rhythm`), or read through where they were kept before the
//! loudness was part of their step (the stems' step owed again for it
//! alone, [`measure_kept`]; never separated again for it). In the same
//! pass: its integrated loudness and its short-term loudness over time
//! (EBU Tech 3341, a window of 3 s every 100 ms), the course the game's
//! sounds follow made of both as the song is read in
//! ([`crate::sfx::conductor::calibration::Course`]). One measured from the
//! file (an older player's, before stems), from the stems at another
//! voice level, or kept in another schema version (version 1 had no
//! short-term curve) does not stand: measured again from the stems.
//!
//! The file, after its header: `lufs <integrated, or none>`, `from <what
//! was measured>`, `short <count>`, then the short-term values, LUFS to a
//! tenth (`-` for silence), ten to a line (a second each). It is read
//! only whole: every line there, the count matching, each value a
//! number or `-`, nothing after.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_playback::stems::{PerStem, Stem, RATE};
use jodel_rhythm::loudness::Meter;

use crate::core::Heard;
use crate::sfx::conductor::calibration::Course;
use crate::store::cache::LOUDNESS as SCHEMA;
use crate::store::pieces::registry::{self, LOUDNESS, LOUDNESS_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, single};
use crate::store::song::Songs;
use crate::work::outbox::Notify;
use crate::work::Latest;

/// A song's loudness as measured.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// Its integrated loudness, LUFS (none: silent).
    pub lufs: Option<f64>,
    /// Its short-term loudness, LUFS, one a step from its start
    /// ([`Meter::short_term`]; minus infinity: silence).
    pub short: Vec<f64>,
    /// The voice's level among the stems it was measured from, dB.
    pub voice_db: f64,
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
    let mut body = format!(
        "lufs {lufs}\nfrom stems voice {}\nshort {}\n",
        measured.voice_db,
        measured.short.len()
    );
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
/// value neither a number nor `-`; one measured from the file, an older
/// player's before the stems were part of a song's preparation).
pub fn from_text(text: &str) -> Option<Measured> {
    let mut lines = SCHEMA.body(text)?.lines();
    let lufs = match lines.next()?.strip_prefix("lufs ")? {
        "none" => None,
        l => Some(l.parse().ok().filter(|l: &f64| l.is_finite())?),
    };
    let voice_db = (lines.next()?.strip_prefix("from stems voice ")?)
        .parse()
        .ok()?;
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
    Some(Measured {
        lufs,
        short,
        voice_db,
    })
}

/// The loudness kept in the song's folder `song` where it stands by its
/// manifest (its stems and voice level as now; one kept before manifests:
/// by its own stamps, [`current`]), with whether it was kept before
/// manifests (to be taken over); an error where it cannot be read now.
fn kept(song: &Path) -> io::Result<Option<(Measured, bool)>> {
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

/// Whether `kept` still says what the karaoke plays of the song: measured
/// from its stems at the voice's default level.
fn current(kept: &Measured) -> bool {
    kept.voice_db == default_voice_db()
}

/// The loudness of the song in its folder `song` where one stands and
/// still says what the karaoke plays ([`current`]; one kept before
/// manifests too, only read: [`adopt`] takes it over); an error where it
/// cannot be read now (never measured again for that).
pub fn standing(song: &Path) -> io::Result<Option<Measured>> {
    Ok(kept(song)?.map(|(m, _)| m).filter(current))
}

/// The loudness of the song in its folder `song` kept before manifests
/// taken over as it is, where it still says what the karaoke plays
/// (never measured again for that); nothing else is written. The
/// analysis's threads' alone, with the rest of what they take over.
pub fn adopt(song: &Path) -> io::Result<()> {
    let Some((measured, true)) = kept(song)? else {
        return Ok(());
    };
    if !current(&measured) {
        return Ok(());
    }
    let world = SongWorld::of(song);
    let file = (&LOUDNESS_FILE, crate::store::song::LOUDNESS);
    let how = "loudness.txt kept before manifests";
    let reads = |b: &[u8]| from_text(&String::from_utf8_lossy(b)).is_some();
    single::adopt(song, registry::piece(LOUDNESS), file, &world, reads, how).map(|_| ())
}

/// `measured` kept in the song's folder `song`, durably: committed as the
/// song's piece, made of the stems kept there now.
pub fn store(song: &Path, measured: &Measured) -> io::Result<()> {
    let digests = check::digests(registry::piece(LOUDNESS), &SongWorld::of(song))?;
    let text = to_text(measured);
    single::write(
        song,
        registry::piece(LOUDNESS),
        &LOUDNESS_FILE,
        &digests,
        text.as_bytes(),
        (crate::store::song::LOUDNESS, None),
    )
}

/// The loudness of stems as they come, the voice at the Karaoke tab's
/// default level: what the karaoke plays.
pub struct Feed {
    meter: Meter,
    /// The voice's gain.
    voice: f32,
    left: Vec<f32>,
    right: Vec<f32>,
}

/// What clippy asks of a `new` with no arguments (`new_without_default`).
impl Default for Feed {
    fn default() -> Feed {
        Feed::new()
    }
}

impl Feed {
    /// A feed at the stems' rate, nothing taken yet.
    pub fn new() -> Feed {
        Feed {
            meter: Meter::new(RATE),
            voice: crate::core::desk::taper::gain(default_voice_db()) as f32,
            left: Vec::new(),
            right: Vec::new(),
        }
    }

    /// The next frames of the stems (each stem's left and right, the same
    /// length), in order from the song's start.
    pub fn take(&mut self, stems: &PerStem<[&[f32]; 2]>) {
        let n = stems[Stem::Bass][0].len();
        for (side, out) in [&mut self.left, &mut self.right].into_iter().enumerate() {
            out.clear();
            out.resize(n, 0.0);
            for (s, stem) in stems.iter() {
                let gain = if s == Stem::Vocals { self.voice } else { 1.0 };
                if gain == 0.0 {
                    continue;
                }
                for (o, x) in out.iter_mut().zip(stem[side]) {
                    *o += gain * x;
                }
            }
        }
        self.meter.push(&self.left, &self.right);
    }

    /// The loudness of all it took.
    pub fn finish(self) -> Measured {
        Measured {
            lufs: self.meter.integrated(),
            short: self.meter.short_term(),
            voice_db: default_voice_db(),
        }
    }

    /// The loudness of all it took, kept in the song's folder `song` (the
    /// stems kept there now are what it was measured from) and noted in
    /// the trace; one not kept is noted too (the song's preparation owes
    /// it again).
    pub fn keep(self, song: &Path) {
        let measured = self.finish();
        match store(song, &measured) {
            Ok(()) => note(song, &measured, "as the stems were taken"),
            Err(e) => crate::trace::note(format!("loudness: not kept for {}: {e}", song.display())),
        }
    }
}

/// `measured` of the song in `song` noted in the trace, `how` it was.
fn note(song: &Path, m: &Measured, how: &str) {
    let range = jodel_rhythm::loudness::range(&m.short).map_or_else(
        || "no range".to_owned(),
        |(low, high)| format!("{low:.1} to {high:.1} LUFS short-term"),
    );
    let lufs = m
        .lufs
        .map_or_else(|| "silence".to_owned(), |l| format!("{l:.1} LUFS"));
    crate::trace::note(format!(
        "loudness: {} at {lufs} as played, {range}, {how}",
        song.display()
    ));
}

/// The stems kept in the song's folder `song` read through for their
/// loudness alone, and it kept: the stems' step owed again for it (stems
/// kept before it was part of the step; never separated again), `report`
/// told that it is under way ([`Heard::Measuring`]) and, once kept, of the
/// stems ([`Heard::Stems`]). An error where the stems cannot be read now
/// or it cannot be kept.
pub fn measure_kept(song: &Path, report: &dyn Fn(Heard)) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    let mut file =
        crate::store::stems::open(song).ok_or_else(|| "its stems are not kept".to_owned())?;
    report(Heard::Measuring);
    let mut feed = Feed::new();
    crate::store::stems::read_through(&mut file, RATE as usize * 10, |_, stems| {
        feed.take(stems);
        Ok(())
    })?;
    let measured = feed.finish();
    store(song, &measured).map_err(|e| format!("its loudness could not be kept: {e}"))?;
    let how = format!(
        "the stems kept read for it in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    note(song, &measured, &how);
    report(Heard::Stems);
    Ok(measured)
}

/// A song's loudness read in, as the course the game's sounds follow over
/// it (none: none stands for it, or it could not be read).
pub struct Found {
    /// The song.
    pub path: PathBuf,
    /// The course over it.
    pub course: Option<Arc<Course>>,
}

/// The thread reading songs' loudness in, as measured when each was
/// prepared, the last asked for at a time ([`Latest`]).
pub struct LoudnessReader(Latest<PathBuf, Found>);

impl LoudnessReader {
    /// A reader of the songs' folders in `songs` (none: nothing kept, so
    /// nothing read), calling `notify` as each is read.
    pub fn new(songs: Option<Songs>, notify: Notify) -> LoudnessReader {
        LoudnessReader(Latest::new(
            move || move |path| read(songs.as_ref(), path),
            notify,
        ))
    }

    /// The loudness wanted for `path` (asked once in a row).
    pub fn want(&mut self, path: &Path) {
        self.0.want(|a| a == path, || path.to_owned());
    }

    /// A loudness read since the last call, if one was.
    pub fn take(&self) -> Option<Found> {
        self.0.take()
    }
}

/// `path`'s loudness as kept in its folder in `songs`.
fn read(songs: Option<&Songs>, path: PathBuf) -> Found {
    let folder = songs.and_then(|s| Some(s.folder_of(s.lookup(&path)?)));
    let course = match folder.as_deref().map(standing) {
        Some(Ok(Some(m))) => Some(Arc::new(m.course())),
        Some(Err(e)) => {
            crate::trace::note(format!("loudness: {} not read: {e}", path.display()));
            None
        }
        Some(Ok(None)) | None => {
            crate::trace::note(format!("loudness: none kept for {}", path.display()));
            None
        }
    };
    Found { path, course }
}

#[cfg(test)]
mod tests;
