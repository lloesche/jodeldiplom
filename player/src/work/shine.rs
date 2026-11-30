//! The original singer's phrases (the reference vocal, measured:
//! [`crate::core::shine::reference`]) for
//! the song in Karaoke mode, worked out on a thread of their own (never
//! the audio's, never holding up play) and kept in the song's folder
//! ([`crate::store::song::SHINE`], [`crate::store::cache::SHINE`]) with
//! what they were measured for (a hash of its words as timed and its
//! melody: [`key`]); read only for those, in the schema's version and the
//! measuring's ([`from_text`]: one of another is measured again, its file
//! written over). A song without them has no shine until they come.
//!
//! The voice is the vocals of the song's kept stems, at their rate; a
//! song without kept stems is separated for it (on the GPU, its voice at
//! 16 kHz), as its words were timed.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::Lyrics;
use jodel_rhythm::waveform::Waveform;

use crate::core::shine::reference::Original;
use crate::core::shine::Reference;
use crate::core::singing::Notes;
use crate::store::cache::SHINE;
use crate::store::song::Songs;
use crate::work::outbox::Notify;
use crate::work::Latest;

/// What starts the line of what a reference was measured for.
const FOR: &str = "for";

/// A reference measured for `key` as the file holds it, its header in
/// front.
pub fn to_text(key: &str, reference: &Reference) -> String {
    SHINE.wrap(&format!("{FOR} {key}\n{}", reference.to_text()))
}

/// The reference in a file's `text`, when measured for `key`: none for
/// another key or schema version, one measured another way, or one not
/// read.
pub fn from_text(key: &str, text: &str) -> Option<Reference> {
    let (first, rest) = SHINE.body(text)?.split_once('\n')?;
    (first == format!("{FOR} {key}"))
        .then(|| Reference::from_text(rest))
        .flatten()
}

/// What a song's reference is measured for: its sung lines' words as timed
/// (each word's text, times, letters, whether a backing one and, when it
/// is, that it is not to be sung) and its melody, hashed.
pub fn key(lyrics: &Lyrics, waveform: &Waveform) -> String {
    use std::fmt::Write as _;
    let mut text = "shine\n".to_owned();
    for line in lyrics.lines.iter().filter(|l| !l.words.is_empty()) {
        for w in &line.words {
            let _ = write!(
                text,
                "{}|{:?}|{:?}|{}|{:?};",
                w.text,
                w.start.map(f64::to_bits),
                w.end.map(f64::to_bits),
                w.backing,
                w.letters.iter().map(|l| l.to_bits()).collect::<Vec<_>>()
            );
            if w.edit.not_sung {
                text.push_str("not sung;");
            }
        }
        text.push('\n');
    }
    if let Some(m) = &waveform.melody {
        let cents = m
            .cents
            .iter()
            .fold(0u64, |h, &c| h.rotate_left(5) ^ u64::from(c));
        let sure = m
            .sure
            .iter()
            .fold(0u64, |h, &s| h.rotate_left(3) ^ u64::from(s));
        let _ = write!(text, "melody {} {cents:x} {sure:x}", m.cents.len());
    }
    crate::store::cache::name(&text)
}

/// The reference measured for `key` kept in the song's folder `song`, where
/// there is one of this version.
pub fn load(song: &Path, key: &str) -> Option<Reference> {
    let file = crate::store::mover::locate(&song.join(crate::store::song::SHINE));
    from_text(key, &std::fs::read_to_string(file).ok()?)
}

/// `reference`, measured for `key`, kept in the song's folder `song`,
/// durably.
pub fn store(song: &Path, key: &str, reference: &Reference) -> std::io::Result<()> {
    let file = crate::store::mover::current(&song.join(crate::store::song::SHINE));
    durable::write_atomic(&file, to_text(key, reference).as_bytes())
}

/// The voice of `path`, mono ([`crate::work::voice::voice`]):
/// the vocals of its stems kept in its folder `song` at their rate, else
/// separated now at 16 kHz; and its rate.
pub fn voice_of(song: Option<&Path>, path: &Path) -> Result<(Vec<f32>, u32), String> {
    use crate::work::voice::{voice, Voice};
    use jodel_playback::stems::{Stem, RATE};
    let mut file = match voice(song, path)? {
        Voice::Kept(file) => *file,
        Voice::Separated(voice) => return Ok((voice, 16_000)),
    };
    let mut voice = Vec::with_capacity(file.frames() as usize);
    let mut at = 0;
    while at < file.frames() {
        let stems = file
            .read(at, RATE as usize * 10)
            .map_err(|e| e.to_string())?;
        let [l, r] = &stems[Stem::Vocals];
        if l.is_empty() {
            break;
        }
        at += l.len() as u64;
        voice.extend(l.iter().zip(r).map(|(a, b)| (a + b) / 2.0));
    }
    Ok((voice, RATE))
}

/// The reference of `path`'s singing to `notes` (made from its `lyrics`
/// and `waveform`): kept in its folder in the songs' folder `songs` (none:
/// not kept), else worked out from its voice and kept.
pub fn reference_of(
    songs: Option<&Songs>,
    path: &Path,
    notes: &Notes,
    (lyrics, waveform): (&Lyrics, &Waveform),
) -> Result<Reference, String> {
    let key = key(lyrics, waveform);
    let song = songs.and_then(|s| s.folder(path));
    if let Some(kept) = song.as_deref().and_then(|s| load(s, &key)) {
        if kept.phrases.len() == notes.lines.len() {
            return Ok(kept);
        }
    }
    let (voice, rate) = voice_of(song.as_deref(), path)?;
    let reference = Original::new(notes, &voice, rate).reference();
    if let Some(song) = &song {
        if let Err(e) = store(song, &key, &reference) {
            crate::trace::note(format!("shine: not kept for {}: {e}", path.display()));
        }
    }
    Ok(reference)
}
/// A song's notes, wanted with their reference: the song, the lyrics and
/// the waveform they are made from.
#[derive(Clone, Debug)]
pub struct Made {
    /// The song.
    pub path: PathBuf,
    /// Its lyrics.
    pub lyrics: Arc<Lyrics>,
    /// Its waveform (its melody).
    pub waveform: Arc<Waveform>,
}

impl Made {
    /// Whether it is of these (the same lyrics and waveform, not copies).
    fn is(&self, path: &Path, lyrics: &Arc<Lyrics>, waveform: &Arc<Waveform>) -> bool {
        self.path == path
            && Arc::ptr_eq(&self.lyrics, lyrics)
            && Arc::ptr_eq(&self.waveform, waveform)
    }
}

/// A reference worked out (or not: none), for the notes `made` of.
pub struct Found {
    /// What the notes were made of.
    pub made: Made,
    /// The reference.
    pub reference: Option<Arc<Reference>>,
}

/// The thread working out references, the last asked for at a time
/// ([`Latest`]).
pub struct ShineWorker(Latest<Made, Found>);

impl ShineWorker {
    /// A worker reading and keeping in the songs' folders in `songs` (none:
    /// nothing kept), calling `notify` as each
    /// is done. Its GPU work (separating a song without kept stems) gives
    /// way to the window's frames, and is for the song being sung: it
    /// loads its model while the song is sung.
    pub fn new(songs: Option<Songs>, notify: Notify) -> ShineWorker {
        ShineWorker(Latest::new(
            move || {
                jodel_gpu::pace::background();
                crate::work::stages::for_the_song_sung();
                move |made| work(songs.as_ref(), made)
            },
            notify,
        ))
    }

    /// The reference wanted for `path`'s notes made from `lyrics` and
    /// `waveform` (asked once).
    pub fn want(&mut self, path: &Path, lyrics: &Arc<Lyrics>, waveform: &Arc<Waveform>) {
        self.0.want(
            |a| a.is(path, lyrics, waveform),
            || Made {
                path: path.to_owned(),
                lyrics: Arc::clone(lyrics),
                waveform: Arc::clone(waveform),
            },
        );
    }

    /// A reference worked out since the last call, if one was.
    pub fn take(&self) -> Option<Found> {
        self.0.take()
    }
}

/// `made`'s reference, kept in its folder in `songs`.
fn work(songs: Option<&Songs>, made: Made) -> Found {
    let Some(melody) = &made.waveform.melody else {
        return Found {
            made,
            reference: None,
        };
    };
    let notes = Notes::new(&made.lyrics, melody);
    // A song without kept stems is separated on the background separator
    // (this thread does background work).
    let tally = jodel_gpu::GpuSeparator::tally_all;
    let before = crate::trace::on().then(tally);
    let started = std::time::Instant::now();
    let reference = match reference_of(songs, &made.path, &notes, (&made.lyrics, &made.waveform)) {
        Ok(r) => {
            crate::trace::note(format!(
                "shine: {} phrases of {} to shine on, in {:.1} s{}",
                r.shining(),
                made.path.display(),
                started.elapsed().as_secs_f64(),
                before
                    .map(|before| tally().since(&before))
                    .filter(|t| t.submissions > 0)
                    .map_or_else(String::new, |t| format!(
                        " (the separators, other work on them meanwhile included: {t})"
                    ))
            ));
            Some(Arc::new(r))
        }
        Err(e) => {
            crate::trace::note(format!("shine: none for {}: {e}", made.path.display()));
            None
        }
    };
    Found { made, reference }
}
