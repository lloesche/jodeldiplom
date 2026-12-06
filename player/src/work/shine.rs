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

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::Lyrics;
use jodel_rhythm::waveform::Waveform;

use crate::core::shine::reference::Original;
use crate::core::shine::Reference;
use crate::core::singing::Notes;
use crate::store::cache::SHINE as SCHEMA;
use crate::store::pieces::registry::{SHINE, SHINE_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{self, check, single, Piece};
use crate::store::song::Songs;
use crate::work::outbox::Notify;
use crate::work::Latest;

/// What starts the line of what a reference was measured for.
const FOR: &str = "for";

/// A reference measured for `key` as the file holds it, its header in
/// front.
pub fn to_text(key: &str, reference: &Reference) -> String {
    SCHEMA.wrap(&format!("{FOR} {key}\n{}", reference.to_text()))
}

/// The reference in a file's `text`, when measured for `key`: none for
/// another key or schema version, one measured another way, or one not
/// read.
pub fn from_text(key: &str, text: &str) -> Option<Reference> {
    let (first, rest) = SCHEMA.body(text)?.split_once('\n')?;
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

/// The yardstick's piece.
fn piece() -> &'static Piece {
    pieces::find(&pieces::PIECES, SHINE).expect("the yardstick is a piece")
}

/// The reference measured for `key` kept in the song's folder `song` (its
/// piece's file, else the one kept before manifests), where there is one
/// of this version; and whether it was kept before manifests (to be taken
/// over). An error where it cannot be read now.
fn kept(song: &Path, key: &str) -> io::Result<Option<(Reference, bool)>> {
    let Some(kept) = single::read(song, SHINE, &SHINE_FILE, crate::store::song::SHINE)? else {
        return Ok(None);
    };
    let reference = from_text(key, &String::from_utf8_lossy(&kept.bytes));
    Ok(reference.map(|r| (r, kept.manifest.is_none())))
}

/// The reference measured for `key` kept in the song's folder `song`, where
/// there is one of this version.
pub fn load(song: &Path, key: &str) -> Option<Reference> {
    kept(song, key).ok().flatten().map(|(r, _)| r)
}

/// `reference`, measured for `key`, kept in the song's folder `song`,
/// durably: committed as the song's piece.
pub fn store(song: &Path, key: &str, reference: &Reference) -> io::Result<()> {
    let digests = check::digests(piece(), &SongWorld::of(song));
    let text = to_text(key, reference);
    let before = (crate::store::song::SHINE, None);
    single::write(
        song,
        piece(),
        &SHINE_FILE,
        &digests,
        text.as_bytes(),
        before,
    )
}

/// The reference kept before manifests in the song's folder `song`, as it
/// is (it stands: measured for these words and this melody), taken over.
fn adopt(song: &Path, key: &str, reference: &Reference) -> io::Result<()> {
    let digests = check::digests(piece(), &SongWorld::of(song));
    let text = to_text(key, reference);
    let how = Some("shine.txt kept before manifests");
    single::write(
        song,
        piece(),
        &SHINE_FILE,
        &digests,
        text.as_bytes(),
        (crate::store::song::SHINE, how),
    )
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
    // Not read now: not measured again for that.
    let found = (song.as_deref().map(|s| kept(s, &key)).transpose())
        .map_err(|e| format!("its yardstick could not be read now: {e}"))?;
    if let (Some((reference, before)), Some(song)) = (found.flatten(), &song) {
        if reference.phrases.len() == notes.lines.len() {
            if before {
                if let Err(e) = adopt(song, &key, &reference) {
                    crate::trace::note(format!(
                        "shine: not taken over for {}: {e}",
                        path.display()
                    ));
                }
            }
            return Ok(reference);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::pieces::commit;

    /// A yardstick kept before manifests (`shine.txt`, measured for these
    /// words and melody) is read as it is, taken over under its hash's
    /// name, never measured again; one measured for others is not read.
    #[test]
    fn shine_kept_before_manifests_is_taken_over() {
        let dir = jodel_testkit::TempDir::new("shine-before");
        let song = dir.to_path_buf();
        let reference = Reference {
            phrases: vec![None],
        };
        let legacy = song.join(crate::store::song::SHINE);
        durable::write_atomic(&legacy, to_text("k", &reference).as_bytes()).unwrap();
        assert_eq!(kept(&song, "other").unwrap(), None);
        let (found, before) = kept(&song, "k").unwrap().unwrap();
        assert!(before);
        assert!(
            !commit::found(&song, SHINE).is_parsed(),
            "reading took nothing over"
        );
        adopt(&song, "k", &found).unwrap();
        let m = commit::read(&song, SHINE).unwrap().unwrap();
        assert!(m.adopted.is_some());
        assert!(!legacy.exists());
        assert_eq!(kept(&song, "k").unwrap().map(|(_, b)| b), Some(false));
    }
}
