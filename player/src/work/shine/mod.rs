//! The original singer's phrases (the reference vocal, measured:
//! [`crate::core::shine::reference`]), the shine's yardstick, kept in the
//! song's folder ([`crate::store::cache::SHINE`])
//! with what they were measured for (a hash of its words as timed and its
//! melody: [`key`]); read only for those, in the schema's version and the
//! measuring's ([`from_text`]: one of another is measured again, its file
//! written over).
//!
//! They are made as the song is prepared, never as it is sung
//! ([`prepare`]: on the lyrics' worker's thread of its own for them, from
//! the vocals of the song's kept stems, once its words are settled timed
//! and its analysis kept). The karaoke only reads them in as the song is
//! sung ([`reader`]): a song whose phrases are not kept for the words it
//! shows has no shine, its preparation is asked to measure those very
//! words before what waits ahead, and the shine comes once they are kept.
//! Only words settled or saved are asked for: a draft not saved in Edit
//! Mode has no shine.

use std::io;
use std::path::Path;

use jodel_lyrics::Lyrics;
use jodel_rhythm::waveform::Waveform;

use crate::core::shine::Reference;
use crate::store::cache::SHINE as SCHEMA;
use crate::store::pieces::registry::{self, SHINE, SHINE_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, single};

pub mod prepare;
pub mod reader;

pub use reader::{Ask, Found, Made, ShineReader};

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
    let mut text = words_text(lyrics);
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

/// What of a song's words its reference is measured for ([`key`]), hashed
/// alone: words with the same print are measured for alike, whatever their
/// melody.
pub fn words_print(lyrics: &Lyrics) -> String {
    crate::store::cache::name(&words_text(lyrics))
}

/// The words' part of [`key`]'s text.
fn words_text(lyrics: &Lyrics) -> String {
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
    text
}

/// A song's reference as kept ([`standing_checked`]).
pub enum StandingCheck {
    /// Kept for the key asked.
    Standing(Reference),
    /// None kept, one for another key, or one of another version.
    Missing,
    /// A committed one that does not parse (broken).
    Corrupt,
}

/// The reference measured for `key` kept in the song's folder `song`: kept,
/// none (or another key's), or a committed one broken; an error where it
/// cannot be read now. Nothing is measured nor written.
pub fn standing_checked(song: &Path, key: &str) -> io::Result<StandingCheck> {
    let Some(kept) = single::read(song, SHINE, &SHINE_FILE, None)? else {
        return Ok(StandingCheck::Missing);
    };
    let text = String::from_utf8_lossy(&kept.bytes);
    // A newer player's (or an older one's, made again): left as it is.
    if SCHEMA.open(&text).is_some_and(|(v, _)| !SCHEMA.reads(v)) {
        return Ok(StandingCheck::Missing);
    }
    let broken = || match kept.manifest {
        Some(_) => StandingCheck::Corrupt,
        None => StandingCheck::Missing,
    };
    let Some((first, rest)) = SCHEMA.body(&text).and_then(|b| b.split_once('\n')) else {
        return Ok(broken());
    };
    if first != format!("{FOR} {key}") {
        return Ok(StandingCheck::Missing);
    }
    Ok(Reference::from_text(rest).map_or_else(broken, StandingCheck::Standing))
}

/// The reference measured for `key` kept in the song's folder `song`, where
/// there is one of this version; an error where it cannot be read now.
/// Nothing is measured nor written.
pub fn standing(song: &Path, key: &str) -> io::Result<Option<Reference>> {
    Ok(match standing_checked(song, key)? {
        StandingCheck::Standing(r) => Some(r),
        StandingCheck::Missing | StandingCheck::Corrupt => None,
    })
}
/// Whether the shine yardstick for `lyrics` stands on disk in `song`
/// (read-only: never measures or writes). Returns `Ok(true)` for lyrics not
/// timed word by word (line-timed or untimed lyrics have no shine).
pub fn is_standing(song: &Path, lyrics: &Lyrics) -> io::Result<bool> {
    is_standing_with(song, lyrics, None)
}

/// Like [`is_standing`], reusing a caller-supplied `waveform` when already
/// loaded in memory so `beats.wave` is never read more than once per song.
pub fn is_standing_with(
    song: &Path,
    lyrics: &Lyrics,
    waveform: Option<&Waveform>,
) -> io::Result<bool> {
    if lyrics.timing.detail != jodel_lyrics::Detail::Words {
        return Ok(true);
    }
    let owned;
    let waveform = match waveform {
        Some(w) => w,
        None => {
            let Some(w) = crate::work::rhythm::waveform(song)? else {
                return Ok(false);
            };
            owned = w;
            &owned
        }
    };
    let Some(melody) = waveform.melody.as_ref() else {
        return Ok(false);
    };
    let key = key(lyrics, waveform);
    let Some(reference) = standing(song, &key)? else {
        return Ok(false);
    };
    let notes = crate::core::singing::Notes::new(lyrics, melody);
    Ok(reference.fits(&notes))
}

/// `reference`, measured for `key`, kept in the song's folder `song`,
/// durably: committed as the song's piece.
pub fn store(song: &Path, key: &str, reference: &Reference) -> io::Result<()> {
    let digests = check::digests(registry::piece(SHINE), &SongWorld::of(song))?;
    let text = to_text(key, reference);
    single::write(
        song,
        registry::piece(SHINE),
        &SHINE_FILE,
        &digests,
        text.as_bytes(),
        (None, None),
    )
}

#[cfg(test)]
pub(crate) mod tests;
