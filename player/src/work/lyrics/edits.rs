//! A song's lyrics as edited by hand, kept as the user's own work: in the
//! song's folder ([`crate::store::song::LYRIC_EDITS`]), beside the lyrics'
//! cache, never forgotten with it (`--clean-cache`).
//!
//! The edits are the whole text as edited (a word or a line replaced, put
//! in or taken out: the edited text takes the place of the one found), and
//! for each word what was set by hand ([`jodel_lyrics::WordEdit`]): its
//! start and end moved, its pitch, marked as not to be sung, the voice's
//! level over it. They are kept as a [`Lyrics`] with only those times
//! ([`Lyrics::edits`]); here are their file and where it is kept. Karaoke
//! mode's Edit Mode writes them when Save is pressed
//! ([`crate::core::karaoke::edit`]).
//!
//! A file a song (one whose bytes change, its tags saved again, is another
//! song, with another folder), [`cache::LYRIC_EDITS`]:
//!
//! ```text
//! jodeldiplom-cache lyric-edits 2 by jodeldiplom 0.1.0
//! key 0123456789abcdef0123456789abcdef
//! source lrclib
//! line
//! word - - - Hold
//! word 12.340000 12.900000 pitch:6200>6500 me
//! word - - not-sung (close)
//! break
//! line
//! word 20.000000 20.500000 not-sung,voice:-3 Never
//! ```
//!
//! `key` is the song's key ([`crate::store::song::SongKey`]; one written
//! before songs had folders of their own has its path and size, read all
//! the same: the file's folder says whose it is); `source` where the text was found
//! ([`Source::name`]); then the lines in order, `line` for a sung one and
//! `break` for a break in the singing, each `word` after its line as
//! `word START END MARKS TEXT`: the times set by hand in seconds (`- -`:
//! none), `MARKS` `-` or `not-sung`, `voice:DB` (dB against the voice as
//! recorded) and `pitch:START>END` (its pitch set by hand at its start and
//! its end, hundredths of a MIDI note in the song's own key; version 2 on)
//! joined by a comma, and the word as written (no white space). Version 1
//! (no pitches) reads as it was.
//!
//! The song is timed again with its edits whenever their words or times
//! change, the words set by hand held where they were set and the rest
//! fitted around them; that timing is a cache (`{key}.edited.lrc` in the
//! lyrics' cache, [`cache::LYRICS_EDITED`]), named by the edits it was made
//! with ([`Lyrics::edits_stamp`]: not their marks nor their pitches, so a
//! pitch set alone times nothing again), and made again by a new aligner as
//! any timing is.

use std::fmt::Write as _;
use std::io;
use std::path::Path;

use jodel_lyrics::{Line, Lyrics, Source, Timing, Word};

use crate::store::cache;
use crate::store::song::LYRIC_EDITS;

/// `edits` as the file for the song `key` names holds them, in
/// [`cache::LYRIC_EDITS`]'s version.
pub fn to_text(key: &str, edits: &Lyrics) -> String {
    let mut s = format!(
        "key {}\nsource {}\n",
        key.replace('\n', " "),
        edits.source.name()
    );
    let time = |t: Option<f64>| t.map_or_else(|| "-".to_owned(), |t| format!("{t:.6}"));
    for line in &edits.lines {
        s.push_str(if line.is_break { "break\n" } else { "line\n" });
        for w in &line.words {
            let (start, end) = w.edit.pin.map_or((None, None), |(a, b)| (Some(a), Some(b)));
            let mut marks = Vec::new();
            if w.edit.not_sung {
                marks.push("not-sung".to_owned());
            }
            if let Some(db) = w.edit.voice_db {
                marks.push(format!("voice:{db}"));
            }
            if let Some((a, b)) = w.edit.pitch {
                marks.push(format!("pitch:{a}>{b}"));
            }
            let marks = if marks.is_empty() {
                "-".to_owned()
            } else {
                marks.join(",")
            };
            let text: String = w.text.split_whitespace().collect::<Vec<_>>().join("_");
            let _ = writeln!(s, "word {} {} {marks} {text}", time(start), time(end));
        }
    }
    cache::LYRIC_EDITS.wrap(&s)
}

/// The edits in a file's `text` (in any version of [`cache::LYRIC_EDITS`]
/// up to this player's: the user's work is kept).
pub fn from_text(text: &str) -> Option<Lyrics> {
    let (version, body) = cache::LYRIC_EDITS.open(text)?;
    if version > cache::LYRIC_EDITS.version {
        return None;
    }
    let mut lines = body.lines();
    lines.next()?.strip_prefix("key ")?;
    let source = Source::parse(lines.next()?.strip_prefix("source ")?)?;
    let mut out = Lyrics {
        lines: Vec::new(),
        source,
        timing: Timing::default(),
    };
    for line in lines {
        match line {
            "line" | "break" => out.lines.push(Line {
                is_break: line == "break",
                ..Line::default()
            }),
            _ => {
                let mut fields = line.strip_prefix("word ")?.splitn(4, ' ');
                let (start, end, marks, text) = (
                    fields.next()?,
                    fields.next()?,
                    fields.next()?,
                    fields.next()?,
                );
                if text.is_empty() {
                    return None;
                }
                let mut w = Word::new(text);
                if start != "-" || end != "-" {
                    let (a, b): (f64, f64) = (start.parse().ok()?, end.parse().ok()?);
                    if !(a.is_finite() && b.is_finite() && a <= b) {
                        return None;
                    }
                    w.pin_to(a, b);
                }
                for mark in marks.split(',').filter(|m| *m != "-") {
                    match mark.split_once(':') {
                        None if mark == "not-sung" => w.edit.not_sung = true,
                        Some(("voice", db)) => w.edit.voice_db = Some(db.parse().ok()?),
                        Some(("pitch", both)) => {
                            let (a, b) = both.split_once('>')?;
                            let (a, b): (f64, f64) = (a.parse().ok()?, b.parse().ok()?);
                            if !(a.is_finite() && b.is_finite()) {
                                return None;
                            }
                            w.edit.pitch = Some((a, b));
                        }
                        _ => return None,
                    }
                }
                out.lines.last_mut()?.words.push(w);
            }
        }
    }
    for line in &mut out.lines {
        line.mark_backing();
    }
    Some(out)
}

/// The edits kept in the song's folder `song`, if it has any (where they
/// are now: while the data folder moves, not yet moved is where they were).
pub fn load(song: &Path) -> Option<Lyrics> {
    let bytes = crate::store::mover::read(&song.join(LYRIC_EDITS)).ok()?;
    from_text(&String::from_utf8(bytes).ok()?)
}

/// Keeps `edits` as the song's in its folder `song`, whole or not at all;
/// `None` forgets its edits (its text as found, timed by the aligner
/// again).
pub fn save(song: &Path, edits: Option<&Lyrics>) -> io::Result<()> {
    let file = song.join(LYRIC_EDITS);
    match edits {
        Some(edits) => {
            let key = song.file_name().unwrap_or_default().to_string_lossy();
            let text = to_text(&key, edits);
            durable::write_atomic(&crate::store::mover::current(&file), text.as_bytes())
        }
        None => crate::store::mover::remove(&file),
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Edits as the editor leaves them: a word moved, one not to be sung,
    /// one with the voice set over it, a break.
    fn sample() -> Lyrics {
        let mut l = Lyrics::parse_text("Hold me (close)\n♪\nNever let go\n", Source::Lrclib);
        l.lines[0].words[1].pin_to(12.34, 12.9);
        l.lines[0].words[2].edit.not_sung = true;
        let w = &mut l.lines[2].words[0];
        w.pin_to(20.0, 20.5);
        (w.edit.not_sung, w.edit.voice_db) = (true, Some(-3.0));
        l.lines[0].words[1].edit.pitch = Some((6200.0, 6550.5));
        l.edits()
    }

    #[test]
    fn edits_read_back_as_they_were_written() {
        let edits = sample();
        assert!(edits.lines[1].is_break);
        assert!(edits.lines[0].words[2].backing);
        let text = to_text("0123456789abcdef0123456789abcdef", &edits);
        assert!(text.contains("word 12.340000 12.900000 pitch:6200>6550.5 me\n"));
        assert_eq!(from_text(&text), Some(edits.clone()));
        // One written before songs had folders of their own: read too.
        let older = to_text("/music/a.flac 1", &edits);
        assert_eq!(from_text(&older), Some(edits.clone()));
    }

    /// A file of the first version (no pitches) reads as it was written;
    /// a pitch that is no number is no file.
    #[test]
    fn a_file_without_pitches_still_reads() {
        let first = "jodeldiplom-cache lyric-edits 1 by jodeldiplom x\nkey k\nsource lrclib\n\
                     line\nword - - - Hold\nword 1.000000 1.500000 not-sung,voice:-3 me\n";
        let edits = from_text(first).expect("read");
        let me = &edits.lines[0].words[1];
        assert_eq!(me.edit.pin, Some((1.0, 1.5)));
        assert!(me.edit.not_sung && me.edit.pitch.is_none());
        let bad = first.replace("voice:-3", "pitch:60>x");
        assert_eq!(from_text(&bad), None);
    }

    /// Edits kept are found again, also while the data folder moves (where
    /// they still are until they come over), new ones go where the folder
    /// goes, and edits forgotten are gone.
    #[test]
    fn edits_are_kept_and_found_while_the_data_folder_moves() {
        let dir = jodel_testkit::TempDir::new("edits");
        let (old, new) = (dir.join("old"), dir.join("new"));
        let (song, moved) = (old.join("songs/ab/cd/abcd"), new.join("songs/ab/cd/abcd"));
        assert_eq!(load(&song), None);
        let edits = sample();
        save(&song, Some(&edits)).unwrap();
        assert_eq!(load(&song), Some(edits.clone()));
        let text = std::fs::read_to_string(song.join(LYRIC_EDITS)).unwrap();
        assert!(text.contains("\nkey abcd\n"), "its key: its folder's name");
        // Another song: none.
        assert_eq!(load(&old.join("songs/ab/cd/abce")), None);
        // The data folder moves: found where they are, then where they went.
        let settings = dir.join("settings");
        crate::store::mover::begin(&settings, &[(old.clone(), new.clone())]).unwrap();
        assert_eq!(load(&song), Some(edits.clone()));
        crate::store::mover::finish(&settings);
        assert_eq!(load(&moved), Some(edits.clone()));
        assert_eq!(load(&song), Some(edits.clone()));
        // New edits go where the folder is now; forgotten, gone.
        let mut more = edits.clone();
        more.lines[0].words[0].edit.not_sung = true;
        save(&song, Some(&more)).unwrap();
        assert_eq!(load(&moved), Some(more));
        save(&song, None).unwrap();
        assert_eq!(load(&song), None);
        assert_eq!(load(&moved), None);
    }
}
