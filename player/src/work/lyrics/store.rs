//! The lyrics kept on disk, in each song's folder
//! ([`crate::store::song::LYRICS`]): the text as found, "nothing found",
//! and our word times.
//!
//! The text found and our word times are pieces of the song
//! ([`crate::store::pieces`]: `lyrics-text`, fetched; `word-timing`, of the
//! text found or of the edits), each kept in a file named by its hash and
//! committed by its manifest. A piece with no manifest yet is read from
//! the file it was kept in before manifests (`lyrics.lrc`,
//! `lyrics.timed.lrc`, `lyrics.edited.lrc`), read only, and taken over by
//! the worker ([`adopt`]) where it stands by today's rule. Reading never
//! deletes: a timing of another version stays until the words are timed
//! again.

use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jodel_lyrics::sources::read_text;
use jodel_lyrics::{Found, Lyrics, Source, Track};

use super::finder::still_current;
use super::WordTimer;
use crate::store::cache;
use crate::store::pieces::commit;
use crate::store::pieces::registry::{
    piece, EDITED, EDITED_TIMING, LYRICS_TEXT, TIMED, WORD_TIMING,
};
use crate::store::pieces::views::{SongWorld, TEXT_SCAFFOLD};
use crate::store::pieces::{check, single, Digest, Output, PieceId, State, Why};

/// How long "nothing found" is believed before LRCLIB is asked again.
pub const ASK_AGAIN: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// Seconds since 1970.
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The first line of a "nothing found" record.
const NONE_HEADER: &str = "jodel-lyrics none";

/// The text found's file kept before manifests.
const TEXT_BEFORE: &str = "lyrics.lrc";
/// The timing of a text found's file kept before manifests.
const TIMED_BEFORE: &str = "lyrics.timed.lrc";
/// The timing of the edits' file kept before manifests.
const EDITED_BEFORE: &str = "lyrics.edited.lrc";

/// A fetched text as kept ([`text`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Kept {
    /// Kept in this player's version.
    Current(Lyrics),
    /// Kept by an older player, without what this one keeps (LRCLIB's
    /// synced times): to be fetched again. The file stays until then, so
    /// the song is not taken for one without lyrics while that cannot be.
    Outdated,
    /// Not kept.
    Missing,
    /// Kept, but not to be read now (its file held, or its manifest a
    /// newer player's): why. Never fetched again for that.
    NotNow(String),
}

/// The file of the song's folder `song` that keeps its lyrics with
/// `extension` ([`crate::store::song::LYRICS`]).
fn file(song: &Path, extension: &str) -> PathBuf {
    song.join(format!("{}.{extension}", crate::store::song::LYRICS))
}

fn write(file: &Path, text: &str) -> io::Result<()> {
    // Where it goes now: while the data folder moves, into the new one.
    durable::write_atomic(&crate::store::mover::current(file), text.as_bytes())
}

/// The text of the song's file with `extension` (where it is now: while the
/// data folder moves, not yet moved is where it was).
fn read(song: &Path, extension: &str) -> Option<String> {
    Some(read_text(
        &crate::store::mover::read(&file(song, extension)).ok()?,
    ))
}

/// The lyrics of a text found's file `text`, where it is of this version
/// and holds any.
fn found_in(text: &str) -> Option<Lyrics> {
    let body = cache::LYRICS_TEXT.body(text)?;
    let lyrics = Lyrics::parse_text(body, Source::Unknown);
    (!lyrics.is_empty()).then_some(lyrics)
}

/// The fetched text kept of the song's folder `song`: its words, and when its source
/// synced its lines. One kept in another version is
/// [`Kept::Outdated`], and left where it is.
pub fn text(song: &Path) -> Kept {
    let output = Output::file("lyrics", "lrc");
    let kept = match single::read(song, LYRICS_TEXT, &output, Some(TEXT_BEFORE)) {
        Ok(Some(kept)) => kept,
        Ok(None) => return Kept::Missing,
        Err(e) => return Kept::NotNow(format!("its lyrics kept could not be read: {e}")),
    };
    let text = read_text(&kept.bytes);
    if cache::LYRICS_TEXT.body(&text).is_none() {
        return Kept::Outdated;
    }
    found_in(&text).map_or(Kept::Missing, Kept::Current)
}

/// Keeps the words of `lyrics` (and where they came from) of the song's folder `song`,
/// without any times; a "nothing found" record there goes.
pub fn store_text(song: &Path, lyrics: &Lyrics) -> io::Result<()> {
    store_text_asked(song, lyrics, None)
}

/// [`store_text`] of a text fetched for `track` as it was asked for.
pub fn store_text_asked(song: &Path, lyrics: &Lyrics, track: Option<&Track>) -> io::Result<()> {
    let mut words = lyrics.clone();
    words.drop_times();
    let world = SongWorld::of(song);
    let world = track.map_or(world, |t| world.track(t));
    let piece = piece(LYRICS_TEXT);
    let text = cache::LYRICS_TEXT.wrap(&words.to_lrc());
    let output = Output::file("lyrics", "lrc");
    let digests = check::digests(piece, &world)?;
    single::write(
        song,
        piece,
        &output,
        &digests,
        text.as_bytes(),
        (Some(TEXT_BEFORE), None),
    )?;
    let _ = crate::store::mover::remove(&file(song, "none"));
    Ok(())
}

/// The "nothing found" record of the song's folder `song` ([`Found::NotFound`] or
/// [`Found::Instrumental`]), if it is younger than [`ASK_AGAIN`] at
/// `now` (seconds since 1970).
pub fn none(song: &Path, now: u64) -> Option<Found> {
    let text = read(song, "none")?;
    let mut lines = cache::LYRICS_NONE.body(&text)?.lines();
    if lines.next()? != NONE_HEADER {
        return None;
    }
    let (kind, at) = lines.next()?.split_once(' ')?;
    let at: u64 = at.trim().parse().ok()?;
    if now.saturating_sub(at) >= ASK_AGAIN.as_secs() {
        return None;
    }
    match kind {
        "instrumental" => Some(Found::Instrumental),
        "not-found" => Some(Found::NotFound),
        _ => None,
    }
}

/// Records of the song's folder `song` that `found` (not lyrics) was the answer at
/// `now`; a text kept there before (an outdated one) goes.
pub fn store_none(song: &Path, found: &Found, now: u64) -> io::Result<()> {
    let kind = match found {
        Found::Instrumental => "instrumental",
        Found::NotFound => "not-found",
        Found::Lyrics(_) => return Ok(()),
    };
    write(
        &file(song, "none"),
        &cache::LYRICS_NONE.wrap(&format!("{NONE_HEADER}\n{kind} {now}\n")),
    )?;
    commit::remove(song, LYRICS_TEXT)?;
    let _ = crate::store::mover::remove(&file(song, "lrc"));
    Ok(())
}

/// The word timing's file and the file it was kept in before manifests: of
/// the edits by hand where `edited`, else of a text found.
fn timing_file(edited: bool) -> (PieceId, Output, &'static str) {
    match edited {
        true => (EDITED_TIMING, EDITED, EDITED_BEFORE),
        false => (WORD_TIMING, TIMED, TIMED_BEFORE),
    }
}

/// The fingerprints of the word timing's inputs for the text `text` of the
/// song's folder `song`.
fn timing_digests(song: &Path, text: &Lyrics, id: PieceId) -> io::Result<Vec<Option<Digest>>> {
    check::digests(piece(id), &SongWorld::of(song).text(text))
}

/// Our word times kept of the text `text` of the song's folder `song` (the
/// song's edits by hand, where `edited`), and whether they stand for
/// `timer`: made from this very text, in this format, by it (by anything
/// while it cannot run). Made otherwise (an older aligner's), they are kept
/// and given as they are, standing not: what reads them waits for the
/// words timed again, never takes the text as found for them. None where
/// none is kept of this text (or none this player reads); an error where
/// they cannot be read now. Nothing is deleted.
pub fn timing(
    song: &Path,
    text: &Lyrics,
    edited: bool,
    timer: Option<&dyn WordTimer>,
) -> io::Result<Option<(Lyrics, bool)>> {
    let (id, output, before) = timing_file(edited);
    let Some(kept) = single::read(song, id, &output, Some(before))? else {
        return Ok(None);
    };
    let body = read_text(&kept.bytes);
    let timed = match edited {
        true => edited_in(&body, text),
        false => timed_in(&body),
    };
    let Some(timed) = timed else {
        return Ok(None);
    };
    let (of_this_text, made_so) = match &kept.manifest {
        Some(m) => match check::judge(piece(id), Some(m), &timing_digests(song, text, id)?) {
            State::Current => (true, true),
            State::Stale(why) => {
                // Of another text: timed again, not given. Made in another
                // format or by another maker: given, standing not.
                let other_text = why.iter().any(|w| match w {
                    Why::Input(_, view) => *view == TEXT_SCAFFOLD,
                    Why::Dropped(..) => true,
                    Why::Format | Why::Maker => false,
                });
                (!other_text, why.iter().all(|w| *w == Why::Maker))
            }
            State::Missing | State::Waiting(_) => (false, false),
        },
        // The rule it was kept by: made from a text of the same source (the
        // edits' timing: named by the edits, [`edited_in`]).
        None => (edited || timed.source == text.source, true),
    };
    if !of_this_text {
        return Ok(None);
    }
    let stands = made_so && still_current(&timed, timer);
    Ok(Some((timed, stands)))
}

/// Our word times of a text found kept of the song's folder `song`, of
/// whatever text, where kept in this player's version (read only: one of
/// another version stays until timed again).
pub fn timed(song: &Path) -> Option<Lyrics> {
    let kept = single::read(song, WORD_TIMING, &TIMED, Some(TIMED_BEFORE)).ok()??;
    timed_in(&read_text(&kept.bytes))
}

/// The song's timing as the player detected it, kept in the song's folder
/// `song` ([`timing`]: our word times of its text found; edits by hand are
/// kept apart and never touch it): what Revert shows in place of the
/// edits. Only of its text as found now, `text` (the file's own, beside it
/// or in its tags, else as kept: [`super::finder::detected`]; its source
/// theirs), by whatever aligner, as kept, in a version this player reads
/// ([`cache::LYRICS_TIMED`]'s [`cache::Schema::body`]); nothing is timed
/// here. Why not where none of that text is kept (another text's timing
/// is none: the song is timed again), or it cannot be read.
pub fn detected(song: &Path, text: Kept) -> Result<Lyrics, String> {
    let none = "no detected timing of its text as found is kept";
    match text {
        Kept::Current(text) => {
            let (timed, _) = timing(song, &text, false, None)
                .map_err(|e| format!("its detected timing could not be read: {e}"))?
                .ok_or(none)?;
            // Of this very text: its source is the text's.
            let source = text.source.clone();
            let mut timed = super::as_shown(text, timed).1;
            timed.source = source;
            Ok(timed)
        }
        Kept::Missing => Err("no text of it is found here".into()),
        Kept::Outdated => Err("its text as found is to be fetched again".into()),
        Kept::NotNow(why) => Err(why),
    }
}

/// Our word times of the song edited as `edits` kept of the song's folder
/// `song`, when kept in this player's version and made with these edits
/// (read only).
pub fn edited(song: &Path, edits: &Lyrics) -> Option<Lyrics> {
    let kept = single::read(song, EDITED_TIMING, &EDITED, Some(EDITED_BEFORE)).ok()??;
    edited_in(&read_text(&kept.bytes), edits)
}

/// The timing of a text found in its file's text `text`, where of this
/// version.
fn timed_in(text: &str) -> Option<Lyrics> {
    let body = cache::LYRICS_TIMED.body(text)?;
    let lyrics = Lyrics::parse(body, Source::Unknown);
    (!lyrics.is_empty()).then_some(lyrics)
}

/// Keeps `timed` (the text `text`, timed by us) of the song's folder `song`, as Enhanced LRC: the
/// words' times only, not when their source synced the lines (the
/// text keeps that). The timing of this text it takes the place of, made
/// by another aligner, is kept as one of its takes ([`super::versions`]),
/// once this one is kept: where that fails, it is only noted.
pub fn store_timed(song: &Path, text: &Lyrics, timed: &Lyrics) -> io::Result<()> {
    let before = timing(song, text, false, None).ok().flatten();
    let body = cache::LYRICS_TIMED.wrap(&unsynced(timed).to_lrc());
    commit_timing(song, text, false, body.as_bytes(), None)?;
    let by = |l: &Lyrics| l.timing.origin.aligner().map(|m| m.version);
    if let Some((old, _)) = before.filter(|(old, _)| by(old).is_some_and(|v| Some(v) != by(timed)))
    {
        if let Err(e) = super::versions::add(song, text, &[old]) {
            crate::trace::note(format_args!(
                "lyrics: {}: the timing before not kept as a take: {e}",
                song.display()
            ));
        }
    }
    Ok(())
}

/// Commits `bytes` as the word timing of `text` of the song's folder `song`
/// (of the edits where `edited`), taken over as `adopted` says if it was.
fn commit_timing(
    song: &Path,
    text: &Lyrics,
    edited: bool,
    bytes: &[u8],
    adopted: Option<&str>,
) -> io::Result<()> {
    let (id, output, before) = timing_file(edited);
    let digests = timing_digests(song, text, id)?;
    let piece = piece(id);
    single::write(
        song,
        piece,
        &output,
        &digests,
        bytes,
        (Some(before), adopted),
    )
}

/// Our word times of the song edited as `edits`, in its timing's file's
/// text `text`, when kept in this player's version and made with these
/// edits (their [`stamp`]), the edits' marks on its words
/// ([`Lyrics::with_edits`]).
fn edited_in(text: &str, edits: &Lyrics) -> Option<Lyrics> {
    let body = cache::LYRICS_EDITED.body(text)?;
    let (first, lrc) = body.split_once('\n')?;
    if first.strip_prefix("edits ")? != stamp(edits) {
        return None;
    }
    let mut timed = Lyrics::parse(lrc, Source::Unknown);
    // Its lines as the edits have them (a break included), which the
    // Enhanced LRC keeps but for the lines without words.
    timed.lines.retain(|l| !l.words.is_empty());
    let mut lines = Vec::with_capacity(edits.lines.len());
    let mut timed_lines = timed.lines.into_iter();
    for line in &edits.lines {
        lines.push(if line.words.is_empty() {
            line.clone()
        } else {
            timed_lines.next()?
        });
    }
    timed.lines = lines;
    timed.with_edits(edits)
}

/// Keeps `timed` (the song edited as `edits`, timed by us) of the song's folder `song`,
/// named by the edits ([`stamp`]).
pub fn store_edited(song: &Path, edits: &Lyrics, timed: &Lyrics) -> io::Result<()> {
    let body = format!("edits {}\n{}", stamp(edits), unsynced(timed).to_lrc());
    let text = cache::LYRICS_EDITED.wrap(&body);
    commit_timing(song, edits, true, text.as_bytes(), None)
}

/// Takes over what the song's folder `song` kept of its lyrics before
/// manifests, piece by piece where one has no manifest yet, as it is: the
/// text found where it is of this version; the timing of `text` (the
/// song's edits by hand where the flag says) where it stands by the rule
/// it was kept by for `timer`; then, where they stand by their own rules,
/// the voice's evidence ([`super::evidence::adopt`]) and the other
/// aligners' takes of a text found ([`super::versions::adopt`]), either
/// only noted where it fails (never in the way of the lyrics). Nothing is
/// fetched nor timed again for it; what does not stand stays where it is,
/// read as it is until made again. The lyrics worker's alone.
pub fn adopt(
    song: &Path,
    text: Option<(&Lyrics, bool)>,
    timer: Option<&dyn WordTimer>,
) -> io::Result<()> {
    let reads = |b: &[u8]| found_in(&read_text(b)).is_some();
    let file = (&Output::file("lyrics", "lrc"), TEXT_BEFORE);
    let how = "lyrics.lrc kept before manifests";
    single::adopt(
        song,
        piece(LYRICS_TEXT),
        file,
        &SongWorld::of(song),
        reads,
        how,
    )?;
    let note = |what: &str, e: io::Error| {
        crate::trace::note(format_args!(
            "lyrics: {}: {what} kept before manifests not taken over now: {e}",
            song.display()
        ));
    };
    if let Err(e) = super::evidence::adopt(song) {
        note("the voice's evidence", e);
    }
    let Some((text, edited)) = text else {
        return Ok(());
    };
    let (id, output, name) = timing_file(edited);
    if commit::absent(song, id)? {
        let stands = timing(song, text, edited, timer)?.is_some_and(|(_, stands)| stands);
        if let (true, Some(bytes)) = (stands, single::before(song, id, &output, Some(name))?) {
            let how = format!("{name} kept before manifests");
            commit_timing(song, text, edited, &bytes, Some(&how))?;
        }
    }
    if !edited {
        if let Err(e) = super::versions::adopt(song, text) {
            note("the other aligners' takes", e);
        }
    }
    Ok(())
}

/// What names the timing made with `edits` in the cache: their stamp
/// ([`Lyrics::edits_stamp`]) in 16 hex figures, as the caches name things
/// ([`cache::name_of`]).
fn stamp(edits: &Lyrics) -> String {
    cache::name_of(edits.edits_stamp())
}

/// `lyrics` without when their source synced the lines (the text keeps
/// that).
fn unsynced(lyrics: &Lyrics) -> Lyrics {
    let mut timed = lyrics.clone();
    for line in &mut timed.lines {
        line.synced = None;
    }
    timed
}
