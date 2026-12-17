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

use jodel_lyrics::sources::{found_from, read_text, Texts};
use jodel_lyrics::{Found, Lyrics, Maker, Source, Track};

use super::finder::still_current_maker;
use super::WordTimer;
use crate::store::cache;
use crate::store::pieces::commit;
use crate::store::pieces::registry::{
    piece, EDITED, EDITED_TIMING, LYRICS_TEXT, TIMED, WORD_TIMING,
};
use crate::store::pieces::views::{SongWorld, TEXT_SCAFFOLD};
use crate::store::pieces::{check, single, Digest, Output, PieceId, State, Why};
use crate::work::status::{Extra, Extras};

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
/// [`Found::Instrumental`]) and its expiry timestamp (seconds since 1970), if it
/// is younger than [`ASK_AGAIN`] at `now`.
pub(crate) fn none_with_expiry(song: &Path, now: u64) -> Option<(Found, u64)> {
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
    let found = match kind {
        "instrumental" => Found::Instrumental,
        "not-found" => Found::NotFound,
        _ => return None,
    };
    Some((found, at.saturating_add(ASK_AGAIN.as_secs())))
}

/// The "nothing found" record of the song's folder `song` ([`Found::NotFound`] or
/// [`Found::Instrumental`]), if it is younger than [`ASK_AGAIN`] at
/// `now` (seconds since 1970).
pub fn none(song: &Path, now: u64) -> Option<Found> {
    none_with_expiry(song, now).map(|(found, _)| found)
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

/// [`timing`] checked against an explicit active aligner `maker` (`Some` when
/// the timer is ready, `None` when no timer can run). Read-only: zero writes,
/// zero audio reads.
pub(crate) fn timing_with_maker(
    song: &Path,
    text: &Lyrics,
    edited: bool,
    maker: Option<&Maker>,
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
    let stands = made_so && still_current_maker(&timed, maker);
    Ok(Some((timed, stands)))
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
    let maker = timer.filter(|t| t.ready()).map(WordTimer::maker);
    timing_with_maker(song, text, edited, maker.as_ref())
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

/// The lyrics of the first file of them beside the song's file at `path`
/// that reads (its `.lrc`), as the look-up's [`jodel_lyrics::sources::SidecarSource`]
/// takes them; a few kilobytes of text, the song's own file never read.
pub fn beside(path: &Path) -> Option<Lyrics> {
    let bytes =
        (jodel_lyrics::sources::sidecars(path).iter()).find_map(|file| std::fs::read(file).ok())?;
    match found_from(Texts::of([read_text(&bytes).as_str()]), Source::Sidecar) {
        Found::Lyrics(lyrics) => Some(lyrics),
        _ => None,
    }
}

/// Result of checking a song's non-edited lyrics on disk without audio reads
/// or network calls, shared by every look-up of them ([`super::here`]).
#[derive(Clone, Debug, PartialEq)]
pub(super) enum LocalLookup {
    /// Local text (`Tag`, `Sidecar`, or kept `LYRICS_TEXT`), with our standing
    /// word timing where it stands for `default_aligner`.
    Found {
        lyrics: Lyrics,
        timed: Option<Lyrics>,
    },
    /// Unexpired `lyrics.none` record with its expiration Unix timestamp.
    NoneRecord { found: Found, expires_at: u64 },
    /// Kept `LYRICS_TEXT` from an older player version (must re-fetch online).
    Outdated,
    /// Nothing standing on disk (no text and no unexpired `lyrics.none`).
    Missing,
}

/// Fallback for songs whose lyrics live in embedded audio tags (`Source::Tag`):
/// `Finder` never writes `LYRICS_TEXT` for tag lyrics, only `WORD_TIMING`, so
/// when `LYRICS_TEXT` and sidecar `.lrc` are absent, a standing `WORD_TIMING`
/// piece whose source is [`Source::Tag`] and whose aligner matches `maker`
/// proves the song is already timed and ready without reading the audio file.
pub(super) fn standing_tag_timing(
    song: &Path,
    maker: Option<&Maker>,
) -> io::Result<Option<Lyrics>> {
    let Some(kept) = single::read(song, WORD_TIMING, &TIMED, Some(TIMED_BEFORE))? else {
        return Ok(None);
    };
    let Some(timed) = timed_in(&read_text(&kept.bytes)) else {
        return Ok(None);
    };
    if timed.source != Source::Tag {
        return Ok(None);
    }
    if let Some(m) = &kept.manifest {
        let fmt = piece(WORD_TIMING).format;
        if m.format.0 != fmt.name || m.format.1 != fmt.version {
            return Ok(None);
        }
    }
    if !still_current_maker(&timed, maker) {
        return Ok(None);
    }
    Ok(Some(timed))
}

/// Shared read-only lookup for a song without hand edits (`lyric-edits.txt`
/// already checked absent): resolves `local_override` (tag/sidecar if already
/// checked) or kept `LYRICS_TEXT`, checks `WORD_TIMING` against `default_aligner`,
/// else checks `lyrics.none` against `now` (`ASK_AGAIN` 30-day TTL).
/// Zero writes, zero audio reads, zero network calls.
pub(super) fn local_lookup_unedited(
    song: &Path,
    now: u64,
    default_aligner: Option<&Maker>,
    local_override: Option<Lyrics>,
) -> io::Result<LocalLookup> {
    let source = match local_override {
        Some(lyrics) => Kept::Current(lyrics),
        None => text(song),
    };
    match source {
        Kept::Current(lyrics) => {
            let timed = timing_with_maker(song, &lyrics, false, default_aligner)?
                .filter(|(_, stands)| *stands)
                .map(|(t, _)| t);
            let (lyrics, timed) = match timed {
                Some(t) => {
                    let (lyrics, t) = super::as_shown(lyrics, t);
                    (lyrics, Some(t))
                }
                None => (lyrics, None),
            };
            Ok(LocalLookup::Found { lyrics, timed })
        }
        Kept::NotNow(why) => Err(io::Error::other(why)),
        Kept::Outdated => Ok(LocalLookup::Outdated),
        Kept::Missing => match none_with_expiry(song, now) {
            Some((found, expires_at)) => Ok(LocalLookup::NoneRecord { found, expires_at }),
            None => Ok(LocalLookup::Missing),
        },
    }
}

/// The extras owed beside the lyrics `text` of the song's folder `song`,
/// timed as `timed` (the edits' where `edited`).
pub(super) fn extras_owed(
    song: &Path,
    text: &Lyrics,
    timed: Option<&Lyrics>,
    edited: bool,
    compare_aligners: &[u32],
    waveform: Option<&jodel_rhythm::waveform::Waveform>,
) -> io::Result<Extras> {
    let shown = timed.unwrap_or(text);
    let mut mask = Extras::NONE;
    if !crate::work::shine::is_standing_with(song, shown, waveform)? {
        mask.insert(Extra::Shine);
    }
    if timed.is_some() {
        match super::tracks::readiness(song)? {
            None => {}
            Some(super::tracks::NotPrepared::TracksNotMade) => {
                mask.insert(Extra::VocalTracks);
            }
            Some(super::tracks::NotPrepared::Evidence(_)) => {
                mask.insert(Extra::VoiceEvidence);
                mask.insert(Extra::VocalTracks);
            }
        }
    }
    if !edited && timed.is_some() && !compare_aligners.is_empty() {
        let have: Vec<u32> = super::versions::standing(song, text)
            .iter()
            .filter_map(|t| Some(t.timing.origin.aligner()?.version))
            .collect();
        if compare_aligners.iter().any(|v| !have.contains(v)) {
            mask.insert(Extra::AlignmentTakes);
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::super::{edits, Answer};
    use super::*;
    use crate::core::LyricsFacts;
    use crate::core::SettledLyrics;
    use jodel_lyrics::{Hand, Origin};

    fn sample_text() -> Lyrics {
        Lyrics::parse_text(
            "[00:01.00]Hello world\n[00:04.00]Second line\n",
            Source::Lrclib,
        )
    }

    fn timed_by(text: &Lyrics, version: u32) -> Lyrics {
        let mut timed = text.clone();
        for (i, line) in timed.lines.iter_mut().enumerate() {
            let base = (i as f64) * 3.0 + 1.0;
            for (k, word) in line.words.iter_mut().enumerate() {
                word.start = Some(base + k as f64 * 0.5);
                word.end = Some(base + k as f64 * 0.5 + 0.4);
            }
        }
        timed.timing.origin = Origin::Aligner(Maker::new("ctc", version));
        timed.timing.detail = jodel_lyrics::Detail::Words;
        timed
    }

    /// Where the lyrics of the song in `song` stand for the checker at
    /// `now`, timed by the aligner of `version` (none: none can), the
    /// comparison aligners `compare` asked for; its file `file` (its
    /// lyrics' file beside it read).
    fn stand_at(
        song: &Path,
        file: &Path,
        now: u64,
        version: Option<u32>,
        compare: &[u32],
    ) -> Option<super::super::Stand> {
        let maker = version.map(|v| Maker::new("ctc", v));
        let check = super::super::Check {
            now,
            maker: maker.as_ref(),
            compare_aligners: compare,
            waveform: None,
        };
        super::super::stand(song, file, &check).unwrap()
    }

    #[test]
    fn audited_edits_stand_whatever_times_the_words() {
        let dir = jodel_testkit::TempDir::new("lyrics-ready-edits");
        let song = crate::store::song::SongKey(1).folder(&dir.join("songs"));
        durable::create_dir_all(&song).unwrap();
        let mut edited = timed_by(&sample_text(), 1);
        edited.timing.origin = Origin::Hand {
            status: Hand::Audited,
            corrected: None,
            audit_kept: false,
        };
        edits::keep(&song, &edited, Some(180.0), 1_000).unwrap();
        let lyrics = edits::checked(&song).unwrap().unwrap().lyrics();
        let answer = Answer::Found {
            lyrics: lyrics.clone(),
            timed: Some(lyrics),
            found: None,
        };
        let file = dir.join("song.flac");
        let ready = stand_at(&song, &file, 2_000, Some(99), &[27]).expect("audited");
        assert!(ready.audited);
        assert_eq!(ready.expires_at, None);
        assert_eq!(ready.settled, SettledLyrics::of(&answer));
        assert_eq!(ready.settled.how, LyricsFacts::Timed);
        // Edits never owe comparison alignment takes.
        assert!(!ready.extras.has(Extra::AlignmentTakes));
    }

    #[test]
    fn nothing_found_stands_while_kept_and_nothing_hears_it() {
        let dir = jodel_testkit::TempDir::new("lyrics-ready-none");
        let song = crate::store::song::SongKey(2).folder(&dir.join("songs"));
        durable::create_dir_all(&song).unwrap();
        let file = dir.join("song.flac");
        // Nothing kept: owed (an offline answer is never kept).
        assert_eq!(stand_at(&song, &file, 10_000, None, &[]), None);
        // "Not found" kept within 30 days: done, but where a timer can
        // hear the voice instead.
        let at = 1_000_000u64;
        store_none(&song, &Found::NotFound, at).unwrap();
        let before = at + ASK_AGAIN.as_secs() - 1;
        let ready = stand_at(&song, &file, before, None, &[]).expect("unexpired");
        assert_eq!(ready.settled, SettledLyrics::of(&Answer::NotFound));
        assert_eq!(ready.expires_at, Some(at + ASK_AGAIN.as_secs()));
        assert_eq!(stand_at(&song, &file, before, Some(45), &[]), None, "heard");
        let after = at + ASK_AGAIN.as_secs();
        assert_eq!(stand_at(&song, &file, after, None, &[]), None, "expired");
        // Instrumental stands with a timer too, until it expires.
        store_none(&song, &Found::Instrumental, at).unwrap();
        let ready = stand_at(&song, &file, before, Some(45), &[]).expect("instrumental");
        assert_eq!(ready.settled, SettledLyrics::of(&Answer::Instrumental));
        assert_eq!(ready.expires_at, Some(at + ASK_AGAIN.as_secs()));
    }

    #[test]
    fn a_timing_stands_only_for_the_aligner_that_times_the_words_now() {
        let dir = jodel_testkit::TempDir::new("lyrics-ready-aligner");
        let song = crate::store::song::SongKey(3).folder(&dir.join("songs"));
        durable::create_dir_all(&song).unwrap();
        let text = sample_text();
        store_text(&song, &text).unwrap();
        store_timed(&song, &text, &timed_by(&text, 44)).unwrap();
        let file = dir.join("song.flac");
        let ready = stand_at(&song, &file, 100, Some(44), &[27]).expect("same aligner");
        assert_eq!(ready.settled.how, LyricsFacts::Timed);
        for extra in [
            Extra::AlignmentTakes,
            Extra::VoiceEvidence,
            Extra::VocalTracks,
            Extra::Shine,
        ] {
            assert!(ready.extras.has(extra), "{extra:?} owed");
        }
        assert_eq!(
            stand_at(&song, &file, 100, Some(45), &[27]),
            None,
            "timed again"
        );
    }

    #[test]
    fn lyrics_beside_the_file_and_from_its_tags_are_known_by_their_timing() {
        let dir = jodel_testkit::TempDir::new("lyrics-sidecar-tag");
        let songs_dir = dir.join("songs");
        // A `.lrc` beside the file, timed (no text kept).
        let song = crate::store::song::SongKey(4).folder(&songs_dir);
        durable::create_dir_all(&song).unwrap();
        let file = dir.join("beside.flac");
        durable::write_atomic(
            &dir.join("beside.lrc"),
            b"[00:01.00]Hello sidecar\n[00:03.00]World\n",
        )
        .unwrap();
        let text = beside(&file).expect("its lyrics beside it");
        store_timed(&song, &text, &timed_by(&text, 44)).unwrap();
        let ready = stand_at(&song, &file, 100, Some(44), &[]).expect("beside");
        assert_eq!(ready.settled.how, LyricsFacts::Timed);
        // From its tags (never read: no text kept, only their timing).
        let song = crate::store::song::SongKey(5).folder(&songs_dir);
        durable::create_dir_all(&song).unwrap();
        let file = dir.join("tagged.flac");
        let tags = Lyrics::parse_text("Hello tag\nWorld", Source::Tag);
        store_timed(&song, &tags, &timed_by(&tags, 44)).unwrap();
        let ready = stand_at(&song, &file, 100, Some(44), &[]).expect("tags");
        assert_eq!(ready.settled.how, LyricsFacts::Timed);
        assert_eq!(stand_at(&song, &file, 100, Some(45), &[]), None);
    }
}
