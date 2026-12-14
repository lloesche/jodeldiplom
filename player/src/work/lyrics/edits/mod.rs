//! A song's lyrics confirmed by hand, the user's own: in the song's folder
//! ([`crate::store::song::LYRIC_EDITS`]), beside the lyrics' cache, never
//! forgotten with it (`--clean-cache`).
//!
//! Written as a [`Record`] ([`record`]: its own format, version 4 of
//! [`cache::LYRIC_EDITS`]): the lines as saved, never timed again by an
//! aligner, and the last audit kept apart from them (a later save leaves
//! it). Nothing is ever lost:
//!
//! - a file that cannot be read now, is damaged, belongs to another song
//!   or was written by a newer player is never written over ([`keep`]
//!   refuses, the file left as it is);
//! - an older player's file is kept beside the record before it is first
//!   written over ([`ORIGINAL`]);
//! - a save that fails leaves what it would have written beside the record
//!   ([`UNSAVED`], one a failure: recovered by hand, K27);
//! - Revert sets the record aside ([`REVERTED`], one a Revert), never
//!   deletes it ([`forget`]).
//!
//! The files older players wrote are read and taken over ([`legacy`]): a
//! version 3 audit as an audited record, the pin-only edits before it as
//! they were ([`Kept::Pins`]), taken over as a saved record by the lyrics'
//! worker once a timing of them is at hand ([`take_over`]).
//!
//! Every audit together is the user's hand-labelled dataset ([`audits`],
//! one record a line: [`dataset_line`]).

use std::io;
use std::path::{Path, PathBuf};

use jodel_lyrics::{Hand, Lyrics, Maker, Origin};

use crate::store::cache;
use crate::store::mover;
use crate::store::song::LYRIC_EDITS;

mod legacy;
pub mod record;

pub use record::Record;
use record::{Audio, Audit, Conventions, Label, Line, Proposal, Stems, When};

/// What Edit Mode saves of a song: its lyrics confirmed by hand
/// ([`Origin::Hand`]) and its labels, where they were read (none: the
/// record's are kept as they are).
#[derive(Clone, Debug, PartialEq)]
pub struct HandWork {
    /// The lyrics, confirmed by hand.
    pub lyrics: Lyrics,
    /// The labels in place of the record's; none: the record's kept.
    pub labels: Option<Vec<Label>>,
    /// The write's number, told back once it is kept
    /// ([`super::Answer::Kept`]): which write landed.
    pub serial: u64,
}

impl From<Lyrics> for HandWork {
    /// `lyrics` with the record's labels kept.
    fn from(lyrics: Lyrics) -> HandWork {
        HandWork {
            lyrics,
            labels: None,
            serial: 0,
        }
    }
}

/// What Edit Mode asks to be written of a song's edits by hand, each a
/// write of its own number (told back with what came of it:
/// [`super::WriteAck`]).
#[derive(Clone, Debug, PartialEq)]
pub enum EditsWrite {
    /// This hand work kept as the song's record.
    Keep(HandWork),
    /// The song's record set aside (Revert): the write's number, and the
    /// song's timing as detected, where one is kept (what the song is
    /// settled as after it, nothing looked up nor timed for it; none: the
    /// song looked up after it, its words found timed again).
    Forget {
        /// The write's number.
        serial: u64,
        /// The song as detected.
        detected: Option<std::sync::Arc<Lyrics>>,
    },
}

impl EditsWrite {
    /// The write's number.
    pub fn serial(&self) -> u64 {
        match self {
            EditsWrite::Keep(work) => work.serial,
            EditsWrite::Forget { serial, .. } => *serial,
        }
    }
}

/// Where a save that failed leaves what it would have written, in the
/// song's folder, named by when (one a failure: none written over): the
/// user's work, kept.
pub const UNSAVED: &str = "lyric-edits.unsaved.<secs>.txt";
/// Where Revert sets the record aside, in the song's folder, named by when
/// (one a Revert: none written over).
pub const REVERTED: &str = "lyric-edits.reverted.<secs>.txt";

/// Writes `bytes` beside the song's record (the song's folder `song`, where
/// it is now) as `lyric-edits.<kind>.<secs>.txt`, `secs` from `at` on, the
/// first not taken: never over another. Where it went.
fn aside(song: &Path, kind: &str, at: u64, bytes: &[u8]) -> io::Result<PathBuf> {
    let mut secs = at;
    loop {
        let file = song.join(format!("lyric-edits.{kind}.{secs}.txt"));
        if !mover::locate(&file).exists() {
            let file = mover::current(&file);
            durable::write_atomic(&file, bytes)?;
            return Ok(file);
        }
        secs += 1;
    }
}

/// Where an older player's edits file is kept, in the song's folder, as it
/// was before it was first written over: `lyric-edits.v<version>.txt`.
pub fn original(version: u32) -> String {
    format!("lyric-edits.v{version}.txt")
}

/// The pattern of [`ORIGINAL`]'s names.
pub const ORIGINAL: &str = "lyric-edits.v<version>.txt";

/// What a song's edits file keeps.
#[derive(Clone, Debug, PartialEq)]
pub enum Kept {
    /// A record: the user's timing, shown as it is, never timed again.
    Record(Box<Record>),
    /// An older player's edits (versions 1 to 3 without an audit): the
    /// words and only what was set on them by hand. The aligner times the
    /// other words around those whose times were set.
    Pins(Lyrics),
}

impl Kept {
    /// Its lyrics as the player holds them: a record's confirmed by hand
    /// ([`Origin::Hand`]); an older player's edits as they are, to be
    /// timed.
    pub fn lyrics(&self) -> Lyrics {
        match self {
            Kept::Record(r) => r.lyrics(),
            Kept::Pins(l) => l.clone(),
        }
    }

    /// Whether it is a record whose lines are audited.
    pub fn is_audited(&self) -> bool {
        matches!(self, Kept::Record(r) if r.status() == Hand::Audited)
    }
}

/// Why a song's edits file is not read (it is left as it is, never written
/// over).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unread {
    /// A newer player wrote it.
    Newer,
    /// It is another song's record.
    OtherSong,
    /// It is damaged.
    Damaged,
}

impl Unread {
    /// In a few words.
    pub fn why(self) -> &'static str {
        match self {
            Unread::Newer => "the edits file was written by a newer player: not overwritten",
            Unread::OtherSong => "the edits file is another song's: not overwritten",
            Unread::Damaged => "the edits file is damaged: not overwritten",
        }
    }
}

/// `record` as its file holds it: the header, then the record as JSON.
pub fn to_text(record: &Record) -> String {
    let json = serde_json::to_string_pretty(record).expect("a record writes as JSON");
    cache::LYRIC_EDITS.wrap(&format!("{json}\n"))
}

/// What a file's `text` keeps, of the song `key` (its folder's name), in
/// any version of [`cache::LYRIC_EDITS`] up to this player's (the user's
/// work is kept); why not where it is not read.
pub fn from_text(text: &str, key: &str) -> Result<Kept, Unread> {
    let (version, body) = cache::LYRIC_EDITS.open(text).ok_or(Unread::Damaged)?;
    if version > record::VERSION {
        return Err(Unread::Newer);
    }
    if version == record::VERSION {
        let record: Record = serde_json::from_str(body).map_err(|_| Unread::Damaged)?;
        if record.audio.key != key {
            return Err(Unread::OtherSong);
        }
        return if record.valid(key) {
            Ok(Kept::Record(Box::new(record)))
        } else {
            Err(Unread::Damaged)
        };
    }
    // The player that wrote it, as its header names it.
    let player = (text.lines().next())
        .and_then(|h| h.split_once(" by "))
        .map_or("", |(_, p)| p.trim());
    legacy::read(version, body, key, player).ok_or(Unread::Damaged)
}

/// The key of the song whose folder is `song`: its folder's name.
fn key_of(song: &Path) -> String {
    song.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// The bytes of the song's edits file and what they keep, if it has one
/// (where it is now: while the data folder moves, not yet moved is where it
/// was); an error where it cannot be read now, or is not read ([`Unread`]).
fn read(song: &Path) -> io::Result<Option<(Vec<u8>, Kept)>> {
    match mover::read(&song.join(LYRIC_EDITS)) {
        Ok(bytes) => {
            let text = std::str::from_utf8(&bytes).map_err(|_| Unread::Damaged);
            let kept = text.and_then(|text| from_text(text, &key_of(song)));
            kept.map(|kept| Some((bytes, kept)))
                .map_err(|why| io::Error::other(why.why()))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// What the song's folder `song` keeps, if it has edits; an error where
/// they cannot be read now, or are not read (the file left as it is).
pub fn checked(song: &Path) -> io::Result<Option<Kept>> {
    read(song).map(|r| r.map(|(_, kept)| kept))
}

/// What the song's folder `song` keeps, if it has edits it can read now.
pub fn load(song: &Path) -> Option<Kept> {
    checked(song).ok().flatten()
}

/// The labels the record in the song's folder `song` holds: none where it
/// has no record (an older player's edits keep none); `None` where its
/// edits cannot be read now (a save then keeps the record's as they are).
pub fn labels(song: &Path) -> Option<Vec<Label>> {
    match checked(song) {
        Ok(Some(Kept::Record(r))) => Some(r.labels),
        Ok(_) => Some(Vec::new()),
        Err(_) => None,
    }
}

/// Why lyrics were not kept, and where what would have been written was
/// left instead ([`UNSAVED`]), where it could be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotKept {
    /// Why.
    pub why: String,
    /// The copy left beside the record.
    pub rescued: Option<PathBuf>,
}

/// Keeps `lyrics`, confirmed by hand ([`Origin::Hand`]), as the record of
/// the song whose folder is `song`, whole or not at all, at `now` (seconds
/// since 1970); its music file `duration` seconds long. Saved, its lines
/// take the place of those saved before and its last audit stays; audited,
/// they are its audit too. What the record kept that the lyrics do not hold
/// is carried over: its labels, its proposal. Never over a file that
/// cannot be read now or is not read ([`Unread`]); an older player's file
/// kept first ([`original`]). Not an audit with a sung word not timed. Where
/// it is not kept, what would have been written is left beside the record
/// ([`UNSAVED`]) where it can be.
pub fn keep(
    song: &Path,
    lyrics: &Lyrics,
    duration: Option<f64>,
    now: u64,
) -> Result<Record, NotKept> {
    keep_work(song, &HandWork::from(lyrics.clone()), duration, now)
}

/// Keeps `work` as [`keep`] keeps its lyrics, its labels in place of the
/// record's where it has them.
pub fn keep_work(
    song: &Path,
    work: &HandWork,
    duration: Option<f64>,
    now: u64,
) -> Result<Record, NotKept> {
    let lyrics = &work.lyrics;
    let Origin::Hand {
        status, corrected, ..
    } = &lyrics.timing.origin
    else {
        return Err(NotKept {
            why: "only lyrics confirmed by hand are kept".into(),
            rescued: None,
        });
    };
    let kept = read(song);
    let before = match &kept {
        Ok(Some((_, Kept::Record(r)))) => Some(&**r),
        _ => None,
    };
    let mut record = record_of(
        song,
        lyrics,
        *status,
        corrected.as_ref(),
        before,
        (duration, now),
    );
    if let Some(labels) = &work.labels {
        record.labels.clone_from(labels);
    }
    let written = kept.and_then(|kept| {
        if *status == Hand::Audited && lyrics.untimed() > 0 {
            return Err(io::Error::other(
                "an audit needs every sung word timed, or marked not to be sung",
            ));
        }
        if !record.valid(&key_of(song)) {
            return Err(io::Error::other(
                "these lyrics do not make a readable record",
            ));
        }
        if let Some((bytes, _)) = &kept {
            keep_original(song, bytes)?;
        }
        write(song, LYRIC_EDITS, &to_text(&record))
    });
    match written {
        Ok(_) => Ok(record),
        Err(e) => Err(NotKept {
            why: e.to_string(),
            rescued: aside(song, "unsaved", now, to_text(&record).as_bytes()).ok(),
        }),
    }
}

/// An older player's edits of the song whose folder is `song`, timed by
/// the aligner around their pins as `timed`, taken over as its saved
/// record (as [`keep`]): that timing as the user has seen it since,
/// correcting the aligner that made it.
pub fn take_over(
    song: &Path,
    timed: &Lyrics,
    duration: Option<f64>,
    now: u64,
) -> Result<Record, NotKept> {
    let mut saved = timed.clone();
    saved.timing.origin = timed.timing.origin.confirmed(Hand::Saved);
    keep(song, &saved, duration, now)
}

/// `lyrics` confirmed as `status`, correcting `corrected`, as the record of
/// the song whose folder is `song` at `now`, after the record `before`.
fn record_of(
    song: &Path,
    lyrics: &Lyrics,
    status: Hand,
    corrected: Option<&Maker>,
    before: Option<&Record>,
    (duration, now): (Option<f64>, u64),
) -> Record {
    let lines = record::lines_of(lyrics);
    let audit = match status {
        Hand::Audited => Some(Audit::now(lines.clone(), now)),
        Hand::Saved => before.and_then(|b| b.audit.clone()),
    };
    let truth = audit.as_ref().map_or(&lines, |a| &a.lines);
    let proposal = proposal_of(
        song,
        corrected,
        before.and_then(|b| b.proposal.as_ref()),
        truth,
    );
    Record {
        version: record::VERSION,
        conventions: Conventions::current(),
        audio: Audio {
            key: key_of(song),
            duration: duration.filter(|d| d.is_finite() && *d > 0.0),
            stems: stems_of(song),
        },
        source: lyrics.source.clone(),
        saved: When::At(now),
        audit,
        labels: before.map(|b| b.labels.clone()).unwrap_or_default(),
        proposal,
        player: cache::PLAYER.to_owned(),
        lines,
    }
}

/// Writes `text` as the file `name` of the song's folder `song`, whole or
/// not at all (where the folder is now); where it went.
fn write(song: &Path, name: &str, text: &str) -> io::Result<PathBuf> {
    let file = mover::current(&song.join(name));
    durable::write_atomic(&file, text.as_bytes())?;
    Ok(file)
}

/// The edits file of the song whose folder is `song`, `bytes`, kept beside
/// it as it is ([`original`]) where an older player wrote it and it is not
/// kept so yet: before it is first written over.
fn keep_original(song: &Path, bytes: &[u8]) -> io::Result<()> {
    let text = String::from_utf8_lossy(bytes);
    let Some((version, _)) = cache::LYRIC_EDITS.open(&text) else {
        return Ok(());
    };
    let name = original(version);
    if version >= record::VERSION || mover::locate(&song.join(&name)).exists() {
        return Ok(());
    }
    let file = mover::current(&song.join(name));
    durable::write_atomic(&file, bytes)
}

/// Revert: the edits of the song whose folder is `song` forgotten at `now`
/// (its text as found, timed by the aligner again), its file set aside as
/// it is ([`REVERTED`], beside any set aside before), never deleted.
pub fn forget(song: &Path, now: u64) -> io::Result<()> {
    let file = song.join(LYRIC_EDITS);
    let bytes = match mover::read(&file) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    aside(song, "reverted", now, &bytes)?;
    mover::remove(&file)
}

/// The proposal of a record correcting the aligner `corrected` (else the
/// one the record's `kept` proposal names) of the song whose folder is
/// `song`, its words paired with `truth`: as `kept` holds them, else as the
/// song's folder keeps that aligner's timing (its timing of the text found,
/// or that aligner's take, matched by version alone where the name is not
/// known); none where it keeps neither. None where no aligner is named.
fn proposal_of(
    song: &Path,
    corrected: Option<&Maker>,
    kept: Option<&Proposal>,
    truth: &[Line],
) -> Option<Proposal> {
    let mut proposal = match (corrected, kept) {
        (Some(m), _) => Proposal {
            maker: Some(m.name.clone()),
            version: m.version,
            words: Vec::new(),
        },
        (None, Some(p)) => Proposal {
            words: Vec::new(),
            ..p.clone()
        },
        (None, None) => return None,
    };
    let same = |p: &&Proposal| p.maker == proposal.maker && p.version == proposal.version;
    if let Some(p) = kept.filter(same).filter(|p| !p.words.is_empty()) {
        proposal.words = p.words.clone();
    } else {
        let by = |l: &Lyrics| l.timing.origin.aligner().is_some_and(|m| proposal.is_of(m));
        let take = (super::store::timed(song).filter(by))
            .or_else(|| super::versions::kept(song, proposal.version).filter(by));
        proposal.words = take.map_or_else(Vec::new, |t| record::proposed(&t));
    }
    record::pair(&mut proposal.words, truth);
    Some(proposal)
}

/// The stems of the song whose folder is `song` as their manifest names
/// them, where it has them.
fn stems_of(song: &Path) -> Option<Stems> {
    use crate::store::pieces::{commit, registry};
    let m = commit::read(song, registry::STEMS).ok()??;
    let weights = (m.inputs.iter())
        .find(|i| i.from.starts_with("model:"))
        .map(|i| i.digest.to_string());
    Some(Stems {
        maker: m.maker.0,
        version: m.maker.1,
        weights,
    })
}

/// Every record with an audit in the songs' folder `songs` (`ab/cd/<key>`),
/// in the order of their keys: the user's hand-labelled dataset (each
/// audit's lines are its truth). A proposal whose words were not at hand
/// when it was written gets them from the song's folder where it keeps
/// them now (read only: nothing is written). An error names a file that
/// cannot be read.
pub fn audits(songs: &Path) -> io::Result<Vec<Record>> {
    let dirs = |dir: &Path| -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                out.push(entry.path());
            }
        }
        out.sort();
        Ok(out)
    };
    let mut out = Vec::new();
    for first in dirs(songs)? {
        for second in dirs(&first)? {
            for song in dirs(&second)? {
                let named = |e: io::Error| {
                    let at = song.join(LYRIC_EDITS);
                    io::Error::other(format!("{}: {e}", at.display()))
                };
                let Some(Kept::Record(mut r)) = checked(&song).map_err(named)? else {
                    continue;
                };
                let Some(audit) = &r.audit else {
                    continue;
                };
                if r.proposal.as_ref().is_some_and(|p| p.words.is_empty()) {
                    let truth = audit.lines.clone();
                    r.proposal = proposal_of(&song, None, r.proposal.as_ref(), &truth);
                }
                out.push(*r);
            }
        }
    }
    Ok(out)
}

/// `record` as one line of the dataset ([`audits`]): its JSON on one line,
/// with the music file's `path` where it is known (null where not).
pub fn dataset_line(record: &Record, path: Option<&Path>) -> String {
    #[derive(serde::Serialize)]
    struct Line<'a> {
        path: Option<String>,
        #[serde(flatten)]
        record: &'a Record,
    }
    let path = path.map(|p| p.to_string_lossy().into_owned());
    let line = serde_json::to_string(&Line { path, record }).expect("a record writes as JSON");
    format!("{line}\n")
}

#[cfg(test)]
mod tests;
