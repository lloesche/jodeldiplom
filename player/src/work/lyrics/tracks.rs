//! A song's vocal tracks, as the editor's inspector shows them: the
//! voice's spectrogram, the letters the speech model heard frame by frame,
//! and what the recogniser heard window by window and in the whole
//! transcript. Made from the song's evidence ([`super::evidence`]) as its
//! words are timed, or as its preparation keeps its evidence whole and
//! current, kept as the piece [`VOCAL_TRACKS`]. The inspector only reads
//! this ([`load`]), never the evidence itself nor a model: where it is not
//! kept, the song is not prepared, and its preparation makes it.
//!
//! The file: a line of JSON, the rows of marks (`[name, [mark…]]`), then
//! the spectrogram's columns, 64 bytes each.

mod spectrum;

use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use spectrum::Spectrum;

use super::evidence::{self, Capture};
use crate::core::karaoke::edit::inspect::TrackKind;
use crate::store::mover;
use crate::store::pieces::registry::{piece, TRACKS_FILE, VOCAL_TRACKS};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, commit, State};
use crate::store::song::Songs;

/// A mark on a track: a stretch of the song, what was heard there (or
/// timed), and how surely (0 to 1). The inspector's every row is of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    /// Its start, seconds.
    pub start: f64,
    /// Its end, seconds.
    pub end: f64,
    /// What was heard.
    pub text: String,
    /// How surely.
    pub strength: f32,
}

impl Mark {
    /// The mark of `text` from `start` to `end`, sure.
    pub fn new(start: f64, end: f64, text: String) -> Mark {
        Mark {
            start,
            end,
            text,
            strength: 1.,
        }
    }
}

/// `marks` as a row has them: those of a time, by their starts.
pub fn row(mut marks: Vec<Mark>) -> Vec<Mark> {
    marks.retain(|m| m.start.is_finite() && m.end.is_finite());
    marks.sort_by(|a, b| a.start.total_cmp(&b.start));
    marks
}

/// A song's vocal tracks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VocalTracks {
    /// The voice's spectrogram.
    pub spectrum: Spectrum,
    /// The rows of marks, each by its name: `Letters`, `Windows`, `ASR`
    /// ([`kind`]).
    pub rows: Vec<(String, Vec<Mark>)>,
}

impl VocalTracks {
    /// The tracks of `capture`: the letters the speech model is surest of
    /// frame by frame (a letter held over frames one mark), the windows'
    /// glimpses, the transcript's parts.
    pub fn of(capture: &Capture) -> VocalTracks {
        let e = &capture.emissions;
        let v = jodel_lyrics::tokens::WAV2VEC2_960H;
        let mut letters: Vec<Mark> = Vec::new();
        if e.tokens == v.tokens.len() {
            for (i, row) in e.logp.chunks_exact(e.tokens).enumerate() {
                let Some((id, p)) = (row.iter().enumerate())
                    .filter(|(k, _)| *k != v.blank as usize && *k != v.separator as usize)
                    .max_by(|a, b| a.1.total_cmp(b.1))
                else {
                    continue;
                };
                let strength = p.exp();
                if !(0.02..=1.).contains(&strength) {
                    continue;
                }
                let start = e.clock().time(i);
                let (text, end) = (v.tokens[id], start + e.frame_seconds);
                match letters
                    .last_mut()
                    .filter(|l| l.text == text && (l.end - start).abs() < 1e-6)
                {
                    Some(last) => {
                        last.end = end;
                        last.strength = last.strength.max(strength);
                    }
                    None => letters.push(Mark {
                        start,
                        end,
                        text: text.into(),
                        strength,
                    }),
                }
            }
        }
        let heard = |parts: &[jodel_lyrics::asr::Part]| -> Vec<Mark> {
            (parts.iter())
                .map(|p| Mark::new(p.start, p.end, p.text.clone()))
                .collect()
        };
        let rows = [
            (TrackKind::Letters, letters),
            (TrackKind::Windows, heard(&capture.glimpses)),
            (TrackKind::Asr, heard(&capture.transcript.parts)),
        ]
        .into_iter()
        .filter_map(|(kind, marks)| Some((name(kind)?.to_owned(), row(marks))))
        .filter(|(_, marks)| !marks.is_empty())
        .collect();
        VocalTracks {
            spectrum: Spectrum::new(&capture.voice),
            rows,
        }
    }

    /// Their file's bytes.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(&self.rows)?;
        bytes.push(b'\n');
        bytes.extend_from_slice(self.spectrum.0.as_flattened());
        Ok(bytes)
    }

    /// The tracks in their file's bytes; none where they are not of this
    /// format.
    pub fn from_bytes(bytes: &[u8]) -> Option<VocalTracks> {
        let mut fields = bytes.splitn(2, |&b| b == b'\n');
        let rows = serde_json::from_slice(fields.next()?).ok()?;
        let (columns, odd) = fields.next()?.as_chunks::<64>();
        if columns.is_empty() || !odd.is_empty() {
            return None;
        }
        Some(VocalTracks {
            spectrum: Spectrum(columns.to_vec()),
            rows,
        })
    }
}

/// The name the file keeps a row of `kind` under (only the recogniser's
/// rows are kept).
fn name(kind: TrackKind) -> Option<&'static str> {
    match kind {
        TrackKind::Letters => Some("Letters"),
        TrackKind::Windows => Some("Windows"),
        TrackKind::Asr => Some("ASR"),
        _ => None,
    }
}

/// What a row the file keeps under `row` shows ([`name`]); none for a name
/// this player does not know.
pub fn kind(row: &str) -> Option<TrackKind> {
    [TrackKind::Letters, TrackKind::Windows, TrackKind::Asr]
        .into_iter()
        .find(|k| name(*k) == Some(row))
}

/// The manifest of the vocal tracks kept of the song's folder `song`, where
/// they stand (made from its evidence as it is kept now); none where they
/// do not, or cannot be read now. Their file is not decoded.
fn manifest(song: &Path) -> Option<crate::store::pieces::Manifest> {
    let p = piece(VOCAL_TRACKS);
    let m = commit::read(song, VOCAL_TRACKS).ok()??;
    let digests = check::digests(p, &SongWorld::of(song)).ok()?;
    (check::judge(p, Some(&m), &digests) == State::Current).then_some(m)
}

/// Whether the vocal tracks kept of the song's folder `song` stand, by
/// their manifest alone (nothing decoded): what preparation checks.
pub fn stands(song: &Path) -> bool {
    manifest(song).is_some()
}

/// The vocal tracks kept of the song's folder `song`, as its manifest
/// `m` (standing) names them; an error where their file cannot be read or
/// is not of their format.
fn read(song: &Path, m: &crate::store::pieces::Manifest) -> io::Result<VocalTracks> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "its vocal tracks are damaged");
    let file = m
        .outputs
        .iter()
        .find(|o| TRACKS_FILE.names(&o.name))
        .ok_or_else(bad)?;
    VocalTracks::from_bytes(&mover::read(&song.join(&file.name))?).ok_or_else(bad)
}

/// What came of keeping a song's vocal tracks ([`keep`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Keep {
    /// Those kept stood already: nothing written.
    Stood,
    /// Written now.
    Written,
    /// Not kept (said in the trace).
    Failed,
}

/// Keeps the tracks of `capture`, the song's folder `song`'s complete
/// evidence as kept now, as its vocal tracks, where those kept do not
/// stand (tracks of an incomplete hearing are never kept).
pub(super) fn keep(song: &Path, capture: &Capture) -> Keep {
    if stands(song) {
        return Keep::Stood;
    }
    let p = piece(VOCAL_TRACKS);
    let kept = (|| -> io::Result<()> {
        let digests = check::digests(p, &SongWorld::of(song))?;
        if let Some(what) = check::wanting(p, &digests) {
            return Err(io::Error::other(format!("its {what} is not kept")));
        }
        let mut staging = commit::begin(song, p, &digests);
        staging.write(&TRACKS_FILE, &VocalTracks::of(capture).to_bytes()?)?;
        staging.commit().map(|_| ())
    })();
    match kept {
        Ok(()) => Keep::Written,
        Err(e) => {
            crate::trace::note(format_args!(
                "lyrics: {}: its vocal tracks not kept: {e}",
                song.display()
            ));
            Keep::Failed
        }
    }
}

/// Why a song's vocal tracks are not prepared ([`readiness`]); the one
/// place it is put in words ([`std::fmt::Display`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotPrepared {
    /// Its evidence complete, the tracks not made of it yet.
    TracksNotMade,
    /// Its evidence stands so (never complete here).
    Evidence(evidence::Standing),
}

impl std::fmt::Display for NotPrepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use evidence::Standing;
        let standing = match self {
            NotPrepared::TracksNotMade => return f.write_str("its vocal tracks are not made yet"),
            NotPrepared::Evidence(standing) => standing,
        };
        match standing {
            Standing::Complete => f.write_str("its vocal tracks are not made yet"),
            Standing::Missing => f.write_str("no evidence of the voice kept yet"),
            Standing::Incomplete => f.write_str("the voice's evidence is incomplete"),
            Standing::Waiting(what) => write!(f, "its {what} is not kept yet"),
            Standing::Stale(why) => {
                f.write_str("the voice's evidence is out of date (")?;
                for (k, why) in why.iter().enumerate() {
                    let sep = if k == 0 { "" } else { ", " };
                    match why {
                        check::Why::Format => write!(f, "{sep}an older format"),
                        check::Why::Maker => write!(f, "{sep}an older maker"),
                        check::Why::Input(from, _) => {
                            write!(f, "{sep}its {} changed", from.label())
                        }
                        check::Why::Dropped(from, _) => write!(f, "{sep}{from} no longer read"),
                    }?;
                }
                f.write_str(")")
            }
        }
    }
}

/// Why the inspector has no vocal tracks of a song ([`load`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoTracks {
    /// The song's preparation has not kept them (yet): why, and why it gave
    /// up on them this run where it did (tried again next run). It is the
    /// preparation's to make them; nothing is made while the inspector
    /// asks.
    NotPrepared {
        /// Why.
        why: NotPrepared,
        /// Why preparation gave up on them this run, where it did.
        gave_up: Option<String>,
    },
    /// None to be had for it: why.
    Unavailable(String),
}

/// Where the vocal tracks of the song's folder `song` stand: none where
/// they stand (by their manifest), else why not, by where its evidence
/// stands ([`evidence::standing`]). Only read; nothing decoded. An error
/// where it cannot be read now. What preparation goes by
/// ([`super::timing::keep_evidence`]), and what the inspector reads
/// ([`prepared`]).
pub fn readiness(song: &Path) -> io::Result<Option<NotPrepared>> {
    if stands(song) {
        return Ok(None);
    }
    Ok(Some(match evidence::standing(song)? {
        evidence::Standing::Complete => NotPrepared::TracksNotMade,
        standing => NotPrepared::Evidence(standing),
    }))
}

/// The vocal tracks of the song's folder `song` as its preparation kept
/// them, where they stand ([`readiness`]); else why not. Only read.
/// Standing but not to be read (their file gone or damaged since their
/// manifest was judged): an error, never "not made" (nothing would make
/// them again).
pub fn prepared(song: &Path) -> io::Result<Result<VocalTracks, NotPrepared>> {
    if let Some(why) = readiness(song)? {
        return Ok(Err(why));
    }
    let m = manifest(song).ok_or_else(|| io::Error::other("its vocal tracks were let go"))?;
    read(song, &m).map(Ok)
}

/// The vocal tracks of the song at `path`, as its preparation kept them
/// ([`prepared`]: only read, never made here, no model nor the GPU run for
/// them, whatever is missing). Only a song in the index: a file it does not
/// know is unavailable (it is not one the queue prepares).
pub fn load(songs: Option<&Songs>, path: &Path) -> Result<VocalTracks, NoTracks> {
    let none = || NoTracks::Unavailable("Vocal tracks unavailable".into());
    let songs = songs.ok_or_else(none)?;
    let song = songs.folder_of(songs.lookup(path).ok_or_else(none)?);
    match prepared(&song) {
        Ok(Ok(tracks)) => Ok(tracks),
        Ok(Err(why)) => Err(NoTracks::NotPrepared { why, gave_up: None }),
        Err(e) => Err(NoTracks::Unavailable(format!(
            "Vocal tracks not read now: {e}"
        ))),
    }
}
#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use jodel_lyrics::asr::{Part, Transcript};
    use jodel_lyrics::ctc::Emissions;
    use jodel_lyrics::notes::Pitch;

    /// A capture of a word heard: its voice, the speech model surest of an
    /// `E` at three frames (two of them one after the other).
    pub(in crate::work::lyrics) fn capture() -> Capture {
        let tokens = jodel_lyrics::tokens::WAV2VEC2_960H.tokens.len();
        let mut logp = vec![f32::NEG_INFINITY; tokens * 5];
        for i in [1, 2, 4] {
            logp[i * tokens + 5] = 0.8f32.ln();
        }
        let part = |text: &str| Part {
            start: 1.,
            end: 2.,
            text: text.into(),
        };
        Capture {
            voice: vec![0.1; 320],
            pitch: Pitch {
                cents: vec![6500],
                sure: vec![150],
            },
            transcript: Transcript {
                language: "en".into(),
                parts: vec![part("heard")],
                ids: vec![1, 2],
                text: "heard".into(),
            },
            glimpses: vec![part("glimpsed")],
            emissions: Emissions {
                tokens,
                frame_seconds: 0.02,
                logp,
            },
        }
    }

    /// The letters keep the speech model's frame clock, a letter held over
    /// frames one mark and the same letter again another; the windows and
    /// the transcript each a row; the spectrogram a column every 10 ms.
    #[test]
    fn the_tracks_keep_the_frame_clock_and_part_repeated_letters() {
        let c = capture();
        let tracks = VocalTracks::of(&c);
        let names: Vec<&str> = tracks.rows.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["Letters", "Windows", "ASR"]);
        let kinds: Vec<Option<TrackKind>> = names.iter().map(|n| kind(n)).collect();
        assert_eq!(
            kinds,
            [
                Some(TrackKind::Letters),
                Some(TrackKind::Windows),
                Some(TrackKind::Asr)
            ]
        );
        let letters = &tracks.rows[0].1;
        assert_eq!(letters.len(), 2);
        assert_eq!(letters[0].text, "E");
        assert_eq!(letters[0].start, c.emissions.clock().time(1));
        assert_eq!(letters[0].end, c.emissions.clock().time(1) + 0.04);
        assert_eq!(letters[1].start, c.emissions.clock().time(4));
        assert_eq!(tracks.rows[2].1[0].text, "heard");
        assert_eq!(tracks.spectrum.0.len(), 2);
        // Their file read back the same.
        let back = VocalTracks::from_bytes(&tracks.to_bytes().unwrap()).unwrap();
        assert_eq!(back, tracks);
        assert!(VocalTracks::from_bytes(b"[]\n").is_none());
    }

    /// The inspector only reads the tracks its preparation kept: where they
    /// do not stand it is told why the song is not prepared (no evidence,
    /// evidence incomplete, tracks not made of it), and nothing is made
    /// meanwhile; a file not in the index is unavailable; once kept, read
    /// as they are until the evidence they were made from is kept anew.
    #[test]
    fn the_inspector_reads_only_what_preparation_kept() {
        let d = jodel_testkit::TempDir::new("vocal-tracks");
        let songs = Songs::open(d.join("cache"));
        let path = d.join("song.flac");
        durable::write_atomic(&path, b"no audio").unwrap();
        let unprepared = |why| Err(NoTracks::NotPrepared { why, gave_up: None });
        let evidence_is = |s| NotPrepared::Evidence(s);
        let unavailable =
            |r: Result<VocalTracks, NoTracks>| matches!(r, Err(NoTracks::Unavailable(_)));
        assert!(unavailable(load(Some(&songs), &path)), "not in the index");
        assert!(unavailable(load(None, &path)));
        let song = songs.folder(&path).unwrap();
        assert_eq!(
            load(Some(&songs), &path),
            unprepared(evidence_is(evidence::Standing::Missing))
        );
        let c = capture();
        evidence::save(&song, &c, true).unwrap();
        assert_eq!(
            evidence::standing(&song).unwrap(),
            evidence::Standing::Complete
        );
        // Its evidence kept, its tracks not made of it: not made here.
        assert_eq!(
            load(Some(&songs), &path),
            unprepared(NotPrepared::TracksNotMade)
        );
        assert!(!stands(&song));
        assert_eq!(keep(&song, &c), Keep::Written);
        assert_eq!(keep(&song, &c), Keep::Stood);
        assert!(stands(&song));
        let made = load(Some(&songs), &path).unwrap();
        assert_eq!(made, VocalTracks::of(&c));
        assert_eq!(prepared(&song).unwrap(), Ok(made));
        // Its evidence kept anew, incomplete: the tracks no longer stand.
        evidence::save(&song, &c, false).unwrap();
        assert_eq!(
            evidence::standing(&song).unwrap(),
            evidence::Standing::Incomplete
        );
        assert_eq!(
            load(Some(&songs), &path),
            unprepared(evidence_is(evidence::Standing::Incomplete))
        );
        // Standing by their manifest but not of their format: unavailable
        // (an error), never "not made".
        evidence::save(&song, &c, true).unwrap();
        let p = piece(VOCAL_TRACKS);
        let digests = check::digests(p, &SongWorld::of(&song)).unwrap();
        let mut staging = commit::begin(&song, p, &digests);
        staging.write(&TRACKS_FILE, b"not vocal tracks").unwrap();
        staging.commit().unwrap();
        assert!(stands(&song));
        assert!(prepared(&song).is_err());
        assert!(matches!(
            load(Some(&songs), &path),
            Err(NoTracks::Unavailable(_))
        ));
        // Put in words in one place.
        assert_eq!(
            evidence_is(evidence::Standing::Incomplete).to_string(),
            "the voice's evidence is incomplete"
        );
        let stale = evidence_is(evidence::Standing::Stale(vec![
            check::Why::Maker,
            check::Why::Format,
        ]));
        assert_eq!(
            stale.to_string(),
            "the voice's evidence is out of date (an older maker, an older format)"
        );
    }
}
