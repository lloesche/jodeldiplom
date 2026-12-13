//! A song's vocal tracks, as the editor's inspector shows them: the
//! voice's spectrogram, the letters the speech model heard frame by frame,
//! and what the recogniser heard window by window and in the whole
//! transcript. Made from the song's evidence ([`super::evidence`]) as its
//! words are timed, kept as the piece [`VOCAL_TRACKS`]; for a song timed
//! before, made when the inspector first asks ([`load`]). The inspector
//! reads only this, never the evidence itself nor a model.
//!
//! The file: a line of JSON, the rows of marks (`[name, [mark…]]`), then
//! the spectrogram's columns, 64 bytes each.

mod spectrum;

use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use spectrum::Spectrum;

use super::evidence::{self, Capture};
use super::WordTimer;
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
    /// Whether both of the recogniser's passes ran.
    pub complete: bool,
}

impl VocalTracks {
    /// The tracks of `capture`, `complete` or not: the letters the speech
    /// model is surest of frame by frame (a letter held over frames one
    /// mark), the windows' glimpses, the transcript's parts.
    pub fn of(capture: &Capture, complete: bool) -> VocalTracks {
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
            complete,
        }
    }

    /// Their file's bytes.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(&self.rows)?;
        bytes.push(b'\n');
        bytes.extend_from_slice(self.spectrum.0.as_flattened());
        Ok(bytes)
    }

    /// The tracks in their file's bytes (kept: complete); none where they
    /// are not of this format.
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
            complete: true,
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

/// The vocal tracks kept of the song's folder `song`, where they stand
/// (made from its evidence as it is kept now).
fn standing(song: &Path) -> Option<VocalTracks> {
    let p = piece(VOCAL_TRACKS);
    let m = commit::read(song, VOCAL_TRACKS).ok()??;
    let digests = check::digests(p, &SongWorld::of(song)).ok()?;
    if check::judge(p, Some(&m), &digests) != State::Current {
        return None;
    }
    let file = m.outputs.iter().find(|o| TRACKS_FILE.names(&o.name))?;
    VocalTracks::from_bytes(&mover::read(&song.join(&file.name)).ok()?)
}

/// Keeps the tracks of `capture` (`complete`: tracks of an incomplete
/// hearing are not kept, it is heard again) as the song's folder `song`'s,
/// where those kept do not stand; made from its evidence as kept now.
pub(super) fn keep(song: &Path, capture: &Capture, complete: bool) {
    if !complete || standing(song).is_some() {
        return;
    }
    let p = piece(VOCAL_TRACKS);
    let kept = (|| -> io::Result<()> {
        let digests = check::digests(p, &SongWorld::of(song))?;
        if let Some(what) = check::wanting(p, &digests) {
            return Err(io::Error::other(format!("its {what} is not kept")));
        }
        let mut staging = commit::begin(song, p, &digests);
        staging.write(&TRACKS_FILE, &VocalTracks::of(capture, true).to_bytes()?)?;
        staging.commit().map(|_| ())
    })();
    if let Err(e) = kept {
        crate::trace::note(format_args!(
            "lyrics: {}: its vocal tracks not kept: {e}",
            song.display()
        ));
    }
}

/// The vocal tracks of the song at `path`: as kept, where they stand; else
/// made now from its evidence, kept or gathered by `timer` (on the GPU,
/// for a song timed before its evidence was kept). Only a song known by
/// its key: an audio file not in the index is never read whole for it.
pub fn load(
    songs: Option<&Songs>,
    timer: Option<&dyn WordTimer>,
    path: &Path,
) -> Result<VocalTracks, String> {
    const NONE: &str = "Vocal tracks unavailable";
    let songs = songs.ok_or(NONE)?;
    let song = songs.folder_of(songs.lookup(path).ok_or(NONE)?);
    if let Some(tracks) = standing(&song) {
        return Ok(tracks);
    }
    let kept = match evidence::read(&song) {
        Some(kept) if kept.complete => kept,
        _ => timer.ok_or(NONE)?.evidence(path)?,
    };
    keep(&song, &kept.capture, kept.complete);
    Ok(VocalTracks::of(&kept.capture, kept.complete))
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
        let tracks = VocalTracks::of(&c, true);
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

    /// A song timed before its evidence was kept: its tracks made when the
    /// inspector first asks, from its evidence (gathered by the timer, here
    /// kept already), and kept; then read as they are, until the evidence
    /// they were made from is kept anew. Never for a song not in the index,
    /// nor with nothing to gather its evidence.
    #[test]
    fn the_inspector_makes_the_tracks_of_a_song_timed_before() {
        let d = jodel_testkit::TempDir::new("vocal-tracks");
        let songs = Songs::open(d.join("cache"));
        let path = d.join("song.flac");
        durable::write_atomic(&path, b"no audio").unwrap();
        assert!(load(Some(&songs), None, &path).is_err(), "not in the index");
        let song = songs.folder(&path).unwrap();
        assert!(load(Some(&songs), None, &path).is_err(), "no evidence");
        assert!(standing(&song).is_none());
        let c = capture();
        evidence::save(&song, &c, true).unwrap();
        let made = load(Some(&songs), None, &path).unwrap();
        assert_eq!(made, VocalTracks::of(&c, true));
        assert_eq!(standing(&song), Some(made.clone()));
        // Its evidence kept anew (heard otherwise): made again from it.
        let mut heard = c.clone();
        heard.transcript.parts[0].text = "heard again".into();
        evidence::save(&song, &heard, true).unwrap();
        assert!(standing(&song).is_none());
        assert_eq!(
            load(Some(&songs), None, &path).unwrap(),
            VocalTracks::of(&heard, true)
        );
        // An incomplete hearing is heard again first: with nothing to hear
        // it, none.
        evidence::save(&song, &c, false).unwrap();
        assert!(load(Some(&songs), None, &path).is_err());
    }
}
