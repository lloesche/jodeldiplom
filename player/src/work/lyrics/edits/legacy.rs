//! The edits files older players wrote (versions 1 to 3 of
//! [`crate::store::cache::LYRIC_EDITS`]), read and taken over: nothing the
//! user saved is lost.
//!
//! Versions 1 and 2, and 3 without an audit, kept the words and only what
//! was set on them by hand, a line each after a key line and the text's
//! source:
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
//! `key` is the song's key (one written before songs had folders of their
//! own has its path and size, read all the same: the file's folder says
//! whose it is); `source` where the text was found ([`Source::name`]);
//! then the lines in order, `line` for a sung one and `break` for a break
//! in the singing, each `word` after its line as `word START END MARKS
//! TEXT`: the times set by hand in seconds (`- -`: none), `MARKS` `-` or
//! `not-sung`, `voice:DB` (dB against the voice as recorded) and
//! `pitch:START>END` (its pitch set by hand at its start and its end,
//! hundredths of a MIDI note in the song's own key; version 2 on) joined
//! by a comma, and the word as written (no white space). Version 1 (no
//! pitches) reads as it was. Such edits are read as they were
//! ([`super::Kept::Pins`]): the aligner times the words around those set
//! by hand, and the song is taken over as a saved record once a timing of
//! them is at hand (by the lyrics' worker, never a look-up:
//! [`crate::work::lyrics::finder::takes_over`]).
//!
//! Version 3 kept an audited song as `audit ` and the whole of the
//! player's lyrics then, as JSON, after the key line: read here by a copy
//! of that shape of its own (never the player's lyrics now, which may grow
//! fields), taken over as an audited record: its audit marked as made
//! before the conventions were written down, when unknown, and how many of
//! its sung words have no times (an audit made now has none). Its
//! aligner's name was not kept, only its version.

use serde::Deserialize;

use jodel_lyrics::{Detail, Line, Lyrics, Maker, Source, Timing, Word, WordEdit};

use super::record::{self, Audio, Conventions, Proposal, Record, When};
use super::Kept;

/// The edits of an older version's file: its `version`, its `body` after
/// the header, the song's `key` (its folder's name), and the `player` that
/// wrote it.
pub(super) fn read(version: u32, body: &str, key: &str, player: &str) -> Option<Kept> {
    let mut lines = body.lines();
    lines.next()?.strip_prefix("key ")?;
    let header = lines.next()?;
    if version == 3 {
        if let Some(json) = header.strip_prefix("audit ") {
            if lines.next().is_some() {
                return None;
            }
            return audit(json, key, player).map(|r| Kept::Record(Box::new(r)));
        }
    }
    pins(header, lines).map(Kept::Pins)
}

/// The edits of a pin-only file: `header` its source line, then its
/// `lines`.
fn pins<'a>(header: &str, lines: impl Iterator<Item = &'a str>) -> Option<Lyrics> {
    let source = Source::parse(header.strip_prefix("source ")?)?;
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

/// Version 3's audit: the lyrics as the player held them then, what of
/// them is read.
#[derive(Deserialize)]
struct Audit {
    lines: Vec<AuditLine>,
    source: AuditSource,
    timing: AuditTiming,
}

#[derive(Deserialize)]
struct AuditLine {
    words: Vec<AuditWord>,
    #[serde(default)]
    is_break: bool,
}

#[derive(Deserialize)]
struct AuditWord {
    text: String,
    start: Option<f64>,
    end: Option<f64>,
    #[serde(default)]
    backing: bool,
    #[serde(default)]
    omitted: bool,
    #[serde(default)]
    letters: Vec<f32>,
    #[serde(default)]
    edit: AuditEdit,
}

#[derive(Deserialize, Default)]
struct AuditEdit {
    pin: Option<(f64, f64)>,
    #[serde(default)]
    not_sung: bool,
    voice_db: Option<f32>,
    pitch: Option<(f64, f64)>,
}

#[derive(Deserialize)]
enum AuditSource {
    Tag,
    Sidecar,
    Lrclib,
    Transcribed(AuditMaker),
    Unknown,
}

#[derive(Deserialize)]
struct AuditMaker {
    name: String,
    version: u32,
}

#[derive(Deserialize)]
struct AuditTiming {
    by: Option<AuditMaker>,
}

/// Version 3's audit in `json` of the song `key`, written by `player`, as
/// an audited record: its audit made before the conventions were written
/// down, when not known, its sung words with no times counted (kept
/// audited: so it was); its aligner known by its version only.
fn audit(json: &str, key: &str, player: &str) -> Option<Record> {
    let audit: Audit = serde_json::from_str(json).ok()?;
    // Version 3 marked its audits so, the aligner's version kept.
    let by = audit.timing.by.filter(|m| m.name == "audited")?;
    let word = |w: AuditWord| {
        let mut out = Word::new(w.text);
        (out.start, out.end, out.backing) = (w.start, w.end, w.backing);
        (out.omitted, out.letters) = (w.omitted, w.letters);
        out.edit = WordEdit {
            pin: w.edit.pin,
            not_sung: w.edit.not_sung,
            voice_db: w.edit.voice_db,
            pitch: w.edit.pitch,
        };
        out
    };
    let lines = (audit.lines.into_iter())
        .map(|l| Line {
            words: l.words.into_iter().map(word).collect(),
            is_break: l.is_break,
            ..Line::default()
        })
        .collect();
    let source = match audit.source {
        AuditSource::Tag => Source::Tag,
        AuditSource::Sidecar => Source::Sidecar,
        AuditSource::Lrclib => Source::Lrclib,
        AuditSource::Transcribed(m) => Source::Transcribed(Maker::new(m.name, m.version)),
        AuditSource::Unknown => Source::Unknown,
    };
    let lyrics = Lyrics {
        lines,
        source,
        timing: Timing {
            detail: Detail::Words,
            ..Timing::default()
        },
    };
    let lines = record::lines_of(&lyrics);
    let taken = || When::TakenOver {
        player: player.to_owned(),
    };
    let audit = record::Audit {
        untimed: lyrics.untimed(),
        lines: lines.clone(),
        at: taken(),
        conventions: None,
    };
    let out = Record {
        version: record::VERSION,
        conventions: Conventions::current(),
        audio: Audio {
            key: key.to_owned(),
            duration: None,
            stems: None,
        },
        source: lyrics.source,
        lines,
        saved: taken(),
        audit: Some(audit),
        labels: Vec::new(),
        proposal: Some(Proposal {
            maker: None,
            version: by.version,
            words: Vec::new(),
        }),
        player: player.to_owned(),
    };
    out.valid(key).then_some(out)
}
