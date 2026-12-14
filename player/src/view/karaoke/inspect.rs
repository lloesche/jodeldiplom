//! Inspect's comparison rows ([`crate::core::karaoke::edit::inspect`]),
//! derived from the state: the core keeps none, so nothing has to remember
//! to make them again when a take, a save or the vocal tracks come. The
//! window makes them once a frame ([`made`]), the same rows again while
//! what they are made from is the same (so its lanes see the rows they
//! painted, unchanged).

use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;

use jodel_lyrics::Lyrics;

use crate::core::karaoke::edit::inspect::{Evidence, Mark, Track, TrackKind};
use crate::core::karaoke::edit::{edit_mode, found_text, Showing};
use crate::core::State;

/// Inspect's rows as made last, and what from.
#[derive(Clone, Debug, Default)]
pub(crate) struct Rows {
    /// What they were made from (none: Inspect closed).
    from: Option<Inputs>,
    /// Every row, in order.
    all: Arc<Vec<Track>>,
}

impl Rows {
    /// Every row, in order.
    pub(crate) fn all(&self) -> &Arc<Vec<Track>> {
        &self.all
    }
}

/// What Inspect's rows are made from: the song, the timing shown, its takes,
/// the lyrics it began on, the text found and the vocal tracks (held, so
/// none is another's while these are kept), and what was saved by hand
/// (its words and times, as a digest).
#[derive(Clone, Debug)]
struct Inputs {
    path: PathBuf,
    showing: Showing,
    takes: Vec<Arc<Lyrics>>,
    original: Option<Arc<Lyrics>>,
    found: Option<Arc<Lyrics>>,
    evidence: Option<Arc<Evidence>>,
    saved: u64,
}

impl PartialEq for Inputs {
    fn eq(&self, b: &Inputs) -> bool {
        let same = |a: &Option<Arc<Lyrics>>, b: &Option<Arc<Lyrics>>| match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        let evidence = match (&self.evidence, &b.evidence) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        self.path == b.path
            && self.showing == b.showing
            && self.saved == b.saved
            && self.takes.len() == b.takes.len()
            && (self.takes.iter().zip(&b.takes)).all(|(a, b)| Arc::ptr_eq(a, b))
            && same(&self.original, &b.original)
            && same(&self.found, &b.found)
            && evidence
    }
}

/// Inspect's rows for `state` now: `last`'s again where they are made from
/// the same, else made anew ([`rows`]).
pub(crate) fn made(state: &State, last: Rows) -> Rows {
    let from = edit_mode(state).filter(|e| e.inspector.open).map(|e| {
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        let saved = &e.editor.saved;
        format!("{:?}", saved.timing.origin.hand()).hash(&mut digest);
        for (_, w) in saved.words() {
            (
                &w.text,
                w.start.map(f64::to_bits),
                w.end.map(f64::to_bits),
                w.omitted,
            )
                .hash(&mut digest);
        }
        Inputs {
            path: e.editor.path.clone(),
            showing: e.showing(),
            takes: e.takes().to_vec(),
            original: e.inspector.original.clone(),
            found: found_text(state, &e.editor.path).cloned(),
            evidence: e.inspector.read.shown().cloned(),
            saved: digest.finish(),
        }
    });
    if from.is_some() && from == last.from {
        return last;
    }
    Rows {
        all: Arc::new(rows(state)),
        from,
    }
}

/// Every row Inspect has for Edit Mode's song, in order: the voice's
/// spectrogram first, then the times the text found gives, the raw path
/// of the take shown, each aligner's take, the recogniser's rows, and what
/// was last saved by hand; none while Inspect is closed.
pub(crate) fn rows(state: &State) -> Vec<Track> {
    let Some(e) = edit_mode(state).filter(|e| e.inspector.open) else {
        return Vec::new();
    };
    let mut rows: Vec<Track> = Vec::new();
    rows.extend(found_text(state, &e.editor.path).and_then(|l| source(l)));
    // An editable waveform can hold a drag's guides: only automatic takes,
    // the one shown or the one the editor began on (where hand work
    // corrected an aligner, that aligner's take).
    let raw = match e.showing() {
        Showing::Take(i) => e.takes().get(i),
        Showing::Draft => e
            .inspector
            .original
            .as_ref()
            .and_then(|l| match &l.timing.origin {
                jodel_lyrics::Origin::Hand { corrected, .. } => {
                    let corrected = corrected.as_ref()?;
                    (e.takes().iter()).find(|t| t.timing.origin.aligner() == Some(corrected))
                }
                _ => Some(l),
            }),
    };
    rows.extend(raw.and_then(|l| Track::of(TrackKind::RawCtc, timed(l, true))));
    for take in e.takes() {
        if let Some(m) = take.timing.origin.aligner() {
            rows.extend(Track::of(TrackKind::Aligner(m.version), timed(take, false)));
        }
    }
    if let Some(ev) = e.inspector.read.shown() {
        rows.extend(ev.tracks.iter().cloned());
    }
    rows.sort_by_key(|r| r.spectrum.is_none());
    let saved = &e.editor.saved;
    let hand = match saved.timing.origin.hand() {
        Some(jodel_lyrics::Hand::Audited) => Some(TrackKind::Audit),
        Some(jodel_lyrics::Hand::Saved) => Some(TrackKind::Saved),
        None => None,
    };
    rows.extend(hand.and_then(|kind| Track::of(kind, timed(saved, false))));
    rows
}

/// The rows shown of `rows` ([`rows`]): those not hidden, from the one
/// they are paged on to.
pub(crate) fn shown(state: &State, rows: &[Track]) -> Vec<Track> {
    let Some(i) = edit_mode(state).map(|e| &e.inspector) else {
        return Vec::new();
    };
    let visible: Vec<&Track> = rows
        .iter()
        .filter(|r| !i.hidden.contains(&r.kind))
        .collect();
    let n = visible.len().max(1);
    (visible.iter().cycle())
        .skip(i.offset % n)
        .take(visible.len())
        .map(|t| Track::clone(t))
        .collect()
}

/// The words of `l` as marks: their times as fitted (those left out and
/// those with none, none), or the raw path's (`raw`).
fn timed(l: &Lyrics, raw: bool) -> Vec<Mark> {
    l.words()
        .filter_map(|(_, w)| {
            let (a, b) = if raw {
                w.raw?
            } else {
                if w.omitted {
                    return None;
                }
                (w.start?, w.end?)
            };
            Some(Mark::new(a, b, w.text.clone()))
        })
        .collect()
}

/// The times the text found gives: its words' where it has them, else its
/// lines'.
fn source(l: &Lyrics) -> Option<Track> {
    let mut marks = vec![];
    for line in &l.lines {
        if line.is_break {
            continue;
        }
        if line.words.iter().any(|w| w.source_start.is_some()) {
            for w in &line.words {
                if let Some(t) = w.source_start {
                    marks.push(Mark::new(t, t, w.text.clone()))
                }
            }
        } else if let Some(t) = line.synced.as_ref().map(|s| s.start).or(line.time) {
            marks.push(Mark::new(
                t,
                line.synced.as_ref().and_then(|s| s.end).unwrap_or(t),
                line.text(),
            ));
        }
    }
    Track::of(TrackKind::Source, marks)
}
