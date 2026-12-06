//! The Sequencer tab as the window shows it ([`SequencerView`]): the
//! jingles' library listed (the jingles the search finds, the one selected
//! marked, the user's own and an edited built-in one marked, one with
//! edits not saved marked too), the jingle selected (its name, where it
//! comes from), what its header can do, the prompt while a name is written
//! or a removal confirmed, and the jingle in its sequencer ([`SeqView`]):
//! its tracks over its grid (the track chosen, the keys' cursor and
//! whether the keys are the grid's, the song's key, the tracks muted or
//! soloed), and for the track chosen its settings ([`Knob`]), the
//! instruments it can be played on (a jingle inside: the jingles it may
//! play) and the patches it plays in the theme heard through; on a track
//! of notes, the note under the cursor in its roll; the previews'
//! transpose and theme. Its
//! outline ([`SequencerView`]'s `Display`) is what the shots write.

use std::fmt;
use std::rc::Rc;

use jodel_rhythm::key::Key;

use super::header::{origin_said, PromptView};
use crate::core::book::Status;
use crate::core::header::{self, Can, Search};
use crate::core::sequencer::{self, grid, preview, JingleLibrary};
use crate::core::State;
use crate::jingle::axis::Axis;
use crate::jingle::cursor::{Focus, On, Span};
use crate::jingle::knobs::{knobs, Knob};
use crate::jingle::{Jingle, Note, Track};
use crate::library::Origin;

/// The tab.
pub struct SequencerView {
    /// The jingles listed.
    pub rows: Vec<JingleRow>,
    /// How many jingles the library has.
    pub total: usize,
    /// The search: what is typed, and whether it is still typed.
    pub search: Option<(String, bool)>,
    /// The jingle selected (none while the one named is being written).
    pub head: Option<JingleHead>,
    /// The name of the jingle being written, while it is.
    pub waiting: Option<String>,
    /// What the header can do.
    pub can: Can,
    /// The prompt, while a name is written or a removal confirmed.
    pub prompt: Option<PromptView>,
    /// The jingle selected in the sequencer.
    pub seq: Option<SeqView>,
}

/// A jingle in the list.
pub struct JingleRow {
    /// Its name.
    pub name: String,
    /// Where it comes from.
    pub origin: Origin,
    /// Whether it is the one selected.
    pub selected: bool,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// The jingle selected, as the header says it.
pub struct JingleHead {
    /// Its name.
    pub name: String,
    /// Where it comes from.
    pub origin: Origin,
    /// Where it stands.
    pub status: Status,
}

/// The sequencer on the jingle selected.
pub struct SeqView {
    /// The jingle, as edited (shared by the widgets drawing it).
    pub jingle: Rc<Jingle>,
    /// Its grid.
    pub span: Span,
    /// The track chosen: its row unfolded.
    pub track: Option<usize>,
    /// The keys' cursor: in the roll of the track unfolded, on a track's
    /// row else.
    pub cursor: Focus,
    /// Whether the keys are the grid's.
    pub keys: bool,
    /// The key the roll's rows are spelled in and the previews are heard
    /// in ([`preview::heard_key`]).
    pub key: Key,
    /// Whether that key is the stand-in (no song's key known).
    pub stand_in: bool,
    /// The chosen track's settings.
    pub knobs: Vec<Knob>,
    /// The note under the cursor in the chosen track's roll: its place and
    /// it.
    pub note: Option<(usize, Note)>,
    /// The setting whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// The chosen track's name as it is being written.
    pub naming: Option<String>,
    /// The instruments a track can be played on: every one of the
    /// library's, by name.
    pub instruments: Vec<String>,
    /// The jingles the chosen jingle inside may play (none playing the
    /// jingle selected: [`grid::may_play_inside`]), by name; none for any
    /// other track.
    pub inside: Vec<String>,
    /// The patches the chosen track's instrument plays in the theme heard
    /// through, by name (a layered one's each layer's, swaps and all).
    pub plays: Vec<String>,
    /// The previews' own: the tracks muted and soloed, the transpose.
    pub hearing: preview::Hearing,
    /// The theme the previews are heard through.
    pub theme: String,
}

impl SeqView {
    /// Where the cursor is: in the roll while it is on the track unfolded,
    /// on a track's row else.
    pub fn on(&self) -> On {
        self.cursor.on(self.track)
    }

    /// The tracks not heard in the previews (muted, or another soloed), a
    /// bit each.
    pub fn silent(&self) -> u64 {
        (0..self.jingle.tracks().len())
            .filter(|&t| !self.hearing.heard(t))
            .fold(0, |bits, t| bits | 1u64.checked_shl(t as u32).unwrap_or(0))
    }
}

impl SequencerView {
    /// The tab as `state` has it.
    pub fn of(state: &State) -> SequencerView {
        let tab = &state.sequencer;
        let selected = sequencer::selected(state);
        let chosen = selected.map(|e| e.name.as_str());
        let rows = sequencer::listed(state)
            .map(|e| JingleRow {
                name: e.name.clone(),
                origin: e.origin,
                selected: Some(e.name.as_str()) == chosen,
                unsaved: state.jingles.status(&e.name).is_edited(),
            })
            .collect();
        let prompt = (tab.header.prompt.as_ref())
            .map(|p| PromptView::of::<JingleLibrary>(state, p, "jingle"));
        SequencerView {
            rows,
            total: state.catalog.jingles.entries().len(),
            search: (tab.search.as_ref())
                .map(|s| (s.text().to_owned(), matches!(s, Search::Typing(_)))),
            head: selected.map(|e| JingleHead {
                name: e.name.clone(),
                origin: e.origin,
                status: state.jingles.status(&e.name),
            }),
            waiting: (tab.header.waiting.as_ref())
                .cloned()
                .filter(|_| selected.is_none()),
            can: header::can::<JingleLibrary>(state),
            prompt,
            seq: SeqView::of(state),
        }
    }
}

impl SeqView {
    /// The sequencer on the jingle selected, if there is one.
    pub fn of(state: &State) -> Option<SeqView> {
        let tab = &state.sequencer;
        let jingle = sequencer::jingle(state)?.clone();
        let span = Span::of(&jingle);
        let chosen = tab.track.and_then(|t| jingle.tracks().get(t));
        let note = chosen.and_then(Track::notes).and_then(|t| {
            if Some(tab.cursor.track) != tab.track {
                return None;
            }
            let k = tab.cursor.note(t, Axis::of(span, t), On::Roll)?;
            Some((k, t.notes[k]))
        });
        let inside = match chosen {
            Some(Track::Jingle(_)) => (catalog_names(state))
                .filter(|n| grid::may_play_inside(state, &jingle.name, n))
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        };
        let naming = (tab.naming.as_ref())
            .filter(|(t, _)| Some(*t) == tab.track)
            .map(|(_, n)| n.clone());
        let (key, stand_in) = preview::heard_key(state);
        let theme = preview::theme(state);
        let catalog = &state.catalog;
        let plays = (chosen.and_then(|t| t.instrument()))
            .zip(catalog.theme(theme))
            .map_or_else(Vec::new, |(i, theme)| {
                crate::themes::swaps::struck(&theme.swaps, &catalog.shelf, i)
            });
        Some(SeqView {
            span,
            track: tab.track,
            cursor: tab.cursor,
            keys: tab.keys,
            key,
            stand_in,
            knobs: chosen.map_or_else(Vec::new, knobs),
            note,
            dragging: tab.dragging,
            naming,
            instruments: (catalog.shelf.entries().iter())
                .map(|e| e.name.clone())
                .collect(),
            inside,
            plays,
            hearing: tab.hearing.clone(),
            theme: theme.to_owned(),
            jingle: Rc::new(jingle),
        })
    }
}

/// The jingles' names, in the library's order.
fn catalog_names(state: &State) -> impl Iterator<Item = &str> + '_ {
    (state.catalog.jingles.entries().iter()).map(|e| e.name.as_str())
}

/// The outline: the search, the jingles listed (the selected one marked,
/// each one's marks); the jingle selected, what the header can do, the
/// prompt; its tracks, each its kind, instrument, notes and whether it is
/// heard; the chosen one's settings; the cursor and the previews' own.
impl fmt::Display for SequencerView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "sequencer: {} of {} jingles",
            self.rows.len(),
            self.total
        )?;
        if let Some((text, typing)) = &self.search {
            let caret = if *typing { "▏" } else { "" };
            writeln!(f, "search: {text}{caret}")?;
        }
        for r in &self.rows {
            let mark = if r.selected { ">" } else { " " };
            let mut said: Vec<&str> = origin_said(r.origin).into_iter().collect();
            if r.unsaved {
                said.push("unsaved");
            }
            let said = match said.is_empty() {
                true => String::new(),
                false => format!(" ({})", said.join(", ")),
            };
            writeln!(f, "{mark} {}{said}", r.name)?;
        }
        match (&self.head, &self.waiting) {
            (Some(h), _) => {
                let origin = origin_said(h.origin).unwrap_or("built in");
                writeln!(f, "jingle {} ({origin}, {})", h.name, h.status.name())?;
            }
            (None, Some(name)) => writeln!(f, "jingle {name} (being written)")?,
            (None, None) => writeln!(f, "no jingle")?,
        }
        super::header::outline(f, self.can, self.prompt.as_ref())?;
        if let Some(s) = &self.seq {
            s.fmt(f)?;
        }
        Ok(())
    }
}

/// The sequencer's outline: its tracks, each its kind, instrument, notes
/// and whether it is heard (muted, soloed); the chosen one's settings; the
/// cursor; the previews' transpose and theme.
impl fmt::Display for SeqView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = &self.jingle;
        writeln!(
            f,
            "{} tracks, steps of {} ticks",
            m.tracks().len(),
            self.span.res
        )?;
        for (k, t) in m.tracks().iter().enumerate() {
            let mark = if Some(k) == self.track { ">" } else { " " };
            let (what, layer) = t.label();
            let notes = t.notes().map_or(0, |n| n.notes.len());
            let heard = if self.hearing.heard(k) {
                ""
            } else {
                " (silent)"
            };
            writeln!(
                f,
                "{mark} {what}{} [{}] {notes} notes{heard}",
                layer.map(|l| format!(" ({l})")).unwrap_or_default(),
                t.kind()
            )?;
        }
        for k in &self.knobs {
            writeln!(f, "  {} = {}", k.name(), k.text())?;
        }
        if !self.plays.is_empty() {
            writeln!(f, "  plays {}", self.plays.join(" + "))?;
        }
        writeln!(
            f,
            "cursor {:?} on {:?}, keys {}",
            self.cursor,
            self.on(),
            self.keys
        )?;
        writeln!(
            f,
            "heard: transpose {:+}, in {}{}",
            self.hearing.transpose,
            self.theme,
            if self.stand_in {
                ", C major (no song)"
            } else {
                ""
            }
        )
    }
}
