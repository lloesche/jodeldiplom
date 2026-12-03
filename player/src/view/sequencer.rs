//! The Themes tab's sequencer as the window shows it ([`SeqView`]): the
//! jingles listed (each by what it is in the game, the selected one
//! marked, one edited or kept marked), the selected jingle (its name,
//! where it stands), its tracks over its grid (the track chosen, the keys'
//! cursor and whether the keys are the sequencer's, the song's key), and
//! for the track chosen: its settings ([`Knob`]: off the grid all of them,
//! on it its level), the instruments it can be played on and the patches
//! its own plays in the theme selected; on the grid, the note under the
//! cursor in its roll.

use std::fmt;
use std::rc::Rc;

use jodel_rhythm::key::Key;

use crate::core::book::Status;
use crate::core::sequencer;
use crate::core::{themes_tab, State};
use crate::events::EventId;
use crate::jingle::cursor::{Focus, On, Span};
use crate::jingle::knobs::{knobs, Knob};
use crate::jingle::{Jingle, Note};

/// A jingle in the list.
pub struct JingleRow {
    /// Its place among the jingles.
    pub k: usize,
    /// Its file's name (`rung-x4`).
    pub name: String,
    /// What it is in the game ("A rung reached").
    pub title: &'static str,
    /// Whether it is the one selected.
    pub selected: bool,
    /// Where it stands.
    pub status: Status,
}

/// The sequencer.
pub struct SeqView {
    /// The jingles.
    pub rows: Vec<JingleRow>,
    /// The selected one, as edited (shared by the widgets drawing it).
    pub jingle: Rc<Jingle>,
    /// Its place.
    pub place: usize,
    /// What it is in the game.
    pub title: &'static str,
    /// Where it stands.
    pub status: Status,
    /// Its grid.
    pub span: Span,
    /// The track chosen.
    pub track: Option<usize>,
    /// The keys' cursor, the widget it is on, whether the keys are the
    /// sequencer's.
    pub cursor: Focus,
    /// The widget the cursor is on.
    pub on: On,
    /// Whether the keys are the sequencer's.
    pub keys: bool,
    /// The key the roll's rows are spelled in.
    pub key: Option<Key>,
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
    /// The patches the chosen track's instrument plays in the theme
    /// selected, by name (a layered one's each layer's, swaps and all).
    pub plays: Vec<String>,
}

/// What the jingle `name` is in the game as `state`'s tab's theme plays it:
/// the title of the first event it plays for ("A rung reached"), else of
/// one playing it inside it; none where none does.
pub fn title(state: &State, name: &str) -> &'static str {
    let Some(theme) = themes_tab::entry(state) else {
        return "";
    };
    let of = |name: &str| {
        (theme.jingles.iter())
            .find(|r| r.found && r.value == name)
            .and_then(|r| EventId::named(&r.key))
            .map(EventId::title)
    };
    of(name)
        .or_else(|| (state.catalog.jingles.used_by(name).into_iter()).find_map(of))
        .unwrap_or("")
}
impl SeqView {
    /// The sequencer as `state` has it, if the Themes tab shows the
    /// jingles.
    pub fn tab(state: &State) -> Option<SeqView> {
        // Stage 2 shim (the Themes tab's rebuild): shown by no tab yet.
        if !sequencer::shown(state) {
            return None;
        }
        let seq = &state.sequencer;
        let books = &state.jingles;
        let rows = (books.names().enumerate())
            .map(|(k, name)| JingleRow {
                k,
                name: name.to_owned(),
                title: title(state, name),
                selected: k == seq.jingle,
                status: books.status(name),
            })
            .collect();
        let jingle = sequencer::jingle(state)?.clone();
        let span = Span::of(&jingle);
        let chosen = seq.track.and_then(|t| jingle.tracks().get(t));
        let note = chosen.and_then(|t| t.grid()).and_then(|t| {
            if Some(seq.cursor.track) != seq.track {
                return None;
            }
            let k = seq.cursor.note(t, On::Roll, span.res)?;
            Some((k, t.notes[k]))
        });
        let naming = (seq.naming.as_ref())
            .filter(|(t, _)| Some(*t) == seq.track)
            .map(|(_, n)| n.clone());
        let catalog = &state.catalog;
        let plays = (chosen.and_then(|t| t.instrument()))
            .zip(themes_tab::entry(state))
            .map_or_else(Vec::new, |(i, theme)| {
                crate::themes::swaps::struck(&theme.swaps, &catalog.shelf, i)
            });
        Some(SeqView {
            rows,
            place: seq.jingle,
            title: title(state, &jingle.name),
            status: books.status(&jingle.name),
            span,
            track: seq.track,
            cursor: seq.cursor,
            on: seq.on,
            keys: seq.keys,
            key: crate::core::karaoke::song_key(state),
            knobs: chosen.map_or_else(Vec::new, knobs),
            note,
            dragging: seq.dragging,
            naming,
            instruments: (catalog.shelf.entries().iter())
                .map(|e| e.name.clone())
                .collect(),
            plays,
            jingle: Rc::new(jingle),
        })
    }
}

/// The outline: the jingles, the selected one marked; its tracks, each
/// its kind, instrument, notes; the chosen one's settings; the cursor.
impl fmt::Display for SeqView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in &self.rows {
            let mark = if r.selected { ">" } else { " " };
            writeln!(f, "{mark} {} ({}, {})", r.title, r.name, r.status.name())?;
        }
        let m = &self.jingle;
        writeln!(
            f,
            "jingle {} ({}): {} tracks, steps of {} ticks",
            m.name,
            self.status.name(),
            m.tracks().len(),
            self.span.res
        )?;
        for (k, t) in m.tracks().iter().enumerate() {
            let mark = if Some(k) == self.track { ">" } else { " " };
            let (what, layer) = t.label();
            let notes = t.grid().map_or(0, |n| n.notes.len());
            writeln!(
                f,
                "{mark} {what}{} [{}] {notes} notes",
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
            self.cursor, self.on, self.keys
        )
    }
}
