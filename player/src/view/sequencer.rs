//! The Synth tab's sequencer as the window shows it ([`SeqView`]): the
//! theme's moments listed (each by what it is in the game, the selected
//! one marked, one edited or kept marked), the selected moment (its name,
//! where it stands, the tier Play plays at), its tracks over its grid (the
//! track chosen, the keys' cursor and whether the keys are the
//! sequencer's), and for the track chosen: off the grid, its settings
//! ([`Knob`]); on it, the note under the cursor in its roll.

use std::fmt;
use std::rc::Rc;

use crate::core::patch_book::PatchStatus;
use crate::core::sequencer::{self, Mode};
use crate::core::{synth_tab, State};
use crate::gui::widgets::sequencer::{On, View};
use crate::moment::edit::{knobs, Knob};
use crate::moment::{Moment, Note};
use crate::tiers::Tier;

/// A moment in the list.
pub struct MomentRow {
    /// Its place among the theme's.
    pub k: usize,
    /// Its file's name (`rung`).
    pub name: String,
    /// What it is in the game ("A rung reached").
    pub title: &'static str,
    /// Whether it is the one selected.
    pub selected: bool,
    /// Where it stands.
    pub status: PatchStatus,
}

/// The sequencer.
pub struct SeqView {
    /// The theme's moments.
    pub rows: Vec<MomentRow>,
    /// The selected one, as edited (shared by the widgets drawing it).
    pub moment: Rc<Moment>,
    /// Its place.
    pub place: usize,
    /// What it is in the game.
    pub title: &'static str,
    /// Where it stands.
    pub status: PatchStatus,
    /// What the widgets show besides it.
    pub view: View,
    /// The track chosen.
    pub track: Option<usize>,
    /// The chosen track's settings, if it is off the grid.
    pub knobs: Vec<Knob>,
    /// The note under the cursor in the chosen track's roll: its place and
    /// it.
    pub note: Option<(usize, Note)>,
    /// The tier Play plays at.
    pub tier: Option<Tier>,
    /// The setting whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// The chosen track's name as it is being written.
    pub naming: Option<String>,
}

/// What a moment is in the game, by its file's name.
pub fn title(name: &str) -> &'static str {
    match name {
        "word" => "A word's pop",
        "trail" => "Glitter after a word",
        "rung" => "A rung reached",
        "stinger" => "A rung's stinger",
        "riser" => "Rising into a rung",
        "shimmer" => "A rung held",
        "lost" => "A streak lost",
        "zap" => "The rescue shot",
        "phrase" => "A phrase rated",
        "chime" => "A phrase's chime",
        "phrase-call" => "A phrase's call",
        "jackpot" => "The jackpot",
        "payout" => "The payout",
        "tick" => "The count-up's tick",
        "gem" => "A gem",
        "found" => "A result found",
        _ => "",
    }
}

impl SeqView {
    /// The sequencer as `state` has it, if the tab lists the moments.
    pub fn of(state: &State) -> Option<SeqView> {
        if state.synth.mode != Mode::Moments {
            return None;
        }
        let theme = state.bench_theme();
        let seq = &state.synth.seq;
        let books = &state.moments;
        let rows = (books.names(theme).enumerate())
            .map(|(k, name)| MomentRow {
                k,
                name: name.to_owned(),
                title: title(name),
                selected: k == seq.moment,
                status: books.status(theme, k),
            })
            .collect();
        let moment = sequencer::moment(state)?.clone();
        let mut view = View::new(theme, &moment);
        view.selected = seq.track;
        view.focus = Some(seq.cursor);
        view.on = seq.on;
        view.keys = seq.keys;
        view.key = synth_tab::key(state);
        let chosen = seq.track.and_then(|t| moment.tracks().get(t));
        let note = chosen.and_then(|t| t.grid()).and_then(|t| {
            let k = (seq.cursor.track == seq.track?)
                .then(|| seq.cursor.note(t, On::Roll, view.span.res))??;
            Some((k, t.notes[k]))
        });
        Some(SeqView {
            rows,
            place: seq.moment,
            title: title(&moment.name),
            status: books.status(theme, seq.moment),
            view,
            track: seq.track,
            knobs: chosen.map_or_else(Vec::new, knobs),
            note,
            tier: seq.tier,
            dragging: seq.dragging,
            naming: seq.naming.clone(),
            moment: Rc::new(moment),
        })
    }
}

/// The outline: the moments, the selected one marked; its tracks, each
/// its kind, instrument, tiers and notes; the cursor.
impl fmt::Display for SeqView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in &self.rows {
            let mark = if r.selected { ">" } else { " " };
            writeln!(f, "{mark} {} ({}, {})", r.title, r.name, r.status.name())?;
        }
        let m = &self.moment;
        writeln!(
            f,
            "moment {} ({}): {} tracks, steps of {} ticks",
            m.name,
            self.status.name(),
            m.tracks().len(),
            self.view.span.res
        )?;
        for (k, t) in m.tracks().iter().enumerate() {
            let mark = if Some(k) == self.track { ">" } else { " " };
            let (what, layer) = crate::gui::widgets::sequencer::label(t);
            let notes = t.grid().map_or(0, |n| n.notes.len());
            writeln!(
                f,
                "{mark} {what}{} [{}] {notes} notes",
                layer.map(|l| format!(" ({l})")).unwrap_or_default(),
                t.kind()
            )?;
        }
        for k in &self.knobs {
            writeln!(f, "  {} = {}", k.name, k.text())?;
        }
        let c = self.view.focus;
        writeln!(f, "cursor {c:?}, keys {}", self.view.keys)
    }
}
