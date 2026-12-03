//! The Themes tab's sequencer as the window shows it ([`SeqView`]): the
//! theme's moments listed (each by what it is in the game, the selected
//! one marked, one edited or kept marked), the selected moment (its name,
//! where it stands, the tier Play plays at), its tracks over its grid (the
//! track chosen, the keys' cursor and whether the keys are the
//! sequencer's, the song's key), and for the track chosen: its settings
//! ([`Knob`]: off the grid all of them, on it its level), the instruments it
//! can be played on and the sounds its own plays; on the grid, the note
//! under the cursor in its roll.

use std::fmt;
use std::rc::Rc;

use jodel_rhythm::key::Key;

use crate::core::moment_book::Status;
use crate::core::sequencer;
use crate::core::{themes_tab, State};
use crate::moment::cursor::{Focus, On, Span};
use crate::moment::knobs::{knobs, Knob};
use crate::moment::{Instrument, Moment, Note};
use crate::theme::Theme;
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
    pub status: Status,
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
    /// The tier Play plays at.
    pub tier: Option<Tier>,
    /// The setting whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// The chosen track's name as it is being written.
    pub naming: Option<String>,
    /// The theme its moments are of.
    pub theme: &'static Theme,
    /// The instruments a track can be played on there, as the theme maps
    /// its roles ([`crate::themes::roles::choices`]).
    pub instruments: Vec<Instrument>,
    /// The sounds the chosen track's instrument plays there, by name (a
    /// layered one's each layer's).
    pub plays: Vec<String>,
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
    /// What the Synth tab showed of the sequencer: nothing now (it is the
    /// Themes tab's: [`SeqView::tab`]), kept until the Synth tab's
    /// rewrite drops the call.
    pub fn of(_: &State) -> Option<SeqView> {
        None
    }

    /// The sequencer as `state` has it, if the Themes tab shows the
    /// moments of a theme the game plays.
    pub fn tab(state: &State) -> Option<SeqView> {
        if state.themes_tab.section != themes_tab::Section::Moments {
            return None;
        }
        let theme = themes_tab::game_theme(state)?;
        let seq = &state.themes_tab.seq;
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
        let span = Span::of(&moment);
        let chosen = seq.track.and_then(|t| moment.tracks().get(t));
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
        Some(SeqView {
            rows,
            place: seq.moment,
            title: title(&moment.name),
            status: books.status(theme, seq.moment),
            span,
            track: seq.track,
            cursor: seq.cursor,
            on: seq.on,
            keys: seq.keys,
            key: crate::core::karaoke::song_key(state),
            knobs: chosen.map_or_else(Vec::new, knobs),
            note,
            tier: seq.tier,
            dragging: seq.dragging,
            naming,
            theme,
            instruments: crate::themes::roles::choices(&state.roles, theme),
            plays: chosen
                .and_then(|t| t.instrument())
                .map_or_else(Vec::new, |i| {
                    (i.atoms.iter())
                        .map(|&a| state.roles.sound(theme, a).to_owned())
                        .collect()
                }),
            moment: Rc::new(moment),
        })
    }
}

/// The outline: the moments, the selected one marked; its tracks, each
/// its kind, instrument, notes; the chosen one's settings; the cursor.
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
