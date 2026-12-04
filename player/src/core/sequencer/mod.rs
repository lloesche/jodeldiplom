//! The Sequencer tab ([`Side::Sequencer`]): where jingles are made, and
//! nothing of the game (a theme says which jingle each of its events
//! plays: the Themes tab). On the left the jingles' library, one list
//! ([`crate::themes::catalog::Catalog::jingles`]: the built-in ones, then
//! the user's own; an edited built-in one and the user's own marked),
//! searched by name after `/`; across the top the header's actions on the
//! jingle selected (New, Save, Save as, As built, Discard edits, Rename,
//! Delete: [`library`], the flow [`crate::core::header`]'s, as the Synth
//! tab's); in the middle its tracks over its grid, a row each, the track
//! chosen unfolding into its piano roll (a track of notes on the grid) or
//! its settings, one at a time ([`grid`]). Every edit is a draft of the
//! jingle
//! ([`crate::core::book::JingleBook`]), checked as its file is
//! ([`crate::jingle::Jingle::applied`]): one refused changes nothing and
//! says why. Each is a step of the tab's history
//! ([`crate::core::history`]: `ctrl+z` undoes it, the jingle selected).
//!
//! Everything is heard where it is made ([`preview`]): the jingle, a track
//! of it alone, from the cursor on, a jingle of the list; a note as it is
//! pressed or placed (and dragged to another pitch). The tracks muted or
//! soloed, the transpose and the theme a preview is heard in are the
//! tab's, never saved.
//!
//! The keys are the grid's while it has them ([`SequencerTab::keys`]:
//! `enter` on the list, or a press on the grid; `esc` folds the track
//! unfolded, then gives them back): the arrows move its cursor (in the
//! roll from row to row, off its top or bottom row to the next track),
//! `enter` adds or takes a note there, shift with `↑` `↓` moves the note a
//! degree, `+` `-` (and shift with `←` `→`) make it a step longer or
//! shorter, `r` unfolds the cursor's track or folds it. Else the list's: `↑` `↓` (`pgup` `pgdn`, `home` `end`)
//! the jingles, `enter` the grid's keys, `/` the search. The tab's own
//! keys hold in both: `h` plays the jingle, `H` the track chosen alone,
//! `m` `s` mute and solo it, `[` `]` the transpose, the header's letters.

pub mod grid;
pub mod library;
pub mod preview;
#[cfg(test)]
mod tests;

use super::header::{self, Ask, Header, Search};
use super::keymap::Op;
use super::{Effect, Side, State};
use crate::jingle::cursor::{Focus, On};
use crate::jingle::edit::Row;
use crate::jingle::{Jingle, Toml};
use crate::library::Entry;

pub(crate) use library::JingleLibrary;

/// The Sequencer tab.
#[derive(Clone, Debug, PartialEq)]
pub struct SequencerTab {
    /// The jingle selected, by its name (none: the first listed).
    pub jingle: Option<String>,
    /// The track chosen: its row unfolded into its roll (or its
    /// settings).
    pub track: Option<usize>,
    /// The grid's keys' cursor: in the roll on the track unfolded, on a
    /// track's row else ([`SequencerTab::on`]).
    pub cursor: Focus,
    /// Whether the keys are the grid's.
    pub keys: bool,
    /// The setting whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// A track's name as it is being written (the keys type it): the
    /// track's place, and the name so far. Gone as another track is
    /// chosen.
    pub naming: Option<(usize, String)>,
    /// The search of the jingles: what is typed, and whether it is still
    /// typed.
    pub search: Option<Search>,
    /// The header's prompt, the jingle waited for, the edits to drop.
    pub header: Header,
    /// The previews' own ([`preview`]): the tracks muted and soloed, the
    /// transpose, the theme.
    pub hearing: preview::Hearing,
}

impl Default for SequencerTab {
    fn default() -> SequencerTab {
        SequencerTab {
            jingle: None,
            track: None,
            cursor: Focus {
                track: 0,
                tick: 0,
                row: Row::Degree(1),
            },
            keys: false,
            dragging: None,
            naming: None,
            search: None,
            header: Header::default(),
            hearing: preview::Hearing::default(),
        }
    }
}

impl SequencerTab {
    /// Where the cursor is: in the roll on the track unfolded, on a
    /// track's row on any other.
    pub fn on(&self) -> On {
        self.cursor.on(self.track)
    }
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug, PartialEq)]
pub enum SeqAction {
    /// A jingle chosen in the list, by its name.
    Jingle(String),
    /// The search being typed (a click on its field).
    Search,
    /// A header's action: done, or its prompt opened where it asks first.
    Ask(Ask),
    /// The prompt's answer: done as asked, if it can be.
    Confirm,
    /// The prompt closed, nothing done.
    Cancel,
    /// The grid's own ([`grid::GridAction`]).
    Grid(grid::GridAction),
    /// A preview's ([`preview::Listen`]).
    Listen(preview::Listen),
}

/// The jingles listed: the library's, those whose names hold the search
/// (case aside).
pub fn listed(state: &State) -> impl Iterator<Item = &Entry<Toml>> + '_ {
    header::listed::<JingleLibrary>(state)
}

/// The jingle selected ([`header::selected`]: the one named, else the
/// first listed; none while the one named is waited for).
pub fn selected(state: &State) -> Option<&Entry<Toml>> {
    header::selected::<JingleLibrary>(state)
}

/// The name of the jingle selected, if any.
pub fn name(state: &State) -> Option<&str> {
    selected(state).map(|e| e.name.as_str())
}

/// The jingle selected as the tab shows it (edited, kept, or as built).
pub fn jingle(state: &State) -> Option<&Jingle> {
    state.jingles.get(name(state)?)
}

/// Whether the tab is shown.
pub fn shown(state: &State) -> bool {
    state.showing(Side::Sequencer)
}

/// Whether the keys are the grid's.
pub fn has_keys(state: &State) -> bool {
    shown(state) && state.sequencer.keys
}

/// Whether a track's name is being written: the keys type it.
pub fn naming(state: &State) -> bool {
    shown(state) && state.sequencer.naming.is_some()
}

/// Whether the search is being typed (the keys type it).
pub fn searching(state: &State) -> bool {
    shown(state) && header::searching::<JingleLibrary>(state)
}

/// Whether a jingle's name is being written, or a removal confirmed (the
/// keys are the prompt's).
pub fn writing(state: &State) -> bool {
    shown(state) && header::writing::<JingleLibrary>(state)
}

/// The jingle `name` selected: another than the one selected makes the
/// editor anew (its track, cursor, keys, name written, slider, and the
/// tracks muted or soloed), the previews' transpose and theme kept.
pub(crate) fn select(state: &mut State, name: &str) {
    let tab = &mut state.sequencer;
    if tab.jingle.as_deref() == Some(name) {
        return;
    }
    *tab = SequencerTab {
        jingle: Some(name.to_owned()),
        search: tab.search.take(),
        header: std::mem::take(&mut tab.header),
        hearing: tab.hearing.anew(),
        ..SequencerTab::default()
    };
}

/// The jingle `name` shown after an undo or a redo put it back (it was
/// `was`: [`crate::core::history::restore`]): selected; where its tracks
/// are others than they were (one added, taken away or moved), the tracks
/// muted or soloed and the track chosen let go of, as they were by place.
/// A restore knows no edit to remap them by (as [`grid::edit`] does), so
/// any change that touches more than one track lets go of them all: at
/// worst more than needed, never a mute or a solo on another track. Keep
/// it so.
pub(crate) fn reveal(state: &mut State, name: &str, was: &Jingle) {
    select(state, name);
    let Some(now) = state.jingles.get(name) else {
        return;
    };
    let (before, after) = (was.tracks(), now.tracks());
    let others = (before.iter().zip(after)).filter(|(b, a)| b != a).count();
    if before.len() != after.len() || others > 1 {
        let tab = &mut state.sequencer;
        tab.hearing = tab.hearing.anew();
        tab.track = None;
    }
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: SeqAction, fx: &mut Vec<Effect>) {
    match what {
        SeqAction::Jingle(name) => select(state, &name),
        SeqAction::Search => Search::begin(&mut state.sequencer.search),
        SeqAction::Ask(ask) => header::ask::<JingleLibrary>(state, ask, fx),
        SeqAction::Confirm => header::confirm::<JingleLibrary>(state, fx),
        SeqAction::Cancel => state.sequencer.header.prompt = None,
        SeqAction::Grid(a) => grid::act(state, a, fx),
        SeqAction::Listen(l) => preview::listen(state, l, fx),
    }
}

/// `c` typed into the prompt's name, the search, or a track's name, while
/// one is written; whether it was. A search typed selects the first jingle
/// it finds unless the one selected is among them.
pub(crate) fn typed(state: &mut State, c: char) -> bool {
    if writing(state) {
        header::typed::<JingleLibrary>(state, c);
        return true;
    }
    if searching(state) {
        header::search_typed::<JingleLibrary>(state, c);
        return true;
    }
    grid::typed(state, c)
}

/// A key on the list (the keys not the grid's): the list's
/// ([`header::list_key`]), `enter` the keys to the grid.
fn list_key(state: &mut State, op: Op) -> bool {
    if op == Op::Open {
        grid::take_keys(state);
        return true;
    }
    header::list_key::<JingleLibrary>(state, op)
}

/// What a key does on the tab; whether it was the tab's. A name written
/// takes the keys first (the prompt's, a track's), then the search typed;
/// then the grid's while it has them, the list's else; the tab's own (the
/// previews', the header's) in both.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if writing(state) {
        return header::key::<JingleLibrary>(state, op, fx);
    }
    if naming(state) {
        return grid::name_key(state, op);
    }
    if searching(state) {
        return header::search_key::<JingleLibrary>(state, op);
    }
    let mine = if state.sequencer.keys {
        grid::key(state, op, fx)
    } else {
        list_key(state, op)
    };
    mine || preview::key(state, op, fx) || header::key_op::<JingleLibrary>(state, op, fx)
}

/// After any action: a jingle named that the library no longer has (and
/// none waited for) gives way to the first listed, the editor kept within
/// the jingle ([`grid::settle`]); once the tab is left, the grid gives the
/// keys back (a name being written let go of, a slider too), the search
/// typed and the prompt close.
pub(crate) fn settle(state: &mut State) {
    header::settle::<JingleLibrary>(state);
    grid::settle(state);
    if !shown(state) {
        let tab = &mut state.sequencer;
        tab.keys = false;
        tab.dragging = None;
        tab.naming = None;
        tab.header.prompt = None;
        Search::settle(&mut tab.search);
    }
}
