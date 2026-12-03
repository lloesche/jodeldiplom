//! The Sequencer tab ([`Side::Sequencer`]): where jingles are made, and
//! nothing of the game (a theme says which jingle each of its events
//! plays: the Themes tab). On the left the jingles' library, one list
//! ([`crate::themes::catalog::Catalog::jingles`]: the built-in ones, then
//! the user's own; an edited built-in one and the user's own marked),
//! searched by name after `/`; across the top the header's actions on the
//! jingle selected (New, Save, Save as, As built, Undo edits, Rename,
//! Delete: [`library`], the flow [`crate::core::header`]'s, as the Synth
//! tab's); in the middle its tracks over its grid, a track chosen opening
//! its piano roll (a track of notes on the grid) or its settings
//! ([`grid`]). Every edit is a draft of the jingle
//! ([`crate::core::book::JingleBook`]), checked as its file is
//! ([`crate::jingle::Jingle::applied`]): one refused changes nothing and
//! says why.
//!
//! Everything is heard where it is made ([`preview`]): the jingle, a track
//! of it alone, from the cursor on, a jingle of the list; a note as it is
//! pressed or placed (and dragged to another pitch). The tracks muted or
//! soloed, the transpose and the theme a preview is heard in are the
//! tab's, never saved.
//!
//! The keys are the grid's while it has them ([`SequencerTab::keys`]:
//! `enter` on the list, or a press on the grid; `esc` gives them back):
//! the arrows move its cursor, `enter` adds or takes a note there, shift
//! with `↑` `↓` moves the note a degree, `+` `-` (and shift with `←` `→`)
//! make it a step longer or shorter, `r` moves them between the overview
//! and the roll. Else the list's: `↑` `↓` (`pgup` `pgdn`, `home` `end`)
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

use library::JingleLibrary;

/// The jingles `pgup` and `pgdn` step over.
const PAGE: isize = 10;

/// The Sequencer tab.
#[derive(Clone, Debug, PartialEq)]
pub struct SequencerTab {
    /// The jingle selected, by its name (none: the first listed).
    pub jingle: Option<String>,
    /// The track chosen: its roll (or its settings) open.
    pub track: Option<usize>,
    /// The grid's keys' cursor.
    pub cursor: Focus,
    /// The widget it is on.
    pub on: On,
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
            on: On::Steps,
            keys: false,
            dragging: None,
            naming: None,
            search: None,
            header: Header::default(),
            hearing: preview::Hearing::default(),
        }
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
    let search = state.sequencer.search.as_ref();
    (state.catalog.jingles.entries().iter()).filter(move |e| Search::finds(search, &e.name))
}

/// The jingle selected: the one named, else (none named, or one the
/// library does not have and none waited for) the first listed; none
/// while the one named is waited for.
pub fn selected(state: &State) -> Option<&Entry<Toml>> {
    let shelf = &state.catalog.jingles;
    let first = || listed(state).next().or_else(|| shelf.entries().first());
    match &state.sequencer.jingle {
        Some(name) => match shelf.entry(name) {
            Some(e) => Some(e),
            None if header::waiting_for::<JingleLibrary>(state, name) => None,
            None => first(),
        },
        None => first(),
    }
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
    shown(state) && matches!(state.sequencer.search, Some(Search::Typing(_)))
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

/// The jingle `by` places on from the selected one in the list (from
/// before the first, none of it selected), within it.
fn step(state: &mut State, by: isize) {
    let list: Vec<&str> = listed(state).map(|e| e.name.as_str()).collect();
    let Some(last) = list.len().checked_sub(1) else {
        return;
    };
    let at = name(state).and_then(|s| list.iter().position(|n| *n == s));
    let to = match at {
        Some(k) => (k as isize).saturating_add(by).clamp(0, last as isize) as usize,
        None if by < 0 => 0,
        None => (by.saturating_sub(1)).clamp(0, last as isize) as usize,
    };
    let to = list[to].to_owned();
    select(state, &to);
}

/// The selection on a jingle the search finds: the one selected if it is
/// among them, else the first.
fn follow_search(state: &mut State) {
    let chosen = name(state).map(str::to_owned);
    if listed(state).any(|e| Some(&e.name) == chosen.as_ref()) {
        return;
    }
    let first = listed(state).next().map(|e| e.name.clone());
    if let Some(first) = first {
        select(state, &first);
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
        if let Some(Search::Typing(text)) = &mut state.sequencer.search {
            text.push(c);
        }
        follow_search(state);
        return true;
    }
    grid::typed(state, c)
}

/// A key on the list (the keys not the grid's): the jingles stepped,
/// `enter` the keys to the grid, `/` the search, `esc` clears it.
fn list_key(state: &mut State, op: Op) -> bool {
    match op {
        Op::Up => step(state, -1),
        Op::Down => step(state, 1),
        Op::PageUp => step(state, -PAGE),
        Op::PageDown => step(state, PAGE),
        Op::Top => step(state, isize::MIN),
        Op::Bottom => step(state, isize::MAX),
        Op::Open => grid::take_keys(state),
        Op::Filter => Search::begin(&mut state.sequencer.search),
        Op::Back if state.sequencer.search.is_some() => state.sequencer.search = None,
        _ => return false,
    }
    true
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
        let took = Search::key(&mut state.sequencer.search, op);
        follow_search(state);
        return took;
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
    let named = state.sequencer.jingle.clone();
    let gone = (named.as_deref()).is_some_and(|n| {
        state.catalog.jingles.entry(n).is_none() && !header::waiting_for::<JingleLibrary>(state, n)
    });
    if gone || named.is_none() {
        if let Some(first) = name(state).map(str::to_owned) {
            select(state, &first);
        }
    }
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

/// The library's writer answered a job ([`header::answered`]); whether it
/// said the job's failure.
pub(crate) fn answered(
    state: &mut State,
    answered: Option<&crate::store::library::Answered>,
) -> bool {
    header::answered::<JingleLibrary>(state, answered)
}
