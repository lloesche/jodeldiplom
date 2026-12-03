//! The Themes tab's list to choose a row's value from ([`Picking`]),
//! floating over the table: the jingles, for the jingle an event plays;
//! the instruments of an instrument's kind, for what it is swapped for;
//! the instruments the game plays that the theme does not swap, for the
//! one a new swap swaps (chosen, the list of what it is swapped for opens
//! in its place). It opens on the value the row has, searched by name as
//! it is typed (case aside), in the order names are read
//! ([`crate::browser::natural_cmp`]: `rung-x4` before `rung-x16`).
//!
//! Its keys: `↑` `↓` (`pgup` `pgdn`, `home` `end`) through it, letters
//! search it, `backspace` takes one back, `enter` chooses, `esc` clears
//! the search (none: closes it). The keys' place is kept within what the
//! search finds where it is used ([`cursor`]), not after every action.

use super::{line, refused, set, Row, Section, SwapRow, PAGE};
use crate::core::keymap::Op;
use crate::core::{Effect, State};
use crate::instruments::Kind;
use crate::library::Origin;

/// What a list chooses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// The jingle the event named plays.
    Jingle(String),
    /// What the instrument named is swapped for.
    To(String),
    /// The instrument a new swap swaps.
    From,
}

impl Pick {
    /// The list of the row `row`.
    pub fn of(row: Row) -> Pick {
        match row {
            Row::Event(e) => Pick::Jingle(e),
            Row::Swap(i) => Pick::To(i),
            Row::Add => Pick::From,
        }
    }

    /// The table it chooses in.
    pub fn section(&self) -> Section {
        match self {
            Pick::Jingle(_) => Section::Events,
            Pick::To(_) | Pick::From => Section::Swaps,
        }
    }

    /// The key of its row in its table (none: the add row).
    fn key(&self) -> Option<&str> {
        match self {
            Pick::Jingle(k) | Pick::To(k) => Some(k),
            Pick::From => None,
        }
    }
}

/// The list open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picking {
    /// What it chooses.
    pub pick: Pick,
    /// The entry the keys are on: its place among those the search finds
    /// (past them, after a reload: the last, [`cursor`]).
    pub cursor: usize,
    /// The search, as typed.
    pub search: String,
}

/// An entry of a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// Its name.
    pub name: String,
    /// A layered instrument (in a list of both kinds).
    pub layered: bool,
    /// Where it comes from.
    pub origin: Origin,
}

/// Everything `pick` chooses from, by name.
pub fn choices(state: &State, pick: &Pick) -> Vec<Choice> {
    let catalog = &state.catalog;
    let choice = |e: &crate::instruments::Entry, layered: bool| Choice {
        name: e.name.clone(),
        layered,
        origin: e.origin,
    };
    match pick {
        Pick::Jingle(_) => (catalog.jingles.entries().iter())
            .map(|e| Choice {
                name: e.name.clone(),
                layered: false,
                origin: e.origin,
            })
            .collect(),
        Pick::To(instrument) => {
            let kind = (catalog.shelf.entry(instrument)).map_or(Kind::Patch, |e| e.kind);
            (catalog.instruments(kind).iter())
                .map(|e| choice(e, false))
                .collect()
        }
        Pick::From => (super::instruments(state).iter())
            .filter(|r| !super::in_effect(r))
            .filter_map(|r| catalog.shelf.entry(&r.key))
            .map(|e| choice(e, e.kind == Kind::Layered))
            .collect(),
    }
}

/// `pick`'s choices whose names hold `search` (case aside), in the order
/// names are read.
fn found(state: &State, pick: &Pick, search: &str) -> Vec<Choice> {
    let search = search.to_lowercase();
    let mut all = choices(state, pick);
    all.retain(|c| c.name.to_lowercase().contains(&search));
    all.sort_by(|a, b| crate::browser::natural_cmp(&a.name, &b.name));
    all
}

/// The open list's entries the search finds, in order.
pub fn shown(state: &State) -> Vec<Choice> {
    (state.themes_tab.picking.as_ref()).map_or_else(Vec::new, |p| found(state, &p.pick, &p.search))
}

/// The place the keys are on among `n` entries found: the list's, kept
/// within them.
pub fn cursor(open: &Picking, n: usize) -> usize {
    open.cursor.min(n.saturating_sub(1))
}

/// The value `pick`'s row has now (none for the add row).
pub fn now(state: &State, pick: &Pick) -> Option<String> {
    let key = pick.key()?;
    line(state, pick.section(), key).map(|r| r.value.clone())
}

/// The list `pick` opened, its row selected and the table it is in shown,
/// the keys on the value its row has; refused while the library is not
/// written ([`refused`]).
pub(super) fn open(state: &mut State, pick: Pick) {
    if refused(state, pick.section()) {
        return;
    }
    let tab = &mut state.themes_tab;
    tab.section = pick.section();
    match &pick {
        Pick::Jingle(event) => tab.event.clone_from(event),
        Pick::To(instrument) => tab.swap = Some(SwapRow::Swap(instrument.clone())),
        Pick::From => tab.swap = Some(SwapRow::Add),
    }
    let now = now(state, &pick);
    let cursor = (found(state, &pick, "").iter())
        .position(|c| Some(&c.name) == now.as_ref())
        .unwrap_or(0);
    state.themes_tab.picking = Some(Picking {
        pick,
        cursor,
        search: String::new(),
    });
}

/// The list `pick` opened, or closed if it is the one open.
pub(super) fn toggle(state: &mut State, pick: Pick) {
    let is_open = (state.themes_tab.picking.as_ref()).is_some_and(|p| p.pick == pick);
    if is_open {
        state.themes_tab.picking = None;
    } else {
        open(state, pick);
    }
}

/// `name` chosen from the list open: its row set to it; for a new swap,
/// the list of what it is swapped for opened in its place. The list
/// closes.
pub(super) fn choose(state: &mut State, name: String, fx: &mut Vec<Effect>) {
    let Some(p) = state.themes_tab.picking.take() else {
        return;
    };
    match p.pick.key() {
        Some(key) => set(state, p.pick.section(), key.to_owned(), Some(name), fx),
        None => open(state, Pick::To(name)),
    }
}

/// A key while the list is open; whether it was the list's.
pub(super) fn key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    let Some(open) = state.themes_tab.picking.clone() else {
        return false;
    };
    let found = found(state, &open.pick, &open.search);
    let at = cursor(&open, found.len());
    match op {
        Op::Open | Op::Accept => {
            match found.into_iter().nth(at) {
                Some(c) => choose(state, c.name, fx),
                None => state.themes_tab.picking = None,
            }
            return true;
        }
        Op::Back if open.search.is_empty() => {
            state.themes_tab.picking = None;
            return true;
        }
        _ => {}
    }
    let Some(p) = state.themes_tab.picking.as_mut() else {
        return false;
    };
    let last = found.len().saturating_sub(1);
    let by = |by: isize| at.saturating_add_signed(by).min(last);
    match op {
        Op::Up => p.cursor = by(-1),
        Op::Down => p.cursor = by(1),
        Op::PageUp => p.cursor = by(-(PAGE as isize)),
        Op::PageDown => p.cursor = by(PAGE as isize),
        Op::Top => p.cursor = 0,
        Op::Bottom => p.cursor = last,
        Op::Erase => {
            p.search.pop();
            p.cursor = 0;
        }
        Op::Back => {
            p.search.clear();
            p.cursor = 0;
        }
        _ => return false,
    }
    true
}

/// `c` typed into the open list's search, the keys on the first it finds;
/// whether a list is open.
pub(super) fn typed(state: &mut State, c: char) -> bool {
    let Some(p) = state.themes_tab.picking.as_mut() else {
        return false;
    };
    p.search.push(c);
    p.cursor = 0;
    true
}

/// The list closed out of its table, or with its row gone (a reload).
pub(super) fn settle(state: &mut State) {
    let Some(p) = state.themes_tab.picking.as_ref() else {
        return;
    };
    let section = p.pick.section();
    let row_there = (p.pick.key()).is_none_or(|k| line(state, section, k).is_some());
    if !row_there || section != state.themes_tab.section {
        state.themes_tab.picking = None;
    }
}
