//! The Themes tab's list to choose a row's value from ([`Picking`]),
//! floating over the table: the jingles, for the jingle an event plays;
//! the instruments of an instrument's kind, for what it is swapped for;
//! the instruments the game plays that the theme does not swap, for the
//! one a new swap swaps (chosen, the list of what it is swapped for opens
//! in its place). It opens on the value the row has, searched by name as
//! it is typed (case aside).
//!
//! Its keys: `↑` `↓` (`pgup` `pgdn`, `home` `end`) through it, letters
//! search it, `backspace` takes one back, `enter` chooses, `esc` clears
//! the search (none: closes it).

use super::{event_named, refused, set_event, set_swap, swap_named, Section, SwapRow, PAGE};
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
    /// The table it chooses in.
    pub fn section(&self) -> Section {
        match self {
            Pick::Jingle(_) => Section::Events,
            Pick::To(_) | Pick::From => Section::Swaps,
        }
    }

    /// Its row of the table.
    fn row(&self) -> Option<SwapRow> {
        match self {
            Pick::Jingle(_) => None,
            Pick::To(i) => Some(SwapRow::Swap(i.clone())),
            Pick::From => Some(SwapRow::Add),
        }
    }
}

/// The list open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picking {
    /// What it chooses.
    pub pick: Pick,
    /// The entry the keys are on: its place among those the search finds.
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
                .map(|e| Choice {
                    name: e.name.clone(),
                    layered: false,
                    origin: e.origin,
                })
                .collect()
        }
        Pick::From => (super::instruments(state).iter())
            .filter(|r| !super::in_effect(r))
            .filter_map(|r| catalog.shelf.entry(&r.key))
            .map(|e| Choice {
                name: e.name.clone(),
                layered: e.kind == Kind::Layered,
                origin: e.origin,
            })
            .collect(),
    }
}

/// `pick`'s choices whose names hold `search` (case aside), in their
/// names' order as read (`rung-x4` before `rung-x16`: [`natural`]).
fn found(state: &State, pick: &Pick, search: &str) -> Vec<Choice> {
    let search = search.to_lowercase();
    let mut all = choices(state, pick);
    all.retain(|c| c.name.to_lowercase().contains(&search));
    all.sort_by(|a, b| natural(&a.name, &b.name));
    all
}

/// `a` and `b` in the order they are read: their runs of digits as
/// numbers, the rest as written.
fn natural(a: &str, b: &str) -> std::cmp::Ordering {
    /// The runs of `s`: each of digits (its number) or of the rest.
    fn runs(s: &str) -> Vec<(bool, &str)> {
        let mut runs = Vec::new();
        let mut start = 0;
        for (k, c) in s.char_indices().skip(1) {
            let prev = s[..k]
                .chars()
                .next_back()
                .is_some_and(|p| p.is_ascii_digit());
            if prev != c.is_ascii_digit() {
                runs.push((prev, &s[start..k]));
                start = k;
            }
        }
        if !s.is_empty() {
            let digits = s[start..].starts_with(|c: char| c.is_ascii_digit());
            runs.push((digits, &s[start..]));
        }
        runs
    }
    let (ra, rb) = (runs(a), runs(b));
    for ((da, a), (db, b)) in ra.iter().zip(&rb) {
        let by = match (da, db) {
            (true, true) => {
                let (a0, b0) = (a.trim_start_matches('0'), b.trim_start_matches('0'));
                a0.len().cmp(&b0.len()).then_with(|| a0.cmp(b0))
            }
            _ => a.cmp(b),
        };
        if by.is_ne() {
            return by;
        }
    }
    ra.len().cmp(&rb.len()).then_with(|| a.cmp(b))
}

/// The open list's entries the search finds, in order.
pub fn shown(state: &State) -> Vec<Choice> {
    (state.themes_tab.picking.as_ref()).map_or_else(Vec::new, |p| found(state, &p.pick, &p.search))
}

/// The value `pick`'s row has now (none for the add row).
pub fn now(state: &State, pick: &Pick) -> Option<String> {
    match pick {
        Pick::Jingle(event) => event_named(state, event).map(|r| r.value.clone()),
        Pick::To(instrument) => swap_named(state, instrument).map(|r| r.value.clone()),
        Pick::From => None,
    }
}

/// The list `pick` opened, its row selected and the table it is in shown,
/// the keys on the value its row has; refused while the library is not
/// written ([`refused`]).
pub(super) fn open(state: &mut State, pick: Pick) {
    let not = match pick.section() {
        Section::Events => "Not mapped",
        Section::Swaps => "Not swapped",
    };
    if refused(state, not) {
        return;
    }
    let tab = &mut state.themes_tab;
    tab.section = pick.section();
    match (&pick, pick.row()) {
        (Pick::Jingle(event), _) => tab.event.clone_from(event),
        (_, row) => tab.swap = row,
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

/// `name` chosen from the list open: the event mapped to it, the
/// instrument swapped for it; for a new swap, the list of what it is
/// swapped for opened in its place. The list closes.
pub(super) fn choose(state: &mut State, name: String, fx: &mut Vec<Effect>) {
    let Some(p) = state.themes_tab.picking.take() else {
        return;
    };
    match p.pick {
        Pick::Jingle(event) => set_event(state, event, Some(name), fx),
        Pick::To(instrument) => set_swap(state, instrument, Some(name), fx),
        Pick::From => open(state, Pick::To(name)),
    }
}

/// A key while the list is open; whether it was the list's.
pub(super) fn key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    let Some(open) = state.themes_tab.picking.clone() else {
        return false;
    };
    let found = found(state, &open.pick, &open.search);
    match op {
        Op::Open | Op::Accept => {
            match found.into_iter().nth(open.cursor) {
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
    let by = |k: usize, by: isize| k.saturating_add_signed(by).min(last);
    match op {
        Op::Up => p.cursor = by(p.cursor, -1),
        Op::Down => p.cursor = by(p.cursor, 1),
        Op::PageUp => p.cursor = by(p.cursor, -(PAGE as isize)),
        Op::PageDown => p.cursor = by(p.cursor, PAGE as isize),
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

/// The list kept one there is: closed out of its table (or with its row
/// gone), the keys kept within what its search finds.
pub(super) fn settle(state: &mut State) {
    let Some(p) = state.themes_tab.picking.as_ref() else {
        return;
    };
    let row_there = match &p.pick {
        Pick::Jingle(event) => event_named(state, event).is_some(),
        Pick::To(instrument) => swap_named(state, instrument).is_some(),
        Pick::From => true,
    };
    if !row_there || p.pick.section() != state.themes_tab.section {
        state.themes_tab.picking = None;
        return;
    }
    let n = found(state, &p.pick, &p.search).len();
    if let Some(p) = state.themes_tab.picking.as_mut() {
        p.cursor = p.cursor.min(n.saturating_sub(1));
    }
}
