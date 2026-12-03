//! The Themes tab ([`Side::Themes`]): the one place that knows the game.
//! The themes are listed (built in and the user's, each with its base:
//! [`crate::themes::catalog`]); the one selected (the theme in force at
//! the start) shows one of its two tables ([`Section`]), each read
//! through its bases ([`crate::themes::table`]):
//!
//! - **Events**: every event of the game ([`crate::events`]), each with
//!   the jingle it plays in the theme and where that comes from (the
//!   theme's own line, a base's, or the default: the jingle named like the
//!   event, none such and it is silent). ▶ plays the jingle as the theme
//!   plays it ([`Hear`]: its swaps applied).
//! - **Swaps**: every instrument the theme swaps for another, its own
//!   lines and its bases', and a row that adds one ([`Row::Add`]). ▶
//!   plays the instrument, then what it is swapped for
//!   ([`Bench::Compare`]).
//!
//! Both tables are one model: a row is a key of its section's table
//! ([`line`]), set ([`set`]: to a value, or back) and heard ([`hear`]) the
//! same way, the section saying only which file and what is said.
//!
//! A row's value is chosen from a list floating over the table
//! ([`pick`]: the jingles; the instruments of the kind of the one swapped;
//! for a new swap first the instruments the game plays that are not
//! swapped), searched as it is typed. A value chosen, and a row set back
//! (the user's line taken away, the one beneath it standing), is written
//! to the user's theme by the library's store ([`LibraryJob::Event`],
//! [`LibraryJob::Swap`]); both are refused while the library is not
//! written ([`State::library_read_only`]).
//!
//! The theme selected is a name, and so is the row selected; whatever
//! takes either away (a reload) falls back to the first ([`settle`]).
//!
//! Its keys: `[` `]` the theme before or after, `m` the other table, `↑`
//! `↓` (`pgup` `pgdn`, `home` `end`) its rows, `enter` the row's list, `h`
//! hears the row, `del` sets it back. While a list is open its keys are
//! the list's ([`pick`]).

pub mod pick;

use jodel_rhythm::key::Key;

pub use pick::{Choice, Pick, Picking};

use super::keymap::Op;
use super::sequencer::{self, SeqAction};
use super::{Bench, Effect, Side, State, Struck};
use crate::sfx::conductor::Filter;
use crate::store::library::LibraryJob;
use crate::themes::catalog::ThemeEntry;
use crate::themes::table::{Mapped, Resolved};
use crate::themes::Source;

/// The rows `pgup` and `pgdn` step over.
const PAGE: usize = 8;

/// The note an instrument is heard on (A4).
pub const HEAR_NOTE: f32 = 69.0;

/// Which of the theme's tables the tab shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Section {
    /// Each event and the jingle it plays.
    #[default]
    Events,
    /// Each instrument swapped and what for.
    Swaps,
}

impl Section {
    /// The other one.
    pub fn other(self) -> Section {
        match self {
            Section::Events => Section::Swaps,
            Section::Swaps => Section::Events,
        }
    }

    /// What it is called.
    pub fn title(self) -> &'static str {
        match self {
            Section::Events => "Events",
            Section::Swaps => "Swaps",
        }
    }

    /// What a refused change of it is said as.
    fn not(self) -> &'static str {
        match self {
            Section::Events => "Not mapped",
            Section::Swaps => "Not swapped",
        }
    }
}

/// A row of the swaps' table, as the tab keeps it selected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwapRow {
    /// The swap of this instrument.
    Swap(String),
    /// The row that adds a swap, last.
    Add,
}

/// The row selected of the table shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Row {
    /// This event.
    Event(String),
    /// The swap of this instrument.
    Swap(String),
    /// The row that adds a swap.
    Add,
}

impl Row {
    /// Its table and its key there (none: the add row, which is no line).
    pub fn line(&self) -> Option<(Section, &str)> {
        match self {
            Row::Event(e) => Some((Section::Events, e)),
            Row::Swap(i) => Some((Section::Swaps, i)),
            Row::Add => None,
        }
    }
}

/// The Themes tab.
#[derive(Clone, Debug, PartialEq)]
pub struct ThemesTab {
    /// The theme selected, by its name.
    pub theme: String,
    /// The table shown.
    pub section: Section,
    /// The event selected, by its name (none there is: the first).
    pub event: String,
    /// The swaps' row selected (none, or a swap there is not: the first).
    pub swap: Option<SwapRow>,
    /// The list open, if one is.
    pub picking: Option<Picking>,
}

impl ThemesTab {
    /// The tab on `theme` (the theme in force at the start).
    pub fn on(theme: &str) -> ThemesTab {
        ThemesTab {
            theme: theme.to_owned(),
            section: Section::Events,
            event: String::new(),
            swap: None,
            picking: None,
        }
    }
}

/// A jingle a tab asks the effects to play ([`Effect::Hear`]), by the
/// bench's own player on the game's synth: as edited, as `theme` plays it
/// (its swaps applied), what `filter` lets through, its tracks that follow
/// a transpose `transpose` up, in `key` (none: unpitched) at `bpm`, by its
/// landing rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Hear {
    /// The jingle's name.
    pub jingle: String,
    /// The theme, by its name.
    pub theme: String,
    /// Its tracks and the tick it plays from.
    pub filter: Filter,
    /// The transpose.
    pub transpose: i32,
    /// The key.
    pub key: Option<Key>,
    /// The tempo.
    pub bpm: f64,
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug, PartialEq)]
pub enum ThemesAction {
    /// A theme selected, by its name.
    Theme(String),
    /// The table shown.
    Section(Section),
    /// An event selected, by its name.
    Event(String),
    /// A swaps' row selected.
    Swap(SwapRow),
    /// This list opened, its row selected (closed, if it is open
    /// already).
    Pick(Pick),
    /// The list closed.
    Close,
    /// The value named chosen from the list open.
    Choose(String),
    /// `key` of the theme selected's table `section` set to `to` (none:
    /// the user's line taken away, the one beneath it again).
    Set {
        /// The table.
        section: Section,
        /// The event, or the instrument.
        key: String,
        /// Its jingle, or what it is swapped for.
        to: Option<String>,
    },
    /// The row `key` of the table `section` heard, selected: an event's
    /// jingle as the theme plays it; an instrument, then what the theme
    /// swaps it for.
    Hear {
        /// The table.
        section: Section,
        /// The event, or the instrument.
        key: String,
    },
    /// The sequencer's ([`sequencer`]). Stage 2 shim (the Themes tab's
    /// rebuild): its own tab takes it over.
    Seq(SeqAction),
}

/// The name of the theme selected.
pub fn name(state: &State) -> &str {
    &state.themes_tab.theme
}

/// The theme selected as the catalog lists it.
pub fn entry(state: &State) -> Option<&ThemeEntry> {
    state.catalog.theme(name(state))
}

/// Every event of the theme selected, in order, each with the jingle it
/// plays there.
pub fn events(state: &State) -> &[Resolved] {
    entry(state).map_or(&[], |t| t.jingles.as_slice())
}

/// Every instrument the game plays or the theme selected swaps, by name,
/// each with what it is swapped for there (itself, where nothing swaps
/// it).
fn instruments(state: &State) -> &[Resolved] {
    entry(state).map_or(&[], |t| t.swapped.as_slice())
}

/// The key `key` of the theme selected's table `section`, resolved: an
/// event with its jingle, an instrument (swapped or not) with what it is
/// swapped for.
pub fn line<'a>(state: &'a State, section: Section, key: &str) -> Option<&'a Resolved> {
    let all = match section {
        Section::Events => events(state),
        Section::Swaps => instruments(state),
    };
    all.iter().find(|r| r.key == key)
}

/// The place of the event selected (none chosen, or one there is not: the
/// first), if there are events.
pub fn event_place(state: &State) -> Option<usize> {
    let events = events(state);
    let at = events.iter().position(|r| r.key == state.themes_tab.event);
    at.or((!events.is_empty()).then_some(0))
}

/// The event selected.
pub fn event(state: &State) -> Option<&Resolved> {
    events(state).get(event_place(state)?)
}

/// Whether `r` (an instrument of a theme) is a swap in effect there: a
/// line of its or a base's names it, or one passed over did.
fn in_effect(r: &Resolved) -> bool {
    r.from != Mapped::Default || !r.passed.is_empty()
}

/// The swaps of the theme selected in effect (its own and its bases'),
/// each instrument with what it is swapped for, by the instruments'
/// names.
pub fn swaps(state: &State) -> Vec<&Resolved> {
    instruments(state).iter().filter(|r| in_effect(r)).collect()
}

/// The place of the swaps' row selected: a swap's among them, or the add
/// row's after them (none chosen, or a swap there is not: the first).
pub fn swap_place(state: &State) -> usize {
    let swaps = swaps(state);
    match &state.themes_tab.swap {
        Some(SwapRow::Add) => swaps.len(),
        Some(SwapRow::Swap(name)) => swaps.iter().position(|r| r.key == *name).unwrap_or(0),
        None => 0,
    }
}

/// The swaps' row at place `k` (past the swaps: the add row).
fn swap_at(state: &State, k: usize) -> SwapRow {
    match swaps(state).get(k) {
        Some(r) => SwapRow::Swap(r.key.clone()),
        None => SwapRow::Add,
    }
}

/// The swaps' row selected.
pub fn swap_row(state: &State) -> SwapRow {
    swap_at(state, swap_place(state))
}

/// The row selected of the table shown (none: no events).
pub fn selected(state: &State) -> Option<Row> {
    match state.themes_tab.section {
        Section::Events => event(state).map(|r| Row::Event(r.key.clone())),
        Section::Swaps => Some(match swap_row(state) {
            SwapRow::Swap(i) => Row::Swap(i),
            SwapRow::Add => Row::Add,
        }),
    }
}

/// How many rows the table shown has (the swaps': the add row too).
fn rows(state: &State) -> usize {
    match state.themes_tab.section {
        Section::Events => events(state).len(),
        Section::Swaps => swaps(state).len() + 1,
    }
}

/// The place of the row selected in the table shown.
fn place(state: &State) -> usize {
    match state.themes_tab.section {
        Section::Events => event_place(state).unwrap_or(0),
        Section::Swaps => swap_place(state),
    }
}

/// The row at place `k` of the table shown selected (kept among its
/// rows); the list closed where the row changes.
fn select_at(state: &mut State, k: usize) {
    let k = k.min(rows(state).saturating_sub(1));
    match state.themes_tab.section {
        Section::Events => {
            if let Some(event) = events(state).get(k).map(|r| r.key.clone()) {
                select(state, Section::Events, &event);
            }
        }
        Section::Swaps => {
            let row = swap_at(state, k);
            select_swap(state, row);
        }
    }
}

/// The row `by` places on from the one selected, in the table shown.
fn step(state: &mut State, by: i32) {
    let k = (place(state) as i64 + i64::from(by)).max(0) as usize;
    select_at(state, k);
}

/// The row `key` of the table `section` selected; the list closed if it
/// was another's.
fn select(state: &mut State, section: Section, key: &str) {
    match section {
        Section::Events => {
            let tab = &mut state.themes_tab;
            if tab.event != key {
                tab.event = key.to_owned();
                tab.picking = None;
            }
        }
        Section::Swaps => select_swap(state, SwapRow::Swap(key.to_owned())),
    }
}

/// The swaps' row `row` selected; the list closed if it was another's.
fn select_swap(state: &mut State, row: SwapRow) {
    let tab = &mut state.themes_tab;
    if tab.swap.as_ref() != Some(&row) {
        tab.swap = Some(row);
        tab.picking = None;
    }
}

/// The theme `name` selected; the list closed if it was another's.
fn select_theme(state: &mut State, name: String) {
    if state.themes_tab.theme != name {
        state.themes_tab.theme = name;
        state.themes_tab.picking = None;
    }
    settle_theme(state);
}

/// The theme `by` places on from the one selected, in the catalog's order.
fn step_theme(state: &mut State, by: i32) {
    let names: Vec<&str> = (state.catalog.themes.iter())
        .map(|t| t.name.as_str())
        .collect();
    if names.is_empty() {
        return;
    }
    let at = names.iter().position(|n| *n == name(state)).unwrap_or(0) as i32;
    let to = (at + by).clamp(0, names.len() as i32 - 1) as usize;
    let to = names[to].to_owned();
    select_theme(state, to);
}

/// The table `section` shown, the list closed.
fn show(state: &mut State, section: Section) {
    let tab = &mut state.themes_tab;
    tab.section = section;
    tab.picking = None;
}

/// The row `key` of the table `section` heard, selected: an event's
/// jingle as the theme plays it, in the song's key and tempo; an
/// instrument, then what the theme swaps it for, one note each
/// ([`Bench::Compare`]; swapped for itself, heard once). One that plays
/// nothing is said.
fn hear(state: &mut State, section: Section, key: &str, fx: &mut Vec<Effect>) {
    select(state, section, key);
    let Some(r) = line(state, section, key).cloned() else {
        return;
    };
    if !r.found {
        state.info(match section {
            Section::Events => format!("{key} is silent: there is no jingle {}", r.value),
            Section::Swaps => format!(
                "{key} plays nothing: {} is not an instrument there is",
                r.value
            ),
        });
        return;
    }
    let effect = match section {
        Section::Events => Effect::Hear(Hear {
            jingle: r.value,
            theme: name(state).to_owned(),
            filter: Filter::ALL,
            transpose: 0,
            key: super::karaoke::song_key(state),
            bpm: super::karaoke::song_tempo(state),
        }),
        Section::Swaps => {
            let first = Struck::Instrument(r.key);
            let note = HEAR_NOTE;
            Effect::Bench(if r.value == *key {
                Bench::Tap { what: first, note }
            } else {
                let then = Struck::Instrument(r.value);
                Bench::Compare { first, then, note }
            })
        }
    };
    fx.push(effect);
}

/// Whether a change to the theme's table `section` is refused this
/// session (the library is not written: [`State::library_read_only`]),
/// said.
fn refused(state: &mut State, section: Section) -> bool {
    if state.library_read_only {
        state.error(format!(
            "{}: your instruments are not all in their new place yet, \
             so nothing is written this session",
            section.not()
        ));
    }
    state.library_read_only
}

/// Whether setting `now` (a key of a theme's table) to `to` (none: the
/// user's line taken away) changes nothing: the value it takes already,
/// standing in the user's line or by default; no line of the user's to
/// take away. A value it takes by a built-in or a base's line, chosen, is
/// pinned as the user's own.
fn changes_nothing(now: &Resolved, to: Option<&str>) -> bool {
    match to {
        Some(v) => {
            let standing = matches!(now.from, Mapped::Own(Source::User) | Mapped::Default);
            v == now.value && now.found && now.passed.is_empty() && standing
        }
        None => !now.user_mapped(),
    }
}

/// `key` of the theme selected's table `section` set to `to` (none: the
/// user's line taken away), written to the user's theme by the library's
/// store, its row selected; what changes nothing asks nothing. The list
/// closes.
fn set(state: &mut State, section: Section, key: String, to: Option<String>, fx: &mut Vec<Effect>) {
    state.themes_tab.picking = None;
    let Some(now) = line(state, section, &key) else {
        return;
    };
    if changes_nothing(now, to.as_deref()) || refused(state, section) {
        return;
    }
    if to.is_some() {
        select(state, section, &key);
    }
    let theme = name(state).to_owned();
    let said = match (section, &to) {
        (Section::Events, Some(j)) => format!("{theme}'s {key} plays {j}"),
        (Section::Swaps, Some(t)) => format!("{theme} swaps {key} for {t}"),
        (Section::Events, None) => format!("{theme}'s {key}: the jingle beneath yours again"),
        (Section::Swaps, None) => format!("{theme}'s {key}: the swap beneath yours again"),
    };
    state.info(said);
    let job = match section {
        Section::Events => LibraryJob::Event {
            theme,
            event: key,
            jingle: to,
        },
        Section::Swaps => LibraryJob::Swap {
            theme,
            instrument: key,
            to,
        },
    };
    fx.push(Effect::Library(Box::new(job)));
}

/// Whether the user's line of the swap `r` stands over nothing (no
/// built-in or base's line beneath it): set back, the swap goes.
pub fn nothing_beneath(state: &State, r: &Resolved) -> bool {
    let Some(entry) = entry(state) else {
        return true;
    };
    let lines = entry.swaps.mappings(&r.key);
    (lines.iter()).all(|m| matches!(m.from, Mapped::Own(Source::User) | Mapped::Default))
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: ThemesAction, fx: &mut Vec<Effect>) {
    match what {
        ThemesAction::Theme(name) => select_theme(state, name),
        ThemesAction::Section(section) => show(state, section),
        ThemesAction::Event(event) => select(state, Section::Events, &event),
        ThemesAction::Swap(row) => select_swap(state, row),
        ThemesAction::Pick(p) => pick::toggle(state, p),
        ThemesAction::Close => state.themes_tab.picking = None,
        ThemesAction::Choose(name) => pick::choose(state, name, fx),
        ThemesAction::Set { section, key, to } => set(state, section, key, to, fx),
        ThemesAction::Hear { section, key } => hear(state, section, &key, fx),
        ThemesAction::Seq(a) => sequencer::act(state, a, fx),
    }
}

/// What a key does on the tab; whether it was the tab's. While a list is
/// open the keys are the list's ([`pick::key`]).
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if state.themes_tab.picking.is_some() {
        return pick::key(state, op, fx);
    }
    match (op, selected(state)) {
        (Op::ThemeStep(by), _) => step_theme(state, i32::from(by)),
        (Op::ThemesSection, _) => {
            let other = state.themes_tab.section.other();
            show(state, other);
        }
        (Op::Up, _) => step(state, -1),
        (Op::Down, _) => step(state, 1),
        (Op::PageUp, _) => step(state, -(PAGE as i32)),
        (Op::PageDown, _) => step(state, PAGE as i32),
        (Op::Top, _) => select_at(state, 0),
        (Op::Bottom, _) => select_at(state, usize::MAX),
        (Op::Open, Some(row)) => pick::open(state, Pick::of(row)),
        (Op::ThemesHear, Some(row)) => {
            if let Some((section, key)) = row.line() {
                hear(state, section, key, fx);
            }
        }
        (Op::ThemesReset, Some(row)) => {
            if let Some((section, key)) = row.line() {
                set(state, section, key.to_owned(), None, fx);
            }
        }
        (Op::Open | Op::ThemesHear | Op::ThemesReset, None) => {}
        _ => return false,
    }
    true
}

/// A character typed: the open list's search, while the tab shows;
/// whether it was.
pub fn typed(state: &mut State, c: char) -> bool {
    state.showing(Side::Themes) && pick::typed(state, c)
}

/// The theme selected kept one there is (taken away by a reload: the one
/// in force, else the first).
fn settle_theme(state: &mut State) {
    if state.catalog.theme(name(state)).is_some() {
        return;
    }
    let fallback = (state.catalog.theme(state.theme().name))
        .or(state.catalog.themes.first())
        .map(|t| t.name.clone());
    if let Some(fallback) = fallback {
        state.themes_tab.theme = fallback;
        state.themes_tab.picking = None;
    }
}

/// After any action: the theme one there is ([`settle_theme`]), the list
/// closed off the tab or where its row went ([`pick::settle`]).
pub(crate) fn settle(state: &mut State) {
    settle_theme(state);
    if !state.showing(Side::Themes) {
        state.themes_tab.picking = None;
    }
    pick::settle(state);
}

#[cfg(test)]
mod tests;
