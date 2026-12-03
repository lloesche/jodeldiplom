//! The Themes tab ([`Side::Themes`]): where a theme's sounds and its
//! game's moments come together. The themes are listed (built in and the
//! user's, each with its base: [`crate::themes::catalog`]); the one
//! selected (the theme in force at the start) shows one of two sections:
//!
//! - **Sounds**: every role of the theme with the sound it plays and where
//!   the mapping comes from (its own, a base's, or the sound named like
//!   the role). A role's sound is chosen from the sound library's list
//!   (the sounds of its kind: a patch for an atom, a layered sound for a
//!   layered role; the one it plays already, chosen, is pinned as the
//!   theme's own), and the theme's own mapping of the user's is set back
//!   to the one beneath it; both are written to the user's theme by the
//!   library's store ([`LibraryJob::Map`]), refused while the library is
//!   not written ([`State::sounds_read_only`]). A role's sound is heard
//!   itself, on the bench's scratch voices, in any theme.
//! - **Moments**: the theme's moments and the sequencer on the one
//!   selected ([`super::sequencer`]), for the themes the game plays.
//!
//! The theme selected is a name; whatever changes it (a click, a step, a
//! reload that took it away) makes the sequencer anew for it and closes
//! the sound list ([`settle`]). The role selected is a name too.
//!
//! Its keys: `↑` `↓` the roles (the moments), `[` `]` the theme before or
//! after, `m` the other section (neither while the sequencer has the
//! keys), `enter` the role's sound list (the sequencer's keys), `P` hears
//! the role (plays the moment), `del` sets the role back (in the sounds).
//! While a role's sound list is open the keys are the list's: `↑` `↓`
//! through it, `enter` chooses, `esc` closes it.

use jodel_rhythm::key::Key;
use jodel_synth::Patch;

use super::keymap::Op;
use super::sequencer::{self, Seq, SeqAction};
use super::{Effect, Side, State};
use crate::sfx::conductor::Atom;
use crate::sounds::{Entry, Kind};
use crate::store::library::LibraryJob;
use crate::theme::Theme;
use crate::themes::catalog::ThemeEntry;
use crate::themes::roles::{Mapped, RoleSound};
use crate::themes::Source;
use crate::tiers::Tier;

/// The roles `pgup` and `pgdn` step over.
const PAGE: usize = 8;

/// What the tab shows of the theme selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Section {
    /// Its roles and the sounds they play.
    #[default]
    Sounds,
    /// Its moments, the selected one's sequencer.
    Moments,
}

/// The Themes tab.
#[derive(Clone, Debug, PartialEq)]
pub struct ThemesTab {
    /// The theme selected, by its name.
    pub theme: String,
    /// What it shows of it.
    pub section: Section,
    /// The role selected, by its name (none yet: the first).
    pub role: String,
    /// The sound list open for the role selected: the sound the keys are
    /// on (its place among the role's choices: [`sound_choices`]).
    pub picking: Option<usize>,
    /// The sequencer's own, made for [`ThemesTab::theme`].
    pub seq: Seq,
}

impl ThemesTab {
    /// The tab on `theme` (the theme in force at the start).
    pub fn on(theme: &str) -> ThemesTab {
        ThemesTab {
            theme: theme.to_owned(),
            section: Section::Sounds,
            role: String::new(),
            picking: None,
            seq: Seq::fresh(theme, Some(Tier::TOP)),
        }
    }
}

/// What the tab asks the effects to play ([`Effect::Hear`]), by the
/// bench's own player on the game's synth.
#[derive(Clone, Debug, PartialEq)]
pub enum Hear {
    /// A sound itself: its patches (a layered sound's layers, each as the
    /// theme selected plays that role) struck together on the bench's
    /// scratch voices.
    Sound {
        /// Its patches.
        patches: Vec<Patch>,
    },
    /// The sequencer's moment (its place among the theme's), as edited,
    /// alone at `tier`, in `key` (none: unpitched) at `bpm`, by its
    /// landing rule.
    Moment {
        /// The moment.
        moment: usize,
        /// The tier.
        tier: Option<Tier>,
        /// The key.
        key: Option<Key>,
        /// The tempo.
        bpm: f64,
        /// The theme.
        theme: &'static Theme,
    },
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug, PartialEq)]
pub enum ThemesAction {
    /// A theme selected, by its name.
    Theme(String),
    /// What it shows.
    Section(Section),
    /// A role selected, by its name.
    Role(String),
    /// The sound list opened for this role (selected), or closed if it is
    /// open for it.
    Sounds(String),
    /// The sound list closed.
    Close,
    /// `role` of the theme selected played on `sound` (none: the user's
    /// mapping taken away, the one beneath it again); the list closes.
    Map {
        /// The role.
        role: String,
        /// The sound.
        sound: Option<String>,
    },
    /// This role's sound heard (the role selected).
    Hear(String),
    /// The sequencer's ([`sequencer`]).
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

/// The theme selected as the game plays it, if it is one of the game's:
/// the moments are the game's themes'.
pub fn game_theme(state: &State) -> Option<&'static Theme> {
    Theme::named(name(state))
}

/// The roles of the theme selected, each with the sound it plays.
pub fn roles(state: &State) -> &[RoleSound] {
    entry(state).map_or(&[], |t| t.roles.as_slice())
}

/// The place of the role selected among the theme's, if it has roles.
pub fn role_place(state: &State) -> Option<usize> {
    let roles = roles(state);
    let at = roles.iter().position(|r| r.role == state.themes_tab.role);
    at.or((!roles.is_empty()).then_some(0))
}

/// The role selected (none chosen yet: the first).
pub fn role(state: &State) -> Option<&RoleSound> {
    let roles = roles(state);
    (roles.iter())
        .find(|r| r.role == state.themes_tab.role)
        .or(roles.first())
}

/// The sounds `role` can be played on: the library's of its kind (a
/// patch for an atom, a layered sound for a layered role), by name.
pub fn sound_choices<'a>(state: &'a State, role: &str) -> &'a [Entry] {
    let kind = match Atom::named(role) {
        Some(_) => Kind::Patch,
        None => Kind::Layered,
    };
    state.catalog.sounds(kind)
}

/// The patches the sound `name` is struck on, as the book has them now: a
/// patch's own, or each layer of a layered sound as the theme selected
/// plays that atom's role. By the game's rule a layered sound with a layer
/// that is no atom's is not played: nothing, as for a sound there is not.
pub fn sound_patches(state: &State, name: &str) -> Vec<Patch> {
    if let Some(p) = state.patches.patch(name) {
        return vec![p];
    }
    let Some(layers) = state.catalog.layers.get(name) else {
        return Vec::new();
    };
    let atoms: Option<Vec<Atom>> = layers.iter().map(|l| Atom::named(l)).collect();
    let patch = |atom: Atom| {
        let sound = (roles(state).iter())
            .find(|r| r.atom() == Some(atom) && r.found)
            .map_or(atom.name(), |r| r.sound.as_str());
        state.patches.patch(sound)
    };
    atoms.map_or_else(Vec::new, |atoms| {
        atoms.into_iter().filter_map(patch).collect()
    })
}

/// The theme `name` selected; the sequencer made anew for it, the sound
/// list closed ([`settle`] does the same for any change). The one
/// selected already changes nothing (its editor stays as it is).
fn select_theme(state: &mut State, name: String) {
    state.themes_tab.theme = name;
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

/// The role `role` selected.
fn select_role(state: &mut State, role: &str) {
    if role != state.themes_tab.role {
        state.themes_tab.role = role.to_owned();
        state.themes_tab.picking = None;
    }
}

/// The role at place `k` among the theme's selected, if there is one.
fn select_role_at(state: &mut State, k: usize) {
    if let Some(role) = roles(state).get(k).map(|r| r.role.clone()) {
        select_role(state, &role);
    }
}

/// The role `by` places on from the one selected (kept among the
/// theme's).
fn step_role(state: &mut State, by: i32) {
    let (Some(at), n) = (role_place(state), roles(state).len()) else {
        return;
    };
    select_role_at(state, (at as i32 + by).clamp(0, n as i32 - 1) as usize);
}

/// The role `role` selected and its sound heard; one that plays nothing
/// said.
fn hear(state: &mut State, role: &str, fx: &mut Vec<Effect>) {
    select_role(state, role);
    let Some(name) = role_named(state, role).map(|r| r.sound.clone()) else {
        return;
    };
    let patches = sound_patches(state, &name);
    if patches.is_empty() {
        state.info(format!(
            "{role} plays nothing: {name} is not a sound there is"
        ));
        return;
    }
    fx.push(Effect::Hear(Hear::Sound { patches }));
}

/// The role named `role` of the theme selected.
fn role_named<'a>(state: &'a State, role: &str) -> Option<&'a RoleSound> {
    roles(state).iter().find(|r| r.role == role)
}

/// Whether a change to the theme's sounds is refused this session (the
/// library is not written: [`State::sounds_read_only`]), said.
fn refused(state: &mut State) -> bool {
    if state.sounds_read_only {
        state.error(
            "Not mapped: your old instruments are not all in the sound library yet, \
             so it is not written this session",
        );
    }
    state.sounds_read_only
}

/// The sound list opened for `role` (selected), on the sound it plays;
/// in the sounds alone, refused while the library is not written.
fn open_list(state: &mut State, role: &str) {
    if state.themes_tab.section != Section::Sounds || refused(state) {
        return;
    }
    select_role(state, role);
    let Some(now) = role_named(state, role).map(|r| r.sound.clone()) else {
        return;
    };
    let at = (sound_choices(state, role).iter()).position(|e| e.name == now);
    state.themes_tab.picking = Some(at.unwrap_or(0));
}

/// `role` of the theme selected played on `sound` (none: the user's
/// mapping taken away), written to the user's theme by the library's
/// store. The sound it plays already, chosen, is pinned as the theme's
/// own of the user's (unless it is so already); nothing to set back asks
/// nothing.
fn map(state: &mut State, role: String, sound: Option<String>, fx: &mut Vec<Effect>) {
    state.themes_tab.picking = None;
    let Some(now) = role_named(state, &role).cloned() else {
        return;
    };
    let same = match &sound {
        Some(s) => {
            *s == now.sound
                && now.found
                && now.passed.is_empty()
                && now.from == Mapped::Own(Source::User)
        }
        None => !now.user_mapped(),
    };
    if same || refused(state) {
        return;
    }
    let theme = name(state).to_owned();
    match &sound {
        Some(s) => state.info(format!("{theme}'s {role} plays {s}")),
        None => state.info(format!("{theme}'s {role}: the sound beneath it again")),
    }
    fx.push(Effect::Library(LibraryJob::Map { theme, role, sound }));
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: ThemesAction, fx: &mut Vec<Effect>) {
    match what {
        ThemesAction::Theme(name) => select_theme(state, name),
        ThemesAction::Section(section) => {
            let tab = &mut state.themes_tab;
            tab.section = section;
            tab.picking = None;
            if section == Section::Sounds {
                tab.seq.keys = false;
                tab.seq.naming = None;
            }
        }
        ThemesAction::Role(role) => select_role(state, &role),
        ThemesAction::Sounds(role) => {
            let open = state.themes_tab.picking.is_some() && state.themes_tab.role == role;
            if open {
                state.themes_tab.picking = None;
            } else {
                open_list(state, &role);
            }
        }
        ThemesAction::Close => state.themes_tab.picking = None,
        ThemesAction::Map { role, sound } => map(state, role, sound, fx),
        ThemesAction::Hear(role) => hear(state, &role, fx),
        ThemesAction::Seq(a) => sequencer::act(state, a, fx),
    }
}

/// A key while the sound list is open: `↑` `↓` through it, `enter`
/// chooses the sound the keys are on, `esc` closes it.
fn list_key(state: &mut State, cursor: usize, op: Op, fx: &mut Vec<Effect>) -> bool {
    let Some(role) = role(state).map(|r| r.role.clone()) else {
        state.themes_tab.picking = None;
        return false;
    };
    let n = sound_choices(state, &role).len();
    match op {
        Op::Up | Op::Down => {
            let by = if op == Op::Up { -1 } else { 1 };
            let k = super::update::offset(cursor, by).min(n.saturating_sub(1));
            state.themes_tab.picking = Some(k);
        }
        Op::Top => state.themes_tab.picking = Some(0),
        Op::Bottom => state.themes_tab.picking = Some(n.saturating_sub(1)),
        Op::Open => {
            let sound = (sound_choices(state, &role).get(cursor)).map(|e| e.name.clone());
            match sound {
                Some(sound) => map(state, role, Some(sound), fx),
                None => state.themes_tab.picking = None,
            }
        }
        Op::Back => state.themes_tab.picking = None,
        _ => return false,
    }
    true
}

/// What a key does on the tab; whether it was the tab's. While the
/// sequencer has the keys (or a track's name is written), the theme and
/// the section stay: `[` `]` `m` do nothing, so its editor is never wiped.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if let Some(cursor) = state.themes_tab.picking {
        return list_key(state, cursor, op, fx);
    }
    let editing = sequencer::has_keys(state) || sequencer::naming(state);
    match op {
        Op::ThemeStep(_) | Op::ThemesSection if editing => return true,
        Op::ThemeStep(by) => {
            step_theme(state, i32::from(by));
            return true;
        }
        Op::ThemesSection => {
            let next = match state.themes_tab.section {
                Section::Sounds => Section::Moments,
                Section::Moments => Section::Sounds,
            };
            act(state, ThemesAction::Section(next), fx);
            return true;
        }
        _ => {}
    }
    if state.themes_tab.section == Section::Moments {
        return sequencer::apply(state, op, fx);
    }
    let Some(selected) = role(state).map(|r| r.role.clone()) else {
        return false;
    };
    let last = roles(state).len().saturating_sub(1);
    match op {
        Op::Up => step_role(state, -1),
        Op::Down => step_role(state, 1),
        Op::PageUp => step_role(state, -(PAGE as i32)),
        Op::PageDown => step_role(state, PAGE as i32),
        Op::Top => select_role_at(state, 0),
        Op::Bottom => select_role_at(state, last),
        Op::Open => open_list(state, &selected),
        Op::SeqPlay => hear(state, &selected, fx),
        Op::ThemesReset => map(state, selected, None, fx),
        _ => return false,
    }
    true
}

/// The theme selected kept one there is (taken away by a reload: the one
/// in force, else the first), and the sequencer made for it: anew, the
/// sound list closed, wherever it was made for another.
fn settle_theme(state: &mut State) {
    if state.catalog.theme(name(state)).is_none() {
        let fallback = (state.catalog.theme(state.theme().name))
            .or(state.catalog.themes.first())
            .map(|t| t.name.clone());
        if let Some(fallback) = fallback {
            state.themes_tab.theme = fallback;
        }
    }
    let tab = &mut state.themes_tab;
    if tab.seq.theme != tab.theme {
        tab.seq = Seq::fresh(tab.theme.clone(), tab.seq.tier);
        tab.picking = None;
    }
}

/// After any action: the theme and its sequencer settled
/// ([`settle_theme`]), the role one of the theme's, the sound list's place
/// within it (closed out of the sounds, or with none); once the tab is
/// left, the sound list closes and the sequencer gives the keys back (a
/// name being written let go of, a slider too).
pub(crate) fn settle(state: &mut State) {
    settle_theme(state);
    let role = role(state).map(|r| r.role.clone()).unwrap_or_default();
    let n = sound_choices(state, &role).len();
    let tab = &mut state.themes_tab;
    tab.role = role;
    tab.picking = (tab.picking)
        .filter(|_| n > 0 && tab.section == Section::Sounds)
        .map(|k| k.min(n - 1));
    if !state.showing(Side::Themes) {
        let tab = &mut state.themes_tab;
        tab.picking = None;
        tab.seq.keys = false;
        tab.seq.dragging = None;
        tab.seq.naming = None;
    }
}

#[cfg(test)]
mod tests;
