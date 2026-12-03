//! The Themes tab ([`Side::Themes`]): where a theme's sounds and its
//! game's moments come together. The themes are listed (built in and the
//! user's, each with its base: [`crate::themes::catalog`]); the one
//! selected (none chosen: the theme in force) shows one of two sections:
//!
//! - **Sounds**: every role of the theme with the sound it plays and where
//!   the mapping comes from (its own, a base's, or the sound named like
//!   the role). A role's sound is chosen from the sound library's list
//!   (the sounds of its kind: a patch for an atom, a layered sound for a
//!   layered role), and the theme's own mapping of the user's is set back
//!   to the one beneath it; both are written to the user's theme by the
//!   library's store ([`LibraryJob::Map`]), refused while the library is
//!   not written ([`State::sounds_read_only`]). A role is heard as the
//!   game plays it in that theme.
//! - **Moments**: the theme's moments and the sequencer on the one
//!   selected ([`super::sequencer`]), for the themes the game plays.
//!
//! Its keys: `↑` `↓` the roles (the moments), `[` `]` the theme before or
//! after, `m` the other section, `enter` the role's sound list (the
//! sequencer's keys), `P` hears the role (plays the moment), `del` sets
//! the role back to the sound beneath. While a role's sound list is open
//! the keys are the list's: `↑` `↓` through it, `enter` chooses, `esc`
//! closes it.

use jodel_rhythm::key::Key;

use super::keymap::Op;
use super::sequencer::{self, Seq, SeqAction};
use super::{Effect, Side, State};
use crate::sfx::conductor::Atom;
use crate::sounds::{Entry, Kind};
use crate::store::library::LibraryJob;
use crate::theme::{Theme, THEMES};
use crate::themes::catalog::ThemeEntry;
use crate::themes::roles::{Mapped, RoleSound};
use crate::themes::Source;
use crate::tiers::Tier;

/// The tempo a moment plays at with no song, beats a minute.
pub const TEMPO: f64 = 120.0;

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
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThemesTab {
    /// The theme selected, by its name (none: the theme in force).
    pub theme: Option<String>,
    /// What it shows of it.
    pub section: Section,
    /// The role selected (its place among the theme's).
    pub role: usize,
    /// The sound list open for the role selected: the sound the keys are
    /// on (its place among the role's choices: [`sound_choices`]).
    pub picking: Option<usize>,
    /// The sequencer's own.
    pub seq: Seq,
}

/// What the tab asks the effects to play ([`Effect::Hear`]), by the
/// bench's own player on the game's synth.
#[derive(Clone, Debug, PartialEq)]
pub enum Hear {
    /// A role's atoms struck together (a layered role's layers), as the
    /// game plays them in `theme`.
    Role {
        /// The atoms.
        atoms: Vec<Atom>,
        /// The theme.
        theme: &'static Theme,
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
    /// A role selected (its place).
    Role(usize),
    /// The sound list opened for the role at this place (selected), or
    /// closed if it is open for it.
    Sounds(usize),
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
    /// The role at this place heard (selected).
    Hear(usize),
    /// The sequencer's ([`sequencer`]).
    Seq(SeqAction),
}

/// The name of the theme selected: the one chosen while there is such a
/// theme, else the one in force.
pub fn name(state: &State) -> &str {
    (state.themes_tab.theme.as_deref())
        .filter(|n| state.catalog.theme(n).is_some())
        .unwrap_or(state.theme().name)
}

/// The theme selected as the catalog lists it.
pub fn entry(state: &State) -> Option<&ThemeEntry> {
    state.catalog.theme(name(state))
}

/// The theme selected as the game plays it, if it is one of the game's
/// ([`THEMES`]): the moments and what is heard are the game's themes'.
pub fn game_theme(state: &State) -> Option<&'static Theme> {
    let name = name(state);
    THEMES.iter().copied().find(|t| t.name == name)
}

/// The roles of the theme selected, each with the sound it plays.
pub fn roles(state: &State) -> &[RoleSound] {
    entry(state).map_or(&[], |t| t.roles.as_slice())
}

/// The role selected.
pub fn role(state: &State) -> Option<&RoleSound> {
    let roles = roles(state);
    roles.get(state.themes_tab.role.min(roles.len().saturating_sub(1)))
}

/// The sounds `role` can be played on: the library's of its kind (a
/// patch for an atom, a layered sound for a layered role), by name.
pub fn sound_choices<'a>(state: &'a State, role: &str) -> Vec<&'a Entry> {
    let kind = match Atom::named(role) {
        Some(_) => Kind::Patch,
        None => Kind::Layered,
    };
    (state.catalog.sounds.iter())
        .filter(|e| e.kind == kind)
        .collect()
}

/// Whether `role` has a mapping of the user's in the theme's own file
/// (the one standing, or one passed over): what a set-back takes away.
pub fn user_mapped(role: &RoleSound) -> bool {
    let mine = Mapped::Own(Source::User);
    role.from == mine || role.passed.iter().any(|m| m.from == mine)
}

/// The key the moments play in: the song's (shifted as it is heard), else
/// none.
pub fn key(state: &State) -> Option<Key> {
    let key = super::karaoke::rhythm_of(state)?.analysis.key?;
    let tonic = (i32::from(key.tonic()) + i32::from(state.playing.key)).rem_euclid(12);
    Some(Key::on(tonic as u8, key.minor()))
}

/// The tempo they play at: the song's, else [`TEMPO`].
pub fn tempo(state: &State) -> f64 {
    super::karaoke::rhythm_of(state)
        .and_then(|r| r.analysis.summary)
        .map(|s| s.bpm)
        .filter(|b| *b > 0.0)
        .unwrap_or(TEMPO)
}

/// The theme `name` selected: the sound list closed, the role kept at its
/// place, the sequencer anew on its first moment (the tier kept).
fn select_theme(state: &mut State, name: String) {
    if name == self::name(state) {
        return;
    }
    let tab = &mut state.themes_tab;
    tab.theme = Some(name);
    tab.picking = None;
    tab.seq = Seq {
        tier: tab.seq.tier,
        ..Seq::default()
    };
}

/// The theme `by` places on from the one selected, in the catalog's order.
fn step_theme(state: &mut State, by: i32) {
    let names: Vec<&str> = state
        .catalog
        .themes
        .iter()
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

/// The role at `k` selected (kept among the theme's).
fn select_role(state: &mut State, k: usize) {
    let n = roles(state).len();
    state.themes_tab.role = k.min(n.saturating_sub(1));
}

/// The role at `k` heard as the game plays it in the theme selected; a
/// theme the game does not play, or a role nothing plays, said.
fn hear(state: &mut State, k: usize, fx: &mut Vec<Effect>) {
    select_role(state, k);
    let Some(role) = role(state).map(|r| r.role.clone()) else {
        return;
    };
    let Some(theme) = game_theme(state) else {
        state.info("Heard once the game plays this theme: it plays its own themes only so far");
        return;
    };
    let atoms = match Atom::named(&role) {
        Some(atom) => Some(vec![atom]),
        None => state.roles.layered(theme, &role).map(<[Atom]>::to_vec),
    };
    match atoms {
        Some(atoms) => fx.push(Effect::Hear(Hear::Role { atoms, theme })),
        None => state.info(format!("{role} plays nothing in {}", theme.title)),
    }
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

/// `role` of the theme selected played on `sound` (none: the user's
/// mapping taken away), written to the user's theme by the library's
/// store; nothing asked where nothing changes.
fn map(state: &mut State, role: String, sound: Option<String>, fx: &mut Vec<Effect>) {
    state.themes_tab.picking = None;
    let Some(now) = roles(state).iter().find(|r| r.role == role).cloned() else {
        return;
    };
    let same = match &sound {
        Some(s) => *s == now.sound && now.found && now.passed.is_empty(),
        None => !user_mapped(&now),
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
        ThemesAction::Role(k) => select_role(state, k),
        ThemesAction::Sounds(k) => {
            let open = state.themes_tab.picking.is_some() && state.themes_tab.role == k;
            select_role(state, k);
            state.themes_tab.picking = if open { None } else { open_at(state) };
        }
        ThemesAction::Close => state.themes_tab.picking = None,
        ThemesAction::Map { role, sound } => map(state, role, sound, fx),
        ThemesAction::Hear(k) => hear(state, k, fx),
        ThemesAction::Seq(a) => sequencer::act(state, a, fx),
    }
}

/// Where the sound list opens for the role selected: on the sound it
/// plays (else the first).
fn open_at(state: &State) -> Option<usize> {
    let role = role(state)?;
    let choices = sound_choices(state, &role.role);
    Some(
        (choices.iter())
            .position(|e| e.name == role.sound)
            .unwrap_or(0),
    )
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
            let sound = sound_choices(state, &role)
                .get(cursor)
                .map(|e| e.name.clone());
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

/// What a key does on the tab; whether it was the tab's.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if let Some(cursor) = state.themes_tab.picking {
        return list_key(state, cursor, op, fx);
    }
    match op {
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
    let at = state.themes_tab.role;
    let last = roles(state).len().saturating_sub(1);
    match op {
        Op::Up => select_role(state, at.saturating_sub(1)),
        Op::Down => select_role(state, (at + 1).min(last)),
        Op::PageUp => select_role(state, at.saturating_sub(PAGE)),
        Op::PageDown => select_role(state, (at + PAGE).min(last)),
        Op::Top => select_role(state, 0),
        Op::Bottom => select_role(state, last),
        Op::Open => act(state, ThemesAction::Sounds(at), fx),
        Op::SeqPlay => hear(state, at, fx),
        Op::ThemesReset => {
            if let Some(role) = role(state).map(|r| r.role.clone()) {
                map(state, role, None, fx);
            }
        }
        _ => return false,
    }
    true
}

/// After any action: the role kept among the theme's; once the tab is
/// left, the sound list closes and the sequencer gives the keys back (a
/// name being written let go of, a slider too).
pub(crate) fn settle(state: &mut State) {
    let n = roles(state).len();
    let tab = &mut state.themes_tab;
    tab.role = tab.role.min(n.saturating_sub(1));
    if !state.showing(Side::Themes) {
        let tab = &mut state.themes_tab;
        tab.picking = None;
        tab.seq.keys = false;
        tab.seq.dragging = None;
        tab.seq.naming = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::update;
    use crate::core::Action;

    fn tab() -> State {
        let mut state = State::new("/music".into(), crate::config::Config::default());
        state.side = Side::Themes;
        state
    }

    fn themes(state: &mut State, a: ThemesAction) -> Vec<Effect> {
        update(state, Action::Themes(a))
    }

    /// The theme in force is selected until one is chosen; `[` `]` step
    /// through the catalog, the role kept at its place.
    #[test]
    fn the_theme_in_force_is_selected_until_one_is_chosen() {
        let mut state = tab();
        assert_eq!(name(&state), "classic");
        themes(&mut state, ThemesAction::Theme("winter".into()));
        assert_eq!(name(&state), "winter");
        assert_eq!(game_theme(&state).map(|t| t.name), Some("winter"));
        update(&mut state, Action::Op(Op::ThemeStep(-1)));
        let names: Vec<&str> = state
            .catalog
            .themes
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        let winter = names.iter().position(|n| *n == "winter").unwrap();
        assert_eq!(name(&state), names[winter - 1]);
        themes(&mut state, ThemesAction::Theme("plain".into()));
        assert_eq!(game_theme(&state), None);
        let fx = themes(&mut state, ThemesAction::Hear(0));
        assert!(fx.is_empty(), "plain is not played by the game: {fx:?}");
        themes(&mut state, ThemesAction::Theme("gone".into()));
        assert_eq!(
            name(&state),
            "classic",
            "a theme not there: the one in force"
        );
    }

    /// A role's sound chosen from its list (the sounds of its kind) is
    /// written as the theme's mapping; set back, the user's mapping goes;
    /// while the library is not written both are refused.
    #[test]
    fn a_role_s_sound_is_chosen_from_its_list_and_set_back() {
        let mut state = tab();
        themes(&mut state, ThemesAction::Theme("fall".into()));
        let chime = roles(&state)
            .iter()
            .position(|r| r.role == "Chime")
            .unwrap();
        themes(&mut state, ThemesAction::Sounds(chime));
        let at = state.themes_tab.picking.expect("the list open");
        let choices = sound_choices(&state, "Chime");
        assert!(choices.iter().all(|e| e.kind == Kind::Patch));
        assert_eq!(choices[at].name, role(&state).unwrap().sound);
        let winter = choices
            .iter()
            .position(|e| e.name == "Winter Chime")
            .unwrap();
        state.themes_tab.picking = Some(winter);
        let fx = update(&mut state, Action::Op(Op::Open));
        let want = LibraryJob::Map {
            theme: "fall".into(),
            role: "Chime".into(),
            sound: Some("Winter Chime".into()),
        };
        assert_eq!(fx, [Effect::Library(want)]);
        assert_eq!(state.themes_tab.picking, None);
        // Nothing of the user's to set back yet: nothing asked.
        let fx = update(&mut state, Action::Op(Op::ThemesReset));
        assert!(fx.is_empty(), "{fx:?}");
        let brass = sound_choices(&state, "Brass");
        assert!(brass.iter().all(|e| e.kind == Kind::Layered) && !brass.is_empty());
        state.sounds_read_only = true;
        let fx = themes(
            &mut state,
            ThemesAction::Map {
                role: "Chime".into(),
                sound: Some("Winter Chime".into()),
            },
        );
        assert!(fx.is_empty());
        assert!(state.message.is_some());
    }

    /// A role is heard in a game theme: an atom alone, a layered role's
    /// layers together.
    #[test]
    fn a_role_is_heard_as_the_game_plays_it() {
        let mut state = tab();
        themes(&mut state, ThemesAction::Theme("winter".into()));
        let at = |s: &State, r: &str| roles(s).iter().position(|x| x.role == r).unwrap();
        let k = at(&state, "Chime");
        let fx = themes(&mut state, ThemesAction::Hear(k));
        let winter = &crate::theme::WINTER;
        assert_eq!(
            fx,
            [Effect::Hear(Hear::Role {
                atoms: vec![Atom::Chime],
                theme: winter
            })]
        );
        let k = at(&state, "Brass");
        let fx = themes(&mut state, ThemesAction::Hear(k));
        assert_eq!(
            fx,
            [Effect::Hear(Hear::Role {
                atoms: vec![Atom::BrassSaw, Atom::BrassPd],
                theme: winter
            })]
        );
    }

    /// The sound list goes with the tab, and its keys are its own while
    /// it is open.
    #[test]
    fn the_sound_list_takes_the_keys_and_goes_with_the_tab() {
        use crate::core::keymap::{contexts, Context};
        let mut state = tab();
        update(&mut state, Action::Op(Op::Down));
        assert_eq!(state.themes_tab.role, 1);
        update(&mut state, Action::Op(Op::Open));
        assert_eq!(contexts(&state)[0], Context::ChoiceList);
        let at = state.themes_tab.picking.unwrap();
        update(&mut state, Action::Op(Op::Down));
        assert_eq!(state.themes_tab.picking, Some(at + 1));
        update(&mut state, Action::Op(Op::Back));
        assert_eq!(state.themes_tab.picking, None);
        assert_eq!(contexts(&state)[0], Context::Themes);
        update(&mut state, Action::Op(Op::Open));
        update(&mut state, Action::ShowSide(Side::Browser));
        assert_eq!(state.themes_tab.picking, None);
    }
}
