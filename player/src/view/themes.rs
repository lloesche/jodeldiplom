//! The Themes tab as the window shows it ([`ThemesView`]): the themes
//! listed (each by its title, its base, built in or the user's, the one
//! selected marked), and of the one selected its section: its roles, each
//! with the sound it plays, where the mapping comes from, whether the
//! user's mapping can be set back and a broken one's fallback, the sound
//! list open for one; or its moments' sequencer ([`SeqView`]). Its outline
//! ([`ThemesView`]'s `Display`) is what the shots write.

use std::fmt;

use super::choices::{Entry, List, Mark};
use super::sequencer::SeqView;
use crate::core::themes_tab::{self, Section};
use crate::core::State;
use crate::sounds::Origin;
use crate::theme::THEMES;
use crate::themes::roles::{Mapped, RoleSound};

/// A theme in the list.
pub struct ThemeRow {
    /// Its name.
    pub name: String,
    /// What it is called: a game theme's title, else its name.
    pub title: String,
    /// Its base, if it has one.
    pub base: Option<String>,
    /// Built into the player.
    pub built_in: bool,
    /// The user's themes have a folder of it.
    pub mine: bool,
    /// The one selected.
    pub selected: bool,
}

/// A role of the theme selected.
pub struct RoleRow {
    /// Its place among the theme's.
    pub k: usize,
    /// Its name (`Chime`, `Brass`).
    pub role: String,
    /// Whether it is a layered role (no atom of the game's).
    pub layered: bool,
    /// The sound it plays.
    pub sound: String,
    /// Where the mapping comes from, said ("own", "inherited from plain",
    /// "default").
    pub from: String,
    /// Whether the user's file maps it: it can be set back.
    pub resettable: bool,
    /// What went wrong with its mappings, and what it plays for it.
    pub broken: Option<String>,
    /// The one selected.
    pub selected: bool,
}

/// The sound list open for a role.
pub struct Picker {
    /// The role's place.
    pub k: usize,
    /// The role.
    pub role: String,
    /// The sounds of its kind, the one it plays marked.
    pub list: List,
}

/// The tab.
pub struct ThemesView {
    /// Every theme.
    pub themes: Vec<ThemeRow>,
    /// The one selected's name.
    pub name: String,
    /// What it is called.
    pub title: String,
    /// What it is about, a game theme's.
    pub about: &'static str,
    /// Its base.
    pub base: Option<String>,
    /// Whether the game plays it (its moments and what is heard).
    pub played: bool,
    /// Its section shown.
    pub section: Section,
    /// Its roles.
    pub roles: Vec<RoleRow>,
    /// The sound list, while open.
    pub picker: Option<Picker>,
    /// The sequencer, with the moments shown of a theme the game plays.
    pub seq: Option<SeqView>,
    /// The sound library is not written this session.
    pub read_only: bool,
}

/// Where `role`'s mapping comes from, said.
pub fn from_said(role: &RoleSound) -> String {
    match &role.from {
        Mapped::Own(crate::themes::Source::User) => "own, yours".to_owned(),
        Mapped::Own(crate::themes::Source::BuiltIn) => "own".to_owned(),
        Mapped::Base { theme, .. } => format!("inherited from {theme}"),
        Mapped::Default => "default".to_owned(),
    }
}

/// What went wrong with `role`'s mappings, said, if anything did.
fn broken(role: &RoleSound) -> Option<String> {
    if !role.found {
        return Some(format!(
            "{} is not a sound that plays it: silent",
            role.sound
        ));
    }
    let first = role.passed.first()?;
    Some(format!(
        "{} is not there: plays {}",
        first.sound, role.sound
    ))
}

/// A theme's title: a game theme's own, else its name begun in capitals.
fn title(name: &str) -> String {
    match THEMES.iter().find(|t| t.name == name) {
        Some(t) => t.title.to_owned(),
        None => {
            let mut chars = name.chars();
            chars
                .next()
                .map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
        }
    }
}

impl ThemesView {
    /// The tab as `state` has it.
    pub fn of(state: &State) -> ThemesView {
        let name = themes_tab::name(state).to_owned();
        let themes = (state.catalog.themes.iter())
            .map(|t| ThemeRow {
                name: t.name.clone(),
                title: title(&t.name),
                base: t.base.clone(),
                built_in: t.built_in,
                mine: t.mine,
                selected: t.name == name,
            })
            .collect();
        let entry = themes_tab::entry(state);
        let tab = &state.themes_tab;
        let selected = themes_tab::role(state).map(|r| r.role.clone());
        let roles = (themes_tab::roles(state).iter().enumerate())
            .map(|(k, r)| RoleRow {
                k,
                role: r.role.clone(),
                layered: crate::sfx::conductor::Atom::named(&r.role).is_none(),
                sound: r.sound.clone(),
                from: from_said(r),
                resettable: themes_tab::user_mapped(r),
                broken: broken(r),
                selected: selected.as_deref() == Some(r.role.as_str()),
            })
            .collect();
        let picker = tab.picking.and_then(|cursor| {
            let role = themes_tab::role(state)?;
            let entries = (themes_tab::sound_choices(state, &role.role)
                .iter()
                .enumerate())
            .map(|(index, e)| Entry {
                index,
                mark: if e.name == role.sound {
                    Mark::Chosen
                } else {
                    Mark::Other
                },
                name: e.name.clone(),
                detail: match e.origin {
                    Origin::BuiltIn => String::new(),
                    Origin::Edited => "edited".to_owned(),
                    Origin::Own => "yours".to_owned(),
                },
                selected: index == cursor,
            })
            .collect::<Vec<_>>();
            let note = entries
                .is_empty()
                .then(|| "no sound of its kind in the library".to_owned());
            Some(Picker {
                k: tab
                    .role
                    .min(themes_tab::roles(state).len().saturating_sub(1)),
                role: role.role.clone(),
                list: List { entries, note },
            })
        });
        let game = themes_tab::game_theme(state);
        ThemesView {
            themes,
            title: title(&name),
            about: game.map_or("", |t| t.about),
            base: entry.and_then(|t| t.base.clone()),
            played: game.is_some(),
            section: tab.section,
            roles,
            picker,
            seq: SeqView::tab(state),
            read_only: state.sounds_read_only,
            name,
        }
    }
}

/// The outline: the themes, the selected one marked; its section: the
/// roles with their sounds and where they come from (the list open under
/// its role), or the sequencer.
impl fmt::Display for ThemesView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for t in &self.themes {
            let mark = if t.selected { ">" } else { " " };
            let base = t
                .base
                .as_ref()
                .map(|b| format!(" on {b}"))
                .unwrap_or_default();
            let mine = if t.mine { ", yours" } else { "" };
            writeln!(f, "{mark} {} ({}{base}{mine})", t.title, t.name)?;
        }
        let section = match self.section {
            Section::Sounds => "sounds",
            Section::Moments => "moments",
        };
        writeln!(f, "theme {}: {section}", self.name)?;
        match self.section {
            Section::Sounds => {
                for r in &self.roles {
                    let mark = if r.selected { ">" } else { " " };
                    let reset = if r.resettable { " [set back]" } else { "" };
                    writeln!(f, "{mark} {} = {} ({}){reset}", r.role, r.sound, r.from)?;
                    if let Some(said) = &r.broken {
                        writeln!(f, "    ! {said}")?;
                    }
                    if let Some(p) = self.picker.as_ref().filter(|p| p.k == r.k) {
                        p.list.outline(f, "   ")?;
                    }
                }
            }
            Section::Moments => match &self.seq {
                Some(seq) => seq.fmt(f)?,
                None => writeln!(f, "no moments: the game does not play this theme")?,
            },
        }
        Ok(())
    }
}
