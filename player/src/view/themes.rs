//! The Themes tab as the window shows it ([`ThemesView`]): the themes
//! listed (each by its title, its base, built in or the user's, the one
//! selected marked), and of the one selected its table shown: its events
//! in groups of a kind, each with the jingle it plays (none: silent), or
//! its swaps in effect, each instrument with what it is swapped for, and
//! the row that adds one; each row where its value comes from, what of
//! the user's can be set back, a broken one's fallback; the list open
//! over it, searched. Its outline ([`ThemesView`]'s `Display`) is what the
//! shots write.

use std::fmt;

use super::choices::{Entry, List, Mark};
use crate::core::themes_tab::{self, Choice, Pick, Section, SwapRow};
use crate::core::State;
use crate::events::{By, EventId};
use crate::instruments::Kind;
use crate::library::Origin;
use crate::theme::Theme;
use crate::themes::table::{Mapped, Resolved};
use crate::themes::Source;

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

/// The events of a kind (a word's pop at each rung, the phrase rated at
/// each tier).
pub struct EventGroup {
    /// What they are in the game.
    pub title: &'static str,
    /// Its events, in order.
    pub rows: Vec<EventRow>,
}

/// An event of the theme selected.
pub struct EventRow {
    /// Its place among all the events.
    pub k: usize,
    /// Its name (`word-x4`).
    pub event: String,
    /// What sets it apart in its kind (`×4`, `Great`, `below ×2`; its
    /// kind's title for a kind of one).
    pub label: String,
    /// The jingle it plays (none: silent, no jingle there is named so).
    pub jingle: Option<String>,
    /// Where that comes from, said ("own", "inherited from plain",
    /// "default").
    pub from: String,
    /// Whether the user's file maps it: it can be set back.
    pub resettable: bool,
    /// What went wrong with its lines, and what it plays for it.
    pub broken: Option<String>,
    /// The one selected.
    pub selected: bool,
}

/// A swap in effect in the theme selected.
pub struct SwapView {
    /// Its place among them.
    pub k: usize,
    /// The instrument swapped.
    pub instrument: String,
    /// Whether it is a layered one.
    pub layered: bool,
    /// What it is swapped for.
    pub to: String,
    /// Where the swap comes from, said.
    pub from: String,
    /// What setting it back is called, where the user's file swaps it:
    /// "Set back" (a line beneath it stands again) or "Delete" (none: the
    /// swap goes).
    pub reset: Option<&'static str>,
    /// What went wrong with its lines, and what it plays for it.
    pub broken: Option<String>,
    /// The one selected.
    pub selected: bool,
}

/// The list open.
pub struct Picker {
    /// What it chooses, said.
    pub title: String,
    /// The table it chooses in.
    pub section: Section,
    /// Its search as typed.
    pub search: String,
    /// What it finds, the value its row has marked, the keys' entry lit.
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
    /// Whether the game plays it (one of the settings' themes).
    pub played: bool,
    /// The table shown.
    pub section: Section,
    /// Its events, by kind.
    pub events: Vec<EventGroup>,
    /// Its swaps in effect.
    pub swaps: Vec<SwapView>,
    /// Whether the row that adds a swap is selected.
    pub add_selected: bool,
    /// The list, while open.
    pub picker: Option<Picker>,
    /// The libraries are not written this session.
    pub read_only: bool,
}

/// Where `r`'s line comes from, said.
pub fn from_said(r: &Resolved) -> String {
    match &r.from {
        Mapped::Own(Source::User) => "own, yours".to_owned(),
        Mapped::Own(Source::BuiltIn) => "own".to_owned(),
        Mapped::Base { theme, .. } => format!("inherited from {theme}"),
        Mapped::Default => "default".to_owned(),
    }
}

/// What went wrong with `r`'s lines, said, if anything did: what it names
/// is not there (`what`: "a jingle", "an instrument").
fn broken(r: &Resolved, what: &str) -> Option<String> {
    if !r.found {
        return Some(format!("{} is not {what} there is: silent", r.value));
    }
    let first = r.passed.first()?;
    Some(format!("{} is not there: plays {}", first.value, r.value))
}

/// What sets `event` apart in its kind: its rung's multiplier, its tier's
/// name, or below the first; a kind of one's title.
fn label(event: EventId) -> String {
    let first = crate::tiers::Tier::ALL[0];
    match (event.by(), event.tier()) {
        (None, _) => event.title().to_owned(),
        (Some(By::Rung), Some(t)) => format!("×{}", t.multiplier()),
        (Some(By::Tier), Some(t)) => t.name().to_owned(),
        (Some(By::Rung), None) => format!("below ×{}", first.multiplier()),
        (Some(By::Tier), None) => format!("below {}", first.name()),
    }
}

/// A theme's title: a game theme's own, else its name begun in capitals.
fn title(name: &str) -> String {
    match Theme::named(name) {
        Some(t) => t.title.to_owned(),
        None => {
            let mut chars = name.chars();
            chars
                .next()
                .map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
        }
    }
}

/// The events of the theme selected in groups of a kind.
fn events(state: &State) -> Vec<EventGroup> {
    let selected = themes_tab::event_place(state);
    let mut groups: Vec<EventGroup> = Vec::new();
    for (k, r) in themes_tab::events(state).iter().enumerate() {
        let Some(event) = EventId::named(&r.key) else {
            continue;
        };
        let row = EventRow {
            k,
            event: r.key.clone(),
            label: label(event),
            jingle: r.found.then(|| r.value.clone()),
            from: from_said(r),
            resettable: r.user_mapped(),
            // Silent by default (no line, no jingle named so) is no fault.
            broken: broken(r, "a jingle").filter(|_| r.found || r.from != Mapped::Default),
            selected: selected == Some(k),
        };
        match groups.last_mut() {
            Some(g) if g.title == event.title() => g.rows.push(row),
            _ => groups.push(EventGroup {
                title: event.title(),
                rows: vec![row],
            }),
        }
    }
    groups
}

/// The swaps in effect in the theme selected.
fn swaps(state: &State) -> Vec<SwapView> {
    let selected = match themes_tab::swap_row(state) {
        SwapRow::Swap(i) => Some(i),
        SwapRow::Add => None,
    };
    let shelf = &state.catalog.shelf;
    (themes_tab::swaps(state).into_iter().enumerate())
        .map(|(k, r)| SwapView {
            k,
            instrument: r.key.clone(),
            layered: shelf.entry(&r.key).is_some_and(|e| e.kind == Kind::Layered),
            to: r.value.clone(),
            from: from_said(r),
            reset: r.user_mapped().then(|| {
                if themes_tab::nothing_beneath(state, r) {
                    "Delete"
                } else {
                    "Set back"
                }
            }),
            broken: broken(r, "an instrument"),
            selected: selected.as_deref() == Some(r.key.as_str()),
        })
        .collect()
}

/// What a choice is, in a few words: a layered instrument, an edited
/// built-in one, the user's own.
fn detail(c: &Choice) -> String {
    let origin = match c.origin {
        Origin::BuiltIn => None,
        Origin::Edited => Some("edited"),
        Origin::Own => Some("yours"),
    };
    let said: Vec<&str> = (c.layered.then_some("layered").into_iter())
        .chain(origin)
        .collect();
    said.join(" · ")
}

/// The list open, if one is.
fn picker(state: &State) -> Option<Picker> {
    let open = state.themes_tab.picking.as_ref()?;
    let now = themes_tab::pick::now(state, &open.pick);
    let shown = themes_tab::pick::shown(state);
    let at = themes_tab::pick::cursor(open, shown.len());
    let entries: Vec<Entry> = (shown.iter().enumerate())
        .map(|(index, c)| Entry {
            index,
            mark: if Some(&c.name) == now.as_ref() {
                Mark::Chosen
            } else {
                Mark::Other
            },
            name: c.name.clone(),
            detail: detail(c),
            selected: index == at,
        })
        .collect();
    let (title, none) = match &open.pick {
        Pick::Jingle(event) => (format!("The jingle {event} plays"), "no jingle"),
        Pick::To(i) => (
            format!("What {i} is swapped for"),
            "no instrument of its kind",
        ),
        Pick::From => (
            "The instrument to swap".to_owned(),
            "every instrument the game plays is swapped",
        ),
    };
    let note = entries.is_empty().then(|| {
        if open.search.is_empty() {
            none.to_owned()
        } else {
            format!("no name holds \u{201c}{}\u{201d}", open.search)
        }
    });
    Some(Picker {
        title,
        section: open.pick.section(),
        search: open.search.clone(),
        list: List { entries, note },
    })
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
        let game = Theme::named(&name);
        ThemesView {
            themes,
            title: title(&name),
            about: game.map_or("", |t| t.about),
            base: themes_tab::entry(state).and_then(|t| t.base.clone()),
            played: game.is_some(),
            section: state.themes_tab.section,
            events: events(state),
            swaps: swaps(state),
            add_selected: themes_tab::swap_row(state) == SwapRow::Add,
            picker: picker(state),
            read_only: state.library_read_only,
            name,
        }
    }
}

/// The outline: the themes, the selected one marked; its table: the
/// events by kind with their jingles, or the swaps and the add row, each
/// with where it comes from; the list open after it.
impl fmt::Display for ThemesView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for t in &self.themes {
            let mark = if t.selected { ">" } else { " " };
            let base = (t.base.as_ref())
                .map(|b| format!(" on {b}"))
                .unwrap_or_default();
            let mine = if t.mine { ", yours" } else { "" };
            writeln!(f, "{mark} {} ({}{base}{mine})", t.title, t.name)?;
        }
        let section = self.section.title().to_lowercase();
        writeln!(f, "theme {}: {section}", self.name)?;
        let line = |f: &mut fmt::Formatter<'_>, selected: bool, said: String, reset: bool| {
            let mark = if selected { ">" } else { " " };
            let reset = if reset { " [set back]" } else { "" };
            writeln!(f, "{mark} {said}{reset}")
        };
        match self.section {
            Section::Events => {
                for g in &self.events {
                    writeln!(f, "  {}", g.title)?;
                    for r in &g.rows {
                        let jingle = r.jingle.as_deref().unwrap_or("silent");
                        let said = format!("{} = {jingle} ({})", r.event, r.from);
                        line(f, r.selected, said, r.resettable)?;
                        if let Some(b) = &r.broken {
                            writeln!(f, "    ! {b}")?;
                        }
                    }
                }
            }
            Section::Swaps => {
                for r in &self.swaps {
                    let said = format!("{} = {} ({})", r.instrument, r.to, r.from);
                    line(f, r.selected, said, r.reset.is_some())?;
                    if let Some(b) = &r.broken {
                        writeln!(f, "    ! {b}")?;
                    }
                }
                line(f, self.add_selected, "+ add a swap".to_owned(), false)?;
            }
        }
        if let Some(p) = &self.picker {
            writeln!(f, "list: {} (search: {:?})", p.title, p.search)?;
            p.list.outline(f, "   ")?;
        }
        Ok(())
    }
}
