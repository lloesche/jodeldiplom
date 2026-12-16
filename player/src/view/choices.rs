//! A list opened under the value it chooses, its entries each taking a
//! click: the output devices, the karaoke game's themes and the data
//! folder's folders on the settings, the microphones on the Karaoke tab
//! and the Mixer tab, a role's sound on the Themes tab, the song's
//! versions in Edit Mode. The window draws it (`gui::widgets::choices`).

use std::fmt;

use crate::core::State;
use crate::theme::{Theme, THEMES};

/// How an entry of a list is marked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// The one chosen (a device, a microphone, a theme, the version shown).
    Chosen,
    /// Another to choose.
    Other,
    /// Make the data folder in the folder shown.
    Here,
    /// Up a folder.
    Up,
    /// A folder to open.
    Folder,
}

impl Mark {
    /// The mark as the outlines write it.
    pub fn symbol(self) -> &'static str {
        match self {
            Mark::Chosen => "●",
            Mark::Other => "○",
            Mark::Here => "✓",
            Mark::Up => "↑",
            Mark::Folder => "▸",
        }
    }
}

/// An entry of a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Its place in the whole list (what a click chooses).
    pub index: usize,
    /// Its mark.
    pub mark: Mark,
    /// Its name.
    pub name: String,
    /// What it takes, in a few words (a device's formats).
    pub detail: String,
    /// The one the keys are on.
    pub selected: bool,
}

/// A list under the value it chooses: the entries shown and what shows
/// while it is listed or empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct List {
    /// The entries shown.
    pub entries: Vec<Entry>,
    /// Still listing, or nothing found.
    pub note: Option<String>,
}

/// The microphones' list, where it is open and shows: the one in use (or
/// the settings name) marked, the one the keys are on selected.
pub fn mics(state: &State) -> Option<List> {
    let open = state
        .karaoke
        .mic_list
        .as_ref()
        .filter(|l| state.showing(l.on))?;
    let Some(mics) = &open.mics else {
        return Some(List {
            entries: Vec::new(),
            note: Some("listing microphones…".to_owned()),
        });
    };
    if mics.is_empty() {
        return Some(List {
            entries: Vec::new(),
            note: Some("no microphones found".to_owned()),
        });
    }
    let current = crate::core::mics::current(state);
    let entries = mics
        .iter()
        .enumerate()
        .map(|(index, mic)| {
            let chosen = current == Some(mic.id.as_str());
            Entry {
                index,
                mark: if chosen { Mark::Chosen } else { Mark::Other },
                name: mic.name.clone(),
                detail: String::new(),
                selected: index == open.cursor,
            }
        })
        .collect();
    Some(List {
        entries,
        note: None,
    })
}

/// Edit Mode's versions of its song, where their list is open: the draft,
/// then each automatic take (while they are read, said), the one shown
/// marked, the one the keys are on selected.
pub fn versions(state: &State) -> Option<List> {
    use crate::core::karaoke::edit::edit_mode;
    use crate::core::karaoke::TakeName;
    let e = edit_mode(state)?;
    let cursor = e.list()?;
    let names = std::iter::once("Draft".to_owned())
        .chain(e.takes().iter().map(|l| TakeName::of(l).label()));
    let shown = e.showing().entry();
    let entries = names
        .enumerate()
        .map(|(index, name)| Entry {
            index,
            mark: if index == shown {
                Mark::Chosen
            } else {
                Mark::Other
            },
            name,
            detail: String::new(),
            selected: index == cursor,
        })
        .collect();
    let note = e.reading().then(|| "reading the song's takes…".to_owned());
    Some(List { entries, note })
}

/// The karaoke game's themes, each by its title and what it is, `chosen`
/// marked and the one at `cursor` selected.
pub fn themes(chosen: &Theme, cursor: usize) -> List {
    let entries = (THEMES.iter().enumerate())
        .map(|(index, t)| Entry {
            index,
            mark: if *t == chosen {
                Mark::Chosen
            } else {
                Mark::Other
            },
            name: t.title.to_owned(),
            detail: t.about.to_owned(),
            selected: index == cursor,
        })
        .collect();
    List {
        entries,
        note: None,
    }
}

impl List {
    /// The list as the outlines write it, a line an entry (then the
    /// note), each set in by `indent`.
    pub fn outline(&self, f: &mut fmt::Formatter, indent: &str) -> fmt::Result {
        for e in &self.entries {
            let selected = if e.selected { " selected" } else { "" };
            write!(
                f,
                "{indent}  [entry{selected}] {} {}",
                e.mark.symbol(),
                e.name
            )?;
            if !e.detail.is_empty() {
                write!(f, "  {}", e.detail)?;
            }
            writeln!(f)?;
        }
        if let Some(note) = &self.note {
            writeln!(f, "{indent}  [note] {note}")?;
        }
        Ok(())
    }
}

/// The list as the outlines write it, not set in.
impl fmt::Display for List {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.outline(f, "")
    }
}
