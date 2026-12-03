//! A library tab's header: what it does to the item selected (the Synth
//! tab's instruments, the Sequencer tab's jingles), the same seven actions
//! ([`Ask`]: New, Save, Save as, As built, Undo edits, Rename, Delete) and
//! the same flow for both. Each tab says what its library is ([`Desk`]:
//! its item selected, what each action does to it, and how it is written);
//! the rest is here, once:
//!
//! - Whether an action does anything to the item selected is one check
//!   ([`check`]): what the header fades by and what refuses it. While the
//!   library is not written this session ([`State::library_read_only`])
//!   every action that writes is refused up front, with a notice.
//! - A name is asked first ([`Prompt`]), checked as it is written exactly
//!   as the library checks it ([`Desk::problem`]: why it cannot be one is
//!   shown); a removal (Delete, As built) is asked to be confirmed.
//! - Each job goes to the library's writer
//!   ([`crate::store::library::LibraryStore`], in the order asked); the item
//!   a job names (a new one, a copy, a rename) is selected and shown once
//!   the writer says it is written, the edits a copy took dropped then
//!   ([`answered`]).

use super::keymap::Op;
use super::{Effect, State};
use crate::library::{Item, Origin};
use crate::store::library::{Answered, ItemJob, LibraryJob};

/// A header's action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ask {
    /// A new item (its name asked).
    New,
    /// The item's edits saved.
    Save,
    /// The item saved under a new name (asked).
    SaveAs,
    /// The built-in item set back as built (confirmed first).
    AsBuilt,
    /// The item's edits not saved dropped.
    Undo,
    /// The user's own item renamed (its new name asked).
    Rename,
    /// The user's own item deleted (confirmed first).
    Delete,
}

impl Ask {
    /// Every action, in the header's order.
    pub const ALL: [Ask; 7] = [
        Ask::New,
        Ask::Save,
        Ask::SaveAs,
        Ask::AsBuilt,
        Ask::Undo,
        Ask::Rename,
        Ask::Delete,
    ];

    /// What it is said as on its button.
    pub fn title(self) -> &'static str {
        match self {
            Ask::New => "New",
            Ask::Save => "Save",
            Ask::SaveAs => "Save as…",
            Ask::AsBuilt => "As built",
            Ask::Undo => "Undo edits",
            Ask::Rename => "Rename",
            Ask::Delete => "Delete",
        }
    }

    /// The prompt's answer, on its button.
    pub fn answer(self) -> &'static str {
        match self {
            Ask::New => "Make it",
            Ask::Rename => "Rename",
            Ask::Delete => "Delete",
            Ask::AsBuilt => "Set back",
            Ask::Save | Ask::SaveAs | Ask::Undo => "Save",
        }
    }

    /// What the prompt asks of the item `name` (one of what a library
    /// holds, `what`: "sound", "jingle"): before the name written, or the
    /// whole question of a confirmation.
    pub fn question(self, what: &str, name: &str) -> String {
        match self {
            Ask::New => format!("A new {what} named"),
            Ask::SaveAs => format!("Save {name} as"),
            Ask::Rename => format!("Rename {name} to"),
            Ask::Delete => format!("Delete {name}? It cannot be undone."),
            Ask::AsBuilt => format!("Set {name} back as built? Your saved changes to it go."),
            Ask::Save | Ask::Undo => String::new(),
        }
    }

    /// Whether it asks a name.
    pub fn names(self) -> bool {
        matches!(self, Ask::New | Ask::SaveAs | Ask::Rename)
    }

    /// Whether it asks first (a name, or a confirmation).
    pub fn prompts(self) -> bool {
        !matches!(self, Ask::Save | Ask::Undo)
    }

    /// Whether it writes the library.
    fn writes(self) -> bool {
        self != Ask::Undo
    }
}

/// A header's action asking first: a name written, or a removal
/// confirmed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    /// What it asks.
    pub ask: Ask,
    /// The item it acts on (New: the one selected then).
    pub item: String,
    /// The name as written so far.
    pub text: String,
}

/// The edits an item asked written took (Save as): dropped once the
/// library's writer says it is written, whatever is selected then.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Drop {
    /// The item written.
    pub name: String,
    /// The items whose edits went into it.
    pub took: Vec<String>,
}

/// Why an action is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// It does nothing to this item: why (the header fades it).
    Nothing(String),
    /// The library is not written this session.
    ReadOnly,
}

/// What a tab's header can do to the item selected now: each action that
/// does something to it, in [`Ask::ALL`]'s order (one refused only while
/// the library is not written is not faded: pressed, it says why).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Can([bool; Ask::ALL.len()]);

impl Can {
    /// Whether `ask` does something.
    pub fn does(self, ask: Ask) -> bool {
        self.0[ask as usize]
    }
}

/// A header's own: its prompt, the item waited for, the edits to drop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Header {
    /// The name being written for a new item, a copy or a rename, or a
    /// removal asked to be confirmed.
    pub prompt: Option<Prompt>,
    /// The item selected that is asked written and whose answer from the
    /// library's writer has not come yet (shown once it is written).
    pub waiting: Option<String>,
    /// The edits Save as took, dropped as the writer says each copy is
    /// written.
    pub drops: Vec<Drop>,
}

/// A library tab's search of its list by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Search {
    /// Being typed: the keys type it.
    Typing(String),
    /// Typed: the list stays searched, the keys are the tab's.
    Held(String),
}

impl Search {
    /// What is typed.
    pub fn text(&self) -> &str {
        match self {
            Search::Typing(s) | Search::Held(s) => s,
        }
    }

    /// Whether `name` is listed by `search` (none, or nothing typed: every
    /// name), case aside.
    pub fn finds(search: Option<&Search>, name: &str) -> bool {
        search
            .map(|s| s.text().to_lowercase())
            .filter(|f| !f.is_empty())
            .is_none_or(|f| name.to_lowercase().contains(&f))
    }

    /// A key while it is typed: `backspace` takes a character back, `enter`
    /// keeps it (nothing typed: none), `esc` clears it; whether it was its.
    pub fn key(search: &mut Option<Search>, op: Op) -> bool {
        match op {
            Op::Erase => {
                if let Some(Search::Typing(text)) = search {
                    text.pop();
                }
            }
            Op::Accept | Op::Back => {
                let kept = match search.take() {
                    Some(Search::Typing(text)) if op == Op::Accept => Some(text),
                    _ => None,
                };
                *search = kept.filter(|t| !t.is_empty()).map(Search::Held);
            }
            _ => return false,
        }
        true
    }

    /// The search typed again from where it was (a click on its field, `/`).
    pub fn begin(search: &mut Option<Search>) {
        let text = search
            .take()
            .map_or_else(String::new, |s| s.text().to_owned());
        *search = Some(Search::Typing(text));
    }

    /// No longer typed (the tab left): kept if anything was typed.
    pub fn settle(search: &mut Option<Search>) {
        if let Some(Search::Typing(text)) = search.take() {
            *search = (!text.is_empty()).then_some(Search::Held(text));
        }
    }
}

/// A library tab: its library, its item selected and what each of the
/// header's actions does to it there.
pub(crate) trait Desk {
    /// What the library holds.
    type Item: Item;

    /// The tab's header.
    fn header(state: &State) -> &Header;
    /// The same, to change.
    fn header_mut(state: &mut State) -> &mut Header;
    /// The item selected, if any.
    fn selected(state: &State) -> Option<&str>;
    /// Where the item `name` comes from, if the library has it.
    fn origin(state: &State, name: &str) -> Option<Origin>;
    /// The item `name` selected.
    fn select(state: &mut State, name: &str);
    /// The items listed, in order (the next one is selected after a
    /// deletion).
    fn listed(state: &State) -> Vec<String>;
    /// The key's operation that asks `ask` (the removal key's for both
    /// Delete and As built).
    fn op(ask: Ask) -> Op;
    /// `job` as one of the library's writer's.
    fn job(job: ItemJob<Self::Item>) -> LibraryJob;
    /// The job of this library `job` is, if it is one.
    fn of_job(job: &LibraryJob) -> Option<&ItemJob<Self::Item>>;
    /// Whether `ask` does anything to the item `name` (none: none
    /// selected): the text its prompt starts with, or why not. The
    /// library's being written is [`check`]'s.
    fn check(state: &State, name: Option<&str>, ask: Ask) -> Result<String, String>;
    /// Why the prompt cannot be done as it is written, exactly as the
    /// library would refuse it; none: it can.
    fn problem(state: &State, prompt: &Prompt) -> Option<String>;
    /// A new item `name` asked written ([`wait`] for it).
    fn make(state: &mut State, name: &str, fx: &mut Vec<Effect>);
    /// The item `from` as it is now saved as the user's own `name` ([`wait`]
    /// for it, its edits dropped once written).
    fn save_as(state: &mut State, from: &str, name: &str, fx: &mut Vec<Effect>);
    /// The built-in item `name` set back as built (the user's file of it
    /// gone, and its edits).
    fn as_built(state: &mut State, name: &str, fx: &mut Vec<Effect>);
    /// The item `name`'s edits saved (`keep`: written) or dropped (nothing
    /// written); whether it had any.
    fn edits(state: &mut State, name: &str, keep: bool, fx: &mut Vec<Effect>);
    /// The edits of the items `names` dropped (a copy of them written).
    fn drop_edits(state: &mut State, names: &[String]);
    /// The item `name` waited for is written and still selected.
    fn shown(_state: &mut State, _name: &str) {}
}

/// The action a key's operation asks on `D`'s tab (not the removal key's,
/// which depends on the item: [`ask_removal`]).
pub(crate) fn of_op<D: Desk>(op: Op) -> Option<Ask> {
    let removal = D::op(Ask::Delete);
    (Ask::ALL.into_iter()).find(|a| D::op(*a) == op && op != removal)
}

/// Whether `ask` does anything to the item selected on `D`'s tab, and may
/// be done now: the text its prompt starts with (none for one that asks
/// nothing first: Save, Undo edits), or why not. The header's fading and
/// every refusal come from here.
pub(crate) fn check<D: Desk>(state: &State, ask: Ask) -> Result<Option<String>, Refusal> {
    let text = D::check(state, D::selected(state), ask).map_err(Refusal::Nothing)?;
    if ask.writes() && state.library_read_only {
        return Err(Refusal::ReadOnly);
    }
    Ok(ask.prompts().then_some(text))
}

/// What `D`'s header can do now.
pub(crate) fn can<D: Desk>(state: &State) -> Can {
    Can(Ask::ALL.map(|a| !matches!(check::<D>(state, a), Err(Refusal::Nothing(_)))))
}

/// The notice for `ask` refused as the library is not written.
fn read_only(state: &mut State, ask: Ask) {
    state.error(format!(
        "{}: your saved instruments and jingles are not all in their new place \
         yet, so the library is not written this session",
        ask.title().trim_end_matches('…')
    ));
}

/// `job` asked of the library's writer.
pub(crate) fn send<D: Desk>(job: ItemJob<D::Item>, fx: &mut Vec<Effect>) {
    fx.push(Effect::Library(Box::new(D::job(job))));
}

/// The item `name` selected, shown once the writer says it is written (if
/// it is still the one selected then), and the edits of `took` dropped
/// then (whatever is selected). Every job is answered (with no writer, by
/// the app with its failure), so the wait always ends.
pub(crate) fn wait<D: Desk>(state: &mut State, name: &str, took: Vec<String>) {
    D::select(state, name);
    let header = D::header_mut(state);
    header.waiting = Some(name.to_owned());
    if !took.is_empty() {
        header.drops.push(Drop {
            name: name.to_owned(),
            took,
        });
    }
}

/// Whether the item `name` is waited for on `D`'s tab.
pub(crate) fn waiting_for<D: Desk>(state: &State, name: &str) -> bool {
    D::header(state).waiting.as_deref() == Some(name)
}

/// A header's action on the item selected: done, its prompt opened where
/// it asks first, or refused with why.
pub(crate) fn ask<D: Desk>(state: &mut State, ask: Ask, fx: &mut Vec<Effect>) {
    let selected = D::selected(state).map(str::to_owned);
    match check::<D>(state, ask) {
        Ok(Some(text)) => {
            D::header_mut(state).prompt = Some(Prompt {
                ask,
                item: selected.unwrap_or_default(),
                text,
            });
        }
        Ok(None) => {
            if let Some(name) = selected {
                D::edits(state, &name, ask == Ask::Save, fx);
            }
        }
        Err(Refusal::Nothing(why)) => state.info(why),
        Err(Refusal::ReadOnly) => read_only(state, ask),
    }
}

/// The removal key: the user's own item deleted, a built-in one set back
/// as built; each asked to be confirmed.
pub(crate) fn ask_removal<D: Desk>(state: &mut State, fx: &mut Vec<Effect>) {
    let own = D::selected(state).and_then(|n| D::origin(state, n)) == Some(Origin::Own);
    ask::<D>(state, if own { Ask::Delete } else { Ask::AsBuilt }, fx);
}

/// What a key's operation does on `D`'s header, if it is one of its
/// actions'; whether it was.
pub(crate) fn key_op<D: Desk>(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if op == D::op(Ask::Delete) {
        ask_removal::<D>(state, fx);
        return true;
    }
    match of_op::<D>(op) {
        Some(a) => {
            ask::<D>(state, a, fx);
            true
        }
        None => false,
    }
}

/// The prompt's answer: done as it asks, if it can be (else it stays open,
/// and why it cannot is said; the item gone meanwhile, it closes).
pub(crate) fn confirm<D: Desk>(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(p) = D::header(state).prompt.clone() else {
        return;
    };
    let there = D::origin(state, &p.item).is_some();
    if !there && p.ask != Ask::New {
        D::header_mut(state).prompt = None;
        state.info(format!("{} is no longer in the library", p.item));
        return;
    }
    if let Some(why) = D::problem(state, &p) {
        state.error(format!("{}: {why}", p.ask.title().trim_end_matches('…')));
        return;
    }
    D::header_mut(state).prompt = None;
    match p.ask {
        Ask::New => D::make(state, &p.text, fx),
        Ask::SaveAs => D::save_as(state, &p.item, &p.text, fx),
        Ask::Rename => {
            let job = ItemJob::Rename {
                from: p.item.clone(),
                to: p.text.clone(),
            };
            send::<D>(job, fx);
            wait::<D>(state, &p.text, Vec::new());
            state.info(format!("{} renamed {}", p.item, p.text));
        }
        Ask::Delete => delete::<D>(state, &p.item, fx),
        Ask::AsBuilt => D::as_built(state, &p.item, fx),
        Ask::Save | Ask::Undo => {}
    }
}

/// The user's own item `name` deleted, the next one listed selected.
fn delete<D: Desk>(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let list = D::listed(state);
    let next = (list.iter().position(|n| n == name))
        .and_then(|k| {
            list.get(k + 1)
                .or(k.checked_sub(1).and_then(|k| list.get(k)))
        })
        .cloned();
    send::<D>(
        ItemJob::Delete {
            name: name.to_owned(),
        },
        fx,
    );
    if let Some(next) = next {
        D::select(state, &next);
    }
    state.info(format!("{name} deleted"));
}

/// Whether a name is being written, or a removal confirmed, on `D`'s tab
/// (the keys are the prompt's).
pub(crate) fn writing<D: Desk>(state: &State) -> bool {
    D::header(state).prompt.is_some()
}

/// `c` typed into the prompt's name (a confirmation takes none).
pub(crate) fn typed<D: Desk>(state: &mut State, c: char) {
    if let Some(p) = D::header_mut(state).prompt.as_mut() {
        if p.ask.names() {
            p.text.push(c);
        }
    }
}

/// A key while the prompt is open: `enter` does it, `backspace` takes a
/// character of the name back, `esc` closes it; whether it was the
/// prompt's.
pub(crate) fn key<D: Desk>(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    match op {
        Op::Accept => confirm::<D>(state, fx),
        Op::Erase => {
            if let Some(p) = D::header_mut(state).prompt.as_mut() {
                p.text.pop();
            }
        }
        Op::Back => D::header_mut(state).prompt = None,
        _ => return false,
    }
    true
}

/// The library's writer answered a job (the library read again with it):
/// where it writes an item of `D`'s whose Save as took edits, those dropped
/// if it was written (whatever is selected now); where it writes the item
/// waited for, the wait over: shown if it was written and is still the one
/// selected, else said (its failure said here, once). Whether it said the
/// job's failure.
pub(crate) fn answered<D: Desk>(state: &mut State, answered: Option<&Answered>) -> bool {
    let Some(a) = answered else {
        return false;
    };
    let target = match D::of_job(&a.job) {
        Some(ItemJob::SaveAs { name, .. }) => name.clone(),
        Some(ItemJob::Rename { to, .. }) => to.clone(),
        _ => return false,
    };
    let header = D::header_mut(state);
    if let Some(k) = header.drops.iter().position(|d| d.name == target) {
        let drop = header.drops.remove(k);
        if a.done.is_ok() {
            D::drop_edits(state, &drop.took);
        }
    }
    let header = D::header_mut(state);
    if header.waiting.as_ref() != Some(&target) {
        return false;
    }
    header.waiting = None;
    match &a.done {
        Ok(()) => {
            if D::selected(state) == Some(target.as_str()) {
                D::shown(state, &target);
            }
            false
        }
        Err(why) => {
            state.error(format!("{target} is not selected: {why}"));
            true
        }
    }
}
