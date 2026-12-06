//! A library tab's header: what it does to the item selected (the Synth
//! tab's instruments, the Sequencer tab's jingles), the same seven actions
//! ([`Ask`]: New, Save, Save as, As built, Discard edits, Rename, Delete) and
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
//!   shown); a removal (Delete, As built) is asked to be confirmed. Save
//!   asks first only where the tab says saving reaches other items too
//!   ([`Desk::save_ask`]: the Synth tab's copied sounds), with two answers
//!   and Cancel ([`confirm`], [`confirm_other`]).
//! - Each job goes to the library's writer
//!   ([`crate::store::library::LibraryStore`], in the order asked); the item
//!   a job names (a new one, a copy, a rename) is selected and shown once
//!   the writer says it is written ([`answered`]); the edits a copy takes
//!   are dropped as it is asked, a step of the tab's history.

use super::book::Loss;
use super::keymap::Op;
use super::{Effect, State};
use crate::library::{Entry, Item, Origin, Shelf};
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
    Discard,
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
        Ask::Discard,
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
            Ask::Discard => "Discard edits",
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
            Ask::Save | Ask::SaveAs | Ask::Discard => "Save",
        }
    }

    /// What the prompt asks of the item `name` (one of what a library
    /// holds, `what`: "instrument", "jingle"): before the name written, or the
    /// whole question of a confirmation (As built: what it takes, `loss`).
    pub fn question(self, what: &str, name: &str, loss: Loss) -> String {
        match self {
            Ask::New => format!("A new {what} named"),
            Ask::SaveAs => format!("Save {name} as"),
            Ask::Rename => format!("Rename {name} to"),
            Ask::Delete => format!("Delete {name}? It cannot be undone."),
            Ask::AsBuilt => {
                let goes = match (loss.saved, loss.unsaved) {
                    (true, true) => "Your saved changes to it and your unsaved edits go.",
                    (true, false) => "Your saved changes to it go.",
                    (false, _) => "Your unsaved edits go.",
                };
                format!("Set {name} back as built? {goes}")
            }
            Ask::Save | Ask::Discard => String::new(),
        }
    }

    /// Whether it asks a name.
    pub fn names(self) -> bool {
        matches!(self, Ask::New | Ask::SaveAs | Ask::Rename)
    }

    /// Whether it asks first (a name, or a confirmation).
    pub fn prompts(self) -> bool {
        !matches!(self, Ask::Save | Ask::Discard)
    }

    /// Whether it writes the library.
    fn writes(self) -> bool {
        self != Ask::Discard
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
    /// What Save asks, as it was when Save was pressed ([`Desk::save_ask`];
    /// the answer plans the save afresh).
    pub save: Option<SaveAsk>,
}

/// What Save asks first where saving reaches other items too
/// ([`Desk::save_ask`]): the question, and its two answers' words (each
/// saves; the first takes the edit to the others, the other does not).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveAsk {
    /// The whole question.
    pub question: String,
    /// The first answer (`enter`): the others updated too.
    pub answer: &'static str,
    /// The other answer (`shift+enter`): this one saved alone.
    pub other: &'static str,
}

/// How a Save was answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveAnswer {
    /// Nothing was asked: it reaches no other item.
    Unasked,
    /// The first answer: the other items it reaches updated too.
    Update,
    /// The other answer: it saved alone.
    Alone,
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

/// A header's own: its prompt, the item waited for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Header {
    /// The name being written for a new item, a copy or a rename, or a
    /// removal asked to be confirmed.
    pub prompt: Option<Prompt>,
    /// The item selected that is asked written and whose answer from the
    /// library's writer has not come yet (shown once it is written).
    pub waiting: Option<String>,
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
    /// The library as last read: its list, the names it checks.
    fn shelf(state: &State) -> &Shelf<Self::Item>;
    /// The item named selected (none: the first listed; one the library
    /// does not have yet may be waited for: [`selected`]).
    fn named(state: &State) -> Option<&str>;
    /// The item `name` selected (another than the one named: the tab's
    /// editor on it anew).
    fn select(state: &mut State, name: &str);
    /// The tab's search of its list.
    fn search(state: &State) -> Option<&Search>;
    /// The same, to change.
    fn search_mut(state: &mut State) -> &mut Option<Search>;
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
    /// for it), its edits dropped at once (they go with the copy; a step of
    /// the history, so a copy that fails to be written loses nothing).
    fn save_as(state: &mut State, from: &str, name: &str, fx: &mut Vec<Effect>);
    /// What setting the item `name` back as built takes away (nothing:
    /// As built does nothing to it).
    fn loss(state: &State, name: &str) -> Loss;
    /// The built-in item `name` set back as built (the user's file of it
    /// gone, and its edits).
    fn as_built(state: &mut State, name: &str, fx: &mut Vec<Effect>);
    /// The item `name`'s edits saved (`keep`: written) or dropped (nothing
    /// written); whether it had any.
    fn edits(state: &mut State, name: &str, keep: bool, fx: &mut Vec<Effect>);
    /// The item `name` waited for is written and still selected.
    fn shown(_state: &mut State, _name: &str) {}
    /// What Save asks first of the item `name`, where saving it reaches
    /// other items too (none: it is saved at once).
    fn save_ask(_state: &State, _name: &str) -> Option<SaveAsk> {
        None
    }
    /// The item `name`'s edits saved as [`Desk::save_ask`] asked, answered
    /// `answer`: the other items it reaches updated too, or left as they
    /// are.
    fn save_answered(state: &mut State, name: &str, _answer: SaveAnswer, fx: &mut Vec<Effect>) {
        Self::edits(state, name, true, fx);
    }
}

/// The items `page up` and `page down` step over.
const PAGE: isize = 10;

/// The items `D`'s tab lists: the library's, those whose names hold the
/// search (case aside).
pub(crate) fn listed<D: Desk>(state: &State) -> impl Iterator<Item = &Entry> + '_ {
    let search = D::search(state);
    (D::shelf(state).entries().iter()).filter(move |e| Search::finds(search, &e.name))
}

/// The item selected on `D`'s tab: the one named, else (none named, or
/// one the library does not have and none waited for) the first listed;
/// none while the one named is waited for.
pub(crate) fn selected<D: Desk>(state: &State) -> Option<&Entry> {
    let shelf = D::shelf(state);
    let first = || {
        listed::<D>(state)
            .next()
            .or_else(|| shelf.entries().first())
    };
    match D::named(state) {
        Some(name) => match shelf.entry(name) {
            Some(e) => Some(e),
            None if waiting_for::<D>(state, name) => None,
            None => first(),
        },
        None => first(),
    }
}

/// The name of the item selected on `D`'s tab ([`selected`]).
pub(crate) fn selected_name<D: Desk>(state: &State) -> Option<&str> {
    selected::<D>(state).map(|e| e.name.as_str())
}

/// Where the item `name` comes from, if `D`'s library has it.
fn origin<D: Desk>(state: &State, name: &str) -> Option<Origin> {
    D::shelf(state).entry(name).map(|e| e.origin)
}

/// The item named on `D`'s tab is one the library no longer has (and none
/// waited for), or none is named: the one [`selected`] then is selected.
pub(crate) fn settle<D: Desk>(state: &mut State) {
    let gone = D::named(state)
        .is_none_or(|n| D::shelf(state).entry(n).is_none() && !waiting_for::<D>(state, n));
    if gone {
        if let Some(name) = selected_name::<D>(state).map(str::to_owned) {
            D::select(state, &name);
        }
    }
}

/// The item `by` places on from the selected one in `D`'s list (from
/// before the first, none of it selected), within it.
fn step<D: Desk>(state: &mut State, by: isize) {
    let list: Vec<&str> = listed::<D>(state).map(|e| e.name.as_str()).collect();
    let Some(last) = list.len().checked_sub(1) else {
        return;
    };
    let at = selected_name::<D>(state).and_then(|s| list.iter().position(|n| *n == s));
    let to = match at {
        Some(k) => (k as isize).saturating_add(by).clamp(0, last as isize) as usize,
        None if by < 0 => 0,
        None => (by.saturating_sub(1)).clamp(0, last as isize) as usize,
    };
    let to = list[to].to_owned();
    D::select(state, &to);
}

/// The selection on an item the search finds: the one selected if it is
/// among them, else the first.
fn follow_search<D: Desk>(state: &mut State) {
    let chosen = selected_name::<D>(state).map(str::to_owned);
    if listed::<D>(state).any(|e| Some(&e.name) == chosen.as_ref()) {
        return;
    }
    let first = listed::<D>(state).next().map(|e| e.name.clone());
    if let Some(first) = first {
        D::select(state, &first);
    }
}

/// A key on `D`'s list: `↑` `↓` (a page, the first, the last) the items,
/// `/` the search typed, `esc` the search cleared (one held); whether it
/// was the list's.
pub(crate) fn list_key<D: Desk>(state: &mut State, op: Op) -> bool {
    match op {
        Op::Up => step::<D>(state, -1),
        Op::Down => step::<D>(state, 1),
        Op::PageUp => step::<D>(state, -PAGE),
        Op::PageDown => step::<D>(state, PAGE),
        Op::Top => step::<D>(state, isize::MIN),
        Op::Bottom => step::<D>(state, isize::MAX),
        Op::Filter => Search::begin(D::search_mut(state)),
        Op::Back if D::search(state).is_some() => *D::search_mut(state) = None,
        _ => return false,
    }
    true
}

/// Whether `D`'s search is being typed (the keys type it).
pub(crate) fn searching<D: Desk>(state: &State) -> bool {
    matches!(D::search(state), Some(Search::Typing(_)))
}

/// A key while `D`'s search is typed ([`Search::key`]), the selection
/// following what it finds; whether it was the search's.
pub(crate) fn search_key<D: Desk>(state: &mut State, op: Op) -> bool {
    let took = Search::key(D::search_mut(state), op);
    follow_search::<D>(state);
    took
}

/// `c` typed into `D`'s search, the selection following what it finds.
pub(crate) fn search_typed<D: Desk>(state: &mut State, c: char) {
    if let Some(Search::Typing(text)) = D::search_mut(state) {
        text.push(c);
    }
    follow_search::<D>(state);
}

/// The action a key's operation asks on `D`'s tab (not the removal key's,
/// which depends on the item: [`ask_removal`]).
pub(crate) fn of_op<D: Desk>(op: Op) -> Option<Ask> {
    let removal = D::op(Ask::Delete);
    (Ask::ALL.into_iter()).find(|a| D::op(*a) == op && op != removal)
}

/// Whether `ask` does anything to the item selected on `D`'s tab, and may
/// be done now: the text its prompt starts with (none for one that asks
/// nothing first: Save, Discard edits), or why not. The header's fading and
/// every refusal come from here.
pub(crate) fn check<D: Desk>(state: &State, ask: Ask) -> Result<Option<String>, Refusal> {
    let text = D::check(state, selected_name::<D>(state), ask).map_err(Refusal::Nothing)?;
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
/// it is still the one selected then). Every job is answered (with no
/// writer, by the app with its failure), so the wait always ends.
pub(crate) fn wait<D: Desk>(state: &mut State, name: &str) {
    D::select(state, name);
    D::header_mut(state).waiting = Some(name.to_owned());
}

/// Whether the item `name` is waited for on `D`'s tab.
pub(crate) fn waiting_for<D: Desk>(state: &State, name: &str) -> bool {
    D::header(state).waiting.as_deref() == Some(name)
}

/// A header's action on the item selected: done, its prompt opened where
/// it asks first, or refused with why.
pub(crate) fn ask<D: Desk>(state: &mut State, ask: Ask, fx: &mut Vec<Effect>) {
    let selected = selected_name::<D>(state).map(str::to_owned);
    match check::<D>(state, ask) {
        Ok(Some(text)) => {
            D::header_mut(state).prompt = Some(Prompt {
                ask,
                item: selected.unwrap_or_default(),
                text,
                save: None,
            });
        }
        Ok(None) => {
            let Some(name) = selected else {
                return;
            };
            let save = (ask == Ask::Save)
                .then(|| D::save_ask(state, &name))
                .flatten();
            if save.is_some() {
                D::header_mut(state).prompt = Some(Prompt {
                    ask,
                    item: name,
                    text: String::new(),
                    save,
                });
                return;
            }
            D::edits(state, &name, ask == Ask::Save, fx);
        }
        Err(Refusal::Nothing(why)) => state.info(why),
        Err(Refusal::ReadOnly) => read_only(state, ask),
    }
}

/// The removal key: the user's own item deleted, a built-in one set back
/// as built; each asked to be confirmed.
pub(crate) fn ask_removal<D: Desk>(state: &mut State, fx: &mut Vec<Effect>) {
    let own = selected::<D>(state).map(|e| e.origin) == Some(Origin::Own);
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
    let there = origin::<D>(state, &p.item).is_some();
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
            wait::<D>(state, &p.text);
            state.info(format!("{} renamed {}", p.item, p.text));
        }
        Ask::Delete => delete::<D>(state, &p.item, fx),
        Ask::AsBuilt => D::as_built(state, &p.item, fx),
        Ask::Save => D::save_answered(state, &p.item, SaveAnswer::Update, fx),
        Ask::Discard => {}
    }
}

/// The prompt's other answer, where it has one (Save's, asked first: the
/// item saved alone, the others it reaches left as they are); the item
/// gone meanwhile, it closes.
pub(crate) fn confirm_other<D: Desk>(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(p) = D::header(state).prompt.clone() else {
        return;
    };
    if p.ask != Ask::Save {
        return;
    }
    D::header_mut(state).prompt = None;
    if origin::<D>(state, &p.item).is_none() {
        state.info(format!("{} is no longer in the library", p.item));
        return;
    }
    D::save_answered(state, &p.item, SaveAnswer::Alone, fx);
}

/// The user's own item `name` deleted, the next one listed selected.
fn delete<D: Desk>(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let list: Vec<String> = listed::<D>(state).map(|e| e.name.clone()).collect();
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

/// A key while the prompt is open: `enter` does it (`shift+enter` its
/// other answer, where it has one), `backspace` takes a character of the
/// name back, `esc` closes it; whether it was the prompt's.
pub(crate) fn key<D: Desk>(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    match op {
        Op::Accept => confirm::<D>(state, fx),
        Op::AcceptOther => confirm_other::<D>(state, fx),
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
/// where it writes the item waited for, the wait over: shown if it was
/// written and is still the one selected, else said (its failure said
/// here, once: [`failure`]). Whether it said the job's failure.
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
    if header.waiting.as_ref() != Some(&target) {
        return false;
    }
    header.waiting = None;
    match &a.done {
        Ok(()) => {
            if selected_name::<D>(state) == Some(target.as_str()) {
                D::shown(state, &target);
            }
            false
        }
        Err(why) => {
            state.error(format!(
                "{target} is not selected: {}",
                failure(&a.job, why)
            ));
            true
        }
    }
}

/// The library's job `job` failed, `why`, as said: a copy's with how to
/// get back the edits it took (dropped as it was asked), on its tab.
pub(crate) fn failure(job: &LibraryJob, why: &str) -> String {
    let tab = match job {
        LibraryJob::Instrument(ItemJob::SaveAs { .. }) => "Synth",
        LibraryJob::Jingle(ItemJob::SaveAs { .. }) => "Sequencer",
        _ => return why.to_owned(),
    };
    format!("{why}; ctrl+z on the {tab} tab brings back the edits it took")
}
