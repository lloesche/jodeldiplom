//! The Synth tab's Save of an instrument whose sounds are linked to sounds
//! of other instruments ([`crate::instruments::links`]): what the save
//! would take to them ([`links::plan`]: one hop, each other instrument
//! written at most once) is asked first, in the header's prompt, one
//! question for all of the instrument's layers, kept as it was asked
//! ([`crate::core::header::Prompt::save`]); nothing reached, it is saved
//! at once.
//!
//! - **Its sounds have copies elsewhere** that this save changes: update
//!   them too, or leave them as they are.
//! - **A copied sound of it** whose original is still there: update the
//!   original and the original's other copies, or keep the copy as this
//!   instrument's own (the link stays in its file, but syncs pass it over).
//! - Both at once: update all of them, or save it alone, its copied sounds
//!   kept as its own.
//!
//! The question names at most two instruments in a list and each name cut
//! short ([`NAMES`], [`NAME`]): at most [`LONGEST`] characters, about the
//! header's three lines (the header clips what a narrow window cannot
//! hold); what the save passed over is said in the notice after it. An
//! instrument with edits not saved yet is never written by a sync. Two of
//! its layers in one family, edited apart, withhold the update: it is
//! saved alone, and the notice says why.
//! Every save is one change of the library, every file of it or none
//! ([`ItemJob::Save`]); a built-in instrument it reaches is written as the
//! user's file over it, as its own Save would.

use super::InstrumentLibrary;
use crate::core::header::{self, SaveAnswer, SaveAsk};
use crate::core::{Effect, State};
use crate::instruments::links::{self, Plan, Role};
use crate::store::library::ItemJob;

/// The most instruments a list of the question names; the rest counted.
pub(super) const NAMES: usize = 2;

/// The most characters of a name the question says; a longer one cut
/// short with an ellipsis.
pub(super) const NAME: usize = 16;

/// The most characters a question has: three lines of about a hundred at
/// the header's size beside its buttons.
pub(super) const LONGEST: usize = 300;

/// What saving the instrument `name` as it is now would take to the
/// others (none: the book has no such instrument).
fn plan(state: &State, name: &str) -> Option<Plan> {
    let book = &state.instruments;
    let value = book.get(name)?;
    Some(links::plan(name, value, book.stored(name), &book.shelved()))
}

/// `name` as the question says it: cut short past [`NAME`] characters.
fn short(name: &str) -> String {
    match name.char_indices().nth(NAME) {
        Some((at, _)) => format!("{}…", &name[..at]),
        None => name.to_owned(),
    }
}

/// `names` said as a list: `A`, `A and B`, `A, B and C`.
fn listed<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> String {
    let names: Vec<String> = names.into_iter().map(|n| n.as_ref().to_owned()).collect();
    match names.split_last() {
        None => String::new(),
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
    }
}

/// `names` said as the question's list: at most [`NAMES`] of them, each
/// cut short, the rest counted (`A, B and 3 others`).
fn capped<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> String {
    let names: Vec<String> = names.into_iter().map(|n| short(n.as_ref())).collect();
    if names.len() <= NAMES + 1 {
        return listed(names);
    }
    let rest = names.len() - NAMES;
    format!("{} and {rest} others", names[..NAMES].join(", "))
}

/// `what` with its first letter in upper case.
fn upper(what: &str) -> String {
    let mut c = what.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

/// What Save asks first of the instrument `name`, where saving it now
/// would update other instruments (none: it is saved at once).
pub(super) fn ask(state: &State, name: &str) -> Option<SaveAsk> {
    plan(state, name)
        .filter(Plan::asks)
        .and_then(|p| question(name, &p))
}

/// The question for saving the instrument `name` as `plan` has it, and
/// its two answers' words (none: there is nothing to ask).
pub(super) fn question(name: &str, plan: &Plan) -> Option<SaveAsk> {
    let me = short(name);
    let down: Vec<&links::Reach> = plan.reaches(Role::Down).collect();
    let up: Vec<&links::Reach> = plan.reaches(Role::Up).collect();
    let down_said = (!down.is_empty()).then(|| {
        let held: std::collections::BTreeSet<&str> = (down.iter())
            .flat_map(|r| r.instruments.iter().map(String::as_str))
            .collect();
        format!("its sounds have copies in {}", capped(held))
    });
    let up_said = match up.as_slice() {
        [] => None,
        [r] => Some(format!(
            "its {} is a copy of {}'s",
            short(&r.label),
            short(&r.original)
        )),
        many => {
            let labels = capped(many.iter().map(|r| &r.label));
            let from: std::collections::BTreeSet<&str> =
                many.iter().map(|r| r.original.as_str()).collect();
            Some(match down_said {
                // Beside the copies, kept short: where from is no news.
                Some(_) => format!("its {labels} are copies"),
                None => format!("its {labels} are copies of sounds in {}", capped(from)),
            })
        }
    };
    // The choice first, what it is about after: where a narrow window clips
    // the question, it loses names, never the choice.
    let (choice, about, answer, other) = match (down_said, up_said) {
        (Some(down), None) => (
            "update its copies too, or leave them as they are?".to_owned(),
            down,
            "Update copies",
            "Only this one",
        ),
        (None, Some(up)) if up_count(plan) > 1 => (
            format!("update the originals and their other copies, or keep them as {me}'s own?"),
            up,
            "Update originals",
            "Keep as own",
        ),
        (None, Some(up)) => (
            format!("update the original and its other copies, or keep it as {me}'s own?"),
            up,
            "Update original",
            "Keep as own",
        ),
        (Some(down), Some(up)) => (
            "update all of them, or save it alone, its copied sounds kept as its own?".to_owned(),
            format!("{down}, and {up}"),
            "Update all",
            "Only this one",
        ),
        (None, None) => return None,
    };
    let question = format!("Save {me}: {choice} {}.", upper(&about));
    debug_assert!(question.chars().count() <= LONGEST, "{question}");
    Some(SaveAsk {
        question,
        answer,
        other,
    })
}

/// How many of the saved layers reach up.
fn up_count(plan: &Plan) -> usize {
    plan.reaches(Role::Up).count()
}

/// The instrument `name`'s edits saved as `answer` says: alone (nothing
/// asked; or declined, its copied sounds that reach up kept as its own),
/// or with the other instruments the save reaches updated, all in one
/// change. Where two of its layers in one family were edited apart, it is
/// saved alone (nothing was asked: the family cannot take both), and why
/// is said. What was done said, and what was passed over.
pub(super) fn save(state: &mut State, name: &str, answer: SaveAnswer, fx: &mut Vec<Effect>) {
    let Some(plan) = plan(state, name) else {
        return;
    };
    let update = answer == SaveAnswer::Update && plan.asks();
    let declined = answer == SaveAnswer::Alone && up_count(&plan) > 0;
    if declined {
        if let Some(value) = state.instruments.get(name).cloned() {
            state.instruments.put(name, plan.kept_own(value));
        }
    }
    let Ok(item) = state.instruments.keep(name) else {
        return;
    };
    let mut items = vec![(name.to_owned(), item)];
    if update {
        for (other, value) in &plan.writes {
            state.instruments.keep_as(other, value.clone());
            items.push((other.clone(), value.clone()));
        }
    }
    header::send::<InstrumentLibrary>(ItemJob::Save { items }, fx);
    let done = if let Some((a, b)) = &plan.clash {
        format!(
            "; its {a} and {b} are copies of one sound, edited apart, so none of \
             its copies elsewhere was updated: they are left as they are"
        )
    } else {
        match (answer, update, declined) {
            (_, true, _) => {
                let n = plan.layers();
                let sounds = if n == 1 { "sound" } else { "sounds" };
                format!("; {n} {sounds} updated in {}", listed(plan.writes.keys()))
            }
            (_, false, true) => {
                let labels = listed(plan.reaches(Role::Up).map(|r| &r.label));
                format!("; {labels} kept as its own")
            }
            (SaveAnswer::Alone, false, false) => "; its copies left as they are".to_owned(),
            (SaveAnswer::Unasked | SaveAnswer::Update, false, false) => String::new(),
        }
    };
    let passed = match plan.skipped.len() {
        0 => String::new(),
        _ => format!("; left with their unsaved edits: {}", listed(&plan.skipped)),
    };
    state.info(format!("{name}: saved{done}{passed}"));
}

#[cfg(test)]
mod tests;
