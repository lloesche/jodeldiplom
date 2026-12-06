//! A library tab's header as the window shows it (the Synth tab's, the
//! Sequencer tab's: [`crate::core::header`]): what it can do to the item
//! selected, and the prompt while a name is written, a removal confirmed
//! or a save that reaches other items asked (why the name cannot be one
//! said).

use std::fmt;

use crate::core::book::Loss;
use crate::core::header::{Ask, Can, Desk, Prompt, SaveAsk};
use crate::core::State;
use crate::library::Origin;

/// The prompt.
pub struct PromptView {
    /// What it asks.
    pub ask: Ask,
    /// What the library holds, as the tab says one ("instrument").
    pub what: &'static str,
    /// The item it acts on.
    pub item: String,
    /// The name as written so far.
    pub text: String,
    /// Why it cannot be done as written (none: it can).
    pub problem: Option<String>,
    /// What As built would take from the item.
    pub loss: Loss,
    /// What Save asks first, where it reaches other items too (the
    /// question and its two answers).
    pub save: Option<SaveAsk>,
}

impl PromptView {
    /// `p` of `D`'s tab as shown, one of `what`.
    pub(crate) fn of<D: Desk>(state: &State, p: &Prompt, what: &'static str) -> PromptView {
        PromptView {
            ask: p.ask,
            what,
            item: p.item.clone(),
            text: p.text.clone(),
            problem: D::problem(state, p),
            loss: D::loss(state, &p.item),
            save: p.save.clone(),
        }
    }

    /// What it asks ([`Ask::question`]; Save's, [`SaveAsk`]'s).
    pub fn question(&self) -> String {
        match &self.save {
            Some(s) => s.question.clone(),
            None => self.ask.question(self.what, &self.item, self.loss),
        }
    }

    /// Its answer's words ([`Ask::answer`]; Save's, [`SaveAsk`]'s first).
    pub fn answer(&self) -> &'static str {
        self.save.as_ref().map_or(self.ask.answer(), |s| s.answer)
    }

    /// Its other answer's words, where it has one (Save asked first).
    pub fn other(&self) -> Option<&'static str> {
        self.save.as_ref().map(|s| s.other)
    }
}

/// Where an item comes from, as the lists and the headers mark it (none: a
/// built-in one as built).
pub fn origin_said(origin: Origin) -> Option<&'static str> {
    match origin {
        Origin::BuiltIn => None,
        Origin::Edited => Some("edited"),
        Origin::Own => Some("yours"),
    }
}

/// The outline's lines of a header: what it can do, and its prompt.
pub fn outline(f: &mut fmt::Formatter<'_>, can: Can, prompt: Option<&PromptView>) -> fmt::Result {
    let can: Vec<&str> = (Ask::ALL.into_iter())
        .filter(|a| can.does(*a))
        .map(|a| a.title().trim_end_matches('…'))
        .collect();
    writeln!(f, "can: {}", can.join(", "))?;
    if let Some(p) = prompt {
        let problem = p.problem.as_deref().unwrap_or("ok");
        writeln!(
            f,
            "prompt {} {}: {:?} ({problem})",
            p.ask.title(),
            p.item,
            p.text
        )?;
        if let Some(s) = &p.save {
            writeln!(f, "asks: {} [{} / {}]", s.question, s.answer, s.other)?;
        }
    }
    Ok(())
}
