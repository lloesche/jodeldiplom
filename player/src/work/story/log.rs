//! A song's model log ([`ModelLog`]): everything its plan asked of the
//! language model and everything it answered, every try of both steps
//! (its words, its seed, its thought and its answer, and how it was read),
//! then the image model's prompt and seed for every scene, or why the song
//! has no story. While a plan is made its log is written whole after each
//! entry through `durable`, beside the song's plan in its folder in the
//! data folder ([`UNFINISHED`]); once a result is kept (a plan, or no story)
//! it becomes the song's log ([`EXTENSION`], [`ModelLog::keep`]), the one
//! before set aside once ([`PREVIOUS`]), so a plan made again can be
//! compared with the one it replaced. A run that keeps nothing (stopped
//! for the song sung, its model failed) leaves its log unfinished, for the
//! next run to write over: the kept log and the one before stay as they
//! were.

use std::fmt::Write as _;
use std::path::PathBuf;

use super::Written;
use crate::core::story::{self, Plan};

/// The log's extension, in place of its plan file's.
pub const EXTENSION: &str = "model.txt";

/// The log before's extension.
pub const PREVIOUS: &str = "model-previous.txt";

/// The extension of the log of a plan being made.
pub const UNFINISHED: &str = "model-unfinished.txt";

/// A song's model log: its plan's file (none where the song cannot be
/// read: kept in memory only), what it holds, and a line for the trace of
/// each try.
#[derive(Debug)]
pub struct ModelLog {
    file: Option<PathBuf>,
    text: String,
    notes: Vec<String>,
}

impl ModelLog {
    /// The log of the plan kept in `plan` (its file), empty; nothing on
    /// disk until its first entry.
    pub fn new(plan: Option<PathBuf>) -> ModelLog {
        ModelLog {
            file: plan,
            text: String::new(),
            notes: Vec::new(),
        }
    }

    /// What it holds.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// A line for the trace of each try, in order.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// The `k`th try of the step `what`: its `words` and `seed`, what was
    /// `written`, and why it `failed` where it did.
    pub fn tried(
        &mut self,
        what: &str,
        k: usize,
        seed: u32,
        words: &str,
        written: &Written,
        failed: Option<&String>,
    ) {
        let how = failed.map_or("read".to_owned(), |why| format!("failed: {why}"));
        let mut entry = head(what, k, seed, words);
        let _ = write!(
            entry,
            "--- thought ({} tokens) ---\n{}\n--- answer ({} tokens after {} of words, {:.1} s{}) ---\n{}\n--- {how} ---\n\n",
            written.thought_tokens,
            written.thought.trim(),
            written.answer_tokens,
            written.prompt_tokens,
            written.seconds,
            if written.stopped { "" } else { ", cut off" },
            written.answer.trim(),
        );
        self.notes.push(format!(
            "the {what}, try {k} (seed {seed}): {} tokens of words, {} of thought, {} of answer in {:.1} s: {how}",
            written.prompt_tokens, written.thought_tokens, written.answer_tokens, written.seconds
        ));
        self.add(&entry);
    }

    /// The `k`th try of the step `what` (its `words` and `seed`) not
    /// answered: the model failed for `why`.
    pub fn failed(&mut self, what: &str, k: usize, seed: u32, words: &str, why: &str) {
        let entry = format!(
            "{}--- not answered: {why} ---\n\n",
            head(what, k, seed, words)
        );
        self.notes.push(format!(
            "the {what}, try {k} (seed {seed}): not answered: {why}"
        ));
        self.add(&entry);
    }

    /// The image model's prompt for each of `plan`'s scenes, with its
    /// span in the song (`spans`) and its seed (`seeds`), a scene's each.
    pub fn pictures(&mut self, plan: &Plan, spans: &[(f64, f64)], seeds: &[u64]) {
        let mut entry = "=== the pictures ===\n".to_owned();
        let scenes = plan.scenes.iter().zip(spans).zip(seeds);
        for (k, ((scene, (from, to)), seed)) in scenes.enumerate() {
            let _ = writeln!(
                entry,
                "scene {} ({from:.2} s to {to:.2} s, from line {}), seed {seed}: {}",
                k + 1,
                scene.first_line,
                story::picture(&scene.prompt)
            );
        }
        self.add(&entry);
    }

    /// No story, for `why`.
    pub fn none(&mut self, why: &str) {
        self.add(&format!("=== no story: {why} ===\n"));
    }

    /// The log as the song's, its result kept: the log before set aside
    /// ([`PREVIOUS`], over the one set aside before it), then this one
    /// written as the song's ([`EXTENSION`]) and its unfinished copy let
    /// go. A failure to write is said in the trace.
    pub fn keep(&mut self) {
        let Some(file) = &self.file else {
            return;
        };
        let (log, unfinished) = (
            file.with_extension(EXTENSION),
            file.with_extension(UNFINISHED),
        );
        let set_aside = match log.is_file() {
            true => durable::rename_durable(&log, &file.with_extension(PREVIOUS)),
            false => Ok(()),
        };
        let kept = set_aside.and_then(|()| durable::write_atomic(&log, self.text.as_bytes()));
        match kept {
            Ok(()) => {
                let _ = std::fs::remove_file(&unfinished);
            }
            Err(e) => crate::trace::note(format_args!("story: {}: {e}", log.display())),
        }
    }

    /// `entry` added, and the whole written as the unfinished log; a
    /// failure to write said in the trace, the plan going on.
    fn add(&mut self, entry: &str) {
        self.text.push_str(entry);
        let Some(file) = &self.file else {
            return;
        };
        let unfinished = file.with_extension(UNFINISHED);
        if let Err(e) = durable::write_atomic(&unfinished, self.text.as_bytes()) {
            crate::trace::note(format_args!("story: {}: {e}", unfinished.display()));
        }
    }
}

/// The start of a try's entry: which step and try, its seed, its words.
fn head(what: &str, k: usize, seed: u32, words: &str) -> String {
    format!(
        "=== the {what}, try {k} of {}, seed {seed} ===\n--- words ---\n{words}\n",
        super::TRIES
    )
}
