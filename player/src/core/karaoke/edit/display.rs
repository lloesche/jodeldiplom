//! The stage and transport's read-only view of the current draft.
use super::*;
use crate::core::history::Scope;
use crate::core::karaoke::TakeName;
/// A word on the stage: the `word`th of the `line`th line with words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SungWord {
    /// Its line, among those with words.
    pub line: usize,
    /// Its place there.
    pub word: usize,
}

/// The word held, as the stage counts it, and what of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldShown {
    /// The word.
    pub word: SungWord,
    /// What of it.
    pub part: Part,
}

/// The text being written, as the stage counts it: of the `line`th line
/// with words, its `word`th word (none: the whole line).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WritingShown {
    /// The line, among those with words.
    pub line: usize,
    /// The word in it; none: the line.
    pub word: Option<usize>,
    /// As written so far.
    pub text: String,
}

/// The labels as the pill box shows them under the words ([`labels`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabelsShown {
    /// The labels: those the song was read with, then those placed since.
    pub list: Vec<labels::Label>,
    /// The row of each, in the list's order ([`labels::Labels::rows`]).
    pub rows: Vec<usize>,
    /// The one selected, by its place.
    pub selected: Option<usize>,
    /// The one held, by its place.
    pub held: Option<usize>,
    /// The label carried from the palette over the pill box, where it
    /// would land and the row it would take ([`labels::Labels::carried`]).
    pub carried: Option<(labels::Label, usize)>,
    /// The kind carried from the palette, wherever it is: the pill box
    /// takes it.
    pub carrying: Option<labels::LabelKind>,
    /// The first row shown ([`labels::first_shown`]).
    pub first: usize,
}

impl LabelsShown {
    /// How many rows they take, the one carried among them.
    pub fn row_count(&self) -> usize {
        let carried = self.carried.map(|(_, r)| r);
        labels::row_count(self.rows.iter().copied().chain(carried))
    }
}

/// Which lyrics the band says A is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Current {
    /// The draft, with edits not saved.
    Draft,
    /// What was saved last, its write not answered yet.
    Unconfirmed,
    /// A take: what was saved, as the record has it, or the timing begun on.
    Take(TakeName),
}

/// What Edit Mode's main button does, and says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primary {
    /// Save: there are edits not saved.
    Save,
    /// Audit: the song as saved, confirmed correct.
    Audit,
    /// Nothing: the song as saved is audited.
    Audited,
}

/// Whether there is a change to undo, and one undone to redo.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Steps {
    /// One to undo.
    pub undo: bool,
    /// One to redo.
    pub redo: bool,
}

/// What Edit Mode shows of itself (its fog, its waveform, the word held or
/// selected, the text written, its question), for the stage and the
/// window.
#[derive(Clone, Debug, PartialEq)]
pub struct EditShown {
    /// How far its fog and waveform are in (0 to 1).
    pub shown: f32,
    /// Whether it is on (else going).
    pub on: bool,
    /// Inspect's zoom of its lanes, while it is on: what says every part of
    /// it is drawn ([`super::inspect::Zoom`]).
    pub zoom: Option<super::inspect::Zoom>,
    /// The word selected.
    pub selected: Option<SungWord>,
    /// The word held.
    pub held: Option<HeldShown>,
    /// The text being written.
    pub writing: Option<WritingShown>,
    /// The question asked.
    pub asking: Option<Ask>,
    /// Edits not saved.
    pub unsaved: bool,
    /// A take is shown in the draft's place (B), read only.
    pub preview: bool,
    /// What A is.
    pub current: Current,
    /// The take B shows (or would show first).
    pub alternative: Option<TakeName>,
    /// More than one automatic take.
    pub cycle: bool,
    /// Waiting for an automatic take.
    pub loading: bool,
    /// What was last saved is audited.
    pub audited: bool,
    /// The song's record holds an audit (of what was saved, or of what was
    /// saved before): Revert sets it aside.
    pub audit_kept: bool,
    /// The song has a record (its edits by hand, and any labels): Revert
    /// sets it aside, labels and all.
    pub record_kept: bool,
    /// Waiting for the worker to confirm the durable snapshot.
    pub pending: bool,

    /// What its main button does.
    pub primary: Primary,

    /// Undo and redo there is to do on its song.
    pub steps: Steps,
    /// Its labels.
    pub labels: LabelsShown,
}

/// The place among the lines with words of `lyrics`'s line `line`.
fn sung_of(lyrics: &Lyrics, line: usize) -> Option<usize> {
    let l = lyrics.lines.get(line)?;
    (!l.words.is_empty()).then(|| {
        lyrics.lines[..line]
            .iter()
            .filter(|l| !l.words.is_empty())
            .count()
    })
}

/// What Edit Mode shows now: none while it neither shows nor goes.
pub fn view(state: &State) -> Option<EditShown> {
    let share = shown(state);
    let edit = edit_mode(state);
    if share <= 0.0 && edit.is_none() {
        return None;
    }
    let mut out = EditShown {
        shown: share,
        on: edit.is_some(),
        zoom: edit.map(|e| e.inspector.lane_zoom_at(state.frame_ms(), state.heard())),
        selected: None,
        held: None,
        writing: None,
        asking: None,
        unsaved: false,
        preview: false,
        current: Current::Draft,
        alternative: None,
        cycle: false,
        loading: false,
        audited: false,
        audit_kept: false,
        record_kept: false,
        pending: false,
        primary: Primary::Audit,
        steps: Steps::default(),
        labels: LabelsShown::default(),
    };
    let Some(edit) = edit else {
        return Some(out);
    };
    let saved = &edit.editor.saved;
    out.audited = saved.timing.origin.hand() == Some(jodel_lyrics::Hand::Audited);
    out.audit_kept = saved.timing.origin.audit_kept();
    out.record_kept = saved.timing.origin.hand().is_some();
    out.pending = matches!(
        state.karaoke.written.get(&edit.editor.path),
        Some(Written::Edits { .. })
    );
    out.unsaved = edit.unsaved();

    out.current = if out.unsaved {
        Current::Draft
    } else if out.pending {
        Current::Unconfirmed
    } else {
        Current::Take(TakeName::of(saved))
    };
    let shown = match edit.showing() {
        Showing::Take(i) => i,
        Showing::Draft => 0,
    };
    out.alternative = edit.takes().get(shown).map(|l| TakeName::of(l));
    out.primary = if out.unsaved {
        Primary::Save
    } else if out.audited {
        Primary::Audited
    } else {
        Primary::Audit
    };
    out.loading = matches!(edit.takes, Takes::Reading(_));
    out.cycle = edit.takes().len() > 1;
    out.preview = edit.showing() != Showing::Draft;
    out.labels = LabelsShown {
        list: edit.labels.list(),
        rows: edit
            .labels
            .laid()
            .map(|l| l.rows().collect())
            .unwrap_or_default(),
        selected: match edit.editor.selected {
            Some(Selected::Label(k)) => Some(k),
            _ => None,
        },
        held: edit.label_held(),
        carried: edit.carried(),
        carrying: edit.carrying(),
        first: labels::first_shown(edit),
    };
    if out.preview {
        return Some(out);
    }
    let (back, on) = (state.history).depth(Scope::lyrics(&edit.editor.path));
    out.steps = Steps {
        undo: back > 0,
        redo: on > 0,
    };
    let lyrics = &edit.editor.lyrics;
    let word = |at: WordAt| {
        Some(SungWord {
            line: sung_of(lyrics, at.line)?,
            word: at.word,
        })
    };
    out.selected = edit.editor.selected_word().and_then(word);
    out.held = (edit.held()).and_then(|h| {
        Some(HeldShown {
            word: word(h.word)?,
            part: h.part,
        })
    });
    out.writing = edit.writing().and_then(|w| {
        let (line, word) = match w.target {
            Target::Word(at) => (at.line, Some(at.word)),
            Target::Line(line) => (line, None),
        };
        Some(WritingShown {
            line: sung_of(lyrics, line)?,
            word,
            text: w.text.clone(),
        })
    });
    out.asking = edit.asking();
    Some(out)
}
