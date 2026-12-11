//! Karaoke mode's Edit Mode: the song's lyrics fixed while it is sung.
//!
//! - **In and out:** `home` ([`Op::KaraokeEdit`]) pauses the song where it
//!   plays and turns the mode on ([`EditMode`]); `home` (or `esc`, or its
//!   Done button) again turns it off at any time. With edits not saved it
//!   asks first ([`Ask::Leave`]): Save, Discard, or Keep editing. While it
//!   is on, a fog lies over the backdrop and the voice's waveform, its
//!   melody and its words slide in at the top ([`shown`]: in and out over
//!   [`SLIDE_MS`]). A run of the game it is on in is not sung whole
//!   ([`super::KaraokeState::run_edited`]: no medal, no best). Left any
//!   other way (the song gone on, Karaoke mode left), its edits not saved
//!   are saved, and said ([`settle`]).
//! - **The words** ([`EditAct`]): a press on a word's bubble selects it and
//!   holds it ([`Held`]); dragged across by its middle it moves in time, by
//!   an end that end moves (shorter, longer); dragged up or down by its
//!   middle its whole pitch moves by whole semitones, by an end that end's
//!   onto a semitone (a slide from its start's pitch to its end's); let go
//!   of, a drag is one change (while it is held the game's notes follow it,
//!   the scoring kept: [`holding`]). A click selects it, a second soon after writes its text
//!   ([`Writing`]); a double click on the line sung or the next under the
//!   lane writes that line (backing words, words put in or taken out).
//!   `delete` or `backspace` takes the word selected out. Every change is
//!   [`crate::core::lyric_edit`]'s.
//! - **One copy:** the edits are a draft the song shows and is sung by at
//!   once, bubbles and lines alike (the song's lyrics as shown are the
//!   draft), until Save writes them ([`Effect::SaveLyricEdits`]: the song's
//!   edits file, then the worker times the song again, the words set by
//!   hand held and their neighbours fitted round them; the timing comes
//!   back as any lyrics do and is taken: [`arrived`]). Discard puts the
//!   lyrics as saved back. Revert ([`Ask::Revert`], asked first) forgets
//!   every edit of the song: its text as found, timed again.
//! - **History:** the app's one history ([`crate::core::history`]), each
//!   song edited a scope of its own ([`crate::core::history::Scope::lyrics`]:
//!   undo steps through the song being edited only): every change
//!   passes through [`changed`], one step a gesture (a drag once let go of,
//!   a text once kept, a key); undo and redo put the lyrics back as a draft
//!   ([`put_back`]). Discard and Revert are steps too.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Lyrics, WordAt};
use jodel_playback::{Command, PlayState};

use super::{in_mode, result::clock_ms, song_index, SongLyrics, Written};
use crate::core::history::{Item, Scope, Snapshot};
use crate::core::keymap::{self, Context, Op};
use crate::core::lyric_edit::{same_words, sung_line, Change, LyricEditor, Part};
use crate::core::{DoubleClick, Effect, State};

/// How long the fog and the waveform take to come in and to go, in
/// milliseconds.
pub const SLIDE_MS: u64 = 250;
/// What the question before Revert says.
pub const ASK_REVERT: &str =
    "Forget every edit of this song: the words as the player found and timed them?";
/// What the question before leaving with edits not saved says.
pub const ASK_LEAVE: &str = "Your edits are not saved.";
/// A step of a pitch set by hand: a semitone, in hundredths of one.
const SEMITONE: f64 = 100.0;

/// What a press, a double click or a text is on: a word, or a whole line
/// (of the lyrics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A word.
    Word(WordAt),
    /// A line, by its place among the lyrics' lines.
    Line(usize),
}

/// A text being written: a word's or a line's, and as written so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Writing {
    /// Whose.
    pub target: Target,
    /// The text as written so far.
    pub text: String,
}

/// A question Edit Mode asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// Leaving with edits not saved: Save, Discard or Keep editing.
    Leave,
    /// Every edit forgotten?
    Revert,
}

/// A word held by the pointer.
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    /// The word.
    pub word: WordAt,
    /// What of it.
    pub part: Part,
    /// The lyrics as the press found them.
    from: Lyrics,
    /// Its pitch at its start and its end as the press found it (set by
    /// hand, else its notes'), in the song's own key; none where it has no
    /// note.
    pitch: Option<(f64, f64)>,
    /// The hundredths of a semitone from the lane's middle to its top at
    /// it (its first note's scale: [`crate::core::singing::Notes::lane_reach`]);
    /// none where it has no note of the song's.
    reach: Option<f64>,
    /// Which way it is dragged (across: in time; else up or down: in
    /// pitch), as it first went; none while it has not moved.
    across: Option<bool>,
}

/// What Edit Mode is doing: nothing but showing, a word held, a text
/// written, a question asked; one at a time.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Doing {
    /// Waiting for the pointer or a key.
    #[default]
    Idle,
    /// A word held by the pointer.
    Held(Held),
    /// A text being written.
    Writing(Writing),
    /// A question asked.
    Asking(Ask),
}

/// Edit Mode, while it is on.
#[derive(Clone, Debug, PartialEq)]
pub struct EditMode {
    /// The song's lyrics as edited ([`LyricEditor`]).
    pub editor: LyricEditor,
    /// What it is doing.
    pub doing: Doing,
    /// The last press on a word or a line: a second one soon after writes
    /// it.
    clicked: DoubleClick<Target>,
}

impl EditMode {
    /// The word held, if one is.
    pub fn held(&self) -> Option<&Held> {
        match &self.doing {
            Doing::Held(held) => Some(held),
            _ => None,
        }
    }

    /// The text being written, if one is.
    pub fn writing(&self) -> Option<&Writing> {
        match &self.doing {
            Doing::Writing(writing) => Some(writing),
            _ => None,
        }
    }

    /// The question asked, if one is.
    pub fn asking(&self) -> Option<Ask> {
        match self.doing {
            Doing::Asking(ask) => Some(ask),
            _ => None,
        }
    }
}

/// Edit Mode turned on or off, and when ([`clock_ms`]): what its slide in
/// or out goes by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slide {
    /// Turned on, else off.
    pub on: bool,
    /// When.
    pub at: u64,
}

/// What is done in Edit Mode (the pointer, its buttons, the text field).
#[derive(Clone, Debug, PartialEq)]
pub enum EditAct {
    /// `home`, Done: Edit Mode on, or off (asked first with edits not
    /// saved).
    Toggle,
    /// The edits saved (and, asked on leaving, Edit Mode off).
    Save,
    /// Asked on leaving: the edits not saved dropped, Edit Mode off.
    Discard,
    /// The question called off: Keep editing.
    Stay,
    /// Revert pressed: asks whether every edit is to be forgotten.
    AskRevert,
    /// Every edit of the song forgotten (Edit Mode off).
    Revert,
    /// A press on the `word`th word's `part` of the `line`th line with
    /// words (as the stage counts them): it is selected and held.
    Hold {
        /// The line, among those with words.
        line: usize,
        /// The word in it.
        word: usize,
        /// What of it.
        part: Part,
    },
    /// The pointer holding a word moved this far from its press: `secs`
    /// later across, `up` of the lane's height from its middle to its top
    /// higher; across or up and down, whichever it went first.
    Drag {
        /// Seconds later.
        secs: f64,
        /// Higher, as a share of the lane from its middle to its top.
        up: f64,
        /// Across (in time), else up or down (in pitch).
        across: bool,
    },
    /// It let go of it (a click where it never moved).
    Drop,
    /// A press on the `n`th line with words, under the lane: a second soon
    /// after writes it.
    PressLine(usize),
    /// The text as written now.
    Draft(String),
    /// What was written kept.
    Keep,
    /// What was written left, the text as it was.
    Cancel,
}

/// Where a key goes in Karaoke mode, Edit Mode asked first ([`apply`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Routed {
    /// Edit Mode took it.
    Taken,
    /// The app's, as anywhere (undo and redo: the app's history, Edit
    /// Mode's song its scope).
    Global,
    /// Karaoke mode's own, as ever (playing, pausing, the voice).
    Mode,
}

/// Edit Mode, while it is on in Karaoke mode.
pub fn edit_mode(state: &State) -> Option<&EditMode> {
    state.karaoke.edit.as_deref().filter(|_| in_mode(state))
}

fn edit_mut(state: &mut State) -> Option<&mut EditMode> {
    state.karaoke.edit.as_deref_mut()
}

/// Whether Edit Mode is on.
pub fn on(state: &State) -> bool {
    edit_mode(state).is_some()
}

/// Whether a text is being written in Edit Mode (its field takes the keys).
pub fn writing(state: &State) -> bool {
    edit_mode(state).is_some_and(|e| e.writing().is_some())
}

/// Whether a word is held in Edit Mode: the game's notes follow its drag
/// without the scoring starting over ([`crate::core::singing::Singing::renote`]).
pub fn holding(state: &State) -> bool {
    edit_mode(state).is_some_and(|e| e.held().is_some())
}

/// Whether Edit Mode is on the song the mode is about.
fn on_its_song(state: &State) -> bool {
    edit_mode(state).is_some_and(|e| song_path(state) == Some(e.editor.path.as_path()))
}

/// How far Edit Mode's fog and waveform are in, 0 to 1, eased: in over
/// [`SLIDE_MS`] as it comes on, out as it goes.
pub fn shown(state: &State) -> f32 {
    let Some(slide) = state.karaoke.edit_slide else {
        return 0.0;
    };
    let t = (clock_ms(state).saturating_sub(slide.at) as f32 / SLIDE_MS as f32).min(1.0);
    let eased = 1.0 - (1.0 - t).powi(3);
    if slide.on {
        eased
    } else {
        1.0 - eased
    }
}

/// Whether what Edit Mode shows moves with every frame: sliding in or
/// out, or a word held.
pub fn moving(state: &State) -> bool {
    let sliding =
        (state.karaoke.edit_slide).is_some_and(|s| clock_ms(state).saturating_sub(s.at) < SLIDE_MS);
    sliding || holding(state)
}

/// The song the mode is about.
fn song_path(state: &State) -> Option<&Path> {
    let index = song_index(state)?;
    state.queue.paths.get(index).map(PathBuf::as_path)
}

/// The song's text as found, where it is at hand.
fn found_text<'a>(state: &'a State, path: &Path) -> Option<&'a Arc<Lyrics>> {
    match state.karaoke.lyrics.get(path) {
        Some(SongLyrics::Found { found, .. }) => found.as_ref(),
        _ => None,
    }
}

/// `lyrics` as the song at `path` shows them (the bubbles and the lines
/// alike, and the game's notes made from them).
fn set_shown(state: &mut State, path: &Path, lyrics: Arc<Lyrics>) {
    if let Some(SongLyrics::Found { shown, .. }) = state.karaoke.lyrics.get_mut(path) {
        *shown = lyrics;
    }
}

/// The draft as the song shows it.
fn show(state: &mut State) {
    let Some(edit) = edit_mode(state) else {
        return;
    };
    let (path, lyrics) = (
        edit.editor.path.clone(),
        Arc::new(edit.editor.lyrics.clone()),
    );
    set_shown(state, &path, lyrics);
}

/// Where `op` goes in Karaoke mode, Edit Mode asked first ([`Routed`]).
/// Off, only `home` is its (turning it on). On: `N` and `P` wait for it
/// to be left; while a text is written, `enter` keeps it and `esc` leaves
/// it; while a question is asked, `enter` answers it (Save, Revert) and
/// `home`, `esc`, undo and redo call it off; else `home` and `esc` leave
/// it, `del` takes the word out, `enter` starts no song (none under the
/// fog), undo and redo are the app's.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> Routed {
    let Some((writing, asking)) = edit_mode(state).map(|e| (e.writing().is_some(), e.asking()))
    else {
        if op == Op::KaraokeEdit {
            enter(state, fx);
            return Routed::Taken;
        }
        return Routed::Mode;
    };
    let next = matches!(op, Op::Accept | Op::KaraokeNext | Op::Open);
    if matches!(op, Op::Skip | Op::Previous) {
        let key = keymap::hint(Context::KaraokeEdit, Op::KaraokeEdit);
        state.info(format!("Leave Edit Mode first ({key})"));
    } else if writing {
        match op {
            Op::Accept => act(state, EditAct::Keep, fx),
            Op::Back => act(state, EditAct::Cancel, fx),
            _ => {}
        }
    } else if let Some(ask) = asking {
        match op {
            _ if next && ask == Ask::Leave => act(state, EditAct::Save, fx),
            _ if next => act(state, EditAct::Revert, fx),
            Op::KaraokeEdit | Op::Back | Op::Undo | Op::Redo => act(state, EditAct::Stay, fx),
            _ => return Routed::Mode,
        }
    } else {
        let held = holding(state);
        match op {
            // A word held is let go of first (its drag one change).
            Op::KaraokeEdit | Op::Back => {
                drop_held(state);
                act(state, EditAct::Toggle, fx);
            }
            // Not the word held.
            Op::KaraokeEditDelete if held => {}
            Op::KaraokeEditDelete => delete(state),
            Op::Undo | Op::Redo => return Routed::Global,
            _ if next => {}
            _ => return Routed::Mode,
        }
    }
    Routed::Taken
}

/// Carries out `what` in Edit Mode.
pub(crate) fn act(state: &mut State, what: EditAct, fx: &mut Vec<Effect>) {
    if !on(state) {
        if what == EditAct::Toggle {
            enter(state, fx);
        }
        return;
    }
    // A press anywhere while a text is written keeps it first.
    if matches!(what, EditAct::Hold { .. } | EditAct::PressLine(_)) && writing(state) {
        keep(state);
    }
    match what {
        EditAct::Toggle => toggle(state),
        EditAct::Save => save(state, fx),
        EditAct::Discard => discard(state),
        EditAct::Stay => idle_from(state, |d| matches!(d, Doing::Asking(_))),
        EditAct::AskRevert => set_doing(state, Doing::Asking(Ask::Revert)),
        EditAct::Revert => revert(state, fx),
        EditAct::Hold { line, word, part } => hold(state, (line, word), part),
        EditAct::Drag { secs, up, across } => drag(state, (secs, up), across),
        EditAct::Drop => drop_held(state),
        EditAct::PressLine(line) => press_line(state, line),
        EditAct::Draft(text) => {
            if let Some(Doing::Writing(w)) = edit_mut(state).map(|e| &mut e.doing) {
                w.text = text;
            }
        }
        EditAct::Keep => keep(state),
        EditAct::Cancel => idle_from(state, |d| matches!(d, Doing::Writing(_))),
    }
}

fn set_doing(state: &mut State, doing: Doing) {
    if let Some(edit) = edit_mut(state) {
        edit.doing = doing;
    }
}

/// Idle again where what it is doing is `what`.
fn idle_from(state: &mut State, what: impl Fn(&Doing) -> bool) {
    if let Some(edit) = edit_mut(state).filter(|e| what(&e.doing)) {
        edit.doing = Doing::Idle;
    }
}

/// Edit Mode on, on the song the mode is about, its lyrics as shown: the
/// song paused where it plays (a paused song's count-in called off, and
/// none when it goes on), the
/// run of the game not sung whole. Not without lyrics to edit (said).
fn enter(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(path) = song_path(state).map(Path::to_path_buf) else {
        return state.info("No song to edit the lyrics of");
    };
    let shown = match state.karaoke.lyrics.get(&path) {
        Some(SongLyrics::Found { shown, .. }) => Arc::clone(shown),
        _ => {
            let title = crate::core::shown_title(state, &path);
            return state.info(format!("No lyrics of {title} to edit yet"));
        }
    };
    if state.playing.state == PlayState::Playing {
        fx.push(Effect::Engine(Command::Pause));
    }
    let at = clock_ms(state);
    let k = &mut state.karaoke;
    k.resume_at = None;
    // Edit Mode is for listening: no count-in from here on, its own pause
    // or after it ([`super::play_state_told`]).
    k.count_in_on_resume = false;
    k.run_edited = true;
    k.edit = Some(Box::new(EditMode {
        editor: LyricEditor::open(path, &shown),
        doing: Doing::Idle,
        clicked: DoubleClick::default(),
    }));
    k.edit_slide = Some(Slide { on: true, at });
}

/// Edit Mode off (its edits saved or dropped before): the fog and the
/// waveform go.
fn close(state: &mut State) {
    if state.karaoke.edit.take().is_some() {
        let at = clock_ms(state);
        state.karaoke.edit_slide = Some(Slide { on: false, at });
    }
}

/// `home`: Edit Mode off, asked first with edits not saved.
fn toggle(state: &mut State) {
    if edit_mode(state).is_some_and(|e| e.editor.unsaved()) {
        set_doing(state, Doing::Asking(Ask::Leave));
    } else {
        close(state);
    }
}

/// The edits written where they are not saved (no edits where they are
/// known to be the text as found: [`LyricEditor::as_found`]), and the song
/// timed again with them by the lyrics' worker; what is written noted
/// ([`super::KaraokeState::written`]), so an answer for other words is not
/// shown. Whether there was anything to write.
fn write(state: &mut State, fx: &mut Vec<Effect>) -> bool {
    let Some(edit) = state.karaoke.edit.as_deref().filter(|e| e.editor.unsaved()) else {
        return false;
    };
    let path = edit.editor.path.clone();
    let found = found_text(state, &path).map(|f| &**f);
    let edits = (!edit.editor.as_found(found)).then(|| edit.editor.lyrics.edits());
    let written = edits.clone().map_or(Written::AsFound, Written::Edits);
    state.karaoke.written.insert(path.clone(), written);
    fx.push(Effect::SaveLyricEdits(path, edits));
    if let Some(edit) = edit_mut(state) {
        edit.editor.saved_now();
    }
    true
}

/// Save: the edits written ([`write`]), said. Asked on leaving, Edit Mode
/// goes; else a question is answered.
fn save(state: &mut State, fx: &mut Vec<Effect>) {
    let leaving = edit_mode(state).is_some_and(|e| e.asking() == Some(Ask::Leave));
    if write(state, fx) {
        state.info("Saved: the song is timed again, the words set by hand held where they are");
    } else {
        state.info("Nothing to save");
    }
    if leaving {
        close(state);
    } else {
        idle_from(state, |d| matches!(d, Doing::Asking(_)));
    }
}

/// Discard: the lyrics as saved put back (a change: undone, the edits
/// come back as a draft), Edit Mode off.
fn discard(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let saved = edit.editor.saved.clone();
    let before = std::mem::replace(&mut edit.editor.lyrics, saved);
    edit.editor.selected = None;
    if before != edit.editor.lyrics {
        changed(state, before);
    }
    close(state);
}

/// Revert: every edit of the song forgotten and Edit Mode off. Where the
/// text as found is at hand, it takes the place of the lyrics, a change as
/// any other (undone in Edit Mode, the edits come back as a draft),
/// written as no edits; else no edits are written, nothing is noted and
/// the song's steps are forgotten (there is nothing to put in their place,
/// nor to undo to). Either way the song is timed again.
fn revert(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(path) = edit_mode(state).map(|e| e.editor.path.clone()) else {
        return;
    };
    let found = found_text(state, &path).map(|f| Lyrics::clone(f));
    let reverted = found.and_then(|found| edit_mut(state).map(|e| e.editor.revert(found)));
    let said = match reverted {
        Some(before) => {
            changed(state, before);
            "Every edit forgotten: the words as found, timed again (undo in Edit Mode brings them back)"
        }
        None => {
            // Nothing to undo to: the song's steps would put the edits
            // forgotten back over the lyrics found again.
            state.history.forgot(&Item::Lyrics(path.clone()));
            "Every edit forgotten: the words as found, timed again"
        }
    };
    state.karaoke.written.insert(path.clone(), Written::AsFound);
    fx.push(Effect::SaveLyricEdits(path, None));
    close(state);
    state.info(said);
}

/// `delete`: the word selected taken out, a change.
fn delete(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    if let Some(before) = edit.editor.apply(Change::DeleteWord) {
        changed(state, before);
    }
}

/// The `word`th word of the `line`th line with words as the game's notes
/// have it (where they are the song at `path`'s): its pitch at its start
/// and its end in the song's own key, and the hundredths of a semitone from
/// the lane's middle to its top at its first note.
fn notes_at(
    state: &State,
    path: &Path,
    (line, word): (usize, usize),
) -> Option<((f64, f64), Option<f64>)> {
    let singing = &state.karaoke.singing;
    if !singing.is_of(path) {
        return None;
    }
    let own = SEMITONE * f64::from(singing.shift());
    let lines = &singing.notes.lines;
    let mut notes = (lines.get(line)?.notes.iter().enumerate()).filter(|(_, n)| n.word == word);
    let (k, first) = notes.next()?;
    let last = notes.next_back().map_or(first, |(_, n)| n);
    let reach = singing.notes.lane_reach(line, k);
    Some(((first.cents - own, last.cents - own), reach))
}

/// A press on a word's `part`: it is selected and held (on the song Edit
/// Mode is on only).
fn hold(state: &mut State, (line, word): (usize, usize), part: Part) {
    if !on_its_song(state) {
        return;
    }
    let Some(edit) = edit_mode(state) else {
        return;
    };
    let Some(at) = edit.editor.sung_word(line, word) else {
        return;
    };
    let path = edit.editor.path.clone();
    let own = edit.editor.lyrics[at].edit.pitch;
    let notes = notes_at(state, &path, (line, word));
    let Some(edit) = edit_mut(state) else {
        return;
    };
    edit.editor.select(at);
    edit.doing = Doing::Held(Held {
        word: at,
        part,
        from: edit.editor.lyrics.clone(),
        pitch: own.or(notes.map(|n| n.0)),
        reach: notes.and_then(|n| n.1),
        across: None,
    });
}

/// `cents` on whole semitones.
fn semitone(cents: f64) -> f64 {
    (cents / SEMITONE).round() * SEMITONE
}

/// The word held, its part dragged `secs` later across or `up` of the
/// lane higher from where it was pressed (whichever way it first went:
/// `across`): its times or its pitch as the press found them, changed by as
/// much (its middle by whole semitones, an end onto one, the other end as
/// it was); shown at once, a change once let go of. Up and down does
/// nothing to a word with no pitch scale on the lane.
fn drag(state: &mut State, (secs, up): (f64, f64), across: bool) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let Doing::Held(held) = &mut edit.doing else {
        return;
    };
    let change = if *held.across.get_or_insert(across) {
        Change::nudge(held.part, secs)
    } else {
        let (Some((a, b)), Some(reach)) = (held.pitch, held.reach) else {
            return;
        };
        let cents = up * reach;
        // Moved by no whole semitone (a wobble): as it was, no change.
        let (a2, b2) = match held.part {
            Part::Middle => (a + semitone(cents), b + semitone(cents)),
            Part::Start if semitone(a + cents) != semitone(a) => (semitone(a + cents), b),
            Part::End if semitone(b + cents) != semitone(b) => (a, semitone(b + cents)),
            Part::Start | Part::End => (a, b),
        };
        if (a2, b2) == (a, b) {
            edit.editor.lyrics = held.from.clone();
            show(state);
            return;
        }
        Change::Pitch(Some((a2, b2)))
    };
    edit.editor.drag(&held.from, change);
    show(state);
}

/// The word held let go of: a drag is one change; a click (it never
/// moved), a second soon after on the same word, writes it.
fn drop_held(state: &mut State) {
    let now = state.now_ms;
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let held = match std::mem::take(&mut edit.doing) {
        Doing::Held(held) => held,
        other => {
            edit.doing = other;
            return;
        }
    };
    if held.across.is_some() {
        if edit.editor.lyrics != held.from {
            changed(state, held.from);
        }
        return;
    }
    if edit.clicked.press(Target::Word(held.word), now) {
        let text = edit.editor.lyrics[held.word].text.clone();
        edit.doing = Doing::Writing(Writing {
            target: Target::Word(held.word),
            text,
        });
    }
}

/// A press on the `sung`th line with words under the lane: a second soon
/// after writes it.
fn press_line(state: &mut State, sung: usize) {
    if !on_its_song(state) {
        return;
    }
    let now = state.now_ms;
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let Some(line) = sung_line(&edit.editor.lyrics, sung) else {
        return;
    };
    if edit.clicked.press(Target::Line(line), now) {
        let text = edit.editor.lyrics.lines[line].text();
        edit.doing = Doing::Writing(Writing {
            target: Target::Line(line),
            text,
        });
    }
}

/// What was written kept: the word's text (none takes it out, several
/// put the rest in after it) or the line's, a change.
fn keep(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let Writing { target, text } = match std::mem::take(&mut edit.doing) {
        Doing::Writing(writing) => writing,
        other => {
            edit.doing = other;
            return;
        }
    };
    let (at, change) = match target {
        Target::Word(at) => (at, Change::ReplaceWord(text)),
        Target::Line(line) => (WordAt { line, word: 0 }, Change::ReplaceLine(text)),
    };
    edit.editor.select(at);
    if let Some(before) = edit.editor.apply(change) {
        changed(state, before);
    }
}

/// The lyrics edited changed from `before` (an edit, a drag let go of,
/// Discard, Revert): the one place every change of them passes through.
/// Noted in the history (the action's step,
/// [`crate::core::history::History::note`]; its start shares the last
/// step's end where they are the same), and shown at once as the song's.
fn changed(state: &mut State, before: Lyrics) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let before = match edit.editor.noted.take() {
        Some(noted) if *noted == before => noted,
        _ => Arc::new(before),
    };
    let after = Arc::new(edit.editor.lyrics.clone());
    edit.editor.noted = Some(Arc::clone(&after));
    let path = edit.editor.path.clone();
    let snapshot = |lyrics| Snapshot::Lyrics {
        path: path.clone(),
        lyrics,
    };
    state
        .history
        .note(snapshot(before), snapshot(Arc::clone(&after)));
    set_shown(state, &path, after);
}

/// An undo or a redo ([`crate::core::history::restore`]): `lyrics` put
/// back as the song at `path`'s draft, in place of `from` (the step's
/// other end), not a step of their own: the first word they changed
/// selected, shown at once, not saved. Only in Edit Mode on that song:
/// whether it was put back.
pub(crate) fn put_back(
    state: &mut State,
    path: &Path,
    (lyrics, _from): (&Arc<Lyrics>, &Arc<Lyrics>),
) -> bool {
    let Some(edit) = edit_mut(state).filter(|e| e.editor.path == path) else {
        return false;
    };
    edit.editor.put(lyrics);
    edit.editor.noted = Some(Arc::clone(lyrics));
    edit.doing = Doing::Idle;
    set_shown(state, path, Arc::clone(lyrics));
    true
}

/// A song's lyrics arrived: Edit Mode on it takes them where they are its
/// draft timed again ([`LyricEditor::timed_again`]); else they are a
/// timing of what was saved at most (taken as that), and the song goes on
/// showing the draft.
pub(crate) fn arrived(state: &mut State, path: &Path) {
    let Some(SongLyrics::Found { shown, .. }) = state.karaoke.lyrics.get(path) else {
        return;
    };
    let shown = Arc::clone(shown);
    let Some(edit) = edit_mut(state).filter(|e| e.editor.path == path) else {
        return;
    };
    if edit.editor.timed_again(&shown) {
        return;
    }
    if same_words(&shown, &edit.editor.saved) {
        edit.editor.saved = Lyrics::clone(&shown);
    }
    show(state);
}

/// After every action: while Edit Mode is on its song in Karaoke mode, the
/// run of the game is edited ([`super::KaraokeState::run_edited`]). Left
/// any other way than its own (another song held at a song's end, Karaoke
/// mode left round its keys) it goes, its edits not saved saved, and said:
/// nothing done is lost (undo and Revert are there for what is not
/// wanted).
pub(crate) fn settle(state: &mut State, fx: &mut Vec<Effect>) {
    if state.karaoke.edit.is_none() {
        return;
    }
    if in_mode(state) && on_its_song(state) {
        state.karaoke.run_edited = true;
        return;
    }
    // A word held is let go of first: its drag is saved too.
    drop_held(state);
    let saved = write(state, fx);
    close(state);
    if saved {
        state.info("Edit Mode closed: its edits were saved");
    }
}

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
    /// Undo and redo there is to do on its song.
    pub steps: Steps,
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
        selected: None,
        held: None,
        writing: None,
        asking: None,
        unsaved: false,
        steps: Steps::default(),
    };
    let Some(edit) = edit else {
        return Some(out);
    };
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
    out.selected = edit.editor.selected.and_then(word);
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
    out.unsaved = edit.editor.unsaved();
    Some(out)
}

#[cfg(test)]
mod tests;
