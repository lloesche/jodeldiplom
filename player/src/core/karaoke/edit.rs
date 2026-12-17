//! Karaoke mode's Edit Mode: the song's lyrics fixed while it is sung.
//!
//! - **In and out:** `E` (shift and `e`, or `home`: [`Op::KaraokeEdit`])
//!   turns the mode on ([`EditMode`]), the song playing or paused as it
//!   was (`space` pauses it);
//!   `E` (or `home`, `esc`, its Done button) again turns it off at any
//!   time. With edits not saved it asks first ([`Ask::Leave`]): Save, Discard, or Keep editing. While it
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
//!   the scoring kept: [`holding`]). A click selects it, a second soon after
//!   writes its text ([`Writing`]); a double click on the line sung or the
//!   next under the lane writes that line (backing words, words put in or
//!   taken out). `delete` or `backspace` takes the word selected out. Every
//!   change is [`crate::core::lyric_edit`]'s.
//! - **One copy:** the edits are a draft the song shows and is sung by at
//!   once, bubbles and lines alike (the song's lyrics as shown are the
//!   draft), until Save writes them ([`Effect::SaveLyricEdits`]: the song's
//!   record keeps the entire timing as shown, saved, never timed again, and
//!   its labels: [`crate::work::lyrics::edits`]). Audit, with nothing
//!   unsaved, marks the song verified (every word heard correct); it is
//!   refused while a word sung has no times (the aligner lost it: time it,
//!   or mark it not to be sung). A change saved after an audit is saved, not
//!   audited, until audited again (the record keeps the audit apart).
//!   Discard puts the lyrics as saved back. Revert ([`Ask::Revert`], asked
//!   first) forgets every edit of the song: at once the song as the player
//!   detected it (its timing kept apart from the edits, never timed for
//!   it), its record set aside, Edit Mode and Inspect left as they are;
//!   nothing else does.
//! - **Versions** ([`takes`]): the band's list holds the draft and the
//!   song's automatic takes; a take chosen shows in the draft's place
//!   ([`Showing::Take`]), read only: nothing changes the draft or its
//!   history until the draft is chosen again, or Use this makes that take
//!   the draft (a change as any other, saved by Save).
//! - **Inspect** ([`inspect`]): comparison rows under the waveform, read
//!   only.
//! - **A stretch** ([`stretch`]): marked on the waveform and the rows by a
//!   left-drag or a click on an aligner's word, heard, and dragged onto the
//!   pill lane to place a word there.
//! - **Labels** ([`labels`]): what else is heard over a stretch, in rows
//!   in the pill box under the words, each new one dragged there from the
//!   palette over it. A right-click on a word or a label
//!   hears its stretch, shift held its voice alone ([`Hear`]); while the
//!   song plays, it seeks there.
//! - **History:** the app's one history ([`crate::core::history`]), each
//!   song edited a scope of its own ([`crate::core::history::Scope::lyrics`]:
//!   undo steps through the song being edited only): every change
//!   passes through [`changed`], one step a gesture (a drag once let go of,
//!   a text once kept, a key); undo and redo put the lyrics back as a draft
//!   ([`put_back`]). Discard, Revert and Use this are steps too.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Hand, Lyrics, WordAt};
use jodel_playback::{Command, PlayState};

use super::{
    in_mode, result::clock_ms, song_index, song_path, BeforeRevert, Lands, SongLyrics, TakeName,
    Written,
};
use crate::core::history::Snapshot;
use crate::core::keymap::{self, Context, Op};
use crate::core::lyric_edit::{same_words, sung_line, Change, LyricEditor, Part, Selected};
use crate::core::{DoubleClick, Effect, State};

/// How long the fog and the waveform take to come in and to go, in
/// milliseconds.
pub const SLIDE_MS: u64 = 250;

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
#[derive(Clone, Debug, PartialEq)]
pub struct Writing {
    /// Whose.
    pub target: Target,
    /// The text as written so far.
    pub text: String,
    /// Of a word dropped from the stretch marked, the draft as it was
    /// before and the stretch ([`stretch::Dropped`]): `esc` (or no text
    /// kept) puts the draft back exactly; the text kept is placed over the
    /// stretch anew, one change from it.
    pub dropped: Option<Box<stretch::Dropped>>,
}

impl Writing {
    /// `target`'s text, as it is, written.
    fn of(target: Target, text: String) -> Writing {
        Writing {
            target,
            text,
            dropped: None,
        }
    }
}

/// The draft as it was before the pointer changed it under a gesture, and
/// what was selected then: what letting go elsewhere or `esc` puts back.
#[derive(Clone, Debug, PartialEq)]
pub struct Before {
    /// The draft.
    lyrics: Lyrics,
    /// What was selected.
    selected: Option<Selected>,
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

/// What the pointer holds in Edit Mode.
#[derive(Clone, Debug, PartialEq)]
pub enum Holding {
    /// A word on the pill lane.
    Word(Held),
    /// A label in the pill box ([`labels`]).
    Label(labels::Held),
    /// The stretch marked, carried toward the pill lane ([`stretch`]).
    Stretch(Box<stretch::Carried>),
}

/// What Edit Mode is doing: nothing but showing, something held by the
/// pointer (a word, a label, the stretch marked), a text written, a
/// question asked; one at a time.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Doing {
    /// Waiting for the pointer or a key.
    #[default]
    Idle,
    /// Something held by the pointer: a word, a label, the stretch marked.
    Held(Holding),
    /// A text being written.
    Writing(Writing),
    /// A question asked.
    Asking(Ask),
}

/// The automatic takes kept of the song Edit Mode is on.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Takes {
    /// Being read, by the read's number ([`Effect::LyricVersions`]).
    Reading(u64),
    /// Read (none where they could not be).
    Read(Vec<Arc<Lyrics>>),
}

/// Which timing the song shows in Edit Mode: the draft, or an automatic
/// take in its place, read only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Showing {
    /// The draft: what is edited.
    #[default]
    Draft,
    /// The take at this place among those read.
    Take(usize),
}

impl Showing {
    /// Its place in the versions' list: the draft first, then each take.
    pub fn entry(self) -> usize {
        match self {
            Showing::Draft => 0,
            Showing::Take(i) => i + 1,
        }
    }

    /// The version at `entry` in the versions' list ([`Showing::entry`]).
    pub fn of_entry(entry: usize) -> Showing {
        match entry.checked_sub(1) {
            Some(i) => Showing::Take(i),
            None => Showing::Draft,
        }
    }
}

/// Edit Mode, while it is on.
#[derive(Clone, Debug, PartialEq)]
pub struct EditMode {
    /// The song's lyrics as edited ([`LyricEditor`]).
    pub editor: LyricEditor,
    /// The lyrics the waveform shows: the timing shown, with the guides a
    /// word's drag leaves ([`crate::core::lyric_edit::waveform`]).
    pub(crate) waveform: Arc<Lyrics>,
    /// The automatic takes kept of the song.
    takes: Takes,
    /// Which timing the song shows.
    showing: Showing,
    /// The versions' list, while it is open: the entry the keys are on
    /// ([`Showing::entry`]).
    list: Option<usize>,
    /// Inspect's controls ([`inspect`]).
    pub(crate) inspector: inspect::Inspector,
    /// The labels of what else is heard ([`labels`]).
    pub(crate) labels: labels::Labels,
    /// The song's timing as the player detected it, read in the background
    /// with the takes ([`takes::Read::detected`]) and again as Revert is
    /// asked: what Revert shows; none while it is being read.
    detected: Option<Result<Arc<Lyrics>, String>>,
    /// The number of the read of it last asked: only its answer is kept.
    detected_read: u64,
    /// What it is doing.
    pub doing: Doing,
    /// The last press on a word or a line: a second one soon after writes
    /// it.
    clicked: DoubleClick<Target>,
    /// The stretch marked on the waveform and the rows ([`stretch`]).
    pub(crate) stretch: Option<stretch::Stretch>,
    /// The pointer's gesture that drew a stretch last ([`stretch`]).
    drew: Option<u64>,
}

impl EditMode {
    /// The automatic takes read (none while they are being read).
    pub(crate) fn takes(&self) -> &[Arc<Lyrics>] {
        match &self.takes {
            Takes::Reading(_) => &[],
            Takes::Read(takes) => takes,
        }
    }

    /// Whether its automatic takes are still being read.
    pub(crate) fn reading(&self) -> bool {
        matches!(self.takes, Takes::Reading(_))
    }

    /// Which timing the song shows.
    pub fn showing(&self) -> Showing {
        self.showing
    }

    /// The versions' list, while it is open: the entry the keys are on.
    pub fn list(&self) -> Option<usize> {
        self.list
    }

    /// The timing the song shows: the draft, or the take shown in its place.
    pub(crate) fn displayed(&self) -> &Lyrics {
        match self.showing {
            Showing::Take(i) => self.takes().get(i).map_or(&self.editor.lyrics, |l| l),
            Showing::Draft => &self.editor.lyrics,
        }
    }

    /// How the timing being edited is named in the versions' list: what
    /// it came from ("Aligner v45"; a hand correction of an aligner's
    /// named after it), "· edited" once changed by hand.
    pub fn draft_name(&self) -> String {
        let lyrics = &self.editor.lyrics;
        let (name, by_hand) = match &lyrics.timing.origin {
            jodel_lyrics::Origin::Hand {
                corrected: Some(m),
                status,
                ..
            } if *status != Hand::Audited => (TakeName::Aligner(m.version).label(), true),
            _ => (TakeName::of(lyrics).label(), false),
        };
        if by_hand || self.editor.unsaved() {
            format!("{name} · edited")
        } else {
            name
        }
    }

    /// Whether anything is not saved: the lyrics, or the labels.
    pub fn unsaved(&self) -> bool {
        self.editor.unsaved() || self.labels.unsaved()
    }

    /// The word held, if one is.
    pub fn held(&self) -> Option<&Held> {
        match &self.doing {
            Doing::Held(Holding::Word(held)) => Some(held),
            _ => None,
        }
    }

    /// The label held, by its place among the labels, if one is.
    pub fn label_held(&self) -> Option<usize> {
        match &self.doing {
            Doing::Held(Holding::Label(held)) => Some(held.label()),
            _ => None,
        }
    }

    /// Whether the pointer holds anything (a word, a label, the stretch
    /// marked).
    pub fn holding(&self) -> bool {
        matches!(self.doing, Doing::Held(_))
    }

    /// Where what the pointer holds lies now (a word's pill, a label, as
    /// dragged so far; a label carried from the palette, where it would
    /// land), seconds into the song: its start and its end; none while
    /// nothing is held nor carried over the pill box, or the word held has
    /// no times. Inspect draws its guides there.
    pub fn held_span(&self) -> Option<(f64, f64)> {
        match &self.doing {
            Doing::Held(Holding::Word(held)) => {
                let word = self.editor.lyrics.word(held.word)?;
                word.start.zip(word.end)
            }
            Doing::Held(Holding::Label(held)) => {
                let label = self.labels.get(held.label())?;
                Some((label.start, label.end))
            }

            _ => self.carried().map(|(label, _)| (label.start, label.end)),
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
    /// A right-click on a word of the timing shown or on a label, `hear`
    /// heard: its stretch heard ([`listen`]).
    Listen(Clip, Hear),
    /// Inspect's controls.
    Inspect(inspect::Act),
    /// The labels in the pill box ([`labels`]).
    Label(labels::LabelAct),
    /// The stretch marked on the waveform and the rows ([`stretch`]).
    Stretch(stretch::StretchAct),
    /// `delete`: what is selected taken out, a word or a label.
    Delete,
    /// The versions' list opened or closed (its button in the band).
    Versions,
    /// A version chosen from the list: the draft, or an automatic take in
    /// its place, read only.
    Show(Showing),
    /// Use this: the take shown made the draft.
    UseTake,
    /// The song as saved confirmed correct: audited.
    Audit,
    /// `E` (or `home`), Done: Edit Mode on, or off (asked first with edits not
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
    /// Every edit of the song forgotten: the song as detected, in Edit Mode
    /// as it is.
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

impl EditAct {
    /// Whether it changes the draft or writes it (its words, its labels, a
    /// question about them): never while a take is shown in its place. Use
    /// this is not one of them: it takes the take shown, only while one is.
    fn drafts(&self) -> bool {
        match self {
            EditAct::Listen(..)
            | EditAct::Inspect(_)
            | EditAct::Versions
            | EditAct::Show(_)
            | EditAct::UseTake
            | EditAct::Toggle => false,
            EditAct::Label(a) => a.drafts(),
            EditAct::Stretch(a) => a.drafts(),
            EditAct::Delete
            | EditAct::Audit
            | EditAct::Save
            | EditAct::Discard
            | EditAct::Stay
            | EditAct::AskRevert
            | EditAct::Revert
            | EditAct::Hold { .. }
            | EditAct::Drag { .. }
            | EditAct::Drop
            | EditAct::PressLine(_)
            | EditAct::Draft(_)
            | EditAct::Keep
            | EditAct::Cancel => true,
        }
    }

    /// Whether it needs the draft's words timed first (a press on them,
    /// Save, Audit).
    fn needs_timing(&self) -> bool {
        matches!(
            self,
            EditAct::Hold { .. } | EditAct::PressLine(_) | EditAct::Audit | EditAct::Save
        )
    }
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

/// Whether Edit Mode's versions' list is open (its keys are in force).
pub fn listing(state: &State) -> bool {
    edit_mode(state).is_some_and(|e| e.list.is_some())
}

/// Whether the draft follows the pointer in Edit Mode (a word held, or the
/// stretch marked carried): the game's notes follow it as it goes without
/// the scoring starting over ([`crate::core::singing::Singing::renote`]).
pub fn holding(state: &State) -> bool {
    edit_mode(state)
        .is_some_and(|e| matches!(e.doing, Doing::Held(Holding::Word(_) | Holding::Stretch(_))))
}

/// Whether the words the song at `path` shows are as settled or saved: no
/// write of Edit Mode's in flight for it, and Edit Mode, where it is on the
/// song, showing its draft with nothing of it unsaved, no word held. Only
/// those words may have the shine's yardstick read in and asked of the
/// song's preparation ([`crate::work::shine::ShineReader`]): a draft not
/// saved, or a take shown in its place, has no shine until it is saved.
pub fn shows_landed(state: &State, path: &Path) -> bool {
    if state.karaoke.written.contains_key(path) {
        return false;
    }
    edit_mode(state)
        .filter(|e| e.editor.path == path)
        .is_none_or(|e| e.showing == Showing::Draft && !e.editor.unsaved() && !e.holding())
}

/// Whether Edit Mode shows an automatic take in the draft's place (read
/// only).
fn previewing(state: &State) -> bool {
    edit_mode(state).is_some_and(|e| e.showing != Showing::Draft)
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
/// out, a word held, or a right-click jump easing to its destination.
pub fn moving(state: &State) -> bool {
    let now = state.frame_ms();
    let sliding = (state.karaoke.edit_slide).is_some_and(|s| now.saturating_sub(s.at) < SLIDE_MS);
    let easing = edit_mode(state).is_some_and(|e| e.inspector.view.is_easing(now));
    sliding || holding(state) || easing
}

/// Seeks playback immediately to `target` while smoothly easing Edit Mode's
/// displayed focus from its current animated position over
/// [`crate::core::timeview::EASE_MS`].
pub(super) fn seek_ease(state: &mut State, target: f64, fx: &mut Vec<Effect>) {
    let now_ms = state.frame_ms();
    let heard = state.heard();
    if let Some(e) = edit_mut(state) {
        let from = e.inspector.lane_zoom_at(now_ms, heard).focus(heard);
        e.inspector
            .view
            .ease_follow(from, target, now_ms, Some(target));
    }
    state.playing.position = target;
    state.playing.forget_anchor();
    fx.push(Effect::Engine(Command::Seek(target)));
}

/// The song's text as found, where it is at hand.
pub(crate) fn found_text<'a>(state: &'a State, path: &Path) -> Option<&'a Arc<Lyrics>> {
    match state.karaoke.lyrics.get(path) {
        Some(SongLyrics::Found { found, .. }) => found.as_ref(),
        _ => None,
    }
}

/// `lyrics` as the song at `path` shows them (the bubbles and the lines
/// alike, and the game's notes made from them).
fn set_shown(state: &mut State, path: &Path, lyrics: Arc<Lyrics>) {
    if let Some(e) = edit_mut(state).filter(|e| e.editor.path == path) {
        e.waveform = crate::core::lyric_edit::waveform(&lyrics);
    }
    if let Some(SongLyrics::Found { shown, .. }) = state.karaoke.lyrics.get_mut(path) {
        *shown = lyrics;
    }
}

pub mod inspect;
pub mod labels;
mod listen;
pub mod ruler;
pub mod stretch;
pub(crate) use listen::Heard;
use listen::{active_track, listen, seekable};
pub use listen::{Audition, Clip, Excerpt, Hear};
pub mod takes;
use takes::show_draft;
mod words;
use words::{drag, hold, keep, press_line};
mod writes;
use writes::{ask_revert, audit, discard, revert, save, write};
pub(crate) use writes::{detected_read, revert_failed, reverted_again};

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
/// Off, only `E` (or `home`) is its (turning it on). On, the versions'
/// list's keys first while it is open ([`takes::key`]), then Inspect's
/// ([`inspect::apply`]); `N` and `P` wait for it to be left; while a text
/// is written, `enter` keeps it and `esc` leaves it; while a question is
/// asked, `enter` answers it (Save, Revert) and `E`, `home`, `esc`, undo
/// and redo call it off; else `E`, `home` and `esc` leave it (what is held
/// let go of first), `del` takes out what is selected
/// ([`EditAct::Delete`]), `enter` starts no song (none under the fog), undo
/// and redo are the app's (none while a take is shown in the draft's
/// place).
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> Routed {
    let Some((writing, asking)) = edit_mode(state).map(|e| (e.writing().is_some(), e.asking()))
    else {
        if op == Op::KaraokeEdit {
            enter(state, fx);
            return Routed::Taken;
        }
        return Routed::Mode;
    };
    if takes::key(state, op) || (!writing && asking.is_none() && inspect::apply(state, op)) {
        return Routed::Taken;
    }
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
        let marked = edit_mode(state).is_some_and(|e| e.stretch.is_some());
        match op {
            // `esc` with a stretch marked: no stretch (nothing carried
            // placed), Edit Mode left only by the next.
            Op::Back if marked => stretch::clear(state),
            // What is held is let go of first (its drag one change).
            Op::KaraokeEdit | Op::Back => {
                let_go(state);
                act(state, EditAct::Toggle, fx);
            }
            Op::KaraokeEditDelete => act(state, EditAct::Delete, fx),
            Op::Undo | Op::Redo if previewing(state) => {}
            Op::Undo | Op::Redo => return Routed::Global,
            _ if next => {}
            _ => return Routed::Mode,
        }
    }
    Routed::Taken
}

/// Carries out `what` in Edit Mode: off, only Toggle (turning it on); what
/// changes the draft not while a take is shown in its place; a press on
/// the words, Save and Audit not before the words are timed.
pub(crate) fn act(state: &mut State, what: EditAct, fx: &mut Vec<Effect>) {
    if !on(state) {
        if what == EditAct::Toggle {
            enter(state, fx);
        }
        return;
    }
    if what.drafts() && previewing(state) {
        return;
    }
    if what.needs_timing()
        && edit_mode(state).is_some_and(|e| !crate::core::lyric_edit::ready(&e.editor.lyrics))
    {
        return state.info("Wait for word timing before editing");
    }
    // A press anywhere while a text is written keeps it first.
    let press = match &what {
        EditAct::Hold { .. } | EditAct::PressLine(_) => true,
        EditAct::Stretch(a) => a.presses(),
        _ => false,
    };
    if press && writing(state) {
        keep(state);
    }
    if matches!(
        what,
        EditAct::Hold { .. } | EditAct::Label(labels::LabelAct::Press { .. })
    ) {
        if let Some(e) = edit_mut(state) {
            e.inspector.view.cancel_ease();
        }
    }
    match what {
        EditAct::Toggle => {
            show_draft(state);
            toggle(state)
        }
        EditAct::Versions => takes::toggle_list(state),
        EditAct::Show(which) => takes::show_version(state, which),
        EditAct::UseTake => takes::use_shown(state),
        EditAct::Listen(clip, hear) => listen(state, clip, hear, fx),
        EditAct::Inspect(a) => inspect::handle(state, a, fx),
        EditAct::Label(a) => labels::act(state, a),
        EditAct::Stretch(a) => stretch::act(state, a, fx),
        EditAct::Delete => delete(state),
        EditAct::Audit => audit(state, fx),
        EditAct::Save => save(state, fx),
        EditAct::Discard => discard(state),
        EditAct::Stay => idle_from(state, |d| matches!(d, Doing::Asking(_))),
        EditAct::AskRevert => ask_revert(state, fx),
        EditAct::Revert => revert(state, fx),
        EditAct::Hold { line, word, part } => hold(state, (line, word), part),
        EditAct::Drag { secs, up, across } => drag(state, (secs, up), across),
        EditAct::Drop => let_go(state),
        EditAct::PressLine(line) => press_line(state, line),
        EditAct::Draft(text) => {
            if let Some(Doing::Writing(w)) = edit_mut(state).map(|e| &mut e.doing) {
                w.text = text;
            }
        }
        EditAct::Keep => keep(state),
        EditAct::Cancel => words::cancel(state),
    }
}

/// What the pointer holds let go of: a word's drag or a label's, one
/// change each (a click on a word, a second soon after, writes it).
fn let_go(state: &mut State) {
    // Also as Edit Mode goes another way than its own ([`settle`]).
    match state.karaoke.edit.as_deref().map(|e| &e.doing) {
        Some(Doing::Held(Holding::Word(_))) => words::drop_held(state),
        Some(Doing::Held(Holding::Label(_))) => labels::drop_held(state),
        Some(Doing::Held(Holding::Stretch(_))) => stretch::let_go(state, false),
        _ => {}
    }
}

/// `delete`, idle: what is selected taken out, a word or a label (a
/// change); nothing while anything is held.
fn delete(state: &mut State) {
    let Some(selected) = edit_mode(state)
        .filter(|e| matches!(e.doing, Doing::Idle))
        .and_then(|e| e.editor.selected)
    else {
        return;
    };
    match selected {
        Selected::Word(_) => words::delete(state),
        Selected::Label(k) => labels::remove(state, Some(k)),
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
/// song playing or paused as it was (a paused song's count-in called off,
/// and none when it goes on), the run of the game not sung whole; its takes
/// and its labels read in the background. A write in flight or failed is
/// the draft and the labels again (a read overtaken by it left aside:
/// [`labels::Labels::read`]). Not without lyrics to edit (said).
fn enter(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(path) = song_path(state).map(Path::to_path_buf) else {
        return state.info("No song to edit the lyrics of");
    };
    // A draft whose save failed is the draft again, not saved: what was
    // saved is what was answered.
    let written = state.karaoke.written.get(&path);
    let labels = match written {
        Some(Written::Edits { work, .. }) => work.labels.clone().map(labels::Labels::known),
        Some(Written::Failed(work)) => work.labels.clone().map(labels::Labels::failed),
        Some(Written::Reverted { .. }) => Some(labels::Labels::known(Vec::new())),
        None => None,
    };
    let (shown, saved) = match state.karaoke.lyrics.get(&path) {
        Some(SongLyrics::Found { lyrics, shown, .. }) => match written {
            Some(Written::Edits { work, .. }) => (Arc::new(work.lyrics.clone()), None),
            Some(Written::Failed(draft)) => {
                (Arc::new(draft.lyrics.clone()), Some(Lyrics::clone(lyrics)))
            }
            _ if lyrics.timing.origin.hand().is_some() => (lyrics.clone(), None),
            _ => (shown.clone(), None),
        },
        _ => {
            let title = crate::core::shown_title(state, &path);
            return state.info(format!("No lyrics of {title} to edit yet"));
        }
    };

    let at = clock_ms(state);
    let k = &mut state.karaoke;
    k.resume_at = None;
    // Edit Mode is for listening: no count-in from here on, its own pause
    // or after it ([`super::play_state_told`]).
    k.count_in_on_resume = false;
    k.run_edited = true;
    k.take_serial += 1;
    let id = k.take_serial;
    let mut editor = LyricEditor::open(path.clone(), &shown);
    if let Some(saved) = saved {
        editor.saved = saved;
    }

    k.edit = Some(Box::new(EditMode {
        waveform: shown.clone(),
        editor,
        takes: Takes::Reading(id),
        showing: Showing::Draft,
        list: None,
        inspector: inspect::Inspector {
            original: Some(shown.clone()),
            ..Default::default()
        },
        labels: labels.unwrap_or_default(),
        detected: None,
        detected_read: id,
        doing: Doing::Idle,
        clicked: DoubleClick::default(),
        stretch: None,
        drew: None,
    }));
    k.edit_slide = Some(Slide { on: true, at });
    set_shown(state, &path, shown);
    fx.push(Effect::LyricVersions(path, id));
}

/// Edit Mode off (its edits saved or dropped before): the fog and the
/// waveform go.
fn close(state: &mut State) {
    show_draft(state);
    if state.karaoke.edit.take().is_some() {
        let at = clock_ms(state);
        state.karaoke.edit_slide = Some(Slide { on: false, at });
    }
}

/// `E`: Edit Mode off, asked first with edits not saved.
fn toggle(state: &mut State) {
    if edit_mode(state).is_some_and(EditMode::unsaved) {
        set_doing(state, Doing::Asking(Ask::Leave));
    } else {
        close(state);
    }
}

/// The lyrics edited changed from `before` (an edit, a drag let go of,
/// Discard, Revert, Use this): the one place every change of them passes
/// through. Noted in the history (the action's step,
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
/// showing the draft (or the take shown in its place).
pub(crate) fn arrived(state: &mut State, path: &Path) {
    let Some(SongLyrics::Found { shown, .. }) = state.karaoke.lyrics.get(path) else {
        return;
    };
    let shown = Arc::clone(shown);
    let Some(edit) = edit_mut(state).filter(|e| e.editor.path == path) else {
        return;
    };
    // Confirmed by hand: the record's status (saved back as they were
    // audited, they are audited) on what was saved.
    let saved = &mut edit.editor.saved;
    let hand = saved.timing.origin.hand().is_some() && shown.timing.origin.hand().is_some();
    if hand && crate::core::lyric_edit::same_record(&shown, saved) {
        saved.timing.origin = shown.timing.origin.clone();
        edit.editor.lyrics.timing.origin = shown.timing.origin.clone();
    }
    if !edit.editor.unsaved() && edit.editor.saved.timing.origin.hand().is_none() {
        let timed = edit.editor.timed_again(&shown);
        if timed || same_words(&shown, &edit.editor.saved) {
            edit.inspector.original = Some(shown.clone());
            if !timed {
                edit.editor.saved = Lyrics::clone(&shown);
            }
        }
    }
    match edit.showing {
        Showing::Take(i) => {
            if let Some(take) = edit.takes().get(i).cloned() {
                set_shown(state, path, take);
            }
        }
        Showing::Draft => show(state),
    }
}

/// After every action: while Edit Mode is on its song in Karaoke mode, the
/// run of the game is edited ([`super::KaraokeState::run_edited`]: the
/// timing it shows may change, a version chosen or made the draft), and
/// its versions' list open only while it waits ([`takes::settle_list`]). Left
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
        takes::settle_list(state);
        return;
    }
    // What is held is let go of first: its drag is saved too.
    let_go(state);
    let saved = write(state, fx, Hand::Saved);
    close(state);
    if saved {
        state.info("Saving your edits");
    }
}

mod display;
pub use display::*;

#[cfg(test)]
mod tests;
