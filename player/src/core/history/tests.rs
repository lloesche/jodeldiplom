use super::*;
use crate::core::book::{InstrumentBook, JingleBook, Status};
use crate::core::header::{self, Ask};
use crate::core::keymap::{lookup, Key, Meaning, Op};
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::{JingleLibrary, SeqAction};
use crate::core::synth_tab::{InstrumentLibrary, SynthAction};
use crate::core::test_disk::Disk;
use crate::core::{update, Action, Effect};
use crate::jingle::edit::{Edit, NoteOp};
use crate::store::library::{ItemJob, LibraryJob};
use crate::view::header::PromptView;

/// The instrument `name` with Pop's patch at `level`.
fn at(name: &str, level: f32) -> Snapshot {
    let mut patch = InstrumentBook::default().patch("Pop").unwrap();
    patch.level = level;
    Patch::snapshot(name, patch)
}

/// The instrument `name` changed from `from` to `to`, the action done at
/// `now_ms`.
fn change(h: &mut History, name: &str, (from, to): (f32, f32), now_ms: u64) {
    h.note(at(name, from), at(name, to));
    h.close(now_ms);
}

const SYNTH: Scope = Scope::Synth;

/// Steps undone last first, redone in order; a new edit after an undo
/// drops what could be redone; each tab its own timeline.
#[test]
fn steps_undo_and_redo_in_order_and_an_edit_drops_the_redo() {
    let mut h = History::default();
    change(&mut h, "Bell", (0.0, 1.0), 0);
    change(&mut h, "Pluck", (0.0, 2.0), 1_000);
    assert_eq!(h.depth(SYNTH), (2, 0));
    assert_eq!(h.depth(Scope::Sequencer), (0, 0));
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Pluck", 0.0)]);
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Bell", 0.0)]);
    assert_eq!(h.undo(SYNTH), None);
    assert_eq!(h.redo(SYNTH).unwrap(), [at("Bell", 1.0)]);
    assert_eq!(h.depth(SYNTH), (1, 1));
    change(&mut h, "Chime", (0.0, 3.0), 2_000);
    assert_eq!(h.depth(SYNTH), (2, 0));
    assert_eq!(h.redo(SYNTH), None);
    assert_eq!(h.undo(Scope::Sequencer), None);
}

/// A press until it is let go of is one step, whatever it edits (the
/// last change put back first); a key's repeats until it is let go of
/// too, each press of it its own.
#[test]
fn a_gesture_is_one_step() {
    let mut h = History::default();
    h.gesture(Gesture::Press);
    for k in 1..=5 {
        change(&mut h, "Pop", (k as f32 - 1.0, k as f32), k * 1_000);
    }
    h.gesture(Gesture::Press);
    change(&mut h, "Bell", (0.0, 1.0), 9_000);
    h.gesture(Gesture::Release);
    assert_eq!(h.depth(SYNTH), (1, 0));
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Bell", 0.0), at("Pop", 0.0)]);
    assert_eq!(h.redo(SYNTH).unwrap(), [at("Pop", 5.0), at("Bell", 1.0)]);
    for k in 0..3 {
        h.key_down();
        change(
            &mut h,
            "Pop",
            (5.0 + k as f32, 6.0 + k as f32),
            20_000 + k * 1_000,
        );
    }
    h.gesture(Gesture::KeyUp);
    h.key_down();
    change(&mut h, "Pop", (8.0, 9.0), 30_000);
    h.gesture(Gesture::KeyUp);
    assert_eq!(h.depth(SYNTH), (3, 0));
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Pop", 8.0)]);
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Pop", 5.0)]);
}

/// In no gesture, edits of the same item within [`MERGE_MS`] of the last
/// are one step; another item, or a pause, starts the next; a step undone
/// and redone takes no more.
#[test]
fn edits_of_one_item_soon_after_are_one_step() {
    let mut h = History::default();
    for (k, now) in [0, 300, 600].into_iter().enumerate() {
        change(&mut h, "Pop", (k as f32, k as f32 + 1.0), now);
    }
    assert_eq!(h.depth(SYNTH), (1, 0));
    change(&mut h, "Bell", (0.0, 1.0), 700);
    change(&mut h, "Bell", (1.0, 2.0), 1_200);
    assert_eq!(h.depth(SYNTH), (3, 0));
    h.undo(SYNTH);
    h.redo(SYNTH);
    change(&mut h, "Bell", (2.0, 3.0), 1_300);
    assert_eq!(h.depth(SYNTH), (4, 0));
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Bell", 2.0)]);
    h.undo(SYNTH);
    h.undo(SYNTH);
    assert_eq!(h.undo(SYNTH).unwrap(), [at("Pop", 0.0)]);
}

/// A timeline keeps its last [`BOUND`] steps: the oldest are forgotten.
#[test]
fn a_timeline_keeps_its_last_steps() {
    let mut h = History::default();
    for k in 0..250u64 {
        change(&mut h, "Pop", (k as f32, k as f32 + 1.0), k * 1_000);
    }
    assert_eq!(h.depth(SYNTH), (BOUND, 0));
    let mut last = None;
    while let Some(back) = h.undo(SYNTH) {
        last = Some(back);
    }
    assert_eq!(last.unwrap(), [at("Pop", 50.0)]);
    assert_eq!(h.depth(SYNTH), (0, BOUND));
}

/// Each of a book's edits is one step of its tab (an edit, an edit set,
/// one dropped, one set back as built); a keep, and what changes nothing,
/// none.
#[test]
fn each_edit_of_a_book_is_one_step() {
    let mut h = History::default();
    let mut now = 0;
    let mut steps = |h: &mut History, scope| {
        now += 1_000;
        h.close(now);
        h.depth(scope).0
    };
    let mut book = InstrumentBook::default();
    let mut louder = book.patch("Pop").unwrap();
    louder.level += 2.0;
    book.edit(&mut h, "Pop", |p| p.level += 1.0);
    assert_eq!(steps(&mut h, SYNTH), 1);
    assert!(book.set(&mut h, "Pop", louder));
    assert_eq!(steps(&mut h, SYNTH), 2);
    book.keep("Pop").unwrap();
    assert_eq!(steps(&mut h, SYNTH), 2, "a keep is none");
    book.edit(&mut h, "Pop", |p| p.level += 1.0);
    assert_eq!(steps(&mut h, SYNTH), 3);
    assert!(book.discard(&mut h, "Pop"));
    assert_eq!(steps(&mut h, SYNTH), 4);
    assert_eq!(book.revert(&mut h, "Pop"), Some(true));
    assert_eq!(steps(&mut h, SYNTH), 5);
    let built = book.patch("Pop").unwrap();
    assert!(!book.set(&mut h, "Pop", built));
    assert!(!book.discard(&mut h, "Pop"));
    assert_eq!(book.revert(&mut h, "Pop"), None);
    book.edit(&mut h, "Pop", |_| {});
    assert_eq!(steps(&mut h, SYNTH), 5, "nothing changed: none");
    let mut jingles = JingleBook::default();
    let zap = jingles.get("zap").unwrap().clone();
    let soft = zap.applied(&Edit::note(0, 0, NoteOp::Vel(0.5))).unwrap();
    jingles.set(&mut h, "zap", soft);
    assert_eq!(steps(&mut h, Scope::Sequencer), 1);
    assert_eq!(h.depth(SYNTH), (5, 0));
}

/// The Synth tab shown over the library on `disk`.
fn synth_tab(disk: &Disk) -> State {
    disk.state(Side::Synth)
}

fn synth(state: &mut State, a: SynthAction) -> Vec<Effect> {
    update(state, Action::Synth(a))
}

/// `op` pressed and its key let go of.
fn key(state: &mut State, op: Op) -> Vec<Effect> {
    let fx = update(state, Action::Op(op));
    update(state, Action::Gesture(Gesture::KeyUp));
    fx
}

/// The layer shown's first parameter slid to `share`, one gesture, a
/// second on.
fn slide(state: &mut State, share: f32) {
    update(state, Action::Tick(state.now_ms + 1_000));
    update(state, Action::Gesture(Gesture::Press));
    synth(state, SynthAction::Slide { knob: 0, share });
    synth(state, SynthAction::SlideEnd);
    update(state, Action::Gesture(Gesture::Release));
}

fn shown(state: &State) -> (String, Patch) {
    synth_tab::layer(state).unwrap()
}

/// Bell edited, then Pluck, then Chime selected: an undo takes Pluck's
/// edit back, the next selects Bell and takes its; a redo brings Bell's
/// back. A layer undone is shown on the instrument selected.
#[test]
fn an_undo_selects_what_it_puts_back() {
    let disk = Disk::new("history-reselect");
    let mut state = synth_tab(&disk);
    let book = InstrumentBook::default();
    synth(&mut state, SynthAction::Pick("Bell".into()));
    slide(&mut state, 0.2);
    let bell = shown(&state).1;
    synth(&mut state, SynthAction::Pick("Pluck".into()));
    slide(&mut state, 0.7);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    key(&mut state, Op::Undo);
    assert_eq!(
        shown(&state),
        ("Pluck".into(), book.patch("Pluck").unwrap())
    );
    assert_eq!(state.synth.instrument.as_deref(), Some("Pluck"));
    key(&mut state, Op::Undo);
    assert_eq!(shown(&state), ("Bell".into(), book.patch("Bell").unwrap()));
    assert_eq!(state.patches.status("Bell"), Status::AsBuilt);
    key(&mut state, Op::Redo);
    assert_eq!(shown(&state), ("Bell".into(), bell));
    // A layer of the instrument selected: shown.
    synth(&mut state, SynthAction::Pick("Brass".into()));
    synth(&mut state, SynthAction::Layer(1));
    slide(&mut state, 0.4);
    synth(&mut state, SynthAction::Layer(0));
    key(&mut state, Op::Undo);
    assert_eq!(state.synth.instrument.as_deref(), Some("Brass"));
    assert_eq!(
        shown(&state),
        ("BrassPd".into(), book.patch("BrassPd").unwrap())
    );
}

/// A jingle edited, another selected: an undo selects it and puts it back,
/// a redo edits it again.
#[test]
fn an_undo_on_the_sequencer_selects_the_jingle() {
    let disk = Disk::new("history-jingles");
    let mut state = disk.state(Side::Sequencer);
    let seq = |state: &mut State, a: SeqAction| update(state, Action::Sequencer(a));
    seq(&mut state, SeqAction::Jingle("zap".into()));
    let zap = state.jingles.get("zap").unwrap().clone();
    let edit = Edit::note(0, 0, NoteOp::Vel(0.5));
    seq(&mut state, SeqAction::Grid(GridAction::Edit(edit.clone())));
    let soft = zap.applied(&edit).unwrap();
    seq(&mut state, SeqAction::Jingle("stinger-x32".into()));
    key(&mut state, Op::Undo);
    assert_eq!(state.sequencer.jingle.as_deref(), Some("zap"));
    assert_eq!(state.jingles.get("zap"), Some(&zap));
    assert_eq!(state.jingles.status("zap"), Status::AsBuilt);
    key(&mut state, Op::Redo);
    assert_eq!(state.jingles.get("zap"), Some(&soft));
    // Elsewhere: nothing, said.
    state.side = Side::Browser;
    key(&mut state, Op::Undo);
    assert_eq!(state.jingles.get("zap"), Some(&soft));
    assert!(state
        .message
        .as_ref()
        .unwrap()
        .text
        .contains("Nothing to undo here"));
}

fn jobs(fx: &[Effect]) -> Vec<&LibraryJob> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Library(job) => Some(&**job),
            _ => None,
        })
        .collect()
}

/// The As built prompt's question on the Synth tab now.
fn as_built_asks(state: &mut State) -> String {
    synth(state, SynthAction::Ask(Ask::AsBuilt));
    let prompt = state.synth.header.prompt.clone().expect("asked");
    PromptView::of::<InstrumentLibrary>(state, &prompt, "instrument").question()
}

/// As built does something whenever a built-in instrument is not as built
/// (edits not saved, saved ones, or both), its prompt saying which; it
/// writes only where there is a file; undone, the edits come back (the
/// file stays gone).
#[test]
fn as_built_sets_back_any_change_and_is_undone() {
    let mut disk = Disk::new("history-as-built");
    let mut state = synth_tab(&disk);
    let can = |state: &State| header::can::<InstrumentLibrary>(state).does(Ask::AsBuilt);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    assert!(!can(&state));
    slide(&mut state, 0.3);
    let edited = shown(&state).1;
    assert!(can(&state));
    let question = as_built_asks(&mut state);
    assert!(question.ends_with("Your unsaved edits go."), "{question}");
    let fx = synth(&mut state, SynthAction::Confirm);
    assert!(jobs(&fx).is_empty(), "no file: nothing written");
    assert_eq!(state.patches.status("Pop"), Status::AsBuilt);
    key(&mut state, Op::Undo);
    assert_eq!(shown(&state).1, edited);
    // Saved: its saved changes go; edited again too: both.
    let fx = key(&mut state, Op::SynthSave);
    disk.run(&mut state, fx);
    assert!(as_built_asks(&mut state).ends_with("Your saved changes to it go."));
    synth(&mut state, SynthAction::Cancel);
    slide(&mut state, 0.6);
    let question = as_built_asks(&mut state);
    assert!(question.contains("saved changes") && question.contains("unsaved edits"));
    let fx = synth(&mut state, SynthAction::Confirm);
    let revert = LibraryJob::Instrument(ItemJob::Revert { name: "Pop".into() });
    assert_eq!(jobs(&fx), [&revert]);
    disk.run(&mut state, fx);
    assert_eq!(state.patches.status("Pop"), Status::AsBuilt);
    key(&mut state, Op::Undo);
    assert_eq!(state.patches.status("Pop"), Status::Edited);
    assert_eq!(state.patches.kept("Pop"), None, "the file stays gone");
    // A jingle edited, not saved: As built does something too.
    let mut state = disk.state(Side::Sequencer);
    update(
        &mut state,
        Action::Sequencer(SeqAction::Jingle("zap".into())),
    );
    let jingle = |state: &State| header::can::<JingleLibrary>(state).does(Ask::AsBuilt);
    assert!(!jingle(&state));
    let edit = Edit::note(0, 0, NoteOp::Vel(0.5));
    update(
        &mut state,
        Action::Sequencer(SeqAction::Grid(GridAction::Edit(edit))),
    );
    assert!(jingle(&state));
}

/// Undo and redo are anywhere's keys (`ctrl+z`, `ctrl+shift+z`,
/// `ctrl+y`), never a text field's: typing the search, `ctrl+z` is no
/// undo.
#[test]
fn undo_keys_hold_on_a_tab_but_not_while_typing() {
    let disk = Disk::new("history-keys");
    let mut state = synth_tab(&disk);
    let meaning = |state: &State, key: Key| lookup(state, key);
    assert_eq!(meaning(&state, Key::ctrl('z')), Some(Meaning::Op(Op::Undo)));
    assert_eq!(
        meaning(&state, Key::ctrl_shift('z')),
        Some(Meaning::Op(Op::Redo))
    );
    assert_eq!(meaning(&state, Key::ctrl('y')), Some(Meaning::Op(Op::Redo)));
    key(&mut state, Op::Filter);
    assert!(synth_tab::searching(&state));
    assert_eq!(meaning(&state, Key::ctrl('z')), None);
    assert_eq!(meaning(&state, Key::ctrl('y')), None);
    assert_eq!(meaning(&state, Key::ctrl('c')), Some(Meaning::Op(Op::Quit)));
}
