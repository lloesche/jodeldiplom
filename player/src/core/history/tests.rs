use super::*;
use crate::core::book::{InstrumentBook, JingleBook, Status};
use crate::core::header::{self, Ask};
use crate::core::keymap::{lookup, Context, Key, Meaning, Op, KEYMAP};
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::{JingleLibrary, SeqAction};
use crate::core::synth_tab::{InstrumentLibrary, SynthAction};
use crate::core::test_disk::Disk;
use crate::core::{update, Action, Effect};
use crate::instruments::Instrument;
use crate::jingle::edit::{Edit, NoteOp, TrackOp};
use crate::store::library::{Answered, ItemJob, LibraryJob};
use crate::view::header::PromptView;
use jodel_synth::Patch;

/// The built-in plain instrument `name`'s patch.
fn built(name: &str) -> Patch {
    crate::instruments::built_in_patch(name).unwrap()
}

/// The plain instrument `name`'s patch as `state` has it.
fn plain(state: &State, name: &str) -> Option<Patch> {
    state.instruments.get(name)?.plain_patch()
}

/// The plain instrument `name` with Pop's patch at `level` (its sound's id
/// the same whatever its name: a rename keeps it).
fn at(name: &str, level: f32) -> Snapshot {
    let mut patch = built("Pop");
    patch.level = level;
    let pop = crate::instruments::Layer {
        label: name.to_owned(),
        patch,
        id: crate::instruments::SoundId(0x9),
        link: None,
    };
    Instrument::snapshot(name, Instrument::new(name, vec![pop]).unwrap())
}

/// A plain instrument `by` dB louder.
fn louder(by: f32) -> impl Fn(&mut Instrument) {
    move |i| i.patch_mut(0).unwrap().level += by
}

/// The instrument `name` changed from `from` to `to` by the user's input,
/// in the gesture going on (none: a step of its own).
fn change(h: &mut History, name: &str, (from, to): (f32, f32)) {
    h.note(at(name, from), at(name, to));
    h.close(h.held());
}

const SYNTH: Scope = Scope::Synth;

/// What an undo or a redo puts back.
fn to(turns: Option<Vec<Turn>>) -> Vec<Snapshot> {
    turns.expect("a step").into_iter().map(|t| t.to).collect()
}

/// Steps undone last first, redone in order; a new edit after an undo
/// drops what could be redone; each tab its own timeline; edits in no
/// gesture are a step each.
#[test]
fn steps_undo_and_redo_in_order_and_an_edit_drops_the_redo() {
    let mut h = History::default();
    change(&mut h, "Bell", (0.0, 1.0));
    change(&mut h, "Bell", (1.0, 2.0));
    change(&mut h, "Pluck", (0.0, 2.0));
    assert_eq!(h.depth(SYNTH), (3, 0));
    assert_eq!(h.depth(Scope::Sequencer), (0, 0));
    assert_eq!(to(h.undo(SYNTH)), [at("Pluck", 0.0)]);
    assert_eq!(to(h.undo(SYNTH)), [at("Bell", 1.0)]);
    assert_eq!(to(h.undo(SYNTH)), [at("Bell", 0.0)]);
    assert_eq!(h.undo(SYNTH), None);
    assert_eq!(to(h.redo(SYNTH)), [at("Bell", 1.0)]);
    assert_eq!(h.depth(SYNTH), (1, 2));
    change(&mut h, "Chime", (0.0, 3.0));
    assert_eq!(h.depth(SYNTH), (2, 0));
    assert_eq!(h.redo(SYNTH), None);
    assert_eq!(h.undo(Scope::Sequencer), None);
}

/// A press until it is let go of is one step, whatever it edits (the
/// last change put back first); a key's repeats until it is let go of
/// too, each press of it its own; a step undone and redone takes no more.
#[test]
fn a_gesture_is_one_step() {
    let mut h = History::default();
    h.gesture(Gesture::Press);
    for k in 1..=5 {
        change(&mut h, "Pop", (k as f32 - 1.0, k as f32));
    }
    h.gesture(Gesture::Press);
    change(&mut h, "Bell", (0.0, 1.0));
    assert_eq!(h.depth(SYNTH), (1, 0));
    assert_eq!(to(h.undo(SYNTH)), [at("Bell", 0.0), at("Pop", 0.0)]);
    assert_eq!(to(h.redo(SYNTH)), [at("Pop", 5.0), at("Bell", 1.0)]);
    change(&mut h, "Bell", (1.0, 2.0));
    assert_eq!(h.depth(SYNTH), (2, 0), "a redone step takes no more");
    h.gesture(Gesture::Release);
    for k in 0..3 {
        h.gesture(Gesture::KeyDown);
        change(&mut h, "Pop", (5.0 + k as f32, 6.0 + k as f32));
    }
    h.gesture(Gesture::KeyUp);
    h.gesture(Gesture::KeyDown);
    change(&mut h, "Pop", (8.0, 9.0));
    h.gesture(Gesture::KeyUp);
    assert_eq!(h.depth(SYNTH), (4, 0));
    assert_eq!(to(h.undo(SYNTH)), [at("Pop", 8.0)]);
    assert_eq!(to(h.undo(SYNTH)), [at("Pop", 5.0)]);
}

/// What is not the user's input (closed in no gesture) joins no gesture
/// going on, and no later edit of the gesture joins it.
#[test]
fn what_is_not_input_joins_no_gesture() {
    let mut h = History::default();
    h.gesture(Gesture::Press);
    change(&mut h, "Pop", (0.0, 1.0));
    h.note(at("Bell", 0.0), at("Bell", 1.0));
    h.close(None);
    change(&mut h, "Pop", (1.0, 2.0));
    assert_eq!(h.depth(SYNTH), (3, 0));
    assert_eq!(to(h.undo(SYNTH)), [at("Pop", 1.0)]);
    assert_eq!(to(h.undo(SYNTH)), [at("Bell", 0.0)]);
}

/// A change that ends where it began is none: a drag away and back is no
/// step, and a step it empties goes.
#[test]
fn what_changes_nothing_is_no_step() {
    let mut h = History::default();
    change(&mut h, "Bell", (0.0, 1.0));
    h.gesture(Gesture::Press);
    change(&mut h, "Pop", (0.0, 1.0));
    assert_eq!(h.depth(SYNTH), (2, 0));
    change(&mut h, "Pop", (1.0, 0.0));
    assert_eq!(h.depth(SYNTH), (1, 0), "dragged back: gone");
    h.gesture(Gesture::Release);
    h.note(at("Pop", 0.0), at("Pop", 1.0));
    h.note(at("Pop", 1.0), at("Pop", 0.0));
    h.close(None);
    assert_eq!(h.depth(SYNTH), (1, 0), "an edit and its inverse: none");
    h.undo(SYNTH);
    change(&mut h, "Pop", (3.0, 3.0));
    assert_eq!(h.depth(SYNTH), (0, 1), "nothing changed: the redo kept");
}

/// A timeline keeps its last [`BOUND`] steps: the oldest are forgotten.
#[test]
fn a_timeline_keeps_its_last_steps() {
    let mut h = History::default();
    for k in 0..250 {
        change(&mut h, "Pop", (k as f32, k as f32 + 1.0));
    }
    assert_eq!(h.depth(SYNTH), (BOUND, 0));
    let mut last = None;
    while let Some(back) = h.undo(SYNTH) {
        last = Some(back.into_iter().map(|t| t.to).collect::<Vec<_>>());
    }
    assert_eq!(last.unwrap(), [at("Pop", 50.0)]);
    assert_eq!(h.depth(SYNTH), (0, BOUND));
}

/// The writer's answer to `job`, done.
fn done(job: LibraryJob) -> Answered {
    Answered { job, done: Ok(()) }
}

/// The library's renames and deletes, followed: an item renamed is named
/// anew in its steps (an instrument in the jingles too), one deleted is
/// forgotten with the steps it leaves empty; a failed job changes nothing.
#[test]
fn the_history_follows_the_library() {
    let mut h = History::default();
    change(&mut h, "Mine", (0.0, 1.0));
    change(&mut h, "Bell", (0.0, 1.0));
    let rename = |from: &str, to: &str| ItemJob::Rename {
        from: from.into(),
        to: to.into(),
    };
    h.follow(Some(&Answered {
        job: LibraryJob::Instrument(rename("Mine", "Ours")),
        done: Err("full".into()),
    }));
    h.follow(Some(&done(LibraryJob::Instrument(rename("Mine", "Ours")))));
    let delete = ItemJob::Delete {
        name: "Bell".into(),
    };
    h.follow(Some(&done(LibraryJob::Instrument(delete))));
    assert_eq!(h.depth(SYNTH), (1, 0));
    assert_eq!(to(h.undo(SYNTH)), [at("Ours", 0.0)]);
    // A jingle playing an instrument renamed plays it under its new name.
    let zap = JingleBook::default().get("zap").unwrap().clone();
    let plays = zap.instruments()[0].to_owned();
    let soft = zap.applied(&Edit::note(0, 0, NoteOp::Vel(0.5))).unwrap();
    h.note(Jingle::snapshot("zap", zap), Jingle::snapshot("zap", soft));
    h.close(None);
    h.follow(Some(&done(LibraryJob::Instrument(rename(&plays, "Other")))));
    let back = to(h.undo(Scope::Sequencer));
    let [Snapshot::Jingle { jingle, .. }] = &back[..] else {
        panic!("a jingle");
    };
    assert_eq!(jingle.instruments(), ["Other"]);
}

/// Each of a book's edits is one step of its tab (an edit, an edit set,
/// one dropped, one set back as built); a keep, and what changes nothing,
/// none.
#[test]
fn each_edit_of_a_book_is_one_step() {
    let mut h = History::default();
    let steps = |h: &mut History, scope| {
        h.close(None);
        h.depth(scope).0
    };
    let mut book = InstrumentBook::default();
    let mut two = built("Pop");
    two.level += 2.0;
    book.edit(&mut h, "Pop", louder(1.0));
    assert_eq!(steps(&mut h, SYNTH), 1);
    assert!(book.set(&mut h, "Pop", Instrument::plain("Pop", two)));
    assert_eq!(steps(&mut h, SYNTH), 2);
    book.keep("Pop").unwrap();
    assert_eq!(steps(&mut h, SYNTH), 2, "a keep is none");
    book.edit(&mut h, "Pop", louder(1.0));
    assert_eq!(steps(&mut h, SYNTH), 3);
    assert!(book.discard(&mut h, "Pop"));
    assert_eq!(steps(&mut h, SYNTH), 4);
    assert_eq!(book.revert(&mut h, "Pop"), Some(true));
    assert_eq!(steps(&mut h, SYNTH), 5);
    let as_built = book.get("Pop").unwrap().clone();
    assert!(!book.set(&mut h, "Pop", as_built));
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
    update(state, Action::Gesture(Gesture::KeyDown));
    let fx = update(state, Action::Op(op));
    update(state, Action::Gesture(Gesture::KeyUp));
    fx
}

/// The layer shown's first parameter slid to `share`, one gesture.
fn slide(state: &mut State, share: f32) {
    update(state, Action::Gesture(Gesture::Press));
    synth(state, SynthAction::Slide { knob: 0, share });
    synth(state, SynthAction::SlideEnd);
    update(state, Action::Gesture(Gesture::Release));
}

/// The layer shown: its label and its patch.
fn shown(state: &State) -> (String, Patch) {
    let l = synth_tab::layer(state).unwrap();
    (l.label.clone(), l.patch)
}

/// Bell edited, then Pluck, then Chime selected: an undo takes Pluck's
/// edit back, the next selects Bell and takes its; a redo brings Bell's
/// back. A layer undone is shown on the instrument selected.
#[test]
fn an_undo_selects_what_it_puts_back() {
    let disk = Disk::new("history-reselect");
    let mut state = synth_tab(&disk);
    synth(&mut state, SynthAction::Pick("Bell".into()));
    slide(&mut state, 0.2);
    let bell = shown(&state).1;
    synth(&mut state, SynthAction::Pick("Pluck".into()));
    slide(&mut state, 0.7);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    key(&mut state, Op::Undo);
    assert_eq!(shown(&state), ("Pluck".into(), built("Pluck")));
    assert_eq!(state.synth.instrument.as_deref(), Some("Pluck"));
    key(&mut state, Op::Undo);
    assert_eq!(shown(&state), ("Bell".into(), built("Bell")));
    assert_eq!(state.instruments.status("Bell"), Status::AsBuilt);
    key(&mut state, Op::Redo);
    assert_eq!(shown(&state), ("Bell".into(), bell));
    // A layer of the instrument selected: shown.
    synth(&mut state, SynthAction::Pick("Brass".into()));
    synth(&mut state, SynthAction::Layer(0));
    slide(&mut state, 0.4);
    synth(&mut state, SynthAction::Layer(1));
    key(&mut state, Op::Undo);
    assert_eq!(state.synth.instrument.as_deref(), Some("Brass"));
    let pd = crate::instruments::built_in("Brass").unwrap().layers()[0].clone();
    assert_eq!(shown(&state), (pd.label, pd.patch));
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
    state.side = Side::Mixer;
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
    assert_eq!(state.instruments.status("Pop"), Status::AsBuilt);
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
    assert_eq!(state.instruments.status("Pop"), Status::AsBuilt);
    key(&mut state, Op::Undo);
    assert_eq!(state.instruments.status("Pop"), Status::Edited);
    assert_eq!(state.instruments.kept("Pop"), None, "the file stays gone");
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
/// `ctrl+y`), on the Synth tab and the Sequencer's grid alike, never a
/// text field's (typing the search, `ctrl+z` is no undo); the lyrics
/// editor's rows bind the same keys to the same undo and redo.
#[test]
fn undo_keys_hold_on_a_tab_but_not_while_typing() {
    let disk = Disk::new("history-keys");
    let undo_keys = |state: &State, undo: Op, redo: Op| {
        assert_eq!(lookup(state, Key::ctrl('z')), Some(Meaning::Op(undo)));
        for k in [Key::ctrl_shift('z'), Key::ctrl('y')] {
            assert_eq!(lookup(state, k), Some(Meaning::Op(redo)), "{k:?}");
        }
    };
    let mut state = synth_tab(&disk);
    undo_keys(&state, Op::Undo, Op::Redo);
    key(&mut state, Op::Filter);
    assert!(synth_tab::searching(&state));
    for k in [Key::ctrl('z'), Key::ctrl_shift('z'), Key::ctrl('y')] {
        assert_eq!(lookup(&state, k), None, "{k:?}");
    }
    assert_eq!(lookup(&state, Key::ctrl('c')), Some(Meaning::Op(Op::Quit)));
    let mut state = disk.state(Side::Sequencer);
    key(&mut state, Op::Open);
    assert!(crate::core::sequencer::has_keys(&state));
    undo_keys(&state, Op::Undo, Op::Redo);
    // The lyrics editor's rows (its keys alone, none from anywhere) are the
    // same undo and redo: the editor is a scope of the one history.
    let editor = |key: Key| {
        (KEYMAP.iter())
            .find(|b| b.context == Context::LyricsEditor && b.keys.contains(&key))
            .map(|b| b.op)
    };
    assert_eq!(editor(Key::ctrl('z')), Some(Op::Undo));
    for k in [Key::ctrl_shift('z'), Key::ctrl('y')] {
        assert_eq!(editor(k), Some(Op::Redo), "{k:?}");
    }
}

/// While a widget holds the pointer's press (a slider, a note), undo and
/// redo wait for it to be let go of, and say so: before it edited
/// anything, and after its edits cancelled out too. A plain press (a
/// button's click) holds nothing.
#[test]
fn undo_waits_for_a_drag_to_be_let_go_of() {
    let disk = Disk::new("history-drag");
    let mut state = synth_tab(&disk);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    slide(&mut state, 0.2);
    let slid = shown(&state).1;
    let refused =
        |state: &State| (state.message.as_ref()).is_some_and(|m| m.text.contains("Let go first"));
    update(&mut state, Action::Gesture(Gesture::Hold));
    key(&mut state, Op::Undo);
    assert!(
        refused(&state) && shown(&state).1 == slid,
        "nothing edited yet"
    );
    synth(
        &mut state,
        SynthAction::Slide {
            knob: 0,
            share: 0.8,
        },
    );
    synth(
        &mut state,
        SynthAction::Slide {
            knob: 0,
            share: 0.2,
        },
    );
    state.message = None;
    key(&mut state, Op::Undo);
    assert!(
        refused(&state) && shown(&state).1 == slid,
        "edits cancelled out"
    );
    update(&mut state, Action::Gesture(Gesture::Release));
    update(&mut state, Action::Gesture(Gesture::Press));
    key(&mut state, Op::Undo);
    assert_ne!(shown(&state).1, slid, "a plain press holds nothing");
}

/// Save as drops the original's edits as it is confirmed, one step;
/// undone, they come back.
#[test]
fn save_as_drops_the_edits_as_it_is_asked() {
    let disk = Disk::new("history-save-as");
    let mut state = synth_tab(&disk);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    slide(&mut state, 0.3);
    let edited = shown(&state).1;
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    for c in " two".chars() {
        update(&mut state, Action::Type(c));
    }
    synth(&mut state, SynthAction::Confirm);
    assert_eq!(
        state.instruments.status("Pop"),
        Status::AsBuilt,
        "dropped at once"
    );
    assert_eq!(state.history.depth(SYNTH), (2, 0));
    synth(&mut state, SynthAction::Pick("Chime".into()));
    key(&mut state, Op::Undo);
    assert_eq!(plain(&state, "Pop"), Some(edited));
}

/// `name` written over the prompt's.
fn write(state: &mut State, name: &str) {
    while (state.synth.header.prompt.as_ref()).is_some_and(|p| !p.text.is_empty()) {
        key(state, Op::Erase);
    }
    for c in name.chars() {
        update(state, Action::Type(c));
    }
}

/// The user's own instrument `name` made (on the disk), selected.
fn make(disk: &mut Disk, state: &mut State, name: &str) {
    key(state, Op::SynthNew);
    write(state, name);
    let fx = key(state, Op::Accept);
    disk.run(state, fx);
    assert_eq!(state.synth.instrument.as_deref(), Some(name));
}

/// An instrument renamed: its steps follow it (undone under its new
/// name). One deleted: its steps are forgotten, so a new one under its
/// name is not touched. One gone without the history told: passed over,
/// and said.
#[test]
fn undo_follows_renames_and_deletes() {
    let mut disk = Disk::new("history-rename");
    let mut state = synth_tab(&disk);
    make(&mut disk, &mut state, "Glow");
    let made = shown(&state).1;
    slide(&mut state, 0.7);
    let fx = key(&mut state, Op::SynthSave);
    disk.run(&mut state, fx);
    key(&mut state, Op::SynthRename);
    write(&mut state, "Glimmer");
    let fx = key(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    key(&mut state, Op::Undo);
    assert_eq!(plain(&state, "Glimmer"), Some(made));
    assert!(state
        .message
        .as_ref()
        .unwrap()
        .text
        .contains("Undone: Glimmer"));
    // Deleted, then made again under its name: nothing of the old one.
    key(&mut state, Op::Redo);
    let fx = key(&mut state, Op::SynthSave);
    disk.run(&mut state, fx);
    key(&mut state, Op::SynthDelete);
    let fx = key(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(state.history.depth(SYNTH), (0, 0));
    make(&mut disk, &mut state, "Glimmer");
    let again = shown(&state).1;
    key(&mut state, Op::Undo);
    assert_eq!(plain(&state, "Glimmer"), Some(again));
    assert_eq!(state.message.as_ref().unwrap().text, "Nothing to undo");
    // Gone from the disk behind the history's back: passed over.
    slide(&mut state, 0.4);
    disk.libraries.instruments.delete("Glimmer").unwrap();
    update(
        &mut state,
        Action::LibraryChanged(Box::new(disk.libraries.reloaded())),
    );
    key(&mut state, Op::Undo);
    let said = &state.message.as_ref().unwrap().text;
    assert_eq!(said, "Glimmer is no longer in the library");
}

/// An instrument a jingle plays renamed: undoing the jingle's edit puts
/// it back playing the instrument under its new name.
#[test]
fn undo_of_a_jingle_follows_its_instrument_renamed() {
    let mut disk = Disk::new("history-instrument-renamed");
    let bell = disk.libraries.instruments.items().get("Chime").unwrap();
    disk.libraries
        .instruments
        .save_as("My Bell", &bell)
        .unwrap();
    let text = "lands = \"now\"\n[[track]]\nkind = \"notes\"\ninstrument = \"My Bell\"\nnotes = [{ degree = 1 }]\n";
    let ding = Jingle::read("ding", text).unwrap();
    disk.libraries.jingles.save_as("ding", &ding).unwrap();
    let mut state = disk.state(Side::Sequencer);
    let seq = |state: &mut State, a: SeqAction| update(state, Action::Sequencer(a));
    seq(&mut state, SeqAction::Jingle("ding".into()));
    let soft = Edit::note(0, 0, NoteOp::Vel(0.5));
    seq(&mut state, SeqAction::Grid(GridAction::Edit(soft)));
    let fx = key(&mut state, Op::SeqLibrary(Ask::Save));
    disk.run(&mut state, fx);
    state.side = Side::Synth;
    synth(&mut state, SynthAction::Pick("My Bell".into()));
    key(&mut state, Op::SynthRename);
    write(&mut state, "Our Bell");
    let fx = key(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    state.side = Side::Sequencer;
    key(&mut state, Op::Undo);
    let back = state.jingles.get("ding").unwrap();
    assert_eq!(back.instruments(), ["Our Bell"]);
    assert_eq!(
        back.applied(&Edit::note(0, 0, NoteOp::Vel(0.5)))
            .unwrap()
            .instruments(),
        ["Our Bell"]
    );
    assert_eq!(state.jingles.status("ding"), Status::KeptEdited);
}

/// A track added or taken away (a jingle's tracks are not moved), undone
/// and redone: the tracks
/// muted and soloed (by place) and the track chosen are let go of, never
/// left on the wrong tracks; an edit of one track keeps them.
#[test]
fn undoing_tracks_lets_go_of_the_mutes_and_solos() {
    let disk = Disk::new("history-tracks");
    let mut state = disk.state(Side::Sequencer);
    let seq = |state: &mut State, a: SeqAction| update(state, Action::Sequencer(a));
    seq(&mut state, SeqAction::Jingle("stinger-x32".into()));
    let listen = |state: &mut State| {
        use crate::core::sequencer::preview::Listen;
        seq(state, SeqAction::Listen(Listen::Mute(1)));
        seq(state, SeqAction::Listen(Listen::Solo(3)));
        seq(state, SeqAction::Grid(GridAction::Track(Some(2))));
    };
    let clear = |state: &State| {
        let h = &state.sequencer.hearing;
        (h.muted, h.soloed, state.sequencer.track) == (0, 0, None)
    };
    let edits = [
        Edit::Add {
            instrument: crate::core::sequencer::library::FIRST_INSTRUMENT.into(),
        },
        Edit::track(0, TrackOp::Remove),
    ];
    for edit in edits {
        seq(&mut state, SeqAction::Grid(GridAction::Edit(edit.clone())));
        for op in [Op::Undo, Op::Redo] {
            listen(&mut state);
            key(&mut state, op);
            assert!(clear(&state), "{edit:?} {op:?}");
        }
    }
    // One track's note: the mutes and solos stay.
    listen(&mut state);
    seq(
        &mut state,
        SeqAction::Grid(GridAction::Edit(Edit::note(2, 0, NoteOp::Vel(0.5)))),
    );
    key(&mut state, Op::Undo);
    assert!(state.sequencer.hearing.muted(1));
    assert_eq!(state.sequencer.track, Some(2));
}
