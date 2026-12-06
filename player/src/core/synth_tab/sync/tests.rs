use super::super::*;
use crate::core::header::Desk;
use crate::core::keymap::{contexts, Context};
use crate::core::test_disk::Disk;
use crate::core::{update, Action};
use crate::instruments::{built_in_patch, Instrument, Layer};
use crate::store::library::{ItemJob, LibraryJob};

fn synth(state: &mut State, a: SynthAction) -> Vec<Effect> {
    update(state, Action::Synth(a))
}

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

/// The layer labelled `label` of the instrument `name` shown and edited:
/// its first parameter set `share` of its way.
fn edit(state: &mut State, name: &str, label: &str, share: f32) {
    synth(state, SynthAction::Pick(name.into()));
    let k = (instrument(state).unwrap().layers().iter())
        .position(|l| l.label == label)
        .unwrap();
    synth(state, SynthAction::Layer(k));
    synth(state, SynthAction::Slide { knob: 0, share });
    synth(state, SynthAction::SlideEnd);
    assert!(state.instruments.status(name).is_edited(), "{name} edited");
}

/// The instrument `name` as the book has it.
fn get(state: &State, name: &str) -> Instrument {
    state.instruments.get(name).unwrap().clone()
}

/// The layer labelled `label` of the instrument `name`.
fn sound(state: &State, name: &str, label: &str) -> Layer {
    get(state, name).layer(label).unwrap().clone()
}

/// The names of the instruments the save job among `fx` writes, in its
/// order (one: a Save alone).
fn written(fx: &[Effect]) -> Vec<String> {
    let jobs: Vec<&LibraryJob> = (fx.iter())
        .filter_map(|e| match e {
            Effect::Library(job) => Some(&**job),
            _ => None,
        })
        .collect();
    match jobs.as_slice() {
        [LibraryJob::Instrument(ItemJob::Save { items })] => {
            items.iter().map(|(n, _)| n.clone()).collect()
        }
        other => panic!("not a save: {other:?}"),
    }
}

/// The plain instrument `name`, a sound of its own on the built-in
/// `like`'s patch.
fn plain(name: &str, like: &str) -> Instrument {
    let patch = built_in_patch(like).unwrap();
    Instrument::new(name, vec![Layer::new(name, patch)]).unwrap()
}

/// `layers`' copies as the instrument `name`.
fn of_copies(name: &str, layers: &[Layer]) -> Instrument {
    Instrument::new(name, layers.iter().map(Layer::copy).collect()).unwrap()
}

/// A and B; C holds copies of A and B; D holds copies of C's layers,
/// linked to A's and B's sounds, not C's. Saving an edit of A, updating
/// its copies, updates C's copy and D's; saving an edit of D's copy of A,
/// updating the original, updates A and then C's copy, each file once. A
/// copy of C's copy kept as its own links to C's sound.
#[test]
fn copies_of_copies_link_to_the_originals_and_sync_both_ways() {
    let mut disk = Disk::new("sync-abcd");
    let a = plain("A", "Chime");
    let b = plain("B", "Pop");
    let c = of_copies("C", &[a.layers()[0].clone(), b.layers()[0].clone()]);
    let d = of_copies("D", c.layers());
    for (name, i) in [("A", &a), ("B", &b), ("C", &c), ("D", &d)] {
        disk.libraries.instruments.save_as(name, i).unwrap();
    }
    let mut state = disk.state(Side::Synth);
    let (a_id, b_id) = (sound(&state, "A", "A").id, sound(&state, "B", "B").id);
    let d_a = sound(&state, "D", "A").id;
    // D's layers link to A's and B's sounds, not to C's.
    assert_eq!(sound(&state, "D", "A").linked_to(), Some(a_id));
    assert_eq!(sound(&state, "D", "B").linked_to(), Some(b_id));
    assert_ne!(
        sound(&state, "D", "A").linked_to(),
        Some(sound(&state, "C", "A").id)
    );
    // A edited and saved, its copies updated: C's and D's.
    edit(&mut state, "A", "A", 0.2);
    let fx = op(&mut state, Op::SynthSave);
    assert!(written_none(&fx), "asked first");
    let asked = state.synth.header.prompt.clone().unwrap();
    assert_eq!(asked.ask, Ask::Save);
    assert_eq!(contexts(&state)[0], Context::SynthName);
    let q = InstrumentLibrary::save_ask(&state, "A").unwrap();
    assert_eq!(
        q.question,
        "Save A: update its copies too, or leave them as they are? Its sounds have copies in C and D."
    );
    assert_eq!((q.answer, q.other), ("Update copies", "Only this one"));
    let fx = op(&mut state, Op::Accept);
    assert_eq!(written(&fx), ["A", "C", "D"]);
    let said = &state.message.as_ref().unwrap().text;
    assert_eq!(said, "A: saved; 2 sounds updated in C and D");
    disk.run(&mut state, fx);
    let a_patch = sound(&state, "A", "A").patch;
    assert_eq!(sound(&state, "C", "A").patch, a_patch);
    assert_eq!(sound(&state, "D", "A").patch, a_patch);
    assert_eq!(sound(&state, "D", "A").label, "A", "label kept");
    assert_eq!(sound(&state, "D", "A").id, d_a, "id kept");
    // D's copy of A edited and saved, the original updated: A, then C's
    // copy; each file once.
    edit(&mut state, "D", "A", 0.7);
    op(&mut state, Op::SynthSave);
    let q = InstrumentLibrary::save_ask(&state, "D").unwrap();
    assert_eq!(
        q.question,
        "Save D: update the original and its other copies, or keep it as D's own? Its A is a copy of A's."
    );
    let fx = synth(&mut state, SynthAction::Confirm);
    assert_eq!(written(&fx), ["D", "A", "C"]);
    disk.run(&mut state, fx);
    let d_patch = sound(&state, "D", "A").patch;
    assert_ne!(d_patch, a_patch);
    assert_eq!(sound(&state, "A", "A").patch, d_patch);
    assert_eq!(sound(&state, "C", "A").patch, d_patch);
    // C's copy of A edited and kept as C's own (the other answer): a copy of
    // it made then links to C's sound.
    edit(&mut state, "C", "A", 0.4);
    op(&mut state, Op::SynthSave);
    let fx = op(&mut state, Op::AcceptOther);
    assert_eq!(written(&fx), ["C"]);
    disk.run(&mut state, fx);
    let own = sound(&state, "C", "A");
    assert!(own.link.unwrap().own);
    assert_eq!(own.copied_from(), Some(a_id), "the link stays");
    assert_ne!(sound(&state, "A", "A").patch, own.patch, "A left as it was");
    disk.libraries
        .instruments
        .save_as("E", &plain("E", "Air"))
        .unwrap();
    let fresh = disk.libraries.reloaded();
    update(&mut state, Action::LibraryChanged(Box::new(fresh)));
    synth(&mut state, SynthAction::Pick("E".into()));
    synth(&mut state, SynthAction::Layers(LayerAsk::Add));
    synth(
        &mut state,
        SynthAction::LayerChoose(LayerChoice::Instrument("C".into())),
    );
    let e = get(&state, "E");
    assert_eq!(e.layer("A").unwrap().linked_to(), Some(own.id));
    assert_eq!(e.layer("B").unwrap().linked_to(), Some(b_id));
}

/// Whether `fx` asks the library nothing.
fn written_none(fx: &[Effect]) -> bool {
    !fx.iter().any(|e| matches!(e, Effect::Library(_)))
}

/// A copy in an instrument with unsaved edits is passed over, and the
/// question and the notice say so; with only such copies, nothing is asked.
/// A copy kept as its own is never reached.
#[test]
fn copies_with_unsaved_edits_and_own_copies_are_passed_over() {
    let mut disk = Disk::new("sync-skip");
    let a = plain("A", "Chime");
    let lib = &mut disk.libraries.instruments;
    lib.save_as("A", &a).unwrap();
    lib.save_as("Busy", &of_copies("Busy", a.layers())).unwrap();
    lib.save_as("Fine", &of_copies("Fine", a.layers())).unwrap();
    let mut own = of_copies("Mine", a.layers());
    let mut layers = own.layers().to_vec();
    layers[0].link.as_mut().unwrap().own = true;
    own = Instrument::new("Mine", layers).unwrap();
    lib.save_as("Mine", &own).unwrap();
    let mut state = disk.state(Side::Synth);
    let mine = sound(&state, "Mine", "Mine").patch;
    edit(&mut state, "Busy", "Busy", 0.9);
    edit(&mut state, "A", "A", 0.3);
    op(&mut state, Op::SynthSave);
    let q = state.synth.header.prompt.clone().unwrap().save.unwrap();
    assert_eq!(
        q.question,
        "Save A: update its copies too, or leave them as they are? Its sounds have copies in Fine.",
        "what is passed over is said after the save"
    );
    let fx = op(&mut state, Op::Accept);
    assert_eq!(written(&fx), ["A", "Fine"]);
    let said = &state.message.as_ref().unwrap().text;
    assert!(
        said.contains("left with their unsaved edits: Busy"),
        "{said}"
    );
    disk.run(&mut state, fx);
    assert_eq!(sound(&state, "Mine", "Mine").patch, mine);
    assert!(state.instruments.status("Busy").is_edited());
    // Only copies with unsaved edits left: saved at once, said.
    edit(&mut state, "Fine", "Fine", 0.6);
    edit(&mut state, "A", "A", 0.1);
    let fx = op(&mut state, Op::SynthSave);
    assert!(state.synth.header.prompt.is_none(), "nothing to ask");
    assert_eq!(written(&fx), ["A"]);
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.contains("Busy and Fine"), "{said}");
}

/// A copy whose original is deleted stands alone: its save asks nothing
/// and it keeps its link.
#[test]
fn a_copy_of_a_deleted_original_is_saved_alone() {
    let mut disk = Disk::new("sync-gone");
    let a = plain("A", "Chime");
    disk.libraries.instruments.save_as("A", &a).unwrap();
    disk.libraries
        .instruments
        .save_as("C", &of_copies("C", a.layers()))
        .unwrap();
    disk.libraries.instruments.delete("A").unwrap();
    let mut state = disk.state(Side::Synth);
    edit(&mut state, "C", "C", 0.5);
    let fx = op(&mut state, Op::SynthSave);
    assert!(state.synth.header.prompt.is_none());
    assert_eq!(written(&fx), ["C"]);
    disk.run(&mut state, fx);
    assert_eq!(sound(&state, "C", "C").linked_to(), Some(a.layers()[0].id));
}

/// A copy in a built-in instrument is updated as a save of it would: the
/// user's file written over the built-in one.
#[test]
fn a_copy_in_a_built_in_instrument_is_written_over_it() {
    let mut disk = Disk::new("sync-built-in");
    let mut state = disk.state(Side::Synth);
    // Chime's copy in a new instrument, edited and saved: Chime updated.
    disk.libraries
        .instruments
        .save_as("Mine", &plain("Mine", "Pop"))
        .unwrap();
    let fresh = disk.libraries.reloaded();
    update(&mut state, Action::LibraryChanged(Box::new(fresh)));
    synth(&mut state, SynthAction::Pick("Mine".into()));
    synth(&mut state, SynthAction::Layers(LayerAsk::Add));
    synth(
        &mut state,
        SynthAction::LayerChoose(LayerChoice::Instrument("Chime".into())),
    );
    let fx = op(&mut state, Op::SynthSave);
    assert_eq!(
        written(&fx),
        ["Mine"],
        "a new copy as its original is: nothing asked"
    );
    disk.run(&mut state, fx);
    edit(&mut state, "Mine", "Chime", 0.8);
    op(&mut state, Op::SynthSave);
    let fx = op(&mut state, Op::Accept);
    assert_eq!(written(&fx), ["Mine", "Chime"]);
    disk.run(&mut state, fx);
    let entry = state.catalog.shelf.entry("Chime").unwrap();
    assert_eq!(entry.origin, crate::library::Origin::Edited);
    assert_eq!(
        sound(&state, "Chime", "Chime").patch,
        sound(&state, "Mine", "Chime").patch
    );
}

/// The question at its longest (long names, many instruments both ways)
/// stays within its three lines: its lists capped, its names cut short.
#[test]
fn the_question_at_its_longest_fits_the_header() {
    use super::super::sync::{question, LONGEST};
    use crate::instruments::links::{Plan, Reach, Role};
    let long = |k: usize| format!("{k} {}", "Wide Instrument Name ".repeat(8));
    let reach = |k: usize, role: Role| Reach {
        label: long(k),
        role,
        original: long(100 + k),
        instruments: (0..9).map(|j| long(200 + 10 * k + j)).collect(),
    };
    let mut plan = Plan::default();
    plan.reaches = (0..8)
        .map(|k| reach(k, if k % 2 == 0 { Role::Down } else { Role::Up }))
        .collect();
    let q = question(&long(999), &plan).unwrap();
    assert!(
        q.question.chars().count() <= LONGEST,
        "{}: {}",
        q.question.len(),
        q.question
    );
    assert!(q.question.contains("others"), "{}", q.question);
    plan.reaches.retain(|r| r.role == Role::Up);
    let q = question(&long(999), &plan).unwrap();
    assert!(q.question.chars().count() <= LONGEST, "{}", q.question);
}
/// Two layers copying one original, edited apart: nothing is asked (the
/// family cannot take both), it is saved alone, its copies left linked,
/// and why is said.
#[test]
fn two_copies_of_one_original_edited_apart_save_alone() {
    let mut disk = Disk::new("sync-clash");
    let a = plain("A", "Chime");
    let mut two = a.layers()[0].copy();
    two.label = "Again".to_owned();
    let both = Instrument::new("Two", vec![a.layers()[0].copy(), two]).unwrap();
    disk.libraries.instruments.save_as("A", &a).unwrap();
    disk.libraries.instruments.save_as("Two", &both).unwrap();
    let mut state = disk.state(Side::Synth);
    let original = sound(&state, "A", "A").patch;
    edit(&mut state, "Two", "A", 0.3);
    edit(&mut state, "Two", "Again", 0.6);
    let fx = op(&mut state, Op::SynthSave);
    assert!(state.synth.header.prompt.is_none(), "nothing asked");
    assert_eq!(written(&fx), ["Two"]);
    let said = state.message.as_ref().unwrap().text.clone();
    assert_eq!(
        said,
        "Two: saved; its A and Again are copies of one sound, edited apart, so none of \
         its copies elsewhere was updated: they are left as they are"
    );
    disk.run(&mut state, fx);
    assert!(!state.instruments.status("Two").is_edited());
    assert_eq!(sound(&state, "A", "A").patch, original);
    assert!(
        sound(&state, "Two", "Again").linked_to().is_some(),
        "still linked"
    );
}
/// The prompt keeps the question it was opened with: a change meanwhile
/// that leaves nothing to update does not empty it (the answer plans the
/// save afresh).
#[test]
fn the_prompt_keeps_its_question() {
    use crate::view::header::PromptView;
    let mut disk = Disk::new("sync-prompt");
    let a = plain("A", "Chime");
    disk.libraries.instruments.save_as("A", &a).unwrap();
    disk.libraries
        .instruments
        .save_as("C", &of_copies("C", a.layers()))
        .unwrap();
    let mut state = disk.state(Side::Synth);
    edit(&mut state, "A", "A", 0.3);
    op(&mut state, Op::SynthSave);
    let prompt = state.synth.header.prompt.clone().unwrap();
    let asked = PromptView::of::<InstrumentLibrary>(&state, &prompt, "instrument").question();
    // C edited meanwhile: the save would now reach nothing.
    let mut c = get(&state, "C");
    c.patch_mut(0).unwrap().level += 1.0;
    state.instruments.put("C", c);
    assert!(InstrumentLibrary::save_ask(&state, "A").is_none());
    let view = PromptView::of::<InstrumentLibrary>(&state, &prompt, "instrument");
    assert_eq!(view.question(), asked);
    assert_eq!(view.answer(), "Update copies");
    let fx = op(&mut state, Op::Accept);
    assert_eq!(written(&fx), ["A"], "planned afresh: C passed over");
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.ends_with("left with their unsaved edits: C"), "{said}");
}
