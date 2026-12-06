use super::*;
use crate::core::book::Status;
use crate::core::history::Scope;
use crate::core::keymap::{contexts, Context};
use crate::core::test_disk::Disk;
use crate::core::{update, Action, Side};
use crate::store::library::{ItemJob, LibraryJob};

use super::super::SynthAction;

fn tab(disk: &Disk) -> State {
    disk.state(Side::Synth)
}

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

fn synth(state: &mut State, a: SynthAction) -> Vec<Effect> {
    update(state, Action::Synth(a))
}

fn pick(state: &mut State, name: &str) {
    synth(state, SynthAction::Pick(name.into()));
}

/// The labels of the instrument selected's layers, as edited.
fn names(state: &State) -> Vec<String> {
    instrument(state).map_or_else(Vec::new, Instrument::labels)
}

/// The layer shown's label.
fn shown_name(state: &State) -> String {
    layer(state).unwrap().label.clone()
}

/// The layer shown's patch.
fn shown_patch(state: &State) -> Patch {
    layer(state).unwrap().patch
}

/// `text` typed into what has the keys.
fn type_in(state: &mut State, text: &str) {
    for c in text.chars() {
        update(state, Action::Type(c));
    }
}

/// The layer shown edited: its first parameter a little way along.
fn nudge(state: &mut State) {
    let slide = SynthAction::Slide {
        knob: 0,
        share: 0.123,
    };
    synth(state, slide);
    synth(state, SynthAction::SlideEnd);
}

/// The instrument `name` chosen from the list open.
fn choose(state: &mut State, name: &str) {
    let choice = LayerChoice::Instrument(name.into());
    synth(state, SynthAction::LayerChoose(choice));
}

/// The instrument `name` added as a layer (the list opened, it chosen).
fn add(state: &mut State, name: &str) {
    op(state, Op::SynthAddLayer);
    choose(state, name);
}

fn jobs(fx: &[Effect]) -> Vec<&LibraryJob> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Library(job) => Some(&**job),
            _ => None,
        })
        .collect()
}

fn said(state: &State) -> String {
    state
        .message
        .as_ref()
        .map(|m| m.text.clone())
        .unwrap_or_default()
}

fn undos(state: &State) -> usize {
    state.history.depth(Scope::Synth).0
}

/// `+` opens the list (its keys alone: typed, it searches): a new layer
/// first, then every other instrument of the library, a layered one too;
/// a layer chosen is shown, the layers in their order by label. A new
/// layer is a patch on the engine shown at its defaults, labelled after
/// it, struck, shown and edited as any. Saved: one job, the instrument
/// whole, written over the built-in one; As built takes it back, `ctrl+z`
/// brings the edit back.
#[test]
fn a_layer_is_added_to_a_built_in_instrument_and_set_back_as_built() {
    let mut disk = Disk::new("layers-add");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    op(&mut state, Op::SynthAddLayer);
    assert_eq!(contexts(&state)[0], Context::SynthPick);
    let all = options(&state);
    assert_eq!(all[0].choice, LayerChoice::New);
    let offered: Vec<&str> = all[1..].iter().map(|o| o.said.as_str()).collect();
    assert!(!offered.contains(&"Brass"), "itself");
    assert!(offered.contains(&"Low") && offered.contains(&"Bell"));
    type_in(&mut state, "bell");
    let found = shown_options(&state);
    assert!(found.iter().all(|o| o.said.to_lowercase().contains("bell")));
    op(&mut state, Op::Accept);
    assert_eq!(state.synth.picking, None);
    assert_eq!(names(&state), ["Bell", "BrassPd", "BrassSaw"]);
    assert_eq!(shown_name(&state), "Bell");
    assert_eq!(state.instruments.status("Brass"), Status::Edited);
    // A new layer: on the engine shown, at its defaults, labelled after it.
    let engine = shown_patch(&state).engine.engine();
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    assert_eq!(shown_name(&state), engine);
    assert_eq!(
        shown_patch(&state),
        Patch::new(AnyParams::of_engine(engine).unwrap())
    );
    assert_eq!(names(&state).len(), 4);
    nudge(&mut state);
    let edited = shown_patch(&state);
    // The ▶ of the layer shown.
    let fx = synth(&mut state, SynthAction::LayerSolo);
    let solo = Bench::Tap {
        what: Struck::Patches(vec![edited]),
        note: LOW,
    };
    assert_eq!(fx, [Effect::Bench(solo)]);
    // Saved: one job, the instrument whole, over the built-in one.
    let brass = instrument(&state).unwrap().clone();
    let fx = op(&mut state, Op::SynthSave);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Instrument(ItemJob::Save {
            name: "Brass".into(),
            item: brass.clone(),
        })]
    );
    disk.run(&mut state, fx);
    let items = disk.libraries.instruments.items();
    assert_eq!(items.get("Brass"), Some(brass.clone()));
    assert_eq!(state.instruments.status("Brass"), Status::Kept);
    assert_eq!(
        state.catalog.shelf.entry("Brass").unwrap().origin,
        Origin::Edited
    );
    assert!(state.catalog.shelf.entry(engine).is_none(), "no helper");
    // As built: the built-in layers again; undone, an edit again.
    op(&mut state, Op::SynthDelete);
    let fx = op(&mut state, Op::Accept);
    let revert = LibraryJob::Instrument(ItemJob::Revert {
        name: "Brass".into(),
    });
    assert_eq!(jobs(&fx), [&revert]);
    disk.run(&mut state, fx);
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    assert!(!disk
        .libraries
        .instruments
        .folder()
        .join("Brass.txt")
        .exists());
    op(&mut state, Op::Undo);
    assert_eq!(instrument(&state), Some(&brass));
    assert_eq!(state.instruments.status("Brass"), Status::Edited);
}

/// An instrument's layers taken from another are a copy of it as it was:
/// the other edited (and saved) since, the copy is as it was copied; a
/// layered one's every layer comes, its labels its own, one taken
/// numbered.
#[test]
fn a_layer_added_from_another_instrument_is_a_copy() {
    let mut disk = Disk::new("layers-copy");
    let mut state = tab(&disk);
    pick(&mut state, "Bell");
    let bell = shown_patch(&state);
    pick(&mut state, "Chime");
    add(&mut state, "Bell");
    assert_eq!(names(&state), ["Bell", "Chime"]);
    // Bell edited and saved: the copy in Chime is as it was.
    pick(&mut state, "Bell");
    nudge(&mut state);
    let fx = op(&mut state, Op::SynthSave);
    disk.run(&mut state, fx);
    assert_ne!(shown_patch(&state), bell);
    pick(&mut state, "Chime");
    let chime = instrument(&state).unwrap();
    assert_eq!(chime.layer("Bell").unwrap().patch, bell);
    // A layered one: every layer of it; a label taken numbered.
    add(&mut state, "Brass");
    assert_eq!(names(&state), ["Bell", "BrassPd", "BrassSaw", "Chime"]);
    assert_eq!(shown_name(&state), "BrassPd");
    add(&mut state, "Bell");
    assert_eq!(
        names(&state),
        ["Bell", "Bell 2", "BrassPd", "BrassSaw", "Chime"]
    );
    assert_eq!(shown_name(&state), "Bell 2");
    // No instrument is made for a layer.
    assert!(state.catalog.shelf.entry("Chime 1").is_none());
}

/// Taken out and swapped, each one step of the tab's history, the layer it
/// changed shown; taken out down to one, the instrument is plain again
/// (its layer labelled as it, its file a patch alone); the last layer
/// stays; Discard edits drops them all, one step too.
#[test]
fn layers_are_taken_out_and_swapped_one_undo_step_each() {
    let mut disk = Disk::new("layers-edit");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    let at = undos(&state);
    op(&mut state, Op::SynthAtom(1));
    assert_eq!(shown_name(&state), "BrassSaw");
    op(&mut state, Op::SynthRemoveLayer);
    assert_eq!(names(&state), ["Brass"], "plain: labelled as it");
    assert_eq!(undos(&state), at + 1);
    assert!(!can(&state)[2], "the last layer stays");
    op(&mut state, Op::SynthRemoveLayer);
    assert!(
        said(&state).contains("last layer stays"),
        "{}",
        said(&state)
    );
    assert_eq!(undos(&state), at + 1);
    // Swapped: the layer shown for another's.
    op(&mut state, Op::SynthReplaceLayer);
    choose(&mut state, "Bell");
    assert_eq!(names(&state), ["Brass"]);
    let bell = crate::instruments::built_in_patch("Bell").unwrap();
    assert_eq!(shown_patch(&state), bell);
    assert_eq!(undos(&state), at + 2);
    // Each undone in turn, the layer it changed shown; redone.
    op(&mut state, Op::Undo);
    assert_eq!(shown_patch(&state).engine.engine(), "phase");
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    assert_eq!(shown_name(&state), "BrassPd", "labelled as Brass before");
    assert_eq!(state.instruments.status("Brass"), Status::AsBuilt);
    op(&mut state, Op::Redo);
    op(&mut state, Op::Redo);
    assert_eq!(shown_patch(&state), bell);
    // Saved plain: its file a patch alone.
    let fx = op(&mut state, Op::SynthSave);
    disk.run(&mut state, fx);
    let file = disk.libraries.instruments.folder().join("Brass.txt");
    let text = std::fs::read_to_string(file).unwrap();
    assert!(!text.contains("layer "), "{text}");
    assert_eq!(names(&state), ["Brass"]);
    assert_eq!(state.instruments.status("Brass"), Status::Kept);
    // Discard edits: as kept, one step.
    add(&mut state, "Air");
    let fx = op(&mut state, Op::SynthDiscard);
    assert!(jobs(&fx).is_empty());
    assert_eq!(names(&state), ["Brass"]);
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["Air", "Brass"]);
}

/// A plain instrument of the user's own takes a layer as any: one edit,
/// saved as one file of two sections; no instrument is made for its
/// layers. A choice that is no longer one (the instrument itself, one gone)
/// is refused; the list closes with another instrument selected or the
/// tab left.
#[test]
fn a_plain_instrument_of_the_user_s_takes_layers_and_choices_are_checked() {
    let mut disk = Disk::new("layers-make");
    let chime = disk.libraries.instruments.items().get("Chime").unwrap();
    disk.libraries
        .instruments
        .save_as("Glow", &chime.named("Glow"))
        .unwrap();
    let mut state = tab(&disk);
    pick(&mut state, "Glow");
    assert_eq!(names(&state), ["Glow"]);
    nudge(&mut state);
    let edited = shown_patch(&state);
    let at = undos(&state);
    add(&mut state, "Bell");
    assert_eq!(names(&state), ["Bell", "Glow"]);
    assert_eq!(undos(&state), at + 1);
    assert_eq!(
        instrument(&state).unwrap().layer("Glow").unwrap().patch,
        edited
    );
    let fx = op(&mut state, Op::SynthSave);
    disk.run(&mut state, fx);
    let dir = disk.libraries.instruments.folder().to_path_buf();
    let text = std::fs::read_to_string(dir.join("Glow.txt")).unwrap();
    assert!(
        text.contains("layer Bell\n") && text.contains("layer Glow\n"),
        "{text}"
    );
    let files = crate::store::mover::names(&dir);
    assert_eq!(files, ["Glow.txt"], "one file");
    // Itself: never a choice.
    op(&mut state, Op::SynthAddLayer);
    choose(&mut state, "Glow");
    assert!(said(&state).contains("no longer"), "{}", said(&state));
    assert_eq!(names(&state), ["Bell", "Glow"]);
    // The list closes with another selected, and as the tab is left.
    op(&mut state, Op::SynthAddLayer);
    pick(&mut state, "Bell");
    assert_eq!(state.synth.picking, None);
    pick(&mut state, "Glow");
    op(&mut state, Op::SynthAddLayer);
    update(&mut state, Action::ShowSide(Side::Mixer));
    assert_eq!(state.synth.picking, None);
}

/// An instrument of several layers, edited and not saved, is listed as
/// layered, with the dot of edits not saved, as the header names it; its
/// changed layers are marked.
#[test]
fn a_layered_instrument_is_listed_as_layered() {
    let disk = Disk::new("layers-row");
    let mut state = tab(&disk);
    pick(&mut state, "Glint");
    add(&mut state, "Air");
    let view = crate::view::synth::SynthView::of(&state);
    let row = view.rows.iter().find(|r| r.name == "Glint").unwrap();
    assert!(row.layers == 2 && row.unsaved);
    assert_eq!(view.instrument.unwrap().layers, 2);
    let unsaved: Vec<(&str, bool)> = (view.layers.iter())
        .map(|l| (l.name.as_str(), l.unsaved))
        .collect();
    assert_eq!(unsaved, [("Air", true), ("Glint", false)]);
}

/// An instrument has [`MOST_LAYERS`] layers at most, as many as the bench
/// plays at once: Add layer is refused there, and why said; a layered
/// instrument whose layers would take it past that is refused too, nothing
/// changed; and the layers stay in their order by label however they are
/// added.
#[test]
fn an_instrument_has_eight_layers_at_most_kept_in_order_by_label() {
    let disk = Disk::new("layers-most");
    let mut state = tab(&disk);
    pick(&mut state, "Pop");
    for other in ["Zap", "Air", "Pluck", "Low", "Bell", "Hum"] {
        add(&mut state, other);
    }
    assert_eq!(names(&state).len(), MOST_LAYERS - 1);
    // Brass's two would make nine: refused, said, nothing changed.
    let before = instrument(&state).unwrap().clone();
    let at = undos(&state);
    add(&mut state, "Brass");
    assert!(said(&state).contains("9 layers"), "{}", said(&state));
    assert_eq!(instrument(&state), Some(&before));
    assert_eq!(undos(&state), at);
    add(&mut state, "Glass");
    assert_eq!(
        names(&state),
        ["Air", "Bell", "Glass", "Hum", "Low", "Pluck", "Pop", "Zap"]
    );
    assert!(!can(&state)[0]);
    op(&mut state, Op::SynthAddLayer);
    assert_eq!(state.synth.picking, None);
    assert!(said(&state).contains("the most"), "{}", said(&state));
}
