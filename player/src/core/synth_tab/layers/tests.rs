use super::*;
use crate::core::book::Status;
use crate::core::history::Scope;
use crate::core::keymap::{contexts, Context};
use crate::core::test_disk::Disk;
use crate::core::{update, Action, Side};
use crate::instruments::Instrument;
use crate::store::library::{ItemJob, LibraryJob};

use super::super::{patches, SynthAction};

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

/// The names of the layers the instrument selected strikes, as edited.
fn names(state: &State) -> Vec<String> {
    patches(state).into_iter().map(|(n, _)| n).collect()
}

/// The layer shown's name.
fn shown_name(state: &State) -> String {
    layer(state).unwrap().0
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

fn list(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

/// `+` opens the list (its keys alone: typed, it searches): a new layer
/// first, then the library's patches that may be layers (not the
/// instrument, not a layered one, not one of its layers); a layer chosen
/// is shown, the layers in their order by name. A new layer is a patch on
/// the engine shown at its defaults, named after the instrument, struck,
/// shown and edited as any. Saved: one job, the layers with the new
/// patch, written over the built-in instrument; the keyboard strikes every
/// layer; As built takes it back, `ctrl+z` brings the edit back.
#[test]
fn a_layer_is_added_new_or_from_the_library_and_saved_over_the_built_in_one() {
    let mut disk = Disk::new("layers-add");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    op(&mut state, Op::SynthAddLayer);
    assert_eq!(contexts(&state)[0], Context::SynthPick);
    let all = options(&state, PickFor::Add);
    assert_eq!(all[0].choice, LayerChoice::New);
    let offered: Vec<&str> = all[1..].iter().map(|o| o.said.as_str()).collect();
    for not in ["Brass", "BrassSaw", "BrassPd"] {
        assert!(!offered.contains(&not), "{not} offered");
    }
    assert!(offered.contains(&"Bell") && offered.contains(&"Chime"));
    type_in(&mut state, "bell");
    let found = shown_options(&state);
    assert!(found.iter().all(|o| o.said.to_lowercase().contains("bell")));
    op(&mut state, Op::Accept);
    assert_eq!(state.synth.picking, None);
    assert_eq!(names(&state), ["Bell", "BrassPd", "BrassSaw"]);
    assert_eq!(shown_name(&state), "Bell");
    assert_eq!(state.layers.status("Brass"), Status::Edited);
    // A new layer: on the engine shown, at its defaults.
    let engine = layer(&state).unwrap().1.engine.engine();
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    assert_eq!(names(&state), ["Bell", "Brass 1", "BrassPd", "BrassSaw"]);
    let (name, new) = layer(&state).unwrap();
    assert_eq!(name, "Brass 1");
    assert_eq!(new, Patch::new(AnyParams::of_engine(engine).unwrap()));
    assert!(state.patches.is_draft("Brass 1"));
    nudge(&mut state);
    let edited = layer(&state).unwrap().1;
    // The keyboard and the ▶ of the layer shown.
    let fx = synth(&mut state, SynthAction::LayerSolo);
    let solo = Bench::Tap {
        what: Struck::Patches(vec![edited]),
        note: LOW,
    };
    assert_eq!(fx, [Effect::Bench(solo)]);
    let struck = state.patches.struck(&state.layers, "Brass");
    assert_eq!(struck.len(), 4);
    // Saved: one job, over the built-in instrument.
    let fx = op(&mut state, Op::SynthSave);
    let layers = list(&["Bell", "Brass 1", "BrassPd", "BrassSaw"]);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Instrument(ItemJob::SaveWith {
            name: "Brass".into(),
            item: Some(Instrument::Layers(layers.clone())),
            with: vec![("Brass 1".into(), Instrument::Patch(edited))],
        })]
    );
    disk.run(&mut state, fx);
    let items = disk.libraries.instruments.items();
    assert_eq!(items.get("Brass"), Some(Instrument::Layers(layers.clone())));
    assert_eq!(items.get("Brass 1"), Some(Instrument::Patch(edited)));
    assert_eq!(state.layers.status("Brass"), Status::Kept);
    assert_eq!(state.patches.status("Brass 1"), Status::Kept);
    assert!(!state.patches.is_draft("Brass 1"));
    assert_eq!(
        state.catalog.shelf.entry("Brass").unwrap().origin,
        Origin::Edited
    );
    // As built: the built-in layers again, the new layer an instrument of
    // the user's own still; undone, the layers are an edit again.
    op(&mut state, Op::SynthDelete);
    let fx = op(&mut state, Op::Accept);
    let revert = LibraryJob::Instrument(ItemJob::Revert {
        name: "Brass".into(),
    });
    assert_eq!(jobs(&fx), [&revert]);
    disk.run(&mut state, fx);
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    assert!(state.catalog.shelf.entry("Brass 1").is_some());
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), layers);
    assert_eq!(state.layers.status("Brass"), Status::Edited);
}

/// Taken out and swapped, each one step of the tab's history, the
/// layer it changed shown; the last layer stays; Discard edits drops them
/// all, one step too.
#[test]
fn layers_are_taken_out_and_swapped_one_undo_step_each() {
    let disk = Disk::new("layers-edit");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    let at = undos(&state);
    op(&mut state, Op::SynthAtom(1));
    assert_eq!(shown_name(&state), "BrassSaw");
    op(&mut state, Op::SynthRemoveLayer);
    assert_eq!(names(&state), ["BrassPd"]);
    assert_eq!(undos(&state), at + 1);
    assert!(!can(&state)[2], "the last layer stays");
    op(&mut state, Op::SynthRemoveLayer);
    assert!(
        said(&state).contains("last layer stays"),
        "{}",
        said(&state)
    );
    assert_eq!(undos(&state), at + 1);
    // Swapped: the list on the layer's own, marked.
    op(&mut state, Op::SynthReplaceLayer);
    let p = state.synth.picking.clone().unwrap();
    let found = shown_options(&state);
    assert!(found[p.list.at(found.len())].current);
    assert_eq!(found[p.list.at(found.len())].said, "BrassPd");
    synth(
        &mut state,
        SynthAction::LayerChoose(LayerChoice::Instrument("Bell".into())),
    );
    assert_eq!(names(&state), ["Bell"]);
    assert_eq!(undos(&state), at + 2);
    // Each undone in turn, the layer it changed shown; redone.
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["BrassPd"]);
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    assert_eq!(shown_name(&state), "BrassSaw");
    assert_eq!(state.layers.status("Brass"), Status::AsBuilt);
    op(&mut state, Op::Redo);
    op(&mut state, Op::Redo);
    assert_eq!(names(&state), ["Bell"]);
    // Discard edits: as built, one step.
    let fx = op(&mut state, Op::SynthDiscard);
    assert!(jobs(&fx).is_empty());
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["Bell"]);
}

/// A patch of the user's own made layered by a layer added: its patch kept
/// as a new layer named after it (its edit going with it), with the new
/// layer, one step undone back to the patch with its edit. Saved: one
/// change through the journal, its `.layers` written, its patch the first
/// layer's file, its `.txt` gone. A built-in patch is never made layered,
/// nor a patch that is a layer of another.
#[test]
fn a_patch_of_the_user_s_is_made_layered_and_saved_as_one_change() {
    let mut disk = Disk::new("layers-make");
    let chime = disk.libraries.instruments.items().get("Chime").unwrap();
    disk.libraries.instruments.save_as("Glow", &chime).unwrap();
    let mut state = tab(&disk);
    // Built in: refused, the way said.
    pick(&mut state, "Chime");
    assert!(!can(&state)[0]);
    op(&mut state, Op::SynthAddLayer);
    assert_eq!(state.synth.picking, None);
    assert!(said(&state).contains("Save as"), "{}", said(&state));
    pick(&mut state, "Glow");
    assert_eq!(names(&state), ["Glow"]);
    nudge(&mut state);
    let edited = layer(&state).unwrap().1;
    let at = undos(&state);
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    assert_eq!(names(&state), ["Glow 1", "Glow 2"]);
    assert_eq!(shown_name(&state), "Glow 2");
    assert_eq!(state.patches.patch("Glow 1"), Some(edited));
    assert_eq!(
        state.patches.status("Glow"),
        Status::Kept,
        "the edit went along"
    );
    assert_eq!(undos(&state), at + 1);
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["Glow"]);
    assert_eq!(state.patches.patch("Glow"), Some(edited));
    op(&mut state, Op::Redo);
    assert_eq!(names(&state), ["Glow 1", "Glow 2"]);
    let new = state.patches.patch("Glow 2").unwrap();
    let fx = op(&mut state, Op::SynthSave);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Instrument(ItemJob::SaveWith {
            name: "Glow".into(),
            item: Some(Instrument::Layers(list(&["Glow 1", "Glow 2"]))),
            with: vec![
                ("Glow 1".into(), Instrument::Patch(edited)),
                ("Glow 2".into(), Instrument::Patch(new)),
            ],
        })]
    );
    disk.run(&mut state, fx);
    let dir = disk.libraries.instruments.folder().to_path_buf();
    assert!(dir.join("Glow.layers").exists() && !dir.join("Glow.txt").exists());
    assert!(dir.join("Glow 1.txt").exists() && dir.join("Glow 2.txt").exists());
    assert!(!dir.join("change.journal").exists());
    let glow = state.catalog.shelf.entry("Glow").unwrap();
    assert_eq!(glow.kind, Kind::Layered);
    assert_eq!(state.layers.status("Glow"), Status::Kept);
    assert_eq!(names(&state), ["Glow 1", "Glow 2"]);
    // Its first layer is a layer: never made layered, never deleted.
    pick(&mut state, "Glow 1");
    let refused = check(&state, LayerAsk::Add).unwrap_err();
    assert!(refused.contains("a layer of Glow"), "{refused}");
    op(&mut state, Op::SynthDelete);
    assert!(state.synth.header.prompt.is_none());
    assert!(said(&state).contains("a layer of Glow"), "{}", said(&state));
}

/// An instrument of the user's that a layered instrument's edited layers
/// name is a layer as much as a saved one's: not deleted, not renamed, not
/// made layered. A choice that is no longer one is refused; the list
/// closes with another instrument selected or the tab left.
#[test]
fn an_instrument_an_edit_layers_is_in_use_and_choices_are_checked() {
    let disk = Disk::new("layers-use");
    let chime = disk.libraries.instruments.items().get("Chime").unwrap();
    let mut libraries = disk;
    libraries
        .libraries
        .instruments
        .save_as("Glow", &chime)
        .unwrap();
    let mut state = tab(&libraries);
    pick(&mut state, "Brass");
    op(&mut state, Op::SynthAddLayer);
    synth(
        &mut state,
        SynthAction::LayerChoose(LayerChoice::Instrument("Glow".into())),
    );
    assert_eq!(names(&state), ["BrassPd", "BrassSaw", "Glow"]);
    pick(&mut state, "Glow");
    for ask in [Op::SynthDelete, Op::SynthRename] {
        op(&mut state, ask);
        assert!(state.synth.header.prompt.is_none(), "{ask:?}");
        assert!(
            said(&state).contains("a layer of Brass"),
            "{}",
            said(&state)
        );
    }
    assert!(check(&state, LayerAsk::Add).is_err());
    // A layered instrument, the instrument itself: never a choice.
    pick(&mut state, "Brass");
    op(&mut state, Op::SynthAddLayer);
    synth(
        &mut state,
        SynthAction::LayerChoose(LayerChoice::Instrument("Brass".into())),
    );
    assert!(
        said(&state).contains("cannot be a layer"),
        "{}",
        said(&state)
    );
    assert_eq!(names(&state), ["BrassPd", "BrassSaw", "Glow"]);
    // The list closes with another selected, and as the tab is left.
    op(&mut state, Op::SynthAddLayer);
    pick(&mut state, "Bell");
    assert_eq!(state.synth.picking, None);
    pick(&mut state, "Brass");
    op(&mut state, Op::SynthAddLayer);
    update(&mut state, Action::ShowSide(Side::Mixer));
    assert_eq!(state.synth.picking, None);
}

/// A new layer not saved yet stays over the library read again for
/// another change (a draft is carried over), and over its undo: redone,
/// it is the layer it was, its edit with it.
#[test]
fn a_new_layer_stays_over_a_reload_and_an_undo() {
    let mut disk = Disk::new("layers-draft");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    nudge(&mut state);
    let edited = layer(&state).unwrap().1;
    pick(&mut state, "Bell");
    op(&mut state, Op::SynthNew);
    while (state.synth.header.prompt.as_ref()).is_some_and(|p| !p.text.is_empty()) {
        op(&mut state, Op::Erase);
    }
    type_in(&mut state, "Other");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert!(state.catalog.shelf.entry("Other").is_some());
    assert_eq!(state.patches.patch("Brass 1"), Some(edited));
    pick(&mut state, "Brass");
    assert_eq!(names(&state), ["Brass 1", "BrassPd", "BrassSaw"]);
    // The edit and the layer undone, then redone.
    op(&mut state, Op::Undo);
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["BrassPd", "BrassSaw"]);
    op(&mut state, Op::Redo);
    op(&mut state, Op::Redo);
    assert_eq!(names(&state), ["Brass 1", "BrassPd", "BrassSaw"]);
    assert_eq!(state.patches.patch("Brass 1"), Some(edited));
}

/// Saved as a new instrument, a layered instrument's new layer is copied
/// as its edited layers are, named after the copy (`Brass 1` of `Brass`
/// saved as `Horns`: `Horns 1`); the original's layers' edit goes with
/// the copy.
#[test]
fn a_new_layer_is_copied_with_save_as() {
    let disk = Disk::new("layers-save-as");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    let new = layer(&state).unwrap().1;
    synth(
        &mut state,
        SynthAction::Ask(crate::core::header::Ask::SaveAs),
    );
    while (state.synth.header.prompt.as_ref()).is_some_and(|p| !p.text.is_empty()) {
        op(&mut state, Op::Erase);
    }
    type_in(&mut state, "Horns");
    let fx = synth(&mut state, SynthAction::Confirm);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Instrument(ItemJob::SaveAs {
            name: "Horns".into(),
            item: Instrument::Layers(list(&["BrassPd", "BrassSaw", "Horns 1"])),
            copies: vec![("Horns 1".into(), Instrument::Patch(new))],
        })]
    );
    assert_eq!(state.layers.status("Brass"), Status::AsBuilt);
}

/// A new layer's draft belongs to its layers: undone, it is gone; taken
/// out, swapped away or its edits discarded, it goes in the same step (its
/// name free again for the next new layer); undone, it is back with its
/// edit.
#[test]
fn a_new_layer_s_draft_goes_with_its_layers_and_comes_back_by_undo() {
    let disk = Disk::new("layers-drafts");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    assert!(state.patches.is_draft("Brass 1"));
    op(&mut state, Op::Undo);
    assert_eq!(state.patches.get("Brass 1"), None, "undone: gone");
    op(&mut state, Op::Redo);
    assert!(state.patches.is_draft("Brass 1"));
    nudge(&mut state);
    let edited = layer(&state).unwrap().1;
    // Taken out: gone, one step; the next new layer has its name.
    let at = undos(&state);
    op(&mut state, Op::SynthRemoveLayer);
    assert_eq!(undos(&state), at + 1);
    assert_eq!(state.patches.get("Brass 1"), None);
    op(&mut state, Op::Undo);
    assert_eq!(names(&state), ["Brass 1", "BrassPd", "BrassSaw"]);
    assert_eq!(state.patches.patch("Brass 1"), Some(edited));
    // The edits discarded: gone with them; undone, back.
    op(&mut state, Op::SynthDiscard);
    assert_eq!(state.patches.get("Brass 1"), None);
    assert!(state.patches.drafts().is_empty());
    op(&mut state, Op::Undo);
    assert_eq!(state.patches.patch("Brass 1"), Some(edited));
    // Swapped away: gone; a new layer then is `Brass 1` again.
    synth(&mut state, SynthAction::Layer(0));
    op(&mut state, Op::SynthReplaceLayer);
    synth(
        &mut state,
        SynthAction::LayerChoose(LayerChoice::Instrument("Bell".into())),
    );
    assert_eq!(state.patches.get("Brass 1"), None);
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    assert!(names(&state).contains(&"Brass 1".to_owned()));
}

/// A patch made layered and not saved is listed as layered, with the dot
/// of edits not saved, as the header names it.
#[test]
fn a_patch_made_layered_is_listed_as_layered() {
    let mut disk = Disk::new("layers-row");
    let chime = disk.libraries.instruments.items().get("Chime").unwrap();
    disk.libraries.instruments.save_as("Glow", &chime).unwrap();
    let mut state = tab(&disk);
    pick(&mut state, "Glow");
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    let view = crate::view::synth::SynthView::of(&state);
    let row = view.rows.iter().find(|r| r.name == "Glow").unwrap();
    assert_eq!(row.kind, Kind::Layered);
    assert!(row.unsaved);
    assert_eq!(view.instrument.unwrap().kind, Kind::Layered);
}

/// The user's layered instrument deleted with a new layer not saved: the
/// new layer goes with it, its name free again.
#[test]
fn a_deleted_instrument_s_new_layer_goes_with_it() {
    let mut disk = Disk::new("layers-delete");
    let duo = Instrument::Layers(vec!["Bell".into()]);
    disk.libraries.instruments.save_as("Duo", &duo).unwrap();
    let mut state = tab(&disk);
    pick(&mut state, "Duo");
    op(&mut state, Op::SynthAddLayer);
    op(&mut state, Op::Accept);
    assert!(state.patches.is_draft("Duo 1"));
    op(&mut state, Op::SynthDelete);
    assert_eq!(
        state.synth.header.prompt.as_ref().map(|p| p.ask),
        Some(crate::core::header::Ask::Delete)
    );
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert!(state.catalog.shelf.entry("Duo").is_none());
    assert_eq!(state.patches.get("Duo 1"), None);
    assert!(state.patches.drafts().is_empty());
}

/// An instrument has [`super::MOST_LAYERS`] layers at most, as many as the
/// bench plays at once: Add layer is refused there, and why said; and the
/// layers stay in their order by name however they are added.
#[test]
fn an_instrument_has_eight_layers_at_most_kept_in_order_by_name() {
    let disk = Disk::new("layers-most");
    let mut state = tab(&disk);
    pick(&mut state, "Brass");
    while names(&state).len() < super::MOST_LAYERS {
        assert!(can(&state)[0]);
        op(&mut state, Op::SynthAddLayer);
        op(&mut state, Op::Accept);
    }
    let all = names(&state);
    let mut sorted = all.clone();
    crate::instruments::sort_layers(&mut sorted);
    assert_eq!(all, sorted);
    assert!(!can(&state)[0], "{all:?}");
    op(&mut state, Op::SynthAddLayer);
    assert_eq!(state.synth.picking, None);
    assert!(said(&state).contains("the most"), "{}", said(&state));
}
