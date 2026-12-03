use std::path::PathBuf;

use super::*;
use crate::core::sound_book::PatchStatus;
use crate::core::{update, Action};
use crate::sounds::{Library, Origin, Sound};
use crate::store::library::{LibraryJob, Reloaded};

/// A library in a folder of its own, its jobs done as the writer does
/// them.
struct Disk {
    _dir: jodel_testkit::TempDir,
    library: Library,
    themes: PathBuf,
}

impl Disk {
    fn new(name: &str) -> Disk {
        let dir = jodel_testkit::TempDir::new(name);
        Disk {
            library: Library::open(dir.join("sounds")),
            themes: dir.join("themes"),
            _dir: dir,
        }
    }

    /// The library's jobs among `fx` done, each answered as the writer
    /// answers it (the library read again).
    fn run(&mut self, state: &mut State, fx: Vec<Effect>) {
        for e in fx {
            if let Effect::Library(job) = e {
                job.run(&mut self.library, &self.themes).unwrap();
                let fresh = Reloaded::read(self.library.sounds(), &self.themes);
                update(state, Action::LibraryChanged(Box::new(fresh)));
            }
        }
    }
}

/// The Synth tab shown over the library on `disk`.
fn tab(disk: &Disk) -> State {
    let mut state = State::new("/music".into(), crate::config::Config::default());
    state.side = Side::Synth;
    let fresh = Reloaded::read(disk.library.sounds(), &disk.themes);
    update(&mut state, Action::LibraryChanged(Box::new(fresh)));
    state
}

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

fn synth(state: &mut State, a: SynthAction) -> Vec<Effect> {
    update(state, Action::Synth(a))
}

/// The prompt's name written over as `text`.
fn write(state: &mut State, text: &str) {
    while state
        .synth
        .prompt
        .as_ref()
        .is_some_and(|p| !p.text.is_empty())
    {
        op(state, Op::Erase);
    }
    for c in text.chars() {
        update(state, Action::Type(c));
    }
}

/// The layer shown edited: its first parameter a little way along.
fn nudge(state: &mut State) {
    synth(
        state,
        SynthAction::Slide {
            knob: 0,
            share: 0.123,
        },
    );
    synth(state, SynthAction::SlideEnd);
}

fn jobs(fx: &[Effect]) -> Vec<&LibraryJob> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Library(job) => Some(job),
            _ => None,
        })
        .collect()
}

fn selected_name(state: &State) -> Option<&str> {
    selected(state).map(|e| e.name.as_str())
}

/// A built-in sound loaded, edited, saved (the user's file over it: an
/// edited built-in one), edited again and the edit undone, then set back
/// as built after a confirmation.
#[test]
fn a_built_in_sound_is_edited_saved_and_set_back() {
    let mut disk = Disk::new("synth-built-in");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    assert_eq!(selected_name(&state), Some("Pop"));
    let built = layer(&state).unwrap().1;
    let decay = built.find("envelope decay").unwrap().k;
    synth(
        &mut state,
        SynthAction::Slide {
            knob: decay,
            share: 0.9,
        },
    );
    synth(&mut state, SynthAction::SlideEnd);
    assert_eq!(state.patches.status("Pop"), PatchStatus::Edited);
    assert!(can(&state).save);
    let edited = layer(&state).unwrap().1;
    let fx = op(&mut state, Op::SynthSave);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Save {
            name: "Pop".into(),
            sound: Sound::Patch(edited)
        }]
    );
    disk.run(&mut state, fx);
    assert_eq!(state.shelf.entry("Pop").unwrap().origin, Origin::Edited);
    assert_eq!(state.patches.status("Pop"), PatchStatus::Kept);
    assert!(can(&state).as_built && !can(&state).save && !can(&state).own);
    // Edited again, the edit undone: as saved.
    synth(
        &mut state,
        SynthAction::Slide {
            knob: decay,
            share: 0.1,
        },
    );
    let fx = op(&mut state, Op::SynthUndo);
    assert!(jobs(&fx).is_empty());
    assert_eq!(layer(&state).unwrap().1, edited);
    // As built, asked first: nothing written until it is confirmed.
    let fx = op(&mut state, Op::SynthDelete);
    assert!(jobs(&fx).is_empty());
    assert_eq!(state.synth.prompt.as_ref().unwrap().ask, Ask::AsBuilt);
    let fx = op(&mut state, Op::Accept);
    assert_eq!(jobs(&fx), [&LibraryJob::Revert { name: "Pop".into() }]);
    disk.run(&mut state, fx);
    assert_eq!(state.shelf.entry("Pop").unwrap().origin, Origin::BuiltIn);
    assert_eq!(layer(&state).unwrap().1, built);
    assert!(!can(&state).as_built);
}

/// A new sound named (a name the library refuses said, and refused), on
/// the shown engine's defaults, selected once the library lists it; then
/// renamed and deleted, the next sound selected.
#[test]
fn a_new_sound_is_named_renamed_and_deleted() {
    let mut disk = Disk::new("synth-new");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    let engine = layer(&state).unwrap().1.engine.engine();
    op(&mut state, Op::SynthNew);
    assert_eq!(contexts(&state)[0], Context::SynthName);
    write(&mut state, "chime");
    let prompt = state.synth.prompt.clone().unwrap();
    assert!(problem(&state, &prompt).unwrap().contains("Chime"));
    let fx = op(&mut state, Op::Accept);
    assert!(jobs(&fx).is_empty(), "refused");
    assert!(state.synth.prompt.is_some(), "still open");
    write(&mut state, "Glow");
    let fx = op(&mut state, Op::Accept);
    assert!(matches!(
        jobs(&fx)[..],
        [LibraryJob::SaveAs { name, sound: Sound::Patch(p) }]
            if name == "Glow" && p.engine.engine() == engine
    ));
    assert_eq!(selected_name(&state), None, "waited for");
    disk.run(&mut state, fx);
    assert_eq!(selected_name(&state), Some("Glow"));
    assert_eq!(state.shelf.entry("Glow").unwrap().origin, Origin::Own);
    assert!(can(&state).own);
    // Renamed: refused while it has edits.
    nudge(&mut state);
    op(&mut state, Op::SynthRename);
    assert!(state.synth.prompt.is_none());
    op(&mut state, Op::SynthUndo);
    op(&mut state, Op::SynthRename);
    write(&mut state, "Glimmer");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(selected_name(&state), Some("Glimmer"));
    assert!(state.shelf.entry("Glow").is_none());
    // Deleted after a confirmation; the built-in sounds cannot be.
    op(&mut state, Op::SynthDelete);
    assert_eq!(state.synth.prompt.as_ref().unwrap().ask, Ask::Delete);
    let fx = op(&mut state, Op::Accept);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Delete {
            name: "Glimmer".into()
        }]
    );
    disk.run(&mut state, fx);
    assert!(state.shelf.entry("Glimmer").is_none());
    let last = state.shelf.entries().last().unwrap().name.clone();
    assert_eq!(selected_name(&state), Some(last.as_str()));
    synth(&mut state, SynthAction::Pick("Chime".into()));
    synth(&mut state, SynthAction::Ask(Ask::Delete));
    assert!(state.synth.prompt.is_none(), "built in");
}

/// A layered sound saved as a new one: its layers copied as sounds of
/// their own (the edit of a layer goes with the copy, the original as it
/// was), the new layered sound naming them, selected.
#[test]
fn a_layered_sound_is_saved_as_a_copy_of_its_layers() {
    let mut disk = Disk::new("synth-layered");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Brass".into()));
    assert_eq!(
        patches(&state)
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>(),
        ["BrassSaw", "BrassPd"]
    );
    synth(&mut state, SynthAction::Atom(1));
    assert_eq!(layer(&state).unwrap().0, "BrassPd");
    nudge(&mut state);
    let edited = layer(&state).unwrap().1;
    assert_eq!(state.patches.status("BrassPd"), PatchStatus::Edited);
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "Horns");
    let fx = synth(&mut state, SynthAction::Confirm);
    let names: Vec<&str> = (jobs(&fx).into_iter())
        .map(|j| match j {
            LibraryJob::SaveAs { name, .. } => name.as_str(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(names, ["Horns BrassSaw", "Horns BrassPd", "Horns"]);
    assert_eq!(state.patches.status("BrassPd"), PatchStatus::AsBuilt);
    disk.run(&mut state, fx);
    assert_eq!(selected_name(&state), Some("Horns"));
    assert_eq!(
        state.shelf.layers("Horns"),
        Some(&["Horns BrassSaw".to_owned(), "Horns BrassPd".to_owned()][..])
    );
    assert_eq!(state.patches.patch("Horns BrassPd"), Some(edited));
    assert!(can(&state).own);
}

/// While the library is not written this session every action that
/// writes is refused up front, with a notice; undoing edits writes
/// nothing and is not.
#[test]
fn a_read_only_library_refuses_every_write() {
    let disk = Disk::new("synth-read-only");
    let mut state = tab(&disk);
    state.sounds_read_only = true;
    synth(&mut state, SynthAction::Pick("Pop".into()));
    nudge(&mut state);
    let fx = op(&mut state, Op::SynthSave);
    assert!(jobs(&fx).is_empty());
    assert_eq!(state.patches.status("Pop"), PatchStatus::Edited);
    assert!(state.message.as_ref().unwrap().text.contains("not written"));
    for ask in [Ask::New, Ask::SaveAs] {
        synth(&mut state, SynthAction::Ask(ask));
        assert!(state.synth.prompt.is_none(), "{ask:?}");
    }
    op(&mut state, Op::SynthUndo);
    assert_eq!(state.patches.status("Pop"), PatchStatus::AsBuilt);
}

/// The search: `/` types it, the list holds the sounds whose names hold
/// it (case aside), the selection on the first unless it is among them;
/// `enter` keeps it and the arrows step through what it found; `esc`
/// clears it.
#[test]
fn the_search_lists_the_sounds_it_finds() {
    let disk = Disk::new("synth-search");
    let mut state = tab(&disk);
    let all = listed(&state).len();
    op(&mut state, Op::Filter);
    assert_eq!(contexts(&state)[0], Context::SynthSearch);
    for c in "brass".chars() {
        update(&mut state, Action::Type(c));
    }
    let found: Vec<String> = listed(&state).iter().map(|e| e.name.clone()).collect();
    assert!(found.len() >= 3 && found.len() < all, "{found:?}");
    assert!(found.iter().all(|n| n.to_lowercase().contains("brass")));
    assert_eq!(selected_name(&state), Some(found[0].as_str()));
    op(&mut state, Op::Accept);
    assert!(matches!(state.synth.search, Some(Search::Held(_))));
    op(&mut state, Op::Down);
    assert_eq!(selected_name(&state), Some(found[1].as_str()));
    op(&mut state, Op::Back);
    assert_eq!(state.synth.search, None);
    assert_eq!(listed(&state).len(), all);
}

/// The keyboard plays the sound selected: a computer key holds its note,
/// another sound selected lets it go; `enter` taps middle C.
#[test]
fn the_keyboard_plays_the_selected_sound() {
    let disk = Disk::new("synth-keys");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    let fx = op(&mut state, Op::SynthNote(4));
    let held = Held::Key(4);
    assert!(fx.contains(&Effect::Bench(Bench::Down { note: 64.0, held })));
    assert_eq!(state.synth.on.as_deref(), Some("Chime"));
    let fx = op(&mut state, Op::Down);
    assert!(fx.contains(&Effect::Bench(Bench::Up { held })), "{fx:?}");
    let fx = op(&mut state, Op::Open);
    assert!(fx.contains(&Effect::Bench(Bench::Tap { note: LOW })));
}

use crate::core::keymap::{contexts, Context};
