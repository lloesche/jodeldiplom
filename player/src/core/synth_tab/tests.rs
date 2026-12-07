use super::*;
use crate::core::book::Status;
use crate::core::header::Desk;
use crate::core::keymap::{contexts, Context};
use crate::core::test_disk::Disk;
use crate::core::{update, Action};
use crate::library::Origin;
use crate::store::library::{Answered, ItemJob, LibraryJob};

fn can(state: &State) -> Can {
    header::can::<InstrumentLibrary>(state)
}

fn problem(state: &State, prompt: &Prompt) -> Option<String> {
    InstrumentLibrary::problem(state, prompt)
}

/// The Synth tab shown over the library on `disk`.
fn tab(disk: &Disk) -> State {
    disk.state(Side::Synth)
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
        .header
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
            Effect::Library(job) => Some(&**job),
            _ => None,
        })
        .collect()
}

fn selected_name(state: &State) -> Option<&str> {
    selected(state).map(|e| e.name.as_str())
}

/// A built-in instrument loaded, edited, saved (the user's file over it: an
/// edited built-in one), edited again and the edit undone, then set back
/// as built after a confirmation.
#[test]
fn a_built_in_instrument_is_edited_saved_and_set_back() {
    let mut disk = Disk::new("synth-built-in");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    assert_eq!(selected_name(&state), Some("Pop"));
    let built = layer(&state).unwrap().patch;
    let decay = built.find("envelope decay").unwrap().k;
    assert!(!can(&state).does(Ask::Save));
    synth(
        &mut state,
        SynthAction::Slide {
            knob: decay,
            share: 0.9,
        },
    );
    synth(&mut state, SynthAction::SlideEnd);
    assert_eq!(state.instruments.status("Pop"), Status::Edited);
    assert!(can(&state).does(Ask::Save) && can(&state).does(Ask::Discard));
    let edited = layer(&state).unwrap().patch;
    let mut item = state.instruments.beneath("Pop").unwrap().clone();
    *item.patch_mut(0).unwrap() = edited;
    let fx = op(&mut state, Op::SynthSave);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Instrument(ItemJob::save("Pop", item))]
    );
    disk.run(&mut state, fx);
    assert_eq!(
        state.catalog.shelf.entry("Pop").unwrap().origin,
        Origin::Edited
    );
    assert_eq!(state.instruments.status("Pop"), Status::Kept);
    let c = can(&state);
    assert!(c.does(Ask::AsBuilt) && !c.does(Ask::Save) && !c.does(Ask::Delete));
    // Edited again, the edit undone: as saved.
    synth(
        &mut state,
        SynthAction::Slide {
            knob: decay,
            share: 0.1,
        },
    );
    let fx = op(&mut state, Op::SynthDiscard);
    assert!(jobs(&fx).is_empty());
    assert_eq!(layer(&state).unwrap().patch, edited);
    // As built, asked first: nothing written until it is confirmed.
    let fx = op(&mut state, Op::SynthDelete);
    assert!(jobs(&fx).is_empty());
    assert_eq!(
        state.synth.header.prompt.as_ref().unwrap().ask,
        Ask::AsBuilt
    );
    let fx = op(&mut state, Op::Accept);
    let revert = LibraryJob::Instrument(ItemJob::Revert { name: "Pop".into() });
    assert_eq!(jobs(&fx), [&revert]);
    disk.run(&mut state, fx);
    assert_eq!(
        state.catalog.shelf.entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
    assert_eq!(layer(&state).unwrap().patch, built);
    assert!(!can(&state).does(Ask::AsBuilt));
}

/// A new instrument named (a name the library refuses said, and refused), on
/// the shown engine's defaults, selected once the writer says it is
/// written; then renamed and deleted, the next instrument selected.
#[test]
fn a_new_instrument_is_named_renamed_and_deleted() {
    let mut disk = Disk::new("synth-new");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    let engine = layer(&state).unwrap().patch.engine.engine();
    op(&mut state, Op::SynthNew);
    assert_eq!(contexts(&state)[0], Context::SynthName);
    write(&mut state, "chime");
    let prompt = state.synth.header.prompt.clone().unwrap();
    assert!(problem(&state, &prompt).unwrap().contains("Chime"));
    let fx = op(&mut state, Op::Accept);
    assert!(jobs(&fx).is_empty(), "refused");
    assert!(state.synth.header.prompt.is_some(), "still open");
    write(&mut state, "Glow");
    let fx = op(&mut state, Op::Accept);
    assert!(matches!(
        jobs(&fx)[..],
        [LibraryJob::Instrument(ItemJob::SaveAs { name, item })]
            if name == "Glow" && item.plain_patch().unwrap().engine.engine() == engine
    ));
    assert_eq!(selected_name(&state), None, "waited for");
    disk.run(&mut state, fx);
    assert_eq!(state.synth.header.waiting, None);
    assert_eq!(selected_name(&state), Some("Glow"));
    assert_eq!(
        state.catalog.shelf.entry("Glow").unwrap().origin,
        Origin::Own
    );
    assert!(can(&state).does(Ask::Rename));
    // Renamed: refused while it has edits.
    nudge(&mut state);
    op(&mut state, Op::SynthRename);
    assert!(state.synth.header.prompt.is_none());
    op(&mut state, Op::SynthDiscard);
    op(&mut state, Op::SynthRename);
    write(&mut state, "Glimmer");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(selected_name(&state), Some("Glimmer"));
    assert!(state.catalog.shelf.entry("Glow").is_none());
    // Deleted after a confirmation; the built-in instruments cannot be.
    op(&mut state, Op::SynthDelete);
    assert_eq!(state.synth.header.prompt.as_ref().unwrap().ask, Ask::Delete);
    let fx = op(&mut state, Op::Accept);
    assert_eq!(
        jobs(&fx),
        [&LibraryJob::Instrument(ItemJob::Delete {
            name: "Glimmer".into()
        })]
    );
    disk.run(&mut state, fx);
    assert!(state.catalog.shelf.entry("Glimmer").is_none());
    let last = state.catalog.shelf.entries().last().unwrap().name.clone();
    assert_eq!(state.synth.instrument.as_deref(), Some(last.as_str()));
    synth(&mut state, SynthAction::Pick("Chime".into()));
    synth(&mut state, SynthAction::Ask(Ask::Delete));
    assert!(state.synth.header.prompt.is_none(), "built in");
}

/// A layered instrument saved as a new one: one instrument, its layers as
/// edited in it, the original's edit dropped once it is asked, the copy
/// selected once written; a plain one saved as a copy is labelled by its
/// new name.
#[test]
fn an_instrument_is_saved_as_a_copy_of_all_its_layers() {
    let mut disk = Disk::new("synth-layered");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Brass".into()));
    assert_eq!(
        instrument(&state).unwrap().labels(),
        ["BrassPd", "BrassSaw"]
    );
    synth(&mut state, SynthAction::Layer(0));
    assert_eq!(layer(&state).unwrap().label, "BrassPd");
    nudge(&mut state);
    let edited = instrument(&state).unwrap().clone();
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "Horns");
    let fx = synth(&mut state, SynthAction::Confirm);
    // Every layer a copy of its own, linked to the one it was copied from.
    let [LibraryJob::Instrument(ItemJob::SaveAs { name, item })] = jobs(&fx)[..] else {
        panic!("a copy asked");
    };
    assert_eq!(name, "Horns");
    let copies = item.clone();
    assert_eq!(copies.labels(), edited.labels());
    assert!(copies.patches().eq(edited.patches()));
    for (copy, was) in copies.layers().iter().zip(edited.layers()) {
        assert_eq!(copy.linked_to(), Some(was.id));
        assert_ne!(copy.id, was.id);
    }
    assert_eq!(
        state.instruments.status("Brass"),
        Status::AsBuilt,
        "at once"
    );
    disk.run(&mut state, fx);
    assert_eq!(selected_name(&state), Some("Horns"));
    assert_eq!(state.instruments.get("Horns"), Some(&copies));
    assert!(can(&state).does(Ask::Delete) && can(&state).does(Ask::Rename));
    // A plain one's copy: its layer labelled as the copy.
    synth(&mut state, SynthAction::Pick("Pop".into()));
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "Plip");
    let fx = synth(&mut state, SynthAction::Confirm);
    disk.run(&mut state, fx);
    assert_eq!(instrument(&state).unwrap().labels(), ["Plip"]);
}

/// A write the writer says failed: the instrument waited for is given up,
/// and it is said, with how to get back the original's edits it took.
#[test]
fn a_failed_write_gives_up_the_wait() {
    let disk = Disk::new("synth-failed");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    nudge(&mut state);
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "Plop");
    let fx = synth(&mut state, SynthAction::Confirm);
    let job = jobs(&fx)[0].clone();
    assert_eq!(state.synth.header.waiting.as_deref(), Some("Plop"));
    let mut fresh = disk.libraries.reloaded();
    fresh.answered = Some(Answered {
        job,
        done: Err("the disk is full".into()),
    });
    update(&mut state, Action::LibraryChanged(Box::new(fresh)));
    assert_eq!(state.synth.header.waiting, None);
    let said = &state.message.as_ref().unwrap().text;
    assert!(
        said.contains("disk is full") && said.contains("ctrl+z"),
        "{said}"
    );
    assert_eq!(state.synth.instrument.as_deref(), selected_name(&state));
    // The edits the copy took, dropped as it was asked: back by an undo.
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(state.instruments.status("Pop"), Status::Edited);
}

/// A copy whose wait another job took over, failing: said all the same,
/// with how to get its edits back and on which tab.
#[test]
fn a_failed_copy_no_longer_waited_for_says_how_to_get_its_edits_back() {
    let disk = Disk::new("synth-failed-later");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Pop".into()));
    nudge(&mut state);
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "Plop");
    let fx = synth(&mut state, SynthAction::Confirm);
    let job = jobs(&fx)[0].clone();
    op(&mut state, Op::SynthNew);
    write(&mut state, "Other");
    op(&mut state, Op::Accept);
    let mut fresh = disk.libraries.reloaded();
    fresh.answered = Some(Answered {
        job,
        done: Err("the disk is full".into()),
    });
    update(&mut state, Action::LibraryChanged(Box::new(fresh)));
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.starts_with("the disk is full"), "{said}");
    assert!(said.contains("ctrl+z on the Synth tab"), "{said}");
}

/// While the library is not written this session every action that
/// writes is refused up front, with a notice (the header does not fade
/// them); undoing edits writes nothing and is not.
#[test]
fn a_read_only_library_refuses_every_write() {
    let disk = Disk::new("synth-read-only");
    let mut state = tab(&disk);
    state.library_read_only = true;
    synth(&mut state, SynthAction::Pick("Pop".into()));
    nudge(&mut state);
    assert!(can(&state).does(Ask::Save));
    let fx = op(&mut state, Op::SynthSave);
    assert!(jobs(&fx).is_empty());
    assert_eq!(state.instruments.status("Pop"), Status::Edited);
    assert!(state.message.as_ref().unwrap().text.contains("not written"));
    for ask in [Ask::New, Ask::SaveAs] {
        synth(&mut state, SynthAction::Ask(ask));
        assert!(state.synth.header.prompt.is_none(), "{ask:?}");
    }
    op(&mut state, Op::SynthDiscard);
    assert_eq!(state.instruments.status("Pop"), Status::AsBuilt);
}

/// The search: `/` types it, the list holds the instruments whose names hold
/// it (case aside), the selection on the first unless it is among them;
/// `enter` keeps it and the arrows step through what it found; `esc`
/// clears it.
#[test]
fn the_search_lists_the_instruments_it_finds() {
    let disk = Disk::new("synth-search");
    let mut state = tab(&disk);
    let all = listed(&state).count();
    op(&mut state, Op::Filter);
    assert_eq!(contexts(&state)[0], Context::SynthSearch);
    for c in "chime".chars() {
        update(&mut state, Action::Type(c));
    }
    let found: Vec<String> = listed(&state).map(|e| e.name.clone()).collect();
    assert!(found.len() >= 2 && found.len() < all, "{found:?}");
    assert!(found.iter().all(|n| n.to_lowercase().contains("chime")));
    assert_eq!(selected_name(&state), Some(found[0].as_str()));
    op(&mut state, Op::Accept);
    assert!(matches!(state.synth.search, Some(Search::Held(_))));
    op(&mut state, Op::Down);
    assert_eq!(selected_name(&state), Some(found[1].as_str()));
    op(&mut state, Op::Back);
    assert_eq!(state.synth.search, None);
    assert_eq!(listed(&state).count(), all);
}

/// The keyboard plays the instrument selected: a computer key holds its note,
/// another instrument selected lets it go; `enter` taps middle C.
#[test]
fn the_keyboard_plays_the_selected_instrument() {
    let disk = Disk::new("synth-keys");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    let fx = op(&mut state, Op::SynthNote(4));
    let held = Held::Key(4);
    let down = Bench::Down {
        instrument: "Chime".into(),
        note: 64.0,
        held,
    };
    assert!(fx.contains(&Effect::Bench(down)));
    assert_eq!(state.synth.on.as_deref(), Some("Chime"));
    let fx = op(&mut state, Op::Down);
    assert!(fx.contains(&Effect::Bench(Bench::Up { held })), "{fx:?}");
    let next = selected_name(&state).unwrap().to_owned();
    let fx = op(&mut state, Op::Open);
    assert!(fx.contains(&Effect::Bench(Bench::Tap {
        what: Struck::Instrument(next.clone()),
        note: LOW
    })));
    // A row's ▶: its instrument once, the one selected as it was.
    let fx = synth(&mut state, SynthAction::Hear("Bell".into()));
    let bell = Bench::Tap {
        what: Struck::Instrument("Bell".into()),
        note: LOW,
    };
    assert_eq!(fx, [Effect::Bench(bell)]);
    assert_eq!(selected_name(&state), Some(next.as_str()));
}

/// The keyboard on screen shifts with the computer's keys' octave: `a` is
/// always its first key, lit where it is held.
#[test]
fn the_keyboard_on_screen_follows_the_octave() {
    let disk = Disk::new("synth-octave");
    let mut state = tab(&disk);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    for by in [-1i8, 1, 2] {
        state.synth.octave = 0;
        op(&mut state, Op::SynthOctave(by));
        let fx = op(&mut state, Op::SynthNote(0));
        let note = LOW + 12.0 * f32::from(by);
        assert!(
            fx.iter()
                .any(|e| matches!(e, Effect::Bench(Bench::Down { note: n, .. }) if *n == note)),
            "{fx:?}"
        );
        let k = crate::view::synth::SynthView::of(&state).keyboard;
        assert!(k.labels.contains(&(0, "a".to_owned())), "{:?}", k.labels);
        assert_eq!(k.lit, [0], "the key held is lit at octave {by}");
        op(&mut state, Op::Down);
    }
}

/// The Synth, Sequencer and Themes tabs' keys (their prompts', searches',
/// tables', lists' and the sequencer's grid's too) hide none bound anywhere
/// (playing, skipping, the queue saved, …), but these, meant so: `←` `→`
/// the Synth tab's layers and the grid's steps over the seek, and shift
/// with `←` `→` the grid's notes shorter and longer over previous and next
/// (the grid's while it has the keys alone: `esc` gives them back). `/` is
/// anywhere's own search, which the Synth and Sequencer tabs take as
/// theirs.
#[test]
fn the_tabs_keys_hide_none_bound_anywhere() {
    use crate::core::keymap::{Key, KeyCode, ANYWHERE, KEYMAP};
    let anywhere: Vec<(Key, Op)> = (KEYMAP.iter())
        .filter(|b| ANYWHERE.contains(&b.context))
        .flat_map(|b| b.keys.iter().map(move |k| (*k, b.op)))
        .collect();
    let ours = [
        Context::Synth,
        Context::SynthName,
        Context::SynthSearch,
        Context::SynthPick,
        Context::Sequencer,
        Context::SequencerName,
        Context::SequencerSearch,
        Context::SeqGrid,
        Context::SeqTrackName,
        Context::Themes,
        Context::ThemeEvents,
        Context::ThemeSwaps,
        Context::ThemePick,
        Context::Story,
    ];
    let meant = |context: Context, key: &Key| {
        let arrow = matches!(key.code, KeyCode::Left | KeyCode::Right) && !key.ctrl && !key.alt;
        match context {
            Context::Synth => arrow && !key.shift,
            Context::SeqGrid => arrow,
            _ => false,
        }
    };
    for b in KEYMAP.iter().filter(|b| ours.contains(&b.context)) {
        for key in b.keys.iter().filter(|k| !meant(b.context, k)) {
            let hidden = anywhere.iter().find(|(k, _)| k == key);
            assert!(
                hidden.is_none(),
                "{:?} {key:?} ({:?}) hides {hidden:?}",
                b.context,
                b.op
            );
        }
    }
}
/// A rename to the instrument's own name is refused with that said; each
/// Save as drops its own edits as it is asked, one answered later taking
/// over no selection.
#[test]
fn a_rename_to_its_own_name_is_refused_and_copies_wait_apart() {
    let disk = Disk::new("synth-rename-same");
    let mut state = tab(&disk);
    let prompt = Prompt {
        ask: Ask::Rename,
        item: "Air".into(),
        text: "Air".into(),
        save: None,
    };
    assert_eq!(
        problem(&state, &prompt).as_deref(),
        Some("it has that name already")
    );
    // Each Save as drops its own edits as it is asked; one answered later
    // takes over no selection.
    synth(&mut state, SynthAction::Pick("Pop".into()));
    nudge(&mut state);
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "One");
    let first = synth(&mut state, SynthAction::Confirm);
    assert_eq!(state.instruments.status("Pop"), Status::AsBuilt);
    synth(&mut state, SynthAction::Pick("Chime".into()));
    nudge(&mut state);
    synth(&mut state, SynthAction::Ask(Ask::SaveAs));
    write(&mut state, "Two");
    synth(&mut state, SynthAction::Confirm);
    assert_eq!(state.instruments.status("Chime"), Status::AsBuilt);
    synth(&mut state, SynthAction::Pick("Bell".into()));
    let mut disk = disk;
    disk.run(&mut state, first);
    assert_eq!(selected_name(&state), Some("Bell"), "not taken over");
}

/// An instrument of the user's a jingle plays, or a theme swaps in: not deleted
/// (it is said what plays it), but renamed, the jingle and the swap moved
/// to the new name in the same job, so neither names one there is none of.
#[test]
fn an_instrument_a_jingle_or_a_swap_plays_is_renamed_with_them_not_deleted() {
    let mut disk = Disk::new("synth-users");
    let bell = disk.libraries.instruments.items().get("Chime").unwrap();
    disk.libraries
        .instruments
        .save_as("My Bell", &bell)
        .unwrap();
    let text = "lands = \"now\"\n[[track]]\nkind = \"notes\"\ninstrument = \"My Bell\"\nnotes = [{ degree = 1 }]\n";
    let ding = crate::jingle::Jingle::read("ding", text).unwrap();
    disk.libraries.jingles.save_as("ding", &ding).unwrap();
    let themes = disk.libraries.instruments.folder().with_file_name("themes");
    crate::themes::swaps::set(&themes, "winter", "Chime", Some("My Bell")).unwrap();
    let mut state = tab(&disk);
    let users = state.catalog.instrument_users("My Bell");
    assert_eq!(
        (users.jingles, users.themes),
        (vec!["ding".to_owned()], vec!["winter".to_owned()])
    );
    synth(&mut state, SynthAction::Pick("My Bell".into()));
    let c = can(&state);
    assert!(!c.does(Ask::Delete) && c.does(Ask::Rename));
    op(&mut state, Op::SynthDelete);
    assert!(state.synth.header.prompt.is_none());
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.contains("ding") && said.contains("winter"), "{said}");
    op(&mut state, Op::SynthRename);
    write(&mut state, "Our Bell");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(selected_name(&state), Some("Our Bell"));
    let ding = disk.libraries.jingles.items().get("ding").unwrap();
    assert_eq!(ding.instruments(), ["Our Bell"]);
    let users = state.catalog.instrument_users("Our Bell");
    assert_eq!((users.jingles.len(), users.themes.len()), (1, 1));
    assert!(state.catalog.instrument_users("My Bell").is_empty());
}
