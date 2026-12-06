use super::*;
use crate::library::Library;

/// The plain instrument `name`'s patch as `book` has it.
fn patch(book: &InstrumentBook, name: &str) -> Option<Patch> {
    book.get(name)?.plain_patch()
}

/// A plain instrument `by` dB louder.
fn louder(by: f32) -> impl Fn(&mut Instrument) {
    move |i| i.patch_mut(0).unwrap().level += by
}

/// An edit is its instrument's alone; kept, it stands kept until edited
/// again; reverted, the instrument as built is back; each change moves the
/// revision, an edit to the same instrument does not.
#[test]
fn an_instrument_is_edited_kept_and_reverted() {
    let mut book = InstrumentBook::default();
    let h = &mut History::default();
    let pop = book.get("Pop").unwrap().clone();
    book.edit(h, "Pop", louder(3.0));
    let edited = book.get("Pop").unwrap().clone();
    assert_eq!(
        patch(&book, "Pop").unwrap().level,
        pop.plain_patch().unwrap().level + 3.0
    );
    assert_eq!(
        book.get("Halloween Pop"),
        InstrumentBook::default().get("Halloween Pop")
    );
    assert_eq!(book.status("Pop"), Status::Edited);
    assert_eq!(book.stored("Pop"), Some(&pop));
    let at = book.revision();
    book.edit(h, "Pop", |_| {});
    assert_eq!(book.revision(), at);
    assert_eq!(book.keep("Pop"), Ok(edited.clone()));
    assert_eq!(book.keep("Pop"), Err(Status::Kept));
    assert_eq!(book.keep("Halloween Pop"), Err(Status::AsBuilt));
    book.edit(h, "Pop", louder(3.0));
    assert_eq!(book.status("Pop"), Status::KeptEdited);
    assert_eq!(book.kept("Pop"), Some(&edited));
    // The edit since dropped: as kept; dropped again, nothing.
    assert!(book.discard(h, "Pop"));
    assert!(!book.discard(h, "Pop"));
    assert_eq!(book.get("Pop"), Some(&edited));
    book.edit(h, "Pop", louder(3.0));
    assert_eq!(book.revert(h, "Pop"), Some(true));
    assert_eq!(book.revert(h, "Pop"), None);
    assert_eq!(book.get("Pop"), Some(&pop));
    assert!(book.is_empty());
    assert!(book.revision() > at);
    // An edit back to as built is none.
    book.edit(h, "Pop", louder(3.0));
    book.edit(h, "Pop", louder(-3.0));
    assert_eq!(book.status("Pop"), Status::AsBuilt);
    let pd = crate::sfx::conductor::Sound {
        instrument: "Brass".into(),
        layer: "BrassPd".into(),
    };
    let brass = crate::instruments::built_in("Brass").unwrap();
    assert_eq!(
        book.sound_patch(&pd),
        Some(brass.layer("BrassPd").unwrap().patch)
    );
    assert_eq!(book.stored_labels("Brass"), ["BrassPd", "BrassSaw"]);
    assert!(book.stored_labels("Kazoo").is_empty());
    assert_ne!(InstrumentBook::default().revision(), book.revision());
}

/// The user's own instrument: kept as its file holds it, nothing beneath
/// it to revert to (an edit of it alone goes); a reload keeps the edits
/// not kept yet, where their instruments still are.
#[test]
fn the_user_s_own_instrument_and_a_reload() {
    let dir = jodel_testkit::TempDir::new("instrument-book");
    let mut library = Library::<Instrument>::open(dir.join("instruments"));
    let mut pop = crate::instruments::built_in_patch("Pop").unwrap();
    pop.reverb = 0.5;
    let mine = Instrument::plain("Mine", pop);
    library.save_as("Mine", &mine).unwrap();
    let mut book = Book::load(library.items(), Some);
    let h = &mut History::default();
    assert_eq!(book.status("Mine"), Status::Kept);
    assert_eq!(book.beneath("Mine"), None);
    book.edit(h, "Mine", louder(-2.0));
    book.edit(h, "Chime", louder(-2.0));
    let (edited, chime) = (book.get("Mine").cloned(), book.get("Chime").cloned());
    let again = book.reloaded(library.items());
    assert_eq!(
        (again.get("Mine").cloned(), again.get("Chime").cloned()),
        (edited, chime.clone())
    );
    // A keep the disk does not hold (not written, or failed) is an edit
    // again; one it holds is kept.
    let mut kept = again.clone();
    kept.keep("Chime").unwrap();
    let unwritten = kept.reloaded(library.items());
    assert_eq!(unwritten.status("Chime"), Status::Edited);
    assert_eq!(unwritten.get("Chime").cloned(), chime);
    library.save("Chime", &chime.clone().unwrap()).unwrap();
    let written = kept.reloaded(library.items());
    assert_eq!(written.status("Chime"), Status::Kept);
    assert_eq!(book.revert(h, "Mine"), Some(false));
    assert_eq!(book.get("Mine"), Some(&mine));
    assert_eq!(book.revert(h, "Mine"), None);
    library.delete("Mine").unwrap();
    let gone = again.reloaded(library.items());
    assert_eq!(gone.get("Mine"), None);
    assert_eq!(gone.get("Chime").cloned(), chime);
}

/// A jingle's draft is not what the game plays (its set stands as kept or
/// built) but the set made with it as the draft has it; kept, the game's
/// set has it.
#[test]
fn a_jingle_s_draft_plays_only_on_its_own() {
    use crate::jingle::edit::Edit;
    use crate::jingle::Lands;
    let mut book = JingleBook::default();
    let h = &mut History::default();
    let zap = book.get("zap").unwrap().clone();
    let beat = zap.applied(&Edit::Lands(Lands::Beat)).unwrap();
    assert!(book.set(h, "zap", beat.clone()));
    assert_eq!(book.status("zap"), Status::Edited);
    assert_eq!(book.set_of(None).named("zap"), Some(&zap));
    assert_eq!(book.set_of(Some("zap")).named("zap"), Some(&beat));
    assert_eq!(book.keep("zap"), Ok(beat.clone()));
    assert_eq!(book.set_of(None).named("zap"), Some(&beat));
    assert!(!book.set(h, "zap", beat));
}

/// What As built takes: a built-in item's edits, its file, or both; of
/// the user's own, nothing.
#[test]
fn as_built_takes_the_edits_the_file_or_both() {
    let mut book = InstrumentBook::default();
    let h = &mut History::default();
    let built = Some(Origin::BuiltIn);
    assert!(!book.loss("Pop", built).any());
    book.edit(h, "Pop", louder(1.0));
    let unsaved = book.loss("Pop", built);
    assert_eq!((unsaved.unsaved, unsaved.saved), (true, false));
    book.keep("Pop").unwrap();
    let saved = book.loss("Pop", built);
    assert_eq!((saved.unsaved, saved.saved), (false, true));
    book.edit(h, "Pop", louder(1.0));
    let both = book.loss("Pop", Some(Origin::Edited));
    assert_eq!((both.unsaved, both.saved), (true, true));
    // The user's file of one the book has as built: the list says it.
    assert!(book.loss("Brass", Some(Origin::Edited)).saved);
    assert!(!book.loss("Brass", Some(Origin::BuiltIn)).any());
    assert!(!book.loss("Mine", Some(Origin::Own)).any());
}

/// The looks: every preset and every pass beneath, the kept ones read over
/// them (one of a preset's id over it, one of its own id its own); an edit
/// kept as it is, a preset set back as built; read again, a keep that did
/// not land is an edit again, and a look gone from disk is gone.
#[test]
fn looks_load_edit_keep_and_revert() {
    let book = LookBook::default();
    let noir = presets::named("noir").unwrap().clone();
    assert_eq!(book.get("noir"), Some(&noir));
    assert_eq!(book.get("grain"), presets::named("grain"));
    assert!(book.is_empty());
    let mine = Look {
        id: "my-noir".into(),
        ..noir.clone()
    };
    let mut over = noir.clone();
    over.layers.pop();
    let mut book = book.reloaded(vec![mine.clone(), over.clone()]);
    assert_eq!(
        (book.status("my-noir"), book.beneath("my-noir")),
        (Status::Kept, None)
    );
    assert_eq!(book.get("noir"), Some(&over));
    assert_eq!(book.beneath("noir"), Some(&noir));
    let h = &mut History::default();
    book.edit(h, "my-noir", |l| l.layers.truncate(1));
    assert_eq!(book.status("my-noir"), Status::KeptEdited);
    let edited = book.get("my-noir").unwrap().clone();
    assert_eq!(book.keep("my-noir"), Ok(edited.clone()));
    assert_eq!(book.kept("my-noir"), Some(&edited));
    // The preset under the kept one: set back as built, the file with it.
    assert_eq!(book.revert(h, "noir"), Some(true));
    assert_eq!(book.get("noir"), Some(&noir));
    // A keep that is not on disk when the book is read again is an edit
    // again; one that is, is kept.
    book.edit(h, "noir", |l| l.layers.clear());
    let cleared = book.keep("noir").unwrap();
    let unwritten = book.reloaded(vec![edited.clone()]);
    assert_eq!(unwritten.status("noir"), Status::Edited);
    assert_eq!(unwritten.get("noir"), Some(&cleared));
    let written = book.reloaded(vec![edited.clone(), cleared.clone()]);
    assert_eq!(written.status("noir"), Status::Kept);
    // One of the user's own gone from disk is gone from the book; a
    // preset stays (its keep not on disk an edit).
    let gone = written.reloaded(Vec::new());
    assert_eq!(gone.get("my-noir"), None);
    assert_eq!(gone.beneath("noir"), Some(&noir));
    assert_eq!(gone.status("noir"), Status::Edited, "its keep not on disk");
}
