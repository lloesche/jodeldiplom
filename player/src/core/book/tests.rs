use super::*;
use crate::library::Library;

/// An edit is its instrument's alone; kept, it stands kept until edited
/// again; reverted, the instrument as built is back; each change moves the
/// revision, an edit to the same patch does not.
#[test]
fn a_patch_is_edited_kept_and_reverted_by_instrument() {
    let mut book = InstrumentBook::default();
    let h = &mut History::default();
    let pop = book.patch("Pop").unwrap();
    let louder = |p: &mut Patch| p.level += 3.0;
    book.edit(h, "Pop", louder);
    let edited = book.patch("Pop").unwrap();
    assert_eq!(edited.level, pop.level + 3.0);
    assert_eq!(
        book.patch("Halloween Pop"),
        InstrumentBook::default().patch("Halloween Pop")
    );
    assert_eq!(book.status("Pop"), Status::Edited);
    assert_eq!(book.stored("Pop"), Some(&pop));
    let at = book.revision();
    book.edit(h, "Pop", |_| {});
    assert_eq!(book.revision(), at);
    assert_eq!(book.keep("Pop"), Ok(edited));
    assert_eq!(book.keep("Pop"), Err(Status::Kept));
    assert_eq!(book.keep("Halloween Pop"), Err(Status::AsBuilt));
    book.edit(h, "Pop", louder);
    assert_eq!(book.status("Pop"), Status::KeptEdited);
    assert_eq!(book.kept("Pop"), Some(&edited));
    // The edit since dropped: as kept; dropped again, nothing.
    assert!(book.discard(h, "Pop"));
    assert!(!book.discard(h, "Pop"));
    assert_eq!(book.patch("Pop"), Some(edited));
    book.edit(h, "Pop", louder);
    assert_eq!(book.revert(h, "Pop"), Some(true));
    assert_eq!(book.revert(h, "Pop"), None);
    assert_eq!(book.patch("Pop"), Some(pop));
    assert!(book.is_empty());
    assert!(book.revision() > at);
    // An edit back to as built is none.
    book.edit(h, "Pop", louder);
    book.edit(h, "Pop", |p| p.level -= 3.0);
    assert_eq!(book.status("Pop"), Status::AsBuilt);
    assert_eq!(book.patch("Brass"), None);
    assert_ne!(InstrumentBook::default().revision(), book.revision());
}

/// The user's own instrument: kept as its file holds it, nothing beneath
/// it to revert to (an edit of it alone goes); a reload keeps the edits
/// not kept yet, where their instruments still are.
#[test]
fn the_user_s_own_instrument_and_a_reload() {
    let dir = jodel_testkit::TempDir::new("instrument-book");
    let mut library = Library::<Instrument>::open(dir.join("instruments"));
    let mut pop = InstrumentBook::default().patch("Pop").unwrap();
    pop.reverb = 0.5;
    library.save_as("Mine", &Instrument::Patch(pop)).unwrap();
    let mut book = Book::load(library.items(), patch_of);
    let h = &mut History::default();
    assert_eq!(book.status("Mine"), Status::Kept);
    assert_eq!(book.beneath("Mine"), None);
    book.edit(h, "Mine", |p| p.level -= 2.0);
    book.edit(h, "Chime", |p| p.level -= 2.0);
    let (mine, chime) = (book.patch("Mine"), book.patch("Chime"));
    let again = book.reloaded(library.items());
    assert_eq!((again.patch("Mine"), again.patch("Chime")), (mine, chime));
    // A keep the disk does not hold (not written, or failed) is an edit
    // again; one it holds is kept.
    let mut kept = again.clone();
    kept.keep("Chime").unwrap();
    let unwritten = kept.reloaded(library.items());
    assert_eq!(unwritten.status("Chime"), Status::Edited);
    assert_eq!(unwritten.patch("Chime"), chime);
    library
        .save("Chime", &Instrument::Patch(chime.unwrap()))
        .unwrap();
    let written = kept.reloaded(library.items());
    assert_eq!(written.status("Chime"), Status::Kept);
    assert_eq!(book.revert(h, "Mine"), Some(false));
    assert_eq!(book.patch("Mine"), Some(pop));
    assert_eq!(book.revert(h, "Mine"), None);
    library.delete("Mine").unwrap();
    let gone = again.reloaded(library.items());
    assert_eq!(gone.patch("Mine"), None);
    assert_eq!(gone.patch("Chime"), chime);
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
    book.edit(h, "Pop", |p| p.level += 1.0);
    let unsaved = book.loss("Pop", built);
    assert_eq!((unsaved.unsaved, unsaved.saved), (true, false));
    assert_eq!(unsaved.said(), "Your unsaved edits go.");
    book.keep("Pop").unwrap();
    assert_eq!(
        book.loss("Pop", built).said(),
        "Your saved changes to it go."
    );
    book.edit(h, "Pop", |p| p.level += 1.0);
    let both = book.loss("Pop", Some(Origin::Edited));
    assert_eq!(
        both,
        unsaved.with(Loss {
            unsaved: false,
            saved: true
        })
    );
    assert!(both.said().contains("saved changes") && both.said().contains("unsaved edits"));
    // A layered instrument's own file: no page here, the list says it.
    assert!(book.loss("Brass", Some(Origin::Edited)).saved);
    assert!(!book.loss("Brass", Some(Origin::BuiltIn)).any());
    assert!(!book.loss("Mine", Some(Origin::Own)).any());
}
