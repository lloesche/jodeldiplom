use super::*;
use crate::library::Library;

/// An edit is its instrument's alone; kept, it stands kept until edited
/// again; reverted, the instrument as built is back; each change moves the
/// revision, an edit to the same patch does not.
#[test]
fn a_patch_is_edited_kept_and_reverted_by_instrument() {
    let mut book = InstrumentBook::default();
    let pop = book.patch("Pop").unwrap();
    let louder = |p: &mut Patch| p.level += 3.0;
    book.edit("Pop", louder);
    let edited = book.patch("Pop").unwrap();
    assert_eq!(edited.level, pop.level + 3.0);
    assert_eq!(
        book.patch("Halloween Pop"),
        InstrumentBook::default().patch("Halloween Pop")
    );
    assert_eq!(book.status("Pop"), Status::Edited);
    assert_eq!(book.stored("Pop"), Some(&pop));
    let at = book.revision();
    book.edit("Pop", |_| {});
    assert_eq!(book.revision(), at);
    assert_eq!(book.keep("Pop"), Ok(edited));
    assert_eq!(book.keep("Pop"), Err(Status::Kept));
    assert_eq!(book.keep("Halloween Pop"), Err(Status::AsBuilt));
    book.edit("Pop", louder);
    assert_eq!(book.status("Pop"), Status::KeptEdited);
    assert_eq!(book.kept("Pop"), Some(&edited));
    // The edit since dropped: as kept; dropped again, nothing.
    assert!(book.undo("Pop"));
    assert!(!book.undo("Pop"));
    assert_eq!(book.patch("Pop"), Some(edited));
    book.edit("Pop", louder);
    assert_eq!(book.revert("Pop"), Some(true));
    assert_eq!(book.revert("Pop"), None);
    assert_eq!(book.patch("Pop"), Some(pop));
    assert!(book.is_empty());
    assert!(book.revision() > at);
    // An edit back to as built is none.
    book.edit("Pop", louder);
    book.edit("Pop", |p| p.level -= 3.0);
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
    assert_eq!(book.status("Mine"), Status::Kept);
    assert_eq!(book.beneath("Mine"), None);
    book.edit("Mine", |p| p.level -= 2.0);
    book.edit("Chime", |p| p.level -= 2.0);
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
    assert_eq!(book.revert("Mine"), Some(false));
    assert_eq!(book.patch("Mine"), Some(pop));
    assert_eq!(book.revert("Mine"), None);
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
    let zap = book.get("zap").unwrap().clone();
    let beat = zap.applied(&Edit::Lands(Lands::Beat)).unwrap();
    assert!(book.set("zap", beat.clone()));
    assert_eq!(book.status("zap"), Status::Edited);
    assert_eq!(book.set_of(None).named("zap"), Some(&zap));
    assert_eq!(book.set_of(Some("zap")).named("zap"), Some(&beat));
    assert_eq!(book.keep("zap"), Ok(beat.clone()));
    assert_eq!(book.set_of(None).named("zap"), Some(&beat));
    assert!(!book.set("zap", beat));
}
