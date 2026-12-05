use std::path::{Path, PathBuf};

use super::*;
use crate::library::{Library, LibraryError, Origin};
use crate::sfx::conductor::Atom;

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// A library over a folder of its own, and that folder.
fn library(dir: &jodel_testkit::TempDir) -> (Library<Instrument>, PathBuf) {
    let user = dir.join("instruments");
    (Library::<Instrument>::open(&user), user)
}

/// The built-in instruments: one named like each atom, a patch, Brass layered
/// of two of them, and the themes' own variants; each reads, and every
/// patch is whole (read over its engine's defaults). The list holds them
/// in their names' order, none of them edited.
#[test]
fn the_built_in_instruments_are_the_game_s() {
    let instruments = Instruments::built_in();
    for atom in Atom::ALL {
        let entry = instruments.entry(atom.name()).unwrap();
        assert_eq!((entry.kind, entry.origin), (Kind::Patch, Origin::BuiltIn));
    }
    assert_eq!(
        instruments.get("Brass"),
        Some(Instrument::Layers(vec![
            "BrassSaw".into(),
            "BrassPd".into()
        ]))
    );
    assert!(instruments.patch("Winter Chime").is_some());
    assert!(instruments.patch("Halloween Pop").is_some());
    let list = instruments.list();
    assert!(list.iter().all(|e| e.origin == Origin::BuiltIn));
    let names: Vec<&str> = list.iter().map(|e| e.name.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted);
    for e in &list {
        assert_eq!(
            instruments.get(&e.name),
            instruments.as_built(&e.name),
            "{}",
            e.name
        );
        assert!(instruments.get(&e.name).is_some(), "{}", e.name);
        let Some((_, bytes)) = Instrument::built_in().file(&e.name) else {
            panic!("{}", e.name)
        };
        assert!(!bytes.contains(&b'\r'), "{}: LF line endings", e.name);
    }
    assert_eq!(instruments.entry("Kazoo"), None);
    assert_eq!(instruments.get("Kazoo"), None);
    assert_eq!(instruments.clash("chime").as_deref(), Some("Chime"));
}

/// The user's edit of a built-in instrument: read over it (a file naming its
/// level alone is the built-in instrument a little louder), listed as edited;
/// one that does not read, or of the other kind (a stray `Brass.txt`), is
/// as if it were not there; set back, as built again. Saving one of the
/// other kind, or under another case, is refused.
#[test]
fn an_edit_stands_over_the_built_in_instrument() {
    let dir = jodel_testkit::TempDir::new("instruments-edit");
    let (mut library, user) = library(&dir);
    let built = library.items().patch("Chime").unwrap();
    let mut louder = built;
    louder.level += 4.0;
    library.save("Chime", &Instrument::Patch(louder)).unwrap();
    let file = user.join("Chime.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.starts_with("jodeldiplom-cache patch") && !text.contains('\r'));
    let instruments = library.items().clone();
    assert_eq!(instruments.patch("Chime"), Some(louder));
    assert_eq!(
        instruments.as_built("Chime"),
        Some(Instrument::Patch(built))
    );
    assert_eq!(instruments.entry("Chime").unwrap().origin, Origin::Edited);
    let chime = instruments
        .list()
        .into_iter()
        .find(|e| e.name == "Chime")
        .unwrap();
    assert_eq!(chime.origin, Origin::Edited);
    // Its level alone; a file that does not read.
    put(
        &file,
        &format!("engine fm\nvoice level = {}\n", louder.level),
    );
    assert_eq!(instruments.patch("Chime"), Some(louder));
    put(&file, "not an instrument");
    assert_eq!(instruments.patch("Chime"), Some(built));
    // Set back.
    library.revert("Chime").unwrap();
    library.revert("Chime").unwrap();
    assert!(!file.exists());
    assert_eq!(
        library.items().entry("Chime").unwrap().origin,
        Origin::BuiltIn
    );
    // Of the other kind: passed over, and refused; under another case:
    // refused.
    put(&user.join("Brass.txt"), "engine fm\n");
    let instruments = Instruments::over(&user);
    assert_eq!(instruments.entry("Brass").unwrap().origin, Origin::BuiltIn);
    assert_eq!(instruments.get("Brass"), instruments.as_built("Brass"));
    let layers = Instrument::Layers(vec!["Pop".into()]);
    assert!(matches!(
        library.save("Chime", &layers),
        Err(LibraryError::Kind(_))
    ));
    assert!(matches!(
        library.save("chime", &Instrument::Patch(built)),
        Err(LibraryError::Taken(_))
    ));
    // A file made by hand under another case is an instrument of its own, never
    // written over by an edit of the built-in one.
    put(&user.join("pop.txt"), "engine analog\n");
    let mut library = Library::<Instrument>::open(&user);
    assert_eq!(library.items().entry("pop").unwrap().origin, Origin::Own);
    let pop = library.items().patch("Pop").unwrap();
    assert!(matches!(
        library.save("Pop", &Instrument::Patch(pop)),
        Err(LibraryError::Taken(n)) if n == "pop"
    ));
    assert_eq!(
        std::fs::read_to_string(user.join("pop.txt")).unwrap(),
        "engine analog\n"
    );
    library.delete("pop").unwrap();
    // A layered one stands in the built-in one's place.
    let brass = Instrument::Layers(vec!["BrassPd".into()]);
    library.save("Brass", &brass).unwrap();
    assert_eq!(library.items().get("Brass"), Some(brass));
    assert!(!user.join("Brass.txt").exists());
}

/// The user's own instruments: kept under a name no instrument has (case aside),
/// listed after the built-in ones in their names' order, renamed (in
/// case alone too) and deleted; a built-in instrument is neither, and a name
/// taken or one a file cannot have is refused.
#[test]
fn the_user_s_own_instruments_are_made_renamed_and_deleted() {
    let dir = jodel_testkit::TempDir::new("instruments-own");
    let (mut library, user) = library(&dir);
    let mut pop = library.items().patch("Pop").unwrap();
    pop.reverb = 0.7;
    let wet = Instrument::Patch(pop);
    library.save_as("wet pop", &wet).unwrap();
    let big = Instrument::Layers(vec!["Pop".into(), "wet pop".into()]);
    library.save_as("Big Brass", &big).unwrap();
    let instruments = library.items();
    assert_eq!(instruments.get("wet pop"), Some(wet.clone()));
    assert_eq!(instruments.entry("wet pop").unwrap().origin, Origin::Own);
    let struck = instruments.patches("Big Brass").unwrap();
    let names: Vec<&str> = struck.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["Pop", "wet pop"]);
    assert_eq!(struck[1].1, pop);
    assert_eq!(instruments.patches("Chime").unwrap().len(), 1);
    let own: Vec<(String, Kind)> = (instruments.list().into_iter())
        .filter(|e| e.origin == Origin::Own)
        .map(|e| (e.name, e.kind))
        .collect();
    assert_eq!(
        own,
        [
            ("Big Brass".to_owned(), Kind::Layered),
            ("wet pop".to_owned(), Kind::Patch)
        ]
    );
    assert_eq!(instruments.list().last().unwrap().name, "wet pop");
    // Taken, case aside; not a name.
    for taken in ["Wet Pop", "chime", "big brass"] {
        assert!(
            matches!(library.save_as(taken, &wet), Err(LibraryError::Taken(_))),
            "{taken}"
        );
    }
    assert!(matches!(
        library.save_as("a/b", &wet),
        Err(LibraryError::Name(..))
    ));
    assert!(matches!(
        library.save("WET POP", &wet),
        Err(LibraryError::Taken(_))
    ));
    // Kept again: whole, its kind changed.
    let other = Instrument::Layers(vec!["Pop".into()]);
    library.save("wet pop", &other).unwrap();
    assert_eq!(library.items().get("wet pop"), Some(other));
    assert!(!user.join("wet pop.txt").exists());
    library.save("wet pop", &wet).unwrap();
    assert!(!user.join("wet pop.layers").exists());
    // Renamed: what is done between sees both names.
    let mut seen = None;
    library
        .rename("wet pop", "Soggy", || {
            let now = Instruments::over(&user);
            seen = Some((now.entry("wet pop").is_some(), now.entry("Soggy").is_some()));
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, Some((true, true)));
    assert_eq!(library.items().get("Soggy"), Some(wet.clone()));
    assert_eq!(library.items().entry("wet pop"), None);
    // A failure between keeps the old name.
    let failed = library.rename("Soggy", "Damp", || {
        Err(LibraryError::Remap(vec!["no".into()]))
    });
    assert!(failed.is_err());
    assert!(library.items().entry("Soggy").is_some());
    library.delete("Damp").unwrap();
    // In case alone: in place.
    library.rename("Soggy", "SOGGY", || Ok(())).unwrap();
    assert_eq!(library.items().get("SOGGY"), Some(wet.clone()));
    let names = crate::store::mover::names(&user);
    assert!(names.contains(&"SOGGY.txt".to_owned()), "{names:?}");
    assert!(!names.contains(&"Soggy.txt".to_owned()), "{names:?}");
    let ok = || Ok(());
    assert!(matches!(
        library.rename("SOGGY", "Big Brass", ok),
        Err(LibraryError::Taken(_))
    ));
    assert!(matches!(
        library.rename("Chime", "Bell 2", ok),
        Err(LibraryError::BuiltIn(_))
    ));
    assert!(matches!(
        library.rename("Nothing", "Bell 2", ok),
        Err(LibraryError::Missing(_))
    ));
    // Deleted; a built-in one is not, nor the user's own set back.
    assert!(matches!(
        library.delete("Chime"),
        Err(LibraryError::BuiltIn(_))
    ));
    assert!(matches!(library.revert("SOGGY"), Err(LibraryError::Own(_))));
    library.delete("SOGGY").unwrap();
    assert_eq!(library.items().entry("SOGGY"), None);
    assert!(matches!(
        library.delete("SOGGY"),
        Err(LibraryError::Missing(_))
    ));
}

/// The user's instruments are found while the data folder moves (where they
/// still are until they come over); new ones go where the folder goes,
/// and ones set back are gone from both places.
#[test]
fn instruments_are_kept_and_found_while_the_data_folder_moves() {
    let dir = jodel_testkit::TempDir::new("instruments-moving");
    let (old, new) = (dir.join("old/instruments"), dir.join("new/instruments"));
    let mut pop = Instruments::built_in().patch("Pop").unwrap();
    pop.level += 3.0;
    Library::<Instrument>::open(&old)
        .save("Pop", &Instrument::Patch(pop))
        .unwrap();
    let settings = dir.join("settings");
    crate::store::mover::begin(&settings, &[(dir.join("old"), dir.join("new"))]).unwrap();
    assert_eq!(Instruments::over(&old).patch("Pop"), Some(pop));
    Library::<Instrument>::open(&old)
        .save_as("Mine", &Instrument::Patch(pop))
        .unwrap();
    assert!(new.join("Mine.txt").exists());
    crate::store::mover::finish(&settings);
    assert_eq!(Instruments::over(&new).patch("Pop"), Some(pop));
    Library::<Instrument>::open(&old).revert("Pop").unwrap();
    assert_eq!(
        Instruments::over(&new).entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
    assert_eq!(
        Instruments::over(&old).entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
}

/// A patch reads back as it was written, over what it stands on; what it
/// is (`#` lines) read past, and version 1's theme and atom by
/// [`from_v1_text`] alone; a later version is not read.
#[test]
fn a_patch_reads_back_as_it_was_written() {
    let built = Instruments::built_in().patch("Glint").unwrap();
    let mut glint = built;
    glint.adsr.decay = 0.4;
    glint.mono = true;
    glint.slide = 0.05;
    let text = to_text(&glint);
    assert_eq!(from_text(&text, Some(built)), Some(glint));
    assert_eq!(from_v1_text(&text, Some(built)), Some(glint));
    let said = text.replacen("\nengine", "\n# A glint.\nengine", 1);
    assert_eq!(from_text(&said, Some(built)), Some(glint));
    let v1 = text
        .replacen("\nengine", "\ntheme classic\natom Glint\nengine", 1)
        .replace("patch 2 by", "patch 1 by");
    assert_eq!(from_v1_text(&v1, Some(built)), Some(glint));
    let later = text.replace("patch 2 by", "patch 9 by");
    assert_eq!(from_text(&later, Some(built)), None);
    assert_eq!(from_text("engine kazoo\n", None), None);
    assert_eq!(layers_from_text("# none\n\n"), None);
    assert_eq!(
        layers_from_text("# two\n BrassSaw \nBrassPd\n"),
        Some(vec!["BrassSaw".into(), "BrassPd".into()])
    );
}

/// A layered instrument saved with copies of its layers is one write: the
/// copies, then the layered file; a name taken, or given twice, refuses
/// all of it, and a write that fails takes the copies written back.
#[test]
fn an_instrument_saved_with_copies_is_written_whole_or_not_at_all() {
    let dir = jodel_testkit::TempDir::new("instruments-copies");
    let (mut library, user) = library(&dir);
    let pop = library.items().patch("Pop").unwrap();
    let layers = Instrument::Layers(vec!["Pop".into(), "Mine Pd".into()]);
    let copies = vec![("Mine Pd".to_owned(), Instrument::Patch(pop))];
    let twice = vec![
        ("Mine Pd".to_owned(), Instrument::Patch(pop)),
        ("mine pd".to_owned(), Instrument::Patch(pop)),
    ];
    assert!(library.save_with_copies("Mine", &layers, &twice).is_err());
    let taken = vec![("Chime".to_owned(), Instrument::Patch(pop))];
    assert!(library.save_with_copies("Mine", &layers, &taken).is_err());
    assert!(
        library.items().entry("Mine Pd").is_none(),
        "nothing written"
    );
    // The layered file cannot be written (a folder where it goes): the
    // copy written before it is taken back.
    std::fs::create_dir_all(user.join("Mine.layers")).unwrap();
    assert!(library.save_with_copies("Mine", &layers, &copies).is_err());
    assert!(library.items().entry("Mine Pd").is_none(), "taken back");
    std::fs::remove_dir(user.join("Mine.layers")).unwrap();
    let mut library = Library::<Instrument>::open(&user);
    library.save_with_copies("Mine", &layers, &copies).unwrap();
    assert_eq!(library.items().get("Mine"), Some(layers));
    assert_eq!(library.items().patch("Mine Pd"), Some(pop));
}

/// A layered instrument of no layers is never written (its file would not
/// read), alone or with others; a patch made layered with the patch it
/// names is one change: its layers' file written, its patch's gone.
#[test]
fn a_layered_instrument_of_no_layers_is_refused_and_one_made_layered_is_one_change() {
    let dir = jodel_testkit::TempDir::new("instruments-layers-write");
    let (mut lib, user) = library(&dir);
    let empty = Instrument::Layers(Vec::new());
    assert!(matches!(
        lib.save("Hollow", &empty),
        Err(LibraryError::Empty(_))
    ));
    assert!(matches!(
        lib.save_all("Hollow", Some(&empty), &[]),
        Err(LibraryError::Empty(_))
    ));
    let chime = lib.items().get("Chime").unwrap();
    lib.save_as("Glow", &chime).unwrap();
    let layers = Instrument::Layers(vec!["Glow 1".into()]);
    lib.save_all("Glow", Some(&layers), &[("Glow 1".into(), chime.clone())])
        .unwrap();
    assert!(user.join("Glow.layers").exists() && user.join("Glow 1.txt").exists());
    assert!(!user.join("Glow.txt").exists());
    assert_eq!(lib.items().get("Glow"), Some(layers));
    // With none to name, only the items named are kept.
    let mut louder = chime.patch().copied().unwrap();
    louder.level += 1.0;
    lib.save_all(
        "Glow",
        None,
        &[("Glow 1".into(), Instrument::Patch(louder))],
    )
    .unwrap();
    assert_eq!(lib.items().get("Glow 1"), Some(Instrument::Patch(louder)));
    assert!(user.join("Glow.layers").exists());
}

/// A file of an item's that is there but cannot be read (here a folder
/// where its file would be) is never taken for none: a save or a delete
/// of the item is refused, every file left as it was, the journal never
/// written.
#[test]
fn a_file_that_cannot_be_read_refuses_the_change() {
    let dir = jodel_testkit::TempDir::new("instruments-unreadable");
    let (mut lib, user) = library(&dir);
    let chime = lib.items().get("Chime").unwrap();
    lib.save_as("Foo", &chime).unwrap();
    durable::create_dir_all(&user.join("Foo.layers")).unwrap();
    durable::write_atomic(&user.join("Foo.layers").join("x"), b"x").unwrap();
    let mut louder = chime.patch().copied().unwrap();
    louder.level += 1.0;
    assert!(matches!(
        lib.save("Foo", &Instrument::Patch(louder)),
        Err(LibraryError::Io(_))
    ));
    assert!(lib.delete("Foo").is_err());
    let kept = crate::instruments::from_text(
        &std::fs::read_to_string(user.join("Foo.txt")).unwrap(),
        None,
    );
    assert_eq!(kept.map(Instrument::Patch), Some(chime));
    assert!(!user.join("change.journal").exists());
}
