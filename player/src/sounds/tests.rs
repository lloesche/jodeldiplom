use super::*;
use crate::sfx::conductor::Atom;

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// A library over a folder of its own, and that folder.
fn library(dir: &jodel_testkit::TempDir) -> (Library, PathBuf) {
    let user = dir.join("sounds");
    (Library::open(&user), user)
}

/// The built-in sounds: one named like each atom, a patch, Brass layered
/// of two of them, and the themes' own variants; each reads, and every
/// patch is whole (read over its engine's defaults). The list holds them
/// in their names' order, none of them edited.
#[test]
fn the_built_in_sounds_are_the_game_s() {
    let sounds = Sounds::built_in();
    for atom in Atom::ALL {
        let entry = sounds.entry(atom.name()).unwrap();
        assert_eq!((entry.kind, entry.origin), (Kind::Patch, Origin::BuiltIn));
    }
    assert_eq!(
        sounds.sound("Brass"),
        Some(Sound::Layers(vec!["BrassSaw".into(), "BrassPd".into()]))
    );
    assert!(sounds.patch("Winter Chime").is_some());
    assert!(sounds.patch("Halloween Pop").is_some());
    let list = sounds.list();
    assert!(list.iter().all(|e| e.origin == Origin::BuiltIn));
    let names: Vec<&str> = list.iter().map(|e| e.name.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted);
    for e in &list {
        assert_eq!(
            sounds.sound(&e.name),
            sounds.as_built(&e.name),
            "{}",
            e.name
        );
        assert!(sounds.sound(&e.name).is_some(), "{}", e.name);
        let Some((_, bytes)) = built_in_file(&e.name) else {
            panic!("{}", e.name)
        };
        assert!(!bytes.contains(&b'\r'), "{}: LF line endings", e.name);
    }
    assert_eq!(sounds.entry("Kazoo"), None);
    assert_eq!(sounds.sound("Kazoo"), None);
    assert_eq!(sounds.clash("chime").as_deref(), Some("Chime"));
}

/// The user's edit of a built-in sound: read over it (a file naming its
/// level alone is the built-in sound a little louder), listed as edited;
/// one that does not read, or of the other kind (a stray `Brass.txt`), is
/// as if it were not there; set back, as built again. Saving one of the
/// other kind, or under another case, is refused.
#[test]
fn an_edit_stands_over_the_built_in_sound() {
    let dir = jodel_testkit::TempDir::new("sounds-edit");
    let (mut library, user) = library(&dir);
    let built = library.sounds().patch("Chime").unwrap();
    let mut louder = built;
    louder.level += 4.0;
    library.save("Chime", &Sound::Patch(louder)).unwrap();
    let file = user.join("Chime.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.starts_with("jodeldiplom-cache patch") && !text.contains('\r'));
    let sounds = library.sounds().clone();
    assert_eq!(sounds.patch("Chime"), Some(louder));
    assert_eq!(sounds.as_built("Chime"), Some(Sound::Patch(built)));
    assert_eq!(sounds.entry("Chime").unwrap().origin, Origin::Edited);
    let chime = sounds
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
    assert_eq!(sounds.patch("Chime"), Some(louder));
    put(&file, "not a sound");
    assert_eq!(sounds.patch("Chime"), Some(built));
    // Set back.
    library.revert("Chime").unwrap();
    library.revert("Chime").unwrap();
    assert!(!file.exists());
    assert_eq!(
        library.sounds().entry("Chime").unwrap().origin,
        Origin::BuiltIn
    );
    // Of the other kind: passed over, and refused; under another case:
    // refused.
    put(&user.join("Brass.txt"), "engine fm\n");
    let sounds = Sounds::over(&user);
    assert_eq!(sounds.entry("Brass").unwrap().origin, Origin::BuiltIn);
    assert_eq!(sounds.sound("Brass"), sounds.as_built("Brass"));
    let layers = Sound::Layers(vec!["Pop".into()]);
    assert!(matches!(
        library.save("Chime", &layers),
        Err(SoundError::Kind(_))
    ));
    assert!(matches!(
        library.save("chime", &Sound::Patch(built)),
        Err(SoundError::Taken(_))
    ));
    // A file made by hand under another case is a sound of its own, never
    // written over by an edit of the built-in one.
    put(&user.join("pop.txt"), "engine analog\n");
    let mut library = Library::open(&user);
    assert_eq!(library.sounds().entry("pop").unwrap().origin, Origin::Own);
    let pop = library.sounds().patch("Pop").unwrap();
    assert!(matches!(
        library.save("Pop", &Sound::Patch(pop)),
        Err(SoundError::Taken(n)) if n == "pop"
    ));
    assert_eq!(
        std::fs::read_to_string(user.join("pop.txt")).unwrap(),
        "engine analog\n"
    );
    library.delete("pop").unwrap();
    // A layered one stands in the built-in one's place.
    let brass = Sound::Layers(vec!["BrassPd".into()]);
    library.save("Brass", &brass).unwrap();
    assert_eq!(library.sounds().sound("Brass"), Some(brass));
    assert!(!user.join("Brass.txt").exists());
}

/// The user's own sounds: kept under a name no sound has (case aside),
/// listed after the built-in ones in their names' order, renamed (in
/// case alone too) and deleted; a built-in sound is neither, and a name
/// taken or one a file cannot have is refused.
#[test]
fn the_user_s_own_sounds_are_made_renamed_and_deleted() {
    let dir = jodel_testkit::TempDir::new("sounds-own");
    let (mut library, user) = library(&dir);
    let mut pop = library.sounds().patch("Pop").unwrap();
    pop.reverb = 0.7;
    let wet = Sound::Patch(pop);
    library.save_as("wet pop", &wet).unwrap();
    let big = Sound::Layers(vec!["Pop".into(), "wet pop".into()]);
    library.save_as("Big Brass", &big).unwrap();
    let sounds = library.sounds();
    assert_eq!(sounds.sound("wet pop"), Some(wet.clone()));
    assert_eq!(sounds.entry("wet pop").unwrap().origin, Origin::Own);
    let struck = sounds.patches("Big Brass").unwrap();
    let names: Vec<&str> = struck.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["Pop", "wet pop"]);
    assert_eq!(struck[1].1, pop);
    assert_eq!(sounds.patches("Chime").unwrap().len(), 1);
    let own: Vec<(String, Kind)> = (sounds.list().into_iter())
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
    assert_eq!(sounds.list().last().unwrap().name, "wet pop");
    // Taken, case aside; not a name.
    for taken in ["Wet Pop", "chime", "big brass"] {
        assert!(
            matches!(library.save_as(taken, &wet), Err(SoundError::Taken(_))),
            "{taken}"
        );
    }
    assert!(matches!(
        library.save_as("a/b", &wet),
        Err(SoundError::Name(..))
    ));
    assert!(matches!(
        library.save("WET POP", &wet),
        Err(SoundError::Taken(_))
    ));
    // Kept again: whole, its kind changed.
    let other = Sound::Layers(vec!["Pop".into()]);
    library.save("wet pop", &other).unwrap();
    assert_eq!(library.sounds().sound("wet pop"), Some(other));
    assert!(!user.join("wet pop.txt").exists());
    library.save("wet pop", &wet).unwrap();
    assert!(!user.join("wet pop.layers").exists());
    // Renamed: what is done between sees both names.
    let mut seen = None;
    library
        .rename("wet pop", "Soggy", || {
            let now = Sounds::over(&user);
            seen = Some((now.entry("wet pop").is_some(), now.entry("Soggy").is_some()));
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, Some((true, true)));
    assert_eq!(library.sounds().sound("Soggy"), Some(wet.clone()));
    assert_eq!(library.sounds().entry("wet pop"), None);
    // A failure between keeps the old name.
    let failed = library.rename("Soggy", "Damp", || {
        Err(SoundError::Remap(vec!["no".into()]))
    });
    assert!(failed.is_err());
    assert!(library.sounds().entry("Soggy").is_some());
    library.delete("Damp").unwrap();
    // In case alone: in place.
    library.rename("Soggy", "SOGGY", || Ok(())).unwrap();
    assert_eq!(library.sounds().sound("SOGGY"), Some(wet.clone()));
    let names = crate::store::mover::names(&user);
    assert!(names.contains(&"SOGGY.txt".to_owned()), "{names:?}");
    assert!(!names.contains(&"Soggy.txt".to_owned()), "{names:?}");
    let ok = || Ok(());
    assert!(matches!(
        library.rename("SOGGY", "Big Brass", ok),
        Err(SoundError::Taken(_))
    ));
    assert!(matches!(
        library.rename("Chime", "Bell 2", ok),
        Err(SoundError::BuiltIn(_))
    ));
    assert!(matches!(
        library.rename("Nothing", "Bell 2", ok),
        Err(SoundError::Missing(_))
    ));
    // Deleted; a built-in one is not, nor the user's own set back.
    assert!(matches!(
        library.delete("Chime"),
        Err(SoundError::BuiltIn(_))
    ));
    assert!(matches!(library.revert("SOGGY"), Err(SoundError::Own(_))));
    library.delete("SOGGY").unwrap();
    assert_eq!(library.sounds().entry("SOGGY"), None);
    assert!(matches!(
        library.delete("SOGGY"),
        Err(SoundError::Missing(_))
    ));
}

/// The user's sounds are found while the data folder moves (where they
/// still are until they come over); new ones go where the folder goes,
/// and ones set back are gone from both places.
#[test]
fn sounds_are_kept_and_found_while_the_data_folder_moves() {
    let dir = jodel_testkit::TempDir::new("sounds-moving");
    let (old, new) = (dir.join("old/sounds"), dir.join("new/sounds"));
    let mut pop = Sounds::built_in().patch("Pop").unwrap();
    pop.level += 3.0;
    Library::open(&old).save("Pop", &Sound::Patch(pop)).unwrap();
    let settings = dir.join("settings");
    crate::store::mover::begin(&settings, &[(dir.join("old"), dir.join("new"))]).unwrap();
    assert_eq!(Sounds::over(&old).patch("Pop"), Some(pop));
    Library::open(&old)
        .save_as("Mine", &Sound::Patch(pop))
        .unwrap();
    assert!(new.join("Mine.txt").exists());
    crate::store::mover::finish(&settings);
    assert_eq!(Sounds::over(&new).patch("Pop"), Some(pop));
    Library::open(&old).revert("Pop").unwrap();
    assert_eq!(
        Sounds::over(&new).entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
    assert_eq!(
        Sounds::over(&old).entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
}

/// A patch reads back as it was written, over what it stands on; what it
/// is (`#` lines) read past, and version 1's theme and atom by
/// [`from_v1_text`] alone; a later version is not read.
#[test]
fn a_patch_reads_back_as_it_was_written() {
    let built = Sounds::built_in().patch("Glint").unwrap();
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

/// A layered sound saved with copies of its layers is one write: the
/// copies, then the layered file; a name taken, or given twice, refuses
/// all of it, and a write that fails takes the copies written back.
#[test]
fn a_sound_saved_with_copies_is_written_whole_or_not_at_all() {
    let dir = jodel_testkit::TempDir::new("sounds-copies");
    let (mut library, user) = library(&dir);
    let pop = library.sounds().patch("Pop").unwrap();
    let layers = Sound::Layers(vec!["Pop".into(), "Mine Pd".into()]);
    let copies = vec![("Mine Pd".to_owned(), pop)];
    let twice = vec![("Mine Pd".to_owned(), pop), ("mine pd".to_owned(), pop)];
    assert!(library.save_with_copies("Mine", &layers, &twice).is_err());
    let taken = vec![("Chime".to_owned(), pop)];
    assert!(library.save_with_copies("Mine", &layers, &taken).is_err());
    assert!(
        library.sounds().entry("Mine Pd").is_none(),
        "nothing written"
    );
    // The layered file cannot be written (a folder where it goes): the
    // copy written before it is taken back.
    std::fs::create_dir_all(user.join("Mine.layers")).unwrap();
    assert!(library.save_with_copies("Mine", &layers, &copies).is_err());
    assert!(library.sounds().entry("Mine Pd").is_none(), "taken back");
    std::fs::remove_dir(user.join("Mine.layers")).unwrap();
    let mut library = Library::open(&user);
    library.save_with_copies("Mine", &layers, &copies).unwrap();
    assert_eq!(library.sounds().sound("Mine"), Some(layers));
    assert_eq!(library.sounds().patch("Mine Pd"), Some(pop));
}
