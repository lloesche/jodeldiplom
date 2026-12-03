use super::*;
use crate::sfx::conductor::Atom;

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// A library over a folder of its own, and that folder.
fn library(dir: &jodel_testkit::TempDir) -> (Sounds, PathBuf) {
    let user = dir.join("sounds");
    (Sounds::over(&user), user)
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
}

/// A sound's name: what a file system holds on every system, a remark's
/// `#` and a device's name not.
#[test]
fn a_sound_s_name_is_checked() {
    for good in ["Chime", "Winter Chime", "My pop 2", "Glöckchen", "a.b"] {
        assert_eq!(check_name(good), Ok(()), "{good}");
    }
    let long = "x".repeat(NAME_MAX + 1);
    for bad in [
        "", " Pop", "Pop ", ".Pop", "#Pop", "Pop.", "a/b", "a\\b", "a:b", "a?b", "a*b", "a\"b",
        "a<b", "a|b", "a\nb", "con", "NUL", "com1", "LPT9.txt", &long,
    ] {
        assert!(check_name(bad).is_err(), "{bad:?}");
    }
    assert_eq!(check_name("Console"), Ok(()));
    assert_eq!(check_name(&"x".repeat(NAME_MAX)), Ok(()));
}

/// The user's edit of a built-in sound: read over it (a file naming its
/// level alone is the built-in sound a little louder), listed as edited;
/// one that does not read, or of the other kind, is as if it were not
/// there; set back, as built again. Saving one of the other kind is
/// refused.
#[test]
fn an_edit_stands_over_the_built_in_sound() {
    let dir = jodel_testkit::TempDir::new("sounds-edit");
    let (sounds, user) = library(&dir);
    let built = sounds.patch("Chime").unwrap();
    let mut louder = built;
    louder.level += 4.0;
    save(&sounds, "Chime", &Sound::Patch(louder)).unwrap();
    let file = user.join("Chime.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.starts_with("jodeldiplom-cache patch") && !text.contains('\r'));
    assert_eq!(sounds.patch("Chime"), Some(louder));
    assert_eq!(sounds.as_built("Chime"), Some(Sound::Patch(built)));
    assert_eq!(sounds.entry("Chime").unwrap().origin, Origin::Edited);
    let chime = sounds
        .list()
        .into_iter()
        .find(|e| e.name == "Chime")
        .unwrap();
    assert_eq!(chime.origin, Origin::Edited);
    // Its level alone.
    put(
        &file,
        &format!("engine fm\nvoice level = {}\n", louder.level),
    );
    assert_eq!(sounds.patch("Chime"), Some(louder));
    put(&file, "not a sound");
    assert_eq!(sounds.patch("Chime"), Some(built));
    // Set back.
    revert(&sounds, "Chime").unwrap();
    revert(&sounds, "Chime").unwrap();
    assert!(!file.exists());
    assert_eq!(sounds.entry("Chime").unwrap().origin, Origin::BuiltIn);
    // Of the other kind: passed over, and refused.
    put(&user.join("Chime.layers"), "Pop\n");
    assert_eq!(sounds.patch("Chime"), Some(built));
    assert_eq!(sounds.entry("Chime").unwrap().origin, Origin::BuiltIn);
    let layers = Sound::Layers(vec!["Pop".into()]);
    assert!(matches!(
        save(&sounds, "Chime", &layers),
        Err(SoundError::Kind(_))
    ));
    revert(&sounds, "Chime").unwrap();
    assert!(!user.join("Chime.layers").exists());
    // A layered one stands in the built-in one's place.
    let brass = Sound::Layers(vec!["BrassPd".into()]);
    save(&sounds, "Brass", &brass).unwrap();
    assert_eq!(sounds.sound("Brass"), Some(brass));
}

/// The user's own sounds: kept under a name no sound has (case aside),
/// listed after the built-in ones in their names' order, renamed (in
/// case alone too) and deleted; a built-in sound is neither, and a name
/// taken or one a file cannot have is refused.
#[test]
fn the_user_s_own_sounds_are_made_renamed_and_deleted() {
    let dir = jodel_testkit::TempDir::new("sounds-own");
    let (sounds, user) = library(&dir);
    let mut pop = sounds.patch("Pop").unwrap();
    pop.reverb = 0.7;
    let wet = Sound::Patch(pop);
    save_as(&sounds, "wet pop", &wet).unwrap();
    save_as(
        &sounds,
        "Big Brass",
        &Sound::Layers(vec!["Pop".into(), "wet pop".into()]),
    )
    .unwrap();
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
            matches!(save_as(&sounds, taken, &wet), Err(SoundError::Taken(_))),
            "{taken}"
        );
    }
    assert!(matches!(
        save_as(&sounds, "a/b", &wet),
        Err(SoundError::Name(..))
    ));
    assert!(matches!(
        save(&sounds, "WET POP", &wet),
        Err(SoundError::Taken(_))
    ));
    // Kept again: whole, its kind changed.
    let other = Sound::Layers(vec!["Pop".into()]);
    save(&sounds, "wet pop", &other).unwrap();
    assert_eq!(sounds.sound("wet pop"), Some(other));
    assert!(!user.join("wet pop.txt").exists());
    save(&sounds, "wet pop", &wet).unwrap();
    assert!(!user.join("wet pop.layers").exists());
    // Renamed.
    rename(&sounds, "wet pop", "Soggy").unwrap();
    assert_eq!(sounds.sound("Soggy"), Some(wet.clone()));
    assert_eq!(sounds.entry("wet pop"), None);
    rename(&sounds, "Soggy", "SOGGY").unwrap();
    assert_eq!(sounds.sound("SOGGY"), Some(wet.clone()));
    let names = crate::store::mover::names(&user);
    assert!(names.contains(&"SOGGY.txt".to_owned()), "{names:?}");
    assert!(!names.contains(&"Soggy.txt".to_owned()), "{names:?}");
    assert!(matches!(
        rename(&sounds, "SOGGY", "Big Brass"),
        Err(SoundError::Taken(_))
    ));
    assert!(matches!(
        rename(&sounds, "Chime", "Bell 2"),
        Err(SoundError::BuiltIn(_))
    ));
    assert!(matches!(
        rename(&sounds, "Nothing", "Bell 2"),
        Err(SoundError::Missing(_))
    ));
    // Deleted; a built-in one is not, nor set back as built.
    assert!(matches!(
        delete(&sounds, "Chime"),
        Err(SoundError::BuiltIn(_))
    ));
    assert!(revert(&sounds, "SOGGY").is_err());
    delete(&sounds, "SOGGY").unwrap();
    assert_eq!(sounds.entry("SOGGY"), None);
    assert!(matches!(
        delete(&sounds, "SOGGY"),
        Err(SoundError::Missing(_))
    ));
    // The built-in library writes nothing.
    assert!(save_as(&Sounds::built_in(), "Mine", &wet).is_err());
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
    save(&Sounds::over(&old), "Pop", &Sound::Patch(pop)).unwrap();
    let settings = dir.join("settings");
    crate::store::mover::begin(&settings, &[(dir.join("old"), dir.join("new"))]).unwrap();
    assert_eq!(Sounds::over(&old).patch("Pop"), Some(pop));
    save_as(&Sounds::over(&old), "Mine", &Sound::Patch(pop)).unwrap();
    assert!(new.join("Mine.txt").exists());
    crate::store::mover::finish(&settings);
    assert_eq!(Sounds::over(&new).patch("Pop"), Some(pop));
    revert(&Sounds::over(&old), "Pop").unwrap();
    assert_eq!(
        Sounds::over(&new).entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
    assert_eq!(
        Sounds::over(&old).entry("Pop").unwrap().origin,
        Origin::BuiltIn
    );
}

/// A patch reads back as it was written, over what it stands on; its
/// theme and atom (version 1's) and what it is (`#` lines) read past; a
/// later version is not read.
#[test]
fn a_patch_reads_back_as_it_was_written() {
    let built = Sounds::built_in().patch("Glint").unwrap();
    let mut glint = built;
    glint.adsr.decay = 0.4;
    glint.mono = true;
    glint.slide = 0.05;
    let text = to_text(&glint);
    assert_eq!(from_text(&text, Some(built)), Some(glint));
    let said = text.replacen(
        "\nengine",
        "\n# A glint.\ntheme classic\natom Glint\nengine",
        1,
    );
    let v1 = said.replace("patch 2 by", "patch 1 by");
    assert_eq!(from_text(&v1, Some(built)), Some(glint));
    let later = text.replace("patch 2 by", "patch 9 by");
    assert_eq!(from_text(&later, Some(built)), None);
    assert_eq!(from_text("engine kazoo\n", None), None);
    assert_eq!(layers_from_text("# none\n\n"), None);
    assert_eq!(
        layers_from_text("# two\n BrassSaw \nBrassPd\n"),
        Some(vec!["BrassSaw".into(), "BrassPd".into()])
    );
}
