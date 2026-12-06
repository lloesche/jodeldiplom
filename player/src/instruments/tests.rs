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

/// The built-in plain instrument `name`'s patch.
fn patch(name: &str) -> Patch {
    built_in_patch(name).unwrap()
}

/// A layer labelled `label` of `patch`, its id worked out from its label.
fn layer(label: &str, patch: Patch) -> Layer {
    Layer {
        id: SoundId::stable("", label),
        label: label.to_owned(),
        patch,
        link: None,
    }
}

/// The built-in instruments: one named like each atom (Brass of two
/// layers, the rest plain), and the themes' own variants; each reads,
/// whole (every layer read over its engine's defaults). The list holds
/// them in their names' order, none of them edited.
#[test]
fn the_built_in_instruments_are_the_game_s() {
    let instruments = Instruments::built_in();
    for atom in Atom::ALL {
        let entry = instruments.entry(atom.name()).unwrap();
        assert_eq!(entry.origin, Origin::BuiltIn);
        assert!(built_in(atom.name()).is_some(), "{}", atom.name());
    }
    let brass = instruments.get("Brass").unwrap();
    assert_eq!(brass.labels(), ["BrassPd", "BrassSaw"]);
    let engines: Vec<&str> = brass.patches().map(|p| p.engine.engine()).collect();
    assert_eq!(engines, ["phase", "analog"]);
    assert!(built_in_patch("Winter Chime").is_some());
    assert!(built_in_patch("Halloween Pop").is_some());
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
        let bytes = Instrument::built_in().file(&e.name).unwrap();
        assert!(!bytes.contains(&b'\r'), "{}: LF line endings", e.name);
    }
    assert_eq!(instruments.entry("Kazoo"), None);
    assert_eq!(instruments.get("Kazoo"), None);
    assert_eq!(instruments.clash("chime").as_deref(), Some("Chime"));
}

/// The user's edit of a built-in instrument: read over it (a file naming
/// its level alone is the built-in instrument a little louder), listed as
/// edited; one that does not read is as if it were not there; set back, as
/// built again. A layered edit of a plain built-in one stands in its place,
/// each layer read over the built-in layer of its label. Saving under
/// another case is refused.
#[test]
fn an_edit_stands_over_the_built_in_instrument() {
    let dir = jodel_testkit::TempDir::new("instruments-edit");
    let (mut library, user) = library(&dir);
    let built = patch("Chime");
    let mut louder = built;
    louder.level += 4.0;
    library
        .save("Chime", &Instrument::plain("Chime", louder))
        .unwrap();
    let file = user.join("Chime.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.starts_with("jodeldiplom-cache patch 4") && !text.contains('\r'));
    assert_eq!(
        text.matches("\nlayer ").count(),
        1,
        "a plain one's: one section"
    );
    let instruments = library.items().clone();
    let chime = || instruments.get("Chime").unwrap().plain_patch();
    assert_eq!(chime(), Some(louder));
    let as_built = instruments.as_built("Chime").unwrap();
    assert_eq!(as_built.plain_patch(), Some(built));
    let mine = instruments.get("Chime").unwrap();
    assert_eq!(mine.layers()[0].id, SoundId::stable("Chime", "Chime"));
    assert_eq!(instruments.entry("Chime").unwrap().origin, Origin::Edited);
    // Its level alone; a file that does not read.
    put(
        &file,
        &format!("engine fm\nvoice level = {}\n", louder.level),
    );
    assert_eq!(chime(), Some(louder));
    put(&file, "not an instrument");
    assert_eq!(chime(), Some(built));
    // Set back.
    library.revert("Chime").unwrap();
    library.revert("Chime").unwrap();
    assert!(!file.exists());
    assert_eq!(
        library.items().entry("Chime").unwrap().origin,
        Origin::BuiltIn
    );
    // Brass's one layer louder, by its level alone: the rest its own.
    put(
        &user.join("Brass.txt"),
        &format!(
            "layer BrassPd\nengine phase\nvoice level = -1\nlayer Low\n{}",
            patch("Low").to_text()
        ),
    );
    let brass = Instruments::over(&user).get("Brass").unwrap();
    let mut pd = (built_in("Brass").unwrap().layer("BrassPd").unwrap()).patch;
    pd.level = -1.0;
    assert_eq!(brass.labels(), ["BrassPd", "Low"]);
    assert_eq!(brass.layer("BrassPd").unwrap().patch, pd);
    assert_eq!(brass.layer("Low").unwrap().patch, patch("Low"));
    std::fs::remove_file(user.join("Brass.txt")).unwrap();
    assert!(matches!(
        library.save("chime", &Instrument::plain("chime", built)),
        Err(LibraryError::Taken(_))
    ));
    // A file made by hand under another case is an instrument of its own, never
    // written over by an edit of the built-in one.
    put(&user.join("pop.txt"), "engine analog\n");
    let mut library = Library::<Instrument>::open(&user);
    assert_eq!(library.items().entry("pop").unwrap().origin, Origin::Own);
    let pop = Instrument::plain("Pop", patch("Pop"));
    assert!(matches!(
        library.save("Pop", &pop),
        Err(LibraryError::Taken(n)) if n == "pop"
    ));
    assert_eq!(
        std::fs::read_to_string(user.join("pop.txt")).unwrap(),
        "engine analog\n"
    );
    library.delete("pop").unwrap();
}

/// The user's own instruments: kept under a name no instrument has (case
/// aside), listed after the built-in ones in their names' order, renamed
/// (in case alone too: a plain one's layer then labelled by its new name)
/// and deleted; a built-in instrument is neither, and a name taken or one a
/// file cannot have is refused.
#[test]
fn the_user_s_own_instruments_are_made_renamed_and_deleted() {
    let dir = jodel_testkit::TempDir::new("instruments-own");
    let (mut library, user) = library(&dir);
    let mut pop = patch("Pop");
    pop.reverb = 0.7;
    let wet = Instrument::plain("wet pop", pop);
    library.save_as("wet pop", &wet).unwrap();
    let layers = vec![layer("Pop", patch("Pop")), layer("wet pop", pop)];
    let big = Instrument::new("Big Brass", layers).unwrap();
    library.save_as("Big Brass", &big).unwrap();
    let instruments = library.items();
    assert_eq!(instruments.get("wet pop"), Some(wet.clone()));
    assert_eq!(instruments.entry("wet pop").unwrap().origin, Origin::Own);
    assert_eq!(instruments.get("Big Brass"), Some(big));
    let own: Vec<String> = (instruments.list().into_iter())
        .filter(|e| e.origin == Origin::Own)
        .map(|e| e.name)
        .collect();
    assert_eq!(own, ["Big Brass", "wet pop"]);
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
    // Renamed: what is done between sees both names; a plain one's layer
    // follows its name.
    let mut seen = None;
    library
        .rename("wet pop", "Soggy", || {
            let now = Instruments::over(&user);
            seen = Some((now.entry("wet pop").is_some(), now.entry("Soggy").is_some()));
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, Some((true, true)));
    assert_eq!(
        library.items().get("Soggy"),
        Some(wet.clone().named("Soggy"))
    );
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
    assert_eq!(library.items().get("SOGGY"), Some(wet.named("SOGGY")));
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
    let mut pop = patch("Pop");
    pop.level += 3.0;
    let louder = Instrument::plain("Pop", pop);
    Library::<Instrument>::open(&old)
        .save("Pop", &louder)
        .unwrap();
    let settings = dir.join("settings");
    crate::store::mover::begin(&settings, &[(dir.join("old"), dir.join("new"))]).unwrap();
    assert_eq!(Instruments::over(&old).get("Pop"), Some(louder.clone()));
    Library::<Instrument>::open(&old)
        .save_as("Mine", &louder.clone().named("Mine"))
        .unwrap();
    assert!(new.join("Mine.txt").exists());
    crate::store::mover::finish(&settings);
    assert_eq!(Instruments::over(&new).get("Pop"), Some(louder));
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

/// An instrument reads back as it was written, over what it stands on: a
/// section a layer, a plain one's too; what it is (`#` lines) read past,
/// and a layer's own lines before its patch that it does not know;
/// version 1's theme and atom by [`from_v1_text`] alone, version 2's plain
/// file as it is; a later version is not read.
#[test]
fn an_instrument_reads_back_as_it_was_written() {
    let built = Instrument::plain("Glint", patch("Glint"));
    let mut glint = patch("Glint");
    glint.adsr.decay = 0.4;
    glint.mono = true;
    glint.slide = 0.05;
    let plain = Instrument::plain("Glint", glint);
    let text = plain.to_text();
    let read = |text: &str| Instrument::from_text("Glint", text, Some(&built));
    assert_eq!(read(&text), Some(plain.clone()));
    assert_eq!(from_v1_text(&text, Some(patch("Glint"))), Some(glint));
    let said = text.replacen("\nengine", "\n# A glint.\nengine", 1);
    assert_eq!(read(&said), Some(plain.clone()));
    let v1 = format!(
        "jodeldiplom-cache patch 1 by x\ntheme classic\natom Glint\n{}",
        glint.to_text()
    );
    assert_eq!(from_v1_text(&v1, Some(patch("Glint"))), Some(glint));
    // An older plain file, its patch alone: its id the built-in layer's.
    let v2 = format!("jodeldiplom-cache patch 2 by x\n{}", glint.to_text());
    assert_eq!(read(&v2), Some(plain));
    let version = format!("patch {} by", cache::PATCH.version);
    let later = text.replace(&version, "patch 9 by");
    assert_eq!(read(&later), None);
    assert_eq!(Instrument::from_text("K", "engine kazoo\n", None), None);
    // Two layers: in their order by label whatever the file's, each
    // section's own lines before its patch passed over (a later player's).
    let two = Instrument::new(
        "Duo",
        vec![layer("Zing", glint), layer("Air", patch("Air"))],
    )
    .unwrap();
    assert_eq!(two.labels(), ["Air", "Zing"]);
    let text = two.to_text();
    assert!(text.contains("\nlayer Air\nid ") && text.contains("\nlayer Zing\nid "));
    assert_eq!(Instrument::from_text("Duo", &text, None), Some(two.clone()));
    let from = text.replace("layer Zing\n", "layer Zing\nfrom Glint\ncolour blue\n");
    assert_eq!(Instrument::from_text("Duo", &from, None), Some(two));
}

/// An instrument is whole or does not read: one to [`MOST_LAYERS`]
/// layers, no two labelled alike, nothing before its first layer; one
/// layer alone is labelled as its instrument.
#[test]
fn an_instrument_is_one_to_eight_layers_labelled_apart() {
    let p = patch("Pop");
    let many = |n: usize| {
        (0..n)
            .map(|k| layer(&format!("L{k}"), p))
            .collect::<Vec<_>>()
    };
    assert!(Instrument::new("X", Vec::new()).is_none());
    assert!(Instrument::new("X", many(MOST_LAYERS)).is_some());
    assert!(Instrument::new("X", many(MOST_LAYERS + 1)).is_none());
    assert!(Instrument::new("X", vec![layer("A", p), layer("A", p)]).is_none());
    assert!(Instrument::new("X", vec![layer("A", p), layer("", p)]).is_none());
    assert_eq!(
        Instrument::new("X", vec![layer("A", p)]).unwrap().labels(),
        ["X"]
    );
    // The labels sorted as names are read: `L2` before `L10`.
    let sorted = Instrument::new("X", vec![layer("L10", p), layer("L2", p)]).unwrap();
    assert_eq!(sorted.labels(), ["L2", "L10"]);
    let body = p.to_text();
    let text = |s: String| cache::PATCH.wrap(&s);
    let read = |s: String| Instrument::from_text("X", &text(s), None);
    assert!(
        read(format!("layer A\n{body}layer A\n{body}")).is_none(),
        "alike"
    );
    assert!(read(format!("{body}layer A\n{body}")).is_none(), "before");
    let nine: String = (0..9).map(|k| format!("layer L{k}\n{body}")).collect();
    assert!(read(nine).is_none(), "too many");
    assert!(read("layer A\n".to_owned()).is_none(), "no patch");
    // Joined: labels made clear of the others, refused past the most.
    let (joined, given) = Instrument::joined(
        "X",
        vec![layer("Pop", p)],
        vec![layer("Pop", p), layer("Air", p)],
    )
    .unwrap();
    assert_eq!(given, ["Air", "Pop 2"]);
    assert_eq!(joined.labels(), ["Air", "Pop", "Pop 2"]);
    let why = Instrument::joined("X", many(7), many(2)).unwrap_err();
    assert!(why.contains("9 layers"), "{why}");
    // A copy beside its own copy: numbered from its name.
    let (_, given) = Instrument::joined(
        "X",
        vec![layer("Chime", p), layer("Chime 2", p)],
        vec![layer("Chime 2", p)],
    )
    .unwrap();
    assert_eq!(given, ["Chime 3"]);
    // One alone: labelled as its instrument.
    let (_, given) = Instrument::joined("X", Vec::new(), vec![layer("Pop", p)]).unwrap();
    assert_eq!(given, ["X"]);
    // No parameter of any engine is taken for a layer's line.
    for engine in AnyParams::ENGINES {
        let patch = Patch::new(AnyParams::of_engine(engine).unwrap());
        assert!(
            patch.knobs().all(|n| !n.spec.key().starts_with(LAYER)),
            "{engine}"
        );
    }
}

/// A file of an item's that is there but cannot be read (here a folder
/// where its file would be) is never taken for none: a save or a delete
/// of the item is refused, every file left as it was, the journal never
/// written.
#[test]
fn a_file_that_cannot_be_read_refuses_the_change() {
    let dir = jodel_testkit::TempDir::new("instruments-unreadable");
    let user = dir.join("instruments");
    durable::create_dir_all(&user.join("Foo.txt")).unwrap();
    durable::write_atomic(&user.join("Foo.txt").join("x"), b"x").unwrap();
    let mut lib = Library::<Instrument>::open(&user);
    let foo = Instrument::plain("Foo", patch("Chime"));
    assert!(matches!(lib.save("Foo", &foo), Err(LibraryError::Io(_))));
    assert!(lib.delete("Foo").is_err());
    assert!(user.join("Foo.txt").join("x").exists());
    assert!(!user.join("change.journal").exists());
}
