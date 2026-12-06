use std::collections::HashSet;

use super::*;
use crate::core::book::InstrumentBook;
use crate::instruments::{built_in, built_in_patch, Instruments};
use crate::library::{Item, Library, LibraryError};
use crate::store::dirs::Data;
use crate::store::library::Libraries;

/// The built-in plain instrument `name`'s patch.
fn patch(name: &str) -> Patch {
    built_in_patch(name).unwrap()
}

/// `p` a little louder: another patch.
fn louder(mut p: Patch) -> Patch {
    p.level += 2.0;
    p
}

/// A sound labelled `label` of `patch`, its id `id`, linked to `from`.
fn sound(label: &str, patch: Patch, id: u128, from: Option<(u128, bool)>) -> Layer {
    Layer {
        label: label.to_owned(),
        patch,
        id: SoundId(id),
        link: from.map(|(f, own)| Link {
            from: SoundId(f),
            own,
        }),
    }
}

/// The instrument `name` of `layers`.
fn inst(name: &str, layers: Vec<Layer>) -> Instrument {
    Instrument::new(name, layers).unwrap()
}

/// `all` as a sync looks at them, none edited but those named `edited`.
fn shelved<'a>(all: &'a [(&'a str, Instrument)], edited: &[&str]) -> Vec<Shelved<'a>> {
    (all.iter())
        .map(|(name, now)| Shelved {
            name,
            now,
            edited: edited.contains(name),
        })
        .collect()
}

/// The names of the instruments `plan` writes.
fn writes(plan: &Plan) -> Vec<&str> {
    plan.writes.keys().map(String::as_str).collect()
}

/// A sound's id, its link and `own` are written between its `layer` line
/// and its `engine` line, and read back as written; a plain instrument is
/// written as one section too. An id is 32 lowercase hex characters; one
/// that is not is read past.
#[test]
fn ids_links_and_own_are_written_and_read_back() {
    let a = sound("A", patch("Chime"), 0xab, None);
    let b = sound("B", patch("Pop"), 0xcd, Some((0xab, false)));
    let c = sound("C", patch("Air"), 0xef, Some((0x12, true)));
    let three = inst("Three", vec![a, b, c]);
    let text = three.to_text();
    let lines: Vec<&str> = text.lines().collect();
    let at = lines.iter().position(|l| *l == "layer B").unwrap();
    assert_eq!(
        lines[at + 1..at + 4],
        [
            "id 000000000000000000000000000000cd",
            "from 000000000000000000000000000000ab",
            "engine analog"
        ]
    );
    let at = lines.iter().position(|l| *l == "layer C").unwrap();
    assert_eq!(lines[at + 3], "own");
    assert_eq!(Instrument::from_text("Three", &text, None), Some(three));
    let plain = Instrument::plain("Solo", patch("Pop"));
    let text = plain.to_text();
    assert!(text.contains("\nlayer Solo\nid ") && !text.contains("\nfrom "));
    assert_eq!(Instrument::from_text("Solo", &text, None), Some(plain));
    assert_eq!(SoundId::parse("ab"), None);
    assert_eq!(SoundId::parse(&"g".repeat(32)), None);
    let minted = SoundId::mint();
    assert_eq!(SoundId::parse(&minted.to_string()), Some(minted));
    assert_ne!(SoundId::mint(), SoundId::mint());
    assert_eq!(minted.to_string().len(), 32);
}

/// A file without ids (an older player's) reads with ids worked out from
/// the instrument's name and each layer's label, the same at every reading;
/// a layer over a built-in one takes the built-in one's. Reading alone
/// writes nothing (the library writes them: [`Libraries::write_ids`]);
/// a save writes them.
#[test]
fn an_old_file_reads_with_stable_ids() {
    let dir = jodel_testkit::TempDir::new("links-old");
    let user = dir.join("instruments");
    let mut library = Library::<Instrument>::open(&user);
    let old = format!(
        "jodeldiplom-cache patch 3 by x\nlayer Hi\n{}layer Lo\n{}",
        patch("Pop").to_text(),
        patch("Low").to_text()
    );
    durable::write_atomic(&user.join("Mine.txt"), old.as_bytes()).unwrap();
    let plain = "engine fm\nvoice level = -3\n";
    durable::write_atomic(&user.join("Chime.txt"), plain.as_bytes()).unwrap();
    let first = Instruments::over(&user).get("Mine").unwrap();
    let again = Instruments::over(&user).get("Mine").unwrap();
    assert_eq!(first, again);
    assert_eq!(first.layer("Hi").unwrap().id, SoundId::stable("Mine", "Hi"));
    assert_eq!(first.layer("Lo").unwrap().id, SoundId::stable("Mine", "Lo"));
    let chime = Instruments::over(&user).get("Chime").unwrap();
    let built = built_in("Chime").unwrap();
    assert_eq!(chime.layers()[0].id, built.layers()[0].id);
    assert_eq!(
        std::fs::read_to_string(user.join("Mine.txt")).unwrap(),
        old,
        "nothing written on read"
    );
    library.save("Mine", &first).unwrap();
    let text = std::fs::read_to_string(user.join("Mine.txt")).unwrap();
    assert!(text.contains(&format!("id {}", SoundId::stable("Mine", "Hi"))));
    assert_eq!(Instruments::over(&user).get("Mine"), Some(first));
}

/// A copy links to an original, never to another copy: copying a linked
/// copy links to its original; a copy kept as its own, or a sound whose
/// link is its own id, counts as an original of its own. Save as makes
/// every layer such a copy.
#[test]
fn copies_link_to_an_original_one_step_deep() {
    let original = Layer::new("A", patch("Chime"));
    let copy = original.copy();
    assert_ne!(copy.id, original.id);
    assert_eq!(copy.linked_to(), Some(original.id));
    assert_eq!(original.linked_to(), None);
    let copy_of_copy = copy.copy();
    assert_eq!(copy_of_copy.linked_to(), Some(original.id), "flat");
    let mut own = copy.clone();
    own.link.as_mut().unwrap().own = true;
    assert_eq!(own.linked_to(), None);
    assert_eq!(own.copied_from(), Some(original.id));
    assert_eq!(own.copy().linked_to(), Some(own.id));
    let mut selfish = Layer::new("S", patch("Pop"));
    selfish.link = Some(Link {
        from: selfish.id,
        own: false,
    });
    assert_eq!(selfish.linked_to(), None);
    assert_eq!(selfish.copied_from(), None);
    assert_eq!(selfish.copy().linked_to(), Some(selfish.id));
    let mut beside = copy.clone();
    beside.label = "B".to_owned();
    let saved_as = inst("X", vec![original.clone(), beside]).copied();
    let links: Vec<Option<SoundId>> = saved_as.layers().iter().map(Layer::linked_to).collect();
    assert_eq!(links, [Some(original.id), Some(original.id)]);
    assert!(saved_as
        .layers()
        .iter()
        .all(|l| l.id != original.id && l.id != copy.id));
}

/// Every built-in sound has its id written in its file, and no two have
/// the same.
#[test]
fn every_built_in_sound_has_an_id_of_its_own() {
    let mut seen = HashSet::new();
    for (name, bytes) in Instrument::built_in().files() {
        let text = std::str::from_utf8(bytes).unwrap();
        let layers = text.lines().filter(|l| l.starts_with("layer ")).count();
        let ids = text.lines().filter(|l| l.starts_with("id ")).count();
        assert!(layers > 0 && layers == ids, "{name}: an id a layer");
        let built = built_in(name).unwrap();
        for l in built.layers() {
            assert!(text.contains(&format!("id {}", l.id)), "{name}: written");
            assert!(seen.insert(l.id), "{name}'s {} has an id taken", l.label);
        }
    }
}

/// Two user's files with the same ids (one copied by hand): the one read
/// second in the list's order is given other ids, the same at every
/// reading; the first keeps its own, and a copy linked to it still finds
/// it. One taking a built-in sound's id gives way to the built-in one.
#[test]
fn a_sound_read_second_under_a_taken_id_is_given_another() {
    let dir = jodel_testkit::TempDir::new("links-twice");
    let user = dir.join("instruments");
    let mut library = Library::<Instrument>::open(&user);
    let a = inst("Alpha", vec![sound("Alpha", patch("Pop"), 0x1, None)]);
    library.save_as("Alpha", &a).unwrap();
    let alpha = std::fs::read(user.join("Alpha.txt")).unwrap();
    durable::write_atomic(&user.join("Beta.txt"), &alpha).unwrap();
    let chime = built_in("Chime").unwrap().layers()[0].id;
    let c = inst(
        "Gamma",
        vec![
            sound("G", patch("Air"), chime.0, None),
            sound("H", patch("Air"), 0x3, Some((0x1, false))),
        ],
    );
    library.save_as("Gamma", &c).unwrap();
    let book = InstrumentBook::default().reloaded(library.items());
    let id = |name: &str, k: usize| book.get(name).unwrap().layers()[k].id;
    assert_eq!(id("Alpha", 0), SoundId(0x1));
    assert_ne!(id("Beta", 0), SoundId(0x1));
    assert_ne!(id("Gamma", 0), chime);
    assert_eq!(id("Chime", 0), chime);
    let again = InstrumentBook::default().reloaded(library.items());
    assert_eq!(
        again.get("Beta"),
        book.get("Beta"),
        "the same at every reading"
    );
    let all = book.shelved();
    assert_eq!(find(&all, SoundId(0x1)).unwrap().0.name, "Alpha");
    let found: Vec<&str> = copies(&all, SoundId(0x1))
        .iter()
        .map(|c| c.0.name)
        .collect();
    assert_eq!(found, ["Gamma"]);
}

/// Saving a sound with copies elsewhere updates each copy (its label and
/// id kept); saving a linked copy updates its original and the original's
/// other copies. A copy kept as its own, and an instrument with unsaved
/// edits, are passed over (the latter noted). A sound unchanged by the save
/// reaches nothing.
#[test]
fn a_save_reaches_copies_and_originals_one_hop() {
    let p = patch("Chime");
    let all = [
        ("O", inst("O", vec![sound("O", p, 1, None)])),
        ("C1", inst("C1", vec![sound("C1", p, 2, Some((1, false)))])),
        ("C2", inst("C2", vec![sound("C2", p, 3, Some((1, false)))])),
        (
            "Own",
            inst("Own", vec![sound("Own", p, 4, Some((1, true)))]),
        ),
        (
            "Busy",
            inst("Busy", vec![sound("Busy", p, 5, Some((1, false)))]),
        ),
    ];
    let shelf = shelved(&all, &["Busy"]);
    // The original saved.
    let edited = inst("O", vec![sound("O", louder(p), 1, None)]);
    let down = plan("O", &edited, Some(&all[0].1), &shelf);
    assert!(down.asks());
    let reach = Reach {
        label: "O".to_owned(),
        role: Role::Down,
        original: "O".to_owned(),
        instruments: ["C1".to_owned(), "C2".to_owned()].into(),
    };
    assert_eq!(down.reaches, [reach]);
    assert_eq!(writes(&down), ["C1", "C2"]);
    assert_eq!(down.skipped.iter().collect::<Vec<_>>(), ["Busy"]);
    let c1 = &down.writes["C1"].layers()[0];
    assert_eq!(
        (c1.label.as_str(), c1.id, c1.patch),
        ("C1", SoundId(2), louder(p))
    );
    assert_eq!(down.layers(), 2);
    // Unchanged: nothing.
    assert!(!plan("O", &all[0].1, Some(&all[0].1), &shelf).asks());
    // A copy saved: its original, and the original's other copies.
    let edited = inst("C1", vec![sound("C1", louder(p), 2, Some((1, false)))]);
    let up = plan("C1", &edited, Some(&all[1].1), &shelf);
    let roles: Vec<(&str, Role, &str)> = (up.reaches.iter())
        .map(|r| (r.label.as_str(), r.role, r.original.as_str()))
        .collect();
    assert_eq!(roles, [("C1", Role::Up, "O")]);
    assert_eq!(writes(&up), ["C2", "O"]);
    assert_eq!(up.writes["O"].layers()[0].patch, louder(p));
    // Declined: kept as its own.
    let kept = up.kept_own(edited);
    assert_eq!(
        kept.layers()[0].link,
        Some(Link {
            from: SoundId(1),
            own: true
        })
    );
    // The own copy saved: an original of its own, nothing to reach.
    let edited = inst("Own", vec![sound("Own", louder(p), 4, Some((1, true)))]);
    assert!(!plan("Own", &edited, Some(&all[3].1), &shelf).asks());
}

/// A copy whose original was deleted stands alone: it keeps its link, and
/// saving it reaches nothing and asks nothing.
#[test]
fn a_copy_of_a_deleted_original_stands_alone() {
    let p = patch("Pop");
    let all = [("C", inst("C", vec![sound("Copy", p, 2, Some((1, false)))]))];
    let edited = inst("C", vec![sound("Copy", louder(p), 2, Some((1, false)))]);
    let none = plan("C", &edited, Some(&all[0].1), &shelved(&all, &[]));
    assert_eq!(none, Plan::default());
    assert_eq!(edited.layers()[0].linked_to(), Some(SoundId(1)));
}

/// Links a hand edit made into a ring (A from B and B from A; a layer
/// from its own id) do no harm: a save goes one hop and ends, each other
/// instrument written once at most.
#[test]
fn a_ring_of_links_ends_after_one_hop() {
    let p = patch("Chime");
    let all = [
        ("A", inst("A", vec![sound("A", p, 1, Some((2, false)))])),
        ("B", inst("B", vec![sound("B", p, 2, Some((1, false)))])),
        ("S", inst("S", vec![sound("S", p, 3, Some((3, false)))])),
    ];
    let shelf = shelved(&all, &[]);
    let edited = inst("A", vec![sound("A", louder(p), 1, Some((2, false)))]);
    let ring = plan("A", &edited, Some(&all[0].1), &shelf);
    assert_eq!(writes(&ring), ["B"], "B once");
    assert_eq!(ring.layers(), 1);
    assert_eq!(ring.writes["B"].layers()[0].patch, louder(p));
    let edited = inst("S", vec![sound("S", louder(p), 3, Some((3, false)))]);
    assert!(
        !plan("S", &edited, Some(&all[2].1), &shelf).asks(),
        "no link"
    );
}

/// Several instruments kept in one change: all written, through one
/// journal, or (one of them refused) none.
#[test]
fn several_instruments_are_kept_whole_or_not_at_all() {
    let dir = jodel_testkit::TempDir::new("links-all");
    let user = dir.join("instruments");
    let mut library = Library::<Instrument>::open(&user);
    let x = Instrument::plain("X", patch("Pop"));
    let y = Instrument::plain("Y", patch("Air"));
    let chime = Instrument::plain("Chime", louder(patch("Chime")));
    let items = vec![
        ("X".to_owned(), x.clone()),
        ("Y".to_owned(), y.clone()),
        ("Chime".to_owned(), chime.clone()),
    ];
    library.save_all(&items).unwrap();
    for (name, item) in &items {
        let text = std::fs::read_to_string(user.join(format!("{name}.txt"))).unwrap();
        assert_eq!(text, item.to_text(), "{name}");
    }
    assert!(!user.join("change.journal").exists());
    // One refused (another's name but for case): nothing written.
    let louder_x = Instrument::plain("X", louder(patch("Pop")));
    let refused = vec![
        ("X".to_owned(), louder_x),
        ("chime".to_owned(), Instrument::plain("chime", patch("Pop"))),
    ];
    assert!(matches!(
        library.save_all(&refused),
        Err(LibraryError::Taken(_))
    ));
    assert_eq!(library.items().get("X"), Some(x));
    let kept = std::fs::read_to_string(user.join("Chime.txt")).unwrap();
    assert_eq!(kept, chime.to_text());
}

/// Two of the saved layers in one family, edited apart, are a clash:
/// nothing asked, the save refused (by the tab). Alike, they are not.
#[test]
fn two_saved_layers_of_one_family_edited_apart_clash() {
    let p = patch("Chime");
    let all = [
        ("O", inst("O", vec![sound("O", p, 1, None)])),
        (
            "Two",
            inst(
                "Two",
                vec![
                    sound("A", p, 2, Some((1, false))),
                    sound("B", p, 3, Some((1, false))),
                ],
            ),
        ),
    ];
    let shelf = shelved(&all, &[]);
    let apart = inst(
        "Two",
        vec![
            sound("A", louder(p), 2, Some((1, false))),
            sound("B", louder(louder(p)), 3, Some((1, false))),
        ],
    );
    let clash = plan("Two", &apart, Some(&all[1].1), &shelf);
    assert_eq!(clash.clash, Some(("A".to_owned(), "B".to_owned())));
    assert!(!clash.asks());
    let alike = inst(
        "Two",
        vec![
            sound("A", louder(p), 2, Some((1, false))),
            sound("B", louder(p), 3, Some((1, false))),
        ],
    );
    let fine = plan("Two", &alike, Some(&all[1].1), &shelf);
    assert_eq!((fine.clash.clone(), writes(&fine)), (None, vec!["O"]));
}

/// The original's instrument with edits not saved yet: the whole family is
/// left as it is (the original's other copies too) and that instrument is
/// named. One with nothing to write is not named: a fresh copy, as its
/// original is, reaches nothing.
#[test]
fn an_original_with_unsaved_edits_leaves_its_family_and_is_named_only_where_written() {
    let p = patch("Chime");
    let all = [
        ("O", inst("O", vec![sound("O", p, 1, None)])),
        ("C1", inst("C1", vec![sound("C1", p, 2, Some((1, false)))])),
        ("C2", inst("C2", vec![sound("C2", p, 3, Some((1, false)))])),
    ];
    let shelf = shelved(&all, &["O"]);
    let edited = inst("C1", vec![sound("C1", louder(p), 2, Some((1, false)))]);
    let left = plan("C1", &edited, Some(&all[1].1), &shelf);
    assert!(writes(&left).is_empty() && !left.asks());
    assert_eq!(left.skipped.iter().collect::<Vec<_>>(), ["O"]);
    // A new copy of O, as O is: nothing to write, nobody named.
    let fresh = inst(
        "C1",
        vec![
            sound("C1", p, 2, Some((1, false))),
            sound("New", p, 9, Some((1, false))),
        ],
    );
    let none = plan("C1", &fresh, Some(&all[1].1), &shelf);
    assert_eq!(none, Plan::default());
}

/// A file's text with every id written in: each section's `id` line put
/// in or written over, a plain file given its section; remarks kept.
#[test]
fn ids_are_written_into_a_file_keeping_its_remarks() {
    let old = format!(
        "jodeldiplom-cache patch 3 by x\n# mine\nlayer Hi\nid {}\n{}layer Lo\n{}",
        SoundId(7),
        patch("Pop").to_text(),
        patch("Low").to_text()
    );
    let ids = inst(
        "Old",
        vec![
            sound("Hi", patch("Pop"), 0x11, None),
            sound("Lo", patch("Low"), 0x12, None),
        ],
    );
    let new = crate::instruments::with_ids("Old", &old, &ids, None).unwrap();
    assert!(new.starts_with("jodeldiplom-cache patch 4 by "));
    assert!(new.contains("\n# mine\nlayer Hi\nid 00000000000000000000000000000011\nengine "));
    assert!(new.contains("\nlayer Lo\nid 00000000000000000000000000000012\nengine "));
    assert_eq!(new.matches("\nid ").count(), 2);
    assert_eq!(Instrument::from_text("Old", &new, None), Some(ids));
    let plain = format!("# just a patch\n{}", patch("Pop").to_text());
    let one = inst("Solo", vec![sound("Solo", patch("Pop"), 0x13, None)]);
    let new = crate::instruments::with_ids("Solo", &plain, &one, None).unwrap();
    assert!(
        new.contains("# just a patch\nlayer Solo\nid 00000000000000000000000000000013\nengine ")
    );
}

/// A rename of an older file keeps the ids it read with under its old
/// name: they are written into it.
#[test]
fn a_renamed_older_file_keeps_its_ids() {
    let dir = jodel_testkit::TempDir::new("links-rename-old");
    let user = dir.join("instruments");
    let old = format!(
        "jodeldiplom-cache patch 3 by x\nlayer Hi\n{}layer Lo\n{}",
        patch("Pop").to_text(),
        patch("Low").to_text()
    );
    durable::write_atomic(&user.join("Vintage.txt"), old.as_bytes()).unwrap();
    let mut library = Library::<Instrument>::open(&user);
    library.rename("Vintage", "Modern", || Ok(())).unwrap();
    let modern = library.items().get("Modern").unwrap();
    assert_eq!(
        modern.layer("Hi").unwrap().id,
        SoundId::stable("Vintage", "Hi")
    );
    assert_eq!(
        modern.layer("Lo").unwrap().id,
        SoundId::stable("Vintage", "Lo")
    );
}

/// The ids the instruments read with but their files do not hold (an
/// older file's, one over a built-in layer, one given to a duplicate) are
/// written once, the files' remarks kept; read again, nothing is written.
/// Then a rename, and deleting the first of two duplicates, change no id:
/// the copies still find their originals, and no edit appears.
#[test]
fn ids_worked_out_on_read_are_written_once_and_kept_through_renames() {
    let dir = jodel_testkit::TempDir::new("links-write-ids");
    let data = Data(dir.join("data"));
    let user = data.instruments();
    let old = format!(
        "jodeldiplom-cache patch 3 by x\n# mine\nlayer Hi\n{}layer Lo\n{}",
        patch("Pop").to_text(),
        patch("Low").to_text()
    );
    durable::write_atomic(&user.join("Old.txt"), old.as_bytes()).unwrap();
    durable::write_atomic(&user.join("Chime.txt"), b"engine fm\nvoice level = -3\n").unwrap();
    let mut libraries = Libraries::open(&data);
    let a = inst("Alpha", vec![sound("Alpha", patch("Pop"), 0x1, None)]);
    libraries.instruments.save_as("Alpha", &a).unwrap();
    let alpha = std::fs::read(user.join("Alpha.txt")).unwrap();
    durable::write_atomic(&user.join("Beta.txt"), &alpha).unwrap();
    let mut libraries = Libraries::open(&data);
    let libraries_items = |l: &Libraries| InstrumentBook::default().reloaded(l.instruments.items());
    let book = libraries_items(&libraries);
    let beta = book.get("Beta").unwrap().layers()[0].id;
    let hi = SoundId::stable("Old", "Hi");
    let copies_of = inst(
        "Zcopies",
        vec![
            sound("B", patch("Pop"), 0x21, Some((beta.0, false))),
            sound("H", patch("Pop"), 0x22, Some((hi.0, false))),
        ],
    );
    libraries
        .instruments
        .save_as("Zcopies", &copies_of)
        .unwrap();
    // Written once: Beta (another id), Chime (the built-in layer's), Old.
    assert_eq!(libraries.write_ids().map(|p| p.written), Ok(3));
    let read = |name: &str| std::fs::read_to_string(user.join(format!("{name}.txt"))).unwrap();
    assert!(read("Old").contains("# mine") && read("Old").contains(&format!("id {hi}")));
    let chime = built_in("Chime").unwrap().layers()[0].id;
    assert!(read("Chime").contains(&format!("id {chime}")));
    assert!(read("Beta").contains(&format!("id {beta}")));
    assert_eq!(
        libraries.write_ids().map(|p| p.written),
        Ok(0),
        "a second pass writes nothing"
    );
    let mut restarted = Libraries::open(&data);
    assert_eq!(
        restarted.write_ids().map(|p| p.written),
        Ok(0),
        "nor a second start"
    );
    let before = libraries_items(&libraries);
    // Renamed (Beta to sort before Alpha), the first duplicate deleted.
    libraries
        .instruments
        .rename("Old", "Newer", || Ok(()))
        .unwrap();
    libraries
        .instruments
        .rename("Beta", "Aardvark", || Ok(()))
        .unwrap();
    libraries.instruments.delete("Alpha").unwrap();
    assert_eq!(libraries.write_ids().map(|p| p.written), Ok(0));
    let after = before.carried_onto(libraries_items(&libraries));
    let all = after.shelved();
    assert_eq!(find(&all, beta).unwrap().0.name, "Aardvark");
    assert_eq!(find(&all, hi).unwrap().0.name, "Newer");
    for name in ["Zcopies", "Aardvark", "Newer", "Chime"] {
        assert!(!after.status(name).is_edited(), "{name}: no edit");
    }
}

/// A partial file over a built-in instrument stays partial: the pass puts
/// in its id line alone (its other parameters still the built-in's), and
/// where the ids cannot be written in so that it reads back the same,
/// `with_ids` gives none and the pass leaves the file as it was, never
/// written whole.
#[test]
fn a_partial_file_over_a_built_in_is_never_written_whole() {
    let dir = jodel_testkit::TempDir::new("links-partial");
    let data = Data(dir.join("data"));
    let user = data.instruments();
    let partial = "engine fm\nvoice level = -3\n";
    durable::write_atomic(&user.join("Chime.txt"), partial.as_bytes()).unwrap();
    let mut libraries = Libraries::open(&data);
    let chime = libraries.instruments.items().get("Chime").unwrap();
    assert_eq!(chime.plain_patch().unwrap().level, -3.0);
    let built = built_in("Chime").unwrap();
    // Asked to read back as something it cannot (another patch): none.
    let mut other = chime.clone();
    other.patch_mut(0).unwrap().level = 0.0;
    assert_eq!(
        crate::instruments::with_ids("Chime", partial, &other, Some(&built)),
        None
    );
    // The pass: its id line put in, nothing else.
    let pass = libraries.write_ids().unwrap();
    assert_eq!((pass.written, pass.left.len()), (1, 0));
    let text = std::fs::read_to_string(user.join("Chime.txt")).unwrap();
    let id = built.layers()[0].id;
    assert!(
        text.ends_with(&format!("layer Chime\nid {id}\n{partial}")),
        "{text}"
    );
    assert!(!text.contains("op 1 ratio"), "still partial");
}
/// A file copied by hand that sorts before its source gives way: the
/// source keeps its id, and the copies linked to it stay with it; while
/// the player runs (the ledger remembers who held it) and at the start
/// (the older file keeps it).
#[test]
fn a_hand_copy_gives_way_to_its_source() {
    let zed = inst("Zed", vec![sound("Zed", patch("Pop"), 0x5, None)]);
    let copies_of = inst(
        "Copies",
        vec![sound("Copies", patch("Pop"), 0x6, Some((0x5, false)))],
    );
    let check = |libraries: &Libraries| {
        let book = InstrumentBook::default().reloaded(libraries.instruments.items());
        assert_eq!(book.get("Zed").unwrap().layers()[0].id, SoundId(0x5));
        assert_ne!(book.get("Aa").unwrap().layers()[0].id, SoundId(0x5));
        let all = book.shelved();
        assert_eq!(find(&all, SoundId(0x5)).unwrap().0.name, "Zed");
    };
    // While it runs.
    let dir = jodel_testkit::TempDir::new("links-hand-copy");
    let data = Data(dir.join("data"));
    let user = data.instruments();
    let mut libraries = Libraries::open(&data);
    libraries.instruments.save_as("Zed", &zed).unwrap();
    libraries.instruments.save_as("Copies", &copies_of).unwrap();
    libraries.write_ids().unwrap();
    let source = std::fs::read(user.join("Zed.txt")).unwrap();
    durable::write_atomic(&user.join("Aa.txt"), &source).unwrap();
    // A job (the folder listed again), then the pass.
    let other = Instrument::plain("Other", patch("Air"));
    libraries.instruments.save_as("Other", &other).unwrap();
    let pass = libraries.write_ids().unwrap();
    assert_eq!(pass.written, 1, "the copy alone");
    assert_eq!(std::fs::read(user.join("Zed.txt")).unwrap(), source);
    check(&libraries);
    // At the start: the older file keeps it.
    let dir = jodel_testkit::TempDir::new("links-hand-copy-start");
    let data = Data(dir.join("data"));
    let user = data.instruments();
    let mut first = Libraries::open(&data);
    first.instruments.save_as("Zed", &zed).unwrap();
    first.instruments.save_as("Copies", &copies_of).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let source = std::fs::read(user.join("Zed.txt")).unwrap();
    durable::write_atomic(&user.join("Aa.txt"), &source).unwrap();
    let mut libraries = Libraries::open(&data);
    libraries.write_ids().unwrap();
    assert_eq!(std::fs::read(user.join("Zed.txt")).unwrap(), source);
    check(&libraries);
}

/// A file copied by hand, then its source saved before the next pass (a
/// save makes the source's file anew, younger than the copy): the source
/// keeps its id all the same, and the book holds it as the ledger decided.
#[test]
fn a_source_saved_after_its_hand_copy_keeps_its_id() {
    let zed = inst("Zed", vec![sound("Zed", patch("Pop"), 0x5, None)]);
    let dir = jodel_testkit::TempDir::new("links-copy-then-save");
    let data = Data(dir.join("data"));
    let user = data.instruments();
    let mut libraries = Libraries::open(&data);
    libraries.instruments.save_as("Zed", &zed).unwrap();
    libraries.write_ids().unwrap();
    let source = std::fs::read(user.join("Zed.txt")).unwrap();
    durable::write_atomic(&user.join("Bells.txt"), &source).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    // The source edited and saved: a job, then the pass.
    let mut louder_zed = zed.clone();
    louder_zed.patch_mut(0).unwrap().level += 3.0;
    libraries.instruments.save("Zed", &louder_zed).unwrap();
    libraries.write_ids().unwrap();
    let read = |name: &str| std::fs::read_to_string(user.join(format!("{name}.txt"))).unwrap();
    assert!(read("Zed").contains(&format!("id {}", SoundId(0x5))));
    assert!(!read("Bells").contains(&format!("id {}", SoundId(0x5))));
    let book = libraries.reloaded().instruments;
    assert_eq!(book.get("Zed").unwrap().layers()[0].id, SoundId(0x5));
    assert_ne!(book.get("Bells").unwrap().layers()[0].id, SoundId(0x5));
}
