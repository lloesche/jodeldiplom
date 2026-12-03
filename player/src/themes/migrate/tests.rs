use super::*;
use crate::core::sound_book::SoundBook;
use crate::sfx::conductor::Atom;
use crate::sounds::Origin;
use crate::theme::{CLASSIC, FALL, HALLOWEEN};
use crate::themes::MANIFEST;

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// An old instrument's file: only `lines` of a patch on the engine of
/// `atom`'s in `theme`.
fn partial(theme: &crate::theme::Theme, atom: Atom, lines: &str) -> String {
    let engine = theme.patch(atom).engine.engine();
    format!("jodeldiplom-cache patch 2 by jodeldiplom x\nengine {engine}\n{lines}")
}

/// The data folder, with instruments kept the old way: Plain's nib a
/// little softer (its level alone), Halloween's chime with more reverb
/// (its reverb alone, over Halloween's own), Halloween's nib longer (over
/// Plain's edited one), a theme of the user's on Fall with its own pop
/// (over Fall's), Plain's brass on its phase distortion alone, and what
/// cannot be taken: a file that is no patch, a folder that is no theme,
/// a file that is no instrument, one of Fall's that is no role's, and a
/// theme's whose mappings' file does not read.
fn old_data(dir: &jodel_testkit::TempDir) -> Data {
    let data = Data(dir.join("data"));
    let themes = data.themes();
    let old = |theme: &str, file: &str| themes.join(theme).join(OLD).join(file);
    put(
        &old(PLAIN, "Nib.txt"),
        &partial(&CLASSIC, Atom::Nib, "voice level = -20\n"),
    );
    put(
        &old("halloween", "Chime.txt"),
        &partial(&HALLOWEEN, Atom::Chime, "sends reverb = 0.9\n"),
    );
    put(
        &old("halloween", "Nib.txt"),
        &partial(&CLASSIC, Atom::Nib, "envelope decay = 0.5\n"),
    );
    put(
        &themes.join("mine").join(MANIFEST),
        "name = \"mine\"\nbase = \"fall\"\n",
    );
    put(
        &old("mine", "Pop.txt"),
        &partial(&FALL, Atom::Pop, "voice level = -1\n"),
    );
    put(&old(PLAIN, "Brass.layers"), "# Thin.\nBrassPd\n");
    put(&old("fall", "Wah.txt"), "not a patch");
    put(
        &old("ghost", "Pop.txt"),
        &partial(&CLASSIC, Atom::Pop, "voice level = -1\n"),
    );
    put(&old(PLAIN, "notes.md"), "mine");
    put(
        &old("fall", "Kazoo.txt"),
        &partial(&CLASSIC, Atom::Pop, "voice level = -1\n"),
    );
    put(
        &themes.join("broken").join(MANIFEST),
        "name = \"broken\"\nbase = \"fall\"\n",
    );
    put(&themes.join("broken").join(roles::FILE), "Pop = ");
    put(
        &old("broken", "Pop.txt"),
        &partial(&FALL, Atom::Pop, "voice level = -1\n"),
    );
    data
}

/// What the old instruments sounded like, as the user kept them.
fn expected() -> [(&'static crate::theme::Theme, Atom, Patch); 5] {
    let mut nib = CLASSIC.patch(Atom::Nib);
    nib.level = -20.0;
    let mut halloween_nib = nib;
    halloween_nib.adsr.decay = 0.5;
    let mut chime = HALLOWEEN.patch(Atom::Chime);
    chime.reverb = 0.9;
    [
        (&CLASSIC, Atom::Nib, nib),
        (&FALL, Atom::Nib, nib),
        (&HALLOWEEN, Atom::Nib, halloween_nib),
        (&HALLOWEEN, Atom::Chime, chime),
        (&FALL, Atom::Pop, FALL.patch(Atom::Pop)),
    ]
}

/// Every file under `dir`, each with what it holds.
fn listing(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut under = vec![dir.to_path_buf()];
    while let Some(d) = under.pop() {
        for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                under.push(path);
            } else {
                out.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    out.sort();
    out
}

/// The old instruments taken in sound as they did; the old folders and
/// the plan are gone; what could not be taken is kept apart.
fn check(data: &Data) {
    let themes = Themes::over(data.themes());
    let sounds = Sounds::over(data.sounds());
    let (bank, book) = (roles::load(&themes, &sounds), SoundBook::load(&sounds));
    for (theme, atom, patch) in expected() {
        let played = bank.patch(&book, theme, atom);
        assert_eq!(played, patch, "{} {atom:?}", theme.name);
    }
    assert_eq!(sounds.entry("Nib").unwrap().origin, Origin::Edited);
    assert_eq!(
        sounds.entry("Halloween Chime").unwrap().origin,
        Origin::Edited
    );
    assert_eq!(sounds.entry("Halloween Nib").unwrap().origin, Origin::Own);
    assert_eq!(sounds.entry("Mine Pop").unwrap().origin, Origin::Own);
    // Mine's pop: its theme maps it, over Fall's.
    let r = roles::resolve(&themes, &sounds, "mine", "Pop");
    assert_eq!(
        (r.sound.as_str(), &r.from),
        ("Mine Pop", &Mapped::Own(super::super::Source::User))
    );
    let mut mine = FALL.patch(Atom::Pop);
    mine.level = -1.0;
    assert_eq!(roles::patch(&themes, &sounds, "mine", Atom::Pop).1, mine);
    // Halloween's chime: the built-in theme maps it already; its nib anew,
    // in a file of the user's mappings alone.
    let halloween =
        std::fs::read_to_string(data.themes().join("halloween").join(roles::FILE)).unwrap();
    assert_eq!(halloween, "Nib = \"Halloween Nib\"\n");
    assert!(!data.themes().join("halloween").join(MANIFEST).exists());
    assert_eq!(
        roles::layered(&themes, &sounds, "winter", "Brass"),
        Some(vec![Atom::BrassPd])
    );
    // Whole patches where they were flattened.
    let nib = std::fs::read_to_string(data.sounds().join("Halloween Nib.txt")).unwrap();
    assert_eq!(crate::sounds::from_text(&nib, None), Some(expected()[2].2));
    for theme in [PLAIN, "halloween", "mine", "fall", "ghost"] {
        assert!(!data.themes().join(theme).join(OLD).exists(), "{theme}");
    }
    assert!(!data.0.join(PLAN).exists());
    let apart = data.0.join(crate::store::rekey::UNMATCHED).join("themes");
    let read = |p: PathBuf| std::fs::read_to_string(p).unwrap();
    assert_eq!(
        read(apart.join("fall").join(OLD).join("Wah.txt")),
        "not a patch"
    );
    assert_eq!(read(apart.join(PLAIN).join(OLD).join("notes.md")), "mine");
    assert!(apart.join("ghost").join(OLD).join("Pop.txt").exists());
    assert!(apart.join("fall").join(OLD).join("Kazoo.txt").exists());
    assert!(apart.join("broken").join(OLD).join("Pop.txt").exists());
    assert_eq!(sounds.entry("Fall Kazoo"), None);
    assert_eq!(sounds.entry("Broken Pop"), None);
}

/// The old instruments are taken into the library once: each sounds as it
/// did. Again: nothing to do.
#[test]
fn the_old_instruments_are_taken_into_the_library() {
    let dir = jodel_testkit::TempDir::new("migrate-sounds");
    let data = old_data(&dir);
    assert!(run(&data));
    check(&data);
    let files = listing(&dir);
    assert!(run(&data));
    assert_eq!(listing(&dir), files);
}

/// A plan half carried out goes on in the data folder where it is now:
/// it names its files by their places in it. One that does not read is
/// not through (the library is then not written).
#[test]
fn a_plan_goes_on_where_the_data_folder_is_now() {
    let dir = jodel_testkit::TempDir::new("migrate-sounds-moved");
    let data = old_data(&dir);
    let steps = plan(&data);
    let relative = |s: &Step| match s {
        Step::Write(p, _) | Step::Remove(p) => !Path::new(p).is_absolute() && !p.contains('\\'),
    };
    assert!(steps.iter().all(relative), "{steps:?}");
    let json = serde_json::to_vec(&steps).unwrap();
    put(&data.0.join(PLAN), &String::from_utf8(json).unwrap());
    std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
    let moved = Data(dir.join("elsewhere").join("data"));
    durable::rename_durable(&data.0, &moved.0).unwrap();
    assert!(run(&moved));
    check(&moved);
    put(&moved.0.join(PLAN), "not a plan");
    assert!(!run(&moved));
}

/// Interrupted anywhere (the plan written, some of it carried out), the
/// next start carries the plan out again, to the same end as without the
/// interruption.
#[test]
fn an_interrupted_migration_ends_the_same() {
    let whole = jodel_testkit::TempDir::new("migrate-sounds-whole");
    let data = old_data(&whole);
    assert!(run(&data));
    let strip = |dir: &jodel_testkit::TempDir| -> Vec<(PathBuf, Vec<u8>)> {
        let root = dir.join("data");
        (listing(&root).into_iter())
            .map(|(p, b)| (p.strip_prefix(&root).unwrap().to_owned(), b))
            .collect()
    };
    let want = strip(&whole);
    let steps = plan(&old_data(&jodel_testkit::TempDir::new(
        "migrate-sounds-count",
    )))
    .len();
    for done in [0, 1, steps / 2, steps - 1, steps] {
        let dir = jodel_testkit::TempDir::new("migrate-sounds-cut");
        let data = old_data(&dir);
        let steps = plan(&data);
        put(
            &data.0.join(PLAN),
            &String::from_utf8(serde_json::to_vec(&steps).unwrap()).unwrap(),
        );
        for step in &steps[..done] {
            match step {
                Step::Write(file, bytes) => {
                    durable::write_atomic(&absolute(&data, file), bytes).unwrap();
                }
                Step::Remove(file) => crate::store::mover::remove(&absolute(&data, file)).unwrap(),
            }
        }
        assert!(run(&data));
        check(&data);
        assert_eq!(strip(&dir), want, "{done} of {} steps done", steps.len());
    }
}
