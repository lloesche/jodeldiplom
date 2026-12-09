use std::sync::Arc;

use jodel_synth::Patch;

use super::*;
use crate::core::book::JingleBook;
use crate::events::EventId;
use crate::instruments::{Instruments, Shelf};
use crate::jingle::{Jingle, Jingles, Track};
use crate::library::{Item, Origin};
use crate::sfx::conductor::{Made, Stage};
use crate::theme::{Theme, CLASSIC, FALL, HALLOWEEN};
use crate::themes::catalog::Catalog;
use crate::themes::table::Mapped;
use crate::themes::{swaps, Source, Themes, MANIFEST, PLAIN};

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// `theme`'s built-in patch for the instrument `name`.
fn built(theme: &Theme, name: &str) -> Patch {
    swaps::built_in_theme_patch(theme, name).unwrap()
}

/// An old instrument's file: only `lines` of a patch on the engine of
/// `name`'s in `theme`.
fn partial(theme: &Theme, name: &str, lines: &str) -> String {
    let engine = built(theme, name).engine.engine();
    format!("jodeldiplom-cache patch 2 by jodeldiplom x\nengine {engine}\n{lines}")
}

/// The patches `theme` of the data folder `data` plays `name` on (swapped
/// as it swaps it, each layer's).
fn played(data: &Data, theme: &str, name: &str) -> Vec<Patch> {
    let themes = Themes::over(data.themes());
    let instruments = Instruments::over(data.instruments());
    let maps = swaps::maps(&themes, theme);
    let to = swaps::resolve(&maps, &Shelf::of(&instruments), name).value;
    instruments.get(&to).unwrap().patches().collect()
}

/// The plain instrument `name` of `instruments`' patch.
fn plain(instruments: &Instruments, name: &str) -> Patch {
    instruments.get(name).unwrap().plain_patch().unwrap()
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

/// Every file of the data folder under `dir`, by its path in it.
fn files(dir: &jodel_testkit::TempDir) -> Vec<(PathBuf, Vec<u8>)> {
    let root = dir.join("data");
    (listing(&root).into_iter())
        .map(|(p, b)| (p.strip_prefix(&root).unwrap().to_owned(), b))
        .collect()
}

/// `steps` carried out up to `done`, the plan `name` written first: as a
/// start interrupted there leaves the data folder.
fn cut(data: &Data, name: &str, steps: &[Step], done: usize) {
    put(
        &data.0.join(name),
        &String::from_utf8(serde_json::to_vec(steps).unwrap()).unwrap(),
    );
    for step in &steps[..done] {
        match step {
            Step::Write(file, bytes) => {
                durable::write_atomic(&absolute(data, file), bytes).unwrap();
            }
            Step::Remove(file) => crate::store::mover::remove(&absolute(data, file)).unwrap(),
        }
    }
}

/// The data folder, with instruments kept the old way (layout 5): Plain's
/// nib a little softer (its level alone), Halloween's chime with more
/// reverb (its reverb alone, over Halloween's own), Halloween's nib longer
/// (over Plain's edited one), a theme of the user's on Fall with its own
/// pop (over Fall's), and what cannot be taken: Plain's brass on its phase
/// distortion alone (a `.layers` no player reads now), a file that is no
/// patch, a folder that is no
/// theme, a file that is no instrument, one of Fall's that is no built-in
/// instrument's, and a theme's whose swaps' file does not read.
fn old_data(dir: &jodel_testkit::TempDir) -> Data {
    let data = Data(dir.join("data"));
    let themes = data.themes();
    let old = |theme: &str, file: &str| themes.join(theme).join(OLD).join(file);
    put(
        &old(PLAIN, "Nib.txt"),
        &partial(&CLASSIC, "Nib", "voice level = -20\n"),
    );
    put(
        &old("halloween", "Chime.txt"),
        &partial(&HALLOWEEN, "Chime", "sends reverb = 0.9\n"),
    );
    put(
        &old("halloween", "Nib.txt"),
        &partial(&CLASSIC, "Nib", "envelope decay = 0.5\n"),
    );
    put(
        &themes.join("mine").join(MANIFEST),
        "name = \"mine\"\nbase = \"fall\"\n",
    );
    put(
        &old("mine", "Pop.txt"),
        &partial(&FALL, "Pop", "voice level = -1\n"),
    );
    put(&old(PLAIN, "Brass.layers"), "# Thin.\nBrassPd\n");
    put(&old("fall", "Wah.txt"), "not a patch");
    put(
        &old("ghost", "Pop.txt"),
        &partial(&CLASSIC, "Pop", "voice level = -1\n"),
    );
    put(&old(PLAIN, "notes.md"), "mine");
    put(
        &old("fall", "Kazoo.txt"),
        &partial(&CLASSIC, "Pop", "voice level = -1\n"),
    );
    put(
        &themes.join("broken").join(MANIFEST),
        "name = \"broken\"\nbase = \"fall\"\n",
    );
    put(&themes.join("broken").join(swaps::FILE), "Pop = ");
    put(
        &old("broken", "Pop.txt"),
        &partial(&FALL, "Pop", "voice level = -1\n"),
    );
    data
}

/// What the old instruments sounded like, as the user kept them.
fn expected() -> [(&'static Theme, &'static str, Patch); 5] {
    let mut nib = built(&CLASSIC, "Nib");
    nib.level = -20.0;
    let mut halloween_nib = nib;
    halloween_nib.adsr.decay = 0.5;
    let mut chime = built(&HALLOWEEN, "Chime");
    chime.reverb = 0.9;
    [
        (&CLASSIC, "Nib", nib),
        (&FALL, "Nib", nib),
        (&HALLOWEEN, "Nib", halloween_nib),
        (&HALLOWEEN, "Chime", chime),
        (&FALL, "Pop", built(&FALL, "Pop")),
    ]
}

/// The old instruments taken in sound as they did; the old folders and
/// the plan are gone; what could not be taken is kept apart.
fn check(data: &Data) {
    let instruments = Instruments::over(data.instruments());
    for (theme, name, patch) in expected() {
        assert_eq!(
            played(data, theme.name, name),
            [patch],
            "{} {name}",
            theme.name
        );
    }
    assert_eq!(instruments.entry("Nib").unwrap().origin, Origin::Edited);
    assert_eq!(
        instruments.entry("Halloween Chime").unwrap().origin,
        Origin::Edited
    );
    assert_eq!(
        instruments.entry("Halloween Nib").unwrap().origin,
        Origin::Own
    );
    assert_eq!(instruments.entry("Mine Pop").unwrap().origin, Origin::Own);
    // Mine's pop: its theme swaps it in, over Fall's.
    let themes = Themes::over(data.themes());
    let shelf = Shelf::of(&instruments);
    let r = swaps::resolve(&swaps::maps(&themes, "mine"), &shelf, "Pop");
    assert_eq!(
        (r.value.as_str(), &r.from),
        ("Mine Pop", &Mapped::Own(Source::User))
    );
    let mut mine = built(&FALL, "Pop");
    mine.level = -1.0;
    assert_eq!(played(data, "mine", "Pop"), [mine]);
    // Halloween's chime: the built-in theme swaps it so already; its nib
    // anew, in a file of the user's swaps alone.
    let halloween =
        std::fs::read_to_string(data.themes().join("halloween").join(swaps::FILE)).unwrap();
    assert_eq!(halloween, "Nib = \"Halloween Nib\"\n");
    assert!(!data.themes().join("halloween").join(MANIFEST).exists());
    assert_eq!(played(data, "winter", "Brass").len(), 2, "as built");
    // An edit of a built-in instrument is the same sound: its id the
    // built-in layer's, in its file.
    let nib = std::fs::read_to_string(data.instruments().join("Nib.txt")).unwrap();
    let id = crate::instruments::built_in("Nib").unwrap().layers()[0].id;
    assert!(nib.contains(&format!("\nid {id}\n")), "{nib}");
    // Whole patches where they were flattened.
    let nib = std::fs::read_to_string(data.instruments().join("Halloween Nib.txt")).unwrap();
    let read = crate::instruments::Instrument::from_text("Halloween Nib", &nib, None);
    assert_eq!(read.and_then(|i| i.plain_patch()), Some(expected()[2].2));
    for theme in [PLAIN, "halloween", "mine", "fall", "ghost"] {
        assert!(!data.themes().join(theme).join(OLD).exists(), "{theme}");
    }
    assert!(!data.0.join(INSTRUMENTS_PLAN).exists());
    let apart = data.0.join(crate::store::rekey::UNMATCHED).join("themes");
    let read = |p: PathBuf| std::fs::read_to_string(p).unwrap();
    assert_eq!(
        read(apart.join("fall").join(OLD).join("Wah.txt")),
        "not a patch"
    );
    assert_eq!(read(apart.join(PLAIN).join(OLD).join("notes.md")), "mine");
    assert!(apart.join(PLAIN).join(OLD).join("Brass.layers").exists());
    assert!(apart.join("ghost").join(OLD).join("Pop.txt").exists());
    assert!(apart.join("fall").join(OLD).join("Kazoo.txt").exists());
    assert!(apart.join("broken").join(OLD).join("Pop.txt").exists());
    assert_eq!(instruments.entry("Fall Kazoo"), None);
    assert_eq!(instruments.entry("Broken Pop"), None);
}

/// The old instruments are taken into the instruments once: each sounds
/// as it did. Again: nothing to do.
#[test]
fn the_old_instruments_are_taken_into_the_instruments() {
    let dir = jodel_testkit::TempDir::new("migrate-instruments");
    let data = old_data(&dir);
    assert!(run(&data));
    check(&data);
    let before = listing(&dir);
    assert!(run(&data));
    assert_eq!(listing(&dir), before);
}

/// A plan half carried out goes on in the data folder where it is now:
/// it names its files by their places in it. One that does not read is
/// not through (the libraries are then not written).
#[test]
fn a_plan_goes_on_where_the_data_folder_is_now() {
    let dir = jodel_testkit::TempDir::new("migrate-instruments-moved");
    let data = old_data(&dir);
    let steps = instruments::plan(&data);
    let relative = |s: &Step| match s {
        Step::Write(p, _) | Step::Remove(p) => !Path::new(p).is_absolute() && !p.contains('\\'),
    };
    assert!(steps.iter().all(relative), "{steps:?}");
    cut(&data, INSTRUMENTS_PLAN, &steps, 0);
    std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
    let moved = Data(dir.join("elsewhere").join("data"));
    durable::rename_durable(&data.0, &moved.0).unwrap();
    assert!(run(&moved));
    check(&moved);
    put(&moved.0.join(INSTRUMENTS_PLAN), "not a plan");
    assert!(!run(&moved));
}

/// Interrupted anywhere (the plan written, some of it carried out), the
/// next start carries the plan out again, to the same end as without the
/// interruption.
#[test]
fn an_interrupted_migration_ends_the_same() {
    let whole = jodel_testkit::TempDir::new("migrate-instruments-whole");
    assert!(run(&old_data(&whole)));
    let want = files(&whole);
    let count = jodel_testkit::TempDir::new("migrate-instruments-count");
    let steps = instruments::plan(&old_data(&count)).len();
    for done in [0, 1, steps / 2, steps - 1, steps] {
        let dir = jodel_testkit::TempDir::new("migrate-instruments-cut");
        let data = old_data(&dir);
        cut(&data, INSTRUMENTS_PLAN, &instruments::plan(&data), done);
        assert!(run(&data));
        check(&data);
        assert_eq!(files(&dir), want, "{done} of {steps} steps done");
    }
}

/// An edit of Plain's lost (layout 6's moments): the pips at Good, the
/// reels' ticks at Great (softer, two notes) and Awesome (one), nothing
/// higher.
const LOST: &str = "lands = \"now\"
[[track]]
kind = \"notes\"
tiers = [\"Good\"]
instrument = \"Pip\"
scale = \"pentatonic\"
follows = \"count\"
notes = [{ degree = 3 }]

[[track]]
kind = \"notes\"
tiers = [\"Great\", \"Awesome\"]
instrument = \"Tick\"
tier_level = { Great = 0.5, Awesome = 0.75 }
drum = 60
notes = [{ vel = 0.5, tiers = [\"Great\"] }, { step = 240, vel = 0.5 }]
";

/// The data folder in layout 6: the user's sounds (a patch of their own,
/// an edit of the built-in pop), Winter's mappings to them,
/// Plain's zap and lost edited, Winter's phrase's call, a theme of the
/// user's own (on Fall) with a moment of its own, a moment file that does
/// not read; and the plan an older player left half done (a sound and
/// Fall's mappings still to write).
fn layout_6(dir: &jodel_testkit::TempDir) -> Data {
    let data = Data(dir.join("data"));
    let sounds = data.0.join(layout::OLD_SOUNDS);
    let mut mine = built(&CLASSIC, "Pop");
    mine.level -= 4.0;
    let text = |name: &str| crate::instruments::Instrument::plain(name, mine).to_text();
    put(&sounds.join("Mine.txt"), &text("Mine"));
    put(
        &sounds.join("Pop.txt"),
        &partial(&CLASSIC, "Pop", "voice level = -2\n"),
    );
    let themes = data.themes();
    put(
        &themes.join("winter").join(layout::OLD_MAP),
        "Pop = \"Mine\"\n",
    );
    let moments = |theme: &str, file: &str| themes.join(theme).join("moments").join(file);
    put(
        &moments(PLAIN, "zap.toml"),
        "lands = \"beat\"\n[[track]]\nkind = \"notes\"\ninstrument = \"Zap\"\ndrum = 52\nnotes = [{ vel = 0.5 }]\n",
    );
    put(&moments(PLAIN, "lost.toml"), LOST);
    put(
        &moments("winter", "phrase-call.toml"),
        "lands = \"downbeat\"\n[[track]]\nkind = \"call\"\nsays = \"times\"\n",
    );
    put(
        &themes.join("mine").join(MANIFEST),
        "name = \"mine\"\nbase = \"fall\"\n",
    );
    put(
        &moments("mine", "hum.toml"),
        "lands = \"now\"\n[[track]]\nkind = \"notes\"\ninstrument = \"Pad\"\nnotes = [{ degree = 1 }]\n",
    );
    put(&moments("mine", "odd.toml"), "lands = ");
    let older = vec![
        Step::Write("sounds/Older.txt".into(), text("Older").into_bytes()),
        Step::Write(
            "themes/fall/sounds.toml".into(),
            b"Pop = \"Older\"\n".to_vec(),
        ),
    ];
    put(
        &data.0.join(LEGACY_PLAN),
        &String::from_utf8(serde_json::to_vec(&older).unwrap()).unwrap(),
    );
    data
}

/// The jingle `event` plays in `theme` of the data folder `data`, as the
/// game makes it ready.
fn jingle_of(data: &Data, theme: &str, event: EventId) -> Option<Jingle> {
    let themes = Themes::over(data.themes());
    let jingles = Jingles::over(data.jingles());
    let instruments = Instruments::over(data.instruments());
    let set = Arc::new(JingleBook::default().reloaded(&jingles).set_of(None));
    let catalog = Catalog::read(&themes, &instruments, (&jingles, &set));
    let layers = |n: &str| instruments.get(n).map_or_else(Vec::new, |i| i.labels());
    let made = Made {
        theme: catalog.theme(theme).unwrap(),
        catalog: &catalog,
        layers: &layers,
    };
    let (stage, _) = Stage::alone(set, made);
    Some(stage.jingles().at(stage.jingle(event)?).clone())
}

/// Layout 6 taken over: the sounds are instruments, Winter's mappings its
/// swaps (Fall's, from the older player's plan, too); Plain's zap edited
/// in place, its lost split by tier (the tiers alike one jingle, the
/// events mapped where the split is not the built-in one's, the seed the
/// moment's); Winter's phrase's call a jingle of its own, played by a
/// copy of the top phrase's; the user's theme's own moment a jingle; what
/// does not read kept apart; nothing of the old layout left.
fn check_layout(data: &Data) {
    let instruments = Instruments::over(data.instruments());
    assert_eq!(instruments.entry("Mine").unwrap().origin, Origin::Own);
    assert_eq!(instruments.entry("Pop").unwrap().origin, Origin::Edited);
    assert_eq!(instruments.entry("Older").unwrap().origin, Origin::Own);
    assert_eq!(played(data, "winter", "Pop"), [plain(&instruments, "Mine")]);
    assert_eq!(played(data, "fall", "Pop"), [plain(&instruments, "Older")]);
    let zap = jingle_of(data, "classic", EventId::ZAP).unwrap();
    assert_eq!(
        (zap.name.as_str(), zap.lands),
        ("zap", crate::jingle::Lands::Beat)
    );
    let jingles = Jingles::over(data.jingles());
    assert_eq!(jingles.entry("zap").unwrap().origin, Origin::Edited);
    // Lost, split: Good its pips (the transpose followed), Great and
    // Awesome the ticks at their levels, the top two silent.
    let lost = |t: usize| jingle_of(data, "winter", EventId::lost(crate::tiers::Tier::ALL[t]));
    let good = lost(0).unwrap();
    assert_eq!(good.name, "lost-x2");
    assert_eq!(good.seed.as_deref(), Some("lost"));
    assert!(matches!(&good.tracks()[0], Track::Notes(n) if n.transposes && n.instrument == "Pip"));
    let great = lost(1).unwrap();
    assert_eq!(great.name, "lost-x4");
    assert!(matches!(&great.tracks()[0], Track::Notes(n) if n.level == 0.5 && n.notes.len() == 2));
    let awesome = lost(2).unwrap();
    assert!(
        matches!(&awesome.tracks()[0], Track::Notes(n) if n.level == 0.75 && n.notes.len() == 1)
    );
    assert!(lost(3).unwrap().tracks().is_empty() && lost(4).unwrap().tracks().is_empty());
    assert_eq!(lost(3).unwrap().name, lost(4).unwrap().name);
    let plain =
        std::fs::read_to_string(data.themes().join(PLAIN).join(crate::themes::events::FILE));
    assert!(plain.unwrap().contains("lost-x4 = \"lost-x4\""));
    // Winter's call: in the top phrase's copy, Winter's alone.
    let top = |theme: &str| jingle_of(data, theme, EventId::phrase(crate::tiers::Tier::TOP));
    let winter = top("winter").unwrap();
    assert_eq!(winter.name, "Winter phrase-diva");
    assert!(winter.names().contains(&"Winter phrase-call".to_owned()));
    let call = Jingles::over(data.jingles())
        .get("Winter phrase-call")
        .unwrap();
    assert!(matches!(&call.tracks()[0], Track::Call(c) if c.says == "times 32"));
    assert_eq!(top("fall").unwrap().name, "phrase-diva");
    // The user's theme's own moment.
    assert!(jingles.get("Mine hum").is_some());
    let apart = data.0.join(crate::store::rekey::UNMATCHED).join("themes");
    assert!(apart.join("mine").join("moments").join("odd.toml").exists());
    // Nothing of the old layout left.
    assert!(!data.0.join(layout::OLD_SOUNDS).exists());
    for theme in [PLAIN, "winter", "mine", "fall"] {
        assert!(
            !data.themes().join(theme).join(layout::OLD_MAP).exists(),
            "{theme}"
        );
        assert!(
            !data.themes().join(theme).join("moments").exists(),
            "{theme}"
        );
    }
    for plan in [LEGACY_PLAN, LAYOUT_PLAN, INSTRUMENTS_PLAN] {
        assert!(!data.0.join(plan).exists(), "{plan}");
    }
}

/// Layout 6 is taken over once (the older player's plan first); again:
/// nothing to do.
#[test]
fn layout_6_is_taken_over() {
    let dir = jodel_testkit::TempDir::new("migrate-layout");
    let data = layout_6(&dir);
    assert!(run(&data));
    check_layout(&data);
    let before = listing(&dir);
    assert!(run(&data));
    assert_eq!(listing(&dir), before);
}

/// Layout 6's plan interrupted anywhere ends the same as without the
/// interruption.
#[test]
fn an_interrupted_layout_migration_ends_the_same() {
    let whole = jodel_testkit::TempDir::new("migrate-layout-whole");
    assert!(run(&layout_6(&whole)));
    let want = files(&whole);
    let plan_of = |data: &Data| {
        // The older player's plan through first, as a start does.
        assert!(carry_out(data, LEGACY_PLAN, Vec::new));
        layout::plan(data)
    };
    let count = jodel_testkit::TempDir::new("migrate-layout-count");
    let steps = plan_of(&layout_6(&count)).len();
    for done in [0, 1, steps / 2, steps - 1, steps] {
        let dir = jodel_testkit::TempDir::new("migrate-layout-cut");
        let data = layout_6(&dir);
        let steps = plan_of(&data);
        cut(&data, LAYOUT_PLAN, &steps, done);
        assert!(run(&data));
        check_layout(&data);
        assert_eq!(files(&dir), want, "{done} of {} steps done", steps.len());
    }
}

/// Plain's moments as the player before had them built in (layout 6),
/// kept unchanged as the user's edits, are taken into exactly the built-in
/// jingles: one written for every built-in one of then and none other, each the
/// built-in one of its name, its
/// tracks and seed alike (so the game sounds as it did), and Plain's events
/// need no line of the user's.
#[test]
fn plain_s_unchanged_moments_are_the_built_in_jingles() {
    let dir = jodel_testkit::TempDir::new("migrate-plain-moments");
    let data = Data(dir.join("data"));
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/moments-v6");
    let mut moments = 0;
    for entry in std::fs::read_dir(&fixtures).unwrap() {
        let path = entry.unwrap().path();
        let text = std::fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap();
        put(&data.themes().join(PLAIN).join("moments").join(name), &text);
        moments += 1;
    }
    assert!(moments > 10, "main's moments: {moments}");
    assert!(run(&data));
    let jingles = Jingles::over(data.jingles());
    let mine: Vec<String> = (jingles.list().into_iter())
        .filter(|e| e.origin != Origin::BuiltIn)
        .map(|e| e.name)
        .collect();
    let built = Jingles::built_in();
    // The built-in jingles of events that came after layout 6 (no moment of
    // then plays them).
    let since = ["saved"];
    let every: Vec<String> = (built.list().into_iter())
        .map(|e| e.name)
        .filter(|n| !since.contains(&n.as_str()))
        .collect();
    assert_eq!(mine, every, "every built-in jingle of then, and none other");
    for name in &mine {
        let (want, got) = (built.get(name), jingles.get(name));
        let (want, got) = (
            want.unwrap_or_else(|| panic!("{name}: no built-in")),
            got.unwrap(),
        );
        assert_eq!(got.tracks(), want.tracks(), "{name}'s tracks");
        assert_eq!(
            (got.seed.as_deref(), got.lands, got.length, got.tail),
            (want.seed.as_deref(), want.lands, want.length, want.tail),
            "{name}"
        );
    }
    let events = data.themes().join(PLAIN).join(crate::themes::events::FILE);
    let lines = std::fs::read_to_string(&events).unwrap_or_default();
    assert!(
        lines
            .lines()
            .all(|l| l.trim().is_empty() || l.starts_with('#')),
        "no line of the user's: {lines}"
    );
}
