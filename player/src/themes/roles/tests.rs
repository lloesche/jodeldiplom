use super::*;
use crate::sounds::{Library, Origin, Sound};
use crate::store::dirs::Data;
use crate::theme::{CLASSIC, FALL, HALLOWEEN, THEMES};
use crate::themes::PLAIN;

/// The rate the patches are rendered at.
const RATE: u32 = 48_000;

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// Every built-in theme's every role as resolved: a line each, its theme
/// and role, then FNV-1a of its patch as Rust writes it out (every field,
/// every float exactly) and of its text ([`Patch::to_text`]); a layered
/// role's atoms.
fn resolved(themes: &Themes, sounds: &Sounds) -> String {
    let mut out = String::new();
    let names = [PLAIN].into_iter().chain(THEMES.iter().map(|t| t.name));
    for theme in names {
        for atom in Atom::ALL {
            let (_, p) = patch(themes, sounds, theme, atom);
            let debug = jodel_dsp::fnv1a(format!("{p:?}").as_bytes());
            let text = jodel_dsp::fnv1a(p.to_text().as_bytes());
            out += &format!("{theme} {} {debug:016x} {text:016x}\n", atom.name());
        }
        let brass = layered(themes, sounds, theme, "Brass").unwrap();
        let brass: Vec<&str> = brass.iter().map(|a| a.name()).collect();
        out += &format!("{theme} Brass layers {}\n", brass.join(" "));
    }
    out
}

/// Every built-in theme plays every role exactly as it did before there
/// was a sound library: `resolved.txt` was written on main from the
/// themes' instruments' folders (the commit that added it), and the
/// roles mapped to the library's sounds resolve to the same patches,
/// field for field; the game's bank holds them so.
#[test]
fn every_built_in_role_resolves_as_before_the_library() {
    let (themes, sounds) = (Themes::built_in(), Sounds::built_in());
    let was = include_str!("resolved.txt").replace('\r', "");
    let now = resolved(&themes, &sounds);
    for (k, (a, b)) in was.lines().zip(now.lines()).enumerate() {
        assert_eq!(a, b, "line {}", k + 1);
    }
    assert_eq!(was, now);
    let (roles, book) = (load(&themes, &sounds), SoundBook::load(&sounds));
    assert!(book.is_empty());
    for (theme, atom) in conductor::every() {
        let played = roles.patch(&book, theme, atom);
        assert_eq!(played, patch(&themes, &sounds, theme.name, atom).1);
        assert_eq!(theme.patch(atom), played);
    }
}

/// `patch` played in a synth of its own, as the game's bank holds it
/// (every theme's atoms, each as `patch` has it, [`conductor::bank`]): an
/// A held half a second, then rung out to 2 s; both sides, every sample.
fn rendered(patch: impl Fn(&'static Theme, Atom) -> Patch, theme: &Theme, atom: Atom) -> Vec<f32> {
    let mut synth = jodel_synth::Synth::new(RATE, conductor::bank(patch), 8);
    let note = jodel_synth::NoteOn {
        note: 69.0,
        velocity: 0.8,
        seed: 7,
        pan: 0.0,
        shape: 0.0,
        glide: None,
        line: 0,
    };
    let id = conductor::id(theme.place(), atom);
    assert!(synth.note(0, id, note, Some(u64::from(RATE) / 2)));
    let mut out = vec![0.0; 2 * 2 * RATE as usize];
    synth.render_to(&mut out);
    out
}

/// A fingerprint of every sample of `theme`'s atoms as `patch` has them,
/// rendered ([`rendered`]): FNV-1a over their bits.
fn fingerprint(patch: impl Fn(&'static Theme, Atom) -> Patch + Copy, theme: &Theme) -> u64 {
    let bytes: Vec<u8> = (Atom::ALL.into_iter())
        .flat_map(|atom| rendered(patch, theme, atom))
        .flat_map(f32::to_le_bytes)
        .collect();
    jodel_dsp::fnv1a(&bytes)
}

/// The values of `theme`'s atoms' patches: FNV-1a of each as Rust writes
/// it out (every field, every float exactly), the same on every system.
fn values(theme: &Theme) -> u64 {
    let text: String = Atom::ALL
        .map(|a| format!("{:?}\n", theme.patch(a)))
        .concat();
    jodel_dsp::fnv1a(text.as_bytes())
}

/// Every built-in theme's atoms are the patches the code had when the
/// themes were Rust constants (their values exactly), and sound as they
/// did, sample for sample; none is silent. (Proved against the constants
/// themselves when they were taken out: the commit before has both.)
#[test]
fn every_built_in_role_sounds_as_it_did() {
    for theme in THEMES {
        let (_, was_values, was_sound) = *(AS_CODED.iter())
            .find(|(name, ..)| *name == theme.name)
            .unwrap();
        assert_eq!(values(theme), was_values, "{}", theme.name);
        for atom in Atom::ALL {
            let sound = rendered(|t, a| t.patch(a), theme, atom);
            assert!(
                sound.iter().any(|s| *s != 0.0),
                "{} {atom:?}: silent",
                theme.name
            );
        }
        // The maths library's sines and powers differ a bit between
        // systems: the samples are pinned where they were rendered.
        if cfg!(all(windows, target_env = "gnu", target_arch = "x86_64")) {
            let sound = fingerprint(|t, a| t.patch(a), theme);
            assert_eq!(sound, was_sound, "{}", theme.name);
        }
    }
}

/// Every theme's atoms as they were when they were Rust constants
/// (2026-12-02): the fingerprints of their values ([`values`]) and of
/// their renders, every sample ([`fingerprint`], rendered on Windows,
/// x86-64, GNU). A change to a built-in sound changes these (and one to
/// how the synth renders, the second).
const AS_CODED: [(&str, u64, u64); 6] = [
    ("classic", 0x3206_d62c_2e4e_e3d8, 0x91e1_8154_5e33_1f4e),
    ("halloween", 0x79e5_698a_04a3_4eba, 0x405a_f564_e5d9_0d03),
    ("winter", 0xa08c_7fdf_b67d_3b0a, 0x59ef_dca6_da4c_e923),
    ("spring", 0xde36_a61c_ec0f_204e, 0xf077_0acd_fac9_c15b),
    ("summer", 0x82a0_3880_9481_45fb, 0xdc9b_a0d5_0e37_d1a8),
    ("fall", 0xf5c3_b89b_f0eb_d90f, 0x3dfb_53c4_b81c_99ad),
];

/// The built-in themes map their own variants and nothing else: each a
/// sound named after the theme, built in; Plain and Classic map none.
#[test]
fn the_built_in_themes_map_their_own_variants() {
    let (themes, sounds) = (Themes::built_in(), Sounds::built_in());
    for theme in [PLAIN, CLASSIC.name] {
        assert!(Maps::of(&themes, theme).roles().is_empty(), "{theme}");
    }
    for theme in THEMES.iter().filter(|t| t.name != CLASSIC.name) {
        let maps = Maps::of(&themes, theme.name);
        assert!(!maps.roles().is_empty(), "{}", theme.name);
        for role in maps.roles() {
            let r = resolve(&themes, &sounds, theme.name, &role);
            let mut name = theme.name.to_owned();
            name[..1].make_ascii_uppercase();
            assert_eq!(r.sound, format!("{name} {role}"));
            assert_eq!(r.from, Mapped::Own(Source::BuiltIn));
            assert!(r.found && r.passed.is_empty());
            assert!(built_in_own(theme, Atom::named(&role).unwrap()));
        }
    }
    // Every sound a role plays is there; every built-in sound is played.
    let mut played = BTreeSet::new();
    for theme in [PLAIN].into_iter().chain(THEMES.iter().map(|t| t.name)) {
        for r in role_sounds(&themes, &sounds, theme) {
            assert!(r.found, "{theme} {}", r.role);
            played.insert(r.sound.clone());
            if let Some(Sound::Layers(names)) = sounds.sound(&r.sound) {
                played.extend(names);
            }
        }
    }
    let library: BTreeSet<String> = (sounds.list().into_iter()).map(|e| e.name).collect();
    assert_eq!(played, library);
    let roles = roles(&Maps::of(&themes, FALL.name));
    assert_eq!(roles.len(), Atom::ALL.len() + 1);
    assert_eq!(roles.last().map(String::as_str), Some("Brass"));
}

/// The user's file of a theme's mappings.
fn file(user: &Path, theme: &str) -> std::path::PathBuf {
    user.join(theme).join(FILE)
}

/// A user's theme on a built-in one inherits its mappings; its own stand
/// over them, and over a built-in theme's in the user's file of it (which
/// holds the user's alone); a mapping to a sound there is none of is
/// passed over; taken away, the one beneath stands again, and an empty
/// user's file goes.
#[test]
fn a_user_s_mappings_stand_over_the_ones_beneath() {
    let dir = jodel_testkit::TempDir::new("roles-map");
    let user = dir.join("themes");
    put(
        &user.join("mine").join(MANIFEST),
        "# Mine.\nname = \"mine\"\nbase = \"halloween\"\n",
    );
    let (themes, sounds) = (Themes::over(&user), Sounds::built_in());
    let r = resolve(&themes, &sounds, "mine", "Pop");
    assert_eq!(r.sound, "Halloween Pop");
    assert_eq!(
        r.from,
        Mapped::Base {
            theme: "halloween".into(),
            source: Source::BuiltIn
        }
    );
    assert_eq!(
        resolve(&themes, &sounds, "mine", "Nib").from,
        Mapped::Default
    );
    // Its own.
    set_sound(&user, "mine", "Pop", Some("Winter Pop")).unwrap();
    let text = std::fs::read_to_string(file(&user, "mine")).unwrap();
    assert_eq!(text, "Pop = \"Winter Pop\"\n");
    let manifest = std::fs::read_to_string(user.join("mine").join(MANIFEST)).unwrap();
    assert!(manifest.starts_with("# Mine."), "untouched: {manifest}");
    let r = resolve(&themes, &sounds, "mine", "Pop");
    assert_eq!(
        (r.sound.as_str(), r.from),
        ("Winter Pop", Mapped::Own(Source::User))
    );
    let (_, pop) = patch(&themes, &sounds, "mine", Atom::Pop);
    assert_eq!(pop, crate::theme::WINTER.patch(Atom::Pop));
    // Over a built-in theme's own: the user's file holds the user's alone.
    set_sound(&user, "halloween", "Pop", Some("Fall Pop")).unwrap();
    let text = std::fs::read_to_string(file(&user, "halloween")).unwrap();
    assert_eq!(text, "Pop = \"Fall Pop\"\n");
    assert!(!user.join("halloween").join(MANIFEST).exists());
    let maps = Maps::of(&themes, "halloween").mappings("Pop");
    let from: Vec<&Mapped> = maps.iter().map(|m| &m.from).collect();
    assert_eq!(
        from,
        [
            &Mapped::Own(Source::User),
            &Mapped::Own(Source::BuiltIn),
            &Mapped::Default
        ]
    );
    assert_eq!(
        patch(&themes, &sounds, "halloween", Atom::Pop).1,
        FALL.patch(Atom::Pop)
    );
    // Taken away: the file is empty, and goes.
    set_sound(&user, "halloween", "Pop", None).unwrap();
    assert!(!file(&user, "halloween").exists());
    // A sound there is none of: passed over.
    set_sound(&user, "mine", "Nib", Some("Nothing Here")).unwrap();
    let r = resolve(&themes, &sounds, "mine", "Nib");
    assert_eq!((r.sound.as_str(), &r.from), ("Nib", &Mapped::Default));
    assert_eq!(r.passed.len(), 1);
    assert_eq!(r.passed[0].sound, "Nothing Here");
    // A layered role on an atom's sound: passed over too.
    set_sound(&user, "mine", "Brass", Some("Pop")).unwrap();
    assert_eq!(resolve(&themes, &sounds, "mine", "Brass").sound, "Brass");
    assert_eq!(
        layered(&themes, &sounds, "mine", "Brass"),
        Some(vec![Atom::BrassSaw, Atom::BrassPd])
    );
    // Refused: no theme, no name, a file that does not read (left as it is).
    assert!(set_sound(&user, "nobody", "Pop", Some("Pop")).is_err());
    assert!(set_sound(&user, "mine", "Pop", Some("a/b")).is_err());
    assert!(set_sound(&user, "mine", "#Pop", Some("Pop")).is_err());
    put(&file(&user, "mine"), "Pop = ");
    assert!(set_sound(&user, "mine", "Pop", Some("Pop")).is_err());
    assert_eq!(
        std::fs::read_to_string(file(&user, "mine")).unwrap(),
        "Pop = "
    );
    // Read, it maps nothing (noted).
    assert_eq!(
        resolve(&themes, &sounds, "mine", "Pop").sound,
        "Halloween Pop"
    );
}

/// A layered role played on a sound of the user's: its layers struck as
/// the theme's roles of their names; one of them no role's, it is passed
/// over for the one beneath.
#[test]
fn a_layered_role_plays_the_theme_s_roles_of_its_layers() {
    let dir = jodel_testkit::TempDir::new("roles-layered");
    let data = Data(dir.join("data"));
    let mut library = Library::open(data.sounds());
    let thin = Sound::Layers(vec!["BrassPd".into()]);
    library.save_as("Thin Brass", &thin).unwrap();
    set_sound(&data.themes(), "fall", "Brass", Some("Thin Brass")).unwrap();
    let (themes, sounds) = (Themes::over(data.themes()), Sounds::over(data.sounds()));
    assert_eq!(
        layered(&themes, &sounds, "fall", "Brass"),
        Some(vec![Atom::BrassPd])
    );
    assert_eq!(
        layered(&themes, &sounds, "winter", "Brass"),
        Some(vec![Atom::BrassSaw, Atom::BrassPd])
    );
    let odd = Sound::Layers(vec!["BrassPd".into(), "Winter Chime".into()]);
    library.save("Thin Brass", &odd).unwrap();
    let (themes, sounds) = (Themes::over(data.themes()), Sounds::over(data.sounds()));
    assert_eq!(
        layered(&themes, &sounds, "fall", "Brass"),
        Some(vec![Atom::BrassSaw, Atom::BrassPd])
    );
    assert_eq!(layered(&themes, &sounds, "fall", "Tuba"), None);
}

/// The sequencer's instruments are the bank's: the theme's layered roles
/// (a user's own among them, as the game plays it), then every atom; a
/// layered role mapped to a sound that is not there is not offered.
#[test]
fn the_instruments_offered_are_the_bank_s_layered_roles_and_the_atoms() {
    let dir = jodel_testkit::TempDir::new("roles-choices");
    let data = Data(dir.join("data"));
    let mut library = Library::open(data.sounds());
    let thin = Sound::Layers(vec!["BrassPd".into(), "Chime".into()]);
    library.save_as("Bright Brass", &thin).unwrap();
    set_sound(&data.themes(), "fall", "Bells", Some("Bright Brass")).unwrap();
    set_sound(&data.themes(), "fall", "Tuba", Some("No Such Sound")).unwrap();
    let (themes, sounds) = (Themes::over(data.themes()), Sounds::over(data.sounds()));
    let bank = load(&themes, &sounds);
    let names =
        |t: &Theme| -> Vec<String> { choices(&bank, t).into_iter().map(|i| i.name).collect() };
    let fall = names(&FALL);
    assert_eq!(fall[..2], ["Bells".to_owned(), "Brass".to_owned()]);
    assert!(!fall.contains(&"Tuba".to_owned()));
    assert_eq!(fall.len(), 2 + Atom::ALL.len());
    let bells = choices(&bank, &FALL).into_iter().next().unwrap();
    assert_eq!(bells.atoms, [Atom::BrassPd, Atom::Chime]);
    let classic = names(&CLASSIC);
    assert_eq!(classic[0], "Brass");
    assert_eq!(classic.len(), 1 + Atom::ALL.len());
}

/// The game's bank: every theme's atom on the sound its theme maps it to,
/// as the book has it: a user's edit of a built-in sound kept over it
/// (Halloween's chime: Halloween's alone), one of Plain's sounds every
/// theme's that plays it (the intended model: a theme of its own variant
/// is a sound kept under a new name and mapped), and a sound of the
/// user's own. A sound renamed takes the user's themes' mappings to it
/// along, the new name there before they move and the old one gone after.
#[test]
fn the_bank_plays_every_theme_s_sounds_as_they_stand() {
    let dir = jodel_testkit::TempDir::new("roles-bank");
    let data = Data(dir.join("data"));
    let mut library = Library::open(data.sounds());
    let built = HALLOWEEN.patch(Atom::Chime);
    let mut chime = built;
    chime.reverb = 0.9;
    library
        .save("Halloween Chime", &Sound::Patch(chime))
        .unwrap();
    let mut nib = CLASSIC.patch(Atom::Nib);
    nib.level -= 6.0;
    library.save("Nib", &Sound::Patch(nib)).unwrap();
    let mut mine = CLASSIC.patch(Atom::Pop);
    mine.level += 2.0;
    library.save_as("My Pop", &Sound::Patch(mine)).unwrap();
    set_sound(&data.themes(), "classic", "Pop", Some("My Pop")).unwrap();
    let (themes, sounds) = (Themes::over(data.themes()), Sounds::over(data.sounds()));
    let (bank, book) = (load(&themes, &sounds), SoundBook::load(&sounds));
    assert_eq!(bank.sound(&HALLOWEEN, Atom::Chime), "Halloween Chime");
    assert_eq!(book.kept("Halloween Chime"), Some(chime));
    assert_eq!(book.beneath("Halloween Chime"), Some(built));
    assert_eq!(bank.patch(&book, &HALLOWEEN, Atom::Chime), chime);
    assert_eq!(
        bank.patch(&book, &CLASSIC, Atom::Chime),
        CLASSIC.patch(Atom::Chime)
    );
    assert_eq!(bank.patch(&book, &CLASSIC, Atom::Nib), nib);
    assert_eq!(bank.patch(&book, &HALLOWEEN, Atom::Nib), nib);
    assert_eq!(bank.sound(&CLASSIC, Atom::Pop), "My Pop");
    assert_eq!(book.beneath("My Pop"), None);
    assert_eq!(bank.patch(&book, &CLASSIC, Atom::Pop), mine);
    assert_eq!(
        library.sounds().entry("My Pop").unwrap().origin,
        Origin::Own
    );
    // Renamed, the mapping with it.
    crate::store::library::LibraryJob::Rename {
        from: "My Pop".into(),
        to: "Our Pop".into(),
    }
    .run(&mut library, &data.themes())
    .unwrap();
    let (themes, sounds) = (Themes::over(data.themes()), Sounds::over(data.sounds()));
    let (bank, book) = (load(&themes, &sounds), SoundBook::load(&sounds));
    assert_eq!(bank.sound(&CLASSIC, Atom::Pop), "Our Pop");
    assert_eq!(bank.patch(&book, &CLASSIC, Atom::Pop), mine);
    assert_eq!(sounds.entry("My Pop"), None);
    // A theme whose file does not read is let be, the others renamed, and
    // it is said.
    set_sound(&data.themes(), "winter", "Pop", Some("Our Pop")).unwrap();
    put(&file(&data.themes(), "fall"), "Pop = ");
    let said = rename_sound(&data.themes(), "Our Pop", "Pop Two").unwrap_err();
    assert_eq!(said, ["fall"]);
    let themes = Themes::over(data.themes());
    let mapped = |t: &str| Maps::of(&themes, t).mappings("Pop")[0].sound.clone();
    assert_eq!(
        (mapped("classic"), mapped("winter")),
        ("Pop Two".into(), "Pop Two".into())
    );
}
