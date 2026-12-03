use super::*;
use crate::sounds::{Origin, Sound};
use crate::theme::{CLASSIC, FALL, HALLOWEEN, THEMES};
use crate::themes::{Source, PLAIN};

/// The rate the patches are rendered at.
const RATE: u32 = 48_000;

fn put(path: &Path, text: &str) {
    durable::write_atomic(path, text.as_bytes()).unwrap();
}

/// Every built-in theme's every role as resolved: a line each, its theme
/// and role, then FNV-1a of its patch as Rust writes it out (every field,
/// every float exactly) and of its text ([`Patch::to_text`]); a layered
/// role's atoms.
fn resolved(themes: &Themes) -> String {
    let mut out = String::new();
    let names = [PLAIN].into_iter().chain(THEMES.iter().map(|t| t.name));
    for theme in names {
        for atom in Atom::ALL {
            let (_, p) = patch(themes, theme, atom);
            let debug = jodel_dsp::fnv1a(format!("{p:?}").as_bytes());
            let text = jodel_dsp::fnv1a(p.to_text().as_bytes());
            out += &format!("{theme} {} {debug:016x} {text:016x}\n", atom.name());
        }
        let brass = layered(themes, theme, "Brass").unwrap();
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
    let themes = Themes::built_in();
    let was = include_str!("resolved.txt").replace('\r', "");
    let now = resolved(&themes);
    for (k, (a, b)) in was.lines().zip(now.lines()).enumerate() {
        assert_eq!(a, b, "line {}", k + 1);
    }
    assert_eq!(was, now);
    let book = load(&themes);
    assert!(book.is_empty());
    for (theme, atom) in conductor::every() {
        assert_eq!(book.patch(theme, atom), patch(&themes, theme.name, atom).1);
        assert_eq!(theme.patch(atom), book.patch(theme, atom));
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
    let themes = Themes::built_in();
    for theme in [PLAIN, CLASSIC.name] {
        assert!(themes.mapped_roles(theme).is_empty(), "{theme}");
    }
    for theme in THEMES.iter().filter(|t| t.name != CLASSIC.name) {
        let roles = themes.mapped_roles(theme.name);
        assert!(!roles.is_empty(), "{}", theme.name);
        for role in roles {
            let r = resolve(&themes, theme.name, &role);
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
        for r in role_sounds(&themes, theme) {
            assert!(r.found, "{theme} {}", r.role);
            played.insert(r.sound.clone());
            if let Some(Sound::Layers(names)) = themes.sounds().sound(&r.sound) {
                played.extend(names);
            }
        }
    }
    let library: BTreeSet<String> = (themes.sounds().list().into_iter())
        .map(|e| e.name)
        .collect();
    assert_eq!(played, library);
    let roles = roles(&themes, FALL.name);
    assert_eq!(roles.len(), Atom::ALL.len() + 1);
    assert_eq!(roles.last().map(String::as_str), Some("Brass"));
}

/// A user's theme on a built-in one inherits its mappings; its own stand
/// over them, and over a built-in theme's in the user's `theme.toml`
/// (made from the built-in one's name and base, its sounds left to it); a
/// mapping to a sound there is none of is passed over; taken away, the
/// one beneath stands again, and a user's file saying nothing of its own
/// goes.
#[test]
fn a_user_s_mappings_stand_over_the_ones_beneath() {
    let dir = jodel_testkit::TempDir::new("roles-map");
    let user = dir.join("themes");
    put(
        &user.join("mine").join(MANIFEST),
        "# Mine.\nname = \"mine\"\nbase = \"halloween\"\n",
    );
    let themes = Themes::over(&user);
    let r = resolve(&themes, "mine", "Pop");
    assert_eq!(r.sound, "Halloween Pop");
    assert_eq!(
        r.from,
        Mapped::Base {
            theme: "halloween".into(),
            source: Source::BuiltIn
        }
    );
    assert_eq!(resolve(&themes, "mine", "Nib").from, Mapped::Default);
    // Its own.
    set_sound(&user, "mine", "Pop", Some("Winter Pop")).unwrap();
    let text = std::fs::read_to_string(user.join("mine").join(MANIFEST)).unwrap();
    assert!(
        text.contains("base = \"halloween\"") && !text.contains('\r'),
        "{text}"
    );
    let themes = Themes::over(&user);
    let r = resolve(&themes, "mine", "Pop");
    assert_eq!(
        (r.sound.as_str(), r.from),
        ("Winter Pop", Mapped::Own(Source::User))
    );
    assert_eq!(themes.chain("mine"), ["mine", "halloween", "plain"]);
    let (_, pop) = patch(&themes, "mine", Atom::Pop);
    assert_eq!(pop, crate::theme::WINTER.patch(Atom::Pop));
    // Over a built-in theme's own.
    set_sound(&user, "halloween", "Pop", Some("Fall Pop")).unwrap();
    let file = user.join("halloween").join(MANIFEST);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(
        text.contains("base = \"plain\"") && !text.contains("Halloween"),
        "{text}"
    );
    let themes = Themes::over(&user);
    let maps = themes.mappings("halloween", "Pop");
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
        patch(&themes, "halloween", Atom::Pop).1,
        FALL.patch(Atom::Pop)
    );
    // Its own taken away: the user's file says nothing of its own, and goes.
    set_sound(&user, "halloween", "Pop", None).unwrap();
    assert!(!file.exists());
    // A sound there is none of: passed over.
    set_sound(&user, "mine", "Nib", Some("Nothing Here")).unwrap();
    let themes = Themes::over(&user);
    let r = resolve(&themes, "mine", "Nib");
    assert_eq!((r.sound.as_str(), &r.from), ("Nib", &Mapped::Default));
    assert_eq!(r.passed.len(), 1);
    assert_eq!(r.passed[0].sound, "Nothing Here");
    // A layered role on an atom's sound: passed over too.
    set_sound(&user, "mine", "Brass", Some("Pop")).unwrap();
    let themes = Themes::over(&user);
    assert_eq!(resolve(&themes, "mine", "Brass").sound, "Brass");
    assert_eq!(
        layered(&themes, "mine", "Brass"),
        Some(vec![Atom::BrassSaw, Atom::BrassPd])
    );
    // Refused: no theme, no name, a file that does not read (left as it is).
    assert!(set_sound(&user, "nobody", "Pop", Some("Pop")).is_err());
    assert!(set_sound(&user, "mine", "Pop", Some("a/b")).is_err());
    put(&user.join("mine").join(MANIFEST), "base = halloween");
    assert!(set_sound(&user, "mine", "Pop", Some("Pop")).is_err());
    let text = std::fs::read_to_string(user.join("mine").join(MANIFEST)).unwrap();
    assert_eq!(text, "base = halloween");
}

/// A layered role played on a sound of the user's: its layers struck as
/// the theme's roles of their names; one of them no role's, it is passed
/// over for the one beneath.
#[test]
fn a_layered_role_plays_the_theme_s_roles_of_its_layers() {
    let dir = jodel_testkit::TempDir::new("roles-layered");
    let user = dir.join("themes");
    let sounds = Sounds::over(dir.join("sounds"));
    let thin = Sound::Layers(vec!["BrassPd".into()]);
    crate::sounds::save_as(&sounds, "Thin Brass", &thin).unwrap();
    set_sound(&user, "fall", "Brass", Some("Thin Brass")).unwrap();
    let themes = Themes::over(&user);
    assert_eq!(layered(&themes, "fall", "Brass"), Some(vec![Atom::BrassPd]));
    assert_eq!(
        layered(&themes, "winter", "Brass"),
        Some(vec![Atom::BrassSaw, Atom::BrassPd])
    );
    let odd = Sound::Layers(vec!["BrassPd".into(), "Winter Chime".into()]);
    crate::sounds::save(&sounds, "Thin Brass", &odd).unwrap();
    assert_eq!(
        layered(&themes, "fall", "Brass"),
        Some(vec![Atom::BrassSaw, Atom::BrassPd])
    );
    assert_eq!(layered(&themes, "fall", "Tuba"), None);
}

/// The game's book: a user's edit of a built-in sound is kept over it
/// (Halloween's chime: Halloween's alone), one of Plain's sounds is every
/// theme's that plays it, and a sound of the user's own is beneath
/// nothing (kept as it is). A sound renamed takes the user's themes'
/// mappings to it along.
#[test]
fn the_book_holds_every_theme_s_sounds_as_they_stand() {
    let dir = jodel_testkit::TempDir::new("roles-book");
    let user = dir.join("themes");
    let sounds = Sounds::over(dir.join("sounds"));
    let built = HALLOWEEN.patch(Atom::Chime);
    let mut chime = built;
    chime.reverb = 0.9;
    crate::sounds::save(&sounds, "Halloween Chime", &Sound::Patch(chime)).unwrap();
    let mut nib = CLASSIC.patch(Atom::Nib);
    nib.level -= 6.0;
    crate::sounds::save(&sounds, "Nib", &Sound::Patch(nib)).unwrap();
    let mut mine = CLASSIC.patch(Atom::Pop);
    mine.level += 2.0;
    crate::sounds::save_as(&sounds, "My Pop", &Sound::Patch(mine)).unwrap();
    set_sound(&user, "classic", "Pop", Some("My Pop")).unwrap();
    let book = load(&Themes::over(&user));
    assert_eq!(book.kept(&HALLOWEEN, Atom::Chime), Some(chime));
    assert_eq!(book.under(&HALLOWEEN, Atom::Chime), built);
    assert_eq!(
        book.patch(&CLASSIC, Atom::Chime),
        CLASSIC.patch(Atom::Chime)
    );
    assert_eq!(book.patch(&CLASSIC, Atom::Nib), nib);
    assert_eq!(book.patch(&HALLOWEEN, Atom::Nib), nib);
    assert_eq!(book.under(&HALLOWEEN, Atom::Nib), CLASSIC.patch(Atom::Nib));
    assert_eq!(book.sound(&CLASSIC, Atom::Pop), "My Pop");
    assert!(book.own(&CLASSIC, Atom::Pop));
    assert_eq!(book.patch(&CLASSIC, Atom::Pop), mine);
    assert_eq!(book.kept(&CLASSIC, Atom::Pop), None);
    assert_eq!(sounds.entry("My Pop").unwrap().origin, Origin::Own);
    // Renamed, the mapping with it.
    crate::store::library::LibraryJob::Rename {
        from: "My Pop".into(),
        to: "Our Pop".into(),
    }
    .run(&sounds, &user)
    .unwrap();
    let book = load(&Themes::over(&user));
    assert_eq!(book.sound(&CLASSIC, Atom::Pop), "Our Pop");
    assert_eq!(book.patch(&CLASSIC, Atom::Pop), mine);
}
