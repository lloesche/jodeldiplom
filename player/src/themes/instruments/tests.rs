use super::*;
use crate::theme::{Theme, CLASSIC, HALLOWEEN, THEMES};

/// The rate the instruments are rendered at.
const RATE: u32 = 48_000;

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

/// A fingerprint of every sample of `theme`'s instruments as `patch` has
/// them, rendered ([`rendered`]): FNV-1a over their bits.
fn fingerprint(patch: impl Fn(&'static Theme, Atom) -> Patch + Copy, theme: &Theme) -> u64 {
    let bytes: Vec<u8> = (Atom::ALL.into_iter())
        .flat_map(|atom| rendered(patch, theme, atom))
        .flat_map(f32::to_le_bytes)
        .collect();
    jodel_dsp::fnv1a(&bytes)
}

/// The values of `theme`'s instruments: FNV-1a of each as Rust writes it
/// out (every field, every float exactly), the same on every system.
fn values(theme: &Theme) -> u64 {
    let text: String = Atom::ALL
        .map(|a| format!("{:?}\n", theme.patch(a)))
        .concat();
    jodel_dsp::fnv1a(text.as_bytes())
}

/// Every built-in instrument, read from the embedded folders, is the
/// patch the code had when the themes were Rust constants (its values
/// exactly), and sounds as it did, sample for sample; none is silent.
/// (Proved against the constants themselves when they were taken out:
/// the commit before has both.)
#[test]
fn every_built_in_instrument_sounds_as_it_did() {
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

/// Every theme's instruments as they were when they were Rust constants
/// (2026-12-02): the fingerprints of their values ([`values`]) and of
/// their renders, every sample ([`fingerprint`], rendered on Windows,
/// x86-64, GNU). A change to a built-in instrument changes these (and one
/// to how the synth renders, the second).
const AS_CODED: [(&str, u64, u64); 6] = [
    ("classic", 0x3206_d62c_2e4e_e3d8, 0x91e1_8154_5e33_1f4e),
    ("halloween", 0x79e5_698a_04a3_4eba, 0x405a_f564_e5d9_0d03),
    ("winter", 0xa08c_7fdf_b67d_3b0a, 0x59ef_dca6_da4c_e923),
    ("spring", 0xde36_a61c_ec0f_204e, 0xf077_0acd_fac9_c15b),
    ("summer", 0x82a0_3880_9481_45fb, 0xdc9b_a0d5_0e37_d1a8),
    ("fall", 0xf5c3_b89b_f0eb_d90f, 0x3dfb_53c4_b81c_99ad),
];

/// `theme`'s instrument for `atom` as it stands: the user's file over
/// what is beneath it.
fn resolve(themes: &Themes, theme: &str, atom: Atom) -> Option<Patch> {
    let (under, own) = split(themes, theme, atom);
    own.or(under)
}

/// Every built-in file is a whole patch: read over its engine's defaults
/// it is what it is read over the instrument beneath it.
#[test]
fn every_built_in_file_is_a_whole_patch() {
    let themes = Themes::built_in();
    for theme in THEMES.iter().map(|t| t.name).chain([super::super::PLAIN]) {
        for atom in Atom::ALL {
            let layers = themes.layers(theme, &path(atom));
            let Some((top, rest)) = layers.split_first().filter(|(t, _)| t.theme == theme) else {
                continue;
            };
            let alone = read(top, None);
            assert!(alone.is_some(), "{theme} {atom:?}");
            assert_eq!(alone, read(top, fold(rest.iter())), "{theme} {atom:?}");
        }
    }
}

/// A user's file stands over the built-in instrument and is kept; one
/// naming only its level is the one under it a little louder; one that
/// does not read is as if it were not there; removed, as built again. A
/// user's file of Plain's (every built-in theme's base) is under each
/// theme that has no instrument of its own for the atom.
#[test]
fn a_user_s_instrument_stands_over_the_one_under_it() {
    let dir = jodel_testkit::TempDir::new("instruments");
    let user = dir.join("themes");
    let themes = Themes::over(&user);
    let built = HALLOWEEN.patch(Atom::Chime);
    assert_eq!(resolve(&themes, "halloween", Atom::Chime), Some(built));
    let mut louder = built;
    louder.level += 4.0;
    save(&user, "halloween", Atom::Chime, Some(&louder)).unwrap();
    assert_eq!(resolve(&themes, "halloween", Atom::Chime), Some(louder));
    assert_eq!(split(&themes, "halloween", Atom::Chime).0, Some(built));
    let book = load(&themes);
    assert_eq!(book.kept(&HALLOWEEN, Atom::Chime), Some(louder));
    assert_eq!(book.under(&HALLOWEEN, Atom::Chime), built);
    assert_eq!(book.kept(&CLASSIC, Atom::Chime), None);
    // Its level alone.
    let file = super::super::user_file(&user, "halloween", &path(Atom::Chime)).unwrap();
    let level = format!("engine fm\nvoice level = {}\n", louder.level);
    durable::write_atomic(&file, level.as_bytes()).unwrap();
    assert_eq!(resolve(&themes, "halloween", Atom::Chime), Some(louder));
    durable::write_atomic(&file, b"not an instrument").unwrap();
    assert_eq!(resolve(&themes, "halloween", Atom::Chime), Some(built));
    assert_eq!(load(&themes).kept(&HALLOWEEN, Atom::Chime), None);
    save(&user, "halloween", Atom::Chime, None).unwrap();
    assert!(!file.exists());
    let book = load(&themes);
    assert!(book.is_empty());
    assert_eq!(book.patch(&HALLOWEEN, Atom::Chime), built);
    // Plain's, under Classic and under Halloween's own.
    let mut nib = CLASSIC.patch(Atom::Nib);
    nib.level -= 6.0;
    save(&user, "plain", Atom::Nib, Some(&nib)).unwrap();
    let book = load(&themes);
    assert_eq!(book.patch(&CLASSIC, Atom::Nib), nib);
    assert_eq!(book.under(&HALLOWEEN, Atom::Nib), nib);
    assert_eq!(book.kept(&CLASSIC, Atom::Nib), None);
    save(&user, "plain", Atom::Pop, Some(&nib)).unwrap();
    assert_eq!(
        load(&themes).patch(&HALLOWEEN, Atom::Pop),
        HALLOWEEN.patch(Atom::Pop)
    );
}

/// Kept instruments are found again while the data folder moves (where
/// they still are until they come over); new ones go where the folder
/// goes, and forgotten ones are gone from both places.
#[test]
fn instruments_are_kept_and_found_while_the_data_folder_moves() {
    let dir = jodel_testkit::TempDir::new("instruments-moving");
    let (old, new) = (dir.join("old/themes"), dir.join("new/themes"));
    let mut pop = CLASSIC.patch(Atom::Pop);
    pop.level += 3.0;
    let mut chime = HALLOWEEN.patch(Atom::Chime);
    chime.reverb = 0.9;
    save(&old, "classic", Atom::Pop, Some(&pop)).unwrap();
    save(&old, "halloween", Atom::Chime, Some(&chime)).unwrap();
    let found = |at: &std::path::Path| {
        let book = load(&Themes::over(at));
        (
            book.kept(&CLASSIC, Atom::Pop),
            book.kept(&HALLOWEEN, Atom::Chime),
        )
    };
    assert_eq!(found(&old), (Some(pop), Some(chime)));
    let settings = dir.join("settings");
    crate::store::mover::begin(&settings, &[(dir.join("old"), dir.join("new"))]).unwrap();
    assert_eq!(found(&old), (Some(pop), Some(chime)));
    crate::store::mover::finish(&settings);
    assert_eq!(found(&new), (Some(pop), Some(chime)));
    save(&old, "classic", Atom::Pop, None).unwrap();
    assert_eq!(found(&new), (None, Some(chime)));
    assert_eq!(found(&old), (None, Some(chime)));
}

/// An instrument reads back as it was written, over what it stands on;
/// its theme and atom (version 1's) and what it is (`#` lines) read past;
/// a later version is not read.
#[test]
fn an_instrument_reads_back_as_it_was_written() {
    let built = CLASSIC.patch(Atom::Glint);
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
}

/// A layered instrument's file is taken from the first of its layers that
/// names patches there are: the user's broken one (a patch there is none
/// of, or none at all) is passed over for the built-in one beneath it,
/// one of the user's that reads stands over it, and an instrument with no
/// such file anywhere has none.
#[test]
fn a_broken_layered_file_is_passed_over() {
    let dir = jodel_testkit::TempDir::new("instruments-layered");
    let user = dir.join("themes");
    let put = |text: &str| {
        let file = crate::themes::user_file(&user, "fall", "instruments/Brass.layers").unwrap();
        durable::write_atomic(&file, text.as_bytes()).unwrap();
    };
    let built = [Atom::BrassSaw, Atom::BrassPd];
    for broken in ["BrassSaw\nKazoo\n", "# nothing\n\n"] {
        put(broken);
        let themes = Themes::over(&user);
        assert_eq!(
            layered(&themes, "fall", "Brass").as_deref(),
            Some(&built[..]),
            "{broken:?}"
        );
    }
    put("BrassPd\n");
    let themes = Themes::over(&user);
    assert_eq!(layered(&themes, "fall", "Brass"), Some(vec![Atom::BrassPd]));
    assert_eq!(layered(&themes, "fall", "Tuba"), None);
}

/// Writes the snapshot of every built-in (theme, role) resolved patch.
#[test]
#[ignore]
fn write_resolved_snapshot() {
    let themes = Themes::built_in();
    let mut out = String::new();
    let names = [super::super::PLAIN].into_iter().chain(THEMES.iter().map(|t| t.name));
    for theme in names {
        for atom in Atom::ALL {
            let patch = split(&themes, theme, atom).0.unwrap();
            let debug = jodel_dsp::fnv1a(format!("{patch:?}").as_bytes());
            let text = jodel_dsp::fnv1a(patch.to_text().as_bytes());
            out += &format!("{theme} {} {debug:016x} {text:016x}\n", atom.name());
        }
        let brass = layered(&themes, theme, "Brass").unwrap();
        let brass: Vec<&str> = brass.iter().map(|a| a.name()).collect();
        out += &format!("{theme} Brass layers {}\n", brass.join(" "));
    }
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/themes/roles/resolved.txt");
    durable::write_atomic(&file, out.as_bytes()).unwrap();
}