use super::*;
use crate::instruments::{Instrument, Instruments};
use crate::library::Library;
use crate::themes::table::Mapped;
use crate::themes::Source;

/// The built-in swaps: Winter's chime its own, Classic's none, Brass
/// itself (a swap swaps whole instruments); the built-in patch of an atom
/// is the one its theme swaps in.
#[test]
fn a_built_in_theme_swaps_in_its_own_variants() {
    let themes = Themes::built_in();
    let shelf = Shelf::of(&Instruments::built_in());
    let winter = maps(&themes, "winter");
    let chime = resolve(&winter, &shelf, "Chime");
    assert_eq!(chime.value, "Winter Chime");
    assert_eq!(chime.from, Mapped::Own(Source::BuiltIn));

    let classic = maps(&themes, "classic");
    assert!(classic.keys().is_empty());
    let pop = resolve(&classic, &shelf, "Pop");
    assert_eq!((pop.value.as_str(), &pop.from), ("Pop", &Mapped::Default));
    assert_eq!(resolve(&winter, &shelf, "Brass").value, "Brass");
    assert!(!resolve(&winter, &shelf, "Kazoo").found);
    let pop = crate::instruments::built_in_patch("Winter Pop").unwrap();
    assert_eq!(
        built_in_theme_patch(&crate::theme::WINTER, "Pop"),
        Some(pop)
    );
}

/// A user's swap swaps in an instrument of the user's own, and one there
/// is none of is passed over for the one beneath; taken away, the
/// built-in swap stands again; an instrument renamed takes its swaps
/// along.
#[test]
fn a_user_s_swap_plays_an_instrument_of_their_own() {
    let dir = jodel_testkit::TempDir::new("swaps-user");
    let data = crate::store::dirs::Data(dir.join("data"));
    let mut library = Library::<Instrument>::open(data.instruments());
    let pop = crate::instruments::built_in_patch("Pop").unwrap();
    library
        .save_as("Thin Brass", &Instrument::plain("Thin Brass", pop))
        .unwrap();
    let shelf = Shelf::of(library.items());
    set(&data.themes(), "winter", "Brass", Some("Thin Brass")).unwrap();
    set(&data.themes(), "winter", "Pop", Some("Nowhere")).unwrap();
    let m = maps(&Themes::over(data.themes()), "winter");
    assert_eq!(resolve(&m, &shelf, "Brass").value, "Thin Brass");
    let pop = resolve(&m, &shelf, "Pop");
    assert_eq!(pop.value, "Winter Pop");
    assert_eq!(pop.passed[0].value, "Nowhere");
    assert!(pop.user_mapped());
    // Swapped itself, for another: the line's key follows it too.
    set(&data.themes(), "winter", "Thin Brass", Some("Winter Chime")).unwrap();
    rename(&data.themes(), "Thin Brass", "Lean Brass").unwrap();
    let m = maps(&Themes::over(data.themes()), "winter");
    assert_eq!(m.mappings("Brass")[0].value, "Lean Brass");
    assert_eq!(m.mappings("Lean Brass")[0].value, "Winter Chime");
    assert!(!m.keys().contains("Thin Brass"));
    set(&data.themes(), "winter", "Lean Brass", None).unwrap();
    set(&data.themes(), "winter", "Brass", None).unwrap();
    let m = maps(&Themes::over(data.themes()), "winter");
    assert_eq!(resolve(&m, &shelf, "Brass").value, "Brass");
}

/// A rename whose new name a theme's swaps already have a line of is
/// refused there (that theme said), its file as it was: one line never
/// written over another.
#[test]
fn a_rename_onto_a_key_swapped_already_is_refused() {
    let dir = jodel_testkit::TempDir::new("swaps-rename-onto");
    let themes = dir.join("themes");
    set(&themes, "winter", "Old Bell", Some("Winter Chime")).unwrap();
    set(&themes, "winter", "New Bell", Some("Pop")).unwrap();
    let before = std::fs::read(themes.join("winter").join(FILE)).unwrap();
    assert_eq!(
        rename(&themes, "Old Bell", "New Bell"),
        Err(vec!["winter".to_owned()])
    );
    let after = std::fs::read(themes.join("winter").join(FILE)).unwrap();
    assert_eq!(before, after);
}
