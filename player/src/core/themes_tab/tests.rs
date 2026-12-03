use super::*;
use crate::core::update;
use crate::core::Action;

fn tab() -> State {
    let mut state = State::new("/music".into(), crate::config::Config::default());
    state.side = Side::Themes;
    state
}

fn themes(state: &mut State, a: ThemesAction) -> Vec<Effect> {
    update(state, Action::Themes(a))
}

/// The theme in force at the start is selected, and pinned once clicked;
/// `[` `]` step through the catalog; a theme taken away by a reload is
/// the one in force again, its sequencer anew.
#[test]
fn the_theme_in_force_is_selected_until_one_is_chosen() {
    let mut state = tab();
    assert_eq!(name(&state), "classic");
    themes(&mut state, ThemesAction::Theme("winter".into()));
    assert_eq!(name(&state), "winter");
    assert_eq!(state.themes_tab.seq.theme, "winter");
    assert_eq!(game_theme(&state).map(|t| t.name), Some("winter"));
    update(&mut state, Action::Op(Op::ThemeStep(-1)));
    let names: Vec<&str> = (state.catalog.themes.iter())
        .map(|t| t.name.as_str())
        .collect();
    let winter = names.iter().position(|n| *n == "winter").unwrap();
    assert_eq!(name(&state), names[winter - 1]);
    themes(&mut state, ThemesAction::Theme("plain".into()));
    assert_eq!(game_theme(&state), None);
    // A theme not there (a reload took it away): the one in force.
    state.themes_tab.seq.moment = 3;
    themes(&mut state, ThemesAction::Theme("gone".into()));
    assert_eq!(name(&state), "classic");
    assert_eq!(
        (
            state.themes_tab.seq.theme.as_str(),
            state.themes_tab.seq.moment
        ),
        ("classic", 0)
    );
}

/// A role's sound chosen from its list (the sounds of its kind) is
/// written as the theme's mapping; the sound it plays already, chosen,
/// pins it as the theme's own; nothing of the user's to set back asks
/// nothing; while the library is not written the list does not open.
#[test]
fn a_role_s_sound_is_chosen_from_its_list_and_set_back() {
    let mut state = tab();
    themes(&mut state, ThemesAction::Theme("fall".into()));
    themes(&mut state, ThemesAction::Sounds("Chime".into()));
    let at = state.themes_tab.picking.expect("the list open");
    let choices = sound_choices(&state, "Chime");
    assert!(choices.iter().all(|e| e.kind == Kind::Patch));
    assert_eq!(choices[at].name, role(&state).unwrap().sound);
    let winter = (choices.iter())
        .position(|e| e.name == "Winter Chime")
        .unwrap();
    state.themes_tab.picking = Some(winter);
    let fx = update(&mut state, Action::Op(Op::Open));
    let want = |sound: &str| LibraryJob::Map {
        theme: "fall".into(),
        role: "Chime".into(),
        sound: Some(sound.into()),
    };
    assert_eq!(fx, [Effect::Library(want("Winter Chime"))]);
    assert_eq!(state.themes_tab.picking, None);
    // Zap plays the default: chosen as it is, it is pinned.
    let zap = role_named(&state, "Zap").unwrap().clone();
    assert_eq!(zap.from, Mapped::Default);
    let fx = themes(
        &mut state,
        ThemesAction::Map {
            role: "Zap".into(),
            sound: Some(zap.sound.clone()),
        },
    );
    assert_eq!(
        fx,
        [Effect::Library(LibraryJob::Map {
            theme: "fall".into(),
            role: "Zap".into(),
            sound: Some(zap.sound),
        })]
    );
    // Nothing of the user's to set back: nothing asked.
    let fx = update(&mut state, Action::Op(Op::ThemesReset));
    assert!(fx.is_empty(), "{fx:?}");
    let brass = sound_choices(&state, "Brass");
    assert!(brass.iter().all(|e| e.kind == Kind::Layered) && !brass.is_empty());
    state.sounds_read_only = true;
    themes(&mut state, ThemesAction::Sounds("Chime".into()));
    assert_eq!(state.themes_tab.picking, None, "refused at opening");
    assert!(state.message.is_some());
    // Not in the moments.
    state.sounds_read_only = false;
    themes(&mut state, ThemesAction::Section(Section::Moments));
    themes(&mut state, ThemesAction::Sounds("Chime".into()));
    assert_eq!(state.themes_tab.picking, None);
}

/// A role's sound is heard itself, in any theme: an atom's patch as the
/// book has it, a layered sound's layers each as the theme plays them.
#[test]
fn a_role_is_heard_as_its_sound() {
    let mut state = tab();
    themes(&mut state, ThemesAction::Theme("winter".into()));
    let fx = themes(&mut state, ThemesAction::Hear("Chime".into()));
    let chime = state.patches.patch("Winter Chime").unwrap();
    assert_eq!(
        fx,
        [Effect::Hear(Hear::Sound {
            patches: vec![chime],
        })]
    );
    assert_eq!(state.themes_tab.role, "Chime");
    let fx = themes(&mut state, ThemesAction::Hear("Brass".into()));
    let [Effect::Hear(Hear::Sound { patches, .. })] = &fx[..] else {
        panic!("{fx:?}");
    };
    assert_eq!(patches.len(), 2);
    // A layered sound with a layer that is no atom's: nothing, as the game.
    let mut layers = (*state.catalog.layers).clone();
    layers.insert("Odd".into(), vec!["BrassPd".into(), "Winter Chime".into()]);
    state.catalog.layers = std::sync::Arc::new(layers);
    assert!(sound_patches(&state, "Odd").is_empty());
    assert_eq!(sound_patches(&state, "Brass").len(), 2);
    // Plain, which the game does not play: heard all the same.
    themes(&mut state, ThemesAction::Theme("plain".into()));
    let fx = themes(&mut state, ThemesAction::Hear("Pop".into()));
    assert!(
        matches!(&fx[..], [Effect::Hear(Hear::Sound { .. })]),
        "{fx:?}"
    );
}

/// The sound list goes with the tab, and its keys are its own while
/// it is open; the role is kept by its name across themes.
#[test]
fn the_sound_list_takes_the_keys_and_goes_with_the_tab() {
    use crate::core::keymap::{contexts, Context};
    let mut state = tab();
    update(&mut state, Action::Op(Op::Bottom));
    let last = roles(&state).last().unwrap().role.clone();
    assert_eq!(
        (state.themes_tab.role.clone(), role_place(&state)),
        (last, Some(roles(&state).len() - 1))
    );
    update(&mut state, Action::Op(Op::Top));
    assert_eq!(role_place(&state), Some(0));
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(state.themes_tab.role, "PopBody");
    update(&mut state, Action::Op(Op::Open));
    assert_eq!(contexts(&state)[0], Context::ChoiceList);
    let at = state.themes_tab.picking.unwrap();
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(state.themes_tab.picking, Some(at + 1));
    update(&mut state, Action::Op(Op::Back));
    assert_eq!(state.themes_tab.picking, None);
    assert_eq!(
        contexts(&state)[..2],
        [Context::ThemeSounds, Context::Themes]
    );
    update(&mut state, Action::Op(Op::Open));
    update(&mut state, Action::ShowSide(Side::Browser));
    assert_eq!(state.themes_tab.picking, None);
    themes(&mut state, ThemesAction::Theme("fall".into()));
    assert_eq!(state.themes_tab.role, "PopBody");
}

/// While the sequencer has the keys, `]` and `m` leave the theme, the
/// section and the editor as they are.
#[test]
fn the_theme_keys_never_wipe_the_editor() {
    let mut state = tab();
    update(&mut state, Action::Op(Op::ThemesSection));
    update(&mut state, Action::Op(Op::Down));
    update(&mut state, Action::Op(Op::Open));
    assert!(sequencer::has_keys(&state));
    update(
        &mut state,
        Action::Op(Op::Seq(crate::moment::cursor::Press::Right)),
    );
    let before = state.themes_tab.clone();
    update(&mut state, Action::Op(Op::ThemeStep(1)));
    update(&mut state, Action::Op(Op::ThemesSection));
    assert_eq!(state.themes_tab, before);
    update(&mut state, Action::Op(Op::Back));
    update(&mut state, Action::Op(Op::ThemeStep(1)));
    assert_ne!(name(&state), "classic");
    assert_eq!(state.themes_tab.seq.moment, 0, "anew for the next theme");
}
