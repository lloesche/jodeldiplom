use super::*;
use crate::core::keymap::{contexts, lookup, Context, Key as K, KeyCode, Meaning};
use crate::core::test_disk::Disk;
use crate::core::{update, Action};
use crate::view::themes::ThemesView;

fn tab() -> State {
    let mut state = State::new("/music".into(), crate::config::Config::default());
    state.side = Side::Themes;
    state
}

fn themes(state: &mut State, a: ThemesAction) -> Vec<Effect> {
    update(state, Action::Themes(a))
}

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

/// `text` typed, a character at a time.
fn type_in(state: &mut State, text: &str) {
    for c in text.chars() {
        update(state, Action::Type(c));
    }
}

/// The library's jobs among `fx`.
fn jobs(fx: &[Effect]) -> Vec<LibraryJob> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Library(job) => Some((**job).clone()),
            _ => None,
        })
        .collect()
}

/// The swap of `instrument` in effect in the theme selected.
fn swap(state: &State, instrument: &str) -> Option<Resolved> {
    (swaps(state).into_iter())
        .find(|r| r.key == instrument)
        .cloned()
}

/// The theme in force at the start is selected, and pinned once clicked;
/// `[` `]` step through the catalog, the event selected kept by its name;
/// a theme taken away by a reload is the one in force again.
#[test]
fn the_theme_in_force_is_selected_until_one_is_chosen() {
    let mut state = tab();
    assert_eq!(name(&state), "classic");
    themes(&mut state, ThemesAction::Theme("winter".into()));
    assert_eq!(name(&state), "winter");
    themes(&mut state, ThemesAction::Select(Row::Event("zap".into())));
    op(&mut state, Op::ThemeStep(-1));
    let names: Vec<&str> = (state.catalog.themes.iter())
        .map(|t| t.name.as_str())
        .collect();
    let winter = names.iter().position(|n| *n == "winter").unwrap();
    assert_eq!(name(&state), names[winter - 1]);
    assert_eq!(event(&state).unwrap().key, "zap");
    themes(&mut state, ThemesAction::Theme("gone".into()));
    assert_eq!(name(&state), "classic");
}

/// An event's jingle is chosen from the jingles' list (opened on the one
/// it plays, searched as it is typed), written as the theme's own line,
/// and set back; the one it plays already asks nothing, one inherited
/// chosen is pinned as the theme's own; what plays it is said where it
/// comes from.
#[test]
fn an_event_s_jingle_is_chosen_searched_and_set_back() {
    let mut disk = Disk::new("themes-events");
    let mut state = disk.state(Side::Themes);
    themes(&mut state, ThemesAction::Theme("fall".into()));
    themes(&mut state, ThemesAction::Select(Row::Event("zap".into())));
    let zap = event(&state).unwrap().clone();
    assert_eq!((zap.value.as_str(), &zap.from), ("zap", &Mapped::Default));
    op(&mut state, Op::Open);
    let open = state.themes_tab.picking.clone().expect("the list open");
    assert_eq!(open.pick, Pick::Jingle("zap".into()));
    assert_eq!(
        pick::shown(&state)[open.list.cursor].name,
        "zap",
        "on its jingle"
    );
    assert_eq!(contexts(&state), [Context::ThemePick]);
    type_in(&mut state, "RUNG-X32");
    let found: Vec<String> = pick::shown(&state).into_iter().map(|c| c.name).collect();
    assert_eq!(found, ["rung-x32"], "case aside");
    let fx = op(&mut state, Op::Open);
    let want = |jingle: Option<&str>| LibraryJob::Event {
        theme: "fall".into(),
        event: "zap".into(),
        jingle: jingle.map(str::to_owned),
    };
    assert_eq!(jobs(&fx), [want(Some("rung-x32"))]);
    assert_eq!(state.themes_tab.picking, None);
    disk.run(&mut state, fx);
    let now = event(&state).unwrap();
    assert_eq!(
        (now.value.as_str(), &now.from),
        ("rung-x32", &Mapped::Own(Source::User))
    );
    let m = ThemesView::of(&state);
    let row = (m.events.iter().flat_map(|g| &g.rows))
        .find(|r| r.event == "zap")
        .unwrap();
    assert_eq!((row.from.as_str(), row.resettable), ("own, yours", true));
    let fx = op(&mut state, Op::ThemesReset);
    assert_eq!(jobs(&fx), [want(None)]);
    disk.run(&mut state, fx);
    assert_eq!(event(&state).unwrap(), &zap);
    // Nothing of the user's to set back, the jingle it plays already:
    // nothing asked.
    assert!(op(&mut state, Op::ThemesReset).is_empty());
    let same = ThemesAction::Set {
        section: Section::Events,
        key: "zap".into(),
        to: Some("zap".into()),
    };
    assert!(themes(&mut state, same).is_empty());
    // Classic's points inherit Plain's line: chosen as they are, pinned.
    themes(&mut state, ThemesAction::Theme("classic".into()));
    let points = line(&state, Section::Events, "points-good")
        .unwrap()
        .clone();
    assert_eq!(
        points.from,
        Mapped::Base {
            theme: "plain".into(),
            source: Source::BuiltIn
        }
    );
    let pin = ThemesAction::Set {
        section: Section::Events,
        key: "points-good".into(),
        to: Some(points.value.clone()),
    };
    assert_eq!(jobs(&themes(&mut state, pin)).len(), 1);
}

/// A swap is added from the add row: the instrument from those the game
/// plays that the theme does not swap, then what for from those of its
/// kind; heard, the instrument and then its swap; deleted (nothing
/// beneath it), it is gone. A built-in swap is pinned or set back over
/// the user's line, which sets it back.
#[test]
fn a_swap_is_added_heard_and_deleted() {
    let mut disk = Disk::new("themes-swaps");
    let mut state = disk.state(Side::Themes);
    op(&mut state, Op::ThemesSection);
    assert_eq!(state.themes_tab.section, Section::Swaps);
    assert!(swaps(&state).is_empty(), "classic swaps none");
    assert_eq!(swap_row(&state), SwapRow::Add);
    op(&mut state, Op::Open);
    let from = pick::shown(&state);
    assert!(from.iter().any(|c| c.name == "Chime"));
    assert!(from.iter().any(|c| c.name == "Brass"));
    themes(&mut state, ThemesAction::Choose("Chime".into()));
    let open = state
        .themes_tab
        .picking
        .clone()
        .expect("what it is swapped for");
    assert_eq!(open.pick, Pick::To("Chime".into()));
    let to = pick::shown(&state);
    assert_eq!(to[open.list.cursor].name, "Chime", "on itself");
    assert!(to.iter().any(|c| c.name == "Brass"), "any instrument");
    // Itself chosen: nothing to swap.
    assert!(themes(&mut state, ThemesAction::Choose("Chime".into())).is_empty());
    op(&mut state, Op::Bottom);
    op(&mut state, Op::Open);
    themes(&mut state, ThemesAction::Choose("Chime".into()));
    let fx = themes(&mut state, ThemesAction::Choose("Winter Chime".into()));
    let want = |to: Option<&str>| LibraryJob::Swap {
        theme: "classic".into(),
        instrument: "Chime".into(),
        to: to.map(str::to_owned),
    };
    assert_eq!(jobs(&fx), [want(Some("Winter Chime"))]);
    disk.run(&mut state, fx);
    let chime = swap(&state, "Chime").expect("in effect");
    assert_eq!(chime.from, Mapped::Own(Source::User));
    assert_eq!(swap_row(&state), SwapRow::Swap("Chime".into()));
    assert!(nothing_beneath(&state, &chime));
    let m = ThemesView::of(&state);
    assert_eq!(m.swaps[0].reset, Some("Delete"));
    let fx = op(&mut state, Op::ThemesHear);
    assert_eq!(
        fx,
        [Effect::Bench(Bench::Compare {
            first: Struck::Instrument("Chime".into()),
            then: Struck::Instrument("Winter Chime".into()),
            note: HEAR_NOTE,
        })]
    );
    let fx = op(&mut state, Op::ThemesReset);
    assert_eq!(jobs(&fx), [want(None)]);
    disk.run(&mut state, fx);
    assert!(swaps(&state).is_empty());
    assert_eq!(swap_row(&state), SwapRow::Add, "the row gone: the first");
    // Winter's own chime: built in, nothing to set back; the user's line
    // over it set back, the built-in one again.
    themes(&mut state, ThemesAction::Theme("winter".into()));
    let built = swap(&state, "Chime").unwrap();
    assert_eq!(built.from, Mapped::Own(Source::BuiltIn));
    assert_eq!(ThemesView::of(&state).swaps[0].reset, None);
    let bell = ThemesAction::Set {
        section: Section::Swaps,
        key: "Chime".into(),
        to: Some("Bell".into()),
    };
    let fx = themes(&mut state, bell);
    disk.run(&mut state, fx);
    let mine = swap(&state, "Chime").unwrap();
    assert!(!nothing_beneath(&state, &mine));
    let row = (ThemesView::of(&state).swaps.into_iter())
        .find(|r| r.instrument == "Chime")
        .unwrap();
    assert_eq!(row.reset, Some("Set back"));
    let fx = themes(
        &mut state,
        ThemesAction::Set {
            section: Section::Swaps,
            key: "Chime".into(),
            to: None,
        },
    );
    disk.run(&mut state, fx);
    assert_eq!(swap(&state, "Chime").unwrap(), built);
}

/// An event's ▶ plays its jingle as the theme plays it, from its start, in
/// the song's key and tempo; a silent one says so and plays nothing; a
/// swap of an instrument for itself is heard once.
#[test]
fn an_event_is_heard_as_the_theme_plays_its_jingle() {
    let mut state = tab();
    let fx = themes(
        &mut state,
        ThemesAction::Hear {
            section: Section::Events,
            key: "points-good".into(),
        },
    );
    assert_eq!(
        fx,
        [Effect::Hear(Hear {
            jingle: "chime-good".into(),
            theme: "classic".into(),
            filter: Filter::ALL,
            transpose: 0,
            key: heard_key(&state).0,
            bpm: crate::core::karaoke::song_tempo(&state),
        })]
    );
    assert_eq!(event(&state).unwrap().key, "points-good", "selected");
    let silent = (events(&state).iter())
        .find(|r| !r.found)
        .unwrap()
        .key
        .clone();
    state.message = None;
    let fx = themes(
        &mut state,
        ThemesAction::Hear {
            section: Section::Events,
            key: silent.clone(),
        },
    );
    assert!(fx.is_empty(), "{fx:?}");
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.contains("silent"), "{said}");
    let row = (ThemesView::of(&state).events.into_iter())
        .flat_map(|g| g.rows)
        .find(|r| r.event == silent)
        .unwrap();
    assert_eq!(row.jingle, None);
}

/// While the library is not written this session, a list does not open
/// and nothing is mapped or swapped, each said; nothing asks the store.
#[test]
fn nothing_is_written_while_the_library_is_not() {
    let mut state = tab();
    state.library_read_only = true;
    op(&mut state, Op::Open);
    assert_eq!(state.themes_tab.picking, None, "refused at opening");
    let said = state.message.as_ref().unwrap().text.clone();
    assert!(said.starts_with("Not mapped"), "{said}");
    let fx = themes(
        &mut state,
        ThemesAction::Set {
            section: Section::Swaps,
            key: "Chime".into(),
            to: Some("Winter Chime".into()),
        },
    );
    assert!(jobs(&fx).is_empty(), "{fx:?}");
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.starts_with("Not swapped"), "{said}");
    let fx = themes(
        &mut state,
        ThemesAction::Set {
            section: Section::Events,
            key: "zap".into(),
            to: Some("rung-x32".into()),
        },
    );
    assert!(jobs(&fx).is_empty(), "{fx:?}");
}

/// The keys follow the table shown (its context before the tab's), the
/// rows stepped with the arrows; a list takes every key while open (`h`
/// types into its search, `esc` clears it, then closes it), and goes
/// with the tab or the table.
#[test]
fn the_keys_follow_the_table_and_the_list_takes_them() {
    let mut state = tab();
    let meaning = |state: &State, key: K| lookup(state, key);
    assert_eq!(
        contexts(&state)[..2],
        [Context::ThemeEvents, Context::Themes]
    );
    assert_eq!(
        meaning(&state, K::ch('h')),
        Some(Meaning::Op(Op::ThemesHear))
    );
    op(&mut state, Op::Bottom);
    assert_eq!(event_place(&state), Some(events(&state).len() - 1));
    op(&mut state, Op::Top);
    op(&mut state, Op::Down);
    assert_eq!(event_place(&state), Some(1));
    op(&mut state, Op::PageDown);
    assert_eq!(event_place(&state), Some(1 + PAGE));
    op(&mut state, Op::Open);
    assert_eq!(meaning(&state, K::ch('h')), Some(Meaning::Type('h')));
    type_in(&mut state, "rung-x");
    let rungs: Vec<String> = pick::shown(&state).into_iter().map(|c| c.name).collect();
    let read = ["rung-x2", "rung-x4", "rung-x8", "rung-x16", "rung-x32"];
    assert_eq!(rungs, read, "in the order they are read");
    op(&mut state, Op::Back);
    type_in(&mut state, "zz-no-such");
    assert!(pick::shown(&state).is_empty());
    let esc = K::plain(KeyCode::Esc);
    assert_eq!(meaning(&state, esc), Some(Meaning::Op(Op::Back)));
    op(&mut state, Op::Back);
    assert_eq!(state.themes_tab.picking.as_ref().unwrap().list.search, "");
    op(&mut state, Op::Back);
    assert_eq!(state.themes_tab.picking, None);
    // The swaps: their own context; the list goes with the table.
    op(&mut state, Op::Open);
    themes(&mut state, ThemesAction::Section(Section::Swaps));
    assert_eq!(state.themes_tab.picking, None);
    assert_eq!(
        contexts(&state)[..2],
        [Context::ThemeSwaps, Context::Themes]
    );
    op(&mut state, Op::Open);
    assert_eq!(state.themes_tab.picking.as_ref().unwrap().pick, Pick::From);
    update(&mut state, Action::ShowSide(Side::Browser));
    assert_eq!(state.themes_tab.picking, None, "gone with the tab");
}
