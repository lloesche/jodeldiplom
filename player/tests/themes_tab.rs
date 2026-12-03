//! The Themes tab through the window, in iced's simulator: it opens from
//! the tabs and a theme is selected from its list; an event's jingle is
//! chosen from the jingles' list and set back, a swap added and deleted,
//! each written to the user's theme in the data folder and read again; ▶
//! plays a row; while the library is not written both are refused.

mod common;

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iced::widget::Id;
use iced::{window, Size};
use iced_test::simulator::Simulator;
use jodeldiplom::app::App;
use jodeldiplom::core::themes_tab::{self, Pick, Section, SwapRow, ThemesAction};
use jodeldiplom::core::{update, Action, Side, State};
use jodeldiplom::gui::themes::table::{self, Part};
use jodeldiplom::gui::themes::{self as tab, picker, swaps};
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::themes::table::{Mapped, Resolved};
use jodeldiplom::themes::Source;

const SIZE: Size = Size::new(1280.0, 800.0);

/// One headless renderer at a time (as the window's other tests).
fn gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// A window of [`SIZE`] round `app` showing `state`, a frame drawn.
fn window_with(app: App, state: State) -> Gui {
    let mut gui = Gui::headless(app);
    hear(&mut gui, iced::Event::Window(window::Event::Resized(SIZE)));
    hear(&mut gui, iced::Event::Window(window::Event::Rescaled(1.0)));
    gui.show(state);
    let _ = gui.update(Message::Frame(Instant::now()));
    gui
}

/// A window round a player of no data folder showing `state`.
fn window(state: State) -> Gui {
    window_with(common::window_player("themes-tab", None), state)
}

/// A window round a player of its own data folder (`name`'s) showing
/// `state`, whose library's writer writes there.
fn window_writing(name: &str, dir: &jodel_testkit::TempDir, state: State) -> Gui {
    use jodeldiplom::app::{AppOptions, Output};
    let mut options = AppOptions::new(jodel_testkit::thread_dir(name));
    options.output = Output::Null(jodel_output::SimClock::Realtime);
    options.devices = std::sync::Arc::new(|| Ok(Vec::new()));
    options.mic = std::sync::Arc::new(|_| Err("no microphone".into()));
    options.mics = std::sync::Arc::new(|| Ok(Vec::new()));
    options.gpu = None;
    options.data = Some(jodeldiplom::store::dirs::Data::in_parent(dir));
    window_with(App::new(options), state)
}

/// The Themes tab shown.
fn themes_tab() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Themes;
    state
}

fn hear(gui: &mut Gui, event: iced::Event) {
    let _ = gui.update(Message::Event(event, window::Id::unique()));
}

fn simulator(gui: &Gui) -> Simulator<'_, Message> {
    Simulator::with_size(jodeldiplom::gui::iced_settings(), SIZE, gui.view())
}

/// The messages a click on the widget `id` sends, taken by the window.
fn click(gui: &mut Gui, id: impl Into<Id>) -> Vec<Message> {
    let mut sim = simulator(gui);
    sim.click(id.into()).unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    send(gui, messages.clone());
    messages
}

fn send(gui: &mut Gui, messages: Vec<Message>) {
    for message in messages {
        let _ = gui.update(message);
    }
}

fn shown(gui: &Gui) -> &State {
    gui.state().unwrap()
}

/// Frames drawn until `done` (at most five seconds).
fn frames_until(gui: &mut Gui, what: &str, done: impl Fn(&Gui) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(gui) {
        assert!(Instant::now() < deadline, "{what}");
        let _ = gui.update(Message::Frame(Instant::now()));
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The event `event` of the theme selected, as the catalog has it now.
fn event(state: &State, event: &str) -> Resolved {
    (themes_tab::events(state).iter())
        .find(|r| r.key == event)
        .cloned()
        .unwrap()
}

/// The tab opens from its tab, beside the Synth tab, on its events; a
/// theme clicked in its list is selected (its events shown with where
/// they come from), the game's own theme as it was; an event's ▶ plays
/// its jingle.
#[test]
fn the_themes_tab_opens_and_selects_a_theme() {
    use jodeldiplom::view::themes::ThemesView;
    let _gpu = gpu();
    let mut gui = window(common::playing_state(120, 36));
    let mut sim = simulator(&gui);
    sim.click("Themes").unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    assert!(
        matches!(
            &messages[..],
            [Message::Act(Action::ShowSide(Side::Themes))]
        ),
        "{messages:?}"
    );
    send(&mut gui, messages);
    assert_eq!(shown(&gui).side, Side::Themes);
    let _ = gui.update(Message::Frame(Instant::now()));
    assert_eq!(themes_tab::name(shown(&gui)), "classic");
    click(&mut gui, tab::theme_id("winter"));
    let state = shown(&gui);
    assert_eq!(themes_tab::name(state), "winter");
    assert_eq!(state.theme().name, "classic", "the game's own as it was");
    let m = ThemesView::of(state);
    assert_eq!(m.base.as_deref(), Some("plain"));
    assert_eq!(m.section, Section::Events);
    let outline = m.to_string();
    assert!(outline.contains("> Winter"), "{outline}");
    // Its events are drawn, ▶ on each (the first's in view).
    let _ = gui.update(Message::Frame(Instant::now()));
    let first = themes_tab::events(shown(&gui))[0].key.clone();
    let said = click(&mut gui, table::id(Section::Events, Part::Hear, 0));
    assert!(
        matches!(
            &said[..],
            [Message::Act(Action::Themes(ThemesAction::Hear { key: h, .. }))] if *h == first
        ),
        "{said:?}"
    );
}

/// An event's jingle chosen from the jingles' list (opened by its chip,
/// floating over the table, searched as typed) is the theme's own line of
/// the user's once the library's store has written it and read it again;
/// its set-back takes the user's line away, the one beneath standing
/// again.
#[test]
fn an_event_s_jingle_is_chosen_and_set_back_through_the_window() {
    let _gpu = gpu();
    let dir = jodel_testkit::TempDir::new("themes-tab-event");
    let mut state = themes_tab();
    update(
        &mut state,
        Action::Themes(ThemesAction::Theme("fall".into())),
    );
    let mut gui = window_writing("themes-tab-event", &dir, state);
    let first = themes_tab::events(shown(&gui))[0].key.clone();
    let before = event(shown(&gui), &first);
    click(&mut gui, table::id(Section::Events, Part::Chip, 0));
    assert!(shown(&gui).themes_tab.picking.is_some(), "the list open");
    for c in "rung-x32".chars() {
        let _ = gui.update(Message::Act(Action::Type(c)));
    }
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, picker::pick_id(0));
    assert_eq!(shown(&gui).themes_tab.picking, None, "the list closes");
    frames_until(&mut gui, "the line written and read again", |g| {
        event(shown(g), &first).value == "rung-x32"
    });
    assert_eq!(event(shown(&gui), &first).from, Mapped::Own(Source::User));
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, table::id(Section::Events, Part::Reset, 0));
    frames_until(&mut gui, "the line taken away", |g| {
        event(shown(g), &first) == before
    });
}

/// A swap added from the add row (the instrument, then what for) is the
/// theme's own once written; its ▶ plays the pair; deleted, it is gone.
#[test]
fn a_swap_is_added_and_deleted_through_the_window() {
    let _gpu = gpu();
    let dir = jodel_testkit::TempDir::new("themes-tab-swap");
    let mut state = themes_tab();
    update(
        &mut state,
        Action::Themes(ThemesAction::Section(Section::Swaps)),
    );
    let mut gui = window_writing("themes-tab-swap", &dir, state);
    assert!(
        themes_tab::swaps(shown(&gui)).is_empty(),
        "classic swaps none"
    );
    click(&mut gui, swaps::ADD_BUTTON);
    assert_eq!(themes_tab::swap_row(shown(&gui)), SwapRow::Add);
    let open = shown(&gui)
        .themes_tab
        .picking
        .as_ref()
        .map(|p| p.pick.clone());
    assert_eq!(open, Some(Pick::From));
    for c in "chime".chars() {
        let _ = gui.update(Message::Act(Action::Type(c)));
    }
    let _ = gui.update(Message::Frame(Instant::now()));
    let found = themes_tab::pick::shown(shown(&gui));
    let k = found.iter().position(|c| c.name == "Chime").unwrap();
    click(&mut gui, picker::pick_id(k));
    let to = themes_tab::pick::shown(shown(&gui));
    let k = to.iter().position(|c| c.name == "Winter Chime").unwrap();
    let _ = gui.update(Message::Act(Action::Themes(ThemesAction::Choose(
        to[k].name.clone(),
    ))));
    frames_until(&mut gui, "the swap written and read again", |g| {
        !themes_tab::swaps(shown(g)).is_empty()
    });
    let _ = gui.update(Message::Frame(Instant::now()));
    let said = click(&mut gui, table::id(Section::Swaps, Part::Hear, 0));
    assert!(
        matches!(
            &said[..],
            [Message::Act(Action::Themes(ThemesAction::Hear { key: h, .. }))] if h == "Chime"
        ),
        "{said:?}"
    );
    click(&mut gui, table::id(Section::Swaps, Part::Reset, 0));
    frames_until(&mut gui, "the swap deleted", |g| {
        themes_tab::swaps(shown(g)).is_empty()
    });
}

/// While the library is not written this session, choosing an event's
/// jingle or a swap and setting them back are refused up front, and said.
#[test]
fn a_mapping_is_refused_while_the_library_is_not_written() {
    use jodeldiplom::core::Effect;
    let mut state = themes_tab();
    state.library_read_only = true;
    let swap = || {
        Action::Themes(ThemesAction::Set {
            section: Section::Swaps,
            key: "Chime".into(),
            to: Some("Winter Chime".into()),
        })
    };
    let fx = update(&mut state, swap());
    assert!(
        !fx.iter().any(|e| matches!(e, Effect::Library(_))),
        "{fx:?}"
    );
    let said = (state.message.as_ref()).map_or("", |m| m.text.as_str());
    assert!(said.starts_with("Not swapped"), "{said}");
    state.library_read_only = false;
    let fx = update(&mut state, swap());
    assert!(fx.iter().any(|e| matches!(e, Effect::Library(_))), "{fx:?}");
}
