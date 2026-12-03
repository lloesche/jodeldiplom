//! The Themes tab through the window, in iced's simulator: it opens from
//! the tabs and a theme is selected from its list; what an instrument is
//! swapped for is chosen from the instruments' list and set back, written
//! to the user's theme in the data folder and read again; while the
//! library is not written both are refused.

mod common;

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iced::widget::Id;
use iced::{window, Size};
use iced_test::simulator::Simulator;
use jodeldiplom::app::App;
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::themes_tab::{self, ThemesAction};
use jodeldiplom::core::{update, Action, Side, State};
use jodeldiplom::gui::themes::{self as tab, sounds};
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

/// The instrument `role` of the theme selected, as the catalog has it now.
fn role(state: &State, role: &str) -> Resolved {
    (themes_tab::roles(state).iter())
        .find(|r| r.key == role)
        .cloned()
        .unwrap()
}

/// The tab opens from its tab, beside the Synth tab; a theme clicked in
/// its list is selected (its roles shown with where they come from), the
/// game's own theme as it was.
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
    let chime = m.roles.iter().find(|r| r.role == "Chime").unwrap();
    assert_eq!((chime.from.as_str(), chime.resettable), ("own", false));
    let outline = m.to_string();
    assert!(outline.contains("> Winter"), "{outline}");
    // Its instruments are drawn, ▶ on each (the first's in view).
    let _ = gui.update(Message::Frame(Instant::now()));
    let k = 0;
    let first = themes_tab::roles(shown(&gui))[k].key.clone();
    let said = click(&mut gui, sounds::hear_id(k));
    assert!(
        matches!(
            &said[..],
            [Message::Act(Action::Themes(ThemesAction::Hear(h)))] if *h == first
        ),
        "{said:?}"
    );
}

/// A role's sound chosen from the sound library's list (opened by its
/// chip, floating over the section) is the theme's own mapping of the
/// user's once the library's store has written it and read it again; its
/// set-back takes the user's mapping away, the inherited one standing
/// again.
#[test]
fn a_role_s_sound_is_chosen_and_set_back_through_the_window() {
    use jodeldiplom::app::{AppOptions, Output};
    let _gpu = gpu();
    let dir = jodel_testkit::TempDir::new("themes-tab-map");
    let mut options = AppOptions::new(jodel_testkit::thread_dir("themes-tab-map"));
    options.output = Output::Null(jodel_output::SimClock::Realtime);
    options.devices = std::sync::Arc::new(|| Ok(Vec::new()));
    options.mic = std::sync::Arc::new(|_| Err("no microphone".into()));
    options.mics = std::sync::Arc::new(|| Ok(Vec::new()));
    options.gpu = None;
    options.data = Some(jodeldiplom::store::dirs::Data::in_parent(&dir));
    let mut state = themes_tab();
    update(
        &mut state,
        Action::Themes(ThemesAction::Theme("fall".into())),
    );
    let mut gui = window_with(App::new(options), state);
    // The first instrument, in view.
    let k = 0;
    let first = themes_tab::roles(shown(&gui))[k].key.clone();
    let before = role(shown(&gui), &first);
    click(&mut gui, sounds::sound_id(k));
    let at = shown(&gui).themes_tab.picking.expect("the list open");
    let choices: Vec<String> = (themes_tab::sound_choices(shown(&gui), &first).iter())
        .map(|e| e.name.clone())
        .collect();
    assert_eq!(
        choices[at], before.value,
        "the list opens on the sound it plays"
    );
    let winter = choices.iter().position(|n| n == "Winter Chime").unwrap();
    let _ = gui.update(Message::Frame(Instant::now()));
    // The entry brought into view, as the keys would, and clicked.
    click_shown(&mut gui, winter);
    assert_eq!(shown(&gui).themes_tab.picking, None, "the list closes");
    frames_until(&mut gui, "the mapping written and read again", |g| {
        role(shown(g), &first).value == "Winter Chime"
    });
    let now = role(shown(&gui), &first);
    assert_eq!(now.from, Mapped::Own(Source::User));
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, sounds::reset_id(k));
    frames_until(&mut gui, "the mapping taken away", |g| {
        role(shown(g), &first) == before
    });
}

/// The sound list's entry `k` brought into view (the keys on it, its
/// scrollable moved as the window's reveal moves it after a key), and
/// clicked there.
fn click_shown(gui: &mut Gui, k: usize) {
    use iced::advanced::widget::operation::Outcome;
    use iced::advanced::widget::Operation;
    let _ = gui.update(Message::Act(Action::Op(Op::Top)));
    for _ in 0..k {
        let _ = gui.update(Message::Act(Action::Op(Op::Down)));
    }
    assert_eq!(shown(gui).themes_tab.picking, Some(k));
    let _ = gui.update(Message::Frame(Instant::now()));
    let mut sim = simulator(gui);
    let mut reveal = gui.in_view().expect("the list's entry follows");
    sim.operate(&mut reveal);
    if let Outcome::Chain(mut next) = Operation::<()>::finish(&reveal) {
        sim.operate(next.as_mut());
    }
    sim.simulate([iced::Event::Window(window::Event::RedrawRequested(
        Instant::now(),
    ))]);
    sim.click(Id::from(sounds::pick_id(k))).unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    send(gui, messages);
}

/// While the sound library is not written this session, choosing a
/// role's sound and setting it back are refused up front, and said.
#[test]
fn a_mapping_is_refused_while_the_library_is_not_written() {
    use jodeldiplom::core::Effect;
    let mut state = themes_tab();
    state.library_read_only = true;
    update(
        &mut state,
        Action::Themes(ThemesAction::Theme("fall".into())),
    );
    let fx = update(
        &mut state,
        Action::Themes(ThemesAction::Map {
            role: "Chime".into(),
            sound: Some("Winter Chime".into()),
        }),
    );
    assert!(
        !fx.iter().any(|e| matches!(e, Effect::Library(_))),
        "{fx:?}"
    );
    let said = state
        .message
        .as_ref()
        .map(|m| m.text.as_str())
        .unwrap_or("");
    assert!(said.starts_with("Not swapped"), "{said}");
    state.library_read_only = false;
    let fx = update(
        &mut state,
        Action::Themes(ThemesAction::Map {
            role: "Chime".into(),
            sound: Some("Winter Chime".into()),
        }),
    );
    assert!(fx.iter().any(|e| matches!(e, Effect::Library(_))), "{fx:?}");
}
