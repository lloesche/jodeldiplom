//! The Themes tab through the window, in iced's simulator: it opens from
//! the tabs and a theme is selected from its list; a role's sound is
//! chosen from the sound library's list and set back, written to the
//! user's theme in the data folder and read again; while the library is
//! not written both are refused; and the moments' sequencer (moved here
//! from the Synth tab) is reached, edits, plays and keeps a moment, its
//! keys its own while it has them.

mod common;

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iced::mouse;
use iced::widget::Id;
use iced::{window, Point, Size};
use iced_test::simulator::Simulator;
use jodeldiplom::app::App;
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::sequencer::{self, SeqAction};
use jodeldiplom::core::themes_tab::{self, Section, ThemesAction};
use jodeldiplom::core::{update, Action, Side, State};
use jodeldiplom::gui::themes::{self as tab, seq, sounds};
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::themes::roles::Mapped;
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

/// Where the widget `id` is.
fn bounds(gui: &Gui, id: impl Into<Id>) -> iced::Rectangle {
    simulator(gui).find(id.into()).unwrap().bounds()
}

/// The messages a click on the widget `id` sends, taken by the window.
fn click(gui: &mut Gui, id: impl Into<Id>) -> Vec<Message> {
    let mut sim = simulator(gui);
    sim.click(id.into()).unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    send(gui, messages.clone());
    messages
}

/// The messages a press at `at` sends, taken by the window.
fn press_at(gui: &mut Gui, at: Point) -> Vec<Message> {
    let mut sim = simulator(gui);
    sim.point_at(at);
    sim.simulate([iced::Event::Mouse(mouse::Event::ButtonPressed(
        mouse::Button::Left,
    ))]);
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

/// The commands the effects input took.
fn taken(gui: &Gui) -> u64 {
    gui.app().and_then(App::effects).map_or(0, |v| v.commands)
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

/// The role `role` of the theme selected, as the catalog has it now.
fn role(state: &State, role: &str) -> jodeldiplom::themes::roles::RoleSound {
    (themes_tab::roles(state).iter())
        .find(|r| r.role == role)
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
    // Its roles are drawn, ▶ on each (the first's in view).
    let _ = gui.update(Message::Frame(Instant::now()));
    let k = 0;
    let said = click(&mut gui, sounds::hear_id(k));
    assert!(
        matches!(
            &said[..],
            [Message::Act(Action::Themes(ThemesAction::Hear(h)))] if h == "Pop"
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
    // The first role, in view: the word's pop.
    let before = role(shown(&gui), "Pop");
    let k = (themes_tab::roles(shown(&gui)).iter())
        .position(|r| r.role == "Pop")
        .unwrap();
    click(&mut gui, sounds::sound_id(k));
    let at = shown(&gui).themes_tab.picking.expect("the list open");
    let choices: Vec<String> = (themes_tab::sound_choices(shown(&gui), "Pop").iter())
        .map(|e| e.name.clone())
        .collect();
    assert_eq!(
        choices[at], before.sound,
        "the list opens on the sound it plays"
    );
    let winter = choices.iter().position(|n| n == "Winter Chime").unwrap();
    let _ = gui.update(Message::Frame(Instant::now()));
    // The entry brought into view, as the keys would, and clicked.
    click_shown(&mut gui, winter);
    assert_eq!(shown(&gui).themes_tab.picking, None, "the list closes");
    frames_until(&mut gui, "the mapping written and read again", |g| {
        role(shown(g), "Pop").sound == "Winter Chime"
    });
    let now = role(shown(&gui), "Pop");
    assert_eq!(now.from, Mapped::Own(Source::User));
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, sounds::reset_id(k));
    frames_until(&mut gui, "the mapping taken away", |g| {
        role(shown(g), "Pop") == before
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
    state.sounds_read_only = true;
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
    assert!(said.starts_with("Not mapped"), "{said}");
    state.sounds_read_only = false;
    let fx = update(
        &mut state,
        Action::Themes(ThemesAction::Map {
            role: "Chime".into(),
            sound: Some("Winter Chime".into()),
        }),
    );
    assert!(fx.iter().any(|e| matches!(e, Effect::Library(_))), "{fx:?}");
}

/// The moments shown: the sequencer beside them. A moment chosen in the
/// list; a press on a step of a track's row adds a note at its pitch,
/// opens its roll, and gives the sequencer the keys; Play hears the draft
/// (the effects input takes its notes); Keep makes it what the game plays
/// (the book in force has it), As built forgets it.
#[test]
fn the_sequencer_edits_plays_and_keeps_a_moment() {
    use jodeldiplom::core::moment_book::Status;
    use jodeldiplom::gui::widgets::sequencer::steps::Lanes;
    use jodeldiplom::gui::widgets::sequencer::View;
    let _gpu = gpu();
    let mut gui = window(themes_tab());
    frames_until(&mut gui, "the effects' synth live", |g| {
        g.app().and_then(App::effects).is_some_and(|v| v.live > 0)
    });
    click(&mut gui, tab::section_id(Section::Moments));
    assert_eq!(shown(&gui).themes_tab.section, Section::Moments);
    let theme = shown(&gui).theme();
    let stinger = (shown(&gui).moments.names(theme))
        .position(|n| n == "stinger")
        .unwrap();
    // A moment chosen from the list (one in view), then the stinger (the
    // list's own scrolling aside).
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, seq::moment_id(1));
    assert_eq!(shown(&gui).themes_tab.seq.moment, 1);
    send(
        &mut gui,
        vec![Message::Act(Action::Themes(ThemesAction::Seq(
            SeqAction::Moment(stinger),
        )))],
    );
    assert_eq!(shown(&gui).themes_tab.seq.moment, stinger);
    let m = sequencer::moment(shown(&gui)).unwrap().clone();
    let before = m.tracks()[2].grid().unwrap().notes.len();
    // The hit's row (in view), a beat after its note.
    let _ = gui.update(Message::Frame(Instant::now()));
    let b = bounds(&gui, seq::OVERVIEW);
    let canvas = iced::Rectangle {
        width: b.width - jodeldiplom::gui::look::space::M,
        ..b
    };
    let lanes = Lanes::window(canvas, &View::new(&jodeldiplom::theme::CLASSIC, &m));
    let pressed = press_at(&mut gui, lanes.cell(2, 960).center());
    assert!(
        matches!(
            &pressed[..],
            [Message::Act(Action::Themes(ThemesAction::Seq(
                SeqAction::Press { .. }
            )))]
        ),
        "{pressed:?}"
    );
    let state = shown(&gui);
    let edited = sequencer::moment(state).unwrap();
    assert_eq!(edited.tracks()[2].grid().unwrap().notes.len(), before + 1);
    assert_eq!(state.moments.status(theme, stinger), Status::Edited);
    assert_eq!(
        (state.themes_tab.seq.track, state.themes_tab.seq.keys),
        (Some(2), true)
    );
    // Played as edited.
    let _ = gui.update(Message::Frame(Instant::now()));
    let heard = taken(&gui);
    click(&mut gui, seq::PLAY);
    frames_until(&mut gui, "its notes taken", |g| taken(g) > heard + 5);
    // Kept: the game's book has it; as built again.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, seq::KEEP);
    let state = shown(&gui);
    assert_eq!(state.moments.status(theme, stinger), Status::Kept);
    let kept = state.moments.book(theme).named("stinger").unwrap();
    assert_eq!(kept.tracks()[2].grid().unwrap().notes.len(), before + 1);
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, seq::REVERT);
    let state = shown(&gui);
    assert_eq!(state.moments.status(theme, stinger), Status::AsBuilt);
    assert_eq!(state.moments.book(theme).named("stinger"), Some(&m));
}

/// The keys are the sequencer's while it has them (its context first):
/// the arrows move its cursor, `enter` adds a note there, `+` makes it
/// longer, shift with `↑` a degree up, `esc` gives them back; then `↑`
/// `↓` step the moments. `m` switches the sections, and in the sounds the
/// keys step the roles; the moments of a theme the game does not play
/// are not there.
#[test]
fn the_sequencer_s_keys_are_its_own_while_it_has_them() {
    use jodeldiplom::core::keymap::{contexts, lookup, Context, Key as K, KeyCode, Meaning};
    use jodeldiplom::moment::cursor::Press;
    use jodeldiplom::moment::edit::Row;
    use jodeldiplom::moment::Len;
    let mut state = themes_tab();
    let op = |state: &State, key: K| match lookup(state, key) {
        Some(Meaning::Op(op)) => op,
        other => panic!("{other:?}"),
    };
    assert_eq!(op(&state, K::ch('m')), Op::ThemesSection);
    update(&mut state, Action::Op(Op::ThemesSection));
    assert_eq!(state.themes_tab.section, Section::Moments);
    let seq = |a| Action::Themes(ThemesAction::Seq(a));
    let zap = state
        .moments
        .names(state.theme())
        .position(|n| n == "zap")
        .unwrap();
    update(&mut state, seq(SeqAction::Moment(zap)));
    assert_eq!(contexts(&state)[0], Context::Themes);
    assert_eq!(op(&state, K::plain(KeyCode::Enter)), Op::Open);
    update(&mut state, Action::Op(Op::Open));
    assert_eq!(contexts(&state)[..2], [Context::Sequencer, Context::Themes]);
    assert_eq!(op(&state, K::ch('-')), Op::Seq(Press::Shorter));
    assert_eq!(op(&state, K::shift(KeyCode::Up)), Op::Seq(Press::Raise));
    assert_eq!(op(&state, K::ch('h')), Op::SeqPlay);
    // The zap's first track: a step on, a note added there, longer.
    let notes = |s: &State| {
        sequencer::moment(s).unwrap().tracks()[0]
            .grid()
            .unwrap()
            .notes
            .clone()
    };
    let before = notes(&state).len();
    update(&mut state, Action::Op(Op::Seq(Press::Right)));
    assert_eq!(state.themes_tab.seq.cursor.tick, 240);
    update(&mut state, Action::Op(Op::Seq(Press::Enter)));
    let after = notes(&state);
    assert_eq!(after.len(), before + 1);
    let longer = op(&state, K::ch('+'));
    update(&mut state, Action::Op(longer));
    let added = notes(&state).into_iter().find(|n| n.step == 240).unwrap();
    assert_eq!(added.len, Some(Len::Ticks(240)));
    assert!(matches!(
        state.themes_tab.seq.cursor.row,
        Row::Degree(_) | Row::Drum
    ));
    update(&mut state, Action::Op(Op::Back));
    assert_eq!(contexts(&state)[0], Context::Themes);
    update(&mut state, Action::Op(Op::Up));
    assert_eq!(state.themes_tab.seq.moment, zap - 1);
    // Back to the sounds: the keys step the roles.
    update(&mut state, Action::Op(Op::ThemesSection));
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(state.themes_tab.role, "PopBody");
    // Plain: no moments of its own here.
    update(
        &mut state,
        Action::Themes(ThemesAction::Theme("plain".into())),
    );
    update(&mut state, Action::Op(Op::ThemesSection));
    assert!(sequencer::moment(&state).is_none());
    assert!(jodeldiplom::view::themes::ThemesView::of(&state)
        .seq
        .is_none());
}

/// Whether the widget `id` shows whole in `sim` (none of it scrolled or
/// cut away).
fn whole(sim: &mut Simulator<'_, Message>, id: impl Into<Id>) -> bool {
    let w = sim.find(id.into()).unwrap();
    let b = w.bounds();
    let inside =
        b.x >= 0.0 && b.y >= 0.0 && b.x + b.width <= SIZE.width && b.y + b.height <= SIZE.height;
    inside
        && w.visible_bounds()
            .is_some_and(|v| (v.height - b.height).abs() < 0.5 && (v.width - b.width).abs() < 0.5)
}

/// A track chosen by a press on its name in the overview (low in it,
/// in view while none is chosen): the overview gets compact, and what
/// the window runs then keeps the chosen row in view.
#[test]
fn choosing_a_track_by_pointer_keeps_its_row_in_view() {
    use iced::advanced::widget::operation::Outcome;
    use iced::advanced::widget::Operation;
    use jodeldiplom::gui::widgets::sequencer::steps::Lanes;
    use jodeldiplom::gui::widgets::sequencer::View;
    let _gpu = gpu();
    let mut gui = window(themes_tab());
    click(&mut gui, tab::section_id(Section::Moments));
    let theme = shown(&gui).theme();
    let stinger = (shown(&gui).moments.names(theme))
        .position(|n| n == "stinger")
        .unwrap();
    send(
        &mut gui,
        vec![Message::Act(Action::Themes(ThemesAction::Seq(
            SeqAction::Moment(stinger),
        )))],
    );
    let _ = gui.update(Message::Frame(Instant::now()));
    let m = sequencer::moment(shown(&gui)).unwrap().clone();
    let b = bounds(&gui, seq::OVERVIEW);
    let canvas = iced::Rectangle {
        width: b.width - jodeldiplom::gui::look::space::M,
        ..b
    };
    let lanes = Lanes::window(canvas, &View::new(&jodeldiplom::theme::CLASSIC, &m));
    let seen = bounds(&gui, seq::TRACKS);
    // The lowest row whose name shows.
    let track = (0..m.tracks().len())
        .rev()
        .find(|&t| seen.contains(Point::new(lanes.row(t).x + 30.0, lanes.row(t).y + 14.0)))
        .unwrap();
    assert!(track >= 4, "too few rows in view: {track}");
    let row = lanes.row(track);
    let pressed = press_at(&mut gui, Point::new(row.x + 30.0, row.y + 14.0));
    assert!(
        matches!(
            &pressed[..],
            [Message::Act(Action::Themes(ThemesAction::Seq(SeqAction::Track(Some(t)))))] if *t == track
        ),
        "{pressed:?}"
    );
    assert_eq!(shown(&gui).themes_tab.seq.track, Some(track));
    let _ = gui.update(Message::Frame(Instant::now()));
    let mut sim = simulator(&gui);
    assert!(!whole(&mut sim, seq::CHOSEN), "in view already");
    let mut reveal = gui.in_view().expect("the chosen row follows");
    sim.operate(&mut reveal);
    if let Outcome::Chain(mut next) = Operation::<()>::finish(&reveal) {
        sim.operate(next.as_mut());
    }
    sim.simulate([iced::Event::Window(window::Event::RedrawRequested(
        Instant::now(),
    ))]);
    assert!(
        whole(&mut sim, seq::CHOSEN),
        "the chosen row is out of view"
    );
}
