//! The Sequencer tab through the window, in iced's simulator: it opens
//! from the tabs, between the Synth and the Themes tabs; a jingle chosen
//! in its list is edited by a press on its grid (the note placed heard),
//! played, saved and set back by its header; a row's ▶ plays it; a track
//! chosen by the pointer unfolds in view, and folds by its name again.

mod common;

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iced::mouse;
use iced::widget::Id;
use iced::{window, Point, Size};
use iced_test::simulator::Simulator;
use jodeldiplom::app::App;
use jodeldiplom::core::header::Ask;
use jodeldiplom::core::sequencer::grid::GridAction;
use jodeldiplom::core::sequencer::preview::Listen;
use jodeldiplom::core::sequencer::{self, SeqAction};
use jodeldiplom::core::{update, Action, Side, State};
use jodeldiplom::gui::sequencer as tab;
use jodeldiplom::gui::widgets::sequencer::steps::Lane;
use jodeldiplom::gui::widgets::sequencer::View;
use jodeldiplom::gui::window::{Gui, Message};

const SIZE: Size = Size::new(1280.0, 800.0);

/// One headless renderer at a time (as the window's other tests).
fn gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// A window of [`SIZE`] round a player of no data folder showing `state`,
/// a frame drawn.
fn window(state: State) -> Gui {
    window_as("sequencer-tab", state)
}

/// [`window`] round a player of its own, `tag` its folder's name (two
/// windows at once).
fn window_as(tag: &str, state: State) -> Gui {
    let mut gui = Gui::headless(common::window_player(tag, None));
    hear(&mut gui, iced::Event::Window(window::Event::Resized(SIZE)));
    hear(&mut gui, iced::Event::Window(window::Event::Rescaled(1.0)));
    gui.show(state);
    let _ = gui.update(Message::Frame(Instant::now()));
    gui
}

/// The Sequencer tab shown on the jingle `name`.
fn on(name: &str) -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Sequencer;
    update(
        &mut state,
        Action::Sequencer(SeqAction::Jingle(name.into())),
    );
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
    let _ = gui.update(Message::Frame(Instant::now()));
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

/// Track `t`'s row as the window lays it out for `gui`'s jingle.
fn lane(gui: &Gui, t: usize) -> Lane {
    let m = sequencer::jingle(shown(gui)).unwrap().clone();
    Lane::window(bounds(gui, tab::row_id(t)), &View::new(&m))
}

/// The tab opens from its tab; a jingle clicked in the list is selected
/// and its row's ▶ plays it; a press on a step of a track's row adds a
/// note at its pitch (heard on the effects input) and gives the grid the
/// keys, unfolding nothing; Play hears the draft; Save makes it what the
/// game plays (kept), As built (asked first) forgets it.
#[test]
fn the_sequencer_edits_plays_and_saves_a_jingle() {
    use jodeldiplom::core::book::Status;
    let _gpu = gpu();
    let mut state = common::playing_state(120, 36);
    state.side = Side::Synth;
    let mut gui = window(state);
    let mut sim = simulator(&gui);
    sim.click("Sequencer").unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    send(&mut gui, messages);
    assert_eq!(shown(&gui).side, Side::Sequencer);
    frames_until(&mut gui, "the effects' synth live", |g| {
        g.app().and_then(App::effects).is_some_and(|v| v.live > 0)
    });
    // A jingle in view chosen; its ▶ played.
    let second = shown(&gui).catalog.jingles.entries()[1].name.clone();
    click(&mut gui, tab::jingle_id(&second));
    assert_eq!(sequencer::name(shown(&gui)), Some(second.as_str()));
    let said = click(&mut gui, tab::play_id(&second));
    assert!(
        matches!(
            &said[..],
            [Message::Act(Action::Sequencer(SeqAction::Listen(Listen::Jingle(n))))] if *n == second
        ),
        "{said:?}"
    );
    // The stinger (the list's own scrolling aside).
    let name = "stinger-x32";
    send(
        &mut gui,
        vec![Message::Act(Action::Sequencer(SeqAction::Jingle(
            name.into(),
        )))],
    );
    let m = sequencer::jingle(shown(&gui)).unwrap().clone();
    let before = m.tracks()[2].grid().unwrap().notes.len();
    // The hit's row (in view), a beat after its note.
    let _ = gui.update(Message::Frame(Instant::now()));
    let heard = taken(&gui);
    let at = lane(&gui, 2).cell(960).center();
    let pressed = press_at(&mut gui, at);
    assert!(
        matches!(
            &pressed[..],
            [Message::Act(Action::Sequencer(SeqAction::Grid(
                GridAction::Press { .. }
            )))]
        ),
        "{pressed:?}"
    );
    let state = shown(&gui);
    let edited = sequencer::jingle(state).unwrap();
    assert_eq!(edited.tracks()[2].grid().unwrap().notes.len(), before + 1);
    assert_eq!(state.jingles.status(name), Status::Edited);
    assert_eq!((state.sequencer.track, state.sequencer.keys), (None, true));
    assert_eq!(state.sequencer.cursor.track, 2);
    frames_until(&mut gui, "the note placed heard", |g| taken(g) > heard);
    // Played as edited.
    let heard = taken(&gui);
    click(&mut gui, tab::PLAY);
    frames_until(&mut gui, "its notes taken", |g| taken(g) > heard + 5);
    // Saved: what the game plays has it; as built again once confirmed.
    click(&mut gui, tab::action_id("Save"));
    let state = shown(&gui);
    assert_eq!(state.jingles.status(name), Status::Kept);
    let kept = state.jingles.set_of(None).named(name).unwrap().clone();
    assert_eq!(kept.tracks()[2].grid().unwrap().notes.len(), before + 1);
    click(&mut gui, tab::action_id("As built"));
    let prompt = shown(&gui).sequencer.header.prompt.clone().unwrap();
    assert_eq!(prompt.ask, Ask::AsBuilt);
    click(&mut gui, tab::prompt_ok_id());
    let state = shown(&gui);
    assert_eq!(state.jingles.status(name), Status::AsBuilt);
    assert_eq!(state.jingles.stored(name), Some(&m));
}

/// A track chosen by a press on its name (low in the rows, in view while
/// none is unfolded): what the window runs then scrolls the rows so its
/// row shows whole as it will be unfolded; its name pressed again folds
/// it; its `M` mutes it.
#[test]
fn choosing_a_track_by_pointer_keeps_its_row_in_view() {
    use iced::advanced::widget::operation::Outcome;
    use iced::advanced::widget::Operation;
    let _gpu = gpu();
    let mut gui = window(on("stinger-x32"));
    let m = sequencer::jingle(shown(&gui)).unwrap().clone();
    let seen = bounds(&gui, tab::TRACKS);
    // The lowest row whose name shows.
    let track = (0..m.tracks().len())
        .rev()
        .find(|&t| {
            let row = bounds(&gui, tab::row_id(t));
            seen.contains(Point::new(row.x + 30.0, row.y + 14.0))
        })
        .unwrap();
    assert!(track >= 4, "too few rows in view: {track}");
    let unfolded = tab::track::height(&m.tracks()[track]);
    let lane = lane(&gui, track);
    let (mute, _) = lane.chips();
    let pressed = press_at(&mut gui, mute.center());
    assert!(
        matches!(
            &pressed[..],
            [Message::Act(Action::Sequencer(SeqAction::Listen(Listen::Mute(t))))] if *t == track
        ),
        "{pressed:?}"
    );
    assert!(shown(&gui).sequencer.hearing.muted(track));
    let name = Point::new(lane.head().x + 30.0, lane.head().y + 14.0);
    let pressed = press_at(&mut gui, name);
    assert!(
        matches!(
            &pressed[..],
            [Message::Act(Action::Sequencer(SeqAction::Grid(GridAction::Track(Some(t)))))] if *t == track
        ),
        "{pressed:?}"
    );
    assert_eq!(shown(&gui).sequencer.track, Some(track));
    let _ = gui.update(Message::Frame(Instant::now()));
    let mut sim = simulator(&gui);
    let id = Id::from(tab::row_id(track));
    let row = sim.find(id.clone()).unwrap().bounds();
    assert!(
        row.y + unfolded > seen.y + seen.height,
        "it would unfold in view already"
    );
    let mut reveal = gui.in_view().expect("the chosen row follows");
    sim.operate(&mut reveal);
    if let Outcome::Chain(mut next) = Operation::<()>::finish(&reveal) {
        sim.operate(next.as_mut());
    }
    sim.simulate([iced::Event::Window(window::Event::RedrawRequested(
        Instant::now(),
    ))]);
    // Shown whole, scrolled (unfolded: a window new to it lays it out
    // whole at once).
    let found = sim.find(id).unwrap();
    let (laid, shows) = (found.bounds(), found.visible_bounds());
    assert!(
        (laid.height - unfolded).abs() < 0.5
            && shows.is_some_and(|v| (v.height - laid.height).abs() < 0.5),
        "the row unfolded is out of view: {laid:?} shows {shows:?} in {seen:?}"
    );
    drop(sim);
    // Its name again (the rows as a window new to them lays them out,
    // unscrolled): it folds.
    let pressed = press_at(&mut gui, name);
    assert!(
        matches!(
            &pressed[..],
            [Message::Act(Action::Sequencer(SeqAction::Grid(
                GridAction::Track(None)
            )))]
        ),
        "{pressed:?}"
    );
    assert_eq!(shown(&gui).sequencer.track, None);
}

/// The rows lie where the keys' reveal reckons them (`editor::place`):
/// each row's top and height, the third one unfolded, the rows after it
/// below its whole height.
#[test]
fn the_rows_lie_where_the_reveal_reckons_them() {
    let _gpu = gpu();
    let mut state = on("stinger-x32");
    update(
        &mut state,
        Action::Sequencer(SeqAction::Grid(GridAction::Track(Some(2)))),
    );
    let gui = window(state);
    let m = sequencer::jingle(shown(&gui)).unwrap().clone();
    let start = bounds(&gui, tab::TRACKS).y;
    for t in 0..5 {
        let cursor = jodeldiplom::jingle::cursor::Focus::start(&m, t);
        let ((top, end), _) = tab::editor::place(&m, Some(2), cursor);
        let row = bounds(&gui, tab::row_id(t));
        assert!(
            (row.y - start - top).abs() < 0.5 && (row.height - (end - top)).abs() < 0.5,
            "row {t}: {row:?}, reckoned {top}..{end} from {start}"
        );
    }
}

/// Track `t`'s row's height as `sim` lays it out.
fn row_height(sim: &mut Simulator<'_, Message>, t: usize) -> f32 {
    sim.find(Id::from(tab::row_id(t))).unwrap().bounds().height
}

/// A track taken away above the one unfolded, or the one unfolded itself:
/// the rows start at rest in their new places (none folds or unfolds a
/// moment into the change).
#[test]
fn taking_a_track_away_moves_no_row() {
    use jodeldiplom::gui::widgets::sequencer::steps::ROW;
    use jodeldiplom::jingle::edit::{Edit, TrackOp};
    let _gpu = gpu();
    let mut unfolded = on("stinger-x32");
    update(
        &mut unfolded,
        Action::Sequencer(SeqAction::Grid(GridAction::Track(Some(3)))),
    );
    let away = |t: usize| {
        let mut s = unfolded.clone();
        let edit = Edit::track(t, TrackOp::Remove);
        update(
            &mut s,
            Action::Sequencer(SeqAction::Grid(GridAction::Edit(edit))),
        );
        s
    };
    let before = window_as("sequencer-tab-before", unfolded.clone());
    for (t, chosen) in [(1, Some(2)), (3, None)] {
        let after = window_as("sequencer-tab-after", away(t));
        assert_eq!(shown(&after).sequencer.track, chosen);
        let m = sequencer::jingle(shown(&after)).unwrap().clone();
        let mut sim = simulator(&before);
        let open = row_height(&mut sim, 3);
        assert!(open > ROW + 1.0, "unfolded before: {open}");
        let mut sim = sim.rebuild(after.view());
        let now = Instant::now();
        for at in [now, now + Duration::from_millis(60)] {
            sim.simulate([iced::Event::Window(window::Event::RedrawRequested(at))]);
        }
        for k in 1..5 {
            let want = match chosen.filter(|&c| c == k) {
                Some(_) => tab::track::height(&m.tracks()[k]),
                None => ROW,
            };
            let laid = row_height(&mut sim, k);
            assert!(
                (laid - want).abs() < 0.5,
                "track {t} taken away: row {k} {laid} high, not {want}"
            );
        }
    }
}
