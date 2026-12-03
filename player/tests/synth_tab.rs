//! The Synth tab through the window, in iced's simulator: it opens from
//! the tabs; a click on a sound plays it (the effects input takes its
//! notes); a slider moves its parameter in the patch shown, kept then
//! reverted; the keyboard plays a note held by the pointer and by the
//! computer's keys; and through the core: the tab in the tab cycle, the
//! sounds and the keys stepped by the keys.

mod common;

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iced::keyboard::Key;
use iced::mouse;
use iced::widget::Id;
use iced::{window, Point, Size};
use iced_test::simulator::{press_key, release_key, Simulator};
use jodeldiplom::app::App;
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::synth_tab::{self, Bench, SynthAction};
use jodeldiplom::core::{update, Action, Effect, Side, State};
use jodeldiplom::gui::pointer::Grab;
use jodeldiplom::gui::synth;
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::sfx::bench::{Held, What, SOUNDS};

const SIZE: Size = Size::new(1280.0, 800.0);

/// One headless renderer at a time (as the window's other tests).
fn gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// A window of [`SIZE`] round a player showing `state`, a frame drawn.
fn window(state: State) -> Gui {
    let mut gui = Gui::headless(common::window_player("synth-tab", None));
    hear(&mut gui, iced::Event::Window(window::Event::Resized(SIZE)));
    hear(&mut gui, iced::Event::Window(window::Event::Rescaled(1.0)));
    gui.show(state);
    let _ = gui.update(Message::Frame(Instant::now()));
    gui
}

/// The Synth tab shown.
fn synth_tab() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Synth;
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

fn moved_to(gui: &mut Gui, at: Point) {
    hear(
        gui,
        iced::Event::Mouse(mouse::Event::CursorMoved { position: at }),
    );
}

fn let_go(gui: &mut Gui) {
    hear(
        gui,
        iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
    );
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

/// The patch the tab shows.
fn patch_shown(state: &State) -> jodel_synth::Patch {
    synth_tab::patch(state, synth_tab::atom(state))
}

/// The tab opens from its tab; a click on a sound selects it and plays
/// it, the effects input taking its notes.
#[test]
fn the_synth_tab_opens_and_a_click_plays_its_sound() {
    let _gpu = gpu();
    let mut gui = window(common::playing_state(120, 36));
    let mut sim = simulator(&gui);
    sim.click("Synth").unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    assert!(
        matches!(&messages[..], [Message::Act(Action::ShowSide(Side::Synth))]),
        "{messages:?}"
    );
    send(&mut gui, messages);
    assert_eq!(shown(&gui).side, Side::Synth);
    // The synth on the effects input, the device open.
    frames_until(&mut gui, "the effects' synth live", |g| {
        g.app().and_then(App::effects).is_some_and(|v| v.live > 0)
    });
    // A sound in view: the run of words to the first rung.
    let run = (SOUNDS.iter()).position(|s| s.what == What::Run).unwrap();
    let before = taken(&gui);
    let clicked = click(&mut gui, synth::sound_id(run));
    assert!(
        matches!(
            &clicked[..],
            [Message::Act(Action::Synth(SynthAction::Pick(k)))] if *k == run
        ),
        "{clicked:?}"
    );
    assert_eq!(shown(&gui).synth.sound, run);
    frames_until(&mut gui, "its notes taken", |g| taken(g) > before + 5);
}

/// A parameter's slider takes a press (the parameter there, held); the
/// pointer then moves it from anywhere, the patch shown edited; Keep keeps
/// it, Revert brings the built-in one back.
#[test]
fn a_synth_slider_edits_the_patch_kept_then_reverted() {
    let _gpu = gpu();
    let mut gui = window(synth_tab());
    let built = patch_shown(shown(&gui));
    let knob = built.find("envelope decay").unwrap();
    let (decay, spec) = (knob.k, knob.spec);
    let track = bounds(&gui, synth::knob_id(&spec));
    let at = Point::new(track.x + track.width - 0.5, track.center_y());
    let pressed = press_at(&mut gui, at);
    assert!(
        matches!(&pressed[..], [Message::Grab(Grab::SynthKnob(k, b), _)] if *k == decay && *b == track),
        "{pressed:?}"
    );
    assert_eq!(shown(&gui).synth.dragging, Some(decay));
    assert!(patch_shown(shown(&gui)).adsr.decay > 7.9);
    moved_to(&mut gui, Point::new(4.0, 300.0));
    assert_eq!(patch_shown(shown(&gui)).adsr.decay, 0.0);
    moved_to(&mut gui, Point::new(track.x + track.width / 2.0, 10.0));
    let_go(&mut gui);
    assert_eq!(shown(&gui).synth.dragging, None);
    let edited = patch_shown(shown(&gui));
    assert!(
        (edited.adsr.decay - 2.0).abs() < 0.05,
        "{}",
        edited.adsr.decay
    );
    assert_eq!(edited.adsr.attack, built.adsr.attack);
    // Kept: written down as it is.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, "synth-keep");
    let state = shown(&gui);
    let (theme, atom) = (state.bench_theme(), synth_tab::atom(state));
    assert_eq!(
        state.patches.kept(state.roles.sound(theme, atom)),
        Some(edited)
    );
    // Reverted: as built, nothing kept.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, "synth-revert");
    assert!(shown(&gui).patches.is_empty());
    assert_eq!(patch_shown(shown(&gui)), built);
}

/// The keyboard plays the patch shown: a press holds the key under the
/// pointer (sliding to the next as it moves) until it is let go of; a
/// computer key holds its note until it is let go of; the effects input
/// takes them.
#[test]
fn the_synth_keyboard_plays_a_note() {
    let _gpu = gpu();
    let mut gui = window(synth_tab());
    frames_until(&mut gui, "the effects' synth live", |g| {
        g.app().and_then(App::effects).is_some_and(|v| v.live > 0)
    });
    let before = taken(&gui);
    let keys = bounds(&gui, synth::PIANO);
    let white = keys.width / 14.0;
    let low = keys.y + keys.height * 0.9;
    let pressed = press_at(&mut gui, Point::new(keys.x + white / 2.0, low));
    assert!(
        matches!(&pressed[..], [Message::Grab(Grab::Piano(_), _)]),
        "{pressed:?}"
    );
    assert_eq!(shown(&gui).synth.mouse, Some(60.0));
    moved_to(&mut gui, Point::new(keys.x + white * 1.5, low));
    assert_eq!(shown(&gui).synth.mouse, Some(62.0));
    let_go(&mut gui);
    assert_eq!(shown(&gui).synth.mouse, None);
    hear(&mut gui, press_key(Key::Character("d".into()), None));
    assert_eq!(shown(&gui).synth.held, [(4, 64.0)]);
    hear(&mut gui, release_key(Key::Character("d".into())));
    assert!(shown(&gui).synth.held.is_empty());
    frames_until(&mut gui, "the notes taken", |g| taken(g) >= before + 6);
}

/// Tab goes round to the Synth tab after the Mixer; its keys step the
/// sounds and the moments, Enter plays the sound, a computer key held is
/// let go of as the tab is left, and the key and the tempo step round
/// and back to the song's.
#[test]
fn the_synth_tab_is_in_the_tab_cycle_and_its_keys_step() {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Mixer;
    update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.side, Side::Synth);
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(state.synth.sound, 1);
    update(&mut state, Action::Op(Op::PageDown));
    let first_rung = SOUNDS.iter().position(|s| matches!(s.what, What::Rung(_)));
    assert_eq!(Some(state.synth.sound), first_rung);
    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(
        fx.iter()
            .any(|e| matches!(e, Effect::Bench(Bench::Play { .. }))),
        "{fx:?}"
    );
    let fx = update(&mut state, Action::Op(Op::SynthNote(0)));
    let atom = synth_tab::atom(&state);
    let theme = state.bench_theme();
    let held = Held::Key(0);
    let down = Bench::Down {
        atom,
        note: 60.0,
        held,
        theme,
    };
    assert!(fx.contains(&Effect::Bench(down)), "{fx:?}");
    update(&mut state, Action::Op(Op::SynthOctave(1)));
    let fx = update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.side, Side::Shader);
    assert!(fx.contains(&Effect::Bench(Bench::Up { held })), "{fx:?}");
    state.side = Side::Synth;
    update(&mut state, Action::Op(Op::SynthKey(1)));
    assert_eq!(
        synth_tab::key(&state).map(|k| k.name()),
        Some("C major".into())
    );
    update(&mut state, Action::Op(Op::SynthKey(0)));
    assert_eq!(state.synth.key, None);
    let song = synth_tab::tempo(&state);
    update(&mut state, Action::Op(Op::SynthTempo(1)));
    assert_eq!(state.synth.tempo, Some((song / 5.0).round() * 5.0 + 5.0));
    update(&mut state, Action::Op(Op::SynthTempo(0)));
    assert_eq!(state.synth.tempo, None);
    update(&mut state, Action::Op(Op::SynthTheme));
    assert_eq!(state.bench_theme().name, "halloween");
}

/// The theme compared is chosen from the header's list: its value opens
/// the list (every theme by its title, the one compared marked and the
/// keys on it), and the keys are the list's while it is open: `↓` and
/// `enter` compare the theme selected and close it, no sound played;
/// `esc` closes it and nothing else (the browser's filter behind stays).
/// A theme clicked is compared and the list closes; opened again and the
/// tab left, it closes. The game's own theme never changes.
#[test]
fn the_theme_compared_is_chosen_from_the_header_s_list() {
    use jodeldiplom::core::keymap::{contexts, Context};
    use jodeldiplom::theme::{CLASSIC, THEMES};
    use jodeldiplom::view::choices::Mark;
    use jodeldiplom::view::synth::Synth;
    let mut state = common::playing_state(120, 36);
    state.side = Side::Synth;
    assert!(Synth::of(&state).themes.is_none());
    update(&mut state, Action::Synth(SynthAction::Themes));
    assert_eq!(contexts(&state)[0], Context::ChoiceList);
    let list = Synth::of(&state).themes.expect("the list open");
    let shown: Vec<(&str, Mark, bool)> = (list.entries.iter())
        .map(|e| (e.name.as_str(), e.mark, e.selected))
        .collect();
    let want: Vec<(&str, Mark, bool)> = (THEMES.iter().enumerate())
        .map(|(k, t)| match k {
            0 => (t.title, Mark::Chosen, true),
            _ => (t.title, Mark::Other, false),
        })
        .collect();
    assert_eq!(shown, want, "every theme, the game's chosen");
    assert_eq!(THEMES[0], &CLASSIC);
    update(&mut state, Action::Op(Op::Down));
    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(fx.iter().all(|e| !matches!(e, Effect::Bench(_))), "{fx:?}");
    assert_eq!(state.bench_theme(), THEMES[1]);
    assert_eq!(state.theme(), &CLASSIC, "the game's own as it was");
    assert!(Synth::of(&state).themes.is_none());
    let filter = state.browser.filter.clone();
    update(&mut state, Action::Synth(SynthAction::Themes));
    update(&mut state, Action::Op(Op::Back));
    assert_eq!(state.synth.themes, None);
    assert_eq!(state.browser.filter, filter, "esc closed the list alone");
    update(&mut state, Action::Synth(SynthAction::Themes));
    update(&mut state, Action::Synth(SynthAction::Theme(&CLASSIC)));
    let m = Synth::of(&state);
    assert!(m.themes.is_none() && m.theme == &CLASSIC);
    update(&mut state, Action::Synth(SynthAction::Themes));
    update(&mut state, Action::ShowSide(Side::Karaoke));
    assert_eq!(state.synth.themes, None, "closed with the tab left");
}
/// A key held while the theme compared changes is let go of all the
/// same, its note alone: what lets it go names its key, not the theme nor
/// the patch it was pressed on.
#[test]
fn a_key_held_across_a_theme_switch_is_let_go_of() {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Synth;
    update(&mut state, Action::Op(Op::SynthNote(4)));
    update(&mut state, Action::Op(Op::SynthNote(7)));
    update(&mut state, Action::Op(Op::SynthTheme));
    let fx = update(&mut state, Action::Released(Op::SynthNote(4)));
    let ups: Vec<&Effect> = (fx.iter())
        .filter(|e| matches!(e, Effect::Bench(Bench::Up { .. })))
        .collect();
    assert_eq!(ups, [&Effect::Bench(Bench::Up { held: Held::Key(4) })]);
    assert_eq!(state.synth.held, [(7, 67.0)]);
}

/// The moments listed: the sequencer in the middle. A moment chosen in
/// the list; a press on a step of a track's row adds a note at its pitch,
/// opens its roll beside its instrument's patch, and gives the sequencer
/// the keys; Play hears the draft (the effects input takes its notes); Keep
/// makes it what the game plays (the book in force has it), As built
/// forgets it.
#[test]
fn the_sequencer_edits_plays_and_keeps_a_moment() {
    use jodeldiplom::core::moment_book::Status as PatchStatus;
    use jodeldiplom::core::sequencer::{self, Mode, SeqAction};
    use jodeldiplom::gui::synth::seq;
    use jodeldiplom::gui::widgets::sequencer::steps::Lanes;
    use jodeldiplom::gui::widgets::sequencer::View;
    let _gpu = gpu();
    let mut gui = window(synth_tab());
    frames_until(&mut gui, "the effects' synth live", |g| {
        g.app().and_then(App::effects).is_some_and(|v| v.live > 0)
    });
    click(&mut gui, seq::mode_id(Mode::Moments));
    assert_eq!(shown(&gui).synth.mode, Mode::Moments);
    let theme = shown(&gui).bench_theme();
    let stinger = (shown(&gui).moments.names(theme))
        .position(|n| n == "stinger")
        .unwrap();
    // A moment chosen from the list (one in view), then the stinger (the
    // list's own scrolling aside).
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, seq::moment_id(1));
    assert_eq!(shown(&gui).synth.seq.moment, 1);
    send(
        &mut gui,
        vec![Message::Act(Action::Synth(SynthAction::Seq(
            SeqAction::Moment(stinger),
        )))],
    );
    assert_eq!(shown(&gui).synth.seq.moment, stinger);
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
            [Message::Act(Action::Synth(SynthAction::Seq(
                SeqAction::Press { .. }
            )))]
        ),
        "{pressed:?}"
    );
    let state = shown(&gui);
    let edited = sequencer::moment(state).unwrap();
    assert_eq!(edited.tracks()[2].grid().unwrap().notes.len(), before + 1);
    assert_eq!(state.moments.status(theme, stinger), PatchStatus::Edited);
    assert_eq!(
        (state.synth.seq.track, state.synth.seq.keys),
        (Some(2), true)
    );
    assert_eq!(
        synth_tab::atom(state),
        jodeldiplom::sfx::conductor::Atom::Pluck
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
    assert_eq!(state.moments.status(theme, stinger), PatchStatus::Kept);
    let kept = state.moments.book(theme).named("stinger").unwrap();
    assert_eq!(kept.tracks()[2].grid().unwrap().notes.len(), before + 1);
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, seq::REVERT);
    let state = shown(&gui);
    assert_eq!(state.moments.status(theme, stinger), PatchStatus::AsBuilt);
    assert_eq!(state.moments.book(theme).named("stinger"), Some(&m));
}

/// The keys are the sequencer's while it has them (its context first):
/// the arrows move its cursor, `enter` adds a note there, `+` and `-` make
/// it longer and shorter, shift with `↑` a degree up, `esc` gives them
/// back; then `-` is the tab's tempo again and `↑` `↓` step the moments.
#[test]
fn the_sequencer_s_keys_are_its_own_while_it_has_them() {
    use jodeldiplom::core::keymap::{contexts, lookup, Context, Key as K, KeyCode, Meaning};
    use jodeldiplom::core::sequencer::{self, Mode, SeqAction};
    use jodeldiplom::moment::cursor::Press;
    use jodeldiplom::moment::edit::Row;
    use jodeldiplom::moment::Len;
    let mut state = synth_tab();
    let seq = |a| Action::Synth(SynthAction::Seq(a));
    update(&mut state, seq(SeqAction::Mode(Mode::Moments)));
    let zap = state
        .moments
        .names(state.bench_theme())
        .position(|n| n == "zap")
        .unwrap();
    update(&mut state, seq(SeqAction::Moment(zap)));
    assert_eq!(contexts(&state)[0], Context::Synth);
    let op = |state: &State, key: K| match lookup(state, key) {
        Some(Meaning::Op(op)) => op,
        other => panic!("{other:?}"),
    };
    assert_eq!(op(&state, K::ch('-')), Op::SynthTempo(-1));
    assert_eq!(op(&state, K::plain(KeyCode::Enter)), Op::Open);
    update(&mut state, Action::Op(Op::Open));
    assert_eq!(contexts(&state)[..2], [Context::Sequencer, Context::Synth]);
    assert_eq!(op(&state, K::ch('-')), Op::Seq(Press::Shorter));
    assert_eq!(op(&state, K::shift(KeyCode::Up)), Op::Seq(Press::Raise));
    assert_eq!(
        op(&state, K::ch('a')),
        Op::SynthNote(0),
        "the keyboard still plays"
    );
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
    assert_eq!(state.synth.seq.cursor.tick, 240);
    update(&mut state, Action::Op(Op::Seq(Press::Enter)));
    let after = notes(&state);
    assert_eq!(after.len(), before + 1);
    let longer = op(&state, K::ch('+'));
    update(&mut state, Action::Op(longer));
    let added = notes(&state).into_iter().find(|n| n.step == 240).unwrap();
    assert_eq!(added.len, Some(Len::Ticks(240)));
    assert!(matches!(
        state.synth.seq.cursor.row,
        Row::Degree(_) | Row::Drum
    ));
    update(&mut state, Action::Op(Op::Back));
    assert_eq!(contexts(&state)[0], Context::Synth);
    assert_eq!(op(&state, K::ch('-')), Op::SynthTempo(-1));
    update(&mut state, Action::Op(Op::Up));
    assert_eq!(state.synth.seq.moment, zap - 1);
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
    use jodeldiplom::core::sequencer::{self, Mode, SeqAction};
    use jodeldiplom::gui::synth::seq;
    use jodeldiplom::gui::widgets::sequencer::steps::Lanes;
    use jodeldiplom::gui::widgets::sequencer::View;
    let _gpu = gpu();
    let mut gui = window(synth_tab());
    click(&mut gui, seq::mode_id(Mode::Moments));
    let theme = shown(&gui).bench_theme();
    let stinger = (shown(&gui).moments.names(theme))
        .position(|n| n == "stinger")
        .unwrap();
    send(
        &mut gui,
        vec![Message::Act(Action::Synth(SynthAction::Seq(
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
            [Message::Act(Action::Synth(SynthAction::Seq(SeqAction::Track(Some(t)))))] if *t == track
        ),
        "{pressed:?}"
    );
    assert_eq!(shown(&gui).synth.seq.track, Some(track));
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

/// Every engine shows whole and takes its press, at the tab's usual
/// size: with the sounds listed (the patch the middle's width) and in
/// the sequencer's narrower patch column.
#[test]
fn every_engine_shows_whole_and_is_pressed() {
    use jodel_synth::engines::AnyParams;
    use jodeldiplom::core::sequencer::{Mode, SeqAction};
    use jodeldiplom::gui::synth::seq;
    let _gpu = gpu();
    let mut gui = window(synth_tab());
    for name in AnyParams::ENGINES {
        let shows = whole(&mut simulator(&gui), synth::engine_id(name));
        assert!(shows, "{name} cut");
        let said = click(&mut gui, synth::engine_id(name));
        assert!(
            matches!(
                &said[..],
                [Message::Act(Action::Synth(SynthAction::Engine(e)))] if *e == name
            ),
            "{name}: {said:?}"
        );
        let _ = gui.update(Message::Frame(Instant::now()));
    }
    click(&mut gui, seq::mode_id(Mode::Moments));
    let theme = shown(&gui).bench_theme();
    let stinger = (shown(&gui).moments.names(theme))
        .position(|n| n == "stinger")
        .unwrap();
    for a in [SeqAction::Moment(stinger), SeqAction::Track(Some(0))] {
        send(
            &mut gui,
            vec![Message::Act(Action::Synth(SynthAction::Seq(a)))],
        );
    }
    let _ = gui.update(Message::Frame(Instant::now()));
    let mut sim = simulator(&gui);
    for name in AnyParams::ENGINES {
        assert!(
            whole(&mut sim, synth::engine_id(name)),
            "{name} cut in the patch column"
        );
    }
}
