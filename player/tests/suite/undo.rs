//! Undo and redo through the window, in iced's simulator: on the Synth
//! tab a slider's drag is one step, `ctrl+z` puts the patch back and
//! `ctrl+shift+z` edits it again, and `ctrl+z` while the search is typed
//! undoes nothing; on the Sequencer tab a note placed by a press and the
//! level dragged are a step each, undone and redone by the keys; on the
//! Shader tab a knob's drag is one step, the look drawn following; on the
//! Queue tab a row's drag is one step, `ctrl+z` asking the engine for the
//! queue back; in Karaoke mode's Edit Mode a word written is one step,
//! undone and redone by the same keys. And the queue's history without a window: every
//! edit of the user's one step, playback's none, an undo an arrangement whose
//! answer is the queue.

use crate::common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use iced::keyboard::{Key, Modifiers};
use iced::widget::Id;
use iced::{mouse, Point};
use iced_test::simulator::{press_key, release_key};
use jodel_playback::{Command, Event, PlayState};
use jodeldiplom::core::history::{Gesture, Scope, Snapshot};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::sequencer::{self, SeqAction};
use jodeldiplom::core::synth_tab::{self, SynthAction};
use jodeldiplom::core::{update, Action, Effect, Placing, Side, State};
use jodeldiplom::gui::pointer::Grab;
use jodeldiplom::gui::widgets::sequencer::steps::Lane;
use jodeldiplom::gui::widgets::sequencer::View;
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::gui::{sequencer as seq_tab, synth};

use common::{hear, simulator, Window, SIZE};

/// A window of [`SIZE`] round a player showing `state`, a frame drawn.
fn window(tag: &str, state: State) -> Option<Window> {
    common::open_window(common::window_player(tag, None), state, SIZE)
}

fn shown(gui: &Gui) -> &State {
    gui.state().unwrap()
}

/// How many steps the tab of `scope` can undo, and redo.
fn depth(gui: &Gui, scope: Scope) -> (usize, usize) {
    shown(gui).history.depth(scope)
}

/// The letter `c` pressed with `modifiers` held, then let go of.
fn keys(gui: &mut Gui, c: &str, modifiers: Modifiers) {
    let mut event = press_key(Key::Character(c.into()), Some(c.into()));
    if let iced::Event::Keyboard(iced::keyboard::Event::KeyPressed { modifiers: m, .. }) =
        &mut event
    {
        *m = modifiers;
    }
    hear(gui, event);
    hear(gui, release_key(Key::Character(c.into())));
}

fn undo(gui: &mut Gui) {
    keys(gui, "z", Modifiers::CTRL);
}

fn redo(gui: &mut Gui) {
    keys(gui, "z", Modifiers::CTRL | Modifiers::SHIFT);
}

fn send(gui: &mut Gui, messages: Vec<Message>) {
    for message in messages {
        let _ = gui.update(message);
    }
}

/// The messages a press at `at` (and, held, moves to each of `drag`)
/// sends, taken by the window; then the button let go of.
fn drag(gui: &mut Gui, at: Point, drag: &[Point]) -> Vec<Message> {
    let _ = gui.update(Message::Frame(Instant::now()));
    let mut sim = simulator(gui);
    sim.point_at(at);
    sim.simulate([iced::Event::Mouse(mouse::Event::ButtonPressed(
        mouse::Button::Left,
    ))]);
    for &p in drag {
        sim.point_at(p);
        sim.simulate([iced::Event::Mouse(mouse::Event::CursorMoved {
            position: p,
        })]);
    }
    let messages: Vec<Message> = sim.into_messages().collect();
    send(gui, messages.clone());
    for &p in drag {
        hear(
            gui,
            iced::Event::Mouse(mouse::Event::CursorMoved { position: p }),
        );
    }
    hear(
        gui,
        iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
    );
    messages
}

/// The patch the Synth tab shows.
fn patch_shown(state: &State) -> jodel_synth::Patch {
    synth_tab::layer(state).expect("a patch shown").patch
}

/// A slider dragged across is one step: `ctrl+z` puts the patch back as
/// built, `ctrl+shift+z` edits it again; `ctrl+z` while the search is
/// typed is the search's (nothing undone).
#[test]
fn a_synth_slider_drag_is_one_step_undone_and_redone() {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Synth;
    let Some(mut gui) = window("undo-synth", state) else {
        return;
    };
    let built = patch_shown(shown(&gui));
    let spec = built.find("envelope decay").unwrap().spec;
    let track = simulator(&gui)
        .find(Id::from(synth::knob_id(&spec)))
        .unwrap()
        .bounds();
    let y = track.center_y();
    let pressed = drag(
        &mut gui,
        Point::new(track.x + track.width - 0.5, y),
        &[
            Point::new(track.x + 4.0, y),
            Point::new(track.center_x(), y),
        ],
    );
    assert!(
        matches!(&pressed[..], [Message::Grab(Grab::SynthKnob(..), _)]),
        "{pressed:?}"
    );
    let name = synth_tab::selected(shown(&gui)).unwrap().name.clone();
    let edited = patch_shown(shown(&gui));
    assert_ne!(edited, built);
    assert_eq!(depth(&gui, Scope::Synth), (1, 0), "one drag, one step");
    undo(&mut gui);
    assert_eq!(patch_shown(shown(&gui)), built);
    assert_eq!(depth(&gui, Scope::Synth), (0, 1));
    redo(&mut gui);
    assert_eq!(patch_shown(shown(&gui)), edited);
    // Typing the search (the selection following it): ctrl+z is the
    // field's.
    keys(&mut gui, "/", Modifiers::empty());
    keys(&mut gui, "b", Modifiers::empty());
    assert!(synth_tab::searching(shown(&gui)));
    undo(&mut gui);
    let plain = shown(&gui).instruments.get(&name).unwrap().plain_patch();
    assert_eq!(plain, Some(edited));
    assert_eq!(depth(&gui, Scope::Synth), (1, 0));
    let search = shown(&gui).synth.search.clone().unwrap();
    assert_eq!(search.text(), "b");
}

/// The Sequencer tab on the stinger.
fn on_stinger() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Sequencer;
    let pick = SeqAction::Jingle("stinger-x32".into());
    update(&mut state, Action::Sequencer(pick));
    state
}

/// A note placed by a press on a step is a step: `ctrl+z` takes it away,
/// `ctrl+shift+z` places it again; the level dragged along its LEDs is
/// one step more, undone as one.
#[test]
fn a_sequencer_note_and_a_level_drag_are_a_step_each() {
    let Some(mut gui) = window("undo-sequencer", on_stinger()) else {
        return;
    };
    let jingle = |gui: &Gui| sequencer::jingle(shown(gui)).unwrap().clone();
    let built = jingle(&gui);
    let lane = |gui: &Gui, t: usize| {
        let row = simulator(gui)
            .find(Id::from(seq_tab::row_id(t)))
            .unwrap()
            .bounds();
        Lane::window(row, &View::new(&jingle(gui)))
    };
    let at = lane(&gui, 2).cell(960).center();
    let pressed = drag(&mut gui, at, &[]);
    assert!(
        matches!(&pressed[..], [Message::Press(Action::Sequencer(_))]),
        "{pressed:?}"
    );
    let placed = jingle(&gui);
    let notes = |j: &jodeldiplom::jingle::Jingle| j.tracks()[2].grid().unwrap().notes.len();
    assert_eq!(notes(&placed), notes(&built) + 1);
    assert_eq!(depth(&gui, Scope::Sequencer), (1, 0));
    undo(&mut gui);
    assert_eq!(jingle(&gui), built);
    redo(&mut gui);
    assert_eq!(jingle(&gui), placed);
    // The first track's level dragged: one step.
    let level = lane(&gui, 0).level();
    let y = level.center_y();
    let along = |share: f32| Point::new(level.x + level.width * share, y);
    let said = drag(&mut gui, along(0.9), &[along(0.2), along(0.5)]);
    assert!(said.len() >= 2, "{said:?}");
    assert!(matches!(said[0], Message::Press(_)), "{said:?}");
    let leveled = jingle(&gui);
    assert_ne!(leveled, placed);
    assert_eq!(depth(&gui, Scope::Sequencer), (2, 0), "one drag, one step");
    undo(&mut gui);
    assert_eq!(jingle(&gui), placed);
    undo(&mut gui);
    assert_eq!(jingle(&gui), built);
    redo(&mut gui);
    redo(&mut gui);
    assert_eq!(jingle(&gui), leveled);
}

/// Undo on the Synth tab is no undo of the Sequencer's: each tab its own
/// timeline.
#[test]
fn each_tab_undoes_its_own() {
    let mut state = on_stinger();
    let zap = state.jingles.get("zap").cloned();
    update(
        &mut state,
        Action::Sequencer(SeqAction::Jingle("zap".into())),
    );
    let edit =
        jodeldiplom::jingle::edit::Edit::note(0, 0, jodeldiplom::jingle::edit::NoteOp::Vel(0.5));
    let grid = jodeldiplom::core::sequencer::grid::GridAction::Edit(edit);
    update(&mut state, Action::Sequencer(SeqAction::Grid(grid)));
    let soft = state.jingles.get("zap").cloned();
    assert_ne!(soft, zap);
    update(&mut state, Action::ShowSide(Side::Synth));
    update(&mut state, Action::Synth(SynthAction::Pick("Pop".into())));
    update(&mut state, Action::Op(jodeldiplom::core::keymap::Op::Undo));
    assert_eq!(state.jingles.get("zap").cloned(), soft);
    update(&mut state, Action::ShowSide(Side::Sequencer));
    update(&mut state, Action::Op(jodeldiplom::core::keymap::Op::Undo));
    assert_eq!(state.jingles.get("zap").cloned(), zap);
}

/// A note held in the roll, then `ctrl+z`, then dragged: the undo waits
/// ("Let go first"), so the drag moves the note it pressed in the jingle
/// as it is, never one in a jingle an undo put back; let go of, the drag
/// is one step and the undo comes.
#[test]
fn undo_waits_while_a_note_is_held() {
    use jodeldiplom::core::sequencer::grid::GridAction;
    use jodeldiplom::gui::widgets::sequencer::roll::Roll;
    use jodeldiplom::jingle::edit::{Edit, NoteOp};
    let mut state = on_stinger();
    let grid = |a| Action::Sequencer(SeqAction::Grid(a));
    update(&mut state, grid(GridAction::Track(Some(2))));
    let soft = Edit::note(2, 0, NoteOp::Vel(0.5));
    update(&mut state, grid(GridAction::Edit(soft)));
    let Some(mut gui) = window("undo-held-note", state) else {
        return;
    };
    let jingle = |gui: &Gui| sequencer::jingle(shown(gui)).unwrap().clone();
    let softened = jingle(&gui);
    let notes = softened.tracks()[2].grid().unwrap().clone();
    let _ = gui.update(Message::Frame(Instant::now()));
    let mut sim = simulator(&gui);
    let bounds = sim.find(Id::from(seq_tab::ROLL)).unwrap().bounds();
    let view = View {
        selected: Some(2),
        ..View::new(&softened)
    };
    let body = Roll::window(bounds, &notes, &view).note(&notes, 0);
    let at = Point::new(body.x + 1.0, body.center_y());
    sim.point_at(at);
    sim.simulate([iced::Event::Mouse(mouse::Event::ButtonPressed(
        mouse::Button::Left,
    ))]);
    let far = Point::new(at.x + 150.0, at.y - 40.0);
    sim.point_at(far);
    sim.simulate([iced::Event::Mouse(mouse::Event::CursorMoved {
        position: far,
    })]);
    let mut said = sim.into_messages();
    let press = said.next().expect("the press said");
    assert!(matches!(press, Message::Press(_)), "{press:?}");
    send(&mut gui, vec![press]);
    undo(&mut gui);
    let text = shown(&gui).message.as_ref().map(|m| m.text.clone());
    assert!(text.is_some_and(|t| t.contains("Let go first")));
    assert_eq!(jingle(&gui), softened, "nothing undone");
    send(&mut gui, said.collect());
    hear(
        &mut gui,
        iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
    );
    let dragged = jingle(&gui);
    assert_ne!(dragged, softened, "the note held moved");
    assert_eq!(depth(&gui, Scope::Sequencer), (2, 0));
    undo(&mut gui);
    assert_eq!(jingle(&gui), softened);
}

/// On the Shader tab a knob's slider dragged across is one step: `ctrl+z`
/// puts the look back (the look drawn with it), `ctrl+shift+z` edits it
/// again.
#[test]
fn a_shader_knob_drag_is_one_step_undone_and_redone() {
    use jodeldiplom::core::shader_tab::{self, KnobRef, Part, ShaderAction};
    let mut state = common::playing_state(120, 36);
    state.side = Side::Shader;
    let noir = (shader_tab::listed(&state).iter())
        .position(|(_, l)| l.id == "noir")
        .unwrap();
    update(&mut state, Action::Shader(ShaderAction::Pick(noir)));
    update(&mut state, Action::Shader(ShaderAction::Layer(2)));
    let Some(mut gui) = window("undo-shader", state) else {
        return;
    };
    let built = shader_tab::look(shown(&gui)).clone();
    let knob = KnobRef {
        slot: 0,
        part: Part::Value,
    };
    let track = simulator(&gui)
        .find(Id::from(jodeldiplom::gui::shader::knob_id(knob)))
        .unwrap()
        .bounds();
    let y = track.center_y();
    let pressed = drag(
        &mut gui,
        Point::new(track.x + track.width - 0.5, y),
        // Ending off the knob's own value (grain's amount is mid-way).
        &[
            Point::new(track.center_x(), y),
            Point::new(track.x + track.width * 0.2, y),
        ],
    );
    assert!(
        matches!(&pressed[..], [Message::Grab(Grab::ShaderKnob(..), _)]),
        "{pressed:?}"
    );
    let edited = shader_tab::look(shown(&gui)).clone();
    assert_ne!(edited, built);
    assert_eq!(shown(&gui).look(), Some(&edited), "the look drawn");
    assert_eq!(depth(&gui, Scope::Shader), (1, 0), "one drag, one step");
    undo(&mut gui);
    assert_eq!(shown(&gui).look(), Some(&built));
    assert_eq!(depth(&gui, Scope::Shader), (0, 1));
    redo(&mut gui);
    assert_eq!(shown(&gui).look(), Some(&edited));
    assert_eq!(shown(&gui).shader.layer, 2);
}

/// A queue row dragged over two rows is one step: `ctrl+z` puts the rows
/// back at once and asks the engine for them, and its answer is the queue.
#[test]
fn a_queue_row_drag_is_one_step_undone() {
    let mut state = common::playing_state(160, 42);
    update(&mut state, Action::ShowSide(Side::Queue));
    let was = state.queue.paths.clone();
    let Some(mut gui) = window("undo-queue", state) else {
        return;
    };
    let mut sim = simulator(&gui);
    let over = |sim: &mut iced_test::Simulator<'_, Message>, title: &str| {
        sim.find(title).unwrap().bounds().center()
    };
    let (undertow, glass) = (over(&mut sim, "Undertow"), over(&mut sim, "Glass Rooms"));
    sim.click("Opening").unwrap();
    let pressed: Vec<Message> = sim.into_messages().take(2).collect();
    send(&mut gui, pressed);
    assert!(shown(&gui).queue.dragging);
    for to in [undertow, glass] {
        hear(
            &mut gui,
            iced::Event::Mouse(mouse::Event::CursorMoved { position: to }),
        );
    }
    hear(
        &mut gui,
        iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
    );
    let q = &shown(&gui).queue;
    assert_eq!(q.paths[3], was[0], "{:?}", q.paths);
    assert_eq!(depth(&gui, Scope::Queue), (1, 0), "one drag, one step");
    let dragged = q.paths.clone();
    assert_ne!(dragged, was);
    undo(&mut gui);
    let q = &shown(&gui).queue;
    assert_eq!(q.paths, was, "the rows at once");
    assert!(q.pending > 0, "the engine's answer awaited");
    assert_eq!(q.cursor, 0, "the first row put back");
    assert_eq!(depth(&gui, Scope::Queue), (0, 1));
    // The engine's answers (to the moves, then to the arrangement): the
    // last is the queue.
    let end = Instant::now() + std::time::Duration::from_secs(10);
    while shown(&gui).queue.pending > 0 && Instant::now() < end {
        let _ = gui.update(Message::Wake);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let q = &shown(&gui).queue;
    assert_eq!(q.pending, 0);
    assert_eq!(q.paths, was);
}

/// `op` pressed (a key's gesture) and let go of.
fn key(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Gesture(Gesture::KeyDown));
    let fx = update(state, Action::Op(op));
    update(state, Action::Gesture(Gesture::KeyUp));
    fx
}

/// The engine's commands among `fx`.
fn commands(fx: &[Effect]) -> Vec<Command> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Engine(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

/// The steps the queue can undo.
fn steps(state: &State) -> usize {
    state.history.depth(Scope::Queue).0
}

/// The engine says its queue is `queue`, `current` heard.
fn answer(state: &mut State, queue: &[PathBuf], current: Option<usize>) {
    let queue = queue.to_vec();
    update(
        state,
        Action::Engine(Event::QueueChanged { queue, current }),
    );
}

/// The playing state on the Queue tab (no prep workers running).
fn on_queue() -> State {
    let mut state = common::playing_state(120, 40);
    state.preparing.clear();
    update(&mut state, Action::ShowSide(Side::Queue));
    state
}

/// Every change the user makes to the queue is one step of its history,
/// from the Queue tab and from the browser: a row taken out, a row moved
/// by a key held (its repeats one step), a row dragged (one step), a file
/// enqueued (right click, `enter`, `shift+enter`), the queue replaced
/// (`alt+enter`), a folder once it is walked, a playlist once it is read.
#[test]
fn every_queue_edit_is_one_step() {
    let mut state = on_queue();
    let mut n = 0;
    let mut stepped = |state: &State, fx: &[Effect], what: &str| {
        n += 1;
        assert_eq!(steps(state), n, "{what}");
        assert!(!commands(fx).is_empty(), "{what}");
    };
    update(&mut state, Action::SelectRow(3));
    let fx = key(&mut state, Op::QueueRemove);
    assert_eq!(commands(&fx), [Command::Remove(3)]);
    stepped(&state, &fx, "removed");
    // A key held: its repeats one step.
    update(&mut state, Action::Gesture(Gesture::KeyDown));
    let mut fx = update(&mut state, Action::Op(Op::QueueMoveUp));
    update(&mut state, Action::Gesture(Gesture::KeyDown));
    fx.extend(update(&mut state, Action::Op(Op::QueueMoveUp)));
    update(&mut state, Action::Gesture(Gesture::KeyUp));
    assert_eq!(commands(&fx).len(), 2);
    stepped(&state, &fx, "moved by a key held");
    // A row's drag: one step.
    update(&mut state, Action::Gesture(Gesture::Hold));
    update(&mut state, Action::ClickRow(3));
    let mut fx = update(&mut state, Action::QueueDrag(2));
    fx.extend(update(&mut state, Action::QueueDrag(0)));
    update(&mut state, Action::QueueDragEnd);
    update(&mut state, Action::Gesture(Gesture::Release));
    assert_eq!(commands(&fx).len(), 2);
    stepped(&state, &fx, "dragged");
    // From the browser (rows: .., Bonus, then the files).
    update(&mut state, Action::ShowSide(Side::Browser));
    let fx = update(&mut state, Action::EnqueueRow(4));
    assert!(matches!(&commands(&fx)[..], [Command::Enqueue(_)]));
    stepped(&state, &fx, "a right click");
    update(&mut state, Action::SelectRow(3));
    let fx = key(&mut state, Op::Open);
    stepped(&state, &fx, "enter");
    let fx = key(&mut state, Op::QueuePlay);
    assert!(matches!(
        &commands(&fx)[..],
        [Command::Enqueue(_), Command::Play(_)]
    ));
    stepped(&state, &fx, "shift+enter");
    let fx = key(&mut state, Op::OpenReplace);
    assert!(matches!(
        &commands(&fx)[..],
        [Command::Load(_), Command::Play(_)]
    ));
    stepped(&state, &fx, "alt+enter");
    // A folder: once it is walked.
    let fx = update(&mut state, Action::EnqueueRow(1));
    let Some(Effect::Walk { purpose, .. }) = fx.first().cloned() else {
        panic!("{fx:?}");
    };
    assert_eq!(steps(&state), 7, "walked first");
    let paths = vec!["/music/Album/Bonus/x.flac".into()];
    let fx = update(&mut state, Action::Walked { purpose, paths });
    stepped(&state, &fx, "a folder walked");
    let fx = update(
        &mut state,
        Action::PlaylistRead {
            path: "/music/mix.m3u8".into(),
            tracks: Ok(vec!["/music/Album/03.flac".into()]),
            how: Placing::Append,
        },
    );
    stepped(&state, &fx, "a playlist read");
}

/// What playback does is no step: songs started and ended, the song
/// heard moving, the engine's queues (its answers to the edits too), next,
/// previous and a row played.
#[test]
fn playback_is_no_step() {
    let mut state = on_queue();
    let paths = state.queue.paths.clone();
    let track = common::now_track(44_100, state.config.settings(), 2);
    let started = |index: usize| {
        Action::Engine(Event::TrackStarted(Box::new(jodel_playback::TrackStart {
            index,
            head: 0,
            info: track.info.clone(),
            route: track.route.clone(),
            output: track.output,
            device: "DAC".into(),
            output_frame: 0,
            from_frame: 0,
        })))
    };
    let ended = |index| Event::TrackEnded {
        index,
        finished: true,
    };
    update(&mut state, Action::Engine(ended(1)));
    update(&mut state, started(2));
    answer(&mut state, &paths, Some(2));
    update(&mut state, Action::Engine(Event::State(PlayState::Paused)));
    update(&mut state, Action::Engine(Event::QueueEnded));
    for op in [Op::Previous, Op::Skip, Op::PlayPause] {
        key(&mut state, op);
    }
    update(&mut state, Action::SelectRow(4));
    let fx = key(&mut state, Op::Open);
    assert_eq!(commands(&fx), [Command::Play(4)]);
    assert_eq!(steps(&state), 0);
    // An edit's answer: the edit's step only.
    key(&mut state, Op::QueueRemove);
    let now = state.queue.paths.clone();
    answer(&mut state, &now, Some(2));
    assert_eq!(state.history.depth(Scope::Queue), (1, 0));
}

/// `ctrl+z` on the Queue tab puts the rows back at once and asks the
/// engine for them (`Arrange`), counted as pending; its answer is the
/// queue, whatever it holds. `ctrl+shift+z` the same the other way, from
/// the browser too. An edit before the answer is made on the rows put back.
#[test]
fn undo_and_redo_ask_the_engine_and_take_its_answer() {
    let mut state = on_queue();
    let was = state.queue.paths.clone();
    update(&mut state, Action::SelectRow(3));
    key(&mut state, Op::QueueRemove);
    let removed = state.queue.paths.clone();
    answer(&mut state, &removed, Some(1));
    update(&mut state, Action::SelectRow(0));
    let fx = key(&mut state, Op::Undo);
    assert_eq!(commands(&fx), [Command::Arrange(was.clone())]);
    let q = &state.queue;
    assert_eq!((&q.paths, q.current, q.pending), (&was, Some(1), 1));
    assert_eq!(q.cursor, 3, "the first row that changes");
    assert_eq!(state.playing.track.as_ref().unwrap().index, 1);
    let said = |state: &State| state.message.as_ref().unwrap().text.clone();
    assert_eq!(said(&state), "Undone: the queue");
    answer(&mut state, &was, Some(1));
    assert_eq!((&state.queue.paths, state.queue.pending), (&was, 0));
    // Redone, from the browser: the engine's answer is the queue even
    // where it differs from what was asked.
    update(&mut state, Action::ShowSide(Side::Browser));
    let fx = key(&mut state, Op::Redo);
    assert_eq!(commands(&fx), [Command::Arrange(removed.clone())]);
    assert_eq!((&state.queue.paths, state.queue.pending), (&removed, 1));
    let kept: Vec<PathBuf> = was[..4].to_vec();
    answer(&mut state, &kept, Some(1));
    assert_eq!(state.queue.paths, kept);
    assert_eq!(state.history.depth(Scope::Queue), (1, 0));
    // Undone again, then a row taken out before the answer: on the rows
    // put back, a step of its own; the answers after both are the queue.
    update(&mut state, Action::ShowSide(Side::Queue));
    key(&mut state, Op::Undo);
    update(&mut state, Action::SelectRow(4));
    let fx = key(&mut state, Op::QueueRemove);
    assert_eq!(commands(&fx), [Command::Remove(4)]);
    assert_eq!(state.queue.paths, was[..4]);
    assert_eq!(state.history.depth(Scope::Queue), (1, 0));
    answer(&mut state, &was, Some(1));
    assert_eq!(
        state.queue.paths,
        was[..4],
        "an answer from before the remove"
    );
    answer(&mut state, &was[..4], Some(1));
    assert_eq!(state.queue.pending, 0);
    // Elsewhere (a tab with no history): nothing.
    update(&mut state, Action::ShowSide(Side::Mixer));
    assert!(commands(&key(&mut state, Op::Undo)).is_empty());
}

/// Consecutive steps share the songs where one ends and the next begins:
/// the history keeps one list for both.
#[test]
fn consecutive_queue_steps_share_their_songs() {
    let mut state = on_queue();
    update(&mut state, Action::SelectRow(3));
    key(&mut state, Op::QueueRemove);
    key(&mut state, Op::QueueMoveUp);
    let mut h = state.history.clone();
    let songs = |s: &Snapshot| match s {
        Snapshot::Queue { paths, .. } => Arc::clone(paths),
        other => panic!("{other:?}"),
    };
    let second = h.undo(Scope::Queue).unwrap().remove(0);
    let first = h.undo(Scope::Queue).unwrap().remove(0);
    assert!(Arc::ptr_eq(&songs(&first.from), &songs(&second.to)));
    assert!(!Arc::ptr_eq(&songs(&first.to), &songs(&second.to)));
}

/// A folder played in place of the queue from its 5th file (`alt+enter`),
/// undone: the old queue back around the song heard, which plays on, the
/// folder's first four files (never heard) gone; redone: the folder as it
/// was, the 5th heard.
#[test]
fn a_folder_played_in_place_of_the_queue_is_undone_and_redone() {
    let mut state = on_queue();
    let old: Vec<PathBuf> = ["/q/a.flac", "/q/b.flac", "/q/c.flac"]
        .map(PathBuf::from)
        .into();
    state.queue.paths.clone_from(&old);
    update(&mut state, Action::ShowSide(Side::Browser));
    // Rows: .., Bonus, then the five files: the 5th.
    update(&mut state, Action::SelectRow(6));
    let fx = key(&mut state, Op::OpenReplace);
    let folder = match &commands(&fx)[..] {
        [Command::Load(folder), Command::Play(4)] => folder.clone(),
        other => panic!("{other:?}"),
    };
    answer(&mut state, &folder, None);
    let track = common::now_track(44_100, state.config.settings(), 4);
    update(
        &mut state,
        Action::Engine(Event::TrackStarted(Box::new(jodel_playback::TrackStart {
            index: 4,
            head: 0,
            info: track.info.clone(),
            route: track.route.clone(),
            output: track.output,
            device: "DAC".into(),
            output_frame: 0,
            from_frame: 0,
        }))),
    );
    let fifth = folder[4].clone();
    let fx = key(&mut state, Op::Undo);
    let back = vec![old[0].clone(), old[1].clone(), fifth, old[2].clone()];
    assert_eq!(commands(&fx), [Command::Arrange(back.clone())]);
    assert_eq!(state.queue.current, Some(2));
    answer(&mut state, &back, Some(2));
    let fx = key(&mut state, Op::Redo);
    assert_eq!(commands(&fx), [Command::Arrange(folder)]);
    assert_eq!(state.queue.current, Some(4));
}

/// A song taken out while one plays, songs played since past its place:
/// undone, it comes back right after the song heard, which plays on.
#[test]
fn an_undone_removal_is_to_come_after_the_song_heard() {
    let mut state = on_queue();
    let p = state.queue.paths.clone();
    update(&mut state, Action::SelectRow(3));
    key(&mut state, Op::QueueRemove);
    let removed = state.queue.paths.clone();
    answer(&mut state, &removed, Some(1));
    // 03 played, then 05: heard at row 3.
    let track = common::now_track(44_100, state.config.settings(), 3);
    update(
        &mut state,
        Action::Engine(Event::TrackStarted(Box::new(jodel_playback::TrackStart {
            index: 3,
            head: 0,
            info: track.info.clone(),
            route: track.route.clone(),
            output: track.output,
            device: "DAC".into(),
            output_frame: 0,
            from_frame: 0,
        }))),
    );
    let fx = key(&mut state, Op::Undo);
    let back = vec![
        p[0].clone(),
        p[1].clone(),
        p[2].clone(),
        p[4].clone(),
        p[3].clone(),
    ];
    assert_eq!(commands(&fx), [Command::Arrange(back)]);
    assert_eq!(state.queue.cursor, 4);
}

/// The engine says the song at its row `index` (the playing state's song
/// of that row) started.
fn start(state: &mut State, index: usize) {
    let track = common::now_track(44_100, state.config.settings(), index);
    update(
        state,
        Action::Engine(Event::TrackStarted(Box::new(jodel_playback::TrackStart {
            index,
            head: 0,
            info: track.info.clone(),
            route: track.route.clone(),
            output: track.output,
            device: "DAC".into(),
            output_frame: 0,
            from_frame: 0,
        }))),
    );
}

/// The song heard taken out: the next is heard at its row (as the
/// engine plays it), and undone, the song taken out is back where it was,
/// the next playing on after it.
#[test]
fn an_undone_removal_of_the_song_heard_puts_it_back_in_its_place() {
    let mut state = on_queue();
    let p = state.queue.paths.clone();
    update(&mut state, Action::SelectRow(1));
    key(&mut state, Op::QueueRemove);
    assert_eq!(state.queue.current, Some(1), "the next at its row");
    let removed = state.queue.paths.clone();
    answer(&mut state, &removed, Some(1));
    start(&mut state, 1);
    let fx = key(&mut state, Op::Undo);
    assert_eq!(commands(&fx), [Command::Arrange(p)]);
    assert_eq!(state.queue.current, Some(2));
}

/// A folder played in place of the queue from its 5th file while nothing
/// played: undone, the four files never heard go, the old queue to come
/// after the 5th, which plays on.
#[test]
fn a_folder_played_from_stopped_is_undone_without_its_unheard_files() {
    let mut state = on_queue();
    let old: Vec<PathBuf> = ["/q/a.flac", "/q/b.flac"].map(PathBuf::from).into();
    state.queue.paths.clone_from(&old);
    state.queue.current = None;
    state.playing.track = None;
    update(&mut state, Action::ShowSide(Side::Browser));
    update(&mut state, Action::SelectRow(6));
    let fx = key(&mut state, Op::OpenReplace);
    let folder = match &commands(&fx)[..] {
        [Command::Load(folder), Command::Play(4)] => folder.clone(),
        other => panic!("{other:?}"),
    };
    answer(&mut state, &folder, None);
    start(&mut state, 4);
    let fx = key(&mut state, Op::Undo);
    let back = vec![folder[4].clone(), old[0].clone(), old[1].clone()];
    assert_eq!(commands(&fx), [Command::Arrange(back)]);
    assert_eq!(state.queue.current, Some(0));
}

/// A song the engine says started at a row of its queue from before
/// changes made here and not yet answered: its row here is where its song
/// is now, not the engine's old index.
#[test]
fn a_song_started_before_an_answer_is_found_by_its_path() {
    let mut state = on_queue();
    let p = state.queue.paths.clone();
    update(&mut state, Action::SelectRow(0));
    key(&mut state, Op::QueueMoveDown);
    key(&mut state, Op::QueueMoveDown);
    assert_eq!(state.queue.paths[2], p[0]);
    assert!(state.queue.pending > 0);
    // 03, at row 2 of the engine's queue as it was.
    start(&mut state, 2);
    assert_eq!(state.queue.current, Some(1));
    assert_eq!(state.playing.track.as_ref().unwrap().index, 1);
    // Answered: the engine's rows are taken as they are.
    let now = state.queue.paths.clone();
    answer(&mut state, &now, Some(1));
    answer(&mut state, &now, Some(1));
    start(&mut state, 3);
    assert_eq!(state.queue.current, Some(3));
}

/// Karaoke mode's Edit Mode's history is the app's: a word written in its
/// field (a double click on the word, a letter typed, kept with enter) is
/// one step, `ctrl+z` puts the word back, the word selected, and
/// `ctrl+shift+z` writes it again; `ctrl+z` while the field has the keys is
/// the field's (nothing undone). Nothing is saved meanwhile.
#[test]
fn a_word_written_in_edit_mode_is_undone_and_redone() {
    use iced::keyboard::key::Named;
    use jodeldiplom::core::karaoke::edit::{self, EditAct};
    use jodeldiplom::core::lyric_edit::Part;
    let mut state = common::karaoke_tab();
    common::sung_every(&mut state, 1.0);
    update(&mut state, Action::Op(Op::KaraokeEnterHere));
    let Some(mut gui) = window("undo-lyrics", state) else {
        return;
    };
    let named = |gui: &mut Gui, key: Named| {
        hear(gui, press_key(Key::Named(key), None));
        hear(gui, release_key(Key::Named(key)));
    };
    named(&mut gui, Named::Home);
    assert!(edit::on(shown(&gui)), "home: Edit Mode");
    let act = |gui: &mut Gui, what: EditAct| {
        let _ = gui.update(Message::Act(Action::KaraokeEdit(what)));
    };
    let editor = |gui: &Gui| {
        edit::edit_mode(shown(gui))
            .expect("Edit Mode")
            .editor
            .clone()
    };
    let word = |gui: &Gui| editor(gui).lyrics.lines[0].words[1].text.clone();
    let lyrics_scope = |gui: &Gui| Scope::lyrics(&editor(gui).path);
    let was = word(&gui);
    // A double click on the word: its field.
    for _ in 0..2 {
        act(
            &mut gui,
            EditAct::Hold {
                line: 0,
                word: 1,
                part: Part::Middle,
            },
        );
        act(&mut gui, EditAct::Drop);
    }
    assert!(edit::writing(shown(&gui)));
    let _ = gui.update(Message::Frame(Instant::now()));
    let field = Id::new(jodeldiplom::gui::karaoke_edit::FIELD);
    let mut sim = simulator(&gui);
    let at = sim.find(field).unwrap().bounds();
    sim.point_at(Point::new(at.x + at.width - 4.0, at.center_y()));
    sim.simulate(iced_test::simulator::click());
    sim.typewrite("s");
    let typed: Vec<Message> = sim.into_messages().collect();
    send(&mut gui, typed);
    assert_eq!(
        depth(&gui, lyrics_scope(&gui)),
        (0, 0),
        "typing is the field's"
    );
    // ctrl+z while writing: the field's, not the lyrics'.
    undo(&mut gui);
    assert!(edit::writing(shown(&gui)));
    named(&mut gui, Named::Enter);
    let written = word(&gui);
    assert_eq!(written, format!("{was}s"));
    assert_eq!(depth(&gui, lyrics_scope(&gui)), (1, 0), "one step");
    // Another word selected; undone, the word written is selected again.
    act(
        &mut gui,
        EditAct::Hold {
            line: 0,
            word: 3,
            part: Part::Middle,
        },
    );
    act(&mut gui, EditAct::Drop);
    undo(&mut gui);
    assert_eq!(word(&gui), was);
    let selected = editor(&gui).selected_word().map(|w| (w.line, w.word));
    assert_eq!(selected, Some((0, 1)));
    assert_eq!(depth(&gui, lyrics_scope(&gui)), (0, 1));
    redo(&mut gui);
    assert_eq!(word(&gui), written);
    assert_eq!(depth(&gui, lyrics_scope(&gui)), (1, 0));
    assert!(editor(&gui).unsaved(), "a draft until Save");
}
