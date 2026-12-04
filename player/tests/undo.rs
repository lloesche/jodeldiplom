//! Undo and redo through the window, in iced's simulator: on the Synth
//! tab a slider's drag is one step, `ctrl+z` puts the patch back and
//! `ctrl+shift+z` edits it again, and `ctrl+z` while the search is typed
//! undoes nothing; on the Sequencer tab a note placed by a press and the
//! level dragged are a step each, undone and redone by the keys; on the
//! Shader tab a knob's drag is one step, the look drawn following.

mod common;

use std::time::Instant;

use iced::keyboard::{Key, Modifiers};
use iced::widget::Id;
use iced::{mouse, Point};
use iced_test::simulator::{press_key, release_key};
use jodeldiplom::core::history::Scope;
use jodeldiplom::core::sequencer::{self, SeqAction};
use jodeldiplom::core::synth_tab::{self, SynthAction};
use jodeldiplom::core::{update, Action, Side, State};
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
    synth_tab::layer(state).expect("a patch shown").1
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
    let (name, edited) = synth_tab::layer(shown(&gui)).unwrap();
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
    assert_eq!(shown(&gui).patches.patch(&name), Some(edited));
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
