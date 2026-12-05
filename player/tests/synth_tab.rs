//! The Synth tab through the window, in iced's simulator: it opens from
//! the tabs; a click on an instrument in the library loads it into the editor;
//! a slider moves its parameter in the patch shown, saved then set back as
//! built (asked first); the header asks a name for Save as and checks it
//! as the library does; the keyboard plays a note held by the pointer and
//! by the computer's keys; every engine shows whole; and through the core:
//! the tab in the tab cycle, the instruments and the keys stepped by the keys.

mod common;

use std::time::{Duration, Instant};

use iced::keyboard::Key;
use iced::mouse;
use iced::widget::Id;
use iced::Point;
use iced_test::simulator::{press_key, release_key, Simulator};
use jodeldiplom::app::App;
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::synth_tab::{self, Ask, SynthAction};
use jodeldiplom::core::{update, Action, Bench, Effect, Side, State, Struck};
use jodeldiplom::gui::pointer::Grab;
use jodeldiplom::gui::synth;
use jodeldiplom::gui::window::{Gui, Message};

use common::{hear, simulator, Window, SIZE};
use jodeldiplom::sfx::bench::Held;

/// A window of [`SIZE`] round a player showing `state`, a frame drawn.
fn window(state: State) -> Option<Window> {
    common::open_window(common::window_player("synth-tab", None), state, SIZE)
}

/// The Synth tab shown.
fn synth_tab() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Synth;
    state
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

/// The patch the tab shows, and whose it is.
fn patch_shown(state: &State) -> (String, jodel_synth::Patch) {
    synth_tab::layer(state).expect("a patch shown")
}

/// The tab opens from its tab; a click on an instrument in the library loads
/// it into the editor (nothing played: the keyboard plays it).
#[test]
fn the_synth_tab_opens_and_a_click_loads_an_instrument() {
    let Some(mut gui) = window(common::playing_state(120, 36)) else {
        return;
    };
    let mut sim = simulator(&gui);
    sim.click("Synth").unwrap();
    let messages: Vec<Message> = sim.into_messages().collect();
    assert!(
        matches!(&messages[..], [Message::Act(Action::ShowSide(Side::Synth))]),
        "{messages:?}"
    );
    send(&mut gui, messages);
    assert_eq!(shown(&gui).side, Side::Synth);
    // An instrument in view, low in the list.
    let _ = gui.update(Message::Frame(Instant::now()));
    let clicked = click(&mut gui, synth::instrument_id("Chime"));
    assert!(
        matches!(
            &clicked[..],
            [Message::Act(Action::Synth(SynthAction::Pick(name)))] if name == "Chime"
        ),
        "{clicked:?}"
    );
    assert_eq!(patch_shown(shown(&gui)).0, "Chime");
    // A layered one: its layers' chips, the second shown by a click.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::instrument_id("Brass"));
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::layer_id(1));
    assert_eq!(patch_shown(shown(&gui)).0, "BrassPd");
    // A row's ▶ plays its instrument, the one selected as it was.
    let _ = gui.update(Message::Frame(Instant::now()));
    let heard = click(&mut gui, synth::hear_id("Chime"));
    assert!(
        matches!(
            &heard[..],
            [Message::Act(Action::Synth(SynthAction::Hear(name)))] if name == "Chime"
        ),
        "{heard:?}"
    );
    assert_eq!(patch_shown(shown(&gui)).0, "BrassPd");
}

/// The layer strip's buttons: Add layer opens the list over the patch, an
/// entry clicked is the layer added after the one shown; Move and Take out
/// change the layers, each faded where it does nothing (the first layer
/// moved before, the last one taken out); the ▶ plays the layer shown
/// alone; Swap opens the list, Close closes it.
#[test]
fn the_layer_strip_adds_moves_takes_out_and_swaps_layers() {
    use jodeldiplom::core::synth_tab::{LayerAsk, LayerChoice};
    let mut state = synth_tab();
    update(&mut state, Action::Synth(SynthAction::Pick("Brass".into())));
    let Some(mut gui) = window(state) else {
        return;
    };
    let names = |gui: &Gui| -> Vec<String> {
        (synth_tab::patches(shown(gui)).into_iter())
            .map(|(n, _)| n)
            .collect()
    };
    assert_eq!(names(&gui), ["BrassSaw", "BrassPd"]);
    // Faded: the first layer moved before.
    let none = click(&mut gui, synth::layer_ask_id(LayerAsk::Before));
    assert!(none.is_empty(), "{none:?}");
    let opened = click(&mut gui, synth::layer_ask_id(LayerAsk::Add));
    assert!(
        matches!(
            &opened[..],
            [Message::Act(Action::Synth(SynthAction::Layers(
                LayerAsk::Add
            )))]
        ),
        "{opened:?}"
    );
    assert!(shown(&gui).synth.picking.is_some());
    let _ = gui.update(Message::Frame(Instant::now()));
    let view = jodeldiplom::view::synth::SynthView::of(shown(&gui));
    let picker = view.picker.unwrap();
    let bell = (picker.choices.iter())
        .position(|c| *c == LayerChoice::Instrument("Bell".into()))
        .unwrap();
    let chosen = click(&mut gui, synth::pick_id(bell));
    assert!(
        matches!(
            &chosen[..],
            [Message::Act(Action::Synth(SynthAction::LayerChoose(LayerChoice::Instrument(n))))] if n == "Bell"
        ),
        "{chosen:?}"
    );
    assert_eq!(names(&gui), ["BrassSaw", "Bell", "BrassPd"]);
    assert_eq!(patch_shown(shown(&gui)).0, "Bell");
    // Moved after, taken out.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::layer_ask_id(LayerAsk::After));
    assert_eq!(names(&gui), ["BrassSaw", "BrassPd", "Bell"]);
    let _ = gui.update(Message::Frame(Instant::now()));
    let none = click(&mut gui, synth::layer_ask_id(LayerAsk::After));
    assert!(none.is_empty(), "the last layer: {none:?}");
    click(&mut gui, synth::layer_ask_id(LayerAsk::Remove));
    assert_eq!(names(&gui), ["BrassSaw", "BrassPd"]);
    // The ▶ of the layer shown.
    let _ = gui.update(Message::Frame(Instant::now()));
    let solo = click(&mut gui, synth::LAYER_SOLO);
    assert!(
        matches!(
            &solo[..],
            [Message::Act(Action::Synth(SynthAction::LayerSolo))]
        ),
        "{solo:?}"
    );
    // Swap opens the list; Close closes it.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::layer_ask_id(LayerAsk::Replace));
    assert!(shown(&gui).synth.picking.is_some());
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::picker::CLOSE);
    assert!(shown(&gui).synth.picking.is_none());
}

/// A parameter's slider takes a press (the parameter there, held); the
/// pointer then moves it from anywhere, the patch shown edited; Save
/// keeps it, As built (asked first, then confirmed) brings the built-in
/// one back.
#[test]
fn a_synth_slider_edits_the_patch_saved_then_set_back() {
    let Some(mut gui) = window(synth_tab()) else {
        return;
    };
    let (name, built) = patch_shown(shown(&gui));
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
    assert!(patch_shown(shown(&gui)).1.adsr.decay > 7.9);
    moved_to(&mut gui, Point::new(4.0, 300.0));
    assert_eq!(patch_shown(shown(&gui)).1.adsr.decay, 0.0);
    moved_to(&mut gui, Point::new(track.x + track.width / 2.0, 10.0));
    let_go(&mut gui);
    assert_eq!(shown(&gui).synth.dragging, None);
    let edited = patch_shown(shown(&gui)).1;
    assert!(
        (edited.adsr.decay - 2.0).abs() < 0.05,
        "{}",
        edited.adsr.decay
    );
    assert_eq!(edited.adsr.attack, built.adsr.attack);
    // Saved: written down as it is.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::action_id("Save"));
    assert_eq!(shown(&gui).patches.kept(&name), Some(&edited));
    // As built: asked first; confirmed, as built, nothing kept.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::action_id("As built"));
    assert_eq!(
        shown(&gui).synth.header.prompt.as_ref().map(|p| p.ask),
        Some(Ask::AsBuilt)
    );
    assert_eq!(shown(&gui).patches.kept(&name), Some(&edited), "not yet");
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::PROMPT_OK);
    assert!(shown(&gui).patches.is_empty());
    assert_eq!(patch_shown(shown(&gui)).1, built);
}

/// Save as asks a name in the header: one the library refuses (a built-in
/// instrument's but for case) says why and its answer takes no press; one it
/// takes is confirmed (with no data folder here, the app answers the job
/// with its failure, which ends the wait); Cancel closes the prompt.
#[test]
fn save_as_asks_a_name_and_checks_it() {
    let Some(mut gui) = window(synth_tab()) else {
        return;
    };
    click(&mut gui, synth::action_id("Save as"));
    assert_eq!(
        shown(&gui).synth.header.prompt.as_ref().map(|p| p.ask),
        Some(Ask::SaveAs)
    );
    let write = |gui: &mut Gui, text: &str| {
        while shown(gui)
            .synth
            .header
            .prompt
            .as_ref()
            .is_some_and(|p| !p.text.is_empty())
        {
            let _ = gui.update(Message::Act(Action::Op(Op::Erase)));
        }
        for c in text.chars() {
            let _ = gui.update(Message::Act(Action::Type(c)));
        }
    };
    write(&mut gui, "chime");
    let _ = gui.update(Message::Frame(Instant::now()));
    let refused = click(&mut gui, synth::PROMPT_OK);
    assert!(refused.is_empty(), "{refused:?}");
    let view = jodeldiplom::view::synth::SynthView::of(shown(&gui));
    let problem = view.prompt.unwrap().problem.unwrap();
    assert!(problem.contains("Chime"), "{problem}");
    write(&mut gui, "Crisp");
    let _ = gui.update(Message::Frame(Instant::now()));
    let done = click(&mut gui, synth::PROMPT_OK);
    assert!(
        matches!(
            &done[..],
            [Message::Act(Action::Synth(SynthAction::Confirm))]
        ),
        "{done:?}"
    );
    let state = shown(&gui);
    assert_eq!(state.synth.header.prompt, None);
    // No data folder here: the app answers the job with its failure, so
    // the wait is over.
    assert_eq!(state.synth.header.waiting, None);
    // Asked again, left.
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::action_id("New"));
    let _ = gui.update(Message::Frame(Instant::now()));
    click(&mut gui, synth::PROMPT_CANCEL);
    assert_eq!(shown(&gui).synth.header.prompt, None);
}

/// The keyboard plays the instrument shown: a press holds the key under the
/// pointer (sliding to the next as it moves) until it is let go of; a
/// computer key holds its note until it is let go of; the effects input
/// takes them.
#[test]
fn the_synth_keyboard_plays_a_note() {
    let Some(mut gui) = window(synth_tab()) else {
        return;
    };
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

/// Every engine shows whole and takes its press, at the tab's usual size.
#[test]
fn every_engine_shows_whole_and_is_pressed() {
    use jodel_synth::engines::AnyParams;
    let Some(mut gui) = window(synth_tab()) else {
        return;
    };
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

/// Tab goes round to the Synth tab after the Mixer; its keys step the
/// instruments, Enter taps the instrument, a computer key held is let go of as the
/// tab is left.
#[test]
fn the_synth_tab_is_in_the_tab_cycle_and_its_keys_step() {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Mixer;
    update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.side, Side::Synth);
    let second = state.catalog.shelf.entries()[1].name.clone();
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(synth_tab::selected(&state).unwrap().name, second);
    update(&mut state, Action::Op(Op::Bottom));
    let last = state.catalog.shelf.entries().last().unwrap().name.clone();
    assert_eq!(synth_tab::selected(&state).unwrap().name, last);
    let fx = update(&mut state, Action::Op(Op::Open));
    let tap = Bench::Tap {
        what: Struck::Instrument(last.clone()),
        note: synth_tab::LOW,
    };
    assert!(fx.contains(&Effect::Bench(tap)), "{fx:?}");
    let fx = update(&mut state, Action::Op(Op::SynthNote(0)));
    let held = Held::Key(0);
    let down = Bench::Down {
        instrument: last,
        note: 60.0,
        held,
    };
    assert!(fx.contains(&Effect::Bench(down)), "{fx:?}");
    update(&mut state, Action::Op(Op::SynthOctave(1)));
    let fx = update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.side, Side::Sequencer);
    assert!(fx.contains(&Effect::Bench(Bench::Up { held })), "{fx:?}");
}
