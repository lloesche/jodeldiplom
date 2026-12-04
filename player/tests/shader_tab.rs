//! The Shader tab through the core and the window, in iced's simulator:
//! it is in the tab cycle after the Synth tab; its keys pick the presets
//! (searched by `/`), select, move and take out the stack's passes, keep
//! the stack as the user's own and put it back as built
//! (one kept deleted, its built-in one again); a knob's slider moves
//! its knob and its driver's amount; the look in force is the tab's while
//! it shows; and on the GPU: the look draws over the backdrop, the same
//! look the same bytes, none the backdrop as it was.

mod common;

use std::sync::Arc;
use std::time::Instant;

use iced::mouse;
use iced::widget::Id;
use iced::{window, Point};
use jodel_looks::{presets, Driver, Look};
use jodeldiplom::core::history::{Gesture, Scope};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::shader_tab::{self, KnobRef, Part, ShaderAction};
use jodeldiplom::core::{update, Action, Effect, Side, State};
use jodeldiplom::gui::backdrop::song_look::LookCue;
use jodeldiplom::gui::backdrop::{Cue, Visualiser};
use jodeldiplom::gui::pointer::Grab;
use jodeldiplom::gui::shader;
use jodeldiplom::gui::window::{Gui, Message};

use common::{hear, simulator, SIZE};

/// The Shader tab shown.
fn shader_tab() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Shader;
    state
}

/// Tab goes round to the Shader tab after the Themes tab; the look in force
/// is the tab's while it shows (none in the classic theme elsewhere); its
/// keys pick the presets one by one and by family, select, move and take
/// out the stack's passes; `/` searches the presets as it is typed, enter
/// keeps the search and picks the first found, esc clears it; the stack
/// is kept as the user's own, under an id of its own.
#[test]
fn the_shader_tab_is_in_the_tab_cycle_and_its_keys_edit_the_stack() {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Themes;
    assert_eq!(state.look(), None);
    update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.side, Side::Shader);
    assert_eq!(state.look(), Some(&presets::all()[0]));
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(state.shader.preset, 1);
    assert_eq!(state.look(), Some(&presets::all()[1]));
    // The stack's passes: the next selected, moved earlier, taken out.
    let before: Vec<String> = shader_tab::look(&state)
        .layers
        .iter()
        .map(|l| l.pass.clone())
        .collect();
    update(&mut state, Action::Op(Op::ShaderLayer(1)));
    assert_eq!(state.shader.layer, 1);
    update(&mut state, Action::Op(Op::ShaderMove(-1)));
    let moved: Vec<String> = shader_tab::look(&state)
        .layers
        .iter()
        .map(|l| l.pass.clone())
        .collect();
    assert_eq!((&moved[0], &moved[1]), (&before[1], &before[0]));
    assert_eq!(state.shader.layer, 0);
    update(&mut state, Action::Op(Op::ShaderRemove));
    assert_eq!(shader_tab::look(&state).layers.len(), before.len() - 1);
    // The search, typed.
    update(&mut state, Action::Op(Op::Filter));
    for c in "noir".chars() {
        update(&mut state, Action::Type(c));
    }
    let found: Vec<&str> = shader_tab::listed(&state)
        .iter()
        .map(|(_, l)| l.id.as_str())
        .collect();
    assert_eq!(found, ["noir"]);
    update(&mut state, Action::Op(Op::Accept));
    assert_eq!(shader_tab::look(&state).id, "noir");
    update(&mut state, Action::Op(Op::Back));
    assert_eq!(state.shader.search, None);
    // Kept.
    let fx = update(&mut state, Action::Op(Op::ShaderKeep));
    let kept = fx.iter().find_map(|e| match e {
        Effect::KeepLook(l) => Some(l.clone()),
        _ => None,
    });
    let kept = kept.expect("kept");
    assert_eq!(kept.id, "my-noir");
    assert_eq!(shader_tab::kept(&state), vec![&kept]);
    assert_eq!(shader_tab::listed(&state)[0], (shader_tab::YOURS, &kept));
    // The tab left, the look in force is the theme's again (Classic has
    // none; a song has no look of its own).
    update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.look(), None);
}

/// A knob's driver steps round (none, then every driver) and its amount
/// is set by its slider; a pass added goes after the one selected.
#[test]
fn a_knob_s_driver_is_chosen_and_a_pass_added() {
    let mut state = shader_tab();
    let act = |s: &mut State, a| update(s, Action::Shader(a));
    let noir = (shader_tab::listed(&state).iter())
        .position(|(_, l)| l.id == "noir")
        .unwrap();
    act(&mut state, ShaderAction::Pick(noir));
    assert_eq!(shader_tab::look(&state).id, "noir");
    act(&mut state, ShaderAction::Layer(2));
    let (_, layer, pass) = shader_tab::layer(&state).unwrap();
    assert_eq!(pass.name, "grain");
    let natural = shader_tab::drive(layer, pass, 0);
    assert_eq!(natural, Some((Driver::Bass, 0.8)), "the pass's own");
    act(&mut state, ShaderAction::Driver { slot: 0, by: 1 });
    let (_, layer, pass) = shader_tab::layer(&state).unwrap();
    let next = Driver::ALL[Driver::Bass as usize + 1];
    assert_eq!(shader_tab::drive(layer, pass, 0), Some((next, 0.8)));
    act(
        &mut state,
        ShaderAction::Set {
            at: KnobRef {
                slot: 0,
                part: Part::Amount,
            },
            share: 0.0,
        },
    );
    let (_, layer, pass) = shader_tab::layer(&state).unwrap();
    assert_eq!(shader_tab::drive(layer, pass, 0), Some((next, -1.0)));
    act(&mut state, ShaderAction::SlideEnd);
    act(&mut state, ShaderAction::Add("snow"));
    let look = shader_tab::look(&state);
    assert_eq!(look.layers[3].pass, "snow");
    assert_eq!(state.shader.layer, 3);
    assert!(look.check().notes.is_empty());
}

/// The looks `del` deletes, from what it says.
fn forgotten(fx: &[Effect]) -> Vec<String> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::ForgetLook(id) => Some(id.clone()),
            _ => None,
        })
        .collect()
}

/// `del` puts a built-in preset edited back exactly as built; as built,
/// with nothing kept, it can do nothing and does nothing.
#[test]
fn as_built_drops_a_preset_s_edits_and_is_off_when_there_are_none() {
    let mut state = shader_tab();
    assert!(!shader_tab::revertible(&state), "the first preset as built");
    let was = state.clone();
    let fx = update(&mut state, Action::Op(Op::ShaderAsBuilt));
    assert!(forgotten(&fx).is_empty());
    assert_eq!(state.shader, was.shader);
    let noir = (shader_tab::listed(&state).iter())
        .position(|(_, l)| l.id == "noir")
        .unwrap();
    update(&mut state, Action::Shader(ShaderAction::Pick(noir)));
    assert!(!shader_tab::revertible(&state));
    update(&mut state, Action::Op(Op::ShaderRemove));
    assert!(shader_tab::revertible(&state));
    let fx = update(&mut state, Action::Op(Op::ShaderAsBuilt));
    assert!(forgotten(&fx).is_empty());
    assert_eq!(shader_tab::look(&state), presets::named("noir").unwrap());
    assert_eq!(state.shader.preset, noir);
    let said = state.message.as_ref().map(|m| m.text.as_str());
    assert_eq!(said, Some("noir as built"));
    assert!(!shader_tab::revertible(&state));
}

/// `del` on a preset of the user's own deletes it (from the list, and the
/// data folder through the store) and the stack is the built-in preset it
/// was kept from (`my-noir` and `my-noir-2` are noir's), else the first.
#[test]
fn as_built_deletes_a_kept_preset_and_goes_back_to_its_built_in_one() {
    let mut state = shader_tab();
    let noir = (shader_tab::listed(&state).iter())
        .position(|(_, l)| l.id == "noir")
        .unwrap();
    update(&mut state, Action::Shader(ShaderAction::Pick(noir)));
    update(&mut state, Action::Op(Op::ShaderRemove));
    update(&mut state, Action::Op(Op::ShaderKeep));
    update(&mut state, Action::Op(Op::ShaderAsBuilt));
    assert!(
        shader_tab::kept(&state).is_empty(),
        "the edits kept, then deleted"
    );
    // Kept twice: my-noir, then my-noir-2.
    for _ in 0..2 {
        update(&mut state, Action::Op(Op::ShaderRemove));
        update(&mut state, Action::Op(Op::ShaderKeep));
        let at = (shader_tab::listed(&state).iter())
            .position(|(_, l)| l.id == "noir")
            .unwrap();
        update(&mut state, Action::Shader(ShaderAction::Pick(at)));
    }
    let ids: Vec<&str> = (shader_tab::kept(&state).iter())
        .map(|l| l.id.as_str())
        .collect();
    assert_eq!(ids, ["my-noir", "my-noir-2"]);
    for id in ["my-noir", "my-noir-2"] {
        update(&mut state, Action::Shader(ShaderAction::Pick(0)));
        assert_eq!(shader_tab::look(&state).id, id);
        assert!(shader_tab::revertible(&state), "a kept one, as kept");
        let fx = update(&mut state, Action::Op(Op::ShaderAsBuilt));
        assert_eq!(forgotten(&fx), [id]);
        assert!(shader_tab::kept(&state).iter().all(|l| l.id != id));
        assert_eq!(shader_tab::look(&state), presets::named("noir").unwrap());
        let listed = shader_tab::listed(&state);
        assert_eq!(listed[state.shader.preset].1.id, "noir");
        let said = state.message.as_ref().map(|m| m.text.clone());
        assert_eq!(said, Some(format!("{id} deleted; back to noir as built")));
    }
    assert!(shader_tab::kept(&state).is_empty());
    // Kept from no preset: the first preset.
    let own = Look {
        id: "my-made-up".into(),
        ..presets::named("noir").unwrap().clone()
    };
    state.looks = state.looks.reloaded(vec![own]);
    state.shader.selected = Some("my-made-up".into());
    let fx = update(&mut state, Action::Op(Op::ShaderAsBuilt));
    assert_eq!(forgotten(&fx), ["my-made-up"]);
    assert!(shader_tab::kept(&state).is_empty());
    assert_eq!(shader_tab::look(&state), &presets::all()[0]);
    assert!(!shader_tab::revertible(&state));
}

/// A knob's slider takes a press (the knob there, held); the pointer then
/// moves it from anywhere; let go, it is no longer held.
#[test]
fn a_shader_slider_moves_its_knob() {
    let Some(mut gui) = common::open_with(|| {
        let mut gui = Gui::headless(common::window_player("shader-tab", None));
        hear(&mut gui, iced::Event::Window(window::Event::Resized(SIZE)));
        hear(&mut gui, iced::Event::Window(window::Event::Rescaled(1.0)));
        gui
    }) else {
        return;
    };
    let mut state = shader_tab();
    state.shader.selected = Some("noir".into());
    state.shader.layer = 2;
    gui.show(state);
    let _ = gui.update(Message::Frame(Instant::now()));
    let knob = KnobRef {
        slot: 0,
        part: Part::Value,
    };
    let id: Id = shader::knob_id(knob).into();
    let track = simulator(&gui).find(id).unwrap().bounds();
    let mut sim = simulator(&gui);
    sim.point_at(Point::new(track.x + track.width - 0.5, track.center_y()));
    sim.simulate([iced::Event::Mouse(mouse::Event::ButtonPressed(
        mouse::Button::Left,
    ))]);
    let pressed: Vec<Message> = sim.into_messages().collect();
    assert!(
        matches!(&pressed[..], [Message::Grab(Grab::ShaderKnob(k, b), _)] if *k == knob && *b == track),
        "{pressed:?}"
    );
    for m in pressed {
        let _ = gui.update(m);
    }
    let amount = |g: &Gui| {
        let s = g.state().unwrap();
        let (_, layer, pass) = shader_tab::layer(s).unwrap();
        shader_tab::value(layer, pass, 0)
    };
    assert_eq!(gui.state().unwrap().shader.dragging, Some(knob));
    assert!((amount(&gui) - 1.0).abs() < 0.01, "{}", amount(&gui));
    hear(
        &mut gui,
        iced::Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(2.0, 300.0),
        }),
    );
    assert_eq!(amount(&gui), 0.0);
    hear(
        &mut gui,
        iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
    );
    assert_eq!(gui.state().unwrap().shader.dragging, None);
}

/// On the GPU: the backdrop without a look, then with the noir look over
/// it (another picture: grey), the same look again (the same bytes), and
/// without one again (the backdrop as it was, byte for byte).
#[test]
fn a_look_draws_over_the_backdrop_and_none_leaves_it_as_it_was() {
    let Some(_gpu) = common::gpu() else { return };
    let Ok(mut gpu) = jodeldiplom::gui::present::Offscreen::new(false) else {
        eprintln!("no GPU: skipped");
        return;
    };
    let (w, h) = (320u32, 180u32);
    let noir = Arc::new(presets::named("noir").unwrap().check());
    let curves = Arc::new(jodel_looks::demo::Song::new(30.0, 120.0).curves());
    let frame = |look: Option<&Arc<jodel_looks::Checked>>,
                 gpu: &mut jodeldiplom::gui::present::Offscreen| {
        let mut v = Visualiser::default();
        let mut last = None;
        for f in 0..3 {
            let t = 5.0 + f64::from(f) / 60.0;
            let cue = Cue {
                look: look.map(|l| LookCue {
                    look: Arc::clone(l),
                    strength: 1.0,
                    t,
                    signals: curves.at(t),
                    curves: Some(Arc::clone(&curves)),
                    seed: jodel_looks::seed(&l.id, "a song"),
                    band: Some((0.68, 0.86)),
                }),
                ..Cue::default()
            };
            last = Some(v.step(&cue, (w, h), 1.0 / 60.0));
        }
        gpu.set_backdrop(last.as_ref(), w, h);
        gpu.set_stage(None, w, h);
        gpu.show_frame(w, h).expect("a frame")
    };
    let plain = frame(None, &mut gpu);
    let looked = frame(Some(&noir), &mut gpu);
    assert_ne!(plain, looked);
    let grey = looked.iter().all(|p| {
        let (r, g, b) = ((p >> 16) & 255, (p >> 8) & 255, p & 255);
        r.abs_diff(g) <= 6 && g.abs_diff(b) <= 6
    });
    assert!(grey, "noir is black and white");
    assert_eq!(
        frame(Some(&noir), &mut gpu),
        looked,
        "the same look, the same bytes"
    );
    assert_eq!(frame(None, &mut gpu), plain, "none: the backdrop as it was");
}

/// The Shader tab on noir, its grain (the third pass) selected.
fn on_noir() -> State {
    let mut state = shader_tab();
    let noir = (shader_tab::listed(&state).iter())
        .position(|(_, l)| l.id == "noir")
        .unwrap();
    update(&mut state, Action::Shader(ShaderAction::Pick(noir)));
    update(&mut state, Action::Shader(ShaderAction::Layer(2)));
    state
}

/// `what` done on the tab in a press of its own, then let go of.
fn press(state: &mut State, what: ShaderAction) {
    update(state, Action::Gesture(Gesture::Press));
    update(state, Action::Shader(what));
    update(state, Action::Gesture(Gesture::Release));
}

/// How many steps the Shader tab can undo, and redo.
fn depth(state: &State) -> (usize, usize) {
    state.history.depth(Scope::Shader)
}

/// Each edit of the stack is one step of the tab's history: a driver
/// stepped, a pass added, one moved, one taken out, a slider's drag (however
/// far it goes), a key's repeats; picking and selecting are none. An edit
/// is the look's own in the book: it stays while another is picked, and
/// the list marks it.
#[test]
fn each_shader_edit_is_one_step() {
    let mut state = on_noir();
    press(&mut state, ShaderAction::Driver { slot: 0, by: 1 });
    press(&mut state, ShaderAction::Add("snow"));
    press(&mut state, ShaderAction::Move(3, -1));
    press(&mut state, ShaderAction::Remove(0));
    assert_eq!(depth(&state), (4, 0));
    update(&mut state, Action::Gesture(Gesture::Hold));
    for share in [0.1, 0.5, 0.9] {
        let at = KnobRef {
            slot: 0,
            part: Part::Value,
        };
        update(&mut state, Action::Shader(ShaderAction::Set { at, share }));
    }
    update(&mut state, Action::Shader(ShaderAction::SlideEnd));
    update(&mut state, Action::Gesture(Gesture::Release));
    assert_eq!(depth(&state), (5, 0), "one drag, one step");
    for _ in 0..3 {
        update(&mut state, Action::Gesture(Gesture::KeyDown));
        update(&mut state, Action::Op(Op::ShaderMove(1)));
    }
    update(&mut state, Action::Gesture(Gesture::KeyUp));
    assert_eq!(depth(&state), (6, 0), "a key held, one step");
    let edited = shader_tab::look(&state).clone();
    press(&mut state, ShaderAction::Layer(0));
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(depth(&state), (6, 0), "picking is no step");
    assert!(shader_tab::edited(&state, "noir"));
    assert_eq!(state.looks.get("noir"), Some(&edited));
    let outline = jodeldiplom::gui::shader::outline(&state);
    assert!(outline.contains("noir"), "{outline}");
}

/// Undo puts the look back and selects it again, and the pass it
/// changed, wherever the tab is; redo does it again. The look in force
/// follows each.
#[test]
fn undo_and_redo_restore_the_look_and_select_it() {
    let mut state = on_noir();
    let noir = shader_tab::look(&state).clone();
    let soft = KnobRef {
        slot: 0,
        part: Part::Value,
    };
    press(
        &mut state,
        ShaderAction::Set {
            at: soft,
            share: 0.0,
        },
    );
    let softened = shader_tab::look(&state).clone();
    assert_ne!(softened, noir);
    // Elsewhere: the first preset, its first pass.
    update(&mut state, Action::Op(Op::Top));
    assert_ne!(shader_tab::look(&state).id, "noir");
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(shader_tab::look(&state), &noir);
    assert_eq!(state.look(), Some(&noir));
    assert_eq!(shader_tab::selected(&state), "noir");
    let listed = shader_tab::listed(&state);
    assert_eq!(listed[state.shader.preset].1.id, "noir");
    assert_eq!(state.shader.layer, 2, "the pass it changed");
    assert_eq!(depth(&state), (0, 1));
    update(&mut state, Action::Op(Op::Top));
    update(&mut state, Action::Op(Op::Redo));
    assert_eq!(state.look(), Some(&softened));
    assert_eq!(state.shader.layer, 2);
    assert!(!shader_tab::edited(&state, presets::all()[0].id.as_str()));
}

/// A pass added, then one taken out: each undone, the stack as it was and
/// the pass that came back selected; As built is a step too.
#[test]
fn a_pass_added_or_taken_out_is_undone() {
    let mut state = on_noir();
    let noir = shader_tab::look(&state).clone();
    press(&mut state, ShaderAction::Add("snow"));
    let added = shader_tab::look(&state).clone();
    assert_eq!(added.layers.len(), noir.layers.len() + 1);
    press(&mut state, ShaderAction::Remove(1));
    assert_eq!(shader_tab::look(&state).layers.len(), noir.layers.len());
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(shader_tab::look(&state), &added);
    assert_eq!(state.shader.layer, 1, "the pass taken out, back");
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(shader_tab::look(&state), &noir);
    let snow = added.layers.iter().position(|l| l.pass == "snow").unwrap();
    assert_eq!(snow, 3, "added after the grain");
    let at = snow.min(noir.layers.len() - 1);
    assert_eq!(state.shader.layer, at, "where the pass added was");
    update(&mut state, Action::Op(Op::Redo));
    press(&mut state, ShaderAction::AsBuilt);
    assert_eq!(shader_tab::look(&state), &noir);
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(shader_tab::look(&state), &added, "as built undone");
}

/// Keeping a preset's edits as the user's own takes them from the preset
/// (a step: undone, they are back on it); a kept one deleted is forgotten
/// by the history.
#[test]
fn keep_takes_the_edits_and_a_deletion_is_forgotten() {
    let mut state = on_noir();
    press(&mut state, ShaderAction::Remove(0));
    let edited = shader_tab::look(&state).clone();
    update(&mut state, Action::Op(Op::ShaderKeep));
    assert_eq!(shader_tab::selected(&state), "my-noir");
    assert!(!shader_tab::edited(&state, "noir"));
    press(&mut state, ShaderAction::Remove(0));
    assert_eq!(depth(&state), (3, 0));
    update(&mut state, Action::Op(Op::ShaderAsBuilt));
    assert_eq!(shader_tab::selected(&state), "noir");
    assert_eq!(depth(&state), (2, 0), "my-noir's edit forgotten");
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(state.looks.get("noir"), Some(&edited));
}
