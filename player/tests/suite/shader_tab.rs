//! The Shader tab through the core and the window, in iced's simulator:
//! it is in the tab cycle after the Synth tab; its keys pick the presets
//! (searched by `/`), select, move and take out the stack's passes, keep
//! the look's edits under its id, discard them, set a preset back as built
//! and delete one of the user's own (both asked first), each answered by
//! the looks read again; undo and redo on the tab; a knob's slider moves
//! its knob and its driver's amount; the look in force is the tab's while
//! it shows; and on the GPU: the look draws over the backdrop, the same
//! look the same bytes, none the backdrop as it was.

use crate::common;

use std::sync::Arc;
use std::time::Instant;

use iced::mouse;
use iced::widget::Id;
use iced::{window, Point};
use jodel_looks::{presets, Driver, Look};
use jodeldiplom::core::book::Status;
use jodeldiplom::core::header::Ask;
use jodeldiplom::core::history::{Gesture, Scope};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::shader_tab::{self, KnobRef, Part, ShaderAction};
use jodeldiplom::core::{update, Action, Effect, Side, State};
use jodeldiplom::gui::backdrop::song_look::LookCue;
use jodeldiplom::gui::backdrop::{Cue, Visualiser};
use jodeldiplom::gui::pointer::Grab;
use jodeldiplom::gui::shader;
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::store::looks::{LookAnswered, LookJob, LooksRead};

use common::{hear, simulator, SIZE};

/// The Shader tab shown.
fn shader_tab() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Shader;
    state
}

/// The looks' writer, in a folder of its own: each job among the effects
/// done there and answered as the store answers it (the folder read again).
struct Disk(jodel_testkit::TempDir);

impl Disk {
    fn new(name: &str) -> Disk {
        Disk(jodel_testkit::TempDir::new(name))
    }

    /// The looks' jobs among `fx` done, each answered.
    fn run(&self, state: &mut State, fx: Vec<Effect>) {
        for e in fx {
            if let Effect::Look(job) = e {
                let read = LooksRead::after(job, &self.0.join("looks"));
                update(state, Action::LooksChanged(Box::new(read)));
            }
        }
    }

    /// `op` pressed, its jobs done.
    fn key(&self, state: &mut State, op: Op) {
        let fx = update(state, Action::Op(op));
        self.run(state, fx);
    }

    /// The looks on disk.
    fn kept(&self) -> Vec<Look> {
        jodeldiplom::store::looks::load_all(&self.0.join("looks"))
    }
}

/// The looks' jobs among `fx`.
fn jobs(fx: &[Effect]) -> Vec<LookJob> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Look(job) => Some(job.clone()),
            _ => None,
        })
        .collect()
}

/// The row of the look `id` in the list.
fn row(state: &State, id: &str) -> usize {
    (shader_tab::listed(state).iter())
        .position(|(_, l)| l.id == id)
        .unwrap()
}

/// What the status line says.
fn said(state: &State) -> Option<&str> {
    state.message.as_ref().map(|m| m.text.as_str())
}

/// Tab goes round to the Shader tab after the Themes tab; the look in force
/// is the tab's while it shows (none in the classic theme elsewhere); its
/// keys pick the presets one by one and by family, select, move and take
/// out the stack's passes; `/` searches the presets as it is typed, enter
/// keeps the search and picks the first found, esc clears it; a preset's
/// edits are kept under its id, as the user's edit over it.
#[test]
fn the_shader_tab_is_in_the_tab_cycle_and_its_keys_edit_the_stack() {
    let disk = Disk::new("shader-keys");
    let mut state = common::playing_state(120, 36);
    state.side = Side::Themes;
    assert_eq!(state.look(), None);
    update(&mut state, Action::Op(Op::ToggleSide));
    assert_eq!(state.side, Side::Shader);
    assert_eq!(state.look(), Some(&presets::all()[0]));
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(shader_tab::cursor(&state), Some(1));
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
    // Nothing edited, nothing kept; edited, kept under its id.
    let fx = update(&mut state, Action::Op(Op::ShaderKeep));
    assert!(jobs(&fx).is_empty());
    assert_eq!(said(&state), Some("noir has no edits to keep"));
    update(&mut state, Action::Op(Op::ShaderRemove));
    let edited = shader_tab::look(&state).clone();
    disk.key(&mut state, Op::ShaderKeep);
    assert_eq!(disk.kept(), std::slice::from_ref(&edited));
    assert_eq!(state.looks.status("noir"), Status::Kept);
    assert_eq!(state.looks.get("noir"), Some(&edited));
    assert!(shader_tab::kept(&state).is_empty(), "no look of its own");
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

/// A preset kept over is listed once, in its family, as kept; `del` asks
/// first, then sets it back as built (its file deleted, its edits dropped,
/// a step `ctrl+z` undoes: the edits come back, the file does not); as
/// built, `del` does nothing. Discard edits drops what is not kept.
#[test]
fn as_built_sets_a_preset_back_and_discard_drops_its_edits() {
    let disk = Disk::new("shader-as-built");
    let mut state = shader_tab();
    let was = state.clone();
    let fx = update(&mut state, Action::Op(Op::ShaderDelete));
    assert!(jobs(&fx).is_empty() && state.shader.prompt.is_none());
    assert_eq!(state.shader, was.shader);
    let noir = row(&state, "noir");
    update(&mut state, Action::Shader(ShaderAction::Pick(noir)));
    assert_eq!(shader_tab::removal(&state), None);
    update(&mut state, Action::Op(Op::ShaderRemove));
    disk.key(&mut state, Op::ShaderKeep);
    let ids: Vec<&str> = (shader_tab::listed(&state).iter())
        .map(|(_, l)| l.id.as_str())
        .filter(|id| *id == "noir")
        .collect();
    assert_eq!(ids, ["noir"], "listed once");
    assert!(!shader_tab::edited(&state, "noir"));
    // Edited again, the edit discarded: as kept.
    let kept = shader_tab::look(&state).clone();
    update(&mut state, Action::Op(Op::ShaderRemove));
    assert!(shader_tab::edited(&state, "noir"));
    update(&mut state, Action::Op(Op::ShaderDiscard));
    assert_eq!(shader_tab::look(&state), &kept);
    // As built: asked, esc leaves it; asked again, enter does it.
    update(&mut state, Action::Op(Op::ShaderRemove));
    update(&mut state, Action::Op(Op::ShaderDelete));
    assert!(shader_tab::confirming(&state));
    update(&mut state, Action::Op(Op::Back));
    assert!(!shader_tab::confirming(&state));
    update(&mut state, Action::Op(Op::ShaderDelete));
    let fx = update(&mut state, Action::Op(Op::Accept));
    assert_eq!(jobs(&fx), [LookJob::Revert("noir".into())]);
    disk.run(&mut state, fx);
    assert!(disk.kept().is_empty());
    assert_eq!(shader_tab::look(&state), presets::named("noir").unwrap());
    assert_eq!(shader_tab::cursor(&state), Some(noir));
    assert_eq!(said(&state), Some("noir as built"));
    assert_eq!(shader_tab::removal(&state), None);
    // Undone: the edits back, as an edit (the file stays gone).
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(state.looks.status("noir"), Status::Edited);
    assert_ne!(shader_tab::look(&state), presets::named("noir").unwrap());
}

/// A look of the user's own: Keep writes its edits in its file, `del`
/// deletes it, asked first (one of a preset's own id `my-noir` too: it is
/// the user's own); the next one listed is selected, the history forgets
/// it once its file is gone. A keep that fails is an edit again.
#[test]
fn a_look_of_your_own_is_kept_and_deleted() {
    let disk = Disk::new("shader-own");
    let mut state = shader_tab();
    let mine = Look {
        id: "my-noir".into(),
        ..presets::named("noir").unwrap().clone()
    };
    jodeldiplom::store::looks::save(&disk.0.join("looks"), &mine).unwrap();
    disk.run(
        &mut state,
        vec![Effect::Look(LookJob::Delete("none".into()))],
    );
    assert_eq!(shader_tab::kept(&state), [&mine]);
    update(&mut state, Action::Shader(ShaderAction::Pick(0)));
    assert_eq!(shader_tab::selected(&state), "my-noir");
    assert_eq!(shader_tab::removal(&state), Some(Ask::Delete));
    update(&mut state, Action::Op(Op::ShaderRemove));
    disk.key(&mut state, Op::ShaderKeep);
    let kept = shader_tab::look(&state).clone();
    assert_eq!(disk.kept(), std::slice::from_ref(&kept));
    assert_eq!(state.looks.status("my-noir"), Status::Kept);
    // A keep the store could not write: an edit again, said.
    update(&mut state, Action::Op(Op::ShaderRemove));
    let fx = update(&mut state, Action::Op(Op::ShaderKeep));
    let [LookJob::Keep(look)] = &jobs(&fx)[..] else {
        panic!("{fx:?}")
    };
    let failed = LooksRead {
        kept: disk.kept(),
        answered: Some(LookAnswered {
            job: LookJob::Keep(look.clone()),
            done: Err("The look my-noir was not kept: full".into()),
        }),
    };
    update(&mut state, Action::LooksChanged(Box::new(failed)));
    assert_eq!(state.looks.status("my-noir"), Status::KeptEdited);
    assert_eq!(shader_tab::look(&state), look);
    assert!(said(&state).is_some_and(|s| s.contains("not kept")));
    assert_eq!(depth(&state).0, 2);
    // Deleted, asked first: the next one listed selected, the history
    // forgets it once it is gone.
    update(&mut state, Action::Op(Op::ShaderDelete));
    let fx = update(&mut state, Action::Op(Op::Accept));
    assert_eq!(jobs(&fx), [LookJob::Delete("my-noir".into())]);
    assert_ne!(shader_tab::selected(&state), "my-noir");
    assert_eq!(depth(&state).0, 2, "not forgotten before it is gone");
    disk.run(&mut state, fx);
    assert!(disk.kept().is_empty());
    assert!(shader_tab::kept(&state).is_empty());
    assert_eq!(depth(&state), (0, 0), "its edits forgotten");
}

/// A look's file under a preset's id is listed once, in its family, as
/// the book has it.
#[test]
fn a_preset_kept_over_is_listed_once() {
    let mut state = shader_tab();
    let mut over = presets::named("noir").unwrap().clone();
    over.layers.pop();
    state.take_looks(LooksRead {
        kept: vec![over.clone()],
        answered: None,
    });
    let rows: Vec<(&str, &Look)> = (shader_tab::listed(&state).into_iter())
        .filter(|(_, l)| l.id == "noir")
        .collect();
    assert_eq!(rows.len(), 1);
    assert_ne!(rows[0].0, shader_tab::YOURS);
    assert_eq!(rows[0].1, &over);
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
    let mut gpu = match jodeldiplom::gui::present::Offscreen::new(false) {
        Ok(gpu) => gpu,
        Err(e) => {
            jodel_testkit::needs::no_gpu(e);
            return;
        }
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
    assert_eq!(shader_tab::cursor(&state), Some(row(&state, "noir")));
    assert_eq!(state.shader.layer, 2, "the pass it changed");
    assert_eq!(depth(&state), (0, 1));
    // A held search that hides noir: cleared by the redo, so the cursor is
    // on what it shows.
    update(&mut state, Action::Op(Op::Top));
    update(&mut state, Action::Op(Op::Filter));
    for c in "neon".chars() {
        update(&mut state, Action::Type(c));
    }
    update(&mut state, Action::Op(Op::Accept));
    assert_ne!(shader_tab::selected(&state), "noir");
    assert!(shader_tab::listed(&state)
        .iter()
        .all(|(_, l)| l.id != "noir"));
    update(&mut state, Action::Op(Op::Redo));
    assert_eq!(state.look(), Some(&softened));
    assert_eq!(state.shader.search, None, "the search that hid it cleared");
    assert_eq!(shader_tab::cursor(&state), Some(row(&state, "noir")));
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
    press(&mut state, ShaderAction::Removal);
    press(&mut state, ShaderAction::Confirm);
    assert_eq!(shader_tab::look(&state), &noir);
    update(&mut state, Action::Op(Op::Undo));
    assert_eq!(shader_tab::look(&state), &added, "as built undone");
}

/// Off the tab, the game draws its theme's preset as the user kept it (a
/// keep over it), not as built; set back as built, as built again. An
/// edit not kept is the tab's alone.
#[test]
fn the_game_draws_the_theme_s_preset_as_kept() {
    use jodeldiplom::theme::Theme;
    let disk = Disk::new("shader-theme-look");
    let mut state = on_noir();
    let theme: &'static Theme = Box::leak(Box::new(Theme {
        look: Some("noir"),
        ..Theme::PLAIN
    }));
    state.config.karaoke_theme = theme;
    let noir = presets::named("noir").unwrap();
    press(&mut state, ShaderAction::Remove(0));
    let edited = shader_tab::look(&state).clone();
    let away = |state: &mut State| update(state, Action::ShowSide(Side::Queue));
    let back = |state: &mut State| update(state, Action::ShowSide(Side::Shader));
    away(&mut state);
    assert_eq!(state.look(), Some(noir), "an edit not kept is the tab's");
    back(&mut state);
    disk.key(&mut state, Op::ShaderKeep);
    away(&mut state);
    assert_eq!(state.look(), Some(&edited), "kept over the preset");
    back(&mut state);
    update(&mut state, Action::Op(Op::ShaderDelete));
    disk.key(&mut state, Op::Accept);
    away(&mut state);
    assert_eq!(state.look(), Some(noir), "as built again");
}
