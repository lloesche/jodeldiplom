//! The Story tab through the core: it is last in the tab cycle; its views
//! are the picture, its depth and each maker's Gaussians; its keys step
//! the scenes, the views and the songs whose story is made, and set the
//! viewer's camera; the pointer's drags turn it and move it across, the
//! wheel moves it in, never held to the game's turn; the song's story is
//! asked to be read once (again once it is made), and a read for another
//! song is not shown; a story drawn but not taken apart yet shows its
//! scenes, their depth said to wait. A real song's story in the player's data folder (or
//! the song's folder `JODEL_STORY_SONG` names) is read whole as the tab
//! reads it, and its first scene's Gaussians as the backdrop draws them.

use crate::common;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use jodeldiplom::core::keymap::{self, Key, Meaning, Op};
use jodeldiplom::core::story_tab::{self, Orbit, StoryAction, View, PITCH_ACROSS, YAW_ACROSS};
use jodeldiplom::core::{update, Action, Effect, Side, State, StoryFact};
use jodeldiplom::work::scenes::splats::Maker;
use jodeldiplom::work::scenes::Scenes;

/// The Story tab shown, songs queued, the third playing.
fn story_tab() -> State {
    let mut state = common::playing_state(120, 36);
    state.side = Side::Story;
    state
}

/// The queued song at `i` with its story made.
fn made(state: &mut State, i: usize) -> PathBuf {
    let path = state.queue.paths[i].clone();
    let facts = state.facts.entry(path.clone()).or_default();
    facts.story = Some(StoryFact::Made);
    path
}

fn act(state: &mut State, a: StoryAction) -> Vec<Effect> {
    update(state, Action::Story(a))
}

fn reads(fx: &[Effect]) -> Vec<&PathBuf> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::ReadStory(p) => Some(p),
            _ => None,
        })
        .collect()
}

#[test]
fn the_story_tab_is_last_in_the_cycle_and_its_views_follow_the_makers() {
    assert_eq!(Side::ALL.last(), Some(&Side::Story));
    assert_eq!(Side::Story.label(), "Story");
    assert!(Side::Story.wide());
    let views = View::all();
    assert_eq!(views[..2], [View::Picture, View::Depth]);
    let makers: Vec<Maker> = views[2..].iter().filter_map(|v| v.maker()).collect();
    assert_eq!(makers, Maker::ALL);
    assert_eq!(View::Picture.label(), "FLUX.2 klein");
    assert_eq!(View::Gaussians(Maker::Sharp).label(), "SHARP");
}

#[test]
fn its_keys_step_scenes_and_views_and_set_the_camera() {
    let mut state = story_tab();
    let key = |state: &State, k: Key| keymap::lookup(state, k);
    assert_eq!(
        key(&state, Key::ch(']')),
        Some(Meaning::Op(Op::StoryView(1)))
    );
    assert_eq!(key(&state, Key::ch('0')), Some(Meaning::Op(Op::StoryReset)));
    assert_eq!(
        key(&state, Key::ch('=')),
        Some(Meaning::Op(Op::StoryWidest(1)))
    );
    assert_eq!(key(&state, Key::ch('h')), Some(Meaning::Op(Op::StoryHoles)));
    // The views go round.
    let n = View::all().len();
    for _ in 0..n - 1 {
        update(&mut state, Action::Op(Op::StoryView(1)));
    }
    assert_eq!(state.story_tab.view, *View::all().last().unwrap());
    update(&mut state, Action::Op(Op::StoryView(1)));
    assert_eq!(state.story_tab.view, View::Picture);
    update(&mut state, Action::Op(Op::StoryView(-1)));
    assert_eq!(state.story_tab.view, *View::all().last().unwrap());
    // The game's widest turn, then back at the picture's camera.
    update(&mut state, Action::Op(Op::StoryWidest(1)));
    assert_eq!(state.story_tab.camera.yaw, 5.0);
    assert_eq!(state.story_tab.camera.turn(), 1.0);
    update(&mut state, Action::Op(Op::StoryWidest(-1)));
    assert_eq!(state.story_tab.camera.turn(), -1.0);
    update(&mut state, Action::Op(Op::StoryReset));
    assert_eq!(state.story_tab.camera, Orbit::default());
    update(&mut state, Action::Op(Op::StoryHoles));
    assert!(state.story_tab.holes);
    // No story read: the scenes stay at the first.
    update(&mut state, Action::Op(Op::Down));
    assert_eq!(state.story_tab.scene, 0);
}

#[test]
fn drags_turn_and_move_the_camera_and_the_wheel_moves_it_in_unheld() {
    let mut state = story_tab();
    act(&mut state, StoryAction::Hold { pan: false });
    act(&mut state, StoryAction::Drag([0.5, 0.25]));
    act(&mut state, StoryAction::Drag([1.0, 0.5]));
    let c = state.story_tab.camera;
    // Measured from the press, not added up; far past the game's turn.
    assert_eq!(c.yaw, -YAW_ACROSS);
    assert_eq!(c.pitch, 0.5 * PITCH_ACROSS);
    assert!(c.turn().abs() > 1.0);
    act(&mut state, StoryAction::Release);
    act(&mut state, StoryAction::Drag([1.0, 1.0]));
    assert_eq!(
        state.story_tab.camera, c,
        "a drag with nothing held moves nothing"
    );
    act(&mut state, StoryAction::Hold { pan: true });
    act(&mut state, StoryAction::Drag([0.1, -0.2]));
    act(&mut state, StoryAction::Release);
    assert_eq!(state.story_tab.camera.pan, [0.1, -0.2]);
    assert_eq!(state.story_tab.camera.yaw, c.yaw);
    for _ in 0..3 {
        act(&mut state, StoryAction::Dolly(1));
    }
    assert!((state.story_tab.camera.dolly - 0.15).abs() < 1e-6);
    for _ in 0..100 {
        act(&mut state, StoryAction::Dolly(1));
    }
    assert!(
        state.story_tab.camera.dolly < 1.0,
        "never past the middle depth"
    );
    act(&mut state, StoryAction::Dolly(-100));
    assert!(state.story_tab.camera.dolly < -4.0, "back as far as asked");
    // A drag held is let go of once the tab is left.
    act(&mut state, StoryAction::Hold { pan: false });
    update(&mut state, Action::ShowSide(Side::Queue));
    assert!(state.story_tab.held.is_none());
}

/// Safe asks for the scene's limits where none are measured, then holds
/// each move within them; a camera whose frame measured too bad as a
/// whole goes back to the last that did not; moved in or out, the limits
/// are measured again.
#[test]
fn safe_holds_the_camera_to_the_scene_s_limits() {
    use jodeldiplom::core::story_limits::{Limits, THRESHOLD};
    let mut state = story_tab();
    state.story_tab.view = View::Gaussians(Maker::Sharp);
    let key = story_tab::scene_key(&state).expect("a scene shown");
    act(&mut state, StoryAction::Safe);
    update(&mut state, Action::Tick(1));
    assert_eq!(state.story_tab.measuring, Some(key.clone()));
    let limits = Limits {
        least: [-5.0, -2.0, -0.1, -0.05, -0.2],
        most: [8.0, 3.0, 0.1, 0.1, 0.3],
        dolly: 0.0,
        rest: 0.01,
        from: 0.01,
    };
    act(&mut state, StoryAction::Limits(key.clone(), limits, 200.0));
    assert!(state.story_tab.measuring.is_none());
    act(&mut state, StoryAction::Hold { pan: false });
    act(&mut state, StoryAction::Drag([-10.0, -10.0]));
    let held = state.story_tab.camera;
    assert_eq!((held.yaw, held.pitch), (8.0, -2.0), "each move on its own");
    act(
        &mut state,
        StoryAction::Scored(held, 0.01 + 0.5 * THRESHOLD),
    );
    assert_eq!(state.story_tab.fine, Some(held));
    act(&mut state, StoryAction::Drag([-0.01, 0.0]));
    let worse = state.story_tab.camera;
    assert_ne!(worse, held);
    act(
        &mut state,
        StoryAction::Scored(worse, 0.01 + 2.0 * THRESHOLD),
    );
    assert_eq!(state.story_tab.camera, held, "back to the last fine");
    act(&mut state, StoryAction::Release);
    act(&mut state, StoryAction::Dolly(1));
    assert_eq!(
        state.story_tab.measuring,
        Some(key),
        "moved in: measured again"
    );
}

#[test]
fn the_songs_story_is_read_once_again_once_made_and_only_its_own_shown() {
    let mut state = common::playing_state(120, 36);
    // Not shown: nothing read.
    let fx = update(&mut state, Action::Tick(1));
    assert!(reads(&fx).is_empty());
    let fx = update(&mut state, Action::ShowSide(Side::Story));
    let song = story_tab::song(&state).unwrap().to_path_buf();
    assert_eq!(reads(&fx), [&song]);
    assert!(reads(&update(&mut state, Action::Tick(2))).is_empty());
    // A scene drawn this run: read again, its story shown before it is made.
    let scene = jodeldiplom::core::prep::Story::Scene {
        index: 0,
        of: 2,
        picture: std::sync::Arc::new(image::RgbaImage::new(4, 2)),
    };
    let mut fx = update(
        &mut state,
        Action::Heard {
            path: song.clone(),
            part: jodeldiplom::core::Heard::Story(scene),
        },
    );
    fx.extend(update(&mut state, Action::Tick(2)));
    assert_eq!(reads(&fx), [&song]);
    let i = state.queue.paths.iter().position(|p| *p == song).unwrap();
    made(&mut state, i);
    assert_eq!(reads(&update(&mut state, Action::Tick(3))), [&song]);
    // A read for another song is kept but not shown.
    let other = state.queue.paths[(i + 1) % state.queue.paths.len()].clone();
    update(
        &mut state,
        Action::StoryRead(other, Err("no scenes drawn for it".into())),
    );
    assert!(story_tab::inspected(&state).is_none());
    assert_eq!(
        story_tab::missing(&state).as_deref(),
        Some("Reading its story...")
    );
    update(
        &mut state,
        Action::StoryRead(song, Err("no scenes drawn for it".into())),
    );
    assert_eq!(
        story_tab::missing(&state).as_deref(),
        Some("No story to show: no scenes drawn for it")
    );
}

/// The song's moods are asked to be read as the tab shows it, again once
/// they are heard whole this run; a read for another song is not shown;
/// they are the last view, and said in the tab's outline.
#[test]
fn the_songs_moods_are_read_once_again_once_heard_and_only_its_own_shown() {
    use jodeldiplom::core::prep::{MoodsSoFar, Story};
    use jodeldiplom::core::Heard;
    use jodeldiplom::work::moods::{panel::Panel, words, Moods};
    let mood_reads = |fx: &[Effect]| -> Vec<PathBuf> {
        (fx.iter())
            .filter_map(|e| match e {
                Effect::ReadMoods(p, _) => Some(p.clone()),
                _ => None,
            })
            .collect()
    };
    assert_eq!(View::all().last(), Some(&View::Moods));
    let mut state = common::playing_state(120, 36);
    let fx = update(&mut state, Action::ShowSide(Side::Story));
    let song = story_tab::song(&state).unwrap().to_path_buf();
    assert_eq!(mood_reads(&fx), std::slice::from_ref(&song));
    assert!(mood_reads(&update(&mut state, Action::Tick(2))).is_empty());
    let heard = |done| MoodsSoFar {
        done,
        of: 3,
        ..MoodsSoFar::default()
    };
    let mut fx = Vec::new();
    for done in [1, 3] {
        fx.extend(update(
            &mut state,
            Action::Heard {
                path: song.clone(),
                part: Heard::Story(Story::Moods(std::sync::Arc::new(heard(done)))),
            },
        ));
    }
    fx.extend(update(&mut state, Action::Tick(3)));
    assert_eq!(
        mood_reads(&fx),
        std::slice::from_ref(&song),
        "once, when all are heard"
    );
    let embedding = |k: usize| {
        let v: Vec<f32> = (0..words::DIM)
            .map(|i| ((i + 7 * k) as f32).sin())
            .collect();
        jodel_gpu::clap::normalised(v)
    };
    let spans = [(0.0, 10.0), (5.0, 10.0), (10.0, 10.0)];
    let moods = Moods::of(words::table(), &spans, (0..3).map(embedding).collect());
    let panel = std::sync::Arc::new(Panel::of(&moods, &[8.0]).unwrap());
    assert_eq!(panel.sections.len(), 2);
    assert_eq!((panel.sections[0].to, panel.sections[1].to), (8.0, 20.0));
    let other = state.queue.paths[0].clone();
    assert_ne!(other, song);
    update(&mut state, Action::MoodsRead(other, Some(panel.clone())));
    assert!(story_tab::moods(&state).is_none());
    assert_eq!(
        story_tab::moods_missing(&state),
        Some("Reading its moods...")
    );
    update(&mut state, Action::MoodsRead(song.clone(), None));
    assert_eq!(
        story_tab::moods_missing(&state),
        Some("Its moods are not heard yet")
    );
    update(&mut state, Action::MoodsRead(song, Some(panel.clone())));
    assert_eq!(story_tab::moods(&state), Some(&panel));
    let outline = jodeldiplom::gui::story::outline(&state);
    assert!(
        outline.contains(&format!("middle {}", panel.middle())),
        "{outline}"
    );
    assert!(outline.contains("  0:00-0:08 "), "{outline}");
}
#[test]
fn page_keys_go_through_the_songs_whose_story_is_made() {
    let mut state = story_tab();
    update(&mut state, Action::Op(Op::PageDown));
    assert!(state.story_tab.picked.is_none(), "none made: none picked");
    let a = made(&mut state, 0);
    let b = made(&mut state, 3);
    update(&mut state, Action::Op(Op::PageDown));
    assert_eq!(story_tab::song(&state), Some(a.as_path()));
    let fx = update(&mut state, Action::Op(Op::PageDown));
    assert_eq!(story_tab::song(&state), Some(b.as_path()));
    assert_eq!(reads(&fx), [&b]);
    update(&mut state, Action::Op(Op::PageDown));
    assert_eq!(story_tab::song(&state), Some(a.as_path()), "round");
    update(&mut state, Action::Op(Op::PageUp));
    assert_eq!(story_tab::song(&state), Some(b.as_path()));
}

/// A real song's story whose first scene has SHARP's Gaussians kept: the
/// song's folder `JODEL_STORY_SONG` names, else the first such in the
/// player's data folder (none: skipped, or failed where
/// `JODEL_REQUIRE_MODELS=1` asks for one: `jodel_testkit::needs::song`).
fn story_song() -> Option<PathBuf> {
    let what = "a story whose first scene has SHARP's Gaussians kept";
    jodel_testkit::needs::song("JODEL_STORY_SONG", what, |folder| {
        let dir = folder.join(jodeldiplom::store::song::SCENES);
        let Some(first) = Scenes::read(&dir).and_then(|s| s.scenes.into_iter().next()) else {
            return false;
        };
        std::fs::read(&first.picture).is_ok_and(|bytes| {
            let hash = jodeldiplom::work::scenes::picture_hash(&bytes);
            Maker::Sharp.kept(&first.picture, &hash).is_some()
        })
    })
}

/// A real song's story (`story_song`), read as the tab reads it: every
/// scene with its words and pictures, its first scene's Gaussians read as
/// the backdrop draws them, the counts the viewer shows.
#[test]
fn a_real_story_is_read_whole() {
    let Some(folder) = story_song() else {
        return;
    };
    let story = jodeldiplom::work::story::inspect::inspect(&folder).expect("read");
    let n = story.scenes.len();
    assert!(n > 0);
    assert_eq!(
        (story.pictures.len(), story.thumbs.len(), story.depths.len()),
        (n, n, n)
    );
    assert_eq!(story.story.scenes.len(), n);
    assert!(story
        .scenes
        .iter()
        .any(|s| !s.lines.is_empty() && s.prompt.is_some()));
    for s in &story.scenes {
        assert!(s.span.1 > s.span.0, "{:?}", s.span);
    }
    let clouds = story.clouds(Maker::Sharp).expect("SHARP's");
    clouds.want(Some(0));
    let since = Instant::now();
    let read = loop {
        if let Some(read) = clouds.read_as(0) {
            break read;
        }
        assert!(
            since.elapsed() < Duration::from_secs(60),
            "not read in a minute"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    let cloud = read.expect("SHARP's Gaussians kept for the first scene");
    println!("{} Gaussians in {:?}", cloud.splats.len(), since.elapsed());
    assert!(!cloud.splats.is_empty());
}

/// A song's story planned and drawn but not taken apart yet (its scenes
/// waiting for the depth model's turn): the tab shows it all the same,
/// every scene with its span, the selected one's lines and prompts, and
/// that its depth is not made yet, instead of refusing the whole story.
#[test]
fn a_story_drawn_but_not_taken_apart_shows_its_scenes() {
    use jodeldiplom::core::story::{plan, Line, Song};
    use jodeldiplom::work::scenes::Scene;
    use jodeldiplom::work::story::inspect::{inspect, Depth};
    use jodeldiplom::work::story::{kept, Kept};
    let dir = jodel_testkit::TempDir::new("story-drawn");
    let folder = dir.to_path_buf();
    let line = |start: f64, text: &str| Line {
        start,
        end: start + 4.0,
        text: text.into(),
    };
    let song = Song {
        title: "A song".into(),
        artist: "Someone".into(),
        duration: 30.0,
        lines: vec![
            line(0.0, "the tide comes in"),
            line(5.0, "the lamps go out"),
            line(10.0, "we walk the pier"),
            line(20.0, "the sky turns red"),
        ],
    };
    let prompts = ["a moonlit harbour", "a lonely pier", "a red sky"];
    let planned = plan(&[0, 2, 3], prompts.map(String::from).to_vec());
    kept::keep(&folder, &song, &Kept::Plan(Box::new(planned)), None).unwrap();
    let scenes_dir = folder.join(jodeldiplom::store::song::SCENES);
    std::fs::create_dir_all(&scenes_dir).unwrap();
    let spans = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)];
    let scenes = (spans.iter().enumerate())
        .map(|(k, &(start, end))| {
            let picture = scenes_dir.join(format!("scene-0{k}.png"));
            let shade = 60 * k as u8;
            let mut png = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_pixel(64, 36, image::Rgb([shade, 90, 160]))
                .write_to(&mut png, image::ImageFormat::Png)
                .unwrap();
            durable::write_atomic(&picture, png.get_ref()).unwrap();
            Scene {
                start,
                end,
                picture,
            }
        })
        .collect();
    Scenes {
        made: "drawn by hand".into(),
        scenes,
    }
    .write(&scenes_dir)
    .unwrap();
    let story = inspect(&folder).expect("a story drawn is read before it is taken apart");
    assert_eq!(story.scenes.len(), 3);
    assert_eq!(story.depths, [Depth::NotYet, Depth::NotYet, Depth::NotYet]);
    let mut state = story_tab();
    let shown = story_tab::song(&state).expect("a song").to_path_buf();
    update(
        &mut state,
        Action::StoryRead(shown, Ok(std::sync::Arc::new(story))),
    );
    assert!(story_tab::inspected(&state).is_some());
    assert_eq!(story_tab::missing(&state), None);
    act(&mut state, StoryAction::Scene(1));
    let outline = jodeldiplom::gui::story::outline(&state);
    for scene in ["  1 0:00-0:10 waiting", "> 2 0:10-0:20 waiting"] {
        assert!(outline.contains(scene), "{outline}");
    }
    assert!(outline.contains("  | we walk the pier"), "{outline}");
    assert!(outline.contains("  story: a lonely pier"), "{outline}");
    assert!(
        outline.contains(&format!(
            "  depth: {}",
            jodeldiplom::gui::story::NOT_TAKEN_APART
        )),
        "{outline}"
    );
}

#[test]
fn a_song_without_a_story_folder_says_why() {
    let dir = jodel_testkit::TempDir::new("story-none");
    let why = jodeldiplom::work::story::inspect::inspect(&dir).unwrap_err();
    assert_eq!(why, "no scenes drawn for it");
}

/// The tab laid out on a synthetic story in a window of 1280 × 800 and of
/// 1920 × 1080 points: the scene's words fill their panel's width (their
/// scrollbar at its right edge, however wide the window), the strip of
/// thumbnails its own; each maker's viewer is the picture's shape (the
/// whole picture at rest), inside the pane.
#[test]
fn the_tab_lays_out_its_words_whole_and_its_viewer_at_the_picture_s_shape() {
    use iced::widget::Id;
    use jodeldiplom::core::story::{plan, Line, Song};
    use jodeldiplom::work::scenes::Scene;
    use jodeldiplom::work::story::{kept, Kept};

    let dir = jodel_testkit::TempDir::new("story-layout");
    let folder = dir.to_path_buf();
    let line = |start: f64, text: &str| Line {
        start,
        end: start + 4.0,
        text: text.into(),
    };
    let song_data = Song {
        title: "A song".into(),
        artist: "Someone".into(),
        duration: 20.0,
        lines: vec![
            line(0.0, "the tide comes in"),
            line(5.0, "the lamps go out"),
            line(10.0, "we walk the pier"),
        ],
    };
    let planned = plan(
        &[0, 2],
        vec!["a moonlit harbour".into(), "a lonely pier".into()],
    );
    kept::keep(&folder, &song_data, &Kept::Plan(Box::new(planned)), None).unwrap();
    let scenes_dir = folder.join(jodeldiplom::store::song::SCENES);
    std::fs::create_dir_all(&scenes_dir).unwrap();
    let scenes = [(0.0, 10.0), (10.0, 20.0)]
        .into_iter()
        .enumerate()
        .map(|(k, (start, end))| {
            let picture = scenes_dir.join(format!("scene-0{k}.png"));
            let mut png = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_pixel(64, 36, image::Rgb([60 * k as u8, 90, 160]))
                .write_to(&mut png, image::ImageFormat::Png)
                .unwrap();
            durable::write_atomic(&picture, png.get_ref()).unwrap();
            Scene {
                start,
                end,
                picture,
            }
        })
        .collect();
    Scenes {
        made: "drawn by hand".into(),
        scenes,
    }
    .write(&scenes_dir)
    .unwrap();

    let story =
        std::sync::Arc::new(jodeldiplom::work::story::inspect::inspect(&folder).expect("read"));
    let mut state = story_tab();
    let song = story_tab::song(&state).expect("a song").to_path_buf();
    state.story_tab.asked = Some((song.clone(), story_tab::Along::default()));
    state.story_tab.read = Some((song, Ok(std::sync::Arc::clone(&story))));
    let picture = &story.pictures[0];
    let shape = picture.width() as f32 / picture.height() as f32;
    for size in [
        iced::Size::new(1280.0, 800.0),
        iced::Size::new(1920.0, 1080.0),
    ] {
        let app = common::window_player("story-layout", None);
        let Some(mut gui) = common::open_window(app, state.clone(), size) else {
            return;
        };
        let fit = gui.state().unwrap().fit;
        for view in View::all().into_iter().filter(|v| v.maker().is_some()) {
            let mut s = state.clone();
            s.fit = fit;
            s.story_tab.view = view;
            gui.show(s);
            let mut sim = common::simulator_sized(&gui, size);
            let mut bounds = |id: &'static str| sim.find(Id::new(id)).expect(id).bounds();
            let words = bounds("story-words");
            let strip = bounds("story-scenes");
            let viewer = bounds("story-viewer");
            // The words from beside the strip to the pane's right, less the
            // panels' insets.
            assert!(
                words.x + words.width > size.width - 80.0,
                "{size:?}: the words end at {}",
                words.x + words.width
            );
            assert!(
                words.x < strip.x + strip.width + 60.0,
                "{size:?}: {words:?} {strip:?}"
            );
            assert!(
                (viewer.width / viewer.height - shape).abs() < 0.01,
                "{size:?} {view:?}: the viewer is {viewer:?}, the picture {shape}"
            );
            assert!(
                viewer.x >= words.x - 1.0 && viewer.x + viewer.width <= size.width,
                "{size:?} {view:?}: {viewer:?}"
            );
            let (min_w, min_h) = if size.width >= 1900.0 {
                (400.0, 220.0)
            } else {
                (200.0, 120.0)
            };
            assert!(
                viewer.width > min_w && viewer.height > min_h,
                "{size:?} {view:?}: {viewer:?}"
            );
        }
    }
}
