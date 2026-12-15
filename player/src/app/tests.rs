//! The app's own glue, with no GPU: the story held for the track heard.

use super::*;
use crate::core::keymap::Op;
use crate::store::dirs::Data;
use crate::work::scenes::{drawn, take_apart, ByRed, SceneStore};

/// How long the app may take to hold a story or let it go.
const WAIT: Duration = Duration::from_secs(60);

/// Pumps `app` until `done`, for [`WAIT`] at most; whether it was.
fn until(app: &mut App, done: impl Fn(&App) -> bool) -> bool {
    let end = Instant::now() + WAIT;
    while Instant::now() < end && !done(app) {
        app.pump_wait(Duration::from_millis(20));
    }
    done(app)
}

/// The track heard with a story has it held while the Shader tab shows (as
/// the game's backdrop would); the next, with none, has none. The story's
/// scenes were taken apart in its preparation: the song playing's story is
/// made ready from what was kept, no model asked.
#[test]
fn the_story_held_follows_the_track_heard() {
    let dir = jodel_testkit::TempDir::new("app-look");
    let music = dir.join("music");
    let (a, b) = (music.join("a.wav"), music.join("b.wav"));
    // Long enough to be heard all through the test.
    let silence = vec![0i16; 8_000 * 60];
    for song in [&a, &b] {
        durable::write_atomic(song, &jodel_dsp::wav::pcm16(8_000, 1, &silence)).unwrap();
    }
    let data = Data(dir.join("data"));
    let store = SceneStore::new(crate::store::song::Songs::open(data.songs()));
    drawn(&store, &a);
    let scenes = store.scenes_of(&a).expect("its scenes");
    take_apart(&scenes, &store, &ByRed::default(), &|| true).unwrap();
    let mut options = AppOptions::new(music);
    options.autoplay = Some(a);
    options.output = Output::Null(jodel_output::SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    // Prepared with nothing on the GPU, on any machine (as the suite's
    // `common::without_gpu_work`), so the play gate lets the songs play.
    options.gpu = Some(|| Ok("Test GPU".into()));
    options.separate_stems = false;
    options.config.beat_voting = false;
    options.config.beat_method = jodel_rhythm::Method::Flux;
    options.mic = Arc::new(|_| Err("no microphone".into()));
    options.mics = Arc::new(|| Ok(Vec::new()));
    options.data = Some(data);
    options.songs = Some(store.songs().clone());
    let mut app = App::new(options);
    app.state.side = crate::core::Side::Shader;
    assert!(until(&mut app, |a| a.story().is_some()), "held");
    assert_eq!(app.story().map(|s| s.scenes.len()), Some(2));
    app.dispatch(Action::Op(Op::Skip));
    let heard = |a: &App| {
        a.state
            .playing
            .track
            .as_ref()
            .is_some_and(|t| t.info.path == b)
    };
    assert!(until(&mut app, |a| heard(a) && a.story().is_none()));
    app.shutdown();
}

/// The engine's thread gone as a change of the queue is sent: the new
/// engine loads the queue as the rows hold it (the change in it) and is not
/// sent the change again, so nothing is queued twice.
#[test]
fn a_queue_change_sent_to_a_lost_engine_is_not_made_twice() {
    use crate::core::Placing;
    let dir = jodel_testkit::TempDir::new("app-lost-engine");
    let mut options = AppOptions::new(dir.to_path_buf());
    options.output = Output::Null(jodel_output::SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    options.mic = Arc::new(|_| Err("no microphone".into()));
    options.mics = Arc::new(|| Ok(Vec::new()));
    let mut app = App::new(options);
    let song = |name: &str| dir.join(format!("{name}.wav"));
    let read = |tracks: Vec<PathBuf>| Action::PlaylistRead {
        path: "/q.m3u8".into(),
        tracks: Ok(tracks),
        how: Placing::Append,
    };
    app.dispatch(read(vec![song("a"), song("b")]));
    assert!(until(&mut app, |a| a.state.queue.pending == 0));
    // The enqueue made on the rows, its command lost with the engine.
    let fx = core::update(&mut app.state, read(vec![song("c")]));
    let lost = fx.into_iter().find_map(|e| match e {
        Effect::Engine(c @ Command::Enqueue(_)) => Some(c),
        _ => None,
    });
    app.engine_lost(lost.expect("an enqueue"));
    assert!(until(&mut app, |a| a.state.queue.pending == 0));
    // Any late answer too.
    let end = Instant::now() + Duration::from_millis(300);
    while Instant::now() < end {
        app.pump_wait(Duration::from_millis(20));
    }
    assert_eq!(app.state.queue.paths, [song("a"), song("b"), song("c")]);
    app.shutdown();
}

/// A change of the library a crash cut short (its journal left in the
/// instruments' folder) is made whole as the app starts, before the
/// library is first read: the instrument it wrote is read.
#[test]
fn a_change_cut_short_is_finished_before_the_library_is_read() {
    let dir = jodel_testkit::TempDir::new("app-recover");
    let data = Data(dir.join("data"));
    let patch = crate::instruments::built_in_patch("Chime").unwrap();
    let glow = crate::instruments::Instrument::plain("Glow", patch);
    let text = glow.to_text();
    let mut journal =
        format!("jodeldiplom-journal 1\n1\nGlow.txt\t{}\t-\n", text.len()).into_bytes();
    journal.extend(text.bytes());
    durable::write_atomic(&data.instruments().join("change.journal"), &journal).unwrap();
    let mut options = AppOptions::new(dir.to_path_buf());
    options.output = Output::Null(jodel_output::SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    options.mic = Arc::new(|_| Err("no microphone".into()));
    options.mics = Arc::new(|| Ok(Vec::new()));
    options.data = Some(data.clone());
    let app = App::new(options);
    assert!(!data.instruments().join("change.journal").exists());
    assert!(app.state.catalog.shelf.entry("Glow").is_some());
    assert_eq!(app.state.instruments.get("Glow"), Some(&glow));
    let mut app = app;
    app.shutdown();
}
