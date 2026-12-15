//! Songs' karaoke stories made the whole way on the real models, from the
//! player itself, in its preparation: the songs queued in the normal
//! player (never Karaoke mode), their lyrics found and timed, their
//! stories planned, drawn, their scenes taken apart and made into every
//! camera model's 3D (with its limits) into their folders
//! (or none, for good), each song with a story then singable in the game;
//! the tracks changed, every song still ready and nothing made again; the
//! first with a story played, its scenes made ready once Karaoke mode
//! shows them.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use jodel_output::SimClock;
use jodeldiplom::app::{AppOptions, Output};
use jodeldiplom::core::karaoke::{NotSingable, NO_STORY};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::{job_done, karaoke, Action, Job, Placing, Side, StoryFact};
use jodeldiplom::store::dirs::Data;
use jodeldiplom::store::song::{Songs, SCENES};
use jodeldiplom::work::scenes::{taken_apart, SceneStore, Scenes};

/// How long the songs may take to be made ready, their stories with the
/// rest: the language model's plans and a few minutes of pictures each.
const WAIT: Duration = Duration::from_secs(60 * 60);

/// How often where each song is is said.
const SAY: Duration = Duration::from_secs(30);

/// How long every song is watched staying ready after the tracks change:
/// past the story's retry (a minute), so a song planned again shows.
const HOLD: Duration = Duration::from_secs(75);

/// The songs the test queues: `JODEL_STORY_SONGS` (their paths joined by
/// `|`), else the first two the data folder `data` knows (its songs'
/// index, in the order of their paths) that have a story made there and
/// whose files are there. `None` where there are not two (with a note, or
/// a failure: `jodel_testkit::needs::missing`).
fn songs(data: &Data) -> Option<Vec<PathBuf>> {
    if let Ok(songs) = std::env::var("JODEL_STORY_SONGS") {
        return Some(songs.split('|').map(PathBuf::from).collect());
    }
    let kept = Songs::open(data.songs());
    let songs: Vec<PathBuf> = (kept.known().into_iter())
        .filter(|(_, key)| Scenes::read(&kept.folder_of(*key).join(SCENES)).is_some())
        .map(|(path, _)| path)
        .filter(|path| path.is_file())
        .take(2)
        .collect();
    if songs.len() < 2 {
        jodel_testkit::needs::missing(
            format!(
                "two songs with their stories made in {} (JODEL_STORY_SONGS)",
                data.songs().display()
            ),
            "the player makes a song's story as it prepares it (queue it with the story's models set up)",
        );
        return None;
    }
    Some(songs)
}

/// The story's and the scenes' models are read from the data folder
/// `JODEL_STORY_DATA` names, else the player's (setup's `models/`), and the
/// songs queued are [`songs`]; skipped where either is not there (with a
/// note, or a failure: `jodel_testkit::needs`). What the player makes of
/// the songs goes into a data folder of the test's own, a temporary one:
/// the player's is only read. The songs are queued on the queue's side,
/// nothing playing, and got ready as the player does (their lyrics looked
/// up on LRCLIB too, and timed), each story made in the background: each
/// song is told made, its scenes drawn, taken apart and in 3D, and singable in the
/// game, or told it has none (for good: not singable in the game, and not
/// tried again). Then another song plays, and the first with a story after
/// it: every song stays ready, nothing made again, for longer than a retry
/// would wait; its scenes are made ready only once Karaoke mode is entered
/// (the game's backdrop shows them). How long each song took is printed;
/// the trace (`JODELDIPLOM_TRACE`) has each model's turn (the plan's
/// thought and answer, their tokens and times) and each picture's time.
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn queued_songs_get_their_stories_made_in_the_background() {
    let read = match std::env::var_os("JODEL_STORY_DATA") {
        Some(dir) => Data(PathBuf::from(dir)),
        None => {
            let Some(dir) = jodel_testkit::needs::data_folder() else {
                let what = "the player's data folder (JODEL_DATA, JODEL_STORY_DATA)";
                jodel_testkit::needs::missing(what, jodel_testkit::needs::DATA);
                return;
            };
            Data(dir)
        }
    };
    let models = read.models();
    let Some(songs) = songs(&read) else {
        return;
    };
    let own = jodel_testkit::TempDir::new("story-data");
    let data = Data(own.to_path_buf());
    let paths: jodeldiplom::setup::Paths = (jodeldiplom::setup::manifest_for(true).iter())
        .map(|need| (need.file.clone(), need.at(&models)))
        .collect();
    let folder = songs[0].parent().expect("a folder").to_owned();
    let mut options = AppOptions::new(folder);
    options.output = Output::Null(SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    options.mic = Arc::new(|_| Err("no microphone".into()));
    options.mics = Arc::new(|| Ok(Vec::new()));
    let mut lyrics = jodeldiplom::work::lyrics::Options::new(true);
    let kept = Songs::open(data.songs());
    lyrics.songs = Some(kept.clone());
    options.lyrics = Some(lyrics);
    options.songs = Some(kept.clone());
    options.data = Some(data.clone());
    jodeldiplom::cli::set_models(&mut options, &paths);
    assert!(
        options.story.is_some() && options.scenes.is_some(),
        "the story's and the scenes' models in {}",
        models.display()
    );
    let started = Instant::now();
    let mut app = common::fitted_app(options, 120, 36);
    // Queued as a playlist read is, after the (empty) queue: nothing plays.
    app.dispatch(Action::PlaylistRead {
        path: PathBuf::from("the songs.m3u8"),
        tracks: Ok(songs.clone()),
        how: Placing::Append,
    });
    assert!(common::wait_for(&mut app, Duration::from_secs(60), |a| {
        a.state.queue.paths == songs
    }));
    app.dispatch(Action::ShowSide(Side::Queue));
    app.dispatch(Action::Tick(app.now_ms()));
    let mut made: Vec<Option<f64>> = vec![None; songs.len()];
    let mut said = Instant::now();
    let all = common::wait_for(&mut app, WAIT, |a| {
        let now = started.elapsed().as_secs_f64();
        for (k, song) in songs.iter().enumerate() {
            if made[k].is_none() && job_done(&a.state, song, Job::Story) {
                println!("{now:.0} s: {} made", song.display());
                made[k] = Some(now);
            }
        }
        if said.elapsed() >= SAY {
            for (k, song) in songs.iter().enumerate() {
                let not = karaoke::not_singable(&a.state, k);
                println!("{now:.0} s: {}: {not:?}", song.display());
            }
            said = Instant::now();
        }
        made.iter().all(Option::is_some)
    });
    assert!(all, "made: {made:?}");
    let store = SceneStore::new(kept);
    let facts = |a: &jodeldiplom::app::App| -> Vec<Option<StoryFact>> {
        (songs.iter())
            .map(|song| a.state.facts.get(song).and_then(|f| f.story.clone()))
            .collect()
    };
    let told = facts(&app);
    for (k, song) in songs.iter().enumerate() {
        match &told[k] {
            Some(StoryFact::Made) => {
                let scenes = Scenes::read(&store.folder(song).unwrap()).expect("its scenes");
                assert_eq!(taken_apart(&scenes, &store), Ok(true));
                let three_d = jodeldiplom::work::scenes::gaussians_told(&scenes);
                assert!(three_d.whole(), "made with its 3D whole: {three_d:?}");
                println!(
                    "{}: {} scenes, made after {:.0} s",
                    song.display(),
                    scenes.scenes.len(),
                    made[k].unwrap_or_default()
                );
            }
            Some(StoryFact::NoStory) => println!(
                "{}: no story, after {:.0} s",
                song.display(),
                made[k].unwrap_or_default()
            ),
            other => panic!("{}: made or none for good, not {other:?}", song.display()),
        }
    }
    let with_story: Vec<usize> = (0..songs.len())
        .filter(|&k| told[k] == Some(StoryFact::Made))
        .collect();
    let first = *with_story.first().expect("a song with a story");
    // Every song prepared (its lyrics and its story); those whose lyrics
    // the tab reads (the current song and the next few) singable in the
    // game, a song with no story not.
    app.dispatch(Action::ShowSide(Side::Karaoke));
    let sung = |a: &jodeldiplom::app::App| -> Vec<Option<NotSingable>> {
        (0..songs.len())
            .map(|k| karaoke::not_singable(&a.state, k))
            .collect()
    };
    let as_told = |a: &jodeldiplom::app::App| {
        let read = karaoke::lyrics_wanted(&a.state);
        let not = sung(a);
        (0..songs.len()).all(|k| {
            let prepared = [Job::Lyrics, Job::Story]
                .into_iter()
                .all(|job| job_done(&a.state, &songs[k], job));
            let singable = match told[k] {
                Some(StoryFact::Made) => not[k].is_none(),
                _ => not[k] == Some(NotSingable::Nothing(NO_STORY)),
            };
            prepared && (singable || !read.contains(&songs[k]))
        })
    };
    let singable = common::wait_for(&mut app, WAIT, as_told);
    assert!(singable, "{:?}", sung(&app));
    // Another song played, then the first with a story: the tracks change,
    // every song stays ready, nothing is made again.
    app.dispatch(Action::ShowSide(Side::Queue));
    let playing = |a: &jodeldiplom::app::App| a.state.playing.track.as_ref().map(|t| t.index);
    for row in [usize::from(first == 0), first] {
        app.dispatch(Action::ClickRow(row));
        app.dispatch(Action::ClickRow(row));
        assert!(common::wait_for(&mut app, Duration::from_secs(60), |a| {
            playing(a) == Some(row)
        }));
    }
    let held = common::wait_for(&mut app, HOLD, |a| {
        let ready = songs.iter().all(|s| job_done(&a.state, s, Job::Story));
        assert!(
            ready && facts(a) == told,
            "a song made again: {:?}",
            facts(a)
        );
        assert!(as_told(a), "not as told: {:?}", sung(a));
        false
    });
    assert!(!held, "watched to the end");
    println!(
        "every song still ready {:.0} s after the tracks changed",
        HOLD.as_secs_f64()
    );
    // Its scenes not made ready (no game's backdrop shows); in Karaoke
    // mode, they are.
    let scenes = Scenes::read(&store.folder(&songs[first]).unwrap()).expect("its scenes");
    assert!(app.story().is_none(), "no texels outside the game");
    // Entered once the tab has its lyrics again (read as they are wanted).
    app.dispatch(Action::ShowSide(Side::Karaoke));
    assert!(common::wait_for(&mut app, Duration::from_secs(60), |a| {
        karaoke::not_singable(&a.state, first).is_none()
    }));
    app.dispatch(Action::Op(Op::KaraokeEnterHere));
    let held = Instant::now();
    assert!(common::wait_for(&mut app, Duration::from_secs(60), |a| {
        a.story().is_some()
    }));
    let story = app.story().expect("held");
    assert_eq!(story.scenes.len(), scenes.scenes.len());
    println!(
        "the first song's scenes made ready {:.1} s after Karaoke mode was entered",
        held.elapsed().as_secs_f64()
    );
    app.shutdown();
}
