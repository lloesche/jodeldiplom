//! A song's preparation as it goes: what the workers tell of each step
//! ([`Heard`]) kept for the song and shown, the queue row's caption
//! following the step under way, and the preparation view resting when
//! nothing changes.

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use jodel_rhythm::key::Key;
use jodel_rhythm::waveform::Lane;
use jodeldiplom::core::prep::{
    BeatsFound, Preview, Separating, Story, StoryStand, Words, CAPTION_MS, HOLD_MS, REVEAL_MS,
};
use jodeldiplom::core::{update, Action, Facts, Heard, Job, Side, State, StoryFact};
use jodeldiplom::view::list::{Body, Pane};
use jodeldiplom::view::prep::{self, Hero, Kind, PrepView, Stand};

/// The playing state on the queue, its second song selected, lyrics and
/// stories got ready too (as the app), at `now`; that song.
fn on_the_queue(now: u64) -> (State, PathBuf) {
    let mut state = common::playing_state(120, 40);
    state.preparing.extend([Job::Lyrics, Job::Story]);
    state.side = Side::Queue;
    state.queue.cursor = 1;
    update(&mut state, Action::Tick(now));
    let path = state.queue.paths[1].clone();
    (state, path)
}

fn working(state: &mut State, path: &Path, job: Job, on: bool) {
    update(
        state,
        Action::Working {
            path: path.to_owned(),
            job,
            on,
        },
    );
}

fn heard(state: &mut State, path: &Path, part: Heard) {
    update(
        state,
        Action::Heard {
            path: path.to_owned(),
            part,
        },
    );
}

/// The clock at `now`, as the frame drawn then.
fn at(state: &mut State, now: u64) {
    update(state, Action::Tick(now));
    state.drawn_ms = Some(now);
}

fn stage(view: &PrepView, kind: Kind) -> (Stand, String) {
    let s = view.stages.iter().find(|s| s.kind == kind).expect("listed");
    (s.stand, s.line.clone())
}

/// A lane of `frames` at `level`.
fn lane(frames: usize, level: u8) -> Lane {
    Lane {
        peak: vec![level; frames],
        rms: vec![level / 2; frames],
    }
}

/// An analysis of a 60 s song at 120 BPM, a bar every four beats.
fn analysis() -> jodel_rhythm::Analysis {
    let beats: Vec<f64> = (0..120).map(|k| 0.5 * f64::from(k)).collect();
    jodel_rhythm::Analysis {
        duration: 60.0,
        downbeats: (0..120).step_by(4).collect(),
        local_bpm: vec![120.0; beats.len()],
        summary: Some(jodel_rhythm::Summary {
            bpm: 123.0,
            low: 123.0,
            high: 123.0,
            steady: true,
        }),
        beats,
        ..jodel_rhythm::Analysis::default()
    }
}

/// Two lines of words, timed from 10 s.
fn timed_words() -> Preview {
    let mut lyrics = jodel_lyrics::Lyrics::parse(
        "[00:10.00]one two three\n[00:12.00]four five six\n",
        jodel_lyrics::Source::Lrclib,
    );
    for (l, line) in lyrics.lines.iter_mut().enumerate() {
        for (k, word) in line.words.iter_mut().enumerate() {
            let start = 10.0 + 2.0 * l as f64 + 0.5 * k as f64;
            (word.start, word.end) = (Some(start), Some(start + 0.4));
        }
    }
    Preview::of(&lyrics).expect("timed")
}

/// What a song's work tells as it goes is kept for the song and shown:
/// the key found, the stems as they are separated (their share and their
/// lanes so far), the beat with its tempo and its ticks coming in, the
/// words looked up, then timed and lit in time.
#[test]
fn partial_results_fill_the_songs_preparation_and_its_view() {
    let (mut state, path) = on_the_queue(1_000);
    assert!(PrepView::of(&state).is_none(), "nothing worked on yet");
    working(&mut state, &path, Job::Rhythm, true);
    let view = PrepView::of(&state).expect("shown");
    assert_eq!(
        stage(&view, Kind::Key),
        (Stand::Running, "Listening for the key…".into())
    );
    assert_eq!(view.hero, Hero::Cover, "its cover, nothing found yet");
    // The key, then the stems so far: half the song separated.
    heard(&mut state, &path, Heard::Key(Some(Key::on(0, true))));
    let half = [
        &lane(3_000, 200),
        &lane(3_000, 120),
        &lane(3_000, 90),
        &lane(3_000, 60),
    ];
    heard(
        &mut state,
        &path,
        Heard::Separating(Arc::new(Separating::of(half, 6_000))),
    );
    let view = PrepView::of(&state).unwrap();
    assert_eq!(
        stage(&view, Kind::Key),
        (Stand::Found, "Found it: C minor".into())
    );
    assert_eq!(
        stage(&view, Kind::Stems),
        (Stand::Running, "Taking the song apart… 50 %".into())
    );
    // The key just found shows big for a while, on a keyboard.
    let Hero::Key(key) = &view.hero else {
        panic!("{view}");
    };
    assert_eq!(key.lit, [0, 3, 7]);
    // After it, the stems as they are separated: the voice's lane filled
    // halfway, the rest still to come.
    at(&mut state, 1_000 + HOLD_MS);
    let view = PrepView::of(&state).unwrap();
    let Hero::Stems(stems) = &view.hero else {
        panic!("{view}");
    };
    assert_eq!(stems.share, 0.5);
    let (name, voice) = &stems.lanes[0];
    assert_eq!(*name, "Voice");
    assert!(voice[..31].iter().all(|&h| h > 0.2) && voice[33..].iter().all(|&h| h == 0.0));
    heard(&mut state, &path, Heard::Stems);
    let view = PrepView::of(&state).unwrap();
    assert_eq!(stage(&view, Kind::Stems).0, Stand::Found);
    assert_eq!(
        stage(&view, Kind::Beat),
        (Stand::Running, "Finding the downbeat…".into())
    );
    // The beat: its tempo, its ticks coming in left to right.
    let t = 1_000 + HOLD_MS;
    let beats = BeatsFound::of(&analysis(), &lane(6_000, 180));
    assert_eq!(beats.from, 20.0, "from the first downbeat a third in");
    assert_eq!(beats.beats.len(), 16);
    heard(&mut state, &path, Heard::Beats(Arc::new(beats)));
    working(&mut state, &path, Job::Rhythm, false);
    let view = PrepView::of(&state).unwrap();
    assert_eq!(
        stage(&view, Kind::Beat),
        (Stand::Found, "Found it: 123 BPM".into())
    );
    assert_eq!(view.headline, "Found it: 123 BPM");
    let ticks = |state: &State| match PrepView::of(state).unwrap().hero {
        Hero::Beat(b) => b.ticks.len(),
        other => panic!("{other:?}"),
    };
    assert_eq!(ticks(&state), 1);
    at(&mut state, t + REVEAL_MS / 2);
    let halfway = ticks(&state);
    assert!((2..16).contains(&halfway), "{halfway}");
    at(&mut state, t + REVEAL_MS);
    assert_eq!(ticks(&state), 16);
    // The words: looked up, then timed, lit in time as they will be sung.
    working(&mut state, &path, Job::Lyrics, true);
    heard(&mut state, &path, Heard::Lyrics(Words::Looking));
    let view = PrepView::of(&state).unwrap();
    assert_eq!(
        stage(&view, Kind::Words),
        (Stand::Running, "Looking up the words…".into())
    );
    heard(&mut state, &path, Heard::Lyrics(Words::Timing));
    assert_eq!(
        stage(&PrepView::of(&state).unwrap(), Kind::Words),
        (Stand::Running, "Timing the words…".into())
    );
    let t = t + REVEAL_MS;
    heard(
        &mut state,
        &path,
        Heard::Lyrics(Words::Timed(Arc::new(timed_words()))),
    );
    working(&mut state, &path, Job::Lyrics, false);
    // A quarter second in: the first word half lit, the next not yet.
    at(&mut state, t + 200);
    let view = PrepView::of(&state).unwrap();
    assert_eq!(
        stage(&view, Kind::Words),
        (Stand::Found, "Timed, word by word".into())
    );
    let Hero::Words(words) = &view.hero else {
        panic!("{view}");
    };
    assert_eq!(words.lines.len(), 2);
    let (first, lit) = &words.lines[0][0];
    assert_eq!(first, "one");
    assert!((lit - 0.5).abs() < 0.01, "{lit}");
    assert_eq!(words.lines[0][1].1, 0.0);
    // Everything but the story done: still shown, waiting for it.
    let view = PrepView::of(&state).unwrap();
    assert_eq!(
        stage(&view, Kind::Story),
        (Stand::Waiting, "The story".into())
    );
}

/// A queue row's caption says the step under way: the key listened for,
/// the song taken apart, the beat found, the words looked up, heard or
/// timed, the story planned, each of its pictures drawn, its scenes given
/// depth; each result found shows instead for a moment, with a tick; with
/// nothing under way, none.
#[test]
fn a_rows_caption_follows_the_step_running() {
    let (mut state, path) = on_the_queue(1_000);
    let caption = |state: &State| {
        let Body::Queue(q) = Pane::of(state, 960.0).body else {
            panic!("the queue");
        };
        let row = q.rows.iter().find(|r| r.index == 1).unwrap();
        row.caption.clone().map(|c| (c.text, c.found))
    };
    let running = |text: &str| Some((text.to_owned(), false));
    let found = |text: &str| Some((text.to_owned(), true));
    assert_eq!(caption(&state), None);
    working(&mut state, &path, Job::Rhythm, true);
    assert_eq!(caption(&state), running("listening for the key…"));
    heard(&mut state, &path, Heard::Key(Some(Key::on(9, true))));
    assert_eq!(caption(&state), found("A minor ✓"));
    // The found result for a moment, then the step under way again.
    let mut now = 1_000 + CAPTION_MS;
    at(&mut state, now);
    assert_eq!(caption(&state), running("finding the beat…"));
    let so_far = [
        &lane(10, 100),
        &lane(10, 100),
        &lane(10, 100),
        &lane(10, 100),
    ];
    heard(
        &mut state,
        &path,
        Heard::Separating(Arc::new(Separating::of(so_far, 100))),
    );
    assert_eq!(caption(&state), running("taking the song apart…"));
    heard(&mut state, &path, Heard::Stems);
    assert_eq!(caption(&state), found("stems ✓"));
    now += CAPTION_MS;
    at(&mut state, now);
    assert_eq!(caption(&state), running("finding the beat…"));
    let beats = BeatsFound::of(&analysis(), &lane(6_000, 180));
    heard(&mut state, &path, Heard::Beats(Arc::new(beats)));
    working(&mut state, &path, Job::Rhythm, false);
    assert_eq!(caption(&state), found("123 BPM ✓"));
    now += CAPTION_MS;
    at(&mut state, now);
    assert_eq!(caption(&state), None, "nothing under way");
    // The words: looked up, heard (none found), timed.
    working(&mut state, &path, Job::Lyrics, true);
    assert_eq!(caption(&state), running("looking up the words…"));
    heard(&mut state, &path, Heard::Lyrics(Words::Hearing));
    assert_eq!(caption(&state), running("listening for the words…"));
    heard(&mut state, &path, Heard::Lyrics(Words::Timing));
    assert_eq!(caption(&state), running("timing the words…"));
    // The story, started last, says its step, then each picture begun,
    // each scene drawn for a moment.
    working(&mut state, &path, Job::Story, true);
    heard(&mut state, &path, Heard::Story(Story::Planning));
    assert_eq!(caption(&state), running("planning the story…"));
    heard(&mut state, &path, Heard::Story(Story::Reading));
    assert_eq!(caption(&state), running("reading the scenes' prompts…"));
    heard(&mut state, &path, Heard::Story(Story::Drawing(4, 23)));
    assert_eq!(caption(&state), running("drawing scene 4 of 23…"));
    let drawn = Story::Scene {
        index: 3,
        of: 23,
        picture: Arc::new(image::RgbaImage::new(2, 2)),
    };
    heard(&mut state, &path, Heard::Story(drawn));
    assert_eq!(caption(&state), found("scene 4 of 23 ✓"));
    now += CAPTION_MS;
    at(&mut state, now);
    heard(&mut state, &path, Heard::Story(Story::Cutting));
    assert_eq!(caption(&state), running("giving the scenes depth…"));
    working(&mut state, &path, Job::Story, false);
    assert_eq!(caption(&state), running("timing the words…"));
}

/// A song's 3D is part of its story: its pictures drawn and taken apart
/// (told to the queue), it waits its 3D's turn, not done; each camera
/// model's 3D and the limits' measuring are worked on (the row spinning)
/// and said scene by scene in its caption and in what it waits for; only
/// once told made is its story done.
#[test]
fn a_story_is_done_only_once_its_3d_is() {
    use jodeldiplom::core::prep::Step;
    use jodeldiplom::core::{job_done, job_words, readiness, Readiness, StoryTold};
    use jodeldiplom::work::scenes::splats::Maker;
    let (mut state, path) = on_the_queue(1_000);
    let story = |state: &State| {
        (
            job_done(state, &path, Job::Story),
            job_words(state, &path, Job::Story),
        )
    };
    // Drawn and taken apart, its pictures told: waiting its 3D's turn.
    working(&mut state, &path, Job::Story, true);
    heard(&mut state, &path, Heard::Story(Story::Cutting));
    working(&mut state, &path, Job::Story, false);
    let thumbs = (0..7)
        .map(|_| Arc::new(image::RgbaImage::new(2, 1)))
        .collect();
    let said = "1. A lighthouse".to_owned();
    heard(
        &mut state,
        &path,
        Heard::Told(Arc::new(StoryTold { said, thumbs })),
    );
    assert_eq!(StoryStand::of(&state, &path), StoryStand::Drawn(7));
    assert_eq!(
        story(&state),
        (
            false,
            "its story: 7 scenes drawn; their 3D waits its turn".into()
        )
    );
    assert_ne!(readiness(&state, &path), Readiness::Done);
    // InfiniSplat's 3D under way: worked on, said scene by scene.
    working(&mut state, &path, Job::Story, true);
    heard(
        &mut state,
        &path,
        Heard::Story(Story::Gaussians(Maker::InfiniSplat, 2, 7)),
    );
    assert_eq!(
        readiness(&state, &path),
        Readiness::Working,
        "the row spins"
    );
    assert_eq!(
        StoryStand::of(&state, &path),
        StoryStand::Making(Step::Gaussians(Maker::InfiniSplat, 2, 7))
    );
    assert_eq!(
        story(&state),
        (false, "its story: InfiniSplat's 3D, scene 2 of 7…".into())
    );
    heard(&mut state, &path, Heard::Story(Story::Limits));
    assert_eq!(
        story(&state),
        (false, "its story: measuring its 3D's limits…".into())
    );
    working(&mut state, &path, Job::Story, false);
    assert!(!story(&state).0, "not done before it is told made");
    // Told made: done.
    let lyrics = state.facts.get(&path).map_or(0, |f| f.lyrics_print());
    update(
        &mut state,
        Action::Ready {
            path: path.clone(),
            job: Job::Story,
            facts: Some(Facts::Story {
                lyrics,
                fact: StoryFact::Made,
            }),
        },
    );
    assert_eq!(StoryStand::of(&state, &path), StoryStand::Made);
    assert_eq!(story(&state), (true, "its story: made".into()));
}

/// A song analysed before (its facts from the caches, nothing found now)
/// says what was found: its tempo and its key by name, not only that they
/// were.
#[test]
fn a_song_analysed_before_says_its_tempo_and_key() {
    use jodeldiplom::core::RhythmFacts;
    let (mut state, path) = on_the_queue(1_000);
    update(
        &mut state,
        Action::Ready {
            path: path.clone(),
            job: Job::Rhythm,
            facts: Some(Facts::Rhythm(RhythmFacts {
                bpm: Some(117.4),
                key: Some("8A".into()),
                stems: true,
            })),
        },
    );
    working(&mut state, &path, Job::Lyrics, true);
    let view = PrepView::of(&state).expect("shown");
    assert_eq!(
        stage(&view, Kind::Beat),
        (Stand::Found, "Found it: 117 BPM".into())
    );
    assert_eq!(
        stage(&view, Kind::Key),
        (Stand::Found, "Found it: A minor".into())
    );
}

/// While the scenes are given their depth, the card shows the latest
/// scene's Gaussians as each comes, one picture taking the last one's
/// place, said as whose and which scene; the queue's caption stays the
/// step under way (a preview is no result found); the last scene drawn,
/// still held, gives way to the first.
#[test]
fn the_card_shows_the_latest_scene_s_gaussians_while_they_are_made() {
    use jodeldiplom::core::prep::SplatPreview;
    use jodeldiplom::work::scenes::splats::Maker;
    let (mut state, path) = on_the_queue(1_000);
    working(&mut state, &path, Job::Story, true);
    let picture = Arc::new(image::RgbaImage::new(4, 4));
    let drawn = Story::Scene {
        index: 2,
        of: 3,
        picture,
    };
    heard(&mut state, &path, Heard::Story(drawn));
    heard(&mut state, &path, Heard::Story(Story::Cutting));
    let view = PrepView::of(&state).unwrap();
    assert!(matches!(view.hero, Hero::Story(_)), "none made yet");
    assert_eq!(view.headline, "Scene 3 of 3 drawn", "the scene held");
    let found = state.prep.found;
    for index in 0..3 {
        let preview = SplatPreview {
            maker: Maker::Sharp,
            index,
            of: 3,
            picture: Arc::new(image::RgbaImage::new(4, 2)),
        };
        let told = jodeldiplom::core::GaussiansTold {
            scenes: 3,
            made: vec![("SHARP", index + 1)],
            limits: Vec::new(),
            latest: Some(preview.clone()),
        };
        heard(&mut state, &path, Heard::Gaussians(told));
        let view = PrepView::of(&state).unwrap();
        assert_eq!(view.hero, Hero::Splats(preview), "the latest alone");
        assert_eq!(
            view.headline,
            format!("SHARP's 3D, scene {} of 3", index + 1)
        );
    }
    assert_eq!(state.prep.found, found, "no result found");
    // Made: the card is the cover again.
    working(&mut state, &path, Job::Story, false);
    assert!(!matches!(
        PrepView::of(&state).map(|v| v.hero),
        Some(Hero::Splats(_))
    ));
}

/// While the moods are heard, the card draws them as each batch of
/// windows comes (the energy and brightness at their places among the
/// song's, the best words so far) and the step says how far it is; once
/// all are heard the best word is a result found ("It feels ..."), held,
/// and the moods stay with the song as its plan begins.
#[test]
fn the_card_draws_the_moods_as_they_are_heard() {
    use jodeldiplom::core::prep::{MoodsSoFar, Step};
    let (mut state, path) = on_the_queue(1_000);
    working(&mut state, &path, Job::Story, true);
    let so_far = |done: usize, word: &str| MoodsSoFar {
        done,
        of: 12,
        energy: vec![0.5; done],
        brightness: vec![-0.25; done],
        top: vec![(word.to_owned(), 0.04), ("soft".to_owned(), 0.03)],
    };
    let found = state.prep.found;
    heard(
        &mut state,
        &path,
        Heard::Story(Story::Moods(Arc::new(so_far(8, "calm")))),
    );
    let view = PrepView::of(&state).unwrap();
    let Hero::Moods(moods) = &view.hero else {
        panic!("the moods: {view}");
    };
    assert_eq!((moods.energy.len(), moods.of), (8, 12));
    assert_eq!(moods.top, ["calm", "soft"]);
    assert_eq!(stage(&view, Kind::Story).1, "Hearing the moods, 8 of 12…");
    assert_eq!(
        StoryStand::of(&state, &path),
        StoryStand::Making(Step::Moods(8, 12))
    );
    assert_eq!(state.prep.found, found, "not all heard yet");
    heard(
        &mut state,
        &path,
        Heard::Story(Story::Moods(Arc::new(so_far(12, "dreamy")))),
    );
    assert_eq!(state.prep.found, found + 1);
    let view = PrepView::of(&state).unwrap();
    assert_eq!(view.headline, "It feels dreamy");
    assert!(matches!(view.hero, Hero::Moods(_)));
    heard(&mut state, &path, Heard::Story(Story::Planning));
    let kept = state.prep.song(&path).unwrap().story.moods.clone();
    assert_eq!(kept.map(|m| m.done), Some(12), "kept as the plan begins");
}
/// The story's tiles on the cover are its scenes, each at its own place;
/// the window is given every tile's picture to make ready.
#[test]
fn the_cover_s_tiles_are_the_scenes() {
    let (mut state, path) = on_the_queue(1_000);
    working(&mut state, &path, Job::Story, true);
    let picture = || Arc::new(image::RgbaImage::new(2, 2));
    let scenes = [picture(), picture()];
    for (index, picture) in scenes.iter().enumerate() {
        let picture = Arc::clone(picture);
        heard(
            &mut state,
            &path,
            Heard::Story(Story::Scene {
                index: index * 2,
                of: 3,
                picture,
            }),
        );
    }
    let Hero::Story(story) = PrepView::of(&state).unwrap().hero else {
        panic!("the story");
    };
    assert_eq!(story.of, 3);
    let tiles: Vec<usize> = story.scenes.iter().map(|t| t.0).collect();
    assert_eq!(tiles, [0, 2], "each scene at its place");
    let ready = prep::shown_pictures(&state);
    assert_eq!(ready.len(), scenes.len());
    for (made, want) in ready.iter().zip(&scenes) {
        assert!(Arc::ptr_eq(made, want), "the scenes, in order");
    }
    for (index, tile, _) in &story.scenes {
        assert!(
            ready.iter().any(|p| Arc::ptr_eq(p, tile)),
            "tile {index}'s picture is made ready"
        );
    }
}

/// While its story is made, the preparation view's card is the story built
/// on the song's cover: its words typed out as they are written, then its scenes over their tiles as each is
/// drawn, fading in, the step its headline ("Drawing scene 2 of 3…") and
/// the story's line; not made now, the card is the song's cover again, as
/// it is for a song whose story was made before (nothing of it told now);
/// once the story is made and nothing else is left, the preparation goes.
#[test]
fn the_story_is_built_on_the_cover_and_the_cover_comes_back() {
    let (mut state, path) = on_the_queue(1_000);
    state
        .ready
        .insert(path.clone(), vec![Job::Rhythm, Job::Lyrics]);
    working(&mut state, &path, Job::Story, true);
    heard(&mut state, &path, Heard::Story(Story::Planning));
    let view = PrepView::of(&state).expect("shown");
    let Hero::Story(story) = &view.hero else {
        panic!("{view}");
    };
    assert!(story.text.is_empty() && story.scenes.is_empty());
    assert_eq!(view.headline, "Planning the story…");
    assert_eq!(
        stage(&view, Kind::Story),
        (Stand::Running, "Planning the story…".into())
    );
    heard(
        &mut state,
        &path,
        Heard::Story(Story::Words("A harbour".into())),
    );
    heard(
        &mut state,
        &path,
        Heard::Story(Story::Words(" at dusk".into())),
    );
    at(&mut state, 1_000);
    let Hero::Story(story) = PrepView::of(&state).unwrap().hero else {
        panic!("the story");
    };
    assert_eq!(story.text, "A harbour at dusk");
    // Its scenes, as they are drawn: on their tiles, fading in.
    heard(&mut state, &path, Heard::Story(Story::Reading));
    heard(&mut state, &path, Heard::Story(Story::Drawing(1, 3)));
    let picture = Arc::new(image::RgbaImage::new(2, 2));
    let scene = |index| Story::Scene {
        index,
        of: 3,
        picture: Arc::clone(&picture),
    };
    heard(&mut state, &path, Heard::Story(scene(0)));
    heard(&mut state, &path, Heard::Story(Story::Drawing(2, 3)));
    at(&mut state, 1_000 + HOLD_MS);
    let view = PrepView::of(&state).unwrap();
    let Hero::Story(story) = &view.hero else {
        panic!("{view}");
    };
    assert_eq!((story.scenes.len(), story.of), (1, 3));
    assert_eq!(story.scenes[0].0, 0);
    assert_eq!(story.scenes[0].2, 1.0, "faded in");
    assert_eq!(view.headline, "Drawing scene 2 of 3…");
    heard(&mut state, &path, Heard::Story(scene(1)));
    let Hero::Story(story) = PrepView::of(&state).unwrap().hero else {
        panic!("the story");
    };
    assert_eq!(story.scenes[1].2, 0.0, "just in");
    assert_eq!(
        view.to_string().lines().nth(2),
        Some("[hero] story: A harbour at dusk (1 of 3 pictures)")
    );
    // Not made now (the model failed): the cover again, why said; then
    // made after all, tried again.
    working(&mut state, &path, Job::Story, false);
    let not_now = StoryFact::NotNow("no GPU".into());
    update(
        &mut state,
        Action::Ready {
            path: path.clone(),
            job: Job::Story,
            facts: Some(Facts::Story {
                lyrics: 0,
                fact: not_now,
            }),
        },
    );
    let view = PrepView::of(&state).unwrap();
    assert_eq!(view.hero, Hero::Cover);
    assert_eq!(
        stage(&view, Kind::Story),
        (Stand::Waiting, "Not made now (no GPU)".into())
    );
    working(&mut state, &path, Job::Story, true);
    // Made: the story's step found, and the song ready, its preparation
    // gone at once (the song playing: the track playing's cover and text).
    heard(&mut state, &path, Heard::Story(scene(2)));
    working(&mut state, &path, Job::Story, false);
    update(
        &mut state,
        Action::Ready {
            path: path.clone(),
            job: Job::Story,
            facts: Some(Facts::Story {
                lyrics: 0,
                fact: StoryFact::Made,
            }),
        },
    );
    assert_eq!(StoryStand::of(&state, &path).line(), "Made");
    assert!(PrepView::of(&state).is_none());
    // Another song, its story made before: its cover while it is got
    // ready.
    let other = state.queue.paths[2].clone();
    state.queue.cursor = 2;
    state.ready.insert(other.clone(), vec![Job::Story]);
    working(&mut state, &other, Job::Rhythm, true);
    let view = PrepView::of(&state).unwrap();
    assert_eq!(view.path, other);
    assert_eq!(view.hero, Hero::Cover);
}

/// The preparation view moves only while it shows and something changes:
/// a worker at its song, a result coming in and held. Its song waiting
/// for the rest of its work with nothing new, it rests (the window draws
/// no frames for it, and nothing is due), as it does once its song is
/// ready (the view goes at once). Its story shows what is told of it, the
/// scene drawn last its headline, until the story is made.
#[test]
fn an_idle_preparation_view_rests() {
    let (mut state, path) = on_the_queue(1_000);
    assert!(!prep::moving(&state));
    working(&mut state, &path, Job::Rhythm, true);
    assert!(prep::moving(&state), "a worker at it");
    heard(&mut state, &path, Heard::Key(Some(Key::on(4, false))));
    working(&mut state, &path, Job::Rhythm, false);
    assert!(prep::moving(&state), "a result held");
    // Past the hold, waiting for its lyrics and its story: at rest, and
    // nothing due but what is to come of it.
    at(&mut state, 1_000 + HOLD_MS);
    assert!(PrepView::of(&state).is_some(), "still shown");
    assert!(!prep::moving(&state), "at rest");
    assert_eq!(jodeldiplom::core::prep::due(&state), None);
    // A story told: the slot shows it, as it is written.
    let picture = Arc::new(image::RgbaImage::new(4, 4));
    for part in [
        Story::Words("Once upon".into()),
        Story::Words(" a time".into()),
        Story::Scene {
            index: 0,
            of: 3,
            picture,
        },
    ] {
        heard(&mut state, &path, Heard::Story(part));
    }
    let view = PrepView::of(&state).unwrap();
    let Hero::Story(story) = view.hero else {
        panic!("the story shown");
    };
    assert_eq!(story.text, "Once upon a time");
    assert_eq!(story.scenes.len(), 1);
    assert_eq!(view.headline, "Scene 1 of 3 drawn");
    // Every step done: it goes at once, nothing of it due.
    let now = 1_000 + 2 * HOLD_MS;
    at(&mut state, now);
    use jodeldiplom::core::{LyricsFacts, RhythmFacts, SettledLyrics};
    let analysed = Facts::Rhythm(RhythmFacts {
        bpm: Some(120.0),
        key: Some("12B".into()),
        stems: false,
    });
    for (job, facts) in [
        (Job::Rhythm, analysed),
        (
            Job::Lyrics,
            Facts::Lyrics(SettledLyrics {
                how: LyricsFacts::Timed,
                print: 1,
                said: String::new(),
            }),
        ),
        (
            Job::Story,
            Facts::Story {
                lyrics: 1,
                fact: StoryFact::Made,
            },
        ),
    ] {
        update(
            &mut state,
            Action::Ready {
                path: path.to_owned(),
                job,
                facts: Some(facts),
            },
        );
    }
    assert!(PrepView::of(&state).is_none() && !prep::moving(&state));
    assert_eq!(jodeldiplom::core::prep::due(&state), None);
}

/// The right column follows the queue's selected song: still to be got
/// ready, its preparation; ready, its cover alone (read from that song,
/// none of the preparation, none of its story's pictures, at rest), also
/// for a song ready from the caches with nothing of its work kept, and for
/// one waiting with nothing of its work kept yet; ready and the one
/// playing, the track playing's cover and text. Off the queue, the track
/// playing's.
#[test]
fn a_ready_song_selected_shows_its_cover_alone() {
    let (mut state, playing) = on_the_queue(1_000);
    let other = state.queue.paths[2].clone();
    state.queue.cursor = 2;
    working(&mut state, &other, Job::Rhythm, true);
    assert!(PrepView::of(&state).is_some(), "being got ready");
    assert_eq!(prep::cover_alone(&state), None);
    assert_eq!(prep::shown_path(&state), Some(other.as_path()));
    working(&mut state, &other, Job::Rhythm, false);
    let every = vec![Job::Rhythm, Job::Lyrics, Job::Story];
    state.ready.insert(other.clone(), every.clone());
    assert!(PrepView::of(&state).is_none(), "ready: no preparation");
    assert_eq!(prep::cover_alone(&state), Some(other.as_path()));
    assert_eq!(prep::shown_path(&state), Some(other.as_path()), "its cover");
    assert!(prep::shown_pictures(&state).is_empty() && !prep::moving(&state));
    // Ready from the caches: its cover alone too.
    let cached = state.queue.paths[3].clone();
    state.ready.insert(cached.clone(), every.clone());
    state.queue.cursor = 3;
    assert_eq!(prep::cover_alone(&state), Some(cached.as_path()));
    state.side = Side::Browser;
    assert_eq!(
        (prep::cover_alone(&state), prep::shown_path(&state)),
        (None, None)
    );
    // Waiting, nothing of its work kept yet (no worker at it): its own
    // cover alone, never the track playing's.
    state.side = Side::Queue;
    let waiting = state.queue.paths[4].clone();
    state.queue.cursor = 4;
    assert!(state.prep.song(&waiting).is_none() && PrepView::of(&state).is_none());
    assert_eq!(
        (prep::cover_alone(&state), prep::shown_path(&state)),
        (Some(waiting.as_path()), Some(waiting.as_path()))
    );
    // The one playing, ready: the track playing's.
    state.ready.insert(playing, every);
    state.queue.cursor = 1;
    assert!(PrepView::of(&state).is_none());
    assert_eq!(
        (prep::cover_alone(&state), prep::shown_path(&state)),
        (None, None)
    );
}

/// Through the app: the queue shown, its selected song's preparation at
/// rest (waiting for the rest of its work, nothing new) asks for no
/// frames; a worker at it again, it moves.
#[test]
fn an_idle_preparation_view_asks_the_app_for_no_frames() {
    let _guard = jodel_testkit::real_time();
    let tree = common::music_tree("prep-rest");
    let mut options = jodeldiplom::app::AppOptions::new(tree.album.clone());
    options.output = jodeldiplom::app::Output::Null(jodel_output::SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    let mut app = common::fitted_app(options, 120, 36);
    assert!(common::wait_for(&mut app, Duration::from_secs(20), |a| !a
        .state
        .browser
        .loading));
    // A song elsewhere, queued and selected, its key found a while ago.
    let song = tree.root.join("elsewhere.flac");
    app.state.queue.paths = vec![song.clone()];
    app.state.queue.cursor = 0;
    app.state.side = Side::Queue;
    let now = app.now_ms();
    app.dispatch(Action::Tick(now));
    let tell = |app: &mut jodeldiplom::app::App, action| app.dispatch(action);
    tell(
        &mut app,
        Action::Working {
            path: song.clone(),
            job: Job::Rhythm,
            on: true,
        },
    );
    assert!(app.animating(), "a worker at it");
    tell(
        &mut app,
        Action::Heard {
            path: song.clone(),
            part: Heard::Key(Some(Key::on(4, false))),
        },
    );
    tell(
        &mut app,
        Action::Working {
            path: song.clone(),
            job: Job::Rhythm,
            on: false,
        },
    );
    // Its lyrics still to come: shown, at rest once the result's hold is
    // over.
    app.dispatch(Action::Tick(now + HOLD_MS + 1));
    assert!(PrepView::of(&app.state).is_some());
    assert!(!app.animating(), "at rest");
    assert!(app.state.due().is_none());
    app.shutdown();
}
