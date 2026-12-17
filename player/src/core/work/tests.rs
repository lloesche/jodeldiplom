//! The queue's songs checked before their work is scheduled, the checks
//! ordered by each song's generation, the status cache fed by checks
//! alone, and Karaoke waiting on a check without ever stalling.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_playback::{Command, Event, PlayState};

use crate::config::Config;
use crate::core::keymap::Op;
use crate::core::{
    karaoke, update, Action, Effect, Facts, Gpu, Job, LyricsFacts, QueueFacts, RhythmFacts, Screen,
    SettledLyrics, Side, State, StoryFact,
};
use crate::store::pieces::registry::{ANALYSIS, LYRICS_TEXT, STORY_PLAN};
use crate::store::song::SongKey;
use crate::store::status::{CachedSong, GlobalStamps, StatusCache};
use crate::work::status::{Domain, Domains, Extra, Extras, SongVerified};

fn queued(paths: Vec<PathBuf>) -> State {
    let mut state = State::new(PathBuf::from("."), Config::default());
    state.gpu = Gpu::Present("Test GPU".into());
    state.preparing = vec![Job::Rhythm, Job::Lyrics, Job::Story];
    state.side = Side::Queue;
    state.queue.paths = paths;
    state
}

/// A check finding every domain of `path` done.
fn clean(path: &Path, gen: u64, key: SongKey) -> SongVerified {
    let mut facts = QueueFacts::default();
    facts.analysed(&RhythmFacts {
        bpm: Some(120.0),
        key: Some("8A".into()),
        stems: true,
    });
    facts.lyrics = Some(SettledLyrics {
        how: LyricsFacts::Timed,
        print: 42,
        said: "from LRCLIB, words timed".into(),
    });
    facts.story = Some(StoryFact::Made);
    facts.gaussians_done = true;
    SongVerified {
        gen,
        domains: Domains::ALL,
        path: path.to_path_buf(),
        key: Some(key),
        done: [Some(true); 4],
        unread: Domains::NONE,
        facts,
        picture_count: 8,
        expires_at: None,
        untagged_stem: None,
        extras: Extras::NONE,
        fingerprint_changed: false,
        io_error: None,
    }
}

fn gen(state: &State, path: &Path) -> u64 {
    state.verify.gen.get(path).copied().unwrap_or(0)
}

fn verified(state: &mut State, v: SongVerified) -> Vec<Effect> {
    update(state, Action::SongVerified(Box::new(v)))
}

fn ready(path: &Path, job: Job, facts: Option<Facts>) -> Action {
    Action::Ready {
        path: path.to_path_buf(),
        job,
        facts,
    }
}

fn prepares_rhythm_of(fx: &[Effect], path: &Path) -> bool {
    fx.iter()
        .any(|e| matches!(e, Effect::PrepareRhythm(ps, _) if ps.iter().any(|p| p == path)))
}

fn cached(fx: &[Effect]) -> Option<&SongVerified> {
    fx.iter().find_map(|e| match e {
        Effect::CacheVerified(v) => Some(&**v),
        _ => None,
    })
}

/// A check asked for before the song's work moved its generation, or
/// coming back while a worker is at the song, is dropped, and asked again
/// once the worker stops; the worker's own word stands against an older
/// check.
#[test]
fn a_check_of_another_generation_or_while_worked_is_dropped_and_asked_again() {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let working = |on| Action::Working {
        path: p.clone(),
        job: Job::Rhythm,
        on,
    };
    let _ = update(&mut state, working(true));
    let v = clean(&p, gen(&state, &p), SongKey(1));
    let _ = verified(&mut state, v);
    assert!(!state.verify.is_fully_verified(&p), "dropped while worked");
    let fx = update(&mut state, working(false));
    assert!(
        fx.iter().any(
            |e| matches!(e, Effect::VerifyBackground(asks) if asks.iter().any(|a| a.path == p))
        ),
        "asked again once the worker stopped: {fx:?}"
    );
    let rhythm = RhythmFacts {
        bpm: Some(128.0),
        key: Some("9A".into()),
        stems: true,
    };
    let _ = update(
        &mut state,
        ready(&p, Job::Rhythm, Some(Facts::Rhythm(rhythm))),
    );
    assert!(
        state.verify.is_verified(&p, Domain::Rhythm),
        "its worker's word"
    );
    let mut stale = clean(&p, 0, SongKey(1));
    stale.done[Domain::Rhythm as usize] = Some(false);
    let _ = verified(&mut state, stale);
    assert!(
        state.ready[&p].contains(&Job::Rhythm),
        "an older check dropped"
    );
    let v = clean(&p, gen(&state, &p), SongKey(1));
    let _ = verified(&mut state, v);
    assert!(state.verify.is_fully_verified(&p));
    assert!(state.ready[&p].contains(&Job::Story));
}

/// The status cache is fed by checks alone: a worker's word (here an
/// offline answer, nothing kept) is taken in the state and checked again at
/// once, every domain; the check, not the word, is cached; a stale check is
/// not.
#[test]
fn only_a_check_taken_is_cached() {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let fx = verified(&mut state, clean(&p, 0, SongKey(7)));
    assert!(cached(&fx).is_some(), "a check taken is cached");
    let offline = SettledLyrics {
        how: LyricsFacts::NotFound,
        print: 0,
        said: "none found".into(),
    };
    let fx = update(
        &mut state,
        ready(&p, Job::Lyrics, Some(Facts::Lyrics(offline))),
    );
    assert!(cached(&fx).is_none(), "a worker's word is never cached");
    assert!(
        crate::core::job_done(&state, &p, Job::Lyrics),
        "offline: ready"
    );
    assert!(
        fx.iter().any(|e| matches!(
            e,
            Effect::VerifyUrgent(asks)
                if asks.iter().any(|a| a.path == p && a.domains == Domains::ALL)
        )),
        "checked again at once: {fx:?}"
    );
    let mut stale = clean(&p, 0, SongKey(7));
    stale.done[Domain::Lyrics as usize] = Some(false);
    assert!(cached(&verified(&mut state, stale.clone())).is_none());
    stale.gen = gen(&state, &p);
    let fx = verified(&mut state, stale);
    let check = cached(&fx).expect("the check cached");
    assert_eq!(check.done(Domain::Lyrics), Some(false), "nothing kept");
    assert!(
        crate::core::job_done(&state, &p, Job::Lyrics),
        "the state keeps the worker's word (no loop)"
    );
    assert!(!state.verify.recheck.contains(&p));
}

/// The cache as the app writes it holds what the check found: an offline
/// answer (nothing kept) is never cached as done.
#[test]
fn an_offline_answer_is_never_cached() {
    let dir = jodel_testkit::TempDir::new("w1-offline-not-found");
    let audio = dir.join("offline.wav");
    durable::write_atomic(&audio, b"offline-audio").unwrap();
    let songs = crate::store::song::Songs::open(dir.join("songs"));
    let key = {
        let _ = songs.folder(&audio).unwrap();
        songs.lookup(&audio).unwrap()
    };
    let mut opts = crate::app::AppOptions::new(dir.path().to_path_buf());
    opts.output = crate::app::Output::Null(jodel_output::SimClock::Realtime);
    opts.devices = Arc::new(|| Ok(Vec::new()));
    opts.mic = Arc::new(|_| Err("no microphone".into()));
    opts.mics = Arc::new(|| Ok(Vec::new()));
    opts.songs = Some(songs.clone());
    opts.gpu = None;
    opts.gpu_known = Some("Test GPU".into());
    opts.config.karaoke_online = false;
    let mut app = crate::app::App::new(opts);
    app.state.queue.paths = vec![audio.clone()];
    let v = clean(&audio, gen(&app.state, &audio), key);
    app.dispatch(Action::SongVerified(Box::new(v)));
    let offline = SettledLyrics {
        how: LyricsFacts::NotFound,
        print: 0,
        said: "none found".into(),
    };
    app.dispatch(ready(&audio, Job::Lyrics, Some(Facts::Lyrics(offline))));
    assert!(crate::core::job_done(&app.state, &audio, Job::Lyrics));
    let mut v = clean(&audio, gen(&app.state, &audio), key);
    v.done[Domain::Lyrics as usize] = Some(false);
    app.dispatch(Action::SongVerified(Box::new(v)));
    app.shutdown();
    let reloaded = StatusCache::load(songs.dir(), songs.index_id());
    let entry = reloaded.entries.get(&key).expect("written");
    assert_ne!(entry.stamps.looks, 0, "the rest of the check cached");
    assert_eq!(entry.stamps.lyrics, 0, "an offline answer never cached");
}

/// Extras given up on are never asked again as the song is checked again.
#[test]
fn extras_given_up_are_never_asked_again() {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let mut v = clean(&p, 0, SongKey(2));
    v.extras = Extras::of(&[Extra::VoiceEvidence, Extra::VocalTracks]);
    let fx = verified(&mut state, v.clone());
    let lyrics_of = |fx: &[Effect]| {
        fx.iter()
            .any(|e| matches!(e, Effect::PrepareLyrics(ps) if ps.contains(&p)))
    };
    assert!(lyrics_of(&fx), "owed extras to the lyrics' worker");
    let fx = update(
        &mut state,
        Action::TracksPrepared(p.clone(), Err("no model".into())),
    );
    assert!(!lyrics_of(&fx));
    assert!(state.verify.extras_failed[&p].has(Extra::VocalTracks));
    let _ = update(
        &mut state,
        Action::PieceCorrupt(p.clone(), Some(LYRICS_TEXT)),
    );
    v.gen = gen(&state, &p);
    let fx = verified(&mut state, v);
    assert!(!lyrics_of(&fx), "given up on: not asked again");
    assert!(!state.verify.extras_owed.contains_key(&p));
}

/// Every extra made or given up on is told alike: no longer owed, given
/// up on remembered for the run.
#[test]
fn extras_done_clears_and_remembers_all_six() {
    let p = PathBuf::from("extras.flac");
    let mut state = queued(vec![p.clone()]);
    let all_six = Extras::of(&[
        Extra::Shine,
        Extra::VoiceEvidence,
        Extra::VocalTracks,
        Extra::AlignmentTakes,
        Extra::Moods,
        Extra::ScenePreview,
    ]);
    let mut v = clean(&p, 0, SongKey(88));
    v.extras = all_six;
    let fx = verified(&mut state, v);
    assert!(fx.iter().any(|e| matches!(
        e,
        Effect::WantStories { songs, .. }
            if songs.iter().any(|s| s.path == p && s.extras == Domain::Story.extras())
    )));
    let cleared = Extras::of(&[Extra::Shine, Extra::Moods]);
    let failed = all_six.without(cleared);
    let fx = update(
        &mut state,
        Action::ExtrasDone {
            path: p.clone(),
            cleared,
            failed,
        },
    );
    assert!(!state.verify.extras_owed.contains_key(&p));
    assert_eq!(state.verify.extras_failed.get(&p), Some(&failed));
    assert!(fx
        .iter()
        .any(|e| matches!(e, Effect::WantStories { songs, .. } if songs.is_empty())));
}

/// A piece found broken (removed by its reader) has its domain checked and
/// made again, once a run; a story's is looked at again by its worker.
#[test]
fn a_broken_piece_is_made_again_once_a_run() {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let _ = verified(&mut state, clean(&p, 0, SongKey(3)));
    let _ = update(&mut state, Action::PieceCorrupt(p.clone(), Some(ANALYSIS)));
    assert!(!state.verify.is_verified(&p, Domain::Rhythm));
    assert!(!state.verify.is_verified(&p, Domain::Looks), "made of it");
    assert!(state.verify.is_verified(&p, Domain::Lyrics));
    let mut v = clean(&p, gen(&state, &p), SongKey(3));
    v.done[Domain::Rhythm as usize] = Some(false);
    let fx = verified(&mut state, v);
    assert!(prepares_rhythm_of(&fx, &p), "made again: {fx:?}");
    let _ = update(&mut state, ready(&p, Job::Rhythm, None));
    let _ = update(&mut state, Action::PieceCorrupt(p.clone(), Some(ANALYSIS)));
    assert!(state.verify.is_verified(&p, Domain::Rhythm), "once a run");
    let fx = update(
        &mut state,
        Action::PieceCorrupt(p.clone(), Some(STORY_PLAN)),
    );
    assert!(fx
        .iter()
        .any(|e| matches!(e, Effect::RetryStory(path) if *path == p)));
}

/// A song from the status cache shows its icons at once, nothing scheduled
/// for it until it is checked.
#[test]
fn hints_show_at_once_and_schedule_nothing_until_checked() {
    let p = PathBuf::from("song.flac");
    let key = SongKey(99);
    let mut state = queued(vec![p.clone()]);
    state.fit.list_rows = 20;
    hint(&mut state, &p, key);
    assert!(!state.verify.is_fully_verified(&p));
    assert!(state.verify.hinted.contains(&p));
    assert!(state.ready[&p].contains(&Job::Story));
    assert!(state.facts[&p].gaussians_done);
    let pane = crate::view::list::Pane::of(&state, crate::view::list::FACTS_WIDTH + 50.0);
    let crate::view::list::Body::Queue(q) = pane.body else {
        panic!("expected queue body");
    };
    let lit = (q.rows[0].facts.iter()).find(|f| f.fact == crate::view::list::Fact::Gaussians);
    assert!(lit.is_some_and(|f| f.lit), "◈ lit from the hint");
    let fx = update(&mut state, Action::Tick(10));
    assert!(fx
        .iter()
        .any(|e| matches!(e, Effect::VerifyVisible(asks) if asks.len() == 1 && asks[0].path == p)));
    assert!(!prepares_rhythm_of(&fx, &p));
    let mut v = clean(&p, 0, key);
    v.done[Domain::Rhythm as usize] = Some(false);
    let fx = verified(&mut state, v);
    assert!(state.verify.is_fully_verified(&p));
    assert!(!state.verify.hinted.contains(&p));
    assert!(!state.ready[&p].contains(&Job::Rhythm));
    assert!(prepares_rhythm_of(&fx, &p), "owed: scheduled");
}

/// `path` given the status cache's hints: everything done.
fn hint(state: &mut State, path: &Path, key: SongKey) {
    let stamps = GlobalStamps {
        rhythm: 11,
        lyrics: 22,
        story: 33,
        looks: 44,
    };
    let mut cache = StatusCache::new(1, stamps);
    cache.entries.insert(
        key,
        CachedSong {
            stamps,
            bpm: Some(124.0),
            camelot: Some("7B".into()),
            stems: true,
            lyrics_how: Some(LyricsFacts::Timed),
            lyrics_print: 777,
            story: Some(StoryFact::Made),
            picture_count: 10,
            gaussians_done: true,
            ..CachedSong::default()
        },
    );
    super::hydrate(
        state,
        &[path.to_path_buf()],
        |_| Some(key),
        &cache,
        &stamps,
        100,
    );
}

/// Stems let go by their key: the songs of that key checked again for
/// their rhythm.
#[test]
fn evicted_stems_are_checked_again() {
    let p = PathBuf::from("song.flac");
    let key = SongKey(55);
    let mut state = queued(vec![p.clone()]);
    state.config.bpm = true;
    let _ = verified(&mut state, clean(&p, 0, key));
    let before = gen(&state, &p);
    let _ = update(&mut state, Action::StemsEvicted(vec![key]));
    if crate::core::work::rhythm_recipe(&state).is_some_and(|r| r.stems) {
        assert!(!state.verify.is_verified(&p, Domain::Rhythm));
        assert!(gen(&state, &p) > before);
    }
}

/// The background list is sent once, and again only as the queue changes
/// or a domain is to be checked again: never on every check.
#[test]
fn the_background_list_is_sent_again_only_as_it_changes() {
    let paths: Vec<PathBuf> = (0..4)
        .map(|i| PathBuf::from(format!("s{i}.flac")))
        .collect();
    let mut state = queued(paths.clone());
    let background = |fx: &[Effect]| {
        fx.iter()
            .any(|e| matches!(e, Effect::VerifyBackground(asks) if !asks.is_empty()))
    };
    assert!(background(&update(&mut state, Action::Tick(1))));
    let fx = verified(&mut state, clean(&paths[0], 0, SongKey(10)));
    assert!(!background(&fx), "not on every check");
    crate::core::work::invalidate_domain(&mut state, Domain::Looks);
    assert!(!state.verify.is_verified(&paths[0], Domain::Looks));
    assert!(
        state.verify.is_verified(&paths[0], Domain::Story),
        "the others stay"
    );
    assert!(background(&update(&mut state, Action::Tick(2))));
}

/// The playing track (`index` in the queue, its file `path`).
fn playing(state: &mut State, index: usize, path: &Path) {
    use crate::core::NowTrack;
    use jodel_output::{SampleFormat, StreamFormat, StreamInfo};
    use jodel_playback::{choose_route, Codec, Container, FileFacts, Settings, TrackInfo};
    let info = TrackInfo {
        path: path.to_path_buf(),
        container: Container::Flac,
        codec: Codec::Flac,
        rate: 48_000,
        channels: 2,
        bits: 24,
        float: false,
        bitrate: None,
        frames: Some(48_000 * 120),
        tags: Default::default(),
        cover: None,
    };
    let format = StreamFormat::new(info.rate, 2, SampleFormat::S24In32);
    let route = choose_route(&FileFacts::from(&info), format, &Settings::default()).unwrap();
    let output = StreamInfo {
        format,
        backend: "null",
        device_buffer_frames: 4_096,
        ring_frames: 65_536,
        realtime: true,
    };
    state.playing.track = Some(NowTrack {
        index,
        info: Arc::new(info),
        route,
        output,
        device: String::new(),
    });
}

/// Stems that stop as parts have the playing track's file checked, never
/// the song at the stopped index of a queue edited above it since.
#[test]
fn stems_stopped_are_checked_by_the_playing_track_s_file() {
    let (a, b, c) = (
        PathBuf::from("a.flac"),
        PathBuf::from("b.flac"),
        PathBuf::from("c.flac"),
    );
    let mut state = queued(vec![a.clone(), b.clone()]);
    playing(&mut state, 1, &b);
    let _ = verified(&mut state, clean(&a, 0, SongKey(1)));
    // A song put in above: the queue moved, the engine not told yet.
    state.queue.paths = vec![c, a.clone(), b.clone()];
    let fx = update(
        &mut state,
        Action::Engine(Event::PartsStopped {
            index: 1,
            reason: "a lane failed".into(),
        }),
    );
    let checked: Vec<&PathBuf> = (fx.iter())
        .filter_map(|e| match e {
            Effect::CheckStems(path) => Some(path),
            _ => None,
        })
        .collect();
    assert_eq!(checked, [&b], "{fx:?}");
    assert!(state.verify.is_fully_verified(&a), "another song untouched");
}

/// A song in Karaoke's queue with timed lyrics read in, prepared as the
/// status cache has it (not checked yet).
fn karaoke_song() -> (State, PathBuf) {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    state.preparing = vec![Job::Rhythm, Job::Lyrics];
    state.side = Side::Karaoke;
    state.queue.current = Some(0);
    state.now_ms = 1_000;
    let lyrics = Arc::new(jodel_lyrics::Lyrics::parse(
        "[00:05.00]<00:05.00>Hello <00:06.00>world\n",
        jodel_lyrics::Source::Lrclib,
    ));
    state.karaoke.lyrics.insert(
        p.clone(),
        karaoke::SongLyrics::Found {
            lyrics: Arc::clone(&lyrics),
            shown: lyrics,
            found: None,
        },
    );
    hint(&mut state, &p, SongKey(4));
    (state, p)
}

fn plays(fx: &[Effect]) -> bool {
    fx.iter()
        .any(|e| matches!(e, Effect::Engine(Command::PlayIn { index: 0, .. })))
}

/// Karaoke's Next on a song known from the cache alone waits on its check
/// (as on a song being prepared), and starts as the check comes.
#[test]
fn karaoke_waits_on_a_cached_song_s_check_then_starts() {
    let (mut state, p) = karaoke_song();
    let _ = update(&mut state, Action::Op(Op::KaraokeEnter));
    assert_eq!(state.screen, Screen::Karaoke, "entered, not refused");
    assert_eq!(
        karaoke::not_singable(&state, 0),
        Some(karaoke::NotSingable::Checking)
    );
    let fx = update(&mut state, Action::Op(Op::KaraokeNext));
    assert!(!plays(&fx));
    assert_eq!(state.karaoke.start_when_ready, Some(0));
    assert!(
        state.verify.urgent.iter().any(|a| a.path == p),
        "asked at once"
    );
    let v = clean(&p, gen(&state, &p), SongKey(4));
    let fx = verified(&mut state, v);
    assert!(
        plays(&fx),
        "started as checked: {fx:?} {:?} {:?} {:?}",
        karaoke::not_singable(&state, 0),
        state.karaoke.start_when_ready,
        state.message
    );
}

/// A check that does not come in time never strands the singer: the song
/// starts as the cache has it, nothing said of a failure.
#[test]
fn karaoke_never_stalls_on_a_check() {
    let (mut state, _) = karaoke_song();
    let _ = update(&mut state, Action::Op(Op::KaraokeEnter));
    let _ = update(&mut state, Action::Op(Op::KaraokeNext));
    assert!(state
        .due()
        .is_some_and(|due| due <= 1_000 + karaoke::CHECK_TIMEOUT_MS));
    let fx = update(&mut state, Action::Tick(1_000 + karaoke::CHECK_TIMEOUT_MS));
    assert!(plays(&fx), "started once waited: {fx:?}");
    assert!(!state
        .message
        .as_ref()
        .is_some_and(|m| m.text.contains("verify")));
}

/// A song being worked (an extra of it made) is not waited on: its worker
/// tells what it makes.
#[test]
fn karaoke_on_a_song_being_worked_starts_at_once() {
    let (mut state, p) = karaoke_song();
    let _ = update(
        &mut state,
        Action::Working {
            path: p,
            job: Job::Story,
            on: true,
        },
    );
    let _ = update(&mut state, Action::Op(Op::KaraokeEnter));
    let fx = update(&mut state, Action::Op(Op::KaraokeNext));
    assert!(
        plays(&fx),
        "{:?} {fx:?} {:?}",
        karaoke::not_singable(&state, 0),
        state.message
    );
}

/// Into Karaoke where the song plays, on a song not checked yet: it plays
/// on, never paused for its check.
#[test]
fn karaoke_entered_here_keeps_the_song_playing() {
    let (mut state, p) = karaoke_song();
    playing(&mut state, 0, &p);
    state.playing.state = PlayState::Playing;
    let fx = update(&mut state, Action::Op(Op::KaraokeEnterHere));
    assert_eq!(state.screen, Screen::Karaoke);
    assert!(
        !fx.iter()
            .any(|e| matches!(e, Effect::Engine(Command::Pause | Command::Stop))),
        "{fx:?}"
    );
    assert_eq!(state.karaoke.held, None);
}

/// Work under way as its settings change is not taken as done when told:
/// its domain is checked again under the new settings.
#[test]
fn work_begun_under_old_settings_is_checked_again() {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let mut v = clean(&p, 0, SongKey(5));
    v.done[Domain::Rhythm as usize] = Some(false);
    let _ = verified(&mut state, v);
    let working = |on| Action::Working {
        path: p.clone(),
        job: Job::Rhythm,
        on,
    };
    let _ = update(&mut state, working(true));
    crate::core::work::invalidate_domain(&mut state, Domain::Rhythm);
    let _ = update(&mut state, working(false));
    let _ = update(&mut state, ready(&p, Job::Rhythm, None));
    assert!(
        !state.verify.is_verified(&p, Domain::Rhythm),
        "checked again"
    );
    // Work begun after is taken.
    let _ = update(&mut state, ready(&p, Job::Rhythm, None));
    assert!(state.verify.is_verified(&p, Domain::Rhythm));
}

/// A check asked before the settings changed is dropped as it comes back,
/// never taken (nor cached) under the new ones.
#[test]
fn a_check_under_way_as_settings_change_is_not_taken() {
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let mut fx = Vec::new();
    crate::core::work::want_verify(&mut state, &mut fx);
    let asked = gen(&state, &p);
    crate::core::work::settings_changed(&mut state);
    let fx = verified(&mut state, clean(&p, asked, SongKey(6)));
    assert!(!state.verify.is_verified(&p, Domain::Rhythm));
    assert!(!fx.iter().any(|e| matches!(e, Effect::CacheVerified(_))));
}

/// A check that could not read a domain (or the song's file) now is asked
/// again after a while, and taken once it reads.
#[test]
fn a_check_not_read_now_is_asked_again_and_resolves() {
    use super::verify::UNREAD_AGAIN_MS;
    let p = PathBuf::from("song.flac");
    let mut state = queued(vec![p.clone()]);
    let asks = |fx: &[Effect]| {
        fx.iter().any(|e| match e {
            Effect::VerifyUrgent(a) | Effect::VerifyVisible(a) | Effect::VerifyBackground(a) => {
                a.iter().any(|a| a.path == p)
            }
            _ => false,
        })
    };
    // Its file not read now.
    let mut v = clean(&p, gen(&state, &p), SongKey(7));
    v.key = None;
    v.io_error = Some("held".into());
    let _ = verified(&mut state, v);
    // A domain not read now.
    let at = UNREAD_AGAIN_MS[0];
    assert!(asks(&update(&mut state, Action::Tick(at))), "asked again");
    let mut v = clean(&p, gen(&state, &p), SongKey(7));
    v.done[Domain::Rhythm as usize] = None;
    v.unread = Domains::of(Domain::Rhythm);
    v.io_error = Some("held".into());
    let _ = verified(&mut state, v);
    assert!(!state.verify.is_verified(&p, Domain::Rhythm));
    assert!(state.verify.is_verified(&p, Domain::Lyrics));
    let later = at + UNREAD_AGAIN_MS[1];
    assert!(
        !asks(&update(&mut state, Action::Tick(later - 1))),
        "waits longer"
    );
    assert!(
        asks(&update(&mut state, Action::Tick(later))),
        "asked again"
    );
    let now = gen(&state, &p);
    let _ = verified(&mut state, clean(&p, now, SongKey(7)));
    assert!(state.verify.is_fully_verified(&p));
    assert!(!state.verify.unread_at.contains_key(&p));
    assert_eq!(crate::core::work::unread_due(&state), None);
}
