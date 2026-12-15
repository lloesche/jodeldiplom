//! The Karaoke tab and Karaoke mode: the rules K1 to K5 of
//! `INTERACTIONS.md`.

use crate::common;

use common::karaoke_tab as tab;

use jodel_playback::{Command, Event, PlayState};
use jodeldiplom::core::desk::{taper, DeskChange, StripKind};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::sliders::{self, Slider};
use jodeldiplom::core::{karaoke, update, Action, Effect, Rhythm, Rhythmed, Screen, Side, State};
use jodeldiplom::view::karaoke::Tab;

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

fn engine(fx: &[Effect]) -> Vec<&Command> {
    fx.iter()
        .filter_map(|e| match e {
            Effect::Engine(c) => Some(c),
            _ => None,
        })
        .collect()
}

/// The vocals' lane's gain with the Voice slider at `percent` of its
/// travel: the fader's taper, 100 % at 0 dB.
fn voice_gain(percent: u8) -> f64 {
    taper::gain(sliders::voice_db(percent))
}

/// The gain the vocals' lane was last given on the desk (the voice's
/// level), if it was.
fn voice_sent(fx: &[Effect]) -> Option<f64> {
    fx.iter().rev().find_map(|e| match e {
        Effect::Desk(DeskChange::Lane(StripKind::Vocals, gain)) => Some(*gain),
        _ => None,
    })
}

/// Track `index` analysed with a beat of `beat` seconds from `first`.
fn beats_for(state: &mut State, index: usize, first: f64, beat: f64) {
    let beats: Vec<f64> = (0..200).map(|k| first + beat * f64::from(k)).collect();
    let mut a = jodel_rhythm::Analysis {
        duration: 200.0,
        downbeats: (0..beats.len()).step_by(4).collect(),
        beats,
        confidence: 0.9,
        ..Default::default()
    };
    a.derive();
    let path = state.queue.paths[index].clone();
    state.rhythm.insert(
        path,
        Rhythm::Ready(std::sync::Arc::new(Rhythmed::new(a, None))),
    );
}

/// Nothing playing (the engine stopped).
fn stopped(state: &mut State) {
    update(state, Action::Engine(Event::State(PlayState::Stopped)));
}

#[test]
fn the_tab_plays_the_voice_at_its_level_and_esc_does_nothing_there() {
    let mut state = tab();
    // On the tab the voice plays at the slider's level, moved at once: the
    // vocals' lane on the desk, the strips as they were. A step is a dB.
    assert_eq!(Slider::Voice.text(&state).trim(), "−35 dB");
    let fx = op(&mut state, Op::SliderUp);
    assert_eq!(state.config.karaoke_voice, 21);
    assert_eq!(Slider::Voice.text(&state).trim(), "−34 dB");
    assert_eq!(voice_sent(&fx), Some(voice_gain(21)));
    assert!(fx.contains(&Effect::SaveConfig));
    // Down: the delay's nudge, 10 ms a step (kept with the delays, not in
    // the settings); up: the voice again.
    op(&mut state, Op::Down);
    let fx = op(&mut state, Op::SliderFineDown);
    assert_eq!(state.config.karaoke_voice, 21);
    assert_eq!(jodeldiplom::core::lag::nudge_ms(&state), -10);
    assert!(!fx.contains(&Effect::SaveConfig) && state.karaoke.lag.changed);
    // With shift, a percent of the travel.
    op(&mut state, Op::Up);
    let fx = op(&mut state, Op::SliderFineDown);
    assert_eq!(state.config.karaoke_voice, 20);
    assert_eq!(voice_sent(&fx), Some(voice_gain(20)));
    // Esc stays on the tab and does nothing.
    let fx = op(&mut state, Op::Back);
    assert!(fx.is_empty(), "{fx:?}");
    assert_eq!((&state.screen, state.side), (&Screen::Main, Side::Karaoke));
    assert!(!state.desk.stems_touched());
    // Leaving the tab puts the lane back at 1; coming back plays the voice
    // at its level again.
    let fx = op(&mut state, Op::ToggleSide);
    assert_ne!(state.side, Side::Karaoke);
    assert_eq!(voice_sent(&fx), Some(1.0));
    let mut back = Vec::new();
    while state.side != Side::Karaoke {
        back = op(&mut state, Op::ToggleSide);
    }
    assert_eq!(voice_sent(&back), Some(voice_gain(20)));
}

/// Without a GPU the voice still sets its lane: a song whose stems are
/// kept has them from the cache, and the engine is asked for those only.
#[test]
fn without_a_gpu_the_voice_turns_down_the_kept_stems() {
    use jodel_playback::MakeStems;
    use jodeldiplom::core::stems::make_wanted;
    let mut state = tab();
    state.gpu = jodeldiplom::core::Gpu::Absent("none here".into());
    let fx = op(&mut state, Op::SliderUp);
    assert_eq!(state.config.karaoke_voice, 21);
    assert_eq!(voice_sent(&fx), Some(voice_gain(21)), "{fx:?}");
    assert_eq!(make_wanted(&state), MakeStems::Kept);
    state.gpu = jodeldiplom::core::Gpu::Present("a GPU".into());
    assert_eq!(make_wanted(&state), MakeStems::Separate);
}

#[test]
fn the_mode_plays_the_voice_at_its_level_and_esc_keeps_it_on_the_tab() {
    let mut state = tab();
    let fx = op(&mut state, Op::KaraokeEnter);
    assert_eq!(state.screen, Screen::Karaoke);
    assert!(engine(&fx).contains(&&Command::HoldAtEnd(true)));
    assert_eq!(voice_sent(&fx), Some(voice_gain(20)));
    // The song playing stops and is held at its start for Next: nothing
    // plays without a count-in.
    let playing = state.playing.track.as_ref().map(|t| t.index);
    assert!(engine(&fx).contains(&&Command::Stop), "{fx:?}");
    assert!(!engine(&fx).iter().any(|c| matches!(
        c,
        Command::Play(_) | Command::PlayIn { .. } | Command::Seek(_)
    )));
    assert_eq!(state.karaoke.held, playing);
    assert!(karaoke::waiting(&state), "Next shows at once");
    // The voice's level is heard at once in the mode.
    let fx = op(&mut state, Op::SliderUp);
    assert_eq!(voice_sent(&fx), Some(voice_gain(21)));
    // Tab and the other screens are not reached from the mode.
    for o in [
        Op::ToggleSide,
        Op::Settings,
        Op::Help,
        Op::NowPlaying,
        Op::Filter,
    ] {
        op(&mut state, o);
        assert_eq!(state.screen, Screen::Karaoke, "{o:?}");
    }
    // Esc: back to the tab, the voice still at its level (nothing sent),
    // songs run on.
    let fx = op(&mut state, Op::Back);
    assert_eq!((&state.screen, state.side), (&Screen::Main, Side::Karaoke));
    assert!(engine(&fx).contains(&&Command::HoldAtEnd(false)));
    assert_eq!(voice_sent(&fx), None, "{fx:?}");
    assert!(!engine(&fx).iter().any(|c| matches!(c, Command::Stop)));
    // Leaving the tab then puts them back.
    let fx = op(&mut state, Op::ToggleSide);
    assert_eq!(voice_sent(&fx), Some(1.0));
}

#[test]
fn start_counts_in_three_seconds_whatever_the_song() {
    for (first, beat) in [(0.3, 0.5), (3.0, 0.5)] {
        let mut state = tab();
        op(&mut state, Op::KaraokeEnter);
        // The song held after the last one ended.
        update(&mut state, Action::Engine(Event::Held { index: 2 }));
        stopped(&mut state);
        assert!(karaoke::waiting(&state));
        // Its beats play no part: a number a second, then its start.
        beats_for(&mut state, 2, first, beat);
        let fx = op(&mut state, Op::KaraokeNext);
        assert!(
            engine(&fx).iter().any(|c| matches!(
                c,
                Command::PlayIn { index: 2, lead } if (lead - 3.0).abs() < 1e-9
            )),
            "{fx:?}"
        );
        let countdown = state.karaoke.countdown.expect("a count-in");
        assert_eq!(countdown.at(-3.0).map(|(n, _)| n), Some(3));
        assert_eq!(countdown.at(-0.5).map(|(n, _)| n), Some(1));
        assert!(!karaoke::waiting(&state), "Next goes while it counts");
    }
}

/// Space in the mode never lets a song play without its count-in: entering
/// holds the song, space is Next from there; a song paused there goes on
/// only after the same count-in.
#[test]
fn space_never_plays_a_song_without_its_count_in() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    // Entered while the song played: space is Next, not pause or play on.
    let fx = op(&mut state, Op::PlayPause);
    assert!(
        engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::PlayIn { lead, .. } if (lead - 3.0).abs() < 1e-9)),
        "{fx:?}"
    );
    // Counted in and playing: space pauses.
    counted_in(&mut state);
    let fx = op(&mut state, Op::PlayPause);
    assert_eq!(engine(&fx), [&Command::Pause]);
    update(&mut state, Action::Engine(Event::State(PlayState::Paused)));
    assert!(karaoke::waiting(&state));
    // Next (or space) on a paused song: its count-in first, no resume yet.
    let fx = op(&mut state, Op::PlayPause);
    assert!(engine(&fx).is_empty(), "{fx:?}");
    let resume = state.karaoke.resume_at.expect("a count-in");
    assert_eq!(resume, state.now_ms + 3_000);
    assert_eq!(
        karaoke::resume_count(&state, state.now_ms).map(|(n, _)| n),
        Some(3)
    );
    assert_eq!(
        karaoke::resume_count(&state, resume - 500).map(|(n, _)| n),
        Some(1)
    );
    assert!(!karaoke::waiting(&state));
    // Before it is over, nothing; once it is, the song goes on.
    let fx = update(&mut state, Action::Tick(resume - 1));
    assert!(engine(&fx).is_empty(), "{fx:?}");
    let fx = update(&mut state, Action::Tick(resume));
    assert_eq!(engine(&fx), [&Command::Resume]);
    assert_eq!(state.karaoke.resume_at, None);
}

/// A song paused mid-song goes on with space even while its preparation is
/// under way again (its analysis made anew, its story planned again): it
/// was sung already, the preparation is for its next time.
#[test]
fn a_paused_song_goes_on_while_it_is_prepared_again() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    op(&mut state, Op::PlayPause);
    counted_in(&mut state);
    op(&mut state, Op::PlayPause);
    update(&mut state, Action::Engine(Event::State(PlayState::Paused)));
    let path = state.queue.paths[state.queue.cursor].clone();
    state
        .working
        .insert(path, vec![jodeldiplom::core::Job::Rhythm]);
    assert!(resume_shown(&state, 0.0), "paused: Resume, lit");

    op(&mut state, Op::PlayPause);
    assert!(
        state.karaoke.resume_at.is_some(),
        "its count-in, not refused"
    );
}

/// Track `index` where the engine has it: at `at` seconds, `play` as said
/// (nothing told to the core, no tick).
fn at_track(state: &mut State, index: usize, at: f64, play: PlayState) {
    state.playing.track = Some(common::now_track(44_100, state.config.settings(), index));
    state.playing.state = play;
    state.playing.position = at;
}

/// The clock a quarter second on.
fn tick(state: &mut State) -> Vec<Effect> {
    let now = state.now_ms + 250;
    update(state, Action::Tick(now))
}

/// Track `index` heard playing at `at` seconds, the clock a tick on.
fn heard(state: &mut State, index: usize, at: f64) {
    at_track(state, index, at, PlayState::Playing);
    tick(state);
}

/// Track `index` heard on from `from` to `to` seconds without a jump, a
/// tick every quarter second.
fn heard_on(state: &mut State, index: usize, from: f64, to: f64) {
    let mut t = from;
    while t < to - 1e-9 {
        t = (t + 0.25).min(to);
        heard(state, index, t);
    }
}

/// The engine's word that track `index` started from its start and plays.
fn started(state: &mut State, index: usize) {
    let track = common::now_track(44_100, state.config.settings(), index);
    let start = jodel_playback::TrackStart {
        index,
        head: 0,
        info: track.info,
        route: track.route,
        output: track.output,
        device: track.device,
        output_frame: 0,
        from_frame: 0,
    };
    update(state, Action::Engine(Event::TrackStarted(Box::new(start))));
    update(state, Action::Engine(Event::State(PlayState::Playing)));
}

/// The engine's word that it paused, and a tick.
fn engine_paused(state: &mut State) {
    update(state, Action::Engine(Event::State(PlayState::Paused)));
    tick(state);
}

/// Whether the stage shows Resume, lit (`heard`: seconds into the track).
fn resume_shown(state: &State, heard: f64) -> bool {
    use jodeldiplom::view::karaoke::{picture, Next, Word};
    picture(state, 0.1, heard).next
        == Some(Next {
            ready: true,
            word: Word::Resume,
        })
}

/// The number of a count-in drawn at `heard` seconds into the track.
fn count_drawn(state: &State, heard: f64) -> Option<usize> {
    jodeldiplom::view::karaoke::picture(state, 0.1, heard)
        .count
        .map(|(n, _)| n)
}

/// The song Next started heard playing just past its count-in: the tick
/// ends the count-in.
fn counted_in(state: &mut State) {
    let countdown = state.karaoke.countdown.expect("Next's count-in");
    started(state, countdown.index);
    heard(state, countdown.index, countdown.on + 0.5);
    assert_eq!(state.karaoke.countdown, None, "over once heard past it");
    assert_eq!(state.karaoke.held, None);
}

/// Karaoke mode after Next on track 2, its words timed from 20 s: its
/// intro plays at once (the engine started it), heard at `at` seconds,
/// the count-in still to come or under way.
fn in_the_intro(at: f64) -> State {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    timed(&mut state, 2, &[20.0, 24.0]);
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(
        engine(&fx).iter().any(|c| matches!(
            c,
            Command::PlayIn { index: 2, lead } if lead.abs() < 1e-9
        )),
        "{fx:?}"
    );
    started(&mut state, 2);
    heard(&mut state, 2, at);
    assert!(state.karaoke.countdown.is_some(), "its count-in to come");
    assert!(!karaoke::waiting(&state));
    state
}

/// A pause in the intro, before the count-in or during it, gives the
/// song's count-in up: the stage shows Resume (space and enter work), no
/// number stays on the screen, and Resume brings its own count-in. The
/// song's count comes again before its first word where it fits whole.
#[test]
fn a_pause_in_the_intro_during_the_count_in_shows_resume() {
    // In the intro at 11 s, before the count: space pauses.
    let mut state = in_the_intro(11.0);
    let fx = op(&mut state, Op::PlayPause);
    assert_eq!(engine(&fx), [&Command::Pause]);
    engine_paused(&mut state);
    assert_eq!(state.karaoke.countdown, None, "its count-in given up");
    assert!(karaoke::waiting(&state));
    assert!(resume_shown(&state, 11.0));
    assert_eq!(count_drawn(&state, 11.0), None);
    assert_eq!(karaoke::title_shown(&state, 2, 11.0), 0.0, "no title again");
    // Space: Resume's own count-in, then the song goes on.
    let fx = op(&mut state, Op::PlayPause);
    assert!(engine(&fx).is_empty(), "{fx:?}");
    let at = state.karaoke.resume_at.expect("Resume's count-in");
    assert_eq!(count_drawn(&state, 11.0), Some(3));
    let fx = update(&mut state, Action::Tick(at));
    assert_eq!(engine(&fx), [&Command::Resume]);
    // Gone on from 11 s: room for the song's count before its first word.
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    heard_on(&mut state, 2, 11.0, 17.5);
    assert_eq!(count_drawn(&state, 17.5), Some(3), "the song's count again");
    assert!(!resume_shown(&state, 17.5));

    // During the count, "2" showing at 18.5 s: space pauses, and the "2"
    // does not stay.
    let mut state = in_the_intro(17.0);
    heard_on(&mut state, 2, 17.0, 18.5);
    assert_eq!(count_drawn(&state, 18.5), Some(2), "the count shows");
    let fx = op(&mut state, Op::PlayPause);
    assert_eq!(engine(&fx), [&Command::Pause]);
    engine_paused(&mut state);
    assert!(karaoke::waiting(&state));
    assert!(resume_shown(&state, 18.5));
    for heard in [18.5, 18.6, 19.0] {
        assert_eq!(count_drawn(&state, heard), None, "a number left at {heard}");
    }
    assert_eq!(karaoke::title_shown(&state, 2, 18.5), 0.0);
    // Enter: Resume's own count-in; the song goes on once it is over.
    op(&mut state, Op::KaraokeNext);
    let at = state.karaoke.resume_at.expect("Resume's count-in");
    let fx = update(&mut state, Action::Tick(at - 1));
    assert!(engine(&fx).is_empty(), "{fx:?}");
    let fx = update(&mut state, Action::Tick(at));
    assert_eq!(engine(&fx), [&Command::Resume]);
    // Gone on from 18.5 s: no room for the song's count, none (Resume's
    // was the count).
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    heard_on(&mut state, 2, 18.5, 19.5);
    assert_eq!(count_drawn(&state, 19.5), None);
}

/// The engine's word that it paused gives the count-in up whether a key
/// sent the pause or not (the same Paused, here with no key pressed):
/// Resume shows, and goes on after its own count-in.
#[test]
fn an_engine_pause_in_the_intro_shows_resume() {
    let mut state = in_the_intro(11.0);
    engine_paused(&mut state);
    assert_eq!(state.karaoke.countdown, None);
    assert!(karaoke::waiting(&state));
    assert!(resume_shown(&state, 11.0));
    let fx = op(&mut state, Op::PlayPause);
    assert!(engine(&fx).is_empty(), "{fx:?}");
    let at = state.karaoke.resume_at.expect("Resume's count-in");
    let fx = update(&mut state, Action::Tick(at));
    assert_eq!(engine(&fx), [&Command::Resume]);
}

/// Next on a song still seen paused (the mode entered while it was, the
/// engine not at Next yet) keeps its count-in through the ticks and the
/// engine's words for what played before; once the engine started its
/// track, a pause gives it up.
#[test]
fn next_while_still_seen_paused_keeps_its_count_in() {
    let mut state = tab();
    let index = state.queue.cursor;
    at_track(&mut state, index, 5.0, PlayState::Paused);
    op(&mut state, Op::KaraokeEnter);
    timed(&mut state, index, &[20.0, 24.0]);
    op(&mut state, Op::KaraokeNext);
    assert_eq!(state.karaoke.countdown.map(|c| c.index), Some(index));
    tick(&mut state);
    assert!(state.karaoke.countdown.is_some(), "kept at a tick");
    // The engine stops what played, then starts Next's track.
    stopped(&mut state);
    tick(&mut state);
    assert!(state.karaoke.countdown.is_some(), "kept at the stop");
    started(&mut state, index);
    heard(&mut state, index, 11.0);
    assert!(state.karaoke.countdown.is_some(), "kept as it plays");
    engine_paused(&mut state);
    assert_eq!(state.karaoke.countdown, None, "given up at a real pause");
    assert!(resume_shown(&state, 11.0));
}

/// A pause told late (space, then previous on the first song and Next,
/// all before the engine answers) is of what played before Next: Next's
/// count-in stays.
#[test]
fn a_late_pause_keeps_the_count_in_next_gave() {
    let mut state = tab();
    at_track(&mut state, 0, 5.0, PlayState::Playing);
    op(&mut state, Op::KaraokeEnterHere);
    timed(&mut state, 0, &[20.0, 24.0]);
    assert_eq!(engine(&op(&mut state, Op::PlayPause)), [&Command::Pause]);
    // Previous on the first song: the same song, held at its start.
    assert!(engine(&op(&mut state, Op::Previous)).contains(&&Command::Stop));
    assert_eq!(state.karaoke.held, Some(0));
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(
        engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::PlayIn { index: 0, .. })),
        "{fx:?}"
    );
    // The engine answers in order: paused, stopped, Next's track started.
    engine_paused(&mut state);
    assert!(state.karaoke.countdown.is_some(), "kept at the late pause");
    stopped(&mut state);
    started(&mut state, 0);
    heard(&mut state, 0, 1.0);
    assert!(state.karaoke.countdown.is_some_and(|c| c.started));
    assert!(!karaoke::waiting(&state));
}

/// A playback failure during a count-in (the track started or never
/// opened) gives it up and holds the song: Next shows on the stage, and
/// plays it again after its count-in.
#[test]
fn a_failure_during_the_count_in_leaves_next_on_the_stage() {
    use jodeldiplom::view::karaoke::{picture, Next, Word};
    let failure = |index| {
        Action::Engine(Event::Error {
            index,
            error: jodel_playback::Error::NoRoute(jodel_playback::NoRoute {
                reason: "gone".into(),
            }),
            skipped: false,
        })
    };
    let next_shown = |state: &State| {
        matches!(
            picture(state, 0.1, 0.0).next,
            Some(Next {
                ready: true,
                word: Word::Start | Word::Next
            })
        )
    };
    // In the intro: the error, then the stop.
    let mut state = in_the_intro(11.0);
    update(&mut state, failure(Some(2)));
    stopped(&mut state);
    tick(&mut state);
    assert_eq!(state.karaoke.countdown, None);
    assert_eq!(state.karaoke.held, Some(2));
    assert!(karaoke::waiting(&state) && next_shown(&state));
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(
        engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::PlayIn { index: 2, .. })),
        "{fx:?}"
    );
    assert!(state.karaoke.countdown.is_some(), "a count-in again");
    // Next's track never opened: an error, no stop (nothing played).
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    op(&mut state, Op::KaraokeNext);
    assert!(state.karaoke.countdown.is_some());
    update(&mut state, failure(None));
    tick(&mut state);
    assert_eq!(state.karaoke.countdown, None);
    assert!(karaoke::waiting(&state) && next_shown(&state));
    // Next's file fails and is skipped, and the one after fails to open:
    // that failure names the next file, and still gives the count-in up.
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    op(&mut state, Op::KaraokeNext);
    update(
        &mut state,
        Action::Engine(Event::Error {
            index: Some(2),
            error: jodel_playback::Error::NoRoute(jodel_playback::NoRoute {
                reason: "unreadable".into(),
            }),
            skipped: true,
        }),
    );
    assert!(state.karaoke.countdown.is_some(), "a skipped file goes on");
    update(&mut state, failure(Some(3)));
    tick(&mut state);
    assert_eq!(state.karaoke.countdown, None);
    assert_eq!(state.karaoke.held, Some(2));
    assert!(karaoke::waiting(&state) && next_shown(&state));
}

/// Another track started while a count-in waits (a skipped file went on
/// to the next, a mix ran on) ends the count-in: no number for a song not
/// heard, and the song heard plays on.
#[test]
fn another_track_started_ends_the_count_in() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    op(&mut state, Op::KaraokeNext);
    assert!(state.karaoke.countdown.is_some());
    started(&mut state, 3);
    heard(&mut state, 3, 0.5);
    assert_eq!(state.karaoke.countdown, None);
    assert!(!karaoke::waiting(&state), "the song heard plays on");
}

/// Track `index`'s words timed by us, lines starting at `starts` seconds.
fn timed(state: &mut State, index: usize, starts: &[f64]) {
    use jodel_lyrics::{Lyrics, Source};
    use jodeldiplom::work::lyrics::Answer;
    let lrc: String = starts
        .iter()
        .enumerate()
        .map(|(k, &s)| {
            format!(
                "[{:02}:{:05.2}]line {k} goes on\n",
                (s / 60.0) as u32,
                s % 60.0
            )
        })
        .collect();
    let mut ours = jodel_lyrics::spread::split_lines(&Lyrics::parse(&lrc, Source::Lrclib));
    ours.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 1));
    let path = state.queue.paths[index].clone();
    if !state.karaoke.lyrics_wanted.contains(&path) {
        state.karaoke.lyrics_wanted.push(path.clone());
    }
    update(
        state,
        Action::Lyrics(
            path,
            Answer::Found {
                lyrics: Lyrics::parse_text(&lrc, Source::Lrclib),
                timed: Some(ours),
                found: None,
            },
        ),
    );
}

/// The count-in ends as the first word is sung: after a long intro the
/// song plays at once and the count comes in it (space pauses there, esc
/// leaves it playing); sung from 1.2 s in, it starts 1.8 s late, and the
/// title's time later still.
#[test]
fn the_count_in_ends_as_the_first_word_is_sung() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    timed(&mut state, 2, &[30.0, 34.0]);
    assert_eq!(karaoke::first_sung(&state, 2), Some(30.0));
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(
        engine(&fx).iter().any(|c| matches!(
            c,
            Command::PlayIn { index: 2, lead } if lead.abs() < 1e-9
        )),
        "{fx:?}"
    );
    let countdown = state.karaoke.countdown.expect("a count-in");
    assert_eq!(countdown.at(20.0), None, "the intro plays first");
    assert_eq!(countdown.at(27.0).map(|(n, _)| n), Some(3));
    assert_eq!(countdown.at(29.5).map(|(n, _)| n), Some(1));
    assert_eq!(countdown.at(30.0), None);
    // In the intro: space pauses (it is the song, not the silence before).
    let start = common::now_track(44_100, state.config.settings(), 2);
    state.playing.track = Some(start);
    state.playing.state = PlayState::Playing;
    state.playing.position = 5.0;
    let fx = op(&mut state, Op::PlayPause);
    assert_eq!(engine(&fx), [&Command::Pause]);
    // Esc in the intro: the song plays on.
    let fx = op(&mut state, Op::Back);
    assert!(!engine(&fx).contains(&&Command::Stop), "{fx:?}");
    // Sung almost at once: the song starts late enough for its title to
    // show and fade, then the count.
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    timed(&mut state, 2, &[1.2, 5.0]);
    let title = karaoke::TITLE_HOLD + karaoke::TITLE_FADE;
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(
        engine(&fx).iter().any(|c| matches!(
            c,
            Command::PlayIn { index: 2, lead } if (lead - 1.8 - title).abs() < 1e-9
        )),
        "{fx:?}"
    );
    let countdown = state.karaoke.countdown.unwrap();
    assert_eq!(countdown.at(-1.8).map(|(n, _)| n), Some(3));
    assert_eq!(countdown.at(1.0).map(|(n, _)| n), Some(1));
}

/// A song waiting for Next shows its title and artist (asked for, as the
/// queue's rows are), the same as Next opens it: nothing changes or moves
/// until they fade.
#[test]
fn the_title_and_artist_show_while_the_song_waits_and_stay_as_it_starts() {
    use jodeldiplom::view::karaoke::lines_now;
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    state.playing.track = None;
    timed(&mut state, 2, &[1.0, 5.0]);
    let path = state.queue.paths[2].clone();
    state.details.remove(&path);
    state.pending.remove(&path);
    let fx = update(&mut state, Action::Engine(Event::Held { index: 2 }));
    assert!(
        fx.iter()
            .any(|e| matches!(e, Effect::WantDetails(p) if p.contains(&path))),
        "{fx:?}"
    );
    state.details.insert(
        path.clone(),
        jodeldiplom::browser::Details {
            title: Some("A Song".into()),
            artist: Some("Someone".into()),
            ..Default::default()
        },
    );
    let shown = |state: &State| -> Vec<(String, f64)> {
        lines_now(state, 0.2)
            .into_iter()
            .map(|l| (l.text, l.alpha))
            .collect()
    };
    let waiting = shown(&state);
    assert_eq!(
        waiting,
        [("A Song".to_owned(), 1.0), ("Someone".to_owned(), 1.0)]
    );
    // Next: the track opens (its own tags whatever they are), heard from
    // its lead's start; the same two lines, whole.
    op(&mut state, Op::KaraokeNext);
    let lead = state.karaoke.countdown.unwrap().lead();
    assert!(lead > 3.0);
    state.playing.track = Some(common::now_track(44_100, state.config.settings(), 2));
    state.playing.state = PlayState::Playing;
    assert_eq!(
        lines_now(&state, -lead + 0.2)
            .into_iter()
            .map(|l| (l.text, l.alpha))
            .collect::<Vec<_>>(),
        waiting
    );
}

/// The title shows once, as the song starts: not again when the count-in
/// is over (its record gone), which hid the first lines being sung. Here
/// with lyrics heard by machine learning, whose warning goes with it.
#[test]
fn the_title_shows_once_and_not_again_after_the_count_in() {
    use jodel_lyrics::{Lyrics, Maker, Source};
    use jodeldiplom::core::karaoke::SongLyrics;
    use jodeldiplom::view::karaoke::{lines_now, LineKind};
    use jodeldiplom::work::lyrics::Answer;
    let mut state = tab();
    let lrc = "[00:00.42]<00:00.42>Ja,<00:00.70> <00:01.50>Dynamite<00:02.08>\n\
               [00:05.54]<00:05.54>null<00:05.78> <00:05.94>null<00:06.16>\n";
    let mut timed = Lyrics::parse(lrc, Source::Transcribed(Maker::new("asr", 2)));
    timed.timing.origin = jodel_lyrics::Origin::Aligner(Maker::new("ctc:test", 1));
    let mut text = timed.clone();
    text.drop_times();
    for path in state.queue.paths.clone() {
        let answer = Answer::Found {
            lyrics: text.clone(),
            timed: Some(timed.clone()),
            found: None,
        };
        state
            .karaoke
            .lyrics
            .insert(path, SongLyrics::from_answer(answer));
    }
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    op(&mut state, Op::KaraokeNext);
    let lead = state.karaoke.countdown.unwrap().lead();
    started(&mut state, 2);
    // Heard from the lead's start to 10 s in, a tick every quarter second.
    let mut titled_after_count = Vec::new();
    let mut warned = false;
    let mut t = -lead;
    while t < 10.0 {
        state.playing.position = t;
        state.now_ms += 250;
        let now = state.now_ms;
        update(&mut state, Action::Tick(now));
        let lines = lines_now(&state, t);
        let title = lines.iter().any(|l| l.kind == LineKind::Title);
        warned |= lines.iter().any(|l| l.kind == LineKind::Warning);
        if title && t > 0.0 {
            titled_after_count.push(t);
        }
        t += 0.25;
    }
    assert!(warned, "the warning shows with the title");
    assert!(state.karaoke.countdown.is_none(), "the count-in is over");
    assert!(
        titled_after_count.is_empty(),
        "the title again at {titled_after_count:?}"
    );
}

/// Shift+enter (or shift+click on the button) goes into the mode where the
/// song is: nothing stops, nothing counts in, the voice down at once.
#[test]
fn shift_enter_goes_into_the_mode_where_the_song_is() {
    use jodeldiplom::core::keymap::{lookup, Key, KeyCode, Meaning};
    let mut state = tab();
    assert_eq!(
        lookup(&state, Key::shift(KeyCode::Enter)),
        Some(Meaning::Op(Op::KaraokeEnterHere))
    );
    // The button's press with shift held is the same.
    let enter = Tab::of(&state).enter;
    assert_eq!(
        (enter.op, enter.shifted),
        (Op::KaraokeEnter, Op::KaraokeEnterHere)
    );
    let fx = op(&mut state, Op::KaraokeEnterHere);
    assert_eq!(state.screen, Screen::Karaoke);
    assert!(!engine(&fx).iter().any(|c| matches!(
        c,
        Command::Stop | Command::Play(_) | Command::PlayIn { .. } | Command::Seek(_)
    )));
    assert_eq!(state.karaoke.held, None);
    assert_eq!(state.karaoke.countdown, None);
    assert!(!karaoke::waiting(&state), "the song plays on: no Next");
    assert_eq!(voice_sent(&fx), Some(voice_gain(20)));
    // Space pauses it as any song playing in the mode.
    let fx = op(&mut state, Op::PlayPause);
    assert_eq!(engine(&fx), [&Command::Pause]);
}

/// `r` records what the echo canceller works with, on the tab and in the
/// mode (the app writes it).
#[test]
fn r_records_the_echo_canceller() {
    let mut state = tab();
    assert!(op(&mut state, Op::KaraokeRecordEcho).contains(&Effect::RecordEcho));
    op(&mut state, Op::KaraokeEnterHere);
    assert!(op(&mut state, Op::KaraokeRecordEcho).contains(&Effect::RecordEcho));
}

#[test]
fn the_mode_arms_no_transitions_and_makes_no_jumps() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    for o in [
        Op::TransitionGo,
        Op::JumpBar(0),
        Op::JumpBarAtEnd(1),
        Op::SeekForward,
        Op::SeekBack,
    ] {
        let fx = op(&mut state, o);
        assert!(engine(&fx).is_empty(), "{o:?}: {fx:?}");
    }
}

#[test]
fn esc_during_a_count_in_calls_the_start_off() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    op(&mut state, Op::KaraokeNext);
    // The count-in is heard: the track started, a second before its start.
    let start = common::now_track(44_100, state.config.settings(), 2);
    state.playing.track = Some(start);
    state.playing.state = PlayState::Playing;
    state.playing.position = -1.0;
    let fx = op(&mut state, Op::Back);
    assert!(engine(&fx).contains(&&Command::Stop), "{fx:?}");
    assert_eq!(state.karaoke.held, Some(2));
    assert_eq!(state.screen, Screen::Main);
}

#[test]
fn next_in_the_mode_holds_the_next_song_for_start() {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    let fx = op(&mut state, Op::Skip);
    assert_eq!(engine(&fx), [&Command::Stop]);
    assert_eq!(state.karaoke.held, Some(2));
}

#[test]
fn lyrics_are_asked_for_on_the_tab_and_follow_the_song() {
    use jodel_lyrics::{Lyrics, Source};
    use jodeldiplom::view::karaoke::{lines_now, LineKind};
    use jodeldiplom::work::lyrics::Answer;
    let mut state = common::transition_state(120, 40);
    state.side = Side::Browser;
    // Not asked for away from Karaoke.
    let fx = update(&mut state, Action::Tick(1));
    assert!(!fx.iter().any(|e| matches!(e, Effect::WantLyrics(_))));
    let fx = update(&mut state, Action::ShowSide(Side::Karaoke));
    let asked = fx.iter().find_map(|e| match e {
        Effect::WantLyrics(paths) => Some(paths.clone()),
        _ => None,
    });
    let playing = state.playing.track.as_ref().unwrap().index;
    assert_eq!(
        asked.as_deref(),
        Some(&state.queue.paths[playing..(playing + 3).min(state.queue.paths.len())])
    );
    // Words found, then timed by us (here: a stand-in that puts the
    // lines at 10, 14 and 30 s and splits them by syllables).
    let lrc = "[00:10.00]one two three\n[00:14.00]four five\n[00:30.00]six\n";
    let mut ours = jodel_lyrics::spread::split_lines(&Lyrics::parse(lrc, Source::Lrclib));
    ours.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 1));
    let path = state.queue.paths[playing].clone();
    update(
        &mut state,
        Action::Lyrics(
            path,
            Answer::Found {
                lyrics: Lyrics::parse_text(lrc, Source::Lrclib),
                timed: Some(ours),
                found: None,
            },
        ),
    );
    // As the song starts (heard from 0 s here): its title and artist
    // alone, then fading out, then the first line alone until it is sung.
    state.playing.position = 0.0;
    let now = state.now_ms + 1_000;
    update(&mut state, Action::Tick(now));
    let title = |t: f64| -> Vec<(String, f64)> {
        lines_now(&state, t)
            .into_iter()
            .map(|l| (l.text, l.alpha))
            .collect()
    };
    let opening = title(0.5);
    assert!(
        !opening.is_empty()
            && opening
                .iter()
                .all(|(t, a)| t != "one two three" && *a == 1.0)
    );
    let fading = title(2.5);
    assert!(
        fading.iter().all(|(_, a)| (*a - 0.5).abs() < 1e-9),
        "{fading:?}"
    );
    for t in [3.5, 8.5] {
        let alone = lines_now(&state, t);
        assert_eq!(alone.len(), 1, "{alone:?}");
        assert_eq!(
            (alone[0].text.as_str(), alone[0].kind, alone[0].fill),
            ("one two three", LineKind::Current, 0.0)
        );
    }
    // Sung: filling from the left at a sung pace (three syllables,
    // 0.9 s), the next lines after it.
    let now = lines_now(&state, 10.5);
    let current = now.iter().find(|l| l.kind == LineKind::Current).unwrap();
    assert_eq!(current.text, "one two three");
    assert!(current.fill > 0.2 && current.fill < 1.0, "{}", current.fill);
    assert!(now
        .iter()
        .any(|l| l.text == "four five" && l.kind == LineKind::Next));
    // A long pause: a note, the line before it sung.
    let pause = lines_now(&state, 20.0);
    assert!(pause.iter().any(|l| l.text == "♪"));
    assert!(pause
        .iter()
        .any(|l| l.text == "four five" && l.kind == LineKind::Previous));
    // Within two seconds of the next line, the pause ends: it moves up to
    // be sung, not filled yet, the line before staying where it was.
    let next = lines_now(&state, 29.0);
    assert!(next
        .iter()
        .any(|l| l.text == "six" && l.kind == LineKind::Current && l.fill == 0.0));
    assert!(next
        .iter()
        .any(|l| l.text == "four five" && l.kind == LineKind::Previous));
    // The mode draws the words `karaoke_lead` ahead of what is heard (0.2 s
    // by default), to be read before they are sung.
    assert_eq!(state.config.karaoke_lead, 200);
    let mut shown = state.clone();
    shown.screen = Screen::Karaoke;
    let p = jodeldiplom::view::karaoke::picture(&shown, 0.1, 10.3);
    let ahead = lines_now(&shown, 10.5);
    assert_eq!(p.lines, ahead);
    assert_ne!(p.lines, lines_now(&shown, 10.3), "not where the voice is");
    // The tab says what was found.
    let lyrics = karaoke::lyrics_of(&state, playing).unwrap();
    assert_eq!(lyrics.describe(), "from LRCLIB, words timed (ctc:test)");
}

/// K27b: karaoke sings a line put in where the recogniser heard it as any
/// line, and shows nothing of a stretch of words missing: what was heard
/// there is the editor's hint, never lyrics.
#[test]
fn karaoke_sings_a_line_put_in_as_any_and_shows_nothing_of_words_missing() {
    use jodel_lyrics::{Heard, Line, Lyrics, Source};
    use jodeldiplom::view::karaoke::{lines_now, LineKind};
    use jodeldiplom::work::lyrics::Answer;
    let mut state = common::transition_state(120, 40);
    state.side = Side::Browser;
    update(&mut state, Action::ShowSide(Side::Karaoke));
    let text = "[00:10.00]one two three\n[00:14.00]four five\n";
    let lrc = format!("{text}[00:30.00]four five\n");
    let mut ours = jodel_lyrics::spread::split_lines(&Lyrics::parse(&lrc, Source::Lrclib));
    ours.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 1));
    let heard = |start: f64, end: f64, text: &str| Heard {
        start,
        end,
        text: text.into(),
    };
    ours.lines[2].heard = Some(heard(29.5, 32.0, "four five"));
    let missing = Line::missing_words(heard(18.0, 26.0, "la di da"));
    ours.lines.insert(2, missing);
    let playing = state.playing.track.as_ref().unwrap().index;
    let path = state.queue.paths[playing].clone();
    let found = Answer::Found {
        lyrics: Lyrics::parse_text(text, Source::Lrclib),
        timed: Some(ours),
        found: None,
    };
    update(&mut state, Action::Lyrics(path, found));
    for t in [16.0, 20.0, 24.0, 27.0, 30.5] {
        let lines = lines_now(&state, t);
        assert!(
            lines.iter().all(|l| !l.text.contains("la di da")),
            "{t}: {lines:?}"
        );
    }
    let sung = lines_now(&state, 30.5);
    assert!(
        sung.iter()
            .any(|l| l.text == "four five" && l.kind == LineKind::Current),
        "{sung:?}"
    );
}

#[test]
fn the_microphone_is_open_while_karaoke_shows() {
    let _guard = jodel_testkit::real_time();
    use jodel_output::input::Input;
    use jodel_output::SimClock;
    use jodeldiplom::app::{App, AppOptions, Output};
    use std::sync::{Arc, Mutex};
    let tree = common::music_tree("karaoke-mic");
    let mut options = AppOptions::new(tree.album.clone());
    options.output = Output::Null(SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    // Each microphone opened: the id asked for, and the input.
    type Opened = Vec<(Option<String>, Input)>;
    let opened: Arc<Mutex<Opened>> = Arc::default();
    let log = opened.clone();
    options.mic = Arc::new(move |id| {
        let (input, _feed) = Input::feed(48_000, 240);
        log.lock()
            .unwrap()
            .push((id.map(str::to_owned), input.clone()));
        Ok(input)
    });
    options.mics = Arc::new(|| {
        Ok(vec![
            ("a".into(), "Mic A".into()),
            ("b".into(), "Mic B".into()),
        ])
    });
    let mut app = common::fitted_app(options, 120, 40);
    assert!(opened.lock().unwrap().is_empty());
    // Opened in the background: the tab shows at once, the microphone
    // comes after (however long the thread opening it takes to run).
    let open = |app: &mut App| {
        let wait = std::time::Duration::from_secs(30);
        common::wait_for(app, wait, |a| a.state.karaoke.mic.name.is_some())
    };
    app.dispatch(Action::ShowSide(Side::Karaoke));
    assert!(open(&mut app));
    assert_eq!(opened.lock().unwrap().len(), 1);
    // Nothing plays, yet the window keeps drawing: the meter moves with
    // the voice (K14).
    assert_ne!(app.state.playing.state, jodel_playback::PlayState::Playing);
    assert!(app.animating());
    // It is listened to, never played: the sliders have nothing to do with it.
    let input = opened.lock().unwrap()[0].1.clone();
    assert!(input.echo_cancel(), "its echo canceller on (karaoke_echo)");
    // `i`: the next one, kept in the settings, opened at once.
    app.dispatch(Action::Op(Op::MicNext));
    assert!(open(&mut app));
    assert_eq!(app.state.config.karaoke_mic_device.as_deref(), Some("a"));
    assert_eq!(
        opened.lock().unwrap().last().unwrap().0.as_deref(),
        Some("a")
    );
    // Away from Karaoke it closes.
    app.dispatch(Action::ShowSide(Side::Browser));
    assert!(app.state.karaoke.mic.name.is_none());
    let opens = opened.lock().unwrap().len();
    app.dispatch(Action::Tick(1));
    assert_eq!(opened.lock().unwrap().len(), opens);
    app.shutdown();
}

/// The ids each microphone was opened with, in turn.
type OpenedIds = std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>;

/// A player on the null output whose microphones are listed as `mics` and
/// open as `open` says; the ids asked for kept in the log it gives, and
/// how often they were listed; its settings saved to
/// `settings/config.toml` under `tree`'s root.
fn mic_player(
    tree: &common::Tree,
    mics: Vec<(&'static str, &'static str)>,
    open: fn(Option<&str>) -> Result<(), String>,
) -> (
    jodeldiplom::app::App,
    OpenedIds,
    std::sync::Arc<std::sync::atomic::AtomicUsize>,
) {
    use jodel_output::input::Input;
    use jodel_output::SimClock;
    use jodeldiplom::app::{AppOptions, Output};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let config_file = tree.root.join("settings").join("config.toml");
    durable::write_atomic(&config_file, b"").unwrap();
    let mut options = AppOptions::new(tree.album.clone());
    options.output = Output::Null(SimClock::Realtime);
    options.devices = Arc::new(|| Ok(Vec::new()));
    options.config_file = Some(config_file);
    let opened: Arc<Mutex<Vec<Option<String>>>> = Arc::default();
    let log = opened.clone();
    options.mic = Arc::new(move |id| {
        log.lock().unwrap().push(id.map(str::to_owned));
        open(id).map(|()| Input::feed(48_000, 240).0)
    });
    let listed = Arc::new(AtomicUsize::new(0));
    let count = listed.clone();
    options.mics = Arc::new(move || {
        count.fetch_add(1, Ordering::SeqCst);
        Ok(mics
            .iter()
            .map(|&(id, name)| (id.to_owned(), name.to_owned()))
            .collect())
    });
    (common::fitted_app(options, 120, 40), opened, listed)
}

/// Waits until the microphones' list open has its microphones.
fn mics_listed(app: &mut jodeldiplom::app::App) -> bool {
    common::wait_for(app, std::time::Duration::from_secs(30), |a| {
        a.state
            .karaoke
            .mic_list
            .as_ref()
            .is_some_and(|l| l.mics.is_some())
    })
}

/// K6b: the microphones' list opens from the microphone's name, listed
/// afresh each time; one chosen there is taken as `i` takes one: kept in
/// the settings (and saved), opened at once, said; marked as chosen the
/// next time the list opens. `i` goes on from it; the list closes as the
/// tab is left.
#[test]
fn a_microphone_chosen_from_the_list_is_kept_as_i_keeps_one() {
    use jodeldiplom::config::Config;
    use jodeldiplom::view::choices::{self, Mark};
    use std::sync::atomic::Ordering;
    let _guard = jodel_testkit::real_time();
    let tree = common::music_tree("karaoke-mic-list");
    let mics = vec![("a", "Mic A"), ("b", "Mic B"), ("c", "Mic C")];
    let (mut app, opened, listed) = mic_player(&tree, mics, |_| Ok(()));
    let wait = std::time::Duration::from_secs(30);
    let open = |app: &mut jodeldiplom::app::App| {
        common::wait_for(app, wait, |a| a.state.karaoke.mic.name.is_some())
    };
    app.dispatch(Action::ShowSide(Side::Karaoke));
    assert!(open(&mut app));
    // Nothing listed until the list opens; then in the background.
    assert_eq!(listed.load(Ordering::SeqCst), 0);
    app.dispatch(Action::MicList);
    assert!(choices::mics(&app.state).unwrap().note.is_some(), "listing");
    assert!(mics_listed(&mut app));
    assert_eq!(listed.load(Ordering::SeqCst), 1);
    let list = choices::mics(&app.state).unwrap();
    let names: Vec<&str> = list.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Mic A", "Mic B", "Mic C"]);
    // The system's default is open, none of them named in the settings.
    assert!(list.entries.iter().all(|e| e.mark == Mark::Other));
    // Mic C chosen: the list closes, the settings keep it, it opens.
    app.dispatch(Action::ChooseMic(2));
    assert!(app.state.karaoke.mic_list.is_none());
    assert_eq!(app.state.config.karaoke_mic_device.as_deref(), Some("c"));
    let config_file = tree.root.join("settings").join("config.toml");
    let (saved, _) = Config::load(&config_file).unwrap();
    assert_eq!(saved.karaoke_mic_device.as_deref(), Some("c"));
    assert_eq!(
        app.state.message.as_ref().map(|m| m.text.as_str()),
        Some("Microphone: Mic C")
    );
    assert!(open(&mut app));
    assert_eq!(opened.lock().unwrap().last().unwrap().as_deref(), Some("c"));
    // Opened again, listed again (the choice itself listed nothing): Mic C
    // the one chosen.
    app.dispatch(Action::MicList);
    assert!(mics_listed(&mut app));
    assert_eq!(listed.load(Ordering::SeqCst), 2);
    let marks: Vec<(Mark, bool)> = choices::mics(&app.state)
        .unwrap()
        .entries
        .iter()
        .map(|e| (e.mark, e.selected))
        .collect();
    assert_eq!(
        marks,
        [
            (Mark::Other, false),
            (Mark::Other, false),
            (Mark::Chosen, true)
        ]
    );
    // A second press closes it.
    app.dispatch(Action::MicList);
    assert!(app.state.karaoke.mic_list.is_none());
    // `i` goes on from the one chosen, round to the first.
    app.dispatch(Action::Op(Op::MicNext));
    // Not while it opens; once open, leaving the tab closes the list.
    app.dispatch(Action::MicList);
    assert!(app.state.karaoke.mic_list.is_none());
    assert!(open(&mut app));
    assert_eq!(app.state.config.karaoke_mic_device.as_deref(), Some("a"));
    app.dispatch(Action::MicList);
    assert!(app.state.karaoke.mic_list.is_some());
    app.dispatch(Action::ShowSide(Side::Browser));
    assert!(app.state.karaoke.mic_list.is_none());
    app.shutdown();
}

/// K6b: a microphone chosen from the list that does not open is said as
/// one `i` takes is: kept in the settings, the tab says why, its list
/// still opens (the one chosen marked), and another chosen there opens.
#[test]
fn a_microphone_chosen_from_the_list_that_does_not_open_says_why() {
    use jodeldiplom::view::choices::{self, Mark};
    use jodeldiplom::view::karaoke::Mic;
    let _guard = jodel_testkit::real_time();
    let tree = common::music_tree("karaoke-mic-failed");
    let mics = vec![("a", "Mic A"), ("busy", "Mic Busy")];
    let (mut app, opened, _) = mic_player(&tree, mics, |id| match id {
        Some("busy") => Err("the device is in use".into()),
        _ => Ok(()),
    });
    let wait = std::time::Duration::from_secs(30);
    app.dispatch(Action::ShowSide(Side::Karaoke));
    assert!(common::wait_for(&mut app, wait, |a| a
        .state
        .karaoke
        .mic
        .name
        .is_some()));
    app.dispatch(Action::MicList);
    assert!(mics_listed(&mut app));
    app.dispatch(Action::ChooseMic(1));
    assert_eq!(app.state.config.karaoke_mic_device.as_deref(), Some("busy"));
    assert!(common::wait_for(&mut app, wait, |a| a
        .state
        .karaoke
        .mic
        .error
        .is_some()));
    assert_eq!(
        opened.lock().unwrap().last().unwrap().as_deref(),
        Some("busy")
    );
    let shown = Tab::of(&app.state);
    assert_eq!(shown.mic, Mic::Failed("the device is in use".into()));
    assert_eq!(shown.mic_opener.as_deref(), Some("another"));
    // Its list opens still, the one that failed the one chosen.
    app.dispatch(Action::MicList);
    assert!(mics_listed(&mut app));
    let marks: Vec<Mark> = choices::mics(&app.state)
        .unwrap()
        .entries
        .iter()
        .map(|e| e.mark)
        .collect();
    assert_eq!(marks, [Mark::Other, Mark::Chosen]);
    // Another chosen opens.
    app.dispatch(Action::ChooseMic(0));
    assert!(common::wait_for(&mut app, wait, |a| a
        .state
        .karaoke
        .mic
        .name
        .is_some()));
    assert_eq!(app.state.karaoke.mic.error, None);
    assert_eq!(app.state.config.karaoke_mic_device.as_deref(), Some("a"));
    app.shutdown();
}

/// K6b: a microphone gone after the list was listed (unplugged) is chosen
/// as listed, without listing again; opening it fails in the background,
/// which says why, as for any microphone that does not open.
#[test]
fn a_microphone_gone_since_it_was_listed_says_why_when_chosen() {
    use std::sync::atomic::Ordering;
    let _guard = jodel_testkit::real_time();
    let tree = common::music_tree("karaoke-mic-gone");
    let mics = vec![("a", "Mic A"), ("gone", "Mic Unplugged")];
    let (mut app, opened, listed) = mic_player(&tree, mics, |id| match id {
        Some("gone") => Err("no such device".into()),
        _ => Ok(()),
    });
    let wait = std::time::Duration::from_secs(30);
    app.dispatch(Action::ShowSide(Side::Karaoke));
    assert!(common::wait_for(&mut app, wait, |a| a
        .state
        .karaoke
        .mic
        .name
        .is_some()));
    app.dispatch(Action::MicList);
    assert!(mics_listed(&mut app));
    app.dispatch(Action::ChooseMic(1));
    assert_eq!(listed.load(Ordering::SeqCst), 1, "not listed again");
    assert_eq!(
        app.state.message.as_ref().map(|m| m.text.as_str()),
        Some("Microphone: Mic Unplugged")
    );
    assert!(common::wait_for(&mut app, wait, |a| a
        .state
        .karaoke
        .mic
        .error
        .is_some()));
    assert_eq!(
        opened.lock().unwrap().last().unwrap().as_deref(),
        Some("gone")
    );
    assert_eq!(
        Tab::of(&app.state).mic,
        jodeldiplom::view::karaoke::Mic::Failed("no such device".into())
    );
    app.shutdown();
}

/// The microphones' list as the core keeps it, from `state`'s side: the
/// microphone open as "Mic A".
fn mic_list_state(side: Side) -> State {
    let mut state = tab();
    state.side = side;
    state.desk.selected = jodeldiplom::core::desk::Channel::Mic;
    state.karaoke.mic.id = Some("a".into());
    state.karaoke.mic.name = Some("Mic A".into());
    state
}

/// Microphones A and B, as listed.
fn two_mics() -> Vec<jodeldiplom::core::mics::MicChoice> {
    [("a", "Mic A"), ("b", "Mic B")]
        .map(|(id, name)| jodeldiplom::core::mics::MicChoice {
            id: id.into(),
            name: name.into(),
        })
        .to_vec()
}

/// K6b, in the core: the list opens only while the microphone is open or
/// did not open; a listing that comes after it closed is dropped; a choice
/// of an entry not there (past the end, or before the listing came) only
/// closes it; on the Mixer tab it opens from the MIC strip, and closes
/// when another strip is selected.
#[test]
fn the_microphones_list_takes_only_what_belongs_to_it() {
    use jodeldiplom::core::desk::{Channel, DeskAction};
    use jodeldiplom::core::mics::MicPick;
    for side in [Side::Karaoke, Side::Mixer] {
        let mut state = mic_list_state(side);
        // Not while the microphone is opening.
        let name = state.karaoke.mic.name.take();
        assert!(!update(&mut state, Action::MicList).contains(&Effect::ListMics));
        assert!(state.karaoke.mic_list.is_none());
        state.karaoke.mic.name = name;
        // Opened: listed afresh; a second press closes it.
        let fx = update(&mut state, Action::MicList);
        assert!(fx.contains(&Effect::ListMics), "{side:?}: {fx:?}");
        assert_eq!(state.karaoke.mic_list.as_ref().map(|l| l.on), Some(side));
        update(&mut state, Action::MicList);
        assert!(state.karaoke.mic_list.is_none());
        // A late listing with no list open is dropped.
        update(&mut state, Action::Mics(Ok(two_mics())));
        assert!(state.karaoke.mic_list.is_none());
        // Chosen before the listing came: nothing chosen, closed.
        update(&mut state, Action::MicList);
        let fx = update(&mut state, Action::ChooseMic(0));
        assert!(!fx.iter().any(|e| matches!(e, Effect::ChooseMic(_))));
        assert!(state.karaoke.mic_list.is_none());
        // Past the end: the same.
        update(&mut state, Action::MicList);
        update(&mut state, Action::Mics(Ok(two_mics())));
        let fx = update(&mut state, Action::ChooseMic(2));
        assert!(!fx.iter().any(|e| matches!(e, Effect::ChooseMic(_))));
        assert!(state.karaoke.mic_list.is_none());
        // Mic B chosen: taken as listed.
        update(&mut state, Action::MicList);
        update(&mut state, Action::Mics(Ok(two_mics())));
        let fx = update(&mut state, Action::ChooseMic(1));
        assert!(
            fx.contains(&Effect::ChooseMic(MicPick::Device(two_mics()[1].clone()))),
            "{side:?}: {fx:?}"
        );
        assert!(state.karaoke.mic_list.is_none());
    }
    // On the Mixer tab, another strip selected: the strip stops
    // listening, and the list closes.
    let mut state = mic_list_state(Side::Mixer);
    update(&mut state, Action::MicList);
    update(&mut state, Action::Mics(Ok(two_mics())));
    assert!(state.karaoke.mic_list.is_some());
    update(&mut state, Action::Desk(DeskAction::Select(Channel::Main)));
    assert!(state.karaoke.mic_list.is_none());
    // Not from the Mixer tab while the MIC strip is not selected.
    assert!(!update(&mut state, Action::MicList).contains(&Effect::ListMics));
    assert!(state.karaoke.mic_list.is_none());
}

#[test]
fn the_speech_model_is_found_where_the_build_put_it() {
    use jodeldiplom::work::lyrics::models::{model_in, MODEL_DIR, MODEL_FILE};
    let root = jodel_testkit::TempDir::new("model");
    let put = |dir: &std::path::Path| {
        durable::write_atomic(&dir.join(MODEL_DIR).join(MODEL_FILE), b"x").unwrap();
        dir.join(MODEL_DIR).join(MODEL_FILE)
    };
    let exe = root.join("release");
    let settings = root.join("settings");
    std::fs::create_dir_all(&exe).unwrap();
    assert_eq!(model_in(Some(&exe), Some(&settings)), None);
    // Where earlier players downloaded it.
    let old = put(&settings);
    assert_eq!(model_in(Some(&exe), Some(&settings)), Some(old));
    // In the app bundle: Contents/MacOS/../Resources/models.
    let bundle = root.join("Contents");
    std::fs::create_dir_all(bundle.join("MacOS")).unwrap();
    put(&bundle.join("Resources"));
    let found = model_in(Some(&bundle.join("MacOS")), Some(&settings)).unwrap();
    assert!(found.starts_with(bundle.join("MacOS")), "{found:?}");
    // Beside the binary comes first.
    let beside = put(&exe);
    assert_eq!(model_in(Some(&exe), Some(&settings)), Some(beside));
    // Nothing to download in the player: `d` on the tab does nothing.
    let state = tab();
    let d = jodeldiplom::core::keymap::lookup(&state, jodeldiplom::core::keymap::Key::ch('d'));
    assert!(
        !matches!(d, Some(jodeldiplom::core::keymap::Meaning::Op(_))),
        "{d:?}"
    );
}

#[test]
fn the_speech_recogniser_is_found_beside_the_speech_model() {
    use jodeldiplom::work::lyrics::models::{asr_model_in, ASR_FILE, MODEL_DIR};
    let root = jodel_testkit::TempDir::new("asr");
    let exe = root.join("Contents").join("MacOS");
    let settings = root.join("settings");
    std::fs::create_dir_all(&exe).unwrap();
    assert_eq!(asr_model_in(Some(&exe), Some(&settings)), None);
    let resources = root.join("Contents").join("Resources").join(MODEL_DIR);
    durable::write_atomic(&resources.join(ASR_FILE), b"x").unwrap();
    let found = asr_model_in(Some(&exe), Some(&settings)).unwrap();
    assert!(found.ends_with(ASR_FILE), "{found:?}");
}

/// In the mode, Next is the stage's button and nothing of the cells; the
/// game is set on the tab (the window's switches there:
/// `the_sliders_and_buttons_take_clicks`), not in the mode.
#[test]
fn next_is_the_stages_button_and_the_game_is_set_on_the_tab() {
    let mut state = tab();
    // In the mode, waiting: Next is the stage's button, from the moment the
    // mode opens, never among the controls (which wait for the pointer
    // near the bottom; a press on the button is Next:
    // `next_is_next_by_click_during_and_after_the_reveal`).
    op(&mut state, Op::KaraokeEnter);
    stopped(&mut state);
    assert!(!karaoke::controls::shown(&state));
    let shown = jodeldiplom::view::karaoke::picture(&state, 0.1, 0.0);
    use jodeldiplom::view::karaoke::{Next, Word};
    assert_eq!(
        shown.next,
        Some(Next {
            ready: true,
            word: Word::Start
        }),
        "entering the mode: Start"
    );
    // The game is set on the tab, not here: it stays as it is from a
    // song's start to its end. No keys for it, and the ops do nothing.
    use jodeldiplom::core::keymap::{lookup, Key, Meaning};
    let before = state.config.clone();
    for (key, o) in [('g', Op::KaraokeGame), ('p', Op::KaraokeNotes)] {
        assert!(!matches!(lookup(&state, Key::ch(key)), Some(Meaning::Op(x)) if x == o));
        op(&mut state, o);
    }
    assert_eq!(state.config, before);
    // On the tab: the game and the notes are its switches.
    op(&mut state, Op::Back);
    let ops: Vec<Op> = Tab::of(&state).switches.iter().map(|s| s.op).collect();
    assert_eq!(ops, [Op::KaraokeGame, Op::KaraokeNotes, Op::KaraokeKeep]);
}

/// A song cannot be sung until its lyrics are ready: while they are looked
/// for, while their words are timed, or when there are none (none found,
/// an instrumental) the mode does not open for it, Next does not play it,
/// and the status line (and the greyed button, the greyed Next) says why.
#[test]
fn no_karaoke_for_a_song_until_its_lyrics_are_ready() {
    use jodeldiplom::work::lyrics::Answer;
    let none = |state: &mut State, index: usize, answer: Answer| {
        let path = state.queue.paths[index].clone();
        if !state.karaoke.lyrics_wanted.contains(&path) {
            state.karaoke.lyrics_wanted.push(path.clone());
        }
        update(state, Action::Lyrics(path, answer));
    };
    let mut state = tab();
    let playing = state.playing.track.as_ref().unwrap().index;
    none(&mut state, playing, Answer::NotFound);
    assert!(karaoke::not_singable(&state, playing).is_some());
    let fx = op(&mut state, Op::KaraokeEnter);
    assert_eq!(state.screen, Screen::Main, "not into the mode");
    assert!(engine(&fx).is_empty(), "nothing stopped: {fx:?}");
    let said = state
        .message
        .as_ref()
        .map(|m| m.text.clone())
        .unwrap_or_default();
    assert!(said.starts_with("No karaoke for "), "{said}");
    // Still looked for (a big folder queued, not got to yet): not yet.
    use jodeldiplom::core::karaoke::{ModelState, SongLyrics};
    let mut state = tab();
    state.preparing.push(jodeldiplom::core::Job::Lyrics);
    let path = state.queue.paths[playing].clone();
    state
        .karaoke
        .lyrics
        .insert(path.clone(), SongLyrics::Pending);
    let why = |state: &State| karaoke::not_singable(state, playing).map(|n| n.why());
    let timing = "still being prepared: its lyrics, found or heard, and timed";
    assert_eq!(why(&state).as_deref(), Some(timing));
    op(&mut state, Op::KaraokeEnter);
    assert_eq!(state.screen, Screen::Main);
    // Found, the speech model there to time them: not until they are.
    let lyrics = jodel_lyrics::Lyrics::parse_text("la la", jodel_lyrics::Source::Lrclib);
    state.karaoke.lyrics.insert(
        path.clone(),
        SongLyrics::from_answer(Answer::Found {
            lyrics,
            timed: None,
            found: None,
        }),
    );
    state.karaoke.model = ModelState::Ready;
    assert_eq!(why(&state).as_deref(), Some(timing));
    // The timing over (it failed: sung as they are), or no model: in.
    update(
        &mut state,
        Action::Ready {
            path,
            job: jodeldiplom::core::Job::Lyrics,
            facts: None,
        },
    );
    assert_eq!(karaoke::not_singable(&state, playing), None);
    op(&mut state, Op::KaraokeEnter);
    assert_eq!(state.screen, Screen::Karaoke);
    // In the mode, the song held is an instrumental: Next says why.
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    none(&mut state, 2, Answer::Instrumental);
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(
        !engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::PlayIn { .. })),
        "{fx:?}"
    );
    let said = state
        .message
        .as_ref()
        .map(|m| m.text.clone())
        .unwrap_or_default();
    assert!(
        said.contains("instrumental") && said.contains("N for the next song"),
        "{said}"
    );
}

#[test]
fn the_tab_says_how_well_the_text_fits_the_song() {
    use jodel_lyrics::{Fit, Lyrics, Source};
    use jodeldiplom::core::karaoke::SongLyrics;
    use jodeldiplom::work::lyrics::Answer;
    let said = |fit: Option<Fit>| {
        let lyrics = Lyrics::parse_text("One line\nTwo lines", Source::Lrclib);
        let mut timed = lyrics.clone();
        timed.timing.detail = jodel_lyrics::Detail::Words;
        timed.timing.origin =
            jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 1));
        timed.timing.fit = fit;
        SongLyrics::from_answer(Answer::Found {
            lyrics,
            timed: Some(timed),
            found: None,
        })
        .describe()
    };
    assert_eq!(said(None), "from LRCLIB, words timed (ctc:test)");
    assert!(said(Some(Fit::new(0.78, false))).ends_with("; fits the song (78 % heard)"));
    assert!(said(Some(Fit::new(0.64, true)))
        .ends_with("; its first text did not fit the song, this one does (64 % heard)"));
    assert!(said(Some(Fit::new(0.31, false))).ends_with("; may not fit the song (only 31 % heard)"));
}

#[test]
fn g_and_p_set_the_game_and_are_saved() {
    let mut state = tab();
    assert!(state.config.karaoke_game && state.config.karaoke_notes);
    let fx = op(&mut state, Op::KaraokeGame);
    assert!(!state.config.karaoke_game);
    assert!(fx.iter().any(|e| matches!(e, Effect::SaveConfig)));
    op(&mut state, Op::KaraokeNotes);
    assert!(!state.config.karaoke_notes);
}

/// The theme changed mid-song (its settings' row) is the next frame's,
/// everywhere it is read: the tiers' colours the stage reads, the
/// effects' looks it draws by (the fire green), the fog Halloween holds
/// throughout drawn as a screen pass, the backdrop's grade.
#[test]
fn a_theme_changed_mid_song_is_the_next_frame_s() {
    use jodeldiplom::core::SettingsRow;
    use jodeldiplom::gui::fx::Fx;
    use jodeldiplom::gui::stage::gpu::StageFrame;
    use jodeldiplom::gui::stage::{wanted, Song, Stage, Tint};
    use jodeldiplom::theme::{Theme, CLASSIC, HALLOWEEN};
    use jodeldiplom::tiers::Tier;
    use std::sync::Arc;
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    // The song in the mode: a line of four words on C4, a second each.
    let melody = jodel_rhythm::waveform::Melody {
        cents: vec![6000; 400],
        sure: vec![255; 400],
    };
    let line = jodel_lyrics::Line {
        words: (0..4)
            .map(|k| jodel_lyrics::Word {
                start: Some(f64::from(k)),
                end: Some(f64::from(k) + 1.0),
                ..jodel_lyrics::Word::new("la")
            })
            .collect(),
        ..jodel_lyrics::Line::default()
    };
    let lyrics = Arc::new(jodel_lyrics::Lyrics {
        lines: vec![line],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    });
    let path = state.queue.paths[karaoke::song_index(&state).unwrap()].clone();
    state.karaoke.singing.prepare(
        &path,
        &lyrics,
        &jodeldiplom::core::singing::melodic(&melody),
    );
    assert!(wanted(&state), "the song's lane drawn");
    let mut stage = Stage::default();
    let mut frame = |state: &State, heard: f64| -> (&'static Theme, StageFrame) {
        let picture = jodeldiplom::view::karaoke::picture(state, 0.1, 0.0);
        let song = Song::of(state, None, jodel_looks::Signals::QUIET, None);
        let area = (0.0, 0.0, 1600.0, 900.0);
        let at = (heard, 1.0 / 60.0);
        let drawn = stage.scene((&song, true), &picture, area, at, &Tint::STAGE);
        (song.theme, drawn.expect("a frame"))
    };
    let fog = |f: &StageFrame| {
        (f.screen.iter()).any(|i| Fx::of_kind(i.params[0]).is_some_and(|(fx, _)| fx == Fx::Fog))
    };
    let dressed = |f: &StageFrame| f.feed().theme.uniform();
    let (theme, classic) = frame(&state, 1.5);
    assert_eq!(theme, &CLASSIC);
    assert!(!fog(&classic));
    assert_eq!(dressed(&classic), CLASSIC.uniform());
    let row = SettingsRow::all()
        .iter()
        .position(|r| *r == SettingsRow::Theme)
        .unwrap();
    update(&mut state, Action::SettingsClick(row, 1));
    let (theme, halloween) = frame(&state, 1.5 + 1.0 / 60.0);
    assert_eq!(theme, &HALLOWEEN);
    assert_ne!(theme.color(Tier::TOP), CLASSIC.color(Tier::TOP));
    assert!(fog(&halloween), "the fog held from the next frame");
    assert_eq!(
        dressed(&halloween),
        HALLOWEEN.uniform(),
        "dressed from the next frame"
    );
    assert_eq!(halloween.looks, classic.looks, "the looks the effects' own");
    assert_eq!(state.theme().grade, HALLOWEEN.grade, "the backdrop's grade");
    // And back.
    update(&mut state, Action::SettingsClick(row, -1));
    let (theme, back) = frame(&state, 1.5 + 2.0 / 60.0);
    assert_eq!(theme, &CLASSIC);
    assert!(!fog(&back));
    assert_eq!(dressed(&back), CLASSIC.uniform());
}

/// The scrub's speed sent to the engine, in order.
fn scrubs(fx: &[Effect]) -> Vec<Option<f64>> {
    engine(fx)
        .into_iter()
        .filter_map(|c| match c {
            Command::Scrub { speed } => Some(*speed),
            _ => None,
        })
        .collect()
}

/// `←` and `→` held in the mode scrub the song (backwards, forward, at
/// twice the speed); `↑` and `↓` move the voice (with shift, a percent).
#[test]
fn the_mode_s_arrows_scrub_and_move_the_voice() {
    use jodeldiplom::core::keymap::{self, lookup, Key, KeyCode, Meaning};
    let mut state = tab();
    op(&mut state, Op::KaraokeEnterHere);
    let look = |state: &State, key| lookup(state, key);
    let left = Key::plain(KeyCode::Left);
    let right = Key::plain(KeyCode::Right);
    assert_eq!(look(&state, left), Some(Meaning::Op(Op::KaraokeScrub(-1))));
    assert_eq!(look(&state, right), Some(Meaning::Op(Op::KaraokeScrub(1))));
    // With shift the same: never the next or the song before.
    let shifted = |code| look(&state, Key::shift(code));
    assert_eq!(
        shifted(KeyCode::Left),
        Some(Meaning::Op(Op::KaraokeScrub(-1)))
    );
    assert_eq!(
        shifted(KeyCode::Right),
        Some(Meaning::Op(Op::KaraokeScrub(1)))
    );
    let up = Key::plain(KeyCode::Up);
    assert_eq!(look(&state, up), Some(Meaning::Op(Op::SliderUp)));
    let down = Key::plain(KeyCode::Down);
    assert_eq!(look(&state, down), Some(Meaning::Op(Op::SliderDown)));
    let fine = |code| look(&state, Key::shift(code));
    assert_eq!(fine(KeyCode::Up), Some(Meaning::Op(Op::SliderFineUp)));
    assert_eq!(fine(KeyCode::Down), Some(Meaning::Op(Op::SliderFineDown)));
    // Held keys: let go of, they end the scrub.
    assert!(keymap::released(left).any(|o| o == Op::KaraokeScrub(-1)));
    assert!(keymap::released(right).any(|o| o == Op::KaraokeScrub(1)));
    // The voice a dB up with ↑.
    let fx = op(&mut state, Op::SliderUp);
    assert_eq!(state.config.karaoke_voice, 21);
    assert_eq!(voice_sent(&fx), Some(voice_gain(21)));
    // Not in the palette: a held key's.
    let palette = keymap::palette_entries();
    assert!(palette.iter().all(|e| !matches!(e.op, Op::KaraokeScrub(_))));
}

/// Held, the engine scrubs at twice the speed (its repeats ask nothing
/// more); both held, the last pressed has it; let go, the engine eases back
/// and hands back. Paused, the same: nothing resumes or pauses here (the
/// engine stays paused).
#[test]
fn a_scrub_key_held_scrubs_and_let_go_hands_back() {
    use jodel_playback::SCRUB_SPEED;
    let mut state = tab();
    op(&mut state, Op::KaraokeEnterHere);
    let released = |state: &mut State, by| update(state, Action::Released(Op::KaraokeScrub(by)));
    let fx = op(&mut state, Op::KaraokeScrub(-1));
    assert_eq!(scrubs(&fx), [Some(-SCRUB_SPEED)]);
    assert!(
        karaoke::scrub::scrubbing(&state),
        "the singing not placed meanwhile"
    );
    assert!(op(&mut state, Op::KaraokeScrub(-1)).is_empty(), "a repeat");
    // The other way too: the last pressed has it, then the one still held.
    assert_eq!(
        scrubs(&op(&mut state, Op::KaraokeScrub(1))),
        [Some(SCRUB_SPEED)]
    );
    assert_eq!(scrubs(&released(&mut state, 1)), [Some(-SCRUB_SPEED)]);
    // The engine's scrub heard: positions told say no more of what follows.
    let index = state.playing.track.as_ref().unwrap().index;
    update(
        &mut state,
        Action::Engine(Event::Scrubbing {
            index,
            seconds: 12.0,
        }),
    );
    assert!(state.playing.scrubbing && state.playing.anchor.is_none());
    let back = jodel_playback::Position {
        index,
        head: 0,
        seconds: 11.0,
        frame: 0,
        output_frame: 500_000,
        key: 0,
        pace: -SCRUB_SPEED,
    };
    update(&mut state, Action::Engine(Event::Position(back)));
    assert_eq!(
        (state.playing.position, state.playing.pace),
        (11.0, -SCRUB_SPEED)
    );
    assert!(state.playing.anchor.is_none(), "no anchor while scrubbed");
    // Let go: eased back and handed back where it got to, as after a seek.
    assert_eq!(scrubs(&released(&mut state, -1)), [None]);
    assert!(karaoke::scrub::scrubbing(&state), "until it hands back");
    update(
        &mut state,
        Action::Engine(Event::Scrubbed {
            index,
            seconds: 10.5,
        }),
    );
    assert_eq!(state.playing.position, 10.5);
    assert!(!karaoke::scrub::scrubbing(&state));
    assert!(state.karaoke.scrub.is_none());
    // A key let go of that held nothing asks nothing.
    assert!(released(&mut state, 1).is_empty());
    // The engine ends a scrub itself (a seek): the key still held is no
    // scrub, its next repeat starts one afresh.
    op(&mut state, Op::KaraokeScrub(-1));
    update(
        &mut state,
        Action::Engine(Event::Scrubbing {
            index,
            seconds: 10.5,
        }),
    );
    update(
        &mut state,
        Action::Engine(Event::Seeked {
            index,
            seconds: 3.0,
        }),
    );
    assert!(state.karaoke.scrub.is_none() && !karaoke::scrub::scrubbing(&state));
    assert_eq!(
        scrubs(&op(&mut state, Op::KaraokeScrub(-1))),
        [Some(-SCRUB_SPEED)]
    );
    assert_eq!(scrubs(&released(&mut state, -1)), [None]);
    // Paused: the same scrub, no pause or resume of its own; drawn as it
    // moves while it is heard.
    update(&mut state, Action::Engine(Event::State(PlayState::Paused)));
    assert!(!karaoke::scrub::moving(&state));
    update(
        &mut state,
        Action::Engine(Event::Scrubbing {
            index,
            seconds: 10.5,
        }),
    );
    assert!(karaoke::scrub::moving(&state));
    update(
        &mut state,
        Action::Engine(Event::Scrubbed {
            index,
            seconds: 11.0,
        }),
    );
    let fx = op(&mut state, Op::KaraokeScrub(1));
    assert_eq!(
        engine(&fx),
        [&Command::Scrub {
            speed: Some(SCRUB_SPEED)
        }]
    );
    let fx = released(&mut state, 1);
    assert_eq!(engine(&fx), [&Command::Scrub { speed: None }]);
    // Never heard (refused, or let go before it started): nothing waits.
    assert!(state.karaoke.scrub.is_none());
}

/// Refused exactly where a seek is: a song held for Next, a count-in.
#[test]
fn no_scrub_where_no_seek_is() {
    let mut state = tab();
    // Entering holds the song for Next.
    op(&mut state, Op::KaraokeEnter);
    assert!(karaoke::seek_refused(&state));
    for by in [-1, 1] {
        assert!(engine(&op(&mut state, Op::KaraokeScrub(by))).is_empty());
    }
    assert!(state.karaoke.scrub.is_none());
    // Next: a count-in, still none.
    update(&mut state, Action::Engine(Event::Held { index: 2 }));
    stopped(&mut state);
    op(&mut state, Op::KaraokeNext);
    let start = common::now_track(44_100, state.config.settings(), 2);
    state.playing.track = Some(start);
    state.playing.state = PlayState::Playing;
    state.playing.position = -1.0;
    assert!(karaoke::seek_refused(&state));
    assert!(engine(&op(&mut state, Op::KaraokeScrub(-1))).is_empty());
    // Once it is sung, a scrub goes.
    state.playing.position = 5.0;
    state.karaoke.countdown = None;
    assert!(!karaoke::seek_refused(&state));
    assert_eq!(scrubs(&op(&mut state, Op::KaraokeScrub(-1))).len(), 1);
}

/// In Edit Mode the arrows are the mode's still: `←` and `→` (with shift
/// too) scrub, `↑` and `↓` move the voice; the scrub leaves Edit Mode on.
#[test]
fn edit_mode_scrubs_and_moves_the_voice_as_the_mode_does() {
    use jodel_playback::SCRUB_SPEED;
    use jodeldiplom::core::keymap::{lookup, Key, KeyCode, Meaning};
    let mut state = tab();
    op(&mut state, Op::KaraokeEnterHere);
    op(&mut state, Op::KaraokeEdit);
    assert!(karaoke::edit::on(&state), "Edit Mode on");
    let look = |state: &State, key| lookup(state, key);
    for (code, by) in [(KeyCode::Left, -1), (KeyCode::Right, 1)] {
        let want = Some(Meaning::Op(Op::KaraokeScrub(by)));
        assert_eq!(look(&state, Key::plain(code)), want);
        assert_eq!(look(&state, Key::shift(code)), want);
    }
    let up = Key::plain(KeyCode::Up);
    assert_eq!(look(&state, up), Some(Meaning::Op(Op::SliderUp)));
    let down = Key::plain(KeyCode::Down);
    assert_eq!(look(&state, down), Some(Meaning::Op(Op::SliderDown)));
    let fx = op(&mut state, Op::KaraokeScrub(-1));
    assert_eq!(scrubs(&fx), [Some(-SCRUB_SPEED)]);
    let fx = update(&mut state, Action::Released(Op::KaraokeScrub(-1)));
    assert_eq!(scrubs(&fx), [None]);
    assert!(karaoke::edit::on(&state), "still on");
}

/// Karaoke mode with the song Next started counted in and playing, heard
/// at 30 s.
fn sung_on() -> State {
    let mut state = tab();
    op(&mut state, Op::KaraokeEnter);
    op(&mut state, Op::PlayPause);
    counted_in(&mut state);
    let index = state.playing.track.as_ref().unwrap().index;
    heard(&mut state, index, 30.0);
    state
}

#[test]
fn editor_right_click_seeks_only_the_loaded_song() {
    use karaoke::edit::{inspect::Act, EditAct};
    let mut state = sung_on();
    common::sung_every(&mut state, 0.5);
    let track = state.playing.track.as_mut().unwrap();
    std::sync::Arc::make_mut(&mut track.info).path = state.queue.paths[track.index].clone();
    op(&mut state, Op::KaraokeEdit);
    engine_paused(&mut state);
    let jump = Action::KaraokeEdit(EditAct::Inspect(Act::Jump(17.)));
    assert_eq!(
        engine(&update(&mut state, jump.clone())),
        [&Command::Seek(17.)]
    );
    assert!(space_resumes_at_once(&mut state));
    engine_playing(&mut state);
    let word = Action::KaraokeEdit(EditAct::Listen(
        jodeldiplom::core::karaoke::edit::Clip::Word(0, 1),
        jodeldiplom::core::karaoke::edit::Hear::Mix,
    ));
    assert_eq!(
        engine(&update(&mut state, word.clone())),
        [&Command::Seek(5.5)]
    );
    std::sync::Arc::make_mut(&mut state.playing.track.as_mut().unwrap().info).path =
        "/other.flac".into();
    for click in [word, jump] {
        assert!(engine(&update(&mut state, click)).is_empty());
    }
}

/// Space pauses the song playing, and the engine says so.
fn space_pauses(state: &mut State) {
    assert_eq!(engine(&op(state, Op::PlayPause)), [&Command::Pause]);
    engine_paused(state);
}

/// Space on the paused song: it goes on at once (true), or after its
/// count-in (false; nothing sent yet).
fn space_resumes_at_once(state: &mut State) -> bool {
    let fx = op(state, Op::PlayPause);
    if state.karaoke.resume_at.is_some() {
        assert!(engine(&fx).is_empty(), "{fx:?}");
        return false;
    }
    assert_eq!(engine(&fx), [&Command::Resume]);
    true
}

/// The engine's word that the song plays again.
fn engine_playing(state: &mut State) {
    update(state, Action::Engine(Event::State(PlayState::Playing)));
    tick(state);
}

/// A pause in the game counts in on resume; once the song plays again
/// (after it), the next pause is asked anew. Space during the count-in
/// keeps it paused, and the resume after still counts in.
#[test]
fn a_game_pause_counts_in_on_resume() {
    let mut state = sung_on();
    space_pauses(&mut state);
    assert!(state.karaoke.count_in_on_resume);
    assert!(!space_resumes_at_once(&mut state), "its count-in");
    // Space again during it: still paused, its count-in kept for next time.
    let fx = op(&mut state, Op::PlayPause);
    assert!(engine(&fx).is_empty() && state.karaoke.resume_at.is_none());
    assert!(!space_resumes_at_once(&mut state), "counted in again");
    let at = state.karaoke.resume_at.unwrap();
    let fx = update(&mut state, Action::Tick(at));
    assert_eq!(engine(&fx), [&Command::Resume]);
    engine_playing(&mut state);
    assert!(!state.karaoke.count_in_on_resume, "the resume clears it");
    space_pauses(&mut state);
    assert!(!space_resumes_at_once(&mut state));
}

/// A pause in the game, then a seek (the seek bar) or a scrub (handed back
/// where it got to): the song goes on at once from there.
#[test]
fn a_seek_or_scrub_after_a_game_pause_resumes_at_once() {
    // The seek bar.
    let mut state = sung_on();
    space_pauses(&mut state);
    let fx = update(&mut state, Action::SeekTo(0.5));
    let Some(&&Command::Seek(seconds)) = engine(&fx).first() else {
        panic!("a seek: {fx:?}");
    };
    let index = state.playing.track.as_ref().unwrap().index;
    update(&mut state, Action::Engine(Event::Seeked { index, seconds }));
    assert!(space_resumes_at_once(&mut state));
    assert_eq!(state.karaoke.resume_at, None);

    // A scrub while paused, handed back.
    let mut state = sung_on();
    space_pauses(&mut state);
    let index = state.playing.track.as_ref().unwrap().index;
    assert_eq!(scrubs(&op(&mut state, Op::KaraokeScrub(-1))).len(), 1);
    update(
        &mut state,
        Action::Engine(Event::Scrubbing {
            index,
            seconds: 30.0,
        }),
    );
    update(&mut state, Action::Released(Op::KaraokeScrub(-1)));
    update(
        &mut state,
        Action::Engine(Event::Scrubbed {
            index,
            seconds: 25.0,
        }),
    );
    // Paused still (the engine says so again): no count-in for it.
    update(&mut state, Action::Engine(Event::State(PlayState::Paused)));
    assert!(space_resumes_at_once(&mut state));
}

/// In Edit Mode the song pauses and goes on at once (home's pause and
/// space's alike), and still after leaving it; a pause in the game after
/// that counts in again.
#[test]
fn edit_mode_pauses_and_resumes_without_a_count_in() {
    let mut state = sung_on();
    // Home pauses the song playing.
    let fx = op(&mut state, Op::KaraokeEdit);
    assert!(karaoke::edit::on(&state));
    assert_eq!(engine(&fx), [&Command::Pause]);
    engine_paused(&mut state);
    assert!(space_resumes_at_once(&mut state), "after home's pause");
    engine_playing(&mut state);
    space_pauses(&mut state);
    assert!(space_resumes_at_once(&mut state), "after space's pause");
    engine_playing(&mut state);
    // Paused in Edit Mode, then left: still at once.
    space_pauses(&mut state);
    op(&mut state, Op::KaraokeEdit);
    assert!(!karaoke::edit::on(&state));
    assert!(space_resumes_at_once(&mut state), "after leaving it");
    engine_playing(&mut state);
    // The game's pause again: its count-in.
    space_pauses(&mut state);
    assert!(!space_resumes_at_once(&mut state));
}

/// A pause in the game, then Edit Mode on and off: the song goes on at
/// once.
#[test]
fn edit_mode_after_a_game_pause_drops_its_count_in() {
    let mut state = sung_on();
    space_pauses(&mut state);
    let fx = op(&mut state, Op::KaraokeEdit);
    assert!(karaoke::edit::on(&state));
    assert!(engine(&fx).is_empty(), "paused already: {fx:?}");
    op(&mut state, Op::KaraokeEdit);
    assert!(!karaoke::edit::on(&state));
    assert!(space_resumes_at_once(&mut state));
}

/// A pause in the game is kept out of the mode: `esc`, then back in where
/// the song is (shift), Resume counts in. The same for a pause on the tab.
#[test]
fn a_game_pause_still_counts_in_after_leaving_the_mode_and_coming_back() {
    let mut state = sung_on();
    space_pauses(&mut state);
    op(&mut state, Op::Back);
    assert_eq!(state.screen, Screen::Main);
    op(&mut state, Op::KaraokeEnterHere);
    assert_eq!(state.screen, Screen::Karaoke);
    assert!(!space_resumes_at_once(&mut state), "its count-in");

    // Paused on the tab, then into the mode where it is.
    let mut state = sung_on();
    op(&mut state, Op::Back);
    assert_eq!(engine(&op(&mut state, Op::PlayPause)), [&Command::Pause]);
    engine_paused(&mut state);
    op(&mut state, Op::KaraokeEnterHere);
    assert!(!space_resumes_at_once(&mut state), "its count-in");
}

/// The cue before the singing comes back after a long break shows in
/// Karaoke mode, never in Edit Mode, which never counts in.
#[test]
fn edit_mode_shows_no_cue_before_a_break_ends() {
    use jodel_lyrics::{Lyrics, Source};
    use jodeldiplom::work::lyrics::Answer;
    let mut state = common::transition_state(120, 40);
    update(&mut state, Action::ShowSide(Side::Karaoke));
    let playing = state.playing.track.as_ref().unwrap().index;
    // Sung from 10 s to 12 s, then not again until 30 s.
    let lrc = "[00:10.00]<00:10.00>one <00:11.00>two<00:12.00>\n\
               [00:30.00]<00:30.00>six <00:30.50>seven<00:31.00>\n";
    let timed = Lyrics::parse(lrc, Source::Lrclib);
    let path = state.queue.paths[playing].clone();
    let answer = Answer::Found {
        lyrics: Lyrics::parse_text(lrc, Source::Lrclib),
        timed: Some(timed),
        found: None,
    };
    update(&mut state, Action::Lyrics(path, answer));
    state.screen = Screen::Karaoke;
    state.playing.state = PlayState::Playing;
    // Heard from the song's start, the last tick just now at 27.5 s.
    state.drawn_ms = None;
    let heard = 27.5;
    state.karaoke.last_heard = Some((playing, heard, state.now_ms));
    let cue = |s: &State| jodeldiplom::view::karaoke::picture(s, 0.1, heard).cue;
    assert!(cue(&state).is_some(), "Karaoke mode's cue");
    op(&mut state, Op::KaraokeEdit);
    assert!(karaoke::edit::on(&state), "Edit Mode on");
    assert_eq!(cue(&state), None, "none in Edit Mode");
    op(&mut state, Op::KaraokeEdit);
    assert!(cue(&state).is_some(), "back once it is off");
}
