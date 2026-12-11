//! The count-in's tests: a number a second, and the title before it.

use super::*;

#[test]
fn a_count_in_is_a_number_a_second_then_the_song_from_its_start() {
    let c = Countdown::new(0);
    assert_eq!((c.beat, c.on), (1.0, 0.0));
    assert!((c.lead() - 3.0).abs() < 1e-12);
    // "3" as the silence starts, "2" a second later, "1" the last.
    assert_eq!(c.at(-3.0), Some((3, 0.0)));
    assert_eq!(c.at(-1.5).map(|(n, _)| n), Some(2));
    let (n, through) = c.at(-0.25).unwrap();
    assert_eq!(n, 1);
    assert!((through - 0.75).abs() < 1e-9);
    assert_eq!(c.at(0.0), None);
    assert!(c.over(0.0) && !c.over(-0.01));
}

/// After Next the title shows and fades, then the count runs, then
/// the singing: the music waits for all that where the singing starts
/// sooner, and plays at once (counted in over its intro) where not.
#[test]
fn the_title_fades_before_the_count_and_the_music_waits_for_it() {
    let title = TITLE_HOLD + TITLE_FADE;
    // Sung from the start: the title and the count in silence.
    let soon = Countdown::after_title(0, 0.0);
    assert!((soon.lead() - (title + 3.0)).abs() < 1e-12);
    // The title (from the lead's start) is gone as "3" comes.
    let starts = -soon.lead();
    assert_eq!(soon.at(starts + title - 0.01), None);
    assert_eq!(soon.at(starts + title).map(|(n, _)| n), Some(3));
    // Sung 2.5 s in: the music waits for what it lacks.
    let near = Countdown::after_title(0, 2.5);
    assert!((near.lead() - (title + 0.5)).abs() < 1e-12);
    // Sung 20 s in: no wait; the count over the intro.
    let far = Countdown::after_title(0, 20.0);
    assert_eq!(far.lead(), 0.0);
    assert_eq!(far.at(17.0).map(|(n, _)| n), Some(3));
}

/// Only a song playing that pauses is marked to count in: Paused told
/// again (a seek or a scrub's word while paused) or after a stop is no
/// pause of a song playing.
#[test]
fn a_count_in_on_resume_comes_from_a_pause_of_a_song_playing_only() {
    use PlayState::{Paused, Stopped};
    let mut state = State::new("/m".into(), crate::config::Config::default());
    state.screen = Screen::Karaoke;
    play_state_told(&mut state, Paused, Paused);
    play_state_told(&mut state, Stopped, Paused);
    assert!(!state.karaoke.count_in_on_resume);
}

/// A device change under a paused song (the new engine plays, seeks and
/// pauses it again) leaves the mark as it was: no count-in brought back
/// after a seek, none taken from a game pause.
#[test]
fn a_device_change_keeps_the_count_in_on_resume_as_it_was() {
    use crate::core::{update, Action};
    use jodel_playback::Event;
    for before in [false, true] {
        let mut state = State::new("/m".into(), crate::config::Config::default());
        state.screen = Screen::Karaoke;
        state.playing.state = PlayState::Paused;
        state.karaoke.count_in_on_resume = before;
        restarting_paused(&mut state);
        for event in [
            Event::State(PlayState::Playing),
            Event::Seeked {
                index: 0,
                seconds: 30.0,
            },
            Event::State(PlayState::Paused),
        ] {
            update(&mut state, Action::Engine(event));
        }
        assert_eq!(state.karaoke.count_in_on_resume, before);
        assert_eq!(state.karaoke.count_in_kept, None);
        // The next pause of a song playing is the game's again.
        update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
        update(&mut state, Action::Engine(Event::State(PlayState::Paused)));
        assert!(state.karaoke.count_in_on_resume);
    }
}

/// The backdrop key: `b` in the mode turns its backdrop through every
/// maker's Gaussians in turn ([`Maker::ALL`]), then the first maker's
/// again: SHARP's and InfiniSplat's, nothing else. The help names it; a key
/// of the mode, like the demo's, it stays out of the palette.
#[test]
fn the_backdrop_key_cycles_every_maker_s_gaussians() {
    use crate::core::keymap::{help_sections, lookup, palette_entries, Key, Meaning, KEYMAP};
    use crate::work::scenes::splats::Maker;
    let mut state = State::new("/m".into(), crate::config::Config::default());
    state.gpu = crate::core::Gpu::Present("a GPU".into());
    state.screen = Screen::Karaoke;
    assert_eq!(state.karaoke.backdrop, Backdrop(Maker::Sharp));
    assert_eq!(
        lookup(&state, Key::ch('b')),
        Some(Meaning::Op(Op::BackdropSource))
    );
    let mut seen = Vec::new();
    for _ in 0..Maker::ALL.len() {
        assert!(apply_mode(&mut state, Op::BackdropSource, &mut Vec::new()));
        seen.push(state.karaoke.backdrop);
    }
    let mut owed: Vec<_> = Maker::ALL[1..].iter().map(|&m| Backdrop(m)).collect();
    owed.push(Backdrop(Maker::Sharp));
    assert_eq!(seen, owed);
    let labels: Vec<_> = seen.iter().map(|b| b.label()).collect();
    assert_eq!(labels, ["InfiniSplat", "SHARP"]);
    let row = (KEYMAP.iter())
        .find(|b| b.op == Op::BackdropSource)
        .expect("its row");
    assert_eq!(
        (row.context, row.keys),
        (Context::KaraokeMode, &[Key::ch('b')][..])
    );
    assert!(keymap::binds(Context::KaraokeMode, Op::BackdropSource));
    assert!(help_sections()
        .iter()
        .flat_map(|s| &s.lines)
        .any(|(_, t)| *t == row.help));
    assert!(palette_entries().iter().all(|e| e.op != Op::BackdropSource));
}

/// The backdrop's name shows only once it is chosen: whole for two
/// seconds, then fading out over half a second.
#[test]
fn the_backdrops_name_shows_a_while_after_it_is_chosen_then_fades() {
    let mut state = State::new("/m".into(), crate::config::Config::default());
    state.screen = Screen::Karaoke;
    state.now_ms = 10_000;
    assert_eq!(super::backdrop_named(&state), 0.0, "never chosen");
    assert!(apply_mode(&mut state, Op::BackdropSource, &mut Vec::new()));
    let at = |state: &mut State, ms: u64| {
        state.now_ms = 10_000 + ms;
        super::backdrop_named(state)
    };
    assert_eq!(at(&mut state, 0), 1.0);
    assert_eq!(at(&mut state, 2_000), 1.0);
    assert!((at(&mut state, 2_250) - 0.5).abs() < 1e-6);
    assert_eq!(at(&mut state, 2_500), 0.0);
    assert_eq!(at(&mut state, 60_000), 0.0);
}
