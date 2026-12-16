//! Scrubbing in Karaoke mode: `←` or `→` held, the song plays backwards or
//! forward at twice the speed ([`jodel_playback::SCRUB_SPEED`]), heard as a
//! record spun by hand (the engine eases the speed through zero to there and
//! back: [`jodel_playback::Command::Scrub`]); let go, it plays on from where
//! it got to, or stays paused there.
//!
//! - Refused when a seek is ([`super::seek_refused`]: a song held for Next,
//!   a count-in): nothing is sent then.
//! - Both keys held, the one pressed last has it; one let go of, the other
//!   still held takes over.
//! - The singing is scored as across a seek: while the song is scrubbed
//!   ([`scrubbing`]) nothing the microphone hears is placed in the song,
//!   and what comes after the hand-back is held against the singing before
//!   it as after a seek from where the scrub started to where it ended
//!   ([`crate::core::singing`]: far back, the scoring starts over; a little
//!   back, what was sung from there is taken back).

use jodel_playback::{Command, SCRUB_SPEED};

use crate::core::{Effect, State};

/// The scrub keys held in the mode, and whether the engine's scrub is heard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scrub {
    /// The keys held: back, forward.
    held: [bool; 2],
    /// The way asked last (−1 back, 1 forward), while a key is held.
    pub toward: Option<i8>,
    /// The engine's scrub is heard (from its start until its hand-back).
    pub heard: bool,
}

/// The key's slot in [`Scrub::held`].
fn slot(by: i8) -> usize {
    usize::from(by > 0)
}

/// The engine asked to go `by`'s way at [`SCRUB_SPEED`].
fn toward(by: i8) -> Effect {
    let speed = Some(f64::from(by.signum()) * SCRUB_SPEED);
    Effect::Engine(Command::Scrub { speed })
}

/// The scrub key `by` (−1 back, 1 forward) pressed, or repeating: the song
/// scrubbed that way, unless a seek would be refused now or nothing plays.
pub(crate) fn hold(state: &mut State, by: i8, fx: &mut Vec<Effect>) {
    let nothing = state.playing.track.is_none();
    if super::seek_refused(state) || nothing {
        return;
    }
    super::edit::cancel_ease(state);
    let s = state.karaoke.scrub.get_or_insert_default();
    if s.held[slot(by)] && s.toward == Some(by) {
        // The key repeats.
        return;
    }
    s.held[slot(by)] = true;
    s.toward = Some(by);
    fx.push(toward(by));
}

/// The scrub key `by` let go of: the other key still held takes over, else
/// the scrub is let go of (the engine eases back and hands back).
pub(crate) fn let_go(state: &mut State, by: i8, fx: &mut Vec<Effect>) {
    let Some(s) = state.karaoke.scrub.as_mut() else {
        return;
    };
    if !s.held[slot(by)] {
        return;
    }
    s.held[slot(by)] = false;
    let other = -by.signum();
    if s.held[slot(other)] {
        s.toward = Some(other);
        fx.push(toward(other));
        return;
    }
    s.toward = None;
    fx.push(Effect::Engine(Command::Scrub { speed: None }));
    // Never heard (it had not started yet, or was refused): nothing waits
    // for its hand-back.
    if !s.heard {
        state.karaoke.scrub = None;
    }
}

/// The engine's scrub is heard.
pub(crate) fn heard(state: &mut State) {
    state.playing.scrubbing = true;
    state.playing.forget_anchor();
    if let Some(s) = state.karaoke.scrub.as_mut() {
        s.heard = true;
    }
}

/// The engine's scrub handed back at `seconds`: the song goes on from
/// there, as after a seek (a paused song goes on at once, no count-in:
/// [`super::seeked`]).
pub(crate) fn handed_back(state: &mut State, seconds: f64) {
    super::seeked(state);
    state.playing.scrubbing = false;
    state.playing.position = seconds;
    state.playing.forget_anchor();
    match state.karaoke.scrub.as_mut() {
        // A key held again meanwhile: the engine scrubs anew.
        Some(s) if s.toward.is_some() => s.heard = false,
        _ => state.karaoke.scrub = None,
    }
}

/// Playback moved elsewhere (a seek, another track, a stop): the engine's
/// scrub, if any, ended with it; a key still held is no scrub any more (a
/// new press starts one afresh).
pub(crate) fn ended(state: &mut State) {
    state.playing.scrubbing = false;
    state.karaoke.scrub = None;
}

/// Whether the song's position moves by itself: playing, or scrubbed (paused
/// too), at the speed last told ([`crate::core::Playing::pace`]): what is
/// drawn of it moves with it.
pub fn moving(state: &State) -> bool {
    state.playing.state == jodel_playback::PlayState::Playing || state.playing.scrubbing
}

/// Whether the song is being scrubbed, or a scrub key is held: nothing the
/// microphone hears is placed in the song meanwhile.
pub fn scrubbing(state: &State) -> bool {
    state.playing.scrubbing || state.karaoke.scrub.is_some()
}
