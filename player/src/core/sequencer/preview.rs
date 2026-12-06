//! The Sequencer tab's previews: every one heard by the bench's own
//! player on the game's synth, as the game plays it (its landing rule, in
//! the song's key and tempo), never the game itself.
//!
//! - **A jingle** as edited ([`Listen::Jingle`]: the one selected, `h`;
//!   a row's ▶ in the list, any): its tracks muted or soloed left out.
//! - **The track chosen alone** ([`Listen::Track`], `H`), muted or not.
//! - **From the cursor on** ([`Listen::FromCursor`]): what starts at the
//!   cursor's tick or after it (in a track timed by seconds, its seconds:
//!   [`from_cursor`]), the tracks muted or soloed left out.
//! - **A note** ([`audition`]): pressed or placed on the grid, or moved
//!   to another pitch, struck once on its track's instrument at its pitch.
//!
//! Each preview is heard with the tab's own [`Hearing`]: the tracks muted
//! and soloed (kept while the jingle is edited, never saved), the
//! transpose an event would pass (the tracks that follow one alone follow
//! it), and the theme whose swaps the instruments are heard through (none
//! chosen: the game's theme in force), all in one key ([`heard_key`]).

use jodel_rhythm::key::Key;

use super::{jingle, name, State};
use crate::core::keymap::Op;
use crate::core::{Bench, Effect, Struck};
use crate::jingle::cursor::{Focus, Span};
use crate::jingle::edit::{Edit, TrackOp, MS};
use crate::jingle::{Jingle, Notes, Time, Track};
use crate::sfx::conductor::{note_pitch, Filter, TrackMask};

/// How far the transpose goes either way, in scale steps.
pub const TRANSPOSE: i32 = 14;

/// A jingle the tab asks the effects to play ([`Effect::Hear`]), by the
/// bench's own player on the game's synth: as edited, as `theme` plays it
/// (its swaps), what `filter` lets through, its tracks that follow a
/// transpose `transpose` up, in `key` at `bpm`, by its landing rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Hear {
    /// The jingle's name.
    pub jingle: String,
    /// The theme, by its name.
    pub theme: String,
    /// Its tracks and the tick it plays from.
    pub filter: Filter,
    /// The transpose.
    pub transpose: i32,
    /// The key ([`heard_key`]).
    pub key: Key,
    /// The tempo.
    pub bpm: f64,
}

/// The previews' own, the tab's: never saved.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Hearing {
    /// The tracks muted, a bit each by their places (of the jingle
    /// selected).
    pub muted: u64,
    /// The tracks soloed, the same way: while any is, the others are not
    /// heard.
    pub soloed: u64,
    /// The transpose an event would pass, scale steps.
    pub transpose: i32,
    /// The theme whose swaps the instruments are heard through, by its
    /// name (none: the game's theme in force).
    pub theme: Option<String>,
}

impl Hearing {
    /// The same for another jingle: no track muted or soloed.
    pub(super) fn anew(&self) -> Hearing {
        Hearing {
            muted: 0,
            soloed: 0,
            ..self.clone()
        }
    }

    /// Whether track `t` is heard.
    pub fn heard(&self, t: usize) -> bool {
        let bit = bit(t);
        match self.soloed {
            0 => self.muted & bit == 0,
            solo => solo & bit != 0,
        }
    }

    /// Whether track `t` is muted.
    pub fn muted(&self, t: usize) -> bool {
        self.muted & bit(t) != 0
    }

    /// Whether track `t` is soloed.
    pub fn soloed(&self, t: usize) -> bool {
        self.soloed & bit(t) != 0
    }

    /// The tracks muted and soloed following `e` made: a track taken away
    /// forgets its own, those after it a place down.
    pub(super) fn follow(&mut self, e: &Edit) {
        if let Edit::Track {
            track,
            op: TrackOp::Remove,
        } = e
        {
            self.muted = removed(self.muted, *track);
            self.soloed = removed(self.soloed, *track);
        }
    }

    /// The tracks heard of `tracks`: every one where none is muted or
    /// soloed.
    fn mask(&self, tracks: usize) -> TrackMask {
        if self.muted == 0 && self.soloed == 0 {
            return TrackMask::ALL;
        }
        TrackMask::of((0..tracks).filter(|&t| self.heard(t)))
    }
}

/// Track `t`'s bit (none past the most a jingle has).
fn bit(t: usize) -> u64 {
    1u64.checked_shl(t as u32).unwrap_or(0)
}

/// `bits` with track `t`'s taken away, those after it a place down.
fn removed(bits: u64, t: usize) -> u64 {
    let below = bit(t).wrapping_sub(1);
    let above = bits.checked_shr(t as u32 + 1).unwrap_or(0);
    (bits & below) | above.checked_shl(t as u32).unwrap_or(0)
}

/// What the tab asks heard, or how.
#[derive(Clone, Debug, PartialEq)]
pub enum Listen {
    /// A jingle played whole, by its name (the one selected: its tracks
    /// muted or soloed left out).
    Jingle(String),
    /// The track chosen (none: the cursor's) alone.
    Track(Option<usize>),
    /// The jingle selected from the cursor on.
    FromCursor,
    /// Track `t` muted, or not.
    Mute(usize),
    /// Track `t` soloed, or not.
    Solo(usize),
    /// The transpose set (kept within [`TRANSPOSE`]).
    Transpose(i32),
    /// The theme heard through so many on (back, when negative) in the
    /// catalog's order.
    Theme(i32),
}

/// The theme the previews are heard through: the one chosen if there is
/// one, else the game's.
pub fn theme(state: &State) -> &str {
    (state.sequencer.hearing.theme.as_deref())
        .filter(|t| state.catalog.theme(t).is_some())
        .unwrap_or(state.theme().name)
}

/// The jingle `jingle` asked played, what `filter` lets through, as the
/// tab hears it.
fn hear(state: &State, jingle: &str, filter: Filter) -> Effect {
    Effect::Hear(Hear {
        jingle: jingle.to_owned(),
        theme: theme(state).to_owned(),
        filter,
        transpose: state.sequencer.hearing.transpose,
        key: heard_key(state).0,
        bpm: crate::core::karaoke::song_tempo(state),
    })
}

/// The jingle selected's tracks heard (all where it has none muted or
/// soloed).
fn mask(state: &State) -> TrackMask {
    let tracks = jingle(state).map_or(0, |j| j.tracks().len());
    state.sequencer.hearing.mask(tracks)
}

/// The jingle `named` played whole (the one selected: its tracks muted or
/// soloed left out).
fn play(state: &State, named: &str, fx: &mut Vec<Effect>) {
    let tracks = match name(state) == Some(named) {
        true => mask(state),
        false => TrackMask::ALL,
    };
    let filter = Filter {
        tracks,
        ..Filter::ALL
    };
    fx.push(hear(state, named, filter));
}

/// The track `t` of the jingle selected played alone.
fn play_track(state: &State, t: usize, fx: &mut Vec<Effect>) {
    let (Some(name), Some(j)) = (name(state), jingle(state)) else {
        return;
    };
    if t >= j.tracks().len() {
        return;
    }
    let filter = Filter {
        tracks: TrackMask::only(t),
        ..Filter::ALL
    };
    fx.push(hear(state, name, filter));
}

/// What a preview from the cursor `f` on lets through of `jingle` (every
/// track): from its tick; on a track timed by seconds, every track from
/// the tick that track starts on, and what is timed by seconds from as
/// many milliseconds into its track as the cursor is into its own.
pub fn from_cursor(jingle: &Jingle, f: Focus) -> Filter {
    match jingle.tracks().get(f.track).and_then(Track::notes) {
        Some(t) if t.time == Time::Secs => Filter {
            from: t.start(),
            secs: (t.at_secs * MS).round() as i32 + f.tick,
            ..Filter::ALL
        },
        _ => Filter {
            from: f.tick,
            ..Filter::ALL
        },
    }
}

/// The jingle selected played from the cursor on ([`from_cursor`]).
fn play_from(state: &State, fx: &mut Vec<Effect>) {
    let (Some(name), Some(j)) = (name(state), jingle(state)) else {
        return;
    };
    let filter = Filter {
        tracks: mask(state),
        ..from_cursor(j, state.sequencer.cursor)
    };
    fx.push(hear(state, name, filter));
}

/// What the tab asks heard, or how.
pub(super) fn listen(state: &mut State, what: Listen, fx: &mut Vec<Effect>) {
    let hearing = &mut state.sequencer.hearing;
    match what {
        // The previews' own: what is heard next.
        Listen::Mute(t) => hearing.muted ^= bit(t),
        Listen::Solo(t) => hearing.soloed ^= bit(t),
        Listen::Transpose(by) => hearing.transpose = by.clamp(-TRANSPOSE, TRANSPOSE),
        Listen::Jingle(name) => play(state, &name, fx),
        Listen::Track(t) => {
            let t = t
                .or(state.sequencer.track)
                .unwrap_or(state.sequencer.cursor.track);
            play_track(state, t, fx);
        }
        Listen::FromCursor => play_from(state, fx),
        Listen::Theme(by) => step_theme(state, by),
    }
}

/// The theme heard through `by` places on in the catalog's order (round
/// past either end).
fn step_theme(state: &mut State, by: i32) {
    let names: Vec<&str> = state
        .catalog
        .themes
        .iter()
        .map(|t| t.name.as_str())
        .collect();
    if names.is_empty() {
        return;
    }
    let n = names.len() as i32;
    let at = names.iter().position(|t| *t == theme(state)).unwrap_or(0) as i32;
    let to = names[(at + by).rem_euclid(n) as usize].to_owned();
    state.sequencer.hearing.theme = Some(to);
}

/// The tab's keys of the previews, in the list and on the grid: `h` the
/// jingle, `H` the track chosen alone, `m` `s` mute and solo it, `[` `]`
/// the transpose; whether it was one.
pub(super) fn key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    let chosen = state.sequencer.track;
    let what = match op {
        Op::SeqPlay => match name(state) {
            Some(n) => Listen::Jingle(n.to_owned()),
            None => return true,
        },
        Op::SeqPlayTrack => Listen::Track(None),
        Op::SeqPlayFrom => Listen::FromCursor,
        Op::SeqMute | Op::SeqSolo => {
            let Some(t) = chosen else {
                state.info("Choose a track first");
                return true;
            };
            match op {
                Op::SeqMute => Listen::Mute(t),
                _ => Listen::Solo(t),
            }
        }
        Op::SeqTranspose(by) => {
            Listen::Transpose(state.sequencer.hearing.transpose + i32::from(by))
        }
        _ => return false,
    };
    listen(state, what, fx);
    true
}

/// The note under the grid's cursor struck once, on its track's
/// instrument (as the theme heard through swaps it) at its pitch (in the
/// song's key, the transpose followed where the track does), held a
/// moment; nothing where there is no note, or it sounds at no pitch.
pub(super) fn audition(state: &State, fx: &mut Vec<Effect>) {
    let tab = &state.sequencer;
    let f = tab.cursor;
    let Some(j) = jingle(state) else {
        return;
    };
    let Some(t) = j.tracks().get(f.track).and_then(Track::notes) else {
        return;
    };
    let Some(k) = f.note(t, tab.on(), Span::of(j).on(t).res) else {
        return;
    };
    let Some(note) = pitch(state, t, k) else {
        return;
    };
    let patches = struck(state, &t.instrument);
    if patches.is_empty() {
        return;
    }
    let what = Struck::Patches(patches);
    fx.push(Effect::Bench(Bench::Tap { what, note }));
}

/// The key every preview is heard in (a jingle, a track, a note): the
/// song's, else C major (a jingle's degrees heard at a pitch, where the
/// game would play them at none); and whether it is that stand-in.
pub fn heard_key(state: &State) -> (Key, bool) {
    match crate::core::karaoke::song_key(state) {
        Some(key) => (key, false),
        None => (Key::on(0, false), true),
    }
}

/// The pitch note `k` of the track of notes `t` is heard at alone: as the
/// conductor pitches it ([`note_pitch`]) in the previews' key
/// ([`heard_key`]), the transpose followed where the track does.
pub fn pitch(state: &State, t: &Notes, k: usize) -> Option<f32> {
    let transpose = state.sequencer.hearing.transpose;
    note_pitch(t, k, &heard_key(state).0, transpose)
}

/// The patches the instrument `name` is struck on as the theme heard
/// through swaps it, as the book has them (a layered one's each layer).
pub fn struck(state: &State, name: &str) -> Vec<jodel_synth::Patch> {
    let Some(entry) = state.catalog.theme(theme(state)) else {
        return Vec::new();
    };
    (crate::themes::swaps::struck(&entry.swaps, &state.catalog.shelf, name).iter())
        .filter_map(|n| state.patches.patch(n))
        .collect()
}
