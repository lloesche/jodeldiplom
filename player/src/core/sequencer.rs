//! The Synth tab's sequencer ([`Seq`]): the game's moments listed on the
//! tab's left ([`Mode::Moments`]), the selected one's tracks in the middle
//! (a track of notes on the grid, its notes as steps; the other kinds as
//! rows of their settings), a track selected opening its piano roll beside
//! its instrument's patch. Every edit is a draft of the moment in the
//! theme compared ([`crate::core::moment_book`]), checked as its file is
//! ([`crate::moment::Moment::apply`]): one refused changes nothing and
//! says why. Play hears the draft as the game plays it (its landing rule,
//! in the key and tempo shown, at the tier chosen), by the bench's own
//! conductor; Keep writes it as the theme's moment in the user's themes
//! (the game plays it so from then on), As built forgets it.
//!
//! The keys are the sequencer's while it has them ([`Seq::keys`]: `enter`
//! on the list, or a press on its grid; `esc` gives them back): the
//! arrows move its cursor, `enter` adds or takes a note there, shift with
//! `↑` `↓` moves the note a degree, `+` `-` (and shift with `←` `→`) make
//! it a step longer or shorter, `P` plays the moment. Else the tab's own
//! keys are in force: `↑` `↓` the moments, `enter` the sequencer's keys.

use super::keymap::Op;
use super::synth_tab::{self, Bench};
use super::{Effect, State};
use crate::moment::cursor::{Focus, On, Press, Span};
use crate::moment::edit::{knobs, Edit, Row};
use crate::moment::Moment;
use crate::theme::Theme;
use crate::tiers::Tier;

/// What the tab's left column lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// The game's sounds, each played as the game plays it.
    #[default]
    Sounds,
    /// The game's moments, the selected one's sequencer in the middle.
    Moments,
}

/// The sequencer's own: the moment selected, its track, the keys' cursor.
#[derive(Clone, Debug, PartialEq)]
pub struct Seq {
    /// The moment selected (its place among the theme's).
    pub moment: usize,
    /// The track selected: its roll (or its settings) open.
    pub track: Option<usize>,
    /// The keys' cursor.
    pub cursor: Focus,
    /// The widget it is on.
    pub on: On,
    /// Whether the keys are the sequencer's.
    pub keys: bool,
    /// The tier Play plays the moment at (none: under the first).
    pub tier: Option<Tier>,
    /// The setting whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// The chosen track's name as it is being written (the keys type it).
    pub naming: Option<String>,
}

impl Default for Seq {
    fn default() -> Seq {
        Seq {
            moment: 0,
            track: None,
            cursor: Focus {
                track: 0,
                tick: 0,
                row: Row::Degree(1),
            },
            on: On::Steps,
            keys: false,
            tier: Some(Tier::TOP),
            dragging: None,
            naming: None,
        }
    }
}

/// The pointer and the window on the sequencer.
#[derive(Clone, Debug, PartialEq)]
pub enum SeqAction {
    /// The left column lists these.
    Mode(Mode),
    /// A moment chosen in the list.
    Moment(usize),
    /// A track chosen (its roll opens beside its patch); none: closed.
    Track(Option<usize>),
    /// The moment changed.
    Edit(Edit),
    /// The keys' cursor put there (a press on the grid): the keys the
    /// sequencer's.
    Cursor(Focus, On),
    /// The keys' cursor put there and the moment changed there (a press
    /// on a step or a cell).
    Pressed(Focus, On, Edit),
    /// The keys the sequencer's (or given back).
    Keys(bool),
    /// The tier Play plays at.
    Tier(Option<Tier>),
    /// The moment played as the game plays it.
    Play,
    /// The moment kept.
    Keep,
    /// The moment back as built.
    AsBuilt,
    /// A setting's slider pressed or dragged to `share` of its way.
    Knob {
        /// The setting (its place among the track's: [`knobs`]).
        k: usize,
        /// Where, 0 to 1.
        share: f64,
    },
    /// The slider let go of.
    KnobEnd,
    /// The chosen track's name to be written (the keys type it: `enter`
    /// keeps it, `esc` leaves it).
    Name,
}

/// The theme the sequencer edits in: the tab's.
fn theme(state: &State) -> &'static Theme {
    state.bench_theme()
}

/// The moment selected as the tab shows it (edited, kept, or as built).
pub fn moment(state: &State) -> Option<&Moment> {
    state.moments.moment(theme(state), state.synth.seq.moment)
}

/// Whether the sequencer is shown: the tab lists the moments.
pub fn shown(state: &State) -> bool {
    state.synth.mode == Mode::Moments
}

/// Whether the keys are the sequencer's.
pub fn has_keys(state: &State) -> bool {
    shown(state) && state.synth.seq.keys
}

/// The moment selected's place, the track and the cursor kept within it.
fn settle(state: &mut State) {
    let n = state.moments.len(theme(state));
    let seq = &mut state.synth.seq;
    seq.moment = seq.moment.min(n.saturating_sub(1));
    let tracks = moment(state).map_or(0, |m| m.tracks().len());
    let seq = &mut state.synth.seq;
    seq.track = seq.track.filter(|&t| t < tracks);
    if seq.cursor.track >= tracks {
        seq.cursor.track = tracks.saturating_sub(1);
    }
    if seq.dragging.is_some() && seq.track.is_none() {
        seq.dragging = None;
    }
}

/// `edit` made on the moment selected; one refused said.
fn edit(state: &mut State, e: &Edit) {
    let (t, k) = (theme(state), state.synth.seq.moment);
    match state.moments.edit(t, k, e) {
        Ok(_) => {
            if let Edit::Remove { track } = *e {
                let seq = &mut state.synth.seq;
                seq.track = match seq.track {
                    Some(s) if s == track => None,
                    Some(s) if s > track => Some(s - 1),
                    s => s,
                };
            }
            if let Edit::Add { .. } = e {
                let n = moment(state).map_or(0, |m| m.tracks().len());
                state.synth.seq.track = n.checked_sub(1);
            }
            settle(state);
        }
        Err(why) => state.info(format!("Not so: {why}")),
    }
}

/// Plays the moment selected as the game plays it.
fn play(state: &State, fx: &mut Vec<Effect>) {
    fx.push(Effect::Bench(Bench::Moment {
        moment: state.synth.seq.moment,
        tier: state.synth.seq.tier,
        key: synth_tab::key(state),
        bpm: synth_tab::tempo(state),
        theme: theme(state),
    }));
}

/// The moment selected kept as it is now, written as the theme's moment
/// in the user's themes; the game plays it so from now on.
fn keep(state: &mut State, fx: &mut Vec<Effect>) {
    let (t, k) = (theme(state), state.synth.seq.moment);
    match state.moments.keep(t, k) {
        Ok((name, moment)) => {
            state.info(format!("{name} kept"));
            fx.push(Effect::KeepMoment {
                theme: t,
                name,
                moment: Some(Box::new(moment)),
            });
        }
        Err(super::patch_book::PatchStatus::AsBuilt) => {
            state.info("Nothing to keep: it is as built");
        }
        Err(_) => state.info("Kept already"),
    }
}

/// The moment selected back as built, the user's file of it gone.
fn as_built(state: &mut State, fx: &mut Vec<Effect>) {
    let (t, k) = (theme(state), state.synth.seq.moment);
    let Some((name, kept)) = state.moments.revert(t, k) else {
        return;
    };
    if kept {
        fx.push(Effect::KeepMoment {
            theme: t,
            name: name.clone(),
            moment: None,
        });
    }
    state.info(format!("{name} as built"));
    settle(state);
}

/// The selected track's setting `k` at `share` of its way.
fn knob(state: &mut State, k: usize, share: f64) {
    let Some(track) = state.synth.seq.track else {
        return;
    };
    let Some(knob) = moment(state)
        .and_then(|m| m.tracks().get(track))
        .and_then(|t| knobs(t).into_iter().nth(k))
    else {
        return;
    };
    state.synth.seq.dragging = Some(k);
    let value = knob.at(share);
    if value != knob.value {
        edit(
            state,
            &Edit::Param {
                track,
                param: knob.param,
                value,
            },
        );
    }
}

/// What the pointer and the window do on the sequencer.
pub fn act(state: &mut State, what: SeqAction, fx: &mut Vec<Effect>) {
    match what {
        SeqAction::Mode(mode) => {
            state.synth.mode = mode;
            if mode == Mode::Sounds {
                state.synth.seq.keys = false;
            }
        }
        SeqAction::Moment(k) => {
            if k != state.synth.seq.moment {
                state.synth.seq = Seq {
                    moment: k,
                    tier: state.synth.seq.tier,
                    ..Seq::default()
                };
            }
            settle(state);
        }
        SeqAction::Track(t) => {
            if t != state.synth.seq.track {
                state.synth.atom = 0;
            }
            state.synth.seq.track = t;
            state.synth.seq.dragging = None;
            if let Some(m) = t.and_then(|t| moment(state).map(|m| Focus::start(m, t))) {
                state.synth.seq.cursor = m;
            }
            settle(state);
        }
        SeqAction::Edit(e) => edit(state, &e),
        SeqAction::Cursor(focus, on) => {
            let seq = &mut state.synth.seq;
            seq.cursor = focus;
            seq.on = on;
            seq.keys = true;
            if on == On::Steps || seq.track != Some(focus.track) {
                if seq.track != Some(focus.track) {
                    state.synth.atom = 0;
                }
                state.synth.seq.track = Some(focus.track);
            }
            settle(state);
        }
        SeqAction::Pressed(focus, on, e) => {
            act(state, SeqAction::Cursor(focus, on), fx);
            edit(state, &e);
        }
        SeqAction::Keys(on) => state.synth.seq.keys = on,
        SeqAction::Tier(tier) => state.synth.seq.tier = tier,
        SeqAction::Play => play(state, fx),
        SeqAction::Keep => keep(state, fx),
        SeqAction::AsBuilt => as_built(state, fx),
        SeqAction::Knob { k, share } => knob(state, k, share),
        SeqAction::KnobEnd => state.synth.seq.dragging = None,
        SeqAction::Name => {
            let t = state.synth.seq.track;
            let name = t
                .and_then(|t| moment(state)?.tracks().get(t))
                .map(|t| t.name().unwrap_or("").to_owned());
            state.synth.seq.naming = name;
        }
    }
}

/// Whether the chosen track's name is being written: the keys type it.
pub fn naming(state: &State) -> bool {
    shown(state) && state.synth.seq.naming.is_some()
}

/// `c` typed into the track's name being written; whether it was.
pub(crate) fn typed(state: &mut State, c: char) -> bool {
    let shown = shown(state);
    match state.synth.seq.naming.as_mut().filter(|_| shown) {
        Some(name) => {
            name.push(c);
            true
        }
        None => false,
    }
}

/// A key while the track's name is written: `enter` keeps it, `esc`
/// leaves it as it was, `backspace` takes a character back.
fn name_key(state: &mut State, op: Op) -> bool {
    match op {
        Op::Accept | Op::Open => {
            let name = state.synth.seq.naming.take();
            if let (Some(track), Some(name)) = (state.synth.seq.track, name) {
                edit(
                    state,
                    &Edit::Rename {
                        track,
                        name: Some(name),
                    },
                );
            }
        }
        Op::Erase => {
            if let Some(name) = state.synth.seq.naming.as_mut() {
                name.pop();
            }
        }
        Op::Back => state.synth.seq.naming = None,
        _ => return false,
    }
    true
}
/// What a key does on the tab with the moments listed; whether it was
/// the sequencer's. Its keys ([`has_keys`]): the cursor's; else `↑` `↓`
/// the moments, `enter` the keys to the sequencer.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if !shown(state) {
        return false;
    }
    if state.synth.seq.naming.is_some() {
        return name_key(state, op);
    }
    if !state.synth.seq.keys {
        let n = state.moments.len(theme(state));
        let at = state.synth.seq.moment;
        let to = match op {
            Op::Up => at.saturating_sub(1),
            Op::Down => (at + 1).min(n.saturating_sub(1)),
            Op::Top => 0,
            Op::Bottom => n.saturating_sub(1),
            Op::Open => {
                state.synth.seq.keys = true;
                let t = state.synth.seq.track.unwrap_or(0);
                if let Some(m) = moment(state) {
                    state.synth.seq.cursor = Focus::start(m, t);
                }
                state.synth.seq.on = if state.synth.seq.track.is_some() {
                    On::Roll
                } else {
                    On::Steps
                };
                return true;
            }
            Op::SeqPlay => {
                play(state, fx);
                return true;
            }
            _ => return false,
        };
        act(state, SeqAction::Moment(to), fx);
        return true;
    }
    match op {
        Op::Seq(press) => {
            let Some(m) = moment(state) else {
                return true;
            };
            let seq = &state.synth.seq;
            // The roll only for the track it shows.
            let on = if seq.track == Some(seq.cursor.track) {
                seq.on
            } else {
                On::Steps
            };
            let answer = seq.cursor.press(press, on, Span::of(m), m);
            state.synth.seq.cursor = answer.focus;
            if on == On::Steps && matches!(press, Press::Up | Press::Down) {
                state.synth.seq.track = Some(answer.focus.track);
            }
            if let Some(e) = answer.edit {
                edit(state, &e);
            }
        }
        Op::Back => state.synth.seq.keys = false,
        Op::SeqPlay => play(state, fx),
        Op::SeqSwitch => {
            let seq = &mut state.synth.seq;
            seq.on = match seq.on {
                On::Steps if seq.track.is_some() => On::Roll,
                _ => On::Steps,
            };
            if let (On::Roll, Some(t)) = (seq.on, seq.track) {
                seq.cursor.track = t;
            }
        }
        _ => return false,
    }
    true
}
