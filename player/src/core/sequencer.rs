//! The Themes tab's sequencer ([`Seq`]): the theme's moments listed in
//! its Moments section ([`Section::Moments`]), the selected one's tracks
//! beside them (a track of notes on the grid, its notes as steps; the
//! other kinds as rows of their settings), a track selected opening its
//! piano roll. Every edit is a draft of the moment in the theme selected
//! ([`crate::core::moment_book`]), checked as its file is
//! ([`crate::moment::Moment::applied`]): one refused changes nothing and
//! says why. Play hears the draft as the game plays it (its landing rule,
//! in the song's key and tempo, at the tier chosen), by the bench's own
//! conductor; Keep writes it as the theme's moment in the user's themes
//! (the game plays it so from then on), As built forgets it. Only the
//! themes the game plays have moments here ([`themes_tab::game_theme`]).
//!
//! The keys are the sequencer's while it has them ([`Seq::keys`]: `enter`
//! on the list, or a press on its grid; `esc` gives them back): the
//! arrows move its cursor, `enter` adds or takes a note there, shift with
//! `↑` `↓` moves the note a degree, `+` `-` (and shift with `←` `→`) make
//! it a step longer or shorter, `r` moves them between the overview and
//! the roll. Else the tab's own keys are in force: `↑` `↓` (`pgup` `pgdn`
//! a few at a time, `home` `end`) the moments, `enter` the sequencer's
//! keys, `P` Play.

use super::keymap::Op;
use super::themes_tab::{self, Hear, Section};
use super::{Effect, State};
use crate::moment::cursor::{Focus, On, Press, Span};
use crate::moment::edit::{remap_track, Edit, Row, TrackOp};
use crate::moment::knobs::knobs;
use crate::moment::Moment;
use crate::theme::Theme;
use crate::tiers::Tier;

/// The moments `pgup` and `pgdn` step over.
const PAGE: usize = 5;

/// What the Synth tab's left column lists: its sounds alone now (the
/// moments are the Themes tab's), kept until the tab's rewrite drops it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// The game's sounds, each played as the game plays it.
    #[default]
    Sounds,
    /// The game's moments: never listed there any more.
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
    /// A track's name as it is being written (the keys type it): the
    /// track's place, and the name so far. Gone as another track is
    /// chosen.
    pub naming: Option<(usize, String)>,
    /// The theme it was made for: another selected, it is made anew
    /// ([`themes_tab::settle`]).
    pub theme: String,
}

impl Seq {
    /// One anew for `theme`, on its first moment, Play at `tier`.
    pub fn fresh(theme: impl Into<String>, tier: Option<Tier>) -> Seq {
        Seq {
            theme: theme.into(),
            tier,
            ..Seq::default()
        }
    }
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
            theme: String::new(),
        }
    }
}

/// The pointer and the window on the sequencer.
#[derive(Clone, Debug, PartialEq)]
pub enum SeqAction {
    /// A moment chosen in the list.
    Moment(usize),
    /// A track chosen (its roll opens beside its patch); none: closed.
    Track(Option<usize>),
    /// The moment changed.
    Edit(Edit),
    /// A press on the grid: the keys' cursor put there (the keys the
    /// sequencer's, its track chosen), and the moment changed there (none:
    /// the cursor alone).
    Press {
        /// Where.
        focus: Focus,
        /// On which widget.
        on: On,
        /// What it asks.
        edit: Option<Edit>,
    },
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
    /// The moment's edits since it was last kept dropped (back to what
    /// plays: kept, or as built).
    Undo,
    /// A setting's slider of the chosen track pressed or dragged to
    /// `share` of its way.
    Knob {
        /// The setting (its place in the track's table: [`knobs`]).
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

// The seam to where the sequencer lives: the theme its moments are of,
// and its own state. Every body goes through these.

/// The theme the moments are of: the tab's, if the game plays it.
fn theme(state: &State) -> Option<&'static Theme> {
    themes_tab::game_theme(state)
}

/// The sequencer's own.
fn seq(state: &State) -> &Seq {
    &state.themes_tab.seq
}

/// The sequencer's own, to change.
fn seq_mut(state: &mut State) -> &mut Seq {
    &mut state.themes_tab.seq
}

/// The moment selected as the tab shows it (edited, kept, or as built).
pub fn moment(state: &State) -> Option<&Moment> {
    let t = theme(state)?;
    state.moments.moment(t, seq(state).moment)
}

/// Whether the sequencer is shown: the Themes tab shows, and on it the
/// moments.
pub fn shown(state: &State) -> bool {
    state.showing(super::Side::Themes) && state.themes_tab.section == Section::Moments
}

/// Whether the keys are the sequencer's.
pub fn has_keys(state: &State) -> bool {
    shown(state) && seq(state).keys
}

/// `track` chosen (none: none): a name being written of another track and
/// a slider held let go.
fn select_track(state: &mut State, track: Option<usize>) {
    let seq = seq_mut(state);
    if seq.track != track {
        seq.dragging = None;
    }
    if seq.naming.as_ref().is_some_and(|(t, _)| Some(*t) != track) {
        seq.naming = None;
    }
    seq.track = track;
}

/// The moment selected's place, the track and the cursor kept within it.
fn settle(state: &mut State) {
    let n = theme(state).map_or(0, |t| state.moments.len(t));
    let at = seq(state).moment.min(n.saturating_sub(1));
    seq_mut(state).moment = at;
    let tracks = moment(state).map_or(0, |m| m.tracks().len());
    let track = seq(state).track.filter(|&t| t < tracks);
    select_track(state, track);
    let cursor = &mut seq_mut(state).cursor.track;
    *cursor = (*cursor).min(tracks.saturating_sub(1));
}

/// `edit` made on the moment selected, the track chosen and the cursor's
/// following the tracks ([`remap_track`]; a track added chosen); one
/// refused said. Whether it was made.
fn edit(state: &mut State, e: &Edit) -> bool {
    let Some(t) = theme(state) else {
        return false;
    };
    let k = seq(state).moment;
    if let Err(why) = state.moments.edit(t, k, e) {
        state.info(format!("Not so: {why}"));
        return false;
    }
    let chosen = match e {
        Edit::Add { .. } => moment(state).map_or(0, |m| m.tracks().len()).checked_sub(1),
        e => remap_track(e, seq(state).track),
    };
    let cursor = remap_track(e, Some(seq(state).cursor.track)).unwrap_or(0);
    seq_mut(state).cursor.track = cursor;
    select_track(state, chosen);
    settle(state);
    true
}

/// `e` (if any) made, then `moved` (the cursor put where the press or
/// the key asks) only where it landed: an edit refused moves nothing.
fn landed(state: &mut State, e: Option<&Edit>, moved: impl FnOnce(&mut State)) {
    if e.is_none_or(|e| edit(state, e)) {
        moved(state);
    }
}

/// Plays the moment selected as the game plays it.
fn play(state: &State, fx: &mut Vec<Effect>) {
    let Some(theme) = theme(state) else {
        return;
    };
    fx.push(Effect::Hear(Hear::Moment {
        moment: seq(state).moment,
        tier: seq(state).tier,
        key: super::karaoke::song_key(state),
        bpm: super::karaoke::song_tempo(state),
        theme,
    }));
}

/// The moment selected kept as it is now, written as the theme's moment
/// in the user's themes; the game plays it so from now on.
fn keep(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(t) = theme(state) else {
        return;
    };
    match state.moments.keep(t, seq(state).moment) {
        Ok((name, moment)) => {
            state.info(format!("{name} kept"));
            fx.push(Effect::KeepMoment {
                theme: t,
                name,
                moment: Some(Box::new(moment)),
            });
        }
        Err(status) => state.info(format!("Nothing to keep: it is {}", status.name())),
    }
}

/// The moment selected back as built, the user's file of it gone (a
/// moment of the user's own: its draft alone dropped).
fn as_built(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(t) = theme(state) else {
        return;
    };
    let Some((name, kept)) = state.moments.revert(t, seq(state).moment) else {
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

/// The moment selected's edits since it was last kept dropped (back to
/// what plays: kept, or as built).
fn undo(state: &mut State) {
    let Some(t) = theme(state) else {
        return;
    };
    if let Some(name) = state.moments.undo(t, seq(state).moment) {
        state.info(format!("{name}: edits undone"));
        settle(state);
    }
}

/// The chosen track's setting `k` at `share` of its way.
fn knob(state: &mut State, k: usize, share: f64) {
    let Some(track) = seq(state).track else {
        return;
    };
    let Some(knob) = moment(state)
        .and_then(|m| m.tracks().get(track))
        .and_then(|t| knobs(t).into_iter().nth(k))
    else {
        return;
    };
    seq_mut(state).dragging = Some(k);
    let value = knob.at(share);
    if value != knob.value {
        let param = knob.param;
        edit(state, &Edit::track(track, TrackOp::Param { param, value }));
    }
}

/// What the pointer and the window do on the sequencer.
pub fn act(state: &mut State, what: SeqAction, fx: &mut Vec<Effect>) {
    match what {
        SeqAction::Moment(k) => {
            if k != seq(state).moment {
                let fresh = Seq::fresh(seq(state).theme.clone(), seq(state).tier);
                *seq_mut(state) = Seq { moment: k, ..fresh };
            }
            settle(state);
        }
        SeqAction::Track(t) => {
            select_track(state, t);
            if let Some(f) = t.and_then(|t| moment(state).map(|m| Focus::start(m, t))) {
                seq_mut(state).cursor = f;
            }
            settle(state);
        }
        SeqAction::Edit(e) => {
            edit(state, &e);
        }
        SeqAction::Press { focus, on, edit: e } => {
            // A press always takes the keys; the cursor (and its track)
            // goes there only where its edit lands.
            let seq = seq_mut(state);
            seq.on = on;
            seq.keys = true;
            landed(state, e.as_ref(), |state| {
                seq_mut(state).cursor = focus;
                select_track(state, Some(focus.track));
                settle(state);
            });
        }
        SeqAction::Keys(on) => seq_mut(state).keys = on,
        SeqAction::Tier(tier) => seq_mut(state).tier = tier,
        SeqAction::Play => play(state, fx),
        SeqAction::Keep => keep(state, fx),
        SeqAction::AsBuilt => as_built(state, fx),
        SeqAction::Undo => undo(state),
        SeqAction::Knob { k, share } => knob(state, k, share),
        SeqAction::KnobEnd => seq_mut(state).dragging = None,
        SeqAction::Name => {
            let Some(t) = seq(state).track else {
                return;
            };
            let name = moment(state)
                .and_then(|m| m.tracks().get(t))
                .map(|track| (t, track.name().unwrap_or("").to_owned()));
            seq_mut(state).naming = name;
        }
    }
}

/// Whether a track's name is being written: the keys type it.
pub fn naming(state: &State) -> bool {
    shown(state) && seq(state).naming.is_some()
}

/// `c` typed into the track's name being written; whether it was.
pub(crate) fn typed(state: &mut State, c: char) -> bool {
    let shown = shown(state);
    match seq_mut(state).naming.as_mut().filter(|_| shown) {
        Some((_, name)) => {
            name.push(c);
            true
        }
        None => false,
    }
}

/// A key while a track's name is written: `enter` keeps it (the track's
/// it was begun on), `esc` leaves it as it was, `backspace` takes a
/// character back.
fn name_key(state: &mut State, op: Op) -> bool {
    match op {
        Op::Accept | Op::Open => {
            if let Some((track, name)) = seq_mut(state).naming.take() {
                edit(state, &Edit::track(track, TrackOp::Rename(Some(name))));
            }
        }
        Op::Erase => {
            if let Some((_, name)) = seq_mut(state).naming.as_mut() {
                name.pop();
            }
        }
        Op::Back => seq_mut(state).naming = None,
        _ => return false,
    }
    true
}

/// A key on the moments' list (the keys not the sequencer's): the
/// moments stepped, `enter` the keys to the sequencer, Play.
fn list_key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    let n = theme(state).map_or(0, |t| state.moments.len(t));
    let at = seq(state).moment;
    let last = n.saturating_sub(1);
    let to = match op {
        Op::Up => at.saturating_sub(1),
        Op::Down => (at + 1).min(last),
        Op::PageUp => at.saturating_sub(PAGE),
        Op::PageDown => (at + PAGE).min(last),
        Op::Top => 0,
        Op::Bottom => last,
        Op::Open => {
            let seq = seq_mut(state);
            seq.keys = true;
            seq.on = if seq.track.is_some() {
                On::Roll
            } else {
                On::Steps
            };
            let t = seq.track.unwrap_or(0);
            if let Some(f) = moment(state).map(|m| Focus::start(m, t)) {
                seq_mut(state).cursor = f;
            }
            return true;
        }
        Op::SeqPlay => {
            play(state, fx);
            return true;
        }
        _ => return false,
    };
    act(state, SeqAction::Moment(to), fx);
    true
}

/// What a key does on the tab with the moments listed; whether it was
/// the sequencer's. A name written takes the keys first; then the
/// sequencer's ([`has_keys`]): its cursor's; else the list's.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if !shown(state) || theme(state).is_none() {
        return false;
    }
    if seq(state).naming.is_some() {
        return name_key(state, op);
    }
    if !seq(state).keys {
        return list_key(state, op, fx);
    }
    match op {
        Op::Seq(press) => {
            let Some(m) = moment(state) else {
                return true;
            };
            let seq = seq(state);
            // The roll only for the track it shows.
            let on = if seq.track == Some(seq.cursor.track) {
                seq.on
            } else {
                On::Steps
            };
            let answer = seq.cursor.press(press, on, Span::of(m), m);
            // An edit the key asks refused: the cursor stays where it was.
            landed(state, answer.edit.as_ref(), |state| {
                seq_mut(state).cursor = answer.focus;
                if on == On::Steps && matches!(press, Press::Up | Press::Down) {
                    select_track(state, Some(answer.focus.track));
                }
            });
        }
        Op::Back => seq_mut(state).keys = false,
        Op::SeqPlay => play(state, fx),
        Op::SeqSwitch => {
            let seq = seq_mut(state);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::themes_tab::ThemesAction;
    use crate::core::{update, Action, Side};

    fn seq(state: &mut State, a: SeqAction) -> Vec<Effect> {
        update(state, Action::Themes(ThemesAction::Seq(a)))
    }

    /// The tab on the theme in force, its moments shown.
    fn moments_tab() -> State {
        let mut state = State::new("/music".into(), crate::config::Config::default());
        state.side = Side::Themes;
        update(
            &mut state,
            Action::Themes(ThemesAction::Section(Section::Moments)),
        );
        state
    }

    /// The stinger open on the tab with the moments listed.
    fn stinger() -> State {
        let mut state = moments_tab();
        let k = state
            .moments
            .names(state.theme())
            .position(|n| n == "stinger");
        seq(&mut state, SeqAction::Moment(k.unwrap()));
        state
    }

    fn name(state: &State, t: usize) -> Option<String> {
        moment(state).unwrap().tracks()[t].name().map(str::to_owned)
    }

    /// A name written lands on the track it was begun on: another track
    /// chosen while it is written lets it go (nothing renamed); typed and
    /// kept, it is that track's.
    #[test]
    fn a_name_lands_on_the_track_it_was_begun_on() {
        let mut state = stinger();
        seq(&mut state, SeqAction::Track(Some(2)));
        seq(&mut state, SeqAction::Name);
        for c in "hit".chars() {
            update(&mut state, Action::Type(c));
        }
        seq(&mut state, SeqAction::Track(Some(3)));
        assert_eq!(state.themes_tab.seq.naming, None);
        update(&mut state, Action::Op(Op::Accept));
        assert_eq!(
            (name(&state, 2), name(&state, 3)),
            (None, Some("octave".into()))
        );
        seq(&mut state, SeqAction::Track(Some(2)));
        seq(&mut state, SeqAction::Name);
        for c in "hit".chars() {
            update(&mut state, Action::Type(c));
        }
        update(&mut state, Action::Op(Op::Erase));
        update(&mut state, Action::Op(Op::Accept));
        assert_eq!(name(&state, 2), Some("hi".into()));
    }

    /// The keys on a note in the roll: alt with an arrow moves it a step
    /// (onto the next note on its pitch refused: it and the cursor stay),
    /// delete takes it away; a press on it only chooses it.
    #[test]
    fn the_keys_move_and_delete_the_note_there() {
        use crate::moment::cursor::{Focus, On, Press};
        use crate::moment::edit::{Reach, Row};
        let mut state = stinger();
        let pluck = (moment(&state).unwrap().tracks().iter())
            .find_map(|t| t.grid())
            .unwrap()
            .instrument
            .clone();
        seq(&mut state, SeqAction::Edit(Edit::Add { instrument: pluck }));
        let t = moment(&state).unwrap().tracks().len() - 1;
        let row = Row::Degree(1);
        let res = crate::moment::cursor::Span::of(moment(&state).unwrap()).res;
        for step in [0, res] {
            let toggle = TrackOp::Toggle {
                step,
                width: res,
                row,
                reach: Reach::Cell,
            };
            seq(&mut state, SeqAction::Edit(Edit::track(t, toggle)));
        }
        let steps = |s: &State| -> Vec<i32> {
            let n = moment(s).unwrap().tracks()[t].grid().unwrap();
            n.notes.iter().map(|n| n.step).collect()
        };
        assert_eq!(steps(&state), [0, res]);
        let focus = Focus {
            track: t,
            tick: 0,
            row,
        };
        let on = On::Roll;
        seq(
            &mut state,
            SeqAction::Press {
                focus,
                on,
                edit: None,
            },
        );
        assert_eq!(steps(&state), [0, res], "a press only chooses it");
        update(&mut state, Action::Op(Op::Seq(Press::Later)));
        assert_eq!(steps(&state), [0, res], "onto the next: refused");
        assert_eq!(state.themes_tab.seq.cursor, focus);
        update(&mut state, Action::Op(Op::Seq(Press::Delete)));
        assert_eq!(steps(&state), [res]);
        update(&mut state, Action::Op(Op::Seq(Press::Later)));
        assert_eq!(steps(&state), [res], "no note there");
        let at = Focus { tick: res, ..focus };
        seq(
            &mut state,
            SeqAction::Press {
                focus: at,
                on,
                edit: None,
            },
        );
        update(&mut state, Action::Op(Op::Seq(Press::Later)));
        assert_eq!(steps(&state), [2 * res]);
        assert_eq!(state.themes_tab.seq.cursor.tick, 2 * res);
    }

    /// The track chosen taken away: none chosen; one before it taken away:
    /// it is still the one chosen (a place down), the cursor with it.
    #[test]
    fn the_chosen_track_follows_the_tracks_taken_away() {
        let mut state = stinger();
        seq(&mut state, SeqAction::Track(Some(5)));
        let arpeggio = moment(&state).unwrap().tracks()[5].clone();
        seq(&mut state, SeqAction::Edit(Edit::track(1, TrackOp::Remove)));
        assert_eq!(state.themes_tab.seq.track, Some(4));
        assert_eq!(state.themes_tab.seq.cursor.track, 4);
        assert_eq!(moment(&state).unwrap().tracks()[4], arpeggio);
        seq(&mut state, SeqAction::Edit(Edit::track(4, TrackOp::Remove)));
        assert_eq!(state.themes_tab.seq.track, None);
    }

    /// A setting's slider dragged sets it on its step, held until let go
    /// of; the level of a track of notes is its first.
    #[test]
    fn a_setting_s_slider_drags_its_value() {
        let mut state = moments_tab();
        let k = state
            .moments
            .names(state.theme())
            .position(|n| n == "payout");
        seq(&mut state, SeqAction::Moment(k.unwrap()));
        // The coins' shower: its fourth setting the coins' velocity.
        seq(&mut state, SeqAction::Track(Some(2)));
        seq(&mut state, SeqAction::Knob { k: 2, share: 0.333 });
        assert_eq!(state.themes_tab.seq.dragging, Some(2));
        let shown = |s: &State| knobs(&moment(s).unwrap().tracks()[2])[2].value;
        assert!((shown(&state) - 0.33).abs() < 1e-9, "{}", shown(&state));
        seq(&mut state, SeqAction::Knob { k: 2, share: 1.0 });
        seq(&mut state, SeqAction::KnobEnd);
        assert_eq!((shown(&state), state.themes_tab.seq.dragging), (1.0, None));
    }

    /// A name being written is let go of as the tab is left: typing on
    /// another tab (the browser's filter) is that tab's, and no track is
    /// renamed.
    #[test]
    fn a_name_written_goes_with_the_tab() {
        let mut state = stinger();
        seq(&mut state, SeqAction::Track(Some(2)));
        seq(&mut state, SeqAction::Name);
        update(&mut state, Action::Type('h'));
        update(&mut state, Action::ShowSide(Side::Browser));
        assert_eq!(state.themes_tab.seq.naming, None);
        update(&mut state, Action::Op(Op::Filter));
        for c in "abc".chars() {
            update(&mut state, Action::Type(c));
        }
        let filter = state.browser.filter.as_ref().map(|f| f.text.as_str());
        assert_eq!(filter, Some("abc"));
        assert_eq!(name(&state, 2), None);
    }
}
