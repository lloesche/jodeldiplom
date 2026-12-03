//! The Synth tab ([`Side::Synth`]): a workbench for the game's sounds.
//! Every sound is listed by its moment ([`crate::sfx::bench::SOUNDS`]);
//! a click plays it on the effects input, as the game plays it but by a
//! player of the bench's own (the game's is never touched), in the song's
//! key and tempo, or one chosen in the tab's header, in the theme the tab
//! compares (chosen from a list in the header: [`State::bench_theme`]; the
//! game's own sounds stay in the theme in force). The atoms a sound plays
//! are its patches: the one
//! selected is shown and edited (its engine, its envelope, its parameters,
//! by their tables: [`jodel_synth::params`]) in the theme compared, and an
//! edit is heard on the next play, the game's in that theme too: the
//! patches live in the state's book of sounds ([`crate::core::sound_book`]), which
//! the effects play every theme's from. A patch kept is written as the
//! sound the theme plays the atom on, in the user's sounds in the data
//! folder (`sounds/<sound>.txt`: [`crate::sounds`]), and loaded over the
//! built-in one at the start; set back as built, the user's file goes and
//! the built-in sound comes back. The keyboard
//! plays the selected atom's patch: two octaves on screen, and the
//! computer's keys (`a` to `'` the white keys, `w e t y u o p` the black
//! ones, `z` and `x` an octave down and up), each note held as long as
//! its key (its own: the others held hold on).

use jodel_rhythm::key::Key;
use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::keymap::Op;
use super::sequencer::{self, Mode, Seq, SeqAction};
use super::{Effect, Side, State};
use crate::sfx::bench::{self, Held, Sound, What, SOUNDS};
use crate::sfx::conductor::Atom;
use crate::store::library::LibraryJob;
use crate::theme::{Theme, THEMES};
use crate::tiers::Tier;

/// The keyboard's lowest note on screen (C4).
pub const LOW: f32 = 60.0;
/// The keys it has on screen: two octaves.
pub const KEYS: u8 = 24;

/// The farthest the computer's keys shift by octaves, either way.
const OCTAVES: i32 = 2;

/// The tempo the sounds play at with none chosen and no song, and the
/// tempo's step and range in the header.
pub const TEMPO: f64 = 120.0;
const TEMPO_STEP: f64 = 5.0;
const TEMPOS: (f64, f64) = (40.0, 240.0);

/// The Synth tab.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SynthTab {
    /// The sound selected ([`SOUNDS`]).
    pub sound: usize,
    /// Which of its atoms is shown.
    pub atom: usize,
    /// The theme compared (none: the settings').
    pub theme: Option<&'static Theme>,
    /// The themes' list open in the header: the theme selected in it (its
    /// place in [`THEMES`]).
    pub themes: Option<usize>,
    /// The key chosen (none: the song's).
    pub key: Option<Key>,
    /// The tempo chosen, beats a minute (none: the song's).
    pub tempo: Option<f64>,
    /// The computer's keys held: each one's place on the keyboard and its
    /// note.
    pub held: Vec<(u8, f32)>,
    /// The note the pointer holds on the keyboard.
    pub mouse: Option<f32>,
    /// The atom the notes held play on (another shown lets them go).
    pub on: Option<Atom>,
    /// The computer's keys' octave shift.
    pub octave: i32,
    /// The parameter whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// What the left column lists: the sounds, or the moments (the
    /// sequencer in the middle).
    pub mode: Mode,
    /// The sequencer's own.
    pub seq: Seq,
}

/// What the tab asks the effects to play ([`Effect::Bench`]), in the
/// theme it compares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bench {
    /// A sound, in `key` (none: unpitched) at `bpm`.
    Play {
        /// The sound.
        what: What,
        /// The key.
        key: Option<Key>,
        /// The tempo.
        bpm: f64,
        /// The theme.
        theme: &'static Theme,
    },
    /// A key of the keyboard pressed: `note` on `atom`'s patch, held by
    /// `held`.
    Down {
        /// The atom.
        atom: Atom,
        /// The note.
        note: f32,
        /// What holds it.
        held: Held,
        /// The theme.
        theme: &'static Theme,
    },
    /// Its key let go of: its note alone, whatever patch and theme it
    /// was pressed on.
    Up {
        /// What held it.
        held: Held,
    },
    /// The sequencer's moment (its place among the theme's), as edited,
    /// alone at `tier`, in `key` (none: unpitched) at `bpm`, by its
    /// landing rule.
    Moment {
        /// The moment.
        moment: usize,
        /// The tier.
        tier: Option<Tier>,
        /// The key.
        key: Option<Key>,
        /// The tempo.
        bpm: f64,
        /// The theme.
        theme: &'static Theme,
    },
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug, PartialEq)]
pub enum SynthAction {
    /// The sequencer's ([`sequencer`]).
    Seq(SeqAction),
    /// A sound clicked: selected, and played.
    Pick(usize),
    /// One of its atoms shown.
    Atom(usize),
    /// The atom's patch on another engine, at its default parameters.
    Engine(&'static str),
    /// A parameter's slider pressed or dragged to `share` of its way.
    Slide {
        /// The parameter (its place among the patch's knobs:
        /// [`Patch::knobs`]).
        knob: usize,
        /// Where, 0 to 1.
        share: f32,
    },
    /// The slider let go of.
    SlideEnd,
    /// A parameter set to `value` (a choice's option, a switch).
    Set {
        /// The parameter.
        knob: usize,
        /// Its value.
        value: f32,
    },
    /// The themes' list opened in the header on the theme compared, or
    /// closed.
    Themes,
    /// The theme compared (the list closes).
    Theme(&'static Theme),
    /// The key a step round (0: the song's again).
    KeyStep(i32),
    /// The tempo a step up or down (0: the song's again).
    TempoStep(i32),
    /// The atom's patch kept.
    Keep,
    /// The atom's patch back to its built-in one.
    Revert,
    /// The pointer holds this note on the keyboard (none: no note).
    Press(Option<f32>),
    /// Every key let go of (the window left).
    LetGo,
}

impl State {
    /// The theme the Synth tab plays and edits its sounds in: the one it
    /// compares, else the one in force ([`State::theme`]). A sounds-only
    /// override, on purpose: comparing a theme there never changes how
    /// the game looks or sounds.
    pub fn bench_theme(&self) -> &'static Theme {
        self.synth.theme.unwrap_or_else(|| self.theme())
    }
}

/// `atom`'s patch in the tab's theme as the book has it: edited, kept, or
/// built in.
pub fn patch(state: &State, atom: Atom) -> Patch {
    state.roles.patch(&state.patches, state.bench_theme(), atom)
}

/// The name of the sound `atom` is played on in the tab's theme.
pub fn sound_of(state: &State, atom: Atom) -> String {
    state.roles.sound(state.bench_theme(), atom).to_owned()
}

/// The sound selected.
pub fn sound(state: &State) -> &'static Sound {
    let sounds = &*SOUNDS;
    &sounds[state.synth.sound.min(sounds.len() - 1)]
}

/// The atom shown: the instrument of the sequencer's track selected (the
/// moments listed), else the selected sound's.
pub fn atom(state: &State) -> Atom {
    let atoms = shown_atoms(state);
    atoms
        .get(state.synth.atom)
        .or(atoms.first())
        .copied()
        .unwrap_or(Atom::Pop)
}

/// The atoms the tab shows (one of them shown, [`SynthTab::atom`]): with
/// the moments listed, the layers of the instrument of the sequencer's
/// track chosen (if it has one); else the selected sound's.
fn shown_atoms(state: &State) -> &[Atom] {
    let track = match state.synth.mode {
        Mode::Moments => (state.synth.seq.track)
            .and_then(|t| sequencer::moment(state)?.tracks().get(t)?.instrument()),
        Mode::Sounds => None,
    };
    match track {
        Some(i) => &i.atoms,
        None => &sound(state).atoms,
    }
}

/// The key the sounds play in: the one chosen, else the song's (shifted
/// as it is heard), else none.
pub fn key(state: &State) -> Option<Key> {
    state.synth.key.or_else(|| {
        let key = super::karaoke::rhythm_of(state)?.analysis.key?;
        let tonic = (i32::from(key.tonic()) + i32::from(state.playing.key)).rem_euclid(12);
        Some(Key::on(tonic as u8, key.minor()))
    })
}

/// The tempo they play at: the one chosen, else the song's, else
/// [`TEMPO`].
pub fn tempo(state: &State) -> f64 {
    state.synth.tempo.unwrap_or_else(|| {
        super::karaoke::rhythm_of(state)
            .and_then(|r| r.analysis.summary)
            .map(|s| s.bpm)
            .filter(|b| *b > 0.0)
            .unwrap_or(TEMPO)
    })
}

/// The note on the keyboard at the computer key's place `k`, the keys
/// shifted `octave` octaves.
pub fn key_note(octave: i32, k: u8) -> f32 {
    LOW + 12.0 * octave as f32 + f32::from(k)
}

/// The keys chosen round: no key (the song's), then C major to B major,
/// then C minor to B minor.
fn key_step(key: Option<Key>, by: i32) -> Option<Key> {
    let at = key.map_or(0, |k| 1 + i32::from(k.minor()) * 12 + i32::from(k.tonic()));
    let k = (at + by).rem_euclid(25);
    (k > 0).then(|| Key::on(((k - 1) % 12) as u8, k > 12))
}

/// Plays the sound selected.
fn play(state: &State, fx: &mut Vec<Effect>) {
    fx.push(Effect::Bench(Bench::Play {
        what: sound(state).what,
        key: key(state),
        bpm: tempo(state),
        theme: state.bench_theme(),
    }));
}

/// The atom's patch in the tab's theme changed by `change`, if that
/// changes it.
fn edit(state: &mut State, change: impl FnOnce(&mut Patch)) {
    let name = sound_of(state, atom(state));
    state.patches.edit(&name, change);
}

/// The sound at `k` selected, its first atom shown.
fn select(state: &mut State, k: usize) {
    let k = k.min(SOUNDS.len() - 1);
    if k != state.synth.sound {
        state.synth.sound = k;
        state.synth.atom = 0;
    }
}

/// The first sound of the moment `by` moments on from the selected one's.
fn moment_step(state: &mut State, by: i32) {
    let moments: Vec<_> = bench::moments().collect();
    let now = state.synth.sound;
    let at = (moments.iter())
        .position(|(_, span)| span.contains(&now))
        .unwrap_or(0) as i32;
    let (_, to) = &moments[(at + by).clamp(0, moments.len() as i32 - 1) as usize];
    select(state, to.start);
}

/// A note of the keyboard pressed, on the atom shown, held by `held`.
fn down(state: &mut State, note: f32, held: Held, fx: &mut Vec<Effect>) {
    let atom = atom(state);
    state.synth.on = Some(atom);
    let theme = state.bench_theme();
    fx.push(Effect::Bench(Bench::Down {
        atom,
        note,
        held,
        theme,
    }));
}

/// A note held by `held` let go of; none held any more, no atom played
/// on.
fn up(state: &mut State, held: Held, fx: &mut Vec<Effect>) {
    fx.push(Effect::Bench(Bench::Up { held }));
    if state.synth.held.is_empty() && state.synth.mouse.is_none() {
        state.synth.on = None;
    }
}

/// Every note held let go of, and a slider.
fn let_go(state: &mut State, fx: &mut Vec<Effect>) {
    let mut held: Vec<Held> = state.synth.held.drain(..).map(|h| Held::Key(h.0)).collect();
    held.extend(state.synth.mouse.take().map(|_| Held::Pointer));
    for h in held {
        up(state, h, fx);
    }
    state.synth.on = None;
    state.synth.dragging = None;
}

/// The computer key at place `k` of the keyboard let go of
/// ([`crate::core::Action::Released`] of [`Op::SynthNote`]): its note,
/// if it held one.
pub(crate) fn key_up(state: &mut State, k: i8, fx: &mut Vec<Effect>) {
    let Ok(k) = u8::try_from(k) else {
        return;
    };
    if let Some(i) = state.synth.held.iter().position(|h| h.0 == k) {
        state.synth.held.remove(i);
        up(state, Held::Key(k), fx);
    }
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: SynthAction, fx: &mut Vec<Effect>) {
    match what {
        SynthAction::Seq(a) => sequencer::act(state, a, fx),
        SynthAction::Pick(k) => {
            select(state, k);
            play(state, fx);
        }
        SynthAction::Atom(k) => {
            let n = shown_atoms(state).len();
            state.synth.atom = k.min(n.saturating_sub(1));
        }
        SynthAction::Engine(name) => {
            if let Some(engine) = AnyParams::of_engine(name) {
                edit(state, |p| {
                    if p.engine.engine() != name {
                        p.engine = engine;
                    }
                });
            }
        }
        SynthAction::Slide { knob, share } => {
            state.synth.dragging = Some(knob);
            edit(state, |p| {
                if let Some(n) = p.knob(knob) {
                    p.set(knob, n.spec.kind.at(share));
                }
            });
        }
        SynthAction::SlideEnd => state.synth.dragging = None,
        SynthAction::Set { knob, value } => edit(state, |p| {
            p.set(knob, value);
        }),
        SynthAction::Themes => {
            let open = state.synth.themes.is_none();
            state.synth.themes = open.then(|| state.bench_theme().place());
        }
        SynthAction::Theme(t) => {
            state.synth.theme = Some(t);
            state.synth.themes = None;
        }
        SynthAction::KeyStep(by) => {
            state.synth.key = if by == 0 {
                None
            } else {
                key_step(state.synth.key, by)
            };
        }
        SynthAction::TempoStep(by) => {
            state.synth.tempo = (by != 0).then(|| {
                let now = (tempo(state) / TEMPO_STEP).round() * TEMPO_STEP;
                (now + f64::from(by) * TEMPO_STEP).clamp(TEMPOS.0, TEMPOS.1)
            });
        }
        SynthAction::Keep => keep(state, fx),
        SynthAction::Revert => revert(state, fx),
        SynthAction::Press(note) => {
            if note != state.synth.mouse {
                if std::mem::replace(&mut state.synth.mouse, note).is_some() {
                    up(state, Held::Pointer, fx);
                }
                if let Some(new) = note {
                    down(state, new, Held::Pointer, fx);
                }
            }
        }
        SynthAction::LetGo => let_go(state, fx),
    }
}

/// Whether a change to the sound library is refused this session (it is
/// not written: [`State::sounds_read_only`]), said as `what` refused.
fn refused(state: &mut State, what: &str) -> bool {
    if state.sounds_read_only {
        state.error(format!(
            "{what}: your old instruments are not all in the sound library yet, \
             so it is not written this session"
        ));
    }
    state.sounds_read_only
}

/// The atom's patch kept as it is now, written as its sound in the user's
/// sounds.
fn keep(state: &mut State, fx: &mut Vec<Effect>) {
    if refused(state, "Not kept") {
        return;
    }
    let name = sound_of(state, atom(state));
    match state.patches.keep(&name) {
        Ok(patch) => {
            state.info(format!("{name} kept"));
            fx.push(Effect::Library(LibraryJob::Save {
                name,
                sound: crate::sounds::Sound::Patch(patch),
            }));
        }
        Err(super::sound_book::PatchStatus::AsBuilt) => {
            state.info("Nothing to keep: it is as built");
        }
        Err(_) => state.info("Kept already"),
    }
}

/// The atom's patch back to its sound as built, the user's file of it
/// gone (what was kept of it forgotten).
fn revert(state: &mut State, fx: &mut Vec<Effect>) {
    let name = sound_of(state, atom(state));
    // Only a set-back that removes a file is a write; dropping an edit
    // never kept is not.
    let removes = state.patches.kept(&name).is_some() && state.patches.beneath(&name).is_some();
    if removes && refused(state, "Not set back") {
        return;
    }
    let Some(kept) = state.patches.revert(&name) else {
        return;
    };
    state.info(format!("{name} as built"));
    if kept {
        fx.push(Effect::Library(LibraryJob::Revert { name }));
    }
}

/// What a key does on the tab; whether it was the tab's. With the themes'
/// list open the keys are its: `↑` `↓` through it, `enter` compares the
/// one selected, `esc` closes it.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if let Some(cursor) = state.synth.themes {
        match op {
            Op::Up | Op::Down => {
                let by = if op == Op::Up { -1 } else { 1 };
                let k = super::update::offset(cursor, by).min(THEMES.len() - 1);
                state.synth.themes = Some(k);
            }
            Op::Open => act(state, SynthAction::Theme(THEMES[cursor]), fx),
            Op::Back => state.synth.themes = None,
            _ => return false,
        }
        return true;
    }
    if sequencer::apply(state, op, fx) {
        return true;
    }
    let n = SOUNDS.len();
    let at = state.synth.sound;
    match op {
        Op::Up => select(state, at.saturating_sub(1)),
        Op::Down => select(state, (at + 1).min(n - 1)),
        Op::PageUp => moment_step(state, -1),
        Op::PageDown => moment_step(state, 1),
        Op::Top => select(state, 0),
        Op::Bottom => select(state, n - 1),
        Op::Open => play(state, fx),
        Op::SynthAtom(by) => {
            let atoms = shown_atoms(state).len().max(1) as i32;
            state.synth.atom = (state.synth.atom as i32 + i32::from(by)).rem_euclid(atoms) as usize;
        }
        Op::SynthNote(k) => {
            let Ok(k) = u8::try_from(k) else {
                return true;
            };
            if !state.synth.held.iter().any(|h| h.0 == k) {
                let note = key_note(state.synth.octave, k);
                state.synth.held.push((k, note));
                down(state, note, Held::Key(k), fx);
            }
        }
        Op::SynthOctave(by) => {
            state.synth.octave = (state.synth.octave + i32::from(by)).clamp(-OCTAVES, OCTAVES);
        }
        Op::SynthTheme => {
            let at = state.bench_theme().place();
            act(
                state,
                SynthAction::Theme(THEMES[(at + 1) % THEMES.len()]),
                fx,
            );
        }
        Op::SynthKey(by) => act(state, SynthAction::KeyStep(i32::from(by)), fx),
        Op::SynthTempo(by) => act(state, SynthAction::TempoStep(i32::from(by)), fx),
        Op::SynthKeep => act(state, SynthAction::Keep, fx),
        Op::SynthRevert => act(state, SynthAction::Revert, fx),
        _ => return false,
    }
    true
}

/// After any action: the notes held are let go of, and a slider, once the
/// tab is left, and the themes' list closes; the notes, once another atom
/// shows.
pub(crate) fn settle(state: &mut State, fx: &mut Vec<Effect>) {
    if !state.showing(Side::Synth) {
        state.synth.themes = None;
        state.synth.seq.keys = false;
        state.synth.seq.dragging = None;
        state.synth.seq.naming = None;
    }
    let t = &state.synth;
    let left = !state.showing(Side::Synth)
        && (!t.held.is_empty() || t.mouse.is_some() || t.dragging.is_some());
    if left || t.on.is_some_and(|a| a != atom(state)) {
        let_go(state, fx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::sound_book::PatchStatus;
    use crate::store::library::LibraryJob;
    use crate::theme::{CLASSIC, SPRING};

    /// The tab on the sound that plays `atom`, that atom shown, in
    /// `theme`.
    fn on(state: &mut State, theme: &'static Theme, atom: Atom) {
        let k = (SOUNDS.iter())
            .position(|s| s.atoms.contains(&atom))
            .unwrap();
        state.synth.sound = k;
        state.synth.atom = SOUNDS[k].atoms.iter().position(|a| *a == atom).unwrap();
        state.synth.theme = Some(theme);
        assert_eq!(super::atom(state), atom);
    }

    /// Keep and the delete key's As built act on the sound the atom is
    /// played on, by its name: a shared one (Plain's nib, Classic's and
    /// Spring's) changes for both, and is set back for both. While the
    /// library is not written, both are refused up front.
    #[test]
    fn keep_and_delete_act_on_the_shared_sound_by_name() {
        let mut state = State::new("/music".into(), crate::config::Config::default());
        let mut fx = Vec::new();
        on(&mut state, &CLASSIC, Atom::Nib);
        assert_eq!(sound_of(&state, Atom::Nib), "Nib");
        let built = patch(&state, Atom::Nib);
        edit(&mut state, |p| p.level -= 3.0);
        act(&mut state, SynthAction::Keep, &mut fx);
        let kept = state.patches.patch("Nib").unwrap();
        assert!(fx.contains(&Effect::Library(LibraryJob::Save {
            name: "Nib".into(),
            sound: crate::sounds::Sound::Patch(kept),
        })));
        on(&mut state, &SPRING, Atom::Nib);
        assert_eq!(patch(&state, Atom::Nib), kept);
        edit(&mut state, |p| p.level -= 3.0);
        fx.clear();
        assert!(apply(&mut state, Op::SynthRevert, &mut fx));
        assert!(fx.contains(&Effect::Library(LibraryJob::Revert { name: "Nib".into() })));
        assert_eq!(state.patches.status("Nib"), PatchStatus::AsBuilt);
        on(&mut state, &CLASSIC, Atom::Nib);
        assert_eq!(patch(&state, Atom::Nib), built);
        // Not written this session: a keep is refused, and a set-back that
        // would remove a file; dropping an edit never kept is not.
        state.sounds_read_only = true;
        edit(&mut state, |p| p.level -= 3.0);
        fx.clear();
        act(&mut state, SynthAction::Keep, &mut fx);
        assert_eq!(state.patches.status("Nib"), PatchStatus::Edited);
        assert!(apply(&mut state, Op::SynthRevert, &mut fx));
        assert_eq!(state.patches.status("Nib"), PatchStatus::AsBuilt);
        assert!(!fx.iter().any(|e| matches!(e, Effect::Library(_))));
        state.sounds_read_only = false;
        edit(&mut state, |p| p.level -= 3.0);
        act(&mut state, SynthAction::Keep, &mut fx);
        state.sounds_read_only = true;
        fx.clear();
        assert!(apply(&mut state, Op::SynthRevert, &mut fx));
        assert_eq!(state.patches.status("Nib"), PatchStatus::Kept);
        assert!(fx.is_empty());
    }
}
