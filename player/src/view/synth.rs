//! The Synth tab as the window shows it ([`crate::gui::synth`]): the
//! sound library's list (the sounds the search finds, the one selected
//! marked, the user's own and an edited built-in one marked, one with
//! edits not saved marked too), the sound selected (its name, where it
//! comes from, its layers with the one shown lit), what its header can do,
//! the prompt while a name is written or a removal confirmed (why the name
//! cannot be one said), the shown layer's patch (its engine, its envelope,
//! its parameters that apply, each off the patch beneath or not) and the
//! keyboard (the keys held lit, the computer's keys written on theirs).
//! Its outline ([`SynthView`]'s `Display`) is what the shots write.

use std::fmt;
use std::ops::Deref;

use jodel_synth::params::Knob;
use jodel_synth::patch::{Adsr, ENVELOPE};
use jodel_synth::Patch;

use crate::core::keymap::{self, Context, KeyCode, Op};
use crate::core::sound_book::PatchStatus;
use crate::core::synth_tab::{self, Ask, Can, Search, KEYS, LOW};
use crate::core::State;
use crate::sfx::conductor::Atom;
use crate::sounds::{Kind, Origin};
use crate::theme::Theme;

/// The tab.
pub struct SynthView {
    /// The sounds listed.
    pub rows: Vec<SoundRow>,
    /// How many sounds the library has.
    pub total: usize,
    /// The search: what is typed, and whether it is still typed.
    pub search: Option<(String, bool)>,
    /// The sound selected (none while the one named is being written).
    pub sound: Option<SoundHead>,
    /// The name of the sound being written, while it is.
    pub waiting: Option<String>,
    /// Its layers, a layered sound's (none for a patch).
    pub layers: Vec<LayerChip>,
    /// The shown layer's patch.
    pub patch: Option<PatchView>,
    /// What the header can do.
    pub can: Can,
    /// The prompt, while a name is written or a removal confirmed.
    pub prompt: Option<PromptView>,
    /// The keyboard.
    pub keyboard: Keyboard,
}

/// A sound in the list.
pub struct SoundRow {
    /// Its name.
    pub name: String,
    /// Its kind.
    pub kind: Kind,
    /// Where it comes from.
    pub origin: Origin,
    /// Whether it is the one selected.
    pub selected: bool,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// The sound selected, as the header says it.
pub struct SoundHead {
    /// Its name.
    pub name: String,
    /// Its kind.
    pub kind: Kind,
    /// Where it comes from.
    pub origin: Origin,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// A layer of the selected sound.
pub struct LayerChip {
    /// Its sound's name.
    pub name: String,
    /// Its place among the sound's.
    pub place: usize,
    /// Whether it is the one shown.
    pub shown: bool,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// The prompt.
pub struct PromptView {
    /// What it asks.
    pub ask: Ask,
    /// The sound it acts on.
    pub sound: String,
    /// The name as written so far.
    pub text: String,
    /// Why it cannot be done as written (none: it can).
    pub problem: Option<String>,
}

/// A parameter shown: what it is now, and whether that is off the patch
/// beneath's.
pub struct KnobRow {
    /// It.
    pub knob: Knob,
    /// Off the patch beneath (in the accent).
    pub off: bool,
}

impl KnobRow {
    /// Its value as it is shown.
    pub fn text(&self) -> String {
        self.knob.spec.kind.text(self.knob.value)
    }
}

/// The shown layer's patch.
pub struct PatchView {
    /// Whose: its sound's name.
    pub name: String,
    /// Where it stands.
    pub status: PatchStatus,
    /// Its engine.
    pub engine: &'static str,
    /// Its envelope.
    pub adsr: Adsr,
    /// Its parameters that apply, its own first, then its engine's.
    pub knobs: Vec<KnobRow>,
    /// The parameter whose slider the pointer holds.
    pub held: Option<usize>,
}

impl PatchView {
    /// The envelope's parameters.
    pub fn envelope(&self) -> impl Iterator<Item = &KnobRow> {
        (self.knobs.iter()).filter(|r| r.knob.spec.group == ENVELOPE)
    }

    /// The other parameters in their groups, the engine's first, each
    /// group in the order its first parameter comes.
    pub fn groups(&self) -> Vec<(&'static str, Vec<&KnobRow>)> {
        let engine_first = (self.knobs.iter().filter(|r| r.knob.of_engine))
            .chain(self.knobs.iter().filter(|r| !r.knob.of_engine));
        let mut groups: Vec<(&'static str, Vec<&KnobRow>)> = Vec::new();
        for row in engine_first.filter(|r| r.knob.spec.group != ENVELOPE) {
            let group = row.knob.spec.group;
            match groups.iter_mut().find(|(g, _)| *g == group) {
                Some((_, rows)) => rows.push(row),
                None => groups.push((group, vec![row])),
            }
        }
        groups
    }
}

/// The keyboard: the keys lit (held), the labels on keys (the computer's
/// keys', the Cs), the computer keys' octave and the sound it plays, and
/// the notes held.
pub struct Keyboard {
    /// The keys lit, from the lowest C.
    pub lit: Vec<u8>,
    /// The labels on keys.
    pub labels: Vec<(u8, String)>,
    /// The computer keys' octave shift.
    pub octave: i32,
    /// The sound it plays.
    pub plays: Option<String>,
    /// The notes held.
    pub held: Vec<f32>,
}

/// Whether the sound `name`'s patch has edits not saved yet.
fn unsaved(state: &State, name: &str) -> bool {
    matches!(
        state.patches.status(name),
        PatchStatus::Edited | PatchStatus::KeptEdited
    )
}

impl SynthView {
    /// The tab as `state` has it.
    pub fn of(state: &State) -> SynthView {
        let tab = &state.synth;
        let selected = synth_tab::selected(state);
        let chosen = selected.map(|e| e.name.as_str());
        let any_unsaved = |e: &crate::sounds::Entry| {
            (synth_tab::layer_names(state, e).iter()).any(|n| unsaved(state, n))
        };
        let rows = (synth_tab::listed(state).into_iter())
            .map(|e| SoundRow {
                name: e.name.clone(),
                kind: e.kind,
                origin: e.origin,
                selected: Some(e.name.as_str()) == chosen,
                unsaved: any_unsaved(e),
            })
            .collect();
        let shown = synth_tab::layer(state);
        let layers = match selected {
            Some(e) if e.kind == Kind::Layered => (synth_tab::patches(state).iter().enumerate())
                .map(|(place, (name, _))| LayerChip {
                    name: name.clone(),
                    place,
                    shown: shown.as_ref().is_some_and(|(s, _)| s == name),
                    unsaved: unsaved(state, name),
                })
                .collect(),
            _ => Vec::new(),
        };
        let prompt = tab.prompt.as_ref().map(|p| PromptView {
            ask: p.ask,
            sound: p.sound.clone(),
            text: p.text.clone(),
            problem: synth_tab::problem(state, p),
        });
        SynthView {
            rows,
            total: state.shelf.entries().len(),
            search: (tab.search.as_ref())
                .map(|s| (s.text().to_owned(), matches!(s, Search::Typing(_)))),
            sound: selected.map(|e| SoundHead {
                name: e.name.clone(),
                kind: e.kind,
                origin: e.origin,
                unsaved: any_unsaved(e),
            }),
            waiting: tab.waiting.clone().filter(|_| selected.is_none()),
            layers,
            patch: shown.map(|(name, p)| patch(state, &name, p)),
            can: synth_tab::can(state),
            prompt,
            keyboard: keyboard(state),
        }
    }
}

/// The sound `name`'s patch `p` as the tab shows it: each parameter off
/// the patch beneath (as built; the user's own: as saved) or not.
fn patch(state: &State, name: &str, p: Patch) -> PatchView {
    let book = &state.patches;
    let beneath = (book.beneath(name)).or(book.kept(name)).unwrap_or(p);
    let same_engine = beneath.engine.engine() == p.engine.engine();
    let knobs = (p.knobs().filter(|n| n.applies))
        .map(|knob| {
            let was = (same_engine || !knob.of_engine)
                .then(|| beneath.knob(knob.k))
                .flatten()
                .map(|n| n.value);
            KnobRow {
                knob,
                off: was != Some(knob.value),
            }
        })
        .collect();
    PatchView {
        name: name.to_owned(),
        status: book.status(name),
        engine: p.engine.engine(),
        adsr: p.adsr,
        knobs,
        held: state.synth.dragging,
    }
}

/// The keyboard: lit where held, the computer's keys written on theirs,
/// the Cs on theirs where no computer key is.
fn keyboard(state: &State) -> Keyboard {
    let tab = &state.synth;
    let on_screen = |note: f32| {
        let k = (note - LOW).round();
        (0.0..f32::from(KEYS)).contains(&k).then_some(k as u8)
    };
    let held: Vec<f32> = (tab.held.iter().map(|h| h.1)).chain(tab.mouse).collect();
    let lit = held.iter().copied().filter_map(on_screen).collect();
    let mut labels: Vec<(u8, String)> = computer_keys()
        .filter_map(|(k, c)| {
            Some((
                on_screen(synth_tab::key_note(tab.octave, k))?,
                c.to_string(),
            ))
        })
        .collect();
    for c in [0u8, 12] {
        if !labels.iter().any(|(k, _)| *k == c) {
            labels.push((c, format!("C{}", 4 + c / 12)));
        }
    }
    Keyboard {
        lit,
        labels,
        octave: tab.octave,
        plays: synth_tab::selected(state).map(|e| e.name.clone()),
        held,
    }
}

/// The computer's keys of the keyboard, each its place over the lowest C
/// and its letter: the keys of the Synth tab's rows ([`Op::SynthNote`]).
fn computer_keys() -> impl Iterator<Item = (u8, char)> {
    (0..KEYS).filter_map(|k| {
        let op = Op::SynthNote(i8::try_from(k).ok()?);
        match keymap::keys_for(Context::Synth, op).first()?.code {
            KeyCode::Char(c) => Some((k, c)),
            _ => None,
        }
    })
}

/// Where a sound comes from, as the list and the header mark it (none: a
/// built-in one as built).
pub fn origin_said(origin: Origin) -> Option<&'static str> {
    match origin {
        Origin::BuiltIn => None,
        Origin::Edited => Some("edited"),
        Origin::Own => Some("yours"),
    }
}

/// The outline: the search, the sounds listed (the selected one marked,
/// each one's marks); the sound selected, its layers, what the header can
/// do, the prompt; the patch shown, each parameter that applies with its
/// value; the keys held.
impl fmt::Display for SynthView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = self.rows.len();
        writeln!(f, "synth: {shown} of {} sounds", self.total)?;
        if let Some((text, typing)) = &self.search {
            let caret = if *typing { "▏" } else { "" };
            writeln!(f, "search: {text}{caret}")?;
        }
        for r in &self.rows {
            let mark = if r.selected { ">" } else { " " };
            let mut said: Vec<&str> = Vec::new();
            if r.kind == Kind::Layered {
                said.push("layered");
            }
            said.extend(origin_said(r.origin));
            if r.unsaved {
                said.push("unsaved");
            }
            let said = if said.is_empty() {
                String::new()
            } else {
                format!(" ({})", said.join(", "))
            };
            writeln!(f, "{mark} {}{said}", r.name)?;
        }
        match (&self.sound, &self.waiting) {
            (Some(s), _) => {
                let origin = origin_said(s.origin).unwrap_or("built in");
                let unsaved = if s.unsaved { ", unsaved edits" } else { "" };
                writeln!(f, "sound {} ({origin}{unsaved})", s.name)?;
            }
            (None, Some(name)) => writeln!(f, "sound {name} (being written)")?,
            (None, None) => writeln!(f, "no sound")?,
        }
        let c = &self.can;
        let can: Vec<&str> = [
            (c.save, "save"),
            (c.save_as, "save as"),
            (c.as_built, "as built"),
            (c.undo, "undo edits"),
            (c.own, "rename, delete"),
        ]
        .into_iter()
        .filter_map(|(on, said)| on.then_some(said))
        .collect();
        writeln!(f, "can: new, {}", can.join(", "))?;
        if let Some(p) = &self.prompt {
            let problem = p.problem.as_deref().unwrap_or("ok");
            writeln!(
                f,
                "prompt {} {}: {:?} ({problem})",
                p.ask.title(),
                p.sound,
                p.text
            )?;
        }
        for l in &self.layers {
            let mark = if l.shown { ">" } else { " " };
            let unsaved = if l.unsaved { " (unsaved)" } else { "" };
            writeln!(f, "layer{mark} {}{unsaved}", l.name)?;
        }
        if let Some(p) = &self.patch {
            writeln!(f, "patch {} ({}) on {}", p.name, p.status.name(), p.engine)?;
            for r in &p.knobs {
                writeln!(f, "  {} = {}", r.knob.spec.key(), r.text())?;
            }
        }
        let held: Vec<String> = (self.keyboard.held.iter())
            .map(|n| format!("{n:.0}"))
            .collect();
        writeln!(f, "keys held: {}", held.join(" "))
    }
}

/// What the sequencer's screen reads of the tab ([`crate::gui::synth::seq`]):
/// the theme its moments are in and its track's instrument's patch (moves
/// to the Themes tab).
pub struct Synth {
    /// The theme.
    pub theme: &'static Theme,
    /// The instrument's patch.
    pub patch: SeqPatch,
}

/// The sequencer's track's instrument's patch: the atom it plays and the
/// patch as the editor shows it (moves to the Themes tab).
pub struct SeqPatch {
    /// The atom.
    pub atom: Atom,
    /// The patch.
    pub view: PatchView,
}

impl Deref for SeqPatch {
    type Target = PatchView;

    fn deref(&self) -> &PatchView {
        &self.view
    }
}
