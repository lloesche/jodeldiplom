//! The game's moments as data (`docs/moments.md`): what the sound
//! conductor plays at each event, a file a moment in the theme's
//! `moments/` folder ([`Moment`]), read once into a [`Book`] ([`book`])
//! and played by the conductor ([`crate::sfx::conductor`]). The one model
//! of a moment: what its files are read into, what the conductor plays,
//! what an editor shows.
//!
//! A moment says where it lands (by one of the conductor's rules:
//! [`Lands`]) and its tracks ([`Track`]): each an instrument's part (an
//! [`Atom`], by its name: a patch of the theme), at the tiers it plays at
//! ([`Tiers`]), its notes on the song's grid in sixteenths ([`Note`]),
//! pitched by a degree of the song's key over a register ([`Scale`]), or
//! on a MIDI note whatever the key (a drum's, a noise's band). A few kinds
//! of track are not a fixed grid ([`Kind`]): the pickup into the hit, the
//! word's ladder, the clinks taken in turn, the glitter trailing a word, a
//! coin shower, the payout's climb, the announcer's call, and another
//! moment played inside this one.
//!
//! No two notes of a track on the same pitch overlap: a file where they
//! do is refused ([`Book::parse`], what overlapping is: [`file`]).
//!
//! A theme's moments are the files of its `moments/` folder, read through
//! its layers ([`crate::themes`]): the built-in ones are Plain's
//! (`player/themes/plain/moments/`), which every built-in theme is based
//! on, so every theme plays them, on its own
//! instruments (a theme is other patches of the same atoms).

pub mod file;
#[cfg(test)]
mod tests;

use std::sync::LazyLock;

use jodel_synth::Tag;

use crate::sfx::conductor::Atom;
use crate::themes::Themes;
use crate::tiers::Tier;

/// Where a moment lands, by the conductor's rules (the grid's:
/// [`jodel_rhythm::grid::Grid::land`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lands {
    /// At once, on the event's frame.
    Now,
    /// On the next beat (a rung's, a chime's).
    Beat,
    /// On a bar's first beat with room for a phrase's moment before the
    /// next sung line ([`crate::tiers::MOMENT_BEATS`]).
    Downbeat,
    /// On a bar's first beat with room for the payout's two bars (a bar
    /// of at least two beats), its lead-in's beat clear of the singing.
    Payout,
}

/// The tiers a track plays at: none (under the first) and each of
/// [`Tier::ALL`], a bit each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiers(u16);

// None's bit and a bit a tier.
const _: () = assert!(Tier::COUNT < 16);

impl Tiers {
    /// Every tier, and none.
    pub const ALL: Tiers = Tiers((1 << (Tier::COUNT + 1)) - 1);

    /// No tier at all.
    pub const NONE: Tiers = Tiers(0);

    fn bit(tier: Option<Tier>) -> u16 {
        1 << tier.map_or(0, |t| t.index() + 1)
    }

    /// These and `tier`.
    pub fn with(self, tier: Option<Tier>) -> Tiers {
        Tiers(self.0 | Tiers::bit(tier))
    }

    /// Whether it plays at `tier` (none: under the first).
    pub fn has(self, tier: Option<Tier>) -> bool {
        self.0 & Tiers::bit(tier) != 0
    }

    /// The tiers it plays at, none (under the first) first.
    pub fn iter(self) -> impl Iterator<Item = Option<Tier>> {
        (std::iter::once(None).chain(Tier::ALL.map(Some))).filter(move |&t| self.has(t))
    }
}

/// A moment: where it lands, how long it lasts at least, and its tracks.
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    /// Its name (its file's).
    pub name: String,
    /// Where it lands.
    pub lands: Lands,
    /// Sixteenths from where it lands it lasts at least.
    pub length: f64,
    /// Sixteenths it lasts after the last note of its tracks that
    /// [`Part::lasts`] (or its length).
    pub tail: f64,
    /// Its tracks, played in their order.
    pub tracks: Vec<Track>,
}

impl Moment {
    /// It as its file has it (TOML: read back, the same moment).
    pub fn to_toml(&self) -> String {
        file::write(self)
    }

    /// Whether any of its tracks plays at `tier`.
    pub fn plays_at(&self, tier: Option<Tier>) -> bool {
        self.tracks.iter().any(|t| t.tiers.has(tier))
    }
}

/// A track: its name (a layer a tier switches on, as the Synth tab shows
/// it), the tiers it plays at, and what it plays.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// Its name, if it is a layer.
    pub name: Option<String>,
    /// The tiers it plays at.
    pub tiers: Tiers,
    /// What it plays.
    pub kind: Kind,
}

/// What a track plays.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// Its notes on the grid.
    Notes(Part),
    /// A pickup into the moment's hit: its first note at once, the others
    /// before the hit (negative steps) where there is room; none when the
    /// hit is too near.
    Pickup(Part),
    /// A word's pop on the pitch ladder: its notes' degrees counted from
    /// the ladder's step (1: the step itself), louder by the word's size;
    /// with no key the ladder is brightness, not pitch.
    Ladder(Ladder),
    /// A coin's clink on each word, its notes taken in turn.
    Clink(Clink),
    /// Glitter trailing a word on the grid's next sixteenths, each grain by
    /// chance (not on a word that reaches a new rung).
    Trail(Trail),
    /// Coins pouring, so many a beat.
    Shower(Shower),
    /// The payout's climb: bells up the chord in eighths, then quickening.
    Climb(Climb),
    /// The announcer calling out the moment's tier.
    Call(Says),
    /// Another moment played inside this one.
    Moment(Sub),
}

/// The scale a track's degrees count in, of the song's key (major, or
/// natural minor), 1 its tonic, the ones under it 0, -1 and down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    /// The key's own seven (1 the tonic, 3 the third, 5 the fifth, 8 the
    /// octave, 15 two octaves up): the chord tones (1, 3, 5, 8 …) are the
    /// tonic triad's in either mode.
    Diatonic,
    /// The key's pentatonic (1 the tonic, 6 the octave): what nothing in
    /// the song clashes with. Its steps are diatonic degrees by the mode:
    /// in major 1 2 3 5 6, in minor 1 3 4 5 7 (step 2 the third in major,
    /// the fourth in minor), so one step is no one degree in both.
    Pentatonic,
    /// The tonic triad's tones stacked (1 the tonic, 2 the third, 3 the
    /// fifth, 4 the octave: diatonic 1, 3, 5, 8): for notes that rise by
    /// chord tones.
    Chord,
}

/// Where a track starts from the moment's hit: whole bars, sixteenths
/// and seconds, each counted in frames by itself (negative: before the
/// hit, a lead-in).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct At {
    /// Bars.
    pub bars: f64,
    /// Sixteenths.
    pub steps: f64,
    /// Seconds.
    pub secs: f64,
}

/// A track's notes and what they share.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// The instrument its notes play (each may play another).
    pub instrument: Atom,
    /// Its level: its notes' velocities are taken by it.
    pub level: f32,
    /// Where it starts.
    pub at: At,
    /// The scale its degrees count in.
    pub scale: Scale,
    /// The lowest MIDI note the key's tonic is put at.
    pub register: i32,
    /// What its notes are called off and let go with.
    pub tag: Tag,
    /// Whether the moment lasts until its last note ([`Moment::tail`]).
    pub lasts: bool,
    /// Its notes, played in their order.
    pub notes: Vec<Note>,
}

/// A degree of the key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Degree {
    /// This one (1 the tonic).
    Of(i32),
    /// One drawn at random from `low` to `high` (both in).
    Between(i32, i32),
}

/// What a note plays with no key known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Keyless {
    /// This MIDI note.
    Midi(f32),
    /// The high note for its chord tone, high over any song.
    High,
}

/// A note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// Its instrument, if not the track's.
    pub instrument: Option<Atom>,
    /// Sixteenths from the track's start (negative: before it).
    pub step: f64,
    /// Seconds after that.
    pub secs: f64,
    /// Its degree of the key (none: not pitched by the key).
    pub degree: Option<Degree>,
    /// Its MIDI note whatever the key (a drum's, a noise's band).
    pub pitch: Option<f32>,
    /// Semitones added to its pitch.
    pub semitones: f32,
    /// What it plays with no key known (none: nothing).
    pub keyless: Option<Keyless>,
    /// Whether its degree rises with the moment's count (the count-up's,
    /// a preparation's step).
    pub rises: bool,
    /// Its velocity, taken by the track's level (none: it is not played).
    pub vel: f32,
    /// How much louder a word's size makes it (a ladder's).
    pub size: f32,
    /// Its velocity with no key known (a ladder's: taken by its
    /// brightness).
    pub keyless_vel: f32,
    /// Its pan, added to the event's.
    pub pan: f32,
    /// How wide a pan it is given at random (0: none).
    pub spread: f32,
    /// How long it is held (none: as its patch holds it).
    pub len: Option<Len>,
    /// Its mono patch's line (a voice each).
    pub line: u8,
    /// A bounce after it.
    pub echo: Option<Echo>,
}

/// How long a note is held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Len {
    /// Sixteenths.
    Steps(f64),
    /// Bars.
    Bars(f64),
    /// Seconds.
    Secs(f64),
}

/// A note's bounce: so many seconds after it, so many semitones over it,
/// its velocity taken by this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Echo {
    /// Seconds after.
    pub secs: f64,
    /// Semitones over.
    pub semitones: f32,
    /// Its velocity's share.
    pub vel: f32,
}

/// A ladder: its notes, and with no key its brightness: `[from, step,
/// size]`, the velocity taken by `(from + step × the ladder's step) × (1 +
/// size × the word's size)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ladder {
    /// Its notes.
    pub part: Part,
    /// Its brightness with no key.
    pub bright: [f32; 3],
}

/// A clink on each word, its notes taken in turn (at the part's level),
/// softer (at `thick`) within `within` seconds of the last; none while a
/// rung's stinger rings.
#[derive(Clone, Debug, PartialEq)]
pub struct Clink {
    /// Its notes.
    pub part: Part,
    /// Its level when they come thick.
    pub thick: f32,
    /// Seconds within which they come thick.
    pub within: f64,
}

/// Glitter trailing a word: a grain on each of the grid's next `count`
/// sixteenths, each by `chance`, on a degree drawn from `degree`, at a pan
/// drawn within `spread`; with no key on `keyless`, a grain each in turn.
#[derive(Clone, Debug, PartialEq)]
pub struct Trail {
    /// Its instrument, register, tag (and level: its grains' velocity
    /// `vel` taken by it).
    pub part: Part,
    /// The sixteenths.
    pub count: u32,
    /// The chance of each.
    pub chance: f32,
    /// The degrees drawn from.
    pub degree: (i32, i32),
    /// Their notes with no key.
    pub keyless: Vec<f32>,
    /// Their velocity.
    pub vel: f32,
    /// Their pans' width.
    pub spread: f32,
}

/// How long a shower pours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pour {
    /// Beats.
    Beats(u32),
    /// Bars.
    Bars(u32),
}

/// Coins pouring: `per_beat` a beat for its length, from the part's start
/// on the grid, each a note of the part's drawn at random, at a pan drawn
/// within `spread`, at `vel` thinning by `thin` to the end, a share
/// `jitter` of it drawn at random.
#[derive(Clone, Debug, PartialEq)]
pub struct Shower {
    /// Its notes (drawn from), register, start and tag.
    pub part: Part,
    /// Coins a beat.
    pub per_beat: u32,
    /// How long.
    pub pour: Pour,
    /// Their velocity.
    pub vel: f32,
    /// How much softer the last is.
    pub thin: f32,
    /// The share of the velocity drawn at random.
    pub jitter: f32,
    /// Their pans' width.
    pub spread: f32,
}

/// The payout's climb: bells up the chord from the tonic, one an eighth
/// until two beats before the bar ends (two at least), then `sixteenths`
/// in sixteenths, each `vel_step` louder and `pan_step` further across
/// than the one before.
#[derive(Clone, Debug, PartialEq)]
pub struct Climb {
    /// Its instrument, register, tag.
    pub part: Part,
    /// The first's velocity.
    pub vel: f32,
    /// Louder a bell.
    pub vel_step: f32,
    /// The first's pan.
    pub pan: f32,
    /// Further a bell.
    pub pan_step: f32,
    /// The quick ones.
    pub sixteenths: u32,
}

/// What the announcer calls out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Says {
    /// The tier's name ("di-va!").
    Name,
    /// Its rung's multiplier ("times thir-ty-two!").
    Times,
}

/// From where a moment inside another is played.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    /// The event's frame (it lands by its own rule).
    Now,
    /// Where what was played before it ends (it does not move the end).
    End,
}

/// A moment played inside another, at the same tier.
#[derive(Clone, Debug, PartialEq)]
pub struct Sub {
    /// Its name.
    pub moment: String,
    /// Its place in the book.
    pub index: usize,
    /// From where.
    pub from: From,
}

/// The folder of a theme a moment is a file in (`moments/<name>.toml`).
pub const FOLDER: &str = "moments";

/// A theme's moments, by name.
#[derive(Debug, Default)]
pub struct Book {
    /// Every moment.
    pub moments: Vec<Moment>,
}

impl Book {
    /// The book of `files` (each a moment's name and its TOML), its
    /// moments inside others found; what is wrong with the first that is.
    pub fn parse<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Book, String> {
        let mut moments = Vec::new();
        for (name, text) in files {
            let m = file::read(name, text).map_err(|e| format!("{FOLDER}/{name}.toml: {e}"))?;
            moments.push(m);
        }
        let mut book = Book { moments };
        book.link()?;
        Ok(book)
    }

    /// `theme`'s moments in `themes`: each file of its moments' folder,
    /// the first of its layers that reads (one that does not is noted in
    /// the trace, and the one beneath it read); a moment playing one that
    /// is not there, or itself, is noted and left out.
    pub fn of(themes: &Themes, theme: &str) -> Book {
        let mut moments = Vec::new();
        for file in themes.files(theme, FOLDER) {
            let Some(name) = file.strip_suffix(".toml") else {
                continue;
            };
            for layer in themes.layers(theme, &format!("{FOLDER}/{file}")) {
                let text = String::from_utf8_lossy(&layer.bytes);
                match file::read(name, &text) {
                    Ok(m) => {
                        moments.push(m);
                        break;
                    }
                    Err(e) => crate::trace::note(format_args!(
                        "moments: {}/{FOLDER}/{file} does not read ({e}), the one beneath it is taken",
                        layer.theme
                    )),
                }
            }
        }
        let mut book = Book { moments };
        while let Err(e) = book.link() {
            crate::trace::note(format_args!("moments: {e}, left out"));
            let bad = e.split(':').next().unwrap_or_default().to_owned();
            book.moments
                .retain(|m| format!("{FOLDER}/{}.toml", m.name) != bad);
        }
        book
    }

    /// The moments inside others found by their names; none playing
    /// itself, even through others. The error names the moment's file.
    fn link(&mut self) -> Result<(), String> {
        let names: Vec<String> = self.moments.iter().map(|m| m.name.clone()).collect();
        for m in &mut self.moments {
            for t in &mut m.tracks {
                if let Kind::Moment(sub) = &mut t.kind {
                    sub.index = (names.iter())
                        .position(|n| *n == sub.moment)
                        .ok_or_else(|| {
                            format!("{FOLDER}/{}.toml: no moment {:?}", m.name, sub.moment)
                        })?;
                }
            }
        }
        for start in 0..self.moments.len() {
            let mut seen = vec![start];
            let mut next = vec![start];
            while let Some(k) = next.pop() {
                for t in &self.moments[k].tracks {
                    if let Kind::Moment(sub) = &t.kind {
                        if sub.index == start {
                            let name = &self.moments[start].name;
                            return Err(format!("{FOLDER}/{name}.toml: it plays itself"));
                        }
                        if !seen.contains(&sub.index) {
                            seen.push(sub.index);
                            next.push(sub.index);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The moment at `place`.
    pub fn at(&self, place: usize) -> &Moment {
        &self.moments[place]
    }

    /// The place of the moment named `name`, if there is one.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.moments.iter().position(|m| m.name == name)
    }

    /// The moment named `name`.
    pub fn named(&self, name: &str) -> Option<&Moment> {
        self.find(name).map(|k| self.at(k))
    }

    /// The layers (named tracks) of the moments named `moments` playing at
    /// `tier`, each once, in their order: what a tier switches on in them,
    /// as the Synth tab shows it.
    pub fn layers_at(&self, moments: &[&str], tier: Option<Tier>) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for m in moments.iter().filter_map(|m| self.named(m)) {
            for t in (m.tracks.iter()).filter(|t| t.tiers.has(tier)) {
                if let Some(name) = t.name.as_deref().filter(|n| !names.contains(n)) {
                    names.push(name);
                }
            }
        }
        names
    }
}

/// Every built-in theme's moments ([`crate::theme::THEMES`]' order: by
/// their places), as built: Plain's, unless a theme has its own.
static BUILT_IN: LazyLock<Vec<Book>> = LazyLock::new(|| {
    let themes = Themes::built_in();
    (crate::theme::THEMES.iter())
        .map(|t| Book::of(&themes, t.name))
        .collect()
});

/// The moments played in the theme at `place` ([`crate::theme::Theme::place`]),
/// as built (the user's own moments are a later stage's).
pub fn book(place: usize) -> &'static Book {
    &BUILT_IN[place.min(BUILT_IN.len() - 1)]
}
