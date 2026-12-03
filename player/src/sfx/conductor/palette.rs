//! The conductor's instruments (its patch bank): the atoms its sounds are
//! made of ([`Atom`], every one in [`Atom::ALL`]), each one patch of our
//! own synth ([`jodel_synth`]), the sound its theme plays it on
//! ([`crate::themes::roles`]: the built-in sounds are data, in
//! `player/sounds/`, one named like each atom), and the bank they are made into, every
//! theme's atoms in it ([`bank`], each by [`id`]: a theme is other patches
//! of the same bank): the bubble's pop, its body and glint, three coins for
//! the clinks, the zap, ticks and pips, a whirr and a sad trombone for the
//! wind-down, a pluck, a bar chime, brass, a gospel choir's "ahh", a
//! shimmer pad, glitter, a riser and a whoosh, the cash register's clack,
//! thud, bell and drawer, a low tonic, the slam's drums, the announcer's
//! voice (a game show's MC) and its
//! consonants (a stop's burst, a hiss: [`super::call`]), and the
//! diploma's sheet's own ([`super::sheet`]): its bells, glass, plucks and
//! hum, its thumps and knocks, the paper's rustle and the air under it,
//! snaps and cracks of paper, the air a stamp pushes down, a roll under a
//! fanfare, and the pen's nib.
//!
//! Levels set the sounds against each other: the pops soft, the clinks
//! quieter still, the big ones bigger; the synth's bus lifts them all
//! together over the song ([`super::LEVEL`], after its compressor, into
//! its limiter at -1 dBFS, which keeps a pile of them from clipping). The
//! held ones (the pad, the riser) are given their lengths note by note,
//! and what lasts as long as what it follows (the rustle's rise over the
//! sheet's unrolling) its glide's time too: a patch holds no time of the
//! stage's.

use jodel_synth::{Bank, Patch, PatchId};

use crate::theme::{Theme, THEMES};

/// The atoms, and all of them in their order.
macro_rules! atoms {
    ($($name:ident,)*) => {
        /// What a sound is made of: one patch each, a role a theme plays
        /// on a sound of the library ([`crate::themes::roles`]).
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Atom {
            $(#[doc = concat!("`", stringify!($name), "`: its patch says what it is (its sound's file).")] $name,)*
        }

        impl Atom {
            /// Every atom, in its order.
            pub const ALL: [Atom; [$(Atom::$name),*].len()] = [$(Atom::$name),*];

            /// Its name, as written in the code (`PopBody`): what a patch
            /// kept for it is filed under.
            pub fn name(self) -> &'static str {
                match self {
                    $(Atom::$name => stringify!($name),)*
                }
            }

            /// The atom named `name` ([`Atom::name`]).
            pub fn named(name: &str) -> Option<Atom> {
                Atom::ALL.into_iter().find(|a| a.name() == name)
            }
        }
    };
}

atoms! {
    Pop,
    PopBody,
    Glint,
    CoinA,
    CoinB,
    CoinC,
    Zap,
    Tick,
    Pip,
    Whirr,
    Wah,
    Pluck,
    Chime,
    BrassSaw,
    BrassPd,
    Choir,
    Pad,
    Glitter,
    Riser,
    Whoosh,
    Clack,
    Thud,
    Ching,
    Drawer,
    Low,
    SlamKick,
    SlamClap,
    SlamCrash,
    Singer,
    Burst,
    Hiss,
    Ping,
    Bell,
    Glass,
    Plucked,
    Hum,
    Thump,
    Knock,
    Rustle,
    Air,
    Snap,
    Crack,
    Rush,
    Roll,
    Nib,
}

/// The brass's two layers (the diploma's sheet plays them together).
pub(super) const BRASS: [Atom; 2] = [Atom::BrassSaw, Atom::BrassPd];

/// `atom`'s patch in the theme at `theme` ([`Theme::place`]) in the synth's bank
/// ([`bank`]): every theme's atoms in turn, each in [`Atom::ALL`]'s
/// order.
pub fn id(theme: usize, atom: Atom) -> PatchId {
    PatchId::nth(theme * Atom::ALL.len() + atom as usize)
}

/// The theme (its place) and the atom whose patch `id` is in the bank, if
/// it is one of the bank's.
pub fn of(id: PatchId) -> Option<(usize, Atom)> {
    let k = id.index();
    let n = Atom::ALL.len();
    (k < THEMES.len() * n).then(|| (k / n, Atom::ALL[k % n]))
}

/// Every theme's atoms in the bank's order ([`id`]).
pub fn every() -> impl Iterator<Item = (&'static Theme, Atom)> {
    (THEMES.into_iter()).flat_map(|theme| Atom::ALL.map(|atom| (theme, atom)))
}

/// The slots the bench plays a sound on ([`audition`]): a patch's on the
/// first, a layered sound's each layer on one of its own (layers past
/// these are not played: [`crate::sfx::bench::Audition`] says so).
pub const AUDITION: usize = 8;

/// The bench's `k`th slot in the bank (`k` under [`AUDITION`]), after
/// every theme's atoms.
pub fn audition(k: usize) -> PatchId {
    debug_assert!(k < AUDITION, "slot {k} of {AUDITION}");
    PatchId::nth(THEMES.len() * Atom::ALL.len() + k)
}

/// The bank of every theme's atoms, each as `patch` has it (the theme's
/// own: [`Theme::patch`]; or as edited), in [`id`]'s order; then the
/// bench's slots ([`audition`]), each the first theme's first atom's until
/// it is told a sound.
pub fn bank(patch: impl Fn(&'static Theme, Atom) -> Patch) -> Bank {
    let mut bank = Bank::new();
    for (theme, atom) in every() {
        bank.add(patch(theme, atom));
    }
    for _ in 0..AUDITION {
        bank.add(patch(THEMES[0], Atom::ALL[0]));
    }
    bank
}
