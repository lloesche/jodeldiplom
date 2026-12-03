//! The instruments the conductor's own code plays by name ([`Atom`], every
//! one in [`Atom::ALL`]): the diploma's sheet's ([`super::sheet`]: its
//! bells, glass, plucks and hum, its thumps and knocks, the paper's rustle
//! and the air under it, snaps and cracks of paper, the air a stamp pushes
//! down, a roll under a fanfare, a pop, the brass's two layers), the pen's
//! nib ([`super::pen`]) and the announcer's voice and its consonants (a
//! stop's burst, a hiss: [`super::call`]). Each is a built-in instrument
//! named like it (`player/instruments/`), played as the theme in force
//! swaps it ([`crate::themes::swaps`]); everything else the game plays is
//! its jingles' ([`crate::jingle`]).
//!
//! Levels set the sounds against each other: the pops soft, the clinks
//! quieter still, the big ones bigger; the synth's bus lifts them all
//! together over the song ([`super::LEVEL`], after its compressor, into
//! its limiter at -1 dBFS, which keeps a pile of them from clipping). The
//! held ones (the pad, the riser) are given their lengths note by note,
//! and what lasts as long as what it follows (the rustle's rise over the
//! sheet's unrolling) its glide's time too: a patch holds no time of the
//! stage's.

/// The atoms, and all of them in their order.
macro_rules! atoms {
    ($($name:ident,)*) => {
        /// An instrument the conductor's code plays by name (its built-in
        /// instrument's).
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Atom {
            $(#[doc = concat!("`", stringify!($name), "`: its patch says what it is (its instrument's file).")] $name,)*
        }

        impl Atom {
            /// Every atom, in its order.
            pub const ALL: [Atom; [$(Atom::$name),*].len()] = [$(Atom::$name),*];

            /// Its name, as written in the code (`BrassSaw`): its
            /// instrument's.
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
    BrassSaw,
    BrassPd,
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
