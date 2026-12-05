//! The dough Karaoke mode's words are made of (`docs/felt-plan.md`): each
//! song takes one pair of doughs from its theme's list ([`Pair`]: the
//! background dough a word is before it is sung, the dough the singing
//! pushes into it, and the confetti chips that come in with it), chosen
//! by the song's picture or its id ([`choose`], [`Look::pair_for`]); the
//! theme says too whether sparkles and confetti are kneaded in and how
//! much ([`Look`]: [`Sparkle`], [`Confetti`]). A theme's dough is data
//! (`dough.toml`, read through its layers: [`crate::themes::dough`]).
//!
//! The colour maths is [`colour`]'s: OKLab for nearness, the pigments'
//! mixing in absorbance, the label's two inks. How the singing pushes the
//! new dough in is [`push`]'s; the dough itself is worked and drawn on
//! the GPU (`crate::gui::stage::gpu::knead`, `crate::gui::stage::shapes::dough`).

pub mod colour;
mod pairs;
pub mod push;

pub use colour::Srgb;
pub use pairs::{chip_rule, choose, stable, Confetti, Look, Pair, Sparkle, CHIPS};
