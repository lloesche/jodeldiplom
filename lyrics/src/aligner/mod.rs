//! The aligners: what times the words of a text on a recording of its
//! voice ([`Aligner`]), on the evidence recorded of it ([`Recording`]), and
//! the versions of it this crate has ([`ALL`]), each run as it ran when it
//! was the latest, so their timings can be compared:
//!
//! - [`Current`]: this crate's ([`crate::VERSION`]);
//! - [`V44`], [`V35`] and [`V27`]: frozen, each running as it did when it
//!   was the latest.
//!
//! All four are the CTC aligner: the speech model's emissions
//! ([`crate::speech::Acoustic`]) aligned with what a recogniser heard
//! ([`crate::ctc`], [`crate::scaffold`], [`crate::repeats::align`]), the
//! words settled on the voice's notes and phrases after. They share that
//! code; what one does differently is its settings
//! ([`crate::ctc::CtcSettings`], a [`crate::policy::Policy`] in them), and
//! what no setting can say (how V27 reads the voice and ends) is in its
//! own module.

use std::fmt;

use crate::asr::{Part, Transcript};
use crate::ctc::Emissions;
use crate::notes::Pitch;
use crate::{Fit, Lyrics, Maker};

mod current;
mod frozen;
mod steps;
mod v27;
mod v35;
mod v44;

pub use current::Current;
pub use v27::V27;
pub use v35::V35;
pub use v44::V44;

/// Every aligner this crate has, the default (its latest) first.
pub static ALL: [&dyn Aligner; 4] = [&Current, &V44, &V35, &V27];

/// What times the words of a text on a recording of its voice.
pub trait Aligner: Sync {
    /// What its results record as their maker ([`crate::Timing::by`]): a
    /// result is made again by the maker it names, never by another.
    fn maker(&self) -> Maker;

    /// Its version: its maker's.
    fn version(&self) -> u32 {
        self.maker().version
    }

    /// What it is, as a list of aligners shows it.
    fn name(&self) -> &str;

    /// The part of the timing an aligner provides: `text` with its words
    /// timed on `recording`, its fit not yet kept on it. Never call it:
    /// call [`Aligner::align`], which does. `fit` is how well the text fit
    /// what a recogniser heard in it, when that was judged
    /// ([`crate::prepare::fitting`]; never for a text edited by hand): a
    /// text that fits may have the repeats heard put in. `Err`, saying
    /// why, where it made no timing it stands by: emissions in another
    /// vocabulary among them.
    fn decode(
        &self,
        recording: &Recording,
        text: &Lyrics,
        fit: Option<Fit>,
    ) -> Result<Lyrics, String>;

    /// `text` timed on `recording` ([`Aligner::decode`]), the result keeping
    /// `fit` ([`crate::Timing::fit`]): how every caller times a text.
    fn align(
        &self,
        recording: &Recording,
        text: &Lyrics,
        fit: Option<Fit>,
    ) -> Result<Lyrics, String> {
        let mut out = self.decode(recording, text, fit)?;
        out.timing.fit = fit;
        Ok(out)
    }
}

/// An aligner by its name and version.
impl fmt::Debug for dyn Aligner + '_ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{} {}", self.version(), self.name())
    }
}

/// What is recorded of a song's voice for its words to be timed on, borrowed:
/// the same for every aligner.
#[derive(Clone, Copy)]
pub struct Recording<'a> {
    /// The voice, mono at [`crate::VOCALS_RATE`].
    pub voice: &'a [f32],
    /// Its pitch; empty when not known.
    pub pitch: &'a Pitch,
    /// What a recogniser heard in it, in its parts; empty when it was not
    /// heard.
    pub transcript: &'a Transcript,
    /// What it heard in short glimpses of it ([`crate::glimpses`]); none
    /// when it was not heard so.
    pub glimpses: &'a [Part],
    /// The speech model's emissions for it ([`crate::speech`]'s, in
    /// [`crate::tokens::WAV2VEC2_960H`]); `None` where the model could not
    /// run.
    pub emissions: Option<&'a Emissions>,
}

#[cfg(test)]
mod tests;
