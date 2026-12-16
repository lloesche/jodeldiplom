//! This crate's aligner, at its version ([`VERSION`]).

use super::{steps, Aligner, Recording};
use crate::ctc::CtcSettings;
use crate::{Fit, Lyrics, Maker, VERSION};

/// This crate's aligner ([`VERSION`]): the text as given (where it fits,
/// with the repeats a recogniser heard put in: [`crate::repeats::with_repeats`]),
/// on the path, each word's times then chosen jointly
/// ([`Current::SETTINGS`]).
pub struct Current;

impl Current {
    /// Its settings: this crate's latest.
    pub const SETTINGS: CtcSettings = CtcSettings::LATEST;
}

impl Aligner for Current {
    fn maker(&self) -> Maker {
        steps::maker(VERSION)
    }

    fn name(&self) -> &str {
        "Latest: precise source scaffold, joint word choice"
    }

    fn decode(
        &self,
        recording: &Recording,
        text: &Lyrics,
        fit: Option<Fit>,
    ) -> Result<Lyrics, String> {
        steps::decode(&Self::SETTINGS, VERSION, recording, text, fit)
    }
}
