//! This crate's aligner, at its version ([`VERSION`]).

use super::{steps, Aligner, Recording};
use crate::ctc::CtcSettings;
use crate::{repeats, Fit, Lyrics, Maker, VERSION};

/// This crate's aligner ([`VERSION`]): the text as given (where it fits,
/// with the repeats a recogniser heard put in: [`repeats::with_repeats`]),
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
        "Latest: joint word choice, transcript sections, repeat cadence"
    }

    fn decode(
        &self,
        recording: &Recording,
        text: &Lyrics,
        fit: Option<Fit>,
    ) -> Result<Lyrics, String> {
        steps::check(recording)?;
        let with_repeats;
        let text = if fit.is_some_and(|f| f.fits()) {
            let (parts, glimpses) = (&recording.transcript.parts, recording.glimpses);
            with_repeats = repeats::with_repeats(text, parts, glimpses);
            &with_repeats
        } else {
            text
        };
        Ok(steps::timed(&Self::SETTINGS, VERSION, recording, text))
    }
}
