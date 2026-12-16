//! The aligner frozen at version 44, before precise-source line-start
//! anchoring ([`crate::scaffold::Verdict::precise`]).

use super::{steps, Aligner, Recording};
use crate::ctc::CtcSettings;
use crate::policy::{Pace, Policy, Refrains, Supplied};
use crate::{Fit, Lyrics, Maker};

/// Its version.
const VERSION: u32 = 44;

/// The aligner frozen at version 44: the text as given (where it fits, with
/// the repeats a recogniser heard put in: [`crate::repeats::with_repeats`]),
/// on the path with the coarse ±2.5 s scaffold, each word's times then chosen
/// jointly ([`V44::SETTINGS`]).
pub struct V44;

impl V44 {
    /// Its settings, every number and choice as it had them.
    pub const SETTINGS: CtcSettings = CtcSettings {
        skip_penalty: 4.0,
        confident: 0.4,
        inside_word: 5.0,
        window_penalty: 30.0,
        opening_pull: 1.0,
        unheard: 5.0,
        glimpse_penalty: 20.0,
        island_words: 4,
        island_heard: 0.5,
        scaffold: 10.0,
        policy: Policy {
            supplied: Supplied::LongestRun,
            cadence: true,
            sections: true,
            pace: Pace::Lead,
            keep_runs: true,
            refrains: Refrains::Misplaced,
            precise_scaffold: false,
        },
    };
}

impl Aligner for V44 {
    fn maker(&self) -> Maker {
        steps::maker(VERSION)
    }

    fn name(&self) -> &str {
        "Joint word choice, transcript sections, repeat cadence"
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
