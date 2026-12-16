//! The aligner frozen at version 35, before the transcript's sections
//! ([`crate::anchors::sections`]), the cadence of a compressed repeat and
//! the runs kept on their letters.

use super::{frozen, steps, Aligner, Recording};
use crate::ctc::CtcSettings;
use crate::policy::{Pace, Policy, Refrains, Supplied};
use crate::{Fit, Lyrics, Maker};

/// Its version.
const VERSION: u32 = 35;

/// The aligner frozen at version 35: the text read through a file
/// ([`frozen::input`]), on the path, each word's times then chosen jointly
/// ([`V35::SETTINGS`]), the result given through a file
/// ([`frozen::output`]).
pub struct V35;

impl V35 {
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
            cadence: false,
            sections: false,
            pace: Pace::Lead,
            keep_runs: false,
            refrains: Refrains::Misplaced,
            precise_scaffold: false,
        },
    };
}

impl Aligner for V35 {
    fn maker(&self) -> Maker {
        steps::maker(VERSION)
    }

    fn name(&self) -> &str {
        "Joint word choice, before transcript sections"
    }

    fn decode(
        &self,
        recording: &Recording,
        text: &Lyrics,
        _: Option<Fit>,
    ) -> Result<Lyrics, String> {
        steps::check(recording)?;
        let text = frozen::input(recording, text);
        let out = steps::timed(&Self::SETTINGS, VERSION, recording, &text);
        frozen::output(&out, VERSION)
    }
}
