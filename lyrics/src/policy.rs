//! What sets the versions of the CTC aligner apart where they share their
//! code: the choices the shared steps make differently from one version
//! to another, one [`Policy`] a version, inside its settings
//! ([`crate::ctc::CtcSettings::policy`], one constant a version in
//! [`crate::aligner`]).
//!
//! Only these choices and the settings are a version's own. The tuning
//! constants of the shared steps (`notes`, `spread`, `phrases`, the
//! joint choice of each word's times and the rest) are shared: changing
//! one changes every version, the versions kept from before too. The pin
//! of every version's timing of a small song (`aligner/tests.rs`) fails
//! when that moves one.

/// The choices the shared steps of a CTC alignment make that differ from
/// one version of the aligner to another. Its fields are for the shared
/// steps to read; a version names all of them ([`Policy::LATEST`] for
/// this crate's current aligner), so a new one is decided for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Which of the word starts a source supplied
    /// ([`crate::Word::source_start`]) hold the path.
    pub(crate) supplied: Supplied,
    /// A repeat the path sang compressed into the time of its first half
    /// given the timing of its stronger take, where both take the same
    /// time and open alike ([`crate::ctc`], its second pass).
    pub(crate) cadence: bool,
    /// The transcript's part each line is heard in, in order, a soft
    /// window for its words ([`crate::anchors::sections`]); the source's
    /// line times then checked without them ([`crate::scaffold::align`]).
    pub(crate) sections: bool,
    /// Whose time the words heard unsurely are given
    /// ([`crate::spread::Pacing`]).
    pub(crate) pace: Pace,
    /// A run of short words the filling-in moved off the letters the path
    /// heard them on offered those back, in the last joint choice of each
    /// word's times.
    pub(crate) keep_runs: bool,
    /// Which refrains of held vowels another rendition gives the timing
    /// for are retimed by it.
    pub(crate) refrains: Refrains,
    /// When a source's synced line times tightly match the recording
    /// ([`crate::scaffold::Verdict::precise`]), tighten each line's scaffold
    /// window ([`crate::scaffold::PRECISE_BEFORE`] /
    /// [`crate::scaffold::PRECISE_AFTER`]), add a soft first-word entry prior,
    /// skip `heard_less` rejection, and floor unsure opening words on the
    /// synced start.
    pub(crate) precise_scaffold: bool,
}

/// Which of the word starts a source supplied hold the path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Supplied {
    /// Their longest run in time order: a start out of order (copied, a
    /// clock reset, one far out) costs only its own place.
    LongestRun,
    /// All of them, where they are all in order; else none.
    AllInOrder,
}

/// Whose time the words heard unsurely are given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pace {
    /// The lead words' alone, on the voice's active singing: backing
    /// words, words not sung and words left out take none of it.
    Lead,
    /// Every word's, by its syllables, on the time between its neighbours.
    AllWords,
}

/// Which refrains another rendition gives the timing for are retimed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refrains {
    /// Only those whose words the path misplaced.
    Misplaced,
    /// Every one.
    All,
}

impl Policy {
    /// Every choice as this crate's current aligner makes it.
    pub const LATEST: Policy = Policy {
        supplied: Supplied::LongestRun,
        cadence: true,
        sections: true,
        pace: Pace::Lead,
        keep_runs: true,
        refrains: Refrains::Misplaced,
        precise_scaffold: true,
    };
}
