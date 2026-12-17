//! The queue's status, read off the disk apart from the GPU's workers:
//!
//! - [`StatusVerifier`] checks each queued song once a session, by each
//!   domain's own rule of done (the one its worker skips by: rhythm's
//!   [`crate::work::rhythm::stand`], lyrics' [`crate::work::lyrics::stand`],
//!   the story's [`crate::work::story::worker::stand::stand`], the look
//!   strengths' [`crate::work::look_strengths::stands`]), in three tiers;
//! - [`DisplayPayloadLoader`] loads the queue rows' pictures and tooltips;
//! - [`corrupt`] is the one way a reader removes a piece it found broken.

mod corrupt;
mod payloads;
mod verifier;

pub use corrupt::{corrupt, Broken};
pub use payloads::{DisplayPayload, DisplayPayloadAsk, DisplayPayloadLoader, Payload, Payloads};
pub use verifier::{StatusVerifier, VerifyConfig};

use std::path::PathBuf;

use crate::core::{Job, QueueFacts};
pub use crate::store::pieces::Domain;
use crate::store::pieces::PieceId;
use crate::store::song::SongKey;

impl Domain {
    /// Every domain, in the order they are checked (each after what it is
    /// made from).
    pub const ALL: [Domain; 4] = [Domain::Rhythm, Domain::Lyrics, Domain::Story, Domain::Looks];

    /// The queue's job it is (look strengths are no job of the queue's).
    pub fn job(self) -> Option<Job> {
        match self {
            Domain::Rhythm => Some(Job::Rhythm),
            Domain::Lyrics => Some(Job::Lyrics),
            Domain::Story => Some(Job::Story),
            Domain::Looks => None,
        }
    }

    /// The domain of the queue's job `job`.
    pub fn of_job(job: Job) -> Domain {
        match job {
            Job::Rhythm => Domain::Rhythm,
            Job::Lyrics => Domain::Lyrics,
            Job::Story => Domain::Story,
        }
    }

    /// The domain a song's piece `id` is of, as the registry says.
    pub fn of_piece(id: PieceId) -> Domain {
        crate::store::pieces::registry::piece(id).domain
    }

    /// The extras its check finds owed (made beside it, never waited on).
    pub fn extras(self) -> Extras {
        match self {
            Domain::Lyrics => Extras::of(&[
                Extra::Shine,
                Extra::VoiceEvidence,
                Extra::VocalTracks,
                Extra::AlignmentTakes,
            ]),
            Domain::Story => Extras::of(&[Extra::Moods, Extra::ScenePreview]),
            Domain::Rhythm | Domain::Looks => Extras::NONE,
        }
    }

    /// It, and what is made from it (look strengths from the beats).
    pub fn with_dependants(self) -> Domains {
        match self {
            Domain::Rhythm => Domains::of(Domain::Rhythm).with(Domains::of(Domain::Looks)),
            other => Domains::of(other),
        }
    }
}

/// A set of [`Domain`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Domains(u8);

impl Domains {
    /// None.
    pub const NONE: Domains = Domains(0);
    /// Every domain.
    pub const ALL: Domains = Domains(0b1111);

    /// `domain` alone.
    pub fn of(domain: Domain) -> Domains {
        Domains(1 << domain as u8)
    }

    /// Whether `domain` is in it.
    pub fn has(self, domain: Domain) -> bool {
        self.0 & Domains::of(domain).0 != 0
    }

    /// Whether it holds none.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// It and `other`.
    pub fn with(self, other: Domains) -> Domains {
        Domains(self.0 | other.0)
    }

    /// It less `other`.
    pub fn without(self, other: Domains) -> Domains {
        Domains(self.0 & !other.0)
    }
}

/// A piece made beside a domain's, never waited on: what a song may owe
/// once its domain is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extra {
    /// The original singer's shine yardstick (`SHINE`).
    Shine,
    /// The voice's evidence (`VOICE_EVIDENCE`).
    VoiceEvidence,
    /// The inspector's vocal tracks (`VOCAL_TRACKS`).
    VocalTracks,
    /// The comparison aligners' takes (`ALIGNMENT_TAKES`).
    AlignmentTakes,
    /// CLAP2-S moods (`MOODS`).
    Moods,
    /// The story's 3D preview picture (`SCENE_PREVIEW`).
    ScenePreview,
}

/// A set of [`Extra`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Extras(u8);

impl Extras {
    /// None.
    pub const NONE: Extras = Extras(0);

    /// `extras`.
    pub fn of(extras: &[Extra]) -> Extras {
        Extras(extras.iter().fold(0, |bits, e| bits | 1 << *e as u8))
    }

    /// Whether `extra` is in it.
    pub fn has(self, extra: Extra) -> bool {
        self.0 & Extras::of(&[extra]).0 != 0
    }

    /// Whether it holds none.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `extra` put in.
    pub fn insert(&mut self, extra: Extra) {
        *self = self.with(Extras::of(&[extra]));
    }

    /// It and `other`.
    pub fn with(self, other: Extras) -> Extras {
        Extras(self.0 | other.0)
    }

    /// It less `other`.
    pub fn without(self, other: Extras) -> Extras {
        Extras(self.0 & !other.0)
    }

    /// What it and `other` both hold.
    pub fn within(self, other: Extras) -> Extras {
        Extras(self.0 & other.0)
    }

    /// Whether it and `other` hold any one the same.
    pub fn overlaps(self, other: Extras) -> bool {
        !self.within(other).is_empty()
    }
}

/// One check asked of [`StatusVerifier`].
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyAsk {
    /// The song's file.
    pub path: PathBuf,
    /// Its generation as core asked it (`State::verify`): an answer of
    /// another is dropped.
    pub gen: u64,
    /// The domains to check.
    pub domains: Domains,
    /// Whether its fingerprint is looked at now (the songs about to play
    /// and the background pass), else once a run (the rows on screen).
    pub check_fingerprint: bool,
}

/// What [`StatusVerifier`] found of a song ([`crate::core::Action::SongVerified`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SongVerified {
    /// The generation asked for ([`VerifyAsk::gen`]).
    pub gen: u64,
    /// The domains asked for.
    pub domains: Domains,
    /// The song's file.
    pub path: PathBuf,
    /// Its key (none: not indexed, its fingerprint another, or not read
    /// now).
    pub key: Option<SongKey>,
    /// Each domain's check ([`Domain`] as index): done, or owed; none
    /// where it was not checked (not prepared now, or not read now:
    /// [`SongVerified::unread`]).
    pub done: [Option<bool>; 4],
    /// The domains asked for whose pieces could not be read now: neither
    /// done nor owed, left unknown (asked again later).
    pub unread: Domains,
    /// What it found, for the queue's icons (no outlines, pictures nor
    /// tooltips: [`DisplayPayloadLoader`]).
    pub facts: QueueFacts,
    /// How many pictures its story has, made.
    pub picture_count: u16,
    /// When a "nothing found" its lyrics settled on is to be asked again.
    pub expires_at: Option<u64>,
    /// Its file's name, where its story is named by it (no title tag).
    pub untagged_stem: Option<String>,
    /// The extras still owed.
    pub extras: Extras,
    /// Its file is another than its key was found for (core forgets what
    /// it knew of the path; the status cache keeps the old key's).
    pub fingerprint_changed: bool,
    /// What could not be read now (its file, or a piece): the check is
    /// taken for what it found, never cached.
    pub io_error: Option<String>,
}

impl SongVerified {
    /// The answer to `ask` for a song no songs' folder knows (nothing
    /// kept: every domain owed; its work reads it for its key).
    pub fn unindexed(ask: &VerifyAsk) -> SongVerified {
        SongVerified {
            gen: ask.gen,
            domains: ask.domains,
            path: ask.path.clone(),
            key: None,
            done: [None; 4],
            unread: Domains::NONE,
            facts: QueueFacts::default(),
            picture_count: 0,
            expires_at: None,
            untagged_stem: None,
            extras: Extras::NONE,
            fingerprint_changed: false,
            io_error: None,
        }
    }

    /// `domain`'s check: done, owed, or not checked (`None`).
    pub fn done(&self, domain: Domain) -> Option<bool> {
        self.done[domain as usize]
    }

    /// `domain` checked: done or owed.
    pub(crate) fn set(&mut self, domain: Domain, done: bool) {
        self.done[domain as usize] = Some(done);
    }

    /// `domain` not read now (`why`): left unknown.
    pub(crate) fn unread(&mut self, domain: Domain, why: &std::io::Error) {
        self.done[domain as usize] = None;
        self.unread = self.unread.with(Domains::of(domain));
        self.io_error.get_or_insert_with(|| why.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extras_are_a_set_and_each_domain_names_its_own() {
        let mut owed = Extras::NONE;
        assert!(owed.is_empty());
        owed.insert(Extra::Shine);
        owed.insert(Extra::Moods);
        assert!(owed.has(Extra::Shine) && !owed.has(Extra::VocalTracks));
        assert!(owed.overlaps(Domain::Lyrics.extras()));
        let left = owed.without(Extras::of(&[Extra::Shine]));
        assert!(!left.overlaps(Domain::Lyrics.extras()));
        assert!(left.overlaps(Domain::Story.extras()));
        assert_eq!(left.with(Extras::of(&[Extra::Shine])), owed);
        assert_eq!(
            owed.within(Domain::Story.extras()),
            Extras::of(&[Extra::Moods])
        );
    }

    #[test]
    fn each_piece_is_of_the_domain_the_registry_says() {
        use crate::store::pieces::registry::{LOUDNESS, MOODS, SHINE, STEM_OUTLINES};
        assert_eq!(Domain::of_piece(LOUDNESS), Domain::Rhythm);
        assert_eq!(Domain::of_piece(STEM_OUTLINES), Domain::Rhythm);
        assert_eq!(Domain::of_piece(SHINE), Domain::Lyrics);
        assert_eq!(Domain::of_piece(MOODS), Domain::Story);
    }
}
