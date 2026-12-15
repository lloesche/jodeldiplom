//! The record of a song's lyrics confirmed by hand: what its edits file
//! ([`crate::store::song::LYRIC_EDITS`]) holds from version 4 of
//! [`crate::store::cache::LYRIC_EDITS`] on, as JSON after the file's
//! header line.
//!
//! A record is the user's own, hand-labelled truth of when each word of a
//! song is sung: what Karaoke's Edit Mode saved, never timed again by an
//! aligner, and its last audit, the reference to measure aligners against
//! and to train them on. Its format is its own, apart from the lyrics as
//! the player holds them ([`jodel_lyrics::Lyrics`]): a field added to
//! those changes nothing here, and every field here is read back as
//! written. A change to what a record holds is a new version of the
//! schema.
//!
//! ```json
//! {
//!   "version": 4,
//!   "conventions": { "version": 1, "onset": "first_audible_sound",
//!     "time_zero": "first_sample_after_encoder_delay",
//!     "pitch": "midi_cents_a4_440_as_recorded" },
//!   "audio": { "key": "0123456789abcdef0123456789abcdef", "duration": 214.5,
//!     "stems": { "maker": "separator", "version": 1, "weights": "xxh3=…" } },
//!   "source": "lrclib",
//!   "lines": [
//!     { "break": false, "words": [
//!       { "text": "Hold", "start": 12.34, "end": 12.9, "backing": false,
//!         "not_sung": false, "pinned": true,
//!         "pitch": { "start": 6200.0, "end": 6500.0 }, "voice_db": null,
//!         "letters": [0.0, 0.12] } ] },
//!     { "break": true, "words": [] }
//!   ],
//!   "saved": { "at": 1765600000 },
//!   "audit": { "lines": [ … ], "at": { "at": 1765600000 },
//!     "conventions": 1, "untimed": 0 },
//!   "labels": [],
//!   "proposal": { "maker": "ctc:wav2vec2-base-960h@2", "version": 44,
//!     "words": [ { "text": "Hold", "start": 12.41, "end": 12.88, "word": 0 } ] },
//!   "player": "jodeldiplom 0.1.0"
//! }
//! ```
//!
//! - `version`: the record's format, [`VERSION`].
//! - `conventions`: how its times and pitches are meant ([`Conventions`],
//!   below), the version of them included.
//! - `audio`: what was heard. `key` is the song's key, the 128-bit xxh3 of
//!   the music file's bytes in 32 hex figures
//!   ([`crate::store::song::SongKey`], also its folder's name, which a
//!   record must match); `duration` its length in seconds as the file's
//!   header gives it (null: not known); `stems` the stems it was heard
//!   with, as their manifest names them (the separator's name and version,
//!   and its weights' fingerprint; null: none were made, or not known).
//! - `source`: where the text came from ([`jodel_lyrics::Source::name`]).
//! - `lines`: the lyrics as last saved, in the order sung. A line is a
//!   break in the singing (`break`, no words) or its `words`. A word:
//!   `text` as written (its punctuation and parentheses kept, no white
//!   space); `start` and `end` in seconds, both or neither, the end after
//!   the start (null: not timed: a backing word or one not sung may have
//!   none; a sung one only where the aligner found no singing for it and
//!   the user has not timed it yet); `backing` (in parentheses: a backing
//!   part); `not_sung` (marked by the user as not to be sung); `pinned`
//!   (its times set by hand: moved, made longer or shorter); `pitch` (set
//!   by hand at its start and its end; null: the melody's); `voice_db`
//!   (the voice's level over it set by hand, dB against the voice as
//!   recorded; null: the karaoke's); `letters` (for the display only, never
//!   confirmed: when each character is sung, seconds after `start`, as
//!   shown when saved; empty: spread evenly).
//! - `saved`: when the lines were last saved ([`When`]).
//! - `audit`: the last audit, kept apart from the lines a later save
//!   changes (only a new audit, or Revert, replaces it): its `lines`, every
//!   word heard and confirmed correct by the user; `at`, when; the version
//!   of the `conventions` it was made under (null: before they were written
//!   down: an older player's audit, taken over); `untimed`, how many of its
//!   sung words have no times (none but in such an audit). The song is
//!   audited while its lines are the audit's.
//! - `labels`: what else is heard, each a `kind` ([`LabelKind`], in snake
//!   case: `breath`, `backing_vocals`, …) from `start` to `end`, seconds;
//!   empty until labels are set by hand.
//! - `proposal`: the aligner's timing the user corrected, kept apart from
//!   the truth so the size of the corrections can be measured: its
//!   `maker` (null: not known, an older player kept only the version) and
//!   `version`, and its `words` in its own order, each `text`, `start` and
//!   `end` exactly as the aligner gave them (null: it left the word out),
//!   and `word`: the place of the word it timed among the words of the
//!   audit's lines (the record's lines where there is no audit), counted
//!   across the lines from 0, null where it timed none of them (paired by
//!   their texts in order). No words where its timing was not at hand.
//!   Null where no aligner timed what was corrected.
//! - `player`: the player that last wrote it.
//!
//! **Conventions** (version [`CONVENTIONS`]):
//! - `onset`: a word starts at its first audible sound: its first
//!   consonant where it begins with one (the `s` of "sing", the breath of
//!   an `h`), not the vowel its note sits on; it ends where its sound ends.
//! - `time_zero`: times are seconds from the music file's first sample as
//!   the player decodes it, at the file's own rate: after the encoder
//!   delay the file states is dropped (an MP3's LAME/Xing header, an Ogg
//!   stream's granule positions, an MP4's `iTunSMPB` tag or edit list:
//!   `jodel_playback`'s gapless decoding), the stems and every timing the
//!   player shows on the same clock.
//! - `pitch`: hundredths of a MIDI note, 100 × (69 + 12 log2(f / 440 Hz)):
//!   6900 is the A at 440 Hz, as the voice sings in the recording (in the
//!   song's own key, never moved by the player's key setting).
//!
//! The aligner's proposal is its own output, never brought to these
//! conventions.

use jodel_lyrics::{Detail, Hand, Lyrics, Maker, Origin, Source, Timing, WordEdit, GIVEN};
use serde::{Deserialize, Serialize};

/// The version of the record's format: [`crate::store::cache::LYRIC_EDITS`]'s.
pub const VERSION: u32 = crate::store::cache::LYRIC_EDITS.version;

/// A song's lyrics confirmed by hand, as kept (the module's docs say what
/// each field holds).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Record {
    /// The format's version: [`VERSION`].
    pub version: u32,
    /// How its times and pitches are meant.
    pub conventions: Conventions,
    /// What was heard.
    pub audio: Audio,
    /// Where the text came from.
    #[serde(with = "source_name")]
    pub source: Source,
    /// The lines as last saved, in the order sung.
    pub lines: Vec<Line>,
    /// When they were saved.
    pub saved: When,
    /// The last audit.
    pub audit: Option<Audit>,
    /// What else is heard, and when.
    pub labels: Vec<Label>,
    /// The aligner's timing the user corrected.
    pub proposal: Option<Proposal>,
    /// The player that last wrote it.
    pub player: String,
}

/// [`Source`] as a record names it ([`Source::name`]); one this player does
/// not name is no record.
mod source_name {
    use jodel_lyrics::Source;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(source: &Source, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&source.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Source, D::Error> {
        let name = String::deserialize(d)?;
        Source::parse(&name).ok_or_else(|| serde::de::Error::custom("a source not named"))
    }
}

/// How a record's times and pitches are meant (the module's docs): a
/// version of them, one of [`KNOWN`].
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conventions {
    /// Their version.
    pub version: u32,
    /// Where a word starts.
    pub onset: Onset,
    /// What time 0 is.
    pub time_zero: TimeZero,
    /// What a pitch is.
    pub pitch: PitchScale,
}

/// Where a word starts.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Onset {
    /// At its first audible sound (its first consonant), not the vowel.
    FirstAudibleSound,
}

/// What time 0 is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TimeZero {
    /// The music file's first sample after the encoder delay it states.
    FirstSampleAfterEncoderDelay,
}

/// What a pitch is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PitchScale {
    /// Hundredths of a MIDI note, 6900 the A at 440 Hz, as recorded.
    #[serde(rename = "midi_cents_a4_440_as_recorded")]
    MidiCentsA440AsRecorded,
}

/// Every version of the conventions a record may be written under, in
/// order, this player's last: a record under any of them is read (a later
/// version leaves the records of the earlier ones readable).
pub const KNOWN: [Conventions; 1] = [Conventions {
    version: 1,
    onset: Onset::FirstAudibleSound,
    time_zero: TimeZero::FirstSampleAfterEncoderDelay,
    pitch: PitchScale::MidiCentsA440AsRecorded,
}];

/// The version of the [`Conventions`] this player writes.
pub const CONVENTIONS: u32 = KNOWN[KNOWN.len() - 1].version;

impl Conventions {
    /// Those this player writes.
    pub fn current() -> Conventions {
        KNOWN[KNOWN.len() - 1]
    }
}
/// When something was done.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum When {
    /// At this time, seconds since 1970.
    At(u64),
    /// Not known: taken over from an older player's file, which kept no
    /// time; the player that wrote it.
    TakenOver {
        /// The player that wrote the file taken over.
        player: String,
    },
}

/// An audit: the lines the user heard and confirmed correct.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Audit {
    /// The lines, as confirmed.
    pub lines: Vec<Line>,
    /// When.
    pub at: When,
    /// The version of the [`Conventions`] it was made under; `None`: made
    /// before they were written down (taken over).
    pub conventions: Option<u32>,
    /// How many of its sung words have no times (none but in an audit
    /// taken over).
    pub untimed: usize,
}

impl Audit {
    /// An audit of `lines` made now (`at`) under this player's conventions.
    pub fn now(lines: Vec<Line>, at: u64) -> Audit {
        Audit {
            untimed: untimed(&lines),
            lines,
            at: When::At(at),
            conventions: Some(CONVENTIONS),
        }
    }
}

/// The recording a record was heard on.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Audio {
    /// The song's key: the xxh3-128 of its file's bytes, 32 hex figures.
    pub key: String,
    /// Its length in seconds, where known.
    pub duration: Option<f64>,
    /// The stems it was heard with, where known.
    pub stems: Option<Stems>,
}

/// The stems a record was heard with, as their manifest names them.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Stems {
    /// The separator's name.
    pub maker: String,
    /// Its version.
    pub version: u32,
    /// Its weights' fingerprint (`xxh3=…`, `sha256=…`), where named.
    pub weights: Option<String>,
}

/// A line: a break in the singing, or words.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Line {
    /// Whether it is a break in the singing.
    #[serde(rename = "break")]
    pub is_break: bool,
    /// Its words.
    pub words: Vec<Word>,
}

/// A word as the user confirmed it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Word {
    /// As written.
    pub text: String,
    /// When it starts, seconds.
    pub start: Option<f64>,
    /// When it ends.
    pub end: Option<f64>,
    /// Whether it is in parentheses (a backing part).
    pub backing: bool,
    /// Whether the user marked it as not to be sung.
    pub not_sung: bool,
    /// Whether its times were set by hand.
    pub pinned: bool,
    /// Its pitch set by hand.
    pub pitch: Option<Pitch>,
    /// The voice's level over it set by hand, dB.
    pub voice_db: Option<f32>,
    /// For the display: when each character is sung, seconds after its
    /// start.
    pub letters: Vec<f32>,
}

impl Word {
    /// Whether it is sung and has no times.
    fn lacks_times(&self) -> bool {
        self.start.is_none() && !self.not_sung && !self.backing
    }
}

/// A pitch set by hand: at a word's start and its end (the module's docs).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Pitch {
    /// At its start.
    pub start: f64,
    /// At its end.
    pub end: f64,
}

/// What else is heard over a stretch of a song.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Label {
    /// What.
    pub kind: LabelKind,
    /// From when, seconds.
    pub start: f64,
    /// Until when.
    pub end: f64,
}

/// The kinds of [`Label`].
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LabelKind {
    /// A breath.
    Breath,
    /// Backing vocals.
    BackingVocals,
    /// Singing the lyrics do not have.
    ExtraSinging,
    /// Singing without words (an "ooh", a melisma on a vowel).
    Vocalise,
    /// Speech rather than singing.
    Spoken,
    /// A shout or a laugh.
    ShoutOrLaugh,
    /// Two lead voices at once.
    TwoLeadVoices,
    /// A voice under a heavy effect.
    HeavyEffect,
    /// Not clear what is sung.
    Unclear,
    /// An instrument that sounds like a voice.
    VoiceLikeInstrument,
}

impl LabelKind {
    /// Every kind, in the order Inspect's palette and its number keys
    /// offer them (`1` the first, `0` the tenth).
    pub const ALL: [LabelKind; 10] = [
        LabelKind::Breath,
        LabelKind::BackingVocals,
        LabelKind::ExtraSinging,
        LabelKind::Vocalise,
        LabelKind::Spoken,
        LabelKind::ShoutOrLaugh,
        LabelKind::TwoLeadVoices,
        LabelKind::HeavyEffect,
        LabelKind::Unclear,
        LabelKind::VoiceLikeInstrument,
    ];
}

/// The aligner's timing the user corrected.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Proposal {
    /// Its name; `None`: not known.
    pub maker: Option<String>,
    /// Its version.
    pub version: u32,
    /// Its words as it timed them, in its order; none where not at hand.
    pub words: Vec<Proposed>,
}

/// A word as the aligner timed it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Proposed {
    /// As written.
    pub text: String,
    /// When it starts, as the aligner gave it; `None`: left out.
    pub start: Option<f64>,
    /// When it ends.
    pub end: Option<f64>,
    /// The place of the word it timed among the record's words (the
    /// audit's, else the lines'), where it timed one of them.
    pub word: Option<usize>,
}

impl Proposal {
    /// The aligner, where its name is known.
    pub fn maker(&self) -> Option<Maker> {
        let name = self.maker.clone()?;
        Some(Maker::new(name, self.version))
    }

    /// Whether it is `maker`'s: the same version, and the same name where
    /// it knows its name.
    pub fn is_of(&self, maker: &Maker) -> bool {
        self.version == maker.version && self.maker.as_ref().is_none_or(|n| *n == maker.name)
    }
}

impl Record {
    /// Saved or audited: audited while its lines are its audit's.
    pub fn status(&self) -> Hand {
        match &self.audit {
            Some(audit) if audit.lines == self.lines => Hand::Audited,
            _ => Hand::Saved,
        }
    }

    /// Its lines as the player holds them: their words, times, marks and
    /// letters, confirmed by hand as its status says, correcting the
    /// proposal's aligner where its name is known.
    pub fn lyrics(&self) -> Lyrics {
        let origin = Origin::Hand {
            status: self.status(),
            corrected: self.proposal.as_ref().and_then(Proposal::maker),
            audit_kept: self.audit.is_some(),
        };
        shown(&self.lines, self.source.clone(), origin)
    }

    /// Its audit's lines as the player holds them, audited, where it has an
    /// audit: the truth of the dataset.
    pub fn audit_lyrics(&self) -> Option<Lyrics> {
        let audit = self.audit.as_ref()?;
        let origin = Origin::Hand {
            status: Hand::Audited,
            corrected: self.proposal.as_ref().and_then(Proposal::maker),
            audit_kept: true,
        };
        Some(shown(&audit.lines, self.source.clone(), origin))
    }

    /// The words the proposal is paired with: its audit's, else its lines'.
    pub fn truth(&self) -> &[Line] {
        self.audit.as_ref().map_or(&self.lines, |a| &a.lines)
    }

    /// Whether the record's lines are audited.
    pub fn is_audited(&self) -> bool {
        self.status() == Hand::Audited
    }

    /// Whether it holds what a record of the song `key` may ([`Record::valid_under`]
    /// the conventions this player knows: [`KNOWN`]).
    pub fn valid(&self, key: &str) -> bool {
        self.valid_under(key, &KNOWN)
    }

    /// Whether it holds what a record of the song `key` may, the versions
    /// of the conventions `known` (in order) being those there are: this
    /// version, conventions known, that song; words of text without white space,
    /// times both or neither, finite, the end after the start, a word
    /// pinned or with letters only where timed, finite pitches, levels,
    /// letters and labels; an audit made under the conventions only when
    /// it has a time, conventions known and every sung word timed, one taken over only
    /// without either, its count of untimed words right; a proposal's
    /// words timed so, each paired with a word there is.
    pub fn valid_under(&self, key: &str, known: &[Conventions]) -> bool {
        let span = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => a.is_finite() && b.is_finite() && a < b,
            (a, b) => a.is_none() && b.is_none(),
        };
        let text = |t: &str| !t.is_empty() && !t.contains(char::is_whitespace);
        let word = |w: &Word| {
            text(&w.text)
                && span(w.start, w.end)
                && (!w.pinned || w.start.is_some())
                && (w.letters.is_empty() || w.start.is_some())
                && w.letters.iter().all(|t| t.is_finite())
                && w.voice_db.is_none_or(f32::is_finite)
                && (w.pitch).is_none_or(|p| p.start.is_finite() && p.end.is_finite())
        };
        let words = |lines: &[Line]| lines.iter().flat_map(|l| &l.words).all(word);
        let audit = self.audit.as_ref().is_none_or(|a| {
            let made = match (&a.at, a.conventions) {
                (When::At(_), Some(c)) => known.iter().any(|k| k.version == c) && a.untimed == 0,
                (When::TakenOver { .. }, None) => true,
                _ => false,
            };
            made && words(&a.lines) && a.untimed == untimed(&a.lines)
        });
        let count = self.truth().iter().map(|l| l.words.len()).sum::<usize>();
        let proposed = |p: &Proposed| {
            text(&p.text) && times_given(p.start, p.end) && p.word.is_none_or(|k| k < count)
        };
        let proposal = (self.proposal.iter()).flat_map(|p| &p.words).all(proposed);
        let label = |l: &Label| l.start.is_finite() && l.end.is_finite() && l.start <= l.end;
        self.version == VERSION
            && known.contains(&self.conventions)
            && self.audio.key == key
            && words(&self.lines)
            && audit
            && self.labels.iter().all(label)
            && proposal
    }
}

/// Whether an aligner's start and end are as a record keeps them: both or
/// neither, finite (as it gave them: of any length).
fn times_given(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.is_finite() && b.is_finite(),
        (a, b) => a.is_none() && b.is_none(),
    }
}

/// How many sung words of `lines` have no times.
fn untimed(lines: &[Line]) -> usize {
    (lines.iter().flat_map(|l| &l.words))
        .filter(|w| w.lacks_times())
        .count()
}

/// The lines of `lyrics` as a record keeps them: as the user confirms them
/// ([`Lyrics::confirmed`]), nothing the aligner noted besides (where the
/// path put a word, how sure it was, what a recogniser heard).
pub fn lines_of(lyrics: &Lyrics) -> Vec<Line> {
    let word = |w: jodel_lyrics::Confirmed| Word {
        text: w.text,
        start: w.span.map(|s| s.0),
        end: w.span.map(|s| s.1),
        backing: w.backing,
        not_sung: w.not_sung,
        pinned: w.pinned,
        pitch: w.pitch.map(|(start, end)| Pitch { start, end }),
        voice_db: w.voice_db,
        letters: w.letters,
    };
    (lyrics.confirmed().into_iter())
        .map(|l| Line {
            is_break: l.is_break,
            words: l.words.into_iter().map(word).collect(),
        })
        .collect()
}

/// `lines` (a record's) as the player holds them, from `source`, timed as
/// `origin` says: each timed word given ([`GIVEN`]), each untimed one
/// that is sung left out ([`jodel_lyrics::Word::omitted`]: the aligner
/// found no singing for it).
fn shown(lines: &[Line], source: Source, origin: Origin) -> Lyrics {
    let word = |w: &Word| {
        let mut out = jodel_lyrics::Word::new(w.text.clone());
        out.backing = w.backing;
        out.edit = WordEdit {
            pin: None,
            not_sung: w.not_sung,
            voice_db: w.voice_db,
            pitch: w.pitch.map(|p| (p.start, p.end)),
        };
        match w.start.zip(w.end) {
            Some((a, b)) => {
                (out.start, out.end, out.confidence) = (Some(a), Some(b), GIVEN);
                out.letters = w.letters.clone();
                out.edit.pin = w.pinned.then_some((a, b));
            }
            None => out.omitted = w.lacks_times(),
        }
        out
    };
    let lines = (lines.iter())
        .map(|l| {
            let words: Vec<_> = l.words.iter().map(word).collect();
            jodel_lyrics::Line {
                backing: !words.is_empty() && words.iter().all(|w| w.backing),
                words,
                is_break: l.is_break,
                ..jodel_lyrics::Line::default()
            }
        })
        .collect();
    Lyrics {
        lines,
        source,
        timing: Timing {
            detail: Detail::Words,
            origin,
            fit: None,
        },
    }
}

/// The words of an aligner's timing `take`, exactly as it gave them (a
/// word it left out with no times; a time that is no number, which no file
/// holds, none), paired with none yet ([`pair`]).
pub fn proposed(take: &Lyrics) -> Vec<Proposed> {
    (take.words())
        .map(|(_, w)| {
            let span =
                (w.start.zip(w.end)).filter(|(a, b)| !w.omitted && a.is_finite() && b.is_finite());
            Proposed {
                text: w.text.clone(),
                start: span.map(|s| s.0),
                end: span.map(|s| s.1),
                word: None,
            }
        })
        .collect()
}

/// Each of a proposal's `words` paired with the word of `truth` it timed:
/// the longest run of the same texts in the same order the two share.
pub fn pair(words: &mut [Proposed], truth: &[Line]) {
    let ours: Vec<&str> = (truth.iter().flat_map(|l| &l.words))
        .map(|w| w.text.as_str())
        .collect();
    let theirs: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    let pairs = paired(&ours, &theirs);
    for (w, word) in words.iter_mut().zip(pairs) {
        w.word = word;
    }
}
/// For each of `theirs`, the place among `ours` of the same text it pairs
/// with in the longest common run of the two, in order.
fn paired(ours: &[&str], theirs: &[&str]) -> Vec<Option<usize>> {
    let (n, m) = (ours.len(), theirs.len());
    let at = |i: usize, j: usize| i * (m + 1) + j;
    let mut longest = vec![0u32; (n + 1) * (m + 1)];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            longest[at(i, j)] = if ours[i] == theirs[j] {
                longest[at(i + 1, j + 1)] + 1
            } else {
                longest[at(i + 1, j)].max(longest[at(i, j + 1)])
            };
        }
    }
    let (mut out, mut i, mut j) = (vec![None; m], 0, 0);
    while i < n && j < m {
        if ours[i] == theirs[j] {
            out[j] = Some(i);
            (i, j) = (i + 1, j + 1);
        } else if longest[at(i + 1, j)] >= longest[at(i, j + 1)] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}
