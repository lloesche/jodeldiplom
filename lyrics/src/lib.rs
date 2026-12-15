//! `jodel-lyrics`: the lyrics of a song for karaoke, and when each word is
//! sung.
//!
//! # What is here
//!
//! - The model: [`Lyrics`] is [`Line`]s of [`Word`]s, each word with an
//!   optional start and end and a confidence, with a record of where the
//!   text came from ([`Source`]) and who timed it ([`Timing`]).
//! - [`edit`]: what was set on a word by hand ([`WordEdit`]: its times,
//!   not to be sung, the voice's level over it), and a song's edits as
//!   kept and put back on its timing.
//! - [`lrc`]: plain text, LRC (line times) and Enhanced LRC (word times)
//!   in, Enhanced LRC out. Section tags (`[Chorus]`, `Verse 2:`) are
//!   dropped; breaks (`♪`, `[Instrumental]`, an empty timed line) are
//!   kept as one mark, written `♪`; words in parentheses are kept as
//!   backing words, which the singer may leave out.
//! - [`tokens`]: the words as a speech model's letters (upper case, no
//!   diacritics, words joined by `|`), in the vocabulary of
//!   `facebook/wav2vec2-base-960h`.
//! - [`ctc`]: forced alignment of those letters to a model's per-frame
//!   log-probabilities (a Viterbi path with blanks), with skippable
//!   backing words and what else is known of the voice as costs.
//! - [`notes`]: the words as the path put them settled on the voice's
//!   level and pitch: a held vowel given to a word, a line's last word held
//!   until its voice ends, no word run on past a dip, the words heard
//!   unsurely put on the notes between their neighbours.
//! - [`scaffold`]: a synced text's line times (LRCLIB's) laid on the text
//!   timed, checked against the song aligned without them, and, where they
//!   fit, the lines' words held near them; a line put in where a recogniser
//!   heard it held there, and the lines beside a stretch of words missing
//!   held off it.
//! - [`aligner`]: what times a text on a recording of its voice
//!   ([`aligner::Aligner`], on the evidence kept of it:
//!   [`aligner::Recording`]), and the versions of it this crate has: all
//!   put together on a speech model's emissions ([`speech::Acoustic`])
//!   and the voice's singing ([`singing`]), each version's choices a
//!   [`policy::Policy`].
//! - [`prepare`]: the text to time: the one found when it fits the
//!   recording, else another that does, with the repeats the recogniser
//!   heard put in where it heard them, and the stretches it heard that no
//!   line has marked as words missing ([`repeats`], on what it heard word
//!   by word: [`heard`]).
//! - [`spread`]: timing without a model: a synced text's line times split
//!   across its words by syllables, plain text spread over where the voice
//!   is heard; and the filling-in of words whose times were not trusted.
//! - [`sources`]: the text from a file's tags or a `.lrc` file beside it;
//!   [`lrclib`]: the LRCLIB web service's addresses and answers (the
//!   request itself is the caller's; the answers read with
//!   `jodel_tensors::json`).
//! - [`words`]: words as they are compared, the lyrics' and a
//!   recogniser's, and the words two texts have in common, in order.
//! - [`fit`]: whether a text fits a recording, its words against what the
//!   recogniser ([`asr`]) heard.
//! - [`speech`]: the speech model on the CPU, `wav2vec2-base-960h` from
//!   its `model.safetensors`, giving the CTC emissions [`ctc`] aligns.
//!   It matches PyTorch's logits to about 1e-4 of their range; the GPU's
//!   version (`jodel_gpu::GpuSpeech`) matches it as closely, 25 times as fast.
//! - [`asr`]: a speech recogniser on the CPU, Qwen3-ASR (the player's
//!   1.7B; the 0.6B reads the same way, every size from its `config.json`)
//!   from its checkpoint: what is sung, as text. It gets a quarter to a
//!   third of a song's words wrong, so it does not replace fetched lyrics,
//!   but it tells whether they fit the recording and where their lines
//!   are. It matched the official 0.6B's logits to about 1e-5 and wrote
//!   the same tokens. [`asr::quant`] is its quantised weights' format (4,
//!   5, 6 or 8 bits, a matrix each as the packer chose), which the GPU's
//!   version (`jodel_gpu::GpuAsr`) runs on, 20 times as fast.
//!
//! [`LyricsSource`] (text for a track) leaves room for other sources.
//! Every result says which source and which aligner, at which version,
//! made it, so a better one can time a song again.
//!
//! It depends only on `durable` (its file writes) and `jodel-tensors` (the
//! models' checkpoints).

#![warn(missing_docs)]

use std::ops::{Index, IndexMut};
use std::path::PathBuf;

pub use edit::{Confirmed, ConfirmedLine, WordEdit};

pub mod aligner;
pub mod anchors;
pub mod asr;
pub mod boundaries;
pub mod ctc;
mod decoder;
pub mod edit;
pub mod fit;
pub mod glimpses;
pub mod heard;
pub mod lines;
pub mod lrc;
pub mod lrclib;
mod nn;
pub mod notes;
mod phrases;
pub mod policy;
pub mod prepare;
pub mod repeats;
pub mod scaffold;
pub mod singing;
pub mod sources;
pub mod speech;
pub mod spread;
pub mod tokens;
pub mod words;

/// The version of the timing in this crate. A result made by an older one
/// can be timed again. 2: the letters' times are kept ([`Word::letters`]).
/// 3: a word's letters are kept from bridging a pause in the voice
/// ([`ctc::CtcSettings::inside_word`]). 4: the words pinned where a
/// recogniser heard them, the opening pulled together
/// ([`ctc::CtcSettings::window_penalty`], [`ctc::CtcSettings::opening_pull`]).
/// 5: the repeats a recogniser heard and the text leaves out put in
/// ([`repeats`]). 6: the recogniser's glimpses: a line's start where they
/// heard it, no line spread over a stretch where they heard no words
/// ([`glimpses`]); a line's first words heard weakly at a sung pace
/// before the first heard surely ([`spread::interpolate`]). 7: the lines held
/// near their source's synced times where those fit the recording
/// ([`scaffold`]). 8: a file's synced lyrics tag kept as the scaffold of
/// its plain one ([`sources::found_from`]); a text fits on one scale
/// ([`fit::fits`]). 9: a word's end the path held on into a pause of the
/// voice, past a plausible length, cut back. 10: the words settled on the
/// voice's notes ([`notes`]): a dip ends a word, the singing between two
/// words given to one, a line's last word held until its voice ends, the
/// words heard unsurely put on the notes between their neighbours; and the
/// repeats put in where a recogniser heard them, held there, a stretch
/// heard that no line has marked as words missing ([`repeats`],
/// [`Line::heard`]). 11: a repeat's lines misheard between two of it heard
/// put in between those ([`repeats`]). 12: words matched by their sound
/// too ([`words::alike`]), each pinned within the glimpse that heard it
/// ([`anchors`]). 13: withdrawn ASR cost experiment.
/// 14: recover a sung onset left behind when an unsure
/// line ending is moved back across a pause ([`notes`]).
/// 15: confidence from emitted letters and shared interpolation bounds.
/// 16: allow sustained pitch to support a weak spelling.
/// 17: source word hints, local line offsets and acoustic provenance.
/// 18: adaptive vocal evidence and optional unsupported lead words.
/// 19: joint syllable durations and repeated contour priors.
/// 20: reserve space for short syllables on shared notes.
/// 21: Marginalise local pronunciation paths and preserve skipped lead words.
/// 22: Preserve supported attacks and localise multilingual phrases.
/// 23: Compare fragments and transfer consistent chorus boundaries.
/// 24: Allow a following word to reclaim an isolated shared onset.
/// 25: Use agreeing repeated lines and the returning voice to place a break.
/// 26: Recognise longer written variants of repeated hooks.
/// 27: Keep adjacent recognised repeats with local acoustic support.
/// 28: Reserve supported intervals before clipping adjacent lead words.
/// 29: Keep ordered Enhanced LRC hints across damaged timestamps.
/// 30: Use repeated vocable priors only for misplaced phrases.
/// 31: Share colliding weak leads on the active singing clock.
/// 32: Exclude backing from lead note budgets and handle sparse activity as a whole run.
/// 33: Choose compatible lead intervals and omissions jointly across the recording.
/// 34: Use one singing analysis for the token path, pauses, phrases and durations.
/// 35: Allow neighbouring evidence to bound a sustain across skipped words.
/// 36: Use ordered transcript sections as soft constraints.
/// 37: Match adjacent words to reduce ambiguity from isolated ad libs.
/// 38: Let neighbouring partial matches support a section.
/// 39: Recover compressed consecutive repeats using the stronger performance.
/// 40: Give a resolved section the usual transcript window weight.
/// 41: Bound section matches and cadence transfer by supported edges.
/// 42: Require a single optimal transcript path to support both edges.
/// 43: Validate source timing independently of coarse transcript sections.
/// 44: Preserve coherent short word runs displaced by interpolation.
pub const VERSION: u32 = 44;

/// The rate the aligners take the voice at, in Hz.
pub const VOCALS_RATE: u32 = 16_000;

/// Words with at least this confidence keep their own times; others are
/// timed between their neighbours, and shown at the line's pace.
pub const CONFIDENT: f32 = 0.4;

/// A word's confidence when its times were given by the source (an
/// Enhanced LRC file): full.
pub const GIVEN: f32 = 1.0;

/// The step a word's times set by hand are kept to, in seconds (a
/// microsecond: six decimals, as they are written).
pub const PIN_STEP: f64 = 1e-6;

/// One word of a line, as written (punctuation included).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// When the source (an Enhanced LRC file) has it start, in seconds: a
    /// hint the aligner follows where the recording agrees, never a time
    /// of the word's own (nor a time set by hand).
    pub source_start: Option<f64>,
    /// Where the path put it ([`ctc`]), before it was settled on the
    /// voice's notes and among its neighbours: its start and end; `None`
    /// where the path did not have it.
    pub raw: Option<(f64, f64)>,
    /// Whether the aligner left it out: a word of the lead's it found no
    /// singing for, which then has no times.
    pub omitted: bool,
    /// The word as written, with its punctuation and parentheses.
    pub text: String,
    /// When it starts, in seconds from the start of the track.
    pub start: Option<f64>,
    /// When it ends.
    pub end: Option<f64>,
    /// How sure its times are, 0 to 1: [`GIVEN`] for times from the
    /// source, the mean peak letter posterior for aligned words, 0 for times
    /// spread or filled in between neighbours.
    pub confidence: f32,
    /// Whether it is inside parentheses: a backing part, which the voice
    /// may not carry.
    pub backing: bool,
    /// When each character of `text` is sung, in seconds after `start`, as
    /// the aligner heard its letters (one a character; one not sung, such
    /// as punctuation, at the letter's before it); empty when not known
    /// (the word's times given or spread rather than heard).
    pub letters: Vec<f32>,
    /// What was set on it by hand ([`edit`]): its times, whether it is
    /// sung, the voice's level over it.
    pub edit: WordEdit,
}

impl Word {
    /// An untimed word.
    pub fn new(text: impl Into<String>) -> Word {
        Word {
            text: text.into(),
            source_start: None,
            raw: None,
            omitted: false,
            start: None,
            end: None,
            confidence: 0.0,
            backing: false,
            letters: Vec::new(),
            edit: WordEdit::default(),
        }
    }

    /// Whether the lead sings it: not a backing word, not set by hand as
    /// not sung, and not left out by the aligner (which found no singing
    /// for it).
    pub fn is_sung_lead(&self) -> bool {
        !self.backing && !self.edit.not_sung && !self.omitted
    }

    /// Its times dropped: its start, end, confidence and letters. What was
    /// set by hand stays ([`Word::edit`], a pin included): it is the user's,
    /// not the timing's, and a timing gives a pinned word its times back
    /// from it ([`Word::keep_pin`]).
    pub fn clear_times(&mut self) {
        self.start = None;
        self.end = None;
        self.confidence = 0.0;
        self.raw = None;
        self.omitted = false;
        self.letters.clear();
    }

    /// Its text made `text`; its letters' times dropped when that is
    /// another text.
    pub fn retext(&mut self, text: String) {
        if self.text != text {
            self.text = text;
            self.source_start = None;
            self.raw = None;
            self.omitted = false;
            self.letters.clear();
        }
    }

    /// Its letters kept within its length.
    pub fn clip_letters(&mut self) {
        let most = self
            .start
            .zip(self.end)
            .map_or(0.0, |(s, e)| (e - s).max(0.0)) as f32;
        for t in &mut self.letters {
            *t = t.min(most);
        }
    }

    /// Its times set by hand to `a` to `b` seconds ([`WordEdit::pin`]),
    /// each to the microsecond ([`PIN_STEP`]: as a player keeps them in a
    /// file, so a pin read back is the one set), and its times so
    /// ([`Word::keep_pin`]).
    pub fn pin_to(&mut self, a: f64, b: f64) {
        // Divided, not multiplied by the step: the nearest float to the
        // six-decimal number, as it is read back.
        let step = |t: f64| (t * 1e6).round() / 1e6;
        self.omitted = false;
        self.edit.pin = Some((step(a), step(b)));
        self.keep_pin();
    }

    /// Where its times were set by hand ([`WordEdit::pin`]): its times
    /// those, given ([`GIVEN`]); a reversed, empty or non-finite pin clears
    /// its times instead. Whether valid pinned times were applied.
    pub fn keep_pin(&mut self) -> bool {
        let Some((a, b)) = self.edit.pin else {
            return false;
        };
        if !(a.is_finite() && b.is_finite() && b > a) {
            self.start = None;
            self.end = None;
            self.confidence = 0.0;
            return false;
        }
        self.omitted = false;
        (self.start, self.end, self.confidence) = (Some(a), Some(b), GIVEN);
        true
    }

    /// When character `i` of the word is sung (seconds into the track):
    /// its letter's time, else spread evenly over the word; `None` for an
    /// untimed word.
    pub fn letter_at(&self, i: usize) -> Option<f64> {
        let (start, end) = (self.start?, self.end?);
        match self.letters.get(i) {
            Some(&offset) => Some(start + f64::from(offset)),
            None => {
                let n = self.text.chars().count().max(1);
                Some(start + (end - start) * i as f64 / n as f64)
            }
        }
    }

    /// Whether it has both times.
    pub fn is_timed(&self) -> bool {
        self.start.is_some() && self.end.is_some()
    }
}

/// Where a word is in the lyrics: its line, and its place in the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordAt {
    /// The line.
    pub line: usize,
    /// The word in it.
    pub word: usize,
}

/// One line of the lyrics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line {
    /// Its words; none for a break.
    pub words: Vec<Word>,
    /// When the line starts, as an LRC file gives it.
    pub time: Option<f64>,
    /// When the line is sung as the text's source synced it (LRCLIB's
    /// synced lyrics, an LRC file): kept with a found text as a scaffold
    /// for the aligner, which holds the line's words near it only where it
    /// fits the recording ([`scaffold`]). Never shown, and a line's time
    /// only when there is no model to time it ([`spread::fallback`]).
    pub synced: Option<Synced>,
    /// Whether the whole line is in parentheses.
    pub backing: bool,
    /// Whether it marks a break in the singing rather than being sung: an
    /// empty timed line, a note (`♪`), `[Instrumental]`, `(Guitar solo)`
    /// and the like, all read as one, written as [`BREAK`].
    pub is_break: bool,
    /// Whether a stanza starts with it: its text had a blank line before
    /// it (LRCLIB's texts part their verses so), the first line never.
    /// Kept and written back (a blank line before it, never before the
    /// first line written); nothing else reads it yet. A line repeated by
    /// several time tags carries it at each time; a block of lines
    /// repeated where the text left it out (`repeats`) copies its lines'
    /// flags, its first line's among them; the edits drop it
    /// ([`Lyrics::edits`] keeps none, so lyrics edited by hand have no
    /// stanzas).
    pub stanza: bool,
    /// Where a recogniser heard what this line stands for, when it is not
    /// one of the text's own lines but made from what was heard
    /// ([`repeats`]): with words, a line of the text put in again where it
    /// was heard sung (a repeat the text leaves out), held near there by
    /// the aligner; without words, a stretch where words were heard that
    /// no line of the text has ([`Line::missing`]: words missing here, what
    /// was heard kept only as a hint for whoever types the real words).
    /// `None` for the text's own lines. Kept in the timed lyrics, read back
    /// as written; the edits drop it ([`Lyrics::edits`]).
    pub heard: Option<Heard>,
}

/// What a recogniser heard where a line was made from it ([`Line::heard`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Heard {
    /// From when, in seconds from the start of the track.
    pub start: f64,
    /// Until when.
    pub end: f64,
    /// What it heard there, its words as compared ([`words::words`]): a
    /// hint, never lyrics.
    pub text: String,
}

/// How a break in the singing is written, and shown.
pub const BREAK: &str = "♪";

/// When a line is sung as its text's source synced it ([`Line::synced`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Synced {
    /// Its time, in seconds from the start of the track.
    pub start: f64,
    /// The source's next time after it (the next line's, or a break's):
    /// by then the line is over. `None` for the last.
    pub end: Option<f64>,
}

impl Line {
    /// A line of `words` (as written, split at white space), marking the
    /// words in parentheses as backing.
    pub fn from_text(text: &str) -> Line {
        let mut line = Line {
            words: text.split_whitespace().map(Word::new).collect(),
            ..Line::default()
        };
        line.mark_backing();
        line
    }

    /// Marks the words inside parentheses, and the line when they are all
    /// of it. A parenthesis opens only at the start of a word, so `word(s)`
    /// stays a sung word.
    pub fn mark_backing(&mut self) {
        let mut depth = 0usize;
        for word in &mut self.words {
            let opens = word
                .text
                .trim_start_matches(['"', '\'', '“', '‘'])
                .starts_with('(');
            word.backing = depth > 0 || opens;
            for c in word.text.chars() {
                match c {
                    '(' if opens || depth > 0 => depth += 1,
                    ')' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
        self.backing = !self.words.is_empty() && self.words.iter().all(|w| w.backing);
    }

    /// The words joined by spaces.
    pub fn text(&self) -> String {
        let words: Vec<&str> = self.words.iter().map(|w| w.text.as_str()).collect();
        words.join(" ")
    }

    /// When it starts: its time, else its first timed word's start.
    pub fn start(&self) -> Option<f64> {
        self.time
            .or_else(|| self.words.iter().find_map(|w| w.start))
    }

    /// Whether it is a line of the text put in where a recogniser heard it
    /// sung ([`Line::heard`]).
    pub fn is_put_in(&self) -> bool {
        self.heard.is_some() && !self.words.is_empty()
    }

    /// Where words were heard that no line of the text has, when it marks
    /// such a stretch rather than being sung ([`Line::heard`]).
    pub fn missing(&self) -> Option<&Heard> {
        self.heard.as_ref().filter(|_| self.words.is_empty())
    }

    /// A mark of a stretch where words were `heard` that no line has.
    pub fn missing_words(heard: Heard) -> Line {
        Line {
            heard: Some(heard),
            ..Line::default()
        }
    }
}

/// Where a text came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A lyrics tag in the file.
    Tag,
    /// A `.lrc` file beside it.
    Sidecar,
    /// The LRCLIB web service.
    Lrclib,
    /// Heard from the voice by a speech model.
    Transcribed(Maker),
    /// Not known (a text given by hand).
    Unknown,
}

impl Source {
    /// Its name in a file's header: `tag`, `sidecar`, `lrclib`,
    /// `transcribed <name> <version>` or `unknown`.
    pub fn name(&self) -> String {
        match self {
            Source::Tag => "tag".into(),
            Source::Sidecar => "sidecar".into(),
            Source::Lrclib => "lrclib".into(),
            Source::Transcribed(m) => format!("transcribed {}", m.to_text()),
            Source::Unknown => "unknown".into(),
        }
    }

    /// The source a [`Source::name`] names.
    pub fn parse(text: &str) -> Option<Source> {
        let text = text.trim();
        Some(match text {
            "tag" => Source::Tag,
            "sidecar" => Source::Sidecar,
            "lrclib" => Source::Lrclib,
            "unknown" => Source::Unknown,
            _ => Source::Transcribed(Maker::parse(text.strip_prefix("transcribed ")?)?),
        })
    }
}

/// What made a result, and at which version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maker {
    /// Its name, without spaces (`ctc:wav2vec2-base-960h`, `syllables`).
    pub name: String,
    /// Its version: a higher one may do better.
    pub version: u32,
}

impl Maker {
    /// A maker.
    pub fn new(name: impl Into<String>, version: u32) -> Maker {
        Maker {
            name: name.into(),
            version,
        }
    }

    /// `name version`.
    pub fn to_text(&self) -> String {
        format!("{} {}", self.name, self.version)
    }

    /// The maker in a [`Maker::to_text`].
    pub fn parse(text: &str) -> Option<Maker> {
        let (name, version) = text.trim().rsplit_once(' ')?;
        Some(Maker::new(name.trim(), version.parse().ok()?))
    }
}

/// How much of a text is timed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    /// Not at all.
    #[default]
    None,
    /// Lines only.
    Lines,
    /// Words.
    Words,
}

/// How a timing was confirmed by hand ([`Origin::Hand`]): the user's own,
/// which no aligner times again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hand {
    /// Saved: the user's work, kept as it is shown, not yet audited.
    Saved,
    /// Audited: every word heard and confirmed correct by the user.
    Audited,
}

/// Where a text's times come from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Origin {
    /// They came with the text (or it has none).
    #[default]
    Source,
    /// An aligner made them.
    Aligner(Maker),
    /// The user confirmed them by hand, as `status` says, correcting the
    /// timing of the aligner `corrected` where it is known.
    Hand {
        /// Saved or audited.
        status: Hand,
        /// The aligner whose timing was corrected.
        corrected: Option<Maker>,
        /// Whether an audit is kept with them: of these words when they are
        /// audited, else of the words as they were before a later save.
        audit_kept: bool,
    },
}

impl Origin {
    /// The aligner that made the times, where one did (never a timing
    /// confirmed by hand).
    pub fn aligner(&self) -> Option<&Maker> {
        match self {
            Origin::Aligner(m) => Some(m),
            _ => None,
        }
    }

    /// These times confirmed by hand as `status`: correcting the aligner
    /// that made them (or the one they corrected), an audit kept where one
    /// was or this is one.
    pub fn confirmed(&self, status: Hand) -> Origin {
        let (corrected, kept) = match self {
            Origin::Aligner(m) => (Some(m.clone()), false),
            Origin::Hand {
                corrected,
                audit_kept,
                ..
            } => (corrected.clone(), *audit_kept),
            Origin::Source => (None, false),
        };
        Origin::Hand {
            status,
            corrected,
            audit_kept: kept || status == Hand::Audited,
        }
    }

    /// Whether an audit is kept with these times (`Origin::Hand`).
    pub fn audit_kept(&self) -> bool {
        matches!(
            self,
            Origin::Hand {
                audit_kept: true,
                ..
            }
        )
    }

    /// How the user confirmed the times by hand, where they did.
    pub fn hand(&self) -> Option<Hand> {
        match self {
            Origin::Hand { status, .. } => Some(*status),
            _ => None,
        }
    }
}

/// How a text is timed, and by whom.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Timing {
    /// How much of it.
    pub detail: Detail,
    /// Where its times come from.
    pub origin: Origin,
    /// How well the text fit what the speech recogniser heard in the voice,
    /// when that was checked ([`fit`]).
    pub fit: Option<Fit>,
}

/// How well a text fit what was heard in the voice ([`fit::lyrics_fit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    /// The share of its words heard in order, in whole percent
    /// ([`fit::percent_of`]).
    pub percent: u8,
    /// Whether it took the place of the text first found, which fit less.
    pub swapped: bool,
}

impl Fit {
    /// A fit of `share` (0 to 1).
    pub fn new(share: f32, swapped: bool) -> Fit {
        Fit {
            percent: fit::percent_of(share),
            swapped,
        }
    }

    /// Whether the text fits ([`fit::FIT_LEAST_PERCENT`]).
    pub fn fits(&self) -> bool {
        self.percent >= fit::FIT_LEAST_PERCENT
    }

    /// `78`, or `24 swapped`.
    pub fn to_text(&self) -> String {
        if self.swapped {
            format!("{} swapped", self.percent)
        } else {
            self.percent.to_string()
        }
    }

    /// The fit in a [`Fit::to_text`].
    pub fn parse(text: &str) -> Option<Fit> {
        let mut words = text.split_whitespace();
        let percent = words.next()?.parse::<u8>().ok().filter(|p| *p <= 100)?;
        Some(Fit {
            percent,
            swapped: words.next() == Some("swapped"),
        })
    }
}

/// The lyrics of a track.
#[derive(Clone, Debug, PartialEq)]
pub struct Lyrics {
    /// The lines, in the order sung.
    pub lines: Vec<Line>,
    /// Where the text came from.
    pub source: Source,
    /// How it is timed.
    pub timing: Timing,
}

impl Lyrics {
    /// The lyrics in `text` (plain, LRC or Enhanced LRC), from `source`.
    pub fn parse(text: &str, source: Source) -> Lyrics {
        lrc::parse(text, source)
    }

    /// The words of `text` (plain, LRC or Enhanced LRC) from `source`, and
    /// its line times as [`Line::synced`] (each line from its time to the
    /// next one's). Supplied word starts survive as soft hints. The lines'
    /// times are kept only as the scaffold, and the lines without words (an
    /// LRC file's pauses) go. What is found
    /// elsewhere (a tag, a file beside the track, LRCLIB) is read this way;
    /// only our own aligner times the words.
    pub fn parse_text(text: &str, source: Source) -> Lyrics {
        let mut lyrics = lrc::parse(text, source);
        for w in lyrics.lines.iter_mut().flat_map(|l| &mut l.words) {
            w.source_start = w
                .start
                .or(w.source_start)
                .filter(|s| s.is_finite() && *s >= 0.);
        }
        for k in 0..lyrics.lines.len() {
            let Some(start) = lyrics.lines[k].time else {
                continue;
            };
            let end = lyrics.lines[k + 1..]
                .iter()
                .find_map(|l| l.time.filter(|&t| t > start));
            lyrics.lines[k].synced = Some(Synced { start, end });
        }
        lyrics.drop_times();
        lyrics
    }

    /// Drops every time but the scaffold ([`Line::synced`]): the lines',
    /// the words' (and their confidence; what was set by hand stays:
    /// [`Word::clear_times`]), and the lines without words (a break stays,
    /// marked).
    pub fn drop_times(&mut self) {
        self.lines.retain(|l| !l.words.is_empty() || l.is_break);
        for line in &mut self.lines {
            line.time = None;
            for word in &mut line.words {
                word.clear_times();
            }
        }
        self.timing = Timing::default();
    }

    /// As Enhanced LRC (plain lines where nothing is timed).
    pub fn to_lrc(&self) -> String {
        lrc::write(self)
    }

    /// Whether there are no words.
    pub fn is_empty(&self) -> bool {
        self.lines.iter().all(|l| l.words.is_empty())
    }

    /// Every word, line after line, with its place. A word's index in it
    /// is its index among all the words, as [`ctc::Hints::windows`] and
    /// [`words::Compared::word`] count them.
    pub fn words(&self) -> impl Iterator<Item = (WordAt, &Word)> {
        (self.lines.iter().enumerate()).flat_map(|(line, l)| {
            (l.words.iter().enumerate()).map(move |(word, w)| (WordAt { line, word }, w))
        })
    }

    /// The word at `at`, if there is one.
    pub fn word(&self, at: WordAt) -> Option<&Word> {
        self.lines.get(at.line)?.words.get(at.word)
    }

    /// How much is timed, from the lines and words themselves.
    pub fn detail_of_lines(lines: &[Line]) -> Detail {
        if lines.iter().flat_map(|l| &l.words).any(Word::is_timed) {
            Detail::Words
        } else if lines.iter().any(|l| l.time.is_some()) {
            Detail::Lines
        } else {
            Detail::None
        }
    }
}

/// The word at a place in the lyrics (there must be one there).
impl Index<WordAt> for Lyrics {
    type Output = Word;

    fn index(&self, at: WordAt) -> &Word {
        &self.lines[at.line].words[at.word]
    }
}

impl IndexMut<WordAt> for Lyrics {
    fn index_mut(&mut self, at: WordAt) -> &mut Word {
        &mut self.lines[at.line].words[at.word]
    }
}

/// A track to find lyrics for.
#[derive(Clone, Debug, Default)]
pub struct Track {
    /// The file.
    pub path: PathBuf,
    /// Its title.
    pub title: Option<String>,
    /// Its artist.
    pub artist: Option<String>,
    /// Its album.
    pub album: Option<String>,
    /// Its length in seconds.
    pub duration: Option<f64>,
    /// Its tags as (key, value), as the decoder gives them.
    pub tags: Vec<(String, String)>,
}

/// What a source found for a track.
#[derive(Clone, Debug, PartialEq)]
pub enum Found {
    /// Lyrics.
    Lyrics(Lyrics),
    /// The track has no words.
    Instrumental,
    /// Nothing.
    NotFound,
}

/// Something that gives the text of a track, with line or word times when
/// it has them.
pub trait LyricsSource {
    /// Its name, for messages.
    fn name(&self) -> &str;

    /// What it has for `track`; `Err` when it could not tell (it may on
    /// another try).
    fn find(&self, track: &Track) -> Result<Found, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backing_words_are_the_parenthesised_ones() {
        let line = Line::from_text("I need you (need you) now word(s)");
        let backing: Vec<bool> = line.words.iter().map(|w| w.backing).collect();
        assert_eq!(backing, [false, false, false, true, true, false, false]);
        assert!(!line.backing);
        let line = Line::from_text("(Oh, oh oh)");
        assert!(line.backing);
        assert!(line.words.iter().all(|w| w.backing));
        assert!(!Line::from_text("").backing);
    }

    #[test]
    fn a_fit_names_itself() {
        let f = Fit::new(0.784, false);
        assert_eq!(f.percent, 78);
        assert!(f.fits());
        assert_eq!(Fit::parse(&f.to_text()), Some(f));
        let swapped = Fit::new(0.36, true);
        assert_eq!(swapped.to_text(), "36 swapped");
        assert_eq!(Fit::parse("36 swapped"), Some(swapped));
        assert!(!Fit::new(0.31, false).fits());
        assert_eq!(Fit::parse("120"), None);
    }

    #[test]
    fn a_fit_is_judged_on_one_scale() {
        // Just under the least: 35 % rounded, but not a fit, kept or not.
        let f = Fit::new(0.347, false);
        assert!(!fit::fits(0.347) && !f.fits());
        assert_eq!(f.percent, 34);
        assert!(!Fit::parse(&f.to_text()).unwrap().fits());
        // Every share from just under the least to just over: the same
        // verdict both ways, turning once.
        let least = f32::from(fit::FIT_LEAST_PERCENT) / 100.0;
        let near = 1 << 16;
        let mut turns = 0;
        let mut before = false;
        for bits in least.to_bits() - near..=least.to_bits() + near {
            let share = f32::from_bits(bits);
            let fits = fit::fits(share);
            assert_eq!(Fit::new(share, false).fits(), fits, "{share}");
            turns += usize::from(fits != before);
            before = fits;
        }
        assert_eq!(turns, 1);
        assert!(before, "a share just over the least fits");
    }

    #[test]
    fn sources_and_makers_name_themselves() {
        for source in [
            Source::Tag,
            Source::Sidecar,
            Source::Lrclib,
            Source::Unknown,
            Source::Transcribed(Maker::new("qwen3-asr", 2)),
        ] {
            assert_eq!(Source::parse(&source.name()), Some(source));
        }
        assert_eq!(Source::parse("telepathy"), None);
        assert_eq!(
            Maker::parse("ctc:wav2vec2-base-960h 3"),
            Some(Maker::new("ctc:wav2vec2-base-960h", 3))
        );
    }
}
