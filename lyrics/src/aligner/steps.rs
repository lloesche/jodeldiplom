//! The steps the CTC aligners share, each version's numbers and choices
//! its [`CtcSettings`]: the path on the speech model's emissions, or the
//! words spread where there are none ([`path`]); and after it, each
//! word's times chosen jointly from what the later steps propose
//! ([`joint`]).

use super::Recording;
use crate::ctc::{CtcSettings, FrameClock, Hints};
use crate::notes::Voice;
use crate::singing::Track;
use crate::tokens::{Vocab, WAV2VEC2_960H};
use crate::{anchors, boundaries, decoder, phrases, repeats, speech, spread};
use crate::{Detail, Fit, Lyrics, Maker, Origin};

/// The vocabulary of the emissions a recording keeps: the speech
/// model's ([`crate::speech`]).
pub(super) const VOCAB: Vocab = WAV2VEC2_960H;

/// What a CTC aligner of `version` records as its results' maker: the
/// speech model's emissions, aligned (`ctc:` and the model's name and
/// version).
pub(super) fn maker(version: u32) -> Maker {
    let model = speech::maker();
    Maker::new(format!("ctc:{}@{}", model.name, model.version), version)
}

/// Whether the emissions of `recording`, where it has them, are in
/// [`VOCAB`]: `Err`, saying so, where they are not (they would be read
/// as other letters, or as none).
pub(super) fn check(recording: &Recording) -> Result<(), String> {
    match recording.emissions {
        Some(e) if e.tokens != VOCAB.len() => Err(format!(
            "Emissions of {} tokens, not the speech model's {}",
            e.tokens,
            VOCAB.len()
        )),
        _ => Ok(()),
    }
}

/// What the steps read of the voice besides its emissions.
pub(super) struct Sung {
    /// Its singing ([`Track::analyse`]).
    pub(super) singing: Track,
    /// Where it is heard ([`spread::vocal_stretches`]).
    pub(super) stretches: Vec<(f64, f64)>,
}

impl Sung {
    /// The voice of `recording` as the steps read it: its singing, and
    /// where that is heard.
    pub(super) fn of(recording: &Recording) -> Sung {
        let singing = Track::analyse(recording.voice, recording.pitch);
        let stretches = singing.stretches();
        Sung { singing, stretches }
    }
}

/// `text` timed on `recording` (its emissions [`check`]ed) by a CTC
/// aligner of `version` with `settings`: aligned on its emissions ([`repeats::align`]) with the
/// voice as `sung` has it (its level and pitch on the emissions' frames
/// from `voice`), where a recogniser heard each word and, where the policy
/// has them ([`crate::policy::Policy`]), each line's part; where that
/// finds no path, or there are no emissions, spread
/// ([`spread::fallback`]), the words set by hand keeping their times.
pub(super) fn path(
    settings: &CtcSettings,
    version: u32,
    recording: &Recording,
    text: &Lyrics,
    sung: &Sung,
    voice: impl FnOnce(FrameClock) -> Voice,
) -> Lyrics {
    let parts = &recording.transcript.parts;
    let aligned = recording.emissions.and_then(|e| {
        let hints = Hints {
            singing: sung.singing.clone(),
            pauses: spread::pauses(&sung.stretches, e.clock()),
            voice: voice(e.clock()),
            windows: anchors::windows(text, parts, recording.glimpses),
            sections: if settings.policy.sections {
                anchors::sections(text, parts)
            } else {
                Vec::new()
            },
            glimpses: recording.glimpses.to_vec(),
        };
        repeats::align(e, text, &VOCAB, settings, &hints)
    });
    match aligned {
        Some(mut out) => {
            out.timing.origin = Origin::Aligner(maker(version));
            out
        }
        None => {
            let mut out = spread::fallback_on(&sung.stretches, text);
            if let Origin::Aligner(by) = &mut out.timing.origin {
                by.version = version;
            }
            for w in out.lines.iter_mut().flat_map(|l| &mut l.words) {
                w.keep_pin();
            }
            out
        }
    }
}

/// The words of `lyrics` in a script the speech model cannot spell timed
/// where a recogniser heard them in `recording`
/// ([`phrases::multilingual`]). Whether any were.
pub(super) fn multilingual(recording: &Recording, sung: &Sung, lyrics: &mut Lyrics) -> bool {
    phrases::multilingual(
        lyrics,
        &sung.singing,
        &recording.transcript.parts,
        recording.glimpses,
    )
}

/// `lyrics` named as timed word by word by a CTC aligner of `version`
/// (where some words were timed so after the path had none).
pub(super) fn by_words(lyrics: &mut Lyrics, version: u32) {
    lyrics.timing.origin = Origin::Aligner(maker(version));
    lyrics.timing.detail = Detail::Words;
}

/// `out`, timed by [`path`] on `recording`, with each word's times chosen
/// jointly ([`decoder::resolve`], with `settings`' policy) from what three
/// later steps propose, each from the path's timing alone: the words in
/// another script where a recogniser heard them ([`multilingual`]), the
/// words' starts where their letters most likely start
/// ([`boundaries::refine`]), and the phrases sung ([`phrases::fit`]).
pub(super) fn joint(
    settings: &CtcSettings,
    version: u32,
    recording: &Recording,
    sung: &Sung,
    out: &mut Lyrics,
) {
    let policy = &settings.policy;
    let mut recognised = out.clone();
    let mut posterior = out.clone();
    let mut sung_phrases = out.clone();
    if multilingual(recording, sung, &mut recognised) {
        by_words(out, version);
    }
    if let Some(e) = recording.emissions {
        boundaries::refine(&mut posterior, &sung.singing, e, &VOCAB);
    }
    phrases::fit(
        &mut sung_phrases,
        &sung.singing,
        &sung.stretches,
        policy.refrains,
    );
    let windows = anchors::windows(out, &recording.transcript.parts, recording.glimpses);
    decoder::resolve(
        out,
        &sung.singing,
        &windows,
        &[&recognised, &posterior, &sung_phrases],
        policy,
    );
}

/// `text` timed on `recording` by a CTC aligner of `version` with
/// `settings` that reads the voice by its singing alone: its [`path`],
/// then each word's times chosen jointly ([`joint`]).
pub(super) fn timed(
    settings: &CtcSettings,
    version: u32,
    recording: &Recording,
    text: &Lyrics,
) -> Lyrics {
    let sung = Sung::of(recording);
    let mut out = path(settings, version, recording, text, &sung, |clock| {
        sung.singing.voice(clock)
    });
    joint(settings, version, recording, &sung, &mut out);
    out
}

/// `text` timed on `recording` by a CTC aligner of `version` with `settings`,
/// inserting recognised repeats when `fit` fits: the shared decode flow for
/// [`super::Current`] and modern frozen versions ([`super::V44`]).
pub(super) fn decode(
    settings: &CtcSettings,
    version: u32,
    recording: &Recording,
    text: &Lyrics,
    fit: Option<Fit>,
) -> Result<Lyrics, String> {
    check(recording)?;
    let with_repeats;
    let text = if fit.is_some_and(|f| f.fits()) {
        let (parts, glimpses) = (&recording.transcript.parts, recording.glimpses);
        with_repeats = repeats::with_repeats(text, parts, glimpses);
        &with_repeats
    } else {
        text
    };
    Ok(timed(settings, version, recording, text))
}
