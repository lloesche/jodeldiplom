use std::fmt::Write as _;

use super::*;
use crate::ctc::tests::{emissions_of, lyrics, plant, FS};
use crate::tokens::WAV2VEC2_960H;
use crate::{prepare, Origin, Source, VERSION, VOCALS_RATE};

/// The evidence of a voice, owned: a [`Recording`] of it lent.
#[derive(Default)]
struct Evidence {
    voice: Vec<f32>,
    pitch: Pitch,
    transcript: Transcript,
    glimpses: Vec<Part>,
    emissions: Option<Emissions>,
}

impl Evidence {
    /// Only the speech model's `emissions`.
    fn heard(emissions: Emissions) -> Evidence {
        Evidence {
            emissions: Some(emissions),
            ..Evidence::default()
        }
    }

    fn recording(&self) -> Recording<'_> {
        Recording {
            voice: &self.voice,
            pitch: &self.pitch,
            transcript: &self.transcript,
            glimpses: &self.glimpses,
            emissions: self.emissions.as_ref(),
        }
    }
}

/// `text` timed by the current aligner on `evidence`.
fn current(evidence: &Evidence, text: &Lyrics) -> Lyrics {
    Current.align(&evidence.recording(), text, None).unwrap()
}

#[test]
fn without_the_model_each_version_records_its_own_number() {
    let text = Lyrics::parse_text("[00:01.00]東京\n[00:02.00]東京", Source::Lrclib);
    for aligner in ALL {
        let out = aligner
            .align(&Evidence::default().recording(), &text, None)
            .unwrap();
        let by = out.timing.origin.aligner().cloned().unwrap();
        assert_eq!(by.version, aligner.version(), "{aligner:?}");
    }
    let out = current(&Evidence::default(), &text);
    assert_eq!(
        out.timing.origin,
        Origin::Aligner(Maker::new("syllables", VERSION))
    );
}

#[test]
fn the_aligner_records_itself() {
    let mut on = vec![WAV2VEC2_960H.blank; 200];
    plant(&mut on, "hi", 20, 2);
    let out = current(&Evidence::heard(emissions_of(&on, 0.9)), &lyrics(&["hi"]));
    assert_eq!(out.timing.origin, Origin::Aligner(Current.maker()));
    assert_eq!(Current.maker().name, "ctc:wav2vec2-base-960h@2");
    assert_eq!(out.lines[0].words[0].start, Some(20.0 * FS));
}

/// A word set by hand where the voice sings the next one: it stays
/// exactly where it was set, with its letters inside it, and the next
/// word fits in after it; the one before stays where it is heard.
/// Aligned again (a new version of the aligner), the same.
#[test]
fn a_word_set_by_hand_stays_and_its_neighbours_fit_around_it() {
    let mut on = vec![WAV2VEC2_960H.blank; 300];
    let one = plant(&mut on, "one", 20, 2);
    plant(&mut on, "two", 60, 2);
    plant(&mut on, "three", 150, 2);
    let evidence = Evidence::heard(emissions_of(&on, 0.9));
    let free = current(&evidence, &lyrics(&["one two three"]));
    let at = |l: &Lyrics, k: usize| {
        let w = &l.lines[0].words[k];
        (w.start.unwrap(), w.end.unwrap())
    };
    assert_eq!(at(&free, 2).0, 150.0 * FS);
    // "two" moved by hand over where "three" is heard.
    let mut moved = free.clone();
    let two = &mut moved.lines[0].words[1];
    two.pin_to(140.0 * FS, 170.0 * FS);
    // As set: to the microsecond.
    let pinned = two.edit.pin.unwrap();
    for _ in 0..2 {
        let out = current(&evidence, &moved);
        assert_eq!(at(&out, 1), pinned);
        let two = &out.lines[0].words[1];
        assert!(two.edit.pin.is_some() && two.confidence == crate::GIVEN);
        assert_eq!(two.letters.len(), 3);
        assert!(two.letters.iter().all(|&t| (0.0..=0.6 + 1e-6).contains(&t)));
        assert_eq!(at(&out, 0), (20.0 * FS, one as f64 * FS));
        assert!(at(&out, 2).0 >= 170.0 * FS, "{:?}", at(&out, 2));
        moved = out;
    }
}

/// Without the model's emissions, a word set by hand keeps its times
/// all the same.
#[test]
fn a_word_set_by_hand_keeps_its_times_without_the_model() {
    let mut text = lyrics(&["one two three"]);
    let two = &mut text.lines[0].words[1];
    two.pin_to(3.0, 3.5);
    let evidence = Evidence {
        voice: vec![0.0; 16_000],
        ..Evidence::default()
    };
    let out = current(&evidence, &text);
    let two = &out.lines[0].words[1];
    assert_eq!((two.start, two.end), (Some(3.0), Some(3.5)));
}

/// One word sung in [`song`]: its text, when it starts and how long it is
/// sung (seconds), how surely the speech model hears its letters (none
/// planted for a word it cannot spell), and whether its pitch is known.
type Sung = (&'static str, f64, f64, f32, bool);

/// The lines a recogniser hears sung in [`song`], in order:
///
/// - the second's last four words sung quickly and heard weakly,
///   unpitched, after a gap (filled in, they are moved off where they were
///   heard);
/// - the third's first word heard weakly after two backing words not
///   sung;
/// - the fifth and seventh a refrain of held vowels, sung alike;
/// - the sixth in a script the speech model cannot spell;
/// - the last the first again, which the text leaves out.
const SUNG: [&[Sung]; 10] = [
    &[
        ("oh", 0.5, 0.36, 0.9, true),
        ("sing", 0.9, 0.36, 0.9, true),
        ("along", 1.3, 0.36, 0.9, true),
        ("with", 1.7, 0.36, 0.9, true),
        ("me", 2.1, 0.36, 0.9, true),
    ],
    &[
        ("sing", 2.9, 0.36, 0.9, true),
        ("a", 4.1, 0.18, 0.3, false),
        ("song", 4.25, 0.18, 0.3, false),
        ("of", 4.55, 0.18, 0.3, false),
        ("my", 4.75, 0.18, 0.3, false),
    ],
    &[
        ("oh", 6.1, 0.18, 0.3, true),
        ("sing", 6.5, 0.36, 0.9, true),
        ("along", 6.9, 0.36, 0.9, true),
        ("with", 7.3, 0.36, 0.9, true),
        ("me", 7.7, 0.36, 0.9, true),
    ],
    &[
        ("sing", 8.5, 0.36, 0.9, true),
        ("a", 8.9, 0.36, 0.9, true),
        ("song", 9.3, 0.36, 0.9, true),
        ("tonight", 9.7, 0.36, 0.9, true),
    ],
    &[
        ("ooh", 10.6, 0.6, 0.9, true),
        ("ooh", 11.2, 0.6, 0.9, true),
        ("ooh", 11.8, 0.6, 0.9, true),
    ],
    &[
        ("привет", 13.0, 0.5, 0.0, true),
        ("мир", 13.6, 0.5, 0.0, true),
    ],
    &[
        ("ooh", 15.0, 0.6, 0.9, true),
        ("ooh", 15.6, 0.6, 0.9, true),
        ("ooh", 16.2, 0.6, 0.9, true),
    ],
    &[
        ("we", 17.4, 0.36, 0.9, true),
        ("sing", 17.8, 0.36, 0.9, true),
        ("along", 18.2, 0.36, 0.9, true),
        ("tonight", 18.6, 0.36, 0.9, true),
    ],
    &[
        ("sing", 19.6, 0.36, 0.9, true),
        ("with", 20.0, 0.36, 0.9, true),
        ("me", 20.4, 0.36, 0.9, true),
        ("tonight", 20.8, 0.36, 0.9, true),
    ],
    &[
        ("oh", 21.8, 0.36, 0.9, true),
        ("sing", 22.2, 0.36, 0.9, true),
        ("along", 22.6, 0.36, 0.9, true),
        ("with", 23.0, 0.36, 0.9, true),
        ("me", 23.4, 0.36, 0.9, true),
    ],
];

/// [`song`]'s text, as an Enhanced LRC file has it: its lines' times, the
/// first and fourth lines' word times (one out of order), and two backing
/// words that are not sung.
const TEXT: &str =
    "[00:00.50]<00:00.50>Oh <00:00.90>sing <00:01.30>along <00:01.70>with <00:02.10>me
[00:02.90]Sing a song of my
[00:05.80](La la) oh sing along with me
[00:08.50]<00:08.50>Sing <00:06.00>a <00:09.30>song <00:09.70>tonight
[00:10.60]Ooh ooh ooh
[00:13.00]Привет мир
[00:15.00]Ooh ooh ooh
[00:17.40]We sing along tonight
[00:19.60]Sing with me tonight";

/// A small song made up, its evidence ([`SUNG`]): a tone over each word (a
/// sawtooth, no maths library in it), its pitch moving word by word where
/// known, the speech model's letters planted on each (each letter two
/// frames, as surely as the word is heard), and what a recogniser heard,
/// each line a part of the transcript and a glimpse; its text ([`TEXT`])
/// as found.
fn song() -> (Evidence, Lyrics) {
    let seconds = 25.;
    let rate = f64::from(VOCALS_RATE);
    let mut voice = vec![0.0f32; (seconds * rate) as usize];
    let frames = (seconds * 100.) as usize;
    let mut pitch = Pitch {
        cents: vec![0; frames],
        sure: vec![0; frames],
    };
    let vocab = WAV2VEC2_960H;
    let mut on = vec![(vocab.blank, 0.9f32); (seconds / FS) as usize];
    let mut parts = Vec::new();
    for line in SUNG {
        for (k, &(word, start, long, sure, pitched)) in line.iter().enumerate() {
            let (a, b) = ((start * rate) as usize, ((start + long) * rate) as usize);
            for (i, s) in voice[a..b].iter_mut().enumerate() {
                *s = ((i % 73) as f32 / 73. - 0.5) * 0.6;
            }
            if pitched {
                let (a, b) = ((start * 100.) as usize, ((start + long) * 100.) as usize);
                pitch.cents[a..b].fill(6000 + 200 * (k % 3) as u16);
                pitch.sure[a..b].fill(200);
            }
            if sure > 0. {
                let mut letters = vec![vocab.blank; on.len()];
                let from = (start / FS).round() as usize;
                let to = plant(&mut letters, word, from, 2);
                for f in from..to {
                    on[f] = (
                        letters[f],
                        if letters[f] == vocab.blank { 0.9 } else { sure },
                    );
                }
            }
        }
        let text: Vec<_> = line.iter().map(|w| w.0).collect();
        let (first, last) = (line[0], line[line.len() - 1]);
        parts.push(Part {
            start: first.1 - 0.2,
            end: last.1 + last.2 + 0.2,
            text: text.join(" "),
        });
    }
    let transcript = Transcript {
        text: parts
            .iter()
            .map(|p| p.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        parts: parts.clone(),
        ..Transcript::default()
    };
    let evidence = Evidence {
        voice,
        pitch,
        transcript,
        glimpses: parts,
        emissions: Some(heard_as(&on)),
    };
    (evidence, Lyrics::parse_text(TEXT, Source::Lrclib))
}

/// Emissions where each frame's token (of `on`) has its probability and
/// the others share the rest.
fn heard_as(on: &[(u32, f32)]) -> Emissions {
    let v = WAV2VEC2_960H.len();
    let mut logp = Vec::with_capacity(on.len() * v);
    for &(token, p) in on {
        let other = ((1.0 - p) / (v - 1) as f32).ln();
        logp.extend((0..v).map(|t| if t == token as usize { p.ln() } else { other }));
    }
    Emissions {
        logp,
        tokens: v,
        frame_seconds: FS,
    }
}

/// What a timing says of each word, its times to the microsecond and its
/// confidence and letters' times to the ten-thousandth: the same on every
/// platform, where the maths libraries round their last bits apart. An
/// aligner's timing is never one confirmed by hand.
fn rendered(l: &Lyrics) -> String {
    let t = &l.timing;
    assert!(t.origin.hand().is_none());
    let (detail, by, fit) = (t.detail, t.origin.aligner(), t.fit);
    let mut s = format!("Timing {{ detail: {detail:?}, by: {by:?}, fit: {fit:?} }}\n");
    let t = |t: Option<f64>| t.map_or("-".into(), |t| format!("{t:.6}"));
    for line in &l.lines {
        writeln!(s, "line heard={:?} break={}", line.heard, line.is_break).unwrap();
        for w in &line.words {
            let raw = w.raw.map_or("-".into(), |(a, b)| format!("{a:.6},{b:.6}"));
            let letters: Vec<_> = w.letters.iter().map(|x| format!("{x:.4}")).collect();
            writeln!(
                s,
                "  {} {} {} raw={raw} omitted={} confidence={:.4} letters={}",
                w.text,
                t(w.start),
                t(w.end),
                w.omitted,
                w.confidence,
                letters.join(",")
            )
            .unwrap();
        }
    }
    s
}

/// A 64-bit FNV-1a hash of `s`.
fn digest(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Every aligner's timing of [`song`], as the player runs it (the text
/// fitted to what was heard, then timed), pinned: a change to the code
/// the versions share that moves a word of any version's fails here, and
/// so does an aligner without a pin. A change meant to move them (in the
/// current version only) takes the new value from the failure, which
/// shows the timing.
#[test]
fn every_version_times_the_song_as_it_did() {
    let pinned = [
        (VERSION, 0x3248_af51_ed45_4726),
        (44, 0xef54_fbea_7c3e_b593),
        (35, 0x1335_54c9_bebc_45b1),
        (27, 0x0410_4311_6dd8_d98a),
    ];
    let (evidence, text) = song();
    let (source, fit) = prepare::fitting(&text, &evidence.transcript.text, &Vec::new);
    assert!(fit.is_some_and(|f| f.fits()));
    let mut moved = String::new();
    for aligner in ALL {
        let Some(&(_, want)) = pinned.iter().find(|(v, _)| *v == aligner.version()) else {
            panic!("{aligner:?} has no pin");
        };
        let out = aligner.align(&evidence.recording(), &source, fit).unwrap();
        // The words the speech model cannot spell are timed where the
        // recogniser heard them (with no confidence of the model's).
        let unspelt = out
            .words()
            .filter(|(_, w)| w.text == "Привет" || w.text == "мир");
        for (_, w) in unspelt {
            assert!(w.is_timed() && w.confidence == 0., "{aligner:?}: {w:?}");
        }
        // The refrains are sung where the path heard them: only a version
        // that retimes every refrain another rendition gives the timing
        // for (V27) retimes them, dropping their letters.
        let refrains = out
            .words()
            .filter(|(_, w)| w.text.eq_ignore_ascii_case("ooh"));
        let retimed = refrains
            .map(|(_, w)| w.letters.is_empty())
            .collect::<Vec<_>>();
        assert_eq!(retimed.len(), 6, "{aligner:?}");
        let refits = aligner.version() == 27;
        assert!(
            retimed.iter().all(|&r| r == refits),
            "{aligner:?}: {retimed:?}"
        );
        let got = rendered(&out);
        let now = digest(&got);
        if now != want {
            writeln!(
                moved,
                "{aligner:?} timed the song so (now {now:#x}):\n{got}"
            )
            .unwrap();
        }
    }
    assert_eq!(pinned.len(), ALL.len(), "a pin for an aligner not there");
    assert!(moved.is_empty(), "{moved}");
}

/// Emissions in another vocabulary than the speech model's are refused,
/// never read as letters or spread over as though there were none.
#[test]
fn emissions_in_another_vocabulary_are_refused() {
    let evidence = Evidence::heard(Emissions {
        logp: vec![0.; 40 * 10],
        tokens: 10,
        frame_seconds: FS,
    });
    for aligner in ALL {
        let out = aligner.align(&evidence.recording(), &lyrics(&["hi"]), None);
        assert!(out.is_err(), "{aligner:?}");
    }
}
