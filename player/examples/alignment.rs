//! The word timing replayed on kept evidence, offline and deterministic: a
//! song's voice captured once on the GPU (what the recogniser heard in it,
//! its pitch and the speech model's emissions), then a text timed on that
//! capture by the current aligner as the player times it, as often as
//! wanted, without the networks. Also the benchmark over the player's own
//! songs (`bench`, docs/alignment-benchmark.md).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example alignment -- MODELS STEM CAPTURE
//! cargo run --release -p jodeldiplom --example alignment -- CAPTURE LYRICS [--reference LRC | --inspect HTML]
//! cargo run --release -p jodeldiplom --example alignment -- bench COMMAND ...
//! ```
//!
//! The first captures the kept stem file `STEM` with the installed models
//! in `MODELS` into `CAPTURE`, a new file (audio and transcripts: keep it
//! private, outside the repository). The second times `LYRICS` (a cached
//! text or an LRC) on `CAPTURE` and prints a row per lead word: `WORD`
//! (its line and place in it, counted from 0, its start, end and
//! confidence, its text), `RAW` (its raw CTC interval), `GAP` (no voice
//! activity under it), `OMITTED` (untimed); then `GAME` (the pitch frames
//! the game scores and masks, the Karaoke lane's speed and its labels shown
//! late, [`diagnose`]) and `SUMMARY` (the fit, gaps, overlapping or
//! reversed intervals, missing words, and the voice's activity outside
//! every lead word, in seconds). With `JODELDIPLOM_TRACE` set, `POST` rows
//! give the 5th, 50th and 95th percentiles (s) of each word's first and
//! last emitted frame, given the final words around it.
//!
//! With `--reference`, an independently timed Enhanced LRC of the same
//! words in the same order, it prints `REFERENCE`, the signed score
//! against it ([`score`]); give measured ends only, as an end inferred
//! from the next start biases the end errors. With `--inspect`, it writes
//! a new self-contained HTML page of the evidence and the timing
//! ([`inspect`]).
use jodel_lyrics::{
    aligner::{Aligner, Current, Recording},
    asr::Part,
    prepare, speech, spread,
    tokens::WAV2VEC2_960H,
    Lyrics, Source,
};
use jodeldiplom::core::lanes;
use jodeldiplom::work::voice::voice_16k;
use std::{io, path::Path};
#[path = "alignment/record.rs"]
mod record;
use jodeldiplom::work::lyrics::evidence::Capture;

#[path = "alignment/benchmark.rs"]
mod benchmark;
#[path = "alignment/diagnose.rs"]
mod diagnose;
#[path = "alignment/inspect.rs"]
mod inspect;
#[path = "alignment/pairing.rs"]
mod pairing;
#[path = "alignment/score.rs"]
mod score;

/// A kept file's text without its `jodeldiplom-cache` header, if it has one.
fn body(s: &str) -> &str {
    s.strip_prefix("jodeldiplom-cache ")
        .and_then(|s| s.split_once('\n'))
        .map_or(s, |(_, b)| b)
}

/// `samples` (-1 to 1) as 16-bit PCM, little-endian, in base64: the audio
/// the inspect and review pages embed, half the size of the floats and
/// plenty to listen to.
fn pcm16(samples: &[f32]) -> String {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    STANDARD.encode(
        samples
            .iter()
            .flat_map(|x| ((x.clamp(-1., 1.) * 32767.).round() as i16).to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

#[test]
fn audio_is_sixteen_bit_and_clipped() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let bytes = STANDARD.decode(pcm16(&[0., 1., -2., 0.5])).unwrap();
    assert_eq!(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect::<Vec<_>>(),
        [0, 32767, -32767, 16384]
    );
}

/// A capture replayed: a text prepared on it, timed by the current
/// aligner, and the replay's report.
trait Replay {
    /// `text` prepared on the capture as the player prepares a text found:
    /// the text, its fit, the glimpses observed.
    fn prepare_text(&self, text: &str) -> (Lyrics, Option<jodel_lyrics::Fit>, Vec<Part>);
    /// `lyrics` timed by the current aligner on the capture with the
    /// glimpses `observed`.
    fn decode(&self, lyrics: &Lyrics, observed: &[Part]) -> Lyrics;
    /// `text` prepared and timed, its report printed.
    fn replay(&self, text: &str) -> Lyrics;
}

impl Replay for Capture {
    fn prepare_text(&self, text: &str) -> (Lyrics, Option<jodel_lyrics::Fit>, Vec<Part>) {
        let lyrics = Lyrics::parse_text(text, Source::Lrclib);
        let observed = self.observed();
        let (lyrics, fit) = prepare::text(
            &lyrics,
            Some(&self.transcript),
            &observed,
            &prepare::Text::Found(&Vec::new),
        );
        (lyrics, fit, observed)
    }
    fn decode(&self, lyrics: &Lyrics, observed: &[Part]) -> Lyrics {
        let recording = Recording {
            glimpses: observed,
            ..self.recording()
        };
        Current
            .align(&recording, lyrics, None)
            .expect("the current aligner always times")
    }
    fn replay(&self, text: &str) -> Lyrics {
        let (lyrics, fit, observed) = self.prepare_text(text);
        let out = self.decode(&lyrics, &observed);
        let track = jodel_lyrics::singing::Track::analyse(&self.voice, &self.pitch);
        if std::env::var_os("JODELDIPLOM_TRACE").is_some() {
            jodel_lyrics::boundaries::visit(
                &out,
                &track,
                &self.emissions,
                &WAV2VEC2_960H,
                |at, a, b| {
                    println!(
                        "POST {} {} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3}",
                        at.line,
                        at.word,
                        a.quantile(0.05),
                        a.quantile(0.5),
                        a.quantile(0.95),
                        b.quantile(0.05),
                        b.quantile(0.5),
                        b.quantile(0.95)
                    );
                },
            );
        }
        let frames = diagnose::pitch_frames(&out, self);
        let cells = lanes::karaoke_speed(&out).unwrap_or(6.);
        let (late, worst) = diagnose::late_labels(&out);
        println!(
            "GAME pitched={} ignored={} cells_per_second={cells:.2} labels_over_100ms={late} worst_shift={worst:.3}",
            frames.pitched, frames.masked
        );
        let stretches = spread::vocal_stretches(&self.voice);
        let mut end = 0f64;
        let (mut gaps, mut overlaps, mut missing) = (0, 0, 0);
        let mut intervals = Vec::new();
        for (at, w) in out.words() {
            if w.backing || w.edit.not_sung {
                continue;
            }
            let (Some(a), Some(b)) = (w.start, w.end) else {
                println!("OMITTED {} {} {:?} {}", at.line, at.word, w.raw, w.text);
                missing += 1;
                continue;
            };
            if let Some((x, y)) = w.raw {
                println!("RAW {} {} {x:.3} {y:.3}", at.line, at.word);
            }
            overlaps += usize::from(a + 1e-6 < end || a >= b);
            if !stretches.iter().any(|&(x, y)| a < y && b > x) {
                gaps += 1;
                let peak = track
                    .0
                    .iter()
                    .skip((a * 100.) as usize)
                    .take(((b - a) * 100.).ceil() as usize)
                    .map(|f| f.active)
                    .fold(0f32, f32::max);
                println!(
                    "GAP {} {} {a:.3} {b:.3} active={peak:.2} confidence={:.2} {}",
                    at.line, at.word, w.confidence, w.text
                );
            }
            intervals.push((a, b));
            end = end.max(b);
            println!(
                "WORD {} {} {a:.3} {b:.3} {:.3} {}",
                at.line, at.word, w.confidence, w.text
            );
        }
        let uncovered = diagnose::uncovered(&stretches, intervals);
        println!("SUMMARY {fit:?} gaps={gaps} overlaps={overlaps} missing={missing} uncovered={uncovered:.2}");
        out
    }
}

/// Prints the score of `out` against `reference`, which must have the same
/// words in the same order: pairing repeated words by the nearest time
/// would hide the very occurrence errors this measures.
fn assess(out: &Lyrics, reference: &Lyrics) -> io::Result<()> {
    let words = |l: &Lyrics| l.words().map(|(_, w)| w.text.clone()).collect::<Vec<_>>();
    if words(out) != words(reference) {
        return Err(io::Error::other("reference word sequence differs"));
    }
    let pairs = pairing::against(reference, out).pairs;
    if pairs.is_empty() {
        return Err(io::Error::other("no labelled reference onsets"));
    }
    for line in score::Score::of(&pairs).to_string().lines() {
        println!("REFERENCE {line}");
    }
    Ok(())
}

fn record(models: &Path, stem: &Path, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if path.exists() {
        return Err("choose a new scratch file".into());
    }
    let voice = voice_16k(jodel_playback::StemFile::open(stem)?)?;
    record::record_voice(models, voice, path)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect();
    if args.first().is_some_and(|p| p == Path::new("bench")) {
        return benchmark::dispatch(&args[1..]);
    }
    match args.as_slice() {
        [models, stem, path] => record(models, stem, path)?,
        [path, lrc] | [path, lrc, _, _] => {
            let text = std::fs::read_to_string(lrc)?;
            let capture = Capture::load(path)?;
            let out = capture.replay(body(&text));
            if let [_, _, flag, file] = args.as_slice() {
                if flag == Path::new("--inspect") {
                    return inspect::write(&capture, &out, file);
                }
                if flag != Path::new("--reference") {
                    return Err("expected --reference or --inspect".into());
                }
                let reference = Lyrics::parse(&std::fs::read_to_string(file)?, Source::Unknown);
                assess(&out, &reference)?;
            }
        }
        _ => return Err("usage: alignment MODELS STEM CAPTURE | alignment CAPTURE LRC".into()),
    }
    Ok(())
}
