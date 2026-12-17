//! Each song's moods over time, heard by CLAP2-S (LAION, Apache-2.0), a
//! model of sound and text in one space ([`jodel_gpu::clap`]): the song cut
//! into windows of [`WINDOW`] seconds, [`HOP`] apart, each window's
//! embedding by the audio tower on the GPU, and its cosine with each mood
//! word and its value on each axis ([`words`]). Made as the story's first
//! step for every song of the queue (`crate::work::story::worker`), in the
//! moods' own stage ([`crate::work::stages::Stage::Moods`]), and kept in
//! the song's folder ([`crate::store::cache::MOODS`], the piece
//! [`crate::store::pieces::registry::MOODS`]): the windows' raw cosines and
//! axis values, and their embeddings, so another table of words is heard
//! from them without the model ([`Moods::from_text`] scores them again).
//!
//! The windows: ten seconds is what most of the captioned clips the model
//! learnt from are, and it holds four bars at any tempo a song has, enough
//! to hear a mood in; the model takes up to thirty, but a window that long
//! smears a chorus into the verses round it. Five seconds apart, a section
//! of eight bars (some 16 to 20 s) has two or three windows wholly its own.
//! The last window ends where the song does (it overlaps the one before
//! more); a song shorter than a window is one window, as long as the song.
//!
//! What a window says ([`Moods::summary`]): each word's cosine less its
//! prior (how much more the word fits here than it fits music at large),
//! and each axis's value less its prior, over its spread, held to -1..1.
//! Each song's model log is written beside it ([`LOG`]): what was heard,
//! the model's version, its windows and their words.

pub mod panel;
pub mod words;

use std::fmt::Write as _;
use std::path::Path;

use jodel_gpu::clap::{self, Patches};
use jodel_playback::stems::RATE as STEMS_RATE;
use jodel_playback::Resampler;

use crate::store::cache::MOODS as SCHEMA;
use crate::store::pieces::registry::{self, MOODS, MOODS_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, single};
use words::{table, Table};

/// The checkpoint's file in the models' folder.
pub use jodel_gpu::clap::FILE as MODEL_FILE;
/// Where the checkpoint comes from: its authors' repository at a fixed
/// revision (its OpenCLIP file).
pub const MODEL_URL: &str = "https://huggingface.co/laion/clap2-small-audioxl-s1B/resolve/c36ea6e8f98edc0e2ae847c6cf534f72655337d0/open_clip_model.safetensors";
/// The checkpoint's length.
pub const MODEL_BYTES: u64 = 415_615_468;
/// The checkpoint's SHA-256.
pub const MODEL_SHA256: &str = "5cf19eefa2d65686851b5f0ae81d22b5918ff6eb9479fa35f762669cca1eab5c";

/// The moods' maker's version: what the windows are and how they are
/// heard (their length and spacing, the front end, the model). Another
/// makes every song's moods again.
pub const VERSION: u32 = 1;

/// A window's length, in seconds.
pub const WINDOW: f64 = 10.0;
/// The spacing of the windows' starts, in seconds.
pub const HOP: f64 = 5.0;

/// The model log's file in the song's folder.
pub const LOG: &str = "moods.model.txt";

/// What the maker's parameters are: the windows.
pub fn params() -> String {
    format!("window {WINDOW} hop {HOP} rate {}", clap::RATE)
}

/// One window: where it starts and how long it is (seconds), each word's
/// cosine ([`words::WORDS`]' order), each axis's value, and its embedding
/// (of length one).
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    /// Where it starts, seconds.
    pub start: f32,
    /// How long it is, seconds.
    pub seconds: f32,
    /// Each word's cosine.
    pub scores: Vec<f32>,
    /// Each axis's value.
    pub axes: Vec<f32>,
    /// Its embedding.
    pub embedding: Vec<f32>,
}

/// A song's moods: its windows, and the mark of the table they were
/// scored by ([`Table::mark`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Moods {
    /// The table's mark.
    pub table: u64,
    /// The windows, in order.
    pub windows: Vec<Window>,
}

/// What a stretch of a song (or a window, or the whole song) says: its
/// energy and brightness (-1..1: the axes over their spreads, 0 where
/// music is on average), and each word's lift (its cosine less its prior).
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// The energy, -1..1.
    pub energy: f32,
    /// The brightness, -1..1.
    pub brightness: f32,
    /// Each word's lift.
    pub lifts: Vec<f32>,
}

impl Summary {
    /// The mean of `all` (none of none).
    pub fn mean(all: &[Summary]) -> Option<Summary> {
        let first = all.first()?;
        let n = all.len() as f32;
        let mut sum = Summary {
            energy: 0.0,
            brightness: 0.0,
            lifts: vec![0.0; first.lifts.len()],
        };
        for s in all {
            sum.energy += s.energy / n;
            sum.brightness += s.brightness / n;
            for (a, b) in sum.lifts.iter_mut().zip(&s.lifts) {
                *a += b / n;
            }
        }
        Some(sum)
    }

    /// The `n` words that fit it best, with their lifts, best first.
    pub fn top(&self, n: usize) -> Vec<(&'static str, f32)> {
        let mut order: Vec<usize> = (0..self.lifts.len()).collect();
        order.sort_by(|&a, &b| self.lifts[b].total_cmp(&self.lifts[a]));
        order
            .into_iter()
            .take(n)
            .map(|i| (words::WORDS[i], self.lifts[i]))
            .collect()
    }
}

/// An embedding as f16s in hex.
fn hex(v: &[f32]) -> String {
    use jodel_tensors::half::f32_to_f16;
    v.iter()
        .map(|&x| format!("{:04x}", f32_to_f16(x)))
        .collect()
}

fn unhex(s: &str) -> Option<Vec<f32>> {
    use jodel_tensors::half::f16_to_f32;
    if s.len() != words::DIM * 4 || !s.is_ascii() {
        return None;
    }
    (0..words::DIM)
        .map(|i| {
            u16::from_str_radix(&s[4 * i..4 * i + 4], 16)
                .ok()
                .map(f16_to_f32)
        })
        .collect()
}

impl Moods {
    /// The moods of `embeddings` (each of length one) of the windows at
    /// `spans` (start, seconds), scored by `table`.
    pub fn of(table: &Table, spans: &[(f32, f32)], embeddings: Vec<Vec<f32>>) -> Moods {
        let windows = spans
            .iter()
            .zip(embeddings)
            .map(|(&(start, seconds), embedding)| {
                let (scores, axes) = table.raw(&embedding);
                Window {
                    start,
                    seconds,
                    scores,
                    axes,
                    embedding,
                }
            })
            .collect();
        Moods {
            table: table.mark(),
            windows,
        }
    }

    /// The moods as their file holds them, the header in front: the words
    /// and axes, then a window a line (its start, length, axes and
    /// cosines) with its embedding on the next (f16s in hex).
    pub fn to_text(&self) -> String {
        let t = table();
        let mut out = format!("table {:016x}\n", self.table);
        let names = |n: Vec<&str>| n.join(" ");
        let _ = writeln!(
            out,
            "words {}",
            names(t.words.iter().map(|w| &*w.name).collect())
        );
        let _ = writeln!(
            out,
            "axes {}",
            names(t.axes.iter().map(|a| &*a.name).collect())
        );
        let _ = writeln!(out, "windows {}", self.windows.len());
        for w in &self.windows {
            let _ = write!(out, "w {:.3} {:.3}", w.start, w.seconds);
            for v in w.axes.iter().chain(&w.scores) {
                let _ = write!(out, " {v:.5}");
            }
            let _ = writeln!(out, "\ne {}", hex(&w.embedding));
        }
        SCHEMA.wrap(&out)
    }

    /// The moods in a file's `text`: none for another schema version, or
    /// one not whole. Scored by another table than this player's (its
    /// words or their embeddings since changed), its windows are scored
    /// again from their embeddings.
    pub fn from_text(text: &str) -> Option<Moods> {
        let t = table();
        let mut lines = SCHEMA.body(text)?.lines();
        let mark = u64::from_str_radix(lines.next()?.strip_prefix("table ")?, 16).ok()?;
        let words: Vec<&str> = lines.next()?.strip_prefix("words ")?.split(' ').collect();
        let axes: Vec<&str> = lines.next()?.strip_prefix("axes ")?.split(' ').collect();
        let count: usize = lines.next()?.strip_prefix("windows ")?.parse().ok()?;
        let mut windows = Vec::with_capacity(count);
        for _ in 0..count {
            let values: Vec<f32> = (lines.next()?.strip_prefix("w ")?.split(' '))
                .map(|v| v.parse().ok().filter(|v: &f32| v.is_finite()))
                .collect::<Option<_>>()?;
            if values.len() != 2 + axes.len() + words.len() {
                return None;
            }
            let embedding = unhex(lines.next()?.strip_prefix("e ")?)?;
            windows.push(Window {
                start: values[0],
                seconds: values[1],
                axes: values[2..2 + axes.len()].to_vec(),
                scores: values[2 + axes.len()..].to_vec(),
                embedding,
            });
        }
        if lines.next().is_some() {
            return None;
        }
        let ours = t
            .words
            .iter()
            .map(|w| w.name.as_str())
            .eq(words.iter().copied())
            && t.axes
                .iter()
                .map(|a| a.name.as_str())
                .eq(axes.iter().copied());
        if mark == t.mark() && ours {
            return Some(Moods {
                table: mark,
                windows,
            });
        }
        let spans: Vec<(f32, f32)> = windows.iter().map(|w| (w.start, w.seconds)).collect();
        let embeddings = windows.into_iter().map(|w| w.embedding).collect();
        Some(Moods::of(t, &spans, embeddings))
    }

    /// What a window says ([`Summary`]).
    pub fn window(&self, w: &Window) -> Summary {
        let t = table();
        let axis = |i: usize| {
            let a = &t.axes[i];
            ((w.axes[i] - a.prior) / a.spread).clamp(-1.0, 1.0)
        };
        Summary {
            energy: axis(0),
            brightness: axis(1),
            lifts: (w.scores.iter().zip(&t.words))
                .map(|(s, word)| s - word.prior)
                .collect(),
        }
    }

    /// What the stretch from `from` to `to` (seconds) says: its windows'
    /// summaries, each weighed by how much of it lies in the stretch; none
    /// where no window does.
    pub fn summary(&self, from: f32, to: f32) -> Option<Summary> {
        let mut total = 0.0;
        let mut sum = Summary {
            energy: 0.0,
            brightness: 0.0,
            lifts: vec![0.0; words::WORDS.len()],
        };
        for w in &self.windows {
            let overlap = (w.start + w.seconds).min(to) - w.start.max(from);
            if overlap <= 0.0 {
                continue;
            }
            let s = self.window(w);
            total += overlap;
            sum.energy += overlap * s.energy;
            sum.brightness += overlap * s.brightness;
            for (a, b) in sum.lifts.iter_mut().zip(&s.lifts) {
                *a += overlap * b;
            }
        }
        (total > 0.0).then(|| Summary {
            energy: sum.energy / total,
            brightness: sum.brightness / total,
            lifts: sum.lifts.iter().map(|v| v / total).collect(),
        })
    }

    /// What the whole song says.
    pub fn song(&self) -> Option<Summary> {
        self.summary(0.0, f32::INFINITY)
    }
}

/// The windows of a song of `samples` at the model's rate: each one's
/// first sample and its length.
pub fn windows(samples: usize) -> Vec<(usize, usize)> {
    let rate = f64::from(clap::RATE);
    let (window, hop) = ((WINDOW * rate) as usize, (HOP * rate) as usize);
    if samples <= window {
        return vec![(0, samples)];
    }
    let mut out: Vec<(usize, usize)> = (0..)
        .map(|k| k * hop)
        .take_while(|&s| s + window <= samples)
        .map(|s| (s, window))
        .collect();
    if out.last().is_some_and(|&(s, _)| s + window < samples) {
        out.push((samples - window, window));
    }
    out
}

/// What the preparation is told as a song's moods come: how many windows
/// are heard of how many, and their summaries so far.
pub type Tell<'a> = &'a mut dyn FnMut(usize, usize, &[Summary]);

/// The audio tower as [`listen`] asks it: the embeddings of a batch of
/// windows' patches.
pub type Hear<'a> = &'a mut dyn FnMut(&[Patches]) -> Result<Vec<Vec<f32>>, String>;

/// The moods of `audio` (mono at the model's rate), its windows' patches
/// made here and heard by `hear` (the audio tower: [`clap::BATCH`] at a
/// time), each batch told to `tell`.
pub fn listen(audio: &[f32], hear: Hear, tell: Tell) -> Result<Moods, String> {
    let t = table();
    let spans = windows(audio.len());
    let rate = clap::RATE as f32;
    let seconds: Vec<(f32, f32)> = (spans.iter())
        .map(|&(s, n)| (s as f32 / rate, n as f32 / rate))
        .collect();
    let mut embeddings = Vec::with_capacity(spans.len());
    let mut said = Vec::with_capacity(spans.len());
    for batch in spans.chunks(clap::BATCH) {
        let clips: Vec<Patches> = (batch.iter())
            .map(|&(s, n)| clap::patches(&audio[s..s + n]))
            .collect();
        let heard = hear(&clips)?;
        if heard.len() != clips.len() {
            return Err(format!(
                "{} embeddings for {} windows",
                heard.len(),
                clips.len()
            ));
        }
        for e in heard {
            let at = embeddings.len();
            let w = Moods::of(t, &seconds[at..=at], vec![e.clone()]);
            said.push(w.window(&w.windows[0]));
            embeddings.push(e);
        }
        tell(embeddings.len(), spans.len(), &said);
    }
    Ok(Moods::of(t, &seconds, embeddings))
}

/// The song at `path` as the model hears it: mono at its rate, from the
/// stems kept in its folder `song` (summed) where they are, else from the
/// file decoded.
pub fn audio_of(song: Option<&Path>, path: &Path) -> Result<Vec<f32>, String> {
    let kept = song.and_then(crate::store::stems::open);
    let mut resampler;
    let mut mono = Vec::new();
    let mut out = Vec::new();
    let mut heard = Vec::new();
    match kept {
        Some(mut file) => {
            resampler = Resampler::new(STEMS_RATE, clap::RATE, 1);
            let mut at = 0;
            while at < file.frames() {
                let stems = file
                    .read(at, STEMS_RATE as usize * 10)
                    .map_err(|e| e.to_string())?;
                let n = stems[jodel_playback::stems::Stem::Bass][0].len();
                if n == 0 {
                    break;
                }
                at += n as u64;
                mono.clear();
                mono.resize(n, 0.0);
                for (_, stem) in stems.iter() {
                    for side in stem {
                        for (m, x) in mono.iter_mut().zip(side) {
                            *m += f64::from(*x) / 2.0;
                        }
                    }
                }
                out.clear();
                resampler.process_f64(&mono, &mut out);
                heard.extend(out.iter().map(|&v| v as f32));
            }
        }
        None => {
            let mut source = jodel_playback::Source::open(path).map_err(|e| e.to_string())?;
            let (rate, channels) = {
                let info = source.info();
                (info.rate, usize::from(info.channels).max(1))
            };
            resampler = Resampler::new(rate, clap::RATE, 1);
            let scale = 1.0 / (jodel_dsp::FULL_SCALE * channels as f64);
            let mut block = Vec::new();
            loop {
                block.clear();
                let frames = source
                    .read_unquantized(&mut block)
                    .map_err(|e| e.to_string())?;
                if frames == 0 {
                    break;
                }
                mono.clear();
                mono.extend(
                    block
                        .chunks_exact(channels)
                        .map(|f| f.iter().sum::<f64>() * scale),
                );
                out.clear();
                resampler.process_f64(&mono, &mut out);
                heard.extend(out.iter().map(|&v| v as f32));
            }
        }
    }
    out.clear();
    resampler.finish_f64(&mut out);
    heard.extend(out.iter().map(|&v| v as f32));
    Ok(heard)
}

/// Whether the moods kept in the song's folder `song` stand by their manifest
/// (read-only: never decodes or re-scores the windows' embeddings); an error
/// where the manifest cannot be read now.
pub fn is_standing(song: &Path) -> std::io::Result<bool> {
    let piece = registry::piece(MOODS);
    let world = SongWorld::of(song);
    Ok(check::standing(piece, &world)?.is_some())
}

/// The moods kept in the song's folder `song`, where they stand by their
/// manifest (made by this maker's version, from this song and this model);
/// an error where they cannot be read now.
pub fn kept(song: &Path) -> std::io::Result<Option<Moods>> {
    let world = SongWorld::of(song);
    let piece = registry::piece(MOODS);
    let Some(kept) = single::standing(song, piece, &MOODS_FILE, None, &world)? else {
        return Ok(None);
    };
    Ok(Moods::from_text(&String::from_utf8_lossy(&kept.bytes)))
}

/// The moods kept in the song's folder `song`, where they stand.
pub fn load(song: &Path) -> Option<Moods> {
    kept(song).ok().flatten()
}

/// `moods` kept in the song's folder `song`, durably, as the song's piece.
pub fn store(song: &Path, moods: &Moods) -> std::io::Result<()> {
    let piece = registry::piece(MOODS);
    let digests = check::digests(piece, &SongWorld::of(song))?;
    let text = moods.to_text();
    single::write(
        song,
        piece,
        &MOODS_FILE,
        &digests,
        text.as_bytes(),
        (None, None),
    )
}

/// The model log of `moods` heard in `took` from `source` (the stems or
/// the file): the model and the maker's version, the windows, and each
/// window's energy, brightness and five best words.
pub fn log_text(moods: &Moods, source: &str, took: std::time::Duration) -> String {
    let mut out = format!(
        "CLAP2-S ({MODEL_FILE}), moods version {VERSION}, {}\nheard from {source} in {:.1} s: {} windows\ntable {:016x}\n\n",
        params(),
        took.as_secs_f64(),
        moods.windows.len(),
        moods.table
    );
    for w in &moods.windows {
        let s = moods.window(w);
        let top: Vec<String> = (s.top(5).iter())
            .map(|(word, lift)| format!("{word} {lift:+.3}"))
            .collect();
        let _ = writeln!(
            out,
            "{:7.1} s  energy {:+.2}  brightness {:+.2}  {}",
            w.start,
            s.energy,
            s.brightness,
            top.join(", ")
        );
    }
    if let Some(s) = moods.song() {
        let top: Vec<String> = (s.top(5).iter())
            .map(|(word, lift)| format!("{word} {lift:+.3}"))
            .collect();
        let _ = write!(
            out,
            "\nthe song: energy {:+.2}, brightness {:+.2}, {}\n",
            s.energy,
            s.brightness,
            top.join(", ")
        );
    }
    out
}

/// The model log written beside the song's moods, through `durable` (a
/// log that cannot be written is noted, nothing more).
pub fn log(song: &Path, text: &str) {
    if let Err(e) = durable::write_atomic(&song.join(LOG), text.as_bytes()) {
        crate::trace::note(format_args!(
            "moods: no model log in {}: {e}",
            song.display()
        ));
    }
}

#[cfg(test)]
mod tests;
