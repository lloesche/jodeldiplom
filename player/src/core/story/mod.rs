//! The karaoke story's plan: a storyboard Gemma 4 E4B writes for a song in
//! two steps, each a one-turn chat of its own ([`ask`]):
//!
//! 1. the song's sung lines, numbered, split into scenes, one a verse
//!    ([`ask::split`], its answer read by [`read_split`]: each scene's
//!    first line);
//! 2. a prompt for a diffusion model for each scene, given its lines
//!    ([`ask::board`], read by [`read_board`]).
//!
//! The answers' JSON is read forgivingly ([`repair`]: fences, words around
//! it, a comma too many or missing, ...), but an answer is taken whole or
//! not at all: one still unreadable, cut off, or failing a check of its
//! step ([`read_split`], [`read_board`]) is that try's failure, and the
//! step is asked again (`crate::work::story`). A plan keeps each scene's
//! first line and prompt; its time span is the song's as it is now, from
//! its first line's start to the next scene's ([`spans`]), and its picture
//! is its prompt in the house style ([`picture`]). The job that asks, keeps
//! the plan and saves every prompt and answer is `crate::work::story`.

pub mod ask;
pub mod repair;
pub mod same;

use serde_json::Value;

/// The most scenes a song's plan has: more is a split of about one a line.
pub const MOST_SCENES: usize = 16;

/// How long a line with no end is taken to last, seconds.
pub const UNTIMED_LINE_SECONDS: f64 = 5.0;

/// The house style's word, first in every picture's prompt: what its LoRA
/// (merged into the image model at load) was trained to answer to.
pub const TRIGGER: &str = "jdfelt.";

/// A scene's picture's size: wide, as the image model draws it (sides
/// multiples of 16).
pub const SCENE: (usize, usize) = (1344, 768);
const _: () = assert!(SCENE.0.is_multiple_of(16) && SCENE.1.is_multiple_of(16));

/// A song as the plan is made from it: its title, artist, how long it is,
/// and its sung lines with their times. It reads and writes as JSON only
/// so that a song can be given to the end-to-end test.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Song {
    /// Its title.
    pub title: String,
    /// Its artist.
    pub artist: String,
    /// How long it is, seconds.
    pub duration: f64,
    /// Its sung lines, in order.
    pub lines: Vec<Line>,
}

/// A sung line: when it starts and ends (seconds into the song) and its
/// words.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Line {
    /// When it starts.
    pub start: f64,
    /// When it ends.
    pub end: f64,
    /// Its words.
    pub text: String,
}

impl Song {
    /// The song at `path` as its `info` has it (its title and artist, else
    /// the file's name; its length, else the end of its last line) with its
    /// `lyrics`' sung lines ([`lines_of`]): the one way a song is made, by
    /// the story's worker and its checker alike.
    pub fn of(
        info: &crate::store::song::SongInfo,
        path: &std::path::Path,
        lyrics: &jodel_lyrics::Lyrics,
    ) -> Song {
        let title = info.title.clone().unwrap_or_else(|| untitled(path));
        let lines = lines_of(lyrics);
        let last = lines.last().map_or(0.0, |l| l.end);
        Song {
            title,
            artist: info.artist.clone().unwrap_or_default(),
            duration: info.duration_secs.map_or(last, |d| d.max(last)),
            lines,
        }
    }
}

/// What a song with no title tag at `path` is called: its file's name.
pub fn untitled(path: &std::path::Path) -> String {
    (path.file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The sung lines of `lyrics` with their times: neither breaks nor lines
/// wholly in parentheses (backing vocals echo or answer the lead's line),
/// none at all where not one of them has a time. Which lines they are is
/// the text's alone, never its timing's: the story is planned from them
/// ([`ask::split`]), so the words timed anew keep it. Each starts when it
/// starts ([`jodel_lyrics::Line::start`], else when its source synced it;
/// a line with no time where the line before ended, never after the next
/// timed one) and ends with its last word, else when its source has it
/// over ([`jodel_lyrics::scaffold::line_end`]), else at the next line's
/// start, else [`UNTIMED_LINE_SECONDS`] after it starts.
pub fn lines_of(lyrics: &jodel_lyrics::Lyrics) -> Vec<Line> {
    let all = &lyrics.lines;
    let start = |l: &jodel_lyrics::Line| l.start().or(l.synced.map(|s| s.start));
    let sung = |l: &jodel_lyrics::Line| !l.is_break && !l.backing && !l.words.is_empty();
    if !all.iter().any(|l| sung(l) && start(l).is_some()) {
        return Vec::new();
    }
    let mut lines: Vec<Line> = Vec::new();
    for (k, line) in all.iter().enumerate() {
        if !sung(line) {
            continue;
        }
        let next = all[k + 1..].iter().filter(|l| sung(l)).find_map(start);
        let before = lines.last().map_or(0.0, |l| l.end);
        let at = start(line).unwrap_or_else(|| next.map_or(before, |n| before.min(n)));
        let end = (line.words.last().and_then(|w| w.end))
            .or_else(|| jodel_lyrics::scaffold::line_end(all, k))
            .or(next)
            .unwrap_or(at + UNTIMED_LINE_SECONDS)
            .max(at);
        lines.push(Line {
            start: at,
            end,
            text: line.text(),
        });
    }
    lines
}

/// A song's plan: its scenes in order, together taking every line once.
/// It is kept as it reads and writes ([`Plan::to_json`]); its scenes' times
/// are the song's ([`spans`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Its scenes.
    pub scenes: Vec<Scene>,
}

/// A scene: its first line (from 0) and the prompt Gemma wrote for its
/// picture.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    /// Its first line.
    pub first_line: usize,
    /// Gemma's prompt for its picture.
    pub prompt: String,
}

impl Plan {
    /// The plan as the cache keeps it: JSON, laid out for people.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a plan writes as JSON")
    }

    /// A plan kept as `json` ([`Plan::to_json`]).
    pub fn from_json(json: &str) -> Result<Plan, String> {
        serde_json::from_str(json).map_err(|e| e.to_string())
    }
}

/// The plan of its scenes' first lines `firsts` (as [`read_split`] gives
/// them: rising, within the song's lines) and their `prompts`, one each.
pub fn plan(firsts: &[usize], prompts: Vec<String>) -> Plan {
    let scenes = (firsts.iter().zip(prompts))
        .map(|(&first_line, prompt)| Scene { first_line, prompt })
        .collect();
    Plan { scenes }
}

/// Each of `plan`'s scenes' time span in `song`, seconds: from its first
/// line's start (the first scene's from the song's start) to the next
/// scene's, the last one's to the song's end. A first line past the song's
/// lines (lyrics changed under a plan kept, which their hash prevents)
/// starts at the song's end.
pub fn spans(song: &Song, plan: &Plan) -> Vec<(f64, f64)> {
    let texts: Vec<String> = song.lines.iter().map(|l| l.text.clone()).collect();
    spans_onto(song, plan, &texts)
}

/// [`spans`] of `plan`, made from the lines `then`, in `song` as it is
/// timed now: each scene's first line found among the song's timed lines
/// by its words, in order ([`same::place`]: the timer may have changed the
/// text, a chorus sung again written out), each scene's span from that
/// line's start.
pub fn spans_onto(song: &Song, plan: &Plan, then: &[String]) -> Vec<(f64, f64)> {
    let now: Vec<String> = song.lines.iter().map(|l| l.text.clone()).collect();
    let firsts: Vec<usize> = plan.scenes.iter().map(|s| s.first_line).collect();
    let placed = same::place(&firsts, then, &now);
    let start = |k: usize| match k {
        0 => 0.0,
        k => (placed[k].and_then(|at| song.lines.get(at))).map_or(song.duration, |l| l.start),
    };
    (0..plan.scenes.len())
        .map(|k| {
            let from = start(k);
            let to = match k + 1 < plan.scenes.len() {
                true => start(k + 1),
                false => song.duration,
            };
            (from, to.max(from))
        })
        .collect()
}

/// The prompt the image model is given for a scene's picture: the house
/// style's word, then Gemma's `prompt`, nothing else.
pub fn picture(prompt: &str) -> String {
    format!("{TRIGGER} {}", prompt.trim())
}

/// The object of a model's `answer`, read forgivingly ([`repair::json`]):
/// why not, where there is none or it was cut off.
fn object(answer: &str) -> Result<Value, String> {
    repair::json(answer, &mut Vec::new()).map_err(|unreadable| match unreadable {
        repair::Unreadable::NoObject => "no JSON object in the answer".to_owned(),
        repair::Unreadable::CutOff => "the answer's JSON was cut off".to_owned(),
    })
}

/// The scenes' first lines step 1 answered for a song of `lines` lines:
/// its `{"scenes": [{"first_line": n}, ...]}` (a whole number each, one
/// written as a float, `4.0`, or as text taken as it; read forgivingly:
/// [`object`]); refused where the JSON cannot be read, there
/// are no scenes, a first line is no number, out of range or not after the
/// one before, or there are more than [`MOST_SCENES`]. The first scene
/// starts at line 0 whatever it says (the lines before it are its own).
pub fn read_split(answer: &str, lines: usize) -> Result<Vec<usize>, String> {
    let object = object(answer)?;
    let scenes = (object.get("scenes").and_then(Value::as_array))
        .ok_or("no list of scenes in the answer")?;
    if scenes.is_empty() {
        return Err("no scenes".into());
    }
    if scenes.len() > MOST_SCENES {
        return Err(format!("{} scenes, more than {MOST_SCENES}", scenes.len()));
    }
    let mut firsts: Vec<usize> = Vec::new();
    for scene in scenes {
        let first = scene.get("first_line").unwrap_or(scene);
        let n =
            whole(first).ok_or_else(|| format!("a scene's first line is no number: {scene}"))?;
        let n = usize::try_from(n).unwrap_or(usize::MAX);
        if n >= lines {
            return Err(format!("a first line {n} past the song's {lines} lines"));
        }
        if firsts.last().is_some_and(|&last| n <= last) {
            return Err(format!("a first line {n} not after the one before"));
        }
        firsts.push(n);
    }
    firsts[0] = 0;
    Ok(firsts)
}

/// `value` as a whole number at least 0: one, one written as a float with
/// no fraction (`4.0`), or text that reads as one.
fn whole(value: &Value) -> Option<u64> {
    let float = || {
        let f = value.as_f64()?;
        (f >= 0.0 && f.fract() == 0.0 && f <= u64::MAX as f64).then_some(f as u64)
    };
    (value.as_u64())
        .or_else(float)
        .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()))
}

/// The prompts step 2 answered for `scenes` scenes: its `{"prompts":
/// ["...", ...]}` (read forgivingly: [`object`]); refused where the JSON
/// cannot be read, a prompt is no text or empty, or there are not exactly
/// as many as scenes.
pub fn read_board(answer: &str, scenes: usize) -> Result<Vec<String>, String> {
    let object = object(answer)?;
    let prompts = (object.get("prompts").and_then(Value::as_array))
        .ok_or("no list of prompts in the answer")?;
    let prompts: Vec<String> = (prompts.iter())
        .map(|p| match p.as_str().map(str::trim) {
            Some(p) if !p.is_empty() => Ok(p.to_owned()),
            _ => Err(format!("a prompt that is no text: {p}")),
        })
        .collect::<Result<_, _>>()?;
    if prompts.len() != scenes {
        return Err(format!("{} prompts for {scenes} scenes", prompts.len()));
    }
    Ok(prompts)
}

#[cfg(test)]
pub(crate) mod tests;
