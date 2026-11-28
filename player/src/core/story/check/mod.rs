//! A model's answer read as a plan, forgivingly ([`read`]): a small model
//! slips, and its work is never thrown away for a slip. Everything usable
//! is kept, every mending is said ([`Read::notes`], for the trace, to see
//! what to fix in the prompt), and the answer is refused only when nothing
//! is left to draw: no JSON object at all, or not one scene ([`Refused`],
//! with what was mended before).
//!
//! - The JSON is mended first ([`super::repair`]: a trailing comma, a
//!   bracket missing, a quote unescaped, an answer cut off with every
//!   whole scene kept).
//! - A field missing takes its default, one unknown is left out; a count
//!   past its most keeps its first ([`super::rules`]); a number out of its
//!   range is held to it ([`fields`]).
//! - The scenes' lines come from their first lines alone (each runs to the
//!   next one's start), so no line is in no scene or in two; first lines
//!   written by the clock are read as the lines sung then
//!   ([`place::by_the_clock`]): those written as minutes:seconds always,
//!   numbers where two or more are past the last line (within the song's
//!   length) and more scenes go up in order read so. The first
//!   scene starts at line 0; the scenes whose first lines go up in order
//!   (the most of them) stand, and each other one is placed between those
//!   around it, asked of the model where it fits (else left out: its lines
//!   shown by the scene before). The scenes past [`MOST_SCENES`] are
//!   merged into the last kept ([`place`]).
//! - A scene that shows an earlier one again (`same_as`: a line of that
//!   scene, or its place among the scenes where only that is of its
//!   section) draws nothing new; one that names no scene before it is
//!   asked; each one's reading is said.
//! - The characters are the reading's cast, by who they are ([`cast_of`]:
//!   none without one, a Portrait's person, a Story's people and the
//!   narrator): the answer never adds anyone. A character's looks are its
//!   appearance alone (an action, a habit, a prop or an expression in them
//!   left out: [`cast::appearance`]); looks that say no skin tone are asked
//!   again (klein draws a white person otherwise); a scene's cast is who it
//!   lists and who its prompt names besides ([`cast::cast`]).
//! - A character is named as [`super::rules::name`] has it; one without
//!   looks, one named twice, a group (a crowd is no portrait: it stays in
//!   the prompts), and one seen in no scene drawn are left out, and a
//!   scene naming a character no one described keeps its picture without
//!   the name.
//! - Each scene's picture is asked apart, once its scenes are placed for
//!   good and a Story's chorus given its lead ([`Read::placed`],
//!   [`Placed::with_choruses_cast`], [`Placed::pictured`]): one not answered
//!   is drawn from its idea (said with its number); a cast's scene whose
//!   answer neither names nor describes its cast has it put first.
//! - A picture's prompt is followed by the world behind its focal
//!   element, a sentence of its own, and keeps only what can be seen and
//!   nothing written ([`visible`]: each clause of a feeling or an idea, or
//!   of a thing that carries writing, left out, the clauses around it kept;
//!   colour words taken out); one with nothing left is its focal element,
//!   its size and its motifs, else its lines' words. A style, a preset or a
//!   pass no one knows is asked again, then taken as the nearest there is
//!   ([`super::follow`]); a scene of the very words of an earlier one drawn
//!   anew is asked whether it shows that one again.
//! - A cast's storyboard that reads as a portrait session (more than half
//!   of its scenes drawn listing one character in a medium shot or a
//!   close-up, or close-ups, or of one shot: [`super::rules::BOARD`]; the
//!   prompts are asked after, so only the shots and the cast are judged)
//!   is asked to be rewritten, some of them ([`board`]); never refused for
//!   it. A Portrait's one person is its focal element by design: never
//!   asked.
//!
//! What needs the model's judgement is [`Read::questions`]; their answers
//! (or none: the nearest valid choice) are taken with [`Read::settle`]
//! ([`settle`]), and the plan made with [`Read::plan`].

mod board;
mod fields;
mod place;
mod settle;

use serde_json::Value;

pub use self::fields::text_word;
pub use self::fields::visible;
use self::fields::words_of;
use super::cast;
use super::cover::CoverLook;
use super::prompt::Picture;
use super::reading::{Cast, Reading};
use super::repair::{self, list, text};
use super::rules::{MOST_SCENES, PROMPT_WORDS};
use super::shader::Shader;
use super::{Art, Character, Confidence, Plan, Rendering, Rgb, Scene, Shot, Song, Style};

/// Why an answer with nothing to draw is refused.
pub const NOTHING: &str = "nothing to draw";

/// What starts a note that says how something was read (not mended).
pub const READ: &str = "read:";

/// An answer refused (it has nothing to draw): why, and what was mended
/// of it before.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    /// Why.
    pub why: String,
    /// What was mended.
    pub notes: Vec<String>,
}

/// The earlier scene a scene shows again: as the model wrote it (a
/// number: the first line of a scene, a line of it, or its place among
/// the scenes), or settled (its place).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Again {
    /// As written.
    Written(i64),
    /// Settled.
    Scene(usize),
}

impl Again {
    /// The number written (a scene settled: its place).
    fn written(self) -> i64 {
        match self {
            Again::Written(n) => n,
            Again::Scene(k) => k as i64,
        }
    }
}

/// A scene as read, its first line placed.
#[derive(Clone, Debug)]
struct Drafted {
    /// Its place among the scenes as the model wrote them (what a
    /// `same_as` read as a scene's place names).
    at: usize,
    /// Its first line as written (none: none, or no number).
    written: Option<f64>,
    /// Its first line and the scene it shows again where either was
    /// written as a time (minutes:seconds), that time in seconds: for the
    /// lines sung then ([`place::by_the_clock`]).
    times: (Option<f64>, Option<f64>),
    /// Its first line: as written where it stands among the others, else
    /// where it is placed for now.
    first: usize,
    /// Whether its first line stands as written (among the others).
    standing: bool,
    /// Where its first line may go, where it was not the model's (it is
    /// asked).
    bounds: Option<(usize, usize)>,
    /// The earlier scene it shows again.
    same_as: Option<Again>,
    section: String,
    focal: String,
    size: String,
    motifs: Vec<String>,
    /// The living world behind its focal element, a sentence (added to
    /// its prompt).
    world: String,
    shot: Shot,
    characters: Vec<String>,
    prompt: String,
}

/// The art as read.
#[derive(Clone, Debug)]
struct ArtRead {
    knowledge: String,
    confidence: Confidence,
    genre: String,
    era: String,
    palette: Vec<Rgb>,
    motifs: Vec<String>,
    why: String,
}

/// The art's style as read: as written where it is none of them, and its
/// keywords.
#[derive(Clone, Debug)]
struct StyleRead {
    style: Result<Style, String>,
    keywords: String,
}

/// How the plan's pictures are rendered, as read: the cover's look it was
/// asked with, or the style it chose.
#[derive(Clone, Debug)]
enum RenderingRead {
    Cover(CoverLook),
    Style(StyleRead),
}

/// An answer read: everything usable of it, what was mended, and the
/// song's lines it is read for.
#[derive(Clone, Debug)]
pub struct Read {
    reading: Reading,
    characters: Vec<Character>,
    scenes: Vec<Drafted>,
    art: ArtRead,
    rendering: RenderingRead,
    shader: Shader,
    /// The song's lines' words.
    lines: Vec<String>,
    /// The song's length, seconds, and its lines' starts.
    end: f64,
    starts: Vec<f64>,
    /// What was mended, each said.
    pub notes: Vec<String>,
}

/// The plan in a model's `answer` for `song` after its `reading`, read
/// forgivingly (see the module's doc): what it holds, its questions still
/// to settle; refused ([`NOTHING`], why, and what was mended) only where
/// it holds no JSON object or no scene. Its characters are the reading's
/// people alone ([`cast_of`]): the answer never adds one. The pictures are
/// rendered in the `cover`'s look where it was asked with one
/// ([`super::prompt::prompt`]), else in the art's style the answer chose.
pub fn read(
    answer: &str,
    song: &Song,
    (reading, cover): (&Reading, Option<&CoverLook>),
) -> Result<Read, Refused> {
    let mut notes = Vec::new();
    let Some(value) = repair::json(answer, &mut notes) else {
        let why = format!("{NOTHING}: the answer holds no JSON object");
        return Err(Refused { why, notes });
    };
    let field = |key: &str| value.get(key);
    if let Value::Object(top) = &value {
        fields::unknown(top, &fields::FIELDS, "the answer", &mut notes);
    }
    let written = fields::characters(field("characters"), &mut notes);
    let characters = cast_of(written, reading, &mut notes);
    let n = song.lines.len();
    let mut scenes = Vec::new();
    for (k, v) in list(field("scenes")).iter().enumerate() {
        match v {
            Value::Object(f) => scenes.push(fields::scene(f, k, &characters, &mut notes)),
            other => notes.push(format!("scene {k} is no object ({other}): left out")),
        }
    }
    if scenes.is_empty() || n == 0 {
        let why = format!("{NOTHING}: the answer has no scene");
        return Err(Refused { why, notes });
    }
    let starts: Vec<f64> = song.lines.iter().map(|l| l.start).collect();
    let end = (song.lines.iter().map(|l| l.end)).fold(song.duration, f64::max);
    place::by_the_clock(&mut scenes, &starts, end, &mut notes);
    place::place(&mut scenes, n, &mut notes);
    if scenes.len() > MOST_SCENES {
        notes.push(format!(
            "{} scenes: those past the {MOST_SCENES}th merged into it",
            scenes.len()
        ));
        scenes.truncate(MOST_SCENES);
    }
    let art = fields::art(field("art"), &mut notes);
    let rendering = match cover {
        Some(look) => RenderingRead::Cover(look.clone()),
        None => RenderingRead::Style(fields::style(field("art"), &mut notes)),
    };
    let shader = Shader::of(field("shader"), &mut notes);
    Ok(Read {
        reading: reading.clone(),
        characters,
        scenes,
        art,
        rendering,
        shader,
        lines: song.lines.iter().map(|l| l.text.clone()).collect(),
        end,
        starts,
        notes,
    })
}

/// The names a character of the singer goes by: one of a Story's cast
/// beside the reading's people (they are never the singer, who may lead a
/// Story).
const NARRATOR: [&str; 4] = ["narrator", "singer", "i", "me"];

/// `text`'s words as a name is matched to a person: lower case, letters
/// and figures, a plural's last `s` left out.
fn stems(text: &str) -> Vec<String> {
    (text.split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(|w| {
            let w = w.to_lowercase();
            match w.strip_suffix('s').filter(|s| s.len() > 2) {
                Some(s) => s.to_owned(),
                None => w,
            }
        })
        .collect()
}

/// The characters of `written` that are `reading`'s cast, by who they
/// are, each left out said in `notes`: none without a cast; for each of
/// its people the character whose name is in that person's words (the
/// first of equals); for one person, where none is, the first character
/// not the singer, taken as them (said); for a cast of people, the
/// narrator besides. The switches decide who recurs; the answer never adds
/// anyone.
pub fn cast_of(
    written: Vec<Character>,
    reading: &Reading,
    notes: &mut Vec<String>,
) -> Vec<Character> {
    let singer = |c: &Character| NARRATOR.contains(&c.name.as_str());
    let mut kept = vec![false; written.len()];
    if reading.cast != Cast::Nobody {
        for person in &reading.people {
            let words = stems(person);
            let named = (0..written.len()).find(|&k| {
                let name = stems(&written[k].name);
                !kept[k] && !name.is_empty() && name.iter().all(|w| words.contains(w))
            });
            let taken = named.or_else(|| {
                let first = (reading.cast == Cast::OnePerson)
                    .then(|| (0..written.len()).find(|&k| !kept[k] && !singer(&written[k])))
                    .flatten()?;
                notes.push(format!(
                    "the character {:?} taken as the reading's person {person:?}",
                    written[first].name
                ));
                Some(first)
            });
            if let Some(k) = taken {
                kept[k] = true;
            }
        }
        if reading.cast == Cast::People {
            for (k, c) in written.iter().enumerate() {
                kept[k] |= singer(c);
            }
        }
    }
    (written.into_iter().zip(kept))
        .filter_map(|(c, keep)| {
            if !keep {
                notes.push(format!(
                    "the character {:?} is none of the reading's cast ({:?}): left out",
                    c.name,
                    reading.cast.name()
                ));
            }
            keep.then_some(c)
        })
        .collect()
}

/// `prompt` with the `world` behind its focal element after it, a sentence
/// of its own (where the prompt does not hold it already).
fn with_world(prompt: &str, world: &str) -> String {
    let (prompt, world) = (prompt.trim(), world.trim().trim_end_matches('.'));
    if world.is_empty() || prompt.contains(world) {
        return prompt.to_owned();
    }
    let world = capitalised(world);
    match prompt.is_empty() {
        true => format!("{world}."),
        false => format!("{}. {world}.", prompt.trim_end_matches('.')),
    }
}

/// `text` with its first letter upper case.
fn capitalised(text: &str) -> String {
    let mut chars = text.chars();
    (chars.next().into_iter().flat_map(char::to_uppercase))
        .chain(chars)
        .collect()
}

/// Whether `prompt` shows the character `c`: by its name, or by the word
/// its looks say it is ("woman" of "Black woman, early 30s, …").
fn shows(prompt: &str, c: &Character) -> bool {
    let first = c.looks.split(',').next().unwrap_or_default();
    let noun = first.split_whitespace().last().unwrap_or_default();
    cast::names(prompt, &c.name) || (!noun.is_empty() && cast::names(prompt, noun))
}

/// A scene's picture from its focal element, its size and its motifs
/// alone: what a scene whose prompt is missing (or said nothing that can
/// be seen) is drawn from.
fn focal_words(s: &Drafted) -> String {
    let mut parts = vec![s.focal.clone()];
    parts.extend([s.size.clone()].into_iter().filter(|z| !z.is_empty()));
    parts.extend(s.motifs.iter().cloned());
    parts.join(", ")
}

/// A plan's answer read with its scenes placed for good ([`Read::placed`]):
/// their lines final, each shown again resolved. Its pictures are asked
/// apart, then it makes the plan ([`Placed::plan`]).
pub struct Placed(Read);

impl Placed {
    /// The plan with each chorus of a Story drawn without its cast given its
    /// lead (the first character): a Story's people act in most scenes, a
    /// chorus's too (each said).
    pub fn with_choruses_cast(mut self) -> Placed {
        let read = &mut self.0;
        let lead = (read.reading.cast == Cast::People)
            .then(|| read.characters.first().map(|c| c.name.clone()))
            .flatten();
        let Some(lead) = lead else {
            return self;
        };
        for (k, s) in read.scenes.iter_mut().enumerate() {
            let chorus = s.section.to_lowercase().contains("chorus");
            if chorus && s.same_as.is_none() && s.characters.is_empty() {
                s.characters = vec![lead.clone()];
                read.notes
                    .push(format!("scene {k}, a chorus, shows the lead {lead:?}"));
            }
        }
        self
    }

    /// The scenes drawn, whose pictures are asked apart, in order.
    pub fn drawn(&self) -> Vec<usize> {
        self.0.drawn()
    }

    /// The picture of the scene `k` as it is asked apart
    /// ([`super::prompt::scene`]): its lines, its section, the plan's idea
    /// of its focal element, the characters it lists (with their looks),
    /// and the other scenes' focal elements (those pictured already, else
    /// their ideas).
    pub fn picture(&self, k: usize) -> Picture<'_> {
        let read = &self.0;
        let s = &read.scenes[k];
        let (a, b) = read.spans()[k];
        let cast = (s.characters.iter())
            .filter_map(|n| read.characters.iter().find(|c| c.name == *n))
            .collect();
        let others = (read.drawn().into_iter().filter(|&j| j != k))
            .map(|j| read.scenes[j].focal.as_str())
            .filter(|f| !f.is_empty())
            .collect();
        Picture {
            lines: read.lines[a..=b].iter().map(String::as_str).collect(),
            section: &s.section,
            idea: &s.focal,
            cast,
            others,
        }
    }

    /// The picture of the scene `k` in the model's `answer`
    /// ([`super::prompt::scene`]) merged, read forgivingly: its focal
    /// element, size, motifs, world and prompt where the answer has them
    /// (what it lacks stays as the plan has it; no JSON: its idea drawn),
    /// each mending said with the scene's number. A cast's scene shows its
    /// cast: one the answer neither names nor describes is put first in its
    /// prompt (pictures.rs names them by their looks).
    pub fn pictured(&mut self, k: usize, answer: &str) {
        let mut notes = Vec::new();
        let Some(value) = repair::json(answer, &mut notes) else {
            return self.unpictured(k, "its answer holds no JSON");
        };
        let read = &mut self.0;
        let s = &mut read.scenes[k];
        for (field, to) in [
            ("focal", &mut s.focal),
            ("size", &mut s.size),
            ("world", &mut s.world),
            ("prompt", &mut s.prompt),
        ] {
            if let Some(t) = text(value.get(field)).filter(|t| !t.is_empty()) {
                *to = t;
            }
        }
        let motifs = fields::motifs(value.get("motifs"));
        if !motifs.is_empty() {
            s.motifs = motifs;
        }
        let missing: Vec<&str> = (s.characters.iter())
            .filter_map(|n| read.characters.iter().find(|c| c.name == *n))
            .filter(|c| !shows(&s.prompt, c))
            .map(|c| c.name.as_str())
            .collect();
        if read.reading.cast != Cast::Nobody && !missing.is_empty() {
            // The answer's words as written; with none, its idea's.
            let rest = match s.prompt.trim().is_empty() {
                true => capitalised(&focal_words(s)),
                false => s.prompt.trim().to_owned(),
            };
            let who = capitalised(&missing.join(" and "));
            s.prompt = format!("{who} in the foreground. {rest}");
            notes.push(format!("its cast put in its prompt: {:?}", s.prompt));
        }
        (read.notes).extend(
            notes
                .into_iter()
                .map(|n| format!("scene {k}'s picture: {n}")),
        );
    }

    /// The scene `k` whose picture was not asked or not read (`why`): drawn
    /// from its idea, said with its number.
    pub fn unpictured(&mut self, k: usize, why: &str) {
        self.0
            .notes
            .push(format!("scene {k}'s picture: {why}: drawn from its idea"));
    }

    /// The plan (see [`Read::plan`]).
    pub fn plan(self) -> (Plan, Vec<String>) {
        let again: Vec<Option<usize>> = (self.0.scenes.iter())
            .map(|s| match s.same_as {
                Some(Again::Scene(j)) => Some(j),
                _ => None,
            })
            .collect();
        self.0.finished(again)
    }
}

impl Read {
    /// The reading the answer was read after.
    pub fn reading(&self) -> &Reading {
        &self.reading
    }

    /// The scenes placed for good ([`place::for_good`]: their lines are
    /// final), each one shown again resolved (said; one that names no
    /// scene before it drawn anew where it has its own idea, else showing
    /// the nearest earlier scene of its section, else the one before).
    pub fn placed(mut self) -> Placed {
        let scenes = std::mem::take(&mut self.scenes);
        self.scenes = place::for_good(scenes, self.lines.len(), &mut self.notes);
        for k in 0..self.scenes.len() {
            let again = self.resolve(k);
            self.scenes[k].same_as = again.map(Again::Scene);
        }
        Placed(self)
    }
    /// The first and last line of each scene, as placed now.
    fn spans(&self) -> Vec<(usize, usize)> {
        let n = self.lines.len();
        (self.scenes.iter().enumerate())
            .map(|(k, s)| {
                let next = (self.scenes.get(k + 1)).map_or(n, |o| o.first.max(s.first + 1));
                (s.first, next - 1)
            })
            .collect()
    }

    /// The scene a line `line` is in, among the first `before` scenes; none
    /// where it is in none of them (or no line).
    fn scene_of(&self, line: i64, before: usize) -> Option<usize> {
        let line = usize::try_from(line)
            .ok()
            .filter(|&l| l < self.lines.len())?;
        let j = (0..self.scenes.len())
            .rev()
            .find(|&j| self.scenes[j].first <= line)?;
        (j < before).then_some(j)
    }

    /// The earlier scene the scene `k` names to show again, and how it was
    /// read: the scene settled; else the number written read as a line,
    /// where that scene is of the same section; else as a scene's place,
    /// where that one is; else as a line, else as a place, where either is
    /// an earlier scene.
    fn named_again(&self, k: usize) -> Option<(usize, &'static str)> {
        let n = match self.scenes[k].same_as? {
            Again::Scene(j) => return (j < k).then_some((j, "as settled")),
            Again::Written(n) => n,
        };
        let by_line = self.scene_of(n, k);
        let by_place = (0..k).find(|&j| self.scenes[j].at as i64 == n);
        let section = &self.scenes[k].section;
        let same = |j: usize| !section.is_empty() && self.scenes[j].section == *section;
        match (by_line, by_place) {
            (Some(l), _) if same(l) => Some((l, "a line of it")),
            (_, Some(p)) if same(p) => Some((p, "its place among the scenes, of the same section")),
            (Some(l), _) => Some((l, "a line of it")),
            (None, Some(p)) => Some((p, "its place among the scenes")),
            (None, None) => None,
        }
    }

    /// The scene `k` shows again, as it is now: the earlier scene it names
    /// ([`Read::named_again`]; that one's own, where it shows another
    /// again).
    fn shown_again(&self, k: usize) -> Option<usize> {
        let (mut j, _) = self.named_again(k)?;
        while let Some((i, _)) = self.named_again(j) {
            j = i;
        }
        Some(j)
    }

    /// The plan: the scenes placed for good ([`Read::placed`]) and timed
    /// by their first lines; each drawn with a prompt (the world behind its
    /// focal element after it, only what can be seen and nothing written:
    /// [`visible`]; where nothing is left, its idea, size and motifs, else
    /// its lines' words), of [`PROMPT_WORDS`] at most, its cast those it
    /// lists (asked to be in its picture) and those its prompt names; the
    /// characters seen in no scene drawn left out; the style, the preset
    /// and the passes still unknown taken as the nearest; each mending said
    /// in the notes.
    pub fn plan(self) -> (Plan, Vec<String>) {
        self.placed().plan()
    }

    /// The plan of the scenes placed for good, each shown again as `again`
    /// says (see [`Read::plan`]).
    fn finished(mut self, again: Vec<Option<usize>>) -> (Plan, Vec<String>) {
        let spans = self.spans();
        for (k, s) in self.scenes.iter_mut().enumerate() {
            if again[k].is_some() {
                continue;
            }
            s.prompt = with_world(&s.prompt, &s.world);
            let (seen, unseen) = visible(&s.prompt);
            for sentence in unseen {
                self.notes.push(format!(
                    "scene {k}'s prompt says what cannot be seen or asks for writing: {sentence:?} left out"
                ));
            }
            let same = |a: &str, b: &str| a.trim_end_matches('.') == b.trim_end_matches('.');
            if !same(&seen, &s.prompt) && !seen.is_empty() {
                self.notes
                    .push(format!("scene {k}'s prompt as seen: {seen:?}"));
            }
            s.prompt = seen;
            if s.prompt.is_empty() {
                let (a, b) = spans[k];
                s.prompt = match s.focal.is_empty() {
                    true => words_of(&self.lines[a..=b]),
                    false => focal_words(s),
                };
                self.notes.push(format!(
                    "scene {k} has no prompt: drawn from {:?}",
                    s.prompt
                ));
            }
            let words: Vec<String> = s.prompt.split_whitespace().map(str::to_owned).collect();
            if words.len() > PROMPT_WORDS.most {
                s.prompt = words[..PROMPT_WORDS.most].join(" ");
                self.notes.push(format!(
                    "scene {k}'s prompt of {} words: its first {} kept",
                    words.len(),
                    PROMPT_WORDS.most
                ));
            }
            // Those listed were asked to be in its picture: they stay, named
            // or not; one its prompt names besides is seen too (said).
            let named = cast::cast(&s.prompt, &s.characters, &self.characters).0;
            for name in named.iter().filter(|n| !s.characters.contains(n)) {
                self.notes.push(format!(
                    "scene {k}: {name:?} is in its prompt but was not listed: seen"
                ));
            }
            s.characters = (self.characters.iter())
                .map(|c| &c.name)
                .filter(|n| s.characters.contains(n) || named.contains(n))
                .cloned()
                .collect();
        }
        let seen: Vec<&String> = (self.scenes.iter().zip(&again))
            .filter(|(_, a)| a.is_none())
            .flat_map(|(s, _)| &s.characters)
            .collect();
        let (seen, unseen): (Vec<Character>, Vec<Character>) =
            (std::mem::take(&mut self.characters))
                .into_iter()
                .partition(|c| seen.contains(&&c.name));
        for c in unseen {
            self.notes.push(format!(
                "the character {:?} is seen in no scene drawn: left out",
                c.name
            ));
        }
        self.characters = seen;
        let rendering = match self.rendering.clone() {
            RenderingRead::Cover(look) => Rendering::Cover(look),
            RenderingRead::Style(read) => Rendering::Style {
                style: read.style.unwrap_or_else(|written| {
                    let style = self.nearest_style("");
                    self.notes
                        .push(format!("the style {written:?} taken as {:?}", style.name()));
                    style
                }),
                keywords: read.keywords,
            },
        };
        let look = (self.shader).to_look(&self.art.why, &self.art.genre, &mut self.notes);
        let end = self.end;
        let starts: Vec<f64> = (self.scenes.iter().enumerate())
            .map(|(k, s)| if k == 0 { 0.0 } else { self.starts[s.first] })
            .collect();
        let scenes = (self.scenes.into_iter().enumerate())
            .map(|(k, s)| Scene {
                first_line: spans[k].0,
                last_line: spans[k].1,
                from: starts[k],
                to: starts.get(k + 1).copied().unwrap_or(end),
                same_as: again[k],
                section: s.section,
                focal: s.focal,
                size: s.size,
                motifs: s.motifs,
                shot: s.shot,
                characters: s.characters,
                prompt: s.prompt,
            })
            .collect();
        let a = self.art;
        let plan = Plan {
            reading: self.reading,
            characters: self.characters,
            scenes,
            art: Art {
                knowledge: a.knowledge,
                confidence: a.confidence,
                genre: a.genre,
                era: a.era,
                palette: a.palette,
                motifs: a.motifs,
                why: a.why,
            },
            rendering,
            look,
        };
        (plan, self.notes)
    }

    /// The scene `k` shows again, for good (see [`Read::plan`]), its
    /// reading said in the notes: the earlier scene it names; one naming
    /// none before it with a prompt of its own drawn anew, else the nearest
    /// earlier scene of its section, else the one before.
    fn resolve(&mut self, k: usize) -> Option<usize> {
        let again = self.scenes[k].same_as?;
        if let (Some(j), Some((_, how))) = (self.shown_again(k), self.named_again(k)) {
            self.notes.push(format!(
                "{READ} scene {k} shows scene {j} again (same_as {} read as {how})",
                again.written()
            ));
            return Some(j);
        }
        let s = &self.scenes[k];
        if k == 0 || !s.prompt.is_empty() || !s.focal.is_empty() {
            self.scenes[k].same_as = None;
            self.notes.push(format!(
                "scene {k} shows no scene before it again: drawn anew"
            ));
            return None;
        }
        let drawn = |j: &usize| self.scenes[*j].same_as.is_none();
        let section = (0..k)
            .rev()
            .filter(drawn)
            .find(|&j| self.scenes[j].section == s.section);
        let j = section.or_else(|| (0..k).rev().find(drawn)).unwrap_or(0);
        self.scenes[k].same_as = Some(Again::Scene(j));
        self.notes.push(format!(
            "scene {k} shows no scene before it again, and has no prompt: it shows scene {j} again"
        ));
        Some(j)
    }
}
