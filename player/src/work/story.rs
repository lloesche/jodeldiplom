//! A song's story planned for the karaoke: the language model's unit of
//! work ([`StoryJob`]). In: the song (its timed lyrics and tags:
//! [`Song`]); out: its plan ([`Plan`]), or why it has none ([`Failure`]);
//! the model it needs: Gemma 4 E4B ([`StoryModel`], as a [`Writer`]),
//! opened, with room for what a plan can use where the card holds it
//! ([`context`], decided once by whoever runs the model's work). The job
//! opens, keeps and lets go of nothing on the GPU but the room for its
//! context, made for each answer and let go after it.
//!
//! The plan is asked in two steps, each a one-turn chat of its own, the
//! model thinking first and drawing its tokens with a seed of its own
//! ([`TEMPERATURE`]): the lyrics split into scenes ([`ask::split`], read by
//! [`crate::core::story::read_split`]), then a prompt for each scene
//! ([`ask::board`], read by [`crate::core::story::read_board`]). A try
//! whose thought or answer is cut off, or whose answer fails its step's
//! checks, is tried again with another seed, [`TRIES`] tries in all; a
//! step that fails them all leaves the song with no story (said why, in
//! the trace and the model's log). Every try's words, seed, thought and
//! answer, and the pictures' prompts, are kept in the song's model log
//! beside its plan ([`log`]). A song with no story can be sung with the
//! game off, on the blurred cover, not in the game
//! ([`crate::core::karaoke::NO_STORY`]).
//!
//! A plan is kept in the song's folder ([`crate::store::song::STORY`],
//! [`crate::store::cache::STORY_PLAN`]), with what made it
//! ([`VERSION`]) and a hash of what it was asked ([`StoryJob::new`]), both
//! compared when it is read: new lyrics, another prompt or another room,
//! and it is planned again. A song whose steps all failed is kept as
//! having none until then. A model that failed is not kept (the song is
//! not to blame: it is tried again).
//!
//! The plan's pictures are drawn by the image model's two jobs
//! ([`draw`]), and every song of the queue is planned, drawn and its
//! scenes taken apart on a thread of its own as a step of its preparation,
//! the models taking turns ([`worker`]).

pub mod draw;
pub mod log;
mod talk;
pub mod worker;

use std::path::{Path, PathBuf};

use jodel_gpu::Gemma;

pub use talk::StoryModel;

use crate::core::prep::Story;
use crate::core::story::{self, ask, Plan, Song};
use crate::store::cache::{self, STORY_PLAN};
use crate::work::stages::plan::{room, MARGIN};
use log::ModelLog;

/// What makes a plan, as the files say it: the model (Gemma 4 E4B-it,
/// its weights) and how its answers are read. A new model, other weights
/// or another reading raise it, and every song is planned again; a new
/// prompt does so by itself (its hash is kept). Versions 1 to 8 asked one
/// long conversation with many rules (a reading of the song, its cast and
/// their looks, follow-up patches); this one asks two plain steps.
pub const VERSION: u32 = 9;

/// The tries a step is asked in at most, each with another seed.
pub const TRIES: usize = 3;

/// The temperature the model draws its tokens at: below 1, as the
/// sampling has no top-k or top-p to cut the unlikeliest tokens off (past
/// a step's 64 likeliest lie some 1e-12 of its chances at 0.6, 1e-6 at 1:
/// measured on a description's step), nearer the greedy answers the
/// two-step prompts were proven with, yet varied from seed to seed.
pub const TEMPERATURE: f32 = 0.6;

/// The longest words a step is given room for (a long song's lines as
/// JSON take some 3 000 tokens).
pub const MOST_PROMPT: usize = 8_192;

/// The most tokens a thought may take, where the context leaves it more
/// (a guard against one that never ends).
pub const MOST_THOUGHT: usize = 12_288;

/// The most tokens an answer may take (16 prompts of a long line each
/// take some 1 500).
pub const MOST_ANSWER: usize = 4_096;

/// What the process holds on the card beside the stages' models at the
/// least (the window, the track playing's stems), where nothing better is
/// known when the context is worked out ([`context`]).
const BESIDE: u64 = 512 << 20;

/// The positions a step can use at most: its words, its thought and its
/// answer at their most, the thought's two specials and one token past.
pub const NEED: usize = MOST_PROMPT + MOST_THOUGHT + MOST_ANSWER + 3;

/// The positions a step takes at most, for the model in the file at
/// `model`: what it can use ([`NEED`]) where the card holds that, else the
/// largest the card's budget holds for the model beside what the stages
/// keep free and what else the process holds ([`room`] with [`BESIDE`]),
/// in steps ([`Gemma::fitting`]). Worked out from the budget as it is now
/// (only the file's header read): whoever runs the model decides it once
/// and keeps it (`worker::GpuModels`).
pub fn context(model: &Path) -> Result<usize, String> {
    let context = Gemma::fitting(model, models_room(), NEED)?;
    crate::trace::note(format_args!(
        "story: a context of {context} positions (the stages keep {} MB free)",
        MARGIN >> 20
    ));
    Ok(context)
}

/// What a story's model may hold on the card in all, from the budget as it
/// is now: the budget less what the stages keep free and what else the
/// process holds ([`room`] with [`BESIDE`]); `None` where the card does not
/// tell its budget. Whoever sizes a model by it decides once and keeps
/// that (the language model's context, the drawer's room).
pub fn models_room() -> Option<u64> {
    jodel_gpu::memory::budget().map(|b| room(b.budget, BESIDE))
}

/// A language model that thinks, then answers, drawing its tokens with a
/// seed.
pub trait Writer {
    /// What the model writes after `words`, a chat of its own in a context
    /// of `context` positions, thinking first, its tokens drawn with
    /// `seed`; `thinking` told as its thought begins. Words too long for
    /// the context are no story for the song ([`Failure::NoStory`]),
    /// anything else the model's own failure ([`Failure::Model`]).
    fn write(
        &self,
        words: &str,
        seed: u32,
        context: usize,
        thinking: &mut dyn FnMut(),
    ) -> Result<Written, Failure>;
}

/// What a writer wrote: its thought and its answer, whether the answer
/// ended by itself (not at a limit), whether it ended still thinking, and
/// its tokens and time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Written {
    /// Its thought.
    pub thought: String,
    /// Its answer (no thought).
    pub answer: String,
    /// It ended by itself.
    pub stopped: bool,
    /// It ended within its thought.
    pub thinking: bool,
    /// The words' tokens.
    pub prompt_tokens: usize,
    /// The thought's tokens.
    pub thought_tokens: usize,
    /// The answer's tokens.
    pub answer_tokens: usize,
    /// How long it took, seconds.
    pub seconds: f64,
}

impl Written {
    /// Why it cannot be read, where it cannot: its thought or its answer
    /// cut off.
    fn cut_off(&self) -> Option<String> {
        if self.thinking {
            return Some(format!(
                "its thought did not end ({} tokens)",
                self.thought_tokens
            ));
        }
        (!self.stopped).then(|| format!("its answer was cut off ({} tokens)", self.answer_tokens))
    }
}

/// Why a song has no plan.
#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    /// Every try of a step failed, or its words are too long for the
    /// context: kept as having no story.
    NoStory(String),
    /// The model failed: not kept.
    Model(String),
}

impl Failure {
    /// Why, in words.
    pub fn why(&self) -> &str {
        match self {
            Failure::NoStory(why) | Failure::Model(why) => why,
        }
    }

    /// Whether it is the song's, kept as having no story. A model's
    /// failure is not.
    pub fn for_good(&self) -> bool {
        matches!(self, Failure::NoStory(_))
    }
}

/// Why a song with no timed sung lines has no plan.
pub const NO_LINES: &str = "the song has no timed sung lines";

/// What a plan is asked with: the writer, its context (positions), the
/// model's log every try is kept in, and what is told each try's thought
/// begun, how each try ended and the prompts once written.
pub struct Asked<'a> {
    /// The language model.
    pub writer: &'a dyn Writer,
    /// Its context.
    pub context: usize,
    /// The song's model log.
    pub log: &'a mut ModelLog,
    /// What is told.
    pub tell: &'a mut dyn FnMut(Story),
}

impl Asked<'_> {
    /// `song`'s plan: its scenes' first lines ([`ask::split`]), then their
    /// prompts ([`ask::board`]), each step tried up to [`TRIES`] times
    /// ([`Asked::step`]). A song with no timed sung line is asked nothing.
    pub fn plan(&mut self, song: &Song) -> Result<Plan, Failure> {
        if song.lines.is_empty() {
            return Err(Failure::NoStory(NO_LINES.into()));
        }
        let lines = song.lines.len();
        let words = ask::split(song);
        let firsts = self.step("scenes", &words, |a| story::read_split(a, lines))?;
        (self.tell)(Story::Words(format!(
            "The song in {} scenes.\n",
            firsts.len()
        )));
        let words = ask::board(song, &firsts);
        let prompts = self.step("prompts", &words, |a| story::read_board(a, firsts.len()))?;
        for (k, p) in prompts.iter().enumerate() {
            (self.tell)(Story::Words(format!("{}. {p}\n", k + 1)));
        }
        Ok(story::plan(&firsts, prompts))
    }

    /// The step `what` asked with `words`, its answer `read`, up to
    /// [`TRIES`] times with a new seed each ([`seed`]); each try kept in
    /// the log with how it ended. No story where every try failed (why the
    /// last did said); a model's failure fails at once.
    fn step<T>(
        &mut self,
        what: &str,
        words: &str,
        read: impl Fn(&str) -> Result<T, String>,
    ) -> Result<T, Failure> {
        let mut why = String::new();
        for k in 1..=TRIES {
            let seed = seed();
            let tell = &mut *self.tell;
            let written = self
                .writer
                .write(words, seed, self.context, &mut || tell(Story::Thinking));
            let written = match written {
                Ok(written) => written,
                Err(failure) => {
                    self.log.failed(what, k, seed, words, failure.why());
                    return Err(failure);
                }
            };
            let read = match written.cut_off() {
                Some(cut) => Err(cut),
                None => read(&written.answer),
            };
            self.log
                .tried(what, k, seed, words, &written, read.as_ref().err());
            match read {
                Ok(read) => return Ok(read),
                Err(failed) => {
                    (self.tell)(Story::Words(format!(
                        "The {what}, try {k} of {TRIES}: {failed}.\n"
                    )));
                    why = failed;
                }
            }
        }
        Err(Failure::NoStory(format!(
            "the {what}: {TRIES} tries failed, the last: {why}"
        )))
    }
}

/// A new seed for a try: random, from the clock and the process's hasher
/// (kept in the log with the try).
fn seed() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    hasher.write_u128(now.map_or(0, |d| d.as_nanos()));
    hasher.finish() as u32
}

/// What is kept for a song: its plan, or that it has none and why.
#[derive(Clone, Debug, PartialEq)]
pub enum Kept {
    /// Its plan.
    Plan(Box<Plan>),
    /// No story, and why.
    NoStory(String),
}

/// The language model's unit of work for a song: its file (the news it
/// tells is of it), the song as the plan is made from it, the song's folder
/// its plan is kept in, and what it is asked (its hash).
#[derive(Clone, Debug)]
pub struct StoryJob {
    path: PathBuf,
    song: Song,
    folder: PathBuf,
    hash: String,
}

impl StoryJob {
    /// The job of planning `song`, of the file `path`, kept in its folder
    /// `folder`; what
    /// it is asked named by the hash of step 1's words, step 2's (its words
    /// before the scenes), the tries, the temperature, the most scenes and
    /// the rooms.
    pub fn new(path: PathBuf, song: Song, folder: PathBuf) -> StoryJob {
        let hash = asked(&ask::split(&song));
        StoryJob {
            path,
            song,
            folder,
            hash,
        }
    }

    /// The song's file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The song's folder.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// What is kept for the song by this [`VERSION`] for what it is asked
    /// now; `None`: it is to be planned.
    pub fn kept(&self) -> Option<Kept> {
        let file = crate::store::mover::locate(&self.file());
        let text = std::fs::read_to_string(file).ok()?;
        from_text(&text, &self.hash).or_else(|| self.kept_before(&text))
    }

    /// A plan kept in `text` for the song's lines as another timing of
    /// its words had them (before a song's lines were the text's alone,
    /// [`story::lines_of`], a line its words had no time for was left
    /// out): what it was asked read back from its model log (the kept one,
    /// else the one before), checked against the hash it was kept by, and
    /// its scenes' first lines found among the song's lines now, in order;
    /// kept again for what it is asked now. None where the log does not
    /// say what it was asked, or its lines are not the song's.
    fn kept_before(&self, text: &str) -> Option<Kept> {
        let body = STORY_PLAN.body(text)?;
        let mut lines = body.lines();
        if lines.next()? != format!("{MADE} {VERSION}") {
            return None;
        }
        let was = lines.next()?.strip_prefix(&format!("{ASKED} "))?.to_owned();
        let plan = crate::store::mover::locate(&self.file());
        let words = [log::EXTENSION, log::PREVIOUS]
            .into_iter()
            .filter_map(|ext| std::fs::read_to_string(plan.with_extension(ext)).ok())
            .find_map(|log| split_asked(&log).filter(|w| asked(w) == was))?;
        let then = ask::lines_of_split(&words, &self.song)?;
        let kept = match from_text(text, &was)? {
            Kept::Plan(mut plan) => {
                let now: Vec<&str> = self.song.lines.iter().map(|l| l.text.as_str()).collect();
                let at = story::lines_among(&then, &now)?;
                for (k, scene) in plan.scenes.iter_mut().enumerate() {
                    scene.first_line = if k == 0 {
                        0
                    } else {
                        *at.get(scene.first_line)?
                    };
                }
                Kept::Plan(plan)
            }
            none => none,
        };
        let file = crate::store::mover::current(&self.file());
        match durable::write_atomic(&file, to_text(&self.hash, &kept).as_bytes()) {
            Ok(()) => crate::trace::note(format_args!(
                "story: {}: its plan kept for its lines as they are now",
                crate::work::song_name(&self.path)
            )),
            Err(e) => crate::trace::note(format_args!("story: {}: {e}", file.display())),
        }
        Some(kept)
    }

    /// The song as the plan is made from it.
    pub fn song(&self) -> &Song {
        &self.song
    }

    /// The song's model log, beside its plan in its folder.
    pub fn log(&self) -> ModelLog {
        ModelLog::new(Some(crate::store::mover::current(&self.file())))
    }

    /// Plans the song with `writer` ([`Asked::plan`]) in a context of
    /// `context` positions, its news told to `tell`, every try kept in its model log ([`StoryJob::log`]), and keeps the
    /// plan, or that it has none where that is the song's
    /// ([`Failure::for_good`]), the log kept with it; nothing where it was
    /// stopped for the song sung.
    pub fn run(
        &self,
        writer: &dyn Writer,
        context: usize,
        tell: &mut dyn FnMut(Story),
    ) -> Result<Plan, Failure> {
        let name = crate::work::song_name(&self.path);
        let mut log = self.log();
        let planned = Asked {
            writer,
            context,
            log: &mut log,
            tell,
        }
        .plan(&self.song);
        for note in log.notes() {
            crate::trace::note(format_args!("story: {name}: {note}"));
        }
        // Stopped for the song sung: nothing kept of it, planned again later.
        if jodel_gpu::pace::Cut::refused_here() {
            crate::trace::note(format_args!("story: {name}: stopped for the song sung"));
            return planned;
        }
        let kept = match &planned {
            Ok(plan) => {
                let key = crate::work::scenes::seed_key(&self.folder);
                let seeds: Vec<u64> = (0..plan.scenes.len())
                    .map(|k| draw::seed(&key, k))
                    .collect();
                log.pictures(plan, &story::spans(&self.song, plan), &seeds);
                Kept::Plan(Box::new(plan.clone()))
            }
            Err(failure) if failure.for_good() => {
                crate::trace::note(format_args!("story: {name}: no story: {}", failure.why()));
                log.none(failure.why());
                Kept::NoStory(failure.why().to_owned())
            }
            Err(failure) => {
                crate::trace::note(format_args!("story: {name}: not kept: {}", failure.why()));
                return planned;
            }
        };
        let text = to_text(&self.hash, &kept);
        let file = crate::store::mover::current(&self.file());
        if let Err(e) = durable::write_atomic(&file, text.as_bytes()) {
            crate::trace::note(format_args!("story: {name}: not kept: {e}"));
        }
        log.keep();
        planned
    }

    /// The file of the song's plan in its folder (whether or not it is
    /// there).
    fn file(&self) -> PathBuf {
        self.folder.join(crate::store::song::STORY)
    }
}

/// What starts the line of what made a kept plan's file.
const MADE: &str = "made story";
/// What starts the line of what it was asked.
const ASKED: &str = "asked";
/// The line before its plan.
const PLAN: &str = "plan";
/// What starts the line of why there is none.
const NONE: &str = "none";

/// What is kept for a song as its file holds it: its header, what made
/// it, the hash of what was `asked`, then `plan` and the plan as JSON, or
/// `none` and why.
pub fn to_text(asked: &str, kept: &Kept) -> String {
    let what = match kept {
        Kept::Plan(plan) => format!("{PLAN}\n{}\n", plan.to_json()),
        Kept::NoStory(why) => format!("{NONE} {}\n", why.replace('\n', " ")),
    };
    STORY_PLAN.wrap(&format!("{MADE} {VERSION}\n{ASKED} {asked}\n{what}"))
}

/// What is kept in a file's `text`, where it was made by this [`VERSION`]
/// for what is `asked`, in this version of the schema; else (another
/// schema, another maker, another ask, a file not read) none.
pub fn from_text(text: &str, asked: &str) -> Option<Kept> {
    let body = STORY_PLAN.body(text)?;
    let (made, rest) = body.split_once('\n')?;
    let (was, rest) = rest.split_once('\n')?;
    if made != format!("{MADE} {VERSION}") || was != format!("{ASKED} {asked}") {
        return None;
    }
    if let Some(json) = rest.strip_prefix(&format!("{PLAN}\n")) {
        return Plan::from_json(json).ok().map(|p| Kept::Plan(Box::new(p)));
    }
    let why = rest.strip_prefix(&format!("{NONE} "))?;
    Some(Kept::NoStory(why.trim_end_matches('\n').to_owned()))
}

/// What a plan is kept by for step 1's `words` ([`ask::split`]): the
/// hash of them, step 2's words before the scenes ([`ask::BOARD`]), the
/// tries, the temperature, the most scenes and the rooms.
fn asked(words: &str) -> String {
    cache::name(&format!(
        "{TRIES} {TEMPERATURE} {} {MOST_THOUGHT} {MOST_ANSWER}\n{}\n{}",
        story::MOST_SCENES,
        words,
        ask::BOARD,
    ))
}

/// Step 1's words as a model `log` has them (its first try's).
fn split_asked(log: &str) -> Option<String> {
    let from = log.find("--- words ---\n")? + "--- words ---\n".len();
    let rest = &log[from..];
    let to = rest.find("\n--- ")?;
    Some(rest[..to].to_owned())
}

#[cfg(test)]
mod tests;
