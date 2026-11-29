//! The karaoke story's plan: what a language model (Gemma 4 E4B, greedy,
//! so the same song always gives the same plan) writes for a song from
//! its timed lyrics and its tags, read into a [`Plan`]:
//!
//! - first the reading of the lyrics ([`reading`]): what the song is
//!   really about, its central images, its mood from start to end, its
//!   people and places, and its kind of song, which code turns into two
//!   switches: who recurs in the pictures (a Story's people, a Portrait's
//!   one person, else no one) and whether the world behind them is real
//!   or imagined;
//! - then, in the same conversation and one JSON answer, the scenes as the
//!   song moves (a new section, a new image in the words: as many as the
//!   song needs), each from its first line to the next one's (its time
//!   span is theirs), with its idea in a few words, a cast's scene with
//!   who is in it and its shot, and the cast's looks (their ethnicity and
//!   skin tone said outright, the most specific source deciding: the
//!   lyrics, a known story, the artist and the cover's people, the song's
//!   world, the genre last); a section that comes back shows its earlier
//!   scene again; no art and no colours (every picture is drawn in the
//!   house style, [`pictures`]) and no shaders over the pictures (the
//!   looks are the themes' and the Shader tab's, never the model's);
//! - last, each scene's picture asked in a conversation of its own
//!   ([`prompt::scene`]): one focal element taken from its own lines and
//!   named precisely, its size in the frame, two or three motifs from the
//!   lines, a whole living world behind it, real or imagined as the switch
//!   says, in a picture prompt of visible things only (no feelings, no
//!   colours: the house style sets them, no writing, ever, no lines
//!   quoted); a cast's scene shows its cast
//!   acting, and its other people, crowds too, are of the song's own world:
//!   who they are (their ethnicity and skin tone) is decided once in the
//!   plan (its `people`), and each picture says only whether it shows any
//!   (and who, where its lines make them someone else), a sentence of its
//!   prompt only where it has any.
//!
//! A cast's song with too few scenes of no one (fewer than
//! [`rules::BREATHERS`] says) is asked which of the cast's scenes have
//! lines about a place, a thing or the weather, and those show no one
//! ([`check`]).
//!
//! What the model is asked is [`reading::ask`], [`prompt::prompt`] and
//! [`prompt::scene`], every count in it from [`rules`]; its answers are
//! read forgivingly ([`check::read`], its JSON
//! mended by [`repair`]): every slip is mended and said, nothing usable
//! thrown away, and what needs the model's judgement (a scene's first line
//! that fits nowhere, looks without a skin tone, ...) is asked once more in
//! the same conversation, a small patch for answer ([`follow`]); the
//! answer is refused only when nothing is left to draw. While it writes,
//! the prose of it (what the song is about, the characters, each scene's
//! idea) is told as it comes ([`prose::Prose`]). The job that asks it,
//! keeps its plan and tells the preparation view is `crate::work::story`.
//!
//! Who the song's artist is, as far as the model knows, is asked before
//! the plan, apart ([`artist`]): the anchor of the narrator's and the
//! song's people's heritage, outranking the cover's guess.
//!
//! Every picture is drawn in the house style, felt and clay miniature
//! ([`pictures`]), whatever the song: nothing of its cover's look or
//! colours. Who is on the cover is asked of the model before the plan
//! ([`cover`]), for the cast's looks only (the narrator looks like the
//! artist where the lyrics do not say otherwise).
//!
//! What the image model is asked for the plan's pictures (a portrait of
//! each character, then each scene with those portraits as its reference
//! pictures) is [`pictures::pictures`]; the job that draws them is
//! `crate::work::story::draw`.

pub mod artist;
pub mod cast;
pub mod check;
pub mod cover;
pub mod follow;
pub mod pictures;
pub mod prompt;
pub mod prose;
pub mod reading;
pub mod repair;
pub mod rules;

/// A song as the plan is made from it: its title, artist and album, the
/// tags of its file that say something of it (no technical ones), how
/// long it is, and its sung lines with their times. It reads and writes
/// as JSON only so that a song can be given to the end-to-end test.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Song {
    /// Its title.
    pub title: String,
    /// Its artist.
    pub artist: String,
    /// Its album.
    #[serde(default)]
    pub album: String,
    /// Its file's tags that say something of it, as (name, value).
    #[serde(default)]
    pub tags: Vec<(String, String)>,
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

/// The tags of a file a plan is told of (ASCII case ignored): what says
/// something of the song, its era or its mood; none of the technical ones
/// (encoders, rates, numbers on the disc).
const TELLING_TAGS: &[&str] = &[
    "albumartist",
    "album artist",
    "date",
    "year",
    "originaldate",
    "originalyear",
    "genre",
    "style",
    "mood",
    "composer",
    "lyricist",
    "label",
    "organization",
    "publisher",
    "copyright",
    "comment",
    "description",
];

/// The longest tag value told, in characters.
const TAG_CHARS: usize = 200;

impl Song {
    /// The song of `info` (its title, artist and album, else the file's
    /// name; its telling tags, each once; its length, else the end of its
    /// last line) with its `lyrics`' sung lines ([`lines_of`]).
    pub fn of(info: &jodel_playback::TrackInfo, lyrics: &jodel_lyrics::Lyrics) -> Song {
        let tags = &info.tags;
        let title = tags.title.clone().unwrap_or_else(|| {
            (info.path.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        let mut told: Vec<(String, String)> = Vec::new();
        for (name, value) in &tags.all {
            let value = value.trim();
            let telling = TELLING_TAGS.iter().any(|t| t.eq_ignore_ascii_case(name));
            let new = !told.iter().any(|(n, _)| n.eq_ignore_ascii_case(name));
            if telling && new && !value.is_empty() {
                told.push((name.to_lowercase(), value.chars().take(TAG_CHARS).collect()));
            }
        }
        let lines = lines_of(lyrics);
        let last = lines.last().map_or(0.0, |l| l.end);
        Song {
            title,
            artist: tags.artist.clone().unwrap_or_default(),
            album: tags.album.clone().unwrap_or_default(),
            tags: told,
            duration: info.duration().map_or(last, |d| d.as_secs_f64().max(last)),
            lines,
        }
    }
}

/// The sung lines of `lyrics` with their times: neither breaks nor lines
/// wholly in parentheses (backing vocals echo or answer the lead's line,
/// and the story is the lead's: numbered for the model they would take
/// scenes of their own), nor lines with no time at all. Each starts when
/// it starts ([`jodel_lyrics::Line::start`], else when its source synced
/// it) and ends with its last word, else when its source has it over
/// ([`jodel_lyrics::scaffold::line_end`]), else at the next line's start,
/// else [`rules::UNTIMED_LINE_SECONDS`] after it starts.
pub fn lines_of(lyrics: &jodel_lyrics::Lyrics) -> Vec<Line> {
    let all = &lyrics.lines;
    let start = |l: &jodel_lyrics::Line| l.start().or(l.synced.map(|s| s.start));
    let sung = |l: &jodel_lyrics::Line| !l.is_break && !l.backing && !l.words.is_empty();
    let mut lines = Vec::new();
    for (k, line) in all.iter().enumerate() {
        let Some(at) = start(line).filter(|_| sung(line)) else {
            continue;
        };
        let next = all[k + 1..].iter().filter(|l| sung(l)).find_map(start);
        let end = (line.words.last().and_then(|w| w.end))
            .or_else(|| jodel_lyrics::scaffold::line_end(all, k))
            .or(next)
            .unwrap_or(at + rules::UNTIMED_LINE_SECONDS)
            .max(at);
        lines.push(Line {
            start: at,
            end,
            text: line.text(),
        });
    }
    lines
}

/// A song's plan, read from the model's answers: its reading (what the
/// song is about, its kind and the two switches made of it), its
/// characters (only where the switches give a cast) and its scenes in order
/// (together taking every line once, each with its time span, at most
/// [`rules::MOST_SCENES`]). It is kept as it reads and writes
/// ([`Plan::to_json`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// The reading of its lyrics.
    pub reading: reading::Reading,
    /// Who is in it.
    pub characters: Vec<Character>,
    /// Its scenes.
    pub scenes: Vec<Scene>,
}

/// A character: its name (how the scenes and the prompts name it) and how
/// it looks, the same in every picture (its ethnicity and skin tone said
/// outright: klein draws a white person otherwise).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Character {
    /// Its name.
    pub name: String,
    /// How it looks.
    pub looks: String,
}

/// A scene: the lines it takes (first and last, from 0), its time span (from its first line's
/// start, the first scene's from the song's start, to the next scene's
/// start, the last one's to the song's end), the earlier scene whose
/// picture it shows again (a section that comes back: nothing new drawn
/// for it), the song's section it is in, its focal element (a visible
/// thing named precisely, from its own lines), the focal element's size in
/// the frame, the motifs around it, its shot (a cast's storyboard only),
/// the characters seen (those its prompt names) and its picture's prompt.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Scene {
    /// Its first line.
    pub first_line: usize,
    /// Its last line.
    pub last_line: usize,
    /// When it starts, seconds into the song.
    pub from: f64,
    /// When it ends.
    pub to: f64,
    /// The earlier scene it shows again (its place among the scenes: one
    /// drawn, never one shown again itself), none where it is drawn.
    pub same_as: Option<usize>,
    /// The song's section (verse 1, chorus, ...).
    pub section: String,
    /// Its focal element.
    pub focal: String,
    /// The focal element's size in the frame.
    pub size: String,
    /// The motifs around it.
    pub motifs: Vec<String>,
    /// Its shot.
    pub shot: Shot,
    /// The characters seen, by name.
    pub characters: Vec<String>,
    /// Its picture's prompt for the image model.
    pub prompt: String,
}
/// How near a scene's camera is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Shot {
    /// The whole place.
    Wide,
    /// People from the waist up.
    Medium,
    /// A face, a hand, a thing.
    CloseUp,
}

impl Shot {
    /// Its name, as the model writes it.
    pub fn name(self) -> &'static str {
        match self {
            Shot::Wide => "wide",
            Shot::Medium => "medium",
            Shot::CloseUp => "close-up",
        }
    }

    /// The words that tell the image model how near the camera is.
    pub fn words(self) -> &'static str {
        match self {
            Shot::Wide => "wide shot of the whole place, any people small in it",
            Shot::Medium => "medium shot",
            Shot::CloseUp => "close-up",
        }
    }
}

impl Plan {
    /// The character named `name`.
    pub fn character(&self, name: &str) -> Option<&Character> {
        self.characters.iter().find(|c| c.name == name)
    }

    /// The plan as the cache keeps it: JSON, laid out for people.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a plan writes as JSON")
    }

    /// A plan kept as `json` ([`Plan::to_json`]).
    pub fn from_json(json: &str) -> Result<Plan, String> {
        serde_json::from_str(json).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
pub(crate) mod tests;
