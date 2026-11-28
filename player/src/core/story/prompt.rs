//! What the model is asked for a song's plan, after its reading
//! ([`super::reading`]) in the same conversation ([`prompt`]): the
//! reading's intent, images and arc, its kind and what its pictures show,
//! who recurs and the world behind every picture (its two switches); the
//! numbered lines with their times; the scenarios (a new scene where the
//! song moves, as many as it needs; a section that comes back showing its
//! earlier scene again; each new scene's idea in a few words, from its own
//! lines); with a cast its storyboard and its looks, each character's
//! ethnicity and skin tone said outright, the most specific source
//! deciding (the lyrics, a known story, the artist and the cover's people,
//! the song's world, the genre last); then the art from the file's tags,
//! what the model knows of the artist and the song, and the scenes it has
//! just written (no art style where the song has a cover: its pictures
//! take the cover's look, [`super::cover`]), then the shaders from the
//! looks' catalogue in brief ([`jodel_looks::catalogue::brief`]), and the
//! answer's JSON laid out field by field. Then each scene's picture is
//! asked apart ([`scene`]): one focal element from its own lines, named
//! precisely as the song's era and setting has it, its size in the frame,
//! two or three motifs, a whole living world behind it; only visible
//! things, no colours, no writing. Every count it asks for is
//! [`super::rules`]'s; the most scenes a plan has is never said (a number
//! would anchor the model). What reaches klein is asked in English.
//!
//! The prompts are made the same way every time for the same song and
//! reading, so the same song always gives the same plan.
use std::fmt::Write as _;

use jodel_looks::catalogue;

use super::cover::CoverLook;
use super::reading::{Cast, Reading, World};
use super::rules::{self, CHARACTERS, KEYWORDS, MOOD, MOTIFS, PALETTE, PROMPT_WORDS};
use super::{Character, Song, Style};

/// How the model is told of the cover's look its pictures take: its
/// `medium` line in parentheses where it has one.
pub fn cover_rule(medium: &str) -> String {
    let named = match medium.is_empty() {
        true => String::new(),
        false => format!(" ({medium})"),
    };
    format!(
        "- The pictures are drawn in the look of the song's cover{named}: there is no art style \
         to choose."
    )
}

/// Who recurs, as the plan is told: the cast's words and its rule.
fn cast_words(reading: &Reading) -> (String, String) {
    let people = reading.people.join("; ");
    match reading.cast {
        Cast::People => (
            format!("these people, recurring with fixed looks: {people}"),
            "A storyboard: in most scenes, a chorus's too, the characters (by their names) do \
             what the lines tell, in places, with varied shots (wide, medium, close-up); their \
             looks are fixed. Every person of the cast above is a character. Nobody else recurs."
                .to_owned(),
        ),
        Cast::OnePerson => (
            format!(
                "this one person only, recurring with fixed looks as the focal element: {people}"
            ),
            "The one person (by their name) is the focal element, with fixed looks, in changing \
             settings and poses."
                .to_owned(),
        ),
        Cast::Nobody => (
            "none: no recurring people, nobody acting out the lines; a face or figure only as a \
             decorative motif or as tiny far figures"
                .to_owned(),
            "No recurring people and no couple; never \"the narrator\", \"the lover\", \"you\" or \
             \"I\"."
                .to_owned(),
        ),
    }
}

/// The world behind every picture, as the plan is told.
fn world_words(reading: &Reading) -> String {
    match reading.world {
        World::Real => {
            let places = match reading.places.is_empty() {
                true => String::new(),
                false => format!(": {}", reading.places.join("; ")),
            };
            format!(
                "the song's real world{places}: its real streets, buildings, landscape and tiny \
                 generic figures"
            )
        }
        World::Imagined => "an imagined world: far landscapes, tiny buildings and tiny figures, \
                            winding paths, strange structures"
            .to_owned(),
    }
}

/// The rule of a new scene's focal element in the plan: its idea in a few
/// words, from its own lines (its picture is asked apart: [`scene`]).
const FOCAL_RULE: &str =
    "- Each new scene's \"focal\": in a few words, in English, the one visible \
    thing, place, being or image of that scene's own lines that its picture shows, named as \
    precisely as the words allow, never a stock symbolic prop the words do not name, never one \
    an earlier scene has. Nothing that carries writing.\n";

/// The rules of one picture: its focal element taken from its lines, its
/// size, its motifs, the living world behind it, only what can be seen,
/// no colours, no writing, in English.
const PICTURE_RULES: &str = "- ONE focal element: a precisely named visible thing taken from \
    these lines, as this song's era and setting has it (never a vague word such as path, thing, \
    open, night, object, place, shape, sky or tears, never a stock symbolic prop the words do not \
    name), with its size in the frame (\"fills the frame\", \"half the frame\", \"a third\", \
    \"small in a vast space\").\n- 2 to 3 visible motifs from the words around it.\n- Behind it a \
    living world: places, tiny people or creatures doing things, weather and light. Never \
    barren, empty or desolate land unless the words say so.\n- Describe only what can be seen. \
    No feelings and no abstract words: never \"feeling\", \"suggesting\", \"sense of\", \"hope\", \
    \"journey\", \"passage of time\", \"uncertainty\", \"symbol\", \"representation\", \
    \"metaphor\".\n- Never name colours, the art style, the medium or an art movement. No text, \
    letters, words, inscriptions or logos in the picture: no shop signs, street signs, \
    billboards or storefront names. Never use the words photo, photograph, film still, candid, \
    realistic or camera. Write every field in English, whatever the language of the lines.\n";
/// The rules of the cast's looks: only where the switches give a cast
/// (no scene ever gains people by them), the people on the cover
/// (`people`, as the model saw them) for the narrator's.
fn looks_rule(people: &[String]) -> String {
    let cover = match people.is_empty() {
        true => String::new(),
        false => format!(" (the cover shows: {})", people.join("; ")),
    };
    format!(
        "- \"characters\": the cast above, {characters}, each one single person described once \
         with fixed looks, appearance only (gender, age, build, face, hair, clothes), each their \
         own (no two alike), so every picture can repeat them: never an action, a habit, a \
         prop, an expression or a pose in the looks, written in English. Every character's \
         looks say their ethnicity and skin tone outright. For each character the most \
         specific of these decides: what the lyrics say of that person; then a known person \
         or story the song is about (what you know of it); then the artist and \
         the people on the cover{cover}, mainly for the narrator, who looks like the artist \
         unless the lyrics say otherwise; then the song's own world (its places, its era, its \
         scene); the genre only as a weak tiebreak, never alone. A name is {name} taken from \
         its person's words in the cast above (the narrator: \"narrator\").\n- A scene's \
         \"characters\": the names of the characters it shows doing what its lines tell; \
         \"shot\": \"wide\", \"medium\" or \"close-up\", varied.\n",
        characters = CHARACTERS.said(),
        name = rules::NAME,
    )
}

/// The art and the shaders, asked once the scenes are written: from
/// `song`'s tags, what the model knows, and the scenes; an art style
/// asked only where there is no `cover`'s look.
fn art_and_shaders(song: &Song, cover: Option<&CoverLook>) -> (String, &'static str) {
    let mut about = vec![format!("title: {}", song.title)];
    if !song.artist.is_empty() {
        about.push(format!("artist: {}", song.artist));
    }
    if !song.album.is_empty() {
        about.push(format!("album: {}", song.album));
    }
    for (name, value) in &song.tags {
        about.push(format!("{name}: {value}"));
    }
    let styles: Vec<String> = (Style::ALL.iter())
        .map(|s| format!("\"{}\"", s.name()))
        .collect();
    let style_rules = match cover {
        Some(look) => format!("{}\n", cover_rule(look.medium())),
        None => format!(
            "- \"style\": exactly one of {}. Pick the one that fits the artist, the genre, the era \
             and the mood best, and be bold: every song should look strongly different.\n- \
             \"style_keywords\": {} for the image generator (medium, lighting, texture, era); \
             never text, lettering or posters.\n",
            styles.join(", "),
            KEYWORDS.said()
        ),
    };
    let style_fields = match cover {
        Some(_) => "",
        None => " \"style\": \"...\", \"style_keywords\": \"...\",",
    };
    let words = format!(
        r##"THE ART comes once every scene is written: from the file's tags, what you yourself know of the artist, the album and the song (their visual identity, the era, the genre, the mood), and the scenes above.
The file's tags:
{about}
First say what you know of them and how sure you are. If you are sure, lean on it; if not, say so and go by the tags and the words. Do not invent facts.
{style_rules}- "palette": {palette} as "#rrggbb". "motifs": {motifs}.

THE SHADER, the very last: the shaders drawn over the pictures, from the catalogue below.
- "preset": the one id of the preset that fits the genre, the era and the mood best, exactly as the catalogue quotes it.
- "add": passes the preset has not, to add after its passes, in order; may be empty.
- "knobs": a few knobs moved, of the preset's passes or those added, pass by pass, each to a number within its range, such as {{"grain": {{"amount": 0.5}}}}; may be empty.
- "drive": what in the music moves a knob (or a pass's "mix") of those passes: each a pass, one of its knobs, a driver and an amount from -1 to 1, such as [{{"pass": "grain", "knob": "amount", "by": "bass", "amount": 0.6}}]; may be empty.
- "mood": {mood}.

{brief}"##,
        about = about.join("\n"),
        palette = PALETTE.said(),
        motifs = MOTIFS.said(),
        mood = MOOD.said(),
        brief = catalogue::brief(),
    );
    (words, style_fields)
}

/// The art's and the shaders' fields of the answer's JSON, after its
/// scenes.
fn art_fields(style_fields: &str) -> String {
    format!(
        r##" "art": {{"knowledge": "what you know, 1 to 3 sentences", "confidence": "high, medium or low", "genre": "...", "era": "...",{style_fields} "palette": ["#rrggbb"], "motifs": ["..."], "why": "one sentence on why this art"}},
 "shader": {{"preset": "an id", "add": [], "knobs": {{}}, "drive": [], "mood": ["..."]}}}}"##
    )
}

/// " by <artist>", where `song` names one.
pub(super) fn by(song: &Song) -> String {
    match song.artist.is_empty() {
        true => String::new(),
        false => format!(" by {}", song.artist),
    }
}

/// What the model is asked for `song`'s plan after its `reading` (the
/// people of its `cover`'s picture, as the model saw them, for the cast's
/// looks): with the `cover`'s look its pictures take, said
/// ([`cover_rule`]); else an art style and its keywords asked.
pub fn prompt(
    song: &Song,
    reading: &Reading,
    (cover, people): (Option<&CoverLook>, &[String]),
) -> String {
    let mut numbered = String::new();
    for (k, line) in song.lines.iter().enumerate() {
        let _ = writeln!(numbered, "{k}. [{}] {}", clock(line.start), line.text);
    }
    let (cast_text, cast_rule) = cast_words(reading);
    let cast = reading.cast != Cast::Nobody;
    let (looks, characters, scene_cast) = match cast {
        true => (
            looks_rule(people),
            "\n \"characters\": [{\"name\": \"...\", \"looks\": \"...\"}],",
            " \"shot\": \"wide\", \"characters\": [],",
        ),
        false => (String::new(), "", ""),
    };
    let (art, style_fields) = art_and_shaders(song, cover);
    format!(
        r##"You plan the pictures of an illustrated karaoke video of "{title}"{by}: still pictures, one after another, shown while the lines are sung, with a look of their own over them. Write one JSON answer: first the scenes, then the art, then its shaders.

THE SCENES come from the lyrics and your reading of them.
What the song is about: {about}
The song's central images, the thread through all pictures: {images}
The mood from start to end: {arc}
Its kind of song: {kind}. What its pictures show: {what}
Cast: {cast_text}
World behind every picture: {world}

The lyrics, numbered lines with the time each starts at, minutes:seconds (the song lasts {length}):
{numbered}
Rules for the scenes:
- A new scene starts where the song moves: a new section, a new image in the words. Plan as many scenes as the song needs, no more. A scene shows from its first line until the next scene starts; the first starts at line 0. "first_line": the number of its first line; "section": the song's section (verse 1, chorus, ...).
- A section that comes back (a chorus sung again, a refrain) shows its earlier scene again: give it "same_as", the first_line of that earlier scene, and nothing new is drawn for it.
{rules}- {cast_rule}
{looks}
{art}
Answer only JSON, in this order (the scenes below show the form only; yours come from this song):
{{{characters}
 "scenes": [{{"first_line": 0, "section": "verse 1",{scene_cast} "focal": "..."}},
            {{"first_line": 4, "section": "chorus",{scene_cast} "focal": "..."}},
            {{"first_line": 12, "section": "chorus", "same_as": 4}}],
{art_fields}"##,
        title = song.title,
        by = by(song),
        about = reading.about,
        images = reading.images.join("; "),
        arc = reading.arc,
        kind = reading.kind(),
        what = reading.category.what(),
        world = world_words(reading),
        length = clock(song.duration),
        rules = FOCAL_RULE,
        art_fields = art_fields(style_fields),
    )
}

/// One scene's picture as it is asked ([`scene`]): its lines, its
/// section, the plan's idea of its focal element, the characters it shows
/// (with their looks), and the other scenes' focal elements (those already
/// pictured, else their ideas: never the same again).
#[derive(Clone, Debug, PartialEq)]
pub struct Picture<'a> {
    /// Its lines.
    pub lines: Vec<&'a str>,
    /// Its section.
    pub section: &'a str,
    /// The plan's idea of its focal element.
    pub idea: &'a str,
    /// The characters it shows.
    pub cast: Vec<&'a Character>,
    /// The other scenes' focal elements.
    pub others: Vec<&'a str>,
}

/// What the model is asked for one `picture` of `song`'s plan after its
/// `reading`, in a conversation of its own (the prototype's way: one short
/// answer a picture, its quality held): the reading's intent, images and
/// kind, the cast it shows with their looks (the focal element then), the
/// world behind it, the plan's idea and the other scenes' focal elements,
/// its lines; one focal element from them, its size, its motifs, the
/// living world behind it (apart, added after the prompt), and its prompt.
pub fn scene(song: &Song, reading: &Reading, picture: &Picture) -> String {
    let names: Vec<&str> = picture.cast.iter().map(|c| c.name.as_str()).collect();
    let looks: Vec<String> = (picture.cast.iter())
        .map(|c| format!("{}: {}", c.name, c.looks))
        .collect();
    let (cast_text, cast_rule) = match (reading.cast, names.is_empty()) {
        (Cast::Nobody, _) => (
            "none: no recurring people; faces or figures only as decorative motifs or tiny far \
             figures"
                .to_owned(),
            "No couple and no main characters; never \"the narrator\", \"the lover\", \"you\" or \
             \"I\"."
                .to_owned(),
        ),
        (_, true) => (
            "none in this picture".to_owned(),
            "No cast member in this picture, and no other recurring people.".to_owned(),
        ),
        (Cast::OnePerson, false) => (
            format!("this one person, with fixed looks: {}", looks.join("; ")),
            format!(
                "{} is the focal element (by that name), in a setting and pose the lines suggest.",
                names.join(", ")
            ),
        ),
        (Cast::People, false) => (
            format!("these people, with fixed looks: {}", looks.join("; ")),
            format!(
                "The focal element is {} (by their names), doing what these lines tell, in the \
                 place they tell.",
                names.join(" and ")
            ),
        ),
    };
    let others = match picture.others.is_empty() {
        true => String::new(),
        false => format!(
            " The other pictures show: {}; never the same.",
            picture.others.join("; ")
        ),
    };
    format!(
        r#"You plan one picture of a karaoke video of "{title}"{by}: the still picture shown while these lines are sung.
What the song is about: {about}
The song's central images: {images}
Its kind of song: {kind}. What its pictures show: {what}
Cast: {cast_text}
World behind the picture: {world}
The plan's idea for this picture: {idea}.{others}

The lines ({section}):
{lines}

Rules:
{rules}- {cast_rule}
Answer only JSON:
{{"focal": "...", "size": "...", "motifs": ["..."], "world": "one sentence of 15 to 25 words: the living world behind it, its places, tiny people or creatures doing things, the weather and the light", "prompt": "{prompt_words} describing the one picture: the focal element with its size and place, the motifs, the light"}}"#,
        title = song.title,
        by = by(song),
        about = reading.about,
        images = reading.images.join("; "),
        kind = reading.kind(),
        what = reading.category.what(),
        world = world_words(reading),
        idea = picture.idea,
        section = picture.section,
        lines = picture.lines.join("\n"),
        rules = PICTURE_RULES,
        prompt_words = PROMPT_WORDS.said(),
    )
}
/// `seconds` as the prompt tells a time, minutes:seconds (`1:05`): a line's
/// number and its time never look alike, so a scene's first line is not
/// written as a time.
pub fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}
