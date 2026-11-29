//! What the model is asked for a song's plan, after its reading
//! ([`super::reading`]) in the same conversation ([`prompt`]): the
//! reading's intent, images and arc, its kind and what its pictures show,
//! who recurs and the world behind every picture (its two switches); the
//! numbered lines with their times; the scenarios (a new scene where the
//! song moves, as many as it needs; a section that comes back showing its
//! earlier scene again; each new scene's idea in a few words, from its own
//! lines); with a cast its storyboard (a few scenes of no
//! one among the cast's) and its looks, each character's ethnicity, skin
//! tone and age said outright, the most specific source deciding (the
//! lyrics, a known story, the artist and the cover's people, the song's
//! world, the genre last), and who the people of the song's world are, the
//! same sources deciding; and the answer's JSON laid out field by field;
//! no art style, no colours (every picture is drawn in the house style,
//! [`super::pictures`]) and never shaders over the pictures (the looks are
//! the themes' and the Shader tab's). Then each scene's picture is asked
//! apart ([`scene`]): one focal element from its own lines, named
//! precisely as the song's era and setting has it, its
//! size in the frame, two or three motifs, a living world behind it whose
//! people, where it has any, are the song's own (who they are decided
//! once in the plan, `people`, the same sources deciding as for the cast;
//! a picture says only whether it shows any, and who where its lines make
//! them someone else); only visible things, no faces on things, no
//! colours, no writing, never the lines' words. Every count it asks for
//! is
//! [`super::rules`]'s; the most scenes a plan has is never said (a number
//! would anchor the model). What reaches klein is asked in English.
//!
//! The prompts are made the same way every time for the same song and
//! reading, so the same song always gives the same plan.
use std::fmt::Write as _;

use super::artist::Artist;
use super::reading::{Cast, Reading, World};
use super::rules::{self, CHARACTERS, PROMPT_WORDS};
use super::{Character, Song};

/// Who recurs, as the plan is told: the cast's words and its rule. A cast
/// carries the song, but not every scene: a few show the places and
/// things the lines are about with no one in them, a breather between the
/// cast's scenes (the owner's wish: a song of people is refreshing with a
/// few pictures without them).
fn cast_words(reading: &Reading) -> (String, String) {
    let people = reading.people.join("; ");
    match reading.cast {
        Cast::People => (
            format!("these people, recurring with fixed looks: {people}"),
            "A storyboard: in most scenes, a chorus's too, the characters (by their names) do \
             what the lines tell, in places, with varied shots (wide, medium, close-up); their \
             looks are fixed. A few scenes (one in four or five) show no one: where the lines are \
             about a place, a thing, the weather or a detail, that scene shows it with no \
             character, a breather between the cast's scenes. Every person of the cast above is \
             a character. Nobody else recurs."
                .to_owned(),
        ),
        Cast::OnePerson => (
            format!(
                "this one person only, recurring with fixed looks as the focal element: {people}"
            ),
            "The one person (by their name) is the focal element of most scenes, with fixed \
             looks, in changing settings and poses. A few scenes (one in four or five) show no \
             one: where the lines are about a place, a thing, the weather or a detail, that scene \
             shows it with no character, a breather between the person's scenes."
                .to_owned(),
        ),
        Cast::Nobody => (
            "none: no recurring people, nobody acting out the lines; people only as figures of \
             the place, never recurring"
                .to_owned(),
            "No recurring people and no couple; never \"the narrator\", \"the lover\", \"you\" or \
             \"I\"."
                .to_owned(),
        ),
    }
}

/// The world behind every picture, as the plan is told: its places, with
/// people only where they belong there (a world of tiny figures put a
/// line-up of people into every quiet place).
fn world_words(reading: &Reading) -> String {
    match reading.world {
        World::Real => {
            let places = match reading.places.is_empty() {
                true => String::new(),
                false => format!(": {}", reading.places.join("; ")),
            };
            format!(
                "the song's real world{places}: its real streets, buildings and landscape, and \
                 where people belong there, tiny figures of the people who live there"
            )
        }
        World::Imagined => "an imagined world: far landscapes, tiny buildings, winding paths, \
                            strange structures"
            .to_owned(),
    }
}

/// The rule of a new scene's focal element in the plan: its idea in a few
/// words, from its own lines (its picture is asked apart: [`scene`]):
/// what the lines show, as they show it.
const FOCAL_RULE: &str =
    "- Each new scene's \"focal\": in a few words, in English, the one visible \
    thing, place, being or image of that scene's own lines that its picture shows, named as \
    precisely as the words allow, never a stock symbolic prop the words do not name, never one \
    an earlier scene has. Nothing that carries writing.\n";

/// The rules of one picture: its focal element taken from its lines
/// (what they show, as they show it), its size, its motifs, the living world behind it
/// with people only where the lines or the place have them, whether it
/// shows any said apart (`others`: any sentence of people draws some into
/// a quiet place), who they are the song's people (`CROWD_RULE`) but
/// where its lines make them someone else (`people`, in a pattern of
/// brackets: the model copied a concrete example into songs of other
/// lands), only what can be seen, never the lines' words (repeated, they
/// are drawn as writing), no motifs or themes in the prompt, no faces on
/// things (klein
/// gave houses and cars eyes and mouths where a plan made a motif of a
/// feeling; the rule never asks the prompt to say "no face", which would
/// name one), no colours, no writing, in English.
const PICTURE_RULES: &str = "- ONE focal element: a precisely named visible thing taken from \
    these lines, as this song's era and setting has it (never a vague word such as path, thing, \
    open, night, object, place, shape, sky or tears, never a stock symbolic prop the words do not \
    name), with its size in the frame (\"fills the frame\", \"half the frame\", \"a \
    third\", \"small in a vast space\").\n- 2 to 3 visible motifs from the words around it.\n- \
    Behind it a living world: places, weather and light, and creatures only where the lines or \
    the place have them; its people are never in it (said apart below), never added to a quiet \
    place. Never barren, empty or desolate land unless the words say so.\n- People besides the \
    cast: \"others\" is true where the picture shows any (a crowd, passers-by, the people of a street, \
    a market, a bar or a party), false for a quiet place (never add people to it). They are the \
    song's crowd above; only where these lines make them someone else, \"people\" says who, as \
    \"[who they are], [their ethnicity or heritage], [their skin tone]\", else \"\".\n- \
    Describe only what can be seen. No feelings and no abstract words: never \"feeling\", \
    \"suggesting\", \"sense of\", \"hope\", \"journey\", \"passage of time\", \"uncertainty\", \
    \"symbol\", \"representation\", \"metaphor\", \"motif\", \"theme\".\n- Things are things: a \
    house, a car, a tree, the sun or the moon has no eyes and no mouth unless the lines give it \
    them, and the prompt never speaks of its face; a feeling shows in people, weather and \
    light.\n- Never name colours, the art style, the medium or an art movement. No text, \
    letters, words, inscriptions or logos in the picture: no shop signs, street signs, \
    billboards or storefront names. The prompt never quotes the lines. Never use the words \
    photo, photograph, film still, candid, realistic or camera. Write every field in English, whatever the language of the lines.\n";

/// The rule of the song's people in the plan: who the people of its world
/// are (anyone its pictures show besides the cast), decided once for the
/// whole song by the most specific source, as a character's looks are
/// (asked of each picture, the model wrote "various ethnicities" and
/// copied the rule's example into songs of other lands), in three parts
/// (who they are, their heritage, their skin tone) and no example to paste,
/// after the cast (asked first, the model wrote "mixed" there and then
/// gave a Black songwriter's cast mixed looks).
const CROWD_RULE: &str = "- \"people\": the people of this song's world, anyone its pictures \
    show besides the cast, never the cast themselves (crowds, passers-by, the people of its \
    streets, markets and bars), in three parts: \"who\", what they are in plain words of your \
    own (never the lyrics' words for them); \"heritage\", their ethnicity or the people they \
    belong to; \"skin\", their skin tone. Never \"various\", \"diverse\" or \"mixed\": name them. The most specific of these \
    decides (a later one never overrules an earlier): what the lyrics say of them or of their \
    place (a song of a market in another land than its artist's: that land's people); then a \
    known story the song is about; then the artist's own people and those on the cover; then \
    the song's world, its era and its scene; the genre only as a weak tiebreak, never alone. A \
    source counts only where you know it: unsure, go on to the next (a guessed heritage of the \
    artist never outranks the song's own world).";
/// The rule of the song's crowd ([`CROWD_RULE`]), anchored on the
/// `artist` where the model knows them: the song's people are the
/// artist's own unless the lyrics or a known story place the song
/// elsewhere.
fn crowd_rule(artist: Option<&Artist>) -> String {
    match artist {
        None => format!("{CROWD_RULE}\n"),
        Some(a) => format!(
            "{CROWD_RULE} Unless the lyrics or a known story place the song elsewhere, they are \
             the artist's own people: {}.\n",
            a.kin()
        ),
    }
}

/// The rules of the cast's looks: only where the switches give a cast
/// (no scene ever gains people by them), the people on the cover
/// (`people`, as the model saw them) for the narrator's; each one's age
/// said plainly, an adult a grown woman or man (a song's "girl" drawn as a
/// child is not what it means; klein draws the age it is told).
fn looks_rule(people: &[String], artist: Option<&Artist>) -> String {
    let cover = match people.is_empty() {
        true => String::new(),
        false => format!(" (the cover shows: {})", people.join("; ")),
    };
    let (known, narrator) = match artist {
        None => (String::new(), String::new()),
        Some(a) => (
            format!(
                " (as you know them: {}; for the narrator this outranks the cover)",
                a.described()
            ),
            format!(
                " The narrator (the \"I\" of the song) has the artist's gender, heritage and skin \
                 tone ({}), unless the lyrics say otherwise.",
                a.described()
            ),
        ),
    };
    format!(
        "- \"characters\": the cast above, {characters}, each one single person described once \
         with fixed looks, appearance only (gender, age, build, face, hair, clothes), each their \
         own (no two alike), so every picture can repeat them: never an action, a habit, a \
         prop, an expression or a pose in the looks, written in English. Every character's \
         looks say their ethnicity and skin tone outright, and their age plainly (\"in her \
         30s\", \"about 70\"): an adult is a grown woman or man, never a \"girl\" or a \"boy\" \
         unless the lyrics make them a child. For each character the most \
         specific of these decides (a later one never overrules an earlier): what the lyrics \
         say of that person; then a known person \
         or story the song is about (what you know of it); then the artist and \
         the people on the cover{cover}{known}, mainly for the narrator, who looks like the artist \
         unless the lyrics say otherwise; then the song's own world (its places, its era, its \
         scene); the genre only as a weak tiebreak, never alone. A source counts only where you \
         know it: unsure, go on to the next (a guessed heritage of the artist never outranks the \
         song's own world).{narrator} A name is {name} taken from \
         its person's words in the cast above (the narrator: \"narrator\").\n- A scene's \
         \"characters\": the names of the characters it shows doing what its lines tell; \
         \"shot\": \"wide\", \"medium\" or \"close-up\", varied.\n",
        characters = CHARACTERS.said(),
        name = rules::NAME,
    )
}

/// What `song`'s file says of it, one line: its title, artist and album,
/// and its telling tags (the artist and the era for the looks' sources).
fn file_words(song: &Song) -> String {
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
    about.join("; ")
}
/// " by <artist>", where `song` names one.
pub(super) fn by(song: &Song) -> String {
    match song.artist.is_empty() {
        true => String::new(),
        false => format!(" by {}", song.artist),
    }
}

/// What the model is asked for `song`'s plan after its `reading`, the
/// `people` of its cover (as the model saw them) for the cast's looks.
pub fn prompt(
    song: &Song,
    reading: &Reading,
    people: &[String],
    artist: Option<&Artist>,
) -> String {
    let mut numbered = String::new();
    for (k, line) in song.lines.iter().enumerate() {
        let _ = writeln!(numbered, "{k}. [{}] {}", clock(line.start), line.text);
    }
    let (cast_text, cast_rule) = cast_words(reading);
    let cast = reading.cast != Cast::Nobody;
    let answer = match cast {
        true => "its characters and its scenes",
        false => "its scenes",
    };
    let (looks, characters, scene_cast) = match cast {
        true => (
            looks_rule(people, artist),
            "\n \"characters\": [{\"name\": \"...\", \"looks\": \"...\"}],",
            " \"shot\": \"wide\", \"characters\": [],",
        ),
        false => (String::new(), "", ""),
    };
    format!(
        r##"You plan the pictures of an illustrated karaoke video of "{title}"{by}: still pictures, one after another, shown while the lines are sung. Write one JSON answer: {answer}.

THE SCENES come from the lyrics and your reading of them.
What the song is about: {about}
The song's central images, the thread through all pictures: {images}
The mood from start to end: {arc}
Its kind of song: {kind}. What its pictures show: {what}
Cast: {cast_text}
World behind every picture: {world}
What its file says of it: {file}

The lyrics, numbered lines with the time each starts at, minutes:seconds (the song lasts {length}):
{numbered}
Rules for the scenes:
- A new scene starts where the song moves: a new section, a new image in the words. Plan as many scenes as the song needs, no more. A scene shows from its first line until the next scene starts; the first starts at line 0. "first_line": the number of its first line; "section": the song's section (verse 1, chorus, ...).
- A section that comes back (a chorus sung again, a refrain) shows its earlier scene again: give it "same_as", the first_line of that earlier scene, and nothing new is drawn for it.
{rules}- {cast_rule}
{looks}{people}
Answer only JSON, in this order (the scenes below show the form only; yours come from this song):
{{{characters}
 "people": {{"who": "...", "heritage": "...", "skin": "..."}},
 "scenes": [{{"first_line": 0, "section": "verse 1",{scene_cast} "focal": "..."}},
            {{"first_line": 4, "section": "chorus",{scene_cast} "focal": "..."}},
            {{"first_line": 12, "section": "chorus", "same_as": 4}}]}}"##,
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
        people = crowd_rule(artist),
        file = file_words(song),
    )
}

/// One scene's picture as it is asked ([`scene`]): its lines, its
/// section, the plan's idea of its focal element, the characters it shows
/// (with their looks), the other scenes' focal elements (those already
/// pictured, else their ideas: never the same again) and who the song's
/// people are.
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
    /// Who the song's people are (anyone a picture shows besides the
    /// cast).
    pub crowd: &'a str,
}

/// What the model is asked for one `picture` of `song`'s plan after its
/// `reading`, in a conversation of its own (the prototype's way: one short
/// answer a picture, its quality held): the reading's intent, images and
/// kind, the cast it shows with their looks (the focal element then), the
/// world behind it, the plan's idea and the other scenes' focal elements,
/// its lines; one focal element from them, its size, its motifs, the
/// living world behind it (apart, added after the prompt), whether it
/// shows people besides the cast and who they are where its lines make
/// them other than the song's people, and its prompt.
pub fn scene(song: &Song, reading: &Reading, picture: &Picture) -> String {
    let names: Vec<&str> = picture.cast.iter().map(|c| c.name.as_str()).collect();
    let looks: Vec<String> = (picture.cast.iter())
        .map(|c| format!("{}: {}", c.name, c.looks))
        .collect();
    let (cast_text, cast_rule) = match (reading.cast, names.is_empty()) {
        (Cast::Nobody, _) => (
            "none: no recurring people; people only as figures of the place, never recurring"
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
The song's people (anyone it shows besides the cast): {people}
The plan's idea for this picture: {idea}.{others}

The lines ({section}):
{lines}

Rules:
{rules}- {cast_rule}
Answer only JSON:
{{"focal": "...", "size": "...", "motifs": ["..."], "world": "one sentence of 15 to 25 words: the living world behind it: its places, the weather and the light, creatures where it has any, no people", "others": "true or false: whether it shows any people besides the cast", "people": "\"\", or who they are where these lines make them other than the song's people", "prompt": "{prompt_words} describing the one picture: the focal element with its size and place, the things around it (never the word motif), the light"}}"#,
        title = song.title,
        by = by(song),
        about = reading.about,
        images = reading.images.join("; "),
        kind = reading.kind(),
        what = reading.category.what(),
        world = world_words(reading),
        idea = picture.idea,
        people = picture.crowd,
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
