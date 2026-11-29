//! The reading of a song's lyrics, the first turn of its plan's
//! conversation ([`ask`], read by [`read`] into a [`Reading`]): the model
//! thinks over the lyrics in three sentences, then says (in English) what
//! the song is really about (its intent, not its lines again), its central
//! images, its mood from start to end, the specific people it shows doing
//! concrete things, the concrete places it names, and its kind of song: a
//! main [`Category`] of eight, and a second one where another clearly
//! applies too. Each kind has its examples and its defaults in the
//! question, written as kinds of thing, not lists to copy.
//!
//! Code turns the kind into two switches and nothing more ([`Cast`],
//! [`World`]): who recurs in the pictures (a Story's people, a Portrait's
//! one person, else no one) and whether the world behind them is the
//! song's real one or an imagined one. The model may change a default
//! with a one-line reason (one without its reason is not taken, said); a
//! cast with nobody in the lyrics to be it is no cast. Everything else the
//! pictures show is the model's free choice in the plan
//! ([`super::prompt`]).

use serde_json::Value;

use super::prompt::by;
use super::repair::{self, list, text};
use super::rules::{near, nearest};
use super::Song;

/// Who recurs in a song's pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Cast {
    /// The people the lyrics show acting (a Story's).
    #[serde(rename = "people")]
    People,
    /// One person, the focal element of every picture (a Portrait's).
    #[serde(rename = "one person")]
    OnePerson,
    /// No one: people only as figures of the place, never recurring.
    #[serde(rename = "none")]
    Nobody,
}

impl Cast {
    /// Every cast.
    pub const ALL: [Cast; 3] = [Cast::People, Cast::OnePerson, Cast::Nobody];

    /// Its name, as the model writes it.
    pub fn name(self) -> &'static str {
        match self {
            Cast::People => "people",
            Cast::OnePerson => "one person",
            Cast::Nobody => "none",
        }
    }
}

/// The world behind a song's pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum World {
    /// The song's real world: its places, streets, buildings, landscape.
    Real,
    /// An imagined one: far landscapes, tiny buildings, strange structures.
    Imagined,
}

impl World {
    /// Every world.
    pub const ALL: [World; 2] = [World::Real, World::Imagined];

    /// Its name, as the model writes it.
    pub fn name(self) -> &'static str {
        match self {
            World::Real => "real",
            World::Imagined => "imagined",
        }
    }
}

/// Kinds of song, each its name as the model writes it, its line in the
/// question (what it is, its examples, its defaults), its two switches'
/// defaults and what its pictures show, as the plan is told.
macro_rules! categories {
    ($($c:ident $name:literal $cast:ident $world:ident $line:literal $what:literal,)*) => {
        /// The kinds of song a reading tells apart.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        pub enum Category {
            $(#[doc = $line] #[serde(rename = $name)] $c,)*
        }

        impl Category {
            /// Every kind.
            pub const ALL: &[Category] = &[$(Category::$c,)*];

            /// Its name, as the model writes it.
            pub fn name(self) -> &'static str {
                match self { $(Category::$c => $name,)* }
            }

            /// Its line in the question: what it is, its examples, its
            /// defaults.
            pub fn line(self) -> &'static str {
                match self { $(Category::$c => $line,)* }
            }

            /// Its switches' defaults.
            pub fn defaults(self) -> (Cast, World) {
                match self { $(Category::$c => (Cast::$cast, World::$world),)* }
            }

            /// What its pictures show, as the plan is told.
            pub fn what(self) -> &'static str {
                match self { $(Category::$c => $what,)* }
            }
        }
    };
}
categories! {
    Story "Story" People Real
        "Story: people, events, time passing (e.g. Fast Car, Family Portrait, Stan). Default: cast = its people; world = real."
        "a storyboard: the cast acting out what the lines tell, in real places, with varied shots, a few scenes of the places and things alone; time passes",
    Portrait "Portrait" OnePerson Real
        "Portrait: one person described, admired or mocked, no plot (e.g. Jolene, Eleanor Rigby, Suddenly I See). Default: cast = that one person only; world = real."
        "the one person is the focal element of most scenes, recurring with the same looks in changing settings and poses the lines suggest, a few scenes of the places and things alone; nobody else recurs",
    Place "Place" Nobody Real
        "Place: a city, a party or a landscape celebrated (e.g. Miami, Africa, California Love). Default: no cast; world = real (the real place, its own people where it has crowds)."
        "the real place celebrated: its landmarks, streets, shores and nights, crowds of its own people only where the lines have them (a party, a street); no recurring people",
    Address "Address" Nobody Imagined
        "Address: I talking to you: love, longing, breakup, spite (e.g. Somewhere Only We Know, My Immortal). Default: no cast (never the couple); world = imagined."
        "never the couple: the focal elements are the places, things and images this song's lines name, the relationship's own world as they tell it",
    InnerWeather "Inner weather" Nobody Imagined
        "Inner weather: a state of mind with no real addressee (e.g. Black Hole Sun, In the Air Tonight). Default: no cast; world = imagined (a dream world, weather and elements as emotion)."
        "an imagined dream world where weather and the elements are the emotion; no people but tiny far figures",
    Anthem "Anthem" Nobody Real
        "Anthem: the song is about itself: party, dance, swagger (e.g. Ruff Ryders' Anthem, We Will Rock You). Default: no cast; world = real (crowds, light, motion)."
        "big and loud: crowds, light, motion, swagger things of this song's own world as its lines name them; no recurring people",
    Message "Message" Nobody Real
        "Message: protest, satire, social comment (e.g. Zombie). Default: no cast; world = real (the issue's places and objects)."
        "the issue's places and objects, and its people as ordinary people of its world shown by what they do (a soldier at a checkpoint, a banker at his desk), never real people and never caricature",
    Myth "Myth" Nobody Imagined
        "Myth: fate, cosmos, the sacred, the epic (e.g. The Killing Moon, Conquest of Paradise). Default: no cast; world = imagined (monumental)."
        "a monumental imagined world of enormous scale: the cosmos, fate, sacred places",
}

/// The kind a reading that names none is taken as.
pub const UNREAD: Category = Category::InnerWeather;

/// The words that say a list of people has nobody in it.
const NOBODY: [&str; 4] = ["no one", "none", "nobody", "noone"];

/// A song's reading (see the module's doc): what the model said of it and
/// the two switches code made of its kind.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reading {
    /// What the song is really about: its intent, in two or three
    /// sentences.
    pub about: String,
    /// Its kind.
    pub category: Category,
    /// Another kind that clearly applies too.
    pub second: Option<Category>,
    /// Why this kind, a line.
    pub why: String,
    /// The specific people the lyrics show doing concrete things, each in
    /// a few words.
    pub who: Vec<String>,
    /// The concrete places the lyrics name.
    pub places: Vec<String>,
    /// The song's central images, the thread through every picture.
    pub images: Vec<String>,
    /// The mood from start to end, a line.
    pub arc: String,
    /// Who recurs in the pictures.
    pub cast: Cast,
    /// The world behind them.
    pub world: World,
    /// Why a default switch was changed (empty: none was).
    pub overridden: String,
    /// The cast's people (of `who`: a Story's all, a Portrait's first;
    /// none without a cast).
    pub people: Vec<String>,
}

impl Reading {
    /// Its kind as the plan is told it: the main one, the second after it.
    pub fn kind(&self) -> String {
        match self.second {
            Some(second) => format!("{} (also {})", self.category.name(), second.name()),
            None => self.category.name().to_owned(),
        }
    }
}

/// The question of the reading, the first turn of `song`'s plan: its
/// title, artist and every sung line.
pub fn ask(song: &Song) -> String {
    let lyrics: Vec<&str> = song.lines.iter().map(|l| l.text.as_str()).collect();
    let kinds: Vec<String> = (Category::ALL.iter())
        .map(|c| format!("- {}", c.line()))
        .collect();
    let names: Vec<&str> = Category::ALL.iter().map(|c| c.name()).collect();
    format!(
        r#"Read the lyrics of "{title}"{by}.

{lyrics}

First think in exactly 3 sentences: what is the singer really saying, to whom, and what kind of song is it? Then answer.
The categories, each with examples and its defaults:
{kinds}
Choose the main category and, only if another clearly applies too, a second one. You may override a default switch (cast or world) when the song needs it, with a one-line reason.
Only use what the lyrics say; do not invent people, places or events. Write in English, whatever the language of the lyrics.
After your 3 sentences, answer with JSON:
{{"about": "2 to 3 sentences on what the song is really about: its intent and meaning, not a summary of the lines",
 "category": "one of {names}",
 "second": "another category, or null",
 "category_why": "one line",
 "who": ["specific people the lyric shows doing concrete things, each in a few words; not the singer, not the one addressed unless the lyric shows them doing concrete things, not generic crowds or types, not animals; empty if none"],
 "world": ["concrete places the lyric names (cities, regions, streets, buildings, rooms, landscapes); not the sky, the moon, times of day or moods; empty if none"],
 "images": ["the song's central images and metaphors, the thread through all pictures"],
 "arc": "the mood from the start to the end, in one line",
 "override": {{"cast": null, "world": null, "why": null}}}}
In "override", put "cast": "none", "people" or "one person", or "world": "real" or "imagined", only to change the category's default, with "why"."#,
        title = song.title,
        by = by(song),
        lyrics = lyrics.join("\n"),
        kinds = kinds.join("\n"),
        names = names.join(", "),
    )
}

/// The texts of the list `key` of `value` (none: nobody), each item that
/// is no text left out and said in `notes`.
fn texts(value: &Value, key: &str, notes: &mut Vec<String>) -> Vec<String> {
    let mut kept = Vec::new();
    for item in list(value.get(key)) {
        match text(Some(&item)) {
            Some(t) if t.is_empty() || NOBODY.contains(&t.to_lowercase().as_str()) => {}
            Some(t) => kept.push(t),
            None => notes.push(format!(
                "the reading's {key} item {item} is no text: left out"
            )),
        }
    }
    kept
}

/// The switch of `among` the override's `key` asks for (by its name), where
/// it is another than `now`; one no one knows said in `notes`.
fn switched<T: Copy + PartialEq>(
    over: Option<&Value>,
    key: &str,
    (now, among): (T, &[T]),
    name: impl Fn(T) -> &'static str,
    notes: &mut Vec<String>,
) -> Option<T> {
    let w = text(over.and_then(|o| o.get(key))).filter(|w| !w.eq_ignore_ascii_case("null"))?;
    if w.is_empty() {
        return None;
    }
    let found = among
        .iter()
        .copied()
        .find(|s| name(*s).eq_ignore_ascii_case(&w));
    if found.is_none() {
        notes.push(format!("the reading's {key} {w:?} is none of them: left"));
    }
    found.filter(|s| *s != now)
}

/// The reading in the model's `answer` (its JSON after the three
/// sentences), read forgivingly, each mending said in `notes`: a kind by
/// its name (case and marks aside), else the nearest near enough, else
/// [`UNREAD`]; a second kind the same, none where it is the main one or
/// none at all; the defaults' switches, changed where the answer asks
/// with its reason (said; one without its reason is not taken, said too);
/// a cast of people with nobody in "who" to be it none.
pub fn read(answer: &str, notes: &mut Vec<String>) -> Reading {
    let value = repair::json(answer, notes).unwrap_or_else(|| {
        notes.push(format!(
            "the reading holds no JSON: read as {:?} with its defaults",
            UNREAD.name()
        ));
        Value::Null
    });
    let words = |key: &str| text(value.get(key)).unwrap_or_default();
    let written = words("category");
    let category = category(&written).unwrap_or_else(|| {
        notes.push(format!(
            "the reading's kind {written:?} taken as {:?}",
            UNREAD.name()
        ));
        UNREAD
    });
    let second = text(value.get("second"))
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"))
        .and_then(|s| category_said(&s, notes))
        .filter(|s| *s != category);
    let (mut cast, mut world) = category.defaults();
    let over = value.get("override");
    if let Some(o) = over.filter(|o| !o.is_object() && !o.is_null()) {
        notes.push(format!("the reading's override {o} is no object: left out"));
    }
    let over = over.filter(|o| o.is_object());
    let why = text(over.and_then(|o| o.get("why"))).filter(|w| !w.is_empty() && w != "null");
    let new_cast = switched(over, "cast", (cast, &Cast::ALL), Cast::name, notes);
    let new_world = switched(over, "world", (world, &World::ALL), World::name, notes);
    let mut overridden = String::new();
    if new_cast.is_some() || new_world.is_some() {
        match why {
            Some(why) => {
                cast = new_cast.unwrap_or(cast);
                world = new_world.unwrap_or(world);
                overridden = why;
            }
            None => notes.push(
                "the reading overrides a default with no reason given: the default kept".into(),
            ),
        }
    }
    let who = texts(&value, "who", notes);
    let people: Vec<String> = match cast {
        Cast::People => who.clone(),
        Cast::OnePerson => who.iter().take(1).cloned().collect(),
        Cast::Nobody => Vec::new(),
    };
    if cast != Cast::Nobody && people.is_empty() {
        notes.push(format!(
            "the reading's cast {:?} has nobody in the lyrics to be it: no cast",
            cast.name()
        ));
        cast = Cast::Nobody;
    }
    Reading {
        about: words("about"),
        category,
        second,
        why: words("category_why"),
        places: texts(&value, "world", notes),
        images: texts(&value, "images", notes),
        who,
        arc: words("arc"),
        cast,
        world,
        overridden,
        people,
    }
}

/// The kind named `written`: by its name (case and marks aside), else the
/// nearest near enough to be taken for it.
fn category(written: &str) -> Option<Category> {
    let names = Category::ALL.iter().map(|c| c.name());
    let name = nearest(written, names).filter(|n| near(written, n))?;
    Category::ALL.iter().copied().find(|c| c.name() == name)
}

/// [`category`] of `written`, a name taken as another said in `notes`.
fn category_said(written: &str, notes: &mut Vec<String>) -> Option<Category> {
    let found = category(written);
    if let Some(c) = found.filter(|c| !c.name().eq_ignore_ascii_case(written)) {
        notes.push(format!(
            "the reading's kind {written:?} taken as {:?}",
            c.name()
        ));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::story::tests::READING as STORY;

    /// The kind's switches are its defaults, changed only where the answer
    /// asks with its reason (one without is not taken, said); a Story's
    /// cast is its people, a Portrait's its first, another kind's nobody;
    /// an override may give a kind of no cast one, with someone in the
    /// lyrics to be it; a kind no one knows is the nearest near enough,
    /// else [`UNREAD`]; what is left out is said.
    #[test]
    fn a_reading_s_kind_makes_its_two_switches() {
        let mut notes = Vec::new();
        let story = read(STORY, &mut notes);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(
            (story.category, story.second, story.cast, story.world),
            (
                Category::Story,
                Some(Category::InnerWeather),
                Cast::People,
                World::Real
            )
        );
        assert_eq!(story.people, story.who);
        assert_eq!(story.people.len(), 3);
        assert_eq!(story.kind(), "Story (also Inner weather)");
        let portrait = read(&STORY.replace("\"Story\"", "\"Portrait\""), &mut notes);
        assert_eq!(portrait.cast, Cast::OnePerson);
        assert_eq!(
            portrait.people,
            ["the narrator walking down to the harbour"]
        );
        let address = read(&STORY.replace("\"Story\"", "\"address\""), &mut notes);
        assert_eq!(
            (address.cast, address.world, address.people.len()),
            (Cast::Nobody, World::Imagined, 0)
        );
        // Overridden, with its reason.
        let over =
            |with: &str| STORY.replace("{\"cast\": null, \"world\": null, \"why\": null}", with);
        let dream = read(
            &over(
                "{\"cast\": \"none\", \"world\": \"imagined\", \"why\": \"a dream of the town\"}",
            ),
            &mut notes,
        );
        assert_eq!((dream.cast, dream.world), (Cast::Nobody, World::Imagined));
        assert_eq!(dream.overridden, "a dream of the town");
        // A kind of no cast given one, with its reason and its people.
        let cast = over("{\"cast\": \"people\", \"world\": null, \"why\": \"a family's story\"}")
            .replace("\"Story\"", "\"Address\"");
        let given = read(&cast, &mut notes);
        assert_eq!((given.cast, given.people.len()), (Cast::People, 3));
        // With no reason: not taken, said.
        let mut notes = Vec::new();
        let bare = read(&cast.replace("\"a family's story\"", "null"), &mut notes);
        assert_eq!((bare.cast, bare.overridden.as_str()), (Cast::Nobody, ""));
        assert!(
            notes.iter().any(|n| n.contains("no reason given")),
            "{notes:?}"
        );
        // People asked for, nobody there: no cast.
        let empty = STORY.replace(
            "[\"the narrator walking down to the harbour\", \"a friend running with his coat undone\", \"the father mending nets all winter\"]",
            "[\"none\", {\"x\": 1}]",
        );
        let mut notes = Vec::new();
        let nobody = read(&empty, &mut notes);
        assert_eq!(nobody.cast, Cast::Nobody);
        let said = |s: &str| notes.iter().any(|n| n.contains(s));
        assert!(
            said("nobody in the lyrics") && said("who item {\"x\":1} is no text"),
            "{notes:?}"
        );
        // A slip in the kind's name, and no kind at all.
        let slipped = read(&STORY.replace("\"Story\"", "\"Storys\""), &mut notes);
        assert_eq!(slipped.category, Category::Story);
        let unread = read("I cannot say.", &mut notes);
        assert_eq!((unread.category, unread.cast), (UNREAD, Cast::Nobody));
        let asked = ask(&crate::core::story::tests::song());
        assert!(asked.contains("Harbour Song") && asked.contains("in English"));
    }
}
