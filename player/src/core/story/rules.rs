//! Every rule a plan is held to, in one place: the counts the prompt asks
//! for and the most an answer is taken with ([`Count`]: the prompt says
//! [`Count::said`], the reading keeps at most [`Count::most`]), the most
//! scenes a plan has (never said: a number in the prompt anchors the
//! model), the answers' and the follow-up's rooms, and what a character's
//! name is.

/// A count of things a plan has: what they are, how many the prompt asks
/// for, and the most an answer is taken with (those past it left out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count {
    /// What they are, as the prompt and the notes name them.
    pub what: &'static str,
    /// How many are asked for, fewest and most (fewest 0: "at most").
    pub asked: (usize, usize),
    /// The most taken.
    pub most: usize,
}

impl Count {
    /// How many are asked for, in words: `5`, `3 to 5`, `at most 6`.
    pub fn asked(&self) -> String {
        match self.asked {
            (0, most) => format!("at most {most}"),
            (a, b) if a == b => a.to_string(),
            (a, b) => format!("{a} to {b}"),
        }
    }

    /// The count and what they are, as the prompt says it: `3 to 5 motifs`.
    pub fn said(&self) -> String {
        format!("{} {}", self.asked(), self.what)
    }

    /// `all` held to its most, those past it left out: what was left out,
    /// said, where any was.
    pub fn hold<T>(&self, all: &mut Vec<T>) -> Option<String> {
        let n = all.len();
        (n > self.most).then(|| {
            all.truncate(self.most);
            format!("{n} {}: the first {} kept", self.what, self.most)
        })
    }
}

/// What a character's name is, as the prompt says it.
pub const NAME: &str = "one or two lowercase words";

/// `written` as a character's name ([`NAME`]): trimmed, in lower case, an
/// underscore a space, only letters, figures, apostrophes, hyphens and
/// single spaces, its first two words; empty where nothing is left.
pub fn name(written: &str) -> String {
    let kept: String = (written.trim().to_lowercase().chars())
        .map(|c| if c == '_' { ' ' } else { c })
        .filter(|&c| c.is_alphanumeric() || " '-".contains(c))
        .collect();
    let words: Vec<&str> = kept.split_whitespace().take(2).collect();
    words.join(" ")
}

/// Names that say a group (whole words, case ignored): a crowd is never a
/// character (it would be drawn as one portrait); it goes in the scenes'
/// prompts.
pub const GROUPS: &[&str] = &[
    "crowd",
    "crowds",
    "people",
    "group",
    "audience",
    "choir",
    "army",
    "gang",
    "crew",
    "band",
    "family",
    "friends",
    "strangers",
    "dancers",
    "children",
    "kids",
    "soldiers",
    "villagers",
    "everyone",
    "everybody",
    "others",
    "lovers",
    "couple",
    "we",
    "us",
    "they",
    "them",
];

/// Whether the name `name` says a group ([`GROUPS`]).
pub fn is_group(name: &str) -> bool {
    (name.split(|c: char| !c.is_alphanumeric()))
        .any(|w| GROUPS.iter().any(|g| g.eq_ignore_ascii_case(w)))
}

/// `text`'s words as written: its runs of letters and figures (a hyphen,
/// an apostrophe or a quote mark splits words: "Mexican-American").
pub(crate) fn words(text: &str) -> impl Iterator<Item = &str> {
    (text.split(|c: char| !c.is_alphanumeric())).filter(|w| !w.is_empty())
}

/// `text`'s words ([`words`]) in lower case.
pub(crate) fn lower(text: &str) -> Vec<String> {
    words(text).map(str::to_lowercase).collect()
}

/// Whether `text` holds a word of `list` (whole words, case ignored).
pub fn holds(text: &str, list: &[&str]) -> bool {
    words(text).any(|w| list.contains(&w.to_lowercase().as_str()))
}

/// Words that are colours and also say who people are (lower case): a
/// heritage only where capitalised as a name is ([`names_people`]: "two
/// Black teenagers"), else a colour ("a black leather jacket").
pub(crate) const COLOURED: &[&str] = &["black", "white"];

/// Words of a person or of people (whole words, lower case), besides
/// those of a picture's crowds ([`CROWD_WORDS`]): "Black woman" says who
/// she is, "Black leather jacket" a colour.
const PERSONS: &[&str] = &[
    "woman",
    "man",
    "girl",
    "girls",
    "boy",
    "boys",
    "teen",
    "teens",
    "teenager",
    "teenagers",
    "person",
    "human",
    "humans",
    "child",
    "kid",
    "lady",
    "ladies",
    "guy",
    "guys",
];

/// Whether `word` (in any case) is a word of a person or of people
/// ([`PERSONS`], [`CROWD_WORDS`]).
pub(crate) fn is_person(word: &str) -> bool {
    let w = word.to_lowercase();
    PERSONS.contains(&w.as_str()) || CROWD_WORDS.contains(&w.as_str())
}

/// Whether `word` (as written) is a colour that says who people are
/// ([`COLOURED`]): capitalised, and either past the first word of its part
/// (a sentence's, or a part's between commas: "two Black teenagers"), or
/// opening it (`first`) alone ("Woman, Black, 30s") or before a word of a
/// person or of people (`next`: "Black woman, braids", "Black teenagers
/// on a stoop"); never a part's first word before anything else ("Black
/// leather jacket", "White-haired man"). Kept where a scene's colours go,
/// and taken as a heritage in looks.
pub(crate) fn names_people(word: &str, first: bool, next: Option<&str>) -> bool {
    let coloured = COLOURED.contains(&word.to_lowercase().as_str());
    let opens = next.is_none_or(is_person);
    coloured && word.starts_with(char::is_uppercase) && (!first || opens)
}

/// Whether people's looks (a character's, or who a song's people are)
/// say a skin tone: the word "skin" or "skinned" (the prompt asks for the
/// ethnicity and the skin tone outright, and klein draws a white person
/// where none is said).
pub fn says_skin(looks: &str) -> bool {
    holds(looks, &["skin", "skinned"])
}

/// Words that say people are of no one heritage (whole words, case
/// ignored), held against who the song's people are (never against the
/// artist's own heritage: a mixed-race artist with a named heritage still
/// anchors): the model wrote "various ethnicities, dark and light skin
/// tones" for the crowds of a rap song from Yonkers, and klein draws
/// such a crowd mostly white; "unspecified skin" says no one either.
pub const VAGUE: &[&str] = &[
    "various",
    "varied",
    "diverse",
    "mixed",
    "multi",
    "multiethnic",
    "multiracial",
    "multicultural",
    "assorted",
    "different",
    "unspecified",
    "undefined",
    "unknown",
];

/// Whether `who` says who people are: their skin tone said
/// ([`says_skin`]) and no word of [`VAGUE`].
pub fn says_who(who: &str) -> bool {
    says_skin(who) && !holds(who, VAGUE)
}

/// Words that put people into a picture's world (whole words, case
/// ignored): the world behind a picture is its places, weather and light,
/// and who is in it is said apart (whether it shows any, and the song's
/// crowd), so a clause of the world holding one is left out (the model
/// wrote "populated by various city dwellers" right after the sentence
/// of who the people are).
pub const CROWD_WORDS: &[&str] = &[
    "people",
    "person",
    "persons",
    "figure",
    "figures",
    "crowd",
    "crowds",
    "passers",
    "pedestrians",
    "residents",
    "dwellers",
    "inhabitants",
    "locals",
    "shoppers",
    "patrons",
    "vendors",
    "families",
    "workers",
    "men",
    "women",
    "children",
    "kids",
    "folk",
    "folks",
    "onlookers",
    "villagers",
    "townspeople",
    "tourists",
    "commuters",
];

/// A name as names are compared: lower case, without spaces, hyphens and
/// underscores.
fn plain(s: &str) -> String {
    (s.chars())
        .filter(|c| !" -_".contains(*c))
        .flat_map(char::to_lowercase)
        .collect()
}

/// How near `candidate` is to `written` as [`nearest`] orders them
/// (smaller is nearer): the same but for case and marks first, then one
/// holding the other (of three characters at least), then the fewest
/// characters changed.
fn nearness(written: &str, candidate: &str) -> (bool, bool, usize) {
    let (w, p) = (plain(written), plain(candidate));
    let held = |a: &str, b: &str| b.chars().count() >= 3 && a.contains(b);
    let holds = held(&p, &w) || held(&w, &p);
    (p != w, !holds, changes(&w, &p))
}

/// The nearest of `among` to `written` (none where `among` is empty), as
/// [`nearness`] orders them, the first of equals: what a name no one
/// knows is taken as, where the model was not asked again or answered no
/// better.
pub fn nearest<'a>(written: &str, among: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    (among.into_iter()).min_by_key(|c| nearness(written, c))
}

/// Whether `candidate` is near enough to `written` to be taken for it: the
/// same but for case and marks, one holding the other, or a third of its
/// characters changed at most. Where none is, a name no one knows is left
/// out rather than taken as something else.
pub fn near(written: &str, candidate: &str) -> bool {
    let (other, apart, changed) = nearness(written, candidate);
    !other || !apart || changed * 3 <= plain(written).chars().count()
}

/// The fewest characters added, taken away or changed to make `a` into
/// `b` (Levenshtein's distance).
fn changes(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut last = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let here = row[j + 1];
            row[j + 1] = (last + usize::from(ca != cb)).min(row[j] + 1).min(here + 1);
            last = here;
        }
    }
    row[b.len()]
}

/// The characters.
pub const CHARACTERS: Count = Count {
    what: "characters",
    asked: (0, 6),
    most: 6,
};
/// The words of a picture's prompt: the most taken is that of the prompt
/// with the sentences of who its people are and of the world behind it
/// (some 20 and 25 words), so neither is cut.
pub const PROMPT_WORDS: Count = Count {
    what: "words",
    asked: (30, 45),
    most: 96,
};
/// Every count the prompt says.
pub const COUNTS: [Count; 2] = [CHARACTERS, PROMPT_WORDS];

/// When the storyboard's look at the scenes drawn asks for some of them to
/// be rewritten (`super::check::Read::board`), and how many: where more
/// than `share` of them, and `fewest` at least, share something (a
/// character who could read as a portrait, the close-ups, one shot and
/// angle), as many are asked for as leave `leave_cast` of them (a
/// character) or `leave_shots` (close-ups, one camera). Kept in the plan's
/// hash, as it changes what is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Board {
    /// The fewest scenes that share something for it to be asked: a song
    /// of a few pictures with one character in two of them is no portrait
    /// session.
    pub fewest: usize,
    /// The share of the scenes drawn past which it is asked, (a, b): a/b.
    pub share: (usize, usize),
    /// The share of a character's scenes left by the rewrites.
    pub leave_cast: (usize, usize),
    /// The share of the close-ups, or of one camera's scenes, left.
    pub leave_shots: (usize, usize),
}

/// The storyboard's policy.
pub const BOARD: Board = Board {
    fewest: 3,
    share: (1, 2),
    leave_cast: (1, 2),
    leave_shots: (1, 3),
};

impl Board {
    /// Whether `n` of the `drawn` scenes drawn sharing something is asked:
    /// more than [`Board::share`] of them, and [`Board::fewest`] at least.
    pub fn asks(&self, n: usize, drawn: usize) -> bool {
        let (a, b) = self.share;
        n >= self.fewest && n * b > drawn * a
    }

    /// How many of `n` scenes (of the `drawn`) to rewrite so that
    /// `leave` of the scenes drawn are left (one at least).
    pub fn rewrite(&self, n: usize, drawn: usize, (a, b): (usize, usize)) -> usize {
        n.saturating_sub(drawn * a / b).max(1)
    }
}

/// The share of a cast's scenes drawn that show no one, at the least, (a,
/// b): a/b of them, rounded down (the prompt asks for one in four or
/// five). A cast's song with fewer is asked which scenes' lines are about
/// a place, a thing or the weather, and those show no one
/// (`super::check::Read::breathers`): the owner's wish, a song of people
/// is refreshing with a few pictures without them, and the cast still
/// carries most. Kept in the plan's hash, as it changes what is asked.
pub const BREATHERS: (usize, usize) = (1, 5);

/// The fewest of `drawn` scenes drawn of a cast's song that show no one
/// ([`BREATHERS`]).
pub fn breathers(drawn: usize) -> usize {
    let (a, b) = BREATHERS;
    drawn * a / b
}

/// The most scenes a plan has: those past it are merged into the last
/// kept (it shows on to the song's end), so every line keeps a picture.
/// Never said in the prompt: the model decides how many scenes the song
/// needs (most take 5 to 10).
pub const MOST_SCENES: usize = 20;

/// The most tokens an answer may take (20 scenes take about 3 000, the
/// characters a few hundred more).
pub const MOST_ANSWER: usize = 5_500;
/// The most tokens a song's two prompts are given room for, its reading's
/// and its plan's (the plan's measured before the reading took 9 268 to
/// 9 480, the lyrics and the looks' catalogue in brief, which it no longer
/// holds; the reading's is the lyrics and some 700 more); longer ones may
/// be short of room for their thought on any card.
pub const MOST_PROMPT: usize = 16_384;
/// The most tokens the model's thought over the reading may take, where
/// the context leaves it more (a guard against one that never ends).
pub const READING_THOUGHT: usize = 8_192;
/// The most tokens a scene's picture's answer may take (its fields and
/// prompt take some 150; it is written without a thought: the reading
/// has thought the song over, and a thought a picture cost some 900
/// tokens, 7 s on the 5080).
pub const SCENE_ANSWER: usize = 512;
/// The context a scene's picture is asked in, a conversation of its own:
/// room for its words (some 700 to 900 tokens: the reading, the cast's
/// looks, the lines) and its answer, not the whole plan's.
pub const SCENE_CONTEXT: usize = 4_096;
/// The most tokens the reading's answer may take (its three sentences and
/// its JSON take some 400).
pub const READING_ANSWER: usize = 1_024;
/// The most tokens the model's thought may take, where the context leaves
/// it more: a guard against a thought that never ends (the longest
/// measured was 1 743 tokens; one that never ends is cut off after about
/// 3 minutes on an RTX 5080).
pub const MOST_THOUGHT: usize = 16_384;
/// The most tokens the follow-up's questions take (each a sentence or
/// two, the nearest few choices listed).
pub const MOST_ASK: usize = 2_048;
/// The most tokens the model's thought over the follow-up may take, where
/// the context leaves it more.
pub const FOLLOW_UP_THOUGHT: usize = 4_096;
/// The most tokens the follow-up's answer (a small patch) may take: room
/// for a few scenes rewritten whole (about 120 tokens each) beside the
/// short answers.
pub const MOST_PATCH: usize = 2_048;
/// How long a line with no end is taken to last, seconds.
pub const UNTIMED_LINE_SECONDS: f64 = 5.0;
