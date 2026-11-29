//! An answer's fields read forgivingly: a field missing its default, one
//! unknown left out (said), a count past its most its first kept, a name
//! made a name, the words asking for writing found.

use serde_json::{Map, Value};

use super::super::cast;
use super::super::follow::figures;
use super::super::repair::{list, number, text};
use super::super::rules::{self, CHARACTERS};
use super::super::{Character, Shot};
use super::Drafted;

/// The answer's fields.
pub(super) const FIELDS: [&str; 3] = ["people", "characters", "scenes"];

/// A scene's fields (with those its first line is looked for in, and
/// `last_line`, which a model writes and the scenes' first lines make
/// needless: passed over).
const SCENE_FIELDS: [&str; 14] = [
    "first_line",
    "start_line",
    "line",
    "lines",
    "same_as",
    "section",
    "focal",
    "size",
    "motifs",
    "world",
    "shot",
    "characters",
    "prompt",
    "last_line",
];

/// The most motifs a scene keeps.
const SCENE_MOTIFS: usize = 3;

/// Words that say a feeling or an idea rather than something seen (whole
/// words, case ignored, a phrase's words in a row): a sentence of a
/// scene's prompt holding one is left out whole ([`visible`]).
const UNSEEN: &[&str] = &[
    "feel",
    "feels",
    "feeling",
    "feelings",
    "suggest",
    "suggests",
    "suggesting",
    "sense of",
    "hope",
    "hopes",
    "hopeful",
    "journey",
    "passage of time",
    "uncertain",
    "uncertainty",
    "evoke",
    "evokes",
    "evoking",
    "convey",
    "conveys",
    "conveying",
    "emotion",
    "emotions",
    "emotional",
    "symbol",
    "symbolic",
    "symbolizing",
    "symbolising",
    "represent",
    "represents",
    "representing",
    "representation",
    "metaphor",
    "embodies",
    "embodying",
    "longing",
    "yearning",
    "melancholy",
    "nostalgia",
    "nostalgic",
    // A motif or a theme is an idea, not a thing seen: "motifs of …" and
    // "the theme of …" held the lines' words, drawn as writing (a theme
    // park stays).
    "motif of",
    "motifs of",
    "the theme of",
    "themes of",
];

/// The fields a scene's first line is looked for in, in order: its own,
/// then what a model writes instead.
const FIRST_LINE: [&str; 4] = ["first_line", "start_line", "line", "lines"];

/// The fields of `fields` (of `what`) none of `known`, said left out in
/// `notes` (each once).
pub(super) fn unknown(
    fields: &Map<String, Value>,
    known: &[&str],
    what: &str,
    notes: &mut Vec<String>,
) {
    for key in fields.keys().filter(|k| !known.contains(&k.as_str())) {
        let note = format!("{what}'s field {key:?} is not asked for: left out");
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
}

/// The characters in `value` (a list of each's name and looks, or an
/// object of each's looks by its name): each named as [`rules::name`] has
/// it, its looks its appearance alone ([`cast::appearance`]); one without
/// a name or looks, one named twice, a group, and those past
/// [`CHARACTERS`]' most left out (each said in `notes`).
pub(super) fn characters(value: Option<&Value>, notes: &mut Vec<String>) -> Vec<Character> {
    let mut kept: Vec<Character> = Vec::new();
    let all = match value {
        Some(Value::Object(by_name)) => (by_name.iter())
            .map(|(name, looks)| serde_json::json!({"name": name, "looks": looks}))
            .collect(),
        other => list(other),
    };
    for v in all {
        if let Value::Object(fields) = &v {
            unknown(fields, &["name", "looks"], "a character", notes);
        }
        let written = text(v.get("name")).unwrap_or_default();
        let name = rules::name(&written);
        let (looks, doings) = looks_of(&text(v.get("looks")).unwrap_or_default());
        if !doings.is_empty() {
            notes.push(format!(
                "the character {written:?}'s looks are appearance only: {doings:?} left out"
            ));
        }
        if name.is_empty() || looks.is_empty() {
            notes.push(format!(
                "the character {written:?} without a name or looks: left out"
            ));
            continue;
        }
        if rules::is_group(&name) {
            notes.push(format!(
                "the character {name:?} is a group, no portrait: left to the scenes' prompts"
            ));
            continue;
        }
        if kept.iter().any(|c| c.name == name) {
            notes.push(format!("two characters named {name:?}: the first kept"));
            continue;
        }
        if name != written {
            notes.push(format!("the character {written:?} named {name:?}"));
        }
        kept.push(Character { name, looks });
    }
    notes.extend(CHARACTERS.hold(&mut kept));
    kept
}

/// A character's `written` looks as a portrait's prompt takes them: its
/// appearance alone ([`cast::appearance`]), without a part (between
/// commas) that quotes words (the model copied the lyrics' words about a
/// person into the looks, "described as 'mighty fine'", and a portrait
/// would write them); and what was left out.
pub(super) fn looks_of(written: &str) -> (String, Vec<String>) {
    let (looks, mut out) = cast::appearance(written);
    let (kept, gone): (Vec<&str>, Vec<&str>) = (looks.split(", ")).partition(|p| !quotes(p));
    out.extend(gone.into_iter().map(str::to_owned));
    (kept.join(", "), out)
}

/// A time written as the prompt tells them, minutes:seconds (`"1:32"`):
/// its seconds.
fn clock(written: &str) -> Option<f64> {
    let (m, s) = written.trim().split_once(':')?;
    let digits = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_digit());
    (digits(m) && s.len() == 2 && digits(s)).then(|| {
        let (m, s): (f64, f64) = (m.parse().unwrap_or(0.0), s.parse().unwrap_or(0.0));
        m * 60.0 + s
    })
}

/// A scene's `fields` read (the `at`th the model wrote): its first line (as a number, the first
/// figures of a string, or the first of a list; a time written as
/// minutes:seconds kept as that time, for the line sung then: see
/// [`super::place::by_the_clock`]), the scene it shows again (the same),
/// its characters among `characters` (a name no one described dropped, a
/// name twice once), each mending said in `notes`.
pub(super) fn scene(
    fields: &Map<String, Value>,
    at: usize,
    characters: &[Character],
    notes: &mut Vec<String>,
) -> Drafted {
    unknown(fields, &SCENE_FIELDS, "a scene", notes);
    // Each first line as written, and whether it was a time.
    let first = FIRST_LINE.iter().find_map(|key| match fields.get(*key) {
        Some(Value::Array(items)) => number(items.first()).map(|n| (n, false)),
        Some(Value::String(s)) => {
            (clock(s).map(|t| (t, true))).or_else(|| figures(s).map(|n| (n as f64, false)))
        }
        other => number(other).map(|n| (n, false)),
    });
    let written = first.map(|(n, _)| n);
    let first_time = first.filter(|(_, time)| *time).map(|(t, _)| t);
    let again = fields.get("same_as");
    let again_time = again.and_then(Value::as_str).and_then(clock);
    let same_as = (again_time.or(number(again))).map(|l| super::Again::Written(l.round() as i64));
    Drafted {
        at,
        written,
        times: (first_time, again_time),
        first: 0,
        standing: false,
        bounds: None,
        same_as,
        section: text(fields.get("section")).unwrap_or_default(),
        focal: text(fields.get("focal")).unwrap_or_default(),
        size: text(fields.get("size")).unwrap_or_default(),
        motifs: motifs(fields.get("motifs")),
        world: text(fields.get("world")).unwrap_or_default(),
        others: None,
        crowd: String::new(),
        shot: shot(text(fields.get("shot")).as_deref(), notes),
        characters: seen(fields.get("characters"), characters, notes),
        alone: false,
        prompt: text(fields.get("prompt")).unwrap_or_default(),
    }
}

/// A scene's motifs in `value`: its first [`SCENE_MOTIFS`], none empty (a
/// list's items, or one written as a string split at its commas).
pub(super) fn motifs(value: Option<&Value>) -> Vec<String> {
    let all: Vec<String> = match value {
        Some(Value::String(s)) => s.split(',').map(|m| m.trim().to_owned()).collect(),
        other => list(other).iter().filter_map(|v| text(Some(v))).collect(),
    };
    (all.into_iter())
        .filter(|m| !m.is_empty())
        .take(SCENE_MOTIFS)
        .collect()
}

/// Words a sentence does not end after (with its full stop): an
/// abbreviation before a name ("St. Louis", "Mr. Jones").
const ABBREVIATIONS: [&str; 9] = ["st", "mr", "mrs", "ms", "dr", "mt", "ft", "jr", "sr"];

/// Words a clause may start with: a part after a comma that starts with
/// one is a phrase of its own ("its sails torn"), never a word of a list.
const DETERMINERS: [&str; 12] = [
    "a", "an", "the", "its", "their", "his", "her", "this", "that", "these", "those", "some",
];
/// `text`'s sentences: each to a full stop, a question or an exclamation
/// mark before a space, but for one after an abbreviation
/// ([`ABBREVIATIONS`]) or a single letter.
fn sentences(text: &str) -> Vec<&str> {
    let (mut all, mut from) = (Vec::new(), 0);
    let bytes = text.as_bytes();
    for (k, c) in text.char_indices() {
        let ends = matches!(c, '.' | '!' | '?')
            && bytes.get(k + 1).is_none_or(|b| b.is_ascii_whitespace());
        let word = text[from..k].rsplit(|c: char| !c.is_alphanumeric()).next();
        let short = word.is_some_and(|w| {
            ABBREVIATIONS.contains(&w.to_lowercase().as_str()) || w.chars().count() == 1
        });
        if ends && !(c == '.' && short) {
            all.push(text[from..=k].trim());
            from = k + 1;
        }
    }
    all.push(text[from..].trim());
    all.retain(|s| !s.is_empty());
    all
}

/// A sentence's clauses: its parts between commas, a short part (one or
/// two words, neither a determiner first nor a word in "-ing", the commas
/// aside) joined with the one before: a list of adjectives is one phrase
/// with its noun ("casting a heavy, dark, melancholy shadow"), while a part
/// of its own ("gulls evoking longing", "a deep sky") is a clause.
fn clauses(sentence: &str) -> Vec<String> {
    let mut all: Vec<String> = Vec::new();
    for part in sentence.split(", ") {
        let words: Vec<String> = (part.split_whitespace())
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();
        let short = (1..=2).contains(&words.len())
            && !DETERMINERS.contains(&words[0].as_str())
            && !words.iter().any(|w| w.ends_with("ing"));
        match (short, all.last_mut()) {
            (true, Some(last)) => {
                last.push_str(", ");
                last.push_str(part);
            }
            _ => all.push(part.to_owned()),
        }
    }
    all
}
/// Marks that open or close a quotation, other than the straight single
/// quote (an apostrophe too: [`quotes`]).
const QUOTES: [char; 8] = ['"', '“', '”', '„', '«', '»', '‘', '‹'];

/// Words after a straight single quote that make it an apostrophe, not a
/// quotation ("beat 'em", "rock 'n' roll", "'til dawn").
const ELISIONS: [&str; 11] = [
    "em", "n", "til", "cause", "cos", "bout", "round", "tis", "twas", "neath", "kay",
];

/// Whether `clause` quotes words: a quotation mark ([`QUOTES`]), or a
/// straight single quote that opens a word of letters (one at a word's
/// start, not an elision: [`ELISIONS`]). Quoted words in a picture's
/// prompt (a lyric's, "motifs of 'shut 'em down'") are drawn as writing.
fn quotes(clause: &str) -> bool {
    let chars: Vec<char> = clause.chars().collect();
    let opens = (0..chars.len()).any(|k| {
        let starts = k == 0 || !chars[k - 1].is_alphanumeric();
        if chars[k] != '\'' || !starts {
            return false;
        }
        let word: String = (chars[k + 1..].iter())
            .take_while(|c| c.is_alphabetic())
            .collect();
        !word.is_empty() && !ELISIONS.iter().any(|e| e.eq_ignore_ascii_case(&word))
    });
    opens || clause.contains(QUOTES)
}

/// Whether `clause` says a feeling or an idea ([`felt`]), asks for writing
/// ([`text_word`]) or quotes words ([`quotes`]).
fn unseen(clause: &str) -> bool {
    felt(clause) || text_word(clause).is_some() || quotes(clause)
}

/// Whether `clause` says a feeling or an idea ([`UNSEEN`], whole words; a
/// capitalised word past the first, or before another, is a name: "Hope
/// Street").
fn felt(clause: &str) -> bool {
    let raw: Vec<&str> = rules::words(clause).collect();
    let capital = |k: usize| {
        raw.get(k)
            .is_some_and(|w| w.starts_with(char::is_uppercase))
    };
    let words: Vec<String> = (0..raw.len())
        .map(|k| match capital(k) && (k > 0 || capital(k + 1)) {
            true => String::new(),
            false => raw[k].to_lowercase(),
        })
        .collect();
    let feeling = UNSEEN.iter().any(|entry| {
        let parts: Vec<&str> = entry.split(' ').collect();
        (words.windows(parts.len())).any(|w| w.iter().zip(&parts).all(|(a, b)| a == b))
    });
    feeling
}

/// Words that are writing itself (whole words, case ignored): they ask for
/// text in a picture ([`text_word`]), and leave the clause of a picture's
/// focal element its focal element alone ([`focal_kept`]).
const WRITING: &[&str] = &[
    "text",
    "texts",
    "letter",
    "letters",
    "lettering",
    "writing",
    "handwriting",
    "written",
    "logo",
    "logos",
    "caption",
    "captions",
    "headline",
    "typography",
    "font",
    "graffiti",
    "inscription",
    "inscriptions",
];

/// Words of things klein draws with writing on them (whole words, case
/// ignored: a shop's or a street's sign, a billboard, a storefront, a
/// banner): they ask for text in a picture too ([`text_word`]), but a
/// picture's focal element keeps them (its subject).
const CARRIERS: &[&str] = &[
    "poster",
    "posters",
    "sign",
    "signs",
    "signage",
    "signboard",
    "billboard",
    "billboards",
    "storefront",
    "storefronts",
    "placard",
    "placards",
    "banner",
    "banners",
    "plaque",
];

/// The clause of a picture's `focal` element (as written) as its prompt
/// keeps it: as written where all of it can be drawn; else the focal
/// element alone, so the picture keeps its subject (a storefront, a sign, a
/// dove) and asks for no writing on it: where the clause holds a word that
/// is writing ([`WRITING`], but for the focal element's own), quotes words
/// ([`quotes`]: `a neon sign reading "MOTEL"`, drawn as writing) or says a
/// feeling or an idea ([`felt`]: "a nostalgic photograph").
fn focal_kept(clause: &str, focal: &str) -> String {
    let own = rules::lower(focal);
    let written =
        (rules::lower(clause).iter()).any(|w| WRITING.contains(&w.as_str()) && !own.contains(w));
    match written || quotes(clause) || felt(clause) {
        true => focal.trim().to_owned(),
        false => clause.to_owned(),
    }
}
/// `prompt` with only what can be seen and nothing written ([`kept`]),
/// then its colour words taken out (the house style sets the colours:
/// [`colourless`]); and the clauses left out.
pub fn visible(prompt: &str) -> (String, Vec<String>) {
    focused(prompt, "")
}

/// A picture's `prompt` as [`visible`] has it, but that the clause of its
/// `focal` element (one that names it) is never left out: it keeps the
/// thing, alone where the rest of the clause cannot be drawn
/// ([`focal_kept`]), so the picture always has its subject.
pub(super) fn focused(prompt: &str, focal: &str) -> (String, Vec<String>) {
    let (kept, out) = kept(prompt, true, |_| false, focal);
    (colourless(&kept), out)
}

/// The world behind a picture as its prompt takes it: [`visible`], and
/// without a clause that puts people into it ([`rules::CROWD_WORDS`]: who
/// is in a picture is said apart, and only where it shows any); and the
/// clauses left out.
pub(super) fn world_of(world: &str) -> (String, Vec<String>) {
    let (kept, out) = kept(world, true, |c| rules::holds(c, rules::CROWD_WORDS), "");
    (colourless(&kept), out)
}

/// Who a picture's people are (`written`: the song's crowd, or the
/// picture's own) as its prompt takes it: only what can be seen and
/// nothing written ([`kept`]), its first letter and its colour words as
/// written (a skin tone is a colour, and "Black" or "white" says who the
/// people are); nothing where it says no one ([`NO_ONE`]: a sentence of
/// people would draw some into a quiet picture); and the clauses left out.
pub(super) fn crowd_said(written: &str) -> (String, Vec<String>) {
    let said = written.trim().trim_end_matches(['.', '!']).trim_end();
    match NO_ONE.iter().any(|n| n.eq_ignore_ascii_case(said)) {
        true => (String::new(), Vec::new()),
        false => kept(written, false, |_| false, ""),
    }
}

/// What a model writes for "no people" where it was asked for an empty
/// string (ASCII case ignored, a full stop after it too).
const NO_ONE: [&str; 9] = [
    "",
    "none",
    "no one",
    "nobody",
    "no people",
    "n/a",
    "null",
    "nothing",
    "-",
];

/// `text` with only what can be seen and nothing written: in each
/// sentence ([`sentences`]) each clause ([`clauses`]) saying a feeling or
/// an idea, asking for writing or quoting words ([`unseen`]: "a billboard
/// of a smiling woman", "a sign above the bar", "motifs of 'shut 'em
/// down'"), or one `also` leaves out, left out, the clauses before and
/// after it kept (a sentence whose every clause goes, gone), but for the
/// clause of the `focal` element (where one is given): never left out, its
/// focal element alone where the rest of it cannot be drawn
/// ([`focal_kept`]; gone only where the focal element itself quotes words);
/// each sentence `capitalised` (else its first letter as written); and the
/// clauses left out.
fn kept(
    text: &str,
    capitalised: bool,
    also: fn(&str) -> bool,
    focal: &str,
) -> (String, Vec<String>) {
    // The focal element's words, in a row, as whole words of the clause.
    let (said, focal) = (focal.trim(), rules::lower(focal));
    let of_focal = |c: &str| {
        let words = rules::lower(c);
        !focal.is_empty() && words.windows(focal.len()).any(|w| w == focal.as_slice())
    };
    let (mut kept, mut out) = (Vec::new(), Vec::new());
    for sentence in sentences(text) {
        let stop = sentence
            .chars()
            .last()
            .filter(|c| matches!(c, '.' | '!' | '?'));
        let body = sentence.trim_end_matches(['.', '!', '?']);
        // The focal element's clause (its focal element alone where the
        // rest cannot be drawn) goes only where it quotes words.
        let keep = |c: &String| {
            let gone = match of_focal(c) {
                true => quotes(c),
                false => unseen(c),
            };
            !gone && !also(c) && !c.trim().is_empty()
        };
        let (seen, unseen): (Vec<String>, Vec<String>) = (clauses(body).into_iter())
            .map(|c| match of_focal(&c) {
                true => focal_kept(&c, said),
                false => c,
            })
            .partition(keep);
        out.extend(unseen);
        if !seen.is_empty() {
            let mut kept_sentence = seen.join(", ");
            kept_sentence.push(stop.unwrap_or('.'));
            kept.push(match capitalised {
                true => super::capitalised(&kept_sentence),
                false => kept_sentence,
            });
        }
    }
    (kept.join(" "), out)
}

/// Colour words, taken out of a scene's prompt ([`colourless`]): words
/// that are colours only. A thing whose name is also a colour (an orange,
/// a rose, gold, olive, ivory, a navy) stays: removed, it left a prompt
/// without its focal element ("A single, half the frame" of a song of a
/// rose), and the house style sets the colours anyway.
const COLOURS: &[&str] = &[
    "red",
    "reds",
    "reddish",
    "yellow",
    "yellows",
    "yellowish",
    "green",
    "greens",
    "greenish",
    "blue",
    "blues",
    "bluish",
    "purple",
    "purples",
    "purplish",
    "indigo",
    "pink",
    "pinks",
    "pinkish",
    "magenta",
    "cyan",
    "teal",
    "turquoise",
    "aqua",
    "golden",
    "silvery",
    "black",
    "white",
    "grey",
    "gray",
    "greys",
    "grays",
    "brown",
    "browns",
    "beige",
    "crimson",
    "scarlet",
    "vermilion",
    "azure",
    "cerulean",
    "cobalt",
    "ochre",
    "mauve",
    "maroon",
    "burgundy",
    "sepia",
    "rainbow-coloured",
    "rainbow-colored",
    "pastel",
    "pastels",
    "neon",
];

/// Words that only say how a colour looks, taken out with one right after
/// them ([`COLOURS`]).
const SHADES: &[&str] = &[
    "bright", "deep", "dark", "light", "pale", "soft", "vivid", "electric", "bruised", "searing",
    "hot", "dusty", "muted", "rich", "warm", "cool", "icy",
];

/// Phrases of light that hold a colour word ([`COLOURS`]), kept whole
/// where a prompt's colours are taken out ([`colourless`]): a light, not a
/// colour. A medium's ("charcoal drawing", "black and white") is not kept:
/// the pictures are the house style's.
const LIGHTS: &[&str] = &["golden hour", "blue hour", "neon glow"];

/// `text` without its colour words ([`COLOURS`], each with a shade word
/// right before it, "and" or "or" between two of them; a phrase of light,
/// [`LIGHTS`], kept; a colour that says who people are, capitalised as a
/// name is, kept: [`rules::names_people`], "two Black teenagers"), tidied:
/// a scene's prompt, its colours the house style's.
fn colourless(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let cores: Vec<String> = (words.iter())
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
                .to_lowercase()
        })
        .collect();
    let mut light = vec![false; words.len()];
    for phrase in LIGHTS {
        let parts: Vec<&str> = phrase.split(' ').collect();
        for at in 0..(words.len() + 1).saturating_sub(parts.len()) {
            if (parts.iter().enumerate()).all(|(k, p)| cores[at + k] == *p) {
                light[at..at + parts.len()].fill(true);
            }
        }
    }
    // A word that ends a part (with a comma or a sentence's end), one that
    // opens one (the first, or after one that ends one), and the word
    // after it in its part.
    let ends = |i: usize| words[i].ends_with([',', ';', ':', '.', '!', '?']);
    let first = |i: usize| i == 0 || ends(i - 1);
    let next = |i: usize| {
        let after = words.get(i + 1).filter(|_| !ends(i))?;
        Some(after.trim_matches(|c: char| !c.is_alphanumeric()))
    };
    let colour = |i: usize| {
        let c = cores[i].as_str();
        let pieces = || c.split('-');
        let shaded = pieces().all(|p| COLOURS.contains(&p) || SHADES.contains(&p))
            && pieces().any(|p| COLOURS.contains(&p));
        let word = words[i].trim_matches(|c: char| !c.is_alphanumeric());
        let people = rules::names_people(word, first(i), next(i));
        !light[i] && !c.is_empty() && !people && (COLOURS.contains(&c) || shaded)
    };
    let mut gone = vec![false; words.len()];
    for i in 0..words.len() {
        if !colour(i) {
            continue;
        }
        gone[i] = true;
        if i > 0 && !light[i - 1] && SHADES.contains(&cores[i - 1].as_str()) {
            gone[i - 1] = true;
        }
        if i >= 2 && matches!(cores[i - 1].as_str(), "and" | "or") && gone[i - 2] {
            gone[i - 1] = true;
        }
    }
    tidied(&words, &gone)
}

/// `words` without those `gone`: the punctuation a word gone ended with
/// kept with the one before, the joining words left dangling and doubled
/// commas tidied.
fn tidied(words: &[&str], gone: &[bool]) -> String {
    let mut out: Vec<String> = Vec::new();
    for (w, &gone) in words.iter().zip(gone) {
        if !gone {
            out.push((*w).to_owned());
            continue;
        }
        let tail: String = w
            .chars()
            .rev()
            .take_while(|c| ",.;:".contains(*c))
            .collect();
        if let (Some(last), false) = (out.last_mut(), tail.is_empty()) {
            last.push_str(&tail);
        }
    }
    let mut text = out.join(" ");
    for dangling in [" of,", " in,", " with,", " and,", " or,"] {
        text = text.replace(dangling, ",");
    }
    for end in [" of", " in", " with", " and", " or"] {
        if let Some(t) = text.strip_suffix(end) {
            text = t.to_owned();
        }
    }
    while text.contains(",,") {
        text = text.replace(",,", ",");
    }
    text.trim_matches(|c: char| c == ',' || c.is_whitespace())
        .to_owned()
}

/// The characters a scene's `value` lists, among `characters`: a name no
/// one described dropped, a name twice once (each said in `notes`).
pub(super) fn seen(
    value: Option<&Value>,
    characters: &[Character],
    notes: &mut Vec<String>,
) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    for v in list(value) {
        let Some(written) = text(Some(&v)) else {
            continue;
        };
        let name = rules::name(&written);
        if !characters.iter().any(|c| c.name == name) {
            notes.push(format!(
                "a scene names {written:?}, whom no one described: the name dropped"
            ));
        } else if !seen.contains(&name) {
            seen.push(name);
        }
    }
    seen
}

/// The shot `written`: by its name, a close one or a far one by what it
/// says, else medium (said in `notes`, but where it is its name or none
/// is written).
pub(super) fn shot(written: Option<&str>, notes: &mut Vec<String>) -> Shot {
    let Some(written) = written.filter(|w| !w.is_empty()) else {
        return Shot::Medium;
    };
    let w = written.to_lowercase();
    let far = [
        "wide",
        "aerial",
        "establishing",
        "long",
        "landscape",
        "panoram",
    ];
    let shot = match w.as_str() {
        "wide" => return Shot::Wide,
        "medium" => return Shot::Medium,
        "close-up" => return Shot::CloseUp,
        w if w.contains("close") => Shot::CloseUp,
        w if far.iter().any(|f| w.contains(f)) => Shot::Wide,
        _ => Shot::Medium,
    };
    notes.push(format!("the shot {w:?} taken as {:?}", shot.name()));
    shot
}

/// Who the song's crowd is as `value` writes it: an object of who they
/// are, their heritage and their skin tone (`"who"`, `"heritage"`,
/// `"skin"`) made one phrase ("New Yorkers, African American, dark brown
/// skin": who they are not said, "people"; "skin" put after a skin tone
/// that does not say it), or a string as it is; empty where it is neither.
pub(super) fn crowd_of(value: Option<&Value>) -> String {
    let Some(Value::Object(fields)) = value else {
        return text(value).unwrap_or_default().trim().to_owned();
    };
    let part = |key: &str| text(fields.get(key)).unwrap_or_default().trim().to_owned();
    let mut who = part("who");
    if who.is_empty() {
        who = "people".to_owned();
    }
    let skin = part("skin");
    let skin = match skin.is_empty() || rules::says_skin(&skin) {
        true => skin,
        false => format!("{skin} skin"),
    };
    let said: Vec<String> = [part("heritage"), skin]
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect();
    match said.is_empty() {
        true => String::new(),
        false => format!("{who}, {}", said.join(", ")),
    }
}
/// The first word of `prompt` that asks for text in a picture: writing
/// itself ([`WRITING`]) or a thing that carries it ([`CARRIERS`]).
pub fn text_word(prompt: &str) -> Option<&str> {
    rules::words(prompt).find(|w| {
        let w = w.to_lowercase();
        WRITING.contains(&w.as_str()) || CARRIERS.contains(&w.as_str())
    })
}

/// The words of the lines of a scene, one after another: what a scene
/// with nothing else is drawn of.
pub(super) fn words_of(lines: &[String]) -> String {
    let words: Vec<&str> = (lines.iter())
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    words.join(", ")
}

/// A line's words, as two lines are compared: its letters and figures in
/// lower case, a space between its words.
pub(super) fn plain(line: &str) -> String {
    rules::lower(line).join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt without its colours, phrase by phrase: a colour with its
    /// shade word and the "and" between two of them out, a phrase of light
    /// kept, a thing whose name is also a colour (a rose, an orange, gold,
    /// charcoal) kept, the rest as written.
    #[test]
    fn a_prompt_s_colours_go_and_its_lights_stay() {
        let table: &[(&str, &str)] = &[
            ("warm golden hour light", "warm golden hour light"),
            (
                "cool blue hour dusk, a neon glow",
                "cool blue hour dusk, a neon glow",
            ),
            ("golden-hour light", "golden-hour light"),
            ("a charcoal drawing texture", "a charcoal drawing texture"),
            ("a single rose is visible", "a single rose is visible"),
            (
                "an orange on the table, gold coins",
                "an orange on the table, gold coins",
            ),
            ("black and white film grain", "film grain"),
            ("deep blue and red gradients", "gradients"),
            ("charcoal grey fills", "charcoal fills"),
            ("bright yellow highlights", "highlights"),
            ("flat fills of pastel", "flat fills"),
            ("rainbow-coloured kites", "kites"),
            ("soft glow, warm grain", "soft glow, warm grain"),
            (
                "A quay at dusk, red boats, a pale-blue sky.",
                "A quay at dusk, boats, a sky.",
            ),
            // A colour that says who people are stays, capitalised as a
            // name is; a part's first word only alone or before a person.
            (
                "two Black teenagers on a stoop",
                "two Black teenagers on a stoop",
            ),
            (
                "Black boots by the door, two White Russians in black coats",
                "boots by the door, two White Russians in coats",
            ),
            ("a crowd, White curtains", "a crowd, curtains"),
            (
                "Black teenagers on a stoop, Black leather jackets",
                "Black teenagers on a stoop, leather jackets",
            ),
        ];
        let wrong: Vec<String> = (table.iter())
            .filter(|(phrase, want)| colourless(phrase) != *want)
            .map(|(phrase, want)| format!("{phrase:?}: {:?}, not {want:?}", colourless(phrase)))
            .collect();
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A picture's focal element keeps its clause where all of it can be
    /// drawn, and is all that is left of it where the rest quotes words or
    /// says a feeling or an idea (the picture keeps its subject); another
    /// clause of those goes, and a focal element that quotes words itself
    /// goes too.
    #[test]
    fn a_focal_clause_keeps_its_subject() {
        for (prompt, focal, want) in [
            (
                "A motel sign reading \"VACANCY\" over the lot, gulls on the wire.",
                "motel sign",
                "Motel sign, gulls on the wire.",
            ),
            (
                "A neon sign reading \"MOTEL\" above the door.",
                "sign",
                "Sign.",
            ),
            (
                "A nostalgic photograph on the mantel, a clock beside it.",
                "photograph",
                "Photograph, a clock beside it.",
            ),
            ("A symbolic white dove over the harbour.", "dove", "Dove."),
            (
                "A dove over the harbour, a nostalgic glow.",
                "dove",
                "A dove over the harbour.",
            ),
            ("The word 'home' carved in the sand.", "the word 'home'", ""),
        ] {
            assert_eq!(focused(prompt, focal).0, want, "{prompt}");
        }
    }

    /// The world behind a picture is its places, weather and light: a
    /// clause that puts people into it goes (they are said apart), the
    /// rest stays; a theme park is a place, not a theme.
    #[test]
    fn a_world_has_no_people_and_a_theme_park_stays() {
        let (world, out) = world_of(
            "A busy street at dusk, populated by various city dwellers, warm streetlights over \
             wet cobbles. Figures move through the rain.",
        );
        assert_eq!(
            world,
            "A busy street at dusk, warm streetlights over wet cobbles."
        );
        assert_eq!(out.len(), 2, "{out:?}");
        let park = "A neon-lit theme park at night, the theme of loyalty in the air.";
        assert_eq!(visible(park).0, "A neon-lit theme park at night.");
    }
}
