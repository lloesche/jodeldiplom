//! An answer's fields read forgivingly: a field missing its default, one
//! unknown left out (said), a count past its most its first kept, a name
//! made a name, the words asking for writing found.

use serde_json::{Map, Value};

use super::super::cast;
use super::super::follow::figures;
use super::super::repair::{list, number, text};
use super::super::rules::{self, CHARACTERS, KEYWORDS, MOTIFS, PALETTE};
use super::super::{Character, Confidence, Rgb, Shot, Style};
use super::{ArtRead, Drafted, StyleRead};

/// Words that ask for text in a picture (whole words, case ignored), or
/// for a thing klein draws with writing on it (a shop's or a street's sign,
/// a billboard, a storefront, a banner, an inscription): the image model
/// would write it.
const TEXT_WORDS: &[&str] = &[
    "text",
    "texts",
    "letter",
    "letters",
    "lettering",
    "writing",
    "handwriting",
    "written",
    "poster",
    "posters",
    "logo",
    "logos",
    "caption",
    "captions",
    "headline",
    "typography",
    "font",
    "graffiti",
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
    "inscription",
    "inscriptions",
    "plaque",
];

/// The answer's fields.
pub(super) const FIELDS: [&str; 4] = ["characters", "scenes", "art", "shader"];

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
];

/// The fields a scene's first line is looked for in, in order: its own,
/// then what a model writes instead.
const FIRST_LINE: [&str; 4] = ["first_line", "start_line", "line", "lines"];

/// The art's fields.
const ART_FIELDS: [&str; 9] = [
    "knowledge",
    "confidence",
    "genre",
    "era",
    "style",
    "style_keywords",
    "palette",
    "motifs",
    "why",
];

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
        let (looks, doings) = cast::appearance(&text(v.get("looks")).unwrap_or_default());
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
        shot: shot(text(fields.get("shot")).as_deref(), notes),
        characters: seen(fields.get("characters"), characters, notes),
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
/// Whether `clause` says a feeling or an idea ([`UNSEEN`], whole words; a
/// capitalised word past the first, or before another, is a name: "Hope
/// Street") or asks for writing ([`text_word`]).
fn unseen(clause: &str) -> bool {
    let raw: Vec<&str> = (clause.split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .collect();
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
    feeling || text_word(clause).is_some()
}

/// `prompt` with only what can be seen and nothing written: in each
/// sentence ([`sentences`]) each clause ([`clauses`]) saying a feeling or
/// an idea, or asking for writing ([`unseen`]: "a billboard of a smiling
/// woman", "a sign above the bar"), left out, the clauses before and after
/// it kept (a sentence whose every clause goes, gone); then its colour
/// words taken out (its palette is the cover's or the plan's:
/// [`crate::core::story::cover::colourless`]); and the clauses left out.
pub fn visible(prompt: &str) -> (String, Vec<String>) {
    let (mut kept, mut out) = (Vec::new(), Vec::new());
    for sentence in sentences(prompt) {
        let stop = sentence
            .chars()
            .last()
            .filter(|c| matches!(c, '.' | '!' | '?'));
        let body = sentence.trim_end_matches(['.', '!', '?']);
        let (seen, unseen): (Vec<String>, Vec<String>) =
            clauses(body).into_iter().partition(|c| !unseen(c));
        out.extend(unseen);
        if !seen.is_empty() {
            let mut kept_sentence = seen.join(", ");
            kept_sentence.push(stop.unwrap_or('.'));
            kept.push(super::capitalised(&kept_sentence));
        }
    }
    let seen = crate::core::story::cover::colourless(&kept.join(" "));
    (seen, out)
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

/// The art's style in `value` (the art's object), as written where it is
/// none of them, and its keywords, those asking for writing left out, the
/// count past its most (each said in `notes`).
pub(super) fn style(value: Option<&Value>, notes: &mut Vec<String>) -> StyleRead {
    let field = |key: &str| value.and_then(|v| v.get(key));
    let written = text(field("style")).unwrap_or_default();
    // A list of keywords is taken as written one after another.
    let keywords: Vec<String> = match field("style_keywords") {
        Some(Value::Array(items)) => items.iter().filter_map(|v| text(Some(v))).collect(),
        other => (text(other).unwrap_or_default().split(','))
            .map(|k| k.trim().to_owned())
            .collect(),
    };
    let mut keywords: Vec<String> = (keywords.into_iter())
        .filter(|k| !k.is_empty())
        .filter(|k| match text_word(k) {
            Some(word) => {
                notes.push(format!(
                    "the keyword {k:?} asks for writing ({word:?}): left out"
                ));
                false
            }
            None => true,
        })
        .collect();
    notes.extend(KEYWORDS.hold(&mut keywords));
    StyleRead {
        style: Style::named(&written).ok_or(written),
        keywords: keywords.join(", "),
    }
}

/// The art in `value`, a field missing its default, colours that are none
/// left out, the counts past their most (each said in `notes`); its style
/// is read apart ([`style`]).
pub(super) fn art(value: Option<&Value>, notes: &mut Vec<String>) -> ArtRead {
    let field = |key: &str| value.and_then(|v| v.get(key));
    let words = |key: &str| text(field(key)).unwrap_or_default();
    if let Some(Value::Object(fields)) = value {
        unknown(fields, &ART_FIELDS, "the art", notes);
    }
    let confidence = match words("confidence").to_lowercase().as_str() {
        "high" => Confidence::High,
        "medium" => Confidence::Medium,
        "low" => Confidence::Low,
        other => {
            notes.push(format!("the confidence {other:?} taken as \"low\""));
            Confidence::Low
        }
    };
    let mut palette = Vec::new();
    for v in list(field("palette")) {
        let written = text(Some(&v)).unwrap_or_default();
        match colour(&written) {
            Some(rgb) => palette.push(rgb),
            None => notes.push(format!(
                "the colour {written:?} is no \"#rrggbb\": left out"
            )),
        }
    }
    notes.extend(PALETTE.hold(&mut palette));
    let mut motifs: Vec<String> = (list(field("motifs")).iter())
        .filter_map(|v| text(Some(v)))
        .filter(|m| !m.is_empty())
        .collect();
    notes.extend(MOTIFS.hold(&mut motifs));
    ArtRead {
        knowledge: words("knowledge"),
        confidence,
        genre: words("genre"),
        era: words("era"),
        palette,
        motifs,
        why: words("why"),
    }
}

/// The colour `written`: `#rrggbb`, its `#` missing, or `#rgb`.
fn colour(written: &str) -> Option<Rgb> {
    let hex = written.trim().trim_start_matches('#');
    let long: String = match hex.len() {
        3 => hex.chars().flat_map(|c| [c, c]).collect(),
        _ => hex.to_owned(),
    };
    format!("#{long}").parse().ok()
}

/// The first word of `prompt` that asks for text in a picture.
pub fn text_word(prompt: &str) -> Option<&str> {
    prompt
        .split(|c: char| !c.is_alphanumeric())
        .find(|w| TEXT_WORDS.iter().any(|t| t.eq_ignore_ascii_case(w)))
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
    let words: Vec<String> = (line.split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    words.join(" ")
}
