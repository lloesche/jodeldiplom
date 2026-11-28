//! The look of a song's cover, the look its story's pictures are drawn in
//! ([`CoverLook`]): how the cover is rendered, never what it shows, as the
//! language model sees it, and its palette as code measures it
//! ([`paints`]).
//!
//! The model is asked in two turns of one conversation, the cover before
//! the first: whether the cover is a photograph or an artwork, what it
//! knows of the album and its era a hint ([`kind_ask`], read by [`kind`]);
//! then for a photograph the kind and era of photography and its lens,
//! light, grade and grain ([`PHOTO_ASK`]), for an artwork its medium with
//! an era or movement, how densely it fills its space and the patterns its
//! movement is known for, and its lines, fills, texture and light
//! ([`ART_ASK`]): a medium line, then four to six traits ([`read`]); an
//! artwork's density and patterns lead the pictures' prompts
//! ([`CoverLook::words`]). A third turn, apart from the look, asks who is
//! on the cover ([`PEOPLE_ASK`], read by [`people`]): their gender, age,
//! ethnicity and skin tone, for the cast's looks only, never the look.
//!
//! What slips in that the pictures must not take from the cover is
//! cleaned out, each said, in one pipeline ([`Phrase`]): a phrase is taken
//! apart into tokens (a hyphen's parts each one: "flower-filled" names a
//! flower), the rendering phrases ([`RENDERING`]: "charcoal drawing",
//! "black and white", "eye-level", …) are masked, and only what the mask
//! leaves is looked up in the lists, the colours' too. A trait (or a
//! phrase of an artwork's density or patterns) is left out where it names
//! a subject (a person, an animal, an object, a place, the sky, writing:
//! [`CONTENT`]), speaks design theory ([`DESIGN`]), names a frame or a
//! border around the picture ([`FRAMES`]) or, on an artwork, a
//! photograph's words ([`PHOTO`]); what the cover is as a thing (a poster,
//! a sleeve: [`THINGS`]) and colour names ([`COLOURS`], the palette is
//! measured; but in a trait about lines, "thick black outlines") are taken
//! out of it. The medium line loses only the words of those (design,
//! frames, things, colours), never itself, and keeps its subject words (a
//! "landscape painting" is a genre, not a subject).
//!
//! The palette: the cover's colours merged where they are near
//! ([`NEAR`] apart in CIELAB), of [`LEAST_SHARE`] of it or more, the
//! [`MOST_PAINTS`] most distinct (the largest first, then each the one
//! farthest from those taken: a dark cover keeps its accents), each by the
//! nearest of a table of plain names ([`NAMES`]) and its hex.

use std::ops::Range;

use serde_json::Value;

use super::repair::{self, text};
use super::Rgb;
use crate::work::picture::{lab, Colour};

/// The first question, the cover shown before it: is it a photograph or
/// an artwork (`title` by `artist`: what the model knows of the album may
/// help)?
pub fn kind_ask(title: &str, artist: &str) -> String {
    format!(
        "This is the album cover of \"{title}\" by {artist}. Is the cover a photograph, or an \
         artwork (a painting, drawing, print, digital illustration or collage)? What you know of \
         this album and its era may help; say when you are unsure.\nAnswer only JSON: {{\"kind\": \
         \"photograph\" or \"artwork\", \"sure\": true or false, \"why\": \"one sentence\"}}"
    )
}

/// The second question for a photograph.
pub const PHOTO_ASK: &str = r#"It is a photograph. Say how it is photographed, so that a photographer could shoot a completely different picture in exactly this way.
First name the kind and era of photography in a few words, for example "glossy 1990s studio fashion photograph", "grainy 1970s 35 mm night photograph", "soft-focus 1980s colour portrait photograph".
Then give 4 to 6 concrete visible traits: the lens and depth of field, the light, the colour grade, the grain or sharpness, how the picture is filled. Each a short phrase, e.g. "shallow depth of field", "hard flash from the front", "warm faded grade", "heavy film grain".
Never describe what it shows (no people, faces, objects, places, text or logos) and never name colours (the palette is measured separately). Do not use design-theory words such as implied, negative space, motifs, layering, balance, emphasis, composition, rhythmic or structural.
Answer only JSON: {"style": "kind and era of photography", "traits": ["4 to 6 traits"]}"#;

/// The second question for an artwork.
pub const ART_ASK: &str = r#"It is an artwork. Say how it is rendered, so that a painter could paint a completely different picture in exactly this style.
First name the rendering concretely as a medium plus an era or movement a painter would recognise, in a few words, for example "fauvist oil painting with thick strokes", "art nouveau ornamental ink engraving", "1980s airbrush illustration".
Then say how densely the space is filled: every area filled with no empty space, or large empty areas.
Then name the patterns and ornament that movement is known for and fills its space with, in abstract terms only, never objects, for example "art nouveau whiplash curves", "ukiyo-e flowing line patterns", "bauhaus geometric blocks", "psychedelic swirls"; or none.
Then give 4 to 6 concrete visible traits: the lines, the fills, the texture, the light. Each a short phrase a painter could follow, e.g. "thick black outlines", "flat unshaded fills", "coarse halftone dots".
Never describe what the cover shows (no people, faces, objects, places, text or logos) and never name colours (the palette is measured separately). Do not use design-theory words such as implied, negative space, motifs, layering, balance, emphasis, composition, rhythmic or structural.
Answer only JSON: {"style": "medium plus era or movement", "density": "how the space is filled", "patterns": "the patterns and ornament, or none", "traits": ["4 to 6 traits"]}"#;

/// The third question, apart from the look: who is on the cover, for the
/// cast's looks only ([`people`]: the narrator looks like the artist by
/// default), never for how the pictures are drawn.
pub const PEOPLE_ASK: &str = r#"Now only the people on the cover, if any: for each person shown, say how they look in a few words: gender, apparent age, ethnicity and skin tone, hair, build.
Answer only JSON: {"people": ["a few words for each person"]}, an empty list when the cover shows no person."#;

/// The version of how the answers are read (the lists and the cleaning):
/// a plan's file names it, so a change reads the cover again.
pub const READING: u32 = 4;

/// The most tokens the first answer takes.
pub const KIND_ANSWER: usize = 120;
/// The most tokens the second answer takes.
pub const STYLE_ANSWER: usize = 300;
/// The most tokens the third answer takes.
pub const PEOPLE_ANSWER: usize = 200;
/// The most people of the cover kept.
pub const MOST_PEOPLE: usize = 4;

/// The traits kept at most.
pub const MOST_TRAITS: usize = 6;
/// The words of a trait kept at most.
pub const TRAIT_WORDS: usize = 12;
/// The words of the medium line kept at most.
pub const MEDIUM_WORDS: usize = 12;
/// The words of an artwork's density, and of its patterns, kept at most.
pub const LEAD_WORDS: usize = 8;

/// The least share of the cover a colour of the palette takes.
pub const LEAST_SHARE: f32 = 0.04;
/// The most colours a palette names.
pub const MOST_PAINTS: usize = 5;
/// How near in CIELAB two of the cover's colours are merged.
pub const NEAR: f32 = 25.0;

/// Words that name what a cover shows rather than how it is rendered
/// (each also as its plural).
pub const CONTENT: &[&str] = &[
    "man",
    "men",
    "woman",
    "women",
    "girl",
    "boy",
    "people",
    "person",
    "figure",
    "face",
    "portrait",
    "head",
    "body",
    "bodies",
    "child",
    "children",
    "kid",
    "baby",
    "singer",
    "guitar",
    "piano",
    "microphone",
    "hand",
    "eye",
    "hair",
    "animal",
    "bird",
    "cat",
    "dog",
    "horse",
    "fish",
    "flower",
    "tree",
    "leaf",
    "leaves",
    "car",
    "house",
    "building",
    "street",
    "city",
    "cities",
    "book",
    "key",
    "sky",
    "skies",
    "cloud",
    "sun",
    "moon",
    "star",
    "sea",
    "ocean",
    "beach",
    "water",
    "wave",
    "mountain",
    "landscape",
    "forest",
    "human",
    "silhouette",
    "subject",
    "character",
    "letter",
    "text",
    "typography",
    "title",
    "logo",
    "word",
    "lettering",
];

/// Phrases of how a picture is rendered that hold a word of one of the
/// lists ([`CONTENT`], [`COLOURS`], [`DESIGN`], [`FRAMES`], [`THINGS`]):
/// masked before any list is looked at (with a hyphen or a space between
/// their words, their words also in the plural).
pub const RENDERING: &[&str] = &[
    // Media and modes a colour word names.
    "charcoal drawing",
    "charcoal sketch",
    "charcoal shading",
    "soft pastel",
    "oil pastel",
    "pastel drawing",
    "gold leaf",
    "silver gelatin",
    "black and white",
    "sepia tone",
    "sepia toned",
    "neon glow",
    // Kinds of picture and light a subject word names.
    "comic book",
    "children's book",
    "picture book",
    "street art",
    "street photography",
    "low key",
    "high key",
    "water based",
    "sun bleached",
    "sun faded",
    "wave pattern",
    "wave line",
    "waves of line",
    // Views and hands.
    "bird's eye",
    "eye level",
    "head on",
    "hand drawn",
    "hand painted",
    "hand lettered",
    "hand coloured",
    "hand colored",
    "hand tinted",
    "hand cut",
    "hand made",
    "hand printed",
    // How the picture is filled, no frame around it.
    "fill the frame",
    "filling the frame",
    "frame filled",
    "full frame",
    "in the frame",
    "in frame",
    "of the frame",
    "tightly framed",
    "centrally framed",
    "loosely framed",
    // A photograph's light and grade.
    "key light",
    "key lighting",
    "golden hour",
    "blue hour",
    "white balance",
    // A medium, not a poster; a photograph's range, not design.
    "poster paint",
    "dynamic range",
];

/// Design theory, which says nothing a painter could follow.
pub const DESIGN: &[&str] = &[
    "implied",
    "negative space",
    "motif",
    "motifs",
    "layering",
    "layered",
    "balance",
    "balanced",
    "emphasis",
    "composition",
    "compositional",
    "rhythmic",
    "rhythm",
    "structural",
    "visual weight",
    "juxtaposition",
    "hierarchy",
    "dynamic",
];

/// Colour words, taken out of a trait (the palette is measured), and the
/// words that only say how a colour looks, taken with one right after.
pub const COLOURS: &[&str] = &[
    "red",
    "reds",
    "reddish",
    "orange",
    "oranges",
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
    "violet",
    "violets",
    "indigo",
    "pink",
    "pinks",
    "pinkish",
    "magenta",
    "cyan",
    "teal",
    "turquoise",
    "aqua",
    "gold",
    "golden",
    "silver",
    "silvery",
    "bronze",
    "copper",
    "black",
    "white",
    "grey",
    "gray",
    "greys",
    "grays",
    "brown",
    "browns",
    "beige",
    "tan",
    "crimson",
    "scarlet",
    "vermilion",
    "azure",
    "cerulean",
    "cobalt",
    "navy",
    "amber",
    "ochre",
    "lavender",
    "lilac",
    "mauve",
    "maroon",
    "burgundy",
    "emerald",
    "jade",
    "olive",
    "lime",
    "coral",
    "peach",
    "rose",
    "ruby",
    "sapphire",
    "ivory",
    "cream",
    "charcoal",
    "sepia",
    "rainbow-coloured",
    "rainbow-colored",
    "pastel",
    "pastels",
    "neon",
];
const SHADES: &[&str] = &[
    "bright", "deep", "dark", "light", "pale", "soft", "vivid", "electric", "bruised", "searing",
    "hot", "dusty", "muted", "rich", "warm", "cool", "icy",
];

/// What makes a picture a photograph's, left out of an artwork's traits.
pub const PHOTO: &[&str] = &["photo", "photograph", "photographic", "camera", "lens"];

/// A frame or a border around the picture, which klein would draw: a
/// phrase naming one is left out, the word out of the medium line (how a
/// picture is framed, filled, stays: "tight framing", "tightly framed").
pub const FRAMES: &[&str] = &[
    "frame",
    "frames",
    "framed",
    "border",
    "borders",
    "bordered",
    "inset",
    "insets",
    "margin",
    "margins",
    "vignette",
    "vignettes",
];

/// What the cover is as a thing, which klein would draw as one (a poster
/// with its border, a record sleeve; the story's style path asks for no
/// posters either): the noun taken out wherever it stands, as listed (the
/// verb stays: "ornament covers every area").
pub const THINGS: &[&str] = &[
    "poster", "posters", "cover", "sleeve", "sleeves", "album", "albums",
];

/// The words a trait about lines has, whose colour it keeps.
const LINES: &[&str] = &[
    "outline", "outlines", "line", "lines", "linework", "ink", "contour", "contours", "stroke",
    "strokes",
];

/// The plain names a palette's colours are said by, each with its value.
pub const NAMES: &[(&str, [u8; 3])] = &[
    ("black", [0x0a, 0x0a, 0x0a]),
    ("charcoal", [0x36, 0x45, 0x4f]),
    ("grey", [0x80, 0x80, 0x80]),
    ("silver", [0xc0, 0xc0, 0xc0]),
    ("white", [0xff, 0xff, 0xff]),
    ("off-white", [0xf2, 0xf2, 0xee]),
    ("cream", [0xfb, 0xf3, 0xd8]),
    ("beige", [0xd9, 0xc8, 0xa9]),
    ("tan", [0xc8, 0xa2, 0x7a]),
    ("brown", [0x7b, 0x4a, 0x2a]),
    ("dark brown", [0x3e, 0x27, 0x16]),
    ("maroon", [0x6b, 0x1a, 0x1a]),
    ("red", [0xd0, 0x20, 0x20]),
    ("crimson", [0xa0, 0x10, 0x30]),
    ("coral", [0xff, 0x7f, 0x50]),
    ("salmon", [0xf4, 0xa0, 0x8a]),
    ("orange", [0xf2, 0x8c, 0x28]),
    ("apricot", [0xf7, 0xb2, 0x50]),
    ("peach", [0xff, 0xcb, 0xa4]),
    ("gold", [0xd4, 0xa0, 0x17]),
    ("mustard", [0xd8, 0xb0, 0x2a]),
    ("lemon yellow", [0xf7, 0xf0, 0x1a]),
    ("yellow", [0xff, 0xd8, 0x00]),
    ("olive", [0x70, 0x7a, 0x30]),
    ("lime green", [0x9a, 0xcd, 0x32]),
    ("green", [0x2e, 0x9a, 0x3e]),
    ("dark green", [0x1c, 0x4a, 0x2a]),
    ("teal", [0x1a, 0x8a, 0x8a]),
    ("turquoise", [0x30, 0xc8, 0xc0]),
    ("mint", [0xa8, 0xe6, 0xcf]),
    ("sky blue", [0x5a, 0xb8, 0xf0]),
    ("powder blue", [0xb0, 0xd8, 0xee]),
    ("blue", [0x2a, 0x5a, 0xd8]),
    ("navy", [0x1a, 0x2a, 0x5a]),
    ("denim blue", [0x3a, 0x5a, 0x8a]),
    ("indigo", [0x3a, 0x2a, 0x8a]),
    ("purple", [0x7a, 0x3a, 0xa0]),
    ("lavender", [0xb8, 0xa2, 0xe0]),
    ("lilac", [0xc8, 0xa2, 0xc8]),
    ("magenta", [0xd0, 0x2a, 0x9a]),
    ("hot pink", [0xff, 0x4f, 0xa0]),
    ("pink", [0xf6, 0xa6, 0xc8]),
    ("bubblegum pink", [0xf9, 0xa9, 0xf9]),
    ("rose", [0xe0, 0x7a, 0x8a]),
    ("slate grey", [0x60, 0x70, 0x80]),
    ("steel blue", [0x46, 0x82, 0xb4]),
    ("sand", [0xe0, 0xc8, 0x90]),
    ("rust", [0xb0, 0x50, 0x1e]),
    ("plum", [0x5a, 0x2a, 0x4a]),
    ("dark grey", [0x3a, 0x3a, 0x3a]),
    ("light grey", [0xd0, 0xd0, 0xd0]),
];

/// A colour of the palette: its plain name and its value.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Paint {
    /// Its plain name ([`NAMES`]).
    pub name: String,
    /// Its value.
    pub rgb: Rgb,
}

/// The look of a song's cover (see the module's doc), a photograph's or an
/// artwork's: its medium line (the kind and era of photography, or the
/// medium with its era or movement), its traits, its palette, and an
/// artwork's density and patterns.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CoverLook {
    /// A photograph's look.
    Photograph {
        /// Its medium line.
        medium: String,
        /// Its rendering's traits, each a short phrase.
        traits: Vec<String>,
        /// Its palette, the largest share first.
        palette: Vec<Paint>,
    },
    /// An artwork's look.
    Artwork {
        /// How densely its space is filled (none said: empty).
        density: String,
        /// The patterns and ornament its movement fills its space with
        /// (none: empty).
        patterns: String,
        /// Its medium line.
        medium: String,
        /// Its rendering's traits, each a short phrase.
        traits: Vec<String>,
        /// Its palette, the largest share first.
        palette: Vec<Paint>,
    },
}

impl CoverLook {
    /// Its medium line (empty where nothing of it was left).
    pub fn medium(&self) -> &str {
        match self {
            CoverLook::Photograph { medium, .. } | CoverLook::Artwork { medium, .. } => medium,
        }
    }

    /// Its traits.
    pub fn traits(&self) -> &[String] {
        match self {
            CoverLook::Photograph { traits, .. } | CoverLook::Artwork { traits, .. } => traits,
        }
    }

    /// Its palette.
    pub fn palette(&self) -> &[Paint] {
        match self {
            CoverLook::Photograph { palette, .. } | CoverLook::Artwork { palette, .. } => palette,
        }
    }

    /// The look in the words of a picture's prompt: an artwork's density
    /// and patterns first (they lead what klein draws), then the medium
    /// line, the traits, the palette (each colour by name and hex).
    pub fn words(&self) -> String {
        self.words_within(self.traits().len())
    }

    /// [`CoverLook::words`] with its first `traits` traits only (its
    /// density, patterns, medium line and palette always): for a prompt
    /// that would not fit the text encoder whole.
    pub fn words_within(&self, traits: usize) -> String {
        let leads: Vec<&str> = match self {
            CoverLook::Photograph { medium, .. } => vec![medium],
            CoverLook::Artwork {
                density,
                patterns,
                medium,
                ..
            } => vec![density, patterns, medium],
        };
        let mut parts: Vec<String> = (leads.into_iter())
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        parts.extend(self.traits().iter().take(traits).cloned());
        if !self.palette().is_empty() {
            let paints: Vec<String> = (self.palette().iter())
                .map(|p| format!("{} {}", p.name, p.rgb))
                .collect();
            parts.push(format!("palette of {}", paints.join(", ")));
        }
        parts.join(", ")
    }
}

/// Whether the model's first answer says the cover is a photograph (else
/// an artwork, also where it cannot be read), and how sure it is (none:
/// not said).
pub fn kind(answer: &str, notes: &mut Vec<String>) -> (bool, Option<bool>) {
    let value = repair::json(answer, notes);
    let field = |key: &str| value.as_ref().and_then(|v| v.get(key));
    let photo = (text(field("kind")).unwrap_or_default().to_lowercase()).starts_with("photo");
    let sure = match field("sure") {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    };
    if value.is_none() {
        notes.push("the cover's kind is not said: taken as an artwork".into());
    }
    (photo, sure)
}

/// The look in the model's second answer for a cover that is a `photo` or
/// not, with the palette of its `colours` ([`paints`]): its medium line
/// ([`medium`]); an artwork's density and patterns (their phrases cut at
/// commas, each cleaned as a trait is, at most [`LEAD_WORDS`] each, a
/// longer first phrase cut there and a later one left out; "none" is
/// none); and its traits (at most [`MOST_TRAITS`] of [`TRAIT_WORDS`]
/// words, each [`cleaned`]), each leaving said in `notes` (the subjects'
/// words gathered in `slipped`). None where the answer holds no JSON or
/// nothing of a look is left.
pub fn read(
    answer: &str,
    photo: bool,
    colours: &[Colour],
    (notes, slipped): (&mut Vec<String>, &mut Vec<String>),
) -> Option<CoverLook> {
    let value = repair::json(answer, notes)?;
    let medium = medium(&text(value.get("style")).unwrap_or_default(), notes);
    let mut lead = |key: &str| {
        let written = text(value.get(key)).unwrap_or_default();
        let mut kept: Vec<String> = Vec::new();
        for phrase in written.split([',', ';']) {
            let phrase = phrase.trim().trim_end_matches('.').trim();
            if phrase.is_empty() || phrase.eq_ignore_ascii_case("none") {
                continue;
            }
            let found = (&mut *notes, &mut *slipped);
            let Some(phrase) = cleaned(phrase, photo, key, found) else {
                continue;
            };
            let words: usize = kept.iter().map(|k| k.split_whitespace().count()).sum();
            if words + phrase.split_whitespace().count() <= LEAD_WORDS {
                kept.push(phrase);
            } else if kept.is_empty() {
                let first: Vec<&str> = phrase.split_whitespace().take(LEAD_WORDS).collect();
                kept.push(first.join(" "));
            } else {
                notes.push(format!(
                    "the cover's {key} {phrase:?}: past what a look keeps"
                ));
            }
        }
        kept.join(", ")
    };
    let leads = (!photo).then(|| (lead("density"), lead("patterns")));
    let mut traits = Vec::new();
    for t in repair::list(value.get("traits")) {
        let Some(t) = text(Some(&t)) else { continue };
        let Some(kept) = cleaned(&t, photo, "trait", (&mut *notes, &mut *slipped)) else {
            continue;
        };
        if kept.split_whitespace().count() > TRAIT_WORDS || traits.len() == MOST_TRAITS {
            notes.push(format!("the cover's trait {t:?}: past what a look keeps"));
            continue;
        }
        traits.push(kept);
    }
    let palette = paints(colours);
    let look = match leads {
        None => CoverLook::Photograph {
            medium,
            traits,
            palette,
        },
        Some((density, patterns)) => CoverLook::Artwork {
            density,
            patterns,
            medium,
            traits,
            palette,
        },
    };
    let empty = |s: &str| s.is_empty();
    let nothing = empty(look.medium())
        && look.traits().is_empty()
        && match &look {
            CoverLook::Photograph { .. } => true,
            CoverLook::Artwork {
                density, patterns, ..
            } => empty(density) && empty(patterns),
        };
    if nothing {
        notes.push("the cover's look holds nothing of its rendering".into());
        return None;
    }
    Some(look)
}

/// The people on the cover in the model's third answer ([`PEOPLE_ASK`]):
/// each said in a few words, at most [`MOST_PEOPLE`]; none where it holds
/// none (or no JSON, said in `notes`).
pub fn people(answer: &str, notes: &mut Vec<String>) -> Vec<String> {
    let Some(value) = repair::json(answer, notes) else {
        notes.push("who is on the cover is not said".into());
        return Vec::new();
    };
    let mut people: Vec<String> = (repair::list(value.get("people")).iter())
        .filter_map(|v| text(Some(v)))
        .filter(|p| !p.is_empty())
        .collect();
    if people.len() > MOST_PEOPLE {
        notes.push(format!(
            "{} people on the cover: the first {MOST_PEOPLE} kept",
            people.len()
        ));
        people.truncate(MOST_PEOPLE);
    }
    people
}

/// `text` without its colour words ([`COLOURS`], each with a shade word
/// right before it, "and" or "or" between two of them; a rendering
/// phrase such as "golden hour" kept), tidied: a scene's prompt, its
/// palette the cover's.
pub fn colourless(text: &str) -> String {
    Phrase::new(text).without(&[], true).0
}

/// The medium line as a look keeps it: `written` without its words of
/// design theory ([`DESIGN`]), of a frame ([`FRAMES`]), of what the cover
/// is as a thing ([`THINGS`]) and of colours ([`COLOURS`]), each taken out
/// said in `notes`; at most [`MEDIUM_WORDS`] words.
fn medium(written: &str, notes: &mut Vec<String>) -> String {
    let (kept, out) = Phrase::new(written).without(&[DESIGN, FRAMES, THINGS], true);
    for word in out {
        notes.push(format!(
            "the cover's medium {written:?}: {word:?} taken out"
        ));
    }
    let words: Vec<&str> = kept.split_whitespace().take(MEDIUM_WORDS).collect();
    words.join(" ")
}

/// `phrase` (a trait, or a phrase of the density or the patterns: `what`)
/// as a look keeps it, lower case: none where it names a subject (its word
/// gathered in `slipped`), speaks design theory, names a frame or a border
/// ([`FRAMES`]), or (on an artwork, not a `photo`) names a photograph, each
/// said in `notes`; what the cover is as a thing ([`THINGS`], said) and
/// colour words (but where it is about lines) taken out.
fn cleaned(
    phrase: &str,
    photo: bool,
    what: &str,
    (notes, slipped): (&mut Vec<String>, &mut Vec<String>),
) -> Option<String> {
    let t = phrase.trim().trim_end_matches('.').trim();
    let read = Phrase::new(t);
    let content = read.named(CONTENT);
    slipped.extend(content.map(str::to_owned));
    let photographic = (!photo).then(|| read.named(PHOTO)).flatten();
    let why = (content.map(|w| format!("names {w:?}")))
        .or_else(|| read.named(DESIGN).map(|w| format!("speaks design ({w:?})")))
        .or_else(|| read.named(FRAMES).map(|w| format!("draws a frame ({w:?})")))
        .or_else(|| photographic.map(|w| format!("makes it a photograph ({w:?})")));
    if let Some(why) = why {
        notes.push(format!("the cover's {what} {t:?} {why}: left out"));
        return None;
    }
    let (kept, out) = read.without(&[THINGS], read.named(LINES).is_none());
    for word in out {
        notes.push(format!("the cover's {what} {t:?}: {word:?} taken out"));
    }
    (!kept.is_empty()).then(|| kept.to_lowercase())
}

/// A phrase as the lists read it: its words as written (split at white
/// space), each taken apart into tokens (lower case, at every mark but an
/// apostrophe inside a word: "flower-filled" is "flower" and "filled",
/// "children's" is one), and which tokens stand in a phrase of
/// [`RENDERING`]: the mask, no list looks at them.
struct Phrase<'a> {
    words: Vec<&'a str>,
    tokens: Vec<Token>,
}

/// A token of a [`Phrase`]: the word it is of, its text, and whether the
/// mask holds it.
struct Token {
    word: usize,
    text: String,
    masked: bool,
}

impl<'a> Phrase<'a> {
    /// `text` taken apart, its rendering phrases masked.
    fn new(text: &'a str) -> Self {
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut tokens = Vec::new();
        for (word, w) in words.iter().enumerate() {
            let lower = w.to_lowercase().replace('’', "'");
            for piece in lower.split(|c: char| !c.is_alphanumeric() && c != '\'') {
                let piece = piece.trim_matches('\'');
                if !piece.is_empty() {
                    tokens.push(Token {
                        word,
                        text: piece.to_owned(),
                        masked: false,
                    });
                }
            }
        }
        let mut phrase = Phrase { words, tokens };
        for rendering in RENDERING {
            for run in phrase.runs(rendering, true, true) {
                for t in run {
                    phrase.tokens[t].masked = true;
                }
            }
        }
        phrase
    }

    /// Where `entry` (its words in a row, each also in the plural or the
    /// possessive where `plurals`) stands among the tokens: the masked
    /// too, or only those the mask leaves.
    fn runs(&self, entry: &str, masked_too: bool, plurals: bool) -> Vec<Range<usize>> {
        let parts: Vec<&str> = entry.split(' ').collect();
        let n = parts.len();
        (0..self.tokens.len())
            .filter(|&s| s + n <= self.tokens.len())
            .filter(|&s| {
                (0..n).all(|k| {
                    let t = &self.tokens[s + k];
                    let same = match plurals {
                        true => forms(&t.text).iter().any(|f| f == parts[k]),
                        false => t.text == parts[k],
                    };
                    (masked_too || !t.masked) && same
                })
            })
            .map(|s| s..s + n)
            .collect()
    }

    /// The first of `list` among the tokens the mask leaves.
    fn named<'l>(&self, list: &[&'l str]) -> Option<&'l str> {
        (list.iter().copied()).find(|entry| !self.runs(entry, false, true).is_empty())
    }

    /// Whether a token of its `word` is masked.
    fn masked(&self, word: usize) -> bool {
        self.tokens.iter().any(|t| t.word == word && t.masked)
    }

    /// Its text without the words holding an entry of `lists` (as listed,
    /// no plural: the lists name the forms they take; the entries found,
    /// each once), and with `colours` without its colour
    /// words ([`COLOURS`]), each with a shade word right before it
    /// ([`SHADES`]) and "and" or "or" between two of them; the mask's
    /// words kept, the punctuation and the joining words left dangling
    /// tidied.
    fn without<'l>(&self, lists: &[&[&'l str]], colours: bool) -> (String, Vec<&'l str>) {
        let mut gone = vec![false; self.words.len()];
        let mut found = Vec::new();
        for entry in lists.iter().flat_map(|l| l.iter().copied()) {
            for run in self.runs(entry, false, false) {
                if !found.contains(&entry) {
                    found.push(entry);
                }
                for t in run {
                    gone[self.tokens[t].word] = true;
                }
            }
        }
        if colours {
            let core = |i: usize| {
                (self.words[i])
                    .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
                    .to_lowercase()
            };
            let colour = |i: usize| {
                let c = core(i);
                !c.is_empty()
                    && !self.masked(i)
                    && (COLOURS.contains(&c.as_str())
                        || c.split('-')
                            .all(|p| COLOURS.contains(&p) || SHADES.contains(&p)))
                    && c.split('-').any(|p| COLOURS.contains(&p))
            };
            for i in 0..self.words.len() {
                if !colour(i) {
                    continue;
                }
                gone[i] = true;
                if i > 0 && !self.masked(i - 1) && SHADES.contains(&core(i - 1).as_str()) {
                    gone[i - 1] = true;
                }
                if i >= 2 && matches!(core(i - 1).as_str(), "and" | "or") && gone[i - 2] {
                    gone[i - 1] = true;
                }
            }
        }
        (tidied(&self.words, &gone), found)
    }
}

/// `word` and the words it may be the plural or the possessive of.
fn forms(word: &str) -> Vec<String> {
    let mut forms = vec![word.to_owned()];
    // A possessive is its word ("a woman's" names a woman).
    let base = word.strip_suffix("'s").unwrap_or(word);
    forms.push(base.to_owned());
    if let Some(s) = base.strip_suffix("ies") {
        forms.push(format!("{s}y"));
    }
    if let Some(s) = base.strip_suffix("es") {
        forms.push(s.to_owned());
    }
    if let Some(s) = base.strip_suffix('s') {
        forms.push(s.to_owned());
    }
    forms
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

/// The palette of a cover's `colours` (the clusters of its pixels, each
/// with its share): those nearer than [`NEAR`] in CIELAB merged (their
/// shares added, the larger's colour kept), of [`LEAST_SHARE`] or more,
/// the [`MOST_PAINTS`] most distinct (the largest first, then each the
/// farthest from those taken), the largest share first, each by the
/// nearest name of [`NAMES`].
pub fn paints(colours: &[Colour]) -> Vec<Paint> {
    let distance =
        |a: [f32; 3], b: [f32; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt();
    let mut by_share: Vec<&Colour> = colours.iter().collect();
    by_share.sort_by(|a, b| b.share.total_cmp(&a.share));
    let mut merged: Vec<Colour> = Vec::new();
    for c in by_share {
        match merged.iter_mut().find(|m| distance(m.lab, c.lab) < NEAR) {
            Some(m) => m.share += c.share,
            None => merged.push(*c),
        }
    }
    let mut left: Vec<Colour> = merged
        .into_iter()
        .filter(|c| c.share >= LEAST_SHARE)
        .collect();
    let mut chosen: Vec<Colour> = Vec::new();
    while !left.is_empty() && chosen.len() < MOST_PAINTS {
        let k = match chosen.is_empty() {
            true => (0..left.len()).max_by(|&a, &b| left[a].share.total_cmp(&left[b].share)),
            false => (0..left.len()).max_by(|&a, &b| {
                let far = |c: &Colour| {
                    (chosen.iter())
                        .map(|h| distance(c.lab, h.lab))
                        .fold(f32::MAX, f32::min)
                };
                far(&left[a]).total_cmp(&far(&left[b]))
            }),
        };
        chosen.push(left.remove(k.expect("one left")));
    }
    chosen.sort_by(|a, b| b.share.total_cmp(&a.share));
    (chosen.iter())
        .map(|c| Paint {
            name: colour_name(c.lab).to_owned(),
            rgb: Rgb(c.rgb),
        })
        .collect()
}

/// The name of [`NAMES`] nearest to a colour of CIELAB `at`.
pub fn colour_name(at: [f32; 3]) -> &'static str {
    let distance = |rgb: [u8; 3]| {
        let n = lab(rgb);
        (0..3).map(|i| (n[i] - at[i]).powi(2)).sum::<f32>()
    };
    (NAMES.iter())
        .min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))
        .map_or("grey", |n| n.0)
}

#[cfg(test)]
mod tests;
