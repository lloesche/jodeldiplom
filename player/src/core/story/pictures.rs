//! What the image model (FLUX.2 [klein] 4B) is asked for a plan's
//! pictures ([`pictures`]): a neutral reference portrait of each
//! character, from its looks in the plan's rendering ([`super::Rendering`]:
//! the cover's look, a sentence of its own that leads every prompt,
//! [`super::cover::CoverLook::words`]; else its art style's words), then a picture of
//! each scene drawn (a scene shown again takes the picture of the one it
//! shows), from the look and its prompt (a cast's scene: its shot first,
//! the characters named by their looks), the portraits of the characters seen
//! as its reference pictures for who they are, never for how they stand
//! (klein copies a reference's pose, framing and expression). Every
//! prompt ends asking for one single picture ([`ONE_PICTURE`]), no text
//! at all ([`NO_TEXT`]) and no frame ([`NO_FRAME`]): the model is distilled
//! and takes no negative prompt, so the wishes go in the prompt itself.
//! The no-text wording is the image models' bake-off's, the one klein won
//! with.

use super::{Character, Plan, Rendering, Scene};

/// What every prompt asks before [`NO_TEXT`]: one picture, one moment.
/// Given reference pictures of the people in it, klein at times drew a
/// grid of them instead (a scene on the owner's Mac came out four panels
/// of one woman, its prompt asking for none). A "picture", not a
/// "photograph": the word made the pictures realistic whatever the look.
pub const ONE_PICTURE: &str =
    "One single picture of one moment: not a collage, grid, split screen or panels.";

/// What every prompt asks after [`ONE_PICTURE`]: nothing written in the
/// picture.
pub const NO_TEXT: &str = "Pure picture with no text anywhere: no writing, no letters, no words, \
                           no numbers, no captions, no logos, no watermark.";

/// What every prompt ends with: no frame (a poster's or a print's look
/// drew a border round the pictures).
pub const NO_FRAME: &str = "No frame, no border: the picture fills the whole canvas.";

/// What a character's portrait is: a reference for who it is, nothing
/// more. klein copies a reference picture's pose, framing and expression
/// into the scenes, so the portrait has none of its own ([`REFERENCE_POSE`]).
pub const REFERENCE_PORTRAIT: &str = "neutral reference portrait";

/// How a portrait shows its character: facing the viewer, a neutral
/// expression, a plain background, no props, no action.
pub const REFERENCE_POSE: &str = "head and shoulders, facing the viewer, neutral expression, \
    mouth closed, arms down, nothing in the hands, plain light grey background";

/// What a scene takes of a reference picture: who the person is (as
/// FLUX.2's guide has it, "the person from image 1"), not the pose,
/// framing or expression of the picture.
pub const IDENTITY: &str = "the same face, hair and clothes, in the pose and action described \
    here, caught in the middle of it, not posing, not looking at the camera";

/// A portrait's size: square, the size klein draws best at (the
/// bake-off's), its head then taken as a scene's reference picture.
pub const PORTRAIT: (usize, usize) = (1024, 1024);

/// A scene's size: wide, as the bake-off drew them.
pub const SCENE: (usize, usize) = (1344, 768);

// Both as the image model takes them: sides multiples of 16.
const _: () = assert!(PORTRAIT.0.is_multiple_of(16) && PORTRAIT.1.is_multiple_of(16));
const _: () = assert!(SCENE.0.is_multiple_of(16) && SCENE.1.is_multiple_of(16));

/// The most characters' portraits a scene takes as reference pictures
/// (the first seen).
pub const MOST_REFERENCES: usize = 3;

/// The plan's own style keywords added after the style's words (the
/// first ones: the style's words lead).
const STYLE_KEYWORDS: usize = 2;

/// The parts of a character's looks that name it in a prompt (the first:
/// who it is and its age).
const SHORT_LOOKS: usize = 2;

/// The words of a character's looks a scene's prompt repeats, at most
/// (its reference picture shows the rest): with three characters seen,
/// the prompt still fits the text encoder's tokens.
pub const SCENE_LOOKS: usize = 16;

/// What the image model is asked for one picture: its prompt, its size,
/// and the portraits it takes as its reference pictures, in order (a
/// scene's, by their places among the portraits; a portrait has none).
#[derive(Clone, Debug, PartialEq)]
pub struct Ask {
    /// Its prompt.
    pub prompt: String,
    /// Its size, width and height.
    pub size: (usize, usize),
    /// The portraits it takes.
    pub refs: Vec<usize>,
}

/// A plan's pictures: a portrait of each of its characters, in their
/// order, a picture of each of its scenes drawn, in theirs, and which of
/// those each scene shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Pictures {
    /// The portraits.
    pub portraits: Vec<Ask>,
    /// The scenes' pictures.
    pub scenes: Vec<Ask>,
    /// The picture each scene shows (its place among `scenes`).
    pub shown: Vec<usize>,
}

/// The pictures of `plan`.
pub fn pictures(plan: &Plan) -> Pictures {
    let portraits = (plan.characters.iter())
        .map(|c| {
            let portrait = format!(
                "{REFERENCE_PORTRAIT} of {}, {REFERENCE_POSE}",
                clause(&c.looks)
            );
            let prompt = fitting(plan, |fields| {
                format!(
                    "{}. {ONE_PICTURE} {NO_TEXT} {NO_FRAME}",
                    led(plan, &portrait, fields)
                )
            });
            Ask {
                prompt,
                size: PORTRAIT,
                refs: Vec::new(),
            }
        })
        .collect();
    let mut scenes = Vec::new();
    let mut shown: Vec<usize> = Vec::new();
    for s in &plan.scenes {
        match s.same_as.and_then(|j| shown.get(j).copied()) {
            Some(picture) => shown.push(picture),
            None => {
                shown.push(scenes.len());
                scenes.push(scene(plan, s));
            }
        }
    }
    Pictures {
        portraits,
        scenes,
        shown,
    }
}

/// The picture of `scene`, in the plan's look ([`led`], [`fitting`]): its
/// shot where it shows characters, its prompt with them named by their looks,
/// the looks of those seen, then which reference picture each of the first
/// of them is, in one sentence (who they are, not how they stand:
/// [`IDENTITY`], said once: the text encoder reads 512 tokens at most, and
/// what is past them, the wishes at the end, would be lost).
fn scene(plan: &Plan, scene: &Scene) -> Ask {
    let seen: Vec<(usize, &Character)> = (scene.characters.iter())
        .filter_map(|name| (plan.characters.iter().enumerate()).find(|(_, c)| c.name == *name))
        .collect();
    let named = named(&scene.prompt, plan);
    // A cast's storyboard says its shot; a scene of no one has its focal
    // element's size in its prompt.
    let mut parts = match seen.is_empty() {
        true => vec![named.as_str()],
        false => vec![scene.shot.words(), named.as_str()],
    };
    let looks: Vec<String> = (seen.iter())
        .map(|(_, c)| {
            let words: Vec<&str> = clause(&c.looks).split_whitespace().collect();
            words[..words.len().min(SCENE_LOOKS)].join(" ")
        })
        .collect();
    parts.extend(looks.iter().map(String::as_str));
    let described: Vec<&str> = (parts.into_iter().map(clause))
        .filter(|p| !p.is_empty())
        .collect();
    let refs: Vec<(usize, &Character)> = seen.into_iter().take(MOST_REFERENCES).collect();
    let mut sentences = Vec::new();
    if !refs.is_empty() {
        let who: Vec<String> = (refs.iter().enumerate())
            .map(|(k, (_, c))| match k {
                0 => format!("The {} is the person from image 1", short(&c.looks)),
                _ => format!("the {} the person from image {}", short(&c.looks), k + 1),
            })
            .collect();
        let each = if refs.len() > 1 { "each with " } else { "" };
        sentences.push(format!("{}: {each}{IDENTITY}.", who.join(", ")));
    }
    sentences.push(ONE_PICTURE.to_owned());
    sentences.push(NO_TEXT.to_owned());
    sentences.push(NO_FRAME.to_owned());
    let rest = sentences.join(" ");
    let described = described.join(", ");
    Ask {
        prompt: fitting(plan, |fields| {
            format!("{}. {rest}", led(plan, &described, fields))
        }),
        size: SCENE,
        refs: refs.into_iter().map(|(k, _)| k).collect(),
    }
}

/// The text encoder's tokens `prompt` takes at the most, as English takes
/// them: four for three words, one for every mark, some 20 for the chat
/// template around it.
pub fn tokens(prompt: &str) -> usize {
    let words = prompt.split_whitespace().count();
    let marks = prompt.chars().filter(|c| c.is_ascii_punctuation()).count();
    words * 4 / 3 + marks + 20
}

/// The prompt `make` makes with as much of the plan's rendering as fits
/// the text encoder ([`tokens`]): its cover's look with all its traits
/// where they fit, else one fewer at a time from the last (its medium line
/// and palette always); a style, the prompt it makes.
fn fitting(plan: &Plan, make: impl Fn(usize) -> String) -> String {
    let traits = match &plan.rendering {
        Rendering::Cover(look) => look.traits().len(),
        Rendering::Style { .. } => return make(0),
    };
    (0..=traits)
        .rev()
        .map(&make)
        .find(|p| tokens(p) <= jodel_gpu::image::TOKENS)
        .unwrap_or_else(|| make(0))
}

/// `what` (a picture's description) in the plan's rendering: the cover's
/// look (its first `traits` traits: [`super::cover::CoverLook::words_within`])
/// as a sentence of its own before it; else its style's own words, then
/// the first of its keywords, before it in the same sentence.
fn led(plan: &Plan, what: &str, traits: usize) -> String {
    match &plan.rendering {
        Rendering::Cover(look) => {
            let lead = capitalised(&look.words_within(traits));
            format!("{lead}. {}", capitalised(what))
        }
        Rendering::Style { style, keywords } => {
            let keywords = (keywords.split(','))
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .take(STYLE_KEYWORDS);
            let mut parts = vec![style.words()];
            parts.extend(keywords);
            parts.push(what);
            parts.join(", ")
        }
    }
}
/// `text` with its first letter upper case.
fn capitalised(text: &str) -> String {
    let mut chars = text.chars();
    (chars.next().into_iter())
        .flat_map(char::to_uppercase)
        .chain(chars)
        .collect()
}

/// `text` without the spaces and full stops at its ends.
fn clause(text: &str) -> &str {
    text.trim().trim_end_matches('.').trim_end()
}

/// The article a name is said with ("the"), taken with it where it comes
/// right before it.
const ARTICLE: &str = "the ";

/// The words that come before a noun and take the place of "the": an
/// article or a possessive.
const DETERMINERS: [&str; 10] = [
    "the", "a", "an", "my", "your", "his", "her", "its", "our", "their",
];

/// A character as a prompt names it, from `looks`: its first parts
/// ([`SHORT_LOOKS`]), in lower case, without a determiner before.
fn short(looks: &str) -> String {
    let parts: Vec<&str> = (clause(looks).split(','))
        .map(str::trim)
        .take(SHORT_LOOKS)
        .collect();
    let short = parts.join(", ").to_lowercase();
    let first = short.split(' ').next().unwrap_or_default();
    if DETERMINERS.contains(&first) {
        short[first.len()..].trim_start().to_owned()
    } else {
        short
    }
}

/// `prompt` with each character named by its short looks ([`short`]).
fn named(prompt: &str, plan: &Plan) -> String {
    let names: Vec<(&str, String)> = (plan.characters.iter())
        .map(|c| (c.name.as_str(), short(&c.looks)))
        .collect();
    replace_names(prompt, &names)
}

/// `text` with every whole word of a name of `names` (ASCII case ignored;
/// the longest name first where two start at once) replaced by what it is
/// paired with, in one pass (what replaces a name is never searched for
/// another): after a determiner of its own ([`DETERMINERS`]) as it is,
/// else with "the" before it (the [`ARTICLE`] right before it, in any
/// case, taken with it).
fn replace_names(text: &str, names: &[(&str, String)]) -> String {
    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    // ASCII lower case keeps every byte where it was.
    let lower = text.to_ascii_lowercase();
    let mut names: Vec<(String, &str)> = (names.iter())
        .map(|(name, by)| (name.to_ascii_lowercase(), by.as_str()))
        .collect();
    names.sort_by_key(|(name, _)| std::cmp::Reverse(name.len()));
    let (mut out, mut from, mut at) = (String::new(), 0, 0);
    while let Some(c) = text[at..].chars().next() {
        let starts = !word(text[..at].chars().next_back());
        let found = (names.iter()).find(|(name, _)| {
            starts && lower[at..].starts_with(name) && !word(text[at + name.len()..].chars().next())
        });
        let Some((name, by)) = found else {
            at += c.len_utf8();
            continue;
        };
        // "The" right before is said as "the"; another determiner stays.
        let article =
            lower[..at].ends_with(ARTICLE) && !word(text[..at - ARTICLE.len()].chars().next_back());
        let before = lower[..at]
            .trim_end()
            .rsplit(|c: char| !c.is_alphanumeric())
            .next();
        let determined = !article && before.is_some_and(|w| DETERMINERS.contains(&w));
        out.push_str(&text[from..if article { at - ARTICLE.len() } else { at }]);
        if !determined {
            out.push_str("the ");
        }
        out.push_str(by);
        at += name.len();
        from = at;
    }
    out.push_str(&text[from..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::story::tests::{planned, GOOD};

    /// A portrait of each character, then a picture of each scene drawn
    /// (one shown again takes the picture it shows), each with its size
    /// and the portraits of those seen; the characters named by their
    /// looks, the style's words first, and every prompt asking for no
    /// text.
    #[test]
    fn a_plan_s_pictures_are_its_portraits_and_its_scenes() {
        let plan = planned(GOOD);
        let Pictures {
            portraits,
            scenes,
            shown,
        } = pictures(&plan);
        assert_eq!(portraits.len(), plan.characters.len());
        assert_eq!(plan.scenes[5].same_as, Some(2), "the chorus again");
        assert_eq!(scenes.len(), plan.scenes.len() - 1);
        assert_eq!(shown, [0, 1, 2, 3, 4, 2]);
        assert_eq!(portraits[0].size, PORTRAIT);
        assert_eq!(
            portraits[0].prompt,
            format!(
                "watercolor painting, soft washes, paper texture, loose brush strokes, watercolor, \
                 soft washes, neutral reference portrait of Woman, late 20s, slender, long dark \
                 hair, light olive skin, yellow raincoat, head and shoulders, facing the viewer, \
                 neutral expression, \
                 mouth closed, arms down, nothing in the hands, plain light grey background. \
                 {ONE_PICTURE} {NO_TEXT} {NO_FRAME}"
            )
        );
        let two = &scenes[1];
        assert_eq!((two.size, &two.refs), (SCENE, &vec![0, 1]));
        assert_eq!(
            two.prompt,
            format!(
                "watercolor painting, soft washes, paper texture, loose brush strokes, watercolor, \
                 soft washes, medium shot, Rain-soaked quay in the afternoon, the man, late 20s \
                 running toward the woman, late 20s with his coat open, both laughing, puddles in \
                 front, low clouds over the sea, Woman, late 20s, slender, long dark hair, light \
                 olive skin, yellow raincoat, Man, late 20s, tall, curly red hair, pale freckled \
                 skin, open navy coat. The woman, late 20s is the person from image 1, the man, \
                 late 20s the \
                 person from image 2: each with {IDENTITY}. {ONE_PICTURE} {NO_TEXT} {NO_FRAME}"
            )
        );
        // A scene with no one in it says no shot (its focal element's size
        // is in its prompt) and takes no portrait.
        assert!(scenes[2]
            .prompt
            .contains("watercolor, soft washes, Wide dark sea"));
        assert!(scenes[2].refs.is_empty());
        let every = portraits.iter().chain(&scenes);
        let one_and_no_text = format!("{ONE_PICTURE} {NO_TEXT} {NO_FRAME}");
        assert!(every
            .into_iter()
            .all(|a| a.prompt.ends_with(&one_and_no_text)));
    }

    /// With a cover, its look leads every prompt as a sentence of its own,
    /// in place of the art style, the rest as before.
    #[test]
    fn a_cover_s_look_leads_every_prompt() {
        use crate::core::story::cover::{CoverLook, Paint};
        use crate::core::story::Rgb;
        let mut plan = planned(GOOD);
        let fallback = pictures(&plan);
        plan.rendering = Rendering::Cover(CoverLook::Artwork {
            density: "every area filled".into(),
            patterns: "swirling bands".into(),
            medium: "1960s psychedelic illustration".into(),
            traits: vec!["thick black outlines".into(), "flat unshaded fills".into()],
            palette: vec![Paint {
                name: "sky blue".into(),
                rgb: Rgb([0x53, 0xb8, 0xf7]),
            }],
        });
        let look = "Every area filled, swirling bands, 1960s psychedelic illustration, \
                    thick black outlines, flat unshaded fills, palette of sky blue #53b8f7. ";
        let drawn = pictures(&plan);
        assert!(drawn.portraits[0]
            .prompt
            .starts_with(&format!("{look}Neutral reference portrait of Woman")));
        assert!(drawn.scenes[2]
            .prompt
            .starts_with(&format!("{look}Wide dark sea")));
        let style = "watercolor painting, soft washes, paper texture, loose brush strokes, \
                     watercolor, soft washes, ";
        for (with, without) in drawn.scenes.iter().zip(&fallback.scenes) {
            let rest = without.prompt.strip_prefix(style).unwrap();
            let mut chars = rest.chars();
            let first = chars.next().unwrap().to_uppercase().collect::<String>();
            assert_eq!(with.prompt, format!("{look}{first}{}", chars.as_str()));
            assert_eq!(with.refs, without.refs);
        }
    }

    /// A name is replaced as a whole word in any case, "the" before it but
    /// after a determiner of its own, never inside another word, and what
    /// replaces it is not searched again.
    #[test]
    fn a_name_is_replaced_as_a_whole_word() {
        let names = [
            ("father", "old man".to_owned()),
            ("man", "boy".to_owned()),
            ("you", "girl".to_owned()),
        ];
        assert_eq!(
            replace_names("Father mends; The father's nets; fathers", &names),
            "the old man mends; the old man's nets; fathers"
        );
        assert_eq!(
            replace_names("you and your man, été, a man", &names),
            "the girl and your boy, été, a boy"
        );
        assert_eq!(
            short("A woman in her 20s, slender, dark hair."),
            "woman in her 20s, slender"
        );
    }
}
