//! What the image model (FLUX.2 [klein] 4B) is asked for a plan's
//! pictures ([`pictures`]): a neutral reference portrait of each
//! character, from its looks, then a picture of each scene drawn (a scene
//! shown again takes the picture of the one it shows), from its prompt (a
//! cast's scene: its shot first, the characters named by their looks, then
//! their looks), the portraits of the characters seen as its reference
//! pictures for who they are, never for how they stand (klein copies a
//! reference's pose, framing and expression).
//!
//! Every picture is drawn in the house style, felt and clay miniature,
//! which the style's LoRA carries: its word first ([`TRIGGER`]), then the
//! picture's own description, and the wishes: one single picture
//! ([`ONE_PICTURE`]), no text at all ([`NO_TEXT`]) and no frame
//! ([`NO_FRAME`]). No words of the style and no colours of the song (its
//! cover's look and palette are not taken: who the people are is what
//! matters, and that is in the looks): with the LoRA merged, the trigger
//! alone drew pictures every bit
//! as felt and clay as the recipe's blocks did, and truer to their scenes
//! (the owner's test of 2026-11-29, seven scenes at one seed): the
//! recipe's "warm practical light from lamps" and its people sentence drew
//! in things no scene asked for (a cottage and a lamp in a storm, a
//! living room behind a singer, a crowd behind her, a rooftop party made a
//! village courtyard), while adults stayed adult, the cast's heritage held
//! and no box came round the world without them. The model is distilled
//! and takes no negative prompt, so the wishes go in the prompt itself;
//! the no-text wording is the image models' bake-off's, the one klein won
//! with.
//!
//! The text encoder reads [`jodel_gpu::image::TOKENS`] tokens at most
//! ([`tokens`] counts them at the most): what is past them, the wishes at
//! the end, would be lost. A prompt far too long for it has its looks cut
//! from their last words until it fits (the reference pictures show who
//! the people are; [`fitting`]); the plan's prompts are of a few dozen
//! words, and none of the good plan's is cut.

use super::{Character, Plan, Scene};

/// The house style's word, first in every prompt: what its LoRA was
/// trained to answer to (the LoRA is merged into the image model at load).
const TRIGGER: &str = "jdfelt.";

/// What every prompt asks after its description: one picture, one moment.
/// Given reference pictures of the people in it, klein at times drew a
/// grid of them instead (a scene on the owner's Mac came out four panels
/// of one woman, its prompt asking for none). A "picture", not a
/// "photograph": the word made the pictures realistic whatever the look.
const ONE_PICTURE: &str =
    "One single picture of one moment: not a collage, grid, split screen or panels.";

/// What every prompt asks after [`ONE_PICTURE`]: nothing written in the
/// picture.
const NO_TEXT: &str = "Pure picture with no text anywhere: no writing, no letters, no words, \
                       no numbers, no captions, no logos, no watermark.";

/// What every prompt ends with: no frame (a poster's or a print's look
/// drew a border round the pictures).
const NO_FRAME: &str = "No frame, no border: the picture fills the whole canvas.";

/// What a character's portrait is: a reference for who it is, nothing
/// more. klein copies a reference picture's pose, framing and expression
/// into the scenes, so the portrait has none of its own ([`REFERENCE_POSE`]).
const REFERENCE_PORTRAIT: &str = "neutral reference portrait";

/// How a portrait shows its character: facing the viewer, a neutral
/// expression, a plain background, no props, no action.
const REFERENCE_POSE: &str = "head and shoulders, facing the viewer, neutral expression, \
    mouth closed, arms down, nothing in the hands, plain light grey background";

/// What a scene takes of a reference picture: who the person is (as
/// FLUX.2's guide has it, "the person from image 1"), not the pose,
/// framing or expression of the picture.
const IDENTITY: &str = "the same face, hair and clothes, in the pose and action described \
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

/// The parts of a character's looks that name it in a prompt (the first:
/// who it is and its age).
const SHORT_LOOKS: usize = 2;

/// The words of a character's looks a scene's prompt repeats, at most
/// (its reference picture shows the rest).
const SCENE_LOOKS: usize = 16;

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
            let looks: Vec<&str> = clause(&c.looks).split_whitespace().collect();
            let prompt = fitting(looks.len(), |n| {
                let portrait = format!(
                    "{REFERENCE_PORTRAIT} of {}, {REFERENCE_POSE}.",
                    first(&looks, n)
                );
                styled(&capitalised(&portrait))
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

/// The picture of `scene`: its shot where it shows characters, its prompt
/// with them named by their looks, the first [`SCENE_LOOKS`] words of the
/// looks of those seen (fewer where it would not fit the text encoder:
/// [`fitting`]), then which reference picture each of the first of them
/// is, in one sentence (who they are, not how they stand: [`IDENTITY`],
/// said once).
fn scene(plan: &Plan, scene: &Scene) -> Ask {
    let seen: Vec<(usize, &Character)> = (scene.characters.iter())
        .filter_map(|name| (plan.characters.iter().enumerate()).find(|(_, c)| c.name == *name))
        .collect();
    let named = named(&scene.prompt, plan);
    let refs: Vec<(usize, &Character)> = seen.iter().copied().take(MOST_REFERENCES).collect();
    let who = match refs.is_empty() {
        true => String::new(),
        false => {
            let who: Vec<String> = (refs.iter().enumerate())
                .map(|(k, (_, c))| match k {
                    0 => format!("The {} is the person from image 1", short(&c.looks)),
                    _ => format!("the {} the person from image {}", short(&c.looks), k + 1),
                })
                .collect();
            let each = if refs.len() > 1 { "each with " } else { "" };
            format!(" {}: {each}{IDENTITY}.", who.join(", "))
        }
    };
    let looks: Vec<Vec<&str>> = (seen.iter())
        .map(|(_, c)| clause(&c.looks).split_whitespace().collect())
        .collect();
    let prompt = fitting(SCENE_LOOKS, |n| {
        // A cast's storyboard says its shot; a scene of no one has its
        // focal element's size in its prompt.
        let mut parts: Vec<String> = match seen.is_empty() {
            true => Vec::new(),
            false => vec![scene.shot.words().to_owned()],
        };
        parts.push(clause(&named).to_owned());
        parts.extend(looks.iter().map(|l| first(l, n)));
        let described: Vec<String> = (parts.into_iter()).filter(|p| !p.is_empty()).collect();
        let described = format!("{}.{who}", capitalised(&described.join(", ")));
        styled(&described)
    });
    Ask {
        prompt,
        size: SCENE,
        refs: refs.into_iter().map(|(k, _)| k).collect(),
    }
}

/// A picture's prompt in the house style (see the module's doc): the
/// style's word, its `described` description (whole sentences), and the
/// wishes.
fn styled(described: &str) -> String {
    format!("{TRIGGER} {described} {ONE_PICTURE} {NO_TEXT} {NO_FRAME}")
}

/// The text encoder's tokens `prompt` takes at the most, as English takes
/// them, as Qwen's tokenizer counted the story's prompts (a tenth or so
/// fewer: the test `the_prompts_fit_the_real_tokenizer` holds it): five
/// for four words, four for five marks (a mark inside a word, "rain-soaked",
/// "man's", often goes with it), two for every figure (the tokenizer reads
/// each figure apart: "late 20s"), two for every other character than
/// ASCII's ("Kraków", "São Paulo": its bytes are split apart), 12 for the
/// chat template around it.
fn tokens(prompt: &str) -> usize {
    let words = prompt.split_whitespace().count();
    let marks = prompt.chars().filter(|c| c.is_ascii_punctuation()).count();
    let figures = prompt.chars().filter(char::is_ascii_digit).count();
    let other = prompt.chars().filter(|c| !c.is_ascii()).count();
    words * 5 / 4 + marks * 4 / 5 + 2 * (figures + other) + 12
}

/// The prompt `make` makes with as many as fit the text encoder
/// ([`tokens`]) of the `most` words of the looks it may cut (`make(n)`
/// keeps `n` of each), from `most` down; with none where nothing fits.
fn fitting(most: usize, make: impl Fn(usize) -> String) -> String {
    (0..=most)
        .rev()
        .map(&make)
        .find(|p| tokens(p) <= jodel_gpu::image::TOKENS)
        .unwrap_or_else(|| make(0))
}

/// The first `n` of `words`, a space between, without the marks a cut
/// leaves at their end.
fn first(words: &[&str], n: usize) -> String {
    let kept = words[..n.min(words.len())].join(" ");
    kept.trim_end_matches([',', ';', ':', '.']).to_owned()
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
    use crate::core::story::Shot;

    /// What every prompt ends with.
    fn wishes() -> String {
        format!("{ONE_PICTURE} {NO_TEXT} {NO_FRAME}")
    }

    /// Every prompt in the house style: its word first, the wishes last,
    /// within the text encoder's tokens.
    fn styled_and_fitting(asks: &[Ask]) {
        for a in asks {
            assert!(a.prompt.starts_with("jdfelt. "), "{}", a.prompt);
            assert!(a.prompt.ends_with(&wishes()), "{}", a.prompt);
            let n = tokens(&a.prompt);
            assert!(n <= jodel_gpu::image::TOKENS, "{n} tokens: {}", a.prompt);
        }
    }

    /// A portrait of each character, then a picture of each scene drawn
    /// (one shown again takes the picture it shows), each with its size
    /// and the portraits of those seen; the characters named by their
    /// looks, then their looks; every prompt the style's word, the
    /// picture's own description and the wishes, no words of a style and
    /// no colours.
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
        let wishes = wishes();
        assert_eq!(
            portraits[0].prompt,
            format!(
                "jdfelt. Neutral reference portrait of Woman, late 20s, slender, long dark hair, \
                 light olive skin, yellow raincoat, head and shoulders, facing the viewer, \
                 neutral expression, mouth closed, arms down, nothing in the hands, plain light \
                 grey background. {wishes}"
            )
        );
        let two = &scenes[1];
        assert_eq!((two.size, &two.refs), (SCENE, &vec![0, 1]));
        assert_eq!(plan.scenes[1].shot, Shot::Medium);
        assert_eq!(
            two.prompt,
            format!(
                "jdfelt. Medium shot, Rain-soaked quay in the afternoon, the man, late 20s \
                 running toward the woman, late 20s with his coat open, both laughing, puddles \
                 in front, low clouds over the sea, Woman, late 20s, slender, long dark hair, \
                 light olive skin, yellow raincoat, Man, late 20s, tall, curly red hair, pale \
                 freckled skin, open navy coat. The woman, late 20s is the person from image 1, \
                 the man, late 20s the person from image 2: each with {IDENTITY}. \
                 {wishes}"
            )
        );
        // A scene of an empty place: no shot (its focal element's size is
        // in its prompt), no portrait.
        assert_eq!(
            scenes[2].prompt,
            format!(
                "jdfelt. Wide dark sea at nightfall, a small rowing boat crossing toward distant \
                 lights, waves in the foreground, a fading sky above. {wishes}"
            )
        );
        assert!(scenes[2].refs.is_empty());
        styled_and_fitting(&portraits);
        styled_and_fitting(&scenes);
    }

    /// Nothing of the good plan is cut to fit: every scene keeps its whole
    /// description, and the looks of every character it shows whole, their
    /// skin tone with them.
    #[test]
    fn the_good_plan_s_pictures_keep_their_whole_description() {
        let plan = planned(GOOD);
        let drawn = pictures(&plan);
        let scenes = plan.scenes.iter().filter(|s| s.same_as.is_none());
        for (s, a) in scenes.zip(&drawn.scenes) {
            assert!(
                a.prompt.contains(clause(&named(&s.prompt, &plan))),
                "{}",
                a.prompt
            );
            for c in (plan.characters.iter()).filter(|c| s.characters.contains(&c.name)) {
                let skin = (c.looks.split(", ")).find(|p| p.contains("skin")).unwrap();
                assert!(a.prompt.contains(clause(&c.looks)), "{}", a.prompt);
                assert!(a.prompt.contains(skin), "{}", a.prompt);
            }
        }
        for (c, a) in plan.characters.iter().zip(&drawn.portraits) {
            assert!(a.prompt.contains(clause(&c.looks)), "{}", a.prompt);
        }
    }

    /// The longest picture there can be fits the text encoder's tokens,
    /// the wishes at its end whole: three characters seen with long looks
    /// up close, a prompt of the most words; only its
    /// looks are cut, and only where it would not fit otherwise. So does a
    /// portrait of the longest looks.
    #[test]
    fn the_longest_picture_fits_the_text_encoder() {
        use crate::core::story::rules::PROMPT_WORDS;
        let mut plan = planned(GOOD);
        let looks = "woman in her late twenties, slender build, long dark wavy hair, pale skin, \
                     grey eyes, worn dark leather jacket over a striped shirt, faded blue jeans, \
                     scuffed brown boots, a silver ring, a red scarf, a woollen hat, a long \
                     grey coat";
        let looks: Vec<&str> = (looks.split(' ')).cycle().take(400).collect();
        plan.characters = ["ada", "bo", "cy"]
            .iter()
            .map(|n| Character {
                name: (*n).to_owned(),
                looks: looks.join(" "),
            })
            .collect();
        let words = "carrying a heavy suitcase across the wet square of Kraków at dusk, \
                     passers-by hurrying past under umbrellas, a tram turning behind";
        let words: Vec<&str> = (words.split(' '))
            .cycle()
            .take(PROMPT_WORDS.most - 3)
            .collect();
        plan.scenes.push(Scene {
            same_as: None,
            shot: Shot::CloseUp,
            characters: vec!["ada".into(), "bo".into(), "cy".into()],
            prompt: format!("ada bo cy {}", words.join(" ")),
            ..plan.scenes[0].clone()
        });
        let drawn = pictures(&plan);
        let longest = drawn.scenes.last().expect("the scene");
        assert_eq!(longest.refs.len(), 3);
        assert!(
            longest.prompt.contains(&words.join(" ")),
            "its prompt whole"
        );
        styled_and_fitting(&drawn.portraits);
        styled_and_fitting(&drawn.scenes);
        assert!(!drawn.portraits[0].prompt.contains(&looks.join(" ")), "cut");
    }

    /// The good plan's longest prompts as the text encoder's own tokenizer
    /// counts them (`JODEL_TEXT_ENCODER`: the folder of its
    /// `vocab.json`, `merges.txt`, `tokenizer_config.json`; skipped with a
    /// note where it is not set): within its tokens with the chat template
    /// around them, and never more than [`tokens`] says; a place's name
    /// with letters past ASCII's too.
    #[test]
    fn the_prompts_fit_the_real_tokenizer() {
        let Some(dir) = std::env::var_os("JODEL_TEXT_ENCODER") else {
            eprintln!("no text encoder's tokenizer here (JODEL_TEXT_ENCODER): skipped");
            return;
        };
        let tokenizer =
            jodel_gpu::image::Tokenizer::open(std::path::Path::new(&dir)).expect("the tokenizer");
        let drawn = pictures(&planned(GOOD));
        for (kind, asks) in [("portrait", &drawn.portraits), ("scene", &drawn.scenes)] {
            let longest = (asks.iter())
                .max_by_key(|a| tokens(&a.prompt))
                .expect("pictures");
            let (_, real) = tokenizer.prompt(&longest.prompt);
            let said = tokens(&longest.prompt);
            eprintln!("the longest {kind}: {real} tokens, {said} estimated");
            assert!(real < jodel_gpu::image::TOKENS, "{kind}: {real} tokens");
            assert!(real <= said, "{kind}: {real} tokens, {said} estimated");
        }
        for place in [
            "Kraków, São Paulo, Zürich, Reykjavík",
            "Ελλάδα, 東京, Москва",
        ] {
            let (_, real) = tokenizer.prompt(place);
            assert!(real <= tokens(place), "{place}: {real}, {}", tokens(place));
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
