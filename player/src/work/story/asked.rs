//! What a song is asked for its plan, as its plan's file names it
//! ([`hash`]): its reading's question, its plan's prompt for a reading of
//! every kind and a scene's picture's, the rooms, the follow-up's words
//! and the cover's questions.
//!
//! Until 2026-11-29 the plan asked Gemma for the shaders over its pictures
//! too (a preset of the looks' catalogue, passes added, knobs moved, what
//! in the music moves them); it no longer does: the looks are the themes'
//! and the Shader tab's. What the prompt asked of them stays in the hash,
//! word for word and where the prompt had it ([`SHADERS`],
//! [`with_shaders`]; never asked of the model), so that every plan made
//! before stands: the hash of the same song's ask is the same. The next
//! [`super::VERSION`] (every song planned again) leaves it out.

use crate::core::story::reading::{self, Category, Reading};
use crate::core::story::rules::{
    BOARD, FOLLOW_UP_THOUGHT, MOST_ANSWER, MOST_PATCH, MOST_SCENES, MOST_THOUGHT, MOTIFS,
    READING_ANSWER, READING_THOUGHT, SCENE_ANSWER,
};
use crate::core::story::{cover, follow, prompt, Character, Song};
use crate::store::cache;

/// What the plan's prompt asked of the shaders after the art's motifs:
/// its section and the looks' catalogue in brief, as they were.
const SHADERS: &str = include_str!("asked_shaders.txt");

/// The plan's first sentences as the prompt says them now ...
const INTRO_NOW: &str =
    "shown while the lines are sung. Write one JSON answer: first the scenes, then the art.\n";
/// ... and as they were, with the look over the pictures and its shaders.
const INTRO_THEN: &str = "shown while the lines are sung, with a look of their own over them. \
    Write one JSON answer: first the scenes, then the art, then its shaders.\n";

/// The answer's JSON's end as the prompt lays it out now ...
const FIELDS_NOW: &str = "\"why\": \"one sentence on why this art\"}}";
/// ... and as it was, the shaders' field after the art.
const FIELDS_THEN: &str = "\"why\": \"one sentence on why this art\"},\n \"shader\": \
    {\"preset\": \"an id\", \"add\": [], \"knobs\": {}, \"drive\": [], \"mood\": [\"...\"]}}";

/// The most choices a follow-up's question listed, as the hash had it (a
/// preset's or a pass's: neither is asked now).
const CHOICES: usize = 8;

/// The plan's `prompt` as it was asked with its shaders: [`INTRO_THEN`],
/// [`SHADERS`] after the art's motifs and [`FIELDS_THEN`] where the prompt
/// has what replaced them.
fn with_shaders(prompt: &str) -> String {
    let motifs = format!("\"motifs\": {}.\n", MOTIFS.said());
    prompt
        .replacen(INTRO_NOW, INTRO_THEN, 1)
        .replacen(
            &format!("{motifs}\nAnswer only JSON"),
            &format!("{motifs}\n{SHADERS}\nAnswer only JSON"),
            1,
        )
        .replacen(FIELDS_NOW, FIELDS_THEN, 1)
}

/// What `song` with its `cover` is asked, as its plan's file names it: the
/// hash of its reading's question and of its plan's prompt for a reading
/// of every kind (a placeholder reading, each kind's switches: whatever
/// the model reads, its prompt's words are among them; an art style's: a
/// cover's look is said in its place, [`prompt::cover_rule`]; with the
/// shaders it asked for once, [`with_shaders`]) and of a scene's picture
/// ([`scene_words`]); the rooms of the reading, a scene's picture, the
/// answer, the thought and the follow-up, the follow-up's words, the
/// storyboard's policy and all of its question's words, the most scenes,
/// and where it has a cover its questions, their answers' rooms, how its
/// answers are read ([`cover::READING`]) and which cover it is (FNV-1a of
/// its bytes, the same in every build; the context is kept apart, for a
/// song short of room only: [`super::Kept::Short`], and a plan settled
/// short of room).
pub(super) fn hash(song: &Song, cover: Option<&jodel_playback::Cover>) -> String {
    let cover = cover.map_or(String::new(), |c| {
        format!(
            "\n{:016x} {} {} {} {}\n{}\n{}\n{}\n{}\n{}",
            jodel_dsp::fnv1a(&c.data),
            cover::KIND_ANSWER,
            cover::STYLE_ANSWER,
            cover::PEOPLE_ANSWER,
            cover::READING,
            cover::kind_ask(&song.title, &song.artist),
            cover::PHOTO_ASK,
            cover::ART_ASK,
            cover::PEOPLE_ASK,
            prompt::cover_rule("")
        )
    });
    let mut asked = reading::ask(song);
    for &category in Category::ALL {
        let (cast, world) = category.defaults();
        let placeholder = Reading {
            about: "what it is about".into(),
            category,
            second: None,
            why: String::new(),
            who: vec!["someone".into()],
            places: vec!["a place".into()],
            images: vec!["an image".into()],
            arc: "an arc".into(),
            cast,
            world,
            overridden: String::new(),
            people: vec!["someone".into()],
        };
        let people = ["someone on the cover".to_owned()];
        let plan = prompt::prompt(song, &placeholder, (None, &people));
        asked.push_str(&with_shaders(&plan));
        asked.push_str(&scene_words(song, &placeholder));
    }
    cache::name(&format!(
        "{MOST_ANSWER} {MOST_THOUGHT} {READING_THOUGHT} {READING_ANSWER} {SCENE_ANSWER} {FOLLOW_UP_THOUGHT} {MOST_PATCH} {MOST_SCENES} {CHOICES} {BOARD:?}\n{}\n{}\n{asked}{cover}",
        follow::PREAMBLE,
        follow::board_words(),
    ))
}

/// Every word a scene's picture of `song` can be asked with after
/// `reading` ([`prompt::scene`]: with a character in it, and none), as one
/// text, for the plan's hash.
fn scene_words(song: &Song, reading: &Reading) -> String {
    let someone = Character {
        name: "someone".into(),
        looks: "looks".into(),
    };
    [vec![&someone], Vec::new()]
        .into_iter()
        .map(|cast| {
            let picture = prompt::Picture {
                lines: vec!["a line"],
                section: "a section",
                idea: "an idea",
                cast,
                others: vec!["another idea"],
            };
            prompt::scene(song, reading, &picture)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a song is asked hashes as it did while the prompt asked for the
    /// shaders (main at 430a501: the hashes it gave these songs), with a
    /// cover and without; the prompt itself asks for none.
    #[test]
    fn a_song_is_asked_what_it_was_asked_with_its_shaders() {
        let song = crate::core::story::tests::song();
        let cover = jodel_playback::Cover {
            data: std::sync::Arc::from(&b"a cover's bytes"[..]),
            mime: "image/png".into(),
            origin: jodel_playback::CoverOrigin::Embedded,
        };
        assert_eq!(hash(&song, None), "1137c8ef44019454");
        assert_eq!(hash(&song, Some(&cover)), "7826e41638b3e3e9");
        let story = crate::core::story::tests::story();
        let asked = prompt::prompt(&song, &story, (None, &[]));
        let then = with_shaders(&asked);
        assert!(!asked.contains(SHADERS) && then.contains(SHADERS));
        for (now, was) in [(INTRO_NOW, INTRO_THEN), (FIELDS_NOW, FIELDS_THEN)] {
            assert!(asked.contains(now) && !then.contains(now), "{now}");
            assert!(then.contains(was), "{was}");
        }
    }
}
