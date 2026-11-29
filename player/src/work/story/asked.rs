//! What a song is asked for its plan, as its plan's file names it
//! ([`hash`]): its reading's question, its plan's prompt for a reading of
//! every kind and a scene's picture's, the rooms, the follow-up's words
//! and the cover's question.

use crate::core::story::reading::{self, Category, Reading};
use crate::core::story::rules::{
    BOARD, BREATHERS, FOLLOW_UP_THOUGHT, MOST_ANSWER, MOST_PATCH, MOST_SCENES, MOST_THOUGHT,
    READING_ANSWER, READING_THOUGHT, SCENE_ANSWER,
};
use crate::core::story::{artist, cover, follow, prompt, Character, Song};
use crate::store::cache;

/// What `song` with its `cover` is asked, as its plan's file names it: the
/// hash of its reading's question and of its plan's prompt for a reading
/// of every kind (a placeholder reading, each kind's switches: whatever
/// the model reads, its prompt's words are among them) and of a scene's
/// picture ([`scene_words`]); the rooms of the reading, a scene's picture,
/// the answer, the thought and the follow-up, the follow-up's words, the
/// storyboard's policy and all of its question's words, the breathers'
/// share, the most scenes,
/// and where it has a cover its question, its answer's room and which
/// cover it is (FNV-1a of its bytes, the same in every build; the context
/// is kept apart, for a song short of room only: [`super::Kept::Short`],
/// and a plan settled short of room).
pub(super) fn hash(song: &Song, cover: Option<&jodel_playback::Cover>) -> String {
    let cover = cover.map_or(String::new(), |c| {
        format!(
            "\n{:016x} {}\n{}",
            jodel_dsp::fnv1a(&c.data),
            cover::PEOPLE_ANSWER,
            cover::people_ask(song),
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
        let anchor = artist::Artist {
            singer: "someone".into(),
            heritage: "a heritage".into(),
            skin: "a tone".into(),
            gender: "a gender".into(),
        };
        for known in [None, Some(&anchor)] {
            asked.push_str(&prompt::prompt(song, &placeholder, &people, known));
        }
        asked.push_str(&scene_words(song, &placeholder));
    }
    let artist =
        artist::ask(song).map_or(String::new(), |ask| format!("\n{} {ask}", artist::ANSWER));
    cache::name(&format!(
        "{MOST_ANSWER} {MOST_THOUGHT} {READING_THOUGHT} {READING_ANSWER} {SCENE_ANSWER} {FOLLOW_UP_THOUGHT} {MOST_PATCH} {MOST_SCENES} {BOARD:?} {BREATHERS:?}\n{}\n{}\n{asked}{cover}{artist}",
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
                crowd: "the song's crowd",
            };
            prompt::scene(song, reading, &picture)
        })
        .collect()
}
