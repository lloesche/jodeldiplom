//! What a song's story takes of its cover: who is on it, as the language
//! model sees them ([`people_ask`], read by [`people`]): their gender, age,
//! ethnicity and skin tone, for the cast's looks only: the narrator looks
//! like the artist where the lyrics do not say otherwise (a song's people
//! drawn as no one of its world, a Tracy Chapman song with Chinese
//! people, is what this guards against); never to add anyone. Nothing
//! else of it is taken: every picture is drawn in the house style
//! ([`super::pictures`]), and the cover's look and colours would fight it.

use super::prompt::by;
use super::repair::{self, text};
use super::Song;

/// The question of who is on `song`'s cover, the cover shown before it:
/// for the cast's looks only ([`people`]: the narrator looks like the
/// artist where the lyrics do not say otherwise), never for how the
/// pictures are drawn.
pub fn people_ask(song: &Song) -> String {
    format!(
        "This is the album cover of \"{}\"{}. Only the people on the cover, if any: for each \
         person shown, say how they look in a few words: gender, apparent age, ethnicity and skin \
         tone, hair, build.\nAnswer only JSON: {{\"people\": [\"a few words for each person\"]}}, \
         an empty list when the cover shows no person.",
        song.title,
        by(song)
    )
}

/// The most tokens the answer takes.
pub const PEOPLE_ANSWER: usize = 200;
/// The most people of the cover kept.
pub const MOST_PEOPLE: usize = 4;
/// The people on the cover in the model's answer ([`people_ask`]): each
/// said in a few words, at most [`MOST_PEOPLE`]; none where it holds none
/// (or no JSON, said in `notes`).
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

#[cfg(test)]
mod tests;
