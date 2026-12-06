//! What Gemma is asked for a song's plan, in the owner's words: step 1
//! splits the sung lines into scenes ([`split`]), step 2 writes a prompt
//! for each scene ([`board`]). Each is a chat of its own, the song given as
//! JSON after the words.

use serde_json::{json, Value};

use super::Song;

/// Step 1's words, before the song's lines.
pub const SPLIT: &str = "Split the following lyrics of a song into scenes, one scene per verse, for a music video's story board. The lyrics are given as JSON, each sung line numbered. Answer in JSON only: {\"scenes\": [{\"first_line\": <the number of the scene's first line>}]}";

/// Step 2's words, before the song's scenes.
pub const BOARD: &str = "Create a story board for a music video about the following song, one scene per verse as given below. Format each scene output so that it is a prompt that can be given to a diffusion model to generate mockup images of the story. One line per prompt and scene.\n\nThe song's scenes are given as JSON, each with its lines. Answer in JSON only: {\"prompts\": [\"<scene 1's prompt>\", \"<scene 2's prompt>\", ...]}, one prompt per scene, in order.";

/// Step 1 for `song`: [`SPLIT`], then its title, artist and sung lines,
/// numbered from 0, no times ([`lines`]).
pub fn split(song: &Song) -> String {
    format!("{SPLIT}\n\n{}", pretty(&lines(song)))
}

/// The lines step 1's `words` gave ([`split`]), in order, where they were
/// of `song`'s title and artist.
pub fn lines_of_split(words: &str, song: &Song) -> Option<Vec<String>> {
    let json = words.strip_prefix(SPLIT)?.trim_start();
    let given: Value = serde_json::from_str(json).ok()?;
    if given["title"] != song.title.as_str() || given["artist"] != song.artist.as_str() {
        return None;
    }
    (given["lines"].as_array()?.iter())
        .map(|l| l["text"].as_str().map(str::to_owned))
        .collect()
}

/// The song as step 1 gives it: `{"title", "artist", "lines": [{"n",
/// "text"}]}`.
pub fn lines(song: &Song) -> Value {
    let lines: Vec<Value> = (song.lines.iter().enumerate())
        .map(|(n, l)| json!({"n": n, "text": l.text}))
        .collect();
    json!({"title": song.title, "artist": song.artist, "lines": lines})
}

/// Step 2 for `song` cut into scenes at `firsts` (rising, the first 0):
/// [`BOARD`], then its title, artist and scenes, each numbered from 1 with
/// its lines ([`scenes`]).
pub fn board(song: &Song, firsts: &[usize]) -> String {
    format!("{BOARD}\n\n{}", pretty(&scenes(song, firsts)))
}

/// The song as step 2 gives it: `{"title", "artist", "scenes": [{"scene":
/// k, "lines": [...]}]}`, each scene's lines from its first to the next
/// one's.
pub fn scenes(song: &Song, firsts: &[usize]) -> Value {
    let scenes: Vec<Value> = (firsts.iter().enumerate())
        .map(|(k, &first)| {
            let to = firsts.get(k + 1).map_or(song.lines.len(), |&n| n);
            let lines: Vec<&str> = (song.lines[first..to].iter())
                .map(|l| l.text.as_str())
                .collect();
            json!({"scene": k + 1, "lines": lines})
        })
        .collect();
    json!({"title": song.title, "artist": song.artist, "scenes": scenes})
}

/// `value` as JSON laid out for people.
fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).expect("JSON writes")
}
