//! The mood words a song is heard against, and their table: each word's
//! embedding in CLAP2-S's shared space, made once by its text tower
//! (`examples/clap_words.rs`) from several captions averaged, kept in the
//! repository (`words.txt`, generated: read and checked for its shape, never
//! pinned by a hash).
//!
//! The words are the MTG-Jamendo dataset's 56 moods and themes (its
//! "moodtheme" tags), and four of
//! our own (aggressive, euphoric, mysterious, scary). Each word's captions
//! are [`TEMPLATES`] filled in with it (whole sentences, as the model was
//! trained on: its card advises them, and averaging several a class). Two
//! axes are each a pair of poles, each pole the average of three captions
//! ([`AXES`]): the energy (intense, aggressive, fast against calm, soft,
//! relaxed) and the brightness (happy, uplifting against sad, dark,
//! melancholic); a clip's value on one is its cosine with the high pole
//! less its cosine with the low.
//!
//! A word's cosine says little alone: some words sit nearer to all music
//! than others. So the table keeps each word's prior, its mean cosine over
//! many songs' windows, and each axis's prior and spread; what a clip says
//! of a word is its cosine less the word's prior (its card's advice: each
//! class's mean over the clips taken off), and of an axis its value less
//! the prior, over the spread.

use std::sync::OnceLock;

use jodel_tensors::half::{f16_to_f32, f32_to_f16};

/// The words, in their table's order.
pub const WORDS: [&str; 60] = [
    "action",
    "adventure",
    "advertising",
    "background",
    "ballad",
    "calm",
    "children",
    "christmas",
    "commercial",
    "cool",
    "corporate",
    "dark",
    "deep",
    "documentary",
    "drama",
    "dramatic",
    "dream",
    "emotional",
    "energetic",
    "epic",
    "fast",
    "film",
    "fun",
    "funny",
    "game",
    "groovy",
    "happy",
    "heavy",
    "holiday",
    "hopeful",
    "inspiring",
    "love",
    "meditative",
    "melancholic",
    "melodic",
    "motivational",
    "movie",
    "nature",
    "party",
    "positive",
    "powerful",
    "relaxing",
    "retro",
    "romantic",
    "sad",
    "sexy",
    "slow",
    "soft",
    "soundscape",
    "space",
    "sport",
    "summer",
    "trailer",
    "travel",
    "upbeat",
    "uplifting",
    "aggressive",
    "euphoric",
    "mysterious",
    "scary",
];

/// The captions a word is put in: `{word}` the word, `{Word}` it with a
/// capital, `{a}` its article. Each reads for a mood (calm) as for a theme
/// (christmas).
pub const TEMPLATES: [&str; 4] = [
    "{Word} music.",
    "This is {a} {word} song.",
    "A piece of music with {a} {word} mood.",
    "A recording of {word} music.",
];

/// The axes: each its name, its high pole's captions, its low pole's.
pub const AXES: [(&str, [&str; 3], [&str; 3]); 2] = [
    (
        "energy",
        [
            "This is intense, aggressive, fast music.",
            "Loud, energetic music with driving drums.",
            "A powerful, high-energy song.",
        ],
        [
            "This is calm, soft, relaxed music.",
            "Quiet, gentle music with a slow tempo.",
            "A peaceful, low-energy song.",
        ],
    ),
    (
        "brightness",
        [
            "This is happy, uplifting music.",
            "Cheerful, joyful music in a major key.",
            "A bright, positive song.",
        ],
        [
            "This is sad, dark, melancholic music.",
            "Gloomy, sorrowful music in a minor key.",
            "A bleak, depressing song.",
        ],
    ),
];

/// `template` filled in with `word`.
pub fn caption(template: &str, word: &str) -> String {
    let mut capital = word.chars();
    let capital = capital
        .next()
        .map(|c| c.to_uppercase().chain(capital).collect::<String>())
        .unwrap_or_default();
    let a = if word.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "an"
    } else {
        "a"
    };
    template
        .replace("{Word}", &capital)
        .replace("{word}", word)
        .replace("{a}", a)
}

/// The width of an embedding.
pub const DIM: usize = jodel_gpu::clap::DIM;

/// A word: its embedding (of length one) and its prior.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// The word.
    pub name: String,
    /// Its mean cosine over songs' windows.
    pub prior: f32,
    /// Its embedding.
    pub embedding: Vec<f32>,
}

/// An axis: its poles' embeddings, its prior and its spread.
#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    /// Its name.
    pub name: String,
    /// Its high pole's embedding.
    pub high: Vec<f32>,
    /// Its low pole's embedding.
    pub low: Vec<f32>,
    /// Its mean value over songs' windows.
    pub prior: f32,
    /// Twice its values' deviation there.
    pub spread: f32,
}

/// The table.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// The words.
    pub words: Vec<Word>,
    /// The axes.
    pub axes: Vec<Axis>,
    /// How many songs' and windows' cosines the priors were taken over
    /// (none: the priors are 0, the spreads 1).
    pub prior_over: (usize, usize),
}

/// The table's first line.
const HEAD: &str = "clap2-small mood words 1";

/// An embedding as f16s in hex, four figures a value.
fn hex(v: &[f32]) -> String {
    v.iter()
        .map(|&x| format!("{:04x}", f32_to_f16(x)))
        .collect()
}

fn unhex(s: &str) -> Option<Vec<f32>> {
    if s.len() != DIM * 4 || !s.is_ascii() {
        return None;
    }
    (0..DIM)
        .map(|i| {
            u16::from_str_radix(&s[4 * i..4 * i + 4], 16)
                .ok()
                .map(f16_to_f32)
        })
        .collect()
}

impl Table {
    /// The table as its file holds it.
    pub fn to_text(&self) -> String {
        let mut out = format!(
            "{HEAD}\n# Made by examples/clap_words.rs (CLAP2-S's text tower); do not edit.\n"
        );
        for t in TEMPLATES {
            out += &format!("template {t}\n");
        }
        let (songs, windows) = self.prior_over;
        out += &format!("priors over {songs} songs {windows} windows\n");
        for w in &self.words {
            out += &format!("word {} {:.6} {}\n", w.name, w.prior, hex(&w.embedding));
        }
        for a in &self.axes {
            out += &format!(
                "axis {} {:.6} {:.6} {} {}\n",
                a.name,
                a.prior,
                a.spread,
                hex(&a.high),
                hex(&a.low)
            );
        }
        out
    }

    /// The table in `text`; why not where it is not one of [`WORDS`] and
    /// [`AXES`] (in their order) with embeddings of [`DIM`].
    pub fn from_text(text: &str) -> Result<Table, String> {
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        if lines.next() != Some(HEAD) {
            return Err("not a mood words table".into());
        }
        let mut table = Table {
            words: Vec::new(),
            axes: Vec::new(),
            prior_over: (0, 0),
        };
        for line in lines {
            let (kind, rest) = line.split_once(' ').ok_or("an empty line")?;
            let parts: Vec<&str> = rest.split(' ').collect();
            let number = |s: &str| s.parse::<f32>().ok().filter(|v| v.is_finite());
            match (kind, parts.as_slice()) {
                ("template", _) => {}
                ("priors", ["over", songs, "songs", windows, "windows"]) => {
                    table.prior_over = (
                        songs.parse().map_err(|_| "a count of songs")?,
                        windows.parse().map_err(|_| "a count of windows")?,
                    );
                }
                ("word", [name, prior, e]) => table.words.push(Word {
                    name: (*name).to_owned(),
                    prior: number(prior).ok_or("a word's prior")?,
                    embedding: unhex(e).ok_or("a word's embedding")?,
                }),
                ("axis", [name, prior, spread, high, low]) => table.axes.push(Axis {
                    name: (*name).to_owned(),
                    prior: number(prior).ok_or("an axis's prior")?,
                    spread: number(spread)
                        .filter(|s| *s > 0.0)
                        .ok_or("an axis's spread")?,
                    high: unhex(high).ok_or("an axis's pole")?,
                    low: unhex(low).ok_or("an axis's pole")?,
                }),
                _ => return Err(format!("a line not read: {kind}")),
            }
        }
        let names: Vec<&str> = table.words.iter().map(|w| w.name.as_str()).collect();
        if names != WORDS {
            return Err("its words are not the mood words".into());
        }
        let axes: Vec<&str> = table.axes.iter().map(|a| a.name.as_str()).collect();
        if axes != AXES.map(|a| a.0) {
            return Err("its axes are not the mood axes".into());
        }
        Ok(table)
    }

    /// What tells one table's embeddings from another's (its priors left
    /// out: they change no window's cosines).
    pub fn mark(&self) -> u64 {
        let mut h = jodel_dsp::Fnv1a::new();
        for w in &self.words {
            h.write(w.name.as_bytes());
            h.write(hex(&w.embedding).as_bytes());
        }
        for a in &self.axes {
            h.write(a.name.as_bytes());
            h.write(hex(&a.high).as_bytes());
            h.write(hex(&a.low).as_bytes());
        }
        h.finish()
    }

    /// A clip's raw values for `embedding` (of length one): its cosine with
    /// each word, then each axis's value (the high pole's cosine less the
    /// low's).
    pub fn raw(&self, embedding: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let dot = |a: &[f32]| -> f32 { a.iter().zip(embedding).map(|(x, y)| x * y).sum() };
        let words = self.words.iter().map(|w| dot(&w.embedding)).collect();
        let axes = self
            .axes
            .iter()
            .map(|a| dot(&a.high) - dot(&a.low))
            .collect();
        (words, axes)
    }
}

/// The table kept in the repository.
pub fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        Table::from_text(include_str!("words.txt"))
            .unwrap_or_else(|e| panic!("the mood words' table (words.txt): {e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captions_read_for_moods_and_themes() {
        assert_eq!(caption(TEMPLATES[0], "calm"), "Calm music.");
        assert_eq!(caption(TEMPLATES[1], "epic"), "This is an epic song.");
        assert_eq!(
            caption(TEMPLATES[2], "christmas"),
            "A piece of music with a christmas mood."
        );
    }

    /// The table kept is whole: every word and axis, in order, each
    /// embedding of length one (as f16s, to within their rounding), and it
    /// reads back as it is written.
    #[test]
    fn the_kept_table_is_whole() {
        let t = table();
        assert_eq!(t.words.len(), WORDS.len());
        let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for w in &t.words {
            assert!((length(&w.embedding) - 1.0).abs() < 2e-3, "{}", w.name);
        }
        for a in &t.axes {
            assert!((length(&a.high) - 1.0).abs() < 2e-3, "{}", a.name);
            assert!((length(&a.low) - 1.0).abs() < 2e-3, "{}", a.name);
        }
        assert_eq!(&Table::from_text(&t.to_text()).unwrap(), t);
        // A word's own embedding fits it best of all words.
        for (i, w) in t.words.iter().enumerate() {
            let (scores, _) = t.raw(&w.embedding);
            let best = (0..scores.len())
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap();
            assert_eq!(best, i, "{}", w.name);
        }
    }

    #[test]
    fn a_table_of_other_words_is_not_read() {
        let mut t = table().clone();
        t.words.swap(0, 1);
        assert!(Table::from_text(&t.to_text()).is_err());
        let text = table().to_text().replacen("word action", "word acton", 1);
        assert!(Table::from_text(&text).is_err());
        assert!(Table::from_text("hello").is_err());
    }
}
