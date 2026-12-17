//! What each view's fingerprint is made from ([`super::View::of`]), and the
//! song as the views read it ([`SongWorld`], the checker's [`World`] in the
//! player).
//!
//! A view of a committed piece reads that piece's manifest (never its files
//! again: a picture by the hash its manifest gives it). A view is `Some`,
//! absent (none), or not to be read now (an error): what reads one not
//! read now waits, required or optional, and nothing is made for it.

use std::io;
use std::path::Path;

use super::check::World;
use super::manifest::Manifest;
use super::registry::{PICTURES, STEMS};
use super::view::{Digest, Hash};
use super::{commit, Input, Piece, PieceId, Source, View, ViewBytes};
use crate::core::story::{Plan, Song};

/// A song as its views are read: its folder, and what the caller has of
/// it (the song as the story knows it, its plan) where it is read.
#[derive(Clone, Copy, Debug)]
pub struct SongWorld<'a> {
    /// The song's folder.
    pub folder: &'a Path,
    /// The song (title, artist, length, sung lines), where it is read.
    pub song: Option<&'a Song>,
    /// The story's plan, where it is read.
    pub plan: Option<&'a Plan>,
    /// The lyrics' text the words are timed from (found, or edited by
    /// hand), where it is read.
    pub text: Option<&'a jodel_lyrics::Lyrics>,
    /// The track as the lyrics were asked for, where it is known.
    pub track: Option<&'a jodel_lyrics::Track>,
    /// The beat analysis's recipe, where it is read.
    pub recipe: Option<&'a crate::core::RhythmRecipe>,
    /// What the pictures' seeds are drawn from, as read once for them
    /// (their names and their view from one read).
    pub seed_key: Option<&'a str>,
}

impl<'a> SongWorld<'a> {
    /// The song of the folder `folder`, nothing else read of it.
    pub fn of(folder: &'a Path) -> SongWorld<'a> {
        SongWorld {
            folder,
            song: None,
            plan: None,
            text: None,
            track: None,
            recipe: None,
            seed_key: None,
        }
    }

    /// With what the pictures' seeds are drawn from, as read for them.
    pub fn seed_key(self, key: &'a str) -> SongWorld<'a> {
        SongWorld {
            seed_key: Some(key),
            ..self
        }
    }

    /// With the beat analysis's recipe.
    pub fn recipe(self, recipe: &'a crate::core::RhythmRecipe) -> SongWorld<'a> {
        SongWorld {
            recipe: Some(recipe),
            ..self
        }
    }

    /// With the lyrics' text the words are timed from.
    pub fn text(self, text: &'a jodel_lyrics::Lyrics) -> SongWorld<'a> {
        SongWorld {
            text: Some(text),
            ..self
        }
    }

    /// With the track as the lyrics were asked for.
    pub fn track(self, track: &'a jodel_lyrics::Track) -> SongWorld<'a> {
        SongWorld {
            track: Some(track),
            ..self
        }
    }

    /// With the song as the story knows it.
    pub fn song(self, song: &'a Song) -> SongWorld<'a> {
        SongWorld {
            song: Some(song),
            ..self
        }
    }

    /// With the story's plan.
    pub fn plan(self, plan: &'a Plan) -> SongWorld<'a> {
        SongWorld {
            plan: Some(plan),
            ..self
        }
    }
}

impl World for SongWorld<'_> {
    fn manifest(&self, piece: PieceId) -> io::Result<Option<Manifest>> {
        commit::read(self.folder, piece)
    }

    fn digest(&self, _: &Piece, input: &Input) -> io::Result<Option<Digest>> {
        (input.view.of)(self, input.from)
    }
}

/// A view of nothing (a test's).
#[cfg(test)]
pub fn unbuilt(_: &SongWorld, _: Source) -> io::Result<Option<Digest>> {
    Ok(None)
}

/// The SHA-256 sums of the files of the model `name`, as pinned; none for
/// a model not known.
fn pins(name: &str) -> Option<Vec<&'static str>> {
    use crate::work::{lyrics::models as speech, scenes, story_models as story};
    let sums = |files: &[(&str, u64, &'static str)]| files.iter().map(|f| f.2).collect();
    Some(match name {
        "gemma" => vec![story::LANGUAGE_SHA256],
        "style" => vec![story::STYLE_SHA256],
        "text-encoder" => sums(&story::ENCODER_FILES),
        "image" => {
            let mut all: Vec<&str> = sums(&story::TRANSFORMER_FILES);
            all.extend(sums(&story::PIPELINE_FILES));
            all
        }
        "depth" => vec![scenes::DEPTH_SHA256],
        "moods" => vec![crate::work::moods::MODEL_SHA256],
        "sharp" => vec![scenes::camera::SHARP.sha256],
        "infinisplat" => vec![scenes::camera::INFINISPLAT.sha256],
        "speech" => vec![speech::MODEL_SHA256],
        "recogniser" => speech::SHIPPED.pins.to_vec(),
        _ => return None,
    })
}

/// A model's fingerprint: its one file's pinned SHA-256; for a model of
/// several files (or one made here from them, or built in) the XXH3 of what
/// pins them.
pub(crate) fn weights(name: &str) -> Option<Digest> {
    match name {
        // Built into the player: its bytes (some 70 MB, hashed once a run).
        "separator" => {
            static SEPARATOR: std::sync::OnceLock<Hash> = std::sync::OnceLock::new();
            let hash = SEPARATOR.get_or_init(|| Hash::of(jodel_rhythm::stems::weights()));
            return Some(Digest::Xxh3(*hash));
        }
        // Built into the player: its bytes.
        "faces" => {
            static FACES: std::sync::OnceLock<Hash> = std::sync::OnceLock::new();
            let hash = FACES.get_or_init(|| Hash::of(crate::work::scenes::FACES_WEIGHTS));
            return Some(Digest::Xxh3(*hash));
        }
        // Packed here from its checkpoint: the checkpoint's sums and the
        // packing's version.
        "recogniser" => return Some(recogniser_digest(&crate::work::lyrics::models::SHIPPED)),
        _ => {}
    }
    match &pins(name)?[..] {
        [one] => Digest::sha256(one),
        many => Some(ViewBytes::new(&WEIGHTS).texts("files", many).digest()),
    }
}

/// The `recogniser` weights' fingerprint every song's word timing records
/// for the recogniser `r`: its generation's mark and its pinned sums.
pub fn recogniser_digest(r: &crate::work::lyrics::models::Recogniser) -> Digest {
    ViewBytes::new(&WEIGHTS)
        .text("packed", &r.song_mark())
        .texts("files", r.pins)
        .digest()
}

/// What a view's fingerprint is now: `Some`, absent (`None`), or not to be
/// read now (an error: what reads it waits, nothing is made for it).
type Now = io::Result<Option<Digest>>;

/// A model's view: what pins its weights ([`weights`]).
pub const WEIGHTS: View = View {
    name: "weights",
    version: 1,
    of: |_, from| {
        Ok(match from {
            Source::Model(name) => weights(name),
            _ => None,
        })
    },
};

/// The song's key: the hash of its file's bytes (its folder's name).
pub const AUDIO_KEY: View = View {
    name: "audio-key",
    version: 1,
    of: |w, _| {
        let key = w
            .folder
            .file_name()
            .map(|k| k.to_string_lossy().into_owned());
        Ok(key.map(|key| ViewBytes::new(&AUDIO_KEY).text("key", &key).digest()))
    },
};

/// The song's title and artist (from its tags, else its file's name).
pub const TITLE_ARTIST: View = View {
    name: "title-artist",
    version: 1,
    of: |w, _| Ok(w.song.map(|s| title_artist(s).digest())),
};

/// The song's length, milliseconds.
pub const LENGTH: View = View {
    name: "length",
    version: 1,
    of: |w, _| {
        Ok((w.song).map(|s| {
            ViewBytes::new(&LENGTH)
                .millis("length", s.duration)
                .digest()
        }))
    },
};

/// The sung lines' text and their order: neither breaks nor backing lines,
/// no times ([`sung_lines`]). Of the lyrics as settled (the timing's text
/// as sung where there is one); declared as of the lyrics' text, the label
/// every story's manifest records (a relabelling would plan every story
/// again).
pub const SUNG_LINES: View = View {
    name: "sung-lines",
    version: 1,
    of: |w, _| Ok(w.song.map(|s| sung_lines(s).digest())),
};

/// The view every output view's bytes are written by.
const OUTPUT: View = View {
    name: "output",
    version: 1,
    of: output_of,
};

/// The view of a committed piece's one output, from its source's manifest:
/// its recorded hash (the file never read again: a stems file is some
/// 100 MB). Absent where the piece has none (or a damaged manifest), or
/// where the recipe read asks for no stems; not now where the manifest
/// cannot be read now or is a newer player's.
fn output_of(w: &SongWorld, from: Source) -> Now {
    let Source::Piece(id) = from else {
        return Ok(None);
    };
    // The stems alone are read by a recipe: an analysis (and its waveforms)
    // made without stems reads none, whatever stems are kept beside it.
    if id == STEMS && w.recipe.is_some_and(|r| !r.stems) {
        return Ok(None);
    }
    let digest = |hash: Hash| {
        ViewBytes::new(&OUTPUT)
            .text("xxh3", &hash.to_string())
            .digest()
    };
    match commit::found(w.folder, id) {
        commit::Found::Parsed(m) => Ok(m.outputs.first().map(|o| digest(o.hash))),
        commit::Found::NotFound | commit::Found::Damaged => Ok(None),
        commit::Found::Newer => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}'s manifest is a newer player's", id.0),
        )),
        commit::Found::Failed(e) => Err(e),
    }
}

/// An output view named `name`: [`output_of`].
const fn output_view(name: &'static str) -> View {
    View {
        name,
        version: 1,
        of: output_of,
    }
}

/// A stems file's bytes, by its manifest's output hash; absent where the
/// recipe read asks for no stems.
pub const STEMS_BYTES: View = output_view("stems-bytes");
/// The words as timed: by the timing's output hash (the yardstick's own
/// file says which words it was measured for).
pub const SUNG_WORDS: View = output_view("sung-words");
/// The voice's melody: by the waveforms' output hash (they keep it).
pub const MELODY: View = output_view("melody");
/// The vocal stem: by the stems' output hash.
pub const VOCAL_BYTES: View = output_view("vocal-bytes");
/// The stems' levels the waveforms keep, by the waveforms' output hash.
pub const STEM_LEVELS: View = output_view("stem-levels");
/// The voice's evidence, by its output hash.
pub const EVIDENCE_BYTES: View = output_view("evidence-bytes");

/// The karaoke's voice level the loudness is measured at, in hundredths
/// of a dB.
pub const VOICE_DB: View = View {
    name: "voice-db",
    version: 1,
    of: |_, _| {
        let db = crate::work::loudness::default_voice_db();
        let bytes = ViewBytes::new(&VOICE_DB).number("centi-db", (db * 100.0).round() as i64);
        Ok(Some(bytes.digest()))
    },
};

/// The beat analysis's recipe: what it was asked to listen with
/// ([`crate::work::rhythm::cache_key`], its version aside: the maker's).
pub const RHYTHM_RECIPE: View = View {
    name: "rhythm-recipe",
    version: 1,
    of: |w, _| {
        Ok(w.recipe.map(|r| {
            let ids: Vec<&str> = r.methods.iter().map(|m| m.id()).collect();
            let bytes = ViewBytes::new(&RHYTHM_RECIPE)
                .texts("methods", &ids)
                .number("stems", i64::from(r.stems));
            bytes.digest()
        }))
    },
};

/// What the pictures' seeds are drawn from: as read once for the pictures'
/// names ([`SongWorld::seed_key`]), else read now; not now where it cannot
/// be read now.
pub const SEED_KEY: View = View {
    name: "seed-key",
    version: 1,
    of: |w, _| {
        let key = match w.seed_key {
            Some(key) => key.to_owned(),
            None => crate::work::scenes::seed_key_now(w.folder)?,
        };
        Ok(Some(ViewBytes::new(&SEED_KEY).text("key", &key).digest()))
    },
};

/// The plan's scenes' prompts, in order: what each picture is drawn from.
pub const PROMPTS: View = View {
    name: "prompts",
    version: 1,
    of: |w, _| {
        Ok(w.plan.map(|plan| {
            let prompts: Vec<&str> = plan.scenes.iter().map(|s| s.prompt.as_str()).collect();
            ViewBytes::new(&PROMPTS).texts("prompts", &prompts).digest()
        }))
    },
};

/// The plan's scenes' first lines: each one's number and words (the lines
/// the plan was made from), in order.
pub const FIRST_LINES: View = View {
    name: "first-lines",
    version: 1,
    of: |w, _| {
        let (Some(plan), Some(song)) = (w.plan, w.song) else {
            return Ok(None);
        };
        let firsts: Vec<String> = (plan.scenes.iter())
            .map(|s| {
                let words = song.lines.get(s.first_line).map_or("", |l| l.text.as_str());
                format!("{} {words}", s.first_line)
            })
            .collect();
        Ok(Some(
            ViewBytes::new(&FIRST_LINES)
                .texts("first", &firsts)
                .digest(),
        ))
    },
};

/// Each sung line's start (milliseconds) and words, in order: what the
/// scenes' spans are set by.
pub const LINE_STARTS: View = View {
    name: "line-starts",
    version: 1,
    of: |w, _| {
        Ok(w.song.map(|song| {
            let starts: Vec<String> = (song.lines.iter())
                .map(|l| format!("{} {}", (l.start * 1000.0).round() as i64, l.text))
                .collect();
            ViewBytes::new(&LINE_STARTS)
                .texts("lines", &starts)
                .digest()
        }))
    },
};

/// The pictures' names, in order, as their manifest has them.
pub const NAMES: View = View {
    name: "names",
    version: 1,
    of: |w, _| {
        Ok(commit::read(w.folder, PICTURES)?.map(|m| {
            let names: Vec<&str> = m.outputs.iter().map(|o| o.name.as_str()).collect();
            ViewBytes::new(&NAMES).texts("names", &names).digest()
        }))
    },
};

/// The pictures' hashes, in order, as their manifest has them.
pub const PICTURE_HASHES: View = View {
    name: "picture-hashes",
    version: 1,
    of: |w, _| {
        Ok(commit::read(w.folder, PICTURES)?.map(|m| {
            let hashes: Vec<String> = (m.outputs.iter())
                .map(|o| format!("{} {}", o.name, o.hash))
                .collect();
            ViewBytes::new(&PICTURE_HASHES)
                .texts("pictures", &hashes)
                .digest()
        }))
    },
};

/// A splat set piece's outputs' names and hashes, in order, as its manifest
/// has them; absent where that maker's splats are not kept.
pub const SPLAT_HASHES: View = View {
    name: "splat-hashes",
    version: 1,
    of: |w, from| {
        let Source::Piece(id) = from else {
            return Ok(None);
        };
        Ok(commit::read(w.folder, id)?.map(|m| {
            let hashes: Vec<String> = (m.outputs.iter())
                .map(|o| format!("{} {}", o.name, o.hash))
                .collect();
            ViewBytes::new(&SPLAT_HASHES)
                .texts("splats", &hashes)
                .digest()
        }))
    },
};

/// The track as its lyrics were asked for: its title, artist, album and
/// length (milliseconds), each as its tags have it.
pub const TRACK_QUERY: View = View {
    name: "track-query",
    version: 1,
    of: |w, _| {
        Ok(w.track.map(|t| {
            let or_none = |s: &Option<String>| s.clone().unwrap_or_default();
            let length = t.duration.map_or(-1, |d| (d * 1000.0).round() as i64);
            let bytes = ViewBytes::new(&TRACK_QUERY)
                .text("title", &or_none(&t.title))
                .text("artist", &or_none(&t.artist))
                .text("album", &or_none(&t.album))
                .number("length", length);
            bytes.digest()
        }))
    },
};

/// The text the words are timed from ([`text_scaffold`]).
pub const TEXT_SCAFFOLD: View = View {
    name: "text-scaffold",
    version: 1,
    of: |w, _| Ok(w.text.map(|t| text_scaffold(t).digest())),
};
/// The bytes of the text `text` as the words are timed from it: its words,
/// lines, stanzas and source as its text writes them, with when its source
/// synced each line (the scaffold), and its edits' stamp (the words set by
/// hand and where), none of its words' times.
pub fn text_scaffold(text: &jodel_lyrics::Lyrics) -> ViewBytes {
    let mut words = text.clone();
    words.drop_times();
    ViewBytes::new(&TEXT_SCAFFOLD)
        .text("text", &words.to_lrc())
        .text("edits", &format!("{:016x}", text.edits_stamp()))
}

/// The song's sung lines' text, in order.
pub fn lines(song: &Song) -> Vec<String> {
    song.lines.iter().map(|l| l.text.clone()).collect()
}

/// The bytes of the song's title and artist.
pub fn title_artist(song: &Song) -> ViewBytes {
    ViewBytes::new(&TITLE_ARTIST)
        .text("title", &song.title)
        .text("artist", &song.artist)
}

/// The bytes of the song's sung lines: their text and order, no times.
pub fn sung_lines(song: &Song) -> ViewBytes {
    ViewBytes::new(&SUNG_LINES).texts("lines", &lines(song))
}

#[cfg(test)]
mod recogniser_tests {
    use super::*;
    use crate::work::lyrics::models::QWEN3_ASR_06B;

    /// The 0.6B as the songs recorded it: the fingerprint the code before
    /// the 1.7B wrote into every song's word timing (`pieces/word-timing.txt`:
    /// `input model:recogniser weights/1 xxh3=8a5de194…`), and the maker of
    /// the texts it heard; so shipping it again times no song again.
    #[test]
    fn the_0_6b_keeps_the_songs_record() {
        assert_eq!(
            recogniser_digest(&QWEN3_ASR_06B).to_string(),
            "xxh3=8a5de194eca462ff3ac3756000b2ade9"
        );
        assert_eq!(
            QWEN3_ASR_06B.maker(),
            jodel_lyrics::Maker::new("qwen3-asr-0.6b-q4", 2)
        );
    }
}
