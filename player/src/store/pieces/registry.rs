//! Every piece of a song, upstream first: the one place that says what each
//! is made from. A piece not yet [`Piece::committed`] is declared here with
//! its true inputs, and moved onto manifests in its own stage
//! (`docs/song-parts-plan.md`).

use super::{
    no_params, Cost, Format, Input, Kind, Maker, Outputs, Piece, PieceId, Source, View, WEIGHTS,
};
use crate::store::cache;

/// The stems.
pub const STEMS: PieceId = PieceId("stems");
/// The beat analysis.
pub const ANALYSIS: PieceId = PieceId("analysis");
/// The waveforms (the mix's and the stems' lanes, the melody).
pub const WAVEFORMS: PieceId = PieceId("waveforms");
/// The stems' rough outlines for the queue.
pub const STEM_OUTLINES: PieceId = PieceId("stem-outlines");
/// The lyrics' text: the edits by hand where there are, else as found.
pub const LYRICS_TEXT: PieceId = PieceId("lyrics-text");
/// Our word timing of them.
pub const WORD_TIMING: PieceId = PieceId("word-timing");
/// The story's plan.
pub const STORY_PLAN: PieceId = PieceId("story-plan");
/// The story's pictures.
pub const PICTURES: PieceId = PieceId("pictures");
/// The story's scenes' spans.
pub const SCENE_SPANS: PieceId = PieceId("scene-spans");
/// The pictures taken apart for the backdrop.
pub const SCENE_LAYERS: PieceId = PieceId("scene-layers");
/// The original singer's phrases.
pub const SHINE: PieceId = PieceId("shine");
/// The loudness as the karaoke plays it.
pub const LOUDNESS: PieceId = PieceId("loudness");

const fn view(name: &'static str) -> View {
    View { name, version: 1 }
}

const fn input(from: Source, view: View) -> Input {
    Input {
        from,
        view,
        optional: false,
    }
}

const fn optional(from: Source, view: View) -> Input {
    Input {
        from,
        view,
        optional: true,
    }
}

const fn model(name: &'static str) -> Input {
    input(Source::Model(name), WEIGHTS)
}

/// The song's key: the hash of its file's bytes.
pub const AUDIO_KEY: View = view("audio-key");
/// The song's title and artist (from its tags, else its file's name).
pub const TITLE_ARTIST: View = view("title-artist");
/// The song's length, milliseconds.
pub const LENGTH: View = view("length");
/// The sung lines' text and their order: neither breaks nor backing lines,
/// no times ([`crate::work::story::sung_lines`]).
pub const SUNG_LINES: View = view("sung-lines");
/// A stems file's bytes, by its manifest's output hash.
pub const STEMS_BYTES: View = view("stems-bytes");

/// The story's makers' parameters: its prompts and limits.
fn story_params() -> Vec<u8> {
    crate::work::story::params().into_bytes()
}

/// The pictures' size.
fn picture_params() -> Vec<u8> {
    let (w, h) = crate::core::story::SCENE;
    format!("{w}x{h}").into_bytes()
}

/// The models and the way pictures are taken apart.
fn layer_params() -> Vec<u8> {
    crate::work::scenes::VERSION.as_bytes().to_vec()
}

/// The speech model times are made with.
fn speech_params() -> Vec<u8> {
    let m = jodel_lyrics::speech::maker();
    format!("{} {}", m.name, m.version).into_bytes()
}

/// Every piece, upstream first.
pub static PIECES: [Piece; 12] = [
    Piece {
        id: STEMS,
        format: Format {
            name: "stems",
            version: jodel_playback::stem_file::FORMAT,
        },
        maker: Maker {
            name: "separator",
            version: 1,
            params: no_params,
        },
        inputs: &[input(Source::Song, AUDIO_KEY), model("separator")],
        outputs: Outputs::Files(&[("stems", "bin")]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        committed: false,
        about: "the four stems' audio",
    },
    Piece {
        id: ANALYSIS,
        format: Format::of(cache::ANALYSIS),
        maker: Maker {
            name: "jodel-rhythm",
            version: jodel_rhythm::VERSION,
            params: no_params,
        },
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), STEMS_BYTES),
            input(Source::Setting("rhythm-recipe"), view("rhythm-recipe")),
        ],
        outputs: Outputs::Files(&[("beats", "txt")]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        committed: false,
        about: "beats, bars, tempo and key",
    },
    Piece {
        id: WAVEFORMS,
        format: Format::of(cache::WAVEFORM),
        maker: Maker {
            name: "waveform",
            version: 1,
            params: no_params,
        },
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), STEMS_BYTES),
        ],
        outputs: Outputs::Files(&[("beats", "wave")]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        committed: false,
        about: "the mix's and the stems' lanes and the melody",
    },
    Piece {
        id: STEM_OUTLINES,
        format: Format::of(cache::STEM_OUTLINES),
        maker: Maker {
            name: "stem-outlines",
            version: 1,
            params: no_params,
        },
        inputs: &[input(Source::Piece(WAVEFORMS), view("stem-levels"))],
        outputs: Outputs::Files(&[("stems.outlines", "txt")]),
        kind: Kind::Derived(Cost::Cheap),
        sides: &[],
        committed: false,
        about: "the stems' rough outlines for the queue",
    },
    Piece {
        id: LYRICS_TEXT,
        format: Format::of(cache::LYRICS_TEXT),
        maker: Maker {
            name: "lrclib",
            version: 1,
            params: no_params,
        },
        // An edit by hand commits it anew, as a fetch does.
        inputs: &[input(Source::Song, view("track-query"))],
        outputs: Outputs::Files(&[("lyrics", "lrc")]),
        kind: Kind::Fetched,
        sides: &[],
        committed: false,
        about: "the lyrics' text: edited by hand, else as found",
    },
    Piece {
        id: WORD_TIMING,
        format: Format::of(cache::LYRICS_TIMED),
        maker: Maker {
            name: "jodel-lyrics",
            version: jodel_lyrics::VERSION,
            params: speech_params,
        },
        inputs: &[
            input(Source::Piece(LYRICS_TEXT), view("text-scaffold")),
            input(Source::Song, AUDIO_KEY),
            model("speech"),
            model("recogniser"),
        ],
        outputs: Outputs::Files(&[("lyrics.timed", "lrc")]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        committed: false,
        about: "every word's time, and the text as sung",
    },
    Piece {
        id: STORY_PLAN,
        format: Format::of(cache::STORY_PLAN),
        maker: Maker {
            name: "story",
            version: crate::work::story::VERSION,
            params: story_params,
        },
        inputs: &[
            input(Source::Song, TITLE_ARTIST),
            input(Source::Piece(LYRICS_TEXT), SUNG_LINES),
            model("gemma"),
        ],
        outputs: Outputs::Files(&[("story", "txt")]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[
            "story.model.txt",
            "story.model-previous.txt",
            "story.model-unfinished.txt",
        ],
        committed: true,
        about: "the story's scenes: each one's first line and picture prompt",
    },
    Piece {
        id: PICTURES,
        format: Format {
            name: "png",
            version: 1,
        },
        maker: Maker {
            name: "draw",
            version: crate::work::story::draw::VERSION,
            params: picture_params,
        },
        inputs: &[
            input(Source::Piece(STORY_PLAN), view("prompts")),
            input(Source::Song, view("seed-key")),
            model("text-encoder"),
            model("image"),
            model("style"),
        ],
        outputs: Outputs::Set {
            dir: "scenes",
            ext: "png",
        },
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        committed: false,
        about: "a picture a scene, each from its prompt alone",
    },
    Piece {
        id: SCENE_SPANS,
        format: Format::of(cache::STORY_SCENES),
        maker: Maker {
            name: "spans",
            version: 1,
            params: no_params,
        },
        inputs: &[
            input(Source::Piece(STORY_PLAN), view("first-lines")),
            input(Source::Piece(WORD_TIMING), view("line-starts")),
            input(Source::Song, LENGTH),
            input(Source::Piece(PICTURES), view("names")),
        ],
        outputs: Outputs::Files(&[("scenes/scenes", "txt")]),
        kind: Kind::Derived(Cost::Cheap),
        sides: &[],
        committed: false,
        about: "each scene's span in the song and its picture",
    },
    Piece {
        id: SCENE_LAYERS,
        format: Format::of(cache::SCENE_PARTS),
        maker: Maker {
            name: "scenes",
            version: 1,
            params: layer_params,
        },
        inputs: &[
            input(Source::Piece(PICTURES), view("picture-hashes")),
            model("depth"),
            model("matte"),
            model("faces"),
        ],
        outputs: Outputs::Set {
            dir: "scenes",
            ext: "parts",
        },
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        committed: false,
        about: "each picture taken apart: depth, layers, heads",
    },
    Piece {
        id: SHINE,
        format: Format::of(cache::SHINE),
        maker: Maker {
            name: "shine",
            version: crate::core::shine::reference::VERSION,
            params: no_params,
        },
        inputs: &[
            input(Source::Piece(WORD_TIMING), view("sung-words")),
            input(Source::Piece(WAVEFORMS), view("melody")),
            optional(Source::Piece(STEMS), view("vocal-bytes")),
        ],
        outputs: Outputs::Files(&[("shine", "txt")]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        committed: false,
        about: "the original singer's phrases, the shine's yardstick",
    },
    Piece {
        id: LOUDNESS,
        format: Format::of(cache::LOUDNESS),
        maker: Maker {
            name: "loudness",
            version: 1,
            params: no_params,
        },
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), STEMS_BYTES),
            input(Source::Setting("karaoke-voice-db"), view("voice-db")),
        ],
        outputs: Outputs::Files(&[("loudness", "txt")]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        committed: false,
        about: "the loudness as the karaoke plays it",
    },
];
