//! Every piece of a song, upstream first: the one place that says what each
//! is made from, what it is kept in (and was kept in before manifests:
//! [`Piece::before`]), and so what `--clean-cache` forgets
//! ([`crate::store::song::is_cache`]).

use super::views::{
    AUDIO_KEY, EVIDENCE_BYTES, FIRST_LINES, LENGTH, LINE_STARTS, MELODY, NAMES, PICTURE_HASHES,
    PROMPTS, RHYTHM_RECIPE, SEED_KEY, SPLAT_HASHES, STEMS_BYTES, STEM_LEVELS, SUNG_LINES,
    SUNG_WORDS, TEXT_SCAFFOLD, TITLE_ARTIST, TRACK_QUERY, VOCAL_BYTES, VOICE_DB, WEIGHTS,
};
use super::{
    no_params, Cost, Domain, Format, Input, Kind, Maker, Output, Outputs, Piece, PieceId, Source,
    View,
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
/// The evidence of the song's voice its words are timed on
/// ([`crate::work::lyrics::evidence`]), of no words.
pub const VOICE_EVIDENCE: PieceId = PieceId("voice-evidence");
/// The voice's evidence's file.
pub const EVIDENCE_FILE: Output = Output::file("voice-evidence", "bin");
/// The vocal tracks the editor's inspector shows, made from the voice's
/// evidence ([`crate::work::lyrics::tracks`]).
pub const VOCAL_TRACKS: PieceId = PieceId("vocal-tracks");
/// The vocal tracks' file.
pub const TRACKS_FILE: Output = Output::file("vocal-tracks", "bin");
/// Our word timing of them.
pub const WORD_TIMING: PieceId = PieceId("word-timing");
/// Other aligners' timings of the text found, to compare
/// ([`crate::work::lyrics::versions`]).
pub const ALIGNMENT_TAKES: PieceId = PieceId("alignment-takes");
/// Our word timing of the song's edits by hand: a piece of its own, so
/// that timing the edits never lets the timing of the text found go.
pub const EDITED_TIMING: PieceId = PieceId("edited-timing");
/// The story's plan.
pub const STORY_PLAN: PieceId = PieceId("story-plan");
/// The story's pictures.
pub const PICTURES: PieceId = PieceId("pictures");
/// The story's scenes' spans.
pub const SCENE_SPANS: PieceId = PieceId("scene-spans");
/// The pictures taken apart for the backdrop.
pub const SCENE_LAYERS: PieceId = PieceId("scene-layers");
/// The pictures as SHARP's 3D Gaussians.
pub const SCENE_SHARP: PieceId = PieceId("scene-sharp");
/// The pictures as InfiniSplat's 3D Gaussians.
pub const SCENE_INFINISPLAT: PieceId = PieceId("scene-infinisplat");
/// The pre-rendered scene splat preview thumbnail for queue tooltips.
pub const SCENE_PREVIEW: PieceId = PieceId("scene-preview");
/// The original singer's phrases.
pub const SHINE: PieceId = PieceId("shine");
/// The loudness as the karaoke plays it.
pub const LOUDNESS: PieceId = PieceId("loudness");
/// The moods over time, as CLAP2-S hears them.
pub const MOODS: PieceId = PieceId("moods");

/// The piece `id` of the registry.
pub fn piece(id: PieceId) -> &'static Piece {
    super::find(&PIECES, id).unwrap_or_else(|| panic!("{} is a piece", id.0))
}

/// The stems' file.
pub const STEMS_FILE: Output = Output::file("stems", "bin");
/// The beat analysis's file.
pub const BEATS_FILE: Output = Output::file("beats", "txt");
/// The waveforms' file.
pub const WAVE_FILE: Output = Output::file("beats", "wave");
/// The original singer's phrases' file.
pub const SHINE_FILE: Output = Output::file("shine", "txt");
/// The loudness's file.
pub const LOUDNESS_FILE: Output = Output::file("loudness", "txt");
/// The moods' file.
pub const MOODS_FILE: Output = Output::file("moods", "txt");
/// The stems' outlines' file.
pub const OUTLINES_FILE: Output = Output::file("stems.outlines", "txt");
/// The word timing of a text found.
pub const TIMED: Output = Output::file("lyrics.timed", "lrc");
/// The word timing of the song's edits by hand.
pub const EDITED: Output = Output::file("lyrics.edited", "lrc");
/// The pre-rendered scene splat preview thumbnail.
pub const PREVIEW_FILE: Output = Output::file("preview", "png");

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

/// SHARP and the way pictures become its Gaussians.
fn sharp_params() -> Vec<u8> {
    crate::work::scenes::camera::SHARP
        .version
        .as_bytes()
        .to_vec()
}

/// InfiniSplat and the way pictures become its Gaussians.
fn infinisplat_params() -> Vec<u8> {
    crate::work::scenes::camera::INFINISPLAT
        .version
        .as_bytes()
        .to_vec()
}

/// The moods' windows.
fn moods_params() -> Vec<u8> {
    crate::work::moods::params().into_bytes()
}

/// The speech model times are made with.
fn speech_params() -> Vec<u8> {
    let m = jodel_lyrics::speech::maker();
    format!("{} {}", m.name, m.version).into_bytes()
}

/// The speech model and the recogniser the voice's evidence is made by.
fn evidence_params() -> Vec<u8> {
    let (speech, heard) = (
        jodel_lyrics::speech::maker(),
        crate::work::lyrics::timer::asr_maker(),
    );
    format!("{} {}", speech.to_text(), heard.to_text()).into_bytes()
}

/// Every piece, upstream first.
pub static PIECES: [Piece; 20] = [
    Piece {
        id: STEMS,
        domain: Domain::Rhythm,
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
        outputs: Outputs::Files(&[STEMS_FILE]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &["stems.bin"],
        committed: true,
        about: "the four stems' audio",
    },
    Piece {
        id: ANALYSIS,
        domain: Domain::Rhythm,
        format: Format::of(cache::ANALYSIS),
        maker: Maker {
            name: "jodel-rhythm",
            version: jodel_rhythm::VERSION,
            params: no_params,
        },
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), STEMS_BYTES),
            input(Source::Setting("rhythm-recipe"), RHYTHM_RECIPE),
        ],
        outputs: Outputs::Files(&[BEATS_FILE]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[crate::work::look_strengths::FILE],
        before: &["beats.txt"],
        committed: true,
        about: "beats, bars, tempo and key",
    },
    Piece {
        id: WAVEFORMS,
        domain: Domain::Rhythm,
        format: Format::of(cache::WAVEFORM),
        maker: Maker {
            name: "waveform",
            // 2: the melody's unsure frames a second listener hears too
            // made sure (`Melody::of_voice`).
            // 3: pitch weights f16 (`rhythm/models/pitch.bin`).
            version: 3,
            params: no_params,
        },
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), STEMS_BYTES),
        ],
        outputs: Outputs::Files(&[WAVE_FILE]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        before: &["beats.wave"],
        committed: true,
        about: "the mix's and the stems' lanes and the melody",
    },
    Piece {
        id: STEM_OUTLINES,
        domain: Domain::Rhythm,
        format: Format::of(cache::STEM_OUTLINES),
        maker: Maker {
            name: "stem-outlines",
            version: 1,
            params: no_params,
        },
        // From the stems themselves where the waveforms keep no levels.
        inputs: &[optional(Source::Piece(WAVEFORMS), STEM_LEVELS)],
        outputs: Outputs::Files(&[OUTLINES_FILE]),
        kind: Kind::Derived(Cost::Cheap),
        sides: &[],
        before: &["stems.outlines.txt"],
        committed: true,
        about: "the stems' rough outlines for the queue",
    },
    Piece {
        id: LYRICS_TEXT,
        domain: Domain::Lyrics,
        format: Format::of(cache::LYRICS_TEXT),
        maker: Maker {
            name: "lrclib",
            version: 2,
            params: no_params,
        },
        // What it was asked with, where known (a text heard, or swapped by
        // the fit, is kept without).
        inputs: &[optional(Source::Song, TRACK_QUERY)],
        outputs: Outputs::Files(&[Output::file("lyrics", "lrc")]),
        kind: Kind::Fetched,
        sides: &[],
        before: &["lyrics.lrc"],
        committed: true,
        about: "the lyrics' text as found (fetched, heard, or the fit's choice)",
    },
    Piece {
        id: VOICE_EVIDENCE,
        domain: Domain::Lyrics,
        format: Format::of(cache::VOICE_EVIDENCE),
        maker: Maker {
            name: "voice-evidence",
            version: 1,
            params: evidence_params,
        },
        // The voice: the kept vocal stem's where there is one, else
        // separated for it; kept in the file either way.
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), VOCAL_BYTES),
            model("separator"),
            model("speech"),
            model("recogniser"),
        ],
        outputs: Outputs::Files(&[EVIDENCE_FILE]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        // The first of them never read: only forgotten with the caches.
        before: &[
            "alignment-evidence-v1.bin",
            crate::work::lyrics::evidence::BEFORE,
        ],
        committed: true,
        about: "the voice's pitch, transcript, glimpses and emissions the words are timed on",
    },
    Piece {
        id: VOCAL_TRACKS,
        domain: Domain::Lyrics,
        format: Format::of(cache::VOCAL_TRACKS),
        maker: Maker {
            name: "vocal-tracks",
            version: 1,
            params: no_params,
        },
        inputs: &[input(Source::Piece(VOICE_EVIDENCE), EVIDENCE_BYTES)],
        outputs: Outputs::Files(&[TRACKS_FILE]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "the vocal spectrogram, letters, windows and transcript the inspector shows",
    },
    Piece {
        id: WORD_TIMING,
        domain: Domain::Lyrics,
        format: Format::of(cache::LYRICS_TIMED),
        maker: Maker {
            name: "jodel-lyrics",
            version: jodel_lyrics::VERSION,
            params: speech_params,
        },
        inputs: &[
            input(Source::Piece(LYRICS_TEXT), TEXT_SCAFFOLD),
            input(Source::Song, AUDIO_KEY),
            model("speech"),
            model("recogniser"),
        ],
        outputs: Outputs::Files(&[TIMED]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &["lyrics.timed.lrc"],
        committed: true,
        about: "every word's time of the text found, and the text as sung",
    },
    Piece {
        id: ALIGNMENT_TAKES,
        domain: Domain::Lyrics,
        format: Format::of(cache::ALIGNMENT_TAKE),
        maker: Maker {
            name: "alignment-takes",
            version: 1,
            params: no_params,
        },
        // As the word timing's: of the text found, each take by the aligner
        // its file names.
        inputs: &[
            input(Source::Piece(LYRICS_TEXT), TEXT_SCAFFOLD),
            input(Source::Song, AUDIO_KEY),
            model("speech"),
            model("recogniser"),
        ],
        outputs: Outputs::Set {
            dir: crate::store::song::ALIGNMENTS,
            ext: "lrc",
        },
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "other aligners' timings of the text found, to compare",
    },
    Piece {
        id: EDITED_TIMING,
        domain: Domain::Lyrics,
        format: Format::of(cache::LYRICS_EDITED),
        maker: Maker {
            name: "jodel-lyrics",
            version: jodel_lyrics::VERSION,
            params: speech_params,
        },
        // The edits, with the text found's line times laid on them; the
        // words set by hand held.
        inputs: &[
            input(
                Source::UserFile(crate::store::song::LYRIC_EDITS),
                TEXT_SCAFFOLD,
            ),
            input(Source::Song, AUDIO_KEY),
            model("speech"),
            model("recogniser"),
        ],
        outputs: Outputs::Files(&[EDITED]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &["lyrics.edited.lrc"],
        committed: true,
        about: "every word's time of the lyrics as edited by hand",
    },
    Piece {
        id: STORY_PLAN,
        domain: Domain::Story,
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
        outputs: Outputs::Files(&[Output::file("story", "txt")]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[
            "story.model.txt",
            "story.model-previous.txt",
            "story.model-unfinished.txt",
        ],
        before: &["story.txt"],
        committed: true,
        about: "the story's scenes: each one's first line and picture prompt",
    },
    Piece {
        id: PICTURES,
        domain: Domain::Story,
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
            input(Source::Piece(STORY_PLAN), PROMPTS),
            input(Source::Song, SEED_KEY),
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
        before: &[],
        committed: true,
        about: "a picture a scene, each from its prompt alone",
    },
    Piece {
        id: SCENE_SPANS,
        domain: Domain::Story,
        format: Format::of(cache::STORY_SCENES),
        maker: Maker {
            name: "spans",
            version: 1,
            params: no_params,
        },
        inputs: &[
            input(Source::Piece(STORY_PLAN), FIRST_LINES),
            // The lines as timed: of the text found, or of the edits. Both
            // read the lines as settled (one fingerprint); the edits' is
            // declared so that their timing made again says the spans are
            // set again (the registry's walk), as they are at run time.
            input(Source::Piece(WORD_TIMING), LINE_STARTS),
            optional(Source::Piece(EDITED_TIMING), LINE_STARTS),
            input(Source::Song, LENGTH),
            input(Source::Piece(PICTURES), NAMES),
        ],
        outputs: Outputs::Files(&[Output {
            dir: "scenes",
            stem: "scenes",
            ext: "txt",
        }]),
        kind: Kind::Derived(Cost::Cheap),
        sides: &[],
        before: &["scenes/scenes.txt"],
        committed: true,
        about: "each scene's span in the song and its picture",
    },
    Piece {
        id: SCENE_LAYERS,
        domain: Domain::Story,
        format: Format::of(cache::SCENE_PARTS),
        maker: Maker {
            name: "scenes",
            version: 1,
            params: layer_params,
        },
        inputs: &[
            input(Source::Piece(PICTURES), PICTURE_HASHES),
            model("depth"),
            model("faces"),
        ],
        outputs: Outputs::Set {
            dir: "scenes",
            ext: "parts",
        },
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "each picture's depth and heads",
    },
    Piece {
        id: SCENE_SHARP,
        domain: Domain::Story,
        format: Format::of(cache::SCENE_SPLATS),
        maker: Maker {
            name: "sharp",
            version: 1,
            params: sharp_params,
        },
        inputs: &[
            input(Source::Piece(PICTURES), PICTURE_HASHES),
            model("sharp"),
        ],
        outputs: Outputs::Set {
            dir: "scenes",
            ext: "sharp",
        },
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "each picture as SHARP's 3D Gaussians",
    },
    Piece {
        id: SCENE_INFINISPLAT,
        domain: Domain::Story,
        format: Format::of(cache::SCENE_SPLATS),
        maker: Maker {
            name: "infinisplat",
            version: 1,
            params: infinisplat_params,
        },
        inputs: &[
            input(Source::Piece(PICTURES), PICTURE_HASHES),
            model("infinisplat"),
        ],
        outputs: Outputs::Set {
            dir: "scenes",
            ext: "infinisplat",
        },
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "each picture as InfiniSplat's 3D Gaussians",
    },
    Piece {
        id: SCENE_PREVIEW,
        domain: Domain::Story,
        format: Format {
            name: "scene-preview",
            version: 1,
        },
        maker: Maker {
            name: "preview",
            version: 1,
            params: no_params,
        },
        inputs: &[
            input(Source::Piece(PICTURES), PICTURE_HASHES),
            optional(Source::Piece(SCENE_SHARP), SPLAT_HASHES),
            optional(Source::Piece(SCENE_INFINISPLAT), SPLAT_HASHES),
        ],
        outputs: Outputs::Files(&[PREVIEW_FILE]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "the pre-rendered scene preview thumbnail for the queue",
    },
    Piece {
        id: SHINE,
        domain: Domain::Lyrics,
        format: Format::of(cache::SHINE),
        maker: Maker {
            name: "shine",
            version: crate::core::shine::reference::VERSION,
            params: no_params,
        },
        // Each where there is one: words timed elsewhere (an Enhanced LRC
        // file's) have no word timing of ours; what the yardstick was
        // measured for is also in its file.
        inputs: &[
            optional(Source::Piece(WORD_TIMING), SUNG_WORDS),
            optional(Source::Piece(EDITED_TIMING), SUNG_WORDS),
            optional(Source::Piece(WAVEFORMS), MELODY),
            optional(Source::Piece(STEMS), VOCAL_BYTES),
        ],
        outputs: Outputs::Files(&[SHINE_FILE]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        before: &["shine.txt"],
        committed: true,
        about: "the original singer's phrases, the shine's yardstick",
    },
    Piece {
        id: LOUDNESS,
        domain: Domain::Rhythm,
        format: Format::of(cache::LOUDNESS),
        maker: Maker {
            name: "loudness",
            version: 1,
            params: no_params,
        },
        inputs: &[
            input(Source::Song, AUDIO_KEY),
            optional(Source::Piece(STEMS), STEMS_BYTES),
            input(Source::Setting("karaoke-voice-db"), VOICE_DB),
        ],
        outputs: Outputs::Files(&[LOUDNESS_FILE]),
        kind: Kind::Derived(Cost::Cpu),
        sides: &[],
        before: &["loudness.txt"],
        committed: true,
        about: "the loudness as the karaoke plays it",
    },
    Piece {
        id: MOODS,
        domain: Domain::Story,
        format: Format::of(cache::MOODS),
        maker: Maker {
            name: "moods",
            version: crate::work::moods::VERSION,
            params: moods_params,
        },
        // The song's audio (its kept stems, where they are, sound the same:
        // the moods are not heard again for them).
        inputs: &[input(Source::Song, AUDIO_KEY), model("moods")],
        outputs: Outputs::Files(&[MOODS_FILE]),
        kind: Kind::Derived(Cost::Gpu),
        sides: &[],
        before: &[],
        committed: true,
        about: "the moods over time, as CLAP2-S hears them",
    },
];
