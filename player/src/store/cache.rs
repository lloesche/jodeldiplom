//! What the player keeps on disk between runs, and the schema of each kind
//! of file.
//!
//! | Schema | Files |
//! |---|---|
//! | [`LAYOUT`] | where in the data folder each kind of file is kept (no file of its own: its samples list the layout) |
//! | [`SONG_INDEX`] | the songs known, each by its path and its file's quick fingerprint, and its key (`songs/index.txt`) |
//! | [`ANALYSIS`] | a track's beats, bars and tempo (`<song>/beats.txt`) |
//! | [`WAVEFORM`] | its waveforms (`<song>/beats.wave`, binary: `JDLW` and the version byte) |
//! | [`LYRICS_TEXT`] | its lyrics as found (`<song>/lyrics.lrc`) |
//! | [`LYRICS_NONE`] | that none were found, and when (`<song>/lyrics.none`) |
//! | [`LYRICS_TIMED`] | its lyrics timed word by word (`<song>/lyrics.timed.lrc`) |
//! | [`LYRIC_EDITS`] | its lyrics confirmed by hand, saved or audited (`<song>/lyric-edits.txt`) |
//! | [`LYRICS_EDITED`] | its lyrics as edited, timed word by word (`<song>/lyrics.edited.lrc`) |
//! | [`VOICE_EVIDENCE`] | the evidence of its voice its words are timed on (`<song>/voice-evidence.<hash>.bin`, binary: `voice evidence 1`) |
//! | [`VOCAL_TRACKS`] | its vocal tracks for the editor's inspector (`<song>/vocal-tracks.<hash>.bin`: a line of JSON, then the spectrogram) |
//! | [`ALIGNMENT_TAKE`] | another aligner's timing of its lyrics, to compare (`<song>/alignments/v<version>.lrc`, Enhanced LRC) |
//! | [`GRID`] | a song's beat grid fixed by hand (`<song>/grid.txt`) |
//! | [`SCORES`] | the best scores sung, a song each by its key (`scores.txt`) |
//! | [`SHINE`] | the original singer's phrases measured, the shine's yardstick (`<song>/shine.txt`) |
//! | [`LOUDNESS`] | a song's loudness as the karaoke plays it (`<song>/loudness.txt`) |
//! | [`STEM_OUTLINES`] | a song's stems' rough outlines for the queue (`<song>/stems.outlines.txt`) |
//! | [`DELAYS`] | the singer's delays, an output and a microphone each (`delays.txt`, beside the settings) |
//! | [`PATCH`] | an instrument kept on the Synth tab, its layers (`instruments/<instrument>.txt`) |
//! | [`STORY_PLAN`] | a song's story planned for the karaoke (`<song>/story.<hash>.txt`, its manifest `<song>/pieces/story-plan.txt`) |
//! | [`STORY_SCENES`] | a song's story scenes: what made them, each one's span and picture (`<song>/scenes/scenes.txt`, beside the pictures) |
//! | [`SCENE_PARTS`] | what is derived from a story scene's picture for the backdrop (`<song>/scenes/<picture>.parts`, binary: `JDLS` and the version byte) |
//! | [`SCENE_SPLATS`] | a story scene's picture as 3D Gaussians (SHARP's `<song>/scenes/<picture>.sharp`, InfiniSplat's `<song>/scenes/<picture>.infinisplat`; binary: `JDLG` and the version byte) |
//! | [`SCENE_LIMITS`] | how far karaoke's camera may move in a story scene's Gaussians, a maker's each (`<song>/scenes/<picture>.sharp-limits`, `<song>/scenes/<picture>.infinisplat-limits`) |
//!
//! `<song>` is the song's folder, `songs/ab/cd/abcd…` in the data folder,
//! named by the hash of the file's bytes ([`crate::store::song`]).
//!
//! A text file starts with a header naming its schema and the version of
//! it the file was written in, and the player that wrote it (for the
//! record only: [`Schema::header`]). A cache file without a header is not
//! read: it is as if there were none, and is made again. One of the user's
//! own ([`Schema::user_data`]) was written before there were headers, in
//! version 1.
//!
//! The contract:
//!
//! - **Read only in the version written.** A cache file is read only when
//!   its schema version is the one this player writes; any other is left
//!   alone and made again. The player's own version plays no part. The one
//!   exception is deliberate, per schema: [`Schema::reads_as_is_from`] names an
//!   older version still read as it is, where the newer one only added
//!   what the older files read well without ([`LYRICS_TEXT`] 3 and
//!   [`LYRICS_TIMED`] 5, written before the stanza breaks).
//! - **A change, a new version.** A change to what a schema's files hold,
//!   or how, raises its version here. The tests in `tests/schemas.rs` pin
//!   the files each version writes, byte for byte, and fail on a change
//!   until the version is raised and a sample of the new version added.
//! - **The same version, the same files.** While a schema's version stays,
//!   every player reads the files of it that any player wrote.
//! - **The user's work is kept.** Grids fixed by hand, the best scores
//!   sung, the delays measured, the lyrics edited and the patches kept are
//!   not a cache ([`Schema::user_data`]): a new version of [`GRID`],
//!   [`SCORES`], [`DELAYS`], [`LYRIC_EDITS`] or [`PATCH`] still reads every
//!   older one, a file without a header (from before there were headers)
//!   as version 1: each reader migrates through [`Schema::open`], which
//!   gives the version a file was written in. Where an older one named a
//!   song by its path (the scores' versions 1 and 2, the grids' version
//!   1), the start-up take-over reads it and keys it by the song's hash
//!   ([`crate::store::rekey`]).
//!
//! What a file says may also depend on how it was made: an analysis on
//! [`jodel_rhythm::VERSION`] and its recipe (in the file, compared when it
//! is read), timed lyrics on their aligner (named in the file, and a
//! timing by another than the one the player times with now is timed
//! again: `crate::work::lyrics::WordTimer::maker`), a story's plan on its
//! language model, its prompts and its inputs' views (in its manifest:
//! [`crate::store::pieces`], checked when it is read), a song's
//! scenes' parts on theirs (`crate::work::scenes::VERSION`, in the file,
//! compared when it is read, and each picture's hash), a scene's limits on
//! their measure's (`crate::work::scenes::limits::MEASURE`) and on what made
//! its Gaussians, both in the file and compared when it is read. That is apart from
//! the schema: a
//! better aligner raises its own version (`jodel_lyrics::VERSION`,
//! `jodel_lyrics::speech::maker`), not the schema's.

/// A kind of file kept on disk, and the version of its layout. Made with
/// [`Schema::cache`] or [`Schema::user`], which read only the version they
/// write; [`Schema::reads_as_is_from`] is the exception, named where it is
/// made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schema {
    /// Its name.
    pub name: &'static str,
    /// The version this player writes (and reads).
    pub version: u32,
    /// The oldest version a file of it is still read in by [`Schema::body`],
    /// as it is ([`Schema::reads`]): [`Schema::version`] unless the schema
    /// names an older one ([`Schema::reads_as_is_from`]). Private, so no
    /// schema is made without it.
    reads_from: u32,
    /// The user's own work, not a cache: a file of it without a header
    /// was written before there were headers, and is read as version 1
    /// (a cache's is not read: it is made again). Its older versions are
    /// read and taken over by its own reader, through [`Schema::open`]
    /// (which gives the version a file was written in), not
    /// [`Schema::body`].
    pub user_data: bool,
}

/// Where each kind of file is kept in the data folder. Version 1 kept a
/// folder a kind (`analyses`, `stems`, `lyrics`, `lyric-edits`,
/// `loudness`, `shine`, `stories`, `scenes`, `scene-parts`), each file
/// named by a hash of the song's path, size and time; version 2 keeps a
/// folder a song, named by the hash of its bytes
/// ([`crate::store::song`]). A version 1 folder is taken to version 2 once,
/// at the start ([`crate::store::rekey`]). Version 3 adds each song's
/// `info.txt` (its tags, for a person browsing: nothing to take over).
/// Version 4 adds each song's `grid.txt`, its beat grid fixed by hand,
/// kept beside the settings before (`grids/`, taken over at the start).
/// Version 5 adds the user's themes (`themes/<theme>/`, their instruments
/// in `instruments/`: [`crate::themes`]), the Synth tab's patches kept in
/// `patches/<theme>-<atom>.txt` before (taken over at the start).
/// Version 6 adds the user's sounds (`sounds/<sound>.txt` and
/// `.layers`) and their themes' mappings to them
/// (`themes/<theme>/sounds.toml`), the themes' instruments kept before (taken in at the
/// start: [`crate::themes::migrate`]).
/// Version 7 keeps them as instruments (`instruments/<instrument>.txt`, and
/// `.layers` then: [`crate::instruments`]) and the themes' mappings as swaps
/// (`themes/<theme>/swaps.toml`), adds the user's jingles
/// (`jingles/<jingle>.toml`: [`crate::jingle`]) and the themes' events
/// (`themes/<theme>/events.toml`), the themes' moments kept before
/// (`themes/<theme>/moments/`) taken in as jingles (all at the start:
/// [`crate::themes::migrate`]). A jingle's file has no version of its own:
/// its format is version 7's; the next change to it needs a schema of its
/// own (a `JINGLE` beside [`PATCH`]), its old files read or taken over.
/// Version 8 adds each song's `stems.outlines.txt` ([`STEM_OUTLINES`]).
/// Version 9 adds each song's pieces' manifests (`pieces/<piece>.txt`:
/// [`crate::store::pieces`]) and keeps the story's plan under its hash
/// (`story.<hash>.txt`); a `story.txt` that still stands is taken over
/// when it is next read (`crate::work::story::kept`).
/// Version 10 keeps every piece of a song under its hash
/// (`<stem>.<hash>.<ext>`: the stems, the analysis, the waveforms, the
/// stems' outlines, the lyrics found and timed, the scenes' spans, the
/// yardstick, the loudness), each named by its manifest; the files kept
/// under the old names are read until each piece's worker takes them over.
/// A data mover's plan (`crate::store::rekey`) written under 9 is read as
/// it is: its text did not change. The instruments' `.layers` files were
/// dropped from 10 in place (an instrument's layers are in its `.txt`
/// now): nothing moves, the files are no longer read.
/// Version 11 adds each song's copies of its edits file set aside
/// (`lyric-edits.<aside>.txt`: a save that failed, the last Revert's, an
/// older player's file kept as it was), its other aligners' timings
/// (`alignments/v<version>.lrc`), its voice's evidence
/// (`voice-evidence.<hash>.bin`) and its vocal tracks
/// (`vocal-tracks.<hash>.bin`). Taken over by the lyrics' worker, where
/// they stand by the rule they were kept by, from a player of the 11
/// before manifests named them: the voice's evidence kept as
/// `alignment-evidence-v2.bin` (whole, of its song, by these models;
/// `crate::work::lyrics::evidence::adopt`), and the takes in
/// `alignments/` (but for copies of the song's own timing;
/// `crate::work::lyrics::versions::adopt`). Its vocal tracks kept before
/// are of evidence no manifest names: made again. `alignment-evidence-v1.bin`
/// and `lyric-versions.json` are never read (`--clean-cache` forgets the
/// former). A data mover's plan written under 9 or 10 is read as it is.
pub const LAYOUT: Schema = Schema::cache("layout", 11).reads_as_is_from(9);

/// The songs known ([`crate::store::song`]): a line a song, its key, its
/// file's quick fingerprint ([`crate::store::song::fingerprint`]) and its
/// path. Version 1 had the file's size and modification time in place of
/// the fingerprint (a library copied, every time new, was read again).
pub const SONG_INDEX: Schema = Schema::cache("song-index", 2);

/// A track's analysis: beats, bars, groupings, regions and candidates,
/// and its key. Version 1 had no key.
pub const ANALYSIS: Schema = Schema::cache("analysis", 2);

/// A track's waveforms (binary, versioned by its own byte).
pub const WAVEFORM: Schema = Schema::cache("waveform", jodel_rhythm::waveform::FORMAT as u32);

/// Lyrics as found: their words, a line each, the source in a
/// `[source:…]` tag, and when the source synced a line, a
/// `[#:synced START END]` line after it (the scaffold the aligner holds
/// the line near: `jodel_lyrics::scaffold`), a blank line before a stanza's
/// first line. Version 1 kept the times they came with as the lines' own;
/// version 2 kept no times at all; version 3 no stanzas, and is still read as
/// it is (its lines start none: [`Schema::reads_as_is_from`]).
/// Version 5 also preserves optional Enhanced LRC word hints.
pub const LYRICS_TEXT: Schema = Schema::cache("lyrics", 5).reads_as_is_from(3);

/// That no lyrics were found (or the track has no words), and when.
pub const LYRICS_NONE: Schema = Schema::cache("lyrics-none", 1);

/// Lyrics timed word by word by us: Enhanced LRC. Version 1 was held to
/// the line times the text came with; version 2 kept no letters' times
/// (`[#:letters ...]`); version 3's text was not checked against what is sung
/// (`jodel_lyrics::prepare::fitting`), version 4 kept no fit (`[fit:...]`),
/// and version 5 no stanzas (a blank line before a stanza's first line); it is
/// still read as it is, its lines starting none ([`Schema::reads_as_is_from`]).
/// Version 7 records raw intervals and omissions.
pub const LYRICS_TIMED: Schema = Schema::cache("lyrics-timed", 7).reads_as_is_from(5);

/// A song's lyrics confirmed by hand ([`crate::work::lyrics::edits`]):
/// version 4 is its record (saved or audited, the words as confirmed, what
/// was heard, the aligner's proposal apart:
/// [`crate::work::lyrics::edits::record`]). Versions 1 to 3 kept its text
/// and, word by word, the times set by hand, the pitches (from 2) and the
/// marks; 3 an audit as the player's lyrics in JSON. Each is read and taken
/// over.
pub const LYRIC_EDITS: Schema = Schema::user("lyric-edits", 4);

/// A song's lyrics as edited, timed word by word by us with the words set
/// by hand held (`crate::work::lyrics::edits`): the edits' stamp
/// (`jodel_lyrics::Lyrics::edits_stamp`), then Enhanced LRC as
/// [`LYRICS_TIMED`] has it.
/// Version 2 records the same optional timing evidence.
pub const LYRICS_EDITED: Schema = Schema::cache("lyrics-edited", 2).reads_as_is_from(1);

/// The evidence of a song's voice its words are timed on
/// ([`crate::work::lyrics::evidence`]): `voice evidence 1`, whether it is
/// complete (a byte, 0 or 1), the transcript's token ids, then a capture's
/// bytes (`alignment capture 1`), its voice and all.
pub const VOICE_EVIDENCE: Schema = Schema::cache("voice-evidence", 1);

/// A song's vocal tracks for the editor's inspector
/// ([`crate::work::lyrics::tracks`]): their rows of marks as a line of
/// JSON, then the spectrogram's columns, 64 bytes each.
pub const VOCAL_TRACKS: Schema = Schema::cache("vocal-tracks", 1);

/// Another aligner's timing of a song's lyrics, to compare
/// ([`crate::work::lyrics::versions`]): Enhanced LRC as the lyrics crate
/// writes it, without a header (its manifest says its version).
pub const ALIGNMENT_TAKE: Schema = Schema::cache("alignment-take", 1);

/// A song's beat grid fixed by hand ([`crate::store::grids`]): its beats and
/// downbeats. Version 1 was kept beside the settings, named by its track's
/// path and size, with a format line and the two on a key line in front
/// (read past in the song's folder).
pub const GRID: Schema = Schema::user("grid", 2);

/// The best scores sung ([`crate::store::scores`]), a song each by its key.
/// Version 1 kept one a level (there were three); versions 1 and 2 named
/// the song by its path (taken over at the start, hashed through the songs:
/// [`crate::store::rekey`]).
pub const SCORES: Schema = Schema::user("scores", 3);

/// The original singer's phrases as the shine holds a singer to them
/// ([`crate::work::shine`]): what they were measured for (a hash of the
/// words as timed and the melody, compared when read), then the phrases;
/// what they hold is versioned apart, by
/// [`crate::core::shine::reference::VERSION`] in the file. Version 1 had no
/// line of what they were measured for (the file's name said it).
pub const SHINE: Schema = Schema::cache("shine", 2);

/// A song's loudness as the karaoke plays it ([`crate::work::loudness`]): its
/// integrated loudness, what it was measured from (the stems and the
/// voice's level, or the file), and its short-term loudness over time.
/// Version 1 had no short-term loudness (measured again).
pub const LOUDNESS: Schema = Schema::cache("loudness", 2);

/// A song's stems' rough outlines for the queue's stems icon
/// ([`crate::work::outlines`]): what made them (their version and the
/// stems file's size), then a line a stem, its levels in hex.
pub const STEM_OUTLINES: Schema = Schema::cache("stem-outlines", 1);

/// The singer's delays measured and nudged ([`crate::store::delays`]).
pub const DELAYS: Schema = Schema::user("delays", 2);

/// An instrument as kept on the Synth tab, in the user's instruments
/// ([`crate::instruments`]): a section a layer, a plain one's too, each its
/// `layer <label>` line, its sound's `id`, a copy's `from` (and `own`),
/// then its patch (its engine, then each parameter that applies by its
/// name). Version 1 (`patches/<theme>-<atom>.txt`, before there were
/// themes' folders) named its theme and atom first; version 2 held one
/// patch alone; version 3 wrote a plain one's patch alone, else a section
/// a layer without ids (read with ids worked out from the names:
/// [`crate::instruments::SoundId::stable`]).
pub const PATCH: Schema = Schema::user("patch", 4);

/// A song's story planned for the karaoke ([`crate::work::story::kept`]):
/// the sung lines it was made from, then the plan as JSON (each scene's
/// first line and prompt; its span is the song's), or why the song has
/// none; what made it is in its manifest. Version 9 had what made it and
/// a hash of what it was asked in place of the lines (taken over where it
/// stands). Versions 1 to 8 kept the plans of
/// the planner before the two steps: a reading of the song, its cast and
/// their looks, each scene's span, focal element, motifs, shot and cast,
/// and (from version 2) a line for a context short of room.
pub const STORY_PLAN: Schema = Schema::cache("story-plan", 10);

/// A song's story scenes as the story's drawing step leaves them: what
/// made them (a hash of what they hold), then a line a scene, its span and
/// its picture. Version 1 had neither; version 2 the song's look over them
/// (described again: nothing drawn again).
pub const STORY_SCENES: Schema = Schema::cache("story-scenes", 3);

/// What is derived from a story scene's picture: what made it, the
/// picture's hash, its heads and palette, then its nearness as a PNG
/// (binary, versioned by its own byte). Version 1 had a split line too
/// and, for a picture in layers, its layers' shares and plate after the
/// nearness; it is still read as it is, those not read
/// ([`Schema::reads_as_is_from`]: the scenes are not taken apart again).
pub const SCENE_PARTS: Schema = Schema::cache("scene-parts", 2).reads_as_is_from(1);

/// A story scene's picture as 3D Gaussians: what made them, the picture's
/// hash, the camera and the grid they were made on, then the Gaussians'
/// fields (binary, versioned by its own byte; `work::scenes::splats`).
/// Version 1 had no grid; its files are not read.
pub const SCENE_SPLATS: Schema = Schema::cache("scene-splats", 2);

/// How far the camera may move in a story scene's Gaussians, each way of
/// each of its moves, as the quality's measure found it
/// (`work::scenes::limits`): what measured them, what made the Gaussians,
/// the picture's hash, then the least and most of each move, the move in
/// they were measured at, the bad share at rest and moved in so. Version 1
/// had neither the move in nor the bad share there (and an older measure's
/// limits: its files are not read, the limits measured again).
pub const SCENE_LIMITS: Schema = Schema::cache("scene-limits", 2);

/// A song's moods over time as CLAP2-S hears them ([`crate::work::moods`]):
/// the mark of the words' table they were scored by, the words and axes,
/// then a window a line (its start, length, axis values and each word's
/// cosine) with its embedding on the next, f16s in hex.
pub const MOODS: Schema = Schema::cache("moods", 1);

/// Every schema.
pub const ALL: [Schema; 25] = [
    LAYOUT,
    SONG_INDEX,
    ANALYSIS,
    WAVEFORM,
    LYRICS_TEXT,
    LYRICS_NONE,
    LYRICS_TIMED,
    LYRIC_EDITS,
    LYRICS_EDITED,
    VOICE_EVIDENCE,
    VOCAL_TRACKS,
    ALIGNMENT_TAKE,
    GRID,
    SCORES,
    SHINE,
    LOUDNESS,
    STEM_OUTLINES,
    DELAYS,
    PATCH,
    STORY_PLAN,
    STORY_SCENES,
    SCENE_PARTS,
    SCENE_SPLATS,
    SCENE_LIMITS,
    MOODS,
];

/// The first word of a header.
const MARK: &str = "jodeldiplom-cache";

/// The player that writes the files.
pub const PLAYER: &str = concat!("jodeldiplom ", env!("CARGO_PKG_VERSION"));

impl Schema {
    /// A cache's schema, `name`, in `version`: a file of another version
    /// is made again.
    pub const fn cache(name: &'static str, version: u32) -> Schema {
        Schema {
            name,
            version,
            reads_from: version,
            user_data: false,
        }
    }

    /// The schema of the user's own work, `name`, in `version`: its older
    /// versions are read and taken over by its reader (through
    /// [`Schema::open`]).
    pub const fn user(name: &'static str, version: u32) -> Schema {
        Schema {
            user_data: true,
            ..Schema::cache(name, version)
        }
    }

    /// This schema reading its files from version `older` on as they are:
    /// for a new version that only added what the older files read well
    /// without (the lyrics' stanza breaks: the whole library is not
    /// fetched and timed again for them). Pinned with its version in this
    /// module's tests, so a bump has to decide on it again.
    pub const fn reads_as_is_from(self, older: u32) -> Schema {
        assert!(older < self.version);
        Schema {
            reads_from: older,
            ..self
        }
    }

    /// The header of a file of this schema: `jodeldiplom-cache analysis 1
    /// by jodeldiplom 0.1.0`.
    pub fn header(&self) -> String {
        format!("{MARK} {} {} by {PLAYER}", self.name, self.version)
    }

    /// `body` with the header in front.
    pub fn wrap(&self, body: &str) -> String {
        format!("{}\n{body}", self.header())
    }

    /// The version of this schema a file's `text` was written in, and the
    /// rest of it; `None` for a file of another schema. A file without a
    /// header is version 1 of the user's own work, and not read as a cache
    /// ([`Schema::user_data`]).
    pub fn open<'a>(&self, text: &'a str) -> Option<(u32, &'a str)> {
        let Some(after) = text.strip_prefix(MARK) else {
            return self.user_data.then_some((1, text));
        };
        let (first, rest) = after.split_once('\n').unwrap_or((after, ""));
        let mut words = first.split_whitespace();
        if words.next()? != self.name {
            return None;
        }
        let version = words.next()?.parse().ok()?;
        Some((version, rest))
    }

    /// The rest of a file's `text` after its header, when it was written in
    /// a version of the schema this player reads: its own, or one back to
    /// [`Schema::reads_as_is_from`].
    pub fn body<'a>(&self, text: &'a str) -> Option<&'a str> {
        let (version, rest) = self.open(text)?;
        self.reads(version).then_some(rest)
    }

    /// Whether a file written in `version` is read: from
    /// the oldest version it reads ([`Schema::reads_as_is_from`]) to this
    /// player's own.
    pub fn reads(&self, version: u32) -> bool {
        (self.reads_from..=self.version).contains(&version)
    }
}

/// A binary cache file of `schema` (the story scenes' parts): `magic`, the
/// schema's version byte, then each of `parts` after its length (four
/// bytes, little-endian).
pub fn frame(magic: &[u8; 4], schema: &Schema, parts: &[&[u8]]) -> Vec<u8> {
    let mut out = magic.to_vec();
    out.push(schema.version as u8);
    for part in parts {
        out.extend((part.len() as u32).to_le_bytes());
        out.extend(*part);
    }
    out
}

/// The length of a [`frame`]d file's first part, from its first 9 bytes,
/// when it is of `magic` and `schema`'s version.
pub fn first_len(head: &[u8], magic: &[u8; 4], schema: &Schema) -> Option<usize> {
    (head.len() >= 9 && &head[..4] == magic && schema.reads(u32::from(head[4])))
        .then(|| u32::from_le_bytes([head[5], head[6], head[7], head[8]]) as usize)
}

/// The parts of a [`frame`]d file of `magic` and `schema`'s version, when
/// it is whole.
pub fn unframe<'a>(bytes: &'a [u8], magic: &[u8; 4], schema: &Schema) -> Option<Vec<&'a [u8]>> {
    first_len(bytes, magic, schema)?;
    let mut parts = Vec::new();
    let mut at = 5;
    while at < bytes.len() {
        let len = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
        parts.push(bytes.get(at + 4..at + 4 + len)?);
        at += 4 + len;
    }
    Some(parts)
}

/// FNV-1a, 64 bits, of `text`: what the caches name things by ([`name`]).
pub fn hash(text: &str) -> u64 {
    jodel_dsp::fnv1a(text.as_bytes())
}

/// What `text` is named by in a cache: its [`hash`] in 16 hex figures
/// ([`name_of`]).
pub fn name(text: &str) -> String {
    name_of(hash(text))
}

/// What the hash `hash` names in a cache: 16 hex figures.
pub fn name_of(hash: u64) -> String {
    format!("{hash:016x}")
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_names_the_schema_its_version_and_the_player() {
        // A schema's first version, as the analysis's was.
        let first = Schema::cache("analysis", 1);
        let text = first.wrap("body\n");
        assert!(text.starts_with("jodeldiplom-cache analysis 1 by jodeldiplom "));
        assert_eq!(first.body(&text), Some("body\n"));
        // Another schema's, another version's: not read.
        assert_eq!(GRID.body(&text), None);
        let later = Schema::cache("analysis", 2);
        assert_eq!(later.body(&text), None);
        assert_eq!(later.open(&text), Some((1, "body\n")));
        // No header: a cache's is not read; the user's own is version 1,
        // as written before there were headers.
        assert_eq!(first.open("jodel-rhythm 9\n"), None);
        assert_eq!(first.body("jodel-rhythm 9\n"), None);
        assert_eq!(GRID.open("jodel-grid 1\n"), Some((1, "jodel-grid 1\n")));
        let users: Vec<&str> = ALL.iter().filter(|s| s.user_data).map(|s| s.name).collect();
        assert_eq!(users, ["lyric-edits", "grid", "scores", "delays", "patch"]);
        // Another player wrote it: read all the same.
        let other = "jodeldiplom-cache analysis 1 by jodeldiplom 9.9.9\nbody\n";
        assert_eq!(first.body(other), Some("body\n"));
    }

    /// Every schema reads its own version; only the lyrics' read an older
    /// one too (from before the stanza breaks), the layout's and the scenes'
    /// parts', and only back to it. Each
    /// exception is pinned with the version it was made for: a bump fails
    /// here until it is decided on again.
    #[test]
    fn older_versions_are_read_only_where_named() {
        for s in ALL {
            assert!(s.reads(s.version) && s.reads_from <= s.version, "{s:?}");
            // Versions start at 1: one under the oldest read is never read.
            assert!(s.reads_from > 0, "{s:?}");
            assert!(!s.reads(s.reads_from - 1), "{s:?}");
            assert!(!s.reads(s.version + 1), "{s:?}");
        }
        let older: Vec<(&str, u32, u32)> = ALL
            .iter()
            .filter(|s| s.reads_from < s.version)
            .map(|s| (s.name, s.reads_from, s.version))
            .collect();
        // The layout: a mover's plan written under 9 reads as it is.
        assert_eq!(
            older,
            [
                ("layout", 9, 11),
                ("lyrics", 3, 5),
                ("lyrics-timed", 5, 7),
                ("lyrics-edited", 1, 2),
                ("scene-parts", 1, 2)
            ]
        );
        let old = "jodeldiplom-cache lyrics 3 by jodeldiplom 0.1.0\nOne\n";
        assert_eq!(LYRICS_TEXT.body(old), Some("One\n"));
        let older = "jodeldiplom-cache lyrics 2 by jodeldiplom 0.1.0\nOne\n";
        assert_eq!(LYRICS_TEXT.body(older), None);
    }

    #[test]
    fn the_schemas_have_names_of_their_own() {
        let mut names: Vec<&str> = ALL.iter().map(|s| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ALL.len());
    }
}
