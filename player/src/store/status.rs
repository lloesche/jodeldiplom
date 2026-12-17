//! Disposable queue status hint cache (`songs/status-cache.bin`) and pure
//! in-memory global invalidation stamps ([`GlobalStamps`]).
//!
//! The cache is **display-only**: it lets opening a large queue render status
//! icons immediately from one compact self-checksummed binary file with zero
//! per-song disk I/O, while background verification still confirms every queued
//! song once per session using each domain's read-only readiness rules.
//!
//! - **Single writer:** only `App` writes `songs/status-cache.bin` via
//!   [`StatusCache::save`] (whole-file atomic write through
//!   [`crate::store::mover::current`]).
//! - **Automatic invalidation:** the file stores the random 128-bit
//!   `index_id` from `songs/index.txt`. Deleting `songs/index.txt` (including
//!   `--clean-cache` from an older binary) changes `index_id` on the next run
//!   and causes [`StatusCache::load`] to discard any stale cache cleanly.
//! - **Pure RAM stamps:** [`GlobalStamps::compute`] hashes only in-memory
//!   settings, piece versions/makers/params, and pinned model hashes — never
//!   file modification times or per-song files.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use xxhash_rust::xxh3::Xxh3;

use crate::core::{LyricsFacts, RhythmRecipe, StoryFact};
use crate::store::cache;
use crate::store::mover;
use crate::store::pieces::registry::{
    self, ANALYSIS, EDITED_TIMING, LOUDNESS, LYRICS_TEXT, PICTURES, SCENE_INFINISPLAT,
    SCENE_LAYERS, SCENE_SHARP, SCENE_SPANS, STEMS, STORY_PLAN, WAVEFORMS, WORD_TIMING,
};
use crate::store::pieces::{views, PieceId, Source};
use crate::store::song::{SongKey, STATUS_CACHE};

/// File header magic for `songs/status-cache.bin`.
const MAGIC: &[u8; 8] = b"JDLSTAT\0";

/// Binary schema version of `songs/status-cache.bin`.
pub const SCHEMA_VERSION: u32 = 2;

/// Fixed header length: 8-byte magic + 4-byte schema version + 16-byte xxh3-128 checksum.
const HEADER_LEN: usize = 8 + 4 + 16;

/// Upper bound on encoded string length inside a cached song entry (guards
/// against corrupt length prefixes on untrusted bytes).
const MAX_STRING_LEN: usize = 4096;

/// Upper bound on entry count accepted when decoding `songs/status-cache.bin`.
const MAX_ENTRIES: usize = 1_000_000;

/// Per-track invalidation stamps computed purely in RAM from global settings,
/// piece definitions, and pinned model hashes (`0` = uncached / inactive).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalStamps {
    /// Beat analysis, waveforms, loudness, stems, and stem outlines.
    pub rhythm: u64,
    /// Lyrics text, word timing, and aligner/model configuration.
    pub lyrics: u64,
    /// Story plan, pictures, scene spans/layers/splats/limits, and preview.
    pub story: u64,
    /// Precomputed shader look strengths for the active theme looks.
    pub looks: u64,
}

/// Pure in-memory global inputs used to compute [`GlobalStamps`].
///
/// Constructed without per-song disk I/O or file modification times.
#[derive(Clone, Debug)]
pub struct StampInputs<'a> {
    /// Effective rhythm recipe (`None` when BPM analysis is off or GPU
    /// availability is not yet known, leaving [`GlobalStamps::rhythm`] as `0`).
    pub rhythm_recipe: Option<&'a RhythmRecipe>,
    /// Configured aligner versions (`Config::karaoke_aligners`).
    pub karaoke_aligners: &'a [u32],
    /// Whether online LRCLIB lookup is enabled (`Config::karaoke_online`).
    pub karaoke_online: bool,
    /// Whether the speech alignment model (`MODEL_FILE`) is present.
    pub has_speech_model: bool,
    /// Whether the speech recogniser model (`ASR_FILE`) is present.
    pub has_asr_model: bool,
    /// Whether story mode is enabled (`Config::story_mode`).
    pub story_mode: bool,
    /// Content fingerprint of resolved theme looks
    /// (`crate::work::look_strengths::theme_looks_fingerprint`).
    pub theme_looks_fingerprint: Option<u64>,
}

impl GlobalStamps {
    /// Deterministically computes all five global stamps purely in RAM from
    /// `inputs` and the compiled [`registry::PIECES`] definitions.
    pub fn compute(inputs: &StampInputs<'_>) -> GlobalStamps {
        GlobalStamps {
            rhythm: compute_rhythm_stamp(inputs),
            lyrics: compute_lyrics_stamp(inputs),
            story: compute_story_stamp(inputs),
            looks: compute_looks_stamp(inputs),
        }
    }
}

/// Ensures a computed stamp is never `0` (reserved for "uncached / inactive").
fn nonzero(digest: u64) -> u64 {
    if digest == 0 {
        1
    } else {
        digest
    }
}

/// Feeds a length-prefixed byte slice into `h`.
fn feed_bytes(h: &mut Xxh3, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Feeds a length-prefixed UTF-8 string into `h`.
fn feed_str(h: &mut Xxh3, text: &str) {
    feed_bytes(h, text.as_bytes());
}

/// Feeds a piece's registry identity, format, maker (name, version, params
/// hash), declared inputs, and any pinned model weight hashes into `h`.
fn feed_piece(h: &mut Xxh3, id: PieceId) {
    let p = registry::piece(id);
    feed_str(h, p.id.0);
    feed_str(h, p.format.name);
    h.update(&p.format.version.to_le_bytes());
    feed_str(h, p.maker.name);
    h.update(&p.maker.version.to_le_bytes());
    h.update(&p.maker.params_hash().0.to_le_bytes());
    h.update(&(p.inputs.len() as u64).to_le_bytes());
    for input in p.inputs {
        feed_str(h, &input.from.label());
        feed_str(h, &input.view.label());
        h.update(&[u8::from(input.optional)]);
        if let Source::Model(model) = input.from {
            match views::weights(model) {
                Some(digest) => {
                    h.update(&[1]);
                    feed_str(h, &digest.to_string());
                }
                None => h.update(&[0]),
            }
        }
    }
}

fn compute_rhythm_stamp(inputs: &StampInputs<'_>) -> u64 {
    let Some(recipe) = inputs.rhythm_recipe else {
        return 0;
    };
    let mut h = Xxh3::new();
    feed_str(&mut h, "rhythm-v2");
    h.update(&[u8::from(recipe.stems)]);
    h.update(&(recipe.methods.len() as u64).to_le_bytes());
    for method in &recipe.methods {
        feed_str(&mut h, method.id());
    }
    h.update(
        &crate::work::loudness::default_voice_db()
            .to_bits()
            .to_le_bytes(),
    );
    for id in [STEMS, ANALYSIS, WAVEFORMS, LOUDNESS] {
        feed_piece(&mut h, id);
    }
    nonzero(h.digest())
}

fn compute_lyrics_stamp(inputs: &StampInputs<'_>) -> u64 {
    let mut h = Xxh3::new();
    feed_str(&mut h, "lyrics-v1");
    h.update(&[
        u8::from(inputs.karaoke_online),
        u8::from(inputs.has_speech_model),
        u8::from(inputs.has_asr_model),
    ]);
    let selected = crate::work::lyrics::aligners::selected(inputs.karaoke_aligners);
    let primary = selected[0].version();
    h.update(&primary.to_le_bytes());
    h.update(&cache::LYRICS_NONE.version.to_le_bytes());
    h.update(&cache::LYRIC_EDITS.version.to_le_bytes());
    for id in [LYRICS_TEXT, WORD_TIMING, EDITED_TIMING] {
        feed_piece(&mut h, id);
    }
    nonzero(h.digest())
}

fn compute_story_stamp(inputs: &StampInputs<'_>) -> u64 {
    let mut h = Xxh3::new();
    feed_str(&mut h, "story-v1");
    h.update(&[u8::from(inputs.story_mode)]);
    for id in [
        STORY_PLAN,
        PICTURES,
        SCENE_SPANS,
        SCENE_LAYERS,
        SCENE_SHARP,
        SCENE_INFINISPLAT,
    ] {
        feed_piece(&mut h, id);
    }
    h.update(&(crate::work::scenes::READS.len() as u64).to_le_bytes());
    for compat in crate::work::scenes::READS {
        feed_str(&mut h, compat);
    }
    feed_str(&mut h, cache::SCENE_LIMITS.name);
    h.update(&cache::SCENE_LIMITS.version.to_le_bytes());
    feed_str(&mut h, crate::work::scenes::limits::MEASURE);
    h.update(&crate::work::scenes::limits::DOLLY.to_bits().to_le_bytes());
    nonzero(h.digest())
}

fn compute_looks_stamp(inputs: &StampInputs<'_>) -> u64 {
    let mut h = Xxh3::new();
    feed_str(&mut h, "looks-v1");
    h.update(&jodel_looks::GUARD_VERSION.to_le_bytes());
    let (mw, mh) = crate::work::look_strengths::MEASURED;
    h.update(&(mw as u64).to_le_bytes());
    h.update(&(mh as u64).to_le_bytes());
    match inputs.theme_looks_fingerprint {
        Some(fp) => {
            h.update(&[1]);
            h.update(&fp.to_le_bytes());
        }
        None => h.update(&[0]),
    }
    nonzero(h.digest())
}

/// Cached per-song display hints and per-track validity stamps stored in
/// [`StatusCache`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CachedSong {
    /// Per-track global stamps that held when each domain was cached
    /// (`0` = uncached / not done).
    pub stamps: GlobalStamps,
    /// Unix timestamp (seconds) after which a cached `lyrics.none` entry
    /// expires (`None` for non-`lyrics.none` outcomes).
    pub lyrics_expires_at: Option<u64>,
    /// Filename stem used as fallback title when the song had no title tag
    /// (`None` when the song has a title tag or no story was cached).
    pub untagged_stem: Option<String>,
    /// Cached tempo (BPM) from beat analysis.
    pub bpm: Option<f64>,
    /// Cached Camelot key (e.g. `"8A"`) from beat analysis.
    pub camelot: Option<String>,
    /// Whether separated stems were kept.
    pub stems: bool,
    /// How lyrics were settled (`Timed`, `Untimed`, `Heard`, `Instrumental`,
    /// or `NotFound`; `Failed` is never persisted).
    pub lyrics_how: Option<LyricsFacts>,
    /// Whether lyrics were audited by hand.
    pub audited: bool,
    /// Canonical `SettledLyrics::print` fingerprint (`0` when no lyrics).
    pub lyrics_print: u64,
    /// How the song's story stands (`Made` or `NoStory`; `NotNow` is never
    /// persisted).
    pub story: Option<StoryFact>,
    /// Number of story scene pictures drawn.
    pub picture_count: u16,
    /// Whether all required 3D Gaussian splats and camera limits are prepared.
    pub gaussians_done: bool,
}

impl CachedSong {
    /// Whether this entry's rhythm facts match `global.rhythm`.
    pub fn rhythm_matches(&self, global: &GlobalStamps) -> bool {
        global.rhythm != 0 && self.stamps.rhythm == global.rhythm
    }

    /// Whether this entry's lyrics facts match `global.lyrics` and have not
    /// passed any `lyrics.none` expiration at `now_secs` (Unix seconds).
    pub fn lyrics_matches(&self, global: &GlobalStamps, now_secs: u64) -> bool {
        global.lyrics != 0
            && self.stamps.lyrics == global.lyrics
            && self.lyrics_expires_at.is_none_or(|exp| now_secs < exp)
    }

    /// Whether this entry's story facts match `global.story` and the file's
    /// current untagged stem (`None` when the song has a title tag).
    pub fn story_matches(&self, global: &GlobalStamps, untagged_stem: Option<&str>) -> bool {
        global.story != 0
            && self.stamps.story == global.story
            && self.untagged_stem.as_deref() == untagged_stem
    }

    /// Whether this entry's look-strength facts match `global.looks`.
    pub fn looks_matches(&self, global: &GlobalStamps) -> bool {
        global.looks != 0 && self.stamps.looks == global.looks
    }
}

/// The disposable queue status hint cache kept in `songs/status-cache.bin`.
#[derive(Clone, Debug, PartialEq)]
pub struct StatusCache {
    /// Random 128-bit identity mirrored from `songs/index.txt`.
    pub index_id: u128,
    /// Global stamps that were active when this cache was written.
    pub stamps: GlobalStamps,
    /// Per-song cached display hints, keyed by [`SongKey`].
    pub entries: HashMap<SongKey, CachedSong>,
}

impl StatusCache {
    /// An empty cache tagged with `index_id`.
    pub fn empty(index_id: u128) -> StatusCache {
        StatusCache {
            index_id,
            stamps: GlobalStamps::default(),
            entries: HashMap::new(),
        }
    }

    /// An empty cache tagged with `index_id` and `stamps`.
    pub fn new(index_id: u128, stamps: GlobalStamps) -> StatusCache {
        StatusCache {
            index_id,
            stamps,
            entries: HashMap::new(),
        }
    }

    /// Loads `songs/status-cache.bin` (through [`mover::read`]) and verifies
    /// its magic, [`SCHEMA_VERSION`], xxh3-128 self-checksum, and
    /// `expected_index_id`. Returns an empty cache on any missing file,
    /// corruption, schema mismatch, or `index_id` mismatch.
    pub fn load(songs_dir: &Path, expected_index_id: u128) -> StatusCache {
        let path = songs_dir.join(STATUS_CACHE);
        let Ok(bytes) = mover::read(&path) else {
            return StatusCache::empty(expected_index_id);
        };
        StatusCache::from_bytes(&bytes, expected_index_id)
            .unwrap_or_else(|| StatusCache::empty(expected_index_id))
    }

    /// Writes it as `songs/status-cache.bin` ([`StatusCache::write`]).
    pub fn save(&self, songs_dir: &Path) -> io::Result<()> {
        StatusCache::write(songs_dir, &self.to_bytes())
    }

    /// Writes `bytes` (a cache as [`StatusCache::to_bytes`] encodes it) as
    /// `songs/status-cache.bin`, whole and atomically via
    /// [`durable::write_atomic`] through [`mover::current`].
    pub fn write(songs_dir: &Path, bytes: &[u8]) -> io::Result<()> {
        let path = mover::current(&songs_dir.join(STATUS_CACHE));
        if let Some(dir) = path.parent() {
            durable::create_dir_all(dir)?;
        }
        durable::write_atomic(&path, bytes)
    }

    /// Encodes this cache into its self-checksummed binary representation.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(60 + self.entries.len() * 88);
        payload.extend_from_slice(&self.index_id.to_le_bytes());
        write_stamps(&mut payload, &self.stamps);

        let mut sorted: Vec<(SongKey, &CachedSong)> =
            self.entries.iter().map(|(&k, v)| (k, v)).collect();
        sorted.sort_unstable_by_key(|(k, _)| *k);

        let count = u32::try_from(sorted.len()).unwrap_or(u32::MAX);
        payload.extend_from_slice(&count.to_le_bytes());
        for (key, song) in sorted.into_iter().take(count as usize) {
            encode_entry(&mut payload, key, song);
        }

        let mut prefix = [0u8; 12];
        prefix[0..8].copy_from_slice(MAGIC);
        prefix[8..12].copy_from_slice(&SCHEMA_VERSION.to_le_bytes());
        let checksum = header_checksum(&prefix, &payload);

        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes a self-checksummed binary cache buffer, returning `None` on any
    /// magic/schema/checksum/framing error or `index_id` mismatch.
    pub fn from_bytes(bytes: &[u8], expected_index_id: u128) -> Option<StatusCache> {
        if bytes.len() < HEADER_LEN {
            return None;
        }
        if &bytes[0..8] != MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        if version != SCHEMA_VERSION {
            return None;
        }
        let stored_checksum = u128::from_le_bytes(bytes[12..28].try_into().ok()?);
        let payload = &bytes[HEADER_LEN..];
        let computed = header_checksum(&bytes[0..12], payload);
        if stored_checksum != computed {
            return None;
        }

        let mut cur = Cursor::new(payload);
        let index_id = cur.read_u128()?;
        if index_id != expected_index_id {
            return None;
        }
        let stamps = read_stamps(&mut cur)?;
        let count = cur.read_u32()? as usize;
        if count > MAX_ENTRIES {
            return None;
        }
        let mut entries = HashMap::with_capacity(count.min(4096));
        for _ in 0..count {
            let (key, song) = decode_entry(&mut cur)?;
            entries.insert(key, song);
        }
        if !cur.is_empty() {
            return None;
        }
        Some(StatusCache {
            index_id,
            stamps,
            entries,
        })
    }
}

/// Computes the xxh3-128 checksum covering the 12-byte header prefix and payload.
fn header_checksum(prefix: &[u8], payload: &[u8]) -> u128 {
    let mut h = Xxh3::new();
    h.update(prefix);
    h.update(payload);
    h.digest128()
}

fn write_stamps(out: &mut Vec<u8>, s: &GlobalStamps) {
    out.extend_from_slice(&s.rhythm.to_le_bytes());
    out.extend_from_slice(&s.lyrics.to_le_bytes());
    out.extend_from_slice(&s.story.to_le_bytes());
    out.extend_from_slice(&s.looks.to_le_bytes());
}

fn read_stamps(cur: &mut Cursor<'_>) -> Option<GlobalStamps> {
    Some(GlobalStamps {
        rhythm: cur.read_u64()?,
        lyrics: cur.read_u64()?,
        story: cur.read_u64()?,
        looks: cur.read_u64()?,
    })
}

fn encode_lyrics_how(how: Option<LyricsFacts>) -> u8 {
    match how {
        None | Some(LyricsFacts::Failed) => 0,
        Some(LyricsFacts::Timed) => 1,
        Some(LyricsFacts::Untimed) => 2,
        Some(LyricsFacts::Heard) => 3,
        Some(LyricsFacts::Instrumental) => 4,
        Some(LyricsFacts::NotFound) => 5,
    }
}

fn decode_lyrics_how(tag: u8) -> Option<Option<LyricsFacts>> {
    Some(match tag {
        0 => None,
        1 => Some(LyricsFacts::Timed),
        2 => Some(LyricsFacts::Untimed),
        3 => Some(LyricsFacts::Heard),
        4 => Some(LyricsFacts::Instrumental),
        5 => Some(LyricsFacts::NotFound),
        _ => return None,
    })
}

fn encode_story_fact(fact: Option<&StoryFact>) -> u8 {
    match fact {
        None | Some(StoryFact::NotNow(_)) => 0,
        Some(StoryFact::Made) => 1,
        Some(StoryFact::NoStory) => 2,
    }
}

fn decode_story_fact(tag: u8) -> Option<Option<StoryFact>> {
    Some(match tag {
        0 => None,
        1 => Some(StoryFact::Made),
        2 => Some(StoryFact::NoStory),
        _ => return None,
    })
}

/// `value` written: a byte saying whether it is there, then it.
fn write_opt<T>(out: &mut Vec<u8>, value: Option<T>, write: impl FnOnce(&mut Vec<u8>, T)) {
    out.push(u8::from(value.is_some()));
    if let Some(value) = value {
        write(out, value);
    }
}

/// `text` written: its length in two bytes (cut at [`MAX_STRING_LEN`], on a
/// character's boundary), then its bytes.
fn write_str(out: &mut Vec<u8>, text: &str) {
    let mut len = text.len().min(MAX_STRING_LEN);
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    out.extend_from_slice(&(len as u16).to_le_bytes());
    out.extend_from_slice(&text.as_bytes()[..len]);
}

fn encode_entry(out: &mut Vec<u8>, key: SongKey, song: &CachedSong) {
    out.extend_from_slice(&key.0.to_le_bytes());
    write_stamps(out, &song.stamps);
    out.extend_from_slice(&[
        u8::from(song.stems),
        u8::from(song.audited),
        u8::from(song.gaussians_done),
        encode_lyrics_how(song.lyrics_how),
        encode_story_fact(song.story.as_ref()),
    ]);
    out.extend_from_slice(&song.picture_count.to_le_bytes());
    out.extend_from_slice(&song.lyrics_print.to_le_bytes());
    let u64_le = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    write_opt(out, song.lyrics_expires_at, u64_le);
    write_opt(out, song.bpm.filter(|b| b.is_finite()), |out, b| {
        u64_le(out, b.to_bits());
    });
    write_opt(out, song.camelot.as_deref(), write_str);
    write_opt(out, song.untagged_stem.as_deref(), write_str);
}

fn decode_entry(cur: &mut Cursor<'_>) -> Option<(SongKey, CachedSong)> {
    let key = SongKey(cur.read_u128()?);
    let stamps = read_stamps(cur)?;
    let flag = |cur: &mut Cursor<'_>| match cur.read_u8()? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let (stems, audited, gaussians_done) = (flag(cur)?, flag(cur)?, flag(cur)?);
    let lyrics_how = decode_lyrics_how(cur.read_u8()?)?;
    let story = decode_story_fact(cur.read_u8()?)?;
    let picture_count = cur.read_u16()?;
    let lyrics_print = cur.read_u64()?;
    let lyrics_expires_at = cur.read_opt(Cursor::read_u64)?;
    let bpm = cur.read_opt(|c| Some(f64::from_bits(c.read_u64()?)))?;
    if bpm.is_some_and(|b| !b.is_finite()) {
        return None;
    }
    let camelot = cur.read_opt(Cursor::read_string)?;
    let untagged_stem = cur.read_opt(Cursor::read_string)?;
    let song = CachedSong {
        stamps,
        lyrics_expires_at,
        untagged_stem,
        bpm,
        camelot,
        stems,
        lyrics_how,
        audited,
        lyrics_print,
        story,
        picture_count,
        gaussians_done,
    };
    Some((key, song))
}
struct Cursor<'a> {
    rest: &'a [u8],
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Cursor<'a> {
        Cursor { rest: bytes }
    }

    fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.rest.len() < n {
            return None;
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Some(head)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn read_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn read_u128(&mut self) -> Option<u128> {
        Some(u128::from_le_bytes(self.take(16)?.try_into().ok()?))
    }

    /// A value [`write_opt`] wrote, read by `read`: `Some(None)` where it
    /// is not there, none where the bytes are amiss.
    fn read_opt<T>(&mut self, read: impl FnOnce(&mut Self) -> Option<T>) -> Option<Option<T>> {
        match self.read_u8()? {
            0 => Some(None),
            1 => read(self).map(Some),
            _ => None,
        }
    }

    fn read_string(&mut self) -> Option<String> {
        let len = usize::from(self.read_u16()?);
        if len > MAX_STRING_LEN {
            return None;
        }
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: corrupt status-cache.bin on disk to verify safe empty fallback"
)]
mod tests {
    use super::*;

    fn sample_inputs<'a>(recipe: &'a RhythmRecipe) -> StampInputs<'a> {
        StampInputs {
            rhythm_recipe: Some(recipe),
            karaoke_aligners: &[],
            karaoke_online: true,
            has_speech_model: true,
            has_asr_model: true,
            story_mode: true,
            theme_looks_fingerprint: Some(0x1234_5678_9abc_def0),
        }
    }

    #[test]
    fn global_stamps_are_deterministic_and_sensitive_per_domain() {
        let methods = [jodel_rhythm::Method::ALL[0], jodel_rhythm::Method::ALL[1]];
        let recipe = RhythmRecipe {
            methods: methods.to_vec(),
            stems: true,
        };
        let base = sample_inputs(&recipe);
        let s1 = GlobalStamps::compute(&base);
        let s2 = GlobalStamps::compute(&base);
        assert_eq!(s1, s2);
        assert_ne!(s1.rhythm, 0);
        assert_ne!(s1.lyrics, 0);
        assert_ne!(s1.story, 0);
        assert_ne!(s1.looks, 0);

        // Rhythm-only change (stems toggled): only rhythm changes.
        let recipe_no_stems = RhythmRecipe {
            methods: methods.to_vec(),
            stems: false,
        };
        let mut r_inputs = base.clone();
        r_inputs.rhythm_recipe = Some(&recipe_no_stems);
        let sr = GlobalStamps::compute(&r_inputs);
        assert_ne!(sr.rhythm, s1.rhythm);
        assert_eq!(sr.lyrics, s1.lyrics);
        assert_eq!(sr.story, s1.story);
        assert_eq!(sr.looks, s1.looks);

        // Headless / GPU-not-ready (`rhythm_recipe: None`) leaves rhythm stamp at 0.
        let mut no_gpu = base.clone();
        no_gpu.rhythm_recipe = None;
        assert_eq!(GlobalStamps::compute(&no_gpu).rhythm, 0);

        // Lyrics-only change (`karaoke_online`): only lyrics changes.
        let mut l_inputs = base.clone();
        l_inputs.karaoke_online = false;
        let sl = GlobalStamps::compute(&l_inputs);
        assert_eq!(sl.rhythm, s1.rhythm);
        assert_ne!(sl.lyrics, s1.lyrics);
        assert_eq!(sl.story, s1.story);
        assert_eq!(sl.looks, s1.looks);

        // Story-only change (`story_mode`): only story changes.
        let mut st_inputs = base.clone();
        st_inputs.story_mode = false;
        let ss = GlobalStamps::compute(&st_inputs);
        assert_eq!(ss.rhythm, s1.rhythm);
        assert_eq!(ss.lyrics, s1.lyrics);
        assert_ne!(ss.story, s1.story);
        assert_eq!(ss.looks, s1.looks);

        // Looks-only change: only looks changes.
        let mut lk_inputs = base.clone();
        lk_inputs.theme_looks_fingerprint = Some(0xfedc_ba98_7654_3210);
        let sk = GlobalStamps::compute(&lk_inputs);
        assert_eq!(sk.rhythm, s1.rhythm);
        assert_eq!(sk.lyrics, s1.lyrics);
        assert_eq!(sk.story, s1.story);
        assert_ne!(sk.looks, s1.looks);
    }

    #[test]
    fn status_cache_round_trips_and_sanitizes_ephemeral_failures() {
        let dir = jodel_testkit::TempDir::new("status-cache-rt");
        let songs_dir = dir.join("songs");
        let index_id = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        let stamps = GlobalStamps {
            rhythm: 11,
            lyrics: 22,
            story: 33,
            looks: 44,
        };
        let mut cache = StatusCache::new(index_id, stamps);
        cache.entries.insert(
            SongKey(1),
            CachedSong {
                stamps,
                lyrics_expires_at: None,
                untagged_stem: Some("01 - Track".into()),
                bpm: Some(128.5),
                camelot: Some("8A".into()),
                stems: true,
                lyrics_how: Some(LyricsFacts::Timed),
                audited: true,
                lyrics_print: 0xdead_beef_cafe_babe,
                story: Some(StoryFact::Made),
                picture_count: 14,
                gaussians_done: true,
            },
        );
        cache.entries.insert(
            SongKey(2),
            CachedSong {
                stamps: GlobalStamps {
                    rhythm: 11,
                    lyrics: 22,
                    story: 33,
                    looks: 0,
                },
                lyrics_expires_at: Some(1_800_000_000),
                untagged_stem: None,
                bpm: None,
                camelot: None,
                stems: false,
                lyrics_how: Some(LyricsFacts::NotFound),
                audited: false,
                lyrics_print: 0,
                story: Some(StoryFact::NoStory),
                picture_count: 0,
                gaussians_done: false,
            },
        );
        // Ephemeral failure variants and NaN BPM are sanitized on encode.
        cache.entries.insert(
            SongKey(3),
            CachedSong {
                stamps: GlobalStamps::default(),
                bpm: Some(f64::NAN),
                lyrics_how: Some(LyricsFacts::Failed),
                story: Some(StoryFact::NotNow("offline".into())),
                ..CachedSong::default()
            },
        );

        cache.save(&songs_dir).unwrap();
        let loaded = StatusCache::load(&songs_dir, index_id);
        assert_eq!(loaded.index_id, index_id);
        assert_eq!(loaded.stamps, stamps);
        assert_eq!(
            loaded.entries.get(&SongKey(1)),
            cache.entries.get(&SongKey(1))
        );
        assert_eq!(
            loaded.entries.get(&SongKey(2)),
            cache.entries.get(&SongKey(2))
        );
        let sanitized = loaded.entries.get(&SongKey(3)).unwrap();
        assert_eq!(sanitized.bpm, None);
        assert_eq!(sanitized.lyrics_how, None);
        assert_eq!(sanitized.story, None);

        // Matching helpers check stamps, TTL, and untagged stem.
        let e1 = loaded.entries.get(&SongKey(1)).unwrap();
        assert!(e1.rhythm_matches(&stamps));
        assert!(e1.lyrics_matches(&stamps, 1_900_000_000));
        assert!(e1.story_matches(&stamps, Some("01 - Track")));
        assert!(!e1.story_matches(&stamps, Some("renamed")));
        assert!(!e1.story_matches(&stamps, None));
        assert!(e1.looks_matches(&stamps));

        let e2 = loaded.entries.get(&SongKey(2)).unwrap();
        assert!(e2.lyrics_matches(&stamps, 1_799_999_999));
        assert!(!e2.lyrics_matches(&stamps, 1_800_000_000));
        assert!(!e2.looks_matches(&stamps));
    }

    #[test]
    fn status_cache_returns_empty_on_missing_mismatch_or_corruption() {
        let dir = jodel_testkit::TempDir::new("status-cache-corrupt");
        let songs_dir = dir.join("songs");
        let id = 0xabcd_ef01_2345_6789;

        // Missing file -> empty cache with expected index_id.
        let empty = StatusCache::load(&songs_dir, id);
        assert_eq!(empty.index_id, id);
        assert!(empty.entries.is_empty());

        let mut cache = StatusCache::new(id, GlobalStamps::default());
        cache.entries.insert(SongKey(99), CachedSong::default());
        cache.save(&songs_dir).unwrap();
        let file = songs_dir.join(STATUS_CACHE);
        let valid = std::fs::read(&file).unwrap();

        // Wrong expected index_id -> empty cache.
        assert!(StatusCache::load(&songs_dir, id ^ 1).entries.is_empty());

        // Bad magic, bad schema version, flipped payload byte, truncated, trailing byte.
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xff;
        let mut bad_version = valid.clone();
        bad_version[8..12].copy_from_slice(&(SCHEMA_VERSION + 1).to_le_bytes());
        let mut bitflip = valid.clone();
        *bitflip.last_mut().unwrap() ^= 0x01;
        let truncated = valid[..valid.len() - 3].to_vec();
        let mut trailing = valid.clone();
        trailing.push(0);

        for broken in [bad_magic, bad_version, bitflip, truncated, trailing] {
            std::fs::write(&file, broken).unwrap();
            let loaded = StatusCache::load(&songs_dir, id);
            assert_eq!(loaded.index_id, id);
            assert!(loaded.entries.is_empty());
        }
    }

    #[test]
    fn status_cache_is_compact_for_two_thousand_songs() {
        let mut cache = StatusCache::new(42, GlobalStamps::default());
        for i in 0..2_000u128 {
            cache.entries.insert(
                SongKey(i + 1),
                CachedSong {
                    stamps: GlobalStamps {
                        rhythm: 1,
                        lyrics: 2,
                        story: 3,
                        looks: 4,
                    },
                    bpm: Some(120.0),
                    camelot: Some("8A".into()),
                    stems: true,
                    lyrics_how: Some(LyricsFacts::Timed),
                    audited: false,
                    lyrics_print: i as u64,
                    story: Some(StoryFact::Made),
                    picture_count: 12,
                    gaussians_done: true,
                    ..CachedSong::default()
                },
            );
        }
        let encoded = cache.to_bytes();
        // Compact binary keeps 2,000 songs well under 250 KB (~80 B/song).
        assert!(
            encoded.len() < 250_000,
            "encoded size {} bytes exceeded budget",
            encoded.len()
        );
        let decoded = StatusCache::from_bytes(&encoded, 42).unwrap();
        assert_eq!(decoded.entries.len(), 2_000);
    }
}
