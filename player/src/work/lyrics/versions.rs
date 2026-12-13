//! A song's timings other than the one it is sung by, for the editor to
//! compare: the takes of the aligners the settings compare
//! ([`super::aligners::selected`]) and of the aligners that timed it
//! before, of the text found as it is now; and a comparison pack's.
//!
//! The takes are the piece [`ALIGNMENT_TAKES`]: a file a take,
//! `alignments/v<version>.lrc` (its Enhanced LRC), committed by its
//! manifest, made from the text as the word timing is. Takes kept before
//! manifests are read as they are until the worker takes them over
//! ([`adopt`]). None of this is ever a condition for the song's own
//! timing, nor touches it.
//!
//! A comparison pack (the alignment benchmark's `pack`) is a folder of the
//! data folder ([`PACK`]): a [`Takes`] file a song, named by its key.

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use jodel_lyrics::{Lyrics, Source};

use crate::store::mover;
use crate::store::pieces::registry::{piece, ALIGNMENT_TAKES};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, commit, State};
use crate::store::song::{Songs, ALIGNMENTS};

/// The folder of the data folder that holds a comparison pack.
pub const PACK: &str = "comparisons";

/// Held while a song's takes are written: the timing thread and the lookup
/// thread each add to them.
static WRITER: Mutex<()> = Mutex::new(());

/// A comparison pack's file: automatic timings of one song, as Enhanced
/// LRC.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Takes {
    schema: u32,
    timings: Vec<String>,
}

impl Takes {
    /// The version of the file this player reads and writes.
    const SCHEMA: u32 = 1;

    /// The file of `timings`.
    pub fn new(timings: Vec<String>) -> Takes {
        Takes {
            schema: Self::SCHEMA,
            timings,
        }
    }
}

/// The timings of the pack's file at `path`; none where there is none.
fn pack(path: &Path) -> io::Result<Vec<String>> {
    match mover::read(path) {
        Ok(bytes) => {
            let t: Takes = serde_json::from_slice(&bytes)?;
            if t.schema != Takes::SCHEMA {
                return Err(io::Error::other("a comparison pack of another version"));
            }
            Ok(t.timings)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(vec![]),
        Err(e) => Err(e),
    }
}

/// A take's file's name in the song's folder: its aligner's version's.
fn name(version: u32) -> String {
    format!("{ALIGNMENTS}/v{version}.lrc")
}

/// The take in the song's folder `song` named `name`, where it is one: an
/// aligner's timing, of the version its name says.
fn take(song: &Path, name: &str) -> Option<Lyrics> {
    let version: u32 = (name.strip_prefix(ALIGNMENTS)?)
        .strip_prefix("/v")?
        .strip_suffix(".lrc")?
        .parse()
        .ok()?;
    let body = String::from_utf8(mover::read(&song.join(name)).ok()?).ok()?;
    let l = Lyrics::parse(&body, Source::Unknown);
    (!l.is_empty() && l.timing.origin.aligner()?.version == version).then_some(l)
}

/// The take of the aligner of `version` kept in the song's folder `song`,
/// of whatever text, where there is one (read only).
pub(super) fn kept(song: &Path, version: u32) -> Option<Lyrics> {
    take(song, &name(version))
}

/// The takes' files kept before manifests in the song's folder `song`, by
/// name (wherever each is while the data folder moves): but for those of
/// the aligner the song's own timing is made by, and of the default
/// aligner, copies of a timing the player kept beside it (each of whatever
/// text: their own key not read), never another take.
fn before(song: &Path) -> Vec<String> {
    let timing = super::store::timed(song).and_then(|t| Some(t.timing.origin.aligner()?.version));
    let copies = [Some(super::aligners::default().version()), timing];
    (mover::names(&song.join(ALIGNMENTS)).into_iter())
        .map(|n| format!("{ALIGNMENTS}/{n}"))
        .filter(|n| {
            take(song, n).is_some_and(|t| {
                let version = t.timing.origin.aligner().map(|m| m.version);
                !copies.contains(&version)
            })
        })
        .collect()
}

/// The names of the takes of the text `text` kept in the song's folder
/// `song` that stand: those its manifest names, where it is of this text
/// (and of this song and these models); with no manifest yet, those kept
/// before manifests. None where they cannot be read now.
fn standing_names(song: &Path, text: &Lyrics) -> Vec<String> {
    let p = piece(ALIGNMENT_TAKES);
    match commit::absent(song, ALIGNMENT_TAKES) {
        Ok(true) => return before(song),
        Ok(false) => {}
        Err(_) => return Vec::new(),
    }
    let Ok(Some(m)) = commit::read(song, ALIGNMENT_TAKES) else {
        return Vec::new();
    };
    let digests = check::digests(p, &SongWorld::of(song).text(text));
    if digests.is_ok_and(|d| check::judge(p, Some(&m), &d) == State::Current) {
        m.outputs.into_iter().map(|o| o.name).collect()
    } else {
        Vec::new()
    }
}

/// The takes of the text `text` kept in the song's folder `song` that
/// stand ([`standing_names`]).
pub(super) fn standing(song: &Path, text: &Lyrics) -> Vec<Lyrics> {
    (standing_names(song, text).iter())
        .filter_map(|n| take(song, n))
        .collect()
}

/// Keeps `takes` (each an aligner's timing of the text `text`, one a
/// version) as takes of the song's folder `song`, beside those of the text
/// that stand (one of the same version replaced).
pub(super) fn add(song: &Path, text: &Lyrics, takes: &[Lyrics]) -> io::Result<()> {
    let versions: Vec<u32> = takes
        .iter()
        .filter_map(|t| Some(t.timing.origin.aligner()?.version))
        .collect();
    if versions.len() != takes.len() {
        return Err(io::Error::other("a take not made by an aligner"));
    }
    let _guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let p = piece(ALIGNMENT_TAKES);
    let digests = check::digests(p, &SongWorld::of(song).text(text))?;
    if let Some(what) = check::wanting(p, &digests) {
        return Err(io::Error::other(format!("its {what} is not to be had now")));
    }
    let others: Vec<String> = standing_names(song, text)
        .into_iter()
        .filter(|n| versions.iter().all(|&v| *n != name(v)))
        .collect();
    let mut staging = commit::begin(song, p, &digests);
    for (take, version) in takes.iter().zip(versions) {
        let file = mover::current(&song.join(name(version)));
        if let Some(dir) = file.parent() {
            durable::create_dir_all(dir)?;
        }
        durable::write_atomic(&file, take.to_lrc().as_bytes())?;
        staging.take(&name(version))?;
    }
    for other in others {
        staging.take(&other)?;
    }
    staging.commit().map(|_| ())
}

/// Takes over the takes the song's folder `song` kept before manifests
/// ([`before`]: no copy of its own timing), as they are, as takes of the
/// text `text` (as a player before them read them: whatever text they were
/// of), where it has no manifest for them yet. The lyrics worker's alone.
pub(super) fn adopt(song: &Path, text: &Lyrics) -> io::Result<()> {
    let _guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if !commit::absent(song, ALIGNMENT_TAKES)? {
        return Ok(());
    }
    let names = before(song);
    if names.is_empty() {
        return Ok(());
    }
    let p = piece(ALIGNMENT_TAKES);
    let digests = check::digests(p, &SongWorld::of(song).text(text))?;
    if check::wanting(p, &digests).is_some() {
        return Ok(());
    }
    let mut staging = commit::begin(song, p, &digests);
    for name in names {
        staging.take(&name)?;
    }
    staging.adopted("alignments/ kept before manifests");
    staging.commit().map(|_| ())
}

/// The other timings of the song at `path` for the editor, the newest
/// aligner's first, each maker once: its takes that stand of its text as
/// found, its own timing, and the comparison pack's in the data folder.
pub(crate) fn load(songs: Option<&Songs>, path: &Path) -> Result<Vec<Arc<Lyrics>>, String> {
    let songs = songs.ok_or("Timing history unavailable for this recording")?;
    let key = songs
        .lookup(path)
        .ok_or("Timing history unavailable for this recording")?;
    let song = songs.folder_of(key);
    let pack = songs.dir().parent().map(|data| data.join(PACK));
    alternatives(&song, pack.as_deref()).map_err(|e| e.to_string())
}

/// [`load`] of the song's folder `song`, the pack in the folder `pack`.
fn alternatives(song: &Path, pack: Option<&Path>) -> io::Result<Vec<Arc<Lyrics>>> {
    let mut options: Vec<Arc<Lyrics>> = vec![];
    let mut push = |l: Lyrics| {
        let made = l.timing.origin.aligner().is_some();
        if made && !l.is_empty() && options.iter().all(|o| o.timing.origin != l.timing.origin) {
            options.push(Arc::new(l));
        }
    };
    // Its own timing first: a take by the same maker never in its place.
    if let Some(l) = super::store::timed(song) {
        push(l);
    }
    if let super::store::Kept::Current(text) = super::store::text(song) {
        for l in standing(song, &text) {
            push(l);
        }
    }
    if let (Some(pack), Some(key)) = (pack, song.file_name()) {
        for s in self::pack(&pack.join(key).with_extension("json"))? {
            push(Lyrics::parse(&s, Source::Unknown));
        }
    }
    options.sort_by_key(|l| std::cmp::Reverse(l.timing.origin.aligner().map(|m| m.version)));
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jodel_lyrics::{Maker, Origin};

    /// `text` timed by the aligner of `version`.
    fn take_of(text: &str, version: u32) -> Lyrics {
        let mut l = Lyrics::parse(
            &format!("[00:01.00]<00:01.00>{text}<00:01.50>"),
            Source::Lrclib,
        );
        l.timing.origin = Origin::Aligner(Maker::new("ctc", version));
        l
    }

    /// The versions of `takes`.
    fn versions(takes: &[Lyrics]) -> Vec<u32> {
        let mut v: Vec<u32> = (takes.iter())
            .filter_map(|t| Some(t.timing.origin.aligner()?.version))
            .collect();
        v.sort_unstable();
        v
    }

    /// Takes stand for the text they were made of: added beside the others
    /// of it (one of the same version replaced); of another text, gone.
    #[test]
    fn takes_stand_for_their_text_and_go_with_it() {
        let d = jodel_testkit::TempDir::new("takes");
        let song = d.join("0123456789abcdef0123456789abcdef");
        let (hello, bye) = (
            Lyrics::parse_text("hello", Source::Lrclib),
            Lyrics::parse_text("bye", Source::Lrclib),
        );
        add(&song, &hello, &[take_of("hello", 27)]).unwrap();
        add(&song, &hello, &[take_of("hello", 35), take_of("hello", 27)]).unwrap();
        assert_eq!(versions(&standing(&song, &hello)), [27, 35]);
        assert!(standing(&song, &bye).is_empty());
        add(&song, &bye, &[take_of("bye", 35)]).unwrap();
        assert_eq!(versions(&standing(&song, &bye)), [35]);
        assert!(standing(&song, &hello).is_empty());
        assert!(
            !song.join(name(27)).exists(),
            "the other text's take let go"
        );
        assert!(add(&song, &bye, &[Lyrics::parse_text("bye", Source::Lrclib)]).is_err());
    }

    /// Takes kept before manifests are read as they are (whatever text),
    /// then taken over as the text found's; another text's then stand not.
    /// One of the default aligner's is a copy of the song's own timing:
    /// never a take.
    #[test]
    fn takes_kept_before_manifests_are_taken_over() {
        let d = jodel_testkit::TempDir::new("takes-before");
        let song = d.join("0123456789abcdef0123456789abcdef");
        let text = Lyrics::parse_text("hello", Source::Lrclib);
        let old = take_of("hello", 27);
        durable::write_atomic(&song.join(name(27)), old.to_lrc().as_bytes()).unwrap();
        durable::write_atomic(&song.join(ALIGNMENTS).join("notes.txt"), b"x").unwrap();
        let copy = take_of("hello", super::super::aligners::default().version());
        let default = name(super::super::aligners::default().version());
        durable::write_atomic(&song.join(&default), copy.to_lrc().as_bytes()).unwrap();
        assert_eq!(versions(&standing(&song, &text)), [27]);
        adopt(&song, &text).unwrap();
        assert!(!commit::absent(&song, ALIGNMENT_TAKES).unwrap());
        assert_eq!(versions(&standing(&song, &text)), [27]);
        let other = Lyrics::parse_text("bye", Source::Lrclib);
        assert!(standing(&song, &other).is_empty());
        assert_eq!(
            kept(&song, 27),
            Some(Lyrics::parse(&old.to_lrc(), Source::Unknown))
        );
    }

    /// The editor's other timings: the song's takes of its text found and
    /// its own timing, and the comparison pack's in the data folder, the
    /// newest aligner's first, each maker once.
    #[test]
    fn the_editor_compares_the_takes_the_timing_and_the_pack() {
        let d = jodel_testkit::TempDir::new("takes-load");
        let data = d.join("data");
        let songs = Songs::open(data.join(crate::store::song::SONGS));
        let path = d.join("song.flac");
        durable::write_atomic(&path, b"song").unwrap();
        let song = songs.folder(&path).unwrap();
        let text = Lyrics::parse_text("hello", Source::Lrclib);
        super::super::store::store_text(&song, &text).unwrap();
        super::super::store::store_timed(&song, &text, &take_of("hello", 44)).unwrap();
        // Timed again by another aligner: the timing before kept as a take.
        super::super::store::store_timed(&song, &text, &take_of("hello", 45)).unwrap();
        assert_eq!(versions(&standing(&song, &text)), [44]);
        let pack = Takes::new(vec![take_of("hello", 12).to_lrc()]);
        let key = song.file_name().unwrap().to_string_lossy().into_owned();
        let file = data.join(PACK).join(format!("{key}.json"));
        durable::write_atomic(&file, &serde_json::to_vec(&pack).unwrap()).unwrap();
        let all = load(Some(&songs), &path).unwrap();
        let all: Vec<u32> = all
            .iter()
            .map(|l| l.timing.origin.aligner().unwrap().version)
            .collect();
        assert_eq!(all, [45, 44, 12]);
    }
}
