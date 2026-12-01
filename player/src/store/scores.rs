//! The best scores sung, a song each: `scores.txt` in the data folder
//! ([`crate::store::cache::SCORES`]). The singer's own record, not a cache
//! (`--clean-cache` leaves it).
//!
//! After the header, a line a best score: the points, the words hit, the
//! words scored, and the song (its key, [`SongKey`], in 32 hex figures),
//! tab apart. Versions 1 and 2 named the song by its path (version 1 with
//! a level in front: there were three); the start-up take-over hashes each
//! path through the songs and writes the line under its key
//! ([`crate::store::rekey`]); [`old_bests`] reads them.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::store::cache::{Schema, SCORES};
use crate::store::song::SongKey;

/// A best score.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Best {
    /// The points.
    pub points: u32,
    /// The words hit.
    pub hit: u32,
    /// The words scored.
    pub words: u32,
}

/// The best scores, by song.
pub type Bests = HashMap<SongKey, Best>;

/// The best scores by path, as versions 1 and 2 kept them.
pub type OldBests = HashMap<String, Best>;

/// Version 2, which the scores of a song not found by its path stay in
/// (`unmatched/scores-v2.txt`, and while its disk is waited for,
/// [`crate::store::rekey`]'s `scores-v2.txt`).
pub const V2: Schema = Schema {
    version: 2,
    ..SCORES
};

/// `bests` as the file holds them, in order (by key).
pub fn to_text(bests: &Bests) -> String {
    let mut songs: Vec<&SongKey> = bests.keys().collect();
    songs.sort();
    let mut body = String::new();
    for song in songs {
        let b = &bests[song];
        let _ = writeln!(body, "{}\t{}\t{}\t{}", b.points, b.hit, b.words, song.hex());
    }
    SCORES.wrap(&body)
}

/// `bests` by path as version 2 holds them, in order (by path).
pub fn old_text(bests: &OldBests) -> String {
    let mut songs: Vec<&String> = bests.keys().collect();
    songs.sort();
    let mut body = String::new();
    for song in songs {
        let b = &bests[song];
        let _ = writeln!(body, "{}\t{}\t{}\t{song}", b.points, b.hit, b.words);
    }
    V2.wrap(&body)
}

/// Each line of `body` (`points\thit\twords\tsong`), the song as it is;
/// lines not read skipped.
fn lines(body: &str) -> impl Iterator<Item = (Best, &str)> {
    body.lines().filter_map(|line| {
        let mut parts = line.splitn(4, '\t');
        let mut number = || parts.next()?.parse().ok();
        let (points, hit, words) = (number()?, number()?, number()?);
        Some((Best { points, hit, words }, parts.next()?))
    })
}

/// Keeps `best` for `song` in `bests` where it beats the one there.
pub fn raise<K: Eq + std::hash::Hash>(bests: &mut HashMap<K, Best>, song: K, best: Best) {
    match bests.get(&song) {
        Some(was) if was.points >= best.points => {}
        _ => {
            bests.insert(song, best);
        }
    }
}

/// The best scores in a file's `text` of this version; none of an older
/// one ([`old_bests`]).
pub fn from_text(text: &str) -> Bests {
    let mut out = Bests::new();
    for (best, song) in lines(SCORES.body(text).unwrap_or("")) {
        if let Ok(key) = u128::from_str_radix(song, 16) {
            raise(&mut out, SongKey(key), best);
        }
    }
    out
}

/// The best scores by path in a file's `text` of version 1 or 2 (version
/// 1's levels left out, a song's best of them kept); none of another.
pub fn old_bests(text: &str) -> Option<OldBests> {
    let (version, body) = SCORES.open(text)?;
    if version >= SCORES.version || text.is_empty() {
        return None;
    }
    let mut out = OldBests::new();
    for line in body.lines() {
        // Version 1's level in front, left out.
        let line = match version {
            1 => line.split_once('\t').map_or("", |(_, rest)| rest),
            _ => line,
        };
        for (best, song) in lines(line) {
            raise(&mut out, song.to_owned(), best);
        }
    }
    Some(out)
}

/// The best scores in the file at `path`, wherever it is while the data
/// folder moves ([`crate::store::mover::read`]); none when there is none.
pub fn load(path: &Path) -> Bests {
    read(path).unwrap_or_default()
}

/// The file at `path` read ([`load`]): none when there is none, an error
/// when one there cannot be read or is of an older version (not taken
/// over yet: never written over).
fn read(path: &Path) -> std::io::Result<Bests> {
    match crate::store::mover::read(path) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            if old_bests(&text).is_some() {
                return Err(std::io::Error::other(
                    "the scores of an older player are not taken over yet",
                ));
            }
            Ok(from_text(&text))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Bests::new()),
        Err(e) => Err(e),
    }
}

/// Writes `bests` to `path` (where it goes while the data folder moves:
/// [`crate::store::mover::current`]), durably, with every best the file held
/// already, a song's higher one kept: one the player did not read (the
/// file was still in the old place, or could not be read at its start) is
/// never written over. A file there that cannot be read, or not taken over
/// yet, is left as it is (the error).
pub fn save(path: &Path, bests: &Bests) -> std::io::Result<()> {
    let mut all = read(path)?;
    for (song, best) in bests {
        raise(&mut all, *song, best.clone());
    }
    durable::write_atomic(
        &crate::store::mover::current(path),
        to_text(&all).as_bytes(),
    )
}

/// Takes the bests in `text` (of this version) into the file `file`, a
/// song's higher one kept: over the bests it holds where it is of this
/// version, in place of them where it is of an older one (the take-over's
/// own: its lines are in `text`, or kept apart). Done again, the same.
pub fn take_in(file: &Path, text: &str) -> std::io::Result<()> {
    let mut all = match std::fs::read_to_string(file) {
        Ok(was) if old_bests(&was).is_none() => from_text(&was),
        Ok(_) => Bests::new(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Bests::new(),
        Err(e) => return Err(e),
    };
    for (song, best) in from_text(text) {
        raise(&mut all, song, best);
    }
    durable::write_atomic(file, to_text(&all).as_bytes())
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: a data folder's scores as an earlier run left them"
)]
mod tests {
    use super::*;

    fn best(points: u32) -> Best {
        Best {
            points,
            hit: points / 100,
            words: 40,
        }
    }

    const A: SongKey = SongKey(0xa);
    const B: SongKey = SongKey(0xb);
    const C: SongKey = SongKey(0xc);

    /// A data folder moving from `old` to `new` (its journal in
    /// `settings`), the bests of A and B in the old one.
    fn moving(
        tag: &str,
    ) -> (
        jodel_testkit::TempDir,
        std::path::PathBuf,
        crate::store::dirs::Data,
        crate::store::dirs::Data,
    ) {
        let dir = jodel_testkit::TempDir::new(&format!("scores-{tag}"));
        let (old, new) = (
            crate::store::dirs::Data(dir.join("old")),
            crate::store::dirs::Data(dir.join("new")),
        );
        std::fs::create_dir_all(&old.0).unwrap();
        let earlier: Bests = [(A, best(3000)), (B, best(1200))].into();
        std::fs::write(old.scores(), to_text(&earlier)).unwrap();
        let settings = dir.join("settings");
        crate::store::mover::begin(&settings, &[(old.0.clone(), new.0.clone())]).unwrap();
        (dir, settings, old, new)
    }

    /// Started again while the data folder moves (the player knows only the
    /// new place), the bests still in the old one load.
    #[test]
    fn bests_load_while_the_data_folder_moves() {
        let (_dir, _, old, new) = moving("load");
        let bests = load(&new.scores());
        assert_eq!(bests.len(), 2);
        assert_eq!(bests[&A].points, 3000);
        assert_eq!(load(&old.scores()), bests);
    }

    /// A best sung while the data folder moves is kept with every earlier
    /// one, through the move's end: even written from bests that never
    /// read the old file, nothing of it is written over.
    #[test]
    fn a_best_sung_during_a_move_survives_it_with_the_older_ones() {
        let (_dir, settings, old, new) = moving("sung");
        // C sung, and B beaten (A not), as the player holds them.
        let sung: Bests = [(C, best(900)), (B, best(2500))].into();
        save(&new.scores(), &sung).unwrap();
        assert!(new.scores().is_file(), "written where it goes");
        crate::store::mover::finish(&settings);
        assert!(!old.0.exists(), "the old folder is gone");
        let after = load(&new.scores());
        let points = |s: SongKey| after[&s].points;
        assert_eq!(after.len(), 3, "{after:?}");
        assert_eq!((points(A), points(B), points(C)), (3000, 2500, 900));
        // A lower score saved later beats nothing.
        save(&new.scores(), &[(A, best(10))].into()).unwrap();
        assert_eq!(load(&new.scores())[&A].points, 3000);
    }

    #[test]
    fn scores_go_to_text_and_back() {
        let bests: Bests = [(SongKey(u128::MAX), best(3400)), (A, best(900))].into();
        let text = to_text(&bests);
        assert!(text.starts_with("jodeldiplom-cache scores 3"));
        assert!(text.contains(&format!("\t{}\n", A.hex())));
        assert_eq!(from_text(&text), bests);
        // A line not read is skipped, the rest kept.
        let broken = text.replace("3400\t34", "x\t34");
        assert_eq!(from_text(&broken).len(), 1);
        assert_eq!(old_bests(&text), None);
    }

    /// Version 1's lines had a level: read without it, a song's best of
    /// its levels kept. A file of an older version is never written over
    /// before it is taken over.
    #[test]
    fn older_versions_are_read_by_path_and_not_written_over() {
        let v1 = "jodeldiplom-cache scores 1 by jodeldiplom x\n\
                  easy\t3900\t39\t40\tZ:/a.flac\n\
                  hard\t3400\t34\t40\tZ:/a.flac\n\
                  medium\t100\t1\t9\tZ:/b.flac\n";
        let bests = old_bests(v1).unwrap();
        assert_eq!(bests.len(), 2);
        assert_eq!(bests["Z:/a.flac"].points, 3900);
        assert_eq!(bests["Z:/b.flac"].words, 9);
        assert!(from_text(v1).is_empty());
        let v2 = old_text(&bests);
        assert!(v2.starts_with("jodeldiplom-cache scores 2"));
        assert_eq!(old_bests(&v2), Some(bests));
        let dir = jodel_testkit::TempDir::new("scores-old");
        let file = dir.join("scores.txt");
        std::fs::write(&file, &v2).unwrap();
        assert!(load(&file).is_empty());
        assert!(save(&file, &[(A, best(1))].into()).is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), v2);
    }
}
