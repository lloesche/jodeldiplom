//! The user's own records still named by a song's path, taken over with
//! the rest of the old layout and by its rules:
//!
//! - **The best scores** ([`crate::store::scores`] versions 1 and 2): each
//!   line's path is hashed through the songs and the line written under
//!   its key into `scores.txt` (two paths of the same file: the higher
//!   score kept; a "path" of 32 hex figures, a key already, as it is). The
//!   old file itself is moved, whole and as it was, before `scores.txt` is
//!   written anew: while a disk is waited for, to [`WAITING`] in the data
//!   folder, read again at each start (a line taken over already only
//!   raises its best to what it is); once nothing waits, to
//!   `unmatched/`[`WAITING`]. Nothing is rewritten or deleted.
//! - **The beat grids fixed by hand** (`grids/` beside the settings): each
//!   moves into its song's folder ([`song::GRID`]) where its track is
//!   there at its size; one already there wins, the old one is kept
//!   apart in `unmatched/grids/`, and so is one whose track is gone (once
//!   no disk is waited for).
//!
//! While a disk is waited for, its songs cannot be played: their old
//! scores and grids are not read by the player meanwhile, and are taken
//! over at the start that finds the disk (a best sung meanwhile under the
//! song's key is kept where it is higher).

use std::fs;
use std::path::{Path, PathBuf};

use super::{files_under, root, Step, UNMATCHED};
use crate::store::grids;
use crate::store::scores::{self, Best, Bests, OldBests};
use crate::store::song::{self, SongKey, Songs};

/// The old best scores while a song's disk is waited for, in the data
/// folder; and their name once nothing waits, in `unmatched/`.
pub const WAITING: &str = "scores-v2.txt";

/// The best scores' file in the data folder `data`.
fn scores_file(data: &Path) -> PathBuf {
    crate::store::dirs::Data(data.to_owned()).scores()
}

/// The bests by path in the file `file`, if it is of version 1 or 2.
fn old_scores(file: &Path) -> Option<OldBests> {
    scores::old_bests(&fs::read_to_string(file).ok()?)
}

/// Whether the data folder `data` (its settings folder `settings`) still
/// has scores or grids by path.
pub fn needed(data: &Path, settings: &Path) -> bool {
    data.join(WAITING).exists()
        || settings.join(grids::OLD).exists()
        || old_scores(&scores_file(data)).is_some()
}

/// A score's song named by 32 hex figures: its key already (written back
/// by an older player from a newer one's file).
fn as_key(song: &str) -> Option<SongKey> {
    let hex = song.len() == 32 && song.bytes().all(|b| b.is_ascii_hexdigit());
    hex.then(|| u128::from_str_radix(song, 16).ok().map(SongKey))
        .flatten()
}

/// The user's own records by path in a data folder and its settings
/// folder, as they are now, and once looked at ([`Own::look`]) what was
/// found of them.
pub struct Own {
    data: PathBuf,
    /// Whether `scores.txt` is of version 1 or 2.
    old_file: bool,
    /// Whether old scores wait in [`WAITING`].
    waiting_file: bool,
    /// The old scores of the two, by path, not looked at yet.
    lines: Vec<(String, Best)>,
    /// The old grids' files, not looked at yet.
    files: Vec<PathBuf>,
    /// The scores whose song was found, by key.
    keyed: Bests,
    /// Each old grid whose song was found, and where it goes.
    grids: Vec<(PathBuf, PathBuf)>,
    /// The old grids whose song was not found.
    stray: Vec<PathBuf>,
    /// Whether a song's disk is waited for.
    pub waits: bool,
}

impl Own {
    /// The records by path in the data folder `data` and the settings
    /// folder `settings`.
    pub fn read(data: &Path, settings: &Path) -> Own {
        let old = old_scores(&scores_file(data));
        let waiting = old_scores(&data.join(WAITING));
        Own {
            data: data.to_owned(),
            old_file: old.is_some(),
            waiting_file: waiting.is_some(),
            lines: old.into_iter().chain(waiting).flatten().collect(),
            files: files_under(&settings.join(grids::OLD)),
            keyed: Bests::new(),
            grids: Vec::new(),
            stray: Vec::new(),
            waits: false,
        }
    }

    /// How many records there are to look at.
    pub fn len(&self) -> usize {
        self.lines.len() + self.files.len()
    }

    /// Each record's song found through `songs`, waiting for a song's disk
    /// where `may_wait`, telling `progress` how many are looked at.
    pub fn look(&mut self, songs: &Songs, may_wait: bool, progress: &mut dyn FnMut(usize)) {
        let wait = |path: &Path| may_wait && !root(path).exists();
        let scored = self.lines.len();
        for (k, (song, best)) in std::mem::take(&mut self.lines).into_iter().enumerate() {
            progress(k);
            let path = Path::new(&song);
            match as_key(&song).or_else(|| songs.find(path)) {
                Some(key) => scores::raise(&mut self.keyed, key, best),
                None => self.waits |= wait(path),
            }
        }
        for (k, file) in std::mem::take(&mut self.files).into_iter().enumerate() {
            progress(scored + k);
            let track = (fs::read_to_string(&file).ok()).and_then(|t| grids::old_key(&t));
            // Its track as it was kept for (its size another: not its grid).
            let folder = track.and_then(|(path, size)| match fs::metadata(&path) {
                Ok(meta) => (meta.len() == size).then(|| songs.folder(&path)).flatten(),
                Err(_) => {
                    self.waits |= wait(&path);
                    None
                }
            });
            match folder {
                Some(folder) => self.grids.push((file, folder.join(song::GRID))),
                None => self.stray.push(file),
            }
        }
    }
    /// The steps of taking them over; what no song was found for left
    /// where it is while a disk is `waiting`, else kept apart. The old
    /// scores' file is kept elsewhere before `scores.txt` is written anew.
    pub fn steps(self, waiting: bool, steps: &mut Vec<Step>) {
        let apart = self.data.join(UNMATCHED);
        for (from, to) in self.grids {
            steps.push(Step::Keep(from, to));
        }
        let (scores, waits) = (scores_file(&self.data), self.data.join(WAITING));
        // Kept as it was, read again by a plan made anew after a stop.
        if self.old_file {
            steps.push(Step::Keep(scores.clone(), waits.clone()));
        }
        if self.old_file || self.waiting_file {
            steps.push(Step::Bests(scores, scores::to_text(&self.keyed)));
            if !waiting {
                steps.push(Step::Keep(waits, apart.join(WAITING)));
            }
        }
        if !waiting {
            for file in self.stray {
                let name = file.file_name().unwrap_or_default().to_owned();
                steps.push(Step::Keep(file, apart.join(grids::OLD).join(name)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::on_a_missing_disk;
    use super::super::{carry_out, plan, run, WAITED};
    use super::*;
    use crate::store::scores::Best;

    fn put(path: &Path, bytes: &[u8]) {
        durable::write_atomic(path, bytes).unwrap();
    }

    fn best(points: u32) -> Best {
        Best {
            points,
            hit: 1,
            words: 2,
        }
    }

    /// A scores' file of version 2 holding `lines` (a song, its points).
    fn v2(lines: &[(&str, u32)]) -> String {
        let mut text = "jodeldiplom-cache scores 2 by jodeldiplom x\n".to_owned();
        for (song, points) in lines {
            text += &format!("{points}\t1\t2\t{song}\n");
        }
        text
    }

    /// An old grid kept for the track at `path` of `size` bytes, as version
    /// 1 named and wrote it, in `settings`.
    fn old_grid(settings: &Path, path: &Path, size: u64) -> PathBuf {
        let key = format!("{} {size}", path.display());
        let name = format!("{}.txt", crate::store::cache::name(&key));
        let file = settings.join(grids::OLD).join(name);
        let text = format!(
            "jodeldiplom-cache grid 1 by x\njodel-grid 1\nkey {key}\nbeats 1 1\ndownbeats 0\n"
        );
        put(&file, text.as_bytes());
        file
    }

    /// Every file under `dir` but the index, and what it holds.
    fn listing(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        (files_under(dir).into_iter())
            .filter(|f| f.file_name().is_some_and(|n| n != song::INDEX))
            .map(|f| (f.clone(), fs::read(&f).unwrap()))
            .collect()
    }

    /// Old scores (A twice under two paths, B, one already by its key, one
    /// gone from a disk that is there, one on a disk not there) and grids
    /// (A's, B's at another size, the missing disk's): A, B and the key
    /// taken over at the first start, the old file waiting whole; repeated,
    /// the same; once the wait is over, the old file and the stray grids
    /// kept apart as they were. Then A moved and renamed keeps its best and
    /// grid, and the caches forgotten leave both.
    #[test]
    fn old_scores_and_grids_are_keyed_once_and_the_rest_waits() {
        let dir = jodel_testkit::TempDir::new("rekey-own");
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let names = ["music/a.flac", "music/a copy.flac", "music/b.flac"];
        let [a, copy, b] = names.map(|n| dir.join(n));
        put(&a, b"song a");
        put(&copy, b"song a");
        put(&b, b"song b");
        let (gone, missing) = (dir.join("music/gone.flac"), on_a_missing_disk());
        let known = SongKey(0x1234);
        let s = |p: &Path| p.display().to_string();
        let old = v2(&[
            (&s(&a), 1000),
            (&s(&copy), 2000),
            (&s(&b), 500),
            (&known.hex(), 50),
            (&s(&gone), 300),
            (&s(&missing), 700),
        ]);
        put(&scores_file(&data), old.as_bytes());
        let a_grid = old_grid(&settings, &a, 6);
        let b_grid = old_grid(&settings, &b, 99);
        let missing_grid = old_grid(&settings, &missing, 6);
        assert!(super::super::needed(&data, &settings));
        let songs = Songs::open(data.join(song::SONGS));
        let (key_a, key_b) = (SongKey::of(b"song a"), SongKey::of(b"song b"));
        let fa = songs.folder_of(key_a).join(song::GRID);
        for start in 1..=2 {
            let mut told = Vec::new();
            run(&data, &settings, &songs, &mut |d, a| told.push((d, a)));
            assert!(told.last().is_some_and(|(d, a)| d == a), "{told:?}");
            let bests = scores::load(&scores_file(&data));
            assert_eq!(bests.len(), 3, "start {start}");
            let points = |k: SongKey| bests[&k].points;
            assert_eq!(
                (points(key_a), points(key_b), points(known)),
                (2000, 500, 50)
            );
            assert_eq!(fs::read_to_string(data.join(WAITING)).unwrap(), old);
            assert!(grids::load(fa.parent().unwrap()).is_some() && !a_grid.exists());
            assert!(b_grid.is_file() && missing_grid.is_file(), "they wait");
            assert!(!data.join(UNMATCHED).exists());
            assert!(super::super::needed(&data, &settings));
        }
        // The wait over: the old file and the stray grids kept apart.
        put(&data.join(WAITED), b"0 1\n");
        run(&data, &settings, &songs, &mut |_, _| {});
        assert!(!super::super::needed(&data, &settings) && !settings.join(grids::OLD).exists());
        let apart = data.join(UNMATCHED);
        assert_eq!(fs::read_to_string(apart.join(WAITING)).unwrap(), old);
        assert!(!data.join(WAITING).exists());
        assert!(apart
            .join(grids::OLD)
            .join(b_grid.file_name().unwrap())
            .is_file());
        assert!(apart
            .join(grids::OLD)
            .join(missing_grid.file_name().unwrap())
            .is_file());
        assert_eq!(scores::load(&scores_file(&data)).len(), 3);
        // Again: nothing to do.
        let before = listing(&dir);
        run(&data, &settings, &songs, &mut |_, _| {});
        assert_eq!(listing(&dir), before);
        // The caches forgotten: the grid and the scores stay.
        song::forget_caches(songs.dir());
        assert!(fa.is_file() && scores_file(&data).is_file());
        // Moved and renamed: found by its bytes, its best and grid with it.
        let renamed = dir.join("elsewhere/renamed.flac");
        put(&renamed, b"song a");
        fs::remove_file(&a).unwrap();
        let again = Songs::open(data.join(song::SONGS));
        let key = again.find(&renamed).unwrap();
        assert_eq!(scores::load(&scores_file(&data))[&key].points, 2000);
        assert!(grids::load(&again.folder_of(key)).is_some());
    }

    /// Carried out twice (stopped after it and started again), the plan
    /// leaves the same; a best the player sung in between is kept, and a
    /// grid fixed in between wins, the old one kept apart under a free
    /// name. Stopped after the old scores' file is kept and before
    /// `scores.txt` is written, a plan made anew (as after a new layout)
    /// still takes every line over.
    #[test]
    fn the_take_over_of_scores_and_grids_is_repeatable() {
        let dir = jodel_testkit::TempDir::new("rekey-own-again");
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let a = dir.join("music/a.flac");
        put(&a, b"song a");
        let old = v2(&[(&a.display().to_string(), 1000)]);
        put(&scores_file(&data), old.as_bytes());
        let a_grid = old_grid(&settings, &a, 6);
        let songs = Songs::open(data.join(song::SONGS));
        let (steps, waits) = plan(&data, &settings, &songs, (true, &mut |_, _| {}));
        assert!(!waits);
        let key = SongKey::of(b"song a");
        // The grid there already (fixed since), and one kept apart before.
        let fixed = songs.folder_of(key).join(song::GRID);
        put(&fixed, b"fixed since");
        let apart = data.join(UNMATCHED).join(grids::OLD);
        put(&apart.join(a_grid.file_name().unwrap()), b"older");
        // Stopped after the old file is kept: a new plan reads it there.
        let bests_at = steps
            .iter()
            .position(|s| matches!(s, Step::Bests(..)))
            .unwrap();
        carry_out(&data, &steps[..bests_at], &mut |_, _| {}).unwrap();
        assert!(!scores_file(&data).exists() && data.join(WAITING).is_file());
        let (steps, _) = plan(&data, &settings, &songs, (true, &mut |_, _| {}));
        carry_out(&data, &steps, &mut |_, _| {}).unwrap();
        assert_eq!(fs::read(&fixed).unwrap(), b"fixed since");
        let mut numbered = apart.join(a_grid.file_name().unwrap()).into_os_string();
        numbered.push(".1");
        assert!(PathBuf::from(numbered).is_file() && !a_grid.exists());
        assert_eq!(scores::load(&scores_file(&data))[&key].points, 1000);
        assert_eq!(
            fs::read_to_string(data.join(UNMATCHED).join(WAITING)).unwrap(),
            old
        );
        scores::save(&scores_file(&data), &[(SongKey(7), best(50))].into()).unwrap();
        let before = listing(&dir);
        carry_out(&data, &steps, &mut |_, _| {}).unwrap();
        assert_eq!(listing(&dir), before);
        let bests = scores::load(&scores_file(&data));
        assert_eq!((bests[&key].points, bests[&SongKey(7)].points), (1000, 50));
    }

    /// A text with tabs, new lines and back slashes goes on a plan's line
    /// and comes back.
    #[test]
    fn a_text_goes_on_a_line_of_the_plan() {
        let text = "a\tb\nC:\\music\\x\\n.flac\n";
        let step = Step::Bests("f".into(), text.into());
        let line = step.line();
        assert_eq!(line.matches('\n').count(), 1);
        assert_eq!(Step::parse(line.trim_end_matches('\n')), Some(step));
    }
    /// A file at the data folder's root kept apart goes to
    /// `unmatched/<its name>`, numbered where that is taken; once every
    /// numbered name is, an error rather than a start that never ends.
    #[test]
    fn a_file_kept_apart_gets_a_free_name_or_an_error() {
        use super::super::{free_place, NUMBERED};
        let dir = jodel_testkit::TempDir::new("rekey-own-apart");
        let data = dir.join("data");
        let from = data.join(WAITING);
        put(&from, b"new");
        let to = data.join(UNMATCHED).join(WAITING);
        assert_eq!(free_place(&data, &from, &to), Ok(to.clone()));
        put(&to, b"old");
        let numbered = |n: u32| PathBuf::from(format!("{}.{n}", to.display()));
        assert_eq!(free_place(&data, &from, &to), Ok(numbered(1)));
        // The same bytes there already (moved before a stop): that one.
        put(&numbered(1), b"new");
        assert_eq!(free_place(&data, &from, &to), Ok(numbered(1)));
        for n in 1..=NUMBERED {
            put(&numbered(n), b"taken");
        }
        assert!(free_place(&data, &from, &to).is_err());
    }
}
