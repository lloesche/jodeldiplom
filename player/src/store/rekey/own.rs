//! The user's own records still named by a song's path, taken over with
//! the rest of the old layout and by its rules:
//!
//! - **The best scores** ([`crate::store::scores`] versions 1 and 2): each
//!   line's path is hashed through the songs and the line written under
//!   its key into `scores.txt` (two paths of the same file: the higher
//!   score kept). A line whose song is not found stays as it is, in
//!   version 2: while a disk is waited for, in [`WAITING`] in the data
//!   folder (read again at each start); then in `unmatched/`[`WAITING`].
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

use super::{root, Step, UNMATCHED};
use crate::store::grids;
use crate::store::scores::{self, Bests, OldBests};
use crate::store::song::{self, Songs};

/// The best scores whose song waits for its disk, in version 2, in the data
/// folder; and the name of those never found, in `unmatched/`.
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

/// What was found of the user's own records by path.
pub struct Own {
    /// The scores taken over, by key (none: no old scores).
    keyed: Option<Bests>,
    /// The scores whose song was not found, by path.
    left: OldBests,
    /// Each old grid whose song was found, and where it goes.
    grids: Vec<(PathBuf, PathBuf)>,
    /// The old grids whose song was not found.
    stray: Vec<PathBuf>,
    /// Whether a song's disk is waited for.
    pub waits: bool,
}

impl Own {
    /// The old scores in `data` and grids in `settings`, their songs found
    /// through `songs`, waiting for a song's disk where `may_wait`, telling
    /// `progress` the records looked at and in all.
    pub fn look(
        data: &Path,
        settings: &Path,
        songs: &Songs,
        (may_wait, progress): (bool, &mut dyn FnMut(usize, usize)),
    ) -> Own {
        let old = old_scores(&scores_file(data));
        let waiting = old_scores(&data.join(WAITING));
        let keyed = (old.is_some() || waiting.is_some()).then(Bests::new);
        let lines: Vec<(String, scores::Best)> = old.into_iter().chain(waiting).flatten().collect();
        let files = files_in(&settings.join(grids::OLD));
        let (scored, all) = (lines.len(), lines.len() + files.len());
        let mut own = Own {
            keyed,
            left: OldBests::new(),
            grids: Vec::new(),
            stray: Vec::new(),
            waits: false,
        };
        let wait = |path: &Path| may_wait && !root(path).exists();
        for (k, (path, best)) in lines.into_iter().enumerate() {
            progress(k, all);
            match (songs.find(Path::new(&path)), own.keyed.as_mut()) {
                (Some(key), Some(keyed)) => scores::raise(keyed, key, best),
                _ => {
                    own.waits |= wait(Path::new(&path));
                    scores::raise(&mut own.left, path, best);
                }
            }
        }
        for (k, file) in files.into_iter().enumerate() {
            progress(scored + k, all);
            let track = fs::read_to_string(&file)
                .ok()
                .and_then(|t| grids::old_key(&t));
            // Its track as it was kept for (its size another: not its grid).
            let folder = track.and_then(|(path, size)| match fs::metadata(&path) {
                Ok(meta) => (meta.len() == size).then(|| songs.folder(&path)).flatten(),
                Err(_) => {
                    own.waits |= wait(&path);
                    None
                }
            });
            match folder {
                Some(folder) => own.grids.push((file, folder.join(song::GRID))),
                None => own.stray.push(file),
            }
        }
        progress(all, all);
        own
    }

    /// The steps of taking them over into `data`; what no song was found
    /// for left where it is while a disk is `waiting`, else kept apart.
    pub fn steps(self, data: &Path, waiting: bool, steps: &mut Vec<Step>) {
        let apart = data.join(UNMATCHED);
        let aside = |file: &Path| {
            apart
                .join(grids::OLD)
                .join(file.file_name().unwrap_or_default())
        };
        for (from, to) in self.grids {
            let kept = aside(&from);
            steps.push(Step::Keep(from, to, kept));
        }
        if let Some(keyed) = self.keyed {
            steps.push(Step::Bests(scores_file(data), scores::to_text(&keyed)));
            let waits = data.join(WAITING);
            if waiting && !self.left.is_empty() {
                steps.push(Step::Put(waits, scores::old_text(&self.left)));
            } else {
                if !self.left.is_empty() {
                    let file = apart.join(WAITING);
                    let mut all = old_scores(&file).unwrap_or_default();
                    for (path, best) in self.left {
                        scores::raise(&mut all, path, best);
                    }
                    steps.push(Step::Put(file, scores::old_text(&all)));
                }
                // Every line of it taken over, or kept apart.
                steps.push(Step::Drop(waits));
            }
        }
        if !waiting {
            for file in self.stray {
                let to = aside(&file);
                let again = to.with_extension("txt.again");
                steps.push(Step::Keep(file, to, again));
            }
        }
    }
}

/// The files in `dir`, in order.
fn files_in(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = (fs::read_dir(dir).into_iter().flatten().flatten())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::super::tests::on_a_missing_disk;
    use super::super::{carry_out, plan, run, WAITED};
    use super::*;
    use crate::store::scores::Best;
    use crate::store::song::SongKey;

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

    /// An old grid kept for the track at `path` of `size` bytes, as version
    /// 1 named and wrote it, in `settings`.
    fn old_grid(settings: &Path, path: &Path, size: u64) -> PathBuf {
        let key = format!("{} {size}", path.display());
        let file =
            (settings.join(grids::OLD)).join(format!("{}.txt", crate::store::cache::name(&key)));
        let text = format!(
            "jodeldiplom-cache grid 1 by x\njodel-grid 1\nkey {key}\nbeats 1 1\ndownbeats 0\n"
        );
        put(&file, text.as_bytes());
        file
    }

    /// Every file under `dir` but the index, and what it holds.
    fn listing(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        (super::super::files_under(dir).into_iter())
            .filter(|f| f.file_name().is_some_and(|n| n != song::INDEX))
            .map(|f| (f.clone(), fs::read(&f).unwrap()))
            .collect()
    }

    /// Old scores (A twice under two paths, B, one gone from a disk that is
    /// there, one on a disk not there) and grids (A's, B's at another size,
    /// the missing disk's): A and B taken over at the first start, the rest
    /// waited for; repeated, the same; once the wait is over, kept apart.
    /// Then A moved and renamed keeps its best and grid, and the caches
    /// forgotten leave both.
    #[test]
    fn old_scores_and_grids_are_keyed_once_and_the_rest_waits() {
        let dir = jodel_testkit::TempDir::new("rekey-own");
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let [a, copy, b] =
            ["music/a.flac", "music/a copy.flac", "music/b.flac"].map(|n| dir.join(n));
        put(&a, b"song a");
        put(&copy, b"song a");
        put(&b, b"song b");
        let (gone, missing) = (dir.join("music/gone.flac"), on_a_missing_disk());
        let old: OldBests = [
            (a.display().to_string(), best(1000)),
            (copy.display().to_string(), best(2000)),
            (b.display().to_string(), best(500)),
            (gone.display().to_string(), best(300)),
            (missing.display().to_string(), best(700)),
        ]
        .into();
        put(&scores_file(&data), scores::old_text(&old).as_bytes());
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
            assert_eq!(bests.len(), 2, "start {start}");
            assert_eq!((bests[&key_a].points, bests[&key_b].points), (2000, 500));
            let waits = old_scores(&data.join(WAITING)).unwrap();
            let mut names: Vec<&String> = waits.keys().collect();
            names.sort();
            let mut expected = [gone.display().to_string(), missing.display().to_string()];
            expected.sort();
            assert_eq!(names, expected.iter().collect::<Vec<_>>());
            assert!(grids::load(fa.parent().unwrap()).is_some() && !a_grid.exists());
            assert!(b_grid.is_file() && missing_grid.is_file(), "they wait");
            assert!(!data.join(UNMATCHED).exists());
            assert!(super::super::needed(&data, &settings));
        }
        // The wait over: what no song was found for kept apart, as it was.
        put(&data.join(WAITED), b"0 1\n");
        run(&data, &settings, &songs, &mut |_, _| {});
        assert!(!super::super::needed(&data, &settings) && !settings.join(grids::OLD).exists());
        let apart = old_scores(&data.join(UNMATCHED).join(WAITING)).unwrap();
        assert_eq!(apart.len(), 2);
        assert_eq!(apart[&missing.display().to_string()].points, 700);
        let apart_grids = data.join(UNMATCHED).join(grids::OLD);
        assert!(apart_grids.join(b_grid.file_name().unwrap()).is_file());
        assert!(apart_grids
            .join(missing_grid.file_name().unwrap())
            .is_file());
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
    /// grid fixed in between wins, the old one kept apart.
    #[test]
    fn the_take_over_of_scores_and_grids_is_repeatable() {
        let dir = jodel_testkit::TempDir::new("rekey-own-again");
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let a = dir.join("music/a.flac");
        put(&a, b"song a");
        let old: OldBests = [(a.display().to_string(), best(1000))].into();
        put(&scores_file(&data), scores::old_text(&old).as_bytes());
        let a_grid = old_grid(&settings, &a, 6);
        let songs = Songs::open(data.join(song::SONGS));
        let (steps, waits) = plan(&data, &settings, &songs, (true, &mut |_, _| {}));
        assert!(!waits);
        let key = SongKey::of(b"song a");
        // Half done: the grid there already (fixed since).
        let fixed = songs.folder_of(key).join(song::GRID);
        put(&fixed, b"fixed since");
        carry_out(&steps, &mut |_, _| {}).unwrap();
        assert_eq!(fs::read(&fixed).unwrap(), b"fixed since");
        let kept = data
            .join(UNMATCHED)
            .join(grids::OLD)
            .join(a_grid.file_name().unwrap());
        assert!(kept.is_file() && !a_grid.exists());
        scores::save(&scores_file(&data), &[(SongKey(7), best(50))].into()).unwrap();
        let before = listing(&dir);
        carry_out(&steps, &mut |_, _| {}).unwrap();
        assert_eq!(listing(&dir), before);
        let bests = scores::load(&scores_file(&data));
        assert_eq!((bests[&key].points, bests[&SongKey(7)].points), (1000, 50));
    }

    /// A text with tabs, new lines and back slashes goes on a plan's line
    /// and comes back.
    #[test]
    fn a_text_goes_on_a_line_of_the_plan() {
        let text = "a\tb\nC:\\music\\x\\n.flac\n";
        let step = Step::Put("f".into(), text.into());
        let line = step.line();
        assert_eq!(line.matches('\n').count(), 1);
        assert_eq!(Step::parse(line.trim_end_matches('\n')), Some(step));
    }
}
