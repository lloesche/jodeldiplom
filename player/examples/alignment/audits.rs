//! Private listening packs and human references from the player.
use super::{body, fs, inputs, load, name, open, read_checked, write, Lyrics, Result, Source};
use crate::{pairing::against, score::Score};
use jodeldiplom::work::lyrics::{edits, versions};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Build a read-only comparison library in a player's data folder
/// `destination` (`Jodeldiplom Data`): the player reads it there
/// ([`versions::PACK`]), a [`versions::Takes`] file a song.
pub(super) fn pack(root: &Path, destination: &Path, labels: &[PathBuf]) -> Result<()> {
    let (plan, _) = load(root)?;
    let runs = labels
        .iter()
        .map(|label| open(root, name(label)?, false))
        .collect::<Result<Vec<_>>>()?;
    let dir = destination.join(versions::PACK);
    if dir.exists() {
        return Err("the data folder has a comparison pack already".into());
    }
    durable::create_dir_all(&dir)?;
    let mut count = 0;
    for e in plan.recordings.iter().filter(|e| !e.holdout) {
        let s = read_checked(&inputs(root, &e.id).join("baseline.lrc"), &e.baseline)?;
        let mut timings = vec![body(&s).to_string()];
        for run in &runs {
            let done = run
                .done
                .iter()
                .find(|r| r.id == e.id)
                .ok_or("missing comparison")?;
            timings.push(read_checked(
                &run.dir.join(format!("{}.lrc", e.id)),
                &done.output,
            )?);
        }
        write(
            &dir.join(format!("{}.json", e.id)),
            &versions::Takes::new(timings),
        )?;
        count += 1;
    }
    println!("{count} recordings with {} takes", 1 + runs.len());
    Ok(())
}

/// A take of a song scored against its saved audit.
#[derive(Serialize)]
struct Scored {
    song: String,
    maker: String,
    /// The take's lead words the audit lacks.
    extra_words: usize,
    score: Score,
}
fn scored(id: &str, reference: &Lyrics, take: &Lyrics) -> Scored {
    let paired = against(reference, take);
    Scored {
        song: id.into(),
        maker: (take.timing.origin.aligner())
            .map_or_else(|| "unknown".into(), |m| format!("{}@{}", m.name, m.version)),
        extra_words: paired.added(),
        score: Score::of(&paired.pairs),
    }
}

/// The user's audits as one dataset file for training and measuring,
/// `audits.jsonl` in `out` (a new folder): every audited record of the
/// player's data folder `data`, one a line, with its music file's path
/// where the songs' index knows it ([`edits::audits`],
/// [`edits::dataset_line`]); saved songs and older players' edits are not
/// audits. With `run`, `scores.json` scores the run's take of each song
/// against its audit's lines.
pub(super) fn export(data: &Path, out: &Path, run: Option<&Path>) -> Result<()> {
    if out.exists() {
        return Err("choose a fresh reference folder".into());
    }
    durable::create_dir_all(out)?;
    let songs = data.join(jodeldiplom::store::song::SONGS);
    let records = edits::audits(&songs)?;
    let paths = paths(&songs);
    let mut lines = String::new();
    let mut scores = vec![];
    for record in &records {
        let id = &record.audio.key;
        lines += &edits::dataset_line(record, paths.get(id).map(PathBuf::as_path));
        if let Some(run) = run {
            let path = run.join(format!("{id}.lrc"));
            if path.try_exists()? {
                let reference = record.audit_lyrics().ok_or("an audit with no lines")?;
                let take = Lyrics::parse(body(&fs::read_to_string(path)?), Source::Unknown);
                scores.push(scored(id, &reference, &take));
            }
        }
    }
    durable::write_atomic(&out.join("audits.jsonl"), lines.as_bytes())?;
    write(&out.join("scores.json"), &scores)?;
    println!("{} audited songs, {} scored", records.len(), scores.len());
    Ok(())
}

/// The music files the songs' index in `songs` knows, by their keys
/// (none where it cannot be read).
fn paths(songs: &Path) -> std::collections::HashMap<String, PathBuf> {
    use jodeldiplom::store::{cache, song};
    let text = fs::read_to_string(songs.join(song::INDEX)).unwrap_or_default();
    let known = cache::SONG_INDEX
        .body(&text)
        .and_then(song::parse_index)
        .map(|(_, known)| known)
        .unwrap_or_default();
    known
        .into_iter()
        .map(|(path, (_, key))| (key.hex(), path))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use jodel_lyrics::Hand;
    #[test]
    fn export_writes_every_audit_a_line_and_pairs_runs_by_recording_key() {
        use jodeldiplom::store::song;
        let dir = jodel_testkit::TempDir::new("reference-export");
        let data = dir.join("data");
        let key = "1234567890abcdef1234567890abcdef";
        let folder = data.join("songs/12/34").join(key);
        let text = "[00:01.00]<00:01.00>red <00:02.00>green<00:03.00>";
        let mut reference = Lyrics::parse(text, Source::Unknown);
        // Saved, not audited: not in the dataset.
        let other = folder.with_file_name("1234567890abcdef1234567890abcdff");
        let hand = |l: &Lyrics, status| {
            let mut l = l.clone();
            l.timing.origin = l.timing.origin.confirmed(status);
            l
        };
        edits::keep(&other, &hand(&reference, Hand::Saved), None, 1).unwrap();
        reference.lines[0].words[1].pin_to(2.4, 3.);
        let reference = hand(&reference, Hand::Audited);
        edits::keep(&folder, &reference, Some(3.5), 2).unwrap();
        let mut known = std::collections::HashMap::new();
        let song_key = song::SongKey(u128::from_str_radix(key, 16).unwrap());
        known.insert(PathBuf::from("/music/a.flac"), (7, song_key));
        let index = song::index_text(&known, None);
        durable::write_atomic(&data.join("songs").join(song::INDEX), index.as_bytes()).unwrap();
        let run = dir.join("run");
        durable::create_dir_all(&run).unwrap();
        durable::write_atomic(&run.join(format!("{key}.lrc")), text.as_bytes()).unwrap();
        let out = dir.join("out");
        export(&data, &out, Some(&run)).unwrap();
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
        let jsonl = fs::read_to_string(out.join("audits.jsonl")).unwrap();
        assert_eq!(jsonl.lines().count(), 1);
        let line = jsonl.lines().next().unwrap();
        let read: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(read["path"], "/music/a.flac");
        assert_eq!(read["audio"]["key"], key);
        let record: edits::Record = serde_json::from_str(line).unwrap();
        assert_eq!(record.lyrics().confirmed(), reference.confirmed());
        let scores: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("scores.json")).unwrap()).unwrap();
        assert_eq!(scores[0]["score"]["words"], 2);
        assert_eq!(scores[0]["score"]["start"]["within"][1], 1);
        assert_eq!(scores[0]["extra_words"], 0);
    }
}
