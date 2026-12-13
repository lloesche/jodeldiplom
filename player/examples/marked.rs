//! The word timing against hand marks: the aligners' timings of a dataset
//! laid out as JamendoLyrics is (`set/dev.txt` and `set/held.txt`, a
//! recording key a line; `repo/lyrics/ID.txt`, its plain text, and
//! `ID.words.txt`, its words a line; `repo/annotations/words/ID.csv`, a
//! row `START,END,LINE_END` a word, after the header `word_start,word_end,
//! line_end`), scored against the hand-marked starts and ends with the one
//! scoring of the alignment tools (`alignment/score.rs`).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example marked -- export DATASET CAPTURES OUT [VERSION...]
//! cargo run --release -p jodeldiplom --example marked -- score DATASET REPORT PREDICTIONS...
//! ```
//!
//! `export` times every recording of both sets on its capture
//! (`CAPTURES/ID.bin`, the `jamendo` example's) with each installed aligner
//! of `VERSION` (all of them without), as the player times a text without
//! line times, and writes its predictions into `OUT/vVERSION`
//! (`marked/predictions.rs` says how). Only the plain text and the
//! captured evidence go in: no reference is read. A revision with other
//! aligners writes the same files with a small program of its own
//! (docs/alignment-benchmark.md).
//!
//! `score` reads the predictions in each folder `PREDICTIONS` (one
//! aligner's, every recording) against the hand marks and writes into
//! `REPORT`: `report.md`, the tables for the development and the held-out
//! set and both (signed start errors, + late: their median, mean and
//! percentiles, the shares within 50, 100 and 200 ms, the gross misses of a
//! second or more; the same of the ends; the start bias by a word's first
//! sound; each recording; by the aligner's confidence; the runs of
//! consecutive misses), and `scores.json`, the same scores as data. Every
//! folder must have timed the same captures of the same texts.
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

#[path = "marked/predictions.rs"]
mod predictions;
#[path = "alignment/score.rs"]
mod score;

use jodeldiplom::work::lyrics::aligners::INSTALLED;
use score::{Pair, Reference, Score, Sound, Spread, Within};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The dataset's two sets, in the order reports list them.
const SPLITS: [&str; 2] = ["dev", "held"];

/// The recording keys of `split`.
fn keys(dataset: &Path, split: &str) -> Result<Vec<String>> {
    Ok(
        fs::read_to_string(dataset.join("set").join(format!("{split}.txt")))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect(),
    )
}

/// Writes the predictions of the installed aligners of `versions` (all of
/// them for none) for every recording.
fn export(dataset: &Path, captures: &Path, out: &Path, versions: &[u32]) -> Result<()> {
    let aligners: Vec<_> = INSTALLED
        .iter()
        .filter(|a| versions.is_empty() || versions.contains(&a.version()))
        .collect();
    if aligners.is_empty() || aligners.len() < versions.len() {
        return Err(format!("not all of {versions:?} are installed").into());
    }
    let mut ids = Vec::new();
    for split in SPLITS {
        ids.extend(keys(dataset, split)?);
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(6);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                let (ids, aligners) = (&ids, &aligners);
                scope.spawn(move || -> std::result::Result<(), String> {
                    for id in ids.iter().skip(i).step_by(workers) {
                        for a in aligners {
                            let dir = out.join(format!("v{}", a.version()));
                            predictions::export(
                                dataset,
                                captures,
                                &dir,
                                id,
                                a.version(),
                                |bytes, text| {
                                    let c =
                                        jodeldiplom::work::lyrics::evidence::Capture::decode_bytes(
                                            bytes,
                                        )
                                        .map_err(|e| e.to_string())?;
                                    a.align(&c.recording(), text, None)
                                },
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        println!("{id}");
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .try_for_each(|h| h.join().map_err(|_| "a worker stopped".to_string())?)
    })?;
    Ok(())
}

/// A hand-marked word and one aligner's timing of it.
#[derive(Clone, Copy)]
struct Sample {
    pair: Pair,
    confidence: f64,
}

/// One aligner's predictions of a recording: its version, the capture's
/// fingerprint, and a sample a word.
struct Timed {
    maker: u32,
    capture: String,
    samples: Vec<Sample>,
}

/// The hand marks of recording `id`: a reference a word, and the
/// fingerprint of its text.
fn marks(dataset: &Path, id: &str) -> Result<(Vec<Reference>, String)> {
    let lyrics = dataset.join("repo/lyrics");
    let text = fs::read(lyrics.join(format!("{id}.txt")))?;
    let words = fs::read_to_string(lyrics.join(format!("{id}.words.txt")))?;
    let csv = fs::read_to_string(
        dataset
            .join("repo/annotations/words")
            .join(format!("{id}.csv")),
    )?;
    let mut rows = csv.lines();
    if rows.next() != Some("word_start,word_end,line_end") {
        return Err(format!("{id}: unexpected annotation header").into());
    }
    let rows: Vec<_> = rows.collect();
    let words: Vec<_> = words.lines().map(str::trim).collect();
    if rows.len() != words.len() {
        return Err(format!("{id}: {} marks for {} words", rows.len(), words.len()).into());
    }
    let mut references = Vec::new();
    for (row, word) in rows.iter().zip(words) {
        let mut fields = row.split(',');
        let mut time = || -> Result<f64> { Ok(fields.next().ok_or("short row")?.trim().parse()?) };
        let (start, end) = (time()?, time()?);
        if !start.is_finite() || !end.is_finite() || start < 0. || end < start {
            return Err(format!("{id}: invalid mark {row}").into());
        }
        references.push(Reference::marked(word, start, Some(end)));
    }
    Ok((references, predictions::fingerprint(&text)))
}

/// One aligner's predictions of recording `id` in `dir`, paired with
/// `references`; its text must be the one fingerprinted `text`.
fn timed(dir: &Path, id: &str, references: &[Reference], text: &str) -> Result<Timed> {
    let file = fs::read_to_string(dir.join(format!("{id}.tsv")))?;
    let mut rows = file.lines();
    let header: Vec<_> = rows.next().unwrap_or("").split('\t').collect();
    let [maker, capture, fingerprint] = header[..] else {
        return Err(format!("{}: no header", dir.display()).into());
    };
    if fingerprint != text {
        return Err(format!("{id}: {} timed another text", dir.display()).into());
    }
    let rows: Vec<_> = rows.collect();
    if rows.len() != references.len() {
        return Err(format!(
            "{id}: {} predictions for {} marks",
            rows.len(),
            references.len()
        )
        .into());
    }
    let time =
        |s: &str| -> Result<Option<f64>> { Ok(if s == "-" { None } else { Some(s.parse()?) }) };
    let mut samples = Vec::new();
    for (row, &reference) in rows.iter().zip(references) {
        let [start, end, confidence] = row.split('\t').collect::<Vec<_>>()[..] else {
            return Err(format!("{id}: bad row {row}").into());
        };
        samples.push(Sample {
            pair: Pair {
                reference,
                predicted: score::span(time(start)?, time(end)?),
            },
            confidence: confidence.parse()?,
        });
    }
    Ok(Timed {
        maker: maker.parse()?,
        capture: capture.into(),
        samples,
    })
}

/// Every aligner's predictions, by set and recording, in the folders'
/// order.
struct Results {
    /// Each folder's aligner, no two the same.
    makers: Vec<u32>,
    /// `(set, recording, a [`Timed`] a folder)`.
    songs: Vec<(&'static str, String, Vec<Timed>)>,
}

/// The predictions in `folders` of every recording, checked: each folder
/// one aligner's and no two the same one's, all of the same text and
/// capture.
fn read(dataset: &Path, folders: &[PathBuf]) -> Result<Results> {
    let mut makers: Vec<Option<u32>> = vec![None; folders.len()];
    let mut songs = Vec::new();
    for split in SPLITS {
        for id in keys(dataset, split)? {
            let (references, text) = marks(dataset, &id)?;
            let all = folders
                .iter()
                .map(|dir| timed(dir, &id, &references, &text))
                .collect::<Result<Vec<_>>>()?;
            for (t, maker) in all.iter().zip(&mut makers) {
                if *maker.get_or_insert(t.maker) != t.maker {
                    return Err(format!("{id}: a folder of more than one aligner").into());
                }
                if t.capture != all[0].capture {
                    return Err(format!("{id}: timed on different captures").into());
                }
            }
            songs.push((split, id, all));
        }
    }
    let makers: Vec<u32> = makers.into_iter().flatten().collect();
    if let Some(m) = makers
        .iter()
        .enumerate()
        .find_map(|(i, m)| makers[..i].contains(m).then_some(m))
    {
        return Err(format!("two folders of aligner {m}: score each aligner once").into());
    }
    Ok(Results { makers, songs })
}

/// The sets a report has tables for: each, then both.
const SETS: [(Option<&str>, &str); 3] =
    [(Some("dev"), "dev"), (Some("held"), "held"), (None, "all")];

/// The scores by aligner ([`key`]) and set ([`SETS`]).
type Scores = BTreeMap<String, BTreeMap<String, Score>>;

/// An aligner's key in [`Scores`] and `scores.json`: `vVERSION`.
fn key(maker: u32) -> String {
    format!("v{maker}")
}

impl Results {
    /// Aligner `k`'s samples in `split` (`None`: both), recording by recording.
    fn samples(&self, k: usize, split: Option<&str>) -> Vec<&[Sample]> {
        self.songs
            .iter()
            .filter(|s| split.is_none_or(|x| x == s.0))
            .map(|s| s.2[k].samples.as_slice())
            .collect()
    }

    /// Every aligner's score in every set.
    fn scores(&self) -> Scores {
        let mut scores = Scores::new();
        for (k, maker) in self.makers.iter().enumerate() {
            for (split, name) in SETS {
                scores
                    .entry(key(*maker))
                    .or_default()
                    .insert(name.into(), Score::of(&pairs(&self.samples(k, split))));
            }
        }
        scores
    }
}

fn pairs(samples: &[&[Sample]]) -> Vec<Pair> {
    samples
        .iter()
        .flat_map(|s| s.iter().map(|x| x.pair))
        .collect()
}

/// A table row of `cells`.
fn row(md: &mut String, cells: &[String]) {
    writeln!(md, "| {} |", cells.join(" | ")).unwrap();
}

/// A spread's `field` in signed milliseconds, or a dash for none.
fn cell(spread: Option<&Spread>, field: fn(&Spread) -> f64) -> String {
    spread.map_or("–".into(), |s| score::ms(field(s)))
}

/// A share (%) as a cell.
fn share(p: f64) -> String {
    format!("{p:.1}")
}

/// The start (and end) errors of every aligner in set `name`.
fn starts_table(md: &mut String, name: &str, makers: &[u32], scores: &Scores) {
    write!(md, "\n## {name}: starts\n\n| Maker | Words | Missing | Median | Mean | p5 | p25 | p75 | p95 | ≤50 ms % | ≤100 ms % | ≤200 ms % | ≥1 s | Primary misses | End median | End p5 / p95 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n").unwrap();
    for maker in makers {
        let s = &scores[&key(*maker)][name];
        let start = s.start.spread.as_ref();
        let end = s.end.as_ref().and_then(|e| e.spread.as_ref());
        let mut cells = vec![
            maker.to_string(),
            s.words.to_string(),
            s.missing().to_string(),
        ];
        let fields: [fn(&Spread) -> f64; 6] = [
            |x| x.median,
            |x| x.mean,
            |x| x.p5,
            |x| x.p25,
            |x| x.p75,
            |x| x.p95,
        ];
        for field in fields {
            cells.push(cell(start, field));
        }
        cells.extend(Within::ALL.map(|t| share(s.start.share(t))));
        cells.extend([
            s.start.gross.to_string(),
            s.misses.to_string(),
            cell(end, |x| x.median),
        ]);
        cells.push(format!(
            "{} / {}",
            cell(end, |x| x.p5),
            cell(end, |x| x.p95)
        ));
        row(md, &cells);
    }
}

/// The start bias of every aligner in set `name` by the words' first sound.
fn sounds_table(md: &mut String, name: &str, makers: &[u32], scores: &Scores) {
    write!(
        md,
        "\n## {name}: start by first sound\n\nMedian / mean (ms) and words.\n\n| Maker |"
    )
    .unwrap();
    for s in Sound::ALL {
        write!(md, " {} |", s.name()).unwrap();
    }
    writeln!(md, "\n|---|{}", "---:|".repeat(Sound::ALL.len())).unwrap();
    for maker in makers {
        let mut cells = vec![maker.to_string()];
        for spread in &scores[&key(*maker)][name].by_sound {
            cells.push(spread.map_or("–".into(), |b| {
                format!("{} / {} ({})", score::ms(b.median), score::ms(b.mean), b.n)
            }));
        }
        row(md, &cells);
    }
}

/// Every aligner's score of each recording.
fn recordings_table(md: &mut String, r: &Results) {
    md.push_str("\n## Each recording\n\n| Set | Recording | Maker | Words | Missing | Median | p5 | p95 | ≤100 ms % | ≥1 s |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (split, id, all) in &r.songs {
        for (t, maker) in all.iter().zip(&r.makers) {
            let s = Score::of(&pairs(&[&t.samples]));
            let start = s.start.spread.as_ref();
            let mut cells = vec![split.to_string(), id.clone(), maker.to_string()];
            cells.extend([s.words.to_string(), s.missing().to_string()]);
            cells.extend([
                cell(start, |x| x.median),
                cell(start, |x| x.p5),
                cell(start, |x| x.p95),
            ]);
            cells.extend([
                share(s.start.share(Within::Ms100)),
                s.start.gross.to_string(),
            ]);
            row(md, &cells);
        }
    }
}

/// Every aligner's valid predictions in both sets by its confidence.
fn confidence_table(md: &mut String, r: &Results) {
    md.push_str("\n## By the aligner's confidence (both sets)\n\nValid predictions only.\n\n| Maker | Confidence | Words | Median | ≤100 ms % | ≥1 s % |\n|---|---|---:|---:|---:|---:|\n");
    for (k, maker) in r.makers.iter().enumerate() {
        let all = r.samples(k, None);
        for bin in 0..5 {
            let subset: Vec<Pair> = all
                .iter()
                .flat_map(|s| s.iter())
                .filter(|x| x.pair.predicted.is_some())
                .filter(|x| ((x.confidence * 5.) as usize).min(4) == bin)
                .map(|x| x.pair)
                .collect();
            if subset.is_empty() {
                continue;
            }
            let s = Score::of(&subset);
            let range = format!("{:.1}–{:.1}", bin as f64 / 5., (bin + 1) as f64 / 5.);
            let gross = 100. * s.start.gross as f64 / s.words as f64;
            let median = cell(s.start.spread.as_ref(), |x| x.median);
            let within = share(s.start.share(Within::Ms100));
            let cells = [
                maker.to_string(),
                range,
                s.words.to_string(),
                median,
                within,
                share(gross),
            ];
            row(md, &cells);
        }
    }
}

/// Every aligner's runs of consecutive misses in both sets.
fn runs_table(md: &mut String, r: &Results) {
    md.push_str("\n## Runs of consecutive misses (both sets)\n\nIn the written order of one recording; a word not missed, or the recording's end, ends a run.\n\n| Maker | Misses | Alone | In runs | Runs | Longest |\n|---|---:|---:|---:|---:|---:|\n");
    for (k, maker) in r.makers.iter().enumerate() {
        let runs: Vec<usize> = r
            .samples(k, None)
            .iter()
            .flat_map(|s| s.split(|x| !x.pair.miss()).map(<[Sample]>::len))
            .filter(|&n| n > 0)
            .collect();
        let grouped: Vec<usize> = runs.iter().copied().filter(|&n| n > 1).collect();
        let cells = [
            maker.to_string(),
            runs.iter().sum::<usize>().to_string(),
            (runs.len() - grouped.len()).to_string(),
            grouped.iter().sum::<usize>().to_string(),
            grouped.len().to_string(),
            runs.iter().max().unwrap_or(&0).to_string(),
        ];
        row(md, &cells);
    }
}

/// The report of `r`, and its scores as data.
fn report(r: &Results) -> (String, Scores) {
    let mut md = String::from(
        "# Word timing against hand marks\n\nErrors are signed, the prediction minus the mark, in milliseconds: positive is late. The spread is over the words with a valid prediction; the shares within a threshold count every marked word, a missing or invalid prediction as a miss. Primary misses are the missing or invalid predictions and the starts a second or more off. A percentile is the sorted value at index round((n − 1) q), no interpolation.\n",
    );
    let scores = r.scores();
    for (_, name) in SETS {
        starts_table(&mut md, name, &r.makers, &scores);
        sounds_table(&mut md, name, &r.makers, &scores);
    }
    recordings_table(&mut md, r);
    confidence_table(&mut md, r);
    runs_table(&mut md, r);
    (md, scores)
}

fn score_all(dataset: &Path, out: &Path, folders: &[PathBuf]) -> Result<()> {
    if folders.is_empty() {
        return Err("no predictions to score".into());
    }
    let results = read(dataset, folders)?;
    let (md, data) = report(&results);
    durable::create_dir_all(out)?;
    durable::write_atomic(&out.join("report.md"), md.as_bytes())?;
    durable::write_atomic(&out.join("scores.json"), &serde_json::to_vec_pretty(&data)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    match args.as_slice() {
        [cmd, dataset, captures, out, versions @ ..] if cmd == Path::new("export") => {
            let versions = versions
                .iter()
                .map(|v| v.to_str().and_then(|v| v.parse().ok()).ok_or("not a version"))
                .collect::<std::result::Result<Vec<u32>, _>>()?;
            export(dataset, captures, out, &versions)
        }
        [cmd, dataset, out, folders @ ..] if cmd == Path::new("score") => score_all(dataset, out, folders),
        _ => Err("marked export DATASET CAPTURES OUT [VERSION...] | marked score DATASET REPORT PREDICTIONS...".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jodel_lyrics::Lyrics;

    /// A dataset of two recordings, one a set, with their hand marks.
    fn dataset(root: &Path) {
        let put = |path: &str, text: &str| {
            let file = root.join(path);
            durable::create_dir_all(file.parent().unwrap()).unwrap();
            durable::write_atomic(&file, text.as_bytes()).unwrap();
        };
        put("set/dev.txt", "a\n");
        put("set/held.txt", "b\n");
        put("repo/lyrics/a.txt", "the sun\n\nis up\n");
        put("repo/lyrics/a.words.txt", "the\nsun\nis\nup\n");
        put(
            "repo/annotations/words/a.csv",
            "word_start,word_end,line_end\n1.0,1.4,0\n1.5,2.0,1\n3.0,3.3,0\n3.5,4.0,1\n",
        );
        put("repo/lyrics/b.txt", "my way\n");
        put("repo/lyrics/b.words.txt", "my\nway\n");
        put(
            "repo/annotations/words/b.csv",
            "word_start,word_end,line_end\n0.5,0.9,0\n1.0,1.5,1\n",
        );
    }

    /// Recording `id`'s text timed at `times` (start, end; `None` untimed)
    /// by aligner `maker` on a capture of the bytes `capture`.
    fn predict(
        root: &Path,
        dir: &Path,
        (id, maker, capture): (&str, u32, &[u8]),
        times: &[Option<(f64, f64)>],
    ) {
        let text = fs::read_to_string(root.join(format!("repo/lyrics/{id}.txt"))).unwrap();
        let mut timed: Lyrics = predictions::transcript(&text);
        for (w, t) in timed.lines.iter_mut().flat_map(|l| &mut l.words).zip(times) {
            (w.start, w.end) = (t.map(|t| t.0), t.map(|t| t.1));
            w.confidence = 0.9;
        }
        durable::create_dir_all(dir).unwrap();
        let tsv = predictions::tsv(maker, capture, &text, &timed);
        durable::write_atomic(&dir.join(format!("{id}.tsv")), tsv.as_bytes()).unwrap();
    }

    /// Every recording timed by `maker` on the capture `capture`, each word
    /// `shift` (s) after its mark.
    fn predict_all(root: &Path, dir: &Path, maker: u32, capture: &[u8], shift: f64) {
        let a = [(1.0, 1.4), (1.5, 2.0), (3.0, 3.3), (3.5, 4.0)];
        let b = [(0.5, 0.9), (1.0, 1.5)];
        for (id, marks) in [("a", &a[..]), ("b", &b[..])] {
            let times: Vec<_> = marks.iter().map(|&(s, e)| Some((s + shift, e))).collect();
            predict(root, dir, (id, maker, capture), &times);
        }
    }

    #[test]
    fn hand_marks_score_signed_by_set() {
        let tmp = jodel_testkit::TempDir::new("marked-fixture");
        let root = tmp.join("dataset");
        dataset(&root);
        let (late, early) = (tmp.join("late"), tmp.join("early"));
        // Every start 0.2 s late, but one a second and a half, one untimed.
        let a = [Some((1.2, 1.5)), Some((1.7, 2.1)), Some((4.5, 4.6)), None];
        predict(&root, &late, ("a", 44, b"capture"), &a);
        predict(
            &root,
            &late,
            ("b", 44, b"capture"),
            &[Some((0.7, 0.9)), Some((1.2, 1.6))],
        );
        predict_all(&root, &early, 27, b"capture", -0.05);
        let out = tmp.join("report");
        score_all(&root, &out, &[late.clone(), early]).unwrap();
        let data: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("scores.json")).unwrap()).unwrap();
        let all = &data["v44"]["all"];
        assert_eq!(
            (all["words"].as_u64(), all["matched"].as_u64()),
            (Some(6), Some(5))
        );
        assert_eq!(
            (all["start"]["gross"].as_u64(), all["misses"].as_u64()),
            (Some(1), Some(2))
        );
        assert!((all["start"]["spread"]["median"].as_f64().unwrap() - 0.2).abs() < 1e-9);
        assert_eq!(data["v44"]["dev"]["words"], 4);
        let held = data["v27"]["held"]["start"]["spread"]["median"]
            .as_f64()
            .unwrap();
        assert!((held + 0.05).abs() < 1e-9);
        assert_eq!(data["v27"]["all"]["start"]["within"][0], 6);
        let report = fs::read_to_string(out.join("report.md")).unwrap();
        assert!(report.contains("| 44 | 6 | 1 | +200 |"), "{report}");
        // A folder that timed another text is refused.
        let tsv = late.join("b.tsv");
        let changed = fs::read_to_string(&tsv).unwrap().replacen('\t', "\tx", 2);
        durable::write_atomic(&tsv, changed.as_bytes()).unwrap();
        assert!(score_all(&root, &out, &[late]).is_err());
    }

    #[test]
    fn folders_must_share_captures_and_differ_in_aligner() {
        let tmp = jodel_testkit::TempDir::new("marked-checks");
        let root = tmp.join("dataset");
        dataset(&root);
        let out = tmp.join("report");
        let (one, two, other) = (tmp.join("one"), tmp.join("two"), tmp.join("other"));
        predict_all(&root, &one, 44, b"capture", 0.1);
        predict_all(&root, &two, 44, b"capture", -0.1);
        predict_all(&root, &other, 35, b"another capture", 0.);
        let refused =
            |folders: &[PathBuf]| score_all(&root, &out, folders).unwrap_err().to_string();
        assert!(refused(&[one.clone(), two]).contains("two folders of aligner 44"));
        assert!(refused(&[one.clone(), other]).contains("different captures"));
        assert!(score_all(&root, &out, &[one]).is_ok());
    }

    #[test]
    fn an_export_checks_its_key_text_and_timing() {
        let tmp = jodel_testkit::TempDir::new("marked-export");
        let root = tmp.join("dataset");
        dataset(&root);
        let captures = tmp.join("captures");
        durable::create_dir_all(&captures).unwrap();
        for id in ["a", "b"] {
            durable::write_atomic(&captures.join(format!("{id}.bin")), b"capture").unwrap();
        }
        let out = tmp.join("out");
        let export = |id: &str, align: &dyn Fn(&Lyrics) -> Lyrics| {
            predictions::export(&root, &captures, &out, id, 44, |_, text| Ok(align(text)))
                .map_err(|e| e.to_string())
        };
        let timed = |text: &Lyrics| {
            let mut l = text.clone();
            for (i, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
                (w.start, w.end) = (Some(i as f64), Some(i as f64 + 0.5));
            }
            l
        };
        export("a", &timed).unwrap();
        let tsv = fs::read_to_string(out.join("a.tsv")).unwrap();
        assert!(tsv.starts_with(&format!("44\t{}\t", predictions::fingerprint(b"capture"))));
        assert_eq!(tsv.lines().nth(4), Some("3\t3.5\t0"));
        for key in ["", "../a", "a\tb", "c:a"] {
            assert!(export(key, &timed)
                .unwrap_err()
                .contains("not a recording key"));
        }
        let changed = |text: &Lyrics| {
            let mut l = timed(text);
            l.lines[0].words[0].text = "a".into();
            l
        };
        assert!(export("a", &changed)
            .unwrap_err()
            .contains("changed the words"));
        durable::write_atomic(&root.join("repo/lyrics/b.words.txt"), b"my\nday\n").unwrap();
        assert!(export("b", &timed).unwrap_err().contains("word list"));
    }
}
