//! Frozen inputs and reproducible comparisons, outside the player's store.
use super::{body, Capture, Lyrics, Replay, Source};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
use xxhash_rust::xxh3::xxh3_128;
#[path = "audits.rs"]
mod audits;
#[path = "cases.rs"]
mod cases;
#[path = "changes.rs"]
mod changes;
#[path = "metrics.rs"]
mod metrics;
#[path = "review.rs"]
mod review;
#[path = "snapshot.rs"]
mod snapshot;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEED: &str = "jodel-bench-1";
fn hash(data: impl AsRef<[u8]>) -> String {
    format!("{:032x}", xxh3_128(data.as_ref()))
}
fn write(path: &Path, v: &impl Serialize) -> Result<()> {
    durable::write_atomic(path, &serde_json::to_vec_pretty(v)?)?;
    Ok(())
}
/// The text of `path`, which must still hash to `digest`.
fn read_checked(path: &Path, digest: &str) -> Result<String> {
    let text = fs::read_to_string(path)?;
    if hash(&text) != digest {
        return Err(format!("{} changed since it was compared", path.display()).into());
    }
    Ok(text)
}

#[derive(Serialize, Deserialize)]
struct Entry {
    id: String,
    title: String,
    artist: String,
    language: String,
    bpm: Option<u32>,
    seconds: f64,
    words: usize,
    holdout: bool,
    capture: PathBuf,
    digest: String,
    source: String,
    baseline: String,
}
#[derive(Serialize, Deserialize)]
struct Plan {
    schema: u32,
    seed: String,
    recordings: Vec<Entry>,
}
fn inputs(root: &Path, id: &str) -> PathBuf {
    root.join("inputs").join(id)
}
fn tempo(p: &Path) -> Option<u32> {
    let s = fs::read_to_string(p.join("beats.txt")).ok()?;
    let mut beats: Vec<u32> = s
        .lines()
        .find_map(|s| s.strip_prefix("beats "))?
        .split_whitespace()
        .skip(1)
        .filter_map(|s| s.parse().ok())
        .filter(|&b| b > 0)
        .collect();
    beats.sort_unstable();
    Some((600000. / f64::from(*beats.get(beats.len() / 2)?)).round() as u32)
}
fn ids(root: &Path) -> Result<Vec<String>> {
    let ids: Vec<_> = fs::read_to_string(root.join("songs.txt"))?
        .lines()
        .map(str::to_owned)
        .collect();
    if ids.is_empty()
        || ids
            .iter()
            .any(|id| id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        return Err("invalid snapshot keys".into());
    }
    Ok(ids)
}
fn capture_path(cache: &Path, id: &str) -> PathBuf {
    cache.join(format!("align-{id}-v1.bin"))
}

fn plan(root: &Path, cache: &Path, known: &[PathBuf]) -> Result<()> {
    let path = root.join("plan.json");
    if path.exists() {
        return Err("plan already frozen".into());
    }
    let cache = fs::canonicalize(cache)?;
    let mut recordings = Vec::new();
    for id in ids(root)? {
        let dir = inputs(root, &id);
        let info = fs::read_to_string(dir.join("info.txt"))?;
        let field = |k: &str| {
            info.lines()
                .find_map(|s| s.strip_prefix(k))
                .unwrap_or("")
                .trim()
                .to_owned()
        };
        let src = fs::read_to_string(dir.join("text.lrc"))?;
        let words = Lyrics::parse_text(body(&src), Source::Unknown)
            .words()
            .count();
        if words == 0 {
            continue;
        }
        let capture = capture_path(&cache, &id);
        let c = Capture::load(&capture)?;
        let stem = fs::read_to_string(dir.join("stem.txt"))?;
        let samples = super::voice_16k(jodel_playback::StemFile::open(Path::new(stem.trim()))?)?;
        if samples != c.voice {
            return Err(format!("capture and stem disagree for {id}").into());
        }
        recordings.push(Entry {
            id,
            title: field("Title:"),
            artist: field("Artist:"),
            language: c.transcript.language,
            bpm: tempo(&dir),
            seconds: c.voice.len() as f64 / 16000.,
            words,
            holdout: false,
            digest: hash(fs::read(&capture)?),
            source: hash(src),
            baseline: hash(fs::read(dir.join("baseline.lrc"))?),
            capture,
        });
    }
    split(&mut recordings, known);
    let count = recordings.iter().filter(|e| e.holdout).count();
    println!("{} development, {count} held out", recordings.len() - count);
    write(
        &path,
        &Plan {
            schema: 1,
            seed: SEED.into(),
            recordings,
        },
    )
}

// Balance the initial sample across language and word density. Never put
// an artist on both sides or reuse a known development recording for testing.
fn split(entries: &mut [Entry], known: &[PathBuf]) {
    let group = |e: &Entry| {
        if e.artist.is_empty() {
            e.id.clone()
        } else {
            e.artist.to_lowercase()
        }
    };
    let mut used = std::collections::BTreeSet::new();
    for e in entries
        .iter()
        .filter(|e| known.iter().any(|k| k == Path::new(&e.id)))
    {
        used.insert(group(e));
    }
    let mut bins = std::collections::BTreeMap::new();
    for e in entries.iter() {
        bins.entry((
            e.language.clone(),
            (e.words as f64 / e.seconds.max(1.) * 2.).min(6.) as u32,
        ))
        .or_insert_with(Vec::new)
        .push((hash(format!("{SEED}{}", e.id)), group(e)));
    }
    for bin in bins.values_mut() {
        bin.sort();
    }
    let goal = (entries.len() + 2) / 5;
    let mut n = 0;
    while n < goal {
        let mut available = false;
        for bin in bins.values_mut() {
            if let Some((_, g)) = bin.pop() {
                available = true;
                if !used.insert(g.clone()) {
                    continue;
                }
                let size = entries.iter().filter(|e| group(e) == g).count();
                if n + size > goal {
                    continue;
                }
                for e in entries.iter_mut().filter(|e| group(e) == g) {
                    e.holdout = true;
                }
                n += size;
                if n >= goal {
                    break;
                }
            }
        }
        if !available {
            break;
        }
    }
}
fn load(root: &Path) -> Result<(Plan, String)> {
    let data = fs::read(root.join("plan.json"))?;
    let plan: Plan = serde_json::from_slice(&data)?;
    if plan.schema != 1 || plan.seed != SEED {
        return Err("incompatible plan".into());
    }
    Ok((plan, hash(data)))
}
fn name(p: &Path) -> Result<&str> {
    p.to_str()
        .filter(|s| {
            *s != "cached"
                && !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
        .ok_or_else(|| "use a simple run name".into())
}
fn capture(e: &Entry) -> Result<Capture> {
    if hash(fs::read(&e.capture)?) != e.digest {
        return Err(format!("changed capture {}", e.id).into());
    }
    Ok(Capture::load(&e.capture)?)
}
#[derive(Serialize, Deserialize)]
struct Run {
    schema: u32,
    plan: String,
    revision: String,
    binary: String,
    timing: u32,
    speech: String,
    recogniser: String,
    baseline: String,
    holdout: bool,
    transforms: bool,
}

/// The baseline timing of recording `id` in a run against `baseline` (a
/// run's [`Run::baseline`]): the frozen cached one, or a prior run's.
fn baseline_lrc(root: &Path, baseline: &str, id: &str) -> PathBuf {
    if baseline == "cached" {
        inputs(root, id).join("baseline.lrc")
    } else {
        root.join("runs").join(baseline).join(format!("{id}.lrc"))
    }
}

/// A recording's row in a run's report, as far as later commands check it
/// (the rest of [`metrics::Row`] is for reading): the digests of the
/// baseline it was compared against and of its output.
#[derive(Deserialize)]
struct Done {
    id: String,
    reference: String,
    output: String,
}

/// A complete run on the frozen plan, opened for a later command.
struct Opened {
    plan: Plan,
    run: Run,
    dir: PathBuf,
    done: Vec<Done>,
}

/// The complete run `label` on the frozen plan, on the held-out recordings
/// if `holdout`, else on the development ones.
fn open(root: &Path, label: &str, holdout: bool) -> Result<Opened> {
    let (plan, digest) = load(root)?;
    let dir = root.join("runs").join(label);
    let run: Run = serde_json::from_slice(&fs::read(dir.join("run.json"))?)?;
    if run.plan != digest || run.holdout != holdout {
        let set = if holdout { "held-out" } else { "development" };
        return Err(format!("{label} is not a run on this plan's {set} set").into());
    }
    let report = dir.join("report.json");
    if !report.is_file() {
        return Err(format!("{label} is not complete").into());
    }
    let done = serde_json::from_slice(&fs::read(report)?)?;
    Ok(Opened {
        plan,
        run,
        dir,
        done,
    })
}

impl Opened {
    /// The plan's entry for a recording of the run.
    fn entry(&self, id: &str) -> Result<&Entry> {
        self.plan
            .recordings
            .iter()
            .find(|e| e.id == id && e.holdout == self.run.holdout)
            .ok_or_else(|| format!("{id} is not in the run's set").into())
    }

    /// The baseline and the output the run compared for `done`, both
    /// checked against their digests.
    fn takes(&self, root: &Path, done: &Done) -> Result<(String, String)> {
        Ok((
            read_checked(
                &baseline_lrc(root, &self.run.baseline, &done.id),
                &done.reference,
            )?,
            read_checked(&self.dir.join(format!("{}.lrc", done.id)), &done.output)?,
        ))
    }
}

fn run(root: &Path, label: &Path, options: &[PathBuf]) -> Result<()> {
    let (plan, digest) = load(root)?;
    let dir = root.join("runs").join(name(label)?);
    let mut base = None;
    let mut holdout = false;
    let mut transforms = true;
    for flag in options {
        match flag.to_str() {
            Some("--holdout") => holdout = true,
            Some("--quick") => transforms = false,
            _ if base.is_none() => base = Some(name(flag)?),
            _ => return Err("expected one baseline run".into()),
        }
    }
    let prior = base.map(|b| open(root, b, holdout)).transpose()?;
    let revision = option_env!("JODEL_BENCH_REV").unwrap_or("unversioned");
    let identify = |m: jodel_lyrics::Maker| format!("{}@{}", m.name, m.version);
    let meta = Run {
        schema: 1,
        plan: digest,
        revision: revision.into(),
        binary: hash(fs::read(std::env::current_exe()?)?),
        timing: jodel_lyrics::VERSION,
        speech: identify(super::speech::maker()),
        recogniser: identify(jodeldiplom::work::lyrics::timer::asr_maker()),
        baseline: base.unwrap_or("cached").into(),
        holdout,
        transforms,
    };
    let stamp = dir.join("run.json");
    if dir.exists() {
        if fs::read(&stamp)? != serde_json::to_vec_pretty(&meta)? {
            return Err("run name taken, choose a new one".into());
        }
    } else {
        durable::create_dir_all(&dir)?;
        write(&stamp, &meta)?;
    }
    let songs: Vec<_> = plan
        .recordings
        .iter()
        .filter(|e| e.holdout == holdout)
        .collect();
    if songs.is_empty() {
        return Err("empty split".into());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);

    let job = |e: &&Entry| -> Result<metrics::Row> {
        let file = dir.join(format!("{}.json", e.id));
        let out = dir.join(format!("{}.lrc", e.id));
        let src = read_checked(&inputs(root, &e.id).join("text.lrc"), &e.source)?;
        let expected = match &prior {
            None => &e.baseline,
            Some(prior) => {
                &prior
                    .done
                    .iter()
                    .find(|r| r.id == e.id)
                    .ok_or("missing baseline recording")?
                    .output
            }
        };
        let old = read_checked(&baseline_lrc(root, &meta.baseline, &e.id), expected)?;
        let c = capture(e)?;
        if file.exists() {
            let row: metrics::Row = serde_json::from_slice(&fs::read(&file)?)?;
            if row.output != hash(fs::read(&out)?) || row.reference != hash(&old) {
                return Err("changed run data".into());
            }
            return Ok(row);
        }
        let baseline = Lyrics::parse(body(&old), Source::Unknown);
        let (prepared, fit, obs) = c.prepare_text(body(&src));
        let aligned = c.decode(&prepared, &obs);
        let text = aligned.to_lrc();
        durable::write_atomic(&out, text.as_bytes())?;
        let mut row = metrics::compare(
            e,
            &c,
            &baseline,
            &aligned,
            fit.map(|f| f.percent),
            hash(text),
            hash(old),
        );
        if transforms {
            row.transforms = changes::evaluate(&c, &prepared, &obs, &aligned);
        }
        write(&file, &row)?;
        println!("{} finished", e.id);
        Ok(row)
    };
    let rows = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                let songs = &songs;
                let job = &job;
                scope.spawn(move || {
                    songs
                        .iter()
                        .skip(i)
                        .step_by(workers)
                        .map(|e| job(e).map_err(|err| format!("{} {err}", e.id)))
                        .collect::<std::result::Result<Vec<_>, _>>()
                })
            })
            .collect();
        let mut rows = Vec::new();
        for h in handles {
            rows.extend(h.join().map_err(|_| "worker stopped".to_string())??);
        }
        Ok::<_, String>(rows)
    })?;
    metrics::report(&dir, &meta, rows)
}
pub(super) fn dispatch(args: &[PathBuf]) -> Result<()> {
    match args {
        [cmd, data, root] if cmd == Path::new("freeze") => snapshot::freeze(data, root)?,
        [cmd, root, models, cache] if cmd == Path::new("capture") => {
            durable::create_dir_all(cache)?;
            for id in ids(root)? {
                let target = capture_path(cache, &id);
                if target.exists() {
                    continue;
                }
                let stem = fs::read_to_string(inputs(root, &id).join("stem.txt"))?;
                println!("Capturing {id}");
                super::record(models, Path::new(stem.trim()), &target)?;
            }
        }
        [cmd, root, cache, known @ ..] if cmd == Path::new("plan") => plan(root, cache, known)?,
        [cmd, root, label, options @ ..] if cmd == Path::new("run") => run(root, label, options)?,
        [cmd, root, label] if cmd == Path::new("review") => review::build(root, name(label)?)?,
        [cmd, root, label] if cmd == Path::new("score") => review::score(root, name(label)?)?,
        [cmd, root, label] if cmd == Path::new("cases") => cases::evaluate(root, name(label)?)?,
        [cmd,root,out,labels @ ..] if cmd==Path::new("pack")=>audits::pack(root,out,labels)?,
        [cmd,data,out,run @ ..] if cmd==Path::new("audits") && run.len()<=1=>audits::export(data,out,run.first().map(PathBuf::as_path))?,
        _ => return Err(
            "bench freeze|capture|plan|run|review|score|cases|pack|audits (see docs/alignment-benchmark.md)"
                .into(),
        ),
    }
    Ok(())
}
