//! Offline listening sets. The answer key stays out of the review page.
use super::{body, capture, fs, hash, open, write, Lyrics, Result, Source};
use crate::{
    pairing::{lead, pairs},
    pcm16,
    score::{self, Pair, Reference, Score, Sound},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

#[derive(Serialize, Deserialize)]
struct Trial {
    id: String,
    song: String,
    /// The seeded control: picked by seed alone, never by disagreement.
    random: bool,
    offset: f64,
    flip: bool,
    // Baseline and candidate positions in the complete lead sequence.
    words: Vec<(usize, usize)>,
    /// The words' texts, for their first sounds (none in older keys).
    #[serde(default)]
    texts: Vec<String>,
    focus: usize,
    old: Vec<[f64; 2]>,
    new: Vec<[f64; 2]>,
}
#[derive(Serialize, Deserialize)]
struct Key {
    session: String,
    trials: Vec<Trial>,
}
#[derive(Serialize)]
struct Clip {
    id: String,
    title: String,
    words: Vec<String>,
    focus: usize,
    audio: String,
    a: Vec<[f64; 2]>,
    b: Vec<[f64; 2]>,
}
fn rank(seed: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(seed.as_bytes())
}

/// Up to four trials, non-overlapping, from `candidates` in order (the
/// seeded control first), each made by `make` or rejected by it (`None`).
/// Which is the control is decided here alone and handed to `make`: the
/// first candidate or none, as no later trial takes a rejected one's place.
fn pick<C>(
    candidates: impl IntoIterator<Item = C>,
    mut make: impl FnMut(C, bool) -> Option<Trial>,
) -> Vec<Trial> {
    let mut trials: Vec<Trial> = Vec::new();
    for (n, c) in candidates.into_iter().enumerate() {
        let Some(trial) = make(c, n == 0) else {
            continue;
        };
        if trials.iter().any(|t| (t.offset - trial.offset).abs() < 8.) {
            continue;
        }
        trials.push(trial);
        if trials.len() == 4 {
            break;
        }
    }
    trials
}

fn select(song: &str, old: &Lyrics, new: &Lyrics, duration: f64) -> Vec<Trial> {
    let a = lead(old);
    let b = lead(new);
    let matches = pairs(&a, &b);
    let mut candidates = Vec::new();
    for (k, &(i, j)) in matches.iter().enumerate() {
        let (Some((x, y)), Some((u, v))) = (a[i].start.zip(a[i].end), b[j].start.zip(b[j].end))
        else {
            continue;
        };
        if y <= x || v <= u || (x - u).abs() > 4. || x.min(u) < 0. || y.max(v) > duration {
            continue;
        }
        let seed = rank(&format!("{song}-{i}"));
        let disagreement = (x - u).abs().max((y - v).abs() / 2.);
        let priority = (disagreement * 1000.).round() as u32
            + ((1. - b[j].confidence.clamp(0., 1.)) * 100.) as u32;
        candidates.push((seed, priority, k, (x + u) * 0.5));
    }
    // Reserve one seeded random control before looking for disagreement.
    candidates.sort_by_key(|t| t.0);
    if candidates.is_empty() || duration < 8. {
        return Vec::new();
    }
    candidates[1..].sort_by_key(|t| std::cmp::Reverse(t.1));
    pick(candidates, |(seed, _, k, mid), random| {
        let start = ((mid - 4. + (seed % 1800) as f64 / 1000. - 0.9).clamp(0., duration - 8.)
            * 100.)
            .floor()
            / 100.;
        let mut trial = Trial {
            id: hash(format!("{song}-{k}-{start}")),
            song: song.to_owned(),
            random,
            offset: start,
            flip: rank(&format!("order-{song}-{k}")) % 2 == 1,
            words: vec![],
            texts: vec![],
            focus: 0,
            old: vec![],
            new: vec![],
        };
        for &(i, j) in &matches {
            let (Some((x, y)), Some((u, v))) = (a[i].start.zip(a[i].end), b[j].start.zip(b[j].end))
            else {
                continue;
            };
            if x.min(u) < start || x.max(u) > start + 7.9 || x >= y || u >= v {
                continue;
            }
            if (i, j) == matches[k] {
                trial.focus = trial.words.len();
            }
            trial.words.push((i, j));
            trial.texts.push(a[i].text.clone());
            trial.old.push([x - start, y - start]);
            trial.new.push([u - start, v - start]);
        }
        // Context may trail off at the cut. The target itself must be
        // audible to its end under either interpretation.
        (trial.words.len() >= 3
            && trial.words.get(trial.focus) == Some(&matches[k])
            && trial.old[trial.focus][1].max(trial.new[trial.focus][1]) <= 8.)
            .then_some(trial)
    })
}
pub(super) fn build(root: &Path, label: &str) -> Result<()> {
    let run = open(root, label, false)?;
    let mut clips = Vec::new();
    let mut trials = Vec::new();
    for done in &run.done {
        let e = run.entry(&done.id)?;
        let (old, new) = run.takes(root, done)?;
        let old = Lyrics::parse(body(&old), Source::Unknown);
        let new = Lyrics::parse(body(&new), Source::Unknown);
        let c = capture(e)?;
        for trial in select(&e.id, &old, &new, e.seconds) {
            let start = (trial.offset * 16000.).round() as usize;
            let (a, b) = if trial.flip {
                (&trial.new, &trial.old)
            } else {
                (&trial.old, &trial.new)
            };
            clips.push(Clip {
                id: trial.id.clone(),
                title: format!("{} · {}", e.artist, e.title),
                words: trial.texts.clone(),
                focus: trial.focus,
                audio: pcm16(&c.voice[start..start + 128000]),
                a: a.clone(),
                b: b.clone(),
            });
            trials.push(trial);
        }
    }
    if trials.is_empty() {
        return Err("no comparable passages".into());
    }
    clips.sort_by_key(|c| rank(&c.id));
    let session = hash(serde_json::to_vec(&trials)?);
    let page = include_str!("review.html")
        .replace("__SESSION__", &session)
        .replace(
            "__CLIPS__",
            &serde_json::to_string(&clips)?.replace('<', "\\u003c"),
        );
    println!(
        "{} passages, {} words",
        trials.len(),
        trials.iter().map(|t| t.words.len()).sum::<usize>()
    );
    write(&run.dir.join("key.json"), &Key { session, trials })?;
    durable::write_atomic(&run.dir.join("review.html"), page.as_bytes())?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ballot {
    session: String,
    answers: BTreeMap<String, Answer>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    vote: Option<String>,
    marks: Vec<Option<[f64; 2]>>,
}
fn assess(key: &Key, ballot: &Ballot) -> Result<String> {
    if key.session != ballot.session {
        return Err("wrong session".into());
    }
    let mut output = String::new();
    for control in [true, false] {
        let mut votes = [0usize; 4];
        let mut old = vec![];
        let mut new = vec![];
        for (id, a) in &ballot.answers {
            let trial = key
                .trials
                .iter()
                .find(|t| t.id == *id)
                .ok_or("unknown passage")?;
            if trial.random != control {
                continue;
            }
            if a.marks.len() != trial.words.len() {
                return Err("word count mismatch".into());
            }
            if let Some(v) = a.vote.as_deref() {
                if a.marks.iter().any(Option::is_some) {
                    return Err("cannot label after comparing".into());
                }
                votes[match v {
                    "A" => usize::from(trial.flip),
                    "B" => usize::from(!trial.flip),
                    "tie" => 2,
                    "skip" => 3,
                    _ => return Err("unknown vote".into()),
                }] += 1;
            }
            let mut last = 0.;
            for (i, &interval) in a.marks.iter().enumerate() {
                let Some([l, r]) = interval else { continue };
                if !(last..=8.).contains(&l) || !(l..=8.).contains(&r) {
                    return Err("invalid or unordered label".into());
                }
                last = l;
                // A span marked holds every start the listener found
                // plausible: a prediction inside it is exact.
                let reference = Reference {
                    sound: trial.texts.get(i).map_or(Sound::Other, |t| Sound::of(t)),
                    start: [l, r],
                    end: None,
                };
                let take = |t: [f64; 2]| Pair {
                    reference,
                    predicted: score::span(Some(t[0]), Some(t[1])),
                };
                old.push(take(trial.old[i]));
                new.push(take(trial.new[i]));
            }
        }
        output+=&format!("## {}\n\nVotes (baseline, candidate, tie, skipped) {votes:?}\n\nBaseline: {}\nCandidate: {}\n",if control{"Seeded controls"}else{"Selected disagreements"},Score::of(&old),Score::of(&new));
    }
    Ok(output)
}
pub(super) fn score(root: &Path, label: &str) -> Result<()> {
    let dir = root.join("runs").join(label);
    let key: Key = serde_json::from_slice(&fs::read(dir.join("key.json"))?)?;
    let data = std::io::read_to_string(std::io::stdin())?;
    let ballot: Ballot = serde_json::from_str(&data)?;
    let output = assess(&key, &ballot)?;
    let id = hash(&data);
    durable::write_atomic(&dir.join(format!("answers-{id}.json")), data.as_bytes())?;
    durable::write_atomic(&dir.join(format!("scores-{id}.md")), output.as_bytes())?;
    println!("{output}");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    fn trial(offset: f64, random: bool) -> Trial {
        Trial {
            id: format!("t{offset}"),
            song: "x".into(),
            random,
            offset,
            flip: true,
            words: vec![(0, 0), (1, 1)],
            texts: vec!["red".into(), "green".into()],
            focus: 0,
            old: vec![[1., 2.], [2., 3.]],
            new: vec![[1., 2.], [2., 3.]],
        }
    }

    #[test]
    fn the_control_is_the_seeded_candidate_or_none() {
        let picked = pick([0., 10., 20.], |offset, random| Some(trial(offset, random)));
        assert_eq!(
            picked.iter().map(|t| t.random).collect::<Vec<_>>(),
            [true, false, false]
        );
        // The seeded candidate rejected: no other becomes the control.
        let picked = pick([0., 10., 20.], |offset, random| {
            (offset > 0.).then(|| trial(offset, random))
        });
        assert_eq!(picked.len(), 2);
        assert!(picked.iter().all(|t| !t.random));
        // A later candidate overlapping a trial is passed over.
        let picked = pick([0., 3., 20.], |offset, random| Some(trial(offset, random)));
        assert_eq!(
            picked
                .iter()
                .map(|t| (t.offset, t.random))
                .collect::<Vec<_>>(),
            [(0., true), (20., false)]
        );
    }

    #[test]
    fn blind_votes_and_marks_are_exclusive() {
        let mut t = trial(0., true);
        t.id = "i".into();
        let key = Key {
            session: "s".into(),
            trials: vec![t],
        };
        let mut ballot: Ballot = serde_json::from_str(
            r#"{"session":"s","answers":{"i":{"marks":[null,null],"vote":"A"}}}"#,
        )
        .unwrap();
        assert!(assess(&key, &ballot).unwrap().contains("[0, 1, 0, 0]"));
        ballot.answers.get_mut("i").unwrap().marks = vec![Some([2., 2.]), Some([3., 3.])];
        assert!(assess(&key, &ballot).is_err());
        ballot.answers.get_mut("i").unwrap().vote = None;
        let scored = assess(&key, &ballot).unwrap();
        // Both takes start a second before the marks: signed, early.
        assert!(scored.contains("median -1000 ms"), "{scored}");
        ballot.answers.get_mut("i").unwrap().marks.reverse();
        assert!(assess(&key, &ballot).is_err());
    }

    #[test]
    fn ambiguous_onsets_are_intervals() {
        let pair = |t: f64| Pair {
            reference: Reference {
                sound: Sound::Other,
                start: [1., 1.1],
                end: None,
            },
            predicted: Some((t, t + 0.5)),
        };
        assert_eq!(pair(1.05).start_error(), Some(0.));
        assert!((pair(0.9).start_error().unwrap() + 0.1).abs() < 1e-9);
    }
}
