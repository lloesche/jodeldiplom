//! Independent observations, including absent words and phrases sung legato.
//! These are development checks. Keep them out of the blind comparison.
use super::{body, hash, open, Result};
use crate::pairing::lead;
use jodel_lyrics::{Lyrics, Source, Word};
use serde::Deserialize;
use std::{fmt::Write, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    song: String,
    // Locate the occurrence by a text fragment starting inside this window.
    phrase: String,
    window: [f64; 2],
    // Optional inclusive onset range per token. A shared range can describe
    // two connected words without claiming to know their internal boundary.
    starts: Vec<Option<[f64; 2]>>,
}

fn valid([l, r]: [f64; 2]) -> bool {
    l.is_finite() && r.is_finite() && l >= 0. && l <= r
}

fn check(c: &Case, words: &[&Word]) -> Result<String> {
    let tokens: Vec<_> = c.phrase.split_whitespace().collect();
    if tokens.is_empty()
        || tokens.len() != c.starts.len()
        || !valid(c.window)
        || !c.starts.iter().flatten().copied().all(valid)
    {
        return Err("invalid phrase or timing bounds".into());
    }
    let normalize = |s: &str| {
        s.trim_matches(|ch: char| !ch.is_alphanumeric())
            .to_lowercase()
    };
    let mut found = words.windows(tokens.len()).filter(|w| {
        w[0].start
            .is_some_and(|s| (c.window[0]..=c.window[1]).contains(&s))
            && w.iter()
                .zip(&tokens)
                .all(|(a, b)| normalize(&a.text) == normalize(b))
    });
    let Some(span) = found.next() else {
        return Ok("unmatched in window".into());
    };
    if found.next().is_some() {
        return Ok("ambiguous occurrence".into());
    }
    let mut failures = Vec::new();
    for (word, range) in span.iter().zip(&c.starts) {
        match word.start.zip(word.end) {
            Some((a, b)) if valid([a, b]) && a < b && !word.omitted => {
                if range.is_some_and(|[l, r]| !(l..=r).contains(&a)) {
                    failures.push(format!("{} at {a:.2} s", word.text));
                }
            }
            _ => failures.push(format!("{} untimed", word.text)),
        }
    }
    Ok(if failures.is_empty() {
        "pass".into()
    } else {
        failures.join(", ")
    })
}
pub(super) fn evaluate(root: &Path, label: &str) -> Result<()> {
    let run = open(root, label, false)?;
    let data = std::io::read_to_string(std::io::stdin())?;
    let cases: Vec<Case> = serde_json::from_str(&data)?;
    let mut out=String::from("# Listening observations\n\nOnset windows in seconds. Unmatched can mean different words or an occurrence outside the window.\n\n| Track | Phrase | Window | Baseline | Candidate |\n|---|---|---|---|---|\n");
    for c in cases {
        let e = run.entry(&c.song)?;
        let done = run
            .done
            .iter()
            .find(|r| r.id == c.song)
            .ok_or("no result")?;
        let (old, new) = run.takes(root, done)?;
        let verdict = |text: &str| check(&c, &lead(&Lyrics::parse(body(text), Source::Unknown)));
        writeln!(
            out,
            "| {} | {} | {:?} | {} | {} |",
            e.title.replace('|', "/"),
            c.phrase.replace('|', "/"),
            c.window,
            verdict(&old)?,
            verdict(&new)?
        )?;
    }
    let id = hash(&data);
    durable::write_atomic(&run.dir.join(format!("cases-{id}.json")), data.as_bytes())?;
    durable::write_atomic(&run.dir.join(format!("cases-{id}.md")), out.as_bytes())?;
    println!("{out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_window_does_not_invent_a_split() {
        let c = Case {
            song: String::new(),
            phrase: "a b c".into(),
            window: [0., 1.],
            starts: vec![Some([0., 2.]), Some([0., 2.]), Some([3., 3.2])],
        };
        let l = Lyrics::parse(
            "[00:00.10]<00:00.10>A <00:01.99>b <00:03.10>c<00:03.50>",
            Source::Unknown,
        );
        assert_eq!(check(&c, &lead(&l)).unwrap(), "pass");
        assert_eq!(check(&c, &lead(&l)[1..]).unwrap(), "unmatched in window");
    }
}
