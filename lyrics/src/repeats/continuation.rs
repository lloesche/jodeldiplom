//! A short hook put in where it was heard may be the start of a longer
//! line of the lyrics, sung whole there: the rest of that line put in too
//! ([`written_extension`]). Only words the lyrics have, never what was
//! only heard.

use super::{words, Line, Part, START_WORDS};
use crate::Word;

/// The rest of a line of `source` (one of its lines: its lead words, then
/// only backing words) that `current` (the words of a line put in from
/// [`START_WORDS`] up, none of the backing) is the start of, where a
/// glimpse within `span` heard that whole line and a later glimpse
/// overlapping it heard the join and the rest: those words, untimed, and
/// when the later glimpse ends. Never one the `following` line starts
/// with, nor one where glimpses heard different lines.
pub(super) fn written_extension(
    source: &[Line],
    current: &[Word],
    following: Option<&Line>,
    span: (f64, f64),
    glimpses: &[Part],
) -> Option<(Vec<Word>, f64)> {
    if current.len() < START_WORDS || current.iter().any(|w| w.backing) {
        return None;
    }
    let normalized = |w: &Word| words(&w.text);
    let prefix: Vec<_> = current.iter().flat_map(normalized).collect();
    if prefix.len() != current.len() {
        return None;
    }
    let mut seen = None;
    for full in glimpses
        .iter()
        .filter(|g| g.start < span.1 && span.0 < g.end)
    {
        let phrase = words(&full.text);
        if phrase.len() <= prefix.len() || !phrase.starts_with(&prefix) {
            continue;
        }
        let tail = &phrase[prefix.len()..];
        // Don't duplicate the start of the next line.
        if following.is_some_and(|l| words(&l.text()).starts_with(tail)) {
            continue;
        }
        // A later overlapping window must contain both the join and the
        // entire suffix. A repeated copy of the same window cannot vote.
        let join = &phrase[prefix.len() - 1..];
        let Some(second) = glimpses.iter().find(|g| {
            g.start > full.start
                && g.start < full.end
                && words(&g.text).windows(join.len()).any(|x| x == join)
        }) else {
            continue;
        };
        let Some(line) = source.iter().find(|line| {
            !line.backing
                && !line.is_break
                && line.words.iter().take_while(|w| !w.backing).count() == phrase.len()
                && line.words[phrase.len()..].iter().all(|w| w.backing)
                && line.words[..phrase.len()]
                    .iter()
                    .flat_map(normalized)
                    .eq(phrase.iter().cloned())
        }) else {
            continue;
        };
        if let Some((previous, _)) = &seen {
            if previous != &phrase {
                return None;
            }
        }
        let extra = line.words[prefix.len()..phrase.len()]
            .iter()
            .map(|w| Word::new(&w.text))
            .collect();
        seen = Some((phrase, (extra, second.end)));
    }
    seen.map(|(_, extra)| extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_written_and_corroborated_extension() {
        let short = Line::from_text("On the road");
        let long = Line::from_text("On the road again (oh)");
        let source = [short.clone(), long];
        let parts = [
            Part {
                start: 1.,
                end: 4.,
                text: "on the road again".into(),
            },
            Part {
                start: 2.5,
                end: 5.5,
                text: "road again".into(),
            },
        ];
        let test = |lines: &[Line], next: Option<&Line>, heard: &[Part]| {
            written_extension(lines, &short.words, next, (1., 4.), heard)
        };
        assert_eq!(
            test(&source, None, &parts).unwrap(),
            (vec![Word::new("again")], 5.5)
        );
        assert!(test(&source[..1], None, &parts).is_none());
        assert!(test(&source, None, &parts[..1]).is_none());
        assert!(test(&source, Some(&Line::from_text("again tomorrow")), &parts).is_none());
    }
}
