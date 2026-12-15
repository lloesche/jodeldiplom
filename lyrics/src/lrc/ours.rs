//! Our own record in an LRC file, which other players pass over: header
//! tags naming the source, the aligner and the fit, and a comment after a
//! line with its words' confidences, their letters' times, what the
//! aligner kept of each besides ([`EVIDENCE`]), when its source synced
//! it, and where a recogniser heard it when it was put in so
//! ([`crate::Line::heard`]); and a comment of its own for a stretch where
//! words were heard that no line has ([`crate::Line::missing`]).

use std::fmt::Write as _;

use crate::{Heard, Line, Lyrics, Synced};

/// Our header: where the text came from.
pub(super) const SOURCE_TAG: &str = "source";
/// Our header: the aligner that timed it (`name version`).
pub(super) const ALIGNER_TAG: &str = "aligner";
/// Our header: how well the text fit what was heard (`78`, `24 swapped`).
pub(super) const FIT_TAG: &str = "fit";
/// Our per-line comment with what the aligner kept of each word besides
/// its times: its start as the source supplied it
/// ([`crate::Word::source_start`]), where the path put it
/// ([`crate::Word::raw`]), and whether it was left out
/// ([`crate::Word::omitted`]); written `source/start,end`, `-` for none,
/// `!` after a word left out.
const EVIDENCE: &str = "evidence";
/// Our per-line comment with the words' confidences.
const CONFIDENCE: &str = "confidence";
/// Our per-line comment with the words' letters' times.
const LETTERS: &str = "letters";
/// Our per-line comment with when the source synced the line
/// ([`crate::Line::synced`]): its start and end in seconds, `-` for none.
const SYNCED: &str = "synced";
/// Our per-line comment on a line put in where a recogniser heard it
/// ([`crate::Line::is_put_in`]): from when, until when (in seconds) and
/// what it heard there.
const HEARD: &str = "heard";
/// Our comment, a line of its own, marking a stretch where words were
/// heard that no line has ([`crate::Line::missing`]): from when, until
/// when and what was heard, as [`HEARD`].
const MISSING: &str = "missing";

/// Our header tags.
pub(super) const HEADER_TAGS: [&str; 3] = [SOURCE_TAG, ALIGNER_TAG, FIT_TAG];

/// Our header for `lyrics`: its source, and its aligner and fit when known.
pub(super) fn write_header(s: &mut String, lyrics: &Lyrics) {
    let _ = writeln!(s, "[{SOURCE_TAG}:{}]", lyrics.source.name());
    if let Some(by) = lyrics.timing.origin.aligner() {
        let _ = writeln!(s, "[{ALIGNER_TAG}:{}]", by.to_text());
    }
    if let Some(fit) = &lyrics.timing.fit {
        let _ = writeln!(s, "[{FIT_TAG}:{}]", fit.to_text());
    }
}

/// Our comments after `line`: when its source synced it, where it was
/// heard when it was put in so, and when its words are timed and the text
/// was `aligned` by us, their confidences and their letters' times.
pub(super) fn write_comments(s: &mut String, line: &Line, aligned: bool) {
    write_synced(s, line);
    if line
        .words
        .iter()
        .any(|w| w.source_start.is_some() || w.raw.is_some() || w.omitted)
    {
        let _ = write!(s, "[#:{EVIDENCE}");
        for w in &line.words {
            let start = w.source_start.map_or_else(|| "-".into(), |t| t.to_string());
            let _ = write!(s, " {start}/");
            match w.raw {
                Some((a, b)) => {
                    let _ = write!(s, "{a},{b}");
                }
                None => s.push('-'),
            }
            if w.omitted {
                s.push('!');
            }
        }
        s.push_str("]\n");
    }
    if let Some(heard) = line.heard.as_ref().filter(|_| line.is_put_in()) {
        write_heard(s, HEARD, heard);
    }
    if !(aligned && line.words.iter().any(|w| w.start.is_some())) {
        return;
    }
    let _ = write!(s, "[#:{CONFIDENCE}");
    for w in &line.words {
        let _ = write!(s, " {}", (w.confidence * 100.0).round() as u32);
    }
    s.push_str("]\n");
    if line.words.iter().any(|w| !w.letters.is_empty()) {
        let _ = write!(s, "[#:{LETTERS}");
        for w in &line.words {
            if w.letters.is_empty() {
                s.push_str(" -");
                continue;
            }
            for (k, t) in w.letters.iter().enumerate() {
                let sep = if k == 0 { ' ' } else { ',' };
                let _ = write!(s, "{sep}{}", (t * 100.0).round() as u32);
            }
        }
        s.push_str("]\n");
    }
}

/// Applies our comment `value` (after `#:`) to `lines`, the lines the
/// lyrics line before it made; passes over one it does not know.
pub(super) fn apply_comment(lines: &mut [(f64, Line)], value: &str) {
    let value = value.trim();
    if let Some(values) = value.strip_prefix(EVIDENCE) {
        let fields: Vec<_> = values.split_whitespace().collect();
        let time = |s: &str| s.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.);
        for (_, l) in lines
            .iter_mut()
            .filter(|(_, l)| l.words.len() == fields.len())
        {
            for (w, f) in l.words.iter_mut().zip(&fields) {
                let Some((source, raw)) = f.split_once('/') else {
                    continue;
                };
                w.source_start = time(source);
                w.omitted = raw.ends_with('!');
                if w.omitted {
                    w.start = None;
                    w.end = None;
                    w.letters.clear();
                }
                w.raw = raw
                    .trim_end_matches('!')
                    .split_once(',')
                    .and_then(|(a, b)| time(a).zip(time(b)))
                    .filter(|(a, b)| b > a);
            }
        }
    } else if let Some(values) = value.strip_prefix(CONFIDENCE) {
        confide(lines, values);
    } else if let Some(values) = value.strip_prefix(LETTERS) {
        letter(lines, values);
    } else if let Some(values) = value.strip_prefix(SYNCED) {
        let synced = synced_of(values);
        for (_, line) in lines {
            line.synced = synced;
        }
    } else if let Some(values) = value.strip_prefix(HEARD) {
        let heard = heard_of(values);
        for (_, line) in lines.iter_mut().filter(|(_, l)| !l.words.is_empty()) {
            line.heard = heard.clone();
        }
    }
}

/// Our mark of words missing in `gap` ([`MISSING`]), a line of its own.
pub(super) fn write_missing(s: &mut String, gap: &Heard) {
    write_heard(s, MISSING, gap);
}

/// The mark of words missing our comment `value` (after `#:`) is, if it is
/// one ([`MISSING`]).
pub(super) fn missing_of(value: &str) -> Option<Line> {
    let values = value.trim().strip_prefix(MISSING)?;
    heard_of(values).map(Line::missing_words)
}

/// Our comment `name` with what was `heard`: `[#:NAME START END TEXT]`.
fn write_heard(s: &mut String, name: &str, heard: &Heard) {
    let _ = write!(s, "[#:{name} {:.2} {:.2}", heard.start, heard.end);
    if !heard.text.is_empty() {
        let _ = write!(s, " {}", heard.text);
    }
    s.push_str("]\n");
}

/// What was heard, from a [`HEARD`] or [`MISSING`] comment's `values`
/// (`start end text`).
fn heard_of(values: &str) -> Option<Heard> {
    let mut v = values.split_whitespace();
    let mut time = || v.next()?.parse::<f64>().ok().filter(|t| t.is_finite());
    let (start, end) = (time()?, time()?);
    Some(Heard {
        start,
        end,
        text: v.collect::<Vec<_>>().join(" "),
    })
}

/// Sets the words' confidences in `lines` from `values` (percentages).
fn confide(lines: &mut [(f64, Line)], values: &str) {
    let values: Option<Vec<f32>> = values
        .split_whitespace()
        .map(|v| {
            v.parse::<f32>()
                .ok()
                .filter(|p| p.is_finite())
                .map(|p| p / 100.0)
        })
        .collect();
    let Some(values) = values else {
        return;
    };
    for (_, line) in lines {
        if line.words.len() == values.len() {
            for (w, &c) in line.words.iter_mut().zip(&values) {
                w.confidence = c;
            }
        }
    }
}

/// The [`SYNCED`] comment for `line`, when its source synced it.
fn write_synced(s: &mut String, line: &Line) {
    if let Some(synced) = line.synced {
        let end = synced.end.map_or("-".into(), |e| format!("{e:.2}"));
        let _ = writeln!(s, "[#:{SYNCED} {:.2} {end}]", synced.start);
    }
}

/// When a line was synced, from a [`SYNCED`] comment's `values` (`start
/// end`, the end `-` when there is none).
fn synced_of(values: &str) -> Option<Synced> {
    let mut v = values.split_whitespace();
    let start = v.next()?.parse::<f64>().ok().filter(|t| t.is_finite())?;
    let end = match v.next()? {
        "-" => None,
        e => Some(e.parse::<f64>().ok().filter(|t| t.is_finite())?),
    };
    Some(Synced { start, end })
}

/// Sets the words' letters' times in `lines` from `values` (a word's
/// hundredths joined by commas, `-` for none); a word whose count is not
/// its characters' keeps none.
fn letter(lines: &mut [(f64, Line)], values: &str) {
    let words: Vec<&str> = values.split_whitespace().collect();
    for (_, line) in lines {
        if line.words.len() != words.len() {
            continue;
        }
        for (w, &v) in line.words.iter_mut().zip(&words) {
            let times: Option<Vec<f32>> = (v != "-")
                .then(|| {
                    v.split(',')
                        .map(|t| t.parse::<u32>().ok().map(|h| h as f32 / 100.0))
                        .collect()
                })
                .flatten();
            w.letters = times
                .filter(|t| t.len() == w.text.chars().count())
                .unwrap_or_default();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::lrc::{parse, write};
    use crate::{Heard, Line, Lyrics, Source};

    #[test]
    fn when_a_line_was_synced_is_written_and_read_back() {
        let found = Lyrics::parse_text(
            "[00:04.00]Out of time\n[00:07.25]Still here\n[00:09.00]\n",
            Source::Lrclib,
        );
        let written = write(&found);
        assert!(
            written.contains("Out of time\n[#:synced 4.00 7.25]\n"),
            "{written}"
        );
        assert!(
            written.contains("Still here\n[#:synced 7.25 9.00]\n"),
            "{written}"
        );
        let back = parse(&written, Source::Unknown);
        assert_eq!(back.lines, found.lines);
        assert!(back.lines.iter().all(|l| l.time.is_none()));
        // A comment that does not read leaves the line unsynced.
        let broken = parse("Line\n[#:synced soon -]\n", Source::Unknown);
        assert_eq!(broken.lines[0].synced, None);
    }

    #[test]
    fn lines_put_in_and_marks_of_words_missing_are_written_and_read_back() {
        let mut timed = parse(
            "[source:lrclib]\n[aligner:ctc 9]\n\
             [00:10.00]<00:10.00>Hold <00:10.50>me<00:11.00>\n\
             [00:20.00]<00:20.00>Never <00:20.50>go<00:21.00>\n\
             [00:40.00]<00:40.00>Home<00:41.00>\n",
            Source::Unknown,
        );
        // The second line put in where it was heard, and words heard after
        // it that no line has.
        timed.lines[1].heard = Some(Heard {
            start: 19.5,
            end: 21.25,
            text: "never go".into(),
        });
        timed.lines.insert(
            2,
            Line::missing_words(Heard {
                start: 24.0,
                end: 33.0,
                text: "la la something we did not have".into(),
            }),
        );
        let written = write(&timed);
        assert!(
            written.contains("go<00:21.00>\n[#:heard 19.50 21.25 never go]\n"),
            "{written}"
        );
        assert!(
            written
                .contains("\n[#:missing 24.00 33.00 la la something we did not have]\n[00:40.00]"),
            "{written}"
        );
        let back = parse(&written, Source::Unknown);
        assert_eq!(back.lines, timed.lines);
        assert!(back.lines[1].is_put_in() && back.lines[2].missing().is_some());
        // Other players pass both over as comments.
        assert_eq!(write(&back), written);
    }
}
