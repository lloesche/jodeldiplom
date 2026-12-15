//! Lyrics as text: plain lines, LRC and Enhanced LRC.
//!
//! - **Plain text**: one line of lyrics a line; a blank line (or several)
//!   is no line, but the line after it starts a stanza ([`Line::stanza`]),
//!   in LRC too, and is written back after one.
//! - **LRC**: `[mm:ss.xx]` before a line gives its time; several such tags
//!   repeat the line at each time. `[ar:...]`-style header tags are read
//!   (`offset` shifts every time) or passed over.
//! - **Enhanced LRC**: `<mm:ss.xx>` before a word gives its start; it also
//!   ends the word before. A tag followed by nothing but white space ends
//!   the word before it without starting one, so a pause between words is
//!   kept. A tag inside a word (`Hel<00:01.20>lo`, timing syllables) is
//!   read as one word.
//!
//! What a line is, sung or not (`marks`): section tags are dropped: a
//! line wholly in brackets (`[Chorus]`, `[Verse 2: Artist]`), and a line
//! naming a section, such as `Chorus:`, `Verse 2`, `Chorus x2` or
//! `(Bridge)`. A line marking a break in the singing (a note, `...`, an
//! empty timed line, `[Instrumental]`, `(Guitar solo)`, `*Interlude*`) is a
//! break: no words, its time kept, several in a row as one, written back as
//! `♪`. Notes around sung words are dropped.
//!
//! Written back, our own timings carry what other players pass over
//! (`ours`): a header naming the source and the aligner (and how well the
//! text fit what was heard, when checked), a `[#:confidence ...]` line after
//! each timed line with its words' confidences in percent, and where the
//! aligner heard the letters, a `[#:letters ...]` line: for each word its
//! characters' times after its start in hundredths, joined by commas (`-`
//! for a word without them); for a line its source synced, a
//! `[#:synced START END]` line (in seconds, `-` for no end); for a line put
//! in where a recogniser heard it, a `[#:heard START END TEXT]` line (where,
//! in seconds, and what it heard); and in its place among the lines, a
//! `[#:missing START END TEXT]` line for a stretch where words were heard
//! that no line has. Read back, they are as they were written.
//!
//! A text is read line by line: its time tags, then its words, then what it
//! is (`marks::classify`), then where it goes (`Placed`).

use std::fmt::Write as _;
use std::ops::Range;

use crate::{Detail, Fit, Line, Lyrics, Maker, Origin, Source, Timing, Word, GIVEN};

mod marks;
mod ours;

/// The header tags of LRC files, passed over when read.
const HEADER_TAGS: [&str; 12] = [
    "ti", "ar", "al", "au", "by", "re", "ve", "length", "tool", "lang", "la", "id",
];

/// Whether `text` has LRC times (`[mm:ss.xx]` at the start of a line).
pub fn is_synced(text: &str) -> bool {
    text.lines().any(|line| {
        let line = line.trim();
        line.strip_prefix('[')
            .and_then(|rest| rest.split_once(']'))
            .is_some_and(|(inner, _)| parse_time(inner).is_some())
    })
}

/// The lyrics in `text`: plain, LRC or Enhanced LRC, from `source` (or
/// the source its header names).
pub fn parse(text: &str, source: Source) -> Lyrics {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut header = Header {
        source,
        by: None,
        fit: None,
        offset: 0.0,
    };
    let mut placed = Placed::default();
    // A blank line since the last line placed: the next one starts a stanza.
    let mut blank = false;
    for raw in text.lines() {
        let rest = raw.trim();
        if rest.is_empty() {
            blank = true;
            continue;
        }
        let (times, rest) = line_times(rest);
        if times.is_empty() {
            if let Some((key, value)) = header_tag(rest) {
                match (key == "#").then(|| ours::missing_of(&value)).flatten() {
                    Some(mark) => {
                        placed.place(mark, &[]);
                    }
                    None => header.read(&key, &value, placed.last_made()),
                }
                continue;
            }
        }
        if let Some(mut line) = marks::classify(words_of(rest), rest) {
            line.stanza = blank;
            if placed.place(line, &times) {
                blank = false;
            }
        }
    }
    placed.into_lyrics(header)
}

/// The times a line of text starts with (`[mm:ss.xx]`, perhaps several),
/// and the rest of it.
fn line_times(text: &str) -> (Vec<f64>, &str) {
    let mut rest = text;
    let mut times = Vec::new();
    while let Some((inner, after)) = rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
        match parse_time(inner) {
            Some(t) => {
                times.push(t);
                rest = after.trim_start();
            }
            None => break,
        }
    }
    (times, rest)
}

/// What a text's header says: where it came from, who timed it, how well
/// it fit, and the offset of its times.
struct Header {
    source: Source,
    by: Option<Maker>,
    fit: Option<Fit>,
    /// Seconds every time is shifted back by.
    offset: f64,
}

impl Header {
    /// Reads the header tag `key` with `value` (an `offset`, one of ours,
    /// or a comment of ours on `last`, the lines the lyrics line before it
    /// made); passes over the others.
    fn read(&mut self, key: &str, value: &str, last: &mut [(f64, Line)]) {
        match key {
            "offset" => {
                self.offset = value
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0)
                    / 1000.0;
            }
            ours::SOURCE_TAG => {
                if let Some(source) = Source::parse(value) {
                    self.source = source;
                }
            }
            ours::ALIGNER_TAG => self.by = Maker::parse(value),
            ours::FIT_TAG => self.fit = Fit::parse(value),
            "#" => ours::apply_comment(last, value),
            _ => {}
        }
    }
}

/// The lines read so far, each with the time it sorts by: its own, else
/// the last one seen (an untimed line stays where it was).
#[derive(Default)]
struct Placed {
    lines: Vec<(f64, Line)>,
    last_time: f64,
    /// The lines the last lyrics line made (more than one when repeated).
    last_made: Range<usize>,
}

impl Placed {
    /// The lines the last lyrics line made.
    fn last_made(&mut self) -> &mut [(f64, Line)] {
        &mut self.lines[self.last_made.clone()]
    }

    /// Places `line`, read with `times`: once at each (its word times kept
    /// only when there is one), or after the line before when it has none
    /// (an untimed line with no words, and no break nor mark of words
    /// missing, is dropped: false).
    fn place(&mut self, line: Line, times: &[f64]) -> bool {
        let first = self.lines.len();
        if times.is_empty() {
            if line.words.is_empty() && !line.is_break && line.heard.is_none() {
                return false;
            }
            self.lines.push((self.last_time, line));
        } else {
            let repeated = times.len() > 1;
            for &t in times {
                let mut copy = line.clone();
                copy.time = Some(t);
                if repeated {
                    // Word times belong to one place in the song.
                    for w in &mut copy.words {
                        w.clear_times();
                    }
                }
                self.lines.push((t, copy));
            }
            self.last_time = times.iter().copied().fold(f64::MIN, f64::max);
        }
        self.last_made = first..self.lines.len();
        true
    }

    /// The lyrics: the lines in time order, breaks in a row as one, the
    /// `header`'s offset taken off every time; the first line starts no
    /// stanza (there is none before it).
    fn into_lyrics(self, header: Header) -> Lyrics {
        let mut lines = self.lines;
        lines.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut lines: Vec<Line> = lines.into_iter().map(|(_, l)| l).collect();
        // Breaks in a row are one, from the first, a stanza if any was.
        lines.dedup_by(|later, kept| {
            let one = later.is_break && kept.is_break;
            if one {
                kept.stanza |= later.stanza;
            }
            one
        });
        if let Some(first) = lines.first_mut() {
            first.stanza = false;
        }
        let offset = header.offset;
        if offset != 0.0 {
            let shift = |t: &mut Option<f64>| {
                if let Some(t) = t {
                    *t = (*t - offset).max(0.0);
                }
            };
            for line in &mut lines {
                shift(&mut line.time);
                for w in &mut line.words {
                    shift(&mut w.start);
                    shift(&mut w.end);
                }
            }
        }
        let detail = Lyrics::detail_of_lines(&lines);
        Lyrics {
            lines,
            source: header.source,
            timing: Timing {
                detail,
                origin: match header.by {
                    Some(by) if detail != Detail::None => Origin::Aligner(by),
                    _ => Origin::Source,
                },
                fit: header.fit,
            },
        }
    }
}

/// The first valid `<mm:ss.xx>` tag in `text`: its `<` index, its `>`
/// index, and the time it names. Literal `<` (as in `<3`, `<gasp>`,
/// `a < b`) is passed over so later tags on the line are still read.
fn find_time_tag(text: &str) -> Option<(usize, usize, f64)> {
    let mut from = 0;
    while let Some(rel_open) = text[from..].find('<') {
        let open = from + rel_open;
        let close = open + 1 + text[open + 1..].find('>')?;
        let inner = &text[open + 1..close];
        if let Some(next) = inner.rfind('<') {
            from = open + 1 + next;
            continue;
        }
        if let Some(t) = parse_time(inner) {
            return Some((open, close, t));
        }
        from = close + 1;
    }
    None
}

/// A line of text with its word times, if any.
fn words_of(text: &str) -> Line {
    // Segments of text, each after the word time before it.
    let mut segments: Vec<(Option<f64>, &str)> = Vec::new();
    let mut rest = text;
    let mut tag = None;
    loop {
        match find_time_tag(rest) {
            Some((open, close, t)) => {
                segments.push((tag, &rest[..open]));
                tag = Some(t);
                rest = &rest[close + 1..];
            }
            None => {
                segments.push((tag, rest));
                break;
            }
        }
    }
    let mut line = Line::default();
    let mut previous_text = "";
    for (tag, segment) in segments {
        let attached_left = !previous_text.is_empty()
            && !previous_text.ends_with(char::is_whitespace)
            && !line.words.is_empty();
        let attached_right = !segment.is_empty() && !segment.starts_with(char::is_whitespace);
        let joins = attached_left && attached_right;
        // A tag glued to the end of the previous word and followed by space
        // (or end of line) only ends that word; it never starts a following
        // untimed word.
        let end_only = attached_left && !attached_right;
        let mut words = segment.split_whitespace();
        if joins {
            if let (Some(last), Some(first)) = (line.words.last_mut(), words.next()) {
                last.text.push_str(first);
            }
        } else if let (Some(t), Some(last)) = (tag, line.words.last_mut()) {
            if last.start.is_some() && last.end.is_none() {
                last.end = Some(t);
            }
        }
        for (i, text) in words.enumerate() {
            let mut word = Word::new(text);
            if i == 0 && !joins && !end_only {
                word.start = tag;
            }
            line.words.push(word);
        }
        previous_text = segment;
    }
    for w in &mut line.words {
        if w.is_timed() {
            w.confidence = GIVEN;
        }
    }
    line.mark_backing();
    line
}

/// `[key:value]` as (lower-case key, value), when `text` is just that and
/// the key is a header's (or a comment, `#`).
fn header_tag(text: &str) -> Option<(String, String)> {
    let inner = text.strip_prefix('[')?.strip_suffix(']')?;
    let (key, value) = inner.split_once(':')?;
    let key = key.trim().to_ascii_lowercase();
    let known = HEADER_TAGS.contains(&key.as_str())
        || key == "offset"
        || key == "#"
        || ours::HEADER_TAGS.contains(&key.as_str());
    known.then(|| (key, value.trim().to_owned()))
}

/// A time as `mm:ss.xx`, `mm:ss.xxx`, `mm:ss` or `mm:ss:xx`, in seconds.
pub fn parse_time(text: &str) -> Option<f64> {
    let text = text.trim();
    let (minutes, rest) = text.split_once(':')?;
    let (seconds, fraction) = match rest.split_once(['.', ':']) {
        Some((s, f)) => (s, f),
        None => (rest, ""),
    };
    let digits = |s: &str| !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit());
    let long_minutes = minutes.len() > 3 && minutes.bytes().all(|b| b.is_ascii_digit());
    if !(digits(minutes) || long_minutes) {
        return None;
    }
    if !(digits(seconds) && (fraction.is_empty() || digits(fraction))) {
        return None;
    }
    let minutes: u64 = minutes.parse().ok()?;
    let seconds: u64 = seconds.parse().ok()?;
    if seconds >= 60 {
        return None;
    }
    // In thousandths, so a time read back is the same number written.
    let thousandths: u64 = match fraction.len() {
        0 => 0,
        1 => fraction.parse::<u64>().ok()? * 100,
        2 => fraction.parse::<u64>().ok()? * 10,
        _ => fraction.parse().ok()?,
    };
    let total = minutes
        .checked_mul(60)?
        .checked_add(seconds)?
        .checked_mul(1000)?
        .checked_add(thousandths)?;
    if total.is_multiple_of(10) {
        Some((total / 10) as f64 / 100.0)
    } else {
        Some(total as f64 / 1000.0)
    }
}

/// `t` seconds as `mm:ss.xx` (minutes may pass 99).
pub fn format_time(t: f64) -> String {
    let hundredths = (t.max(0.0) * 100.0).round() as u64;
    format!(
        "{:02}:{:02}.{:02}",
        hundredths / 6000,
        hundredths / 100 % 60,
        hundredths % 100
    )
}

/// The lyrics as Enhanced LRC: a header with the source (and the aligner,
/// for our own times), then each line with its time and its words' times,
/// as far as they are known.
pub fn write(lyrics: &Lyrics) -> String {
    let mut s = String::from("[re:jodel-lyrics]\n");
    ours::write_header(&mut s, lyrics);
    let mut first = true;
    for line in &lyrics.lines {
        if let Some(gap) = line.missing() {
            ours::write_missing(&mut s, gap);
            continue;
        }
        let start = line.start();
        if start.is_none() && line.words.is_empty() && !line.is_break {
            continue;
        }
        // A stanza's first line after a blank one, as the text had it; the
        // first line written starts none.
        if line.stanza && !first {
            s.push('\n');
        }
        first = false;
        if let Some(t) = start {
            let _ = write!(s, "[{}]", format_time(t));
        }
        if line.is_break {
            let _ = writeln!(s, "{}", crate::BREAK);
        } else {
            for (i, w) in line.words.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                if let Some(t) = w.start {
                    let _ = write!(s, "<{}>", format_time(t));
                }
                s.push_str(&w.text);
                // An end of its own: before a pause, after the last word, or
                // before a word without a start.
                if let (Some(_), Some(end)) = (w.start, w.end) {
                    let next = line.words.get(i + 1).and_then(|n| n.start);
                    if next.is_none_or(|n| format_time(n) != format_time(end)) {
                        let _ = write!(s, "<{}>", format_time(end));
                    }
                }
            }
            s.push('\n');
        }
        let ours = lyrics.timing.origin != Origin::Source;
        ours::write_comments(&mut s, line, ours);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(lyrics: &Lyrics) -> Vec<String> {
        lyrics.lines.iter().map(Line::text).collect()
    }

    #[test]
    fn times_read_and_write() {
        assert_eq!(parse_time("01:02.34"), Some(62.34));
        assert_eq!(parse_time("01:02.345"), Some(62.345));
        assert_eq!(parse_time("1:02"), Some(62.0));
        assert_eq!(parse_time("00:02:50"), Some(2.5));
        assert_eq!(parse_time("00:02.5"), Some(2.5));
        assert_eq!(parse_time("ar:Someone"), None);
        assert_eq!(parse_time("00:61.00"), None);
        assert_eq!(parse_time("Chorus"), None);
        assert_eq!(format_time(62.34), "01:02.34");
        assert_eq!(format_time(6005.0), "100:05.00");
        assert_eq!(parse_time(&format_time(123.45)), Some(123.45));
    }

    #[test]
    fn plain_text_drops_section_tags_and_keeps_backing_words() {
        let text = "[Verse 1: Someone]\nI walked along the road\n\nVerse 2:\n\
                    Chorus x2\n(Chorus)\nCHORUS\nBridge over the water (over the water)\n\
                    (Ooh, ooh)\n[Instrumental]\n";
        let lyrics = parse(text, Source::Unknown);
        assert_eq!(
            texts(&lyrics),
            [
                "I walked along the road",
                "Bridge over the water (over the water)",
                "(Ooh, ooh)",
                ""
            ]
        );
        assert!(lyrics.lines[3].is_break, "[Instrumental]");
        assert_eq!(lyrics.timing.detail, Detail::None);
        let bridge = &lyrics.lines[1];
        assert!(!bridge.backing);
        assert_eq!(
            bridge.words.iter().filter(|w| w.backing).count(),
            3,
            "(over the water)"
        );
        assert!(lyrics.lines[2].backing);
    }

    #[test]
    fn lrc_lines_with_times_repeats_and_offsets() {
        let text = "[ar:Someone]\n[ti:A Song]\n[offset:+500]\n\
                    [00:10.50]First line\n[00:20.00][00:40.00]Again and again\n\
                    [00:30.00]\n[00:31.00][Chorus]\n[00:35.00]Third line\n";
        assert!(is_synced(text));
        let lyrics = parse(text, Source::Lrclib);
        assert_eq!(lyrics.timing.detail, Detail::Lines);
        let times: Vec<Option<f64>> = lyrics.lines.iter().map(|l| l.time).collect();
        assert_eq!(
            times,
            [Some(10.0), Some(19.5), Some(29.5), Some(34.5), Some(39.5)]
        );
        assert_eq!(
            texts(&lyrics),
            [
                "First line",
                "Again and again",
                "",
                "Third line",
                "Again and again"
            ]
        );
        assert!(!is_synced("Just words\n[Chorus]\n"));
    }

    #[test]
    fn breaks_are_marked_one_way_and_runs_of_them_are_one() {
        let text = "[00:10.00]Sung here ♪\n[00:20.00]♪\n[00:21.00]<00:21.00>♫<00:21.00>\n\
                    [00:22.00][Instrumental Break]\n[00:23.00]\n\
                    [00:30.00]♪ And here ... ♪\n[00:40.00](Guitar solo)\n\
                    [00:50.00]The music\n[00:55.00]*Interlude*\n[01:00.00]Music\n";
        let lyrics = parse(text, Source::Lrclib);
        let shown: Vec<(String, bool)> = lyrics
            .lines
            .iter()
            .map(|l| (l.text(), l.is_break))
            .collect();
        let line = |t: &str| (t.to_owned(), false);
        let rest = (String::new(), true);
        assert_eq!(
            shown,
            [
                line("Sung here"),
                rest.clone(),
                line("And here ..."),
                rest.clone(),
                line("The music"),
                rest,
                line("Music")
            ]
        );
        assert_eq!(lyrics.lines[1].time, Some(20.0), "the first of the run");
        // Written as one note each, and read back the same.
        let written = write(&lyrics);
        assert!(written.contains("[00:20.00]♪\n[00:30.00]"), "{written}");
        assert_eq!(parse(&written, Source::Unknown).lines, lyrics.lines);
        // Plain text keeps its breaks, one in a row.
        let plain = Lyrics::parse_text("One\n♪\n(Instrumental)\nTwo\n", Source::Lrclib);
        let plain: Vec<(String, bool)> =
            plain.lines.iter().map(|l| (l.text(), l.is_break)).collect();
        assert_eq!(plain, [line("One"), (String::new(), true), line("Two")]);
    }

    #[test]
    fn enhanced_lrc_word_times_pauses_and_split_words() {
        let text =
            "[00:01.00]<00:01.00>Hello<00:01.40> <00:02.00>world <00:02.50>again<00:03.10>\n\
                    [00:04.00]<00:04.00>Hel<00:04.20>lo <00:04.60>there<00:05.00>\n";
        let lyrics = parse(text, Source::Sidecar);
        assert_eq!(lyrics.timing.detail, Detail::Words);
        let w = &lyrics.lines[0].words;
        let times: Vec<(Option<f64>, Option<f64>)> = w.iter().map(|w| (w.start, w.end)).collect();
        assert_eq!(
            times,
            [
                (Some(1.0), Some(1.4)),
                (Some(2.0), Some(2.5)),
                (Some(2.5), Some(3.1))
            ]
        );
        assert!(w.iter().all(|w| w.confidence == GIVEN));
        let w = &lyrics.lines[1].words;
        assert_eq!(w[0].text, "Hello");
        assert_eq!((w[0].start, w[0].end), (Some(4.0), Some(4.6)));
        assert_eq!((w[1].start, w[1].end), (Some(4.6), Some(5.0)));
    }

    fn timed(text: &str, start: f64, end: f64, confidence: f32) -> Word {
        Word {
            start: Some(start),
            end: Some(end),
            confidence,
            ..Word::new(text)
        }
    }

    #[test]
    fn enhanced_lrc_round_trips_with_its_provenance() {
        let mut backing = Line {
            words: vec![timed("(yeah", 7.5, 7.8, 0.3), timed("yeah)", 7.8, 8.2, 0.9)],
            time: Some(7.4),
            ..Line::default()
        };
        backing.mark_backing();
        let lyrics = Lyrics {
            lines: vec![
                Line {
                    words: vec![
                        Word {
                            letters: [0, 4, 10, 12, 30, 30]
                                .iter()
                                .map(|&h| h as f32 / 100.0)
                                .collect(),
                            ..timed("Hello,", 1.0, 1.4, 0.95)
                        },
                        timed("world", 2.0, 2.5, 0.88),
                        timed("again", 2.5, 3.1, 0.2),
                    ],
                    time: Some(0.9),
                    ..Line::default()
                },
                Line {
                    time: Some(5.0),
                    is_break: true,
                    ..Line::default()
                },
                backing,
                Line {
                    words: vec![timed("Over", 62.34, 63.0, 1.0)],
                    time: Some(62.34),
                    ..Line::default()
                },
            ],
            source: Source::Lrclib,
            timing: Timing {
                detail: Detail::Words,
                origin: Origin::Aligner(Maker::new("ctc:wav2vec2-base-960h", 1)),
                fit: Some(Fit {
                    percent: 64,
                    swapped: true,
                }),
            },
        };
        let text = write(&lyrics);
        assert!(text
            .contains("[source:lrclib]\n[aligner:ctc:wav2vec2-base-960h 1]\n[fit:64 swapped]\n"));
        assert!(text.contains("<00:01.40> <00:02.00>world <00:02.50>again<00:03.10>"));
        assert!(text.contains("[#:confidence 95 88 20]"));
        assert!(text.contains("[#:letters 0,4,10,12,30,30 - -]"));
        let back = parse(&text, Source::Unknown);
        assert_eq!(back, lyrics);
        assert_eq!(write(&back), text);
    }

    fn stanzas(lyrics: &Lyrics) -> Vec<bool> {
        lyrics.lines.iter().map(|l| l.stanza).collect()
    }

    /// LRCLIB's blank lines between verses: the line after one (or a run
    /// of them, a section's name between them too) starts a stanza, the
    /// first line never; written back as a blank line and read the same.
    #[test]
    fn blank_lines_start_stanzas() {
        let text = "\n[ar:Someone]\n\n[00:01.00]One\n[00:02.00]Two\n\n\n\
                    [00:04.00]Three\n\n[Chorus]\n[00:06.00]Four\n[00:07.00]Five\n";
        let lyrics = parse(text, Source::Lrclib);
        assert_eq!(texts(&lyrics), ["One", "Two", "Three", "Four", "Five"]);
        assert_eq!(stanzas(&lyrics), [false, false, true, true, false]);
        let written = write(&lyrics);
        assert!(written.contains("Two\n\n[00:04.00]Three\n\n[00:06.00]Four\n[00:07.00]Five"));
        assert_eq!(parse(&written, Source::Unknown), lyrics);
        // Plain text the same.
        let plain = parse("One\nTwo\n\nThree\n", Source::Lrclib);
        assert_eq!(stanzas(&plain), [false, false, true]);
        assert_eq!(parse(&write(&plain), Source::Unknown), plain);
    }

    /// A text without blank lines has no stanzas, and is written as before.
    #[test]
    fn a_text_without_blank_lines_has_no_stanzas() {
        let text = "[00:01.00]One\n[00:02.00]Two\n[00:03.00]\n[00:04.00]Three\n";
        let lyrics = parse(text, Source::Lrclib);
        assert!(lyrics.lines.iter().all(|l| !l.stanza));
        assert!(!write(&lyrics).contains("\n\n"));
    }

    /// A stanza on the first line written (made by hand, or the lines
    /// before it unwritten) puts no blank line under the header.
    #[test]
    fn the_first_line_written_starts_no_stanza() {
        let mut lyrics = parse("One\nTwo\n", Source::Lrclib);
        lyrics.lines[0].stanza = true;
        lyrics.lines.insert(0, Line::default());
        let written = write(&lyrics);
        assert!(!written.contains("\n\n"), "{written}");
        assert!(parse(&written, Source::Unknown)
            .lines
            .iter()
            .all(|l| !l.stanza));
    }

    /// Timed word by word, with our comments after each line: the stanzas
    /// are kept through a write and a read.
    #[test]
    fn timed_lyrics_keep_their_stanzas() {
        let mut lyrics = Lyrics {
            lines: vec![
                Line {
                    words: vec![timed("Hello", 1.0, 1.4, 0.9)],
                    time: Some(1.0),
                    ..Line::default()
                },
                Line {
                    words: vec![timed("world", 3.0, 3.5, 0.8)],
                    time: Some(3.0),
                    stanza: true,
                    ..Line::default()
                },
                Line {
                    time: Some(5.0),
                    is_break: true,
                    stanza: true,
                    ..Line::default()
                },
                Line {
                    words: vec![timed("again", 6.0, 6.5, 0.7)],
                    time: Some(6.0),
                    ..Line::default()
                },
            ],
            source: Source::Lrclib,
            timing: Timing {
                detail: Detail::Words,
                origin: Origin::Aligner(Maker::new("ctc:test", 1)),
                fit: None,
            },
        };
        lyrics.lines[0].words[0].letters = vec![0.0, 0.1, 0.2, 0.3, 0.35];
        let text = write(&lyrics);
        assert!(
            text.contains("[#:confidence 90]\n[#:letters 0,10,20,30,35]\n\n[00:03.00]"),
            "{text}"
        );
        let back = parse(&text, Source::Unknown);
        assert_eq!(back, lyrics);
        assert_eq!(write(&back), text);
    }

    #[test]
    fn plain_and_line_timed_text_round_trips() {
        let plain = parse("One line\nTwo (lines)\n", Source::Tag);
        assert_eq!(parse(&write(&plain), Source::Unknown), plain);
        let lines = parse(
            "[00:01.00]One line\n[00:02.50]Two (lines)\n",
            Source::Sidecar,
        );
        assert_eq!(lines.timing.detail, Detail::Lines);
        assert_eq!(parse(&write(&lines), Source::Unknown), lines);
    }

    #[test]
    fn literal_angle_brackets_do_not_hide_later_word_timestamps() {
        let text = "[00:01.00]I <3 <00:01.00>you<00:01.50>\n\
                    [00:02.00]<gasp> <00:02.10>hello <00:02.60>world<00:03.00>\n\
                    [00:04.00]<00:04.00>a < b <00:04.50>c<00:05.00>\n\
                    [00:06.00]<< <00:06.00>echo<00:06.40>\n";
        let lyrics = parse(text, Source::Sidecar);
        assert_eq!(
            texts(&lyrics),
            ["I <3 you", "<gasp> hello world", "a < b c", "<< echo"]
        );
        let spans = |line: usize| -> Vec<(Option<f64>, Option<f64>)> {
            lyrics.lines[line]
                .words
                .iter()
                .map(|w| (w.start, w.end))
                .collect()
        };
        assert_eq!(
            spans(0),
            [(None, None), (None, None), (Some(1.0), Some(1.5))]
        );
        assert_eq!(
            spans(1),
            [(None, None), (Some(2.1), Some(2.6)), (Some(2.6), Some(3.0))]
        );
        assert_eq!(
            spans(2),
            [
                (Some(4.0), None),
                (None, None),
                (None, None),
                (Some(4.5), Some(5.0))
            ]
        );
        assert_eq!(spans(3), [(None, None), (Some(6.0), Some(6.4))]);
        // A timed `<3` with a pause after it round-trips too.
        let heart = parse(
            "[00:01.00]<00:01.00><3<00:01.40> <00:02.00>you<00:02.50>\n",
            Source::Sidecar,
        );
        let w = &heart.lines[0].words;
        assert_eq!(w[0].text, "<3");
        assert_eq!((w[0].start, w[0].end), (Some(1.0), Some(1.4)));
        assert_eq!((w[1].start, w[1].end), (Some(2.0), Some(2.5)));
        assert_eq!(parse(&write(&heart), Source::Unknown), heart);
    }

    #[test]
    fn mixed_timed_and_untimed_lines_round_trip_without_fabricating_times() {
        let mut line_mid = Line {
            words: vec![
                timed("Hello", 1.0, 1.4, 0.9),
                Word::new("(yeah)"),
                Word::new("friend"),
                timed("again", 2.0, 2.5, 0.8),
            ],
            time: Some(1.0),
            ..Line::default()
        };
        line_mid.mark_backing();
        let line_edges = Line {
            words: vec![
                Word::new("Wait"),
                timed("here", 3.0, 3.4, 0.7),
                Word::new("now"),
            ],
            time: Some(3.0),
            ..Line::default()
        };
        let lyrics = Lyrics {
            lines: vec![line_mid, line_edges],
            source: Source::Lrclib,
            timing: Timing {
                detail: Detail::Words,
                origin: Origin::Aligner(Maker::new("ctc:test", 1)),
                fit: None,
            },
        };
        let written = write(&lyrics);
        let back = parse(&written, Source::Unknown);
        assert_eq!(back, lyrics);
        assert_eq!(write(&back), written);
        // Untimed words stay untimed even without our comments.
        let plain = parse(
            "[00:01.00]<00:01.00>Hello<00:01.40> untimed <00:02.00>again<00:02.50>\n\
             [00:03.00]lead <00:03.00>mid<00:03.50> tail\n",
            Source::Sidecar,
        );
        let spans = |line: usize| -> Vec<(Option<f64>, Option<f64>)> {
            plain.lines[line]
                .words
                .iter()
                .map(|w| (w.start, w.end))
                .collect()
        };
        assert_eq!(
            spans(0),
            [(Some(1.0), Some(1.4)), (None, None), (Some(2.0), Some(2.5))]
        );
        assert_eq!(
            spans(1),
            [(None, None), (Some(3.0), Some(3.5)), (None, None)]
        );
    }

    #[test]
    fn back_to_back_word_tags_keep_word_boundary_and_start_time() {
        let with_space = parse(
            "[00:01.00]<00:01.00>Hello<00:01.40><00:02.00> world<00:02.50>\n",
            Source::Sidecar,
        );
        let w = &with_space.lines[0].words;
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, "Hello");
        assert_eq!((w[0].start, w[0].end), (Some(1.0), Some(1.4)));
        assert_eq!(w[1].text, "world");
        assert_eq!((w[1].start, w[1].end), (Some(2.0), Some(2.5)));

        let glued = parse(
            "[00:01.00]<00:01.00>Hello<00:01.40><00:02.00>world<00:02.50>\n",
            Source::Sidecar,
        );
        let w = &glued.lines[0].words;
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, "Hello");
        assert_eq!((w[0].start, w[0].end), (Some(1.0), Some(1.4)));
        assert_eq!(w[1].text, "world");
        assert_eq!((w[1].start, w[1].end), (Some(2.0), Some(2.5)));
    }

    #[test]
    fn non_finite_offsets_are_ignored() {
        for bad in ["NaN", "inf", "-inf", "Infinity"] {
            let text = format!("[offset:{bad}]\n[00:10.00]<00:10.00>Hello<00:11.00>\n");
            let lyrics = parse(&text, Source::Lrclib);
            assert_eq!(lyrics.lines[0].time, Some(10.0), "{bad}");
            assert_eq!(lyrics.lines[0].words[0].start, Some(10.0), "{bad}");
            assert_eq!(lyrics.lines[0].words[0].end, Some(11.0), "{bad}");
        }
    }
}
