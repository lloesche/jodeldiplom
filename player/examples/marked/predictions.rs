//! One aligner's timing of a hand-marked song, as the hand-mark scorer
//! (`marked score`) reads it: the part of the scoring that is built against
//! the library of the revision it times with, so it needs nothing of the
//! library but its lyrics types (`Lyrics`, `Line`, `Word`, their LRC), and
//! `durable` and `xxhash_rust` besides. The `marked` example includes it for
//! the installed aligners; for another revision, a small program built
//! against that revision's library does (docs/alignment-benchmark.md).
//!
//! `ID.tsv` is a first line `MAKER<TAB>CAPTURE<TAB>TEXT` (the aligner's
//! version; the xxh3-64 of the capture file and of the text file, in hex),
//! then a row a word of the text, in its order: `START<TAB>END<TAB>CONFIDENCE`
//! (seconds; `-` for a time the aligner left out). `ID.lrc` beside it is the
//! timing as an LRC, to look at. The references are never read here.
use jodel_lyrics::{Line, Lyrics, Source, Timing, Word};
use std::{fmt::Write as _, fs, io, path::Path};

/// The xxh3-64 of `data`, in hex: a file's fingerprint in a header.
pub fn fingerprint(data: &[u8]) -> String {
    format!("{:016x}", xxhash_rust::xxh3::xxh3_64(data))
}

/// A song's plain text as the aligners are given it: each line that is not
/// blank, its words split at white space, nothing else (no times).
pub fn transcript(text: &str) -> Lyrics {
    Lyrics {
        lines: text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| Line {
                words: l.split_whitespace().map(Word::new).collect(),
                ..Line::default()
            })
            .collect(),
        source: Source::Unknown,
        timing: Timing::default(),
    }
}

/// The file of `timed`, the words of `text` timed by aligner `maker` on the
/// capture `capture` (the capture file's bytes).
pub fn tsv(maker: u32, capture: &[u8], text: &str, timed: &Lyrics) -> String {
    let mut s = format!(
        "{maker}\t{}\t{}\n",
        fingerprint(capture),
        fingerprint(text.as_bytes())
    );
    let time = |t: Option<f64>| t.map_or("-".into(), |t: f64| t.to_string());
    for (_, w) in timed.words() {
        writeln!(s, "{}\t{}\t{}", time(w.start), time(w.end), w.confidence).unwrap();
    }
    s
}

/// Times recording `id` of the dataset at `dataset` with `align` (given
/// the capture file's bytes and the transcript) and writes `ID.tsv` and
/// `ID.lrc` into `out`. The text must have the dataset's words, and the
/// timing the text's.
pub fn export(
    dataset: &Path,
    captures: &Path,
    out: &Path,
    id: &str,
    maker: u32,
    align: impl FnOnce(&[u8], &Lyrics) -> Result<Lyrics, String>,
) -> io::Result<()> {
    let fail = |why: String| io::Error::other(format!("{id}: {why}"));
    if id.is_empty() || id.contains(['/', '\\', ':', '\t']) {
        return Err(fail("not a recording key".into()));
    }
    let capture = fs::read(captures.join(format!("{id}.bin")))?;
    let lyrics = dataset.join("repo/lyrics");
    let text = fs::read_to_string(lyrics.join(format!("{id}.txt")))?;
    let words = fs::read_to_string(lyrics.join(format!("{id}.words.txt")))?;
    let transcript = transcript(&text);
    let texts = |l: &Lyrics| l.words().map(|(_, w)| w.text.clone()).collect::<Vec<_>>();
    if texts(&transcript) != words.lines().map(str::trim).collect::<Vec<_>>() {
        return Err(fail("the text differs from the dataset's word list".into()));
    }
    let timed = align(&capture, &transcript).map_err(fail)?;
    if texts(&timed) != texts(&transcript) {
        return Err(fail("the aligner changed the words".into()));
    }
    durable::create_dir_all(out)?;
    durable::write_atomic(
        &out.join(format!("{id}.tsv")),
        tsv(maker, &capture, &text, &timed).as_bytes(),
    )?;
    durable::write_atomic(&out.join(format!("{id}.lrc")), timed.to_lrc().as_bytes())
}
