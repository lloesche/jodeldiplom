//! Every installed aligner's decode of every kept capture, as exact text:
//! written once as the golden files, compared with them since. The fixed
//! point for changes that must not change a single timing.
//!
//! `JODEL_GOLDEN_CAPTURES` holds `ID.bin` captures (the `jamendo` example's)
//! each with its plain text `ID.txt`, and player song folders under `songs/`
//! (their acoustic evidence and lyrics as found; the folder may be empty). `JODEL_GOLDEN_DIR` holds
//! one `ID.vVERSION.txt` a capture and aligner. With `JODEL_GOLDEN_WRITE=1`
//! the decodes are written there instead of compared.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use jodel_lyrics::{prepare, Lyrics, Source};

use super::super::evidence::{self, Capture};
use super::super::{aligners, store};

/// Every field the timing sets, floats in full (`{:?}` round-trips them).
/// An aligner's timing is never one confirmed by hand.
fn exact(l: &Lyrics) -> String {
    let t = &l.timing;
    assert!(t.origin.hand().is_none());
    let (detail, by, fit) = (t.detail, t.origin.aligner(), t.fit);
    let mut s = format!("timing Timing {{ detail: {detail:?}, by: {by:?}, fit: {fit:?} }}\n");
    for (i, line) in l.lines.iter().enumerate() {
        writeln!(
            s,
            "line {i} time={:?} synced={:?} backing={} break={} stanza={} heard={:?}",
            line.time, line.synced, line.backing, line.is_break, line.stanza, line.heard
        )
        .unwrap();
        for w in &line.words {
            writeln!(
                s,
                "  {:?} start={:?} end={:?} source_start={:?} raw={:?} omitted={} \
                 confidence={:?} backing={} letters={:?} edit={:?}",
                w.text,
                w.start,
                w.end,
                w.source_start,
                w.raw,
                w.omitted,
                w.confidence,
                w.backing,
                w.letters,
                w.edit
            )
            .unwrap();
        }
    }
    s
}

/// `text` as found, timed by each installed aligner on `c` as the player
/// times it (`timer.rs`): fitted to what was heard, then decoded.
fn decodes(text: &Lyrics, c: &Capture) -> Vec<(u32, String)> {
    let (source, fit) = prepare::fitting(text, &c.transcript.text, &Vec::new);
    aligners::INSTALLED
        .iter()
        .map(|a| match a.align(&c.recording(), &source, fit) {
            Ok(out) => (a.version(), exact(&out)),
            Err(why) => (a.version(), format!("error {why}\n")),
        })
        .collect()
}

/// The entries of `dir`, in name order.
fn sorted(dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    all.sort();
    all
}

/// The captures and their texts, by name.
fn cases(captures: &Path) -> Vec<(String, Lyrics, Capture)> {
    let mut cases = Vec::new();
    for bin in sorted(captures) {
        if bin.extension().is_none_or(|x| x != "bin") {
            continue;
        }
        let id = bin.file_stem().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(bin.with_extension("txt")).unwrap();
        let c = Capture::load(&bin).unwrap_or_else(|e| panic!("{id}: {e}"));
        cases.push((id, Lyrics::parse_text(&text, Source::Unknown), c));
    }
    for song in sorted(&captures.join("songs")) {
        let name = song.file_name().unwrap().to_string_lossy().into_owned();
        // Kept under its manifest, or as kept before (never taken over here).
        let kept = evidence::read(&song)
            .or_else(|| evidence::before(&song, &std::fs::read(song.join(evidence::BEFORE)).ok()?))
            .unwrap_or_else(|| panic!("{name}: evidence"));
        assert!(kept.complete, "{name}: incomplete evidence");
        let c = kept.capture;
        let store::Kept::Current(text) = store::text(&song) else {
            panic!("{name}: no lyrics");
        };
        cases.push((format!("song-{name}"), text, c));
    }
    cases
}

#[test]
#[ignore = "requires local captures and golden files"]
fn golden_decodes() {
    let var = |k: &str| PathBuf::from(std::env::var_os(k).unwrap_or_else(|| panic!("{k} unset")));
    let (captures, golden) = (var("JODEL_GOLDEN_CAPTURES"), var("JODEL_GOLDEN_DIR"));
    let write = std::env::var_os("JODEL_GOLDEN_WRITE").is_some_and(|v| v == "1");
    if write {
        durable::create_dir_all(&golden).unwrap();
    }
    let (mut count, mut differ) = (0, Vec::new());
    for (id, text, c) in cases(&captures) {
        for (version, got) in decodes(&text, &c) {
            let name = format!("{id}.v{version}.txt");
            if write {
                durable::write_atomic(&golden.join(&name), got.as_bytes()).unwrap();
            } else if std::fs::read_to_string(golden.join(&name)).ok() != Some(got) {
                differ.push(name);
            }
            count += 1;
        }
    }
    assert!(count > 0, "no captures in {}", captures.display());
    let kept = sorted(&golden).len();
    assert_eq!(kept, count, "{kept} golden files for {count} decodes");
    assert!(
        differ.is_empty(),
        "{} of {count} decodes differ: {differ:?}",
        differ.len()
    );
}
