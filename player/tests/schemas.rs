//! The files kept on disk, pinned per schema version (see
//! `player/src/store/cache.rs`): what this player writes of each schema
//! must be exactly the sample of that version in `tests/schemas/`, and it
//! must read that sample back.
//!
//! A change to what a schema's files hold, or how, fails here. Then raise
//! the schema's version in `player/src/store/cache.rs` and run the tests
//! with `UPDATE_SCHEMAS=1`, which adds the new version's sample (it never
//! changes the sample of a version already there).

#![allow(
    clippy::disallowed_methods,
    reason = "tests: kept files as each schema version wrote them, and a new sample under tests/ when UPDATE_SCHEMAS asks"
)]

use std::path::{Path, PathBuf};

use jodel_lyrics::{Found, Lyrics, Source};
use jodel_rhythm::meter::{Grouping, Span};
use jodel_rhythm::waveform::{Lane, Waveform};
use jodel_rhythm::{Analysis, CandidateReport, Method, Region};
use jodeldiplom::core::grid::Grid;
use jodeldiplom::store::cache::{self, Schema};
use jodeldiplom::store::grids;
use jodeldiplom::store::pieces::commit;
use jodeldiplom::store::pieces::registry::{EDITED_TIMING, LYRICS_TEXT, WORD_TIMING};
use jodeldiplom::store::pieces::PieceId;
use jodeldiplom::work::lyrics::edits::{self, record, Record};
use jodeldiplom::work::lyrics::store::{self, Kept};
use jodeldiplom::work::rhythm;

/// The sample of `schema`'s version `version`.
fn sample(schema: &Schema, version: u32, extension: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/schemas")
        .join(format!("{}-{version}.{extension}", schema.name))
}

/// The player that wrote a header, made the same for the samples.
fn any_player(bytes: &[u8]) -> Vec<u8> {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.replace(cache::PLAYER, "jodeldiplom x").into_bytes(),
        Err(_) => bytes.to_vec(),
    }
}

/// `written` (a file of `schema` as this player writes it) against the
/// sample of its version; returns the sample.
/// The bytes of the file the piece `id` of the song's folder `song` is
/// committed in, its manifest then gone: the song reads what is kept under
/// the piece's old name, as before manifests.
fn committed(song: &Path, id: PieceId) -> Vec<u8> {
    let m = commit::read(song, id).unwrap().expect("committed");
    let bytes = std::fs::read(song.join(&m.outputs[0].name)).unwrap();
    std::fs::remove_file(commit::manifest_path(song, id)).unwrap();
    bytes
}

fn pinned(schema: &Schema, extension: &str, written: &[u8]) -> Vec<u8> {
    let file = sample(schema, schema.version, extension);
    let written = any_player(written);
    match std::fs::read(&file) {
        Ok(kept) => {
            assert!(
                kept == written,
                "The {} files this player writes changed ({} differs).\n\
                 Raise its version in player/src/store/cache.rs, then run the tests \
                 with UPDATE_SCHEMAS=1 to add the new version's sample.\n\
                 Written now:\n{}",
                schema.name,
                file.display(),
                String::from_utf8_lossy(&written)
            );
            kept
        }
        Err(_) if std::env::var_os("UPDATE_SCHEMAS").is_some() => {
            durable::create_dir_all(file.parent().unwrap()).unwrap();
            durable::write_atomic(&file, &written).unwrap();
            written
        }
        Err(_) => panic!(
            "No sample of {} version {} ({}): run the tests with UPDATE_SCHEMAS=1 to add it",
            schema.name,
            schema.version,
            file.display()
        ),
    }
}

/// The text of a file with the header taken off: as files were written
/// before there were headers (version 1).
fn headerless(text: &[u8]) -> String {
    let text = String::from_utf8(text.to_vec()).unwrap();
    text.split_once('\n').unwrap().1.to_owned()
}

/// Where each kind of file is kept in the data folder, a line a file
/// (`<key>`: a song's key; `<picture>`: a scene's picture's name): pinned,
/// so a file renamed or moved in a song's folder fails here until the
/// layout's version is raised (and the data mover taught to take the old
/// one over: `jodeldiplom::store::rekey`).
#[test]
fn the_layout_is_pinned() {
    use jodeldiplom::store::song;
    let folder = format!("{}/ab/cd/<key>", song::SONGS);
    let mut text = format!("{}/{}\n", song::SONGS, song::INDEX);
    for name in song::NAMES {
        text += &format!("{folder}/{name}\n");
    }
    text += &format!("{folder}/{}/<picture>\n", song::SCENES);
    text += &format!("{folder}/{}/scenes.<hash>.txt\n", song::SCENES);
    text += &format!("{folder}/{}/<picture>.parts\n", song::SCENES);
    let seeds = jodeldiplom::work::scenes::SEEDS;
    text += &format!("{folder}/{}/{seeds}\n", song::SCENES);
    let themes = jodeldiplom::store::dirs::THEMES;
    text += &format!("{themes}/<theme>/{}\n", jodeldiplom::themes::MANIFEST);
    text += &format!("{themes}/<theme>/{}\n", jodeldiplom::themes::events::FILE);
    text += &format!("{themes}/<theme>/{}\n", jodeldiplom::themes::swaps::FILE);
    let instruments = jodeldiplom::store::dirs::INSTRUMENTS;
    text += &format!("{instruments}/<instrument>.txt\n");
    let jingles = jodeldiplom::store::dirs::JINGLES;
    text += &format!("{jingles}/<jingle>.toml\n");
    pinned(&cache::LAYOUT, "txt", cache::LAYOUT.wrap(&text).as_bytes());
}

/// The index of the songs known: pinned, read back the same.
#[test]
fn song_index_files_are_pinned() {
    use jodeldiplom::store::song::{index_text, parse_index, SongKey};
    let mut known = std::collections::HashMap::new();
    let key = SongKey(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);
    known.insert(
        PathBuf::from("/music/a song.flac"),
        (0x0123_4567_89ab_cdef, key),
    );
    known.insert(PathBuf::from("Z:\\music\\b.flac"), (3, SongKey(7)));
    let kept = pinned(&cache::SONG_INDEX, "txt", index_text(&known).as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(
        parse_index(cache::SONG_INDEX.body(&kept).unwrap()),
        Some(known)
    );
}

#[test]
fn analysis_files_are_pinned() {
    let mut a = Analysis {
        duration: 12.5,
        beats: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
        downbeats: vec![0, 4, 8],
        confidence: 0.875,
        chosen: "flux/plp".into(),
        groupings: vec![Span {
            start: 0.5,
            grouping: Grouping::new(2, 0).unwrap(),
        }],
        methods: vec![Method::ALL[0]],
        stems: true,
        regions: vec![Region {
            start: 0.5,
            end: 4.5,
            confidence: 0.75,
        }],
        candidates: vec![CandidateReport {
            name: "flux/plp".into(),
            bpm: 120.0,
            agreement: 0.5,
        }],
        key: Some(jodel_rhythm::key::Key {
            class: 19,
            confidence: 0.625,
            tagged: false,
        }),
        ..Analysis::default()
    };
    a.derive();
    let key = "/music/a.flac 1234 5678 v9 flux+stems";
    // The analysis's own version is apart from the schema's.
    let analysed = format!("\njodel-rhythm {}\n", jodel_rhythm::VERSION);
    let written = rhythm::to_text(key, &a).replace(&analysed, "\njodel-rhythm x\n");
    let kept = pinned(&cache::ANALYSIS, "txt", written.as_bytes());
    let kept = String::from_utf8(kept)
        .unwrap()
        .replace("\njodel-rhythm x\n", &analysed);
    assert_eq!(rhythm::from_text(key, &kept), Some(a));
}

#[test]
fn waveform_files_are_pinned() {
    let lane = |k: u8| Lane {
        peak: vec![k, k + 1, k + 2],
        rms: vec![k / 2, k / 2 + 1, k / 2 + 2],
    };
    let w = Waveform {
        mix: lane(200),
        stems: Some([lane(10), lane(20), lane(30), lane(40)]),
        melody: Some(jodel_rhythm::waveform::Melody {
            cents: vec![0, 6400, 6450],
            sure: vec![0, 180, 255],
        }),
    };
    let kept = pinned(&cache::WAVEFORM, "bin", &w.to_bytes());
    assert_eq!(Waveform::from_bytes(&kept), Some(w));
}

#[test]
fn lyrics_files_are_pinned() {
    let dir = jodel_testkit::TempDir::new("lyrics");
    let c = dir.path();
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    // As found: its words, and when the source synced its lines (no line
    // or word times of their own).
    let found = Lyrics::parse_text(
        "[00:01.00]<00:01.00>One <00:01.40>line\n\n[00:03.50]Two\n[00:05.00]\nThree\n",
        Source::Lrclib,
    );
    assert!(found.lines[1].stanza);
    store::store_text(&c.join("k"), &found).unwrap();
    let kept = pinned(
        &cache::LYRICS_TEXT,
        "lrc",
        &committed(&c.join("k"), LYRICS_TEXT),
    );
    let lines = |l: &Lyrics| -> Vec<String> { l.lines.iter().map(|l| l.text()).collect() };
    std::fs::write(dir.join("k/lyrics.lrc"), &kept).unwrap();
    let back = match store::text(&c.join("k")) {
        Kept::Current(l) => l,
        other => panic!("not read: {other:?}"),
    };
    assert_eq!(lines(&back), ["One line", "Two", "", "Three"]);
    assert_eq!(back.lines, found.lines);
    assert!(back.lines.iter().all(|l| l.time.is_none()));
    // None found.
    store::store_none(&c.join("n"), &Found::Instrumental, 1_700_000_000).unwrap();
    let kept = pinned(&cache::LYRICS_NONE, "none", &read("n/lyrics.none"));
    std::fs::write(dir.join("n/lyrics.none"), &kept).unwrap();
    assert!(matches!(
        store::none(&c.join("n"), 1_700_000_100),
        Some(Found::Instrumental)
    ));
    // Timed by us, with where the letters were heard.
    let mut timed = Lyrics::parse(
        "[00:01.00]<00:01.00>One <00:01.40>line<00:02.00>\n\n\
         [00:03.00]<00:03.00>Two<00:03.50>\n",
        Source::Lrclib,
    );
    assert!(timed.lines[1].stanza);
    timed.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 2));
    // When the source synced its lines is the text's, not kept with it.
    timed.lines[0].synced = found.lines[0].synced;
    timed.lines[0].words[0].raw = Some((1.02, 1.35));
    timed.lines[0].words[0].letters = vec![0.0, 0.1, 0.3];
    timed.lines[0].words[1].letters = vec![0.0, 0.04, 0.2, 0.5];
    store::store_timed(&c.join("t"), &found, &timed).unwrap();
    let kept = pinned(
        &cache::LYRICS_TIMED,
        "lrc",
        &committed(&c.join("t"), WORD_TIMING),
    );
    std::fs::write(dir.join("t/lyrics.timed.lrc"), &kept).unwrap();
    let back = store::timed(&c.join("t")).unwrap();
    timed.lines[0].synced = None;
    assert_eq!(back.to_lrc(), timed.to_lrc());
    assert_eq!(back.lines[0].words[1].letters.len(), 4);
    assert_eq!(back.lines[0].synced, None);
    assert!(back.lines[1].stanza);
}

/// The lyrics' files from before the stanza breaks (text version 3, timed
/// version 5) are read as they are, their lines starting no stanza: the
/// text is current (not fetched again), the timing kept (not timed again).
#[test]
fn lyrics_files_from_before_the_stanzas_are_still_read() {
    assert!(cache::LYRICS_TEXT.reads(3) && !cache::LYRICS_TEXT.reads(2));
    assert!(cache::LYRICS_TIMED.reads(5) && !cache::LYRICS_TIMED.reads(4));
    let dir = jodel_testkit::TempDir::new("lyrics-old");
    let song = dir.path().join("s");
    std::fs::create_dir_all(&song).unwrap();
    let copy = |schema: &Schema, version, name: &str| {
        let file = song.join(name);
        std::fs::copy(sample(schema, version, "lrc"), &file).unwrap();
        file
    };
    copy(&cache::LYRICS_TEXT, 3, "lyrics.lrc");
    let text = match store::text(&song) {
        Kept::Current(l) => l,
        other => panic!("not read as it is: {other:?}"),
    };
    assert!(!text.lines.is_empty());
    assert!(text.lines.iter().all(|l| !l.stanza));
    let timed = copy(&cache::LYRICS_TIMED, 5, "lyrics.timed.lrc");
    let back = store::timed(&song).expect("read as it is");
    assert!(!back.lines.is_empty());
    assert!(back.lines.iter().all(|l| !l.stanza));
    assert!(timed.exists(), "kept, not deleted to be timed again");
    // One older still is made again: not read, and left where it is until
    // it is (reading never deletes).
    copy(&cache::LYRICS_TEXT, 2, "lyrics.lrc");
    assert!(matches!(store::text(&song), Kept::Outdated));
    copy(&cache::LYRICS_TIMED, 4, "lyrics.timed.lrc");
    assert!(store::timed(&song).is_none());
    assert!(timed.exists());
}

/// A song's lyrics as edited by hand: a word moved and sliding from one
/// pitch to another, one not to be sung, one with the voice set over it, a
/// break.
fn edits() -> Lyrics {
    let mut l = Lyrics::parse_text("Hold me (close)\n♪\nNever let go\n", Source::Lrclib);
    l.lines[0].words[1].pin_to(12.34, 12.9);
    l.lines[0].words[1].edit.pitch = Some((6200.0, 6500.0));
    l.lines[0].words[2].edit.not_sung = true;
    let w = &mut l.lines[2].words[0];
    w.pin_to(20.0, 20.5);
    (w.edit.not_sung, w.edit.voice_db) = (true, Some(-3.5));
    l.edits()
}

/// A song's record (version 4): saved after an audit with every field set,
/// a word moved and sliding in pitch, one not to be sung and untimed, one
/// with the voice set over it, a break, the letters of a word, a label,
/// what was heard, the aligner's proposal paired with the audit: pinned,
/// read back the same. The user's work: every older version's sample is
/// still read (versions 1 to 3 the edits of an older player, taken over).
#[test]
fn lyric_edit_files_are_pinned_and_every_version_is_read() {
    use jodel_lyrics::Hand;
    use record::{Audio, Audit, Conventions, Label, LabelKind, Proposal, Proposed, Stems, When};
    let mut timed = edits();
    let words = timed.lines.iter_mut().flat_map(|l| &mut l.words);
    for (k, w) in words.enumerate() {
        if w.edit.pin.is_none() && !w.edit.not_sung {
            (w.start, w.end) = (Some(10.0 + k as f64), Some(10.5 + k as f64));
        }
    }
    timed.lines[0].words[0].letters = vec![0.0, 0.125, 0.25, 0.375];
    let audited = record::lines_of(&timed);
    timed.lines[0].words[0].pin_to(9.75, 10.5);
    let key = "0123456789abcdef0123456789abcdef";
    let record = Record {
        version: cache::LYRIC_EDITS.version,
        conventions: Conventions::current(),
        audio: Audio {
            key: key.into(),
            duration: Some(214.5),
            stems: Some(Stems {
                maker: "separator".into(),
                version: 1,
                weights: Some(format!("xxh3={:032x}", 0x0c4d4_u128)),
            }),
        },
        source: timed.source.clone(),
        lines: record::lines_of(&timed),
        saved: When::At(1_765_600_100),
        audit: Some(Audit::now(audited, 1_765_600_000)),
        labels: vec![Label {
            kind: LabelKind::Breath,
            start: 9.5,
            end: 9.75,
        }],
        proposal: Some(Proposal {
            maker: Some("ctc:test".into()),
            version: 44,
            words: vec![
                Proposed {
                    text: "Hold".into(),
                    start: Some(10.125),
                    end: Some(10.5),
                    word: Some(0),
                },
                Proposed {
                    text: "me".into(),
                    start: None,
                    end: None,
                    word: Some(1),
                },
            ],
        }),
        player: cache::PLAYER.into(),
    };
    assert!(record.valid(key));
    assert_eq!(record.status(), Hand::Saved);
    assert_eq!(record.lyrics().confirmed(), timed.confirmed());
    let kept = pinned(
        &cache::LYRIC_EDITS,
        "txt",
        edits::to_text(&record).as_bytes(),
    );
    let kept = String::from_utf8(kept).unwrap();
    let back = Record {
        player: "jodeldiplom x".into(),
        ..record
    };
    assert_eq!(
        edits::from_text(&kept, key),
        Ok(edits::Kept::Record(Box::new(back)))
    );
    for version in 1..=cache::LYRIC_EDITS.version {
        let text = std::fs::read_to_string(sample(&cache::LYRIC_EDITS, version, "txt")).unwrap();
        assert!(edits::from_text(&text, key).is_ok(), "version {version}");
    }
}

/// A version 3 audit as the player at 0aefa7cf wrote it (its whole lyrics
/// as JSON, a word the aligner lost among them): taken over as an audited
/// record, field by field, nothing lost: its audit made before the
/// conventions were written down, when not known, its untimed sung word
/// counted; its aligner known by its version alone; a mark of words heard
/// missing dropped.
#[test]
fn a_version_3_audit_is_taken_over_field_by_field() {
    use jodel_lyrics::{Hand, Maker, Source};
    use record::{Audit, Line, Pitch, Proposal, When, Word};
    let file =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/schemas/lyric-edits-3-audit.txt");
    let text = std::fs::read_to_string(file).unwrap();
    let key = "0123456789abcdef0123456789abcdef";
    let Ok(edits::Kept::Record(r)) = edits::from_text(&text, key) else {
        panic!("not taken over");
    };
    let word = |text: &str, span: Option<(f64, f64)>| Word {
        text: text.into(),
        start: span.map(|s| s.0),
        end: span.map(|s| s.1),
        backing: false,
        not_sung: false,
        pinned: false,
        pitch: None,
        voice_db: None,
        letters: Vec::new(),
    };
    let lines = vec![
        Line {
            is_break: false,
            words: vec![
                Word {
                    letters: vec![0.0, 0.125, 0.25, 0.375],
                    ..word("Hold", Some((10.0, 10.5)))
                },
                Word {
                    pinned: true,
                    pitch: Some(Pitch {
                        start: 6200.0,
                        end: 6550.5,
                    }),
                    voice_db: Some(-3.0),
                    ..word("me", Some((12.34, 12.9)))
                },
                Word {
                    backing: true,
                    not_sung: true,
                    ..word("(close)", None)
                },
            ],
        },
        Line {
            is_break: true,
            words: Vec::new(),
        },
        Line {
            is_break: false,
            words: vec![
                word("Never", Some((13.0, 13.5))),
                word("let", Some((14.0, 14.5))),
                word("go", None),
            ],
        },
    ];
    let player = "jodeldiplom 0.1.0";
    let taken = When::TakenOver {
        player: player.into(),
    };
    assert_eq!(r.version, cache::LYRIC_EDITS.version);
    assert_eq!(r.audio.key, key);
    assert_eq!((r.audio.duration, &r.audio.stems), (None, &None));
    assert_eq!(r.source, Source::Transcribed(Maker::new("qwen3-asr", 2)));
    assert_eq!(r.lines, lines);
    assert_eq!(r.saved, taken);
    assert_eq!(
        r.audit,
        Some(Audit {
            lines,
            at: taken,
            conventions: None,
            untimed: 1,
        })
    );
    assert_eq!(r.status(), Hand::Audited);
    assert!(r.labels.is_empty());
    assert_eq!(
        r.proposal,
        Some(Proposal {
            maker: None,
            version: 44,
            words: Vec::new(),
        })
    );
    assert_eq!(r.player, player);
    assert!(r.valid(key));
}
#[test]
fn edited_lyrics_timed_are_pinned() {
    let dir = jodel_testkit::TempDir::new("edited");
    let c = dir.path();
    let edits = edits();
    // The edits timed: every word, the ones set by hand where they were set.
    let mut timed = edits.clone();
    let words = timed.lines.iter_mut().flat_map(|l| &mut l.words);
    for (k, w) in words.enumerate() {
        if w.edit.pin.is_none() {
            (w.start, w.end) = (Some(k as f64), Some(k as f64 + 0.25));
        }
    }
    timed.lines[2].words[1].raw = Some((4.04, 4.18));
    timed.lines[2].words[1].letters = vec![0.0, 0.05, 0.1];
    timed.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 8));
    timed.timing.detail = jodel_lyrics::Detail::Words;
    store::store_edited(&c.join("e"), &edits, &timed).unwrap();
    let file = dir.join("e/lyrics.edited.lrc");
    let written = committed(&c.join("e"), EDITED_TIMING);
    let kept = pinned(&cache::LYRICS_EDITED, "lrc", &written);
    std::fs::write(&file, &kept).unwrap();
    let back = store::edited(&c.join("e"), &edits).unwrap();
    assert_eq!(back.to_lrc(), timed.to_lrc());
    assert_eq!(back.edits(), edits);
    assert_eq!(back.lines[2].words[1].letters.len(), 3);
    // Made with other edits: not theirs.
    let mut other = edits.clone();
    other.lines[2].words[2].text = "go!".into();
    assert_eq!(store::edited(&c.join("e"), &other), None);
}

/// A song's voice's evidence, its vocal tracks, and another aligner's
/// take of its lyrics (the timing before, timed again by another): pinned,
/// read back the same.
#[test]
fn voice_evidence_vocal_tracks_and_takes_are_pinned() {
    use jodel_lyrics::asr::{Part, Transcript};
    use jodel_lyrics::ctc::Emissions;
    use jodel_lyrics::notes::Pitch;
    use jodel_lyrics::{Maker, Origin};
    use jodeldiplom::work::lyrics::evidence::{self, Capture};
    use jodeldiplom::work::lyrics::tracks::VocalTracks;
    let tokens = jodel_lyrics::tokens::WAV2VEC2_960H.tokens.len();
    let mut logp = vec![-20.0f32; tokens * 3];
    logp[tokens + 5] = -0.25;
    let part = |start, end, text: &str| Part {
        start,
        end,
        text: text.into(),
    };
    let capture = Capture {
        voice: (0..480).map(|i| (i as f32 * 0.05).sin() * 0.25).collect(),
        pitch: Pitch {
            cents: vec![6500, 6600],
            sure: vec![150, 200],
        },
        transcript: Transcript {
            language: "en".into(),
            parts: vec![part(0.0, 0.03, "hey you")],
            ids: vec![17, 42],
            text: "hey you".into(),
        },
        glimpses: vec![part(0.0, 0.02, "hey"), part(0.01, 0.03, "you")],
        emissions: Emissions {
            tokens,
            frame_seconds: 0.02,
            logp,
        },
    };
    let written = evidence::to_bytes(&capture, true);
    let kept = pinned(&cache::VOICE_EVIDENCE, "bin", &written);
    assert_eq!(evidence::from_bytes(&kept), Some((capture.clone(), true)));
    let tracks = VocalTracks::of(&capture, true);
    let kept = pinned(&cache::VOCAL_TRACKS, "bin", &tracks.to_bytes().unwrap());
    assert_eq!(VocalTracks::from_bytes(&kept), Some(tracks));
    let dir = jodel_testkit::TempDir::new("takes");
    let song = dir.join("t");
    let found = Lyrics::parse_text("[00:01.00]Hold me\n", Source::Lrclib);
    let mut take = Lyrics::parse(
        "[00:01.00]<00:01.00>Hold <00:01.40>me<00:01.90>\n",
        Source::Lrclib,
    );
    take.timing.origin = Origin::Aligner(Maker::new("ctc:test", 27));
    take.lines[0].words[0].letters = vec![0.0, 0.1, 0.2, 0.3];
    store::store_text(&song, &found).unwrap();
    store::store_timed(&song, &found, &take).unwrap();
    let mut again = take.clone();
    again.timing.origin = Origin::Aligner(Maker::new("ctc:test", 44));
    store::store_timed(&song, &found, &again).unwrap();
    let written = std::fs::read(song.join("alignments/v27.lrc")).unwrap();
    let kept = pinned(&cache::ALIGNMENT_TAKE, "lrc", &written);
    let back = Lyrics::parse(std::str::from_utf8(&kept).unwrap(), Source::Unknown);
    assert_eq!(back.timing.origin, take.timing.origin);
    assert_eq!(
        back.lines[0].words[0].letters,
        take.lines[0].words[0].letters
    );
}

#[test]
fn grid_files_are_pinned_and_every_version_is_read() {
    let grid = Grid {
        beats: vec![0.25, 0.75, 1.25, 1.75, 2.25],
        downbeats: vec![1],
    };
    let kept = pinned(&cache::GRID, "txt", grids::to_text(&grid).as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(grids::from_text(&kept), Some(grid.clone()));
    // The user's work: every version's sample is still read, and so is a
    // file from before there were headers.
    for version in 1..=cache::GRID.version {
        let text = std::fs::read_to_string(sample(&cache::GRID, version, "txt")).unwrap();
        assert!(grids::from_text(&text).is_some(), "version {version}");
    }
    let first = std::fs::read(sample(&cache::GRID, 1, "txt")).unwrap();
    assert!(grids::from_text(&headerless(&first)).is_some());
}

#[test]
fn patch_files_are_pinned_and_every_version_is_read() {
    use jodeldiplom::instruments::{
        built_in, built_in_patch, from_v1_text, Instrument, Layer, Link, SoundId,
    };
    // The bubble's pop edited (a longer decay, more reverb, mono), with
    // the air under it as a second layer, copied from the built-in Air and
    // kept as its own.
    let built = built_in_patch("Pop").unwrap();
    let mut pop = built;
    pop.adsr.decay = 0.25;
    pop.reverb = 0.3;
    pop.mono = true;
    let air = built_in_patch("Air").unwrap();
    let air_id = built_in("Air").unwrap().layers()[0].id;
    let layers = vec![
        Layer {
            label: "Pop".into(),
            patch: pop,
            id: SoundId(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210),
            link: None,
        },
        Layer {
            label: "Air".into(),
            patch: air,
            id: SoundId(0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff),
            link: Some(Link {
                from: air_id,
                own: true,
            }),
        },
    ];
    let both = Instrument::new("Pop", layers).unwrap();
    let kept = pinned(&cache::PATCH, "txt", both.to_text().as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    let under = built_in("Pop").unwrap();
    assert_eq!(
        Instrument::from_text("Pop", &kept, Some(&under)),
        Some(both.clone())
    );
    // A plain one's file of this version is one section.
    let plain = Instrument::plain("Pop", pop).to_text();
    assert_eq!(from_v1_text(&plain, Some(built)), Some(pop));
    // The user's work: every older version's sample is still read (version
    // 1's theme and atom read past; version 3's layers with the ids worked
    // out from their names, or the built-in layer's beneath), and so is a
    // file without a header.
    for version in 1..cache::PATCH.version.min(3) {
        let text = std::fs::read_to_string(sample(&cache::PATCH, version, "txt")).unwrap();
        assert_eq!(
            from_v1_text(&text, Some(built)),
            Some(pop),
            "version {version}"
        );
    }
    let third = std::fs::read_to_string(sample(&cache::PATCH, 3, "txt")).unwrap();
    let read = Instrument::from_text("Pop", &third, Some(&under)).unwrap();
    let patches: Vec<_> = read.patches().collect();
    assert_eq!(patches, both.patches().collect::<Vec<_>>());
    assert_eq!(read.layer("Pop").unwrap().id, under.layers()[0].id);
    assert_eq!(read.layer("Air").unwrap().id, SoundId::stable("Pop", "Air"));
    assert!(read.layers().iter().all(|l| l.link.is_none()));
    let second = std::fs::read(sample(&cache::PATCH, 2, "txt")).unwrap();
    assert_eq!(from_v1_text(&headerless(&second), Some(built)), Some(pop));
}

#[test]
fn score_files_are_pinned_and_every_version_is_read() {
    use jodeldiplom::store::scores::{from_text, old_bests, to_text, Best, Bests};
    let mut bests = Bests::new();
    bests.insert(
        jodeldiplom::store::song::SongKey(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef),
        Best {
            points: 2300,
            hit: 23,
            words: 31,
        },
    );
    let kept = pinned(&cache::SCORES, "txt", to_text(&bests).as_bytes());
    assert_eq!(from_text(&String::from_utf8(kept).unwrap()), bests);
    // The singer's record: every version's sample is still read (the older
    // ones by path, as the start-up take-over reads them).
    for version in 1..=cache::SCORES.version {
        let text = std::fs::read_to_string(sample(&cache::SCORES, version, "txt")).unwrap();
        let read = old_bests(&text).map_or_else(|| from_text(&text).len(), |old| old.len());
        assert!(read > 0, "version {version}");
    }
}

#[test]
fn delay_files_are_pinned_and_every_version_is_read() {
    use jodeldiplom::core::lag::{Delay, Delays};
    use jodeldiplom::store::delays::{from_text, to_text};
    let mut kept = Delays::new();
    kept.insert(
        (
            "{0.0.0.00000000}.{out}".into(),
            "{0.0.1.00000000}.{mic}".into(),
        ),
        Delay {
            measured_ms: Some(152),
            nudge_ms: Some(-20),
        },
    );
    kept.insert(
        ("Speakers".into(), "Built-in mic".into()),
        Delay {
            measured_ms: None,
            nudge_ms: Some(30),
        },
    );
    kept.insert(
        ("Speakers".into(), "USB mic".into()),
        Delay {
            measured_ms: Some(140),
            nudge_ms: None,
        },
    );
    let kept_text = pinned(&cache::DELAYS, "txt", to_text(&kept).as_bytes());
    assert_eq!(from_text(&String::from_utf8(kept_text).unwrap()), kept);
    // The singer's record: every version's sample is still read.
    for version in 1..=cache::DELAYS.version {
        let text = std::fs::read_to_string(sample(&cache::DELAYS, version, "txt")).unwrap();
        assert!(!from_text(&text).is_empty(), "version {version}");
    }
}

#[test]
fn a_file_without_a_header_is_the_users_first_version_or_no_cache() {
    // The user's own work: version 1, as written before there were headers.
    for schema in [cache::GRID, cache::SCORES, cache::DELAYS] {
        let first = std::fs::read(sample(&schema, 1, "txt")).unwrap();
        let text = headerless(&first);
        let read = match schema.name {
            "grid" => usize::from(grids::from_text(&text).is_some()),
            "scores" => jodeldiplom::store::scores::old_bests(&text).map_or(0, |b| b.len()),
            _ => jodeldiplom::store::delays::from_text(&text).len(),
        };
        assert!(read > 0, "{}", schema.name);
    }
    // A cache's: as if there were none, made again (never an error).
    let key = "/music/a.flac 1 2 v1";
    let analysis = rhythm::to_text(key, &Analysis::default());
    assert!(rhythm::from_text(key, &analysis).is_some());
    assert_eq!(
        rhythm::from_text(key, &headerless(analysis.as_bytes())),
        None
    );
    let dir = jodel_testkit::TempDir::new("headerless");
    let c = dir.path();
    let found = Lyrics::parse_text("One line\n", Source::Lrclib);
    store::store_text(&c.join("k"), &found).unwrap();
    store::store_timed(&c.join("k"), &found, &found).unwrap();
    for (id, name) in [
        (LYRICS_TEXT, "k/lyrics.lrc"),
        (WORD_TIMING, "k/lyrics.timed.lrc"),
    ] {
        let text = headerless(&committed(&c.join("k"), id));
        durable::write_atomic(&dir.join(name), text.as_bytes()).unwrap();
    }
    let text = store::text(&c.join("k"));
    assert!(matches!(text, Kept::Outdated), "{text:?}");
    assert_eq!(store::timed(&c.join("k")), None);
}

/// A cache file of the original singer's phrases: pinned, read back the
/// same; one measured another way (its measuring's version) not read.
#[test]
fn shine_files_are_pinned() {
    use jodeldiplom::core::shine::{Par, Phrase, Reference, Yardstick};
    use jodeldiplom::work::shine;
    let reference = Reference {
        phrases: vec![
            None,
            Some(Phrase {
                yardstick: Yardstick {
                    word_hits: vec![12.0, 30.0, 2.0, 7.0],
                    voiced: 0.4125,
                    off: Some(21.5),
                    spread: None,
                    held: vec![0.8, 1.0],
                    range: Some(0.75),
                    mask: [vec![false; 12], vec![true; 30], vec![false; 5]].concat(),
                },
                par: Par {
                    shine: 0.97,
                    pitch: 0.915,
                },
            }),
        ],
    };
    // The measuring's own version is apart from the schema's.
    let measured = format!(
        "\nversion {}\n",
        jodeldiplom::core::shine::reference::VERSION
    );
    let key = "0123456789abcdef";
    let text = shine::to_text(key, &reference).replace(&measured, "\nversion x\n");
    let kept = pinned(&cache::SHINE, "txt", text.as_bytes());
    let kept = String::from_utf8(kept)
        .unwrap()
        .replace("\nversion x\n", &measured);
    assert_eq!(shine::from_text(key, &kept), Some(reference));
    let other = kept.replace("\nversion ", "\nversion 9");
    assert_eq!(shine::from_text(key, &other), None);
    // Measured for other words or another melody: not read.
    assert_eq!(shine::from_text("fedcba9876543210", &kept), None);
}

/// A song's loudness kept: pinned, read back the same.
#[test]
fn loudness_files_are_pinned() {
    use jodeldiplom::work::loudness::{self, Measured};
    let measured = Measured {
        lufs: Some(-14.96),
        short: [
            -70.5, -23.1, -14.9, -15.0, -9.8, -12.0, -13.4, -16.2, -20.7, -31.0, -14.4,
        ]
        .into_iter()
        .chain([f64::NEG_INFINITY])
        .collect(),
        voice_db: f64::NEG_INFINITY,
    };
    let kept = pinned(
        &cache::LOUDNESS,
        "txt",
        loudness::to_text(&measured).as_bytes(),
    );
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(loudness::from_text(&kept), Some(measured));
}

/// A song's stems' rough outlines: pinned, read back the same for the
/// stems they were made of.
#[test]
fn stem_outline_files_are_pinned() {
    use jodeldiplom::core::{StemOutlines, OUTLINE_POINTS};
    use jodeldiplom::work::outlines;
    let outlines = StemOutlines {
        levels: std::array::from_fn(|s| {
            (0..OUTLINE_POINTS)
                .map(|k| ((k * (s + 1)) % 256) as u8)
                .collect()
        }),
    };
    let text = outlines::to_text(&outlines, 147_789_479);
    let kept = pinned(&cache::STEM_OUTLINES, "txt", text.as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(outlines::from_text(&kept, 147_789_479), Some(outlines));
}

/// A scene's limits measured of its Gaussians: pinned, read back the same.
/// Version 1's (no move in they were measured at, nor the bad share there;
/// by an older measure) is not read.
#[test]
fn scene_limit_files_are_pinned() {
    use jodeldiplom::core::story_limits::Limits;
    use jodeldiplom::work::scenes::limits::{from_text, to_text, Kept};
    let measured = Kept {
        measure: "quality-2".into(),
        made: "sharp-1".into(),
        picture: "5f1c0e9a3b7d2468".into(),
        limits: Limits {
            least: [-3.5, -1.25, -0.0125, -0.008, -0.3],
            most: [4.75, 2.0, 0.02, 0.0065, 0.15],
            dolly: 0.1,
            rest: 0.0312,
            from: 0.0421,
        },
    };
    let kept = pinned(&cache::SCENE_LIMITS, "txt", to_text(&measured).as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(from_text(&kept), Some(measured));
    let first = std::fs::read_to_string(sample(&cache::SCENE_LIMITS, 1, "txt")).unwrap();
    assert_eq!(from_text(&first), None);
}

/// A song's story planned, and a song with none, each with the lines it
/// was made from: pinned, read back the same.
#[test]
fn story_plan_files_are_pinned() {
    use jodeldiplom::core::story::{Plan, Scene};
    use jodeldiplom::work::story::kept::{from_text, to_text};
    use jodeldiplom::work::story::Kept;
    let plan = Plan {
        scenes: vec![
            Scene {
                first_line: 0,
                prompt: "A rainy quay at dusk, boats moored in front, hills behind".into(),
            },
            Scene {
                first_line: 1,
                prompt: "Two friends on a ferry deck, the town shrinking behind".into(),
            },
        ],
    };
    let lines = vec![
        "The boats are sleeping in the rain".to_owned(),
        "We laughed at the grey sky \\ the sea".to_owned(),
    ];
    let text = to_text(&lines, &Kept::Plan(Box::new(plan.clone())));
    let kept = pinned(&cache::STORY_PLAN, "txt", text.as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(
        from_text(&kept),
        Some((lines.clone(), Kept::Plan(Box::new(plan))))
    );
    let why = "the scenes: 3 tries failed, the last: no scenes";
    let none = to_text(&lines, &Kept::NoStory(why.into()));
    assert!(none.ends_with(&format!("\nnone {why}\n")));
    assert_eq!(from_text(&none), Some((lines, Kept::NoStory(why.into()))));
}
/// A song's story scenes as the drawing step leaves them, and the parts
/// derived from a picture: pinned, read back the same. Scenes of version 2,
/// which kept the song's look over them, are not read (described again).
/// Parts of version 1, of a picture taken apart into layers, are read as
/// they are: their nearness, heads and palette, not their layers.
#[test]
fn story_scene_files_are_pinned() {
    use jodeldiplom::work::picture::{NearMap, Swatch};
    use jodeldiplom::work::scenes::{from_bytes, to_bytes, Derived, Head, Scene, Scenes};
    let dir = Path::new("story");
    let scenes = Scenes {
        made: "0123456789abcdef".into(),
        scenes: vec![
            Scene {
                start: 12.5,
                end: 30.25,
                picture: dir.join("00.png"),
            },
            Scene {
                start: 30.25,
                end: 41.0,
                picture: dir.join("01.png"),
            },
        ],
    };
    let kept = pinned(&cache::STORY_SCENES, "txt", scenes.to_text(dir).as_bytes());
    let kept = String::from_utf8(kept).unwrap();
    assert_eq!(Scenes::from_text(&kept, dir), Some(scenes));
    let two = std::fs::read_to_string(sample(&cache::STORY_SCENES, 2, "txt")).unwrap();
    assert_eq!(Scenes::from_text(&two, dir), None);
    let near = |v: u16| NearMap {
        width: 2,
        height: 2,
        near: vec![0, v, 30_000, 65_535],
    };
    let parts = Derived {
        picture: "fedcba9876543210".into(),
        near: near(500),
        heads: vec![Head {
            face: [0.25, 0.125, 0.3, 0.4],
            near: 0.8125,
        }],
        palette: vec![Swatch {
            rgb: [200, 10, 20],
            share: 0.6,
        }],
    };
    // The layout pinned, whatever made it: a fixed maker here.
    let kept = pinned(&cache::SCENE_PARTS, "bin", &to_bytes("a-maker", &parts));
    assert_eq!(
        from_bytes(&kept),
        Some(("a-maker".to_owned(), parts.clone()))
    );
    // Version 1's: the same picture's parts in three layers, read as they
    // are, their layers' shares and plate left.
    let one = std::fs::read(sample(&cache::SCENE_PARTS, 1, "bin")).unwrap();
    assert_eq!(from_bytes(&one), Some(("a-maker".to_owned(), parts)));
    let plain = Derived {
        picture: "0123456789abcdef".into(),
        near: near(1_000),
        heads: Vec::new(),
        palette: Vec::new(),
    };
    let bytes = to_bytes("a-maker", &plain);
    assert_eq!(from_bytes(&bytes), Some(("a-maker".to_owned(), plain)));
}
/// A scene's Gaussians as kept: the layout pinned.
#[test]
fn scene_splats_keep_their_layout() {
    use jodeldiplom::work::scenes::splats::{from_bytes, to_bytes, Splats};
    let n = 12;
    let splats = Splats {
        picture: "fedcba9876543210".into(),
        focal_x: 0.96,
        focal_y: 1.68,
        grid: (768, 448),
        surface: 7,
        means: (0..n)
            // Places and depths the file keeps exactly.
            .map(|i| {
                let z = [1.0, 2.0, 4.0, 8.0][i % 4];
                [(i as f32 * 0.125 - 0.75) * z, 0.5 * z, z]
            })
            .collect(),
        opacity: (0..n).map(|i| i as f32 / 11.0).collect(),
        scales: (0..n)
            .map(|i| [0.5, 0.25, 0.125 * (i + 1) as f32])
            .collect(),
        rotations: (0..n).map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
        colours: (0..n).map(|i| [i as u8 * 20, 3, 250]).collect(),
    };
    let kept = pinned(&cache::SCENE_SPLATS, "bin", &to_bytes("a-maker", &splats));
    let (made, back) = from_bytes(&kept).expect("read as written");
    assert_eq!(made, "a-maker");
    assert_eq!(back.means, splats.means);
    assert_eq!(back.colours, splats.colours);
    assert_eq!(back.rotations, splats.rotations);
    assert_eq!(back.grid, (768, 448));
    // Version 1's (no grid) is not read.
    let one = std::fs::read(sample(&cache::SCENE_SPLATS, 1, "bin")).unwrap();
    assert_eq!(from_bytes(&one), None);
}

/// A song's moods, each window's words' and axes' scores and its
/// embedding: pinned, read back the same (scored by the table they name).
#[test]
fn moods_files_are_pinned() {
    use jodeldiplom::work::moods::{words, Moods, Window};
    let windows: Vec<Window> = (0..3)
        .map(|k| Window {
            start: 5.0 * k as f32,
            seconds: 10.0,
            scores: (0..words::WORDS.len())
                .map(|i| ((i * 7 + k * 3) % 50) as f32 / 1000.0)
                .collect(),
            axes: vec![0.01 * k as f32, -0.02],
            embedding: (0..words::DIM)
                .map(|i| if i == k { 1.0 } else { 0.0 })
                .collect(),
        })
        .collect();
    let mark = words::table().mark();
    let moods = Moods {
        table: mark,
        windows,
    };
    let text = moods
        .to_text()
        .replace(&format!("{mark:016x}"), "0123456789abcdef");
    let kept = pinned(&cache::MOODS, "txt", text.as_bytes());
    let kept = String::from_utf8(kept)
        .unwrap()
        .replace("0123456789abcdef", &format!("{mark:016x}"));
    let back = Moods::from_text(&kept).unwrap();
    assert_eq!(back.windows.len(), 3);
    assert_eq!(back.windows[2].scores, moods.windows[2].scores);
    assert_eq!(back.windows[1].embedding, moods.windows[1].embedding);
}
/// Every version of every schema keeps its sample.
#[test]
fn every_version_keeps_its_sample() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/schemas");
    for schema in cache::ALL {
        for version in 1..=schema.version {
            let found = std::fs::read_dir(&dir).unwrap().flatten().any(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(&format!("{}-{version}.", schema.name))
            });
            assert!(found, "no sample of {} version {version}", schema.name);
        }
    }
}
