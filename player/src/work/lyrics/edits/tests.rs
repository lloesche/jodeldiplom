//! The edits kept: a record written and read back as it was, Save and
//! Audit apart (a save leaves the audit), an audit refused while a sung
//! word has no times, what a save carries over, a file not read never
//! written over, a failed save's copy, Revert setting the record aside, the
//! files older players wrote taken over (nothing lost), the dataset of
//! every audit.

use super::record::{Label, LabelKind, Proposed};
use super::*;
use jodel_lyrics::{Source, WordEdit, GIVEN};

/// Edits as the editor leaves them, timed by the aligner `ctc:test` 44:
/// "Hold me (close) / ♪ / Never let go", "me" moved and sliding in pitch,
/// "(close)" not to be sung and untimed, "Never" not to be sung with the
/// voice set over it, "go" lost by the aligner (no times), the letters of
/// "Hold" heard; confirmed by hand as `status`.
fn sample(status: Hand) -> Lyrics {
    let mut l = Lyrics::parse_text("Hold me (close)\n♪\nNever let go\n", Source::Lrclib);
    for (k, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
        (w.start, w.end, w.confidence) = (Some(10.0 + k as f64), Some(10.5 + k as f64), 0.7);
        w.raw = Some((10.0 + k as f64, 10.4 + k as f64));
    }
    l.lines[0].words[0].letters = vec![0.0, 0.1, 0.2, 0.3];
    l.lines[0].words[1].pin_to(12.34, 12.9);
    l.lines[0].words[1].edit.pitch = Some((6200.0, 6550.5));
    let close = &mut l.lines[0].words[2];
    close.edit.not_sung = true;
    close.clear_times();
    let never = &mut l.lines[2].words[0];
    never.pin_to(20.0, 20.5);
    (never.edit.not_sung, never.edit.voice_db) = (true, Some(-3.0));
    let go = &mut l.lines[2].words[2];
    go.clear_times();
    go.omitted = true;
    confirmed(l, status)
}

/// The aligner the sample's timing came from.
fn maker() -> Maker {
    Maker::new("ctc:test", 44)
}

/// `l` confirmed by hand as `status`, correcting [`maker`].
fn confirmed(mut l: Lyrics, status: Hand) -> Lyrics {
    l.timing.origin = Origin::Aligner(maker()).confirmed(status);
    l
}

/// [`sample`] with "go" timed.
fn fixed(status: Hand) -> Lyrics {
    let mut l = sample(status);
    l.lines[2].words[2].pin_to(16.0, 16.4);
    l
}

/// The song's folder `name` in a temporary data folder.
fn folder(dir: &jodel_testkit::TempDir, name: &str) -> PathBuf {
    dir.join("songs/ab/cd").join(name)
}

/// The bytes of the file `name` of the song's folder `song`, if it has it.
fn bytes(song: &Path, name: &str) -> Option<Vec<u8>> {
    std::fs::read(song.join(name)).ok()
}

#[test]
fn a_record_keeps_the_truth_and_reads_back_as_it_was_written() {
    let dir = jodel_testkit::TempDir::new("record");
    let song = folder(&dir, "abcd");
    let draft = sample(Hand::Saved);
    let record = keep(&song, &draft, Some(214.5), 1_765_600_000).unwrap();
    assert_eq!(load(&song), Some(Kept::Record(Box::new(record.clone()))));
    assert_eq!(record.status(), Hand::Saved);
    assert_eq!(
        (&record.saved, &record.audit),
        (&When::At(1_765_600_000), &None)
    );
    assert_eq!(record.audio.key, "abcd");
    assert_eq!(record.audio.duration, Some(214.5));
    assert_eq!(record.conventions, Conventions::current());
    assert!(record.player.starts_with("jodeldiplom "));
    // The truth: times, marks, a pin, a pitch; a break; nothing the
    // aligner noted (where the path put a word, how sure it was).
    let words: Vec<_> = record.lines.iter().flat_map(|l| &l.words).collect();
    assert!(record.lines[1].is_break && record.lines[1].words.is_empty());
    let me = words[1];
    assert!(me.pinned && me.start == Some(12.34) && me.end == Some(12.9));
    assert_eq!(me.pitch.map(|p| (p.start, p.end)), Some((6200.0, 6550.5)));
    assert!(words[2].backing && words[2].not_sung && words[2].start.is_none());
    assert_eq!((words[3].voice_db, words[3].not_sung), (Some(-3.0), true));
    assert_eq!(words[0].letters, [0.0, 0.1, 0.2, 0.3]);
    assert!(!words[0].pinned && words[0].start == Some(10.0));
    // "go" lost by the aligner: no times, and sung (never "not sung").
    assert!(words[5].start.is_none() && !words[5].not_sung && !words[5].backing);
    // Read back: what was confirmed, as the player holds it.
    let shown = record.lyrics();
    assert_eq!(shown.confirmed(), draft.confirmed());
    let go = &shown.lines[2].words[2];
    assert!(go.omitted && !go.is_timed());
    assert!(shown.words().all(|(_, w)| w.raw.is_none()));
    assert_eq!(shown.lines[0].words[0].confidence, GIVEN);
    let origin = Origin::Hand {
        status: Hand::Saved,
        corrected: Some(maker()),
        audit_kept: false,
    };
    assert_eq!(shown.timing.origin, origin);
    // The aligner's own timing is kept apart: none at hand here.
    let proposal = record.proposal.as_ref().unwrap();
    assert_eq!(proposal.maker.as_deref(), Some("ctc:test"));
    assert!(proposal.words.is_empty());
}

/// An audit is refused while a sung word has no times (also one of no
/// length): nothing written over, what it would have written left beside
/// the record. Timed, or marked not to be sung, it is audited.
#[test]
fn an_audit_needs_every_sung_word_timed() {
    let dir = jodel_testkit::TempDir::new("audit-refused");
    let song = folder(&dir, "abcd");
    let lost = sample(Hand::Audited);
    assert_eq!(
        lost.untimed(),
        1,
        "\"go\" alone: not sung and backing words need no times"
    );
    let refused = keep(&song, &lost, None, 1).unwrap_err();
    assert!(
        refused.why.contains("every sung word timed"),
        "{}",
        refused.why
    );
    assert_eq!(load(&song), None, "nothing written");
    let rescued = refused.rescued.unwrap();
    assert_eq!(rescued, song.join("lyric-edits.unsaved.1.txt"));
    assert!(rescued.is_file());
    // No length is no time.
    let mut flat = fixed(Hand::Audited);
    flat.lines[2].words[2].pin_to(16.0, 16.0);
    assert!(keep(&song, &flat, None, 1).is_err());
    // Saved, it is kept as it is, the word still lost.
    keep(&song, &sample(Hand::Saved), None, 1).unwrap();
    let mut not_sung = sample(Hand::Audited);
    not_sung.lines[2].words[2].edit.not_sung = true;
    for audited in [fixed(Hand::Audited), not_sung] {
        let record = keep(&song, &audited, None, 2).unwrap();
        assert_eq!(record.status(), Hand::Audited);
        let audit = record.audit.as_ref().unwrap();
        assert_eq!(
            (&audit.at, audit.conventions, audit.untimed),
            (&When::At(2), Some(1), 0)
        );
        assert!(load(&song).unwrap().is_audited());
    }
    // Lyrics no hand confirmed are not a record.
    let mut machine = sample(Hand::Saved);
    machine.timing.origin = Origin::Aligner(maker());
    assert!(keep(&song, &machine, None, 3).is_err());
}

/// A save after an audit (Save, or the autosave as Edit Mode is left)
/// keeps the audit as it was beside the lines it changes: the song is no
/// longer audited, the audit's truth is not lost; a new audit replaces it.
#[test]
fn a_save_after_an_audit_keeps_the_audit() {
    let dir = jodel_testkit::TempDir::new("audit-kept");
    let song = folder(&dir, "abcd");
    let audited = keep(&song, &fixed(Hand::Audited), None, 10).unwrap();
    let truth = audited.audit.clone().unwrap();
    let mut moved = fixed(Hand::Saved);
    moved.lines[0].words[0].pin_to(9.9, 10.4);
    let saved = keep(&song, &moved, None, 20).unwrap();
    assert_eq!(saved.status(), Hand::Saved);
    assert_eq!(saved.audit, Some(truth.clone()));
    assert_eq!(saved.saved, When::At(20));
    assert_ne!(saved.lines, truth.lines);
    // Saved back as it was audited: audited again, the audit as it was.
    let back = keep(&song, &fixed(Hand::Saved), None, 30).unwrap();
    assert_eq!((back.status(), back.audit), (Hand::Audited, Some(truth)));
    // Audited anew: the new audit, now.
    let again = keep(&song, &confirmed(moved, Hand::Audited), None, 40).unwrap();
    let audit = again.audit.unwrap();
    assert_eq!((audit.at, audit.lines), (When::At(40), again.lines));
}

/// What the lyrics do not hold is carried over by a save: the labels set
/// (by hand, later), the proposal kept. The proposal's words are the
/// aligner's timing as the song's folder keeps it, exactly as it gave
/// them, each paired with the word of the audit it timed.
#[test]
fn a_save_carries_over_what_the_lyrics_do_not_hold() {
    let dir = jodel_testkit::TempDir::new("record-carried");
    let song = folder(&dir, "abcd");
    // The aligner's own timing of the text, as the song's folder keeps it.
    let found = Lyrics::parse_text("Hold me (close)\n♪\nNever let go\n", Source::Lrclib);
    let mut timed = sample(Hand::Saved);
    timed.lines[0].words[1].edit = WordEdit::default();
    (timed.lines[0].words[1].start, timed.lines[0].words[1].end) = (Some(12.5), Some(12.8));
    timed.timing.origin = Origin::Aligner(maker());
    timed.timing.detail = jodel_lyrics::Detail::Words;
    super::super::store::store_timed(&song, &found, &timed).unwrap();
    let first = keep(&song, &fixed(Hand::Audited), None, 100).unwrap();
    let words = &first.proposal.as_ref().unwrap().words;
    assert_eq!(words.len(), 6);
    assert_eq!((words[1].start, words[1].end), (Some(12.5), Some(12.8)));
    assert_eq!((words[5].start, words[5].end), (None, None), "left out");
    let places: Vec<_> = words.iter().map(|w| w.word).collect();
    assert_eq!(places, (0..6).map(Some).collect::<Vec<_>>());
    let mut labelled = first.clone();
    labelled.labels = vec![Label {
        kind: LabelKind::Breath,
        start: 9.5,
        end: 9.8,
    }];
    let proposal = labelled.proposal.as_mut().unwrap();
    proposal.words.truncate(1);
    durable::write_atomic(&song.join(LYRIC_EDITS), to_text(&labelled).as_bytes()).unwrap();
    let again = keep(&song, &fixed(Hand::Saved), None, 200).unwrap();
    assert_eq!(again.labels, labelled.labels);
    assert_eq!(again.proposal, labelled.proposal);
}

/// Edit Mode's labels are kept with its lyrics, saved or audited, in place
/// of the record's, and read back as written (overlapping ones too); a
/// save without them (not read) keeps the record's; none are read of a
/// song with no record, and none where its record cannot be read.
#[test]
fn labels_are_kept_with_the_lyrics_and_read_back() {
    let dir = jodel_testkit::TempDir::new("record-labels");
    let song = folder(&dir, "abcd");
    assert_eq!(labels(&song), Some(Vec::new()));
    let label = |kind, start, end| Label { kind, start, end };
    let set = vec![
        label(LabelKind::BackingVocals, 10.0, 14.0),
        label(LabelKind::Breath, 11.5, 11.8),
        label(LabelKind::VoiceLikeInstrument, 20.0, 21.0),
    ];
    let work = |hand, labels: Option<Vec<Label>>| HandWork {
        lyrics: fixed(hand),
        labels,
        serial: 1,
    };
    let saved = keep_work(&song, &work(Hand::Saved, Some(set.clone())), None, 10).unwrap();
    assert_eq!(saved.labels, set);
    assert_eq!(labels(&song), Some(set.clone()));
    let audited = keep_work(&song, &work(Hand::Audited, None), None, 20).unwrap();
    assert_eq!(
        (audited.status(), audited.labels),
        (Hand::Audited, set.clone())
    );
    let fewer = vec![set[2]];
    keep_work(&song, &work(Hand::Audited, Some(fewer.clone())), None, 30).unwrap();
    assert_eq!(labels(&song), Some(fewer));
    durable::write_atomic(&song.join(LYRIC_EDITS), b"damaged").unwrap();
    assert_eq!(labels(&song), None);
}

/// The proposal's words pair with the record's by their texts in order: a
/// word the user put in pairs with none of the aligner's, one they took
/// out with none of theirs.
#[test]
fn a_proposal_pairs_with_the_words_it_timed() {
    let truth = record::lines_of(&Lyrics::parse_text("a b c a\n", Source::Lrclib));
    let given = |text: &str| Proposed {
        text: text.into(),
        start: Some(1.0),
        end: Some(0.5),
        word: None,
    };
    let mut words: Vec<_> = ["a", "x", "c", "a", "d"].into_iter().map(given).collect();
    record::pair(&mut words, &truth);
    let places: Vec<_> = words.iter().map(|w| w.word).collect();
    assert_eq!(places, [Some(0), None, Some(2), Some(3), None]);
}

/// A migrated audit's proposal, whose aligner's name was not kept, finds
/// its words by the version alone, as the dataset is gathered (nothing
/// written) and when it is next saved.
#[test]
fn a_proposal_known_by_its_version_finds_its_words() {
    let dir = jodel_testkit::TempDir::new("proposal-version");
    let songs = dir.join("songs");
    let song = songs.join("01/23/0123456789abcdef0123456789abcdef");
    let text = std::fs::read_to_string(sample_v3()).unwrap();
    durable::write_atomic(&song.join(LYRIC_EDITS), text.as_bytes()).unwrap();
    let found = Lyrics::parse_text("Hold me (close)\n♪\nNever let go\n", Source::Lrclib);
    let mut timed = found.clone();
    for (k, w) in timed
        .lines
        .iter_mut()
        .flat_map(|l| &mut l.words)
        .enumerate()
    {
        (w.start, w.end) = (Some(10.0 + k as f64), Some(10.25 + k as f64));
    }
    timed.timing.origin = Origin::Aligner(Maker::new("ctc:other", 44));
    timed.timing.detail = jodel_lyrics::Detail::Words;
    super::super::store::store_timed(&song, &found, &timed).unwrap();
    let before = bytes(&song, LYRIC_EDITS);
    let gathered = audits(&songs).unwrap();
    let proposal = gathered[0].proposal.as_ref().unwrap();
    assert_eq!((proposal.maker.as_deref(), proposal.version), (None, 44));
    assert_eq!(proposal.words.len(), 6);
    assert_eq!(proposal.words[0].word, Some(0));
    assert_eq!(bytes(&song, LYRIC_EDITS), before, "nothing written");
}

/// The pinned version 3 audit, written by the player at 0aefa7cf.
fn sample_v3() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/schemas/lyric-edits-3-audit.txt")
}

/// Records kept are found again, also while the data folder moves (where
/// they still are until they come over), new ones go where the folder
/// goes, and Revert sets them aside.
#[test]
fn edits_are_kept_and_found_while_the_data_folder_moves() {
    let dir = jodel_testkit::TempDir::new("edits");
    let (old, new) = (dir.join("old"), dir.join("new"));
    let (song, moved) = (old.join("songs/ab/cd/abcd"), new.join("songs/ab/cd/abcd"));
    assert_eq!(load(&song), None);
    let edits = sample(Hand::Saved);
    let record = Kept::Record(Box::new(keep(&song, &edits, None, 1).unwrap()));
    assert_eq!(load(&song), Some(record.clone()));
    // Another song: none.
    assert_eq!(load(&old.join("songs/ab/cd/abce")), None);
    // The data folder moves: found where they are, then where they went.
    let settings = dir.join("settings");
    crate::store::mover::begin(&settings, &[(old.clone(), new.clone())]).unwrap();
    assert_eq!(load(&song), Some(record.clone()));
    crate::store::mover::finish(&settings);
    assert_eq!(load(&moved), Some(record.clone()));
    assert_eq!(load(&song), Some(record.clone()));
    // New edits go where the folder is now; reverted, set aside.
    let mut more = edits.clone();
    more.lines[0].words[0].edit.not_sung = true;
    let more = Kept::Record(Box::new(keep(&song, &more, None, 2).unwrap()));
    assert_eq!(load(&moved), Some(more));
    forget(&song, 3).unwrap();
    assert_eq!(load(&song), None);
    assert_eq!(load(&moved), None);
    assert!(bytes(&moved, "lyric-edits.reverted.3.txt").is_some());
}

/// A file that is not read (damaged, a newer player's, another song's) is
/// never written over: the save is refused, saying why, the file left as
/// it is and what would have been written left beside it.
#[test]
fn keep_never_writes_over_a_file_it_cannot_read() {
    let dir = jodel_testkit::TempDir::new("keep-unread");
    let song = folder(&dir, "abcd");
    let newer = to_text(&keep(&song, &sample(Hand::Saved), None, 1).unwrap())
        .replace("lyric-edits 4", "lyric-edits 5");
    let other = to_text(&keep(&folder(&dir, "ef01"), &sample(Hand::Saved), None, 1).unwrap());
    let cases = [
        (b"broken".to_vec(), Unread::Damaged),
        (newer.into_bytes(), Unread::Newer),
        (other.into_bytes(), Unread::OtherSong),
    ];
    for (kept, why) in cases {
        durable::write_atomic(&song.join(LYRIC_EDITS), &kept).unwrap();
        assert_eq!(checked(&song).unwrap_err().to_string(), why.why());
        let refused = keep(&song, &fixed(Hand::Audited), None, 2).unwrap_err();
        assert_eq!(refused.why, why.why());
        assert_eq!(
            bytes(&song, LYRIC_EDITS),
            Some(kept),
            "{why:?}: left as it is"
        );
        let rescued = std::fs::read_to_string(refused.rescued.unwrap()).unwrap();
        assert!(
            rescued.contains("\"audit\": {"),
            "{why:?}: the audit kept beside"
        );
    }
}

/// Revert sets the record aside, named by when, beside every one set aside
/// before (never over one: two in the same second each have their own),
/// never deletes it; with no record it does nothing. An audit reverted,
/// then edits saved and reverted again: both kept, the audit among them.
#[test]
fn revert_sets_the_record_aside_and_loses_none() {
    let dir = jodel_testkit::TempDir::new("revert-aside");
    let song = folder(&dir, "abcd");
    forget(&song, 1).unwrap();
    assert!(mover::names(&song).is_empty());
    let audited = to_text(&keep(&song, &fixed(Hand::Audited), None, 1).unwrap());
    forget(&song, 10).unwrap();
    assert_eq!(load(&song), None);
    let saved = to_text(&keep(&song, &sample(Hand::Saved), None, 11).unwrap());
    forget(&song, 10).unwrap();
    assert_eq!(load(&song), None);
    let first = bytes(&song, "lyric-edits.reverted.10.txt").unwrap();
    let second = bytes(&song, "lyric-edits.reverted.11.txt").unwrap();
    assert_eq!((first, second), (audited.into_bytes(), saved.into_bytes()));
    let kept = String::from_utf8(bytes(&song, "lyric-edits.reverted.10.txt").unwrap()).unwrap();
    assert!(matches!(from_text(&kept, "abcd"), Ok(k) if k.is_audited()));
}

/// The conventions of a record are any version known, the earlier ones
/// too: a version added later leaves the records written under an older
/// one readable; one not known is not read.
#[test]
fn records_under_earlier_conventions_stay_readable() {
    let dir = jodel_testkit::TempDir::new("conventions");
    let record = keep(&folder(&dir, "abcd"), &fixed(Hand::Audited), None, 1).unwrap();
    let older = record::KNOWN[0];
    let later = record::Conventions {
        version: older.version + 1,
        ..older
    };
    assert!(record.valid_under("abcd", &[older, later]));
    let newer = Record {
        conventions: later,
        ..record.clone()
    };
    assert!(!newer.valid("abcd"), "not known to this player");
    assert!(newer.valid_under("abcd", &[older, later]));
    let mut audit = record.clone();
    audit.audit.as_mut().unwrap().conventions = Some(later.version);
    assert!(!audit.valid("abcd") && audit.valid_under("abcd", &[older, later]));
}
/// A version 2 file (pins only) as an older player wrote it.
const PINS: &str = "jodeldiplom-cache lyric-edits 2 by jodeldiplom 0.0.9\n\
    key abcd\nsource lrclib\nline\nword - - - Hold\n\
    word 12.340000 12.900000 pitch:6200>6550.5 me\nword - - not-sung (close)\n\
    break\nline\nword 20.000000 20.500000 not-sung,voice:-3 Never\n\
    word - - - let\nword - - - go\n";

/// An older player's pin-only edits read as they were: the words, their
/// marks, and only the times set by hand (the aligner times the rest);
/// every version of them, the first without pitches too.
#[test]
fn an_older_players_pins_read_as_they_were() {
    for version in 1..=3 {
        let text = PINS.replace("edits 2", &format!("edits {version}"));
        let Ok(Kept::Pins(pins)) = from_text(&text, "abcd") else {
            panic!("version {version} not read");
        };
        assert_eq!(pins.timing.origin, Origin::Source);
        let edits = sample(Hand::Saved).edits();
        assert_eq!(pins.lines.len(), 3);
        for (a, b) in pins.words().zip(edits.words()) {
            assert_eq!((&a.1.text, a.1.edit), (&b.1.text, b.1.edit));
            assert_eq!(a.1.backing, b.1.backing);
        }
        assert!(!pins.lines[0].words[0].is_timed());
    }
    // One written before songs had folders of their own: read all the same.
    let older = PINS.replace("key abcd", "key /music/a.flac 1");
    assert!(matches!(from_text(&older, "abcd"), Ok(Kept::Pins(_))));
    // The first version: no pitches; a pitch that is no number is no file.
    let first = "jodeldiplom-cache lyric-edits 1 by jodeldiplom x\nkey k\nsource lrclib\n\
                 line\nword - - - Hold\nword 1.000000 1.500000 not-sung,voice:-3 me\n";
    let Ok(Kept::Pins(edits)) = from_text(first, "k") else {
        panic!("not read")
    };
    let me = &edits.lines[0].words[1];
    assert_eq!(me.edit.pin, Some((1.0, 1.5)));
    assert!(me.edit.not_sung && me.edit.pitch.is_none());
    let bad = first.replace("voice:-3", "pitch:60>x");
    assert_eq!(from_text(&bad, "k"), Err(Unread::Damaged));
}

/// An older player's file is kept beside the record as it was before it
/// is first written over (taken over, or saved), and never written over
/// itself.
#[test]
fn an_older_players_file_is_kept_before_it_is_written_over() {
    let dir = jodel_testkit::TempDir::new("original-kept");
    let song = folder(&dir, "abcd");
    durable::write_atomic(&song.join(LYRIC_EDITS), PINS.as_bytes()).unwrap();
    let mut timed = sample(Hand::Saved);
    timed.timing.origin = Origin::Aligner(maker());
    let record = take_over(&song, &timed, None, 5).unwrap();
    assert_eq!(record.status(), Hand::Saved);
    assert_eq!(bytes(&song, &original(2)), Some(PINS.as_bytes().to_vec()));
    keep(&song, &fixed(Hand::Audited), None, 6).unwrap();
    assert_eq!(bytes(&song, &original(2)), Some(PINS.as_bytes().to_vec()));
    assert!(bytes(&song, &original(4)).is_none());
}

/// A record damaged (a time not in order, a word with white space, a
/// pinned word with no times, an audit made now with a word untimed or no
/// time, a proposal paired with a word not there) is not read.
#[test]
fn a_damaged_record_is_not_read() {
    let dir = jodel_testkit::TempDir::new("record-damaged");
    let song = folder(&dir, "abcd");
    let record = keep(&song, &fixed(Hand::Audited), None, 1).unwrap();
    assert!(record.valid("abcd"));
    let mut bad = Vec::new();
    let mut reversed = record.clone();
    reversed.lines[0].words[0].end = Some(1.0);
    bad.push(reversed);
    let mut spaced = record.clone();
    spaced.lines[0].words[0].text = "two words".into();
    bad.push(spaced);
    let mut half = record.clone();
    half.lines[0].words[0].end = None;
    bad.push(half);
    let mut pinned = record.clone();
    pinned.lines[0].words[2].pinned = true;
    bad.push(pinned);
    let mut lost = record.clone();
    let audit = lost.audit.as_mut().unwrap();
    (audit.lines[2].words[2].start, audit.lines[2].words[2].end) = (None, None);
    audit.untimed = 1;
    bad.push(lost);
    let mut timeless = record.clone();
    timeless.audit.as_mut().unwrap().at = When::TakenOver { player: "x".into() };
    bad.push(timeless);
    let mut far = record.clone();
    far.proposal = Some(Proposal {
        maker: None,
        version: 1,
        words: vec![Proposed {
            text: "x".into(),
            start: None,
            end: None,
            word: Some(99),
        }],
    });
    bad.push(far);
    for r in bad {
        assert!(!r.valid("abcd"), "{r:?}");
        assert_eq!(from_text(&to_text(&r), "abcd"), Err(Unread::Damaged));
    }
    durable::write_atomic(&song.join(LYRIC_EDITS), b"broken").unwrap();
    assert!(checked(&song).is_err());
    assert_eq!(bytes(&song, LYRIC_EDITS), Some(b"broken".to_vec()));
}

/// Every record with an audit in the songs' folder, in the order of their
/// keys, a line each with its music file's path: one saved since its audit
/// is in it (its audit the truth); saved records and older players' pins
/// are not.
#[test]
fn the_dataset_holds_every_audit_a_line() {
    let dir = jodel_testkit::TempDir::new("dataset");
    let songs = dir.join("songs");
    let second = keep(
        &songs.join("ff/00/ff00"),
        &fixed(Hand::Audited),
        Some(3.5),
        2,
    )
    .unwrap();
    let first = keep(&songs.join("01/23/0123"), &fixed(Hand::Audited), None, 1).unwrap();
    let mut moved = fixed(Hand::Saved);
    moved.lines[0].words[0].pin_to(9.0, 9.5);
    let first = Record {
        lines: keep(&songs.join("01/23/0123"), &moved, None, 3)
            .unwrap()
            .lines,
        saved: When::At(3),
        ..first
    };
    keep(&songs.join("45/67/4567"), &sample(Hand::Saved), None, 3).unwrap();
    durable::write_atomic(&songs.join("89/ab/89ab").join(LYRIC_EDITS), PINS.as_bytes()).unwrap();
    durable::create_dir_all(&songs.join("cd/ef/cdef")).unwrap();
    let gathered = audits(&songs).unwrap();
    assert_eq!(gathered, [first.clone(), second]);
    let line = dataset_line(&first, Some(Path::new("/music/a.flac")));
    assert!(line.ends_with("}\n") && line.lines().count() == 1);
    let read: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(read["path"], "/music/a.flac");
    assert_eq!(read["audio"]["key"], "0123");
    assert_eq!(read["audit"]["at"]["at"], 1);
    let back: Record = serde_json::from_str(&line).unwrap();
    assert_eq!(back, first);
    // A damaged file is named, not passed over.
    durable::write_atomic(&songs.join("01/23/0123").join(LYRIC_EDITS), b"broken").unwrap();
    let error = audits(&songs).unwrap_err().to_string();
    assert!(error.contains("0123"), "{error}");
}
