//! The shine's yardstick: made and kept as a song is prepared, from its kept
//! stems' vocals (measured again only for other words or melody); read in
//! as it is sung and never measured there (nor the song's voice touched);
//! one kept before manifests read as it is and taken over by preparation.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jodel_lyrics::{Detail, Line, Lyrics, Source, Timing, Word};
use jodel_playback::stems::{PerStem, Stem, RATE};
use jodel_rhythm::waveform::{Melody, Waveform};

use super::prepare::{self, Kept};
use super::*;
use crate::store::pieces::commit;
use crate::store::pieces::registry::{piece, WAVEFORMS, WAVE_FILE};
use crate::store::song::Songs;

/// A song asked of its preparation, with the words asked for.
type Asked = (PathBuf, Arc<Lyrics>);

/// The notes' pitches, word by word (C4, E4, G4, D4), in hundredths of a
/// MIDI note.
const PITCH: [u16; 4] = [6000, 6400, 6700, 6200];

/// A song sung, prepared as far as its shine's yardstick goes: seven
/// seconds of noise as its file, in its folder among the songs' folders;
/// its two phrases of four words, half a second each, a second apart, on a
/// melody that moves ([`PITCH`]) kept as its analysis's waveform; its stems
/// kept, their vocals singing the notes (a sine at each note's pitch, the
/// rest silent). The words as settled timed are given, never kept: what is
/// measured for them is what is given.
pub(crate) struct SungSong {
    /// The folders, removed after.
    pub(crate) _dir: jodel_testkit::TempDir,
    /// The songs' folders.
    pub(crate) songs: Songs,
    /// The song's file.
    pub(crate) track: PathBuf,
    /// Its folder.
    pub(crate) folder: PathBuf,
    /// Its words as timed.
    pub(crate) lyrics: Arc<Lyrics>,
    /// Its melody, as its analysis keeps it ([`SungSong::keep_analysis`]).
    melody: Melody,
}

/// [`SungSong`] in a new folder named after `tag`.
pub(crate) fn sung_song(tag: &str) -> SungSong {
    let dir = jodel_testkit::TempDir::new(tag);
    let track = dir.join("song.wav");
    let samples: Vec<i16> = (0..7 * 48_000i64)
        .map(|i| ((i * 7919) % 2001 - 1000) as i16)
        .collect();
    durable::write_atomic(&track, &jodel_dsp::wav::pcm16(48_000, 1, &samples)).unwrap();
    let songs = Songs::open(dir.join("songs"));
    let folder = songs.folder(&track).unwrap();
    let mut melody = Melody {
        cents: vec![0; 700],
        sure: vec![0; 700],
    };
    let mut lines = Vec::new();
    for l in 0..2 {
        let from = 1.0 + 3.0 * f64::from(l);
        let words = (0..4)
            .map(|k| {
                let s = from + 0.5 * k as f64;
                for i in (s * 100.0) as usize..((s + 0.5) * 100.0) as usize {
                    melody.cents[i] = PITCH[k];
                    melody.sure[i] = 255;
                }
                Word {
                    start: Some(s),
                    end: Some(s + 0.5),
                    confidence: 0.9,
                    ..Word::new("la")
                }
            })
            .collect();
        lines.push(Line {
            words,
            ..Line::default()
        });
    }
    let lyrics = Arc::new(Lyrics {
        lines,
        source: Source::Lrclib,
        timing: Timing {
            detail: Detail::Words,
            ..Timing::default()
        },
    });
    // The stems: the vocals sing the notes, at their pitch.
    let frames = 7 * RATE as usize;
    let vocals: Vec<f32> = (0..frames)
        .map(|i| {
            let t = i as f64 / f64::from(RATE);
            let frame = (t * 100.0) as usize;
            match melody.cents.get(frame).filter(|&&c| c > 0) {
                Some(&c) => {
                    let hz = 440.0 * 2f64.powf((f64::from(c) - 6900.0) / 1200.0);
                    (0.3 * (std::f64::consts::TAU * hz * t).sin()) as f32
                }
                None => 0.0,
            }
        })
        .collect();
    let silent = vec![0.0f32; frames];
    let to = crate::store::stems::writing(&folder);
    let mut keeping = crate::store::stems::Keeping::create(&to, &track, 48_000, "a test").unwrap();
    keeping
        .push(PerStem(std::array::from_fn(|s| {
            let wave = if s == Stem::Vocals as usize {
                &vocals[..]
            } else {
                &silent[..]
            };
            [wave, wave]
        })))
        .unwrap();
    keeping.finish().unwrap();
    let song = SungSong {
        _dir: dir,
        songs,
        track,
        folder,
        lyrics,
        melody,
    };
    song.keep_analysis();
    song
}

impl SungSong {
    /// The analysis's waveform kept, made from its stems: its melody.
    pub(crate) fn keep_analysis(&self) {
        let waveform = Waveform {
            melody: Some(self.melody.clone()),
            ..Waveform::default()
        };
        let world = SongWorld::of(&self.folder);
        let digests = check::digests(piece(WAVEFORMS), &world).unwrap();
        let wave = crate::store::song::WAVE;
        single::write(
            &self.folder,
            piece(WAVEFORMS),
            &WAVE_FILE,
            &digests,
            &waveform.to_bytes(),
            (wave, None),
        )
        .unwrap();
    }

    /// The analysis's waveform not kept (its manifest gone).
    pub(crate) fn forget_analysis(&self) {
        std::fs::remove_file(commit::manifest_path(&self.folder, WAVEFORMS)).unwrap();
    }

    /// Its waveform as its analysis kept it (what the karaoke reads in).
    pub(crate) fn waveform(&self) -> Arc<Waveform> {
        Arc::new(
            crate::work::rhythm::waveform(&self.folder)
                .unwrap()
                .unwrap(),
        )
    }

    /// Its words as saved by hand with the first word moved later: other
    /// words as timed.
    pub(crate) fn saved_otherwise(&self) -> Arc<Lyrics> {
        let mut saved = Lyrics::clone(&self.lyrics);
        let first = &mut saved.lines[0].words[0];
        first.start = first.start.map(|s| s + 0.1);
        Arc::new(saved)
    }

    /// The shine's piece's manifest, as kept (none: none kept).
    pub(crate) fn shine_manifest(&self) -> Option<String> {
        let path = commit::manifest_path(&self.folder, SHINE);
        std::fs::read_to_string(path).ok()
    }
}

/// A song with stems, words timed and a melody kept: its preparation
/// measures its phrases from its stems' vocals and keeps them for its words
/// and melody (both phrases shining: the vocals sing the notes); prepared
/// again for the same, they stand, nothing measured nor written; for other
/// words (saved by hand), measured again and kept for those.
#[test]
fn preparation_keeps_the_phrases_once_for_the_words_and_melody() {
    let song = sung_song("shine-prepared");
    let key = key(&song.lyrics, &song.waveform());
    assert_eq!(standing(&song.folder, &key).unwrap(), None);
    assert_eq!(
        prepare::keep(&song.folder, &song.lyrics, None, &|| false),
        Ok(Kept::Measured)
    );
    let kept = standing(&song.folder, &key).unwrap().unwrap();
    assert_eq!(kept.phrases.len(), 2);
    assert_eq!(kept.shining(), 2, "the vocals sing the notes");
    let manifest = song.shine_manifest().unwrap();
    assert_eq!(
        prepare::keep(&song.folder, &song.lyrics, None, &|| false),
        Ok(Kept::Stood)
    );
    assert_eq!(song.shine_manifest().unwrap(), manifest, "nothing written");
    let saved = song.saved_otherwise();
    let other = super::key(&saved, &song.waveform());
    assert_ne!(other, key);
    assert_eq!(
        prepare::keep(&song.folder, &saved, None, &|| false),
        Ok(Kept::Measured)
    );
    assert!(standing(&song.folder, &other).unwrap().is_some());
    assert_eq!(
        standing(&song.folder, &key).unwrap(),
        None,
        "kept for the saved words"
    );
}

/// A measuring cut short (Karaoke mode taking the card between two of its
/// hearings) keeps nothing and says so; asked again, it is measured whole.
#[test]
fn a_measuring_cut_short_keeps_nothing() {
    let song = sung_song("shine-cut");
    let asked = std::cell::Cell::new(0);
    let cut = || {
        asked.set(asked.get() + 1);
        asked.get() > 3
    };
    let kept = prepare::keep(&song.folder, &song.lyrics, None, &cut);
    assert_eq!(kept, Ok(Kept::Cut));
    assert!(asked.get() > 3, "asked between hearings");
    assert!(song.shine_manifest().is_none(), "nothing kept");
    let kept = prepare::keep(&song.folder, &song.lyrics, None, &|| false);
    assert_eq!(kept, Ok(Kept::Measured));
}

/// Preparation measures nothing without the song's stems or its analysis
/// kept, and says so: nothing is separated for them.
#[test]
fn preparation_waits_for_the_stems_and_the_analysis() {
    // No stems kept: their file gone.
    let song = sung_song("shine-waits-stems");
    std::fs::remove_file(crate::store::stems::file_in(&song.folder)).unwrap();
    let why = prepare::keep(&song.folder, &song.lyrics, None, &|| false).unwrap_err();
    assert!(why.contains("stems"), "{why}");
    assert!(song.shine_manifest().is_none(), "nothing kept");
    // No analysis kept: its waveform's manifest gone.
    let song = sung_song("shine-waits-analysis");
    song.forget_analysis();
    let why = prepare::keep(&song.folder, &song.lyrics, None, &|| false).unwrap_err();
    assert!(why.contains("analysis"), "{why}");
    assert!(song.shine_manifest().is_none(), "nothing kept");
}

/// The karaoke's reader only reads: a song with none kept for its notes
/// (its stems, melody and words all there) gets none, nothing is measured
/// nor written, and its preparation is asked to measure the very words it
/// shows; once preparation kept them, the reader reads them as kept, asking
/// nothing. Words timed line by line have no shine: nothing read nor asked.
#[test]
fn the_karaoke_reads_what_preparation_kept_and_never_measures() {
    let song = sung_song("shine-reader");
    let asked: Arc<Mutex<Vec<Asked>>> = Arc::default();
    let ask = {
        let asked = Arc::clone(&asked);
        move |p: &Path, l: Arc<Lyrics>, _: Arc<Waveform>| {
            asked.lock().unwrap().push((p.to_owned(), l))
        }
    };
    let waveform = song.waveform();
    let made = |lyrics: &Arc<Lyrics>| Made {
        path: song.track.clone(),
        lyrics: Arc::clone(lyrics),
        waveform: Arc::clone(&waveform),
        kept: 0,
    };
    let mut seen = reader::Seen::default();
    let found = reader::read(Some(&song.songs), &ask, made(&song.lyrics), &mut seen);
    assert!(found.reference.is_none());
    // Read again for the same notes (preparation told something else): not
    // asked twice.
    let again = reader::read(Some(&song.songs), &ask, made(&song.lyrics), &mut seen);
    assert!(again.reference.is_none());
    {
        let asked = asked.lock().unwrap();
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].0, song.track);
        assert!(Arc::ptr_eq(&asked[0].1, &song.lyrics), "the words shown");
    }
    assert!(song.shine_manifest().is_none(), "nothing measured nor kept");
    prepare::keep(&song.folder, &song.lyrics, None, &|| false).unwrap();
    let found = reader::read(Some(&song.songs), &ask, made(&song.lyrics), &mut seen);
    assert_eq!(found.reference.map(|r| r.phrases.len()), Some(2));
    assert_eq!(asked.lock().unwrap().len(), 1, "nothing asked");
    let mut lines = Lyrics::clone(&song.lyrics);
    lines.timing.detail = Detail::Lines;
    let lines = Arc::new(lines);
    let found = reader::read(Some(&song.songs), &ask, made(&lines), &mut seen);
    assert!(found.reference.is_none());
    assert_eq!(asked.lock().unwrap().len(), 1, "nothing asked for lines");
}

/// Preparation's telling reaches the song sung only: told of another song,
/// the karaoke's count stays; told of the song sung, it moves, and the
/// reader, asked again by it for the same notes, reads what preparation
/// kept meanwhile, which the singing takes.
#[test]
fn a_shine_told_kept_is_read_in_again_for_the_song_sung() {
    use crate::core::{update, Action, State};
    let song = sung_song("shine-told");
    let waveform = song.waveform();
    let dir = song.folder.parent().unwrap().to_path_buf();
    let mut state = State::new(dir, crate::config::Config::default());
    let singing = &mut state.karaoke.singing;
    singing.prepare(&song.track, &song.lyrics, &waveform);
    let (tx, read) = std::sync::mpsc::channel();
    let notify: crate::work::outbox::Notify = Arc::new(move || {
        let _ = tx.send(());
    });
    let asks = Arc::new(Mutex::new(0));
    let ask: Ask = {
        let asks = Arc::clone(&asks);
        Arc::new(move |_: &Path, _, _| *asks.lock().unwrap() += 1)
    };
    let mut reader = ShineReader::new(Some(song.songs.clone()), ask, notify);
    let wait = Duration::from_secs(30);
    let mut want = |state: &State| {
        let kept = state.karaoke.shine_kept;
        reader.want(&song.track, (&song.lyrics, &waveform), kept);
        read.recv_timeout(wait).unwrap();
        reader.take().unwrap()
    };
    assert!(want(&state).reference.is_none(), "none kept yet");
    assert_eq!(*asks.lock().unwrap(), 1);
    prepare::keep(&song.folder, &song.lyrics, None, &|| false).unwrap();
    let before = state.karaoke.shine_kept;
    let _ = update(&mut state, Action::ShinePrepared(PathBuf::from("another")));
    assert_eq!(state.karaoke.shine_kept, before, "another song's");
    let _ = update(&mut state, Action::ShinePrepared(song.track.clone()));
    assert_eq!(state.karaoke.shine_kept, before + 1);
    let found = want(&state);
    state.karaoke.singing.set_reference(found.reference);
    assert!(state.karaoke.singing.reference().is_some(), "taken");
    assert_eq!(*asks.lock().unwrap(), 1, "nothing asked again");
}

/// What the karaoke runs as a song is sung holds nothing that measures a
/// voice: the reader and the store it reads through name neither the
/// measuring ([`crate::core::shine::reference::Original`]) nor preparation's,
/// the song's voice or stems, nor the GPU; the microphone's session only
/// reads through the reader.
#[test]
fn nothing_the_karaoke_runs_measures_a_voice() {
    // The code alone: its tests and comments left out.
    let code = |source: &'static str| -> String {
        let source = source.split("#[cfg(test)]").next().unwrap_or(source);
        (source.lines())
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let read = [
        ("shine/mod.rs", code(include_str!("mod.rs"))),
        ("shine/reader.rs", code(include_str!("reader.rs"))),
        ("app/mic.rs", code(include_str!("../../app/mic.rs"))),
    ];
    for (name, source) in read {
        for never in [
            "Original",
            "prepare::",
            "work::voice",
            "store::stems",
            "jodel_gpu",
            "stages::",
            "Separat",
        ] {
            assert!(!source.contains(never), "{name} names {never}");
        }
    }
}

/// A yardstick kept before manifests (`shine.txt`, measured for these
/// words and melody) is read as it is, never measured again; only
/// preparation takes it over under its hash's name; one measured for others
/// is not read.
#[test]
fn shine_kept_before_manifests_is_taken_over_by_preparation() {
    let song = sung_song("shine-before");
    let key = key(&song.lyrics, &song.waveform());
    let reference = crate::core::shine::Reference {
        phrases: vec![None, None],
    };
    let legacy = song.folder.join(crate::store::song::SHINE);
    durable::write_atomic(&legacy, to_text(&key, &reference).as_bytes()).unwrap();
    assert_eq!(kept(&song.folder, "other").unwrap(), None);
    let (_, before) = kept(&song.folder, &key).unwrap().unwrap();
    assert!(before);
    assert_eq!(
        standing(&song.folder, &key).unwrap(),
        Some(reference.clone())
    );
    assert!(
        !commit::found(&song.folder, SHINE).is_parsed(),
        "reading took nothing over"
    );
    assert_eq!(
        prepare::keep(&song.folder, &song.lyrics, None, &|| false),
        Ok(Kept::Stood)
    );
    let m = commit::read(&song.folder, SHINE).unwrap().unwrap();
    assert!(m.adopted.is_some());
    assert!(!legacy.exists());
    assert_eq!(
        kept(&song.folder, &key).unwrap().map(|(_, b)| b),
        Some(false)
    );
    assert_eq!(standing(&song.folder, &key).unwrap(), Some(reference));
}
