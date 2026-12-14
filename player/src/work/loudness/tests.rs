//! The loudness's file read back whole or not at all; measured from the
//! stems kept, the voice at the karaoke's default level, and kept; one of
//! an older version, from the file, or at another voice level measured
//! again (the loudness alone); one kept before manifests taken over.

use std::cell::RefCell;

use super::*;

/// Whether a current loudness stands in the song's folder `song`.
fn stands(song: &Path) -> bool {
    standing(song).unwrap().is_some()
}

/// A song (five seconds of noise, as a WAV) in a folder of its own, the
/// songs' folders beside it, and its folder there.
fn a_song(tag: &str) -> (jodel_testkit::TempDir, Songs, PathBuf, PathBuf) {
    let dir = jodel_testkit::TempDir::new(tag);
    let track = dir.join("noise.wav");
    let samples: Vec<i16> = (0..5 * 48_000)
        .map(|i| ((i * 7919) % 2001 - 1000) as i16)
        .collect();
    durable::write_atomic(&track, &jodel_dsp::wav::pcm16(48_000, 1, &samples)).unwrap();
    let songs = Songs::open(dir.join("songs"));
    let folder = songs.folder(&track).unwrap();
    (dir, songs, track, folder)
}

/// Five seconds of stems kept for the song at `track` in its folder
/// `song`, as a separation keeps them: each a stereo sine at 1 kHz
/// peaking at its amplitude (bass, drums, other, vocals).
fn stems(song: &Path, track: &Path, amplitudes: [f32; 4]) {
    let frames = 5 * RATE as usize;
    let waves: Vec<Vec<f32>> = amplitudes
        .iter()
        .map(|&a| {
            (0..frames)
                .map(|i| {
                    let t = i as f64 / f64::from(RATE);
                    a * (std::f64::consts::TAU * 1_000.0 * t).sin() as f32
                })
                .collect()
        })
        .collect();
    let to = crate::store::stems::writing(song);
    let mut keeping = crate::store::stems::Keeping::create(&to, track, 48_000, "a test").unwrap();
    keeping
        .push(PerStem(std::array::from_fn(|s| {
            [&waves[s][..], &waves[s][..]]
        })))
        .unwrap();
    keeping.finish().unwrap();
}

/// The stems kept measured, what was told in order.
fn measured(song: &Path) -> (Measured, Vec<Heard>) {
    let told = RefCell::new(Vec::new());
    let m = measure_kept(song, &|h| told.borrow_mut().push(h)).unwrap();
    (m, told.into_inner())
}

/// A kept loudness reads back as it was written (its curve to a tenth
/// of a LU, silence as silence), at any count of values, a line short
/// or full; one not whole, of version 1 (no curve), or measured from the
/// file (an older player's), is not read.
#[test]
fn a_kept_loudness_reads_back_and_says_what_it_was_measured_from() {
    let ninf = f64::NEG_INFINITY;
    let curve = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|k| {
                if k % 7 == 3 {
                    ninf
                } else {
                    (k as f64 - 300.0) / 10.0
                }
            })
            .collect()
    };
    for n in [0, 1, 9, 10, 11, 20, 1_234] {
        for measured in [
            Measured {
                lufs: Some(-14.96),
                short: curve(n),
                voice_db: ninf,
            },
            Measured {
                lufs: None,
                short: curve(n),
                voice_db: -6.0,
            },
        ] {
            assert_eq!(from_text(&to_text(&measured)), Some(measured));
        }
    }
    let tenths = Measured {
        lufs: Some(-9.0),
        short: vec![-12.34, -12.36],
        voice_db: ninf,
    };
    let read = from_text(&to_text(&tenths)).unwrap();
    assert_eq!(read.short, [-12.3, -12.4]);
    assert_eq!(from_text("lufs -9.0\nfrom file\n"), None);
    let v1 = crate::store::cache::Schema::cache("loudness", 1);
    assert_eq!(from_text(&v1.wrap("lufs -9.000\nfrom file\n")), None);
    let file = to_text(&tenths).replace("from stems voice -inf", "from file");
    assert_eq!(from_text(&file), None, "{file}");
    // Not whole: a value missing, one more, a line too many, a word.
    let text = to_text(&Measured {
        short: curve(12),
        ..tenths
    });
    for broken in [
        text.replace(" -28.9\n", "\n"),
        text.replace("-29.1", "-29.1 -1.0"),
        format!("{text}-3.0\n"),
        text.replace("-29.5", "loud"),
        text.replace("short 12", "short 13"),
        text.replace("short 12", "short 11"),
        text.replace("-29.5", "NaN"),
    ] {
        assert_ne!(broken, text);
        assert_eq!(from_text(&broken), None, "{broken}");
    }
}

/// The stems kept are measured as the karaoke plays them (the voice muted
/// at the tab's default: a loud voice counts for nothing), kept, and stand
/// from then on; the step is told as under way, then the stems.
#[test]
fn the_stems_kept_are_measured_with_the_voice_as_the_karaoke_plays_it() {
    assert_eq!(default_voice_db(), f64::NEG_INFINITY, "the voice muted");
    let (_dir, _songs, track, song) = a_song("loudness-stems");
    stems(&song, &track, [0.1, 0.0, 0.0, 0.9]);
    assert!(!stands(&song), "none measured yet");
    let (m, told) = measured(&song);
    assert_eq!(told, [Heard::Measuring, Heard::Stems]);
    assert!((m.lufs.unwrap() + 20.0).abs() < 0.1, "{m:?}");
    assert_eq!(m.voice_db, f64::NEG_INFINITY);
    // Five seconds: 50 steps, 21 windows of 3 s.
    assert_eq!(m.short.len(), 21);
    let kept = standing(&song).unwrap().unwrap();
    assert_eq!(kept.short.len(), 21);
    assert!((kept.lufs.unwrap() - m.lufs.unwrap()).abs() < 1e-3);
    assert!(stands(&song));
    // No stems kept: nothing to measure, nothing told.
    let (_dir, _songs, _track, bare) = a_song("loudness-no-stems");
    let told = RefCell::new(Vec::new());
    assert!(measure_kept(&bare, &|h| told.borrow_mut().push(h)).is_err());
    assert!(told.into_inner().is_empty());
}

/// The stems fed as they are separated measure what the stems kept read
/// back measure: the same loudness, to a hundredth of a LU.
#[test]
fn the_stems_fed_as_separated_measure_as_kept() {
    let (_dir, _songs, track, song) = a_song("loudness-feed");
    stems(&song, &track, [0.05, 0.1, 0.02, 0.5]);
    let (kept, _) = measured(&song);
    let frames = 5 * RATE as usize;
    let mut feed = Feed::new();
    let wave = |a: f32, i: usize| {
        let t = i as f64 / f64::from(RATE);
        a * (std::f64::consts::TAU * 1_000.0 * t).sin() as f32
    };
    // In uneven blocks, as chunks come from the separator.
    let mut at = 0;
    for len in [1_000, 44_100, 7, 100_000].into_iter().cycle() {
        if at >= frames {
            break;
        }
        let end = (at + len).min(frames);
        let waves: Vec<Vec<f32>> = [0.05, 0.1, 0.02, 0.5]
            .iter()
            .map(|&a| (at..end).map(|i| wave(a, i)).collect())
            .collect();
        feed.take(&PerStem(std::array::from_fn(|s| {
            [&waves[s][..], &waves[s][..]]
        })));
        at = end;
    }
    let fed = feed.finish();
    assert!((fed.lufs.unwrap() - kept.lufs.unwrap()).abs() < 0.01);
    assert_eq!(fed.short.len(), kept.short.len());
    for (a, b) in fed.short.iter().zip(&kept.short) {
        assert!((a - b).abs() < 0.06, "{a} {b}");
    }
}

/// One kept in version 1 (no curve), or measured from the file (an older
/// player's), does not stand: measured again from the stems, and written
/// over in this version.
#[test]
fn an_old_or_file_loudness_is_measured_again() {
    let (_dir, _songs, track, song) = a_song("loudness-old");
    stems(&song, &track, [0.1, 0.0, 0.0, 0.0]);
    let legacy = song.join(crate::store::song::LOUDNESS);
    let v1 = crate::store::cache::Schema::cache("loudness", 1);
    durable::write_atomic(&legacy, v1.wrap("lufs -10.000\nfrom file\n").as_bytes()).unwrap();
    assert!(!stands(&song));
    let file = Measured {
        lufs: Some(-10.0),
        short: vec![-10.0; 3],
        voice_db: default_voice_db(),
    };
    let from = format!("from stems voice {}", default_voice_db());
    let text = to_text(&file).replace(&from, "from file");
    durable::write_atomic(&legacy, text.as_bytes()).unwrap();
    assert!(!stands(&song));
    let (m, _) = measured(&song);
    assert_ne!(m.lufs, Some(-10.0));
    assert_eq!(standing(&song).unwrap(), from_text(&to_text(&m)));
}

/// One stands while the voice's default level is the one it was measured
/// at.
#[test]
fn a_kept_loudness_stands_only_while_it_says_what_plays() {
    let stems = |voice_db| Measured {
        lufs: Some(-11.0),
        short: Vec::new(),
        voice_db,
    };
    assert!(current(&stems(default_voice_db())));
    assert!(!current(&stems(-6.0)));
}

/// The karaoke's voice level other than the loudness was measured at:
/// the loudness alone is owed again (the stems kept, never separated
/// again); the yardstick beside it stays as it was, byte for byte.
#[test]
fn voice_level_remeasures_only_loudness() {
    use crate::store::pieces::commit::manifest_path;
    use crate::store::pieces::registry::{LOUDNESS as PIECE, SHINE, STEMS};
    let (_dir, _songs, track, folder) = a_song("loudness-voice");
    stems(&folder, &track, [0.1, 0.0, 0.0, 0.0]);
    let (m, _) = measured(&folder);
    let reference = crate::core::shine::Reference {
        phrases: vec![None],
    };
    crate::work::shine::store(&folder, "k", &reference).unwrap();
    let shine = std::fs::read_to_string(manifest_path(&folder, SHINE)).unwrap();
    let separated = std::fs::read_to_string(manifest_path(&folder, STEMS)).unwrap();
    assert!(stands(&folder));
    // As the setting changed would leave it: measured at another level.
    let file = manifest_path(&folder, PIECE);
    let text = std::fs::read_to_string(&file).unwrap();
    let mut other = crate::store::pieces::Manifest::from_text(&text).unwrap();
    let level = other
        .inputs
        .iter_mut()
        .find(|i| i.view == "voice-db/1")
        .unwrap();
    level.digest = crate::store::pieces::Digest::Xxh3(crate::store::pieces::Hash::of(b"-6"));
    durable::write_atomic(&file, other.to_text().as_bytes()).unwrap();
    assert!(!stands(&folder), "to be measured again");
    let (again, _) = measured(&folder);
    assert_eq!(again.lufs.map(f64::to_bits), m.lufs.map(f64::to_bits));
    assert!(stands(&folder));
    assert_eq!(
        std::fs::read_to_string(manifest_path(&folder, SHINE)).unwrap(),
        shine
    );
    assert_eq!(
        std::fs::read_to_string(manifest_path(&folder, STEMS)).unwrap(),
        separated,
        "never separated again"
    );
    assert!(crate::work::shine::standing(&folder, "k")
        .unwrap()
        .is_some());
}

/// A loudness kept before manifests that still says what plays stands as
/// it is (not measured again), only read; taken over (by the analysis's
/// threads) under its hash's name.
#[test]
fn loudness_kept_before_manifests_is_taken_over() {
    use crate::store::pieces::commit;
    use crate::store::pieces::registry::LOUDNESS as PIECE;
    let (_dir, _songs, track, folder) = a_song("loudness-before");
    stems(&folder, &track, [0.1, 0.0, 0.0, 0.0]);
    let before = Measured {
        lufs: Some(-10.0),
        short: vec![-10.0; 3],
        voice_db: default_voice_db(),
    };
    let legacy = folder.join(crate::store::song::LOUDNESS);
    durable::write_atomic(&legacy, to_text(&before).as_bytes()).unwrap();
    let m = standing(&folder).unwrap().unwrap();
    assert_eq!(m.lufs, Some(-10.0), "not measured again");
    assert!(legacy.exists(), "only read");
    assert!(commit::read(&folder, PIECE).unwrap().is_none());
    adopt(&folder).unwrap();
    let kept = commit::read(&folder, PIECE).unwrap().unwrap();
    assert!(kept.adopted.is_some());
    assert!(!legacy.exists());
    let read = standing(&folder).unwrap().map(|m| m.lufs);
    assert_eq!(read, Some(Some(-10.0)));
}

/// The karaoke reads a song's loudness in as its course, by the index;
/// none where none stands.
#[test]
fn the_reader_reads_the_course_kept() {
    let (_dir, songs, track, folder) = a_song("loudness-read");
    assert!(read(Some(&songs), track.clone()).course.is_none());
    stems(&folder, &track, [0.1, 0.0, 0.0, 0.0]);
    let (m, _) = measured(&folder);
    let found = read(Some(&songs), track.clone());
    assert_eq!(found.path, track);
    let kept = from_text(&to_text(&m)).unwrap();
    assert_eq!(found.course.as_deref(), Some(&kept.course()));
    assert!(read(None, track).course.is_none());
}
