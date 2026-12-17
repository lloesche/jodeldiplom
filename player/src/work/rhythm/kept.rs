//! The analyses kept on disk: in each song's folder
//! ([`crate::store::song`]) its analysis as a small text file
//! ([`to_text`]: its beats, bars, key and the rest, under the recipe that
//! made it: [`cache_key`]) and its waveform beside it.

use std::fmt::Write as _;
use std::io;
use std::path::Path;

use jodel_rhythm::meter::{Grouping, Span};
use jodel_rhythm::waveform::Waveform;
use jodel_rhythm::{Analysis, CandidateReport, Method, Region, VERSION};

use crate::core::RhythmRecipe;
use crate::store::cache;
use crate::store::pieces::registry::piece;
use crate::store::pieces::registry::{ANALYSIS, BEATS_FILE, WAVEFORMS, WAVE_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, single, PieceId};

/// What made an analysis, `vVERSION METHODS`: the analysis version and the
/// methods (and `+stems` where the cues listened to stems). Kept in the
/// file and compared when it is read: another recipe, analysed again.
pub fn cache_key(methods: &[Method], stems: bool) -> String {
    let ids: Vec<&str> = methods.iter().map(|m| m.id()).collect();
    let stems = if stems { "+stems" } else { "" };
    format!("v{VERSION} {}{stems}", ids.join("+"))
}

/// Beat times are stored in units of 0.1 ms.
const TICKS: f64 = 10_000.0;

/// Appends `beats` to `s` as ` d1 d2 ...`: each the ticks since the last.
pub(crate) fn beats_text(s: &mut String, beats: &[f64]) {
    let mut last = 0i64;
    for &b in beats {
        let t = (b * TICKS).round() as i64;
        let _ = write!(s, " {}", t - last);
        last = t;
    }
}

/// The beats in [`beats_text`]'s words.
pub(crate) fn parse_beats(words: &str) -> Option<Vec<f64>> {
    let mut t = 0i64;
    words
        .split_whitespace()
        .map(|d| {
            t += d.parse::<i64>().ok()?;
            Some(t as f64 / TICKS)
        })
        .collect()
}

/// An analysis as the cache file's text, under its `key`, in
/// [`cache::ANALYSIS`]'s version.
pub fn to_text(key: &str, a: &Analysis) -> String {
    cache::ANALYSIS.wrap(&analysis_text(key, a))
}

/// The cache file's text after its header.
fn analysis_text(key: &str, a: &Analysis) -> String {
    let mut s = format!("jodel-rhythm {VERSION}\nkey {}\n", key.replace('\n', " "));
    let _ = writeln!(s, "duration {:.4}", a.duration);
    let _ = writeln!(s, "confidence {:.4}", a.confidence);
    let _ = writeln!(s, "chosen {}", a.chosen);
    for g in &a.groupings {
        let _ = writeln!(
            s,
            "grouping {:.4} {} {}",
            g.start, g.grouping.pulses, g.grouping.phase
        );
    }
    let ids: Vec<&str> = a.methods.iter().map(|m| m.id()).collect();
    let _ = writeln!(s, "methods {}", ids.join(" "));
    let _ = writeln!(s, "stems {}", a.stems);
    match a.key {
        Some(k) if k.tagged => {
            let _ = writeln!(s, "tonality {} tag", k.class);
        }
        Some(k) => {
            let _ = writeln!(s, "tonality {} {:.4}", k.class, k.confidence);
        }
        None => {}
    }
    s.push_str("beats");
    beats_text(&mut s, &a.beats);
    s.push_str("\ndownbeats");
    for i in &a.downbeats {
        let _ = write!(s, " {i}");
    }
    s.push('\n');
    for r in &a.regions {
        let _ = writeln!(s, "region {:.4} {:.4} {:.4}", r.start, r.end, r.confidence);
    }
    for c in &a.candidates {
        let _ = writeln!(s, "candidate {:.3} {:.4} {}", c.bpm, c.agreement, c.name);
    }
    s
}

/// The analysis in a cache file's text, if it was stored under `key` in
/// [`cache::ANALYSIS`]'s version.
pub fn from_text(key: &str, text: &str) -> Option<Analysis> {
    let mut lines = cache::ANALYSIS.body(text)?.lines();
    if lines.next()? != format!("jodel-rhythm {VERSION}") {
        return None;
    }
    let kept = lines.next()?.strip_prefix("key ")?;
    let key = key.replace('\n', " ");
    if kept != key {
        return None;
    }
    let mut a = Analysis::default();
    for line in lines {
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        match word {
            "duration" => a.duration = rest.parse().ok()?,
            "confidence" => a.confidence = rest.parse().ok()?,
            "chosen" => a.chosen = rest.to_owned(),
            "grouping" => {
                let mut parts = rest.split_whitespace();
                let start = parts.next()?.parse().ok()?;
                let pulses = parts.next()?.parse().ok()?;
                let phase = parts.next()?.parse().ok()?;
                a.groupings.push(Span {
                    start,
                    grouping: Grouping::new(pulses, phase)?,
                });
            }
            "stems" => a.stems = rest.parse().ok()?,
            "tonality" => {
                let (class, confidence) = rest.split_once(' ')?;
                let class: u8 = class.parse().ok()?;
                if class >= 24 {
                    return None;
                }
                let tagged = confidence == "tag";
                a.key = Some(jodel_rhythm::key::Key {
                    class,
                    confidence: if tagged {
                        1.0
                    } else {
                        confidence.parse().ok()?
                    },
                    tagged,
                });
            }
            "methods" => {
                for id in rest.split_whitespace() {
                    a.methods.push(Method::parse(id)?);
                }
            }
            "beats" => a.beats = parse_beats(rest)?,
            "downbeats" => {
                for i in rest.split_whitespace() {
                    a.downbeats.push(i.parse().ok()?);
                }
            }
            "region" => {
                let v: Vec<f64> = rest
                    .split_whitespace()
                    .map(|x| x.parse().ok())
                    .collect::<Option<_>>()?;
                let [start, end, confidence] = v[..] else {
                    return None;
                };
                a.regions.push(Region {
                    start,
                    end,
                    confidence,
                });
            }
            "candidate" => {
                let mut parts = rest.splitn(3, ' ');
                a.candidates.push(CandidateReport {
                    bpm: parts.next()?.parse().ok()?,
                    agreement: parts.next()?.parse().ok()?,
                    name: parts.next()?.to_owned(),
                });
            }
            _ => return None,
        }
    }
    // A downbeat is one of its beats (a damaged file's may not be).
    if a.downbeats.iter().any(|&d| d >= a.beats.len()) {
        return None;
    }
    a.derive();
    Some(a)
}

/// The analysis by `recipe` kept in the song's folder `song`, where it
/// stands; an error where it cannot be read now.
fn analysis_kept(song: &Path, recipe: &RhythmRecipe) -> io::Result<Option<Analysis>> {
    let world = SongWorld::of(song).recipe(recipe);
    let Some(kept) = single::standing(song, piece(ANALYSIS), &BEATS_FILE, None, &world)? else {
        return Ok(None);
    };
    let key = cache_key(&recipe.methods, recipe.stems);
    Ok(from_text(&key, &String::from_utf8_lossy(&kept.bytes)))
}

/// The waveforms kept in the song's folder `song` for `recipe`, where they
/// stand; an error where they cannot be read now.
fn waveform_kept(song: &Path, recipe: &RhythmRecipe) -> io::Result<Option<Waveform>> {
    let world = SongWorld::of(song).recipe(recipe);
    let Some(kept) = single::standing(song, piece(WAVEFORMS), &WAVE_FILE, None, &world)? else {
        return Ok(None);
    };
    Ok(Waveform::from_bytes(&kept.bytes))
}

/// The waveforms kept in the song's folder `song` from its stems kept there
/// (the melody heard in their voice), where they stand, whatever analysis
/// they were kept with; an error where they cannot be read now. What the
/// shine's preparation holds a song's voice to
/// ([`crate::work::shine::prepare`]).
pub fn waveform(song: &Path) -> io::Result<Option<Waveform>> {
    let world = SongWorld::of(song);
    let Some(kept) = single::standing(song, piece(WAVEFORMS), &WAVE_FILE, None, &world)? else {
        return Ok(None);
    };
    Ok(Waveform::from_bytes(&kept.bytes))
}

/// The analysis by `recipe` kept in the song's folder `song` and its
/// waveform, where both stand; an error where they cannot be read now
/// (never analysed again for that).
pub fn kept(song: &Path, recipe: &RhythmRecipe) -> io::Result<Option<(Analysis, Waveform)>> {
    let Some(analysis) = analysis_kept(song, recipe)? else {
        return Ok(None);
    };
    Ok(waveform_kept(song, recipe)?.map(|w| (analysis, w)))
}

/// [`kept`], none where it cannot be read now.
pub fn load(song: &Path, recipe: &RhythmRecipe) -> Option<(Analysis, Waveform)> {
    kept(song, recipe).ok().flatten()
}

/// Keeps `analysis` and its waveform in the song's folder `song`, under the
/// methods it used: each its own piece, committed apart. The waveforms are
/// committed only where they do not stand already (a new analysis of the
/// same song and stems leaves them as they are), then the analysis.
pub fn store(song: &Path, analysis: &Analysis, waveform: &Waveform) -> std::io::Result<()> {
    let key = cache_key(&analysis.methods, analysis.stems);
    let recipe = RhythmRecipe {
        methods: analysis.methods.clone(),
        stems: analysis.stems,
    };
    let world = SongWorld::of(song).recipe(&recipe);
    if waveform_kept(song, &recipe)?.is_none() {
        let digests = check::digests(piece(WAVEFORMS), &world)?;
        let bytes = waveform.to_bytes();
        let waveforms = piece(WAVEFORMS);
        single::write(song, waveforms, &WAVE_FILE, &digests, &bytes, (None, None))?;
    }
    let digests = check::digests(piece(ANALYSIS), &world)?;
    let text = to_text(&key, analysis);
    let analysis = piece(ANALYSIS);
    single::write(
        song,
        analysis,
        &BEATS_FILE,
        &digests,
        text.as_bytes(),
        (None, None),
    )
}

/// Where a song's analysis by a recipe stands in its folder ([`stand`]).
pub enum Stand {
    /// Not kept (or kept by another recipe): to be analysed.
    Owed,
    /// A piece standing by its manifest whose bytes do not parse: broken.
    Broken(PieceId),
    /// Kept, with its waveform; `whole` where what the recipe asks beside
    /// them is kept too (its stems and their loudness): nothing is owed.
    Kept {
        /// The analysis.
        analysis: Box<Analysis>,
        /// Its waveform.
        waveform: Box<Waveform>,
        /// Whether the stems and their loudness are kept too: an error
        /// where they cannot be read now (the analysis is still there).
        whole: io::Result<bool>,
    },
}

/// Where the analysis by `recipe` stands in the song's folder `song` (while
/// the data folder moves, in either place: [`crate::store::mover::locate`]):
/// the one rule of a song's analysis done, the worker's and the checker's
/// alike. Read only. An error where it cannot be read now (neither done nor
/// owed: nothing analysed for that); its stems' or their loudness's not
/// read now is told within ([`Stand::Kept`]).
pub fn stand(song: &Path, recipe: &RhythmRecipe) -> io::Result<Stand> {
    let world = SongWorld::of(song).recipe(recipe);
    let Some(kept) = single::standing(song, piece(ANALYSIS), &BEATS_FILE, None, &world)? else {
        return Ok(Stand::Owed);
    };
    let key = cache_key(&recipe.methods, recipe.stems);
    let Some(analysis) = from_text(&key, &String::from_utf8_lossy(&kept.bytes)) else {
        return Ok(Stand::Broken(ANALYSIS));
    };
    let Some(kept) = single::standing(song, piece(WAVEFORMS), &WAVE_FILE, None, &world)? else {
        return Ok(Stand::Owed);
    };
    let Some(waveform) = Waveform::from_bytes(&kept.bytes) else {
        return Ok(Stand::Broken(WAVEFORMS));
    };
    Ok(Stand::Kept {
        analysis: Box::new(analysis),
        waveform: Box::new(waveform),
        whole: whole(song, recipe),
    })
}

/// Whether what `recipe` asks beside a song's analysis kept in its folder
/// `song` is kept too: nothing without stems; with them, the stems
/// ([`crate::store::stems::standing`]) and their loudness as the karaoke
/// plays them ([`crate::work::loudness::standing`]). Their outlines are no
/// part of it: made as the song is told ready, from the stems kept.
fn whole(song: &Path, recipe: &RhythmRecipe) -> io::Result<bool> {
    if !recipe.stems {
        return Ok(true);
    }
    Ok(crate::store::stems::standing(song)?.is_some()
        && crate::work::loudness::standing(song)?.is_some())
}
/// Fixed pre-manifest file names retired when every song folder migrated to
/// piece manifests. Removed cleanly when a song folder is touched in
/// preparation so old files do not linger on disk.
const LEGACY_FILES: &[&str] = &[
    "stems.bin",
    "beats.txt",
    "beats.wave",
    "loudness.txt",
    "stems.outlines.txt",
    "story.txt",
];

/// Deletes retired pre-manifest files and any leftover `*.moving` temporary
/// files in `song` in a single directory scan.
fn cleanup_legacy_files(song: &Path) {
    for name in crate::store::mover::names(song) {
        if LEGACY_FILES.contains(&name.as_str()) || name.ends_with(".moving") {
            let _ = crate::store::mover::remove(&song.join(&name));
        }
    }
}

/// Recovers whole stems in `song` that no manifest names (e.g. after a
/// crash or a damaged manifest), so they are not separated again, and sweeps
/// any retired pre-manifest or leftover `*.moving` files.
pub fn adopt(song: &Path) -> io::Result<()> {
    crate::store::stems::adopt(song)?;
    cleanup_legacy_files(song);
    Ok(())
}
#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: tracks that change under their analysis"
)]
mod tests {
    use std::fs;

    use jodel_rhythm::waveform::Lane;

    use super::*;

    /// Whether the analysis by `recipe` stands whole in `song`.
    pub(crate) fn stored(song: &Path, recipe: &RhythmRecipe) -> bool {
        matches!(
            stand(song, recipe),
            Ok(Stand::Kept {
                whole: Ok(true),
                ..
            })
        )
    }

    #[test]
    fn an_analysis_round_trips_through_its_text_under_its_key_only() {
        let truth = jodel_rhythm::synth::beat_times(0.5, 19.5, |_| 120.0);
        let samples = jodel_rhythm::synth::band(20.0, &truth, 4, 0.5).samples;
        let mut a = jodel_rhythm::analyze_with(&samples, &[Method::Flux]).unwrap();
        assert!(a.beats.len() > 30);
        a.key = Some(jodel_rhythm::key::Key {
            class: 7,
            confidence: 0.4375,
            tagged: false,
        });
        let text = to_text("song.flac 123 456 v1", &a);
        let back = from_text("song.flac 123 456 v1", &text).unwrap();
        assert_eq!(back.beats.len(), a.beats.len());
        assert!(back
            .beats
            .iter()
            .zip(&a.beats)
            .all(|(x, y)| (x - y).abs() < 1e-4));
        assert_eq!(back.downbeats, a.downbeats);
        assert_eq!(back.regions.len(), a.regions.len());
        assert_eq!(back.candidates.len(), a.candidates.len());
        assert_eq!(back.chosen, a.chosen);
        assert_eq!(back.groupings.len(), a.groupings.len());
        assert!(back
            .groupings
            .iter()
            .zip(&a.groupings)
            .all(|(x, y)| x.grouping == y.grouping && (x.start - y.start).abs() < 1e-4));
        assert_eq!(back.methods, vec![Method::Flux]);
        assert_eq!(back.key, a.key);
        a.key = jodel_rhythm::key::Key::from_tag("Ebm");
        let tagged = from_text("song.flac 123 456 v1", &to_text("song.flac 123 456 v1", &a));
        assert_eq!(tagged.unwrap().key, a.key);
        let (s, t) = (a.summary.unwrap(), back.summary.unwrap());
        assert!((s.bpm - t.bpm).abs() < 0.01);
        assert!(from_text("song.flac 123 999 v1", &text).is_none());
        // A damaged file whose downbeat is past its beats is not read
        // (it is analysed again), never taken to index the beats with.
        let past = format!("downbeats {}", a.beats.len());
        let damaged = text.lines().map(|l| {
            if l.starts_with("downbeats") {
                past.as_str()
            } else {
                l
            }
        });
        let damaged: String = damaged.map(|l| format!("{l}\n")).collect();
        assert!(from_text("song.flac 123 456 v1", &damaged).is_none());
    }

    #[test]
    fn the_cache_follows_the_recipe_and_the_song() {
        let dir = jodel_testkit::TempDir::new("rhythm-test");
        let songs = dir.join("songs");
        let file = dir.join("track.wav");
        fs::write(&file, b"one").unwrap();
        let songs = crate::store::song::Songs::open(songs);
        let song = songs.folder(&file).unwrap();
        let recipe = |methods: &[Method]| RhythmRecipe {
            methods: methods.to_vec(),
            stems: false,
        };
        let a = Analysis {
            beats: vec![0.5, 1.0, 1.5, 2.0, 2.5],
            confidence: 0.9,
            methods: vec![Method::Network],
            ..Analysis::default()
        };
        let wave = Waveform {
            mix: Lane {
                peak: vec![1, 2, 3],
                rms: vec![0, 1, 2],
            },
            stems: None,
            melody: None,
        };
        store(&song, &a, &wave).unwrap();
        let (back, back_wave) = load(&song, &recipe(&[Method::Network])).unwrap();
        assert_eq!(back.beats, a.beats);
        assert_eq!(back_wave, wave);
        assert!(stored(&song, &recipe(&[Method::Network])));
        // Other methods, or stems: analysed afresh.
        assert!(load(&song, &recipe(&Method::ALL)).is_none());
        assert!(!stored(&song, &recipe(&Method::ALL)));
        let with_stems = RhythmRecipe {
            stems: true,
            ..recipe(&[Method::Network])
        };
        assert!(load(&song, &with_stems).is_none());
        // Other bytes: another song, another folder.
        fs::write(&file, b"longer").unwrap();
        // (seen by a run that has not checked it yet)
        let again = crate::store::song::Songs::open(dir.join("songs"));
        assert_ne!(again.folder(&file), Some(song));
    }

    /// A track analysed (with its stems kept) before the data folder moves
    /// is analysed still while it moves and after: by the old place's name
    /// (the player that chose the move) and by the new one's (a player
    /// started meanwhile). Nothing is analysed again.
    #[test]
    fn an_analysis_is_found_while_and_after_the_data_folder_moves() {
        let dir = jodel_testkit::TempDir::new("rhythm-moved");
        let track = dir.join("track.wav");
        fs::write(&track, b"one").unwrap();
        let (old, new) = (
            crate::store::dirs::Data(dir.join("old")),
            crate::store::dirs::Data(dir.join("new")),
        );
        let recipe = RhythmRecipe {
            methods: vec![Method::Flux],
            stems: true,
        };
        let a = Analysis {
            beats: vec![0.5, 1.0, 1.5],
            methods: vec![Method::Flux],
            stems: true,
            ..Analysis::default()
        };
        let wave = Waveform {
            mix: Lane {
                peak: vec![1, 2],
                rms: vec![0, 1],
            },
            stems: None,
            melody: None,
        };
        let song = crate::store::song::Songs::open(old.songs())
            .folder(&track)
            .unwrap();
        // The stems first, as an analysis keeps them, their loudness, then
        // the analysis.
        let stems = crate::store::stems::writing(&song);
        let keeping = crate::store::stems::Keeping::create(&stems, &track, 44_100, "a test");
        keeping.expect("made").finish().unwrap();
        crate::work::loudness::Feed::new().keep(&song);
        store(&song, &a, &wave).unwrap();
        let settings = dir.join("settings");
        crate::store::mover::begin(&settings, &[(old.0.clone(), new.0.clone())]).unwrap();
        let found = |data: &crate::store::dirs::Data| {
            let song = crate::store::song::Songs::open(data.songs())
                .folder(&track)
                .unwrap();
            stored(&song, &recipe) && load(&song, &recipe).is_some_and(|(b, _)| b.beats == a.beats)
        };
        assert!(found(&old) && found(&new), "while it moves");
        crate::store::mover::finish(&settings);
        assert!(!old.0.exists());
        assert!(found(&old) && found(&new), "once it moved");
    }

    /// What an analysis is kept under, byte for byte.
    #[test]
    fn the_cache_key_is_pinned() {
        let key = cache_key(&[Method::Flux, Method::Network], true);
        assert_eq!(key, format!("v{VERSION} flux+network+stems"));
        let a = Analysis {
            beats: vec![0.5, 1.0],
            ..Analysis::default()
        };
        let written = to_text(&key, &a);
        assert!(from_text(&key, &written).is_some());
        let other = cache_key(&[Method::Flux], true);
        assert!(from_text(&other, &written).is_none());
    }

    #[test]
    fn adopt_sweeps_retired_legacy_files_and_moving_temps() {
        let dir = jodel_testkit::TempDir::new("rhythm-legacy-sweep");
        let song = dir.join("song");
        fs::create_dir_all(&song).unwrap();
        for name in LEGACY_FILES {
            fs::write(song.join(name), b"old").unwrap();
        }
        fs::write(song.join("leftover.moving"), b"tmp").unwrap();
        fs::write(song.join("beats.deadbeef.txt"), b"keep").unwrap();
        fs::write(song.join("lyrics.lrc"), b"keep").unwrap();

        adopt(&song).unwrap();

        for name in LEGACY_FILES {
            assert!(!song.join(name).exists(), "{name} should be removed");
        }
        assert!(!song.join("leftover.moving").exists());
        assert!(song.join("beats.deadbeef.txt").exists());
        assert!(song.join("lyrics.lrc").exists());
    }

    #[test]
    fn a_stand_asks_the_recipes_stems_and_their_loudness_never_their_outlines() {
        let dir = jodel_testkit::TempDir::new("rhythm-stand");
        let track = dir.join("track.wav");
        fs::write(&track, b"audio-bytes").unwrap();
        let songs = crate::store::song::Songs::open(dir.join("songs"));
        let song = songs.folder(&track).unwrap();
        let recipe = |stems| RhythmRecipe {
            methods: vec![Method::Flux],
            stems,
        };
        let mut a = Analysis {
            beats: vec![0.5, 1.0, 1.5, 2.0, 2.5],
            methods: vec![Method::Flux],
            ..Analysis::default()
        };
        let wave = Waveform {
            mix: Lane {
                peak: vec![10, 20, 30],
                rms: vec![5, 10, 15],
            },
            stems: None,
            melody: None,
        };
        assert!(matches!(stand(&song, &recipe(false)).unwrap(), Stand::Owed));
        // A file kept before manifests stays: reading deletes nothing.
        durable::create_dir_all(&song).unwrap();
        fs::write(song.join("beats.txt"), b"legacy").unwrap();
        store(&song, &a, &wave).unwrap();
        assert!(stored(&song, &recipe(false)));
        assert!(song.join("beats.txt").exists(), "read only");
        assert!(matches!(stand(&song, &recipe(true)).unwrap(), Stand::Owed));
        // With stems: whole once they and their loudness are kept, their
        // outlines or not (those are made as the song is told ready).
        let stems = crate::store::stems::writing(&song);
        let keeping = crate::store::stems::Keeping::create(&stems, &track, 44_100, "a test");
        keeping.expect("made").finish().unwrap();
        a.stems = true;
        store(&song, &a, &wave).unwrap();
        assert!(!stored(&song, &recipe(true)), "no loudness yet");
        crate::work::loudness::Feed::new().keep(&song);
        assert!(stored(&song, &recipe(true)));
        assert!(crate::work::outlines::standing(&song).unwrap().is_none());
        // A damaged analysis is told broken, never taken.
        let manifest = crate::store::pieces::commit::read(&song, ANALYSIS)
            .unwrap()
            .unwrap();
        let file = song.join(&manifest.outputs[0].name);
        let len = fs::metadata(&file).unwrap().len() as usize;
        fs::write(&file, vec![b'x'; len]).unwrap();
        assert!(matches!(
            stand(&song, &recipe(true)).unwrap(),
            Stand::Broken(ANALYSIS)
        ));
    }
}
