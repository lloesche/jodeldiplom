//! The analysis's pieces (`stems`, `analysis`, `waveforms`,
//! `stem-outlines`) on a short song and stems written for it (no GPU): a
//! new beat analysis reads the stems kept, never separates them again, and
//! leaves the waveforms and outlines as they are; new stems make the rest
//! again; what was kept before manifests is taken over whole.
#![expect(
    clippy::disallowed_methods,
    reason = "tests: a song and its files as an older player kept them"
)]

use std::path::{Path, PathBuf};

use jodel_rhythm::Method;

use super::*;
use crate::store::pieces::commit::{self, manifest_path};
use crate::store::pieces::manifest::Manifest;
use crate::store::pieces::registry::{ANALYSIS, STEMS, STEM_OUTLINES, WAVEFORMS};
use crate::store::pieces::PieceId;

/// The song's length, seconds.
const SECONDS: usize = 6;
/// Its rate.
const RATE: u32 = 22_050;

/// A song of clicks twice a second in a folder of its own, and its folder
/// in the songs' folders.
fn a_song(tag: &str) -> (jodel_testkit::TempDir, PathBuf, PathBuf) {
    let dir = jodel_testkit::TempDir::new(tag);
    let track = dir.join("clicks.wav");
    let samples: Vec<i16> = (0..SECONDS * RATE as usize)
        .map(|i| {
            if i % (RATE as usize / 2) < 40 {
                20_000
            } else {
                0
            }
        })
        .collect();
    durable::write_atomic(&track, &jodel_dsp::wav::pcm16(RATE, 1, &samples)).unwrap();
    let folder = crate::store::song::Songs::open(dir.join("songs"))
        .folder(&track)
        .unwrap();
    (dir, track, folder)
}

/// Stems for the song at `track` (each stem its own level of the clicks'
/// beat) written into `to` as an analysis keeps them.
fn stems(to: &Path, track: &Path, level: f32) {
    let frames = SECONDS * jodel_playback::stems::RATE as usize;
    let beat = jodel_playback::stems::RATE as usize / 2;
    let wave: Vec<f32> = (0..frames)
        .map(|i| if i % beat < 80 { level } else { 0.0 })
        .collect();
    let mut keeping = crate::store::stems::Keeping::create(to, track, RATE, "a test").unwrap();
    let stem = [&wave[..], &wave[..]];
    keeping
        .push(jodel_playback::stems::PerStem([stem; 4]))
        .unwrap();
    keeping.finish().unwrap();
}

fn recipe() -> RhythmRecipe {
    RhythmRecipe {
        methods: vec![Method::Flux],
        stems: true,
    }
}

/// The manifest of `id` in the song's folder `song`, as its text.
fn manifest(song: &Path, id: PieceId) -> String {
    std::fs::read_to_string(manifest_path(song, id)).unwrap()
}

/// The song analysed and kept as the analysing thread does, its stems
/// those kept (read, not separated: the separator named in what it took is
/// none); its outlines made.
fn analysed(track: &Path, song: &Path) {
    let keep = crate::store::stems::writing(song);
    let listened = listen_keeping(track, &recipe(), Some(keep)).unwrap();
    assert_eq!(listened.timings.separator, None, "never separated");
    assert!(
        listened.waveform.stems.is_some(),
        "the stems' lanes, from the stems kept"
    );
    let analysis = listened.analysis();
    assert!(analysis.stems);
    store(song, &analysis, &listened.waveform).unwrap();
    assert!(crate::work::outlines::of(song).is_some());
}

/// A new beat analysis (its maker a version on): the analysis made again
/// from the stems kept, never separated again; the stems, waveforms and
/// outlines as they were, byte for byte.
#[test]
fn rhythm_bump_keeps_stems_and_outlines() {
    let (_dir, track, song) = a_song("pieces-rhythm-bump");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    let kept = [STEMS, WAVEFORMS, STEM_OUTLINES].map(|id| manifest(&song, id));
    assert!(kept_now(&song).is_some());
    // As a newer analysis would find it: made by an older one.
    let file = manifest_path(&song, ANALYSIS);
    let mut older = Manifest::from_text(&manifest(&song, ANALYSIS)).unwrap();
    older.maker.1 -= 1;
    durable::write_atomic(&file, older.to_text().as_bytes()).unwrap();
    assert!(kept_now(&song).is_none(), "to be analysed again");
    assert!(crate::store::stems::standing(&song).unwrap().is_some());
    analysed(&track, &song);
    assert!(kept_now(&song).is_some());
    assert_eq!(
        [STEMS, WAVEFORMS, STEM_OUTLINES].map(|id| manifest(&song, id)),
        kept
    );
}

/// The file at `path` made old enough to be taken over as an orphan, not
/// to be swept.
fn settle(path: &Path) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    let then = crate::store::stems::ORPHAN_SETTLE * 2;
    file.set_modified(std::time::SystemTime::now() - then)
        .unwrap();
}

/// The song's analysis and waveform where they stand.
fn kept_now(song: &Path) -> Option<(Analysis, Waveform)> {
    kept(song, &recipe()).unwrap()
}

/// Another separator (its weights other than those the stems were made
/// by): the stems no longer stand (to be separated again); separated again,
/// the analysis, the waveforms and the outlines of the old ones stand no
/// more, and are made again.
#[test]
fn separator_change_rebuilds_stems_analysis_outlines() {
    let (_dir, track, song) = a_song("pieces-separator");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    let outlines = manifest(&song, STEM_OUTLINES);
    let file = manifest_path(&song, STEMS);
    let mut other = Manifest::from_text(&manifest(&song, STEMS)).unwrap();
    let weights = other
        .inputs
        .iter_mut()
        .find(|i| i.from == "model:separator")
        .unwrap();
    weights.digest = crate::store::pieces::Digest::Xxh3(crate::store::pieces::Hash::of(b"other"));
    durable::write_atomic(&file, other.to_text().as_bytes()).unwrap();
    assert!(
        crate::store::stems::standing(&song).unwrap().is_none(),
        "separated again"
    );
    // Separated again: other stems.
    stems(&crate::store::stems::writing(&song), &track, 0.25);
    assert!(crate::store::stems::standing(&song).unwrap().is_some());
    assert!(
        kept_now(&song).is_none(),
        "the analysis and waveforms made again"
    );
    analysed(&track, &song);
    assert!(kept_now(&song).is_some());
    assert_ne!(
        manifest(&song, STEM_OUTLINES),
        outlines,
        "the outlines made again"
    );
}

/// A song analysed before manifests (`stems.bin` whole, `beats.txt`,
/// `beats.wave`, `stems.outlines.txt`): the first start's sweep leaves it;
/// taken over whole, named by their hashes, nothing analysed nor separated
/// again. Stems not whole are not taken over (made again, as before).
#[test]
fn stems_adopted_whole() {
    let (_dir, track, song) = a_song("pieces-stems-before");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    let before = [STEMS, WAVEFORMS, ANALYSIS, STEM_OUTLINES].map(|id| {
        let m = commit::read(&song, id).unwrap().unwrap();
        (m.outputs[0].name.clone(), m.outputs[0].hash)
    });
    let legacy = [
        crate::store::song::STEMS,
        crate::store::song::WAVE,
        crate::store::song::BEATS,
        crate::store::song::OUTLINES,
    ];
    for ((name, _), old) in before.iter().zip(legacy) {
        std::fs::rename(song.join(name), song.join(old)).unwrap();
    }
    // The loudness measured as the stems were read, kept before manifests
    // too.
    let loudness = commit::read(&song, crate::store::pieces::registry::LOUDNESS)
        .unwrap()
        .unwrap();
    std::fs::rename(
        song.join(&loudness.outputs[0].name),
        song.join(crate::store::song::LOUDNESS),
    )
    .unwrap();
    std::fs::remove_dir_all(song.join(crate::store::song::PIECES)).unwrap();
    assert_eq!(
        commit::sweep(
            &song,
            &crate::store::pieces::PIECES,
            std::time::Duration::ZERO
        ),
        0
    );
    assert!(
        legacy.iter().all(|n| song.join(n).is_file()),
        "nothing swept"
    );
    // Read as kept before manifests, nothing taken over by reading.
    assert!(kept_now(&song).is_some());
    assert!(!manifest_path(&song, STEMS).exists());
    adopt(&song, &recipe()).unwrap();
    assert!(crate::work::outlines::of(&song).is_some());
    for ((name, hash), id) in before
        .iter()
        .zip([STEMS, WAVEFORMS, ANALYSIS, STEM_OUTLINES])
    {
        let m = commit::read(&song, id).unwrap().unwrap();
        assert!(m.adopted.is_some(), "{}", id.0);
        assert_eq!((&m.outputs[0].name, m.outputs[0].hash), (name, *hash));
    }
    assert!(
        legacy.iter().all(|n| !song.join(n).exists()),
        "the old names gone"
    );
    assert!(crate::store::stems::standing(&song).unwrap().is_some());
    assert!(kept_now(&song).is_some());
    // Stems cut off: not taken over.
    let (_dir2, track2, cut) = a_song("pieces-stems-cut");
    stems(&crate::store::stems::writing(&cut), &track2, 0.5);
    let m = commit::read(&cut, STEMS).unwrap().unwrap();
    let bytes = std::fs::read(cut.join(&m.outputs[0].name)).unwrap();
    std::fs::remove_dir_all(cut.join(crate::store::song::PIECES)).unwrap();
    std::fs::remove_file(cut.join(&m.outputs[0].name)).unwrap();
    let legacy = cut.join(crate::store::song::STEMS);
    std::fs::write(&legacy, &bytes[..bytes.len() / 2]).unwrap();
    adopt(&cut, &recipe()).unwrap();
    assert!(!manifest_path(&cut, STEMS).exists());
    assert!(legacy.is_file(), "left as it was");
}

/// A taking over of stems kept before manifests cut short between their
/// rename and their manifest: the stems, under their hash's name, are new
/// (no leftover for the sweep, though the old file was a month old), and
/// the next taking over commits them; never separated again.
#[test]
fn a_taking_over_cut_short_keeps_the_stems() {
    const DAY: std::time::Duration = std::time::Duration::from_secs(24 * 3600);
    let (_dir, track, song) = a_song("pieces-stems-cut-short");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    let name = commit::read(&song, STEMS).unwrap().unwrap().outputs[0]
        .name
        .clone();
    std::fs::remove_dir_all(song.join(crate::store::song::PIECES)).unwrap();
    let legacy = song.join(crate::store::song::STEMS);
    std::fs::rename(song.join(&name), &legacy).unwrap();
    let old = std::fs::OpenOptions::new()
        .write(true)
        .open(&legacy)
        .unwrap();
    old.set_modified(std::time::SystemTime::now() - DAY * 30)
        .unwrap();
    drop(old);
    crate::store::stems::crash_after_rename(true);
    let cut = crate::store::stems::adopt(&song);
    crate::store::stems::crash_after_rename(false);
    assert!(cut.is_err());
    assert!(song.join(&name).is_file() && !legacy.exists());
    assert_eq!(commit::sweep(&song, &crate::store::pieces::PIECES, DAY), 0);
    assert!(song.join(&name).is_file(), "not swept");
    // Fresh: not taken over yet (it may be a separation just finishing).
    crate::store::stems::adopt(&song).unwrap();
    assert!(!manifest_path(&song, STEMS).exists());
    settle(&song.join(&name));
    crate::store::stems::adopt(&song).unwrap();
    let m = commit::read(&song, STEMS).unwrap().unwrap();
    assert_eq!(m.outputs[0].name, name);
    assert!(crate::store::stems::standing(&song).unwrap().is_some());
}

/// The stems pruned for room (their manifest, then their file): the
/// analysis, the waveforms and the loudness made of them still stand (an
/// optional input gone is no change of what was made); nothing is
/// analysed again for it.
#[test]
fn pruned_stems_keep_the_analysis_waveforms_and_loudness() {
    let (dir, track, song) = a_song("pieces-pruned");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    let songs = crate::store::song::Songs::open(dir.join("songs"));
    assert!(
        crate::work::loudness::standing(&song).unwrap().is_some(),
        "measured as the stems kept were read"
    );
    crate::store::stems::prune(songs.dir(), 0);
    assert!(!manifest_path(&song, STEMS).exists(), "pruned");
    assert!(
        kept_now(&song).is_some(),
        "the analysis and waveforms stand"
    );
    assert!(
        crate::work::loudness::standing(&song).unwrap().is_some(),
        "the loudness stands"
    );
}

/// Stems kept before their loudness was part of their step (analysed, no
/// loudness): the song is not whole, its stems' step owed again for the
/// loudness alone; measured from the stems kept, it is whole, nothing
/// separated nor analysed again.
#[test]
fn stems_kept_without_loudness_owe_it_alone() {
    use crate::store::pieces::registry::LOUDNESS;
    let (_dir, track, song) = a_song("pieces-loudness-owed");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    assert!(stored(&song, &recipe()).is_some());
    let kept = [STEMS, WAVEFORMS, ANALYSIS, STEM_OUTLINES].map(|id| manifest(&song, id));
    std::fs::remove_file(manifest_path(&song, LOUDNESS)).unwrap();
    assert!(!ready(&song, &recipe()).unwrap());
    assert!(stored(&song, &recipe()).is_none(), "owed again");
    assert!(kept_now(&song).is_some(), "the analysis stands");
    let no_stems = RhythmRecipe {
        stems: false,
        ..recipe()
    };
    assert!(ready(&song, &no_stems).unwrap());
    assert!(owed::only_loudness(&song, &no_stems).is_none());
    assert!(
        owed::only_loudness(&song, &recipe()).is_some(),
        "owed alone"
    );
    let told = std::cell::RefCell::new(Vec::new());
    crate::work::loudness::measure_kept(&song, &|h| told.borrow_mut().push(h)).unwrap();
    assert_eq!(told.into_inner(), [Heard::Measuring, Heard::Stems]);
    assert!(stored(&song, &recipe()).is_some());
    assert!(owed::only_loudness(&song, &recipe()).is_none());
    assert_eq!(
        [STEMS, WAVEFORMS, ANALYSIS, STEM_OUTLINES].map(|id| manifest(&song, id)),
        kept
    );
}

/// The loudness's manifest not read now (held): neither ready nor owed,
/// an error up to the worker (never measured again, nothing written over
/// it); read again, it stands as it was.
#[test]
fn a_loudness_not_read_now_is_never_measured_again() {
    use crate::store::pieces::registry::LOUDNESS;
    let (_dir, track, song) = a_song("pieces-loudness-held");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    let file = manifest_path(&song, LOUDNESS);
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    std::fs::create_dir_all(&file).unwrap();
    assert!(ready(&song, &recipe()).is_err());
    assert!(stored_now(&song, &recipe()).is_err(), "not now");
    assert!(owed::only_loudness(&song, &recipe()).is_none(), "not owed");
    std::fs::remove_dir(&file).unwrap();
    durable::write_atomic(&file, text.as_bytes()).unwrap();
    assert!(ready(&song, &recipe()).unwrap());
}

/// A manifest damaged (cut in half): taken as none, never "not now" for
/// ever; the stems it named are taken over again whole (no GPU), the
/// damaged manifest set aside. A manifest not read now (held) makes what
/// reads its piece wait: an error, not a rebuild.
#[test]
fn a_damaged_manifest_is_set_aside_and_its_stems_taken_over() {
    let (_dir, track, song) = a_song("pieces-damaged");
    stems(&crate::store::stems::writing(&song), &track, 0.5);
    analysed(&track, &song);
    let file = manifest_path(&song, STEMS);
    let name = commit::read(&song, STEMS).unwrap().unwrap().outputs[0]
        .name
        .clone();
    let text = manifest(&song, STEMS);
    durable::write_atomic(&file, &text.as_bytes()[..text.len() / 2]).unwrap();
    assert!(matches!(
        commit::found(&song, STEMS),
        commit::Found::Damaged
    ));
    assert!(crate::store::stems::standing(&song).unwrap().is_none());
    assert!(commit::absent(&song, STEMS).unwrap());
    settle(&song.join(&name));
    adopt(&song, &recipe()).unwrap();
    let m = commit::read(&song, STEMS).unwrap().unwrap();
    assert_eq!(m.outputs[0].name, name, "the same stems, taken over");
    let mut aside = file.clone().into_os_string();
    aside.push(commit::DAMAGED);
    assert!(Path::new(&aside).is_file(), "set aside");
    assert!(crate::store::stems::standing(&song).unwrap().is_some());
    // Held: what reads the stems' view waits.
    std::fs::remove_file(&file).unwrap();
    std::fs::create_dir_all(&file).unwrap();
    assert!(
        kept(&song, &recipe()).is_err(),
        "not now, never analysed again"
    );
}
