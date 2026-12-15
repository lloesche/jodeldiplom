//! Every preset held to the looks' guards over real songs' curves: the
//! analyses the player keeps in its data folder's `songs`
//! (`jodel_testkit::needs::data_folder`), the first two with their
//! waveforms, read as the player reads them (skipped, with a note, where
//! there are none, `jodel_testkit::needs`). Each preset is drawn through
//! each whole song frame by frame, small, the frame before fed back: at
//! most three flashes in any second, never washed out or blacked out, the
//! lyrics readable, no number that is none.

use std::path::{Path, PathBuf};

use jodel_looks::math::v3;
use jodel_looks::render::Image;
use jodel_looks::{guard, presets, Curves};
use jodel_rhythm::waveform::Waveform;

/// A song's analysis and waveform files in its folder `song`, as the player
/// keeps them (`beats.<sum>.txt` and `beats.<sum>.wave`, the pieces'
/// outputs; `beats.txt` and `beats.wave` from before): the first analysis
/// that names its key, and a waveform.
fn kept(song: &Path) -> Option<(String, String, Waveform)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(song)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("beats."))
        })
        .collect();
    files.sort();
    let of = |ext: &'static str| {
        files
            .iter()
            .filter(move |p| p.extension().is_some_and(|e| e == ext))
    };
    let (key, body) = of("txt").find_map(|text| {
        let body = std::fs::read_to_string(text).ok()?;
        let key = body
            .lines()
            .find_map(|l| l.strip_prefix("key "))?
            .to_owned();
        Some((key, body))
    })?;
    let wave = of("wave").find_map(|w| Waveform::from_bytes(&std::fs::read(w).ok()?))?;
    Some((key, body, wave))
}

/// The first `n` songs kept in the songs' folder `dir` with their
/// waveforms, as curves.
fn songs(dir: &Path, n: usize) -> Vec<(String, Curves)> {
    let mut folders = jodeldiplom::store::song::folders(dir);
    folders.sort();
    let mut out = Vec::new();
    for folder in folders {
        if out.len() == n {
            break;
        }
        let Some((key, body, wave)) = kept(&folder) else {
            continue;
        };
        let Some(analysis) = jodeldiplom::work::rhythm::from_text(&key, &body) else {
            continue;
        };
        let bars: Vec<f64> = (analysis.downbeats.iter())
            .filter_map(|&i| analysis.beats.get(i).copied())
            .collect();
        let sections = jodeldiplom::gui::backdrop::music::sections(&wave.mix, &bars);
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        out.push((name, Curves::new(&analysis, Some(&wave), &sections, &[])));
    }
    out
}
/// A picture to draw over: a sky to a dark ground, a bright disc.
fn picture() -> Image {
    let (w, h) = (16, 10);
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let mut c = if v > 0.6 {
                v3(0.18, 0.14, 0.1)
            } else {
                v3(0.3 + 0.4 * v, 0.35 + 0.3 * v, 0.7 - 0.2 * v)
            };
            if (u - 0.7).hypot(v - 0.3) < 0.12 {
                c = v3(1.0, 0.92, 0.7);
            }
            px.push(c);
        }
    }
    Image { w, h, px }
}

/// Builds a deterministic synthetic song curve through the player's own
/// `music::sections` and `Curves::new` pipeline so the test does not depend
/// on whichever songs happen to sort first in `JODEL_DATA`.
fn synthetic_song(name: &str, seconds: f64, bpm: f64) -> (String, Curves) {
    let gap = 60.0 / bpm;
    let count = (seconds / gap).floor() as usize;
    let beats: Vec<f64> = (0..count).map(|k| 0.5 + k as f64 * gap).collect();
    let downbeats: Vec<usize> = (0..count).step_by(4).collect();
    let mut analysis = jodel_rhythm::Analysis {
        duration: seconds,
        beats: beats.clone(),
        downbeats: downbeats.clone(),
        local_bpm: vec![bpm; count],
        confidence: 0.9,
        ..jodel_rhythm::Analysis::default()
    };
    analysis.derive();
    let frames = (seconds * 100.0) as usize;
    let mut peak = Vec::with_capacity(frames);
    let mut rms = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f64 / 100.0;
        let chorus = ((t / 8.0).floor() as usize) % 2 == 1;
        let beat = 0.5 + 0.5 * (std::f64::consts::TAU * t / gap).cos();
        let p = if chorus { 150.0 } else { 95.0 } + 40.0 * beat;
        let r = p * 0.6;
        peak.push(p.clamp(0.0, 255.0) as u8);
        rms.push(r.clamp(0.0, 255.0) as u8);
    }
    let mix = jodel_rhythm::waveform::Lane { peak, rms };
    let wave = Waveform {
        mix,
        stems: None,
        melody: None,
    };
    let bars: Vec<f64> = downbeats
        .iter()
        .filter_map(|&i| analysis.beats.get(i).copied())
        .collect();
    let sections = jodeldiplom::gui::backdrop::music::sections(&wave.mix, &bars);
    (
        name.to_owned(),
        Curves::new(&analysis, Some(&wave), &sections, &[]),
    )
}

#[test]
fn every_preset_keeps_the_guards_over_real_songs() {
    let songs = if std::env::var_os("JODEL_LOOKS_REAL_SONGS").is_some() {
        let Some(data) = jodel_testkit::needs::data_folder() else {
            let what = "the player's data folder (JODEL_DATA)";
            jodel_testkit::needs::missing(what, jodel_testkit::needs::DATA);
            return;
        };
        let dir = data.join(jodeldiplom::store::song::SONGS);
        let found = songs(&dir, 2);
        if found.is_empty() {
            jodel_testkit::needs::missing(
                format!("a song's analysis with its waveform in {}", dir.display()),
                "the player makes them of each song it plays",
            );
            return;
        }
        found
    } else {
        vec![
            synthetic_song("synthetic-128", 30.0, 128.0),
            synthetic_song("synthetic-84", 30.0, 84.0),
        ]
    };
    let pic = picture();
    let was = guard::exposure(&pic.px);
    let band = (0.68, 0.86);
    let readable = guard::band_contrast(&pic.px, pic.w, band);
    let looks: Vec<&jodel_looks::Look> = presets::all().iter().collect();
    let failed = presets::each_look(&looks, |look| {
        let c = look.check();
        let mut failed = Vec::new();
        for (name, curves) in &songs {
            let r = guard::over_song(&c, &pic, curves, (8.0, band));
            let within = guard::exposed_within(&was, r.clipped, r.mean, (0.05, 0.03));
            if !(r.finite && r.flashes <= 3 && within && r.contrast >= 3.0_f32.min(readable) * 0.9)
            {
                failed.push(format!("{} over {name}: {r:?}", look.id));
            }
        }
        failed
    });
    assert!(failed.is_empty(), "{} failed: {failed:#?}", failed.len());
}
