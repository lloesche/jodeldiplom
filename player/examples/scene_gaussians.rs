//! One camera model's Gaussians of a song's story scenes, made as the
//! player's story worker makes them: the scenes of the song folder's
//! `scenes/` (`SONG_FOLDER`, written to: work on a copy), each picture's
//! Gaussians made by the model of `MAKER` (`sharp`, `infinisplat`) in its
//! own stage's turn ([`make_gaussians`]) and kept beside the picture, the
//! song's piece committed after each. Those kept already are not made
//! again. It prints how long each picture took and how many Gaussians were
//! kept, and the most the process held on the card while they were made
//! (the operating system's figure, looked at every 20 ms). The weights are
//! the data folder's `models` (or `--models DIR`).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example scene_gaussians -- SONG_FOLDER MAKER [--models DIR]
//! ```

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use jodeldiplom::setup::Unreadable;
use jodeldiplom::store::dirs::Data;
use jodeldiplom::store::song::SCENES;
use jodeldiplom::work::scenes::camera::{self, make_gaussians, GpuCameraNet};
use jodeldiplom::work::scenes::splats::Maker;
use jodeldiplom::work::scenes::{picture_hash, Scenes, TakenApart};
use jodeldiplom::work::stages;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let song = PathBuf::from(args.first().expect("SONG_FOLDER"));
    let label = args.get(1).expect("MAKER").to_lowercase();
    let after = |flag: &str| args.iter().skip_while(|a| *a != flag).nth(1);
    let models = after("--models").map_or_else(
        || Data::chosen(None).expect("a data folder").models(),
        PathBuf::from,
    );
    let maker = (Maker::ALL.into_iter())
        .find(|m| m.label().to_lowercase() == label)
        .expect("a maker: sharp or infinisplat");
    let model = camera::camera(maker).expect("a camera model's maker");
    let scenes = Scenes::read(&song.join(SCENES)).expect("the song's scenes.txt");
    println!(
        "{} scenes of {}, {}'s Gaussians",
        scenes.scenes.len(),
        song.display(),
        maker.label()
    );
    let net = GpuCameraNet::new(model, models.join(model.file), &Unreadable::none());
    assert!(net.usable(), "{} not in {}", model.file, models.display());
    let (peak, done) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let watch = {
        let (peak, done) = (Arc::clone(&peak), Arc::clone(&done));
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if let Some(b) = jodel_gpu::memory::budget() {
                    peak.fetch_max(b.usage, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    let started = Instant::now();
    let made = stages::run(&[model.stage], "the scenes' Gaussians", || {
        make_gaussians(maker, &scenes, &net, &|| true, &mut |_| ())
    });
    let all = started.elapsed().as_secs_f64();
    done.store(true, Ordering::Relaxed);
    watch.join().expect("the watch");
    let Ok(TakenApart::All(took)) = made else {
        panic!("made: {made:?}");
    };
    for (i, (scene, t)) in scenes.scenes.iter().zip(&took).enumerate() {
        let bytes = std::fs::read(&scene.picture).expect("the picture");
        let kept = maker.kept(&scene.picture, &picture_hash(&bytes));
        let count = kept.map_or(0, |s| s.count());
        let took = t.map_or("kept".to_owned(), |t| format!("{:.2} s", t.as_secs_f64()));
        println!("{i:2}: {count} Gaussians, {took}");
    }
    let made: Vec<f64> = took.iter().flatten().map(|t| t.as_secs_f64()).collect();
    if !made.is_empty() {
        let mean = made.iter().sum::<f64>() / made.len() as f64;
        println!(
            "{} made in {all:.1} s: {mean:.2} s a scene (the first {:.2} s, setting up)",
            made.len(),
            made[0]
        );
    }
    println!(
        "the process held at most {} MB on the card",
        peak.load(Ordering::Relaxed) >> 20
    );
}
