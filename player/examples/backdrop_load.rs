//! What Karaoke mode's backdrop costs the window's own thread as it comes
//! on: the passes made (once a run, as the stage first shows), the cover of
//! the song waited for framed at the window's size, and the frames from
//! the moment the mode shows a song's story: each frame's backdrop worked
//! out ([`Visualiser::step`]) and handed to the GPU ([`Offscreen::set_backdrop`])
//! on this thread, as the window does, the GPU then waited for. The story
//! is made up at the player's sizes: scenes of 1344 × 768 and SHARP-sized
//! Gaussians (1536 × 800 of them, kept in a temporary folder and read back
//! on the story's thread as the player reads them). It prints the slowest
//! frames and when the first scene's Gaussians were read and drawn.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example backdrop_load -- [WIDTH HEIGHT]
//! ```

use std::sync::Arc;
use std::time::{Duration, Instant};

use jodeldiplom::core::karaoke::Backdrop;
use jodeldiplom::gui::backdrop::scenes::Showing;
use jodeldiplom::gui::backdrop::{Cue, Shows, Visualiser};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::work::art::Art;
use jodeldiplom::work::scenes::clouds::Clouds;
use jodeldiplom::work::scenes::splats::{Maker, Splats};
use jodeldiplom::work::scenes::{Ready, Story};

/// The frames looked at, at 60 a second.
const FRAMES: usize = 240;

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// A made-up scene picture of `w` × `h`, its texels varied.
fn picture(w: u32, h: u32, seed: u32) -> image::RgbImage {
    image::RgbImage::from_fn(w, h, |x, y| {
        let v = (x * 7 + y * 13 + seed * 31) % 255;
        image::Rgb([v as u8, (255 - v) as u8, ((x ^ y) % 255) as u8])
    })
}

/// SHARP-sized Gaussians on a grid of `w` × `h`, one a pixel, at depth 5,
/// made from the picture of `hash`.
fn gaussians(w: u32, h: u32, hash: &str) -> Splats {
    let (fx, fy) = (0.96f32, 0.96 * w as f32 / h as f32);
    let z = 5.0f32;
    let n = (w * h) as usize;
    let means = (0..w * h)
        .map(|i| {
            let u = ((i % w) as f32 + 0.5) / w as f32;
            let v = ((i / w) as f32 + 0.5) / h as f32;
            [(u - 0.5) / fx * z, (v - 0.5) / fy * z, z]
        })
        .collect();
    let s = 0.7 * z / (fx * w as f32);
    Splats {
        picture: hash.into(),
        focal_x: fx,
        focal_y: fy,
        grid: (w, h),
        surface: n,
        means,
        opacity: vec![0.95; n],
        scales: vec![[s, s, s * 0.1]; n],
        rotations: vec![[1.0, 0.0, 0.0, 0.0]; n],
        colours: (0..n).map(|i| [(i % 251) as u8, 90, 160]).collect(),
    }
}

fn main() {
    let args: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let window = match args[..] {
        [w, h, ..] => (w, h),
        _ => (2560, 1440),
    };
    let dir = std::env::temp_dir().join(format!("backdrop-load-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temporary folder");

    // The passes, made as the stage first shows (with the device opened,
    // which the window has already).
    let started = Instant::now();
    let mut gpu = Offscreen::new(false).expect("a GPU");
    println!(
        "{}: the device opened and the passes made in {:.1} ms",
        gpu.name,
        ms(started.elapsed())
    );

    // The cover of the song waited for, framed on the GPU at the window's size.
    let art = Art::new(1, picture(1200, 1200, 3));
    let mut framed_vis = Visualiser::default();
    let waiting = Cue {
        shows: Shows::Waiting(Some(art)),
        ..Cue::default()
    };
    let started = Instant::now();
    let framed = framed_vis.step(&waiting, window, 1.0 / 60.0);
    gpu.set_backdrop(Some(&framed), window.0, window.1);
    let _ = gpu.show_frame(16, 16);
    println!(
        "the cover framed on GPU at {} × {}: {:.1} ms",
        window.0,
        window.1,
        ms(started.elapsed())
    );

    // A story of eight scenes of 20 s, each its picture and SHARP's
    // Gaussians kept beside it.
    let (pw, ph) = (1344, 768);
    let mut sources = Vec::new();
    let mut scenes = Vec::new();
    let started = Instant::now();
    for k in 0..8u32 {
        let path = dir.join(format!("scene-{k}.png"));
        let hash = format!("{k:016x}");
        let picture = picture(pw, ph, k);
        if k < 2 {
            Maker::Sharp
                .keep(&path, &gaussians(1536, 800, &hash))
                .expect("kept");
        }
        let span = (f64::from(k) * 20.0, f64::from(k) * 20.0 + 20.0);
        scenes.push(Ready::flat(span, &picture));
        sources.push((path, hash));
    }
    println!(
        "made up and kept in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let hashes: Vec<String> = sources.iter().map(|(_, h)| h.clone()).collect();
    let story = Story::new(&hashes, scenes).with_clouds(Clouds::of(Maker::Sharp, sources));
    let showing = Arc::new(Showing::new(Arc::new(story), None));

    // The mode's frames from the moment it shows the story.
    let mut visualiser = Visualiser::default();
    let cue = |at: f64, drawn| Cue {
        shows: Shows::Story(Some(Arc::clone(&showing)), None),
        at,
        backdrop: Backdrop::default(),
        drawn,
        ..Cue::default()
    };
    let mut frames: Vec<(usize, f64, f64, f64)> = Vec::new();
    let (mut planned, mut drawn, mut live) = (None, None, None);
    let began = Instant::now();
    for i in 0..FRAMES {
        let tick = Instant::now();
        let at = i as f64 / 60.0;
        let frame = visualiser.step(&cue(at, gpu.scene_drawn()), window, 1.0 / 60.0);
        let stepped = tick.elapsed();
        gpu.set_backdrop(Some(&frame), window.0, window.1);
        let handed = tick.elapsed() - stepped;
        // The GPU waited for, as the window's next frame would.
        let waited = Instant::now();
        let _ = gpu.show_frame(16, 16);
        let gpu_ms = ms(waited.elapsed());
        if planned.is_none() && frame.scene.as_ref().is_some_and(|s| s.splats.is_some()) {
            planned = Some((i, ms(began.elapsed())));
        }
        if drawn.is_none() && gpu.scene_drawn().is_some_and(|d| d.from_gaussians) {
            drawn = Some((i, ms(began.elapsed())));
        }
        if live.is_none() && frame.cover == 0.0 {
            live = Some((i, ms(began.elapsed())));
        }
        frames.push((i, ms(stepped), ms(handed), gpu_ms));
        let left = Duration::from_millis(16).saturating_sub(tick.elapsed());
        std::thread::sleep(left);
    }
    println!("window {} × {}:", window.0, window.1);
    if let Some((i, t)) = planned {
        println!("  scene 0's Gaussians read and planned by frame {i} ({t:.0} ms)");
    }
    if let Some((i, t)) = drawn {
        println!("  scene 0 drawn from its Gaussians from frame {i} ({t:.0} ms)");
    }
    if let Some((i, t)) = live {
        println!("  the loading screen gone from frame {i} ({t:.0} ms)");
    }
    let mut worst = frames.clone();
    worst.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));
    println!("  the slowest frames on this thread (worked out, handed over; then the GPU's wait):");
    for (i, step, hand, wait) in worst.iter().take(8) {
        println!("    frame {i:3}: {step:7.2} ms + {hand:7.2} ms   (GPU {wait:7.2} ms)");
    }
    let total: f64 = frames.iter().map(|f| f.1 + f.2).sum();
    println!(
        "  all {} frames: {:.1} ms on this thread, {:.2} ms a frame",
        frames.len(),
        total,
        total / frames.len() as f64
    );
    drop(gpu);
    let _ = std::fs::remove_dir_all(&dir);
}
