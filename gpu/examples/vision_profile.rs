//! The picture makers' networks on one picture, stage by stage: SHARP and
//! InfiniSplat, each from its checkpoint at `JODEL_SHARP_MODEL` and
//! `JODEL_INFINISPLAT_MODEL` (a maker whose checkpoint is not named is left
//! out).
//!
//! ```text
//! cargo run --release -p jodel-gpu --example vision_profile -- PICTURE.png [MAKER...]
//! ```
//!
//! `MAKER`s pick some of `sharp` and `infinisplat` (both by default). Each
//! maker runs once to set up, then [`TIMED`] times with each stage's wall
//! time (the quickest run's kept: the GPU may be shared), then once profiled
//! ([`jodel_gpu::profile`]): each network's GPU time by kernel. The GPU's
//! memory is printed after each maker.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use jodel_gpu::profile::{self, Detail};
use jodel_gpu::vision::infinisplat::stages as is;
use jodel_gpu::vision::infinisplat::{DepthReading, FeatureReading, HEIGHT, POINTS, WIDTH};
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::{GpuInfiniSplat, GpuSharp};
use jodel_tensors::TorchFile;

/// Timed runs a maker makes after its first.
const TIMED: usize = 3;
/// The field of view the picture is taken as (degrees).
const FOV: f32 = 55.0;

/// The checkpoint `var` names, if it does.
fn checkpoint(var: &str) -> Option<TorchFile> {
    let path = PathBuf::from(std::env::var_os(var)?);
    Some(TorchFile::open(&path).unwrap_or_else(|e| panic!("{var}: {e}")))
}

/// Each stage's wall time over the timed runs: the quickest.
#[derive(Default)]
struct Stages(Vec<(&'static str, Duration)>);

impl Stages {
    /// `run` timed as `name`.
    fn time<T>(&mut self, name: &'static str, run: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let out = run();
        let took = started.elapsed();
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, best)) => *best = (*best).min(took),
            None => self.0.push((name, took)),
        }
        out
    }

    fn print(&self, maker: &str) {
        let total: Duration = self.0.iter().map(|(_, d)| *d).sum();
        println!(
            "== {maker}: {:.0} ms by stage (the quickest of {TIMED})",
            ms(total)
        );
        for (name, d) in &self.0 {
            println!("  {:>9.1} ms  {name}", ms(*d));
        }
    }
}

/// `run` profiled by kernel, printed under `name`.
fn profiled<T>(name: &str, run: impl FnOnce() -> T) -> T {
    profile::start(Detail::Kernels);
    let out = run();
    let found = profile::take();
    println!("-- {name}: {found}");
    println!("   the longest by workgroups:");
    for s in found.shapes.iter().take(16) {
        println!(
            "  {:>9.2} ms  {:>5} × {:>8.1} µs  {} {:?}",
            ms(s.typical),
            s.calls,
            ms(s.typical) * 1e3 / s.calls.max(1) as f64,
            s.kernel,
            s.groups
        );
    }
    out
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

fn sharp(image: &Rgb) {
    let Some(t) = checkpoint("JODEL_SHARP_MODEL") else {
        return;
    };
    let model = GpuSharp::new(&t, jodel_gpu::vision::check::precision()).unwrap();
    drop(t);
    let started = Instant::now();
    model.gaussians(image, FOV).unwrap();
    println!(
        "SHARP's first run (planned on the way): {:.0} ms",
        ms(started.elapsed())
    );
    let mut stages = Stages::default();
    for _ in 0..TIMED {
        stages.time("gaussians (plans kept)", || {
            model.gaussians(image, FOV).unwrap()
        });
    }
    stages.print("SHARP");
    profiled("SHARP", || model.gaussians(image, FOV).unwrap());
    let (weights, working) = model.gpu_sizes();
    println!(
        "SHARP on the GPU: {:.2} GB weights + {:.2} GB working",
        gb(weights),
        gb(working)
    );
}

fn infinisplat(image: &Rgb) {
    let Some(t) = checkpoint("JODEL_INFINISPLAT_MODEL") else {
        return;
    };
    let model = GpuInfiniSplat::new(&t, jodel_gpu::vision::check::precision()).unwrap();
    drop(t);
    let started = Instant::now();
    model.gaussians(image, FOV).unwrap();
    println!("InfiniSplat's first run: {:.0} ms", ms(started.elapsed()));
    let mut stages = Stages::default();
    let size = (image.width, image.height);
    for _ in 0..TIMED {
        let (seen, k) = is::cameras(size, FOV);
        let picture = stages.time("resize", || is::resized(image));
        let canonical = stages.time("Depth Pro (planned, run, let go)", || {
            let depth_picture = is::depth_picture(&picture);
            model
                .depth_raw(&depth_picture, DepthReading::InverseDepth)
                .unwrap()
        });
        let depth = is::depth(&canonical, k.fx);
        let points = stages.time("surface sampling", || {
            is::sample(&depth, &picture, (WIDTH, HEIGHT), k, POINTS).unwrap()
        });
        let (depths, rgb) = stages.time("sampled depths and colours", || {
            (
                is::sampled(&depth, (WIDTH, HEIGHT, 1), &points.yx),
                is::sampled(&picture, (WIDTH, HEIGHT, 3), &points.yx),
            )
        });
        let deltas = stages.time("DINOv3 and the head (planned, run, let go)", || {
            model
                .features_raw(&picture, &points.yx, FeatureReading::Deltas)
                .unwrap()
        });
        let all = stages.time("compose", || {
            let ndc = is::ndc(&points, (&depths, &rgb), &deltas, k);
            is::unproject(ndc, k, (size, seen))
        });
        stages.time("floaters", || is::without_floaters(all));
    }
    stages.print("InfiniSplat");
    let picture = is::resized(image);
    let depth_picture = is::depth_picture(&picture);
    profiled("InfiniSplat's Depth Pro", || {
        model
            .depth_raw(&depth_picture, DepthReading::InverseDepth)
            .unwrap()
    });
    let (_, k) = is::cameras(size, FOV);
    let canonical = model
        .depth_raw(&depth_picture, DepthReading::InverseDepth)
        .unwrap();
    let points = is::sample(
        &is::depth(&canonical, k.fx),
        &picture,
        (WIDTH, HEIGHT),
        k,
        POINTS,
    )
    .unwrap();
    profiled("InfiniSplat's features and head", || {
        model
            .features_raw(&picture, &points.yx, FeatureReading::Deltas)
            .unwrap()
    });
    let (weights, working) = model.gpu_sizes();
    println!(
        "InfiniSplat on the GPU: {:.2} GB weights + {:.2} GB working",
        gb(weights),
        gb(working)
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: vision_profile PICTURE.png [sharp|infinisplat...]");
        std::process::exit(2);
    };
    let chosen: Vec<&str> = args[1..].iter().map(String::as_str).collect();
    let wanted = |n: &str| chosen.is_empty() || chosen.contains(&n);
    let png = image::open(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .to_rgb8();
    let image = Rgb::new(png.width() as usize, png.height() as usize, png.into_raw());
    println!(
        "{path}: {} × {} on {}",
        image.width,
        image.height,
        jodel_gpu::gpu_name().unwrap_or_default()
    );
    if wanted("sharp") {
        sharp(&image);
    }
    if wanted("infinisplat") {
        infinisplat(&image);
    }
}
