//! SHARP on a picture: `sharp PICTURE.png [FOV_DEGREES]` (the horizontal
//! field of view, 55° if not given) with the checkpoint
//! (`sharp_2572gikvuh.pt`) at `JODEL_SHARP_MODEL`. Prints the Gaussians'
//! count and spread, the time each step took and the GPU memory; writes
//! nothing.

use std::path::PathBuf;
use std::time::Instant;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::GpuSharp;
use jodel_tensors::TorchFile;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: sharp PICTURE.png [FOV_DEGREES]  (checkpoint at JODEL_SHARP_MODEL)");
        std::process::exit(2);
    };
    let fov: f32 = args.get(1).map_or(55.0, |f| f.parse().expect("a number"));
    let model = PathBuf::from(std::env::var_os("JODEL_SHARP_MODEL").expect("JODEL_SHARP_MODEL"));
    let picture = image::open(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .to_rgb8();
    let image = Rgb::new(
        picture.width() as usize,
        picture.height() as usize,
        picture.into_raw(),
    );

    let started = Instant::now();
    let checkpoint = TorchFile::open(&model).unwrap_or_else(|e| panic!("{e}"));
    let precision = jodel_gpu::vision::check::precision();
    let footprint = GpuSharp::footprint(&checkpoint, precision).unwrap();
    let sharp = GpuSharp::new(&checkpoint, precision).unwrap_or_else(|e| panic!("{e}"));
    drop(checkpoint);
    println!(
        "on {}: set up in {:.2} s; footprint {:.2} GB resident, {:.2} GB working",
        sharp.name(),
        started.elapsed().as_secs_f64(),
        footprint.resident as f64 / 1e9,
        footprint.working as f64 / 1e9
    );
    for run in ["first (planned on the way)", "second"] {
        let started = Instant::now();
        let g = sharp
            .gaussians(&image, fov)
            .unwrap_or_else(|e| panic!("{e}"));
        let (weights, working) = sharp.gpu_sizes();
        let depths: Vec<f32> = g.means.iter().map(|m| m[2]).collect();
        let (near, far) = depths
            .iter()
            .fold((f32::INFINITY, 0.0f32), |(a, b), &z| (a.min(z), b.max(z)));
        println!(
            "{run} run: {:.2} s, {} Gaussians for {} × {} (f {:.1} px), depths {near:.3} to {far:.3}, \
             GPU {:.2} GB weights + {:.2} GB working",
            started.elapsed().as_secs_f64(),
            g.means.len(),
            g.width,
            g.height,
            g.fx,
            weights as f64 / 1e9,
            working as f64 / 1e9
        );
    }
}
