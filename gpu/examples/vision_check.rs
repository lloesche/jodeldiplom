//! The cover's depth network against its authors' PyTorch outputs.
//!
//! `vision_check scene DIR` writes the generated scenes the tests use
//! (`scene504.ppm`, `scene768.ppm`) for the reference to run on.
//!
//! `vision_check ref ROOT [NAME...]` runs Depth Anything 3 Small on the
//! inputs the reference script dumped (`ROOT/ref/NAME.da3in.f32`, shapes in
//! `NAME.json`), so the network sees exactly what PyTorch saw, compares the
//! outputs (`NAME.da3.f32`) and writes ours to `ROOT/ours/` (each file
//! whole, through `durable`). The weights: `JODEL_DEPTH_MODEL`, else the
//! data folder's.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jodel_gpu::vision::check::{scene, stats};
use jodel_gpu::{profile, GpuDepth};
use jodel_tensors::json::Json;
use jodel_tensors::SafeTensors;

fn f32s(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn write_f32s(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    durable::write_atomic(path, &bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn model() -> PathBuf {
    std::env::var_os("JODEL_DEPTH_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA"))
                .join("Jodeldiplom Data/models")
                .join("da3-small.safetensors")
        })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("scene") => {
            let dir = PathBuf::from(&args[1]);
            for side in [504, 768] {
                let s = scene(side);
                let mut ppm = format!("P6\n{side} {side}\n255\n").into_bytes();
                ppm.extend(&s.data);
                durable::write_atomic(&dir.join(format!("scene{side}.ppm")), &ppm).unwrap();
            }
        }
        Some("ref") => reference(Path::new(&args[1]), &args[2..]),
        _ => eprintln!("usage: vision_check scene DIR | ref ROOT [NAME...]"),
    }
}

fn reference(root: &Path, only: &[String]) {
    let started = Instant::now();
    let depth = GpuDepth::new(
        &SafeTensors::open(&model()).unwrap(),
        jodel_gpu::vision::check::precision(),
    )
    .unwrap_or_else(|e| panic!("depth: {e}"));
    println!(
        "on {}: set up in {:.2} s",
        depth.name(),
        started.elapsed().as_secs_f64()
    );
    let refs = root.join("ref");
    let ours = root.join("ours");
    let mut names: Vec<String> = std::fs::read_dir(&refs)
        .unwrap()
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            name.strip_suffix(".json").map(str::to_owned)
        })
        .filter(|n| only.is_empty() || only.contains(n))
        .collect();
    names.sort();
    let mut dt = Vec::new();
    println!("cover       depth: corr  max|d|/range  mean|d|/range");
    for name in names {
        let meta =
            Json::parse(&std::fs::read_to_string(refs.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let shape = meta.get("da3").and_then(Json::as_array).unwrap();
        let (h, w) = (
            shape[0].as_f64().unwrap() as usize,
            shape[1].as_f64().unwrap() as usize,
        );
        let input = f32s(&refs.join(format!("{name}.da3in.f32")));
        let mut raw = Vec::new();
        for _ in 0..2 {
            let t = Instant::now();
            raw = depth.raw(&input, w, h).unwrap();
            dt.push(t.elapsed().as_secs_f64());
        }
        let ours_d: Vec<f32> = raw.as_chunks().0.iter().map(|&[v, _]| v.exp()).collect();
        let ref_d = f32s(&refs.join(format!("{name}.da3.f32")));
        let ds = stats(&ours_d, &ref_d);
        write_f32s(&ours.join(format!("{name}.da3.f32")), &ours_d);
        println!(
            "{name}  {:.6} {:.5} {:.6}",
            ds.correlation, ds.max_rel, ds.mean_rel
        );
    }
    let (dw, dp) = depth.gpu_sizes();
    println!(
        "on the GPU: depth {} MB of weights and {} MB of working buffers",
        dw >> 20,
        dp >> 20
    );
    dt.sort_by(f64::total_cmp);
    println!("median: depth {:.1} ms a cover", dt[dt.len() / 2] * 1000.0);
    if std::env::var_os("JODEL_VISION_PROFILE").is_some() {
        // Each kernel's GPU time over one run (jodel_gpu::profile).
        let input = vec![0.1f32; 504 * 504 * 3];
        profile::start(profile::Detail::Kernels);
        depth.raw(&input, 504, 504).unwrap();
        println!("depth: {}", profile::take());
    }
}
