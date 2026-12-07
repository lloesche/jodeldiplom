//! SHARP on the GPU against its authors' PyTorch outputs (f32 throughout,
//! TF32 off), stage by stage: a fixture of one picture's intermediate
//! arrays (`.npy`, f32, PyTorch's layouts, and `meta.json` with the field
//! of view and focal length) in the folder `JODEL_SHARP_FIXTURE` names, the
//! checkpoint (`sharp_2572gikvuh.pt`) at `JODEL_SHARP_MODEL`. Skipped with
//! a note where either is missing, or there is no usable GPU
//! (`JODEL_REQUIRE_GPU=1` makes that a failure).

use std::path::{Path, PathBuf};
use std::time::Instant;

use jodel_gpu::vision::check::{self, stats};
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::sharp::compose::{self, COUNT, DELTAS, HALF};
use jodel_gpu::vision::sharp::{self, GpuSharp, Reading, SIDE};
use jodel_tensors::json::Json;
use jodel_tensors::TorchFile;

/// The fixture's folder.
fn fixture() -> Option<PathBuf> {
    let dir = std::env::var_os("JODEL_SHARP_FIXTURE").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("no JODEL_SHARP_FIXTURE: skipped");
    }
    dir
}

/// The checkpoint.
fn checkpoint() -> Option<TorchFile> {
    let Some(path) = std::env::var_os("JODEL_SHARP_MODEL") else {
        eprintln!("no JODEL_SHARP_MODEL: skipped");
        return None;
    };
    Some(TorchFile::open(&PathBuf::from(path)).unwrap())
}

/// The fixture's array `name`: its shape and values.
fn npy(dir: &Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    check::npy(&dir.join(format!("{name}.npy"))).unwrap()
}

/// Channels-first (c × n) as each of the n's channels side by side.
fn last(values: &[f32], c: usize) -> Vec<f32> {
    let n = values.len() / c;
    (0..n * c).map(|i| values[(i % c) * n + i / c]).collect()
}

fn check(what: &str, ours: &[f32], reference: &[f32], correlation: f64, max_rel: f64) {
    assert_eq!(ours.len(), reference.len(), "{what}: lengths");
    let s = stats(ours, reference);
    eprintln!("{what}: {s:?}");
    assert!(s.correlation > correlation, "{what}: {s:?}");
    assert!(s.max_rel < max_rel, "{what}: {s:?}");
}

/// The fixture's picture, as the bytes it was made from.
fn picture(dir: &Path) -> Rgb {
    let (shape, values) = npy(dir, "00_picture");
    let (h, w) = (shape[2], shape[3]);
    let bytes = last(&values, 3)
        .iter()
        .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();
    Rgb::new(w, h, bytes)
}

/// The fixture's horizontal field of view (degrees) and focal length
/// (pixels).
fn camera(dir: &Path) -> (f32, f64) {
    let meta = Json::parse(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    let number = |key: &str| meta.get(key).and_then(Json::as_f64).unwrap();
    (number("hfov_deg") as f32, number("f_px"))
}

fn model(t: &TorchFile) -> Option<GpuSharp> {
    match GpuSharp::new(t) {
        Ok(m) => Some(m),
        Err(e) => {
            assert!(
                std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
                "{e}"
            );
            eprintln!("no usable GPU ({e}): skipped");
            None
        }
    }
}

/// The covariances of rotations and sizes (six values each), each over the
/// square of `unit`'s largest size: a Gaussian's shape, whatever its
/// size, and whichever way its axes are taken apart.
fn shapes(rotations: &[[f32; 4]], scales: &[[f32; 3]], unit: &[[f32; 3]]) -> Vec<f32> {
    rotations
        .iter()
        .zip(scales)
        .zip(unit)
        .flat_map(|((&q, &s), u)| {
            let c = compose::covariance(q, s, [1.0; 3]);
            let by = f64::from(u[0]).powi(2).max(1e-30);
            [c[0][0], c[0][1], c[0][2], c[1][1], c[1][2], c[2][2]].map(|v| (v / by) as f32)
        })
        .collect()
}

#[test]
fn the_footprint_is_read_from_the_shapes_alone() {
    let Some(t) = checkpoint() else {
        return;
    };
    let f = GpuSharp::footprint(&t).unwrap();
    eprintln!("footprint: {f:?}");
    // About 2.6 GB of weights (the checkpoint's less what is not run), and
    // working buffers of a few GB.
    assert!(
        (2_400_000_000..2_900_000_000).contains(&f.resident),
        "{f:?}"
    );
    assert!((2_000_000_000..8_000_000_000).contains(&f.working), "{f:?}");
}

#[test]
fn sharp_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (fixture(), checkpoint()) else {
        return;
    };
    let image = picture(&dir);
    let (fov, focal) = camera(&dir);
    let factor = (focal / image.width as f64) as f32;
    let resized = compose::resized(&image);
    let mut input = sharp::input(&resized);
    let (_, reference) = npy(&dir, "01_image_resized_normalised");
    check(
        "input",
        &input[..SIDE * SIDE * 3],
        &last(&reference, 3),
        0.999999,
        1e-4,
    );
    let (_, reference) = npy(&dir, "02_image_encoder_input");
    check(
        "quarter",
        sharp::quarter(&input),
        &last(&reference, 3),
        0.999999,
        1e-4,
    );

    let Some(model) = model(&t) else {
        return;
    };
    let tokens = model.image_tokens(sharp::quarter(&input)).unwrap();
    let (_, reference) = npy(&dir, "03_image_encoder_output");
    check(
        "image encoder",
        &tokens,
        &last(&reference, 1024),
        0.99999,
        1e-3,
    );
    sharp::complete(&mut input, &tokens, factor);

    let patches = model.raw(&input, Reading::Patches).unwrap();
    let (_, reference) = npy(&dir, "04_patch_encoder_output");
    let ours: Vec<f32> = patches
        .chunks(577 * 1024)
        .flat_map(|view| view[1024..].to_vec())
        .collect();
    let theirs: Vec<f32> = reference
        .chunks(576 * 1024)
        .flat_map(|view| last(view, 1024))
        .collect();
    check("patch encoder", &ours, &theirs, 0.99999, 1e-3);
    drop((patches, ours, theirs));

    let encodings = model.raw(&input, Reading::Encodings).unwrap();
    let mut at = 0;
    for (l, (c, side)) in [(256, 768), (256, 384), (512, 192), (1024, 96), (1024, 48)]
        .into_iter()
        .enumerate()
    {
        let n = side * side * c;
        let (_, reference) = npy(&dir, &format!("05_encoding{l}"));
        check(
            &format!("encoding {l}"),
            &encodings[at..at + n],
            &last(&reference, c),
            0.99999,
            1e-3,
        );
        at += n;
    }
    assert_eq!(at, encodings.len());
    drop(encodings);

    let decoder = model.raw(&input, Reading::Decoder).unwrap();
    let (_, reference) = npy(&dir, "06_monodepth_decoder");
    check(
        "depth decoder",
        &decoder,
        &last(&reference, 256),
        0.99999,
        1e-3,
    );
    drop((decoder, reference));

    let features_in = model.raw(&input, Reading::FeatureInput).unwrap();
    let (_, reference) = npy(&dir, "09_feature_input");
    check(
        "feature input",
        &features_in,
        &last(&reference, 5),
        0.99999,
        1e-4,
    );
    drop(features_in);

    let features = model.raw(&input, Reading::Features).unwrap();
    for (name, from) in [("texture", 0), ("geometry", 32)] {
        let ours: Vec<f32> = features
            .chunks(64)
            .flat_map(|f| f[from..from + 32].to_vec())
            .collect();
        let (_, reference) = npy(&dir, &format!("10_{name}_features"));
        check(
            &format!("{name} features"),
            &ours,
            &last(&reference, 32),
            0.9999,
            0.03,
        );
    }
    drop(features);

    model.release();
    let started = Instant::now();
    let raw = model.raw(&input, Reading::Gaussians).unwrap();
    eprintln!("the run (planned on the way): {:?}", started.elapsed());
    let started = Instant::now();
    let again = model.raw(&input, Reading::Gaussians).unwrap();
    eprintln!(
        "the run: {:?}, sizes {:?}",
        started.elapsed(),
        model.gpu_sizes()
    );
    assert_eq!(raw, again, "the same input, the same output");
    drop(again);
    let (disparity, deltas) = raw.split_at(SIDE * SIDE * 2);
    let (_, reference) = npy(&dir, "07_disparity");
    check("disparity", disparity, &last(&reference, 2), 0.99999, 1e-4);
    let (_, reference) = npy(&dir, "11_deltas");
    check("deltas", deltas, &last(&reference, DELTAS), 0.9999, 0.05);

    let initial = compose::initial(&resized, disparity, factor);
    let (_, reference) = npy(&dir, "08_global_scale");
    eprintln!(
        "global scale: {} against {}",
        initial.global_scale, reference[0]
    );
    assert!((initial.global_scale / reference[0] - 1.0).abs() < 1e-4);
    let (_, reference) = npy(&dir, "08_base_disparity");
    check(
        "base disparity",
        &initial.disparity,
        &reference,
        0.99999,
        1e-4,
    );
    let (_, reference) = npy(&dir, "08_base_scales");
    check("base scales", &initial.scales, &reference, 0.99999, 1e-4);
    let (_, reference) = npy(&dir, "08_base_colours");
    // Both layers start with the same colours: the first's.
    let first: Vec<f32> = reference
        .chunks(HALF * HALF)
        .step_by(2)
        .flatten()
        .copied()
        .collect();
    check(
        "base colours",
        &initial.colours,
        &last(&first, 3),
        0.999999,
        1e-4,
    );

    let ndc = compose::ndc(&initial, deltas);
    let flat3 = |v: &[[f32; 3]]| v.concat();
    let (_, reference) = npy(&dir, "12_ndc_mean_vectors");
    check("ndc means", &flat3(&ndc.means), &reference, 0.99999, 1e-3);
    let (_, reference) = npy(&dir, "12_ndc_singular_values");
    check("ndc scales", &flat3(&ndc.scales), &reference, 0.9999, 0.05);
    let (_, reference) = npy(&dir, "12_ndc_quaternions");
    check(
        "ndc quaternions",
        &ndc.quaternions.concat(),
        &reference,
        0.9999,
        0.1,
    );
    let (_, reference) = npy(&dir, "12_ndc_colors");
    check(
        "ndc colours",
        &flat3(&ndc.colours),
        &reference,
        0.9999,
        0.01,
    );
    let (_, reference) = npy(&dir, "12_ndc_opacities");
    check("ndc opacity", &ndc.opacity, &reference, 0.9999, 0.05);

    let started = Instant::now();
    let g = model.gaussians(&image, fov).unwrap();
    eprintln!("gaussians(): {:?}", started.elapsed());
    assert_eq!(g.means.len(), COUNT);
    assert_eq!((g.width, g.height), (image.width, image.height));
    assert!((f64::from(g.fx) - focal).abs() < 1e-3 * focal);
    let (_, reference) = npy(&dir, "13_mean_vectors");
    check("means", &flat3(&g.means), &reference, 0.99999, 1e-3);
    let (_, sizes) = npy(&dir, "13_singular_values");
    check("scales", &flat3(&g.scales), &sizes, 0.9999, 0.2);
    let (_, rotations) = npy(&dir, "13_quaternions");
    let sizes = sizes.as_chunks::<3>().0;
    check(
        "shapes",
        &shapes(&g.rotations, &g.scales, sizes),
        &shapes(rotations.as_chunks::<4>().0, sizes, sizes),
        0.9999,
        0.15,
    );
    let (_, reference) = npy(&dir, "13_colors");
    check("colours", &flat3(&g.colours), &reference, 0.9999, 0.01);
    let (_, reference) = npy(&dir, "13_opacities");
    check("opacity", &g.opacity, &reference, 0.9999, 0.05);

    let footprint = GpuSharp::footprint(&t).unwrap();
    let (weights, working) = model.gpu_sizes();
    eprintln!("footprint {footprint:?}, on the GPU {weights} + {working}");
    assert!(weights.abs_diff(footprint.resident) < footprint.resident / 100);
    assert!(working <= footprint.working);
}
