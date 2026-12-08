//! SHARP on the GPU against its authors' PyTorch outputs (f32 throughout,
//! TF32 off), stage by stage: a fixture of one picture's intermediate
//! arrays (`.npy`, f32, PyTorch's layouts, and `meta.json` with the field
//! of view and focal length) in the folder `JODEL_SHARP_FIXTURE` names, the
//! checkpoint (`sharp_2572gikvuh.pt`) at `JODEL_SHARP_MODEL`. Skipped with
//! a note where either is missing, or there is no usable GPU
//! (`JODEL_REQUIRE_GPU=1` makes that a failure).
//!
//! On the fast path ([`held`]) the stages are held to what the authors'
//! code reaches by default (its convolutions in TF32) against this f32
//! fixture, measured on the same picture: the Gaussians' heads amplify
//! any rounding (their features move by 0.72 and 0.82 of their range
//! there, ours by 0.80 and 0.81), and ours end where theirs do (the
//! means 0.999 999 2 and 0.019 against 0.999 999 2 and 0.019, the colours
//! 0.999 995 and 0.079 against 0.999 996 and 0.077, the opacities 0.998 2
//! and 0.92 against 0.998 3 and 0.92, the shapes 0.77 and 138 against
//! 0.80 and 152). Its encoder runs in f32 there; ours in f16 moves the
//! encodings by up to 0.014, which the heads' amplification swamps.

mod vision_fixture;

use std::path::Path;
use std::time::Instant;

use jodel_gpu::vision::gaussians::{covariance, diagonal};
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::sharp::stages::{self, COUNT, DELTAS, HALF, SIDE};
use jodel_gpu::vision::sharp::{GpuSharp, Reading};
use jodel_gpu::Precision;
use jodel_tensors::json::Json;
use vision_fixture::{check, checkpoint, fixture, held, last, npy, on_gpu};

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

/// The covariances of rotations and sizes (six values each), each over the
/// square of `unit`'s largest size: a Gaussian's shape, whatever its
/// size, and whichever way its axes are taken apart.
fn shapes(rotations: &[[f32; 4]], scales: &[[f32; 3]], unit: &[[f32; 3]]) -> Vec<f32> {
    rotations
        .iter()
        .zip(scales)
        .zip(unit)
        .flat_map(|((&q, &s), u)| {
            let c = covariance(q, s, &diagonal([1.0; 3]));
            let by = f64::from(u[0]).powi(2).max(1e-30);
            [c[0][0], c[0][1], c[0][2], c[1][1], c[1][2], c[2][2]].map(|v| (v / by) as f32)
        })
        .collect()
}

#[test]
fn the_footprint_is_read_from_the_shapes_alone() {
    let Some(t) = checkpoint("JODEL_SHARP_MODEL") else {
        return;
    };
    let f = GpuSharp::footprint(&t, Precision::Full).unwrap();
    eprintln!("footprint: {f:?}");
    // About 2.6 GB of weights (the checkpoint's less what is not run), and
    // working buffers of a few GB.
    assert!(
        (2_400_000_000..2_900_000_000).contains(&f.resident),
        "{f:?}"
    );
    assert!((2_000_000_000..8_000_000_000).contains(&f.working), "{f:?}");
    // On tensor cores the matrices in f16: about half (the rest, norms and
    // biases, stays f32); else the same.
    let fast = GpuSharp::footprint(&t, Precision::Fast).unwrap();
    eprintln!("on the fast path: {fast:?}");
    assert!(
        fast.resident == f.resident
            || (f.resident * 45 / 100..f.resident * 55 / 100).contains(&fast.resident),
        "{fast:?}"
    );
}

#[test]
fn sharp_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (
        fixture("JODEL_SHARP_FIXTURE"),
        checkpoint("JODEL_SHARP_MODEL"),
    ) else {
        return;
    };
    let image = picture(&dir);
    let (fov, focal) = camera(&dir);
    let factor = (focal / image.width as f64) as f32;
    let resized = stages::resized(&image);
    let input = stages::input(&resized);
    let (_, reference) = npy(&dir, "01_image_resized_normalised");
    check(
        "input",
        &input[..SIDE * SIDE * 3],
        &last(&reference, 3),
        (0.999999, 1e-4),
    );
    let (_, reference) = npy(&dir, "02_image_encoder_input");
    check(
        "quarter",
        stages::quarter(&input),
        &last(&reference, 3),
        (0.999999, 1e-4),
    );
    drop(input);

    let Some(model) = on_gpu(GpuSharp::new(&t, jodel_gpu::vision::check::precision())) else {
        return;
    };
    let run = |reading| model.raw(&resized, factor, reading).unwrap();
    let (_, reference) = npy(&dir, "03_image_encoder_output");
    check(
        "image encoder",
        &run(Reading::ImageTokens),
        &last(&reference, 1024),
        held((0.99999, 1e-3), (0.999_999_5, 0.006)),
    );

    let patches = run(Reading::Patches);
    let (_, reference) = npy(&dir, "04_patch_encoder_output");
    let ours: Vec<f32> = patches
        .chunks(577 * 1024)
        .flat_map(|view| view[1024..].to_vec())
        .collect();
    let theirs: Vec<f32> = reference
        .chunks(576 * 1024)
        .flat_map(|view| last(view, 1024))
        .collect();
    check(
        "patch encoder",
        &ours,
        &theirs,
        held((0.99999, 1e-3), (0.999_999, 0.012)),
    );
    drop((patches, ours, theirs));

    let encodings = run(Reading::Encodings);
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
            held((0.99999, 1e-3), (0.999_995, 0.02)),
        );
        at += n;
    }
    assert_eq!(at, encodings.len());
    drop(encodings);

    let (_, reference) = npy(&dir, "06_monodepth_decoder");
    check(
        "depth decoder",
        &run(Reading::Decoder),
        &last(&reference, 256),
        held((0.99999, 1e-3), (0.999_999, 0.03)),
    );
    drop(reference);

    let (_, reference) = npy(&dir, "09_feature_input");
    check(
        "feature input",
        &run(Reading::FeatureInput),
        &last(&reference, 5),
        held((0.99999, 1e-4), (0.999_999_8, 0.0012)),
    );

    let features = run(Reading::Features);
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
            held((0.9999, 0.03), (0.997, 0.85)),
        );
    }
    drop(features);

    model.release();
    let started = Instant::now();
    let raw = run(Reading::Gaussians);
    eprintln!("the run (planned on the way): {:?}", started.elapsed());
    let started = Instant::now();
    let again = run(Reading::Gaussians);
    eprintln!(
        "the run: {:?}, sizes {:?}",
        started.elapsed(),
        model.gpu_sizes()
    );
    assert_eq!(raw, again, "the same input, the same output");
    drop(again);
    let (disparity, deltas) = raw.split_at(SIDE * SIDE * 2);
    let (_, reference) = npy(&dir, "07_disparity");
    check(
        "disparity",
        disparity,
        &last(&reference, 2),
        held((0.99999, 1e-4), (0.999_999, 0.0015)),
    );
    let (_, reference) = npy(&dir, "11_deltas");
    check(
        "deltas",
        deltas,
        &last(&reference, DELTAS),
        held((0.9999, 0.05), (0.999, 3.0)),
    );

    let initial = stages::initial(&resized, disparity, factor);
    let (_, reference) = npy(&dir, "08_global_scale");
    eprintln!(
        "global scale: {} against {}",
        initial.global_scale, reference[0]
    );
    // The nearest point's depth: one pixel's disparity, so held as the
    // disparity's pixels are (on the fast path the authors' own reach
    // 1.5e-3 of the range there, and 1.3e-4 off on this one).
    let (_, most) = held((0.0, 1e-4), (0.0, 1e-3));
    assert!((initial.global_scale / reference[0] - 1.0).abs() < most as f32);
    let (_, reference) = npy(&dir, "08_base_disparity");
    check(
        "base disparity",
        &initial.disparity,
        &reference,
        held((0.99999, 1e-4), (0.999_999, 0.0015)),
    );
    let (_, reference) = npy(&dir, "08_base_scales");
    check(
        "base scales",
        &initial.scales,
        &reference,
        held((0.99999, 1e-4), (0.999_996, 0.006)),
    );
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
        (0.999999, 1e-4),
    );

    let ndc = stages::ndc(&initial, deltas);
    let flat3 = |v: &[[f32; 3]]| v.concat();
    let (_, reference) = npy(&dir, "12_ndc_mean_vectors");
    check(
        "ndc means",
        &flat3(&ndc.means),
        &reference,
        held((0.99999, 1e-3), (0.999_998, 0.06)),
    );
    let (_, reference) = npy(&dir, "12_ndc_singular_values");
    check(
        "ndc scales",
        &flat3(&ndc.scales),
        &reference,
        held((0.9999, 0.05), (0.985, 1.5)),
    );
    let (_, reference) = npy(&dir, "12_ndc_quaternions");
    check(
        "ndc quaternions",
        &ndc.quaternions.concat(),
        &reference,
        held((0.9999, 0.1), (0.996, 4.0)),
    );
    let (_, reference) = npy(&dir, "12_ndc_colors");
    check(
        "ndc colours",
        &flat3(&ndc.colours),
        &reference,
        held((0.9999, 0.01), (0.999_99, 0.1)),
    );
    let (_, reference) = npy(&dir, "12_ndc_opacities");
    check(
        "ndc opacity",
        &ndc.opacity,
        &reference,
        held((0.9999, 0.05), (0.997, 1.0)),
    );

    let started = Instant::now();
    let g = model.gaussians(&image, fov).unwrap();
    eprintln!("gaussians(): {:?}", started.elapsed());
    assert_eq!(g.means.len(), COUNT);
    assert_eq!((g.width, g.height), (image.width, image.height));
    assert!((f64::from(g.fx) - focal).abs() < 1e-3 * focal);
    let (_, reference) = npy(&dir, "13_mean_vectors");
    check(
        "means",
        &flat3(&g.means),
        &reference,
        held((0.99999, 1e-3), (0.999_998, 0.025)),
    );
    let (_, sizes) = npy(&dir, "13_singular_values");
    check(
        "scales",
        &flat3(&g.scales),
        &sizes,
        held((0.9999, 0.2), (0.985, 2.0)),
    );
    let (_, rotations) = npy(&dir, "13_quaternions");
    let sizes = sizes.as_chunks::<3>().0;
    check(
        "shapes",
        &shapes(&g.rotations, &g.scales, sizes),
        &shapes(rotations.as_chunks::<4>().0, sizes, sizes),
        held((0.9999, 0.15), (0.75, 160.0)),
    );
    let (_, reference) = npy(&dir, "13_colors");
    check(
        "colours",
        &flat3(&g.colours),
        &reference,
        held((0.9999, 0.01), (0.999_99, 0.1)),
    );
    let (_, reference) = npy(&dir, "13_opacities");
    check(
        "opacity",
        &g.opacity,
        &reference,
        held((0.9999, 0.05), (0.997, 1.0)),
    );
    // A focal length past f32's range: an error, not NaN Gaussians.
    assert!(model.gaussians(&image, 1e-40).is_err());

    let footprint = GpuSharp::footprint(&t, jodel_gpu::vision::check::precision()).unwrap();
    let (weights, working) = model.gpu_sizes();
    eprintln!("footprint {footprint:?}, on the GPU {weights} + {working}");
    assert!(weights.abs_diff(footprint.resident) < footprint.resident / 100);
    assert!(working <= footprint.working);
}
