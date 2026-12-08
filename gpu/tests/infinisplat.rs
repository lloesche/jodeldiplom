//! InfiniSplat on the GPU against its authors' PyTorch outputs (f32
//! throughout, TF32 off), stage by stage: a fixture of one picture's
//! intermediate arrays (`.npy`, f32, PyTorch's layouts, and `meta.json`
//! with the field of view and focal length) in the folder
//! `JODEL_INFINISPLAT_FIXTURE` names, the checkpoint
//! (`infinisplat_rgb.ckpt`) at `JODEL_INFINISPLAT_MODEL`. Skipped with a
//! note where either is missing, or there is no usable GPU
//! (`JODEL_REQUIRE_GPU=1` makes that a failure).
//!
//! A real story scene's picture (a PNG, `JODEL_INFINISPLAT_PICTURE`) is
//! made into Gaussians too, and checked to be the picture seen in 3D.
//!
//! Each CPU stage is also run on the reference's own input, so a stage's
//! check measures that stage alone: the networks' small f32 differences
//! (a different order of sums) are not carried into the next.

mod vision_fixture;

use std::path::Path;
use std::time::Instant;

use jodel_gpu::vision::gaussians::{covariance, diagonal};
use jodel_gpu::vision::infinisplat::stages::{self, Kind, Points, DELTAS};
use jodel_gpu::vision::infinisplat::{
    DepthReading, FeatureReading, GpuInfiniSplat, HEIGHT, POINTS, WIDTH,
};
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::Precision;
use jodel_tensors::json::Json;
use vision_fixture::{check, checkpoint, fixture, held, last, npy, on_gpu};

/// Depth Pro's side.
const SIDE: usize = 1536;

// On the fast path ([`held`]) the stages are held to what the authors'
// code reaches in its own precision (Depth Pro in f16, DINOv3 in bf16, the
// head's convolutions in TF32) against this f32 fixture, on the same
// picture and points: correlation and the largest difference over the
// range, rounded. Ours there are closer than theirs at every stage (the
// head's changes: 0.999 999 and 0.14 against 0.999 973 and 0.81).

/// Depth Pro's encodings on the fast path (their own: 0.999 997 5 and
/// 0.012, 0.999 992 and 0.016, 0.999 996 and 0.012, 0.999 998 8 and 0.0037,
/// 0.999 999 8 and 0.0016).
const ENCODINGS_FAST: [(f64, f64); 5] = [
    (0.999_997, 0.0125),
    (0.999_99, 0.0165),
    (0.999_996, 0.0115),
    (0.999_998, 0.004),
    (0.999_999_7, 0.002),
];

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

/// The fixture's horizontal field of view (degrees).
fn fov(dir: &Path) -> f32 {
    let meta = Json::parse(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    meta.get("hfov_deg").and_then(Json::as_f64).unwrap() as f32
}

/// The fixture's points, as its sampler picked them.
fn points(dir: &Path) -> Points {
    let (_, yx) = npy(dir, "10_coords_yx");
    let (_, kind) = npy(dir, "10_kind");
    let (_, area) = npy(dir, "10_area");
    Points {
        yx: yx.as_chunks::<2>().0.to_vec(),
        kind: kind
            .iter()
            .map(|&k| if k == 0.0 { Kind::Vertex } else { Kind::Face })
            .collect(),
        area,
    }
}

/// How many of the points `yx` fall in each 32 × 32 pixel block of the
/// picture.
fn density(yx: &[[f32; 2]]) -> Vec<f32> {
    const BLOCK: usize = 32;
    let (rows, columns) = (HEIGHT / BLOCK, WIDTH / BLOCK);
    let mut counts = vec![0.0f32; rows * columns];
    for p in yx {
        let at = |v: f32, side: usize| {
            ((v + 1.0) / 2.0 * side as f32).clamp(0.0, side as f32 - 1.0) as usize
        };
        counts[at(p[0], rows) * columns + at(p[1], columns)] += 1.0;
    }
    counts
}
/// The share of `ours` equal to `theirs`, value by value.
fn same(ours: &[f32], theirs: &[f32]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter().zip(theirs).filter(|(a, b)| a == b).count() as f64 / ours.len() as f64
}

/// The covariances (six values each), each over the square of `unit`'s
/// largest size: a Gaussian's shape, whatever its size, and whichever way
/// its axes are taken apart.
fn shapes(covariances: &[[[f64; 3]; 3]], unit: &[[f32; 3]]) -> Vec<f32> {
    covariances
        .iter()
        .zip(unit)
        .flat_map(|(c, u)| {
            let by = f64::from(u.iter().copied().fold(0.0, f32::max))
                .powi(2)
                .max(1e-30);
            [c[0][0], c[0][1], c[0][2], c[1][1], c[1][2], c[2][2]].map(|v| (v / by) as f32)
        })
        .collect()
}

#[test]
fn the_footprint_is_read_from_the_shapes_alone() {
    let Some(t) = checkpoint("JODEL_INFINISPLAT_MODEL") else {
        return;
    };
    let f = GpuInfiniSplat::footprint(&t, Precision::Full).unwrap();
    eprintln!("footprint: {f:?}");
    // About 3.8 GB of weights (the checkpoint's in f32, less Depth Pro's
    // field-of-view network), and working buffers of a few GB.
    assert!(
        (3_600_000_000..4_000_000_000).contains(&f.resident),
        "{f:?}"
    );
    assert!((1_000_000_000..5_000_000_000).contains(&f.working), "{f:?}");
    // On tensor cores the matrices in f16: about half (the rest, norms and
    // biases, stays f32); else the same.
    let fast = GpuInfiniSplat::footprint(&t, Precision::Fast).unwrap();
    eprintln!("on the fast path: {fast:?}");
    assert!(
        fast.resident == f.resident
            || (f.resident * 45 / 100..f.resident * 55 / 100).contains(&fast.resident),
        "{fast:?}"
    );
}

#[test]
fn infinisplat_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (
        fixture("JODEL_INFINISPLAT_FIXTURE"),
        checkpoint("JODEL_INFINISPLAT_MODEL"),
    ) else {
        return;
    };
    let image = picture(&dir);
    let fov = fov(&dir);
    // The picture resized as PIL does: the same bytes.
    let resized = stages::resized(&image);
    let (_, reference) = npy(&dir, "01_inference_image");
    let theirs_picture = last(&reference, 3);
    eprintln!(
        "resized: {:.6} of the values the same",
        same(&resized, &theirs_picture)
    );
    check("resized", &resized, &theirs_picture, (0.999999, 1e-6));
    let (_, k_ref) = npy(&dir, "02_intrinsics");
    let (_, k) = stages::cameras((image.width, image.height), fov);
    for (ours, theirs) in [
        (k.fx, k_ref[0]),
        (k.fy, k_ref[4]),
        (k.cx, k_ref[2]),
        (k.cy, k_ref[5]),
    ] {
        assert!(
            (ours - theirs).abs() < 1e-3,
            "camera {k:?} against {k_ref:?}"
        );
    }
    // Depth Pro's input: its authors normalise before they resize, we
    // after (both linear: a rounding apart).
    let depth_picture = stages::depth_picture(&resized);
    let (_, reference) = npy(&dir, "03_depth_input");
    let ours: Vec<f32> = depth_picture.iter().map(|v| 2.0 * v - 1.0).collect();
    check("depth input", &ours, &last(&reference, 3), (0.999999, 1e-5));
    drop((ours, reference));

    let Some(model) = on_gpu(GpuInfiniSplat::new(
        &t,
        jodel_gpu::vision::check::precision(),
    )) else {
        return;
    };
    let run = |reading| model.depth_raw(&depth_picture, reading).unwrap();
    let (_, reference) = npy(&dir, "04_image_encoder_output");
    check(
        "image encoder",
        &run(DepthReading::ImageTokens),
        &reference[1024..],
        held((0.99999, 1e-3), (0.999_999_2, 0.005)),
    );
    let (_, reference) = npy(&dir, "05_patch_encoder_output");
    check(
        "patch encoder",
        &run(DepthReading::Patches),
        &reference,
        held((0.99999, 1e-3), (0.999_998_7, 0.018)),
    );
    let encodings = run(DepthReading::Encodings);
    let mut at = 0;
    for (l, ((c, side), fast)) in [(256, 768), (256, 384), (512, 192), (1024, 96), (1024, 48)]
        .into_iter()
        .zip(ENCODINGS_FAST)
        .enumerate()
    {
        let n = side * side * c;
        let (_, reference) = npy(&dir, &format!("06_encoding{l}"));
        check(
            &format!("encoding {l}"),
            &encodings[at..at + n],
            &last(&reference, c),
            held((0.99999, 1e-3), fast),
        );
        at += n;
    }
    drop(encodings);
    let (_, reference) = npy(&dir, "07_decoder");
    check(
        "decoder",
        &run(DepthReading::Decoder),
        &last(&reference, 256),
        held((0.99999, 1e-3), (0.999_998_5, 0.012)),
    );
    let started = Instant::now();
    let canonical = run(DepthReading::InverseDepth);
    eprintln!("Depth Pro: {:?}", started.elapsed());
    let (_, theirs_canonical) = npy(&dir, "08_canonical_inverse_depth");
    check(
        "canonical inverse depth",
        &canonical,
        &theirs_canonical,
        held((0.99999, 1e-3), (0.999_998, 0.004)),
    );
    assert_eq!(canonical.len(), SIDE * SIDE);

    // The metric depth: of their canonical inverse depth (the step alone),
    // and of ours.
    let (_, theirs_depth) = npy(&dir, "09_depth");
    check(
        "depth (theirs in)",
        &stages::depth(&theirs_canonical, k.fx),
        &theirs_depth,
        (0.999999, 1e-5),
    );
    let depth = stages::depth(&canonical, k.fx);
    check("depth", &depth, &theirs_depth, (0.9999, 1e-2));

    // The points of their depth and picture: the sampler alone.
    let theirs = points(&dir);
    let n = theirs.len();
    let started = Instant::now();
    let ours = stages::sample(&theirs_depth, &theirs_picture, (WIDTH, HEIGHT), k, POINTS).unwrap();
    eprintln!(
        "sampling: {:?}, {} points against {n}",
        started.elapsed(),
        ours.len()
    );
    assert_eq!(ours.len(), n);
    let kinds_same = ours
        .kind
        .iter()
        .zip(&theirs.kind)
        .filter(|(a, b)| a == b)
        .count();
    let yx_same = ours
        .yx
        .iter()
        .zip(&theirs.yx)
        .filter(|(a, b)| a == b)
        .count();
    eprintln!("points: kinds {kinds_same} / {n} the same, places {yx_same} / {n}");
    // The vertices are theirs, in their order. The points inside the
    // triangles are spread over the triangles' running shares, which
    // PyTorch sums in f32 on the GPU and we in f64: its sums drift by some
    // 1e-5 over the millions of triangles, so a stretch of points falls a
    // few triangles on from where it falls here (a pixel or so along a row,
    // a row's end wrapped to the next). The same spread all the same:
    // checked as the points' density over the picture, in 32-pixel blocks.
    let near = |a: &[[f32; 2]], b: &[[f32; 2]]| {
        let close =
            |(p, q): &(&[f32; 2], &[f32; 2])| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()) < 1e-4;
        a.iter().zip(b).filter(close).count()
    };
    let vertices = theirs.kind.iter().filter(|&&k| k == Kind::Vertex).count();
    let faces = n - vertices;
    let faces_near = near(&ours.yx[vertices..], &theirs.yx[vertices..]);
    eprintln!(
        "points within 1e-4 in the same place: vertices {} / {vertices}, faces {faces_near} / {faces}",
        near(&ours.yx[..vertices], &theirs.yx[..vertices]),
    );
    assert_eq!(near(&ours.yx[..vertices], &theirs.yx[..vertices]), vertices);
    check(
        "vertex areas",
        &ours.area[..vertices],
        &theirs.area[..vertices],
        (0.99999, 1e-4),
    );
    assert!(faces_near as f64 >= 0.75 * faces as f64);
    check(
        "face points' density",
        &density(&ours.yx[vertices..]),
        &density(&theirs.yx[vertices..]),
        (0.999, 0.02),
    );
    let of_ours = stages::sample(&depth, &resized, (WIDTH, HEIGHT), k, POINTS).unwrap();
    eprintln!(
        "points of our depth: {} vertices against {} of theirs",
        of_ours.kind.iter().filter(|&&k| k == Kind::Vertex).count(),
        theirs.kind.iter().filter(|&&k| k == Kind::Vertex).count()
    );
    drop((ours, of_ours));

    let depths = stages::sampled(&theirs_depth, (WIDTH, HEIGHT, 1), &theirs.yx);
    let (_, reference) = npy(&dir, "11_sample_depths");
    check("sampled depths", &depths, &reference, (0.999999, 1e-5));
    let rgb = stages::sampled(&theirs_picture, (WIDTH, HEIGHT, 3), &theirs.yx);
    let (_, reference) = npy(&dir, "11_sampled_rgb");
    check("sampled colours", &rgb, &reference, (0.999999, 1e-5));

    let features = |reading| model.features_raw(&resized, &theirs.yx, reading).unwrap();
    let tokens = features(FeatureReading::DinoTokens);
    let (_, reference) = npy(&dir, "12_dino_tokens");
    check(
        "DINOv3 tokens",
        &tokens[5 * 1024..],
        &reference,
        held((0.9999, 1e-2), (0.999_95, 0.057)),
    );
    drop(tokens);
    let (_, reference) = npy(&dir, "13_basic");
    check(
        "small encoder",
        &features(FeatureReading::Basic),
        &last(&reference, 128),
        (0.9999, 1e-2),
    );
    let started = Instant::now();
    let deltas = features(FeatureReading::Deltas);
    eprintln!("features and head: {:?}", started.elapsed());
    assert_eq!(deltas.len(), n * DELTAS);
    let (_, theirs_deltas) = npy(&dir, "14_delta");
    check(
        "deltas",
        &deltas,
        &theirs_deltas,
        held((0.999, 0.05), (0.999_97, 0.8)),
    );
    drop(deltas);

    // The decoder on their points and changes: the step alone.
    let ndc = stages::ndc(&theirs, (&depths, &rgb), &theirs_deltas, k);
    let flat3 = |v: &[[f32; 3]]| v.concat();
    let (_, reference) = npy(&dir, "15_ndc_mean_vectors");
    check(
        "ndc means",
        &flat3(&ndc.means),
        &reference,
        (0.999999, 1e-4),
    );
    let (_, reference) = npy(&dir, "15_ndc_singular_values");
    check(
        "ndc scales",
        &flat3(&ndc.scales),
        &reference,
        (0.999999, 1e-4),
    );
    let (_, reference) = npy(&dir, "15_ndc_quaternions");
    check(
        "ndc quaternions",
        &ndc.quaternions.concat(),
        &reference,
        (0.999999, 1e-5),
    );
    let (_, reference) = npy(&dir, "15_ndc_colors");
    check(
        "ndc colours",
        &flat3(&ndc.colours),
        &reference,
        (0.999999, 1e-4),
    );
    let (_, reference) = npy(&dir, "15_ndc_opacities");
    check("ndc opacity", &ndc.opacity, &reference, (0.999999, 1e-4));

    let size = (image.width, image.height);
    let (seen, _) = stages::cameras(size, fov);
    let g = stages::unproject(ndc, k, (size, seen));
    let (_, theirs_means) = npy(&dir, "16_means");
    check("means", &flat3(&g.means), &theirs_means, (0.999999, 1e-4));
    let (_, reference) = npy(&dir, "16_covariances");
    let theirs_cov: Vec<[[f64; 3]; 3]> = reference
        .as_chunks::<9>()
        .0
        .iter()
        .map(|c| std::array::from_fn(|i| std::array::from_fn(|j| f64::from(c[3 * i + j]))))
        .collect();
    let ours_cov: Vec<[[f64; 3]; 3]> = g
        .rotations
        .iter()
        .zip(&g.scales)
        .map(|(&q, &s)| covariance(q, s, &diagonal([1.0; 3])))
        .collect();
    check(
        "shapes",
        &shapes(&ours_cov, &g.scales),
        &shapes(&theirs_cov, &g.scales),
        (0.9999, 1e-2),
    );
    let (_, reference) = npy(&dir, "16_colors");
    check("colours", &flat3(&g.colours), &reference, (0.999999, 1e-4));

    // The floaters of their means.
    let means = theirs_means.as_chunks::<3>().0.to_vec();
    let started = Instant::now();
    let keep = stages::kept(&means);
    eprintln!("floaters: {:?}", started.elapsed());
    let (_, reference) = npy(&dir, "17_kept");
    let agree = keep
        .iter()
        .zip(&reference)
        .filter(|(&k, &r)| k == (r == 1.0))
        .count();
    let kept = keep.iter().filter(|&&k| k).count();
    eprintln!("floaters: {kept} of {n} kept, {agree} / {n} as theirs");
    assert!(agree as f64 >= 0.9999 * n as f64);

    // The whole way, as the player takes it.
    model.release();
    let started = Instant::now();
    let made = model.gaussians(&image, fov).unwrap();
    eprintln!(
        "gaussians(): {:?}, {} kept",
        started.elapsed(),
        made.means.len()
    );
    let started = Instant::now();
    let again = model.gaussians(&image, fov).unwrap();
    eprintln!("gaussians() again: {:?}", started.elapsed());
    assert_eq!(made, again, "the same picture, the same Gaussians");
    assert_eq!((made.width, made.height), size);
    assert!(made.means.len() > n * 9 / 10 && made.means.len() <= n);
    assert!(model.gaussians(&image, 1e-40).is_err());

    let footprint = GpuInfiniSplat::footprint(&t, jodel_gpu::vision::check::precision()).unwrap();
    let (weights, working) = model.gpu_sizes();
    eprintln!("footprint {footprint:?}, on the GPU {weights} + {working}");
    assert!(weights.abs_diff(footprint.resident) < footprint.resident / 100);
    assert!(working <= footprint.working);
}

/// A real scene's picture: about every point asked for kept, every value
/// a finite number, every Gaussian in front of the camera and seen inside
/// the picture, and their colours the picture's.
#[test]
fn a_real_scene_is_seen_in_3d() {
    let (Some(file), Some(t)) = (
        fixture("JODEL_INFINISPLAT_PICTURE"),
        checkpoint("JODEL_INFINISPLAT_MODEL"),
    ) else {
        return;
    };
    let png = image::open(&file).unwrap().to_rgb8();
    let (w, h) = (png.width() as usize, png.height() as usize);
    let image = Rgb::new(w, h, png.into_raw());
    let Some(model) = on_gpu(GpuInfiniSplat::new(
        &t,
        jodel_gpu::vision::check::precision(),
    )) else {
        return;
    };
    let started = Instant::now();
    let g = model.gaussians(&image, 55.0).unwrap();
    let n = g.means.len();
    eprintln!("{w} × {h}: {n} Gaussians in {:?}", started.elapsed());
    assert!(n > POINTS * 9 / 10 && n <= POINTS, "{n}");
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    assert!(g.means.iter().all(|m| finite(m) && m[2] > 0.0));
    assert!(g
        .scales
        .iter()
        .all(|s| finite(s) && s.iter().all(|&v| v > 0.0)));
    assert!(g.rotations.iter().all(|q| finite(q)));
    assert!(g.opacity.iter().all(|&o| o > 0.0 && o <= 1.0));
    assert!(g
        .colours
        .iter()
        .flatten()
        .all(|&c| (0.0..=1.0).contains(&c)));
    // Each centre seen about where its point was picked, moved by its
    // change: a few go past the picture's edge (of their authors' own on
    // the fixture's picture, 98.7 % are inside it, 99.6 % within 2 % of
    // its edge).
    let within = |margin: f32| {
        let (mx, my) = (margin * w as f32, margin * h as f32);
        let seen = |[x, y, z]: &&[f32; 3]| {
            let (u, v) = (g.fx * x / z + g.cx, g.fy * y / z + g.cy);
            (-mx..=w as f32 + mx).contains(&u) && (-my..=h as f32 + my).contains(&v)
        };
        g.means.iter().filter(seen).count()
    };
    let (exactly, near) = (within(0.0), within(0.02));
    eprintln!("inside the picture: {exactly} of {n}, within 2 % of its edge: {near}");
    assert!(exactly as f64 >= 0.97 * n as f64 && near as f64 >= 0.99 * n as f64); // Their mean colour the picture's (both linear light).
    let linear = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    for c in 0..3 {
        let picture = image
            .data
            .iter()
            .skip(c)
            .step_by(3)
            .map(|&b| f64::from(linear(f32::from(b) / 255.0)))
            .sum::<f64>()
            / (w * h) as f64;
        let ours = g.colours.iter().map(|v| f64::from(v[c])).sum::<f64>() / n as f64;
        eprintln!("channel {c}: the picture's mean {picture:.4}, the Gaussians' {ours:.4}");
        // Within a fifth: the points crowd where the edges are strong.
        assert!(
            (picture - ours).abs() < 0.2 * picture + 0.01,
            "{picture} {ours}"
        );
    }
}
