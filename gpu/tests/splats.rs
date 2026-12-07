//! UniDepth v1 and Flash3D on the GPU against their authors' PyTorch
//! outputs, stage by stage: a fixture of one picture's intermediate arrays
//! (`.npy`, f32, PyTorch's layouts) in the folder `JODEL_FLASH3D_FIXTURE`
//! names, the checkpoints at `JODEL_UNIDEPTH_MODEL` and
//! `JODEL_FLASH3D_MODEL`. Skipped with a note where any is missing, or
//! there is no usable GPU.

use std::path::PathBuf;
use std::time::Instant;

use jodel_gpu::vision::camera::Camera;
use jodel_gpu::vision::check::stats;
use jodel_gpu::vision::flash3d::{self, GpuFlash3d, CHANNELS};
use jodel_gpu::vision::unidepth::{self, GpuUniDepth, Reading, HEIGHT, WIDTH};
use jodel_tensors::TorchFile;

/// The fixture's folder.
fn fixture() -> Option<PathBuf> {
    let dir = std::env::var_os("JODEL_FLASH3D_FIXTURE").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("no JODEL_FLASH3D_FIXTURE: skipped");
    }
    dir
}

/// The checkpoint `var` names.
fn checkpoint(var: &str) -> Option<TorchFile> {
    let Some(path) = std::env::var_os(var) else {
        eprintln!("no {var}: skipped");
        return None;
    };
    Some(TorchFile::open(&PathBuf::from(path)).unwrap())
}

/// An `.npy` array of f32 (little-endian, C order): its shape and values.
fn npy(dir: &std::path::Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    let path = dir.join(format!("{name}.npy"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (len, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[start..start + len]).unwrap();
    assert!(
        header.contains("'<f4'") && header.contains("'fortran_order': False"),
        "{header}"
    );
    let shape: Vec<usize> = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .unwrap()
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let values = bytes[start + len..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    (shape, values)
}

/// Channels-first (c × h × w) as each pixel's channels side by side.
fn last(values: &[f32], c: usize) -> Vec<f32> {
    let n = values.len() / c;
    (0..n * c).map(|i| values[(i % c) * n + i / c]).collect()
}

/// The fixture's camera (its K for the padded picture).
fn camera(dir: &std::path::Path) -> Camera {
    let (_, k) = npy(dir, "01_K_src");
    Camera {
        fx: k[0],
        fy: k[5],
        cx: k[2],
        cy: k[6],
    }
}

fn check(what: &str, ours: &[f32], reference: &[f32], correlation: f64, max_rel: f64) {
    assert_eq!(ours.len(), reference.len(), "{what}: lengths");
    let s = stats(ours, reference);
    eprintln!("{what}: {s:?}");
    assert!(s.correlation > correlation, "{what}: {s:?}");
    assert!(s.max_rel < max_rel, "{what}: {s:?}");
}

#[test]
fn unidepth_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (fixture(), checkpoint("JODEL_UNIDEPTH_MODEL")) else {
        return;
    };
    let (shape, picture) = npy(&dir, "00_input_rgb_padded");
    let (h, w) = (shape[2], shape[3]);
    let picture = last(&picture, 3);
    let cam = camera(&dir);
    let (input, fit) = unidepth::input(&picture, (h, w), &cam);
    let (_, reference) = npy(&dir, "02_unidepth_input");
    check(
        "input",
        &input[..HEIGHT * WIDTH * 3],
        &last(&reference, 3),
        0.99999,
        0.01,
    );

    let model = match GpuUniDepth::new(&t) {
        Ok(m) => m,
        Err(e) => {
            assert!(
                std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
                "{e}"
            );
            eprintln!("no usable GPU ({e}): skipped");
            return;
        }
    };
    let levels = model.raw(&input, Reading::Levels).unwrap();
    let names = [
        "0_max_blocks0-4",
        "1_max_blocks5-11",
        "2_max_blocks12-17",
        "3_max_blocks18-23",
    ];
    let per = levels.len() / 4;
    for (l, name) in names.iter().enumerate() {
        let (_, reference) = npy(&dir, &format!("03_unidepth_feat{name}"));
        check(
            &format!("level {l}"),
            &levels[l * per..(l + 1) * per],
            &reference,
            0.99999,
            0.002,
        );
    }
    model.release();
    let started = Instant::now();
    let raw = model.raw(&input, Reading::Depths).unwrap();
    eprintln!(
        "UniDepth's run (planned on the way): {:?}",
        started.elapsed()
    );
    let started = Instant::now();
    let raw = model.raw(&input, Reading::Depths).map(|r| {
        assert_eq!(r, raw, "the same input, the same output");
        r
    });
    eprintln!(
        "UniDepth's run: {:?}, sizes {:?}",
        started.elapsed(),
        model.gpu_sizes()
    );
    let raw = raw.unwrap();
    let depths = unidepth::depths(&raw);
    for (d, name) in depths.iter().zip(["out8", "out4", "out2"]) {
        let (_, reference) = npy(&dir, &format!("04_unidepth_{name}"));
        check(name, d, &reference, 0.99999, 0.005);
    }
    let depth = unidepth::finish(&raw, &fit, (h, w));
    let (_, reference) = npy(&dir, "05_unidepth_depth");
    check("depth", &depth, &reference, 0.99999, 0.002);
}

#[test]
fn flash3d_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (fixture(), checkpoint("JODEL_FLASH3D_MODEL")) else {
        return;
    };
    let (shape, picture) = npy(&dir, "00_input_rgb_padded");
    let (h, w) = (shape[2], shape[3]);
    let picture = last(&picture, 3);
    // UniDepth's depth from the fixture: each stage checked alone.
    let (_, d0) = npy(&dir, "05_unidepth_depth");
    let input = flash3d::input(&picture, &d0);
    let (_, reference) = npy(&dir, "06_resnet_input");
    let normal: Vec<f32> = last(&reference, 4)
        .iter()
        .map(|v| (v - 0.45) / 0.225)
        .collect();
    check("input", &input, &normal, 0.999999, 1e-4);

    let model = match GpuFlash3d::new(&t) {
        Ok(m) => m,
        Err(e) => {
            assert!(
                std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
                "{e}"
            );
            eprintln!("no usable GPU ({e}): skipped");
            return;
        }
    };
    let levels = model.raw(&input, (w, h), true).unwrap();
    let mut at = 0;
    for (l, c) in [64, 256, 512, 1024, 2048].into_iter().enumerate() {
        let n = (h >> (l + 1)) * (w >> (l + 1)) * c;
        let (_, reference) = npy(&dir, &format!("07_resnet_feat{l}"));
        check(
            &format!("level {l}"),
            &levels[at..at + n],
            &last(&reference, c),
            0.9999,
            0.15,
        );
        at += n;
    }
    model.release();
    let raw = model.raw(&input, (w, h), false).unwrap();
    let started = Instant::now();
    let raw2 = model.raw(&input, (w, h), false).unwrap();
    eprintln!(
        "Flash3D's run: {:?}, sizes {:?}",
        started.elapsed(),
        model.gpu_sizes()
    );
    assert_eq!(raw, raw2);
    let full = w * h;
    let (_, reference) = npy(&dir, "08_depthdec_raw");
    check("depth decoder", &raw[..full], &reference, 0.9999, 0.05);
    for g in 0..2 {
        let (_, reference) = npy(&dir, &format!("09_gaussdec{g}_raw"));
        let ours = &raw[full * (1 + g * CHANNELS)..full * (1 + (g + 1) * CHANNELS)];
        check(
            &format!("Gaussians {g}"),
            ours,
            &last(&reference, CHANNELS),
            0.9999,
            0.1,
        );
    }
    let gaussians = flash3d::gaussians(&raw, &d0, (w, h), &camera(&dir));
    let (_, reference) = npy(&dir, "10_depth_layers");
    check(
        "layers' depths",
        &gaussians.depths.concat(),
        &reference,
        0.99999,
        0.01,
    );
    let flat3 = |v: &[[f32; 3]]| v.concat();
    let (_, reference) = npy(&dir, "11_means");
    check("means", &flat3(&gaussians.means), &reference, 0.99999, 0.05);
    let (_, reference) = npy(&dir, "11_opacity");
    check("opacity", &gaussians.opacity, &reference, 0.9999, 0.1);
    let (_, reference) = npy(&dir, "11_scales");
    check("scales", &flat3(&gaussians.scales), &reference, 0.9999, 0.1);
    let (_, reference) = npy(&dir, "11_rotation_wxyz");
    check(
        "rotations",
        &gaussians.rotations.concat(),
        &reference,
        0.9999,
        0.1,
    );
    let (_, reference) = npy(&dir, "11_sh_coeffs_rgb");
    check(
        "colours",
        &gaussians.colours.concat(),
        &reference,
        0.9999,
        0.1,
    );
}
