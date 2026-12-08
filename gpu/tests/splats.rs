//! UniDepth v1 and Flash3D on the GPU against their authors' PyTorch
//! outputs, stage by stage: a fixture of one picture's intermediate arrays
//! (`.npy`, f32, PyTorch's layouts) in the folder `JODEL_FLASH3D_FIXTURE`
//! names, the checkpoints at `JODEL_UNIDEPTH_MODEL` and
//! `JODEL_FLASH3D_MODEL`. Skipped with a note where any is missing, or
//! there is no usable GPU.
//!
//! On the fast path ([`held`]) UniDepth's encoder levels move by up to
//! 0.013 of their range (its authors run them in f32) and Flash3D's
//! layers' depths by 0.014; what they make, the depth and the Gaussians,
//! stays within the bounds of f32.

mod vision_fixture;

use std::time::Instant;

use jodel_gpu::vision::camera::Camera;
use jodel_gpu::vision::flash3d::{self, GpuFlash3d, CHANNELS};
use jodel_gpu::vision::unidepth::{self, GpuUniDepth, Reading, HEIGHT, WIDTH};
use vision_fixture::{check, checkpoint, fixture, held, last, npy, on_gpu};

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

#[test]
fn unidepth_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (
        fixture("JODEL_FLASH3D_FIXTURE"),
        checkpoint("JODEL_UNIDEPTH_MODEL"),
    ) else {
        return;
    };
    let (shape, picture) = npy(&dir, "00_input_rgb_padded");
    let (h, w) = (shape[2], shape[3]);
    let picture = last(&picture, 3);
    let cam = camera(&dir);
    let (input, fit) = unidepth::input(&picture, (h, w), &cam).unwrap();
    let (_, reference) = npy(&dir, "02_unidepth_input");
    check(
        "input",
        &input[..HEIGHT * WIDTH * 3],
        &last(&reference, 3),
        (0.99999, 0.01),
    );

    let Some(model) = on_gpu(GpuUniDepth::new(&t, jodel_gpu::vision::check::precision())) else {
        return;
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
            held((0.99999, 0.002), (0.999_998, 0.02)),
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
        check(name, d, &reference, (0.99999, 0.005));
    }
    let depth = unidepth::finish(&raw, &fit, (h, w));
    let (_, reference) = npy(&dir, "05_unidepth_depth");
    check("depth", &depth, &reference, (0.99999, 0.002));
}

#[test]
fn flash3d_matches_its_authors_stage_by_stage() {
    let (Some(dir), Some(t)) = (
        fixture("JODEL_FLASH3D_FIXTURE"),
        checkpoint("JODEL_FLASH3D_MODEL"),
    ) else {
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
    check("input", &input, &normal, (0.999999, 1e-4));

    let Some(model) = on_gpu(GpuFlash3d::new(&t, jodel_gpu::vision::check::precision())) else {
        return;
    };

    let levels = model.raw(&input, (w, h), flash3d::Reading::Levels).unwrap();
    let mut at = 0;
    for (l, c) in [64, 256, 512, 1024, 2048].into_iter().enumerate() {
        let n = (h >> (l + 1)) * (w >> (l + 1)) * c;
        let (_, reference) = npy(&dir, &format!("07_resnet_feat{l}"));
        check(
            &format!("level {l}"),
            &levels[at..at + n],
            &last(&reference, c),
            (0.9999, 0.15),
        );
        at += n;
    }
    model.release();
    let raw = model
        .raw(&input, (w, h), flash3d::Reading::Decoded)
        .unwrap();
    let started = Instant::now();
    let raw2 = model
        .raw(&input, (w, h), flash3d::Reading::Decoded)
        .unwrap();
    eprintln!(
        "Flash3D's run: {:?}, sizes {:?}",
        started.elapsed(),
        model.gpu_sizes()
    );
    assert_eq!(raw, raw2);
    let full = w * h;
    let (_, reference) = npy(&dir, "08_depthdec_raw");
    check("depth decoder", &raw[..full], &reference, (0.9999, 0.05));
    for g in 0..2 {
        let (_, reference) = npy(&dir, &format!("09_gaussdec{g}_raw"));
        let ours = &raw[full * (1 + g * CHANNELS)..full * (1 + (g + 1) * CHANNELS)];
        check(
            &format!("Gaussians {g}"),
            ours,
            &last(&reference, CHANNELS),
            (0.9999, 0.1),
        );
    }
    let gaussians = flash3d::gaussians(&raw, &d0, (w, h), &camera(&dir));
    let (_, reference) = npy(&dir, "10_depth_layers");
    check(
        "layers' depths",
        &gaussians.depths.concat(),
        &reference,
        held((0.99999, 0.01), (0.999_98, 0.02)),
    );
    let flat3 = |v: &[[f32; 3]]| v.concat();
    let (_, reference) = npy(&dir, "11_means");
    check(
        "means",
        &flat3(&gaussians.means),
        &reference,
        (0.99999, 0.05),
    );
    let (_, reference) = npy(&dir, "11_opacity");
    check("opacity", &gaussians.opacity, &reference, (0.9999, 0.1));
    let (_, reference) = npy(&dir, "11_scales");
    check(
        "scales",
        &flat3(&gaussians.scales),
        &reference,
        (0.9999, 0.1),
    );
    let (_, reference) = npy(&dir, "11_rotation_wxyz");
    check(
        "rotations",
        &gaussians.rotations.concat(),
        &reference,
        (0.9999, 0.1),
    );
    let (_, reference) = npy(&dir, "11_sh_coeffs_rgb");
    check(
        "colours",
        &gaussians.colours.concat(),
        &reference,
        (0.9999, 0.1),
    );
}
