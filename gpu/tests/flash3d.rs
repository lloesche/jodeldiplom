//! UniDepth's and Flash3D's checkpoints (setup's `unidepth-v1-vitl14.bin`
//! and `flash3d-re10k-v2.pth`: `JODEL_UNIDEPTH_MODEL` and
//! `JODEL_FLASH3D_MODEL`, else the player's data folder's) on the GPU, on
//! the generated scene (`jodel_gpu::vision::check::scene`): UniDepth's
//! depth of it, then the Gaussians Flash3D makes of it on that depth, as
//! the player makes a story scene's (`jodel_gpu::vision::splat`). Skipped
//! with a note where a checkpoint or a usable GPU is not there
//! (`jodel_testkit::needs`: no GPU fails `make test`).
//!
//! Both networks were held stage by stage to their authors' PyTorch
//! outputs on one picture while they were written, a check that needed
//! their code's dumps and is gone (`gpu/README.md` has what it measured).

use std::time::Instant;

use jodel_gpu::vision::camera::Camera;
use jodel_gpu::vision::check::{self, Seen};
use jodel_gpu::vision::flash3d::MOST_SCALE;
use jodel_gpu::vision::{splat, GpuFlash3d, GpuUniDepth};
use jodel_tensors::TorchFile;
use jodel_testkit::needs;

/// The generated scene's side, in pixels: about a story scene's height.
const SIDE: usize = 768;

/// The horizontal field of view the scene is seen with (degrees), as the
/// player sees a story scene.
const FOV: f32 = 55.0;

/// The checkpoint the variable `var` names, else the data folder's `file`.
fn checkpoint(var: &str, file: &str) -> Option<TorchFile> {
    let file = needs::model(var, file)?;
    Some(TorchFile::open(&file).unwrap())
}

/// UniDepth, where its checkpoint and a usable GPU are.
fn unidepth() -> Option<GpuUniDepth> {
    let t = checkpoint("JODEL_UNIDEPTH_MODEL", "unidepth-v1-vitl14.bin")?;
    GpuUniDepth::new(&t, check::precision())
        .inspect_err(|e| needs::no_gpu(e))
        .ok()
}

/// The generated scene's depth: every pixel's a finite, plausible number
/// of metres, and the scene's places in its order (the figure and the
/// floor at the bottom nearer than the floor at the horizon, that no
/// farther than the sky).
#[test]
fn unidepth_sees_the_generated_scene_s_depth() {
    let Some(model) = unidepth() else {
        return;
    };
    let image = check::scene(SIDE);
    let pixels: Vec<f32> = image.data.iter().map(|&b| f32::from(b) / 255.0).collect();
    let focal = 0.5 * SIDE as f32 / (FOV.to_radians() / 2.0).tan();
    let camera = Camera {
        fx: focal,
        fy: focal,
        cx: SIDE as f32 / 2.0,
        cy: SIDE as f32 / 2.0,
    };
    let started = Instant::now();
    let depth = model.depth(&pixels, (SIDE, SIDE), &camera).unwrap();
    eprintln!("{SIDE} × {SIDE}: its depth in {:?}", started.elapsed());
    assert_eq!(depth.len(), SIDE * SIDE);
    assert!(
        depth
            .iter()
            .all(|d| d.is_finite() && (0.05..=1000.0).contains(d)),
        "{:?}",
        depth
            .iter()
            .copied()
            .fold((f32::MAX, f32::MIN), |(a, b), d| (a.min(d), b.max(d)))
    );
    let at = |i: usize| {
        let (x, y) = (i % SIDE, i / SIDE);
        let side = SIDE as f32;
        ((x as f32 + 0.5) / side, (y as f32 + 0.5) / side)
    };
    let seen = Seen::of(depth.iter().enumerate().map(|(i, &d)| {
        let (u, v) = at(i);
        (u, v, d)
    }))
    .expect("depths in each place");
    eprintln!("{seen:?}");
    assert!(seen.ordered(), "{seen:?}");
}

/// The generated scene's Gaussians as the player makes them: two for
/// each pixel of the grid (the picture and the ring of its edges
/// repeated around it), every value a finite number, every Gaussian in
/// front of the camera, its second layer behind its first, its sizes
/// within [`MOST_SCALE`]; nearly all of the first layer seen on the grid,
/// and the picture's places at its depths in the scene's order.
#[test]
fn flash3d_makes_the_generated_scene_into_gaussians() {
    let Some(depth) = unidepth() else {
        return;
    };
    let Some(t) = checkpoint("JODEL_FLASH3D_MODEL", "flash3d-re10k-v2.pth") else {
        return;
    };
    let flash3d = match GpuFlash3d::new(&t, check::precision()) {
        Ok(model) => model,
        Err(e) => {
            needs::no_gpu(e);
            return;
        }
    };
    let shot = splat::shot(&check::scene(SIDE), FOV);
    let started = Instant::now();
    let g = splat::gaussians(&depth, &flash3d, &shot).unwrap();
    let full = shot.width * shot.height;
    eprintln!(
        "{} × {}: {} Gaussians in {:?}",
        shot.width,
        shot.height,
        g.means.len(),
        started.elapsed()
    );
    assert_eq!((g.width, g.height), (shot.width, shot.height));
    assert_eq!(g.means.len(), 2 * full);
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    assert!(g.means.iter().all(|m| finite(m) && m[2] > 0.0));
    assert!(g
        .scales
        .iter()
        .all(|s| finite(s) && s.iter().all(|&v| v > 0.0 && v <= MOST_SCALE)));
    assert!(g.rotations.iter().all(|q| finite(q)));
    assert!(g.colours.iter().all(|c| finite(c)));
    assert!(g.opacity.iter().all(|&o| (0.0..=1.0).contains(&o)));
    assert!(g.depths[0].iter().zip(&g.depths[1]).all(|(a, b)| b > a));
    // The first layer's centres: each a pixel's, moved a little.
    let camera = shot.camera;
    let grid = |m: &[f32; 3]| {
        (
            camera.fx * m[0] / m[2] + camera.cx,
            camera.fy * m[1] / m[2] + camera.cy,
        )
    };
    let first = &g.means[..full];
    let on_grid = (first.iter())
        .filter(|m| {
            let (u, v) = grid(m);
            (0.0..=shot.width as f32).contains(&u) && (0.0..=shot.height as f32).contains(&v)
        })
        .count() as f64
        / full as f64;
    eprintln!("{:.2} % of the first layer on the grid", 100.0 * on_grid);
    assert!(on_grid >= 0.99, "{on_grid}");
    // Where they are seen in the picture (the grid less its ring).
    let (w, h) = splat::SIZE;
    let pad = splat::PAD as f32;
    let seen = Seen::of(first.iter().map(|m| {
        let (u, v) = grid(m);
        ((u - pad) / w as f32, (v - pad) / h as f32, m[2])
    }))
    .expect("Gaussians in each place");
    eprintln!("{seen:?}");
    assert!(seen.ordered(), "{seen:?}");
}
