//! The cover's depth network on the GPU against its authors' PyTorch
//! output, on the generated scene (`jodel_gpu::vision::scene`): Depth
//! Anything 3 Small's depth at 504 × 504, averaged over blocks of 8 × 8
//! (`fixtures/scene.depth.f32`); made by the official code in full
//! precision on the same pixels. The weights: `JODEL_DEPTH_MODEL`, else the
//! player's data folder's; skipped with a note where they or a usable GPU
//! are not.

use std::path::PathBuf;

use jodel_gpu::vision::check::{pooled, scene, stats};
use jodel_gpu::vision::prep;
use jodel_gpu::{GpuDepth, Precision};
use jodel_tensors::SafeTensors;

fn fixture(name: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// The checkpoint named by `var`, else the data folder's `file` (mapped,
/// as the player opens it).
fn checkpoint(var: &str, file: &str) -> Option<SafeTensors> {
    let tensors = SafeTensors::open(&model(var, file)?).ok();
    if tensors.is_none() {
        eprintln!("no {file} here ({var}): skipped");
    }
    tensors
}

/// The path named by `var`, else the data folder's `file`.
fn model(var: &str, file: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from).or_else(|| {
        let data = if cfg!(windows) {
            std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
        } else if cfg!(target_os = "macos") {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
        } else {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        }?;
        Some(data.join("Jodeldiplom Data/models").join(file))
    })
}

#[test]
fn the_depth_is_the_official_models() {
    let Some(tensors) = checkpoint("JODEL_DEPTH_MODEL", "da3-small.safetensors") else {
        return;
    };
    let depth = match GpuDepth::new(&tensors, jodel_gpu::vision::check::precision()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no usable GPU ({e}): skipped");
            return;
        }
    };
    let image = scene(504);
    let raw = depth.raw(&prep::normalise(&image), 504, 504).unwrap();
    let ours: Vec<f32> = raw.as_chunks().0.iter().map(|&[v, _]| v.exp()).collect();
    let s = stats(&pooled(&ours, 504, 504, 8), &fixture("scene.depth.f32"));
    eprintln!("depth against the reference: {s:?}");
    // On the fast path (f16 inputs on tensor cores) twice what it reaches,
    // 0.999 991 and 0.0082: the authors' code by default (its backbone in
    // bf16) reaches 0.999 79 and 0.061 against the f32 run.
    let (correlation, max_rel) = match jodel_gpu::vision::check::precision() {
        Precision::Fast => (0.999_98, 0.016),
        Precision::Full => (0.999_99, 0.005),
    };
    assert!(s.correlation > correlation, "{s:?}");
    assert!(s.max_rel < max_rel, "{s:?}");
    // The figure stands in front of the floor behind it, the sky is
    // farthest.
    let at = |x: usize, y: usize| ours[y * 504 + x];
    assert!(
        at(252, 340) < at(100, 300),
        "the figure nearer than the floor beside it"
    );
    assert!(
        at(252, 20) > at(252, 480),
        "the sky farther than the floor in front"
    );
}
