//! The models a story's scenes are taken apart with on the GPU
//! ([`GpuNets`], `jodel_gpu::vision`): Depth Anything 3 Small (Apache-2.0)
//! for each picture's depth, UniDepth v1 (CC BY-NC 4.0) and Flash3D (MIT)
//! for its 3D Gaussians; their weights where setup put them
//! ([`SceneModels`]). They are one job of the GPU's stages
//! ([`Stage::Scenes`]), set up together (no model swapped between a
//! picture's steps): on the first picture of a turn, let go as the stages
//! plan.

use std::path::PathBuf;
use std::sync::Arc;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::{splat, Depth, GpuFlash3d, GpuUniDepth};
use jodel_gpu::{Footprint, GpuDepth, Kept, OnDevice, Resident};
use jodel_tensors::{SafeTensors, TorchFile};

use image::RgbImage;

use super::splats::{from_gaussians, Splats, FOV_DEGREES};
use super::{Face, FaceNet, SceneNets};
use crate::setup::Unreadable;
use crate::work::stages::{self, Stage};

/// The depth model's weights: Depth Anything 3 Small by ByteDance Seed
/// (Apache-2.0), its checkpoint as published.
pub const DEPTH_FILE: &str = "da3-small.safetensors";
/// Where it is downloaded from, at a fixed revision.
pub const DEPTH_URL: &str = "https://huggingface.co/depth-anything/DA3-SMALL/resolve/e08cab65ca0ec38e7826075418411ab90cab4da3/model.safetensors";
/// Its length in bytes.
pub const DEPTH_BYTES: u64 = 137_248_940;
/// Its SHA-256.
pub const DEPTH_SHA256: &str = "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf";

/// The metric depth model's weights: UniDepth v1 ViT-L/14 by Luigi
/// Piccinelli et al. (CC BY-NC 4.0: downloaded by the user from its
/// authors, never shipped), its checkpoint as published.
pub const UNIDEPTH_FILE: &str = "unidepth-v1-vitl14.bin";
/// Where it is downloaded from, at a fixed revision.
pub const UNIDEPTH_URL: &str = "https://huggingface.co/lpiccinelli/unidepth-v1-vitl14/resolve/1937d33086564a8cbb71adb7aaa546400083f8ea/pytorch_model.bin";
/// Its length in bytes.
pub const UNIDEPTH_BYTES: u64 = 1_388_239_045;
/// Its SHA-256.
pub const UNIDEPTH_SHA256: &str =
    "da8f7910dbcf1d14d2d9f9699d791a740fad8c41ba2ab0ae5729dcff20efbb60";

/// The Gaussians' model's weights: Flash3D by Stanislaw Szymanowicz et
/// al. (MIT), its RealEstate10K checkpoint as published.
pub const FLASH3D_FILE: &str = "flash3d-re10k-v2.pth";
/// Where it is downloaded from, at a fixed revision.
pub const FLASH3D_URL: &str = "https://huggingface.co/einsafutdinov/flash3d/resolve/1431139679ff5abce63363f334b2c9e8999d62ed/model_re10k_v2.pth";
/// Its length in bytes.
pub const FLASH3D_BYTES: u64 = 690_161_102;
/// Its SHA-256.
pub const FLASH3D_SHA256: &str = "4d717b5543941069fc120733ab4001e6d11fe73ea094d6c6054c5e8b48922420";

/// The scenes' models' weights where setup found them
/// ([`crate::setup::Found`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneModels {
    /// Depth Anything 3 Small's ([`DEPTH_FILE`]).
    pub depth: PathBuf,
    /// UniDepth v1's ([`UNIDEPTH_FILE`]).
    pub unidepth: PathBuf,
    /// Flash3D's ([`FLASH3D_FILE`]).
    pub flash3d: PathBuf,
}

/// The models on the GPU.
struct Vision {
    depth: GpuDepth,
    unidepth: GpuUniDepth,
    flash3d: GpuFlash3d,
}

impl OnDevice for Vision {
    fn lost(&self) -> bool {
        self.depth.lost() || self.unidepth.lost() || self.flash3d.lost()
    }
}

/// The scenes' models on the GPU, registered for the scenes' stage.
pub struct GpuNets {
    vision: Arc<Kept<Vision>>,
}

/// What the three models take on the GPU, from their checkpoints' shapes;
/// none while one is not there (nothing read then).
fn footprint(files: &SceneModels) -> Option<Footprint> {
    if ![&files.depth, &files.unidepth, &files.flash3d]
        .iter()
        .all(|f| f.is_file())
    {
        return None;
    }
    let depth = GpuDepth::footprint(&SafeTensors::open(&files.depth).ok()?).ok()?;
    let unidepth = GpuUniDepth::footprint(&TorchFile::open(&files.unidepth).ok()?).ok()?;
    let grid = (
        splat::SIZE.0 + 2 * splat::PAD,
        splat::SIZE.1 + 2 * splat::PAD,
    );
    let flash3d = GpuFlash3d::footprint(&TorchFile::open(&files.flash3d).ok()?, grid).ok()?;
    let all = [depth, unidepth, flash3d];
    Some(Footprint {
        resident: all.iter().map(|f| f.resident).sum(),
        working: all.iter().map(|f| f.working).max().unwrap_or(0),
    })
}

impl GpuNets {
    /// The models of the weights in `files`, set up on their first picture;
    /// one that cannot be read or set up told to `unreadable` (checked, and
    /// got again where it is gone or damaged; then tried again at once).
    pub fn new(files: SceneModels, unreadable: Unreadable) -> GpuNets {
        let (plan, load) = (files.clone(), files);
        let told = unreadable.clone();
        let vision = Arc::new(Kept::new(
            move || footprint(&plan),
            Box::new(move || {
                // Each checkpoint mapped only while its model is made.
                let depth = SafeTensors::open(&load.depth).and_then(|t| GpuDepth::new(&t));
                let depth = told.report(DEPTH_FILE, depth)?;
                let unidepth = TorchFile::open(&load.unidepth).and_then(|t| GpuUniDepth::new(&t));
                let unidepth = told.report(UNIDEPTH_FILE, unidepth)?;
                let flash3d = TorchFile::open(&load.flash3d).and_then(|t| GpuFlash3d::new(&t));
                let flash3d = told.report(FLASH3D_FILE, flash3d)?;
                let name = depth.name();
                Ok((
                    Vision {
                        depth,
                        unidepth,
                        flash3d,
                    },
                    name,
                ))
            }),
        ));
        for file in [DEPTH_FILE, UNIDEPTH_FILE, FLASH3D_FILE] {
            unreadable.retries(file, &vision);
        }
        stages::register(Stage::Scenes, Arc::clone(&vision) as Arc<dyn Resident>);
        GpuNets { vision }
    }

    /// The bytes the models keep on the GPU between pictures (their
    /// weights), and at most while one is taken apart (their weights and
    /// the largest working buffers); none where they are not set up
    /// (nothing is set up for this).
    pub fn gpu_bytes(&self) -> (u64, u64) {
        let sizes = (self.vision).with_set_up(|v| {
            [
                v.depth.gpu_sizes(),
                v.unidepth.gpu_sizes(),
                v.flash3d.gpu_sizes(),
            ]
        });
        match sizes {
            Some(all) => {
                let weights: u64 = all.iter().map(|s| s.0).sum();
                let working = all.iter().map(|s| s.1).max().unwrap_or(0);
                (weights, weights + working)
            }
            None => (0, 0),
        }
    }
}

/// The models' working buffers let go once they have run (their weights
/// stay); set up first where they are not (and again where their GPU was
/// lost). Only inside the scenes' turn.
impl SceneNets for GpuNets {
    fn depth(&self, picture: &Rgb) -> Result<Depth, String> {
        self.vision.run(|v| {
            let found = v.depth.depth(picture);
            v.depth.release();
            found
        })
    }

    /// The built-in detector's, on the processor.
    fn faces(&self, picture: &RgbImage) -> Vec<Face> {
        FaceNet::built_in().find(picture)
    }

    fn splats(&self, picture: &Rgb, hash: &str) -> Option<Result<Splats, String>> {
        let shot = splat::shot(picture, FOV_DEGREES);
        Some(self.vision.run(|v| {
            let gaussians = splat::gaussians(&v.unidepth, &v.flash3d, &shot)?;
            Ok(from_gaussians(hash.to_owned(), &gaussians, &shot))
        }))
    }
}
