//! The models a story's scenes are taken apart with on the GPU
//! ([`GpuNets`], `jodel_gpu::vision`): Depth Anything 3 Small (Apache-2.0)
//! for each picture's depth, UniDepth v1 (CC BY-NC 4.0) and Flash3D (MIT)
//! for its 3D Gaussians; their weights where setup put them
//! ([`SceneModels`]). They are one job of the GPU's stages
//! ([`Stage::Scenes`]): the depth model, and the two Gaussians' models
//! together, each set up on the first picture of a turn that needs it and
//! let go as the stages plan (none swapped between a picture's steps).
//! The Gaussians' models are got while the player runs: without them the
//! scenes are made as before, with no Gaussians.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::{splat, Depth, GpuFlash3d, GpuUniDepth};
use jodel_gpu::{Footprint, GpuDepth, Kept, OnDevice, Resident};
use jodel_tensors::{SafeTensors, TorchFile};

use image::RgbImage;

use super::splats::{from_gaussians, Splats, FOV_DEGREES};
use super::{Face, FaceNet, SceneNets, SplatNets};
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
    /// The Gaussians' models', where they are or go once got (setup gets
    /// them while the player runs); none: never made.
    pub splats: Option<SplatModels>,
    /// SHARP's, in research mode only ([`crate::research`]): where it is or
    /// goes once got; none: never made.
    pub sharp: Option<PathBuf>,
}

/// The Gaussians' models' weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplatModels {
    /// UniDepth v1's ([`UNIDEPTH_FILE`]).
    pub unidepth: PathBuf,
    /// Flash3D's ([`FLASH3D_FILE`]).
    pub flash3d: PathBuf,
}

impl SplatModels {
    /// Whether both files are there now (each written whole, by a rename).
    pub fn there(&self) -> bool {
        self.unidepth.is_file() && self.flash3d.is_file()
    }
}

/// The Gaussians' models on the GPU.
struct SplatPair {
    unidepth: GpuUniDepth,
    flash3d: GpuFlash3d,
}

impl OnDevice for SplatPair {
    fn lost(&self) -> bool {
        self.unidepth.lost() || self.flash3d.lost()
    }
}

/// The scenes' models on the GPU, registered for the scenes' stage.
pub struct GpuNets {
    depth: Arc<Kept<GpuDepth>>,
    splats: Option<GpuSplats>,
}

/// The Gaussians' models on the GPU, set up apart from the depth model's:
/// a missing or damaged checkpoint of theirs never touches the parts.
pub struct GpuSplats {
    nets: Arc<Kept<SplatPair>>,
    files: SplatModels,
    /// Making them failed (a checkpoint that cannot be read, or a passing
    /// fault: the GPU lost, too little memory on one picture): none asked
    /// again until one of their files is got again or the next start.
    failed: Arc<AtomicBool>,
}

/// What the depth model takes on the GPU, from its checkpoint's shapes;
/// none while it is not there (nothing read then).
fn depth_footprint(file: &Path) -> Option<Footprint> {
    GpuDepth::footprint(&SafeTensors::open(file).ok()?).ok()
}

/// What the Gaussians' two models take on the GPU together; none while
/// one is not there.
fn splats_footprint(files: &SplatModels) -> Option<Footprint> {
    if !files.there() {
        return None;
    }
    let unidepth = GpuUniDepth::footprint(&TorchFile::open(&files.unidepth).ok()?).ok()?;
    let grid = (
        splat::SIZE.0 + 2 * splat::PAD,
        splat::SIZE.1 + 2 * splat::PAD,
    );
    let flash3d = GpuFlash3d::footprint(&TorchFile::open(&files.flash3d).ok()?, grid).ok()?;
    Some(Footprint {
        resident: unidepth.resident + flash3d.resident,
        working: unidepth.working.max(flash3d.working),
    })
}

impl GpuNets {
    /// The models of the weights in `files`, set up on their first picture;
    /// one that cannot be read or set up told to `unreadable` (checked, and
    /// got again where it is gone or damaged; then tried again at once).
    /// The Gaussians' models not there yet are told to it now: got while
    /// the player runs.
    pub fn new(files: SceneModels, unreadable: Unreadable) -> GpuNets {
        let (plan, load) = (files.depth.clone(), files.depth.clone());
        let told = unreadable.clone();
        let depth = Arc::new(Kept::new(
            move || depth_footprint(&plan),
            Box::new(move || {
                // The checkpoint mapped only while its model is made.
                let depth = SafeTensors::open(&load).and_then(|t| GpuDepth::new(&t));
                let depth = told.report(DEPTH_FILE, depth)?;
                let name = depth.name();
                Ok((depth, name))
            }),
        ));
        unreadable.retries(DEPTH_FILE, &depth);
        stages::register(Stage::Scenes, Arc::clone(&depth) as Arc<dyn Resident>);
        let splats = files.splats.map(|files| GpuSplats::new(files, &unreadable));
        GpuNets { depth, splats }
    }

    /// The Gaussians' models, where they are there now and have not failed
    /// since their files were last got: the one place that says Gaussians
    /// are owed.
    pub fn splats(&self) -> Option<&GpuSplats> {
        (self.splats.as_ref()).filter(|s| !s.failed.load(Ordering::Relaxed) && s.files.there())
    }

    /// The bytes the models keep on the GPU between pictures (their
    /// weights), and at most while one is taken apart (their weights and
    /// the largest working buffers); none for those not set up.
    pub fn gpu_bytes(&self) -> (u64, u64) {
        let mut all: Vec<(u64, u64)> = Vec::new();
        all.extend(self.depth.with_set_up(|d| d.gpu_sizes()));
        let splats = self.splats.as_ref().and_then(|s| {
            (s.nets).with_set_up(|v| [v.unidepth.gpu_sizes(), v.flash3d.gpu_sizes()])
        });
        all.extend(splats.into_iter().flatten());
        let weights: u64 = all.iter().map(|s| s.0).sum();
        let working = all.iter().map(|s| s.1).max().unwrap_or(0);
        (weights, weights + working)
    }
}

/// The models' working buffers let go once they have run (their weights
/// stay); set up first where they are not (and again where their GPU was
/// lost). Only inside the scenes' turn.
impl SceneNets for GpuNets {
    fn depth(&self, picture: &Rgb) -> Result<Depth, String> {
        self.depth.run(|d| {
            let found = d.depth(picture);
            d.release();
            found
        })
    }

    /// The built-in detector's, on the processor.
    fn faces(&self, picture: &RgbImage) -> Vec<Face> {
        FaceNet::built_in().find(picture)
    }
}

impl GpuSplats {
    /// The Gaussians' models of `files`, set up on their first picture,
    /// registered for the scenes' stage; those not there yet told to
    /// `unreadable` now (got while the player runs), one that cannot be
    /// read or set up told to it too.
    fn new(files: SplatModels, unreadable: &Unreadable) -> GpuSplats {
        let (plan, load) = (files.clone(), files.clone());
        let told = unreadable.clone();
        let nets = Arc::new(Kept::new(
            move || splats_footprint(&plan),
            Box::new(move || {
                // Each checkpoint mapped only while its model is made.
                let unidepth = TorchFile::open(&load.unidepth).and_then(|t| GpuUniDepth::new(&t));
                let unidepth = told.report(UNIDEPTH_FILE, unidepth)?;
                let flash3d = TorchFile::open(&load.flash3d).and_then(|t| GpuFlash3d::new(&t));
                let flash3d = told.report(FLASH3D_FILE, flash3d)?;
                let name = unidepth.name();
                Ok((SplatPair { unidepth, flash3d }, name))
            }),
        ));
        let failed = Arc::new(AtomicBool::new(false));
        for (file, path) in [
            (UNIDEPTH_FILE, &files.unidepth),
            (FLASH3D_FILE, &files.flash3d),
        ] {
            unreadable.retries(file, &nets);
            let failed = Arc::clone(&failed);
            unreadable.when_got(file, move || failed.store(false, Ordering::Relaxed));
            unreadable.present(file, path);
        }
        stages::register(Stage::Scenes, Arc::clone(&nets) as Arc<dyn Resident>);
        GpuSplats {
            nets,
            files,
            failed,
        }
    }
}

/// Their working buffers let go once they have run; set up first where
/// they are not. Only inside the scenes' turn. A failure (a checkpoint
/// that cannot be read, too little memory) holds them off until their
/// files are got again (or the next start).
impl SplatNets for GpuSplats {
    fn splats(&self, picture: &Rgb, hash: &str) -> Result<Splats, String> {
        let shot = splat::shot(picture, FOV_DEGREES);
        let made = self.nets.run(|v| {
            let gaussians = splat::gaussians(&v.unidepth, &v.flash3d, &shot)?;
            Ok(from_gaussians(hash.to_owned(), &gaussians, &shot))
        });
        if made.is_err() {
            self.failed.store(true, Ordering::Relaxed);
        }
        made
    }
}
