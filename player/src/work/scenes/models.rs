//! The model a story's scenes' depth is found with on the GPU
//! ([`GpuNets`]): Depth Anything 3 Small (Apache-2.0), `jodel_gpu::vision`,
//! its weights where setup put them ([`SceneModels`]). It is one job of the
//! GPU's stages ([`Stage::Scenes`]): set up on the first picture of a turn,
//! let go as the stages plan.

use std::path::PathBuf;
use std::sync::Arc;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::Depth;
use jodel_gpu::{GpuDepth, Kept, OnDevice, Resident};
use jodel_tensors::SafeTensors;

use image::RgbImage;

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

/// The scenes' model's weights where setup found them
/// ([`crate::setup::Found`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneModels {
    /// Depth Anything 3 Small's ([`DEPTH_FILE`]).
    pub depth: PathBuf,
}

/// The model on the GPU.
struct Vision {
    depth: GpuDepth,
}

impl OnDevice for Vision {
    fn lost(&self) -> bool {
        self.depth.lost()
    }
}

/// The scenes' model on the GPU, registered for the scenes' stage.
pub struct GpuNets {
    vision: Arc<Kept<Vision>>,
}

impl GpuNets {
    /// The model of the weights in `files`, set up on its first picture;
    /// one that cannot be read or set up told to `unreadable` (checked, and
    /// got again where it is gone or damaged; then tried again at once).
    pub fn new(files: SceneModels, unreadable: Unreadable) -> GpuNets {
        let (plan, load) = (files.clone(), files);
        let told = unreadable.clone();
        // What it takes on the GPU, from its checkpoint's shapes (read for
        // this, once a process, as the GPU's stages first ask); none while
        // the checkpoint is not there (nothing read then).
        let footprint = move || {
            if !plan.depth.is_file() {
                return None;
            }
            GpuDepth::footprint(&SafeTensors::open(&plan.depth).ok()?).ok()
        };
        let vision = Arc::new(Kept::new(
            footprint,
            Box::new(move || {
                // The checkpoint mapped only while the model is made.
                let depth = SafeTensors::open(&load.depth).and_then(|t| GpuDepth::new(&t));
                let depth = told.report(DEPTH_FILE, depth)?;
                let name = depth.name();
                Ok((Vision { depth }, name))
            }),
        ));
        unreadable.retries(DEPTH_FILE, &vision);
        stages::register(Stage::Scenes, Arc::clone(&vision) as Arc<dyn Resident>);
        GpuNets { vision }
    }

    /// The bytes the model keeps on the GPU between pictures (its weights),
    /// and at most while one is taken apart (its weights and its working
    /// buffers); none where it is not set up (nothing is set up for this).
    pub fn gpu_bytes(&self) -> (u64, u64) {
        match (self.vision).with_set_up(|v| v.depth.gpu_sizes()) {
            Some((weights, working)) => (weights, weights + working),
            None => (0, 0),
        }
    }
}

/// The model's working buffers let go once it has run (its weights stay);
/// set up first where they are not (and again where its GPU was lost).
/// Only inside the scenes' turn.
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
}
