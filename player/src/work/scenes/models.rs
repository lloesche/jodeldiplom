//! The models a story's scenes are taken apart with on the GPU
//! ([`GpuNets`], `jodel_gpu::vision`): Depth Anything 3 Small (Apache-2.0)
//! for each picture's depth, its weights where setup put them
//! ([`SceneModels`]). It is one job of the GPU's stages
//! ([`Stage::Scenes`]): set up on the first picture of a turn that needs
//! it and let go as the stages plan. The camera models that make each
//! picture's 3D Gaussians are set up apart, each in a stage of its own
//! ([`super::camera`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::Depth;
use jodel_gpu::{Footprint, GpuDepth, Kept, Precision, Resident};
use jodel_tensors::SafeTensors;

use image::RgbImage;

use super::splats::Maker;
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

/// The scenes' models' weights where setup found them
/// ([`crate::setup::Found`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneModels {
    /// Depth Anything 3 Small's ([`DEPTH_FILE`]).
    pub depth: PathBuf,
    /// The camera models' ([`super::camera::CAMERAS`]), each where it is or
    /// goes once got; one not here: never made.
    pub cameras: Vec<(Maker, PathBuf)>,
}

/// The scenes' depth model on the GPU, registered for the scenes' stage.
pub struct GpuNets {
    depth: Arc<Kept<GpuDepth>>,
}

/// What the depth model takes on the GPU, from its checkpoint's shapes;
/// none while it is not there (nothing read then).
fn depth_footprint(file: &Path) -> Option<Footprint> {
    GpuDepth::footprint(&SafeTensors::open(file).ok()?).ok()
}

impl GpuNets {
    /// The depth model of the weights in `files`, set up on its first
    /// picture; one that cannot be read or set up told to `unreadable`
    /// (checked, and said where it is gone or damaged).
    pub fn new(files: SceneModels, unreadable: Unreadable) -> GpuNets {
        let (plan, load) = (files.depth.clone(), files.depth);
        let depth = Arc::new(Kept::new(
            move || depth_footprint(&plan),
            Box::new(move || {
                // The checkpoint mapped only while its model is made.
                let depth =
                    SafeTensors::open(&load).and_then(|t| GpuDepth::new(&t, Precision::Fast));
                let depth = unreadable.report(DEPTH_FILE, depth)?;
                let name = depth.name();
                Ok((depth, name))
            }),
        ));
        stages::register(Stage::Scenes, Arc::clone(&depth) as Arc<dyn Resident>);
        GpuNets { depth }
    }

    /// The bytes the model keeps on the GPU between pictures (its
    /// weights), and at most while one is taken apart (its weights and its
    /// working buffers); none while it is not set up.
    pub fn gpu_bytes(&self) -> (u64, u64) {
        self.depth
            .with_set_up(|d| d.gpu_sizes())
            .map_or((0, 0), |(weights, working)| (weights, weights + working))
    }
}

/// The model's working buffers let go once it has run (its weights stay);
/// set up first where it is not (and again where its GPU was lost). Only
/// inside the scenes' turn.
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
