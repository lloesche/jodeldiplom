// STUB: the API of SHARP's network on the GPU, for the player's research
// mode to build and test against; replaced by the port itself.

//! Apple's SHARP (Apple ML Research Model licence: research use only) on
//! the GPU: a picture's 3D Gaussians from one view ([`GpuSharp`]).

use jodel_tensors::{Tensors, TorchFile};

use super::prep::Rgb;
use crate::engine::OnDevice;
use crate::Footprint;

/// SHARP on the GPU.
pub struct GpuSharp {
    _private: (),
}

/// A picture's Gaussians as SHARP makes them, in its camera's frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SharpGaussians {
    /// The picture's width the camera is for.
    pub width: usize,
    /// Its height.
    pub height: usize,
    /// The horizontal focal length, pixels.
    pub fx: f32,
    /// The vertical focal length, pixels.
    pub fy: f32,
    /// The principal point across, pixels.
    pub cx: f32,
    /// The principal point down, pixels.
    pub cy: f32,
    /// Each Gaussian's centre: x right, y down, z forward.
    pub means: Vec<[f32; 3]>,
    /// Its opacity, 0..1.
    pub opacity: Vec<f32>,
    /// Its scales (standard deviations).
    pub scales: Vec<[f32; 3]>,
    /// Its rotation, a unit quaternion (w, x, y, z).
    pub rotations: Vec<[f32; 4]>,
    /// Its colour, linear light 0..1.
    pub colours: Vec<[f32; 3]>,
}

/// What the stub answers.
const NOT_PORTED: &str = "not ported yet";

impl GpuSharp {
    /// What it takes on the GPU, from `checkpoint`'s shapes.
    pub fn footprint(_checkpoint: &TorchFile) -> Result<Footprint, String> {
        Err(NOT_PORTED.into())
    }

    /// It made on the GPU from `checkpoint`.
    pub fn new(_checkpoint: &dyn Tensors) -> Result<GpuSharp, String> {
        Err(NOT_PORTED.into())
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        String::new()
    }

    /// The bytes it keeps on the GPU, and at most while it runs.
    pub fn gpu_sizes(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Its working buffers let go.
    pub fn release(&self) {}

    /// The Gaussians of `image` taken as a shot `fov_degrees` across.
    pub fn gaussians(&self, _image: &Rgb, _fov_degrees: f32) -> Result<SharpGaussians, String> {
        Err(NOT_PORTED.into())
    }
}

impl OnDevice for GpuSharp {
    fn lost(&self) -> bool {
        false
    }
}
