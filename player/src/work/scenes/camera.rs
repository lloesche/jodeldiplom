//! Gaussians made by a model that makes a whole scene of them in the
//! picture's camera ([`CameraModel`]: Apple's SHARP, InfiniSplat): each
//! story scene's picture made into 3D Gaussians by each of them, kept beside
//! it (`<picture>.sharp`, `<picture>.infinisplat`: [`Maker`]) in the same
//! layout, so that karaoke's backdrop can show either.
//!
//! Their checkpoints are under licences of their own ([`CameraModel::licence`]:
//! research use only, SHARP's; registration with its authors, InfiniSplat's),
//! got by setup from their authors as published and run always.
//!
//! Each one's Gaussians are made once the story's scenes are taken apart,
//! as a model group of its own ([`CameraModel::stage`]: some 7 GB each),
//! SHARP's first: every picture of a round with the one model loaded. They
//! are quiet and optional: a picture without them shows the other's or
//! itself.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::{CameraGaussians, GpuInfiniSplat, GpuSharp};
use jodel_gpu::{Footprint, Kept, OnDevice, Resident};
use jodel_tensors::{Tensors, TorchFile};

use super::job::{commit_gaussians, picture_of};
use super::splats::{Maker, Splats, FOV_DEGREES};
use super::{OnSplatted, Scenes, Splatted, TakenApart};
use crate::setup::Unreadable;
use crate::work::stages::{self, Stage};

/// A model that makes a picture's Gaussians in its camera, as setup gets
/// it and the player keeps what it makes.
pub struct CameraModel {
    /// The maker its Gaussians are kept as.
    pub maker: Maker,
    /// Its weights' file in the models' folder.
    pub file: &'static str,
    /// Where it is downloaded from, at a fixed revision.
    pub url: &'static str,
    /// Its length in bytes.
    pub bytes: u64,
    /// Its SHA-256.
    pub sha256: &'static str,
    /// Who made it, as setup credits it.
    pub by: &'static str,
    /// Its licence, as setup and the README name it.
    pub licence: &'static str,
    /// How setup names it.
    pub title: &'static str,
    /// The ending of its Gaussians' files, beside each picture.
    pub extension: &'static str,
    /// What makes its Gaussians: when it changes, they are made again.
    pub version: &'static str,
    /// The GPU's stage it runs in: a model group of its own.
    pub stage: Stage,
    /// Its network on the GPU, of its weights' file.
    net: fn(&'static CameraModel, PathBuf, &Unreadable) -> GpuCameraNet,
}

/// Apple's SHARP, its checkpoint as published.
pub const SHARP: CameraModel = CameraModel {
    maker: Maker::Sharp,
    file: "sharp.pt",
    url: "https://huggingface.co/apple/Sharp/resolve/50753d96c1f7ad0bae4184ddfb6aa98bca975f29/sharp_2572gikvuh.pt",
    bytes: 2_809_738_232,
    sha256: "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d",
    by: "SHARP by Apple",
    licence: "Apple ML Research Model licence: research use only",
    title: "Apple's 3D scene model",
    extension: "sharp",
    version: "sharp-2572gikvuh splats-2",
    stage: Stage::SceneSharp,
    net: GpuCameraNet::of::<GpuSharp>,
};

/// InfiniSplat v1 by ZJU3DV (Zhejiang University), its RGB checkpoint as
/// published.
pub const INFINISPLAT: CameraModel = CameraModel {
    maker: Maker::InfiniSplat,
    file: "infinisplat-rgb.ckpt",
    url: "https://huggingface.co/PLUS-WAVE/InfiniSplat/resolve/455dc3f21f3b2ddba37df65443112882fc6016d2/checkpoints/infinisplat_rgb.ckpt",
    bytes: 3_142_241_921,
    sha256: "d68a8c99109f06a264567766bd52d8d9ba81e51d044d0a966c3336160ea7007d",
    by: "InfiniSplat by ZJU3DV, Zhejiang University",
    licence: "Apache License 2.0",
    title: "InfiniSplat's 3D scene model",
    extension: "infinisplat",
    version: "infinisplat-v1-rgb splats-1",
    stage: Stage::SceneInfiniSplat,
    net: GpuCameraNet::of::<GpuInfiniSplat>,
};

/// Every camera model, in the order their Gaussians are made.
pub const CAMERAS: [&CameraModel; 2] = [&SHARP, &INFINISPLAT];

/// The camera model of `maker`.
pub fn camera(maker: Maker) -> &'static CameraModel {
    match maker {
        Maker::Sharp => &SHARP,
        Maker::InfiniSplat => &INFINISPLAT,
    }
}

/// The least opacity kept: below it, a Gaussian adds nothing drawn.
const LEAST_OPACITY: f32 = 1.0 / 255.0;

/// The linear light `v` (0..1) as an sRGB byte.
fn srgb_byte(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let encoded = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round() as u8
}

/// The Gaussians of the picture of `hash` as a camera model made them
/// (`g`), as kept: those opaque enough, in front of the camera, every value
/// a finite number. The camera's principal point is moved to the picture's
/// middle (as [`Splats`] has it) by sliding each centre sideways in
/// proportion to its depth, so that it shows where the model's camera shows
/// it (its spread is not sheared with it: off by a pixel's fraction at
/// most). Every one is the surface's: these models have no layers.
///
/// Colours: the models' are linear light, and they blend them so; here
/// they are kept as sRGB bytes, as the picture is, and the backdrop blends
/// them as they are. Blending in sRGB is not the models' own: where
/// Gaussians overlap half seen, edges come out a little darker than their
/// renderers draw them.
pub fn from_camera(hash: String, g: &CameraGaussians) -> Splats {
    let (w, h) = (g.width.max(1), g.height.max(1));
    let (fx, fy) = (g.fx.max(f32::MIN_POSITIVE), g.fy.max(f32::MIN_POSITIVE));
    let shift = [(g.cx - w as f32 / 2.0) / fx, (g.cy - h as f32 / 2.0) / fy];
    let mut s = Splats {
        picture: hash,
        focal_x: fx / w as f32,
        focal_y: fy / h as f32,
        grid: (w as u32, h as u32),
        surface: 0,
        means: Vec::new(),
        opacity: Vec::new(),
        scales: Vec::new(),
        rotations: Vec::new(),
        colours: Vec::new(),
    };
    let n = (g.means.len())
        .min(g.opacity.len())
        .min(g.scales.len())
        .min(g.rotations.len())
        .min(g.colours.len());
    for i in 0..n {
        let finite = (g.means[i].iter())
            .chain([&g.opacity[i]])
            .chain(&g.scales[i])
            .chain(&g.rotations[i])
            .chain(&g.colours[i])
            .all(|v| v.is_finite());
        let [x, y, z] = g.means[i];
        if !finite || g.opacity[i] < LEAST_OPACITY || z <= 0.0 {
            continue;
        }
        s.means.push([x + shift[0] * z, y + shift[1] * z, z]);
        s.opacity.push(g.opacity[i].min(1.0));
        s.scales.push(g.scales[i]);
        s.rotations.push(g.rotations[i]);
        s.colours.push(g.colours[i].map(srgb_byte));
    }
    s.surface = s.means.len();
    s
}

/// What makes a scene's Gaussians in its camera (a camera model on the
/// GPU, or a stand-in).
pub trait CameraNets {
    /// The Gaussians of `picture` (its file's `hash`).
    fn gaussians(&self, picture: &Rgb, hash: &str) -> Result<Splats, String>;
}

/// A camera model's network on the GPU, as `jodel_gpu` has each.
trait CameraNet: OnDevice + Send + Sized + 'static {
    /// What it takes on the GPU, from its checkpoint's shapes.
    fn footprint(checkpoint: &TorchFile) -> Result<Footprint, String>;
    /// Set up from its checkpoint.
    fn open(checkpoint: &dyn Tensors) -> Result<Self, String>;
    /// The GPU's name.
    fn name(&self) -> String;
    /// The Gaussians of `picture` seen with a horizontal field of view of
    /// `fov` degrees.
    fn gaussians(&self, picture: &Rgb, fov: f32) -> Result<CameraGaussians, String>;
    /// Its working buffers let go (its weights stay).
    fn release(&self);
}

/// Each camera network's own calls, under one name.
macro_rules! camera_net {
    ($net:ty) => {
        impl CameraNet for $net {
            fn footprint(checkpoint: &TorchFile) -> Result<Footprint, String> {
                <$net>::footprint(checkpoint, jodel_gpu::Precision::Fast)
            }
            fn open(checkpoint: &dyn Tensors) -> Result<Self, String> {
                <$net>::new(checkpoint, jodel_gpu::Precision::Fast)
            }
            fn name(&self) -> String {
                <$net>::name(self)
            }
            fn gaussians(&self, picture: &Rgb, fov: f32) -> Result<CameraGaussians, String> {
                <$net>::gaussians(self, picture, fov)
            }
            fn release(&self) {
                <$net>::release(self)
            }
        }
    };
}

camera_net!(GpuSharp);
camera_net!(GpuInfiniSplat);

/// The Gaussians a camera network makes of a picture (its file's hash),
/// its working buffers let go after.
type Run = dyn Fn(&Rgb, &str) -> Result<Splats, String> + Send + Sync;

/// A camera model on the GPU, registered for its own stage
/// ([`CameraModel::stage`]): set up on the first picture of a turn, let go
/// as the stages plan.
pub struct GpuCameraNet {
    run: Box<Run>,
    file: PathBuf,
    /// Making them failed (a checkpoint that cannot be read, the stub, too
    /// little memory): none asked again until it is tried again
    /// ([`GpuCameraNet::again`]).
    failed: Arc<AtomicBool>,
}

impl GpuCameraNet {
    /// `model` of the weights at `file`, set up on its first picture; gone
    /// since: told to `unreadable` now (checked by the repair), as is one
    /// that cannot be read or set up.
    pub fn new(
        model: &'static CameraModel,
        file: PathBuf,
        unreadable: &Unreadable,
    ) -> GpuCameraNet {
        (model.net)(model, file, unreadable)
    }

    /// [`GpuCameraNet::new`] with the network `N`.
    fn of<N: CameraNet>(
        model: &'static CameraModel,
        file: PathBuf,
        unreadable: &Unreadable,
    ) -> GpuCameraNet {
        let (plan, load) = (file.clone(), file.clone());
        let told = unreadable.clone();
        let net = Arc::new(Kept::new(
            move || N::footprint(&TorchFile::open(&plan).ok()?).ok(),
            Box::new(move || {
                let made = TorchFile::open(&load).and_then(|t| N::open(&t));
                let net = told.report(model.file, made)?;
                let name = net.name();
                Ok((net, name))
            }),
        ));
        unreadable.present(model.file, &file);
        stages::register(model.stage, Arc::clone(&net) as Arc<dyn Resident>);
        let run = Box::new(move |picture: &Rgb, hash: &str| {
            net.run(|net| {
                let found = net.gaussians(picture, FOV_DEGREES);
                net.release();
                Ok(from_camera(hash.to_owned(), &found?))
            })
        });
        GpuCameraNet {
            run,
            file,
            failed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Whether its Gaussians are made now: its file there, not failed
    /// since it was last tried again ([`GpuCameraNet::again`]).
    pub fn usable(&self) -> bool {
        self.why_not().is_none()
    }

    /// Why its Gaussians are not made now, in a few words (none: they
    /// are): its file gone, or it failed since it was last tried again.
    pub fn why_not(&self) -> Option<&'static str> {
        if !self.file.is_file() {
            Some("its file is not there (setup gets it)")
        } else if self.failed.load(Ordering::Relaxed) {
            Some("it failed this round")
        } else {
            None
        }
    }

    /// Tried again: a failure before no longer holds it off (the stories'
    /// rounds each begin so).
    pub fn again(&self) {
        self.failed.store(false, Ordering::Relaxed);
    }
}

/// Its working buffers let go once it has run; set up first where it is
/// not. Only inside its stage's turn. A failure holds it off until it is
/// tried again ([`GpuCameraNet::again`]).
impl CameraNets for GpuCameraNet {
    fn gaussians(&self, picture: &Rgb, hash: &str) -> Result<Splats, String> {
        let made = (self.run)(picture, hash);
        if made.is_err() {
            self.failed.store(true, Ordering::Relaxed);
        }
        made
    }
}

/// `maker`'s Gaussians of `scenes` not kept, made by `nets` and kept beside
/// each picture, while `still` says they are wanted (asked before each
/// picture: what is kept stays); the song's piece committed after each,
/// and each scene's handed to `made`. The first that cannot be made or
/// kept ends it (why returned: the rest wait for the next round).
pub fn make_gaussians(
    maker: Maker,
    scenes: &Scenes,
    nets: &dyn CameraNets,
    still: &dyn Fn() -> bool,
    made: &mut OnSplatted<'_>,
) -> Result<TakenApart<Duration>, String> {
    let mut took = Vec::new();
    let of = scenes.scenes.len();
    for (index, scene) in scenes.scenes.iter().enumerate() {
        let (hash, picture) = picture_of(scene)?;
        if !maker.owed(&scene.picture, &hash) {
            took.push(None);
            continue;
        }
        if !still() {
            return Ok(TakenApart::GivenUp);
        }
        let started = std::time::Instant::now();
        let (w, h) = picture.dimensions();
        let rgb = Rgb::new(w as usize, h as usize, picture.into_raw());
        let splats = nets.gaussians(&rgb, &hash)?;
        maker.keep(&scene.picture, &splats)?;
        commit_gaussians(maker, scenes);
        took.push(Some(started.elapsed()));
        let picture = image::RgbImage::from_raw(w, h, rgb.data).expect("its own pixels");
        made(Splatted {
            maker,
            index,
            of,
            picture: &picture,
            splats: &splats,
        });
    }
    Ok(TakenApart::All(took))
}

#[cfg(test)]
mod tests;
