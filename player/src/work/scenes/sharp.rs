//! Research mode's Gaussians ([`crate::research`]): each story scene's
//! picture made into 3D Gaussians by Apple's SHARP as well as by Flash3D,
//! kept beside it (`<picture>.sharp.splats`, [`Maker::Sharp`]) in the same
//! layout, so that karaoke's backdrop can show either to compare them.
//!
//! SHARP's checkpoint is under the Apple ML Research Model licence
//! ([`SHARP_LICENCE`]): research use only. It is got (from Apple, as
//! published) and run only in research mode; off, nothing here is asked.
//!
//! Its Gaussians are made after Flash3D's, as a model group of their own
//! ([`Stage::SceneSharp`]: some 7 GB): every picture of a round with the
//! one model loaded. They are quiet and optional: a picture without them
//! shows Flash3D's or itself.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::{GpuSharp, SharpGaussians};
use jodel_gpu::{Kept, Resident};
use jodel_tensors::TorchFile;

use super::job::{hash_of, picture_of};
use super::splats::{Maker, Splats, FOV_DEGREES};
use super::{Scenes, TakenApart, Took};
use crate::setup::Unreadable;
use crate::work::stages::{self, Stage};

/// SHARP's weights: Apple's SHARP checkpoint as published.
pub const SHARP_FILE: &str = "sharp.pt";
/// Where it is downloaded from, at a fixed revision.
pub const SHARP_URL: &str = "https://huggingface.co/apple/Sharp/resolve/50753d96c1f7ad0bae4184ddfb6aa98bca975f29/sharp_2572gikvuh.pt";
/// Its length in bytes.
pub const SHARP_BYTES: u64 = 2_809_738_232;
/// Its SHA-256.
pub const SHARP_SHA256: &str = "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d";
/// Its licence, as setup and the README name it.
pub const SHARP_LICENCE: &str = "Apple ML Research Model licence: research use only";

/// The ending of its Gaussians' files, beside each picture.
pub const EXTENSION: &str = "sharp.splats";

/// What makes its Gaussians: when it changes, they are made again.
pub const VERSION: &str = "sharp-2572gikvuh splats-2";

/// The least opacity kept: below it, a Gaussian adds nothing drawn.
const LEAST_OPACITY: f32 = 1.0 / 255.0;

/// SHARP's Gaussians' file of the picture `picture`: beside it.
pub fn sharp_file(picture: &Path) -> PathBuf {
    Maker::Sharp.file(picture)
}

/// Whether SHARP's Gaussians kept for the picture `picture` of `hash` were
/// made as this player makes them ([`VERSION`]), from their file's head.
pub fn sharp_made(picture: &Path, hash: &str) -> std::io::Result<bool> {
    Maker::Sharp.made(picture, hash)
}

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

/// The Gaussians of the picture of `hash` as SHARP made them (`g`), as
/// kept: those opaque enough, in front of the camera, every value a finite
/// number. The camera's principal point is moved to the picture's middle
/// (as [`Splats`] has it) by sliding each centre sideways in proportion to
/// its depth, so that it shows where SHARP's camera shows it (its spread
/// is not sheared with it: off by a pixel's fraction at most). Every one is
/// the surface's: SHARP has no layers.
///
/// Colours: SHARP's are linear light, and it blends them so; here they are
/// kept as sRGB bytes, as Flash3D's are, and the backdrop blends them as
/// they are. Blending in sRGB is not SHARP's own: where Gaussians overlap
/// half seen, edges come out a little darker than SHARP's renderer draws
/// them.
pub fn from_sharp(hash: String, g: &SharpGaussians) -> Splats {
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

/// What makes a scene's SHARP Gaussians (SHARP on the GPU, or a stand-in).
pub trait SharpNets {
    /// The Gaussians of `picture` (its file's `hash`).
    fn sharp(&self, picture: &Rgb, hash: &str) -> Result<Splats, String>;
}

/// SHARP on the GPU, registered for its own stage ([`Stage::SceneSharp`]):
/// set up on the first picture of a turn, let go as the stages plan.
pub struct GpuSharpNet {
    net: Arc<Kept<GpuSharp>>,
    file: PathBuf,
    /// Making them failed (a checkpoint that cannot be read, the stub, too
    /// little memory): none asked again until its file is got again or the
    /// next start.
    failed: Arc<AtomicBool>,
}

impl GpuSharpNet {
    /// SHARP of the weights at `file`, set up on its first picture; not
    /// there yet: told to `unreadable` now (got while the player runs), as
    /// is one that cannot be read or set up.
    pub fn new(file: PathBuf, unreadable: &Unreadable) -> GpuSharpNet {
        let (plan, load) = (file.clone(), file.clone());
        let told = unreadable.clone();
        let net = Arc::new(Kept::new(
            move || GpuSharp::footprint(&TorchFile::open(&plan).ok()?).ok(),
            Box::new(move || {
                let made = TorchFile::open(&load).and_then(|t| GpuSharp::new(&t));
                let net = told.report(SHARP_FILE, made)?;
                let name = net.name();
                Ok((net, name))
            }),
        ));
        let failed = Arc::new(AtomicBool::new(false));
        unreadable.retries(SHARP_FILE, &net);
        let again = Arc::clone(&failed);
        unreadable.when_got(SHARP_FILE, move || again.store(false, Ordering::Relaxed));
        unreadable.present(SHARP_FILE, &file);
        stages::register(Stage::SceneSharp, Arc::clone(&net) as Arc<dyn Resident>);
        GpuSharpNet { net, file, failed }
    }

    /// Whether its Gaussians are made now: its file there, not failed
    /// since it was last got.
    pub fn usable(&self) -> bool {
        !self.failed.load(Ordering::Relaxed) && self.file.is_file()
    }
}

/// Its working buffers let go once it has run; set up first where it is
/// not. Only inside its stage's turn. A failure holds it off until its file
/// is got again (or the next start).
impl SharpNets for GpuSharpNet {
    fn sharp(&self, picture: &Rgb, hash: &str) -> Result<Splats, String> {
        let made = self.net.run(|net| {
            let found = net.gaussians(picture, FOV_DEGREES);
            net.release();
            Ok(from_sharp(hash.to_owned(), &found?))
        });
        if made.is_err() {
            self.failed.store(true, Ordering::Relaxed);
        }
        made
    }
}

/// Whether one of `scenes` has no SHARP Gaussians kept for its picture as
/// it is: each picture's bytes read for its hash, each file only for its
/// head.
pub fn sharp_owed(scenes: &Scenes) -> Result<bool, String> {
    for scene in &scenes.scenes {
        if !matches!(sharp_made(&scene.picture, &hash_of(scene)?), Ok(true)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The SHARP Gaussians of `scenes` not kept, made by `nets` and kept beside
/// each picture, while `still` says they are wanted (asked before each
/// picture: what is kept stays); the song's piece committed after each.
/// The first that cannot be made or kept ends it (why returned: the rest
/// wait for the next round).
pub fn make_sharp(
    scenes: &Scenes,
    nets: &dyn SharpNets,
    still: &dyn Fn() -> bool,
) -> Result<TakenApart, String> {
    let mut took = Vec::new();
    for scene in &scenes.scenes {
        if matches!(sharp_made(&scene.picture, &hash_of(scene)?), Ok(true)) {
            took.push(None);
            continue;
        }
        if !still() {
            return Ok(TakenApart::GivenUp);
        }
        let started = std::time::Instant::now();
        let (hash, picture) = picture_of(scene)?;
        let (w, h) = picture.dimensions();
        let rgb = Rgb::new(w as usize, h as usize, picture.into_raw());
        let made = nets.sharp(&rgb, &hash)?;
        Maker::Sharp.keep(&scene.picture, &made)?;
        commit(scenes);
        took.push(Some(Took {
            splats: started.elapsed(),
            ..Took::default()
        }));
    }
    Ok(TakenApart::All(took))
}

/// The SHARP Gaussians kept of `scenes` committed as their song's piece
/// ([`super::kept::commit_sharp`]); where that waits or fails, said in the
/// trace: nothing reads the piece's manifest to show them.
fn commit(scenes: &Scenes) {
    let Some(folder) = super::kept::song_folder(scenes) else {
        return;
    };
    let pictures: Vec<_> = scenes.scenes.iter().map(|s| s.picture.clone()).collect();
    match super::kept::commit_sharp(&folder, &pictures) {
        Ok(true) => {}
        Ok(false) => crate::trace::note(format_args!(
            "scenes: {}: SHARP's Gaussians kept, not committed: its pictures are not",
            folder.display()
        )),
        Err(e) => crate::trace::note(format_args!(
            "scenes: {}: SHARP's Gaussians not committed: {e}",
            folder.display()
        )),
    }
}

#[cfg(test)]
mod tests;
