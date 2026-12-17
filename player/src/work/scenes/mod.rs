//! A song's story scenes, karaoke's backdrop in the game
//! (`crate::gui::backdrop::scenes`).
//!
//! The story's drawing step leaves a song's scenes in its folder
//! ([`SceneStore::folder`]): a picture a scene and
//! their description ([`Scenes`], [`FILE`]),
//! `crate::work::story::draw`'s. The story's last step in the song's
//! preparation takes each picture apart once ([`take_apart`], on the GPU
//! by [`GpuNets`], `derive.rs`: its depth as nearness, smoothed, its heads
//! held flat by the faces found ([`FaceNet`], on the processor)) and keeps
//! it beside the picture, with the picture's bytes' hash ([`SceneStore`],
//! made again where what made it is not [`VERSION`] nor one it reads as
//! its own, [`READS`]). As the song plays, its scenes'
//! texels are made ready for the GPU from what is kept ([`Ready`], on a
//! thread of their own: [`PlayingStory`]), so a scene showing costs the
//! window no more than sending them over.

pub mod camera;
pub mod cloud;
pub mod clouds;
mod derive;
mod describe;
mod faces;
mod job;
pub mod kept;
mod layers;
pub mod limits;
mod models;
mod playing;
pub mod splats;
mod store;
pub mod tighter;

use image::RgbImage;

use self::clouds::Clouds;
use self::splats::Maker;

pub use describe::{Scene, Scenes, FILE};
pub(crate) use faces::WEIGHTS as FACES_WEIGHTS;
pub use faces::{Face, FaceNet};
pub use job::{
    check_3d_owed, check_owed, fixed_preview, gaussians_told, owed, prepare, take_apart,
    taken_apart, OnSplatted, SceneNets, ScenesOwed, Splatted, TakenApart, Took,
};
pub use kept::{commit_preview, load_preview, load_splat_preview, preview_standing};
pub use models::{GpuNets, SceneModels, DEPTH_BYTES, DEPTH_FILE, DEPTH_SHA256, DEPTH_URL};

pub use derive::{derive, half, Derived, Head};
pub use playing::PlayingStory;
pub use store::{
    decode_preview_png, encode_preview_png, from_bytes, parts_file, parts_kept, parts_made,
    parts_picture_hash, parts_read, seed_key_now, to_bytes, SceneStore, SEEDS,
};

#[cfg(test)]
pub(crate) use job::tests::{drawn, ByRed};

use crate::work::picture::{resize, rgba, Planes, Swatch};

/// What the parts kept are made by: the models and the way the pictures
/// are taken apart. Parts made otherwise are made again, but for those of
/// [`READS`].
pub const VERSION: &str = "da3-small yunet scenes-4";

/// What made parts this player reads as its own: [`VERSION`], and the
/// pictures taken apart into layers before (their nearness made as it is
/// made now; their layers and plate not read).
pub const READS: [&str; 2] = [VERSION, "da3-small ben2-base yunet scenes-3"];

/// A picture's file's hash (of its `bytes`): what its parts are kept by.
pub fn picture_hash(bytes: &[u8]) -> String {
    format!("{:016x}", jodel_dsp::fnv1a(bytes))
}

/// A scene ready for the backdrop: its span in the song, its picture as
/// its texture takes it, its shape (the Story tab shows it as the scene's
/// depth), where its subjects are, its palette.
#[derive(Clone, Debug, PartialEq)]
pub struct Ready {
    /// Its span, in the song's seconds.
    pub span: (f64, f64),
    /// Its picture's size.
    pub size: (u32, u32),
    /// The picture, four bytes a pixel.
    pub picture: Vec<u8>,
    /// The shape's size: half the picture's.
    pub shape_size: (u32, u32),
    /// Four bytes a texel: its nearness (its heads held flat, smoothed),
    /// then 0, 0 and 255.
    pub shape: Vec<u8>,
    /// Where its subjects are (the picture's shares), one to
    /// [`SUBJECTS_MOST`], the largest first: the camera's move looks from
    /// one to the next, or arcs about the one.
    pub subjects: Vec<[f32; 2]>,
    /// Its main colours, the largest share first.
    pub palette: Vec<Swatch>,
}

impl Ready {
    /// The scene spanning `span` of `picture`, from its `parts`.
    pub fn new(span: (f64, f64), picture: &RgbImage, parts: &Derived) -> Ready {
        let size = picture.dimensions();
        let (sw, sh) = derive::half(size);
        let near = resize(&Planes::from(&parts.near), sw, sh);
        let shape = (0..sw * sh)
            .flat_map(|i| [derive::byte(near.data[i]), 0, 0, 255])
            .collect();
        Ready {
            span,
            size,
            picture: rgba(picture),
            shape_size: (sw as u32, sh as u32),
            shape,
            subjects: subjects(parts),
            palette: parts.palette.clone(),
        }
    }

    /// The scene spanning `span` of `picture` without its parts: its
    /// nearness flat at the middle, its subject in the middle, no palette.
    /// Only for a camera that never slides the picture (the nearness only
    /// moves it against a slide): the Story tab's viewer's, as the queue's
    /// preview of a scene's Gaussians draws it the moment they are made
    /// (`crate::gui::backdrop::preview`).
    pub fn flat(span: (f64, f64), picture: &RgbImage) -> Ready {
        let size = picture.dimensions();
        let (sw, sh) = derive::half(size);
        Ready {
            span,
            size,
            picture: rgba(picture),
            shape_size: (sw as u32, sh as u32),
            shape: [128, 0, 0, 255].repeat(sw * sh),
            subjects: vec![[0.5, 0.5]],
            palette: Vec::new(),
        }
    }
}

/// The most subjects a scene's camera looks between.
pub const SUBJECTS_MOST: usize = 3;
/// The least a face counts as a subject, a share of the largest's area:
/// faces far behind are left out.
pub const SUBJECT_LEAST: f32 = 0.25;

/// Where a scene's subjects are (the picture's shares), the largest
/// first: the middles of its largest faces (up to [`SUBJECTS_MOST`], none
/// less than [`SUBJECT_LEAST`] of the largest); else the middle of its
/// nearest fifth; else its middle.
pub(crate) fn subjects(parts: &Derived) -> Vec<[f32; 2]> {
    let mut faces: Vec<[f32; 4]> = parts.heads.iter().map(|h| h.face).collect();
    faces.sort_by(|a, b| (b[2] * b[3]).total_cmp(&(a[2] * a[3])));
    if let Some(largest) = faces.first().map(|f| f[2] * f[3]) {
        return (faces.iter())
            .take_while(|f| f[2] * f[3] >= SUBJECT_LEAST * largest)
            .take(SUBJECTS_MOST)
            .map(|&[x, y, w, h]| [x + w / 2.0, y + h / 2.0])
            .collect();
    }
    vec![nearest(parts)]
}

/// The middle of a scene's nearest fifth (the picture's shares); else its
/// middle.
fn nearest(parts: &Derived) -> [f32; 2] {
    let near = &parts.near;
    let mut sorted = near.near.clone();
    sorted.sort_unstable();
    let fifth = sorted[sorted.len() * 4 / 5].max(1);
    let (w, h) = (near.width as usize, near.height as usize);
    let (mut sx, mut sy, mut sum) = (0.0f64, 0.0f64, 0.0f64);
    for i in (0..w * h).filter(|&i| near.near[i] >= fifth) {
        sx += (i % w) as f64 + 0.5;
        sy += (i / w) as f64 + 0.5;
        sum += 1.0;
    }
    if sum > 1e-3 * (w * h) as f64 {
        [(sx / sum / w as f64) as f32, (sy / sum / h as f64) as f32]
    } else {
        [0.5, 0.5]
    }
}
/// A song's scenes ready for the backdrop: which they are (a hash of
/// their pictures' and their spans), each scene, in the song's order, and
/// their Gaussians, read as the backdrop asks for them.
#[derive(Debug, PartialEq)]
pub struct Story {
    /// Which they are: what tells two stories apart.
    pub id: u64,
    /// The scenes.
    pub scenes: Vec<Ready>,
    /// Their Gaussians, each maker's in use ([`Maker::in_use`]; none for a
    /// story made without: [`Story::new`]).
    clouds: Vec<Clouds>,
}

impl Story {
    /// The `scenes`, of pictures of `hashes`.
    pub fn new(hashes: &[String], scenes: Vec<Ready>) -> Story {
        let spans: Vec<String> = (scenes.iter())
            .map(|s| format!("{} {}", s.span.0, s.span.1))
            .collect();
        let which = format!("{} {}", hashes.join(" "), spans.join(" "));
        Story {
            id: jodel_dsp::fnv1a(which.as_bytes()),
            scenes,
            clouds: Vec::new(),
        }
    }

    /// It with its scenes' Gaussians read from `clouds` (in place of
    /// those of the same maker).
    pub fn with_clouds(mut self, clouds: Clouds) -> Story {
        self.clouds.retain(|c| c.maker() != clouds.maker());
        self.clouds.push(clouds);
        self
    }

    /// Its scenes' Gaussians made by `maker` (none: not read for it).
    pub fn clouds(&self, maker: Maker) -> Option<&Clouds> {
        self.clouds.iter().find(|c| c.maker() == maker)
    }
}
