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
pub mod edges;
mod faces;
pub mod finer;
mod job;
pub mod kept;
mod layers;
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
    gaussians_told, owed, prepare, take_apart, taken_apart, OnSplatted, SceneNets, SplatNets,
    Splatted, TakenApart, Took,
};
pub use models::{
    GpuNets, GpuSplats, SceneModels, SplatModels, DEPTH_BYTES, DEPTH_FILE, DEPTH_SHA256, DEPTH_URL,
    FLASH3D_BYTES, FLASH3D_FILE, FLASH3D_SHA256, FLASH3D_URL, UNIDEPTH_BYTES, UNIDEPTH_FILE,
    UNIDEPTH_SHA256, UNIDEPTH_URL,
};

pub use derive::{derive, half, Derived, Head};
pub use playing::PlayingStory;
pub use store::{
    from_bytes, parts_file, parts_kept, parts_read, seed_key_now, to_bytes, SceneStore, SEEDS,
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

/// A scene ready for the backdrop: its span in the song, its picture and
/// shape as their textures take them, where its subject is, its palette.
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
    /// Four bytes a texel: the nearness its parallax goes by (its heads
    /// held flat, smoothed), then 0, 0 and 255.
    pub shape: Vec<u8>,
    /// Where its subject is (the picture's shares): the camera drifts
    /// towards it.
    pub focus: [f32; 2],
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
            focus: focus(parts),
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
            focus: [0.5, 0.5],
            palette: Vec::new(),
        }
    }
}

/// Where a scene's subject is (the picture's shares): the middle of its
/// faces, the larger counting more; else of its nearest fifth; else its
/// middle.
fn focus(parts: &Derived) -> [f32; 2] {
    if !parts.heads.is_empty() {
        let (mut x, mut y, mut sum) = (0.0, 0.0, 0.0);
        for head in &parts.heads {
            let [fx, fy, fw, fh] = head.face;
            let k = fw * fh;
            x += k * (fx + fw / 2.0);
            y += k * (fy + fh / 2.0);
            sum += k;
        }
        return [x / sum, y / sum];
    }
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
