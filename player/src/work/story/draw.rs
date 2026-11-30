//! A song's story drawn for the karaoke, from its plan ([`Drawing`]): the
//! image model's two units of work. In: the plan's scenes, each picture's
//! prompt its own in the house style ([`crate::core::story::picture`]),
//! each scene's span the song's as it is now ([`crate::core::story::spans`]).
//! Out: the pictures, and last their description ([`Scenes`]), in the
//! song's folder (`scenes/`),
//! where the story's last step takes them apart. The models they need,
//! opened by whoever runs them (the image model's needs said before:
//! [`memory`]):
//!
//! - [`Drawing::encode`]: the text encoder (Qwen3-4B, as an [`Encoder`])
//!   for the prompt of every picture still to draw;
//! - [`Drawing::draw`]: the transformer and the decoder (FLUX.2 [klein]
//!   4B with the house style's LoRA, as a [`Painter`]) for every picture
//!   still to draw, each kept as it lands and its prompt let go, each
//!   picture begun ([`Story::Drawing`]) and each scene told to the
//!   preparation view ([`Story::Scene`], [`SCENE_WIDTH`] across), given up
//!   as soon as the song is no longer wanted; then [`Drawing::keep`]
//!   describes them.
//!
//! The same plan always draws the same pictures: each picture's seed is
//! the song's and the scene's ([`seed`]). A picture is kept in a file
//! named by what made it ([`VERSION`], its seed, its size and its prompt),
//! so an unchanged plan draws nothing again, and a plan made again draws
//! again what it changed; the description is named by what it holds
//! ([`Drawing::drawn`]).
//!
//! A prompt's embeddings take about 16 MB (512 tokens of 7680 floats,
//! [`PROMPT_BYTES`]): between its two turns a song holds that much for each
//! picture still to draw, each let go once its picture is drawn.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use image::{imageops, DynamicImage, ImageFormat, RgbImage};
use jodel_gpu::image::{Drawer, Embeds, Picture, TextEncoder};
use jodel_gpu::Footprint;

use crate::core::prep::{Story, SCENE_WIDTH};
use crate::core::story::{self, Plan, Song, SCENE};
use crate::store::{cache, mover};
use crate::work::picture::codec::png;
use crate::work::scenes::{Scene, Scenes};
use crate::work::song_name;

/// What draws the pictures, as their files' names say it: the models
/// (FLUX.2 [klein] 4B in BFL's FP8 release, four steps, in the house
/// style of `felt-flux2-klein-4b.safetensors`; Qwen3-4B in Qwen's) and how
/// they are asked. Another raises it, and every picture is drawn again: 2
/// since the house style, 3 since a picture's prompt is Gemma's alone.
pub const VERSION: u32 = 3;

/// The bytes a picture's prompt takes encoded (the text encoder's: 512
/// tokens of 7680 floats).
pub const PROMPT_BYTES: usize = jodel_gpu::image::Embeds::BYTES;

/// How a drawing's turn ended ([`Drawing::draw`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// Every picture drawn.
    All,
    /// Given up: the song is no longer wanted (what is drawn is kept).
    GivenUp,
}

/// A text encoder: a prompt's embeddings for the image model.
pub trait Encoder {
    /// `prompt`'s embeddings.
    fn encode(&mut self, prompt: &str) -> Result<Embeds, String>;
}

impl Encoder for TextEncoder {
    /// `prompt`'s embeddings; one that reaches the text encoder's tokens
    /// (its end cut off there, [`jodel_gpu::image::TOKENS`]) said in the
    /// trace.
    fn encode(&mut self, prompt: &str) -> Result<Embeds, String> {
        let (embeds, real) = TextEncoder::encode(self, prompt)?;
        if real >= jodel_gpu::image::TOKENS {
            crate::trace::note(format_args!(
                "story: a prompt of {real} tokens or more, its end cut off: {prompt}"
            ));
        }
        Ok(embeds)
    }
}

/// An image model: a picture of a size from a prompt's embeddings and a
/// seed.
pub trait Painter {
    /// The picture.
    fn paint(
        &mut self,
        embeds: &Embeds,
        seed: u64,
        size: (usize, usize),
    ) -> Result<Picture, String>;
}

impl Painter for Drawer {
    fn paint(
        &mut self,
        embeds: &Embeds,
        seed: u64,
        size: (usize, usize),
    ) -> Result<Picture, String> {
        Drawer::paint(self, embeds, seed, size)
    }
}

/// What the image model needs on the GPU (nothing read): its weights,
/// and the working buffers of a scene's picture in its [`room`].
pub fn memory() -> Footprint {
    Drawer::planned(SCENE.0, SCENE.1, room())
}

/// The room the image model makes its pictures in ([`Drawer::within`]):
/// what the story's models may hold on the card
/// ([`super::models_room`]), decided on the first ask and kept, so that
/// what it says it needs ([`memory`]) and what it plans stay the same. On
/// a card whose room does not hold a picture's whole plan (8 GB) it makes
/// them in its least memory, the same pictures.
pub fn room() -> Option<u64> {
    static ROOM: OnceLock<Option<u64>> = OnceLock::new();
    *ROOM.get_or_init(|| {
        let room = super::models_room();
        let planned = Drawer::planned(SCENE.0, SCENE.1, room);
        crate::trace::note(format_args!(
            "story: the drawer in a room of {} MB plans {} MB",
            room.map_or(0, |r| r >> 20),
            planned.total() >> 20
        ));
        room
    })
}

/// The seed of the `index`th scene's picture of the song of `song_key`
/// ([`crate::work::scenes::seed_key`]).
pub fn seed(song_key: &str, index: usize) -> u64 {
    jodel_dsp::fnv1a(format!("{song_key} scene {index}").as_bytes())
}

/// A scene's picture: what the image model is asked, its seed, and its
/// file in the song's folder.
struct Planned {
    prompt: String,
    seed: u64,
    file: PathBuf,
}

/// The prompts' embeddings of a drawing's pictures still to draw
/// ([`Drawing::encode`]), each with its scene, in the order they are
/// drawn, each let go once its picture is.
pub struct Encoded(VecDeque<(usize, Embeds)>);

impl Encoded {
    /// The bytes they hold.
    pub fn bytes(&self) -> usize {
        (self.0.iter())
            .map(|(_, e)| std::mem::size_of_val(e.values.as_slice()))
            .sum()
    }
}

/// A song's story to draw: the song's file, its scenes' spans in it, its
/// folder, and its scenes' pictures, each named by what makes it.
pub struct Drawing {
    path: PathBuf,
    spans: Vec<(f64, f64)>,
    folder: PathBuf,
    pictures: Vec<Planned>,
}

impl Drawing {
    /// The drawing of `plan`, of `song` (the file at `path`, its scenes'
    /// spans from its lines as they are now), kept in its folder `folder`.
    pub fn new(path: PathBuf, song: &Song, plan: &Plan, folder: &Path) -> Drawing {
        let key = crate::work::scenes::seed_key(folder);
        let folder = folder.join(crate::store::song::SCENES);
        let pictures = (plan.scenes.iter().enumerate())
            .map(|(index, scene)| {
                let seed = seed(&key, index);
                let prompt = story::picture(&scene.prompt);
                let (w, h) = SCENE;
                let made = format!("{VERSION}\n{seed}\n{w}x{h}\n{prompt}");
                let name = format!("scene-{index:02}-{}.png", cache::name(&made));
                Planned {
                    file: folder.join(name),
                    prompt,
                    seed,
                }
            })
            .collect();
        Drawing {
            path,
            spans: story::spans(song, plan),
            folder,
            pictures,
        }
    }

    /// The song's file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Its scenes as kept in its folder once drawn.
    pub fn scenes(&self) -> Result<Scenes, String> {
        Scenes::read(&self.folder).ok_or_else(|| "its scenes are not described".to_owned())
    }

    /// Its scenes as they are kept once drawn: each scene's span and
    /// picture, and what made them ([`Drawing::made`]).
    fn described(&self) -> Scenes {
        Scenes {
            made: self.made(),
            scenes: (self.spans.iter().zip(&self.pictures))
                .map(|(&(start, end), p)| Scene {
                    start,
                    end,
                    picture: p.file.clone(),
                })
                .collect(),
        }
    }

    /// What its description is named by: a hash of what it holds (each
    /// scene's span and picture), as the plan has them.
    fn made(&self) -> String {
        let mut holds = format!("{VERSION}\n");
        for ((from, to), p) in self.spans.iter().zip(&self.pictures) {
            holds += &format!("{from} {to} {}\n", file_name(&p.file));
        }
        cache::name(&holds)
    }

    /// Its scenes whose pictures are not in its folder, in order.
    fn missing(&self) -> Vec<usize> {
        (self.pictures.iter().enumerate())
            .filter(|(_, p)| !mover::locate(&p.file).is_file())
            .map(|(k, _)| k)
            .collect()
    }

    /// How many of its pictures are still to draw (not in its folder): the
    /// prompts to encode, [`PROMPT_BYTES`] each.
    pub fn to_encode(&self) -> usize {
        self.missing().len()
    }

    /// Whether it is drawn: every picture in its folder, and described
    /// there by what made the description as this plan has it.
    pub fn drawn(&self) -> bool {
        self.to_encode() == 0 && Scenes::read(&self.folder).is_some_and(|s| s.made == self.made())
    }

    /// The text encoder's unit of work: the prompt of each picture still
    /// to draw, encoded by `encoder`, in order.
    pub fn encode(&self, encoder: &mut dyn Encoder) -> Result<Encoded, String> {
        let mut encoded = VecDeque::new();
        for k in self.missing() {
            encoded.push_back((k, encoder.encode(&self.pictures[k].prompt)?));
        }
        Ok(Encoded(encoded))
    }

    /// The image model's unit of work: each picture of `encoded` painted
    /// by `painter` with its seed, kept in the folder as it lands and its
    /// prompt let go, each picture begun and each scene told to `tell`;
    /// given up ([`Drawn::GivenUp`]) before a picture once `still` says the
    /// song is no longer wanted.
    pub fn draw(
        &self,
        encoded: &mut Encoded,
        painter: &mut dyn Painter,
        still: &dyn Fn() -> bool,
        tell: &mut dyn FnMut(Story),
    ) -> Result<Drawn, String> {
        let of = self.pictures.len();
        while let Some(&(index, ref embeds)) = encoded.0.front() {
            if !still() {
                return Ok(Drawn::GivenUp);
            }
            let started = Instant::now();
            let p = &self.pictures[index];
            tell(Story::Drawing(index + 1, of));
            let painted = painter.paint(embeds, p.seed, SCENE)?;
            let painting = started.elapsed();
            encoded.0.pop_front();
            let (w, h) = (painted.width as u32, painted.height as u32);
            let image = RgbImage::from_raw(w, h, painted.rgb)
                .ok_or_else(|| format!("a picture of {w} × {h} without its pixels"))?;
            let file = mover::current(&p.file);
            durable::write_atomic(&file, &png(|c| image.write_to(c, ImageFormat::Png)))
                .map_err(|e| format!("{}: {e}", file.display()))?;
            crate::trace::note(format_args!(
                "story: {}: scene {index} drawn in {:.1} s ({:.1} s painted)",
                song_name(&self.path),
                started.elapsed().as_secs_f64(),
                painting.as_secs_f64()
            ));
            tell(Story::Scene {
                index,
                of,
                picture: Arc::new(told(&image)),
            });
        }
        Ok(Drawn::All)
    }

    /// The drawing step's last write: its scenes described in its folder
    /// (every picture in it before), then the pictures no longer its own
    /// let go, and their parts with them.
    pub fn keep(&self) -> Result<(), String> {
        self.described().write(&self.folder)?;
        let folder = mover::current(&self.folder);
        let own: Vec<_> = self.pictures.iter().map(|p| file_name(&p.file)).collect();
        let stale = (std::fs::read_dir(&folder).into_iter().flatten().flatten())
            .map(|e| e.path())
            .filter(|f| f.extension().is_some_and(|x| x == "png") && !own.contains(&file_name(f)));
        for file in stale {
            let _ = std::fs::remove_file(file.with_extension("parts"));
            let _ = std::fs::remove_file(file);
        }
        let _ = durable::sync_dir(&folder);
        Ok(())
    }
}

/// A scene's `picture` as it is told: the whole of it, made
/// [`SCENE_WIDTH`] across, its shape kept (the preparation view fits each
/// tile to it).
fn told(picture: &RgbImage) -> image::RgbaImage {
    let (w, h) = picture.dimensions();
    let height = (u64::from(SCENE_WIDTH) * u64::from(h) / u64::from(w.max(1))).max(1) as u32;
    let small = imageops::resize(picture, SCENE_WIDTH, height, imageops::FilterType::Triangle);
    DynamicImage::ImageRgb8(small).to_rgba8()
}

/// A file's name, as the pictures are named and listed by.
fn file_name(file: &Path) -> std::borrow::Cow<'_, str> {
    file.file_name().unwrap_or_default().to_string_lossy()
}

/// The pixels of the picture `file` holds as `bytes`; a picture that is
/// not one (cut off, or damaged: the drawing step writes each whole) is
/// removed, so that the next round draws it again, alone.
pub fn decoded_or_dropped(file: &Path, bytes: &[u8]) -> Result<RgbImage, String> {
    image::load_from_memory(bytes)
        .map(|image| image.to_rgb8())
        .map_err(|e| {
            let _ = mover::remove(file);
            format!("{}: {e} (removed, to be drawn again)", file.display())
        })
}
