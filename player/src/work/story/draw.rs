//! A song's story drawn for the karaoke, from its plan ([`Drawing`]): the
//! image model's two units of work. In: the plan's pictures as the image
//! model is asked them ([`pictures::pictures`]: a portrait of each
//! character, and each scene drawn with the portraits of those in it as
//! its reference pictures; a scene shown again takes the picture of the
//! one it shows). Out: the pictures, and last their description
//! ([`Scenes`]), in the song's folder in the data folder's
//! `scenes/` ([`SceneStore::folder`]), where the story's last step takes
//! them apart. The models they need, opened by whoever runs them (the
//! image model's needs said before: [`memory`]):
//!
//! - [`Drawing::encode`]: the text encoder (Qwen3-4B, as an [`Encoder`])
//!   for the prompt of every picture still to draw;
//! - [`Drawing::draw`]: the transformer and the decoder (FLUX.2 [klein]
//!   4B, as a [`Painter`]) for every picture still to draw, the portraits
//!   first, each kept as it lands and its prompt let go, each picture begun
//!   ([`Story::Drawing`]) and each scene told to the preparation view
//!   ([`Story::Scene`], and each portrait: [`Story::Portrait`]; [`SCENE_WIDTH`] across), given up as soon as the
//!   song is no longer wanted; then [`Drawing::keep`] describes them.
//!
//! The same plan always draws the same pictures: each picture's seed is
//! the song's and the picture's ([`seed`]). A picture is kept in a file
//! named by what made it ([`VERSION`], its seed, its size, the files of
//! its reference pictures and its prompt), so an unchanged plan draws
//! nothing again, and a plan made again draws again what it changed; the
//! description is named by what it holds ([`Drawing::drawn`]).
//!
//! A prompt's embeddings take about 16 MB (512 tokens of 7680 floats,
//! [`PROMPT_BYTES`]): between its two turns a song holds that much for each
//! picture still to draw (some 400 MB for a song of 25 pictures), each let
//! go once its picture is drawn.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use image::{imageops, DynamicImage, ImageFormat, RgbImage};
use jodel_gpu::image::{Drawer, Embeds, Picture, Reference, TextEncoder};
use jodel_gpu::Footprint;

use crate::core::prep::{Picture as Begun, Story, SCENE_WIDTH};
use crate::core::story::pictures::{self, Ask, Pictures, MOST_REFERENCES};
use crate::core::story::Plan;
use crate::store::{cache, mover};
use crate::work::picture::codec::png;
use crate::work::scenes::{Scene, SceneStore, Scenes};
use crate::work::song_name;

/// What draws the pictures, as their files' names say it: the models
/// (FLUX.2 [klein] 4B in BFL's FP8 release, four steps; Qwen3-4B in
/// Qwen's) and how they are asked ([`pictures`]). Another raises it, and
/// every picture is drawn again.
pub const VERSION: u32 = 1;

/// The bytes a picture's prompt takes encoded (the text encoder's: 512
/// tokens of 7680 floats).
pub const PROMPT_BYTES: usize = jodel_gpu::image::Embeds::BYTES;

/// A reference picture's side: a portrait's head ([`head`]) made this
/// size, as the scenes take a character in (the bake-off's).
pub const REFERENCE: usize = 512;

/// A portrait's head, as the bake-off cropped it: a square in the middle
/// across, its side this share of the portrait's, ...
const HEAD_SIDE: f64 = 0.625;
/// ... this share of the portrait's side from its top.
const HEAD_TOP: f64 = 0.0625;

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
    fn encode(&mut self, prompt: &str) -> Result<Embeds, String> {
        TextEncoder::encode(self, prompt)
    }
}

/// An image model: a picture of a size from a prompt's embeddings, a seed
/// and its reference pictures.
pub trait Painter {
    /// The picture.
    fn paint(
        &mut self,
        embeds: &Embeds,
        seed: u64,
        size: (usize, usize),
        refs: &[Reference],
    ) -> Result<Picture, String>;
}

impl Painter for Drawer {
    fn paint(
        &mut self,
        embeds: &Embeds,
        seed: u64,
        size: (usize, usize),
        refs: &[Reference],
    ) -> Result<Picture, String> {
        Drawer::paint(self, embeds, seed, size, refs)
    }
}

/// What the image model needs on the GPU (nothing read): its weights,
/// and the working buffers of its largest picture, a portrait or a scene
/// with the most reference pictures.
pub fn memory() -> Footprint {
    let refs = [(REFERENCE, REFERENCE); MOST_REFERENCES];
    let (portrait, scene) = (pictures::PORTRAIT, pictures::SCENE);
    let portrait = Drawer::planned(portrait.0, portrait.1, &[]);
    let scene = Drawer::planned(scene.0, scene.1, &refs);
    Footprint {
        resident: portrait.resident.max(scene.resident),
        working: portrait.working.max(scene.working),
    }
}

/// What a picture is of: a character's portrait or a scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A portrait.
    Portrait,
    /// A scene.
    Scene,
}

impl Kind {
    /// Its name, as its pictures' files are named.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Portrait => "portrait",
            Kind::Scene => "scene",
        }
    }
}

/// A picture of a drawing: of what, and which among its kind.
type Which = (Kind, usize);

/// The seed of the `index`th picture of `kind` of the song of `song_key`
/// ([`crate::work::scenes::song_key`]).
pub fn seed(song_key: &str, kind: Kind, index: usize) -> u64 {
    jodel_dsp::fnv1a(format!("{song_key} {} {index}", kind.name()).as_bytes())
}

/// A picture of a drawing: what the image model is asked, its seed, and
/// its file in the song's folder.
struct Planned {
    ask: Ask,
    seed: u64,
    file: PathBuf,
}

/// The prompts' embeddings of a drawing's pictures still to draw
/// ([`Drawing::encode`]), in the order they are drawn, each let go once
/// its picture is.
pub struct Encoded(VecDeque<(Which, Embeds)>);

impl Encoded {
    /// The bytes they hold.
    pub fn bytes(&self) -> usize {
        (self.0.iter())
            .map(|(_, e)| std::mem::size_of_val(e.values.as_slice()))
            .sum()
    }
}

/// A song's story to draw: the song's file, its plan, its folder, its
/// pictures, each named by what makes it, and the picture each scene
/// shows.
pub struct Drawing {
    path: PathBuf,
    plan: Plan,
    folder: PathBuf,
    portraits: Vec<Planned>,
    scenes: Vec<Planned>,
    shown: Vec<usize>,
}

impl Drawing {
    /// The drawing of `plan`, of the song at `path`, kept in `store`
    /// (looks at the song's file for its key: not for the window's
    /// thread).
    pub fn new(path: PathBuf, plan: Plan, store: &SceneStore) -> Drawing {
        let key = crate::work::scenes::song_key(&path);
        let folder = store.folder(&key);
        let Pictures {
            portraits,
            scenes,
            shown,
        } = pictures::pictures(&plan);
        let planned = |kind: Kind, asks: Vec<Ask>, portraits: &[Planned]| -> Vec<Planned> {
            (asks.into_iter().enumerate())
                .map(|(index, ask)| {
                    let seed = seed(&key, kind, index);
                    let refs: Vec<String> = (ask.refs.iter())
                        .map(|&k| file_name(&portraits[k].file).into_owned())
                        .collect();
                    let (w, h) = ask.size;
                    let made = format!(
                        "{VERSION}\n{seed}\n{w}x{h}\n{}\n{}",
                        refs.join(" "),
                        ask.prompt
                    );
                    let name = format!("{}-{index:02}-{}.png", kind.name(), cache::name(&made));
                    Planned {
                        file: folder.join(name),
                        ask,
                        seed,
                    }
                })
                .collect()
        };
        let portraits = planned(Kind::Portrait, portraits, &[]);
        let scenes = planned(Kind::Scene, scenes, &portraits);
        Drawing {
            path,
            plan,
            folder,
            portraits,
            scenes,
            shown,
        }
    }

    /// The song's file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The picture `which`.
    fn planned(&self, (kind, index): Which) -> &Planned {
        match kind {
            Kind::Portrait => &self.portraits[index],
            Kind::Scene => &self.scenes[index],
        }
    }

    /// Its pictures, in the order they are drawn: the portraits, then the
    /// scenes.
    fn all(&self) -> impl Iterator<Item = (Which, &Planned)> {
        let portraits = (self.portraits.iter().enumerate()).map(|(k, p)| ((Kind::Portrait, k), p));
        let scenes = (self.scenes.iter().enumerate()).map(|(k, p)| ((Kind::Scene, k), p));
        portraits.chain(scenes)
    }

    /// Each scene of the plan with the picture it shows.
    fn shown(&self) -> impl Iterator<Item = (&crate::core::story::Scene, &Planned)> {
        (self.plan.scenes.iter().zip(&self.shown)).map(|(s, &k)| (s, &self.scenes[k]))
    }

    /// Its scenes as they are kept once drawn: each scene's span and
    /// picture, and what made them ([`Drawing::made`]).
    fn described(&self) -> Scenes {
        Scenes {
            made: self.made(),
            scenes: (self.shown())
                .map(|(s, p)| Scene {
                    start: s.from,
                    end: s.to,
                    picture: p.file.clone(),
                })
                .collect(),
        }
    }

    /// What its description is named by: a hash of what it holds (each
    /// scene's span and picture), as the plan has them.
    fn made(&self) -> String {
        let mut holds = format!("{VERSION}\n");
        for (s, p) in self.shown() {
            holds += &format!("{} {} {}\n", s.from, s.to, file_name(&p.file));
        }
        cache::name(&holds)
    }

    /// Its pictures not in its folder, in the order they are drawn.
    fn missing(&self) -> Vec<Which> {
        (self.all())
            .filter(|(_, p)| !mover::locate(&p.file).is_file())
            .map(|(which, _)| which)
            .collect()
    }

    /// Whether any of its pictures is drawn (in its folder) already.
    pub fn begun(&self) -> bool {
        self.missing().len() < self.all().count()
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
        for which in self.missing() {
            encoded.push_back((which, encoder.encode(&self.planned(which).ask.prompt)?));
        }
        Ok(Encoded(encoded))
    }

    /// The image model's unit of work: each picture of `encoded` painted
    /// by `painter` with its seed and its reference pictures (the
    /// portraits' heads, painted now or read from the folder), kept in the
    /// folder as it lands and its prompt let go, each picture begun and
    /// each scene told to `tell`; given up ([`Drawn::GivenUp`]) before a
    /// picture once `still` says the song is no longer wanted.
    pub fn draw(
        &self,
        encoded: &mut Encoded,
        painter: &mut dyn Painter,
        still: &dyn Fn() -> bool,
        tell: &mut dyn FnMut(Story),
    ) -> Result<Drawn, String> {
        let mut heads: Vec<Option<Reference>> = vec![None; self.portraits.len()];
        while let Some(&(which, ref embeds)) = encoded.0.front() {
            if !still() {
                return Ok(Drawn::GivenUp);
            }
            let started = Instant::now();
            let p = self.planned(which);
            let (kind, index) = which;
            tell(Story::Drawing(match kind {
                Kind::Portrait => Begun::Portrait(index + 1, self.portraits.len()),
                Kind::Scene => Begun::Scene(index + 1, self.scenes.len()),
            }));
            let mut refs = Vec::new();
            for &k in &p.ask.refs {
                let head = match &heads[k] {
                    Some(head) => head.clone(),
                    None => head_of(&read(&self.portraits[k].file)?),
                };
                heads[k] = Some(head.clone());
                refs.push(head);
            }
            let painting = Instant::now();
            let painted = painter.paint(embeds, p.seed, p.ask.size, &refs)?;
            let painting = painting.elapsed();
            encoded.0.pop_front();
            let (w, h) = (painted.width as u32, painted.height as u32);
            let image = RgbImage::from_raw(w, h, painted.rgb)
                .ok_or_else(|| format!("a picture of {w} × {h} without its pixels"))?;
            let file = mover::current(&p.file);
            durable::write_atomic(&file, &png(|c| image.write_to(c, ImageFormat::Png)))
                .map_err(|e| format!("{}: {e}", file.display()))?;
            crate::trace::note(format_args!(
                "story: {}: {} {index} drawn in {:.1} s ({:.1} s painted)",
                song_name(&self.path),
                kind.name(),
                started.elapsed().as_secs_f64(),
                painting.as_secs_f64()
            ));
            match kind {
                Kind::Portrait => {
                    heads[index] = Some(head_of(&image));
                    tell(Story::Portrait {
                        index,
                        of: self.portraits.len(),
                        picture: Arc::new(told(&image)),
                    });
                }
                Kind::Scene => tell(Story::Scene {
                    index,
                    of: self.scenes.len(),
                    picture: Arc::new(told(&image)),
                }),
            }
        }
        Ok(Drawn::All)
    }

    /// The drawing step's last write: its scenes described in its folder
    /// (every picture in it before), then the pictures no longer its own
    /// let go.
    pub fn keep(&self) -> Result<(), String> {
        self.described().write(&self.folder)?;
        let folder = mover::current(&self.folder);
        let own: Vec<_> = self.all().map(|(_, p)| file_name(&p.file)).collect();
        let stale = (std::fs::read_dir(&folder).into_iter().flatten().flatten())
            .map(|e| e.path())
            .filter(|f| f.extension().is_some_and(|x| x == "png") && !own.contains(&file_name(f)));
        for file in stale {
            let _ = std::fs::remove_file(file);
        }
        let _ = durable::sync_dir(&folder);
        Ok(())
    }
}

/// A scene's or portrait's `picture` as it is told: the whole of it, made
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

/// The picture in `file`.
fn read(file: &Path) -> Result<RgbImage, String> {
    let bytes = mover::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
    decoded_or_dropped(file, &bytes)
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

/// Where the head is in a portrait of side `side`: its left, its top and
/// its side, in pixels.
fn head(side: u32) -> (u32, u32, u32) {
    let head = (f64::from(side) * HEAD_SIDE).round() as u32;
    let top = (f64::from(side) * HEAD_TOP).round() as u32;
    ((side - head) / 2, top, head)
}

/// A portrait's head as a reference picture ([`head`], made [`REFERENCE`]
/// square).
fn head_of(portrait: &RgbImage) -> Reference {
    let (x, y, side) = head(portrait.width().min(portrait.height()));
    let crop = imageops::crop_imm(portrait, x, y, side, side).to_image();
    let side = REFERENCE as u32;
    let made = imageops::resize(&crop, side, side, imageops::FilterType::Lanczos3);
    Reference {
        width: REFERENCE,
        height: REFERENCE,
        rgb: made.into_raw(),
    }
}

#[cfg(test)]
mod tests {
    /// The plan kept while Gemma chose the shaders draws the very pictures
    /// it drew then: for a song at the same place, the same folder and the
    /// same files, as main (430a501) named them, so none is drawn again.
    #[test]
    fn a_plan_kept_with_its_shaders_draws_the_pictures_it_drew() {
        use super::super::tests::{ASKED_WITH_SHADERS, PLANNED_WITH_SHADERS};
        use super::super::{from_text, Kept};
        let Some(Kept::Plan { plan, .. }) = from_text(PLANNED_WITH_SHADERS, ASKED_WITH_SHADERS)
        else {
            panic!("the plan stands");
        };
        let dir = jodel_testkit::TempDir::new("drawn-with-shaders");
        let store = super::SceneStore::new(dir.join("scenes"), dir.join("scene-parts"));
        let song = std::path::PathBuf::from("fixture/a song.flac");
        let drawing = super::Drawing::new(song, *plan, &store);
        assert!(drawing.folder.ends_with("be9c5bcb55e6e359"));
        let mut names: Vec<String> = (drawing.all())
            .map(|(_, p)| super::file_name(&p.file).into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "portrait-00-f0f635d3923b1974.png",
                "portrait-01-171f299c1f0f035d.png",
                "portrait-02-d655c65e578cd09a.png",
                "scene-00-808ac92ae3373bf0.png",
                "scene-01-08f68bf8725b54f9.png",
                "scene-02-2d5a66b219fac8c8.png",
                "scene-03-18bcaebfc8eb9d6c.png",
                "scene-04-05813a0d931944a9.png",
            ]
        );
    }

    /// A portrait's head is the bake-off's crop of it.
    #[test]
    fn a_portrait_s_head_is_its_upper_middle() {
        let side = crate::core::story::pictures::PORTRAIT.0 as u32;
        assert_eq!(super::head(side), (192, 64, 640));
    }

    /// The longest scene prompt there can be (the wordiest style and
    /// keywords, or the wordiest cover's look; three characters seen with
    /// long looks, a prompt of the most words) fits the text encoder's
    /// tokens, its wishes at the end
    /// (one picture, no text) not cut off: counted as English takes them
    /// at the most (four tokens for three words, a token for every mark,
    /// some 20 for the chat template around it).
    #[test]
    fn the_longest_scene_prompt_fits_the_text_encoder() {
        use crate::core::story::rules::{KEYWORDS, PROMPT_WORDS};
        use crate::core::story::{cover, pictures, Character, Rendering, Scene, Shot, Style};
        let mut plan = crate::core::story::tests::planned(crate::core::story::tests::GOOD);
        plan.rendering = Rendering::Style {
            style: *(Style::ALL.iter())
                .max_by_key(|s| s.words().len())
                .expect("styles"),
            keywords: vec!["muted earthy film grain texture"; KEYWORDS.most].join(", "),
        };
        let looks = "woman in her late twenties, slender build, long dark wavy hair, pale skin, \
                     grey eyes, worn dark leather jacket over a striped shirt, faded blue jeans, \
                     scuffed brown boots, a silver ring, a red scarf";
        plan.characters = ["ada", "bo", "cy"]
            .iter()
            .map(|n| Character {
                name: (*n).to_owned(),
                looks: looks.to_owned(),
            })
            .collect();
        let words = "carrying a heavy suitcase across the wet square at dusk, passers-by \
                     hurrying past under umbrellas, a tram turning in the background";
        let words: Vec<&str> = words
            .split(' ')
            .cycle()
            .take(PROMPT_WORDS.most - 3)
            .collect();
        let prompt = words.join(" ");
        plan.scenes.push(Scene {
            same_as: None,
            shot: Shot::Wide,
            characters: vec!["ada".into(), "bo".into(), "cy".into()],
            prompt: format!("ada bo cy {prompt}"),
            ..plan.scenes[0].clone()
        });
        let fits = |plan: &crate::core::story::Plan| {
            let asks = pictures::pictures(plan);
            let longest = asks.scenes.last().expect("the scene").clone();
            assert_eq!(longest.refs.len(), 3);
            assert!(longest.prompt.ends_with(pictures::NO_FRAME));
            let tokens = pictures::tokens(&longest.prompt);
            assert!(
                tokens <= jodel_gpu::image::TOKENS,
                "{tokens} tokens: {}",
                longest.prompt
            );
        };
        fits(&plan);
        // The wordiest cover's look: its medium line and traits at their
        // most words, its palette's colours of two words each.
        let words = |n: usize| vec!["dense"; n].join(" ");
        let paint = || cover::Paint {
            name: "lemon yellow".into(),
            rgb: crate::core::story::Rgb([1, 2, 3]),
        };
        plan.rendering = Rendering::Cover(cover::CoverLook::Artwork {
            density: words(cover::LEAD_WORDS),
            patterns: words(cover::LEAD_WORDS),
            medium: words(cover::MEDIUM_WORDS),
            traits: vec![words(cover::TRAIT_WORDS); cover::MOST_TRAITS],
            palette: vec![paint(); cover::MOST_PAINTS],
        });
        fits(&plan);
    }
}
