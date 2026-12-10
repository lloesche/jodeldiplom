//! A song's story read whole for the Story tab ([`Inspected`],
//! [`inspect`]): each scene's span, the lyric lines it covers and the
//! words the story model wrote for it (its prompt, and the picture's
//! prompt as the image model was given it: [`crate::core::story::picture`]),
//! its picture, its depth as the scenes' depth model left it in its parts
//! (its nearness; [`Depth::NotYet`] for a scene not taken apart yet), and
//! its Gaussians, each maker's as the backdrop reads them ([`Clouds`]). A
//! story is read as soon as its scenes are drawn: what the later steps
//! make (the depth, the parts, the Gaussians) is shown per scene as it is
//! made, never asked of the whole story. Only read: a picture that cannot
//! be decoded is said, never removed (as the drawing step would).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::RgbaImage;

use crate::core::story::Plan;
use crate::work::scenes::clouds::Clouds;
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{parts_kept, picture_hash, Ready, Scenes, Story};
use crate::work::story::Kept;

/// How wide a scene's picture is made for the tab's strip, pixels.
pub const THUMB_WIDTH: u32 = 192;

/// What the story model wrote for a scene, and when it shows.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneText {
    /// Its span, in the song's seconds.
    pub span: (f64, f64),
    /// The lyric lines it covers, as its plan has them (none: no plan, or
    /// a plan of fewer scenes).
    pub lines: Vec<String>,
    /// Gemma's prompt for its picture (none: as for `lines`).
    pub prompt: Option<String>,
    /// The prompt FLUX.2 klein was given for its picture.
    pub picture_prompt: Option<String>,
}

/// A scene's depth as the Story tab shows it: its nearness where the scene
/// is taken apart, else that it is not yet.
#[derive(Clone, Debug, PartialEq)]
pub enum Depth {
    /// Taken apart: its nearness, grey (white near), at its shape's size.
    Made(Arc<RgbaImage>),
    /// Not taken apart yet (it waits for the scenes' depth model's turn):
    /// its depth and parts are not made, so the backdrop's scene of it is
    /// drawn flat ([`Ready::flat`]); each maker's Gaussians are made only
    /// after the story's scenes are taken apart
    /// ([`crate::work::scenes::camera`]), so they wait too.
    NotYet,
}

impl Depth {
    /// Its nearness (none: not made yet).
    pub fn made(&self) -> Option<&Arc<RgbaImage>> {
        match self {
            Depth::Made(grey) => Some(grey),
            Depth::NotYet => None,
        }
    }
}

/// A song's story read whole: its scenes' words, the scenes as the
/// backdrop draws them ([`Story`]: their pictures and depth, made ready for
/// the GPU; flat where a scene is not taken apart yet), their pictures,
/// thumbnails and depth as images, and their Gaussians read as asked for.
pub struct Inspected {
    /// The song's folder.
    pub folder: PathBuf,
    /// Each scene's words.
    pub scenes: Vec<SceneText>,
    /// The scenes as the backdrop draws them.
    pub story: Arc<Story>,
    /// Each scene's picture.
    pub pictures: Vec<Arc<RgbaImage>>,
    /// Each scene's picture, [`THUMB_WIDTH`] across.
    pub thumbs: Vec<Arc<RgbaImage>>,
    /// Each scene's depth, or that it is not made yet.
    pub depths: Vec<Depth>,
    /// The Gaussians, each maker's.
    clouds: Vec<(Maker, Clouds)>,
}

impl std::fmt::Debug for Inspected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inspected")
            .field("folder", &self.folder)
            .field("scenes", &self.scenes.len())
            .finish_non_exhaustive()
    }
}

impl Inspected {
    /// The Gaussians `maker` made.
    pub fn clouds(&self, maker: Maker) -> Option<&Clouds> {
        (self.clouds.iter())
            .find(|(k, _)| *k == maker)
            .map(|(_, c)| c)
    }

    /// Every set of Gaussians it reads, to let go of all but one.
    pub fn all_clouds(&self) -> impl Iterator<Item = &Clouds> {
        self.clouds.iter().map(|(_, c)| c)
    }
}

/// The story of the song whose folder is `folder`, read whole; why not
/// where its scenes are not drawn, or cannot be read now. A scene not taken
/// apart yet is read all the same: its words and picture as they are, its
/// depth [`Depth::NotYet`], its scene for the backdrop flat
/// ([`Ready::flat`]), told apart from the one taken apart by its
/// [`Story::id`] (so the GPU never keeps the flat one once the scene has
/// depth).
pub fn inspect(folder: &Path) -> Result<Inspected, String> {
    let dir = folder.join(crate::store::song::SCENES);
    let scenes = Scenes::read(&dir).ok_or("no scenes drawn for it")?;
    let kept =
        super::kept::read_kept(folder).map_err(|e| format!("its plan could not be read: {e}"))?;
    let (lines, plan) = match kept {
        Some((lines, Kept::Plan(plan))) => (lines, Some(*plan)),
        _ => (Vec::new(), None),
    };
    let (mut ready, mut hashes, mut sources) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pictures, mut thumbs, mut depths) = (Vec::new(), Vec::new(), Vec::new());
    for scene in &scenes.scenes {
        let path = &scene.picture;
        let bytes = std::fs::read(crate::store::mover::locate(path))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let picture = image::load_from_memory(&bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_rgb8();
        let hash = picture_hash(&bytes);
        let span = (scene.start, scene.end);
        let (r, depth, which) = match parts_kept(path, &hash) {
            Some(parts) => {
                let r = Ready::new(span, &picture, &parts);
                let grey = Depth::Made(Arc::new(grey(&r)));
                (r, grey, hash.clone())
            }
            None => (Ready::flat(span, &picture), Depth::NotYet, flat_id(&hash)),
        };
        let rgba = image::DynamicImage::ImageRgb8(picture).into_rgba8();
        let high = (THUMB_WIDTH * rgba.height() / rgba.width().max(1)).max(1);
        thumbs.push(Arc::new(image::imageops::thumbnail(
            &rgba,
            THUMB_WIDTH,
            high,
        )));
        pictures.push(Arc::new(rgba));
        depths.push(depth);
        ready.push(r);
        sources.push((path.clone(), hash));
        hashes.push(which);
    }
    let clouds = (Maker::ALL.iter())
        .map(|&m| (m, Clouds::of(m, sources.clone())))
        .collect();
    Ok(Inspected {
        folder: folder.to_owned(),
        scenes: texts(&scenes, plan.as_ref(), &lines),
        story: Arc::new(Story::new(&hashes, ready)),
        pictures,
        thumbs,
        depths,
        clouds,
    })
}

/// What a scene not taken apart yet, of a picture of `hash`, counts as in
/// its story's [`Story::id`]: its hash marked flat, so that the story read
/// again once it is taken apart is another.
fn flat_id(hash: &str) -> String {
    format!("{hash}-flat")
}

/// `scenes`' words: each one's span, and from `plan` (made from `lines`)
/// the lines it covers (from its first to the next scene's) and its
/// prompts.
fn texts(scenes: &Scenes, plan: Option<&Plan>, lines: &[String]) -> Vec<SceneText> {
    let planned = plan.map_or(&[][..], |p| &p.scenes[..]);
    (scenes.scenes.iter().enumerate())
        .map(|(k, s)| {
            let at = planned.get(k);
            let from = at.map_or(lines.len(), |p| p.first_line.min(lines.len()));
            let to = (planned.get(k + 1))
                .map_or(lines.len(), |p| p.first_line.min(lines.len()))
                .max(from);
            SceneText {
                span: (s.start, s.end),
                lines: lines[from..to].to_vec(),
                prompt: at.map(|p| p.prompt.trim().to_owned()),
                picture_prompt: at.map(|p| crate::core::story::picture(&p.prompt)),
            }
        })
        .collect()
}

/// `scene`'s nearness as a grey picture, white near, at its shape's size.
fn grey(scene: &Ready) -> RgbaImage {
    let (w, h) = scene.shape_size;
    let pixels = (scene.shape.as_chunks::<4>().0.iter())
        .flat_map(|t| [t[0], t[0], t[0], 255])
        .collect();
    RgbaImage::from_raw(w, h, pixels).unwrap_or_else(|| RgbaImage::new(1, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::story::Scene;
    use crate::work::scenes::Scene as Drawn;

    /// Each scene covers the plan's lines from its first to the next one's,
    /// the last to the end; its picture's prompt is its prompt in the house
    /// style. A plan of fewer scenes leaves the rest without words.
    #[test]
    fn each_scene_covers_its_lines_and_says_its_prompts() {
        let drawn = |start: f64, end: f64| Drawn {
            start,
            end,
            picture: PathBuf::from("p.png"),
        };
        let scenes = Scenes {
            made: "x".into(),
            scenes: vec![drawn(0.0, 5.0), drawn(5.0, 9.0), drawn(9.0, 12.0)],
        };
        let plan = Plan {
            scenes: vec![
                Scene {
                    first_line: 0,
                    prompt: " a beach ".into(),
                },
                Scene {
                    first_line: 2,
                    prompt: "a bar".into(),
                },
            ],
        };
        let lines: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
        let t = texts(&scenes, Some(&plan), &lines);
        assert_eq!(t[0].lines, ["a", "b"]);
        assert_eq!(t[1].lines, ["c", "d"]);
        assert_eq!(t[0].prompt.as_deref(), Some("a beach"));
        assert_eq!(
            t[1].picture_prompt.as_deref(),
            Some(crate::core::story::picture("a bar").as_str())
        );
        assert!(t[2].lines.is_empty() && t[2].prompt.is_none());
        assert_eq!(t[2].span, (9.0, 12.0));
        // No plan: spans alone.
        let t = texts(&scenes, None, &[]);
        assert!(t.iter().all(|s| s.lines.is_empty() && s.prompt.is_none()));
    }

    /// Drawn but not taken apart, a story is read all the same: every
    /// scene with its picture, its depth not made yet, its scene for the
    /// backdrop flat. Taken apart, it is read again as another story (its
    /// id another), every depth made.
    #[test]
    fn a_story_drawn_is_read_before_it_is_taken_apart() {
        use crate::work::scenes::{drawn, take_apart, ByRed, SceneStore};
        let dir = jodel_testkit::TempDir::new("inspect-drawn");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        drawn(&store, &song);
        let folder = store.songs().folder(&song).unwrap();
        let before = inspect(&folder).expect("read before it is taken apart");
        assert_eq!(before.scenes.len(), 2);
        assert_eq!((before.pictures.len(), before.thumbs.len()), (2, 2));
        assert_eq!(before.depths, [Depth::NotYet, Depth::NotYet]);
        assert_eq!(before.story.scenes.len(), 2);
        let picture = image::DynamicImage::ImageRgba8((*before.pictures[0]).clone()).to_rgb8();
        assert_eq!(
            before.story.scenes[0],
            Ready::flat(before.scenes[0].span, &picture)
        );
        let scenes = store.scenes_of(&song).unwrap();
        take_apart(&scenes, &store, &ByRed::default(), &|| true).unwrap();
        let after = inspect(&folder).expect("read once taken apart");
        assert!(after.depths.iter().all(|d| d.made().is_some()));
        assert_ne!(after.story.id, before.story.id, "another story");
        assert_ne!(after.story.scenes[0], before.story.scenes[0]);
    }
}
