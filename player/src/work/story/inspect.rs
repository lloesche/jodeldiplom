//! A song's story read whole for the Story tab ([`Inspected`],
//! [`inspect`]): each scene's span, the lyric lines it covers and the
//! words the story model wrote for it (its prompt, and the picture's
//! prompt as the image model was given it: [`crate::core::story::picture`]),
//! its picture, its depth as the scenes' depth model left it in its parts
//! (the nearness the backdrop's parallax goes by), and its Gaussians,
//! each maker's as the backdrop reads them ([`Clouds`]) and Flash3D's as
//! kept too (before its surface is made finer). Only read: a picture that
//! cannot be decoded is said, never removed (as the drawing step would).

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

/// A song's story read whole: its scenes' words, the scenes as the
/// backdrop draws them ([`Story`]: their pictures and depth, made ready for
/// the GPU), their pictures, thumbnails and depth as images, and their
/// Gaussians read as asked for.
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
    /// Each scene's nearness, grey (white near), at its shape's size.
    pub depths: Vec<Arc<RgbaImage>>,
    /// The Gaussians: each maker's as drawn, Flash3D's as kept (`false`).
    clouds: Vec<((Maker, bool), Clouds)>,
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
    /// The Gaussians `maker` made, as the backdrop draws them (`drawn`) or
    /// as kept (Flash3D's alone are another thing as kept).
    pub fn clouds(&self, maker: Maker, drawn: bool) -> Option<&Clouds> {
        let drawn = drawn || maker != Maker::Flash3d;
        (self.clouds.iter())
            .find(|(k, _)| *k == (maker, drawn))
            .map(|(_, c)| c)
    }

    /// Every set of Gaussians it reads, to let go of all but one.
    pub fn all_clouds(&self) -> impl Iterator<Item = &Clouds> {
        self.clouds.iter().map(|(_, c)| c)
    }
}

/// The story of the song whose folder is `folder`, read whole; why not
/// where its scenes are not drawn and taken apart, or cannot be read now.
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
        let parts = parts_kept(path, &hash)
            .ok_or_else(|| format!("{}: not taken apart", path.display()))?;
        let r = Ready::new((scene.start, scene.end), &picture, &parts);
        let rgba = image::DynamicImage::ImageRgb8(picture).into_rgba8();
        let high = (THUMB_WIDTH * rgba.height() / rgba.width().max(1)).max(1);
        thumbs.push(Arc::new(image::imageops::thumbnail(
            &rgba,
            THUMB_WIDTH,
            high,
        )));
        pictures.push(Arc::new(rgba));
        depths.push(Arc::new(grey(&r)));
        ready.push(r);
        sources.push((path.clone(), hash.clone()));
        hashes.push(hash);
    }
    let mut clouds: Vec<_> = (Maker::ALL.iter())
        .map(|&m| ((m, true), Clouds::of_maker(m, sources.clone())))
        .collect();
    clouds.push((
        (Maker::Flash3d, false),
        Clouds::as_kept(Maker::Flash3d, sources),
    ));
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
}
