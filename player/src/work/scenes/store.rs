//! Where a data folder's story scenes are ([`SceneStore`]): each song's in
//! its folder ([`crate::store::song::SCENES`]), as the story's drawing step
//! leaves them (its pictures and their [`super::FILE`]), and beside each
//! picture the parts derived from it (`<picture>.parts`), a cache: kept
//! with the picture's file's hash ([`super::picture_hash`]), so a picture
//! drawn again is taken apart again; parts made otherwise
//! ([`super::VERSION`], in the file) are made again.

use std::path::{Path, PathBuf};

use image::ImageFormat;

use super::split::{Cuts, Derived, Head, Split};
use super::{Scenes, VERSION};
use crate::store::cache;
use crate::work::picture::codec::{near_from, near_png, palette_from, palette_text, png};

/// A data folder's story scenes and their parts kept, in the songs'
/// folders: while the data folder moves, each file read where it is and
/// written where it goes ([`crate::store::mover`]).
#[derive(Clone, Debug)]
pub struct SceneStore {
    songs: PathBuf,
}

const MAGIC: &[u8; 4] = b"JDLS";

/// What the pictures' seeds of the song at `song` are drawn from, its
/// folder in the songs' folder `songs`: [`SEEDS`] where its scenes' folder
/// has one, else its key; none where it cannot be read.
pub fn seed_key(songs: &Path, song: &Path) -> Option<String> {
    let key = crate::store::song::find(songs, song)?;
    let seeds = key
        .folder(songs)
        .join(crate::store::song::SCENES)
        .join(SEEDS);
    let kept = std::fs::read_to_string(crate::store::mover::locate(&seeds)).ok();
    Some(kept.map_or_else(|| key.hex(), |k| k.trim().to_owned()))
}

/// What a song's pictures' seeds are drawn from where it is not its key,
/// in its scenes' folder: the key its scenes were drawn under before songs
/// had folders of their own ([`crate::store::rekey`]), so they are not
/// drawn again.
pub const SEEDS: &str = "seeds.txt";

impl SceneStore {
    /// The songs' scenes in the songs' folder `songs`.
    pub fn new(songs: impl Into<PathBuf>) -> SceneStore {
        SceneStore {
            songs: songs.into(),
        }
    }

    /// The folder the song at `song` has its scenes in; none where it
    /// cannot be read (looks at the song's file for its key, reading it
    /// where the index does not know it: not for the window's thread).
    pub fn folder(&self, song: &Path) -> Option<PathBuf> {
        crate::store::song::folder(&self.songs, song).map(|f| f.join(crate::store::song::SCENES))
    }

    /// What the song at `song`'s pictures' seeds are drawn from: [`SEEDS`]
    /// where its folder has one, else its key.
    pub fn seed_key(&self, song: &Path) -> Option<String> {
        let key = crate::store::song::find(&self.songs, song)?;
        let seeds = key
            .folder(&self.songs)
            .join(crate::store::song::SCENES)
            .join(SEEDS);
        let kept = std::fs::read_to_string(crate::store::mover::locate(&seeds)).ok();
        Some(kept.map_or_else(|| key.hex(), |k| k.trim().to_owned()))
    }

    /// The scenes of the song at `song`, where the drawing step left them;
    /// none where it left none. Looks at the song's file for its key: not
    /// for the window's thread.
    pub fn scenes_of(&self, song: &Path) -> Option<Scenes> {
        Scenes::read(&self.folder(song)?)
    }

    /// The parts' file of the picture `picture`: beside it.
    fn file(picture: &Path) -> PathBuf {
        picture.with_extension("parts")
    }

    /// The parts kept for the picture `picture` of `hash`, where made as
    /// this player makes them.
    pub fn load(&self, picture: &Path, hash: &str) -> Option<Derived> {
        let bytes = std::fs::read(crate::store::mover::locate(&Self::file(picture))).ok()?;
        let (made, parts) = from_bytes(&bytes)?;
        (made == VERSION && parts.picture == hash).then_some(parts)
    }

    /// Keeps `parts`, of the picture `picture`.
    pub fn keep(&self, picture: &Path, parts: &Derived) -> Result<(), String> {
        let path = crate::store::mover::current(&Self::file(picture));
        durable::write_atomic(&path, &to_bytes(VERSION, parts))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}
/// Parts as kept ([`cache::frame`]d, `JDLS`): a text of what made them,
/// the picture's hash, its split and heads (each number as it reads back
/// exactly) and palette; then its nearness (16 bits), and where in layers
/// its layers' shares and plate, as PNGs.
pub fn to_bytes(made: &str, p: &Derived) -> Vec<u8> {
    let split = match &p.split {
        Split::Warp => "warp".to_owned(),
        Split::Layers { cuts, .. } => match cuts {
            Cuts::Two(c) => format!("two {c}"),
            Cuts::Three(a, b) => format!("three {a} {b}"),
        },
    };
    let mut meta = format!("made {made}\npicture {}\nsplit {split}\n", p.picture);
    for head in &p.heads {
        let [x, y, w, h] = head.face;
        meta += &format!("head {x} {y} {w} {h} {}\n", head.near);
    }
    meta += &format!("palette {}\n", palette_text(&p.palette));
    let mut parts = vec![meta.into_bytes(), near_png(&p.near)];
    if let Split::Layers { alphas, plate, .. } = &p.split {
        parts.push(png(|c| alphas.write_to(c, ImageFormat::Png)));
        parts.push(png(|c| plate.write_to(c, ImageFormat::Png)));
    }
    let parts: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    cache::frame(MAGIC, &cache::SCENE_PARTS, &parts)
}

/// What made parts and the parts, from [`to_bytes`]'s bytes, when of this
/// layout.
pub fn from_bytes(bytes: &[u8]) -> Option<(String, Derived)> {
    let parts = cache::unframe(bytes, MAGIC, &cache::SCENE_PARTS)?;
    let (meta, rest) = parts.split_first()?;
    let meta = std::str::from_utf8(meta).ok()?;
    let field = |name: &str| {
        meta.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
    };
    let made = field("made")?.to_owned();
    let picture = field("picture")?.to_owned();
    let numbers = |text: &str| -> Option<Vec<f32>> {
        text.split_whitespace().map(|w| w.parse().ok()).collect()
    };
    let heads = meta
        .lines()
        .filter_map(|l| l.strip_prefix("head "))
        .map(|l| {
            let [x, y, w, h, near] = numbers(l)?[..] else {
                return None;
            };
            Some(Head {
                face: [x, y, w, h],
                near,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let decode = |b: &[u8]| image::load_from_memory_with_format(b, ImageFormat::Png).ok();
    let (kind, cuts) = field("split")?.split_once(' ').unwrap_or(("warp", ""));
    let cuts = match (kind, &numbers(cuts)?[..]) {
        ("warp", []) => None,
        ("two", &[c]) => Some(Cuts::Two(c)),
        ("three", &[a, b]) => Some(Cuts::Three(a, b)),
        _ => return None,
    };
    let split = match (cuts, rest) {
        (None, [_]) => Split::Warp,
        (Some(cuts), [_, alphas, plate]) => Split::Layers {
            cuts,
            alphas: decode(alphas)?.to_luma_alpha8(),
            plate: decode(plate)?.to_rgb8(),
        },
        _ => return None,
    };
    Some((
        made,
        Derived {
            picture,
            near: near_from(rest.first()?)?,
            heads,
            split,
            palette: palette_from(field("palette")?),
        },
    ))
}
