//! Where a data folder's story scenes are ([`SceneStore`]): each song's in
//! its folder ([`crate::store::song::SCENES`]), as the story's drawing step
//! leaves them (its pictures and their [`super::FILE`]), and beside each
//! picture the parts derived from it (`<picture>.parts`), a cache: kept
//! with the picture's file's hash ([`super::picture_hash`]), so a picture
//! drawn again is taken apart again; parts made otherwise (what made them
//! is in the file: [`super::VERSION`], or one of [`super::READS`]) are made
//! again.

use std::path::{Path, PathBuf};

use super::derive::{Derived, Head};
use super::{Scenes, READS, VERSION};
use crate::store::cache;
use crate::store::song::Songs;
use crate::work::picture::codec::{near_from, near_png, palette_from, palette_text};

/// A data folder's story scenes and their parts kept, in the songs'
/// folders: while the data folder moves, each file read where it is and
/// written where it goes ([`crate::store::mover`]).
#[derive(Clone, Debug)]
pub struct SceneStore {
    songs: Songs,
}

const MAGIC: &[u8; 4] = b"JDLS";

/// The most bytes the text metadata at the head of a `.parts` file takes.
const MOST_META: usize = 16 * 1024;

/// What a song's pictures' seeds are drawn from where it is not its key,
/// in its scenes' folder: the key its scenes were drawn under before songs
/// had folders of their own, so they are not
/// drawn again.
pub const SEEDS: &str = "seeds.txt";

/// What the pictures' seeds of the song whose folder is `song` are drawn
/// from: [`SEEDS`] in its scenes' folder where there is one, else its key
/// (its folder's name).
/// An error where [`SEEDS`] is there but cannot be read now: never taken
/// for the key then (the pictures would be others, and the plan's own
/// would go once one of those was committed).
pub fn seed_key_now(song: &Path) -> std::io::Result<String> {
    let seeds = song.join(crate::store::song::SCENES).join(SEEDS);
    match std::fs::read_to_string(crate::store::mover::locate(&seeds)) {
        Ok(kept) => Ok(kept.trim().to_owned()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(key_of(song)),
        Err(e) => Err(e),
    }
}

/// The key of the song whose folder is `song`: its folder's name.
fn key_of(song: &Path) -> String {
    song.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

impl SceneStore {
    /// The songs' scenes in `songs`' folders.
    pub fn new(songs: Songs) -> SceneStore {
        SceneStore { songs }
    }

    /// The songs' folders it is kept in.
    pub fn songs(&self) -> &Songs {
        &self.songs
    }

    /// The scenes' folder of the song at `song`, where it is known (by its
    /// queue's entry or the index: the song is not read for it).
    pub fn folder(&self, song: &Path) -> Option<PathBuf> {
        let key = self.songs.lookup(song)?;
        Some(self.songs.folder_of(key).join(crate::store::song::SCENES))
    }

    /// The scenes of the song at `song`, where the drawing step left them;
    /// none where it left none, or the song is not known ([`SceneStore::folder`]).
    pub fn scenes_of(&self, song: &Path) -> Option<Scenes> {
        Scenes::read(&self.folder(song)?)
    }

    /// The parts kept for the picture `picture` of `hash`, where made as
    /// this player makes them ([`parts_kept`]).
    pub fn load(&self, picture: &Path, hash: &str) -> Option<Derived> {
        parts_kept(picture, hash)
    }

    /// Keeps `parts`, of the picture `picture`.
    pub fn keep(&self, picture: &Path, parts: &Derived) -> Result<(), String> {
        let path = crate::store::mover::current(&parts_file(picture));
        durable::write_atomic(&path, &to_bytes(VERSION, parts))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// The parts' file of the picture `picture`: beside it.
pub fn parts_file(picture: &Path) -> PathBuf {
    picture.with_extension("parts")
}

/// The parts kept for the picture `picture` of `hash` (wherever they are
/// now while the data folder moves), where made as this player makes them.
pub fn parts_kept(picture: &Path, hash: &str) -> Option<Derived> {
    parts_read(picture, hash).ok().flatten()
}

/// Reads only the `JDLS` header and metadata section (~200 bytes) of the
/// `.parts` file beside `picture`, returning the canonical `picture` hash it
/// was built for when the header is valid, made by a version in [`READS`], and
/// followed by a non-empty nearness payload (zero PNG decoding, zero PNG reads).
/// Returns `Ok(None)` when absent or invalid; `Err` on unreadable I/O error.
pub fn parts_picture_hash(picture: &Path) -> std::io::Result<Option<String>> {
    use std::io::Read;
    let file = crate::store::mover::locate(&parts_file(picture));
    let mut file = match std::fs::File::open(file) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut head = [0u8; 9];
    if file.read_exact(&mut head).is_err() {
        return Ok(None);
    }
    let Some(len) = cache::first_len(&head, MAGIC, &cache::SCENE_PARTS) else {
        return Ok(None);
    };
    if len > MOST_META {
        return Ok(None);
    }
    let mut meta = vec![0u8; len];
    if file.read_exact(&mut meta).is_err() {
        return Ok(None);
    }
    let mut next_len = [0u8; 4];
    if file.read_exact(&mut next_len).is_err() || u32::from_le_bytes(next_len) == 0 {
        return Ok(None);
    }
    let Ok(meta) = std::str::from_utf8(&meta) else {
        return Ok(None);
    };
    let field = |name: &str| {
        meta.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
    };
    if !field("made").is_some_and(|m| READS.contains(&m)) {
        return Ok(None);
    }
    Ok(field("picture").map(str::to_owned))
}

/// Whether the parts kept beside `picture` were made for `hash` by a version
/// [`READS`] reads: checks only the `JDLS` header, metadata section, and the
/// presence of the nearness payload (zero PNG decoding).
/// An error where the file is there but cannot be read now.
pub fn parts_made(picture: &Path, hash: &str) -> std::io::Result<bool> {
    Ok(parts_picture_hash(picture)?.as_deref() == Some(hash))
}

/// Encodes a cached 3D preview image as PNG bytes in memory.
pub fn encode_preview_png(picture: &image::RgbaImage) -> Vec<u8> {
    crate::work::picture::codec::png(|c| picture.write_to(c, image::ImageFormat::Png))
}

/// Decodes a cached 3D preview PNG back into an RGBA image.
pub fn decode_preview_png(bytes: &[u8]) -> Option<image::RgbaImage> {
    image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .ok()
        .map(|img| img.to_rgba8())
}

/// [`parts_kept`], an error where their file is there but cannot be read
/// now.
pub fn parts_read(picture: &Path, hash: &str) -> std::io::Result<Option<Derived>> {
    let bytes = match std::fs::read(crate::store::mover::locate(&parts_file(picture))) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        bytes => bytes?,
    };
    let parts = from_bytes(&bytes);
    let ours = |made: &str| READS.contains(&made);
    Ok(parts.and_then(|(made, parts)| (ours(&made) && parts.picture == hash).then_some(parts)))
}

/// Parts as kept ([`cache::frame`]d, `JDLS`): a text of what made them,
/// the picture's hash, its heads (each number as it reads back exactly)
/// and palette; then its nearness (16 bits) as a PNG.
pub fn to_bytes(made: &str, p: &Derived) -> Vec<u8> {
    let mut meta = format!("made {made}\npicture {}\n", p.picture);
    for head in &p.heads {
        let [x, y, w, h] = head.face;
        meta += &format!("head {x} {y} {w} {h} {}\n", head.near);
    }
    meta += &format!("palette {}\n", palette_text(&p.palette));
    cache::frame(
        MAGIC,
        &cache::SCENE_PARTS,
        &[meta.as_bytes(), &near_png(&p.near)],
    )
}

/// What made parts and the parts, from [`to_bytes`]'s bytes, when of a
/// layout this player reads: its own, or the first's
/// ([`cache::SCENE_PARTS`]), whose split line and, for a picture in layers,
/// its layers' shares and plate after the nearness are not read.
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
    Some((
        made,
        Derived {
            picture,
            near: near_from(rest.first()?)?,
            heads,
            palette: palette_from(field("palette")?),
        },
    ))
}
