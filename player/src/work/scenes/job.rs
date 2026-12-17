//! A song's scenes taken apart ([`take_apart`]): each picture's parts
//! derived ([`SceneNets`]: the depth model on the GPU and the face
//! detector, [`super::GpuNets`]'s) and kept, as the last step of the song's story
//! in its preparation (`crate::work::story::worker`); then, as the song
//! plays, made ready for the backdrop from what is kept ([`prepare`],
//! each scene's texels, on the processor alone).

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use image::RgbImage;
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::Depth;

use super::derive::{derive, Derived};
use super::splats::{Maker, Splats};
use super::{picture_hash, Face, Ready, Scene, SceneStore, Scenes, Story};
use crate::store::pieces::registry::{PICTURES, SCENE_LAYERS};
use crate::work::outbox::Outbox;

/// What derives a scene's parts: the depth model on the GPU (or a
/// stand-in), as the caller holds it, and the face detector.
pub trait SceneNets {
    /// The depth of `picture`.
    fn depth(&self, picture: &Rgb) -> Result<Depth, String>;
    /// The faces on `picture`, the surest first.
    fn faces(&self, picture: &RgbImage) -> Vec<Face>;
}

/// How long deriving a scene's parts took, step by step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Took {
    /// Its depth, on the GPU.
    pub depth: Duration,
    /// Its faces, heads and the nearness smoothed.
    pub faces: Duration,
}

impl Took {
    /// All of it.
    pub fn total(&self) -> Duration {
        self.depth + self.faces
    }
}

impl fmt::Display for Took {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        write!(
            f,
            "{:.0} ms (depth {:.0}, faces {:.0})",
            ms(self.total()),
            ms(self.depth),
            ms(self.faces)
        )
    }
}

/// A scene's picture as its file holds it: its bytes' hash (what its parts
/// are kept by) and its pixels.
pub(super) fn picture_of(scene: &Scene) -> Result<(String, RgbImage), String> {
    let path = &scene.picture;
    let bytes = std::fs::read(crate::store::mover::locate(path))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let picture = crate::work::story::draw::decoded_or_dropped(path, &bytes)?;
    Ok((picture_hash(&bytes), picture))
}

/// Which post-drawing scene step is still owed for a song's [`Scenes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenesOwed {
    /// At least one scene's `.parts` (depth & faces) is missing or stale.
    Cut,
    /// At least one scene's 3D Gaussians for this camera model are missing or stale.
    Gaussians(Maker),
    /// At least one scene's 3D camera limits are missing or stale.
    Limits,
}

/// The hash of `scene`'s picture (raw file bytes read, zero PNG decoding).
fn hash_of_io(scene: &Scene) -> std::io::Result<String> {
    let bytes = std::fs::read(crate::store::mover::locate(&scene.picture))?;
    Ok(picture_hash(&bytes))
}

/// Whether every one of `scenes` has its parts kept in `store` (each
/// picture read for its raw-byte hash and each `.parts` file checked by its
/// header alone — zero PNG decoding). Its Gaussians and their limits are
/// checked apart ([`owed`], [`super::limits::any_owed`], [`check_owed`]): the
/// story is made only once they are kept too (`crate::work::story::worker`).
pub fn taken_apart(scenes: &Scenes, _store: &SceneStore) -> Result<bool, String> {
    for scene in &scenes.scenes {
        let hash = hash_of(scene)?;
        let made = super::parts_made(&scene.picture, &hash)
            .map_err(|e| format!("{}: {e}", scene.picture.display()))?;
        if !made {
            return Ok(false);
        }
    }
    Ok(true)
}

/// When `SCENE_LAYERS` stands (its outputs read for their lengths alone; which
/// already binds every committed `.parts` file to `PICTURES`'s
/// `PICTURE_HASHES`) and covers every scene in `scenes`, returns the canonical
/// picture hashes by reading only each scene's ~200-byte `.parts` header (zero
/// PNG reads!). Returns `Ok(None)` for legacy unadopted folders or incomplete
/// manifests so the caller falls back to reading PNG bytes.
fn standing_parts_hashes(scenes: &Scenes) -> std::io::Result<Option<Vec<String>>> {
    let Some(folder) = super::kept::song_folder(scenes) else {
        return Ok(None);
    };
    let piece = crate::store::pieces::registry::piece(crate::store::pieces::registry::SCENE_LAYERS);
    let Some(manifest) = crate::store::pieces::check::standing(
        piece,
        &crate::store::pieces::views::SongWorld::of(&folder),
    )?
    else {
        return Ok(None);
    };
    let mut hashes = Vec::with_capacity(scenes.scenes.len());
    for scene in &scenes.scenes {
        let Some(rel) = super::kept::relative(&folder, &super::parts_file(&scene.picture)) else {
            return Ok(None);
        };
        if !manifest.outputs.iter().any(|o| o.name == rel) {
            return Ok(None);
        }
        let Some(hash) = super::parts_picture_hash(&scene.picture)? else {
            return Ok(None);
        };
        hashes.push(hash);
    }
    Ok(Some(hashes))
}

/// Shared read-only check of post-drawing scene steps (steps 3–6: `.parts`,
/// every camera model's Gaussians, and their self-checked limits) with zero
/// writes, zero PNG decoding, and zero GPU. When `SCENE_LAYERS` has a standing
/// manifest, reads only ~200-byte `.parts` headers (zero PNG reads); falls back
/// to raw PNG hashing only for legacy unadopted folders.
pub fn check_owed(scenes: &Scenes) -> std::io::Result<Option<ScenesOwed>> {
    if let Some(hashes) = standing_parts_hashes(scenes)? {
        return check_3d_owed_with_hashes(scenes, &hashes, None);
    }
    let mut hashes = Vec::with_capacity(scenes.scenes.len());
    for scene in &scenes.scenes {
        hashes.push(hash_of_io(scene)?);
    }
    for (scene, hash) in scenes.scenes.iter().zip(&hashes) {
        if !super::parts_made(&scene.picture, hash)? {
            return Ok(Some(ScenesOwed::Cut));
        }
    }
    check_3d_owed_with_hashes(scenes, &hashes, None)
}

/// Shared read-only check of 3D steps (Gaussians after `after`, then limits)
/// with zero writes, zero PNG decoding, and zero GPU. Reuses standing `.parts`
/// headers (zero PNG reads) when `SCENE_LAYERS` stands, falling back to raw
/// PNG hashing for legacy unadopted folders.
pub fn check_3d_owed(scenes: &Scenes, after: Option<Maker>) -> std::io::Result<Option<ScenesOwed>> {
    let hashes = match standing_parts_hashes(scenes)? {
        Some(hashes) => hashes,
        None => {
            let mut hashes = Vec::with_capacity(scenes.scenes.len());
            for scene in &scenes.scenes {
                hashes.push(hash_of_io(scene)?);
            }
            hashes
        }
    };
    check_3d_owed_with_hashes(scenes, &hashes, after)
}

fn check_3d_owed_with_hashes(
    scenes: &Scenes,
    hashes: &[String],
    after: Option<Maker>,
) -> std::io::Result<Option<ScenesOwed>> {
    let cameras = &super::camera::CAMERAS;
    let from = match after {
        None => 0,
        Some(m) => cameras
            .iter()
            .position(|c| c.maker == m)
            .map_or(cameras.len(), |k| k + 1),
    };
    for maker in cameras[from..].iter().map(|c| c.maker) {
        for (scene, hash) in scenes.scenes.iter().zip(hashes) {
            if !maker.made(&scene.picture, hash)? {
                return Ok(Some(ScenesOwed::Gaussians(maker)));
            }
        }
    }
    for maker in Maker::ALL {
        for (scene, hash) in scenes.scenes.iter().zip(hashes) {
            if super::limits::read(maker, &scene.picture, hash)?.is_none() {
                return Ok(Some(ScenesOwed::Limits));
            }
        }
    }
    Ok(None)
}

/// The hash of `scene`'s picture (its bytes read, not decoded).
pub(super) fn hash_of(scene: &Scene) -> Result<String, String> {
    let path = &scene.picture;
    let bytes = std::fs::read(crate::store::mover::locate(path))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(picture_hash(&bytes))
}

/// Whether one of `scenes` has no Gaussians of `maker` kept for its picture
/// as it is (to be made where its models are): each picture's bytes read
/// for its hash, each Gaussians' file only for its head.
pub fn owed(maker: Maker, scenes: &Scenes) -> Result<bool, String> {
    for scene in &scenes.scenes {
        if maker.owed(&scene.picture, &hash_of(scene)?) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// How many of `scenes` have Gaussians kept for their pictures as they are,
/// by each model making them ([`Maker::ALL`]), and their limits measured
/// ([`super::limits`]); each picture's bytes read once for its hash, each
/// Gaussians' file only for its head. A picture that cannot be read counts as none made.
pub fn gaussians_told(scenes: &Scenes) -> crate::core::GaussiansTold {
    let hashes: Vec<Option<String>> = scenes.scenes.iter().map(|s| hash_of(s).ok()).collect();
    let made = Maker::ALL
        .iter()
        .map(|&maker| {
            let kept = (scenes.scenes.iter().zip(&hashes))
                .filter(|(s, h)| h.as_ref().is_some_and(|h| !maker.owed(&s.picture, h)))
                .count();
            (maker.label(), kept)
        })
        .collect();
    let limits = Maker::ALL
        .iter()
        .map(|&maker| {
            let each = (scenes.scenes.iter().zip(&hashes))
                .map(|(s, h)| super::limits::kept(maker, &s.picture, h.as_ref()?))
                .collect();
            (maker.label(), each)
        })
        .collect();
    crate::core::GaussiansTold {
        scenes: scenes.scenes.len(),
        made,
        limits,
        latest: None,
    }
}

/// Shared preview builder over `scenes` trying `makers` in order from the
/// last scene backwards.
fn preview_with_order(
    scenes: &Scenes,
    makers: &[Maker],
    draw: &dyn Fn(&Splatted<'_>) -> Option<image::RgbaImage>,
) -> Option<crate::core::prep::SplatPreview> {
    let of = scenes.scenes.len();
    for (index, scene) in scenes.scenes.iter().enumerate().rev() {
        let Ok(hash) = hash_of(scene) else {
            continue;
        };
        for &maker in makers {
            let Some(splats) = maker.kept(&scene.picture, &hash) else {
                continue;
            };
            let bytes = std::fs::read(crate::store::mover::locate(&scene.picture)).ok()?;
            let picture = image::load_from_memory(&bytes).ok()?.to_rgb8();
            let made = Splatted {
                maker,
                index,
                of,
                picture: &picture,
                splats: &splats,
            };
            return draw(&made).map(|picture| crate::core::prep::SplatPreview {
                maker,
                index,
                of,
                picture: std::sync::Arc::new(picture),
            });
        }
    }
    None
}

/// Deterministic 3D preview of `scenes` using a fixed maker preference
/// ([`Maker::Sharp`] when present, else [`Maker::InfiniSplat`], last scene),
/// completely independent of the live backdrop toggle so toggling never
/// invalidates cached previews.
pub fn fixed_preview(
    scenes: &Scenes,
    draw: &dyn Fn(&Splatted<'_>) -> Option<image::RgbaImage>,
) -> Option<crate::core::prep::SplatPreview> {
    preview_with_order(scenes, &[Maker::Sharp, Maker::InfiniSplat], draw)
}

/// A scene's Gaussians just made and kept by a maker, as they are handed
/// on scene by scene while a story's are made
/// ([`super::camera::make_gaussians`]): for the queue's preview of them
/// (`crate::gui::backdrop::preview`), drawn from what is in memory, no
/// file read again.
pub struct Splatted<'a> {
    /// Whose.
    pub maker: Maker,
    /// Which scene, from 0.
    pub index: usize,
    /// How many scenes the story has.
    pub of: usize,
    /// The scene's picture, as they were made of it.
    pub picture: &'a RgbImage,
    /// The Gaussians, as kept.
    pub splats: &'a Splats,
}

/// What each scene's Gaussians are handed to as they are made and kept
/// ([`Splatted`]).
pub type OnSplatted<'a> = dyn FnMut(Splatted<'_>) + 'a;

/// How taking a story's scenes apart ended ([`take_apart`]), or making
/// their Gaussians (each scene's time a [`std::time::Duration`]).
#[derive(Clone, Debug, PartialEq)]
pub enum TakenApart<T = Took> {
    /// Every scene: how long deriving each took (none: kept already).
    All(Vec<Option<T>>),
    /// Given up, no longer wanted (what is kept stays).
    GivenUp,
}

/// `scenes` taken apart: each one's parts not kept in `store` derived by
/// `nets` and kept, while `still` says they are wanted (asked before each
/// picture: what is kept stays, so a story given up goes on from there the
/// next time). Their Gaussians are made apart, model by model
/// ([`super::camera::make_gaussians`]).
pub fn take_apart(
    scenes: &Scenes,
    store: &SceneStore,
    nets: &dyn SceneNets,
    still: &dyn Fn() -> bool,
) -> Result<TakenApart, String> {
    let mut took = Vec::new();
    for scene in &scenes.scenes {
        let (hash, picture) = picture_of(scene)?;
        if store.load(&scene.picture, &hash).is_some() {
            took.push(None);
            continue;
        }
        if !still() {
            return Ok(TakenApart::GivenUp);
        }
        let (parts, t) = derive(&picture, hash, nets)?;
        store.keep(&scene.picture, &parts)?;
        commit_parts(scenes)?;
        took.push(Some(t));
    }
    Ok(TakenApart::All(took))
}
/// The parts kept of `scenes` committed as their song's piece
/// ([`super::kept::commit`]); where they wait (their pictures not committed:
/// drawn before manifests, not taken over yet) left as they are, said in
/// the trace (no manifest: none of them is swept).
fn commit_parts(scenes: &Scenes) -> Result<(), String> {
    let Some(folder) = super::kept::song_folder(scenes) else {
        return Ok(());
    };
    let pictures: Vec<_> = scenes.scenes.iter().map(|s| s.picture.clone()).collect();
    match super::kept::commit(&folder, &pictures, None) {
        Ok(true) => Ok(()),
        Ok(false) => {
            crate::trace::note(format_args!(
                "scenes: {}: its parts kept, not committed: its pictures are not",
                folder.display()
            ));
            Ok(())
        }
        Err(e) => Err(format!(
            "{}: its parts not committed: {e}",
            folder.display()
        )),
    }
}

/// `maker`'s Gaussians kept of `scenes` committed as their song's piece
/// ([`super::kept::commit_gaussians`]); where that waits or fails, said in
/// the trace: nothing reads the piece's manifest to make a story.
pub(super) fn commit_gaussians(maker: Maker, scenes: &Scenes) {
    let Some(folder) = super::kept::song_folder(scenes) else {
        return;
    };
    let pictures: Vec<_> = scenes.scenes.iter().map(|s| s.picture.clone()).collect();
    let who = maker.label();
    match super::kept::commit_gaussians(maker, &folder, &pictures) {
        Ok(true) => {}
        Ok(false) => crate::trace::note(format_args!(
            "scenes: {}: {who} Gaussians kept, not committed: its pictures are not",
            folder.display()
        )),
        Err(e) => crate::trace::note(format_args!(
            "scenes: {}: {who} Gaussians not committed: {e}",
            folder.display()
        )),
    }
}

/// `scenes` made ready for the backdrop from their parts kept beside them;
/// it fails on a scene whose parts are not kept (not taken apart yet).
/// With `told` (the song, and where to tell), what is found broken on the
/// way is removed and told ([`crate::work::status::corrupt`]): a
/// picture that does not decode (removed as it is read), a scene's parts
/// or Gaussians made for their picture but not whole. One not read now is
/// not.
pub fn prepare(scenes: &Scenes, told: Option<&(PathBuf, Outbox)>) -> Result<Arc<Story>, String> {
    let folder = super::kept::song_folder(scenes);
    let broken = |id, file: &Path| {
        if let (Some((path, outbox)), Some(folder)) = (told, &folder) {
            let broken = crate::work::status::Broken::Member(id, file);
            crate::work::status::corrupt(folder, path, broken, outbox);
        }
    };
    let (mut ready, mut hashes, mut sources) = (Vec::new(), Vec::new(), Vec::new());
    for scene in &scenes.scenes {
        // A picture not read now (or not there) is no broken one: only one
        // that does not decode is (let go as it is read).
        let bytes = std::fs::read(crate::store::mover::locate(&scene.picture))
            .map_err(|e| format!("{}: {e}", scene.picture.display()))?;
        let picture = crate::work::story::draw::decoded_or_dropped(&scene.picture, &bytes)
            .inspect_err(|_| broken(PICTURES, &scene.picture))?;
        let hash = picture_hash(&bytes);
        let parts: Derived = match super::parts_read(&scene.picture, &hash) {
            Ok(Some(parts)) => parts,
            read => {
                if read.is_ok() && super::parts_made(&scene.picture, &hash).unwrap_or(false) {
                    broken(SCENE_LAYERS, &super::parts_file(&scene.picture));
                }
                return Err(format!("{}: not taken apart", scene.picture.display()));
            }
        };
        ready.push(Ready::new((scene.start, scene.end), &picture, &parts));
        sources.push((scene.picture.clone(), hash.clone()));
        hashes.push(hash);
    }
    // Their Gaussians read as the backdrop comes to each scene, every
    // maker's.
    let story = Maker::ALL
        .iter()
        .fold(Story::new(&hashes, ready), |story, &maker| {
            let clouds = super::clouds::Clouds::of(maker, sources.clone());
            story.with_clouds(match told {
                Some((path, outbox)) => clouds.telling(path.clone(), outbox.clone()),
                None => clouds,
            })
        });
    Ok(Arc::new(story))
}
#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: a scene's pictures as the drawing step leaves them"
)]
pub(crate) mod tests {
    use super::*;
    use image::RgbImage;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Depth from the picture's red: a red disc nearer, the rest far; the
    /// depth's calls counted.
    #[derive(Default)]
    pub(crate) struct ByRed {
        pub(crate) calls: AtomicUsize,
    }

    impl SceneNets for ByRed {
        fn depth(&self, p: &Rgb) -> Result<Depth, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Depth {
                width: p.width,
                height: p.height,
                values: p
                    .data
                    .chunks(3)
                    .map(|c| if c[0] > 128 { 1.0 } else { 5.0 })
                    .collect(),
            })
        }

        /// The built-in detector's, as the scenes on the GPU have them.
        fn faces(&self, picture: &RgbImage) -> Vec<Face> {
            super::super::FaceNet::built_in().find(picture)
        }
    }

    /// A 160 × 90 picture: a red disc round (`cx`, 45) on grey, or grey
    /// alone with a soft slope of light (no subject).
    pub(crate) fn picture(disc: Option<f32>) -> RgbImage {
        RgbImage::from_fn(160, 90, |x, y| {
            let inside = disc.is_some_and(|cx| {
                let (dx, dy) = (x as f32 - cx, y as f32 - 45.0);
                dx * dx + dy * dy < 400.0
            });
            if inside {
                image::Rgb([220, 30, 30])
            } else {
                image::Rgb([90, 90, (40 + y) as u8])
            }
        })
    }

    /// The store of a data folder in `dir`, and a song's two scenes put
    /// where the drawing step leaves them (the song at `song`, a file
    /// there): a disc in front, then a slope of light; their pictures.
    pub(crate) fn drawn(store: &SceneStore, song: &Path) -> [PathBuf; 2] {
        let folder = store
            .songs()
            .folder(song)
            .unwrap()
            .join(crate::store::song::SCENES);
        std::fs::create_dir_all(&folder).unwrap();
        let paths = ["00.png", "01.png"].map(|n| folder.join(n));
        picture(Some(60.0)).save(&paths[0]).unwrap();
        picture(None).save(&paths[1]).unwrap();
        let scenes = |(start, end), picture: &PathBuf| Scene {
            start,
            end,
            picture: picture.clone(),
        };
        Scenes {
            made: "drawn by hand".into(),
            scenes: vec![
                scenes((0.0, 8.0), &paths[0]),
                scenes((8.0, 20.0), &paths[1]),
            ],
        }
        .write(&folder)
        .unwrap();
        paths
    }

    /// The times of every scene taken apart (none given up).
    fn all(taken: Result<TakenApart, String>) -> Vec<Option<Took>> {
        match taken {
            Ok(TakenApart::All(took)) => took,
            other => panic!("every scene taken apart: {other:?}"),
        }
    }

    /// Parts kept by a player that took pictures apart into layers (their
    /// file's first layout, its split, layers' shares and plate after the
    /// nearness, made by the older maker): read as they are, so nothing is
    /// taken apart again (the model never asked), and the scenes play with
    /// their depth.
    #[test]
    fn parts_kept_in_layers_before_still_play_with_their_depth() {
        use crate::store::cache;
        use crate::work::picture::codec::{near_png, png};
        let dir = jodel_testkit::TempDir::new("scenes-before");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        let paths = drawn(&store, &song);
        let scenes = store.scenes_of(&song).unwrap();
        let first = cache::Schema::cache(cache::SCENE_PARTS.name, 1);
        assert!(cache::SCENE_PARTS.reads(first.version));
        let older = super::super::READS[1];
        assert_ne!(older, super::super::VERSION);
        for (k, path) in paths.iter().enumerate() {
            let hash = picture_hash(&std::fs::read(path).unwrap());
            // Nearer to the right: the depth it plays with.
            let near = crate::work::picture::NearMap {
                width: 16,
                height: 9,
                near: (0..16 * 9).map(|i| (i % 16) as u16 * 4000).collect(),
            };
            let meta = format!(
                "made {older}\npicture {hash}\nsplit three 0.3 0.6\nhead 0.4 0.3 0.1 0.2 0.8\npalette 200,10,20,0.6000\n"
            );
            let alphas = image::GrayAlphaImage::from_pixel(8, 4, image::LumaA([0, 255]));
            let plate = image::RgbImage::from_pixel(16, 9, image::Rgb([9, 9, 9]));
            let alphas = png(|c| alphas.write_to(c, image::ImageFormat::Png));
            let plate = png(|c| plate.write_to(c, image::ImageFormat::Png));
            let parts: [&[u8]; 4] = [meta.as_bytes(), &near_png(&near), &alphas, &plate];
            let bytes = cache::frame(b"JDLS", &first, &parts);
            let file = crate::work::scenes::parts_file(path);
            durable::write_atomic(&file, &bytes).unwrap();
            assert!(store.load(path, &hash).is_some(), "scene {k}");
        }
        let nets = ByRed::default();
        assert_eq!(taken_apart(&scenes, &store), Ok(true));
        let took = take_apart(&scenes, &store, &nets, &|| true).unwrap();
        assert_eq!(took, TakenApart::All(vec![None, None]));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 0, "the model not asked");
        let story = prepare(&scenes, None).unwrap();
        for ready in &story.scenes {
            let near = |x: usize| ready.shape[(4 * ready.shape_size.0 as usize + x) * 4];
            assert!(near(70) > near(10) + 150, "{} {}", near(70), near(10));
            // The camera looks at the head the parts name.
            let [[x, y]] = ready.subjects[..] else {
                panic!("one subject: {:?}", ready.subjects);
            };
            assert!((x - 0.45).abs() < 1e-6 && (y - 0.4).abs() < 1e-6);
        }
    }

    #[test]
    fn a_song_s_scenes_are_taken_apart_once_and_made_ready_from_what_is_kept() {
        let dir = jodel_testkit::TempDir::new("scenes");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        // Nothing left for the song: no story.
        assert_eq!(store.scenes_of(&song), None);
        let paths = drawn(&store, &song);
        let scenes = store.scenes_of(&song).expect("the song's scenes");
        let nets = ByRed::default();
        // Not taken apart yet: nothing to make ready.
        assert_eq!(taken_apart(&scenes, &store), Ok(false));
        assert!(prepare(&scenes, None).is_err());
        // No longer wanted: given up before the first picture, nothing
        // derived.
        let given_up = take_apart(&scenes, &store, &nets, &|| false);
        assert_eq!(given_up, Ok(TakenApart::GivenUp));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 0);
        let took = all(take_apart(&scenes, &store, &nets, &|| true));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 2);
        assert!(took.iter().all(Option::is_some));
        assert_eq!(taken_apart(&scenes, &store), Ok(true));
        let story = prepare(&scenes, None).unwrap();
        let [disc, plain] = &story.scenes[..] else {
            panic!("two scenes");
        };
        // The disc in front: nearer than the grey round it (smoothed), the
        // camera drifting to it; the slope of light flat, all far.
        assert_eq!(disc.shape_size, (80, 45));
        let near = |r: &Ready, x: usize, y: usize| r.shape[(y * r.shape_size.0 as usize + x) * 4];
        assert!(near(disc, 30, 22) > 200 && near(disc, 70, 10) < 60);
        assert!(
            disc.subjects.len() == 1 && (disc.subjects[0][0] - 60.0 / 160.0).abs() < 0.05,
            "{:?}",
            disc.subjects
        );
        assert!(near(plain, 40, 22).abs_diff(near(plain, 10, 5)) < 3);
        assert_eq!(disc.span, (0.0, 8.0));
        // Kept beside each picture: taken apart again, the models are not
        // asked again.
        assert!(paths.iter().all(|p| p.with_extension("parts").is_file()));
        let again = all(take_apart(&scenes, &store, &nets, &|| true));
        assert!(again.iter().all(Option::is_none));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 2);
        let ready = prepare(&scenes, None).unwrap();
        assert_eq!(ready.id, story.id);
        for (a, b) in ready.scenes.iter().zip(&story.scenes) {
            assert!(a.shape == b.shape && a.picture == b.picture);
        }
        // A picture drawn again: that scene alone is taken apart again.
        picture(Some(100.0)).save(&paths[1]).unwrap();
        assert_eq!(taken_apart(&scenes, &store), Ok(false));
        let took = all(take_apart(&scenes, &store, &nets, &|| true));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 3);
        assert!(took[0].is_none() && took[1].is_some());
        assert_ne!(prepare(&scenes, None).unwrap().id, story.id);
    }

    #[test]
    fn fixed_preview_prefers_sharp_then_infinisplat_on_last_scene_and_roundtrips_png() {
        let dir = jodel_testkit::TempDir::new("scenes-fixed-preview");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        let paths = drawn(&store, &song);
        let scenes = store.scenes_of(&song).unwrap();

        let one = |hash: &str| Splats {
            picture: hash.into(),
            focal_x: 0.96,
            focal_y: 1.68,
            surface: 1,
            grid: (4, 4),
            means: vec![[0.0, 0.0, 2.0]],
            opacity: vec![1.0],
            scales: vec![[0.01; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]],
            colours: vec![[1, 2, 3]],
        };
        let draw = |s: &Splatted<'_>| {
            let color = match s.maker {
                Maker::Sharp => [255, 10, 20, 255],
                Maker::InfiniSplat => [10, 20, 255, 255],
            };
            Some(image::RgbaImage::from_pixel(4, 3, image::Rgba(color)))
        };

        assert!(fixed_preview(&scenes, &draw).is_none());

        // Only InfiniSplat kept on last scene -> falls back to InfiniSplat.
        let h1 = hash_of(&scenes.scenes[1]).unwrap();
        Maker::InfiniSplat.keep(&paths[1], &one(&h1)).unwrap();
        let preview = fixed_preview(&scenes, &draw).expect("fallback to InfiniSplat");
        assert_eq!(preview.maker, Maker::InfiniSplat);
        assert_eq!(preview.index, 1);
        assert_eq!(preview.of, 2);

        // Once Sharp is also kept on last scene -> fixed_preview deterministically picks Sharp.
        Maker::Sharp.keep(&paths[1], &one(&h1)).unwrap();
        let preview = fixed_preview(&scenes, &draw).expect("prefers Sharp");
        assert_eq!(preview.maker, Maker::Sharp);
        assert_eq!(preview.index, 1);
        assert_eq!(preview.of, 2);

        // PNG encode/decode roundtrip preserves RGBA pixels.
        let encoded = super::super::encode_preview_png(&preview.picture);
        let decoded = super::super::decode_preview_png(&encoded).expect("valid PNG");
        assert_eq!(decoded, *preview.picture);
        assert!(super::super::decode_preview_png(b"not a png").is_none());
    }

    /// When `SCENE_LAYERS` stands (its outputs read for their lengths alone),
    /// `check_owed` reads only each scene's ~200-byte `.parts` header for its
    /// `picture_hash` (never reading PNG bytes). When the manifest is absent
    /// (unadopted legacy folder), it falls back to `hash_of_io` and detects
    /// mutated PNG bytes.
    #[test]
    fn check_owed_uses_parts_header_without_reading_pngs_when_manifest_stands() {
        use crate::store::pieces::{commit, registry::SCENE_LAYERS};

        let dir = jodel_testkit::TempDir::new("scenes-zero-png-read");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let songs = crate::store::song::Songs::open(dir.join("songs"));
        let song_folder = songs.folder(&song).unwrap();
        let store = SceneStore::new(songs);
        let paths = drawn(&store, &song);
        let scenes = store.scenes_of(&song).unwrap();
        let nets = ByRed::default();

        // Take scenes apart, then commit `PICTURES` + `SCENE_LAYERS` manifests
        // (as `Drawing::keep` + `StoryWorker` do) so `SCENE_LAYERS` stands.
        let _ = all(take_apart(&scenes, &store, &nets, &|| true));
        {
            use crate::store::pieces::{check, registry, views::SongWorld};
            let pics = registry::piece(registry::PICTURES);
            let digests = check::digests(pics, &SongWorld::of(&song_folder)).unwrap();
            let mut st = commit::begin(&song_folder, pics, &digests);
            for p in &paths {
                let rel = super::super::kept::relative(&song_folder, p).unwrap();
                st.take(&rel).unwrap();
            }
            st.commit().unwrap();
            assert!(super::super::kept::commit(&song_folder, &paths, None).unwrap());
        }
        assert_eq!(
            check_owed(&scenes).unwrap(),
            Some(ScenesOwed::Gaussians(Maker::Sharp))
        );

        // Overwrite scene 0's PNG with same-length garbage bytes: a read (lengths alone)
        // keeps `SCENE_LAYERS` standing, proving `check_owed` reads `.parts`
        // headers instead of hashing the PNG (still only 3D is owed, never Cut)!
        let orig_len = std::fs::metadata(&paths[0]).unwrap().len() as usize;
        durable::write_atomic(&paths[0], &vec![0xABu8; orig_len]).unwrap();
        assert_eq!(
            check_owed(&scenes).unwrap(),
            Some(ScenesOwed::Gaussians(Maker::Sharp)),
            "standing SCENE_LAYERS must avoid reading PNG bytes"
        );

        // Removing the SCENE_LAYERS manifest drops back to unadopted legacy
        // verification (`hash_of_io`), which hashes the PNG and detects the mismatch.
        commit::remove(&song_folder, SCENE_LAYERS).unwrap();
        assert_eq!(
            check_owed(&scenes).unwrap(),
            Some(ScenesOwed::Cut),
            "unadopted folder must fall back to hashing PNGs"
        );
    }
}
