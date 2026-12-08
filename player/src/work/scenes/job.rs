//! A song's scenes taken apart ([`take_apart`]): each picture's parts
//! derived ([`SceneNets`]: the depth model on the GPU and the face
//! detector, [`super::GpuNets`]'s) and kept, as the last step of the song's story
//! in its preparation (`crate::work::story::worker`); then, as the song
//! plays, made ready for the backdrop from what is kept ([`prepare`],
//! each scene's texels, on the processor alone).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use image::RgbImage;
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::Depth;

use super::derive::{derive, Derived};
use super::splats::{self, Maker, Splats};
use super::{picture_hash, Face, Ready, Scene, SceneStore, Scenes, Story};

/// What derives a scene's parts: the depth model on the GPU (or a
/// stand-in), as the caller holds it, and the face detector.
pub trait SceneNets {
    /// The depth of `picture`.
    fn depth(&self, picture: &Rgb) -> Result<Depth, String>;
    /// The faces on `picture`, the surest first.
    fn faces(&self, picture: &RgbImage) -> Vec<Face>;
}

/// What makes a scene's 3D Gaussians (UniDepth and Flash3D on the GPU, or
/// a stand-in). Who holds one owes Gaussians for every picture: a caller
/// without their models passes none ([`take_apart`]).
pub trait SplatNets {
    /// The Gaussians of `picture` (its file's `hash`).
    fn splats(&self, picture: &Rgb, hash: &str) -> Result<Splats, String>;
}
/// How long deriving a scene's parts took, step by step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Took {
    /// Its depth, on the GPU.
    pub depth: Duration,
    /// Its faces, heads and the nearness smoothed.
    pub faces: Duration,
    /// Its 3D Gaussians, on the GPU.
    pub splats: Duration,
}

impl Took {
    /// All of it.
    pub fn total(&self) -> Duration {
        self.depth + self.faces + self.splats
    }
}

impl fmt::Display for Took {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        write!(
            f,
            "{:.0} ms (depth {:.0}, faces {:.0}, Gaussians {:.0})",
            ms(self.total()),
            ms(self.depth),
            ms(self.faces),
            ms(self.splats)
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

/// Whether every one of `scenes` has its parts kept in `store` (each
/// picture read for its hash): the story made. Its Gaussians are not
/// asked for here ([`owed`]): a story is never held back for them.
pub fn taken_apart(scenes: &Scenes, store: &SceneStore) -> Result<bool, String> {
    for scene in &scenes.scenes {
        if store.load(&scene.picture, &hash_of(scene)?).is_none() {
            return Ok(false);
        }
    }
    Ok(true)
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
/// by each model making them ([`Maker::ALL`]); each
/// picture's bytes read once for its hash, each Gaussians' file only for
/// its head. A picture that cannot be read counts as none made.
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
    crate::core::GaussiansTold {
        scenes: scenes.scenes.len(),
        made,
        latest: None,
    }
}

/// A scene's Gaussians just made and kept by a maker, as they are handed
/// on scene by scene while a story's are made ([`take_apart`],
/// [`super::camera::make_gaussians`]): for the queue's preview of them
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
/// their SHARP Gaussians (each scene's time a [`std::time::Duration`]).
#[derive(Clone, Debug, PartialEq)]
pub enum TakenApart<T = Took> {
    /// Every scene: how long deriving each took (none: kept already).
    All(Vec<Option<T>>),
    /// Given up, no longer wanted (what is kept stays).
    GivenUp,
}

/// `scenes` taken apart: each one's parts not kept in `store` derived by
/// `nets` and kept, and its Gaussians not kept made by `splats` where
/// there are (none: their models not there), while `still` says they are
/// wanted (asked before each picture: what is kept stays, so a story given
/// up goes on from there the next time); each scene's Gaussians handed to
/// `made` once kept. Gaussians that cannot be made
/// or kept (a damaged checkpoint, too little memory, a full disk) are said
/// in the trace and not asked for again in this call: the scenes are made
/// without them.
pub fn take_apart(
    scenes: &Scenes,
    store: &SceneStore,
    nets: &dyn SceneNets,
    mut splats: Option<&dyn SplatNets>,
    still: &dyn Fn() -> bool,
    made: &mut OnSplatted<'_>,
) -> Result<TakenApart, String> {
    let mut took = Vec::new();
    let of = scenes.scenes.len();
    for (index, scene) in scenes.scenes.iter().enumerate() {
        let (hash, picture) = picture_of(scene)?;
        let parts = store.load(&scene.picture, &hash).is_some();
        let owed = splats.is_some() && Maker::Flash3d.owed(&scene.picture, &hash);
        if parts && !owed {
            took.push(None);
            continue;
        }
        if !still() {
            return Ok(TakenApart::GivenUp);
        }
        let mut t = Took::default();
        if !parts {
            let (parts, took) = derive(&picture, hash.clone(), nets)?;
            store.keep(&scene.picture, &parts)?;
            commit_parts(scenes)?;
            t = took;
        }
        if let Some(nets) = splats.filter(|_| owed) {
            let started = std::time::Instant::now();
            let (w, h) = picture.dimensions();
            let rgb = Rgb::new(w as usize, h as usize, picture.into_raw());
            let kept = nets.splats(&rgb, &hash).and_then(|s| {
                splats::keep(&scene.picture, &s)?;
                Ok(s)
            });
            match kept {
                Ok(s) => {
                    commit_gaussians(Maker::Flash3d, scenes);
                    let picture = RgbImage::from_raw(w, h, rgb.data).expect("its own pixels");
                    made(Splatted {
                        maker: Maker::Flash3d,
                        index,
                        of,
                        picture: &picture,
                        splats: &s,
                    });
                }
                Err(why) => {
                    crate::trace::note(format_args!("scenes: no Gaussians kept: {why}"));
                    splats = None;
                }
            }
            t.splats = started.elapsed();
        }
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
/// `scenes` made ready for the backdrop from their parts kept in `store`;
/// it fails on a scene whose parts are not kept (not taken apart yet).
pub fn prepare(scenes: &Scenes, store: &SceneStore) -> Result<Arc<Story>, String> {
    let (mut ready, mut hashes, mut sources) = (Vec::new(), Vec::new(), Vec::new());
    for scene in &scenes.scenes {
        let (hash, picture) = picture_of(scene)?;
        let parts: Derived = store
            .load(&scene.picture, &hash)
            .ok_or_else(|| format!("{}: not taken apart", scene.picture.display()))?;
        ready.push(Ready::new((scene.start, scene.end), &picture, &parts));
        sources.push((scene.picture.clone(), hash.clone()));
        hashes.push(hash);
    }
    // Their Gaussians read as the backdrop comes to each scene, every
    // maker's.
    let story = Maker::ALL
        .iter()
        .fold(Story::new(&hashes, ready), |story, &maker| {
            story.with_clouds(super::clouds::Clouds::of_maker(maker, sources.clone()))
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
    use std::path::{Path, PathBuf};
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
        let took = take_apart(&scenes, &store, &nets, None, &|| true, &mut |_| ()).unwrap();
        assert_eq!(took, TakenApart::All(vec![None, None]));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 0, "the model not asked");
        let story = prepare(&scenes, &store).unwrap();
        for ready in &story.scenes {
            let near = |x: usize| ready.shape[(4 * ready.shape_size.0 as usize + x) * 4];
            assert!(near(70) > near(10) + 150, "{} {}", near(70), near(10));
            // The camera drifts to the head the parts name.
            assert!((ready.focus[0] - 0.45).abs() < 1e-6 && (ready.focus[1] - 0.4).abs() < 1e-6);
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
        assert!(prepare(&scenes, &store).is_err());
        // No longer wanted: given up before the first picture, nothing
        // derived.
        let given_up = take_apart(&scenes, &store, &nets, None, &|| false, &mut |_| ());
        assert_eq!(given_up, Ok(TakenApart::GivenUp));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 0);
        let took = all(take_apart(
            &scenes,
            &store,
            &nets,
            None,
            &|| true,
            &mut |_| (),
        ));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 2);
        assert!(took.iter().all(Option::is_some));
        assert_eq!(taken_apart(&scenes, &store), Ok(true));
        let story = prepare(&scenes, &store).unwrap();
        let [disc, plain] = &story.scenes[..] else {
            panic!("two scenes");
        };
        // The disc in front: nearer than the grey round it (smoothed), the
        // camera drifting to it; the slope of light flat, all far.
        assert_eq!(disc.shape_size, (80, 45));
        let near = |r: &Ready, x: usize, y: usize| r.shape[(y * r.shape_size.0 as usize + x) * 4];
        assert!(near(disc, 30, 22) > 200 && near(disc, 70, 10) < 60);
        assert!(
            (disc.focus[0] - 60.0 / 160.0).abs() < 0.05,
            "{:?}",
            disc.focus
        );
        assert!(near(plain, 40, 22).abs_diff(near(plain, 10, 5)) < 3);
        assert_eq!(disc.span, (0.0, 8.0));
        // Kept beside each picture: taken apart again, the models are not
        // asked again.
        assert!(paths.iter().all(|p| p.with_extension("parts").is_file()));
        let again = all(take_apart(
            &scenes,
            &store,
            &nets,
            None,
            &|| true,
            &mut |_| (),
        ));
        assert!(again.iter().all(Option::is_none));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 2);
        let ready = prepare(&scenes, &store).unwrap();
        assert_eq!(ready.id, story.id);
        for (a, b) in ready.scenes.iter().zip(&story.scenes) {
            assert!(a.shape == b.shape && a.picture == b.picture);
        }
        // A picture drawn again: that scene alone is taken apart again.
        picture(Some(100.0)).save(&paths[1]).unwrap();
        assert_eq!(taken_apart(&scenes, &store), Ok(false));
        let took = all(take_apart(
            &scenes,
            &store,
            &nets,
            None,
            &|| true,
            &mut |_| (),
        ));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 3);
        assert!(took[0].is_none() && took[1].is_some());
        assert_ne!(prepare(&scenes, &store).unwrap().id, story.id);
    }

    /// A Gaussian a picture; the calls counted.
    #[derive(Default)]
    struct OneSplat {
        calls: AtomicUsize,
    }

    impl SplatNets for OneSplat {
        fn splats(&self, _picture: &Rgb, hash: &str) -> Result<Splats, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Splats {
                picture: hash.into(),
                focal_x: 1.0,
                focal_y: 1.5,
                surface: 1,
                grid: (4, 4),
                means: vec![[0.0, 0.0, 2.0]],
                opacity: vec![1.0],
                scales: vec![[0.01; 3]],
                rotations: vec![[1.0, 0.0, 0.0, 0.0]],
                colours: vec![[200, 10, 20]],
            })
        }
    }

    /// Gaussians that cannot be made; the calls counted.
    #[derive(Default)]
    struct NoSplats {
        calls: AtomicUsize,
    }

    impl SplatNets for NoSplats {
        fn splats(&self, _: &Rgb, _: &str) -> Result<Splats, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err("out of memory".into())
        }
    }
    /// Gaussians where there are nets for them: parts kept before are not
    /// derived again, the Gaussians are made once a picture and kept beside
    /// it; a picture drawn again gets both anew. Owed only while they are
    /// not kept; the story made (its parts) whatever they are.
    #[test]
    fn gaussians_are_made_once_beside_each_picture_where_there_are_nets() {
        let dir = jodel_testkit::TempDir::new("scenes-splats");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        let paths = drawn(&store, &song);
        let scenes = store.scenes_of(&song).unwrap();
        let (nets, splat) = (ByRed::default(), OneSplat::default());
        // Taken apart without them: made, Gaussians owed.
        all(take_apart(
            &scenes,
            &store,
            &nets,
            None,
            &|| true,
            &mut |_| (),
        ));
        assert_eq!(taken_apart(&scenes, &store), Ok(true));
        assert_eq!(owed(Maker::Flash3d, &scenes), Ok(true));
        // Each scene's handed on as it is kept: whose, which of how many,
        // of its picture.
        let mut handed = Vec::new();
        let mut made = |s: Splatted<'_>| {
            handed.push((
                s.maker,
                s.index,
                s.of,
                s.picture.dimensions(),
                s.splats.count(),
            ));
        };
        let took = all(take_apart(
            &scenes,
            &store,
            &nets,
            Some(&splat),
            &|| true,
            &mut made,
        ));
        assert_eq!(
            handed,
            [0, 1].map(|k| (Maker::Flash3d, k, 2, (160, 90), 1)),
            "each scene's Gaussians handed on once"
        );
        assert!(took.iter().all(Option::is_some));
        assert_eq!(nets.calls.load(Ordering::SeqCst), 2, "the parts kept");
        assert_eq!(splat.calls.load(Ordering::SeqCst), 2);
        assert_eq!(owed(Maker::Flash3d, &scenes), Ok(false));
        for path in &paths {
            let hash = picture_hash(&std::fs::read(path).unwrap());
            let kept = splats::splats_kept(path, &hash).expect("kept beside it");
            assert_eq!((kept.count(), kept.colours[0]), (1, [200, 10, 20]));
        }
        // Again: nothing made.
        let again = all(take_apart(
            &scenes,
            &store,
            &nets,
            Some(&splat),
            &|| true,
            &mut |_| (),
        ));
        assert!(again.iter().all(Option::is_none));
        assert_eq!(splat.calls.load(Ordering::SeqCst), 2);
        // A picture drawn again: its parts and its Gaussians anew.
        picture(Some(100.0)).save(&paths[1]).unwrap();
        let took = all(take_apart(
            &scenes,
            &store,
            &nets,
            Some(&splat),
            &|| true,
            &mut |_| (),
        ));
        assert!(took[0].is_none() && took[1].is_some());
        assert_eq!(nets.calls.load(Ordering::SeqCst), 3);
        assert_eq!(splat.calls.load(Ordering::SeqCst), 3);
    }

    /// Gaussians that cannot be made: the parts still kept and the story
    /// made, the failure asked once in the call, no error.
    #[test]
    fn gaussians_that_cannot_be_made_hold_nothing_back() {
        let dir = jodel_testkit::TempDir::new("scenes-no-splats");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        drawn(&store, &song);
        let scenes = store.scenes_of(&song).unwrap();
        let (nets, splat) = (ByRed::default(), NoSplats::default());
        let took = all(take_apart(
            &scenes,
            &store,
            &nets,
            Some(&splat),
            &|| true,
            &mut |_| (),
        ));
        assert!(took.iter().all(Option::is_some));
        assert_eq!(splat.calls.load(Ordering::SeqCst), 1, "asked once");
        assert_eq!(taken_apart(&scenes, &store), Ok(true));
        assert_eq!(owed(Maker::Flash3d, &scenes), Ok(true));
    }
}
