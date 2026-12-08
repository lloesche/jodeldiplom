//! The queue's preview of a scene's Gaussians ([`super::preview`]): its
//! camera ([`PREVIEW_CAMERA`]) looks down on the scene from its right,
//! pulled back so the picture's middle depth is all in the frame; and on
//! the GPU the preview is the Story tab's viewer's frame at that camera,
//! pixel for pixel, on a wall of Gaussians and on a real song's scenes of
//! every maker (the player's data folder's first story with them all, or
//! the song's folder `JODEL_STORY_SONG` names; each kept where
//! `JODEL_SAVE_FRAMES` names a folder).

use std::sync::Arc;

use super::preview::{draw, size_of};
use super::splats::SplatCamera;
use super::tests_viewer::{
    no_gaussians, offscreen, pattern, shown, story_of, story_song, wall, wall_splats, Shown,
};
use super::viewer::drawn;
use crate::core::story_tab::{StoryTab, PREVIEW_CAMERA};
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{Ready, Splatted};

/// Where the camera is in the scene.
fn eye(c: &SplatCamera) -> [f32; 3] {
    let t = [c.rows[0][3], c.rows[1][3], c.rows[2][3]];
    [0, 1, 2].map(|k| -(0..3).map(|r| c.rows[r][k] * t[r]).sum::<f32>())
}

/// The share of `cloud`'s Gaussians whose middles `camera` sees inside its
/// frame (its texture is the window's frame: [`super::splats::texture_size`]).
fn in_frame(cloud: &Cloud, camera: &SplatCamera) -> f32 {
    let (w, h) = (camera.size[0] as f32, camera.size[1] as f32);
    let inside = (cloud.splats.iter())
        .filter(|g| {
            let p = [0, 1, 2].map(|r| {
                let row = camera.rows[r];
                row[0] * g.mean[0] + row[1] * g.mean[1] + row[2] * g.mean[2] + row[3]
            });
            let u = camera.k[0] * p[0] / p[2] + camera.k[2];
            let v = camera.k[1] * p[1] / p[2] + camera.k[3];
            p[2] > 0.0 && (0.0..=w).contains(&u) && (0.0..=h).contains(&v)
        })
        .count();
    inside as f32 / cloud.splats.len().max(1) as f32
}

/// The farthest the preview frames a scene whole, a share of its middle
/// depth: the far wall of
/// [`the_preview_camera_looks_down_from_the_right_at_the_whole_scene`].
const FRAMED: f32 = 1.6;

/// `cloud`'s Gaussians no farther than `most` of its middle depth.
fn within(cloud: &Cloud, most: f32) -> Cloud {
    Cloud {
        splats: (cloud.splats.iter())
            .filter(|g| g.mean[2] <= most * cloud.middle)
            .copied()
            .collect(),
        ..cloud.clone()
    }
}

/// The preview's camera for `cloud` of a picture of `size`, as the viewer
/// frames it.
fn camera_of(cloud: &Arc<Cloud>, size: (u32, u32)) -> SplatCamera {
    let tab = StoryTab {
        camera: PREVIEW_CAMERA,
        ..StoryTab::default()
    };
    let picture = image::RgbImage::new(size.0, size.1);
    let scene = Ready::flat((0.0, 1.0), &picture);
    let (_, splats) = drawn(&tab, &scene, Some(cloud), size_of(size));
    splats.expect("drawn from the Gaussians").camera
}

/// The preview's camera, maths alone: above the scene (its y is down) and
/// to its right, twice the middle depth from the point it turns about,
/// looking down and back to the left at it; a scene of three walls (the
/// middle depth, a nearer one at 0.6 of it, a farther at 1.6) seen whole,
/// every Gaussian of each inside the frame.
#[test]
fn the_preview_camera_looks_down_from_the_right_at_the_whole_scene() {
    let size = (192u32, 112u32);
    let rgb = pattern(size);
    let focal = [0.96, 0.96 * 192.0 / 112.0];
    let middle = 5.0;
    let mid = Arc::new(wall(&rgb, size, (focal, middle, 0)));
    let camera = camera_of(&mid, size);
    let at = eye(&camera);
    let pivot = [0.0, 0.0, mid.middle];
    let away = ((0..3).map(|k| (at[k] - pivot[k]).powi(2)).sum::<f32>()).sqrt();
    assert!(
        (away - 2.0 * mid.middle).abs() < 1e-3 * mid.middle,
        "{away}"
    );
    let (yaw, pitch) = (
        PREVIEW_CAMERA.yaw.to_radians(),
        PREVIEW_CAMERA.pitch.to_radians(),
    );
    assert!(at[0] > 0.0 && at[1] < 0.0, "above and to the right: {at:?}");
    assert!(
        (-at[1] / away - pitch.sin()).abs() < 1e-4,
        "tipped down by its pitch"
    );
    assert!(
        (at[0] / (away * pitch.cos()) - yaw.sin()).abs() < 1e-4,
        "turned by its yaw"
    );
    let look = camera.rows[2];
    assert!(
        look[1] > 0.0 && look[0] < 0.0,
        "looking down and to the left: {look:?}"
    );
    for (name, depth) in [("near", 0.6), ("middle", 1.0), ("far", 1.6)] {
        let layer = wall(&rgb, size, (focal, middle * depth, 0));
        let share = in_frame(&layer, &camera);
        println!("{name}: {:.1} % in frame", 100.0 * share);
        assert_eq!(share, 1.0, "the {name} wall whole in the frame");
    }
}

/// `image` as a frame read back.
fn shown_of(image: &image::RgbaImage) -> Shown {
    let rgb: Vec<[u8; 3]> = image.pixels().map(|p| [p[0], p[1], p[2]]).collect();
    Shown {
        luma: (rgb.iter())
            .map(|c| 0.2126 * f32::from(c[0]) + 0.7152 * f32::from(c[1]) + 0.0722 * f32::from(c[2]))
            .collect(),
        rgb,
        size: image.dimensions(),
    }
}

/// The mean difference of brightness between two frames of a size.
fn apart(a: &Shown, b: &Shown) -> f32 {
    assert_eq!(a.size, b.size);
    let sum: f32 = a.luma.iter().zip(&b.luma).map(|(x, y)| (x - y).abs()).sum();
    sum / a.luma.len() as f32
}

/// On the GPU, a wall of Gaussians made of a picture: the preview is the
/// viewer's frame at [`PREVIEW_CAMERA`] (within a hundredth of a level on
/// average), its picture's shape [`size_of`] wide; the picture behind at
/// half its size leaves the frame's corners black.
#[test]
fn the_preview_is_the_viewer_s_frame_at_its_camera() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let size = (192u32, 112u32);
    let rgb = pattern(size);
    let focal = [0.96, 0.96 * 192.0 / 112.0];
    let splats = wall_splats(&rgb, size, (focal, 5.0, 24));
    let picture = image::RgbImage::from_fn(size.0, size.1, |x, y| {
        image::Rgb(rgb[(y * size.0 + x) as usize])
    });
    let made = Splatted {
        maker: Maker::Sharp,
        index: 0,
        of: 1,
        picture: &picture,
        splats: &splats,
    };
    let preview = shown_of(&draw(&mut gpu, &made).expect("drawn"));
    let window = size_of(size);
    assert_eq!(preview.size, window);
    let story = story_of(&rgb, size);
    let cloud = Arc::new(wall(&rgb, size, (focal, 5.0, 24)));
    let viewer = shown(&mut gpu, (&story, 0), Some(&cloud), PREVIEW_CAMERA, window);
    preview.keep("preview-wall");
    viewer.keep("preview-wall-viewer");
    let off = apart(&preview, &viewer);
    assert!(off < 0.01, "{off}");
    let corner = preview.rgb[0];
    assert!(
        corner.iter().all(|&c| c < 8),
        "black past the picture: {corner:?}"
    );
    let middle = preview.luma[(window.1 / 2 * window.0 + window.0 / 2) as usize];
    assert!(middle > 20.0, "the scene in the middle: {middle}");
}

/// A real song's story (`super::tests_viewer::story_song`): for each
/// maker, the first scene it made Gaussians for, its preview drawn from its picture and
/// its Gaussians as the worker holds them (the file read here as the worker
/// made it) is the viewer's frame at [`PREVIEW_CAMERA`] of the same scene
/// read as the Story tab reads it (within half a level on average), and
/// sees all but a thousandth of its Gaussians up to [`FRAMED`] of the
/// middle depth. Kept where frames are kept: `preview-<maker>-scene<N>`.
///
/// Not every Gaussian: the camera looks down from the right at the middle
/// depth, so what lies far behind it (a sky, a far wall) leaves the frame
/// at its top and right though it is in the picture. On the first song
/// tried with all three makers' (2026-12-08) SHARP put 40 % of its
/// Gaussians past 1.6 of the middle depth (out to 27 times it), 31 % in
/// all out of the frame, Flash3D 3 %, InfiniSplat (its depth held nearer)
/// none; every one nearer was in the frame. The bar it had, all but a
/// hundredth of them all, holds for none but Flash3D's on a near scene:
/// it took Flash3D's ring past the picture to be all that leaves.
#[test]
fn a_real_scene_s_preview_is_the_viewer_s_frame_for_each_maker() {
    let Some(folder) = story_song() else {
        return;
    };
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let inspected = crate::work::story::inspect::inspect(&folder).expect("the story read");
    let story = &inspected.story;
    let dir = folder.join(crate::store::song::SCENES);
    let scenes = crate::work::scenes::Scenes::read(&dir).expect("its scenes");
    for maker in Maker::ALL {
        let found = (scenes.scenes.iter().enumerate()).find_map(|(index, scene)| {
            let bytes = std::fs::read(&scene.picture).ok()?;
            let hash = crate::work::scenes::picture_hash(&bytes);
            let splats = maker.kept(&scene.picture, &hash)?;
            let picture = image::load_from_memory(&bytes).ok()?.to_rgb8();
            Some((index, picture, splats))
        });
        let Some((index, picture, splats)) = found else {
            no_gaussians(maker, &folder);
            continue;
        };
        let made = Splatted {
            maker,
            index,
            of: scenes.scenes.len(),
            picture: &picture,
            splats: &splats,
        };
        let started = std::time::Instant::now();
        let preview = shown_of(&draw(&mut gpu, &made).expect("drawn"));
        let took = started.elapsed();
        let clouds = (inspected.clouds(maker, crate::work::scenes::clouds::Form::Drawn))
            .expect("its Gaussians read");
        clouds.want(Some(index));
        let since = std::time::Instant::now();
        let cloud = loop {
            match clouds.read_as(index) {
                Some(read) => break read.expect("kept"),
                None if since.elapsed().as_secs() > 120 => panic!("not read in 2 minutes"),
                None => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        };
        clouds.want(None);
        let window = size_of(picture.dimensions());
        let viewer = shown(
            &mut gpu,
            (story, index),
            Some(&cloud),
            PREVIEW_CAMERA,
            window,
        );
        let label = format!("{maker:?}").to_lowercase();
        preview.keep(&format!("preview-{label}-scene{index}"));
        viewer.keep(&format!("preview-{label}-scene{index}-viewer"));
        let off = apart(&preview, &viewer);
        let camera = camera_of(&cloud, picture.dimensions());
        let seen = in_frame(&cloud, &camera);
        let framed = in_frame(&within(&cloud, FRAMED), &camera);
        println!(
            "{maker:?} scene {index}: {} Gaussians, {:.1} % in the frame ({:.2} % of those \
             within {FRAMED} of the middle depth), drawn in {:.0} ms, {off:.3} of 255 from the \
             viewer's",
            cloud.splats.len(),
            100.0 * seen,
            100.0 * framed,
            took.as_secs_f64() * 1000.0
        );
        assert!(off < 0.5, "{maker:?}: {off}");
        assert!(framed > 0.999, "{maker:?}: {framed}");
    }
}
