//! The Story tab's viewer on the GPU ([`super::viewer::drawn`] through the
//! backdrop's passes, as the window draws it): the Gaussians drawn and
//! the picture drawn alone in the same frame are found where each other
//! are, tile by tile (a zoom between them moves the outer tiles apart, a
//! slide moves them all), at rest and moved in. Where `JODEL_SAVE_FRAMES`
//! names a folder, each frame drawn is kept there as a PNG.

use std::sync::Arc;

use super::scenes::{SceneFrame, Source};
use super::viewer::drawn;
use super::{Cue, Visualiser};
use crate::core::karaoke::Backdrop;
use crate::core::story_tab::{Orbit, StoryTab};
use crate::gui::present::Offscreen;
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::splats::{Maker, Splats};
use crate::work::scenes::{Ready, Story};

/// An offscreen GPU paired with its process-level [`jodel_testkit::GpuTurn`]
/// (dropped after the GPU).
pub(super) struct HeldOffscreen {
    gpu: Offscreen,
    _turn: jodel_testkit::GpuTurn,
}

impl std::ops::Deref for HeldOffscreen {
    type Target = Offscreen;

    fn deref(&self) -> &Offscreen {
        &self.gpu
    }
}

impl std::ops::DerefMut for HeldOffscreen {
    fn deref_mut(&mut self) -> &mut Offscreen {
        &mut self.gpu
    }
}

/// The GPU drawing offscreen (none: skipped, or failed where
/// `JODEL_REQUIRE_GPU=1` asks for one).
pub(super) fn offscreen() -> Option<HeldOffscreen> {
    let turn = jodel_testkit::gpu_turn();
    match Offscreen::new(false) {
        Ok(gpu) => Some(HeldOffscreen { gpu, _turn: turn }),
        Err(e) => {
            drop(turn);
            jodel_testkit::needs::no_gpu(e);
            None
        }
    }
}

/// A real song's story with every maker's Gaussians kept for one of its
/// scenes: the song's folder `JODEL_STORY_SONG` names, else the first such
/// in the player's data folder (none: skipped, or failed where
/// `JODEL_REQUIRE_MODELS=1` asks for one: `jodel_testkit::needs::song`).
pub(super) fn story_song() -> Option<std::path::PathBuf> {
    let what = "a story with every maker's Gaussians kept for a scene";
    jodel_testkit::needs::song("JODEL_STORY_SONG", what, |folder| {
        let dir = folder.join(crate::store::song::SCENES);
        let Some(scenes) = crate::work::scenes::Scenes::read(&dir) else {
            return false;
        };
        Maker::ALL.iter().all(|maker| {
            scenes.scenes.iter().any(|scene| {
                let Ok(bytes) = std::fs::read(&scene.picture) else {
                    return false;
                };
                let hash = crate::work::scenes::picture_hash(&bytes);
                maker.kept(&scene.picture, &hash).is_some()
            })
        })
    })
}

/// A maker with no Gaussians kept for the story `folder`'s scenes (one
/// `JODEL_STORY_SONG` names): skipped, or failed where
/// `JODEL_REQUIRE_MODELS=1` asks for every one.
pub(super) fn no_gaussians(maker: Maker, folder: &std::path::Path) {
    jodel_testkit::needs::missing(
        format!("{maker:?}'s Gaussians for a scene of {}", folder.display()),
        "the player makes them of each scene of a story it prepares",
    );
}

/// A frame's brightness a pixel, and its size.
pub(super) struct Shown {
    pub(super) luma: Vec<f32>,
    pub(super) rgb: Vec<[u8; 3]>,
    pub(super) size: (u32, u32),
}

/// Scene `index` of `story` as the viewer draws it at `camera` in a
/// `window` of pixels: from `cloud`, or as its picture alone (none).
pub(super) fn shown(
    gpu: &mut Offscreen,
    (story, index): (&Arc<Story>, usize),
    cloud: Option<&Arc<Cloud>>,
    camera: Orbit,
    window: (u32, u32),
) -> Shown {
    let tab = StoryTab {
        camera,
        ..StoryTab::default()
    };
    let (picture, splats) = drawn(&tab, &story.scenes[index], cloud, window);
    let base = Visualiser::default().step(&Cue::default(), window, 1.0 / 60.0);
    let frame = super::BackdropFrame {
        scene: Some(SceneFrame {
            story: Arc::clone(story),
            drawn: (index, picture),
            next: None,
            splats,
            next_cloud: None,
            source: Source {
                asked: Backdrop(Maker::ALL[0]),
                cover: None,
            },
            waits: None,
            as_picture: true,
        }),
        ..base
    };
    // The Gaussians come over a share a frame, drawn once all are there:
    // frames enough for them, and one more.
    let bytes = cloud.map_or(0, |c| std::mem::size_of_val(&c.splats[..]));
    let mut words = Vec::new();
    for _ in 0..bytes / super::splats::gpu::SHARE + 3 {
        gpu.set_backdrop(Some(&frame), window.0, window.1);
        words = gpu.show_frame(window.0, window.1).expect("a frame");
    }
    let rgb: Vec<[u8; 3]> = (words.iter())
        .map(|&p| [(p >> 16) as u8, (p >> 8) as u8, p as u8])
        .collect();
    Shown {
        luma: rgb
            .iter()
            .map(|c| 0.2126 * f32::from(c[0]) + 0.7152 * f32::from(c[1]) + 0.0722 * f32::from(c[2]))
            .collect(),
        rgb,
        size: window,
    }
}

/// The most a move may differ by and still match about as well as the
/// best move's `best`: a tenth more, and half a level of brightness of 255
/// (one GPU's rounding against another's, on a square that hardly differs
/// from itself moved along a stripe).
fn near_best(best: f32) -> f32 {
    best * 1.1 + 0.5
}

impl Shown {
    /// Kept as `<name>.png` in the folder `JODEL_SAVE_FRAMES` names, if it
    /// names one.
    pub(super) fn keep(&self, name: &str) {
        let Some(dir) = std::env::var_os("JODEL_SAVE_FRAMES") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let (w, h) = self.size;
        let image =
            image::RgbImage::from_fn(w, h, |x, y| image::Rgb(self.rgb[(y * w + x) as usize]));
        let png = crate::work::picture::codec::png(|c| image.write_to(c, image::ImageFormat::Png));
        durable::write_atomic(&dir.join(format!("{name}.png")), &png).expect("the frame kept");
    }

    /// Where the square of `side` pixels at `at` (its top left) is found
    /// in `other`, moved by up to `reach` pixels each way: the shortest
    /// move that matches it about as well as the best (the mean difference
    /// of brightness: [`near_best`]). None where the square is too plain
    /// to place (its brightness spread under 6 of 255).
    fn found_in(&self, other: &Shown, at: (i32, i32), side: i32, reach: i32) -> Option<(i32, i32)> {
        let w = self.size.0 as i32;
        let px = |s: &Shown, x: i32, y: i32| s.luma[(y * w + x) as usize];
        let n = (side * side) as f32;
        let cells = || (0..side).flat_map(|j| (0..side).map(move |i| (at.0 + i, at.1 + j)));
        let mean = cells().map(|(x, y)| px(self, x, y)).sum::<f32>() / n;
        let spread = (cells()
            .map(|(x, y)| (px(self, x, y) - mean).powi(2))
            .sum::<f32>()
            / n)
            .sqrt();
        if spread < 6.0 {
            return None;
        }
        let moves = self.moves_in(other, at, side, reach);
        let best = moves.iter().map(|m| m.0).fold(f32::INFINITY, f32::min);
        // Along a stripe the matches are about as good for pixels on end,
        // and which wins is the GPU's rounding: of the moves about as good as
        // the best, the shortest.
        (moves.iter())
            .filter(|m| m.0 <= near_best(best))
            .map(|m| m.1)
            .min_by_key(|&(dx, dy)| dx.abs().max(dy.abs()))
    }

    /// How well the square of `side` pixels at `at` (its top left) matches
    /// `other` moved by each of up to `reach` pixels each way: the mean
    /// difference of brightness, with the move.
    fn moves_in(
        &self,
        other: &Shown,
        at: (i32, i32),
        side: i32,
        reach: i32,
    ) -> Vec<(f32, (i32, i32))> {
        let w = self.size.0 as i32;
        let px = |s: &Shown, x: i32, y: i32| s.luma[(y * w + x) as usize];
        let n = (side * side) as f32;
        (-reach..=reach)
            .flat_map(|dy| (-reach..=reach).map(move |dx| (dx, dy)))
            .map(|(dx, dy)| {
                let d = (0..side)
                    .flat_map(|j| (0..side).map(move |i| (at.0 + i, at.1 + j)))
                    .map(|(x, y)| (px(self, x, y) - px(other, x + dx, y + dy)).abs())
                    .sum::<f32>()
                    / n;
                (d, (dx, dy))
            })
            .collect()
    }

    /// Where each of a grid of `across` × `down` squares of `side` pixels
    /// (clear of the edges by `reach`) is found in `other` ([`found_in`]),
    /// with its square's middle; those too plain left out.
    ///
    /// [`found_in`]: Shown::found_in
    fn tiles_in(
        &self,
        other: &Shown,
        (across, down): (i32, i32),
        side: i32,
        reach: i32,
    ) -> Vec<((i32, i32), (i32, i32))> {
        let (w, h) = (self.size.0 as i32, self.size.1 as i32);
        let mut out = Vec::new();
        for j in 0..down {
            for i in 0..across {
                let x = reach + (w - 2 * reach - side) * i / (across - 1).max(1);
                let y = reach + (h - 2 * reach - side) * j / (down - 1).max(1);
                if let Some(moved) = self.found_in(other, (x, y), side, reach) {
                    out.push(((x + side / 2, y + side / 2), moved));
                }
            }
        }
        out
    }

    /// The mean difference of brightness from `other` over the window less
    /// a `margin` of pixels.
    fn differs(&self, other: &Shown, margin: u32) -> f32 {
        let (w, h) = self.size;
        let (mut sum, mut n) = (0.0, 0.0);
        for y in margin..h - margin {
            for x in margin..w - margin {
                let i = (y * w + x) as usize;
                sum += (self.luma[i] - other.luma[i]).abs();
                n += 1.0;
            }
        }
        sum / n
    }

    /// The mean difference of brightness from `was` enlarged by `zoom`
    /// about the window's middle (read between its pixels), over the
    /// window's middle half each way.
    fn differs_enlarged(&self, was: &Shown, zoom: f32) -> f32 {
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let read = |x: f32, y: f32| {
            let (x0, y0) = (x.floor().max(0.0), y.floor().max(0.0));
            let (fx, fy) = (x - x0, y - y0);
            let at = |i: f32, j: f32| was.luma[(j.min(h - 1.0) * w + i.min(w - 1.0)) as usize];
            (at(x0, y0) * (1.0 - fx) + at(x0 + 1.0, y0) * fx) * (1.0 - fy)
                + (at(x0, y0 + 1.0) * (1.0 - fx) + at(x0 + 1.0, y0 + 1.0) * fx) * fy
        };
        let (mut sum, mut n) = (0.0, 0.0);
        for y in (h * 0.25) as u32..(h * 0.75) as u32 {
            for x in (w * 0.25) as u32..(w * 0.75) as u32 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let from = (
                    w / 2.0 + (px - w / 2.0) / zoom - 0.5,
                    h / 2.0 + (py - h / 2.0) / zoom - 0.5,
                );
                sum += (self.luma[(y * self.size.0 + x) as usize] - read(from.0, from.1)).abs();
                n += 1.0;
            }
        }
        sum / n
    }
}

/// A picture of `size` with things to place everywhere: soft stripes each
/// way in three colours and a few hard squares.
pub(super) fn pattern(size: (u32, u32)) -> Vec<[u8; 3]> {
    let (w, h) = size;
    (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let r = 128.0 + 100.0 * (x * 0.21).sin() * (y * 0.07).cos();
            let g = 128.0 + 100.0 * (y * 0.17 + x * 0.05).sin();
            let b = 128.0 + 100.0 * ((x + y) * 0.11).cos();
            let square = ((x as u32 / 23) + (y as u32 / 19)).is_multiple_of(5);
            let c = [r, g, b].map(|v| v.clamp(0.0, 255.0) as u8);
            if square {
                [c[0] / 4, 255 - c[1] / 4, c[2] / 4]
            } else {
                c
            }
        })
        .collect()
}

/// A story of one scene of `rgb` (`size`), its depth flat.
pub(super) fn story_of(rgb: &[[u8; 3]], size: (u32, u32)) -> Arc<Story> {
    let (sw, sh) = (size.0 / 2, size.1 / 2);
    let scene = Ready {
        span: (0.0, 30.0),
        size,
        picture: rgb.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        shape_size: (sw, sh),
        shape: (0..sw * sh).flat_map(|_| [128u8, 0, 0, 255]).collect(),
        subjects: vec![[0.5, 0.5]],
        palette: Vec::new(),
    };
    Arc::new(Story::new(&["p".into()], vec![scene]))
}

/// The scene of `rgb` (`size`) as a flat wall of Gaussians `depth` ahead,
/// one a pixel, each its pixel's colour, seen at the focal lengths `focal`
/// (shares of the picture), a ring of `ring` pixels past its edges (their
/// colour the edge's).
pub(super) fn wall(rgb: &[[u8; 3]], size: (u32, u32), shot: ([f32; 2], f32, i32)) -> Cloud {
    crate::work::scenes::cloud::cloud(&wall_splats(rgb, size, shot)).expect("a cloud")
}

/// [`wall`]'s Gaussians as kept.
pub(super) fn wall_splats(
    rgb: &[[u8; 3]],
    size: (u32, u32),
    (focal, depth, ring): ([f32; 2], f32, i32),
) -> Splats {
    let (w, h) = (size.0 as i32, size.1 as i32);
    let pitch = [0, 1].map(|i| depth / (focal[i] * [w, h][i] as f32));
    let mut s = Splats {
        picture: "p".into(),
        focal_x: focal[0],
        focal_y: focal[1],
        grid: size,
        surface: 0,
        means: Vec::new(),
        opacity: Vec::new(),
        scales: Vec::new(),
        rotations: Vec::new(),
        colours: Vec::new(),
    };
    for y in -ring..h + ring {
        for x in -ring..w + ring {
            let u = (x as f32 + 0.5) / w as f32 - 0.5;
            let v = (y as f32 + 0.5) / h as f32 - 0.5;
            // A thousandth nearer or farther, at random: Gaussians drawn in
            // the order made would lay the rows over each other one way.
            let k = ((x * 7919 + y * 104_729).rem_euclid(1000)) as f32 / 1000.0;
            let z = depth * (1.0 + 0.002 * (k - 0.5));
            s.means.push([u * z / focal[0], v * z / focal[1], z]);
            s.opacity.push(0.99);
            s.scales
                .push([0.6 * pitch[0], 0.6 * pitch[1], 0.05 * pitch[0]]);
            s.rotations.push([1.0, 0.0, 0.0, 0.0]);
            let at = (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize;
            s.colours.push(rgb[at]);
        }
    }
    s.surface = s.means.len();
    s
}

/// The Story tab's camera moved in (`d` of the way to the middle depth)
/// enlarges the picture and the Gaussians alike, by 1 / (1 − d), and
/// moved across moves them alike: on a flat wall of Gaussians made of the
/// picture (all of it at the middle depth, so the two must be one
/// everywhere), every square of a 5 × 3 grid of the Gaussians drawn is
/// found in the picture drawn alone within a pixel, and the two differ by
/// little over the whole window (the Gaussians blur the picture's hard
/// squares a little: within 10 of 255 on average). Moved in by 0.3, each
/// looks most like itself at rest enlarged by 1 / 0.7 about the window's
/// middle (of the zooms 1 to 1.8 a fiftieth apart; within 0.03).
/// A frame moved by a few pixels is found moved by them, square by square,
/// though a square on a stripe matches about as well for moves along it
/// ([`Shown::found_in`] takes the shortest of those): what the viewer's
/// tests read as within a pixel is.
#[test]
fn a_square_moved_is_found_moved() {
    let size = (384u32, 224u32);
    let of = |rgb: Vec<[u8; 3]>| Shown {
        luma: (rgb.iter())
            .map(|c| 0.2126 * f32::from(c[0]) + 0.7152 * f32::from(c[1]) + 0.0722 * f32::from(c[2]))
            .collect(),
        rgb,
        size,
    };
    let rgb = pattern(size);
    let (w, h) = (size.0 as i32, size.1 as i32);
    for by in [(3, 2), (-4, 0), (0, -3), (2, 2)] {
        let moved = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let (sx, sy) = ((x - by.0).clamp(0, w - 1), (y - by.1).clamp(0, h - 1));
                rgb[(sy * w + sx) as usize]
            })
            .collect();
        let tiles = of(rgb.clone()).tiles_in(&of(moved), (5, 3), 40, 6);
        assert!(tiles.len() >= 12, "{by:?}: {tiles:?}");
        let found = tiles.iter().filter(|(_, m)| *m == by).count();
        assert!(found >= 12, "{by:?}: {tiles:?}");
    }
}

#[test]
fn a_dolly_enlarges_the_picture_and_the_gaussians_alike() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let size = (192u32, 112u32);
    let rgb = pattern(size);
    let story = story_of(&rgb, size);
    let focal = [0.96, 0.96 * 192.0 / 112.0];
    let cloud = Arc::new(wall(&rgb, size, (focal, 5.0, 24)));
    // Twice the picture, its shape: the whole picture at rest.
    let window = (384u32, 224u32);
    let mut rest: Option<(Shown, Shown)> = None;
    for (name, camera) in [
        ("rest", Orbit::default()),
        (
            "in",
            Orbit {
                dolly: 0.3,
                ..Orbit::default()
            },
        ),
        (
            "in-across",
            Orbit {
                dolly: 0.45,
                pan: [0.04, -0.03],
                ..Orbit::default()
            },
        ),
    ] {
        let splats = shown(&mut gpu, (&story, 0), Some(&cloud), camera, window);
        let picture = shown(&mut gpu, (&story, 0), None, camera, window);
        splats.keep(&format!("viewer-wall-{name}-gaussians"));
        picture.keep(&format!("viewer-wall-{name}-picture"));
        let tiles = splats.tiles_in(&picture, (5, 3), 40, 6);
        assert!(tiles.len() >= 12, "{name}: {tiles:?}");
        for (at, moved) in &tiles {
            if moved.0.abs() <= 1 && moved.1.abs() <= 1 {
                continue;
            }
            // How well the best moves matched, the best first.
            let mut near = splats.moves_in(&picture, (at.0 - 20, at.1 - 20), 40, 6);
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            near.truncate(16);
            panic!("{name}: the square at {at:?} is {moved:?} off: {tiles:?}; matches {near:?}");
        }
        let off = splats.differs(&picture, 8);
        assert!(off < 10.0, "{name}: {off}");
        if name == "rest" {
            rest = Some((splats, picture));
        } else if name == "in" {
            // Each drawn at rest, enlarged about the window's middle, looks
            // most like itself moved in at 1 / 0.7.
            let (was_splats, was_picture) = rest.as_ref().expect("drawn at rest first");
            for (was, now) in [(was_splats, &splats), (was_picture, &picture)] {
                let best = (0..=40)
                    .map(|k| 1.0 + 0.02 * k as f32)
                    .min_by(|a, b| {
                        now.differs_enlarged(was, *a)
                            .total_cmp(&now.differs_enlarged(was, *b))
                    })
                    .expect("a zoom");
                assert!((best - 1.0 / 0.7).abs() <= 0.03, "{best}");
            }
        }
    }
}
/// A real song's story (`story_song`): for each maker, the first scene it
/// made Gaussians for, drawn by the viewer at rest in a
/// window of the picture's shape: every square of a 6 × 4 grid of the
/// Gaussians drawn is found in the picture drawn alone within 2 pixels of
/// a 768 wide window (their camera is the picture's own: no zoom, no
/// slide between them). Each maker's camera and how far the two differ
/// are printed; moved in by 0.3 too, kept where frames are kept.
#[test]
fn the_viewer_at_rest_draws_each_makers_gaussians_on_their_picture() {
    let Some(folder) = story_song() else {
        return;
    };
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let inspected = crate::work::story::inspect::inspect(&folder).expect("the story read");
    let story = &inspected.story;
    for maker in Maker::ALL {
        let Some(clouds) = inspected.clouds(maker) else {
            no_gaussians(maker, &folder);
            continue;
        };
        let found = (0..story.scenes.len()).find_map(|index| {
            clouds.want(Some(index));
            let since = std::time::Instant::now();
            loop {
                match clouds.read_as(index) {
                    Some(read) => break read.map(|c| (index, c)),
                    None if since.elapsed().as_secs() > 120 => panic!("not read in 2 minutes"),
                    None => std::thread::sleep(std::time::Duration::from_millis(20)),
                }
            }
        });
        clouds.want(None);
        let Some((index, cloud)) = found else {
            no_gaussians(maker, &folder);
            continue;
        };
        let size = story.scenes[index].size;
        let window = (768, (768.0 * size.1 as f32 / size.0 as f32).round() as u32);
        println!(
            "{maker:?} scene {index}: picture {size:?}, focal {:?} (a {:.1}° shot), made at {:?}, \
             middle {:.3}, nearest {:.3}, {} Gaussians",
            cloud.focal,
            2.0 * (0.5 / cloud.focal[0]).atan().to_degrees(),
            cloud.made_at,
            cloud.middle,
            cloud.near,
            cloud.splats.len()
        );
        for (name, camera) in [
            ("rest", Orbit::default()),
            (
                "in",
                Orbit {
                    dolly: 0.3,
                    ..Orbit::default()
                },
            ),
        ] {
            let splats = shown(&mut gpu, (story, index), Some(&cloud), camera, window);
            let picture = shown(&mut gpu, (story, index), None, camera, window);
            let label = format!("{maker:?}").to_lowercase();
            splats.keep(&format!("viewer-{label}-{name}-gaussians"));
            picture.keep(&format!("viewer-{label}-{name}-picture"));
            let tiles = splats.tiles_in(&picture, (6, 4), 40, 16);
            let off = splats.differs(&picture, 16);
            println!("  {name}: {off:.1} of 255 apart on average; squares moved {tiles:?}");
            if name != "rest" {
                // Only the middle depth is one with the picture moved in.
                continue;
            }
            assert!(tiles.len() >= 12, "{maker:?}: {tiles:?}");
            for (at, moved) in &tiles {
                assert!(
                    moved.0.abs() <= 2 && moved.1.abs() <= 2,
                    "{maker:?}: the square at {at:?} is {moved:?} off: {tiles:?}"
                );
            }
        }
    }
}
