//! Karaoke's camera and a scene's limits: without them, planned and shot
//! as before them, to the last digit kept here.

use std::sync::Arc;

use super::*;
use crate::core::story_limits::Limits;
use crate::gui::backdrop::pulse::{GROW_MOST, THUMP_MOST};
use crate::gui::backdrop::scenes::{camera, way};

/// A cloud like a real scene's: its middle 5 m ahead, its nearest `near`,
/// a 768 × 448 picture, seen 55 degrees across.
fn scene_like(near: f32) -> Cloud {
    let fx = 0.5 / (27.5f32.to_radians()).tan();
    Cloud {
        focal: [fx, fx * 768.0 / 448.0],
        middle: 5.0,
        near,
        made_at: [768, 448],
        ..Cloud::default()
    }
}

/// A 1440p window.
const WINDOW: (u32, u32) = (2560, 1440);

/// For each of a few scenes (their nearest, which scene, their subjects):
/// the plan's share and cover, and a sum over a few of its frames' cameras
/// (each its turn's rows, its lens, its zoom and enlargement), with and
/// without the beat.
fn fingerprints(limits: Option<crate::core::story_limits::Limits>) -> Vec<[f32; 3]> {
    let extent = [1.0, 0.964];
    let mut out = Vec::new();
    for near in [2.5, 1.0] {
        let cloud = Arc::new(Cloud {
            limits,
            ..scene_like(near)
        });
        for (index, subjects) in [
            (0, vec![[0.5, 0.5]]),
            (1, vec![[0.3, 0.4], [0.7, 0.6]]),
            (4, vec![[0.8, 0.2]]),
        ] {
            let Some(plan) = plan(&cloud, (index, 1.2, 12.0), (&subjects, extent)) else {
                out.push([-1.0; 3]);
                continue;
            };
            let way = way(index, &subjects, 1.2);
            let mut sum = 0.0f64;
            for e in [-0.05, 0.0, 0.3, 0.7, 1.0, 1.05] {
                for (kick, thump) in [(0.0, 0.0), (GROW_MOST, THUMP_MOST)] {
                    let cam = camera((index, e, 0.1), (kick, thump, 1.2), (&way, extent));
                    let s = shot(&plan, &cam, (extent, WINDOW), e);
                    let c = s.camera;
                    let values = (c.rows.iter().flatten())
                        .chain(&c.k)
                        .chain(&c.widen)
                        .chain([&s.zoom, &s.enlarge]);
                    sum += values.map(|v| f64::from(v.abs())).sum::<f64>();
                    sum += f64::from(c.size[0] + c.size[1]);
                }
            }
            out.push([plan.share, plan.cover, sum as f32]);
        }
    }
    out
}

/// A scene without limits is planned and shot as before they were
/// measured: its turn's share, its zoom in to cover the frame, its frames'
/// cameras the same.
#[test]
fn without_limits_the_camera_is_as_before() {
    let got = fingerprints(None);
    // As planned and shot before limits were measured.
    let before: [[f32; 3]; 6] = [
        [1.0, 1.125_278_5, 79_204.14],
        [1.0, 1.214_858_5, 82_379.54],
        [1.0, 1.213_388_4, 81_964.09],
        [0.433_837_9, 1.299_978_3, 85_785.46],
        [0.301_269_53, 1.299_941_9, 85_724.875],
        [0.570_861_8, 1.299_982_3, 85_344.33],
    ];
    for (g, b) in got.iter().zip(&before) {
        for k in 0..3 {
            assert!((g[k] - b[k]).abs() <= 1e-5 * b[k].abs().max(1.0), "{got:?}");
        }
    }
}

/// The Story tab's camera moved by hand, as the measure draws it, comes
/// back as itself: [`orbit_of_camera`] is the measure's own units.
#[test]
fn the_hand_s_camera_comes_back_as_itself() {
    use crate::core::story_tab::Orbit as Hand;
    let cloud = scene_like(2.5);
    for o in [
        Hand::default(),
        Hand {
            yaw: 7.5,
            pitch: -4.0,
            pan: [0.06, -0.03],
            dolly: 0.3,
        },
        Hand {
            yaw: -9.0,
            pitch: 6.0,
            pan: [-0.1, 0.1],
            dolly: -0.5,
        },
    ] {
        let camera = free_shot(&cloud, quality::free_of(o), ([1.0; 2], (768, 448)));
        let back = orbit_of_camera(&cloud, &camera);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
        assert!(
            near(back.yaw, o.yaw)
                && near(back.pitch, o.pitch)
                && near(back.pan[0], o.pan[0])
                && near(back.pan[1], o.pan[1])
                && near(back.dolly, o.dolly),
            "{o:?} {back:?}"
        );
    }
}

/// A little generator of numbers, 0 to 1.
fn rng(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 40) as f32 / (1u64 << 24) as f32
}

/// Limits a scene may have: the widest the measure looks at, some that
/// hold one way more than the other, very tight ones, none at all (each
/// measured from the picture's own camera, as karaoke's are), and some
/// measured moved in.
fn limits_like() -> [Limits; 5] {
    use crate::core::story_limits::{LEAST, MOST};
    [
        Limits {
            least: LEAST,
            most: MOST,
            dolly: 0.0,
            rest: 0.0,
            from: 0.0,
        },
        Limits {
            least: [-2.0, -0.5, -0.02, -0.01, -0.1],
            most: [4.0, 1.5, 0.01, 0.03, 0.02],
            dolly: 0.0,
            rest: 0.01,
            from: 0.01,
        },
        Limits {
            least: [-0.3, -0.1, -0.002, -0.001, -0.05],
            most: [0.2, 0.1, 0.001, 0.002, 0.001],
            dolly: 0.0,
            rest: 0.05,
            from: 0.05,
        },
        Limits {
            least: [0.0; 5],
            most: [0.0; 5],
            dolly: 0.0,
            rest: 0.2,
            from: 0.2,
        },
        Limits {
            least: [-3.0, -1.0, -0.03, -0.02, -0.05],
            most: [3.0, 1.0, 0.02, 0.03, 0.3],
            dolly: 0.2,
            rest: 0.02,
            from: 0.03,
        },
    ]
}

/// Through a whole song's scenes played at 60 frames a second, a little
/// past either end of each (its move eased to rest there), the beat's push
/// and the kick drum's thump coming as they may (up to more than their
/// most, held to it), every frame's camera as drawn stays within the
/// scene's limits each way of each move: its turn and tip, its move across
/// and up or down (turning about the subjects' depth is that too), its move
/// in. The scene is framed as the drag view frames it (no zoom in to cover
/// holes); with the widest limits a far scene makes all of its move.
/// Limits measured moved in hold it as any do: each move's least and most
/// are where the camera may be, whatever camera they were stepped from.
#[test]
fn karaoke_s_camera_never_leaves_the_scene_s_limits() {
    use crate::gui::backdrop::scenes::progress;
    let extent = [1.0, 0.964];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let (mut frames, mut held_back) = (0usize, 0usize);
    for (k, limits) in limits_like().into_iter().enumerate() {
        for near in [5.0, 2.5, 1.0, 0.6] {
            let cloud = Arc::new(Cloud {
                limits: Some(limits),
                ..scene_like(near)
            });
            let mut start = 0.0f64;
            for (index, (long, speed)) in [(5.0, 0.7), (12.0, 1.0), (31.0, 1.3), (8.0, 1.2)]
                .into_iter()
                .enumerate()
            {
                let subjects = match index % 3 {
                    0 => vec![[0.5, 0.5]],
                    1 => vec![[0.2, 0.3], [0.8, 0.7]],
                    _ => vec![[0.9, 0.1]],
                };
                let plan =
                    plan(&cloud, (index, speed, long), (&subjects, extent)).expect("planned");
                assert_eq!(plan.cover, 1.0, "never zoomed in for cover");
                if k == 0 && near == 5.0 {
                    assert_eq!((plan.share, plan.dolly), (1.0, 1.0), "all of its move");
                }
                if plan.share < 1.0 || plan.dolly < 1.0 {
                    held_back += 1;
                }
                let way = way(index, &subjects, speed);
                let span = (start, start + long);
                let mut t = start - 3.0;
                while t < span.1 + 3.0 {
                    let e = progress(span, t);
                    let (kick, thump) = (
                        1.5 * GROW_MOST * rng(&mut seed),
                        1.5 * THUMP_MOST * rng(&mut seed),
                    );
                    let since = (t - start) as f32;
                    let cam = camera((index, e, since), (kick, thump, speed), (&way, extent));
                    let shot = shot(&plan, &cam, (extent, WINDOW), e);
                    let o = orbit_of_camera(&cloud, &shot.camera);
                    assert!(
                        within(&limits, &o, 1.0 + 1e-4),
                        "limits {k}, near {near}, scene {index} at {t:.3} s: {o:?} {limits:?}"
                    );
                    frames += 1;
                    t += 1.0 / 60.0;
                }
                start = span.1;
            }
        }
    }
    assert!(frames > 50_000 && held_back > 10, "{frames} {held_back}");
}
