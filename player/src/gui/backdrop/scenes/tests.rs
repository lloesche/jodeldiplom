//! The scenes' camera: the Ken Burns in or out and across each scene, the
//! beat, the thump and the cut on top of it, the slow sway; never the
//! picture's edge; and a story's scenes all through the song.

use super::*;

/// Scene `index`'s camera `e` of the way through, still (no beat), at the
/// song's own speed, its subject at `focus`, the window seeing all of the
/// picture across and 0.9 of it down at zoom 1.
fn at(index: usize, e: f32, focus: [f32; 2]) -> Camera {
    camera((index, e, 10.0), (0.0, 0.0, 1.0), (focus, [1.0, 0.9]))
}

#[test]
fn each_scene_pushes_in_or_pulls_out_and_pans_its_own_way() {
    // Each scene its own way in or out, the same every time; some of each.
    let ways: Vec<bool> = (0..8).map(inward).collect();
    assert_eq!(ways, (0..8).map(inward).collect::<Vec<_>>());
    assert!(ways.contains(&true) && ways.contains(&false), "{ways:?}");
    for index in 0..8 {
        let (start, end) = (at(index, 0.0, [0.5; 2]), at(index, 1.0, [0.5; 2]));
        if inward(index) {
            assert!((start.zoom - MARGIN).abs() < 1e-4 && (end.zoom - MARGIN - PUSH).abs() < 1e-4);
        } else {
            assert!((end.zoom - MARGIN).abs() < 1e-4 && (start.zoom - MARGIN - PUSH).abs() < 1e-4);
        }
        // Panning: from one side of the middle to the other.
        let (a, b) = (start.centre, end.centre);
        assert!(
            (a[0] - b[0]).hypot(a[1] - b[1]) > 0.02,
            "{index}: {a:?} {b:?}"
        );
        let mid = at(index, 0.5, [0.5; 2]).centre;
        assert!((mid[0] - 0.5).abs() < 1e-6 && (mid[1] - 0.5).abs() < 1e-6);
    }
    // Each scene its own way across.
    let pan = |i: usize| at(i, 1.0, [0.5; 2]).centre[0] - at(i, 0.0, [0.5; 2]).centre[0];
    assert!((pan(0) - pan(1)).abs() > 1e-3);
    // Towards the subject.
    assert!(at(0, 1.0, [0.8, 0.5]).centre[0] > at(0, 1.0, [0.5, 0.5]).centre[0]);
}

#[test]
fn a_cut_lands_with_a_punch_the_beat_kicks_and_the_kick_drum_thumps() {
    let cam = |since: f32, kick: f32, thump: f32| {
        camera((0, 0.0, since), (kick, thump, 1.0), ([0.5; 2], [1.0; 2])).zoom
    };
    assert!((cam(0.0, 0.0, 0.0) - MARGIN - PUNCH).abs() < 1e-5);
    assert!(cam(2.0, 0.0, 0.0) - MARGIN < 1e-4);
    assert!((cam(2.0, 0.01, 0.0) - cam(2.0, 0.0, 0.0) - KICK * 0.01).abs() < 1e-6);
    assert!((cam(2.0, 0.0, 0.005) - cam(2.0, 0.0, 0.0) - 0.005).abs() < 1e-6);
    // The thump never past its most, however hard it is asked.
    assert!((cam(2.0, 0.0, 9.0) - cam(2.0, 0.0, 0.0) - THUMP_MOST).abs() < 1e-6);
    // None of them moves the middle seen.
    let centre =
        |thump: f32| camera((3, 0.9, 2.0), (0.02, thump, 1.3), ([0.9, 0.1], [1.0; 2])).centre;
    assert_eq!(centre(0.0), centre(THUMP_MOST));
}

/// The sway, over ten minutes of a song in 10 ms steps: sideways only (a
/// yaw), never past [`PARALLAX`], which turns the camera no more than
/// [`SWAY_MOST_DEGREES`] at [`PICTURE_FOV_DEGREES`]; a point moved by its
/// depth no further; and slow: no point ever moves faster than one whole
/// sway of 20 s would move it, and it does reach both sides.
#[test]
fn the_sway_turns_at_most_two_degrees_and_slowly() {
    const { assert!(PARALLAX * PICTURE_FOV_DEGREES <= SWAY_MOST_DEGREES) };
    let fastest = std::f32::consts::TAU * PARALLAX / 20.0;
    let step = 0.01;
    let mut last = sway(0.0);
    let (mut left, mut right) = (0.0f32, 0.0f32);
    for k in 1..=60_000 {
        let s = sway(f64::from(k) * step);
        assert_eq!(s[1], 0.0, "sideways only");
        assert!(s[0].abs() <= PARALLAX, "{k}: {s:?}");
        for near in [0.0, 0.3, 0.5, 1.0] {
            let p = look::shift([0.4, 0.6], near, s);
            assert!((p[0] - 0.4).abs() <= PARALLAX + 1e-6 && p[1] == 0.6);
        }
        let speed = (s[0] - last[0]).abs() / step as f32;
        assert!(speed <= fastest * 1.001, "{k}: {speed} a second");
        (left, right) = (left.min(s[0]), right.max(s[0]));
        last = s;
    }
    assert!(left < -0.99 * PARALLAX && right > 0.99 * PARALLAX);
    // The nearness is read blurred wider than twice the parallax: a step of
    // depth bends the picture, never folds it over.
    const { assert!(DEPTH_BLUR > 2.0 * PARALLAX) };
}

/// Over whole scenes, the Ken Burns at its fastest and the beat, the
/// thump and the cut at their most together, every point of the window,
/// moved by any nearness at the sway's either end, reads the picture at
/// least [`EDGE_ROOM`] inside its edge: wide and tall windows, the subject
/// anywhere.
#[test]
fn the_view_never_shows_the_picture_s_edge() {
    let extents = [[1.0, 0.5625], [0.5, 1.0], [1.0, 1.0], [0.75, 1.0]];
    let focuses = [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.05, 0.95]];
    let mut nearest = 1.0f32;
    for index in 0..10 {
        for (extent, focus) in extents.iter().flat_map(|e| focuses.map(|f| (*e, f))) {
            for speed in [TEMPO.1, TEMPO.2] {
                for k in 0..=200 {
                    let e = ease(k as f32 / 200.0);
                    for (kick, thump) in [(0.0, 0.0), (0.05, THUMP_MOST), (0.05, 1.0)] {
                        let since = k as f32 * 0.01;
                        let c = camera((index, e, since), (kick, thump, speed), (focus, extent));
                        assert!(c.zoom >= c.base && c.base >= MARGIN, "{c:?}");
                        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                            let uv = look::view([x, y], extent, c.centre, c.zoom);
                            for (near, slide) in [0.0, 1.0]
                                .iter()
                                .flat_map(|&n| [[PARALLAX, 0.0], [-PARALLAX, 0.0]].map(|s| (n, s)))
                            {
                                for v in look::shift(uv, near, slide) {
                                    nearest = nearest.min(v).min(1.0 - v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(nearest >= EDGE_ROOM - 1e-5, "{nearest}");
}

/// A story of three scenes, without bars: a scene shows all through
/// the song (the first from its start, each on over a gap till the
/// next, the last on after its span); the next is sent over ahead of
/// its cut; the theme's grade
/// and the lift reach the shader.
#[test]
fn a_story_shows_a_scene_all_through_the_song_and_the_next_ahead() {
    use crate::work::scenes::Ready;
    let scene = |span, red: u8| Ready {
        span,
        size: (16, 9),
        picture: vec![0; 16 * 9 * 4],
        shape_size: (8, 4),
        shape: vec![0; 8 * 4 * 4],
        focus: [0.5, 0.5],
        palette: vec![Swatch {
            rgb: [red, 40, 40],
            share: 1.0,
        }],
        splats: None,
    };
    let story = Arc::new(Story::new(
        &["a".into(), "b".into(), "c".into()],
        vec![
            scene((10.0, 20.0), 200),
            scene((20.0, 30.0), 20),
            scene((40.0, 50.0), 200),
        ],
    ));
    let showing = Showing::new(Arc::clone(&story), None);
    assert!(showing.is_of(&story, None));
    let felt = Felt::default();
    let at = |t: f64| showing.frame(t, &felt, (1600, 900), Grade::NONE);
    let drawn = |t: f64| at(t).unwrap().drawn.0;
    // The first from the song's start, the second on over the gap, the
    // last on after its span.
    assert_eq!(
        [0.0, 5.0, 19.9, 20.0, 35.0, 39.9, 40.0, 50.0, 300.0].map(drawn),
        [0, 0, 0, 1, 1, 1, 2, 2, 2]
    );
    let first = at(12.0).unwrap();
    let (index, look) = first.drawn;
    assert_eq!((index, first.next), (0, None));
    assert_eq!(first.picture(), (16, 9));
    assert_eq!(first.palette()[0].rgb, [200, 40, 40]);
    assert_eq!(at(17.5).unwrap().next, Some(1));
    assert_eq!(at(38.0).unwrap().next, Some(2));
    assert_eq!(at(45.0).unwrap().next, None);
    assert_eq!(at(25.0).unwrap().drawn.0, 1);
    assert_eq!(look.cam[1], 0.0, "a shape too small to blur");
    // No grade: as it is; the lift with it.
    let [tint, curve] = Grade::NONE.uniform();
    assert_eq!(
        (look.tint, look.curve),
        (tint, [curve[0], curve[1], 0.0, 0.0])
    );
    let lifted = Felt {
        section: 1.0,
        ..Felt::default()
    };
    let lit = showing
        .frame(12.0, &lifted, (1600, 900), Grade::NONE)
        .unwrap();
    assert!((lit.drawn.1.curve[2] - lifted.lift()).abs() < 1e-6 && lifted.lift() > 0.0);
    // No scene: nothing drawn.
    let none = Showing::new(Arc::new(Story::new(&[], Vec::new())), None);
    assert!(none.frame(5.0, &felt, (1600, 900), Grade::NONE).is_none());
}

#[test]
fn the_camera_moves_at_the_song_s_speed() {
    assert_eq!(speed(110.0), 1.0);
    assert_eq!(speed(220.0), 1.0);
    assert_eq!(speed(40.0), TEMPO.1);
    assert!((speed(139.0) - 139.0 / 110.0).abs() < 1e-6);
    assert_eq!(speed(300.0), TEMPO.2);
    assert_eq!(ease(0.0), 0.0);
    assert!((ease(0.5) - 0.5).abs() < 1e-6 && (ease(1.0) - 1.0).abs() < 1e-6);
}
