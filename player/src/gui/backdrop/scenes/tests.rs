//! The scenes' camera: the Ken Burns in or out and along each scene's way,
//! from one subject to the next; the beat, the thump and the cut on top of
//! it; the move's progress through a scene; never the picture's edge; and
//! a story's scenes all through the song.

use super::*;

/// Scene `index`'s camera `e` of the way through, still (no beat), at the
/// song's own speed, its one subject at `focus`, the window seeing all of
/// the picture across and 0.9 of it down at zoom 1.
fn at(index: usize, e: f32, focus: [f32; 2]) -> Camera {
    let way = way(index, &[focus], 1.0);
    camera((index, e, 10.0), (0.0, 0.0, 1.0), (&way, [1.0, 0.9]))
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
        let way = way(0, &[[0.5; 2]], 1.0);
        camera((0, 0.0, since), (kick, thump, 1.0), (&way, [1.0; 2])).zoom
    };
    assert!((cam(0.0, 0.0, 0.0) - MARGIN - PUNCH).abs() < 1e-5);
    assert!(cam(2.0, 0.0, 0.0) - MARGIN < 1e-4);
    assert!((cam(2.0, 0.01, 0.0) - cam(2.0, 0.0, 0.0) - KICK * 0.01).abs() < 1e-6);
    assert!((cam(2.0, 0.0, 0.005) - cam(2.0, 0.0, 0.0) - 0.005).abs() < 1e-6);
    // The thump never past its most, however hard it is asked.
    assert!((cam(2.0, 0.0, 9.0) - cam(2.0, 0.0, 0.0) - THUMP_MOST).abs() < 1e-6);
    // None of them moves the middle seen.
    let way = way(3, &[[0.9, 0.1]], 1.3);
    let centre = |thump: f32| camera((3, 0.9, 2.0), (0.02, thump, 1.3), (&way, [1.0; 2])).centre;
    assert_eq!(centre(0.0), centre(THUMP_MOST));
}

/// With two subjects or more, the look goes between the largest and the
/// one farthest from it, as far as the frame has room, the camera turning
/// that way (a whole turn across, less up or down); which first goes with the scene's own way across, so scenes
/// go both ways. With one, it pans each scene its own way.
#[test]
fn the_look_goes_from_one_subject_to_the_next() {
    let extent = [1.0, 0.9];
    let (left, right) = ([0.3, 0.45], [0.75, 0.5]);
    let mut ways = Vec::new();
    for index in 0..8 {
        let way = way(index, &[right, [0.6, 0.6], left], 1.0);
        let [a, b] = way.subjects;
        assert!(a != b && [a, b].contains(&left) && [a, b].contains(&right));
        let start = camera((index, 0.0, 10.0), (0.0, 0.0, 1.0), (&way, extent));
        let end = camera((index, 1.0, 10.0), (0.0, 0.0, 1.0), (&way, extent));
        // From the first towards the next, across, as far as there is room.
        let across = end.centre[0] - start.centre[0];
        assert!(
            across * (b[0] - a[0]) > 0.0 && across.abs() > 0.05,
            "{index}: {across}"
        );
        assert!(way.turn[0] * (b[0] - a[0]) > 0.0, "{index}: {:?}", way.turn);
        let turn = way.turn[0].hypot(way.turn[1]);
        assert!((UPRIGHT..=1.0).contains(&turn) && turn > 0.99, "{turn}");
        ways.push(across > 0.0);
    }
    assert!(ways.contains(&true) && ways.contains(&false), "{ways:?}");
    // One subject: the scene's own way, the same one twice; up or down
    // half as much as across.
    let one = way(0, &[[0.3, 0.3]], 1.0);
    assert_eq!(one.subjects, [[0.3, 0.3]; 2]);
    let upright = way(3, &[[0.3, 0.3]], 1.0).turn;
    assert!(
        upright[1].abs() > 0.49 && upright[1].abs() <= UPRIGHT,
        "{upright:?}"
    );
    assert!(one.turn != way(1, &[[0.3, 0.3]], 1.0).turn);
}

/// Through a scene its move goes on at the song's pace (one way, never
/// stopping) from its cut (0) to its end (1); a little past either end it
/// goes on at first, then comes to rest within its overrun.
#[test]
fn the_move_goes_through_the_scene_and_comes_to_rest_past_its_end() {
    let span = (10.0, 30.0);
    assert_eq!(progress(span, 10.0), 0.0);
    assert!((progress(span, 20.0) - 0.5).abs() < 1e-6);
    assert!((progress(span, 30.0) - 1.0).abs() < 1e-6);
    let room = overrun(20.0);
    assert!((room - OVERRUN / 20.0).abs() < 1e-6);
    let mut last = progress(span, 9.0);
    for k in 1..=4000 {
        let e = progress(span, 9.0 + f64::from(k) * 0.01);
        assert!(e > last || e >= 1.0 + room - 1e-4, "{k}: {last} {e}");
        last = e;
    }
    assert!(last <= 1.0 + room && last > 1.0 + 0.99 * room, "{last}");
    assert!(progress(span, 0.0) >= -room);
    // Its pace at its ends as through it.
    let pace = |t: f64| (progress(span, t + 1e-3) - progress(span, t - 1e-3)) / 2e-3;
    assert!((pace(30.0) - pace(20.0)).abs() < 1e-3 * pace(20.0) + 1e-4);
    // A short scene: never more than half its move past either end.
    assert_eq!(overrun(2.0), 0.5);
}
/// Over whole scenes, the Ken Burns at its fastest and the beat, the
/// thump and the cut at their most together, every point of the window
/// reads the picture at least [`EDGE_ROOM`] inside its edge: wide and tall windows, the subject
/// anywhere.
#[test]
fn the_view_never_shows_the_picture_s_edge() {
    let extents = [[1.0, 0.5625], [0.5, 1.0], [1.0, 1.0], [0.75, 1.0]];
    let focuses = [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.05, 0.95]];
    let mut nearest = 1.0f32;
    for index in 0..10 {
        for (extent, focus) in extents.iter().flat_map(|e| focuses.map(|f| (*e, f))) {
            for speed in [TEMPO.1, TEMPO.2] {
                let way = way(index, &[focus, [1.0 - focus[0], 0.5]], speed);
                for k in 0..=200 {
                    let e = -0.5 + 2.0 * k as f32 / 200.0;
                    for (kick, thump) in [(0.0, 0.0), (0.05, THUMP_MOST), (0.05, 1.0)] {
                        let since = k as f32 * 0.01;
                        let c = camera((index, e, since), (kick, thump, speed), (&way, extent));
                        assert!(c.zoom >= c.base && c.base >= MARGIN, "{c:?}");
                        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                            for v in look::view([x, y], extent, c.centre, c.zoom) {
                                nearest = nearest.min(v).min(1.0 - v);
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
/// and the lift reach the shader. Without Gaussians it is not drawn, and
/// says so (the loading screen shows).
#[test]
fn a_story_shows_a_scene_all_through_the_song_and_the_next_ahead() {
    use crate::work::scenes::Ready;
    let scene = |span, red: u8| Ready {
        span,
        size: (16, 9),
        picture: vec![0; 16 * 9 * 4],
        shape_size: (8, 4),
        shape: vec![0; 8 * 4 * 4],
        subjects: vec![[0.5, 0.5]],
        palette: vec![Swatch {
            rgb: [red, 40, 40],
            share: 1.0,
        }],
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
    assert!(first.splats.is_none() && !first.as_picture);
    assert_eq!(first.waits, Some(Wait::NoneMade));
    assert_eq!(first.source.cover, None);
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
