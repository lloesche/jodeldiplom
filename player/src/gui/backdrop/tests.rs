//! The backdrop by the game's setting: without it the blurred cover alone,
//! with it the story's scenes (the plain ground before the song's story is
//! there, a scene all through the song once it is), graded by the theme
//! of its frame, the look over it taking the scene's palette; the Shader
//! tab's: the story, else the cover sharp, else the built-in picture; the
//! theme's shader over it in the mode, not on the tab; the loading screen
//! (the cover calm) until the scene is drawn from its Gaussians, the song
//! never waiting for it; and on the GPU the blurred cover, the plain
//! ground, the sharp cover and a scene not drawn yet, the theme's shader
//! over them, nothing held once it is gone.

use std::sync::Arc;

use super::scenes::Showing;
use super::*;
use crate::work::scenes::{Ready, Story};

const DT: f32 = 1.0 / 60.0;
const WINDOW: (u32, u32) = (320, 180);

/// A story of two scenes, each a picture of one `colours`' colour (the
/// first from 10 s to 20 s, the second from 25 s to 40 s), whole (no
/// layers), its palette its colour.
fn story(colours: [[u8; 3]; 2]) -> Arc<Showing> {
    let (w, h) = (32u32, 18u32);
    let scene = |span, rgb: [u8; 3]| Ready {
        span,
        size: (w, h),
        picture: (0..w * h)
            .flat_map(|_| [rgb[0], rgb[1], rgb[2], 255])
            .collect(),
        shape_size: (w / 2, h / 2),
        shape: vec![128; (w / 2 * h / 2 * 4) as usize],
        subjects: vec![[0.5, 0.5]],
        palette: vec![Swatch { rgb, share: 1.0 }],
    };
    let scenes = vec![
        scene((10.0, 20.0), colours[0]),
        scene((25.0, 40.0), colours[1]),
    ];
    let story = Story::new(&["a".into(), "b".into()], scenes);
    Arc::new(Showing::new(Arc::new(story), None))
}

/// A song's cover, `rgb` all over.
fn art(rgb: [u8; 3]) -> Art {
    Art::new(7, RgbImage::from_pixel(64, 64, image::Rgb(rgb)))
}

/// A cue with the story showing at `at` seconds, `story` (none: not there
/// yet).
fn cue(story: Option<&Arc<Showing>>, at: f64) -> Cue {
    Cue {
        shows: Shows::Story(story.cloned(), None),
        at,
        ..Cue::default()
    }
}

/// A cue with `art` blurred showing, at 15 s.
fn blurred(art: &Art) -> Cue {
    Cue {
        shows: Shows::Blur(Some(art.clone())),
        at: 15.0,
        ..Cue::default()
    }
}

/// Before the song's story is there, the plain ground (no scene); once it
/// is, a scene all through the song: the first from the start and on over
/// the gap till the second's cut, the second on after its end.
#[test]
fn the_backdrop_is_the_story_s_scenes_and_the_plain_ground_before_it_comes() {
    let mut v = Visualiser::default();
    let plain = v.step(&cue(None, 12.0), WINDOW, DT);
    assert!(plain.scene.is_none() && plain.picture(WINDOW).is_none());
    assert!(plain.palette().is_empty());
    assert_eq!(plain.ground.of, (Source::Gradient, WINDOW), "the gradient");
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let drawn = |v: &mut Visualiser, at: f64| {
        let f = v.step(&cue(Some(&s), at), WINDOW, DT);
        f.scene.expect("a scene").drawn.0
    };
    assert_eq!(
        [0.0, 15.0, 22.0, 25.0, 30.0, 400.0].map(|t| drawn(&mut v, t)),
        [0, 0, 0, 1, 1, 1]
    );
    let f = v.step(&cue(Some(&s), 15.0), WINDOW, DT);
    assert_eq!(f.picture(WINDOW), Some(((320.0, 180.0), (32, 18))));
}

/// The game on, where stories are made: the story's scenes (over the plain
/// gradient, the cover not blurred under them); off, with the notes or
/// without (plain lyrics karaoke), or where no stories are made (no
/// story's models, no data folder): the blurred cover alone, no scene.
/// Switched mid-song, the next frame cuts to the other.
#[test]
fn plain_karaoke_has_the_blur_alone_and_the_game_its_story() {
    use crate::core::{Job, State};
    let shown = |game, notes, made: bool| {
        let mut state = State::new("/music".into(), crate::config::Config::default());
        (state.config.karaoke_game, state.config.karaoke_notes) = (game, notes);
        if made {
            state.preparing.push(Job::Story);
        }
        state.show().story
    };
    assert!(shown(true, true, true) && shown(true, false, true));
    assert!(!shown(false, true, true) && !shown(false, false, true));
    assert!(!shown(true, true, false), "no stories made here: the blur");
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let red = art([200, 40, 40]);
    let mut v = Visualiser::default();
    let blur = v.step(&blurred(&red), WINDOW, DT);
    assert!(blur.scene.is_none() && blur.palette().is_empty());
    assert_eq!(
        blur.ground.of,
        (Source::Blurred(red.id), WINDOW),
        "the cover blurred"
    );
    let story = v.step(&cue(Some(&s), 15.0), WINDOW, DT);
    assert_eq!(story.scene.expect("a scene").drawn.0, 0);
    assert_eq!(
        story.ground.of,
        (Source::Gradient, WINDOW),
        "the gradient under it"
    );
    let back = v.step(&blurred(&red), WINDOW, DT);
    assert!(back.scene.is_none() && back.ground == blur.ground);
}

/// A state on `screen` and `side`, stories made here, the game on or off
/// (`game`).
fn shown_on(
    screen: crate::core::Screen,
    side: crate::core::Side,
    game: bool,
) -> crate::core::State {
    let mut state = crate::core::State::new("/music".into(), crate::config::Config::default());
    state.config.karaoke_game = game;
    state.preparing.push(crate::core::Job::Story);
    (state.screen, state.side) = (screen, side);
    state
}

/// What the backdrop shows for `state`, with the song heard's `story`
/// (where its scenes are wanted) and cover `art`, as the frame picks it
/// (no song waited for).
fn shows_for(state: &crate::core::State, story: Option<&Arc<Showing>>, art: Option<&Art>) -> Shows {
    waiting_for(state, story, (art, None))
}

/// [`shows_for`] with the cover of the song the mode waits to start
/// (`covers`: the song heard's, the one waited for's).
fn waiting_for(
    state: &crate::core::State,
    story: Option<&Arc<Showing>>,
    covers: (Option<&Art>, Option<&Art>),
) -> Shows {
    let scenes = crate::core::karaoke::scenes_shown(state);
    let story = story.filter(|_| scenes).cloned();
    Shows::of(state, scenes, story, covers)
}

/// The mode, the game on or off (`game`), with a queue of two songs, the
/// second held for Next after the first (whose story and cover are still
/// the app's), the engine still stopping the first.
fn held_second(game: bool) -> crate::core::State {
    use crate::core::{Screen, Side};
    let mut state = shown_on(Screen::Karaoke, Side::Browser, game);
    state.queue.paths = vec!["/music/a.flac".into(), "/music/b.flac".into()];
    state.playing.state = jodel_playback::PlayState::Playing;
    state.karaoke.held = Some(1);
    state
}

/// Where the choice is made: while the mode waits for Start or Next (a
/// song held after another's end, or entering the mode, the game on or
/// off; Next pressed until its song is heard) it shows the held song's
/// cover framed, no look over it, never the song before's story or
/// blurred cover (none yet: the plain ground). Once that song plays, its
/// story (the game on) or the blurred cover (off); a song paused mid-song
/// keeps its story for Resume. The framed cover's ground is made at the
/// window's size (drawn at every pixel of it): the cover whole, its shape
/// kept, sharp, its sides where three quarters of the window's height put
/// it in the middle, the blurred cover around it out to the window's
/// corners.
#[test]
fn waiting_for_start_shows_the_held_song_s_cover_not_the_story_before() {
    let before = story([[200, 40, 40], [200, 40, 40]]);
    let (old, held) = (
        art([200, 40, 40]),
        Art {
            id: 8,
            ..art([40, 200, 40])
        },
    );
    let covers = (Some(&old), Some(&held));
    for game in [true, false] {
        let mut state = held_second(game);
        let waits = waiting_for(&state, Some(&before), covers);
        assert!(
            matches!(waits, Shows::Waiting(Some(ref a)) if a.id == held.id),
            "{waits:?}"
        );
        assert!(!waits.looked_over(), "the cover as it is");
        assert_eq!(
            waits.source(),
            Source::Framed(held.id),
            "framed, not blurred"
        );
        let coming = waiting_for(&state, Some(&before), (Some(&old), None));
        assert!(matches!(coming, Shows::Waiting(None)), "{coming:?}");
        assert_eq!(coming.source(), Source::Gradient);
        // Stopped, nothing heard: the mode just entered.
        state.playing.state = jodel_playback::PlayState::Stopped;
        let entered = waiting_for(&state, Some(&before), covers);
        assert!(matches!(entered, Shows::Waiting(Some(_))), "{entered:?}");
        // Next pressed: its count-in under way, the song not heard yet.
        state.karaoke.held = None;
        state.karaoke.countdown = Some(crate::core::karaoke::Countdown {
            index: 1,
            beat: 1.0,
            on: 3.0,
            title: 0.0,
            started: false,
        });
        let next = waiting_for(&state, Some(&before), covers);
        assert!(matches!(next, Shows::Waiting(Some(_))), "{next:?}");
        // It plays: its story, or the blurred cover.
        state.karaoke.countdown = None;
        state.playing.state = jodel_playback::PlayState::Playing;
        let plays = waiting_for(&state, Some(&before), covers);
        if game {
            assert!(matches!(plays, Shows::Story(Some(_), _)), "{plays:?}");
        } else {
            assert!(matches!(plays, Shows::Blur(Some(ref a)) if a.id == old.id));
        }
        // Paused mid-song: Resume goes on with it, its story kept.
        state.playing.state = jodel_playback::PlayState::Paused;
        let paused = waiting_for(&state, Some(&before), covers);
        if game {
            assert!(matches!(paused, Shows::Story(Some(_), _)), "{paused:?}");
        } else {
            assert!(matches!(paused, Shows::Blur(Some(_))), "{paused:?}");
        }
    }
    framed_whole_and_in_the_middle();
}

/// The framed cover's ground, for a cover whose red grows left to right
/// and green top to bottom over a blue of 128 (blurred and shaded: under
/// 70 everywhere): on the CPU the raw cover is shared directly with zero
/// compositing, and on the GPU the shader renders it whole, sharp and in
/// the middle over itself blurred, at any window size (including tiny ones).
fn framed_whole_and_in_the_middle() {
    let cover = Art::new(
        9,
        RgbImage::from_fn(64, 64, |x, y| {
            image::Rgb([(x * 4) as u8, (y * 4) as u8, 128])
        }),
    );
    let waiting = Cue {
        shows: Shows::Waiting(Some(cover.clone())),
        ..Cue::default()
    };
    let mut vis = Visualiser::default();
    let f = vis.step(&waiting, WINDOW, DT);
    assert_eq!(f.ground.of, (Source::Framed(cover.id), WINDOW));
    assert!(
        Arc::ptr_eq(&f.ground.image, &cover.image),
        "raw cover shared without CPU compositing"
    );
    assert_eq!(
        f.picture(WINDOW),
        Some(((320.0, 180.0), WINDOW)),
        "every pixel"
    );

    let _gpu = jodel_testkit::gpu_turn();
    for srgb in [false, true] {
        let mut gpu = match crate::gui::present::Offscreen::new(srgb) {
            Ok(gpu) => gpu,
            Err(e) => {
                jodel_testkit::needs::no_gpu(e);
                return;
            }
        };
        gpu.set_backdrop(Some(&f), WINDOW.0, WINDOW.1);
        let shown = gpu.show_frame(WINDOW.0, WINDOW.1).expect("a frame");
        let at = |x: u32, y: u32| -> [u8; 3] {
            let p = shown[(y * WINDOW.0 + x) as usize];
            [
                ((p >> 16) & 255) as u8,
                ((p >> 8) & 255) as u8,
                (p & 255) as u8,
            ]
        };
        // 135 pixels square (three quarters of 180), in the middle.
        let (x0, y0, side) = (92, 22, 135);
        let cover_s = |p: [u8; 3]| p[2].abs_diff(128) <= 3;
        let blur = |p: [u8; 3]| p[2] < 70;
        let (mx, my) = (x0 + side / 2, y0 + side / 2);
        // The middle: the cover's, as it is.
        let middle = at(mx, my);
        assert!(
            cover_s(middle) && middle[0].abs_diff(126) < 6,
            "srgb={srgb} {middle:?}"
        );
        assert!(middle[1].abs_diff(126) < 6, "srgb={srgb} {middle:?}");
        // Its sides on the expected pixels: the cover's own first and last
        // columns and rows just inside (whole: its darkest and brightest
        // red and green), the blur just outside.
        let (left, right) = (at(x0, my), at(x0 + side - 1, my));
        assert!(cover_s(left) && left[0] < 12, "srgb={srgb} {left:?}");
        assert!(cover_s(right) && right[0] > 240, "srgb={srgb} {right:?}");
        let (top, bottom) = (at(mx, y0), at(mx, y0 + side - 1));
        assert!(cover_s(top) && top[1] < 12, "srgb={srgb} {top:?}");
        assert!(cover_s(bottom) && bottom[1] > 240, "srgb={srgb} {bottom:?}");
        for p in [
            at(x0 - 1, my),
            at(x0 + side, my),
            at(mx, y0 - 1),
            at(mx, y0 + side),
        ] {
            assert!(blur(p), "srgb={srgb} {p:?}");
        }
        // The window's corners: the blurred cover, shaded, as the game-off
        // ground has it.
        let small = ground::small(Some(&cover), WINDOW);
        let (sw, sh) = small.dimensions();
        let corners = [(0, 0), (319, 0), (0, 179), (319, 179)];
        let small_corners = [(0, 0), (sw - 1, 0), (0, sh - 1), (sw - 1, sh - 1)];
        for ((x, y), (sx, sy)) in corners.into_iter().zip(small_corners) {
            let (p, s) = (at(x, y), small.get_pixel(sx, sy).0);
            assert!(blur(p), "srgb={srgb} {p:?}");
            assert!(
                (0..3).all(|i| p[i].abs_diff(s[i]) < 12),
                "srgb={srgb} corner ({x},{y}): {p:?} vs {s:?}"
            );
        }
        // Resizing (including tiny windows) reuses the cover texture cleanly.
        for tiny in [(1, 1), (2, 2), (4, 3), (160, 90)] {
            let resized = vis.step(&waiting, tiny, DT);
            gpu.set_backdrop(Some(&resized), tiny.0, tiny.1);
            let out = gpu.show_frame(tiny.0, tiny.1).expect("tiny frame");
            assert_eq!(out.len(), (tiny.0 * tiny.1) as usize);
        }
    }
}

/// The held song starting: the backdrop goes from its cover to its first
/// scene through black over [`FADE`], eased: the cover alone going dark
/// over the first half, black at the middle, the scene coming up from
/// black over the second, the scene as it is at the end. Without a story
/// (yet) the same fade to the plain ground; the game off, to the blurred
/// cover.
#[test]
fn the_song_starting_fades_from_its_cover_through_black() {
    let s = story([[40, 40, 200], [40, 40, 200]]);
    let green = Art {
        id: 8,
        ..art([40, 200, 40])
    };
    let waiting = Cue {
        shows: Shows::Waiting(Some(green.clone())),
        at: 15.0,
        ..Cue::default()
    };
    let frames = |to: &Cue| {
        let mut v = Visualiser::default();
        let still = v.step(&waiting, WINDOW, DT);
        assert_eq!(
            (still.ground.of.0, still.bright),
            (Source::Framed(green.id), 1.0)
        );
        assert!(still.scene.is_none() && still.look.is_none());
        let steps = (FADE / DT).round() as usize + 1;
        (0..steps)
            .map(|_| v.step(to, WINDOW, DT))
            .collect::<Vec<_>>()
    };
    let half = (FADE / DT / 2.0).round() as usize;
    for to in [
        cue(Some(&s), 15.0),
        cue(None, 15.0),
        blurred(&art([200, 40, 40])),
    ] {
        let f = frames(&to);
        let last = f.len() - 1;
        // Down: the cover, darker frame by frame.
        assert!(f[..half - 1]
            .iter()
            .all(|f| f.ground.of.0 == Source::Framed(green.id)));
        assert!(f[..half - 1].iter().all(|f| f.scene.is_none()));
        assert!(f[..half].windows(2).all(|w| w[1].bright < w[0].bright));
        assert!(f[0].bright > 0.9, "{}", f[0].bright);
        // Black at the middle.
        assert!(f[half - 1].bright < 0.01, "{}", f[half - 1].bright);
        // Up: what shows now, brighter frame by frame, as it is at the end.
        assert!(f[half + 1..last]
            .windows(2)
            .all(|w| w[1].bright > w[0].bright));
        assert!(f[half + 1..]
            .iter()
            .all(|f| f.ground.of.0 != Source::Framed(green.id)));
        assert_eq!(f[last].bright, 1.0);
        assert_eq!(
            f[last].scene.is_some(),
            matches!(to.shows, Shows::Story(Some(_), _))
        );
    }
    let f = frames(&cue(Some(&s), 15.0));
    assert_eq!(f[f.len() - 1].scene.as_ref().expect("a scene").drawn.0, 0);
    // The fade moves by itself, and is done once over.
    let mut v = Visualiser::default();
    v.step(&waiting, WINDOW, DT);
    v.step(&cue(Some(&s), 15.0), WINDOW, DT);
    assert!(v.moving());
    // The scene drawn from its Gaussians: the loading screen gone too.
    let drawn = Cue {
        drawn: drawn_from(&s, 0, true),
        ..cue(Some(&s), 15.0)
    };
    for _ in 0..120 {
        v.step(&drawn, WINDOW, DT);
    }
    assert!(!v.moving());
}

/// Where the choice is made: the mode with the game off shows the cover
/// blurred, no look over it; with it on the story (its cover calm till it
/// comes); the Shader tab, the game off, the song's story where it has one,
/// else its cover sharp; the look over all but the blur.
#[test]
fn the_backdrop_shows_by_the_mode_s_setting_and_by_the_tab() {
    use crate::core::{Screen, Side};
    let s = story([[40, 40, 200], [40, 40, 200]]);
    let red = art([200, 40, 40]);
    let mode = |game| shown_on(Screen::Karaoke, Side::Browser, game);
    let tab = |game| shown_on(Screen::Main, Side::Shader, game);
    let off = shows_for(&mode(false), Some(&s), Some(&red));
    assert!(
        matches!(off, Shows::Blur(Some(ref a)) if a.id == red.id),
        "{off:?}"
    );
    assert!(!off.looked_over(), "the blurred cover as it is, no look");
    let on = shows_for(&mode(true), Some(&s), Some(&red));
    assert!(matches!(on, Shows::Story(Some(_), _)), "{on:?}");
    let coming = shows_for(&mode(true), None, Some(&red));
    assert!(matches!(coming, Shows::Story(None, _)), "{coming:?}");
    let story = shows_for(&tab(false), Some(&s), Some(&red));
    assert!(matches!(story, Shows::Story(Some(_), _)), "{story:?}");
    let cover = shows_for(&tab(false), None, Some(&red));
    assert!(matches!(cover, Shows::Still(Some(_))), "{cover:?}");
    for looked in [&on, &coming, &story, &cover] {
        assert!(looked.looked_over(), "the look over {looked:?}");
    }
}

/// The Shader tab's backdrop: a song with a story shows its scenes (its
/// cover calm under them, the loading screen's); one with only a cover shows the cover sharp,
/// unshaded and still, filling the window; one with neither the built-in
/// picture, light enough and varied for a look to act on, never the dark
/// ground. The tab wants the song's scenes whatever the game; the mode
/// only with its story shown.
#[test]
fn the_shader_tab_shows_the_story_else_the_cover_else_a_picture() {
    use crate::core::{Screen, Side};
    let s = story([[40, 40, 200], [40, 40, 200]]);
    let red = art([200, 40, 40]);
    let mut v = Visualiser::default();
    let shader = shown_on(Screen::Main, Side::Shader, true);
    let tab = |story: Option<&Arc<Showing>>, art: Option<&Art>| Cue {
        shows: shows_for(&shader, story, art),
        at: 15.0,
        ..Cue::default()
    };
    // With a story: its scene.
    let scenes = v.step(&tab(Some(&s), Some(&red)), WINDOW, DT);
    assert_eq!(scenes.scene.expect("a scene").drawn.0, 0);
    assert_eq!(scenes.ground.of.0, Source::Calm(red.id));
    // Only a cover: the cover sharp, as it is, no scene.
    let cover = v.step(&tab(None, Some(&red)), WINDOW, DT);
    assert!(cover.scene.is_none());
    assert_eq!(cover.ground.of, (Source::Cover(red.id), WINDOW));
    let image = &cover.ground.image;
    assert_eq!(image.dimensions(), (64, 36), "the cover's middle, cut wide");
    assert!(image.pixels().all(|p| p.0 == [200, 40, 40]), "not shaded");
    // Neither: the built-in picture, not dark, not flat.
    let none = v.step(&tab(None, None), WINDOW, DT);
    assert!(none.scene.is_none());
    assert_eq!(none.ground.of, (Source::BuiltIn, WINDOW));
    let image = &none.ground.image;
    let light = |p: &image::Rgb<u8>| p.0.iter().map(|&c| u32::from(c)).sum::<u32>() / 3;
    let mean = image.pixels().map(light).sum::<u32>() / (image.width() * image.height());
    assert!(mean > 80, "{mean}");
    let (least, most) = (
        image.pixels().map(light).min(),
        image.pixels().map(light).max(),
    );
    assert!(most.zip(least).is_some_and(|(m, l)| m - l > 60));
    // The tab wants the scenes with the game off too; the mode not.
    let wanted =
        |screen, side, game| crate::core::karaoke::scenes_shown(&shown_on(screen, side, game));
    assert!(wanted(Screen::Main, Side::Shader, false));
    assert!(wanted(Screen::Main, Side::Shader, true));
    assert!(wanted(Screen::Karaoke, Side::Browser, true));
    assert!(!wanted(Screen::Karaoke, Side::Browser, false));
    assert!(!wanted(Screen::Main, Side::Karaoke, true));
}

/// The Shader tab with nothing queued: its look moves with the made-up
/// song, on a clock of its own running a frame's time each frame (whatever
/// the position says), its beat pulsing and its choruses coming, the
/// frames kept coming for it; left, it is let go and nothing moves by
/// itself. A song queued (analysed or not) is heard instead, and nowhere
/// but on the tab is the made-up song.
#[test]
fn the_shader_tab_without_a_song_moves_its_look_with_a_made_up_beat() {
    use crate::core::shader_tab::made_up_beat;
    use crate::core::{Screen, Side};
    use jodel_looks::Driver;
    let tab = shown_on(Screen::Main, Side::Shader, false);
    assert!(made_up_beat(&tab));
    let mut queued = shown_on(Screen::Main, Side::Shader, false);
    queued.queue.paths.push("/music/a song.flac".into());
    assert!(!made_up_beat(&queued), "a song queued, not analysed yet");
    assert!(!made_up_beat(&shown_on(
        Screen::Karaoke,
        Side::Browser,
        true
    )));
    let mut looks = song_look::Looks::default();
    let (mut times, mut beats, mut chorus) = (Vec::new(), Vec::new(), 0.0f32);
    for _ in 0..(40.0 / DT) as usize {
        let heard = looks.hear(&tab, (None, true), (3.0, DT));
        let cue = looks
            .cue(&tab, (None, song_look::Under::BuiltIn, &heard), DT, WINDOW)
            .expect("the tab's look");
        assert!(
            cue.curves.is_some(),
            "the made-up song's curves, for the strength too"
        );
        times.push(cue.t);
        beats.push(cue.signals.get(Driver::Beat));
        chorus = chorus.max(cue.signals.get(Driver::Chorus));
        assert!(looks.made_up());
    }
    assert!(
        times
            .windows(2)
            .all(|w| (w[1] - w[0] - f64::from(DT)).abs() < 1e-6),
        "a frame's time each frame"
    );
    let (least, most) = beats
        .iter()
        .fold((1.0f32, 0.0f32), |(l, m), &b| (l.min(b), m.max(b)));
    assert!(least < 0.05 && most > 0.8, "{least} {most}");
    assert!(chorus > 0.9, "{chorus}");
    looks.left();
    assert!(!looks.made_up(), "let go");
}

/// The scene is graded as the frame's cue says (the theme in force then):
/// another grade is the next frame's, whole.
#[test]
fn a_scene_is_graded_by_the_theme_of_its_frame() {
    use crate::theme::{CLASSIC, HALLOWEEN};
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let graded = |grade| Cue {
        grade,
        ..cue(Some(&s), 15.0)
    };
    let mut v = Visualiser::default();
    let grade = |f: BackdropFrame| {
        let look = f.scene.expect("a scene").drawn.1;
        [look.tint, [look.curve[0], look.curve[1], 0.0, 0.0]]
    };
    for theme in [&CLASSIC, &HALLOWEEN, &CLASSIC] {
        let drawn = grade(v.step(&graded(theme.grade), WINDOW, DT));
        assert_eq!(drawn, theme.grade.uniform(), "{}", theme.name);
    }
}

/// The theme's shader is the theme in force's in the mode (Classic's
/// spotlights, Halloween none), the game on or off; never on the Shader
/// tab. A frame carries it with the song's time and its music.
#[test]
fn the_theme_s_shader_is_drawn_in_the_mode_not_on_the_shader_tab() {
    use crate::core::{Screen, Side};
    use crate::theme::HALLOWEEN;
    let spotlights = Some(&super::spotlights::SHADER);
    for game in [false, true] {
        let mut mode = shown_on(Screen::Karaoke, Side::Browser, game);
        assert_eq!(shader_for(&mode), spotlights);
        mode.config.karaoke_theme = &HALLOWEEN;
        assert_eq!(shader_for(&mode), None);
        assert_eq!(
            shader_for(&shown_on(Screen::Main, Side::Shader, game)),
            None
        );
    }
    let s = story([[40, 40, 200], [40, 40, 200]]);
    let lit = Cue {
        shader: spotlights,
        ..cue(Some(&s), 15.0)
    };
    let mut v = Visualiser::default();
    let frame = v.step(&lit, WINDOW, DT).theme.expect("its shader");
    assert_eq!(
        (frame.shader, frame.time),
        (&super::spotlights::SHADER, 15.0)
    );
    assert!(v.step(&cue(Some(&s), 15.0), WINDOW, DT).theme.is_none());
}

/// The look over the backdrop takes the palette of the scene showing.
#[test]
fn the_look_takes_the_palette_of_the_scene_showing() {
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let mut v = Visualiser::default();
    let first = v.step(&cue(Some(&s), 15.0), WINDOW, DT);
    assert_eq!(first.palette()[0].rgb, [200, 40, 40]);
    let second = v.step(&cue(Some(&s), 30.0), WINDOW, DT);
    assert_eq!(second.palette()[0].rgb, [40, 40, 200]);
}

/// The GPU's frames: without the game the red cover blurred and dark; with
/// it the plain ground (dark, not black) before the story, and still while
/// its scene has no Gaussians to be drawn from (never its blue picture);
/// the Shader tab's red cover sharp, as bright as it
/// is; a song waited for, its green cover framed sharp in the middle (its
/// sides from one pixel to the next, the blurred cover dark out to the
/// corners), then the fade through black to the ground; black and nothing
/// held once the backdrop is gone.
#[test]
fn the_backdrop_draws_the_plain_ground_on_the_gpu_until_a_scene_is_drawn() {
    let Some(mut gpu) = super::tests_viewer::offscreen() else {
        return;
    };
    let (w, h) = (256u32, 144u32);
    let mut shown = |f: Option<&BackdropFrame>| {
        gpu.set_backdrop(f, w, h);
        gpu.show_frame(w, h).expect("a frame")
    };
    let rgb = |p: u32| [(p >> 16) & 255, (p >> 8) & 255, p & 255];
    let middle = (h / 2 * w + w / 2) as usize;
    let mut v = Visualiser::default();
    let s = story([[40, 40, 220], [40, 40, 220]]);
    let red = blurred(&art([220, 40, 40]));
    let [r, g, b] = rgb(shown(Some(&v.step(&red, (w, h), DT)))[middle]);
    assert!(r > 2 * g && r > 2 * b && r < 160, "{:?}", [r, g, b]);
    let plain = |[r, g, b]: [u32; 3]| (10..60).contains(&r) && r.abs_diff(b) < 10 && g < 60;
    let [r, g, b] = rgb(shown(Some(&v.step(&cue(None, 12.0), (w, h), DT)))[middle]);
    assert!(plain([r, g, b]), "{:?}", [r, g, b]);
    let [r, g, b] = rgb(shown(Some(&v.step(&cue(Some(&s), 15.0), (w, h), DT)))[middle]);
    assert!(plain([r, g, b]), "{:?}", [r, g, b]);
    let still = Cue {
        shows: Shows::Still(Some(art([220, 40, 40]))),
        ..Cue::default()
    };
    let [r, g, b] = rgb(shown(Some(&v.step(&still, (w, h), DT)))[middle]);
    assert!(r > 200 && g < 60 && b < 60, "{:?}", [r, g, b]);
    // A song waited for: its cover framed, 108 pixels square (three
    // quarters of 144) in the middle, sharp; once it starts, black at the
    // fade's middle, its scene at the end.
    let waiting = Cue {
        shows: Shows::Waiting(Some(Art {
            id: 8,
            ..art([40, 220, 40])
        })),
        ..Cue::default()
    };
    let framed = shown(Some(&v.step(&waiting, (w, h), DT)));
    let at = |x: u32, y: u32| rgb(framed[(y * w + x) as usize]);
    let cover = |[r, g, b]: [u32; 3]| g > 210 && r < 60 && b < 60;
    let blur = |[r, g, b]: [u32; 3]| g < 120 && r < 40 && b < 40;
    let (x0, y0, side) = (74, 18, 108);
    let (mx, my) = (w / 2, h / 2);
    assert!(cover(at(mx, my)), "{:?}", at(mx, my));
    for (inside, outside) in [
        ((x0, my), (x0 - 1, my)),
        ((x0 + side - 1, my), (x0 + side, my)),
        ((mx, y0), (mx, y0 - 1)),
        ((mx, y0 + side - 1), (mx, y0 + side)),
    ] {
        let (i, o) = (at(inside.0, inside.1), at(outside.0, outside.1));
        assert!(cover(i) && blur(o), "{inside:?} {i:?}, {outside:?} {o:?}");
    }
    for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
        let p = at(x, y);
        assert!(blur(p) && p[1] > 60, "{p:?}");
    }
    let half = (FADE / DT / 2.0).round() as usize;
    let mut fading = (0..).map(|_| v.step(&cue(Some(&s), 15.0), (w, h), DT));
    let middle_frame = fading.nth(half - 1).expect("a frame");
    let dark = rgb(shown(Some(&middle_frame))[middle]);
    assert!(dark.iter().all(|&c| c < 4), "{dark:?}");
    let end = fading.nth(half + 1).expect("a frame");
    assert_eq!(end.bright, 1.0);
    let [r, g, b] = rgb(shown(Some(&end))[middle]);
    assert!(plain([r, g, b]), "{:?}", [r, g, b]);
    // The spotlights over the plain ground: their beams lighten it, here
    // and not there, and move as the song goes on.
    let ground = shown(Some(&v.step(&cue(None, 12.0), (w, h), DT)));
    let lit = |at: f64| Cue {
        shader: Some(&super::spotlights::SHADER),
        ..cue(None, at)
    };
    let first = shown(Some(&v.step(&lit(12.0), (w, h), DT)));
    let luma = |p: u32| rgb(p).iter().sum::<u32>();
    let lighter = (0..first.len()).filter(|&i| luma(first[i]) > luma(ground[i]) + 6);
    let lighter = lighter.count();
    assert!(
        lighter > first.len() / 20 && lighter < first.len() * 9 / 10,
        "{lighter}"
    );
    let later = shown(Some(&v.step(&lit(20.0), (w, h), DT)));
    assert_ne!(first, later, "sweeping");
    let gone = shown(None);
    assert_eq!(gone[middle] & 0x00ff_ffff, 0);
}

/// The GPU's word on the story `s`'s scene `index`: drawn from its
/// Gaussians or not.
fn drawn_from(s: &Showing, index: usize, from_gaussians: bool) -> Option<gpu::SceneDrawn> {
    Some(gpu::SceneDrawn {
        story: s.story.id,
        index,
        from_gaussians,
    })
}

/// `n` frames of the story `s` at `at` on (the song's clock going on a
/// frame each), the GPU's word `drawn` on each: the loading screen's share
/// each, and what it waits for in the last.
fn loading_frames(
    v: &mut Visualiser,
    s: &Arc<Showing>,
    (at, n): (f64, usize),
    drawn: Option<gpu::SceneDrawn>,
) -> (Vec<f32>, loading::Waits) {
    let mut waits = loading::Waits::Nothing;
    let shares = (0..n)
        .map(|k| {
            let c = Cue {
                drawn,
                ..cue(Some(s), at + k as f64 * f64::from(DT))
            };
            let f = v.step(&c, WINDOW, DT);
            let shown = f.loading.expect("the loading screen while the story shows");
            assert_eq!(f.cover, shown.share);
            waits = shown.waits;
            shown.share
        })
        .collect();
    (shares, waits)
}

/// The story's scene not drawn from its Gaussians yet: the loading screen
/// whole as long as that takes, saying what it waits for (the story not
/// there yet, the scene's Gaussians none made here, the GPU); once the GPU
/// says it drew the scene so, it fades out over half a second, the cover
/// having shown a second at the least; and all the while the scenes follow
/// the song's clock, the song never waiting for it.
#[test]
fn the_loading_screen_shows_till_the_scene_is_drawn_and_fades_out() {
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let mut v = Visualiser::default();
    // No story yet.
    let f = v.step(&cue(None, 12.0), WINDOW, DT);
    let shown = f.loading.expect("the loading screen");
    assert_eq!((shown.share, shown.waits), (1.0, loading::Waits::Story));
    // The story, its scene not drawn (no Gaussians made in this one).
    let (shares, waits) = loading_frames(&mut v, &s, (15.0, 120), None);
    assert!(shares.iter().all(|&c| c == 1.0));
    assert_eq!(waits, loading::Waits::Made);
    assert!(v.moving(), "frames keep coming while it shows");
    // The scenes go on with the song meanwhile.
    let f = v.step(&cue(Some(&s), 30.0), WINDOW, DT);
    assert_eq!((f.scene.expect("a scene").drawn.0, f.cover), (1, 1.0));
    // Drawn from its Gaussians: shown its least long ago, it fades at once.
    let (shares, waits) = loading_frames(&mut v, &s, (30.0, 40), drawn_from(&s, 1, true));
    assert_eq!(waits, loading::Waits::Nothing);
    assert!(shares.windows(2).all(|w| w[1] <= w[0]), "{shares:?}");
    assert!(shares[1] < 1.0 && shares[1] > 0.9, "{shares:?}");
    assert_eq!(*shares.last().expect("frames"), 0.0);
    let gone = shares.iter().position(|&c| c == 0.0).expect("gone");
    assert!((28..=33).contains(&gone), "{gone}: {shares:?}");
    assert!(!v.moving());
    // Drawn as its picture alone, or another scene: not ready.
    let mut w = Visualiser::default();
    let (shares, waits) = loading_frames(&mut w, &s, (30.0, 90), drawn_from(&s, 1, false));
    assert!(shares.iter().all(|&c| c == 1.0) && waits == loading::Waits::Made);
    let (shares, _) = loading_frames(&mut w, &s, (30.0, 90), drawn_from(&s, 0, true));
    assert!(shares.iter().all(|&c| c == 1.0));
}

/// Everything ready from the first frame, the cover still shows a second
/// before it fades: never a flash of it.
#[test]
fn the_loading_screen_shows_a_second_even_when_all_is_ready() {
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let mut v = Visualiser::default();
    let (shares, _) = loading_frames(&mut v, &s, (15.0, 59), drawn_from(&s, 0, true));
    assert!(shares.iter().all(|&c| c == 1.0), "{shares:?}");
    let (shares, _) = loading_frames(&mut v, &s, (16.0, 40), drawn_from(&s, 0, true));
    assert!(shares[2] < 1.0 && *shares.last().expect("frames") == 0.0);
}

/// A seek into a scene not drawn from its Gaussians (the GPU still saying
/// it drew the one before) brings the loading screen back whole within a
/// fifth of a second, and it shows its least again; a cut to a scene sent
/// over ahead (the GPU's word a frame late) does not.
#[test]
fn a_seek_brings_the_loading_screen_back_a_cut_does_not() {
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let mut v = Visualiser::default();
    let (shares, _) = loading_frames(&mut v, &s, (12.0, 120), drawn_from(&s, 0, true));
    assert_eq!(*shares.last().expect("frames"), 0.0);
    // The cut at 25 s: one frame of the old word, then the new one's.
    let (shares, _) = loading_frames(&mut v, &s, (24.99, 2), drawn_from(&s, 0, true));
    assert_eq!(shares, [0.0, 0.0]);
    let (shares, _) = loading_frames(&mut v, &s, (25.03, 30), drawn_from(&s, 1, true));
    assert!(shares.iter().all(|&c| c == 0.0));
    // A seek back into scene 0, its Gaussians not on the GPU now.
    let (shares, waits) = loading_frames(&mut v, &s, (12.0, 15), drawn_from(&s, 1, true));
    assert_eq!(*shares.last().expect("frames"), 1.0, "{shares:?}");
    assert_eq!(waits, loading::Waits::Made);
    let (shares, _) = loading_frames(&mut v, &s, (12.3, 50), drawn_from(&s, 0, true));
    assert!(shares.iter().all(|&c| c == 1.0), "its least again");
}

/// Another story (the next song's) shows the loading screen from its
/// start; a backdrop that is not the story has none.
#[test]
fn a_new_story_shows_the_loading_screen_again() {
    let a = story([[200, 40, 40], [40, 40, 200]]);
    let other = Story::new(&["c".into(), "d".into()], a.story.scenes.clone());
    let b = Arc::new(Showing::new(Arc::new(other), None));
    assert_ne!(a.story.id, b.story.id);
    let mut v = Visualiser::default();
    let (shares, _) = loading_frames(&mut v, &a, (12.0, 120), drawn_from(&a, 0, true));
    assert_eq!(*shares.last().expect("frames"), 0.0);
    let (shares, _) = loading_frames(&mut v, &b, (12.0, 50), drawn_from(&b, 0, true));
    assert!(shares.iter().all(|&c| c == 1.0), "{shares:?}");
    let blur = v.step(&blurred(&art([200, 40, 40])), WINDOW, DT);
    assert!(blur.loading.is_none() && blur.cover == 0.0);
}

/// Under the story the ground is the song's cover, sharp, still and a
/// little shaded, filling the window (the loading screen's); the gradient
/// without one.
#[test]
fn the_loading_screen_s_ground_is_the_cover_calm() {
    let s = story([[200, 40, 40], [40, 40, 200]]);
    let red = art([200, 40, 40]);
    let c = Cue {
        shows: Shows::Story(Some(Arc::clone(&s)), Some(red.clone())),
        at: 15.0,
        ..Cue::default()
    };
    let f = Visualiser::default().step(&c, WINDOW, DT);
    assert_eq!(f.ground.of, (Source::Calm(red.id), WINDOW));
    let image = &f.ground.image;
    assert_eq!(image.dimensions(), (64, 36), "the cover's middle, cut wide");
    let p = image.get_pixel(10, 10).0;
    assert!(
        p[0] > 100 && p[0] < 200 && p[1] < 40,
        "shaded a little: {p:?}"
    );
    assert_eq!(f.cover, 1.0);
}
