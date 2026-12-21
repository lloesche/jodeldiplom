//! The stage's scene as the window draws it ([`Stage::scene`]): the result
//! screen while one shows; else the song's lane where the stage draws it
//! or the lyrics set in the middle where it does not, the score under
//! either (where the window's pixmap had it); Next's button over it all
//! while Karaoke mode waits for it ([`super::next`]); and the count-in
//! over everything, last; nothing where none of those shows. What takes
//! clicks in it is kept as drawn ([`Stage::targets`]; in Edit Mode, the
//! words and the lines too: [`Stage::edit_targets`]), under it all Edit
//! Mode's fog while it shows.

use super::gpu::StageFrame;
use super::next::{Look, Place};
use super::{clip, Song, Stage, Tint};
use crate::core::keymap::Op;
use crate::view::karaoke::KaraokePicture;

impl Stage {
    /// The stage for `picture` in the window's `area` (pixels): the result
    /// screen (in `tint`) while one shows; else `song`'s lane where the
    /// stage draws it (`lane`: [`super::wanted`]) at `heard` seconds into
    /// it, `dt` after the frame before, or the lyrics set in the middle
    /// where it does not; the score under it, kept above the controls' bar
    /// while it shows; Next's button over it all while the mode waits for
    /// it; and the count-in (or the cue) over everything, drawn last, kept
    /// above the controls' bar too (never over the result screen). None
    /// where there is nothing to draw.
    pub fn scene(
        &mut self,
        (song, lane): (&Song, bool),
        picture: &KaraokePicture,
        area: (f32, f32, f32, f32),
        (heard, dt): (f64, f32),
        tint: &Tint,
    ) -> Option<StageFrame> {
        let starts = song.singing.starts();
        if starts != self.starts {
            self.new_run(starts);
        }
        self.targets.clear();
        self.edit = super::edit::Targets::default();
        // What lies under the lane (as the pixmap did): the score; without
        // the lane, the lines set in the middle under it, their bubbles over
        // it (with the lane, none of that layout: the lane's panel holds the
        // lines, the song's heading as it starts too, [`super::lines`]).
        // The count-in (and the cue after a break) over it all, last. The
        // lane's choice is made twice: the lines set in the middle must go
        // in before the score (under it), the lane's frame after the result
        // screen is known (which stands instead of both).
        let (mut under, mut over, mut sprays) = (Vec::new(), Vec::new(), Vec::new());
        let into = (&mut under, &mut over, &mut sprays);
        let rim = if lane {
            None
        } else {
            self.lyrics(into, picture, area)
        };
        self.score(&mut under, picture, area, dt, song.theme);
        let (x, y, w, h) = area;
        let above = [x, y, x + w, y + h * (1.0 - picture.bar)];
        if picture.controls.is_some() {
            clip(&mut under, 0, above);
        }
        let word = picture.next.map_or("Next", |n| n.word.text());
        let place = Place::of(self, area, picture.reach, word);
        let dress = (tint, song.theme);
        let result = self.result(picture, dress, area, &place);
        let shows_result = result.is_some();
        let (mut frame, button, always) = match result {
            Some((frame, button)) => (frame, button, true),
            None => {
                let mut frame = if lane {
                    self.frame(song, picture, area, heard, dt)
                } else {
                    self.rim_shine((&mut over, &mut sprays), (song, heard), rim);
                    let clock = crate::core::lag::sung_clock(heard, song.late) as f32;
                    StageFrame::bare(clock, song.theme)
                };
                under.append(&mut frame.instances);
                under.append(&mut over);
                frame.instances = under;
                frame.sprays.append(&mut sprays);
                let button = picture.next.map(|n| Look::still(n.ready));
                (frame, button, lane)
            }
        };
        // Behind it all, what the theme makes over the backdrop in felt and
        // clay (its near snow, petals, leaves, the sun, the moon) where it
        // dresses the backdrop; then the bursts' figures made in felt and
        // clay where their motions have them now.
        let unit = super::shapes::made::unit(area.3);
        if let Some(felt) = song.backdrop_felt() {
            let mut kit = crate::gui::fx::crafts::Kit::new(unit, &mut frame.behind);
            felt(&mut kit, (area.2, area.3), heard as f32);
        }
        frame.craft(unit);
        // Edit Mode's fog over the backdrop, under everything on the stage.
        if let Some(edit) = song.edit.as_ref().filter(|e| e.shown > 0.0) {
            frame.instances.insert(0, Stage::fog(edit, song, area));
        }
        if let Some(look) = button {
            self.next_button(&mut frame.top, &place, look, song.theme);
        }
        // The count-in last of all: over the lane, the effects and the
        // shapes over everything, at the start and on resuming alike;
        // never over the result screen (its certificate stands alone).
        if !shows_result {
            let from = frame.top.len();
            self.count(&mut frame.top, picture, area, song.theme);
            if picture.controls.is_some() {
                clip(&mut frame.top, from, above);
            }
        }
        frame.uploads.append(&mut self.atlas.uploads);
        let empty = frame.behind.is_empty()
            && frame.instances.is_empty()
            && frame.top.is_empty()
            && frame.sprays.is_empty();
        (always || !empty).then_some(frame)
    }

    /// The singing's scoring started over (its `starts`th start: a new run
    /// of the game, the notes made anew, a seek back far, the song's end
    /// taken): nothing of the run before is kept ([`super::RunLooks`]: the
    /// glow and the rung, the effects held and playing out, the bursts and
    /// sparks, the meter, the badge, the arrow, the score's counter at rest
    /// on nothing). Its text, what is on the GPU and the result screen's own
    /// stay: the result of the song before shows on until Next.
    fn new_run(&mut self, starts: u64) {
        self.run = super::RunLooks::default();
        self.starts = starts;
    }
    /// What takes clicks on the stage as drawn last, where (left, top,
    /// right, bottom in the window's pixels), and what a click does there:
    /// Next's button while it shows.
    pub fn targets(&self) -> &[([f32; 4], Op)] {
        &self.targets
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::core::karaoke::controls;
    use crate::core::singing::Singing;
    use crate::core::State;
    use crate::gui::screens::karaoke::mode;
    use crate::gui::stage::gpu::Instance;
    use crate::view::karaoke::Next;

    /// The mode waiting for Next in a window `height` points high, its
    /// controls' bar and their reach as the window lays them out.
    fn waiting(height: f32, ready: bool) -> KaraokePicture {
        let mut state = State::new("/m".into(), Config::default());
        state.fit.controls_reach = mode::reach(height);
        KaraokePicture {
            bar: mode::bar_share(height),
            reach: controls::reach(&state),
            lines: Vec::new(),
            count: None,
            cue: None,
            controls: None,
            next: Some(Next {
                ready,
                word: crate::view::karaoke::Word::Next,
            }),
            before: Vec::new(),
            moved: 1.0,
            score: None,
            result: None,
        }
    }

    /// Waiting with no result and no lane: Next alone at the right, its
    /// bottom above the controls' reach (where the pointer brings them
    /// up: points from the window's bottom), in windows wide, narrow,
    /// upright and short; a little above the middle where the window is
    /// tall enough; its target where it is drawn, its word and arrow on
    /// it; greyed it is still Next. Nothing waits: no frame, no target.
    #[test]
    fn next_shows_alone_at_the_right_out_of_the_controls_reach() {
        let mut stage = Stage::default();
        let singing = Singing::default();
        let song = Song::new(&singing, Vec::new(), None);
        let sizes = [
            (1600.0, 900.0),
            (1280.0, 800.0),
            (1024.0, 768.0),
            (800.0, 480.0),
            (640.0, 800.0),
            (500.0, 900.0),
            (600.0, 1000.0),
            (1280.0, 200.0),
        ];
        for ((w, h), ready) in sizes.into_iter().flat_map(|s| [(s, true), (s, false)]) {
            let area = (0.0, 0.0, w, h);
            let picture = waiting(h, ready);
            let frame = stage.scene((&song, false), &picture, area, (0.0, 0.0), &Tint::STAGE);
            let frame = frame.expect("Next");
            let &[(at, op)] = stage.targets() else {
                panic!("{:?}", stage.targets())
            };
            assert_eq!(op, Op::KaraokeNext);
            let [x0, y0, x1, y1] = at;
            let size = format!("{w} x {h}: {at:?}");
            assert!(x1 < w && x1 > w * 0.95 && x0 > w * 0.6, "{size}");
            assert!(y1 <= h * (1.0 - picture.reach), "{size}: {}", picture.reach);
            if h >= 480.0 {
                assert!(y0 > h * 0.3 && y1 < h * 0.5, "{size}");
            }
            let inside = |i: &Instance| {
                let [a, b, c, d] = i.quad;
                let (cx, cy) = ((a + c) / 2.0, (b + d) / 2.0);
                (x0..=x1).contains(&cx) && (y0..=y1).contains(&cy)
            };
            assert!(frame.top.len() > 3, "the pill, its word, its arrow");
            assert!(frame.top.iter().all(inside), "{size}");
            let gold = frame
                .top
                .iter()
                .find(|i| i.quad[0] <= x0 && i.quad[2] >= x1);
            assert!(gold.is_some(), "the pill drawn round its target");
        }
        let mut idle = waiting(900.0, true);
        idle.next = None;
        let area = (0.0, 0.0, 1600.0, 900.0);
        let frame = stage.scene((&song, false), &idle, area, (0.0, 0.0), &Tint::STAGE);
        assert!(frame.is_none() && stage.targets().is_empty());
    }

    /// With the song's lane, nothing of the lyrics' centred layout is set:
    /// no text in the lane's glass, in a long pause (its ♪) or as the song
    /// starts or waits (its title, its artist, a warning or a note); the
    /// heading in the lane's panel under it instead, its third row inside
    /// the felt. Without the lane, all of them in the middle, as before.
    #[test]
    fn with_the_lane_no_lyric_layout_is_set_over_it() {
        use crate::gui::stage::gpu::Shape;
        use crate::view::karaoke::{LineKind, LyricLine};
        let line = |text: &str, kind: LineKind, id: Option<usize>| LyricLine {
            text: text.into(),
            fill: 0.0,
            kind,
            id,
            alpha: 1.0,
            notes: Vec::new(),
            hits: Vec::new(),
            liquid: Vec::new(),
            trail: Vec::new(),
            voice: None,
        };
        let pause = vec![
            line("the sky was the limit", LineKind::Previous, Some(7)),
            line("♪", LineKind::Pause, None),
            line("into the great wide open", LineKind::Next, Some(8)),
            line("under them skies of blue", LineKind::Next, Some(9)),
        ];
        let heading = |under: LyricLine| {
            vec![
                line("Un-Break My Heart", LineKind::Title, None),
                line("Toni Braxton", LineKind::Artist, None),
                under,
            ]
        };
        let warned = heading(line(
            crate::core::karaoke::HEARD_WARNING,
            LineKind::Warning,
            None,
        ));
        let preparing = heading(line("⠋ Being prepared: the stems", LineKind::Note, None));
        let singing = Singing::default();
        let song = Song::new(&singing, Vec::new(), None);
        for (w, h) in [(1600.0, 900.0), (1280.0, 800.0), (640.0, 800.0)] {
            let area = (0.0, 0.0, w, h);
            let glass = crate::gui::stage::Lane::new(area, 0.0).glass(area).rect();
            let panel = crate::gui::stage::lines::felt_top(area);
            for (lines, in_panel) in [
                (pause.clone(), 1),
                (warned.clone(), 3),
                (preparing.clone(), 3),
            ] {
                let mut picture = waiting(h, true);
                (picture.lines, picture.next) = (lines, None);
                let mut stage = Stage::default();
                let frame = stage.scene((&song, true), &picture, area, (1.0, 0.0), &Tint::STAGE);
                let frame = frame.expect("the lane");
                let all = || frame.instances.iter().chain(&frame.top);
                let texts: Vec<&Instance> = all().filter(|i| i.is(Shape::Text)).collect();
                let [x0, y0, x1, y1] = glass;
                for t in &texts {
                    let [a, b, c, d] = t.quad;
                    let inside = a < x1 && c > x0 && b < y1 && d > y0;
                    assert!(!inside, "{w}x{h}: {t:?} in {glass:?}");
                }
                let under: Vec<&&Instance> = texts.iter().filter(|t| t.quad[1] >= panel).collect();
                // (A line may wrap onto rows in a narrow window.)
                assert!(
                    (in_panel..=in_panel + 1).contains(&under.len()),
                    "{w}x{h}: {:?}",
                    picture.lines
                );
                // All of them on the panel's felt.
                let felt = all()
                    .find(|i| i.is(Shape::Felt) && i.shape[1] > panel)
                    .expect("the panel");
                let felt_bottom = felt.shape[1] + felt.shape[3];
                for t in &under {
                    let ink = t.quad[3] - crate::gui::big_text::COVER_PAD as f32 * 2.0;
                    assert!(ink <= felt_bottom, "{w}x{h}: {t:?} under {felt_bottom}");
                }
                // Without the lane: every line set in the middle.
                let mut stage = Stage::default();
                let frame = stage.scene((&song, false), &picture, area, (1.0, 0.0), &Tint::STAGE);
                let runs = crate::gui::stage::runs(&frame.expect("the lines").instances);
                // (A long line in runs of words.)
                assert!(runs.len() >= picture.lines.len(), "{w}x{h}");
            }
        }
    }
    /// With the lane off and nothing else to show, a theme's things over the
    /// backdrop (Winter's near snow) still show, behind everything; not
    /// where the backdrop is not dressed (the Shader tab), nor in a theme
    /// with none.
    #[test]
    fn the_backdrop_s_felt_shows_with_nothing_else() {
        let singing = Singing::default();
        let mut song = Song::new(&singing, Vec::new(), None);
        song.theme = &crate::theme::WINTER;
        let mut idle = waiting(900.0, true);
        idle.next = None;
        let area = (0.0, 0.0, 1600.0, 900.0);
        let mut stage = Stage::default();
        let frame = stage.scene((&song, false), &idle, area, (3.0, 0.0), &Tint::STAGE);
        let frame = frame.expect("the snow");
        assert!(!frame.behind.is_empty() && frame.instances.is_empty());
        song.backdrop = false;
        let none = stage.scene((&song, false), &idle, area, (3.0, 0.0), &Tint::STAGE);
        assert!(none.is_none());
    }
}
