//! Karaoke mode's backdrop on the GPU, by the game's setting ([`Shows`],
//! [`crate::core::karaoke::Show::story`]): without it (or where no stories
//! are made) the song's cover blurred heavily, dark and still, filling the
//! window ([`ground`]); with it the song's story, its scenes
//! ([`crate::work::scenes`]) each filling the window in turn, cut in on the
//! song's bars through the whole song ([`scenes`]), moving with the music:
//! a slow 3D Ken Burns paced by the beat ([`glide`]), the camera kicked
//! by the beat and thumped by the kick drum, harder as the singer climbs
//! the tiers, a cut
//! landing with a punch, a phrase landing flaring it, a
//! section begun and the singer's glow lifting its light ([`music`],
//! [`pulse`]). Each scene is drawn from its Gaussians only; until they are
//! drawn (the song started or sought, the story or its Gaussians not made
//! yet) the loading screen shows the song's cover, calm and still, and
//! fades into the scene once it is ([`loading`]); the song never waits
//! for it. The theme's own shader draws over either, in the mode and
//! not on the Shader tab ([`theme_shader`]: Classic's spotlights,
//! [`spotlights`]), and a look after it over the story, never over the
//! blurred cover ([`song_look`], [`Shows::looked_over`]): the theme's,
//! where it has one (neither has), else none; the Shader tab's on the tab.
//! A song has no look of its own. The text needs
//! nothing of it: the lane has its glass, the bubbles their dark bodies
//! and the lyrics their dark outline. The game switched mid-song cuts from
//! one to the other. While the mode waits to start a song, the game on or
//! off, that song's cover shows whole and sharp, framed in the middle of
//! the window over itself blurred ([`Shows::Waiting`], [`ground::framed_layout`]),
//! and as it starts the backdrop fades from it through black ([`FADE`]) to
//! what shows for it then. The Shader tab shows the song's story's scenes
//! as the mode does wherever the song has them (the game on or off); without
//! them its cover, sharp and still, else a built-in picture
//! ([`Shows::of`]): always a picture for the look to act on.
//!
//! [`Visualiser`] is the processor's side, frame by frame: the ground (the
//! blurred cover without the game; with it the cover calm, the loading
//! screen's, laid over the scenes until they are drawn (the plain dark
//! gradient without a cover); the Shader tab's sharp picture; the cover of
//! the song waited for, framed), the fade out of that cover, the loading
//! screen, the story as shown (cut on the song's analysis), the music
//! felt, the scene's numbers for the shader and the look's
//! ([`BackdropFrame`]). [`gpu`] draws it at its share of the window's
//! size. The stage's widget ([`super::stage_view`]) draws it as Karaoke
//! mode's ground, under the stage.

mod framed;
pub mod glide;
pub mod gpu;
pub mod ground;
pub mod leaves;
pub mod loading;
pub mod look;
pub mod moon;
pub mod music;
pub mod petals;
pub mod preview;
pub mod pulse;
pub mod scenes;
pub mod skybox;
pub mod snow;
pub mod song_look;
pub mod splats;
pub mod spotlights;
pub mod summer;
pub mod theme_shader;
pub mod viewer;
pub mod viewer_quality;

use std::sync::Arc;

use image::RgbImage;
use jodel_playback::PlayState;

use self::music::{Feel, Hearing, Song};
use crate::app::App;
use crate::work::art::Art;
use crate::work::picture::Swatch;

/// What the backdrop shows: the song's cover blurred alone, filling the
/// window (none: the gradient); the song's story's scenes over its cover
/// calm, the loading screen's (none yet: the cover alone; no cover: the
/// plain dark gradient); on the Shader tab, the song's cover sharp and
/// still (none: the built-in picture); or, while the mode waits to start
/// a song, that song's cover whole and sharp, framed over itself blurred
/// (none: the gradient).
#[derive(Clone, Debug)]
pub enum Shows {
    /// The blurred cover.
    Blur(Option<Art>),
    /// The story, as shown, and the song's cover, the loading screen's
    /// ([`loading`]; none: the gradient).
    Story(Option<Arc<scenes::Showing>>, Option<Art>),
    /// The cover sharp and still.
    Still(Option<Art>),
    /// The cover of the song the mode waits to start, framed on the GPU
    /// ([`crate::core::karaoke::awaited`], [`ground::framed_layout`]); once it
    /// starts, the backdrop fades from it through black to what shows then
    /// ([`FADE`]).
    Waiting(Option<Art>),
}

impl Default for Shows {
    fn default() -> Shows {
        Shows::Blur(None)
    }
}

impl Shows {
    /// What the backdrop shows for `state`, with the song heard's `story`
    /// as shown (none: it has none, or `scenes` are not wanted:
    /// [`crate::core::karaoke::scenes_shown`]), its cover `art`, and the
    /// cover of the song the mode waits to start (`awaited`: never another
    /// song's). On the Shader tab the story where the song has one, else
    /// its cover sharp and still, else the built-in picture: never the
    /// dark ground. In the mode, while it waits to start a song (the game
    /// on or off: [`crate::core::karaoke::awaited`]), that song's cover
    /// framed, never the song before's story or cover; else the
    /// story where it shows it (its cover calm till it comes), else the
    /// blurred cover. A song paused mid-song keeps its story.
    pub fn of(
        state: &crate::core::State,
        scenes: bool,
        story: Option<Arc<scenes::Showing>>,
        (art, awaited): (Option<&Art>, Option<&Art>),
    ) -> Shows {
        if crate::core::shader_tab::shows(state) {
            story.map_or_else(
                || Shows::Still(art.cloned()),
                |s| Shows::Story(Some(s), art.cloned()),
            )
        } else if crate::core::karaoke::awaited(state).is_some() {
            Shows::Waiting(awaited.cloned())
        } else if scenes {
            Shows::Story(story, art.cloned())
        } else {
            Shows::Blur(art.cloned())
        }
    }

    /// Whether a look draws over it: over the story's scenes and
    /// the Shader tab's picture, never over a cover in the mode (plain
    /// karaoke's backdrop is the cover as it is, blurred, dark and still;
    /// the song waited for shows its cover as it is).
    pub fn looked_over(&self) -> bool {
        !matches!(self, Shows::Blur(_) | Shows::Waiting(_))
    }

    /// What its ground is made of.
    fn source(&self) -> Source {
        match self {
            Shows::Blur(Some(art)) => Source::Blurred(art.id),
            Shows::Blur(None) | Shows::Story(_, None) | Shows::Waiting(None) => Source::Gradient,
            Shows::Story(_, Some(art)) => Source::Calm(art.id),
            Shows::Still(Some(art)) => Source::Cover(art.id),
            Shows::Waiting(Some(art)) => Source::Framed(art.id),
            Shows::Still(None) => Source::BuiltIn,
        }
    }

    /// Its ground's pixels for a `window` ([`ground`]). For [`Shows::Waiting`]
    /// this shares the raw cover image directly so the GPU shader composites
    /// the blurred backdrop, shadow and rounded cover with zero CPU work on
    /// resize.
    fn ground(&self, window: (u32, u32)) -> Arc<RgbImage> {
        match self {
            Shows::Blur(art) => Arc::new(ground::small(art.as_ref(), window)),
            Shows::Story(_, None) | Shows::Waiting(None) => Arc::new(ground::small(None, window)),
            Shows::Story(_, Some(art)) => Arc::new(ground::calm(art, window)),
            Shows::Still(art) => Arc::new(ground::still(art.as_ref(), window)),
            Shows::Waiting(Some(art)) => Arc::clone(&art.image),
        }
    }
}

/// Whether the theme dresses the backdrop for `state`: in Karaoke mode;
/// not on the Shader tab, whose look is seen on its own, nor in the Story
/// tab's viewer, which shows the scene alone. One decision for
/// its shader ([`shader_for`]) and its things in felt and clay on the stage
/// ([`crate::gui::stage::Song::backdrop`]).
pub fn theme_shown(state: &crate::core::State) -> bool {
    !crate::core::karaoke::stage_on_tab(state)
}

/// The theme's shader over the backdrop for `state`: the theme in force's
/// where it dresses the backdrop ([`theme_shown`]; none where it has
/// none).
pub fn shader_for(state: &crate::core::State) -> Option<&'static theme_shader::Shader> {
    theme_shown(state).then(|| state.theme().shader).flatten()
}

/// What a ground is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// The plain dark gradient.
    Gradient,
    /// The cover of this id, blurred.
    Blurred(u64),
    /// The cover of this id, sharp.
    Cover(u64),
    /// The cover of this id, sharp and a little shaded: the loading
    /// screen's ([`ground::calm`]).
    Calm(u64),
    /// The cover of this id, framed whole over itself blurred on the GPU at
    /// the window's size ([`ground::framed_layout`]).
    Framed(u64),
    /// The built-in picture.
    BuiltIn,
}

/// The ground: the blurred cover (the gradient without one) as small as it
/// is made, the Shader tab's sharp picture, or the framed cover at the
/// window's size, for a window, and which it is of.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Ground {
    /// What it is made of and the window it is cut for.
    pub(crate) of: (Source, (u32, u32)),
    /// The pixels (the GPU scales them to the window).
    pub(crate) image: Arc<RgbImage>,
}

/// What the backdrop is given for a frame.
#[derive(Clone, Debug, Default)]
pub struct Cue {
    /// What it shows.
    pub shows: Shows,
    /// What is heard: the singer's glow (0 none, up to the top tier's 1:
    /// [`crate::tiers::TierSpec::glow`]), a section begun or a phrase
    /// landed since the last frame, the music's clock.
    pub heard: Hearing,
    /// The theme's grade ([`crate::theme::Theme::grade`]; the default:
    /// none), the scenes graded by it this frame.
    pub grade: crate::theme::Grade,
    /// The theme's shader over the backdrop (none: none).
    pub shader: Option<&'static theme_shader::Shader>,
    /// The look and its music this frame (none: no look).
    pub look: Option<song_look::LookCue>,
    /// Where the song is heard, in seconds: which scene shows.
    pub at: f64,
    /// Every driver this frame, playing or not ([`song_look::Looks::hear`]).
    pub signals: jodel_looks::Signals,
    /// What the story's scenes are drawn from (chosen in Karaoke mode).
    pub backdrop: crate::core::karaoke::Backdrop,
    /// The story's scene the GPU drew last, and whether from its Gaussians
    /// (none: none, or not yet): whether the loading screen may go
    /// ([`loading`]).
    pub drawn: Option<gpu::SceneDrawn>,
}

/// How long the backdrop takes from the cover of the song waited for to
/// what shows once it starts, seconds: the first half down to black, the
/// second up from it, each eased.
pub const FADE: f32 = 0.5;

/// A frame of the backdrop: the ground, the story's scene showing instead
/// (none: the ground), the theme's shader over it and the look over that
/// (each none: none), as bright as the fade has it.
#[derive(Clone, Debug)]
pub struct BackdropFrame {
    /// The ground.
    pub(crate) ground: Ground,
    /// The story's scene showing.
    pub scene: Option<scenes::SceneFrame>,
    /// The theme's shader.
    pub theme: Option<theme_shader::ThemeFrame>,
    /// The look.
    pub look: Option<song_look::LookFrame>,
    /// Every driver this frame (the song's curves read then, the singing's
    /// set live over them: [`song_look::Looks::hear`]), what the look and
    /// the effects move by.
    pub signals: jodel_looks::Signals,
    /// How bright it is drawn: 1 as it is, 0 black ([`FADE`]).
    pub bright: f32,
    /// How much of the ground is laid over the scene: the loading screen
    /// (1 the ground alone, 0 the scene alone; [`loading`]).
    pub cover: f32,
    /// The loading screen, while the story shows (none: it does not).
    pub loading: Option<loading::Shown>,
}

impl BackdropFrame {
    /// What it draws in a `window` of pixels, for the share of the window
    /// it is drawn at: the scene's picture filling the window (its size on
    /// the window, pixels) and its texels, or the framed cover's ground
    /// (made at the window's size: every pixel, so the cover is sharp);
    /// none for the other grounds.
    pub fn picture(&self, window: (u32, u32)) -> Option<((f32, f32), (u32, u32))> {
        let picture = match (&self.scene, self.ground.of.0) {
            (Some(scene), _) => scene.picture(),
            (None, Source::Framed(_)) => (window.0.max(1), window.1.max(1)),
            (None, _) => return None,
        };
        Some(((window.0 as f32, window.1 as f32), picture))
    }

    /// The palette of the scene showing (none without one), the largest
    /// share first.
    pub fn palette(&self) -> &[Swatch] {
        self.scene.as_ref().map_or(&[], scenes::SceneFrame::palette)
    }

    /// The story's scene's camera as the `window` (the pixels the frame
    /// was made for) shows it ([`splats::view::SceneCamera`]): where a
    /// point placed in the scene shows. None where no scene is drawn from
    /// its Gaussians, and while the loading screen covers it whole.
    pub fn scene_camera(&self, window: (u32, u32)) -> Option<splats::view::SceneCamera> {
        if self.cover >= 1.0 {
            return None;
        }
        let splats = self.scene.as_ref()?.splats.as_ref()?;
        Some(splats.scene_camera(window))
    }
}

/// The backdrop frame by frame: the ground, the music felt, the look, the
/// story as shown.
#[derive(Default)]
pub struct Visualiser {
    ground: Option<Ground>,
    feel: Feel,
    /// Where the song was heard last.
    heard: Option<f64>,
    /// When the last phrase seen ended (none: none yet).
    phrase: Option<f64>,
    /// The look as it is drawn: what it was made safe from, its curves.
    looks: song_look::Looks,
    /// What was under the look in the last frame (its strength found over
    /// it made small: [`song_look::Under::of`]).
    under: song_look::Under,
    /// The song's story as shown (while it shows), cut on its analysis.
    showing: Option<Arc<scenes::Showing>>,
    /// The ground of the song waited for's cover, while it shows
    /// ([`Shows::Waiting`]).
    waited: Option<Ground>,
    /// The fade out of that cover once its song starts: the cover's
    /// ground, and the seconds since ([`FADE`]).
    fade: Option<(Ground, f32)>,
    /// The Story tab's viewer.
    viewer: viewer::Viewer,
    /// The loading screen while the story shows; the story it is of (none:
    /// the story does not show; its id, none while it is not made: a new
    /// one shows it again from its start); the scene the last frame asked
    /// for (its story's id, its place in it).
    loading: loading::Loading,
    loading_of: Option<Option<u64>>,
    asked: Option<(u64, usize)>,
}

impl Visualiser {
    /// Whether its frames change by themselves (music or not): what the
    /// music lit still settling under a story's scenes, the loading screen
    /// showing or fading out, the look's
    /// strength being found or eased to, the look moving with the made-up
    /// song (the Shader tab with nothing queued), or the fade from a cover
    /// under way. While paused, the frames go on until it is still.
    pub fn moving(&self) -> bool {
        self.looks.settling()
            || self.looks.made_up()
            || self.fade.is_some()
            || self.showing.is_some() && !self.feel.settled()
            || self.loading_of.is_some() && self.loading.moving()
            || self.viewer.moving()
    }

    /// What is under the look made small, as its strength is found over it
    /// ([`song_look::Looks::picture`]): what was under it in the last
    /// frame, the cover `art`, the built-in picture or grey.
    pub fn picture(&mut self, art: Option<&Art>) -> Arc<jodel_looks::render::Image> {
        self.looks.picture(art, self.under)
    }

    /// The frame for `app` at `heard` seconds into the `song` heard (none:
    /// not analysed yet), the GPU having `drawn` the story's scene so in
    /// the last ([`Cue::drawn`]), `dt` seconds after the last, in a
    /// `window` of pixels. None (and nothing held but the look as it was
    /// made: [`song_look::Looks::left`]) outside Karaoke mode and the Shader
    /// tab.
    pub fn frame(
        &mut self,
        (app, song, drawn): (&App, Option<&Song>, Option<gpu::SceneDrawn>),
        heard: f64,
        window: (u32, u32),
        dt: f32,
    ) -> Option<BackdropFrame> {
        let state = &app.state;
        if crate::core::story_tab::viewer_shows(state) {
            return Some(self.viewer_frame(state, window, dt));
        }
        self.viewer.leave(state);
        if !crate::core::karaoke::stage_shown(state) {
            // All let go but the look as it was made (coming back finds
            // its strength again only where it was not found yet).
            let mut looks = std::mem::take(&mut self.looks);
            looks.left();
            *self = Visualiser {
                looks,
                ..Visualiser::default()
            };
            return None;
        }
        let playing = state.playing.state == PlayState::Playing;
        // The look reads the song where it is, playing or not; the effects
        // move by the same drivers.
        let made_up = crate::core::shader_tab::made_up_beat(state);
        let song_heard = self.looks.hear(state, (song, made_up), (heard, dt));
        let signals = song_heard.signals;
        // The story where it shows, cut on its bars again where it or the
        // analysis is new; else the cover (on the Shader tab sharp, else
        // the built-in picture).
        let scenes = crate::core::karaoke::scenes_shown(state);
        self.showing = if scenes {
            app.story().map(|story| match self.showing.take() {
                Some(s) if s.is_of(&story, song) => s,
                _ => Arc::new(scenes::Showing::new(story, song)),
            })
        } else {
            None
        };
        let covers = (app.art(), app.awaited_art());
        let shows = Shows::of(state, scenes, self.showing.clone(), covers);
        self.under = song_look::Under::of(shows.source(), app.art());
        let look = if shows.looked_over() {
            (self.looks).cue(state, (app.art(), self.under, &song_heard), dt, window)
        } else {
            None
        };
        let song = song.filter(|_| playing);
        let section = song.zip(self.heard).is_some_and(|(s, was)| {
            heard > was && heard - was < 0.5 && s.section_between(was, heard)
        });
        let singing = &state.karaoke.singing;
        let game = state.show().scored;
        // A phrase landed on a tier: the last one ended elsewhere than the
        // last seen (none on the first frame: it was there before).
        let last = singing.last_phrase().filter(|_| game);
        let end = last.map(|p| p.end);
        let phrase =
            self.heard.is_some() && end != self.phrase && last.is_some_and(|p| p.tier.is_some());
        self.phrase = end;
        self.heard = Some(heard);
        // The beat as the effects have it, from the same grid; none while
        // the song is not playing.
        let music = song.map_or(crate::gui::fx::Music::NEUTRAL, |song| {
            crate::gui::fx::music::read(&crate::gui::fx::music::Heard {
                song: Some(song),
                singing,
                now: heard,
                clock: state.karaoke.sung_clock(heard),
                signals,
            })
        });
        let cue = Cue {
            shows,
            heard: Hearing {
                glow: singing.glow(game),
                section,
                phrase,
                music,
                at: heard,
            },
            grade: state.theme().grade,
            shader: shader_for(state),
            look,
            at: heard,
            signals,
            backdrop: state.karaoke.backdrop,
            drawn,
        };
        Some(self.step(&cue, window, dt))
    }

    /// The Story tab's viewer's frame: the scene selected over the plain
    /// gradient, nothing over it ([`viewer`]).
    fn viewer_frame(
        &mut self,
        state: &crate::core::State,
        window: (u32, u32),
        dt: f32,
    ) -> BackdropFrame {
        let of = (Source::Gradient, window);
        let ground = match self.ground.take() {
            Some(g) if g.of == of => g,
            _ => Ground {
                of,
                image: Arc::new(ground::small(None, window)),
            },
        };
        self.ground = Some(ground.clone());
        BackdropFrame {
            ground,
            scene: self.viewer.frame(state, window, dt),
            theme: None,
            look: None,
            signals: jodel_looks::Signals::QUIET,
            bright: 1.0,
            cover: 0.0,
            loading: None,
        }
    }

    /// The GPU's `answer` to what the Story tab's viewer asked it to
    /// measure.
    pub fn viewer_answered(&mut self, answer: splats::quality::Answer) {
        self.viewer.answered(answer);
    }

    /// What the Story tab's viewer asks the GPU to measure (none:
    /// nothing).
    pub fn viewer_ask(&self) -> Option<splats::quality::Ask> {
        self.viewer.quality_ask()
    }

    /// The scene's limits the Story tab's viewer had measured, to tell it
    /// (once).
    pub fn viewer_limits(
        &mut self,
    ) -> Option<(
        crate::core::story_tab::SceneKey,
        crate::core::story_limits::Limits,
        f32,
    )> {
        self.viewer.take_limits()
    }

    /// The frame's bad share the Story tab's viewer had measured and its
    /// camera, to tell it (once).
    pub fn viewer_scored(&mut self) -> Option<(crate::core::story_tab::Orbit, f32)> {
        self.viewer.take_scored()
    }

    /// What the Story tab's viewer measured, to tell it (once).
    pub fn viewer_readout(&mut self) -> Option<crate::core::story_tab::Readout> {
        self.viewer.take_readout()
    }

    /// `dt` seconds on with `cue`, in a `window` of pixels: the frame. The
    /// ground is the cover blurred where that shows, the cover sharp (or
    /// the built-in picture) where that does, the cover framed for the
    /// song waited for, the cover calm (the loading screen) under the
    /// story's scene where one shows (else the gradient), laid over it until
    /// the scene is ready ([`loading`]). The first cue after the cover of a
    /// song waited for fades from it through black ([`FADE`]): the cover
    /// going dark over the first half, then what shows now coming up from
    /// black.
    pub fn step(&mut self, cue: &Cue, window: (u32, u32), dt: f32) -> BackdropFrame {
        let dt = dt.clamp(0.0, song_look::LONGEST_STEP);
        let story = match &cue.shows {
            Shows::Story(story, _) => story.as_ref(),
            Shows::Blur(_) | Shows::Still(_) | Shows::Waiting(_) => None,
        };
        let of = (cue.shows.source(), window);
        let ground = match self.ground.take() {
            Some(g) if g.of == of => g,
            _ => Ground {
                of,
                image: cue.shows.ground(window),
            },
        };
        self.ground = Some(ground.clone());
        if matches!(cue.shows, Shows::Waiting(_)) {
            self.waited = Some(ground.clone());
            self.fade = None;
        } else if let Some(cover) = self.waited.take() {
            self.fade = Some((cover, 0.0));
        }
        let felt = self.feel.step(&cue.heard, dt);
        let scene =
            story.and_then(|s| s.frame_from(cue.backdrop, cue.at, &felt, (window, cue.grade)));
        let loading = matches!(cue.shows, Shows::Story(..))
            .then(|| self.loading(story.map(|s| s.story.id), (scene.as_ref(), cue.drawn), dt));
        let palette =
            (scene.as_ref()).map_or(jodel_looks::PALETTE, |s| song_look::palette_of(s.palette()));
        let look = (cue.look.as_ref()).map(|l| self.looks.frame(l, window, (dt, palette)));
        let theme = cue.shader.map(|shader| theme_shader::ThemeFrame {
            shader,
            time: cue.at as f32,
            music: cue.heard.music.uniform(),
        });
        let frame = BackdropFrame {
            ground,
            scene,
            theme,
            look,
            signals: cue.signals,
            bright: 1.0,
            cover: loading.map_or(0.0, |l| l.share),
            loading,
        };
        if loading.is_none() {
            self.loading.restart();
            self.loading_of = None;
            self.asked = None;
        }
        self.faded(frame, dt)
    }

    /// The loading screen `dt` seconds on, the story of id `of` showing
    /// (none: not made yet) and its `scene` (none: none), the GPU having
    /// `drawn` the scene so in the last frame: ready where it drew the
    /// scene asked for now or in the frame before (its word comes a frame
    /// late) from its Gaussians. A story new to it shows it from its start.
    fn loading(
        &mut self,
        of: Option<u64>,
        (scene, drawn): (Option<&scenes::SceneFrame>, Option<gpu::SceneDrawn>),
        dt: f32,
    ) -> loading::Shown {
        if self.loading_of != Some(of) {
            self.loading.restart();
            self.loading_of = Some(of);
            self.asked = None;
        }
        let asked = scene.map(|s| (s.story.id, s.drawn.0));
        let drawn = drawn
            .filter(|d| d.from_gaussians)
            .map(|d| (d.story, d.index));
        let ready = drawn.is_some() && (drawn == asked || drawn == self.asked);
        self.asked = asked;
        let share = self.loading.step(ready, dt);
        let waits = match scene {
            _ if ready => loading::Waits::Nothing,
            None => loading::Waits::Story,
            Some(s) => match s.waits {
                Some(scenes::Wait::Reading) => loading::Waits::Read,
                Some(scenes::Wait::NoneMade) => loading::Waits::Made,
                None => loading::Waits::Gpu,
            },
        };
        loading::Shown { share, waits }
    }

    /// `frame` as the fade from a cover has it `dt` seconds on: over the
    /// first half of [`FADE`] the cover alone going dark, over the second
    /// `frame` coming up from black, after it `frame` as it is.
    fn faded(&mut self, frame: BackdropFrame, dt: f32) -> BackdropFrame {
        let Some((cover, t)) = &mut self.fade else {
            return frame;
        };
        *t += dt;
        let half = FADE / 2.0;
        if *t >= FADE {
            self.fade = None;
            frame
        } else if *t < half {
            BackdropFrame {
                ground: cover.clone(),
                scene: None,
                theme: None,
                look: None,
                bright: scenes::ease(1.0 - *t / half),
                ..frame
            }
        } else {
            BackdropFrame {
                bright: scenes::ease((*t - half) / half),
                ..frame
            }
        }
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_picture;
#[cfg(test)]
mod tests_preview;
#[cfg(test)]
mod tests_viewer;
