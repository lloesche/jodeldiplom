//! Karaoke mode's backdrop on the GPU, by the game's setting ([`Shows`],
//! [`crate::core::karaoke::Show::story`]): without it (or where no stories
//! are made) the song's cover blurred heavily, dark and still, filling the
//! window ([`ground`]); with it the song's story, its scenes
//! ([`crate::work::scenes`]) each filling the window in turn, cut in on the
//! song's bars through the whole song ([`scenes`]), moving with the music:
//! a slow Ken Burns at the song's tempo, the camera kicked by the beat and
//! thumped by the kick drum, harder as the singer climbs the tiers, a cut
//! landing with a punch, a phrase landing flaring it, a
//! section begun and the singer's glow lifting its light ([`music`],
//! [`pulse`]). The theme's own shader draws over either, in the mode and
//! not on the Shader tab ([`theme_shader`]: Classic's spotlights,
//! [`spotlights`]), and a look after it over the story, never over the
//! blurred cover ([`song_look`], [`Shows::looked_over`]): the theme's,
//! where it has one (neither has), else none; the Shader tab's on the tab.
//! A song has no look of its own. The text needs
//! nothing of it: the lane has its glass, the bubbles their dark bodies
//! and the lyrics their dark outline. The game switched mid-song cuts from
//! one to the other. While the mode waits to start a song, the game on or
//! off, that song's cover shows whole and sharp, framed in the middle of
//! the window over itself blurred ([`Shows::Waiting`], [`ground::framed`]),
//! and as it starts the backdrop fades from it through black ([`FADE`]) to
//! what shows for it then. The Shader tab shows the song's story's scenes
//! as the mode does wherever the song has them (the game on or off); without
//! them its cover, sharp and still, else a built-in picture
//! ([`Shows::of`]): always a picture for the look to act on.
//!
//! [`Visualiser`] is the processor's side, frame by frame: the ground (the
//! blurred cover without the game; with it the plain dark gradient the
//! scenes cover once the song's story is there; the Shader tab's sharp
//! picture; the cover of the song waited for, framed), the fade out of
//! that cover, the story as shown (cut on the song's analysis), the music
//! felt, the scene's numbers for the shader and the look's
//! ([`BackdropFrame`]). [`gpu`] draws it at its share of the window's
//! size. The stage's widget ([`super::stage_view`]) draws it as Karaoke
//! mode's ground, under the stage.

pub mod gpu;
pub mod ground;
pub mod leaves;
pub mod look;
pub mod moon;
pub mod music;
pub mod petals;
pub mod pulse;
pub mod scenes;
pub mod snow;
pub mod song_look;
pub mod splats;
pub mod spotlights;
pub mod summer;
pub mod theme_shader;
pub mod viewer;

use std::sync::Arc;

use image::RgbImage;
use jodel_playback::PlayState;

use self::music::{Feel, Hearing, Song};
use crate::app::App;
use crate::work::art::Art;
use crate::work::picture::Swatch;

/// What the backdrop shows: the song's cover blurred alone, filling the
/// window (none: the gradient); the song's story's scenes (none yet: the
/// plain dark gradient); on the Shader tab, the song's cover sharp and
/// still (none: the built-in picture); or, while the mode waits to start
/// a song, that song's cover whole and sharp, framed over itself blurred
/// (none: the gradient).
#[derive(Clone, Debug)]
pub enum Shows {
    /// The blurred cover.
    Blur(Option<Art>),
    /// The story, as shown.
    Story(Option<Arc<scenes::Showing>>),
    /// The cover sharp and still.
    Still(Option<Art>),
    /// The cover of the song the mode waits to start, framed
    /// ([`crate::core::karaoke::awaited`], [`ground::framed`]); once it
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
    /// story where it shows it (the plain ground till it comes), else the
    /// blurred cover. A song paused mid-song keeps its story.
    pub fn of(
        state: &crate::core::State,
        scenes: bool,
        story: Option<Arc<scenes::Showing>>,
        (art, awaited): (Option<&Art>, Option<&Art>),
    ) -> Shows {
        if crate::core::shader_tab::shows(state) {
            story.map_or_else(|| Shows::Still(art.cloned()), |s| Shows::Story(Some(s)))
        } else if crate::core::karaoke::awaited(state).is_some() {
            Shows::Waiting(awaited.cloned())
        } else if scenes {
            Shows::Story(story)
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
            Shows::Blur(None) | Shows::Story(_) | Shows::Waiting(None) => Source::Gradient,
            Shows::Still(Some(art)) => Source::Cover(art.id),
            Shows::Waiting(Some(art)) => Source::Framed(art.id),
            Shows::Still(None) => Source::BuiltIn,
        }
    }

    /// Its ground's pixels for a `window` ([`ground`]).
    fn ground(&self, window: (u32, u32)) -> RgbImage {
        match self {
            Shows::Blur(art) => ground::small(art.as_ref(), window),
            Shows::Story(_) | Shows::Waiting(None) => ground::small(None, window),
            Shows::Still(art) => ground::still(art.as_ref(), window),
            Shows::Waiting(Some(art)) => ground::framed(art, window),
        }
    }
}

/// Whether the theme dresses the backdrop for `state`: in Karaoke mode;
/// not on the Shader tab, whose look is seen on its own, nor in the Story
/// tab's viewer, which shows the scene alone. One decision for
/// its shader ([`shader_for`]) and its things in felt and clay on the stage
/// ([`crate::gui::stage::Song::backdrop`]).
pub fn theme_shown(state: &crate::core::State) -> bool {
    !crate::core::shader_tab::shows(state) && !crate::core::story_tab::viewer_shows(state)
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
    /// The cover of this id, framed whole over itself blurred, at the
    /// window's size ([`ground::framed`]).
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
    /// What the story's scenes are drawn from (research mode's choice;
    /// Flash3D's Gaussians otherwise).
    pub backdrop: crate::core::karaoke::Backdrop,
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
            (None, Source::Framed(_)) => self.ground.image.dimensions(),
            (None, _) => return None,
        };
        Some(((window.0 as f32, window.1 as f32), picture))
    }

    /// The palette of the scene showing (none without one), the largest
    /// share first.
    pub fn palette(&self) -> &[Swatch] {
        self.scene.as_ref().map_or(&[], scenes::SceneFrame::palette)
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
}

impl Visualiser {
    /// Whether its frames change by themselves (music or not): what the
    /// music lit still settling under a story's scenes, the look's
    /// strength being found or eased to, the look moving with the made-up
    /// song (the Shader tab with nothing queued), or the fade from a cover
    /// under way. While paused, the frames go on until it is still.
    pub fn moving(&self) -> bool {
        self.looks.settling()
            || self.looks.made_up()
            || self.fade.is_some()
            || self.showing.is_some() && !self.feel.settled()
    }

    /// What is under the look made small, as its strength is found over it
    /// ([`song_look::Looks::picture`]): what was under it in the last
    /// frame, the cover `art`, the built-in picture or grey.
    pub fn picture(&mut self, art: Option<&Art>) -> Arc<jodel_looks::render::Image> {
        self.looks.picture(art, self.under)
    }

    /// The frame for `app` at `heard` seconds into the `song` heard (none:
    /// not analysed yet), `dt` seconds after the last, in a `window` of
    /// pixels. None (and nothing held but the look as it was made:
    /// [`song_look::Looks::left`]) outside Karaoke mode and the Shader tab.
    pub fn frame(
        &mut self,
        (app, song): (&App, Option<&Song>),
        heard: f64,
        window: (u32, u32),
        dt: f32,
    ) -> Option<BackdropFrame> {
        let state = &app.state;
        if crate::core::story_tab::viewer_shows(state) {
            return Some(self.viewer_frame(state, window, dt));
        }
        self.viewer.left();
        if let Some(story) = crate::core::story_tab::inspected(state) {
            story.all_clouds().for_each(|c| c.want(None));
        }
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
            },
            grade: state.theme().grade,
            shader: shader_for(state),
            look,
            at: heard,
            signals,
            backdrop: state.karaoke.backdrop,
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
        }
    }

    /// What the Story tab's viewer measured, to tell it (once).
    pub fn viewer_readout(&mut self) -> Option<crate::core::story_tab::Readout> {
        self.viewer.take_readout()
    }

    /// `dt` seconds on with `cue`, in a `window` of pixels: the frame. The
    /// ground is the cover blurred where that shows, the cover sharp (or
    /// the built-in picture) where that does, the cover framed for the
    /// song waited for, else the gradient, under the story's scene where
    /// one shows. The first cue after the cover of a
    /// song waited for fades from it through black ([`FADE`]): the cover
    /// going dark over the first half, then what shows now coming up from
    /// black.
    pub fn step(&mut self, cue: &Cue, window: (u32, u32), dt: f32) -> BackdropFrame {
        let dt = dt.clamp(0.0, song_look::LONGEST_STEP);
        let story = match &cue.shows {
            Shows::Story(story) => story.as_ref(),
            Shows::Blur(_) | Shows::Still(_) | Shows::Waiting(_) => None,
        };
        let of = (cue.shows.source(), window);
        let ground = match self.ground.take() {
            Some(g) if g.of == of => g,
            _ => Ground {
                of,
                image: Arc::new(cue.shows.ground(window)),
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
        };
        self.faded(frame, dt)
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
