//! What the window asks of the [`App`] for each frame: where the song is
//! heard, as a frame draws it (and what the microphone heard meanwhile),
//! the spectrum, and whether the picture moves by itself and how smoothly.

use jodel_playback::PlayState;

use super::App;
use crate::core;
use crate::spectrum::SpectrumFrame;

/// How far the position reported may be from the frames' own clock and
/// still be eased towards (further: a seek, a jump; it is taken at once).
const HELD_BACK: f64 = 0.25;

/// The share of the way the frames' clock goes to the position reported
/// each frame.
const CATCH_UP: f64 = 0.1;

/// How far the frames' clock may be ahead of where a standing song stands
/// and stay there (a frame at 60 Hz): further, it goes back to the stand
/// (the picture at rest, so unseen), or the resume would stall on it.
const STAND_LEAD: f64 = 1.0 / 60.0;

#[derive(Clone, Copy)]
pub(super) struct Drawn {
    track: Option<usize>,
    anchors: u64,
    heard: f64,
    at: std::time::Instant,
    /// The frames' clock ran on at the song's pace ([`runs`]).
    running: bool,
    /// Standing, and still short of where the song stands: the frames go
    /// on to there ([`stand`]), so the picture still moves.
    coasting: bool,
}

/// Whether the frames' clock runs on at the song's pace: it moves by itself
/// ([`core::karaoke::scrub::moving`]) at a pace told ([`core::Playing::pace`]:
/// a resume keeps the pause's 0 until the engine tells the first frame
/// heard past where it stood). A pace of 0 is always a stand
/// ([`stand`]): a pause, and a scrub easing to a stop too, which after a
/// scrub backwards takes the frames back to where it stands.
fn runs(state: &core::State) -> bool {
    core::karaoke::scrub::moving(state) && state.playing.pace != 0.0
}

impl App {
    /// [`App::heard`] for a frame about to be drawn, kept in the state so
    /// that a click on the Transition tab lands where it was seen.
    pub fn heard_for_frame(&mut self) -> f64 {
        let reported = self.heard();
        let mut heard = reported;
        let now = self.clock.now();
        // The position comes every 100 ms, a little early or late: drawn as it
        // is, what scrolls by (the Transition lanes, the Karaoke tab's words)
        // steps unevenly. While the track moves on (playing, or scrubbed at
        // its speed, backwards too), the frames keep a clock of their own,
        // running at that speed from the last frame's position and going a
        // share of the way to the one reported, never against the speed; a
        // seek or a jump (further off) is taken at once.
        //
        // Paused, or resumed before the engine hears the song go on, the
        // song stands where it goes on from (the engine says so: what was
        // on its way to the device plays out up to there). The frames go on
        // at most at the song's pace up to there and stand, never back; so
        // a pause and its resume move the picture by nothing, and the clock
        // runs on again from the first position told after the resume.
        let audio = &self.state.playing;
        let track = audio.track.as_ref().map(|t| t.index);
        let anchors = audio.anchors_forgotten;
        let running = runs(&self.state);
        let standing = !running && track.is_some() && audio.state != PlayState::Stopped;
        let same = self
            .last_drawn
            .filter(|last| last.track == track && last.anchors == anchors);
        let mut coasting = false;
        if let Some(last) = same {
            if running {
                // From a stand, the clock runs from the position told since
                // (a long pause, the device refilling, add nothing).
                let at = if last.running {
                    last.at
                } else {
                    last.at.max(self.position_at)
                };
                let dt = now.duration_since(at).as_secs_f64();
                heard = drawn(last.heard, dt, audio.pace, reported).unwrap_or(reported);
            } else if standing {
                let dt = now.duration_since(last.at).as_secs_f64();
                heard = stand(last.heard, dt, reported);
                coasting = heard < reported;
            }
        }
        self.last_drawn = Some(Drawn {
            track,
            anchors,
            heard,
            at: now,
            running,
            coasting,
        });
        // What follows (the singing heard, the demo's, the sounds) goes by
        // this frame's time, never the last one's.
        let ms = self.now_ms();
        self.state.drawn_heard = Some(heard);
        self.state.drawn_ms = Some(ms);
        self.note_pair();
        // A sync under way hears the voice; the singer's delay follows.
        let sync = crate::sync::frame(&mut self.clicks, self.mic.listen(&mut self.state));
        for action in sync {
            self.dispatch(action);
        }
        let echo = self
            .state
            .mic
            .and_then(|m| m.echo())
            .map(|(_, learnt, delay)| (learnt, delay.map(f64::from)));
        core::lag::follow(&mut self.state, echo, ms as f64 / 1000.0);
        self.mic.save_kept(&self.state, false);
        self.mic.sing(&mut self.state);
        if let Some(said) = self.mic.echo_recorded() {
            self.dispatch(said);
        }
        if core::desk::shown(&self.state) {
            self.look_at_desk();
        }
        if let Some(engine) = &mut self.engine {
            engine.sound_effects(&self.state);
        }
        heard
    }

    /// Seconds into the playing track as heard now: the last position
    /// reported (every 100 ms) and the time since, while playing.
    pub fn heard(&self) -> f64 {
        let playing = &self.state.playing;
        // At the speed last told (a scrub's, backwards too; paused, it goes
        // on only while scrubbed; resumed, only once told it goes on).
        let since = if runs(&self.state) {
            self.clock.since(self.position_at).as_secs_f64().min(0.25) * playing.pace
        } else {
            0.0
        };
        playing.position + since
    }

    /// Whether the song's time as drawn moves by itself: the song moves
    /// ([`core::karaoke::scrub::moving`]), or the frames still go on to
    /// where a paused song stands ([`stand`]).
    fn picture_moves(&self) -> bool {
        core::karaoke::scrub::moving(&self.state) || self.last_drawn.is_some_and(|d| d.coasting)
    }

    /// Whether the picture changes by itself (something is playing, the
    /// spectrum still falling, the microphone's meter shown), so the
    /// frontend should keep redrawing. A spectrum standing still (frozen
    /// while paused) is no reason: the window then stops drawing until
    /// something changes.
    pub fn animating(&self) -> bool {
        self.loading()
            // A preview's players come and go as their fades end.
            || self.engine.as_ref().is_some_and(|e| e.previews.is_some())
            || self.picture_moves()
            // The Karaoke tab's meter moves with the voice, music or not.
            || (self.mic.input().is_some() && core::karaoke::on_tab(&self.state))
            // Something on the Mixer tab moves by itself (a meter lit, the
            // microphone listened to); a still one rests.
            || core::desk::moving(&self.state, self.now_ms())
            || self.state.seek_drag.is_some()
            || self.state.transition.slide.is_some()
            || core::transition::viewport::easing(&self.state)
            || self.state.karaoke.resume_at.is_some()
            // The sync's dots light up with its clicks.
            || self.clicks.is_some()
            // A song's preparation shown, while it goes or comes in.
            || crate::view::prep::moving(&self.state)
            // (Stopped, it falls still.)
            || ((core::karaoke::scrub::moving(&self.state)
                || self.state.playing.state == PlayState::Stopped)
                && self.spectrum.moving())
    }

    /// Whether something shown is still loading, with a spinner turning:
    /// the folder listed, the microphone opening, lyrics looked up, a
    /// track in the queue shown being got ready.
    fn loading(&self) -> bool {
        let state = &self.state;
        let karaoke = core::karaoke::mic_wanted(state);
        let lyrics = core::karaoke::shown(state);
        state.browser.loading
            || (state.screen == core::Screen::Main
                && state.side == core::Side::Queue
                && !state.working.is_empty())
            || (karaoke && self.mic.opening())
            || (lyrics
                && state
                    .karaoke
                    .lyrics
                    .values()
                    .any(|l| matches!(l, core::karaoke::SongLyrics::Pending)))
    }

    /// Whether what moves needs 60 frames a second to look smooth: what
    /// follows the pointer (a seek drag, a view being dragged), a block
    /// sliding, the lyrics editor's playhead over the words it times, and
    /// words to be read as they go by (Karaoke mode; the
    /// Karaoke tab's voice lane is [`App::layer_moves`]). The spectrum, the
    /// clock and the Transition tab's lanes going by as a track plays (a few
    /// pixels a frame at 30) do with 30.
    pub fn smooth(&self) -> bool {
        let state = &self.state;
        state.seek_drag.is_some()
            || state.transition.slide.is_some()
            || core::transition::viewport::easing(state)
            || core::lanes::Block::BOTH.into_iter().any(|block| {
                let of = core::timeview::PanOf {
                    block,
                    overview: false,
                };
                core::timeview::panning(state, of)
            })
            || state.karaoke.dragging.is_some()
            || state.desk.dragging.is_some()
            // Karaoke mode: the lyrics fill and the count-in's numbers
            // shrink as they are sung.
            || (core::karaoke::in_mode(state) && self.picture_moves())
            // A tab's stage: the Shader tab's look moves by itself, the
            // Story tab's Gaussians come in from their thread.
            || core::karaoke::stage_on_tab(state)
            // A paused song's count-in.
            || state.karaoke.resume_at.is_some()
            // Karaoke mode's controls fading in or out.
            || core::karaoke::controls::fading(state)
            // Edit Mode coming or going, or a word dragged in it.
            || core::karaoke::edit::moving(state)
    }

    /// Whether a lane that follows the playhead goes by (a song playing:
    /// the Karaoke tab's voice lane, the Transition tab's playing track): it
    /// needs a frame every refresh too, but only the lanes move in most of
    /// them ([`crate::gui::lanes::Lanes::frame`]).
    pub fn layer_moves(&self) -> bool {
        let state = &self.state;
        let playing = self.picture_moves();
        // The Transition tab's playing track, its view following the playhead.
        let transition = state.screen == core::Screen::Main
            && state.side == core::Side::Transition
            && state.palette.is_none()
            && core::transition::tab::block(state, core::lanes::Block::Now)
                .view
                .is_following()
            && !core::transition::viewport::easing(state)
            && state.transition.slide.is_none();
        playing && (core::karaoke::on_tab(state) || transition)
    }

    /// The spectrum of what is heard now ([`crate::spectrum::SpectrumGate`]): where the
    /// screen shows one.
    pub fn spectrum(&mut self) -> SpectrumFrame {
        let playing = self.state.playing.state != PlayState::Stopped;
        // A song, or a preview (with no song too): the mixer's tap has
        // what the device plays.
        let heard = (self.engine.as_ref())
            .filter(|e| e.previews.is_some() || playing)
            .map(|e| &e.tap);
        let now = self.clock.now();
        self.spectrum.frame(now, self.state.fit.spectrum, heard)
    }

    /// The Mixer tab's look for a frame: the desk and the meters since the
    /// last look (the one place they are taken), each fader strip found by
    /// its id.
    fn look_at_desk(&mut self) {
        let Some(engine) = &self.engine else {
            self.state.desk.master = None;
            return;
        };
        let look = engine.look();
        let now = self.now_ms();
        core::desk::feed(&mut self.state, look, now);
    }
}

/// The frames' clock `dt` seconds after it was at `last`, the song standing
/// at `at` (paused, or resumed and not yet heard going on): on to there at
/// most at the song's own pace (what the device still plays), never a jump
/// on; ahead of it, it stays within [`STAND_LEAD`] and goes back to it from
/// further. (A seek, a jump or another track is no stand: the frames take
/// it at once, [`App::heard_for_frame`].)
fn stand(last: f64, dt: f64, at: f64) -> f64 {
    if last - at > STAND_LEAD {
        return at;
    }
    (last + dt.max(0.0)).min(at).max(last)
}

/// The frames' clock `dt` seconds after it was at `last`, the track going
/// by at `pace` and reported at `reported`: on at the pace, a share of the
/// way to the report, never against the pace; none where the report is
/// too far off (a seek, a jump: it is taken at once).
fn drawn(last: f64, dt: f64, pace: f64, reported: f64) -> Option<f64> {
    let ahead = last + dt * pace;
    let off = reported - ahead;
    if off.abs() >= HELD_BACK {
        return None;
    }
    let eased = ahead + CATCH_UP * off;
    Some(if pace >= 0.0 {
        eased.max(last)
    } else {
        eased.min(last)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Backwards (a scrub) the frames' clock runs back smoothly, never
    /// forward; forwards it keeps up at the pace, never back.
    #[test]
    fn the_drawn_clock_goes_the_way_the_track_does() {
        let (mut clock, mut told) = (10.0, 10.0);
        for _ in 0..60 {
            told -= 2.0 / 60.0;
            let next = drawn(clock, 1.0 / 60.0, -2.0, told).unwrap();
            assert!(
                next < clock && (next - told).abs() < 0.01,
                "{clock} {next} {told}"
            );
            clock = next;
        }
        // Forward at twice the speed: it keeps up, not a second behind.
        for _ in 0..60 {
            told += 2.0 / 60.0;
            let next = drawn(clock, 1.0 / 60.0, 2.0, told).unwrap();
            assert!(next >= clock);
            clock = next;
        }
        assert!((clock - told).abs() < 0.05, "{clock} {told}");
        // Far off: taken as told.
        assert_eq!(drawn(10.0, 0.016, 1.0, 20.0), None);
    }

    /// Standing, the frames' clock goes on to where the song stands at the
    /// song's pace at most and stays there, however far (a big device
    /// buffer: never a jump on); a frame ahead of it stays, further ahead
    /// goes back to it.
    #[test]
    fn the_drawn_clock_goes_on_to_a_stand_and_stays() {
        let mut clock = 10.0;
        for _ in 0..30 {
            let next = stand(clock, 1.0 / 60.0, 10.4);
            assert!(next >= clock && next - clock <= 1.0 / 60.0 + 1e-12);
            clock = next;
        }
        assert_eq!(clock, 10.4);
        assert_eq!(stand(clock, 5.0, 10.4), 10.4);
        assert_eq!(stand(10.41, 1.0 / 60.0, 10.4), 10.41, "a frame ahead stays");
        assert_eq!(stand(10.45, 1.0 / 60.0, 10.4), 10.4, "further: back");
        assert_eq!(stand(10.45, 1.0 / 60.0, 3.0), 3.0);
    }
}
