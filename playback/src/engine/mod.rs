//! The player: a command API, one decode thread from the source into the
//! output, and an event stream timed to what is heard.
//!
//! [`Player::new`] starts the thread and returns the handle and the event
//! receiver. Commands are queued and run in order. The thread:
//!
//! - opens each track ([`crate::source::Source`]), chooses its route
//!   ([`crate::rate::choose_route`]) to the target's one format, asked anew
//!   for each track (on a desk the desk's, which follows the device), and
//!   opens an output at it;
//! - reads the source and resamples what it reads when the route has a
//!   [`crate::rate::Resample`] step
//!   ([`crate::Resampler`], one stream per track and per seek, so each
//!   track keeps its exact length; samples that are not 24-bit integers
//!   yet, from lossy and floating-point files, go into it unquantized and
//!   are requantized once), and hands the output to
//!   [`jodel_output::Output::write`];
//! - at the end of a track opens the next one at once and keeps writing
//!   into the same output (gapless); when the target's format changed (a
//!   device back at another rate) it lets the output play out, closes it
//!   and opens one at the new format;
//! - seeks by moving the source to the exact frame and flushing the
//!   output;
//! - on new settings ([`Command::SetSettings`]) moves the track being
//!   played to its new route without a break: the new route reads ahead,
//!   from a little before the frame being written, while the old one goes
//!   on playing; once it has caught up, the two meet at an exact frame
//!   after what is written, and crossfade over
//!   [`PlayerOptions::switch_fade`] (nothing flushed, the output stays
//!   open: the new route plays at the open output's format, with the new
//!   headroom). Settings never stop playback: when the track's new route
//!   cannot be opened, it keeps playing as it was and a [`Event::Notice`]
//!   says so; the new settings apply to the tracks that start after it.
//!
//! Events about what is heard (track started and ended, clipped samples,
//! errors of skipped tracks, the end of the queue) are queued against the
//! output frame they belong to and sent when the output clock
//! ([`jodel_output::Output::position`]) reaches it. Position events are sent
//! each time the clock has played [`PlayerOptions::position_interval`] more
//! (by the output's frames, not the wall clock).
//!
//! Here: the engine's state, its command loop and its turns of work, new
//! settings, the cues and what is reported. Its other parts: `api` (the
//! commands, events and the handle), `track` (a track as it plays and its
//! fades), `segment` (where a track's segment is on the output: the one
//! mapping of output frames to the track's), `cues` (what is said as it is
//! heard, in order), `produce` (making a track's output and writing it),
//! `moving` (what moves the playing track: a jump or a move onto a map,
//! one at a time, and the second reading of it a move may need), `switch`
//! (moving a track to a new route), `play` (opening, starting, seeking,
//! stopping and running into the next track), `jump`, `queue`, `arrange`
//! (where each track goes when the queue is given anew),
//! `transition` (a transition compiled onto a desk), `heads` (a second
//! output on the desk, for a transition's next track), `along` (a head
//! read along a time map), `key` (the head on air in another key, on such
//! a map), `policy` (which of these may start while another is under way,
//! and why not), `lanes` (the stems as parts of an output of lanes),
//! `scrub` (the playing track scrubbed, as a record spun by hand), and
//! `drop` (what is done with, dropped off this thread).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use jodel_output::mixer::desk_format;
use jodel_output::StreamFormat;

use crate::error::Error;
use crate::rate::{choose_route, FileFacts, NoRoute, Route, Settings};
use crate::source::TrackInfo;
use crate::target::OutputTarget;

mod along;
mod api;
mod arrange;
mod cues;
mod drop;
mod heads;
mod jump;
mod key;
mod lanes;
mod moving;
mod play;
mod policy;
mod produce;
mod queue;
mod scrub;
mod segment;
mod switch;
#[cfg(test)]
mod test_support;
mod track;
mod transition;

pub use api::{Command, Event, PlayState, Player, PlayerOptions, Position, TrackStart};
pub use heads::{Head, HeadFaders};
pub use jump::JumpAt;
pub use lanes::MakeStems;

use cues::{CueEvent, CueQueue};
use drop::drop_later;
use moving::Move;
use track::{frames_of, preroll, Heard, Progress, Report, StartAt, Track};

/// How long one output write may block, so commands stay responsive.
const WRITE_WAIT: Duration = Duration::from_millis(10);

/// How long the thread waits for a command while it has nothing to write.
const IDLE_WAIT: Duration = Duration::from_millis(10);

/// Frames of a count-in's silence written at a time.
const SILENCE_FRAMES: usize = 4096;

/// How far before the frame heard a switch's new route starts decoding, so
/// that it has settled by the time it is heard: a resampler's filter is
/// full.
const PREROLL_RESAMPLE: f64 = 0.1;

/// How long the new route has the thread after a write the output did not
/// take (it is full, paused or held back).
const SWITCH_TURN: Duration = Duration::from_millis(20);

struct Engine {
    /// The head played on (on a desk, the one on air).
    head: heads::HeadState,
    /// On a desk: the other head, parked ([`heads`]).
    desk: Option<Box<heads::HeadState>>,
    settings: Settings,
    position_interval: Duration,
    events: Sender<Event>,
    queue: Vec<PathBuf>,
    paused: bool,
    /// The next track, opened, waiting for the output to play out before
    /// the output is reopened at its format.
    next: Option<Track>,
    /// Everything is written; waiting for the output to play out (then
    /// `next` starts, or the queue has ended).
    finishing: bool,
    /// The last track index played when the queue ran out.
    tail: Option<usize>,
    cues: CueQueue,
    heard: Option<Heard>,
    /// [`PlayerOptions::switch_fade`].
    switch_fade: Duration,
    /// [`PlayerOptions::offline`].
    offline: bool,
    /// A solo audition must never fall back to the full mix.
    require_parts: bool,
    /// A transition from the playing track into the next, under way.
    transition: Option<transition::Transition>,
    /// [`Command::JumpWindow`]: seconds kept behind, decoded ahead.
    jump_window: (f64, f64),
    /// Seconds of silence the next track installed starts after
    /// ([`Command::PlayIn`]).
    lead_in: f64,
    /// [`Command::HoldAtEnd`].
    hold: bool,
    /// Where the tracks' segments get their ids.
    segments: segment::Segments,
    /// [`Command::Key`]: the key asked for, and the file it is on (another
    /// picked resets it; none: it is for the one picked next).
    key: i8,
    key_song: Option<PathBuf>,
    /// Zeros for a count-in's writes (never written into).
    silence: Vec<i32>,
    /// A scrub under way ([`Command::Scrub`]).
    scrub: Option<Box<scrub::Scrub>>,
    /// Where a scrub's frames are in the track, until its hand-back is heard.
    scrub_log: Option<scrub::ScrubLog>,
    /// A scrub's reading crossfaded into the frames written after it.
    blend: Option<scrub::Blend>,
}

impl Engine {
    fn new(target: Box<dyn OutputTarget>, options: PlayerOptions, events: Sender<Event>) -> Engine {
        let lanes = lanes::StemLanes::new(options.separator, options.stem_store, options.offline);
        Engine {
            head: heads::HeadState::new(0, target, lanes),
            desk: None,
            settings: options.settings,
            position_interval: options.position_interval,
            events,
            queue: Vec::new(),
            paused: false,
            next: None,
            finishing: false,
            tail: None,
            cues: CueQueue::default(),
            heard: None,
            switch_fade: options.switch_fade,
            offline: options.offline,
            require_parts: false,
            transition: None,
            jump_window: (0.0, 0.0),
            lead_in: 0.0,
            hold: false,
            segments: segment::Segments::default(),
            key: 0,
            key_song: None,
            silence: Vec::new(),
            scrub: None,
            scrub_log: None,
            blend: None,
        }
    }

    /// Whether there is work to do: a track to write or an output playing
    /// out, or (paused too) a switch's new route to decode, a scrub's tape
    /// to fill before it starts. A scrub writing has the head: work while
    /// it has some ([`Engine::scrub_due`]). (A transition's next track
    /// writes on the turns of the playing one.)
    fn busy(&self) -> bool {
        match self.scrub.as_deref() {
            Some(s) if s.started() => return self.scrub_due(s),
            Some(_) => return true,
            None => {}
        }
        let switching =
            self.head.playing.is_some() && self.head.switch.as_ref().is_some_and(|s| !s.spliced);
        let reading = self.head.playing.is_some() && self.head.moving.reading().is_some();
        switching || reading || (!self.paused && (self.head.playing.is_some() || self.finishing))
    }

    fn emit(&self, event: Event) {
        // A receiver that has gone away just stops listening.
        let _ = self.events.send(event);
    }

    fn run(mut self, commands: Receiver<Command>) {
        loop {
            let wait = if self.busy() {
                Duration::ZERO
            } else {
                IDLE_WAIT
            };
            match commands.recv_timeout(wait) {
                Ok(command) => {
                    self.handle(command);
                    while let Ok(command) = commands.try_recv() {
                        self.handle(command);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            self.fire_cues();
            self.report_position(false);
            // The commands may have paused, stopped or started playback.
            if self.busy() {
                if let Err(error) = self.work() {
                    self.fail(None, error);
                }
            }
        }
        self.stop(false);
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Load(paths) => {
                self.stop(true);
                self.queue = paths;
                self.emit_queue();
            }
            Command::Play(index) => {
                self.pick(index);
                self.jump(index, 0.0);
            }
            Command::PlayIn { index, lead } => {
                self.pick(index);
                self.lead_in = if lead.is_finite() { lead.max(0.0) } else { 0.0 };
                self.jump(index, 0.0);
                self.lead_in = 0.0;
            }
            Command::PlayAt { index, share } => {
                self.pick(index);
                let share = if share.is_finite() {
                    share.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.jump_on(index, StartAt::Share(share), None);
            }
            Command::HoldAtEnd(hold) => self.hold = hold,
            Command::Enqueue(paths) => {
                self.queue.extend(paths);
                self.emit_queue();
                self.run_on();
            }
            Command::Remove(index) => self.remove_track(index),
            Command::Move { from, to } => self.move_track(from, to),
            Command::Arrange(paths) => self.arrange(paths),
            Command::Pause => self.set_paused(true),
            Command::Resume => self.set_paused(false),
            Command::Seek(seconds) => self.seek(seconds),
            Command::Next => {
                // While a transition is heard, into its next track at once.
                if self.cut_to_next() {
                    return;
                }
                if let Some(index) = self.current_index() {
                    self.pick(index + 1);
                    self.jump(index + 1, 0.0);
                }
            }
            Command::Previous => {
                if let Some(index) = self.current_index() {
                    self.pick(index.saturating_sub(1));
                    self.jump(index.saturating_sub(1), 0.0);
                }
            }
            Command::Stop => self.stop(true),
            Command::SetSettings(settings) => self.set_settings(settings),
            Command::Transition(plan) => self.arm_transition(*plan),
            // A mix under way is not cut off (moving playback does that).
            Command::CancelTransition if !self.transition_heard() => {
                self.drop_transition(Some("called off"));
            }
            Command::CancelTransition => {}
            Command::Jump { index, to, at } => self.jump_within(index, to, at),
            Command::JumpWindow { back, ahead } => self.jump_window = (back, ahead),
            Command::MakeStems(make) => self.every_lanes().for_each(|l| l.set_make(make)),
            Command::Key { semitones } => self.set_key(semitones),
            Command::Scrub { speed } => self.scrub_to(speed),
            #[cfg(feature = "test-support")]
            Command::Along { map, from, tempo } => self.read_along(map, from, tempo),
        }
    }

    /// Track `index` is picked to play (not run into): playback plays, and
    /// the key goes back to 0 unless it is for this track
    /// ([`Engine::key_picked`]).
    fn pick(&mut self, index: usize) {
        self.paused = false;
        self.key_picked(index);
    }

    /// [`Command::Pause`] (`pause`) or [`Command::Resume`]: while a scrub
    /// writes, what it hands back to ([`Engine::scrub_paused`]); else the
    /// outputs (a scrub waiting to start then starts from that).
    fn set_paused(&mut self, pause: bool) {
        if self.scrub.as_deref().is_some_and(scrub::Scrub::started) {
            return self.scrub_paused(pause);
        }
        if let Some(s) = self.scrub.as_deref_mut() {
            s.set_play_on(!pause);
        }
        if pause {
            self.pause();
        } else {
            self.resume();
        }
    }

    /// [`Command::Pause`]: the outputs pause.
    fn pause(&mut self) {
        if self.paused || self.head.out.is_none() {
            return;
        }
        if let Some(out) = &mut self.head.out {
            if let Err(e) = out.output.pause() {
                return self.fail(None, e.into());
            }
        }
        if let Err(e) = self.pause_parked(true) {
            return self.fail(None, e);
        }
        self.paused = true;
        self.report_position(true);
        self.emit(Event::State(PlayState::Paused));
    }

    /// [`Command::Resume`]: the outputs paused play on.
    fn resume(&mut self) {
        if !self.paused {
            return;
        }
        if let Some(out) = &mut self.head.out {
            if let Err(e) = out.output.resume() {
                return self.fail(None, e.into());
            }
        }
        if let Err(e) = self.pause_parked(false) {
            return self.fail(None, e);
        }
        self.paused = false;
        self.emit(Event::State(PlayState::Playing));
    }

    fn notice(&self, index: Option<usize>, message: String) {
        self.emit(Event::Notice { index, message });
    }

    /// [`Command::SetSettings`]: the track being played moves to its new
    /// route without a break ([`Engine::reroute`]), or keeps the one it has
    /// when there is none or it does not open. It is never skipped and
    /// playback never stops for it.
    fn set_settings(&mut self, settings: Settings) {
        // New settings never call a transition off. Under way, they wait
        // for its end (its tracks' routes are chosen again then); armed, it
        // takes them when it prepares.
        if settings != self.settings && self.transition_running() {
            self.settings = settings;
            let index = self.head.playing.as_ref().map(|t| t.index);
            self.notice(
                index,
                "The new settings apply once the transition is over".into(),
            );
            return;
        }
        if settings != self.settings {
            // Shifted, the head keeps its map until it is back in its key.
            if self.head_shifted() {
                let index = self.head.playing.as_ref().map(|t| t.index);
                self.notice(index, key::SETTINGS_WAIT.into());
            }
        }
        self.settings = settings;
        self.reroute();
    }

    /// The route the settings choose for `info` at `format`.
    fn route_at(&self, info: &TrackInfo, format: StreamFormat) -> Result<Route, NoRoute> {
        choose_route(&FileFacts::from(info), format, &self.settings)
    }

    /// The target's one format, asked anew for each track: on a desk the
    /// desk's, which is the device's, and changes when the device comes
    /// back at another rate (one round trip to the mixer's thread). A
    /// stand-in that lists several is taken as a desk takes it
    /// ([`desk_format`]).
    fn target_format(&mut self) -> Result<StreamFormat, Error> {
        let caps = self.head.target.capabilities()?;
        let mut all = caps.iter().copied();
        let one = match (all.next(), all.next()) {
            (Some(format), None) => Some(format),
            _ => desk_format(&caps),
        };
        one.ok_or_else(|| {
            let reason = format!("{} offers no format to play at", self.head.target.name());
            NoRoute { reason }.into()
        })
    }

    /// How `track` is heard when it is read along a map (a head along its
    /// own, the playing track along a transition's glide, the next one
    /// along its beats): then its position is its map's, not a straight
    /// line from its segment.
    fn heard_along(&self, track: &Track) -> Option<Heard> {
        track.along.is_some().then(|| track.heard())
    }

    fn emit_play_state(&self) {
        self.emit(Event::State(if self.paused {
            PlayState::Paused
        } else {
            PlayState::Playing
        }));
    }

    fn emit_queue(&self) {
        self.emit(Event::QueueChanged {
            queue: self.queue.clone(),
            current: self.heard.as_ref().map(|h| h.index),
        });
    }

    fn current_index(&self) -> Option<usize> {
        self.heard
            .as_ref()
            .map(|h| h.index)
            .or(self.head.playing.as_ref().map(|t| t.index))
    }

    /// Queues a cue of `track` at output frame `at` (or after the last one
    /// queued), or holds it while the track is pending. Returns where it
    /// went.
    fn push_cue(&mut self, track: &mut Track, at: u64, event: CueEvent) -> u64 {
        let queue = if track.pending {
            &mut track.held
        } else {
            &mut self.cues
        };
        queue.push(at, event)
    }

    /// Drops everything decoded and queued, without closing the output.
    fn clear_timeline(&mut self) {
        self.abandon_transition("playback moved elsewhere");
        self.drop_scrub();
        self.cues.clear();
        self.drop_underway();
        self.finishing = false;
        self.tail = None;
    }

    /// Drops the tracks decoded (the one playing, the one waiting) and
    /// everything under way for them, cues and output aside.
    fn drop_underway(&mut self) {
        self.head.playing = None;
        self.next = None;
        self.cancel_switch();
        self.head.moving.set(Move::Idle);
        self.head.lead = 0;
    }

    /// Sends the cues the output clock has reached.
    fn fire_cues(&mut self) {
        let position = match &self.head.out {
            Some(out) => out.clock.position(),
            None => return,
        };
        while let Some(cue) = self.cues.pop_due(position) {
            match cue.event {
                CueEvent::Started(start, heard) => {
                    self.heard = Some(heard);
                    self.reported_anew();
                    self.emit(Event::TrackStarted(start));
                }
                CueEvent::Clipped { index, samples } => self.emit(Event::Clipped {
                    index,
                    samples,
                    output_frame: cue.at,
                }),
                CueEvent::Ended { index } => {
                    self.report_at(cue.at);
                    self.emit(Event::TrackEnded {
                        index,
                        finished: true,
                    });
                }
                CueEvent::Skipped { index, error } => self.emit(Event::Error {
                    index: Some(index),
                    error,
                    skipped: true,
                }),
                CueEvent::QueueEnded => {
                    self.heard = None;
                    self.emit(Event::QueueEnded);
                }
                CueEvent::Held { index } => {
                    self.heard = None;
                    self.emit(Event::Held { index });
                }
                CueEvent::Transition(state) => self.emit(Event::Transition(state)),
                CueEvent::Heard(heard) => {
                    self.heard = Some(heard);
                    self.reported_anew();
                }
                CueEvent::Jumped { index, seconds } => {
                    self.emit(Event::Jumped { index, seconds });
                    self.report_at(cue.at);
                }
                CueEvent::Scrubbing { index, seconds } => {
                    self.emit(Event::Scrubbing { index, seconds });
                }
                CueEvent::Scrubbed { index, seconds } => {
                    self.scrub_log = None;
                    self.emit(Event::Scrubbed { index, seconds });
                    self.report_at(cue.at);
                }
            }
        }
    }

    fn report_at(&mut self, output_frame: u64) {
        self.report(Report::At(output_frame));
    }

    /// The position at `report`'s frame told.
    fn report(&mut self, report: Report) {
        let (Report::At(output_frame) | Report::Stood(output_frame)) = report;
        let Some(heard) = &self.heard else {
            return;
        };
        let (seconds, frame, pace) = self.position_at(heard, output_frame);
        let event = Position {
            index: heard.index,
            head: self.head.id,
            seconds,
            frame,
            output_frame,
            key: heard.key,
            pace,
        };
        if let Some(out) = self.head.out.as_mut() {
            out.last_report = Some(report);
        }
        self.emit(Event::Position(event));
    }

    /// What is heard is new: its position is reported on the next turn.
    fn reported_anew(&mut self) {
        if let Some(out) = self.head.out.as_mut() {
            out.last_report = None;
        }
    }

    /// The position reported where the output has played
    /// [`PlayerOptions::position_interval`] since the last report (or
    /// `force`d): paced by what is played, not by the wall clock, so a
    /// stalled output says nothing more and an output on a test's clock
    /// reports at the same frames every run.
    ///
    /// - Paused, the output's frame it goes on from is reported
    ///   ([`jodel_output::Clock::resumes_at`]), and nothing more while it
    ///   stays there: what was on its way to the device as it paused plays
    ///   out up to that frame, and the frames of the way are not told (a
    ///   paused song stands where it will go on).
    ///   That frame is held to the end of the track heard (a next track
    ///   starting in what plays out is told as its start cue is played,
    ///   [`Engine::reported_anew`]).
    /// - Playing on from there (a resume, a scrub, a new route: however the
    ///   output went on), the first frame played past it is reported at
    ///   once ([`Report::Stood`]): the song is heard going on from there.
    fn report_position(&mut self, force: bool) {
        let (Some(heard), Some(out)) = (&self.heard, &self.head.out) else {
            return;
        };
        if out.output.is_paused() {
            let at = out.clock.resumes_at();
            let at = heard.end_out().map_or(at, |end| at.min(end));
            if force || out.last_report != Some(Report::Stood(at)) {
                self.report(Report::Stood(at));
            }
            return;
        }
        let position = out.clock.position();
        let every = frames_of(self.position_interval, out.clock.format().rate).max(1);
        let due = match out.last_report {
            None => true,
            Some(Report::At(last)) => position.saturating_sub(last) >= every,
            Some(Report::Stood(at)) => position > at,
        };
        if force || due {
            self.report_at(position);
        }
    }

    /// One unit of work: write pending output, decode a write, or finish
    /// the track; or, while finishing, let the output play out. A switch
    /// under way takes its turns first ([`Engine::work_switch`]).
    fn work(&mut self) -> Result<(), Error> {
        if self.scrub.is_some() && self.scrub_turn()? {
            return Ok(());
        }
        if self.head.lead > 0 && self.head.playing.is_some() {
            return self.write_lead();
        }
        self.along_turn()?;
        self.tend_parked();
        if self.head.playing.is_some() && self.work_switch()? {
            return Ok(());
        }
        if self.head.playing.is_some() && self.transition_turn()? {
            return Ok(());
        }
        if self.head.playing.is_some() && self.jump_fill_turn()? {
            return Ok(());
        }
        if self.jump_turn()? {
            return Ok(());
        }
        if let Some(mut track) = self.head.playing.take() {
            let progress = match self.step(&mut track) {
                Ok(progress) => progress,
                Err(error) if error.is_skippable() => {
                    self.broke(&mut track, error);
                    Progress::Busy
                }
                Err(error) => return Err(error),
            };
            match progress {
                Progress::Busy => self.head.playing = Some(track),
                Progress::Complete => self.finish(track)?,
            }
            return Ok(());
        }
        if self.finishing {
            let drained = match &mut self.head.out {
                Some(out) => out.output.drain(Some(WRITE_WAIT))?,
                None => true,
            };
            if !drained {
                return Ok(());
            }
            self.fire_cues();
            self.finishing = false;
            match self.next.take() {
                Some(track) => {
                    self.close_output();
                    self.install(track)?;
                    self.fire_cues();
                }
                None => {
                    self.tail = None;
                    self.close_output();
                    self.heard = None;
                    self.emit(Event::State(PlayState::Stopped));
                }
            }
        }
        Ok(())
    }
}
