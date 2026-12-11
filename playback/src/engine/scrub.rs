//! Scrubbing the playing track ([`crate::Command::Scrub`]), as a DJ spins a
//! record: it plays from where it is heard at a speed eased to the one asked
//! for (backwards too) and, let go of, back to its own (playing) or to a
//! stand (paused), then the track goes on from there as it would after a
//! seek ([`crate::scrub`] reads it). Only a track whose stems are kept is
//! scrubbed: they are what it reads.
//!
//! Asked for, the scrub first fills its tape around what is heard (the track
//! plays on meanwhile, a few hundredths of a second; let go of before then,
//! nothing happens); then the output gives back what it has not played
//! ([`jodel_output::Output::retract`]) and the scrub writes from the frame it
//! gives back to, at the speed playback had there (1 playing, 0 paused: a
//! paused output runs again for it, the player still paused), what was given
//! back crossfaded into its first frames ([`Blend`]). It writes a little
//! ahead of what is heard ([`LEAD`]), so a change of speed asked for is heard
//! soon, and waits for the output in between. On an output of lanes it
//! writes the stems as parts (main their sum) and says they are there, and
//! ends them over a mixer's switch before it hands back, so the voice's
//! level on the desk holds all along. While it writes, positions are those
//! it read ([`ScrubLog`]), with the speed heard there
//! ([`crate::Position::pace`]).
//!
//! Handed back playing, the track starts again from where the scrub got to,
//! on the frame after its last, the scrub's reading crossfaded into its first
//! frames (the same [`Blend`]); a track read along a map (in another key),
//! and one handed back paused, is sought to where the scrub is heard
//! instead (paused, the output pauses again first, and the scrub's last
//! frames were silent anyway). A track played, sought or stopped meanwhile,
//! or an output opened anew, ends the scrub at once.

use std::collections::VecDeque;
use std::time::Duration;

use jodel_output::lanes::{ending_frames, lane_width, Parts};

use crate::error::Error;
use crate::scrub::feed::{Feed, WIDTH};
use crate::scrub::tape::Tape;
use crate::scrub::Scrubber;
use crate::stems::{RATE, STEMS};

use super::cues::CueEvent;
use super::policy::{Action, Refusal};
use super::segment::SegStart;
use super::track::{fade_weight, frames_of, Heard};
use super::{Engine, WRITE_WAIT};

/// Seconds a scrub writes ahead of what is heard: more than a device's
/// buffer, little enough for a change of speed to be heard soon.
const LEAD: f64 = 0.1;

/// Output frames read at a time (a mark of the position each).
const PIECE: usize = 512;

/// Seconds of tape around what is heard a scrub waits for before it starts.
const ARMED_BACK: f64 = 0.25;
const ARMED_AHEAD: f64 = 0.75;

/// How long a scrub waits for its tape to start: then it gives up.
const ARM_LIMIT: Duration = Duration::from_secs(2);

/// The 24-bit range.
const TOP: f64 = ((1 << 23) - 1) as f64;

/// A scrub under way ([`Engine::scrub_to`]).
pub(super) struct Scrub {
    index: usize,
    /// The track's rate, and the output's, its channels and lanes.
    rate: u32,
    out_rate: u32,
    channels: usize,
    lanes: u16,
    /// The gain the track is heard at (its route's headroom).
    gain: f64,
    /// The speed asked for while held.
    held: f64,
    /// Let go of: back to its own speed (or a stand), then handed back.
    let_go: bool,
    /// Playback goes on once it is handed back (else it stays paused).
    play_on: bool,
    /// Its stems could not be read on: to a stand, then handed back.
    failed: bool,
    scrubber: Scrubber,
    tape: Tape,
    feed: Feed,
    /// It writes (its tape held what it starts from).
    started: bool,
    /// When it was asked for (it waits [`ARM_LIMIT`] at most to start).
    asked: std::time::Instant,
    /// Laid out, not written yet.
    pending: Vec<i32>,
    stems: Vec<f64>,
    main: Vec<f64>,
    /// Frames of its parts' end still to write, once let go and settled.
    ending: Option<u64>,
    /// Everything is written: it hands back.
    done: bool,
    /// Held again once it was done: a scrub at this speed starts anew
    /// after the hand-back, on its tape.
    again: Option<f64>,
}

impl Scrub {
    /// Whether it writes (its tape held what it starts from).
    pub(super) fn started(&self) -> bool {
        self.started
    }

    /// Whether playback goes on once it is handed back (paused or not as
    /// it starts).
    pub(super) fn set_play_on(&mut self, on: bool) {
        self.play_on = on;
    }

    /// The speed it goes to: the one held, or let go of (or its stems
    /// failed) its own or none.
    fn aim(&mut self) {
        let to = match (self.let_go || self.failed, self.play_on && !self.failed) {
            (false, _) => self.held,
            (true, true) => 1.0,
            (true, false) => 0.0,
        };
        self.scrubber.go(to);
    }

    /// `frames` read and laid out at the output's frames into `pending`,
    /// each word `word` (none: frames without one, a [`Blend`]'s tail).
    fn read(&mut self, frames: usize, word: Option<Parts>) {
        self.stems.clear();
        self.scrubber.render(&self.tape, frames, &mut self.stems);
        let layout = (self.channels, self.lanes, self.gain);
        lay_out(&self.stems, layout, word, &mut self.main, &mut self.pending);
    }
}

/// The stems read (`WIDTH` a frame) as an output's frames: main (their sum)
/// in `channels`, then on an output of lanes each stem as a part and
/// `word` (if any); at `gain`, to 24 bits (`main` a scratch frame).
fn lay_out(
    stems: &[f64],
    (channels, lanes, gain): (usize, u16, f64),
    word: Option<Parts>,
    main: &mut Vec<f64>,
    out: &mut Vec<i32>,
) {
    let q = |x: f64| (x * gain).round().clamp(-TOP - 1.0, TOP) as i32;
    let parts = usize::from(lanes.saturating_sub(1));
    main.resize(channels, 0.0);
    for frame in stems.as_chunks::<WIDTH>().0 {
        // Each stem in the track's channels: a mono track their average, a
        // track of more than two the front pair.
        let part = |s: usize, c: usize| match (channels, c) {
            (1, _) => 0.5 * (frame[2 * s] + frame[2 * s + 1]),
            (_, 0 | 1) => frame[2 * s + c],
            _ => 0.0,
        };
        for (c, m) in main.iter_mut().enumerate() {
            *m = (0..STEMS).map(|s| part(s, c)).sum();
        }
        out.extend(main.iter().map(|&m| q(m)));
        if lanes > 1 {
            for s in 0..parts {
                out.extend((0..channels).map(|c| if s < STEMS { q(part(s, c)) } else { 0 }));
            }
            out.extend(word.map(Parts::word));
        }
    }
}

/// Where a scrub's frames are in the track, as written: a mark at the end
/// of each piece, from output frame `from` (the first it wrote) to `until`
/// (once handed back there).
pub(super) struct ScrubLog {
    from: u64,
    until: Option<u64>,
    out_rate: u32,
    marks: VecDeque<Mark>,
}

/// Output frame `out` is the track's second `seconds`, read at `speed`.
#[derive(Clone, Copy, Debug)]
struct Mark {
    out: u64,
    seconds: f64,
    speed: f64,
}

impl ScrubLog {
    /// The track's seconds heard at `output_frame`, and the speed there:
    /// none outside the scrub.
    fn at(&self, output_frame: u64) -> Option<(f64, f64)> {
        if output_frame < self.from || self.until.is_some_and(|u| output_frame >= u) {
            return None;
        }
        let i = self.marks.iter().rposition(|m| m.out <= output_frame)?;
        let m = self.marks[i];
        // Between two marks, on the line from one to the next; past the
        // last, on at its speed.
        if let Some(next) = self.marks.get(i + 1) {
            let x = (output_frame - m.out) as f64 / (next.out - m.out).max(1) as f64;
            let seconds = m.seconds + (next.seconds - m.seconds) * x;
            return Some((seconds.max(0.0), m.speed + (next.speed - m.speed) * x));
        }
        let since = (output_frame - m.out) as f64 / f64::from(self.out_rate.max(1));
        Some(((m.seconds + since * m.speed).max(0.0), m.speed))
    }

    /// The marks before the one in force at `heard` go.
    fn trim(&mut self, heard: u64) {
        while self.marks.len() > 1 && self.marks[1].out <= heard {
            self.marks.pop_front();
        }
    }
}

/// How the parts of a [`Blend`]'s tail end: there up to its frame `until`
/// (`None`: through the tail), none from there on (the track's ran out, or
/// had not come); an end being `ending` frames long, one under way before
/// the blend when `ended`.
#[derive(Clone, Copy, Debug)]
pub(super) struct PartsEnd {
    until: Option<usize>,
    ending: usize,
    ended: bool,
}

/// One stretch of frames crossfaded into another where a scrub starts or
/// hands back: from output frame `at`, its `tail` (main's `channels`, then
/// on an output of `lanes` the parts, no control word: what would have
/// played there) fades into what is written, over its length.
///
/// On an output of lanes the tail's parts are there as [`PartsEnd`] says.
/// Where they are, they fade as main does and still add up to it, and the
/// control word is the one written; from `until` on what is written has no
/// parts either (zero, the word `None`), for parts faded in from silence
/// would not add up to a main faded from the tail's. So that the parts end
/// as the promise has them ([`jodel_output::lanes::Parts`]), the `ending`
/// frames before `until` say `Ending`; and when an end was under way before
/// the blend, every frame before `until` does (the end goes on, through the
/// whole blend when its parts last past it). The caller sees to it that an
/// end is never too short ([`Engine::scrub_start`]).
pub(super) struct Blend {
    at: u64,
    tail: Vec<i32>,
    /// Samples of main in a frame.
    channels: usize,
    /// Samples in a frame of the tail (main, then any parts).
    tail_width: usize,
    /// Samples in a frame written (the tail's, then any control word).
    width: usize,
    /// The frames written carry parts and a control word.
    lanes: bool,
    parts: PartsEnd,
    done: usize,
    /// What it gives to be written (a scratch).
    mixed: Vec<i32>,
}

impl Blend {
    fn new(
        at: u64,
        tail: Vec<i32>,
        (channels, lanes): (usize, u16),
        parts: PartsEnd,
    ) -> Option<Blend> {
        let width = lane_width(channels as u16, lanes);
        let tail_width = width - usize::from(lanes > 1);
        (tail.len() >= tail_width).then_some(Blend {
            at,
            tail,
            channels,
            tail_width,
            width,
            lanes: lanes > 1,
            parts,
            done: 0,
            mixed: Vec::new(),
        })
    }

    fn frames(&self) -> usize {
        self.tail.len() / self.tail_width.max(1)
    }

    /// Whether blend frame `j` has parts.
    fn has_parts(&self, j: usize) -> bool {
        self.parts.until.is_none_or(|k| j < k)
    }

    /// The word blend frame `j` says, the one written being `written`.
    fn word(&self, j: usize, written: i32) -> i32 {
        let p = self.parts;
        let ending = match p.until {
            Some(k) if j >= k => return Parts::None.word(),
            Some(k) => p.ended || j + p.ending >= k,
            None => p.ended,
        };
        if ending {
            Parts::Ending.word()
        } else {
            written
        }
    }
}

/// `samples`, to be written from output frame `from`, crossfaded from what
/// `blend` holds for there; none where it holds nothing for there (one for
/// another frame goes).
pub(super) fn blend<'a>(
    blend: &'a mut Option<Blend>,
    from: u64,
    samples: &[i32],
) -> Option<&'a [i32]> {
    if blend.as_ref()?.at + blend.as_ref()?.done as u64 != from {
        *blend = None;
        return None;
    }
    let b = blend.as_mut()?;
    let (w, tw, total) = (b.width, b.tail_width, b.frames());
    let n = (total - b.done).min(samples.len() / w);
    b.mixed.clear();
    b.mixed.extend_from_slice(samples);
    for i in 0..n {
        let j = b.done + i;
        let g = fade_weight(j, total);
        let word = b.lanes.then(|| b.word(j, b.mixed[(i + 1) * w - 1]));
        let parts = b.has_parts(j);
        let old = &b.tail[j * tw..(j + 1) * tw];
        let frame = &mut b.mixed[i * w..(i + 1) * w];
        for (x, &o) in frame.iter_mut().zip(old) {
            *x = (f64::from(o) * (1.0 - g) + f64::from(*x) * g).round() as i32;
        }
        if let Some(word) = word {
            frame[w - 1] = word;
            if !parts {
                frame[b.channels..tw].fill(0);
            }
        }
    }
    Some(&b.mixed)
}

/// `took` frames of what [`blend`] gave were written.
pub(super) fn blended(blend: &mut Option<Blend>, took: usize) {
    if let Some(b) = blend.as_mut() {
        b.done += took;
        if b.done >= b.frames() {
            *blend = None;
        }
    }
}

impl Engine {
    /// [`crate::Command::Scrub`]: the speed a scrub goes to (`Some`; one
    /// starts from where the track is heard), or a scrub let go of (one not
    /// started yet: nothing happens).
    pub(super) fn scrub_to(&mut self, speed: Option<f64>) {
        let Some(s) = self.scrub.as_mut() else {
            if let Some(v) = speed {
                self.start_scrub(v, None);
            }
            return;
        };
        match speed {
            None if !s.started => return self.drop_scrub(),
            // Grabbed again: an end of its parts under way is called off
            // (they were valid all along); one written goes on to its
            // hand-back, and a new scrub after it.
            Some(v) if s.done => s.again = Some(v),
            Some(v) => {
                s.held = v;
                s.let_go = false;
                s.ending = None;
            }
            None if s.done => s.again = None,
            None => s.let_go = true,
        }
        if !s.done && s.ending.is_none() {
            s.aim();
        }
    }

    /// A scrub of the playing track to speed `v`, from where it is heard,
    /// on `carried`'s tape when one hands it on; refused (a notice says
    /// why) where [`Action::Scrub`] is, and for a track whose stems are not
    /// kept.
    fn start_scrub(&mut self, v: f64, carried: Option<(Feed, Tape)>) {
        let refuse = |why: String| format!("No scrubbing while {why}");
        if let Err(why) = self.allows(Action::Scrub) {
            let index = self.head.playing.as_ref().map(|t| t.index);
            return self.notice(index, refuse(why.reason()));
        }
        let (Some(track), Some(out)) = (self.head.playing.as_ref(), self.head.out.as_ref()) else {
            return;
        };
        let index = track.index;
        let info = &track.info;
        let (feed, tape) = match carried {
            Some(carried) => carried,
            None => {
                let kept = self
                    .head
                    .lanes
                    .store()
                    .filter(|s| s.open(&info.path).is_some());
                let Some(store) = kept else {
                    return self.notice(Some(index), refuse(Refusal::NoStems.reason()));
                };
                Feed::new(info.path.clone(), info.rate, info.frames, store)
            }
        };
        let route = &track.route;
        let gain = route
            .resample
            .map_or(route.headroom.gain(), |r| r.headroom.gain());
        let seconds = self.heard_at(out.clock.position()).unwrap_or(0.0);
        let out_rate = out.info.format.rate;
        self.scrub = Some(Box::new(Scrub {
            index,
            rate: info.rate,
            out_rate,
            channels: usize::from(route.channels),
            lanes: out.output.lanes(),
            gain,
            held: v,
            let_go: false,
            play_on: !self.paused,
            failed: false,
            scrubber: Scrubber::new(seconds * f64::from(RATE), 1.0, RATE, out_rate),
            tape,
            feed,
            started: false,
            asked: std::time::Instant::now(),
            pending: Vec::new(),
            stems: Vec::new(),
            main: Vec::new(),
            ending: None,
            done: false,
            again: None,
        }));
    }

    /// The player paused or played on while a scrub writes: it is not
    /// paused (it plays as it is held), but what it hands back to is.
    pub(super) fn scrub_paused(&mut self, pause: bool) {
        let Some(s) = self.scrub.as_mut().filter(|s| s.started) else {
            return;
        };
        if self.paused != pause {
            s.play_on = !pause;
            if s.let_go && !s.done && s.ending.is_none() {
                s.aim();
            }
            self.paused = pause;
            self.report_position(true);
            self.emit_play_state();
        }
    }

    /// Whether a scrub writing has work now: frames to write, fewer than
    /// [`LEAD`] ahead of what is heard, or its hand-back (else the thread
    /// waits).
    pub(super) fn scrub_due(&self, s: &Scrub) -> bool {
        let Some(out) = self.head.out.as_ref() else {
            return true;
        };
        let ahead = out.output.written().saturating_sub(out.clock.position());
        s.done || !s.pending.is_empty() || ahead < (LEAD * f64::from(s.out_rate)) as u64
    }

    /// The scrub's turn; whether it took it (before it starts, a track
    /// playing plays on).
    pub(super) fn scrub_turn(&mut self) -> Result<bool, Error> {
        let Some(mut s) = self.scrub.take() else {
            return Ok(false);
        };
        let ours = self
            .head
            .playing
            .as_ref()
            .is_some_and(|t| t.index == s.index);
        if !ours || self.head.out.is_none() {
            // The track went on without it (its end written, say).
            self.scrub = Some(s);
            self.drop_scrub();
            return Ok(false);
        }
        s.feed.fill(&mut s.tape, s.scrubber.position());
        if let Some(end) = s.tape.track_end() {
            s.scrubber.set_end(end as f64);
        }
        if let Some(why) = s.feed.failed().filter(|_| !s.failed) {
            let message = format!("The scrub stops: {why}");
            self.notice(Some(s.index), message);
            if !s.started {
                return Ok(false);
            }
            // To a stand, then handed back as ever.
            s.failed = true;
            s.ending = None;
            s.aim();
        }
        if !s.started {
            return self.scrub_start(s);
        }
        // Once it writes, the track waits: every turn is the scrub's.
        self.scrub_write(&mut s)?;
        if s.done && s.pending.is_empty() {
            self.hand_back(s);
        } else {
            self.scrub = Some(s);
        }
        Ok(true)
    }

    /// The scrub starts once its tape holds what is heard and a little
    /// either side: the output gives back what it has not played (faded
    /// into the scrub's first frames, while playing), and the scrub goes on
    /// from there at the speed playback had.
    fn scrub_start(&mut self, mut s: Box<Scrub>) -> Result<bool, Error> {
        let Some(out) = self.head.out.as_ref() else {
            return Ok(false);
        };
        let heard = s.scrubber.position();
        let rate = f64::from(RATE);
        let (from, to) = (heard - ARMED_BACK * rate, heard + ARMED_AHEAD * rate);
        if !s.tape.covers(from.floor() as i64, to.ceil() as i64) {
            if s.asked.elapsed() > ARM_LIMIT {
                let message = "The scrub did not start: its stems were not read in time";
                self.notice(Some(s.index), message.into());
                return Ok(false);
            }
            // Until then, a track playing plays on (one paused waits).
            if let Some(seconds) = self.heard_at(out.clock.position()) {
                s.scrubber = Scrubber::new(seconds * rate, 1.0, RATE, s.out_rate);
            }
            self.scrub = Some(s);
            if self.paused {
                std::thread::sleep(Duration::from_millis(1));
            }
            return Ok(self.paused);
        }
        self.head.moving.drop_jump();
        self.cancel_switch();
        self.take_back(u64::MAX)?;
        let out = self.head.out.as_mut().ok_or(Error::Stopped)?;
        let written = out.output.written();
        if self.paused && out.output.is_paused() {
            out.output.resume()?;
        }
        // Where the track is at the frame given back to, by what it wrote
        // (what is heard may not have reached its latest segment yet).
        let Some(seconds) = (self.head.playing.as_ref()).map(|t| t.heard().seconds_at(written))
        else {
            return Ok(false);
        };
        // Playing, what was given back fades into the scrub's first frames
        // (paused, the scrub comes from a stand, silent).
        self.blend = None;
        if !self.paused {
            let fade = frames_of(self.switch_fade, s.out_rate) as usize;
            let (tail, until) = self.given_back(written, fade);
            let ending = ending_frames(s.out_rate) as usize;
            let ended = self.head.lanes.ending_at(written);
            // The promise keeps parts said to be there valid a switch past
            // `written`, and an end under way to its last frame. Parts that
            // run out sooner with no end under way were not said to be
            // there yet: none are blended (an end of them would be short).
            let until = until.map(|k| if k < ending && !ended { 0 } else { k });
            let parts = PartsEnd {
                until,
                ending,
                ended,
            };
            let layout = (s.channels, s.lanes);
            self.blend = Blend::new(written, tail, layout, parts);
        }
        // What was queued for the frames given back is not heard.
        self.cues.retract(written, |_| true);
        self.head.lanes.flushed(written);
        let speed = if self.paused { 0.0 } else { 1.0 };
        s.scrubber = Scrubber::new(seconds * rate, speed, RATE, s.out_rate);
        if let Some(end) = s.tape.track_end() {
            s.scrubber.set_end(end as f64);
        }
        s.aim();
        s.started = true;
        let index = s.index;
        // A scrub held again as one handed back goes on in its log.
        let mark = Mark {
            out: written,
            seconds,
            speed,
        };
        match self.scrub_log.as_mut() {
            Some(log) => {
                log.until = None;
                log.marks.push_back(mark);
            }
            None => {
                self.scrub_log = Some(ScrubLog {
                    from: written,
                    until: None,
                    out_rate: s.out_rate,
                    marks: VecDeque::from([mark]),
                });
            }
        }
        self.cues
            .push(written, CueEvent::Scrubbing { index, seconds });
        self.scrub = Some(s);
        Ok(true)
    }

    /// Up to `frames` of what the playing track wrote from output frame
    /// `from` on and the output gave back, as a [`Blend`]'s tail: its main,
    /// and on an output of lanes the parts it had there (zero from its
    /// first frame without them on); and that first frame without parts
    /// (`None`: they are there all through).
    fn given_back(&self, from: u64, frames: usize) -> (Vec<i32>, Option<usize>) {
        let (Some(track), Some(out)) = (self.head.playing.as_ref(), self.head.out.as_ref()) else {
            return (Vec::new(), None);
        };
        let ch = usize::from(track.route.channels);
        let main = &track.out_buf[track.out_at.min(track.out_buf.len())..];
        let n = (main.len() / ch).min(frames);
        let lanes = out.output.lanes() > 1;
        let mut wide = Vec::with_capacity(n * lane_width(ch as u16, out.output.lanes()));
        let mut until = None;
        for f in 0..n {
            wide.extend_from_slice(&main[f * ch..(f + 1) * ch]);
            if lanes {
                let there =
                    until.is_none() && self.head.lanes.written_parts(from + f as u64, &mut wide);
                if !there {
                    until = until.or(Some(f));
                    wide.resize(wide.len() + STEMS * ch, 0);
                }
            }
        }
        (wide, until)
    }

    /// Writes what the scrub laid out (waiting a moment for room), and
    /// reads on while it is less than [`LEAD`] ahead of what is heard; once
    /// let go and at its speed, its parts end and it is done.
    fn scrub_write(&mut self, s: &mut Scrub) -> Result<(), Error> {
        let out = self.head.out.as_mut().ok_or(Error::Stopped)?;
        let width = lane_width(out.info.format.channels, out.output.lanes());
        if !s.pending.is_empty() {
            let from = out.output.written();
            let samples = blend(&mut self.blend, from, &s.pending);
            let took = out
                .output
                .write(samples.unwrap_or(&s.pending), Some(WRITE_WAIT))?;
            blended(&mut self.blend, took);
            s.pending.drain(..took * width);
            return Ok(());
        }
        let (written, heard) = (out.output.written(), out.clock.position());
        if let Some(log) = self.scrub_log.as_mut() {
            log.trim(heard);
        }
        if s.done || written.saturating_sub(heard) >= (LEAD * f64::from(s.out_rate)) as u64 {
            return Ok(());
        }
        if (s.let_go || s.failed) && s.scrubber.settled() && s.ending.is_none() {
            // Its parts end over a mixer's switch (none to end on a plain
            // output).
            s.ending = Some(if s.lanes > 1 {
                ending_frames(s.out_rate)
            } else {
                0
            });
        }
        let n = match s.ending {
            Some(0) => {
                s.done = true;
                return Ok(());
            }
            Some(left) => {
                let n = (left as usize).min(PIECE);
                s.read(n, Some(Parts::Ending));
                s.ending = Some(left - n as u64);
                n
            }
            None => {
                s.read(PIECE, Some(Parts::Present));
                PIECE
            }
        };
        // Where it got to by the end of what it read.
        if let Some(log) = self.scrub_log.as_mut() {
            log.marks.push_back(Mark {
                out: written + n as u64,
                seconds: s.scrubber.position() / f64::from(RATE),
                speed: s.scrubber.speed(),
            });
        }
        Ok(())
    }

    /// The scrub, written to its end, hands back: the track goes on from
    /// where it got to, playing (on from the frame after its last, the
    /// reading crossfaded into it) or paused (sought there); a scrub held
    /// again meanwhile starts anew on its tape.
    fn hand_back(&mut self, s: Box<Scrub>) {
        let mut s = *s;
        let index = s.index;
        let plain = self
            .head
            .playing
            .as_ref()
            .is_some_and(|t| t.index == index && t.plain() && self.head.switch.is_none());
        if s.play_on && plain {
            if let Err(error) = self.restart_after(&mut s) {
                return self.fail(Some(index), error);
            }
        } else {
            self.seek_after(&s);
        }
        if let Some(v) = s.again {
            self.start_scrub(v, Some((s.feed, s.tape)));
        }
    }

    /// A scrub handed back paused, or on a track read along a map: the
    /// track sought to where the scrub is heard (the output pauses first
    /// when the player is paused).
    fn seek_after(&mut self, s: &Scrub) {
        let Some(at) = self.head.out.as_ref().map(|o| o.clock.position()) else {
            return;
        };
        let seconds = self
            .heard_at(at)
            .unwrap_or(s.scrubber.position() / f64::from(RATE));
        if let Some(out) = self.head.out.as_mut().filter(|_| !s.play_on) {
            if let Err(error) = out.output.pause() {
                return self.fail(Some(s.index), error.into());
            }
        }
        self.seek(seconds);
        if let Some(out) = self.head.out.as_ref() {
            let index = s.index;
            let written = out.output.written();
            self.cues
                .push(written, CueEvent::Scrubbed { index, seconds });
        }
    }

    /// The track starts again where the scrub got to, from the frame
    /// written next, the scrub's reading on from there crossfaded into its
    /// first frames.
    fn restart_after(&mut self, s: &mut Scrub) -> Result<(), Error> {
        let seconds = s.scrubber.position() / f64::from(RATE);
        let out = self.head.out.as_ref().ok_or(Error::Stopped)?;
        let written = out.output.written();
        let fade = frames_of(self.switch_fade, s.out_rate) as usize;
        s.pending.clear();
        s.read(fade, None);
        let tail = std::mem::take(&mut s.pending);
        let frame = (seconds * f64::from(s.rate)).round() as u64;
        let track = self.head.playing.as_mut().ok_or(Error::Stopped)?;
        track.restart_at(frame)?;
        track.begin_segment(written, track.line.seg_frame, SegStart::Cold);
        let heard = track.heard();
        self.head.lanes.flushed(written);
        // The tail's parts are its stems, there all through; its own end
        // was written whole before this.
        let parts = PartsEnd {
            until: None,
            ending: ending_frames(s.out_rate) as usize,
            ended: false,
        };
        self.blend = Blend::new(written, tail, (s.channels, s.lanes), parts);
        if let Some(log) = self.scrub_log.as_mut() {
            log.until = Some(written);
        }
        let index = s.index;
        self.cues.push(written, CueEvent::Heard(heard));
        self.cues
            .push(written, CueEvent::Scrubbed { index, seconds });
        Ok(())
    }

    /// The track's seconds heard at `output_frame`: a scrub's there, else
    /// the track heard's.
    fn heard_at(&self, output_frame: u64) -> Option<f64> {
        let scrubbed = self.scrub_log.as_ref().and_then(|l| l.at(output_frame));
        scrubbed
            .map(|(seconds, _)| seconds)
            .or_else(|| self.heard.as_ref().map(|h| h.seconds_at(output_frame)))
    }

    /// Where `heard` is at `output_frame`, as a position tells it: its
    /// seconds, its frame and how fast it goes there (a scrub's frames
    /// where it read them, at its speed; else 1 playing, 0 paused).
    pub(super) fn position_at(&self, heard: &Heard, output_frame: u64) -> (f64, u64, f64) {
        match self.scrub_log.as_ref().and_then(|l| l.at(output_frame)) {
            Some((seconds, speed)) => {
                let frame = (seconds * f64::from(heard.info.rate)).round() as u64;
                let frame = heard.info.frames.map_or(frame, |n| frame.min(n));
                (seconds, frame, speed)
            }
            None => {
                let pace = if self.paused { 0.0 } else { 1.0 };
                let seconds = heard.seconds_at(output_frame);
                (seconds, heard.frame_at(output_frame), pace)
            }
        }
    }

    /// A scrub under way ends at once (playback moved elsewhere): an output
    /// it ran is left as the player is, paused or playing.
    pub(super) fn drop_scrub(&mut self) {
        let started = self.scrub.take().is_some_and(|s| s.started);
        self.scrub_log = None;
        self.blend = None;
        let paused = self.paused;
        let Some(out) = self.head.out.as_mut().filter(|_| started) else {
            return;
        };
        let result = match (paused, out.output.is_paused()) {
            (true, false) => out.output.pause(),
            (false, true) => out.output.resume(),
            _ => Ok(()),
        };
        if let Err(error) = result {
            self.fail(None, error.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_support::kept;

    #[test]
    fn the_stems_laid_out_are_main_their_sum_then_each_part_and_the_word() {
        // Drums 1/2, bass 3/4, vocals 5/6, other 7/8.
        let stems: Vec<f64> = (1..=8).map(f64::from).collect();
        let (mut main, mut out) = (Vec::new(), Vec::new());
        let present = Some(Parts::Present);
        lay_out(&stems, (2, 5, 1.0), present, &mut main, &mut out);
        assert_eq!(out, [16, 20, 1, 2, 3, 4, 5, 6, 7, 8, Parts::Present.word()]);
        // A plain output: main alone; a mono track: each stem's average.
        out.clear();
        lay_out(&stems, (2, 1, 0.5), present, &mut main, &mut out);
        assert_eq!(out, [8, 10]);
        out.clear();
        lay_out(
            &stems,
            (1, 5, 1.0),
            Some(Parts::Ending),
            &mut main,
            &mut out,
        );
        assert_eq!(out, [18, 2, 4, 6, 8, Parts::Ending.word()]);
        // No word: a blend's tail.
        out.clear();
        lay_out(&stems, (1, 5, 1.0), None, &mut main, &mut out);
        assert_eq!(out, [18, 2, 4, 6, 8]);
    }

    /// Parts there all through the tail, no end under way.
    const THROUGH: PartsEnd = PartsEnd {
        until: None,
        ending: 1,
        ended: false,
    };

    #[test]
    fn a_blend_fades_from_its_tail_into_what_is_written_its_word_kept() {
        // Mono, one part: the tail's main and part; written, the word too.
        let tail: Vec<i32> = [1000, 1000].repeat(4);
        let mut b = Blend::new(10, tail.clone(), (1, 2), THROUGH);
        let new: Vec<i32> = [0, 0, 0].repeat(3);
        // Another frame than its own: it goes.
        let mut other = Blend::new(9, tail, (1, 2), THROUGH);
        assert!(blend(&mut other, 10, &new).is_none());
        let first = blend(&mut b, 10, &new).unwrap().to_vec();
        assert!(first[0] > 900 && first[3] < first[0] && first[6] < first[3]);
        assert_eq!((first[2], first[5]), (0, 0), "the word is the new one's");
        blended(&mut b, 3);
        let last = blend(&mut b, 13, &new).unwrap().to_vec();
        assert!(last[0] < 100);
        assert_eq!(&last[3..], &new[3..], "after it, what is written");
        blended(&mut b, 3);
        assert!(b.is_none());
    }

    /// Stereo on five lanes, a switch of [`E`] frames, a blend [`T`] long;
    /// a frame written [`W`] samples, the tail's one fewer.
    const E: usize = 10;
    const T: usize = 40;
    const W: usize = 11;

    /// A blend after frames that said `before`, of a tail (main 4000, its
    /// parts 1000 each up to its frame `until`, none after) into frames
    /// written `T + 5` long (main 8000, parts 2000 each) whose words are
    /// `written`, given in pieces of 7: the words of all of it, `before`
    /// first; and on every frame saying parts are there, they add up to
    /// main (to the roundings).
    fn words_through(
        before: &[Parts],
        until: Option<usize>,
        ended: bool,
        written: impl Fn(usize) -> Parts,
    ) -> Vec<Parts> {
        let gone = |f: usize| until.is_some_and(|k| f >= k);
        let tail: Vec<i32> = (0..T)
            .flat_map(|f| {
                let part = if gone(f) { 0 } else { 1000 };
                let mut frame = vec![4000, 4000];
                frame.extend([part; 8]);
                frame
            })
            .collect();
        let parts = PartsEnd {
            until,
            ending: E,
            ended,
        };
        let mut b = Blend::new(0, tail, (2, 5), parts);
        let new: Vec<i32> = (0..T + 5)
            .flat_map(|f| {
                let mut frame = vec![8000, 8000];
                frame.extend([2000; 8]);
                frame.push(written(f).word());
                frame
            })
            .collect();
        let mut out = Vec::new();
        for piece in new.chunks(7 * W) {
            let from = (out.len() / W) as u64;
            let got = blend(&mut b, from, piece).map_or(piece.to_vec(), <[i32]>::to_vec);
            blended(&mut b, piece.len() / W);
            out.extend(got);
        }
        let mut words = before.to_vec();
        for (f, frame) in out.chunks(W).enumerate() {
            let word = Parts::from_word(frame[W - 1]);
            if word != Parts::None {
                for c in 0..2 {
                    let sum: i32 = (0..4).map(|s| frame[2 + 2 * s + c]).sum();
                    assert!((sum - frame[c]).abs() <= 4, "frame {f}: {frame:?}");
                }
            } else if f < T && gone(f) {
                assert!(frame[2..W - 1].iter().all(|&x| x == 0), "frame {f}");
            }
            words.push(word);
        }
        kept(&words, E as u64).unwrap_or_else(|e| panic!("{e}: {words:?}"));
        words
    }

    #[test]
    fn a_blend_whose_tail_s_parts_run_out_ends_them_over_a_switch() {
        // Present before, run out at 25: ending from 15, none from 25, and
        // the parts written again after the blend.
        let present = [Parts::Present; 5];
        let words = words_through(&present, Some(25), false, |_| Parts::Present);
        assert!(words[5..20].iter().all(|&w| w == Parts::Present));
        assert!(words[20..30].iter().all(|&w| w == Parts::Ending));
        assert!(words[30..45].iter().all(|&w| w == Parts::None));
        assert_eq!(words[45], Parts::Present);
        // An end under way before: it goes on to its last frame there.
        let ending = [[Parts::Present; 2].as_slice(), &[Parts::Ending; 6]].concat();
        let words = words_through(&ending, Some(4), true, |_| Parts::Present);
        assert!(words[8..12].iter().all(|&w| w == Parts::Ending));
        assert_eq!(words[12], Parts::None);
        // One under way with parts kept longer than its switch: it goes on
        // the whole way, never taken back.
        let words = words_through(&ending, Some(20), true, |_| Parts::Present);
        assert!(words[8..28].iter().all(|&w| w == Parts::Ending));
        assert_eq!(words[28], Parts::None);
        // Its parts lasting past the tail: through the whole blend, the
        // written words after it.
        let words = words_through(&ending, None, true, |_| Parts::Present);
        assert!(words[8..48].iter().all(|&w| w == Parts::Ending));
        assert!(words[48..].iter().all(|&w| w == Parts::Present));
    }

    #[test]
    fn a_blend_whose_parts_arrive_partway_says_them_once_both_have_them() {
        // The tail's come only after its first frame: none in the blend,
        // the written ones after it.
        let none = [Parts::None; 5];
        let words = words_through(&none, Some(0), false, |_| Parts::Present);
        assert!(words[..45].iter().all(|&w| w == Parts::None));
        assert_eq!(words[45], Parts::Present);
        // The tail's all there, the written ones come at 20: as written.
        let words = words_through(&none, None, false, |f| {
            if f < 20 {
                Parts::None
            } else {
                Parts::Present
            }
        });
        assert!(words[..25].iter().all(|&w| w == Parts::None));
        assert!(words[25..].iter().all(|&w| w == Parts::Present));
    }

    #[test]
    fn the_log_says_where_the_scrub_is_between_its_marks() {
        let mark = |out, seconds, speed| Mark {
            out,
            seconds,
            speed,
        };
        let mut log = ScrubLog {
            from: 100,
            until: None,
            out_rate: 100,
            marks: VecDeque::from([mark(100, 10.0, 1.0), mark(200, 11.0, -2.0)]),
        };
        assert_eq!(log.at(99), None);
        // Between marks, on the line between them; past the last, on at
        // its speed.
        assert_eq!(log.at(150), Some((10.5, -0.5)));
        assert_eq!(log.at(250), Some((10.0, -2.0)));
        log.trim(250);
        assert_eq!(log.marks.len(), 1);
        log.until = Some(260);
        assert_eq!(log.at(260), None);
    }
}
