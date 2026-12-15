//! A pause on a mixer's input that plays on the device's own time (here the
//! test's): what the mixer had taken of the track plays out on the device
//! after the pause, and the track goes on from the frame after it. The
//! engine tells that frame as the pause's position, at once, and nothing
//! else while paused; resumed, it tells the first frame played past it as
//! soon as it is played, and nothing before (the device first plays out
//! what it held).

use crate::common;

use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use common::*;
use jodel_output::mixer::{Mixer, MixerOptions, Role};
use jodel_output::{SampleFormat, SimClock, SimTime};
use jodel_playback::{Event, MemoryTarget, PlayState, Player, PlayerOptions, Position};
use jodel_testkit::TempDir;

const RATE: u32 = 48_000;
/// The device's period, in frames ([`MixerOptions::period`]).
const PERIOD: u64 = 480;

/// The positions among `events`.
fn positions(events: &[Event]) -> Vec<Position> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Position(p) => Some(*p),
            _ => None,
        })
        .collect()
}

/// The mixer and its device on the test's time.
struct Desk {
    mixer: Mixer,
    time: SimTime,
}

impl Desk {
    /// Lets a period of the device's time pass once the mixer has filled
    /// it, and waits until the mixer has filled the next.
    fn period(&self) {
        self.mixed();
        self.time.advance(PERIOD).unwrap();
        self.mixed();
    }

    fn mixed(&self) {
        let deadline = Instant::now() + TIMEOUT;
        while !self.mixer.timebase().waits_for(&self.time) {
            assert!(Instant::now() < deadline, "the mixer fills the device");
            std::thread::yield_now();
        }
    }
}

/// The events that come within `wait`.
fn within(events: &Receiver<Event>, wait: Duration) -> Vec<Event> {
    let deadline = Instant::now() + wait;
    let mut seen = Vec::new();
    while let Ok(e) = events.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        seen.push(e);
    }
    seen
}

/// The left channel of the device's stream, as the ramp's values.
fn ramp_values(bytes: &[u8]) -> Vec<i32> {
    samples(bytes)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|f| f[0] >> 8)
        .collect()
}

#[test]
fn a_pause_tells_where_the_track_goes_on_and_a_resume_when_it_does() {
    let dir = TempDir::new("pause-told");
    let wav = dir.join("ramp.wav");
    ramp_wav(&wav, RATE, 3 * RATE);
    let device = MemoryTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]), SimClock::Manual);
    let captures = device.captures();
    let mixer = Mixer::open(Box::new(device), MixerOptions::default());
    let (lead, _fader) = mixer.input(&mixer.strip("Player"), Role::Lead, 1.0);
    let options = PlayerOptions {
        position_interval: Duration::from_millis(100),
        ..PlayerOptions::default()
    };
    let (player, events) = Player::new(Box::new(lead), options);
    player.load(vec![wav]).unwrap();
    player.play(0).unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let time = loop {
        if let Some(time) = captures.list().first().and_then(|c| c.time.clone()) {
            break time;
        }
        assert!(Instant::now() < deadline, "the device opened");
        std::thread::yield_now();
    };
    let desk = Desk { mixer, time };
    // A second of the track heard.
    let mut seen = Vec::new();
    while positions(&seen).last().is_none_or(|p| p.seconds < 1.0) {
        assert!(Instant::now() < deadline, "playing; seen: {seen:#?}");
        desk.period();
        seen.extend(events.try_iter());
    }
    // The pause: its position is where the track goes on from.
    player.pause().unwrap();
    let paused = collect_until(&events, |e| matches!(e, Event::State(PlayState::Paused)));
    let stand = *positions(&paused).last().expect("the pause's position");
    assert_eq!(stand.pace, 0.0);
    // What the mixer took plays out; nothing more is told meanwhile.
    for _ in 0..30 {
        desk.period();
    }
    let meanwhile = within(&events, Duration::from_millis(200));
    assert!(
        positions(&meanwhile).iter().all(|p| *p == stand),
        "told while paused: {meanwhile:#?}, the pause at {stand:?}"
    );
    // The device played the track up to the frame before the one told.
    let heard = ramp_values(&captures.list()[0].sink.bytes());
    let last = heard
        .iter()
        .rposition(|&v| v != 0)
        .expect("the track heard");
    assert_eq!(
        heard[last],
        ((stand.frame - 1) % 30_000) as i32,
        "the pause played out to {}, told {}",
        heard[last],
        stand.frame
    );
    // Resumed: nothing is told until the device plays past the stand, then
    // the first frame played at once (within the period it came in).
    player.resume().unwrap();
    collect_until(&events, |e| matches!(e, Event::State(PlayState::Playing)));
    let mut first = None;
    for _ in 0..40 {
        desk.period();
        let told = positions(&within(&events, Duration::from_millis(300)));
        if let Some(&p) = told.first() {
            first = Some(p);
            break;
        }
    }
    let first = first.expect("a position told after the resume");
    assert_eq!(first.pace, 1.0);
    assert!(
        first.output_frame > stand.output_frame
            && first.output_frame <= stand.output_frame + PERIOD,
        "the first position after the resume at {}, the stand at {}",
        first.output_frame,
        stand.output_frame
    );
    // And the sound went on from the frame told at the pause.
    let heard = ramp_values(&captures.list()[0].sink.bytes());
    let from = last + 1 + heard[last + 1..].iter().position(|&v| v != 0).unwrap();
    assert_eq!(heard[from], (stand.frame % 30_000) as i32);
    drop(player);
}
