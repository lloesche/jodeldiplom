//! Plays files through the engine and prints the route and every event.
//!
//! ```text
//! cargo run --release -p jodel-playback --example play -- FILE... [options]
//!   --device X       the output device: default, an id or part of a name
//!   --null           play into a null output on a real-time clock (no device)
//!   --seconds N      stop after N seconds
//!   --arrange S:ORDER  after S seconds give the queue anew as ORDER, the
//!                    files' numbers from 1 (`3,1,2`; none: an empty list)
//! ```
//!
//! The player plays on an input of a mixer, which opens the device once,
//! shared, at the system's mix format (with `--null`, a stand-in for a
//! device at 48 kHz); a file at another rate is resampled to it.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use jodel_output::mixer::{Mixer, MixerOptions, Role};
use jodel_output::SimClock;
use jodel_playback::{
    any_capabilities, DeviceTarget, Event, NullTarget, OutputTarget, Player, PlayerOptions,
};

struct Arguments {
    files: Vec<PathBuf>,
    device: String,
    null: bool,
    seconds: Option<f64>,
    /// `--arrange`: when, and the files' indices in the new order.
    arrange: Option<(f64, Vec<usize>)>,
}

fn parse() -> Result<Arguments, String> {
    let mut arguments = Arguments {
        files: Vec::new(),
        device: "default".into(),
        null: false,
        seconds: None,
        arrange: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--device" => arguments.device = value("--device")?,
            "--null" => arguments.null = true,
            "--seconds" => {
                arguments.seconds = Some(
                    value("--seconds")?
                        .parse()
                        .map_err(|_| "--seconds takes a number")?,
                )
            }
            "--arrange" => arguments.arrange = Some(arrangement(&value("--arrange")?)?),
            "-h" | "--help" => return Err(String::new()),
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            file => arguments.files.push(file.into()),
        }
    }
    if arguments.files.is_empty() {
        return Err("give at least one file".into());
    }
    let count = arguments.files.len();
    if let Some((_, order)) = &arguments.arrange {
        if order.iter().any(|&i| i >= count) {
            return Err(format!("--arrange numbers the {count} files from 1"));
        }
    }
    Ok(arguments)
}

/// `--arrange`'s `S:ORDER`.
fn arrangement(text: &str) -> Result<(f64, Vec<usize>), String> {
    let bad = || "--arrange takes S:ORDER, as 5:3,1,2".to_string();
    let (at, order) = text.split_once(':').ok_or_else(bad)?;
    let at: f64 = at.parse().map_err(|_| bad())?;
    let order = order
        .split(',')
        .filter(|n| !n.is_empty())
        .map(|n| match n.trim().parse::<usize>() {
            Ok(n) if n > 0 => Ok(n - 1),
            _ => Err(bad()),
        })
        .collect::<Result<_, _>>()?;
    Ok((at, order))
}

fn main() -> ExitCode {
    let arguments = match parse() {
        Ok(arguments) => arguments,
        Err(message) => {
            if !message.is_empty() {
                eprintln!("play: {message}");
            }
            eprintln!(
                "usage: play FILE... [--device X] [--null] [--seconds N] [--arrange S:ORDER]"
            );
            return ExitCode::from(2);
        }
    };
    let target: Box<dyn OutputTarget> = if arguments.null {
        Box::new(NullTarget::new(
            any_capabilities(48_000),
            SimClock::Realtime,
        ))
    } else {
        match DeviceTarget::find(&arguments.device) {
            Ok(target) => Box::new(target),
            Err(e) => {
                eprintln!("play: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    println!("output: {}", target.name());
    let mixer = Mixer::open(target, MixerOptions::default());
    let (input, _fader) = mixer.input(&mixer.strip("Player"), Role::Lead, 1.0);
    let options = PlayerOptions {
        position_interval: Duration::from_millis(500),
        ..PlayerOptions::default()
    };
    let (player, events) = Player::new(Box::new(input), options);
    let files = arguments.files.clone();
    if player.load(arguments.files).is_err() || player.play(0).is_err() {
        eprintln!("play: the engine stopped");
        return ExitCode::FAILURE;
    }
    let deadline = arguments
        .seconds
        .map(|s| Instant::now() + Duration::from_secs_f64(s.max(0.0)));
    let started = Instant::now();
    let mut arrange = arguments.arrange;
    let mut failed = false;
    loop {
        if let Some((_, order)) = arrange.take_if(|(at, _)| started.elapsed().as_secs_f64() >= *at)
        {
            let numbers: Vec<String> = order.iter().map(|i| (i + 1).to_string()).collect();
            println!("arranging: {}", numbers.join(","));
            let paths = order.iter().map(|&i| files[i].clone()).collect();
            if player.arrange(paths).is_err() {
                eprintln!("play: the engine stopped");
                return ExitCode::FAILURE;
            }
        }
        let wait = deadline.map_or(Duration::from_millis(200), |d| {
            d.saturating_duration_since(Instant::now())
                .min(Duration::from_millis(200))
        });
        if deadline.is_some_and(|d| Instant::now() >= d) {
            println!("stopping after {} s", arguments.seconds.unwrap_or(0.0));
            break;
        }
        let Ok(event) = events.recv_timeout(wait) else {
            continue;
        };
        match event {
            Event::QueueChanged { queue, current } => {
                let name = |p: &PathBuf| {
                    p.file_name()
                        .map_or(String::new(), |n| n.to_string_lossy().into())
                };
                let names: Vec<String> = queue.iter().map(name).collect();
                let heard = current.map_or("none".into(), |i| (i + 1).to_string());
                println!(
                    "queue: {} tracks [{}], heard: {heard}",
                    queue.len(),
                    names.join(", ")
                );
            }
            Event::State(state) => println!("state: {state:?}"),
            Event::TrackStarted(start) => {
                let info = &start.info;
                let title = info.tags.title.as_deref().unwrap_or("(no title)");
                let artist = info.tags.artist.as_deref().unwrap_or("(no artist)");
                println!("track {}: {title} / {artist}", start.index + 1);
                println!("  file: {}", info.path.display());
                println!(
                    "  {} Hz, {} ch, {} bit, {:.2} s, cover: {}",
                    info.rate,
                    info.channels,
                    info.bits,
                    info.duration().map_or(0.0, |d| d.as_secs_f64()),
                    info.cover.as_ref().map_or("none".into(), |c| format!(
                        "{} bytes {}",
                        c.data.len(),
                        c.mime
                    )),
                );
                let route = &start.route;
                println!("  route: {}", route.describe());
                println!(
                    "  output: {} on {} ({})",
                    start.output.format, start.device, start.output.backend,
                );
            }
            Event::Position(p) => println!("  {:7.2} s  (frame {})", p.seconds, p.frame),
            Event::Seeked { seconds, .. } => println!("  seeked to {seconds:.2} s"),
            Event::Scrubbing { seconds, .. } => println!("  scrubbing from {seconds:.2} s"),
            Event::Scrubbed { seconds, .. } => println!("  scrubbed to {seconds:.2} s"),
            Event::Clipped { samples, .. } => println!("  resampler clipped {samples} samples"),
            Event::TrackEnded { index, finished } => println!(
                "track {} {}",
                index + 1,
                if finished { "ended" } else { "left" }
            ),
            Event::Error {
                index,
                error,
                skipped,
            } => {
                let which = index.map_or(String::new(), |i| format!("track {}: ", i + 1));
                println!(
                    "error: {which}{error}{}",
                    if skipped { " (skipped)" } else { "" }
                );
                failed |= !skipped;
            }
            Event::Notice { message, .. } => println!("  note: {message}"),
            Event::PartsStopped { reason, .. } => println!("  stem parts stopped: {reason}"),
            Event::Transition(state) => println!("  transition: {state:?}"),
            Event::Jumped { seconds, .. } => println!("  jumped to {seconds:.2} s"),
            Event::Key { semitones } => println!("  key: {semitones:+}"),
            Event::Held { index } => {
                println!("holding before track {index}");
                break;
            }
            Event::QueueEnded => {
                println!("queue ended");
                break;
            }
        }
    }
    drop(player);
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
