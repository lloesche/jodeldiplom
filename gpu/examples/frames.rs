//! A window's frames on the GPU while the story's models work: a thread
//! stands for the window, a frame at its rate on a device of its own (a
//! pass over a 2560 × 1440 picture, as a window's frame), timed from its
//! submission until the GPU has done it; meanwhile background work (as the
//! player's story makes it: [`jodel_gpu::pace::background`]) paints a
//! picture with klein, then writes with Gemma, each model's weights put up
//! first (some 13 GB in all), then puts up the scenes' depth and cut-out
//! networks. It prints each model's load's time, and for each part (each
//! model's load on its own) the frames' latencies (median, 95th and 99th
//! percentile, the longest), and the work's own speed (the picture's
//! seconds, Gemma's prompt of some 3,000 tokens and its tokens a second).
//!
//! ```text
//! cargo run --release -p jodel-gpu --example frames -- MODELS [--told] [--moving | --game [--hz N]] [--klein | --tokens N]
//! ```
//!
//! `MODELS` is the player's models folder (its `story/`: klein's
//! transformer, its house style (merged as it loads, as the player loads
//! it), autoencoder and text encoder, and Gemma's GGUF; the depth
//! and cut-out checkpoints beside it).
//! The window draws as the player's would, and tells the pace of each
//! frame as the player's window tells it of its ticks
//! ([`jodel_gpu::pace::tick`]):
//! - with neither `--moving` nor `--game`, 60 frames a second, nothing
//!   moving: background work runs flat out;
//! - `--moving`: something moves outside the game (the Shader tab's
//!   picture, a glide), 30 frames a second, the window's cap while
//!   background work runs (`gui::paint::cap`);
//! - `--game`: the game (Karaoke mode, the Transition tab while music
//!   plays), at the display's refresh (`--hz`, 120 by default: the M4
//!   Max's), a dropped frame hurting there;
//! - `--told`: each frame says whether it missed its refresh. It tests how
//!   background work answers missed frames, not how the window finds
//!   them: the stand-in has no surface to get its frames from and no
//!   ticks, so its missed frame is one the GPU took longer than its slot
//!   to do (it was not there for its refresh), where the player times the
//!   gaps between its ticks (`gui::paint`'s `Lateness`).
//!
//! `--klein` stops after klein's pictures (no Gemma, depth or cut-out).
//!
//! Each part's lines say how many frames missed their refresh (the most in
//! a row, and the five longest frames) and in how many background work was
//! giving way, and how background work went then
//! ([`jodel_gpu::pace::report`]): its submissions, their GPU time and the
//! longest, its share of the part's time on the GPU, its rests, the
//! misses while it ran (those behind one submission far longer than its
//! piece apart), the times the window was starved, and its share and
//! piece at the part's end. The player's own trace (its frames' line)
//! tells the same.
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use jodel_gpu::image::{Drawer, TextEncoder};
use jodel_gpu::{Gemma, GpuDepth, GpuMatte, Precision};
use jodel_tensors::SafeTensors;

/// The picture a frame writes: 2560 × 1440.
const PIXELS: u32 = 2560 * 1440;

/// The parts frames are told apart by: the rest (the start, the prompt's
/// encoding), klein's picture, Gemma's prompt, Gemma's steps, each model's
/// load (its weights going up, its first plan's or context's room made:
/// klein's text encoder and drawer, some 8 GB; Gemma, some 5 GB; the
/// scenes' depth and cut-out), and each model's first use after its load
/// (klein's first picture and Gemma's first words, which set the plans up
/// and are the first work on the weights put up).
const PARTS: [&str; 11] = [
    "the rest",
    "klein",
    "gemma's prompt",
    "gemma's steps",
    "text encoder loading",
    "drawer loading",
    "gemma loading",
    "depth loading",
    "cut-out loading",
    "klein's first picture",
    "gemma's first words",
];

/// The window's stand-in: its own device, a pass a frame.
struct Window {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
}

impl Window {
    fn new() -> Window {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("a GPU");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("a device");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("frames"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> picture: array<u32>;
                 @compute @workgroup_size(256)
                 fn frame(@builtin(global_invocation_id) id: vec3<u32>) {
                     let i = id.x + id.y * 65535u * 256u;
                     if (i < arrayLength(&picture)) {
                         let x = f32(i % 2560u) / 2560.0;
                         let y = f32(i / 2560u) / 1440.0;
                         let c = vec3<f32>(x, y, fract(x * y * 7.0));
                         picture[i] = pack4x8unorm(vec4<f32>(c, 1.0));
                     }
                 }"
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("frames"),
            layout: None,
            module: &module,
            entry_point: Some("frame"),
            compilation_options: Default::default(),
            cache: None,
        });
        let picture = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frames"),
            size: u64::from(PIXELS) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frames"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: picture.as_entire_binding(),
            }],
        });
        Window {
            device,
            queue,
            pipeline,
            group,
        }
    }

    /// A frame, from its submission until the GPU has done it.
    fn frame(&self) -> Duration {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(PIXELS.div_ceil(256), 1, 1);
        }
        let started = Instant::now();
        let index = self.queue.submit([encoder.finish()]);
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .expect("a frame");
        started.elapsed()
    }
}

/// How the window draws and tells the pace of its frames: its interval
/// (the frame it misses its refresh past), whether it tells the pace of
/// each miss, whether something on it moves, and whether a dropped frame
/// hurts there.
#[derive(Clone, Copy)]
struct Mode {
    every: Duration,
    told: bool,
    moving: bool,
    strict: bool,
}

impl Mode {
    /// The mode the arguments ask for (see the module's doc).
    fn of(args: &[String]) -> Mode {
        let has = |a: &str| args.iter().any(|x| x == a);
        let hz: f64 = args
            .iter()
            .position(|a| a == "--hz")
            .map_or(120.0, |i| args[i + 1].parse().expect("a refresh rate"));
        let (every, moving, strict) = if has("--game") {
            (Duration::from_secs_f64(1.0 / hz), true, true)
        } else if has("--moving") {
            (Duration::from_secs_f64(1.0 / 30.0), true, false)
        } else {
            (Duration::from_secs_f64(1.0 / 60.0), false, false)
        };
        Mode {
            every,
            told: has("--told"),
            moving,
            strict,
        }
    }

    /// What it is, for the first line.
    fn name(&self) -> String {
        let what = match (self.moving, self.strict) {
            (true, true) => "the game",
            (true, false) => "moving",
            _ => "nothing moving",
        };
        let told = if self.told {
            ", missed frames told"
        } else {
            ""
        };
        format!(
            "{what}, {:.0} frames a second{told}",
            1.0 / self.every.as_secs_f64()
        )
    }
}

/// A part as the window saw it: its frames' latencies (and whether
/// background work was giving way then: [`jodel_gpu::pace::giving_way`]),
/// how long it lasted, and how background work went in it.
#[derive(Default)]
struct Part {
    frames: Vec<(Duration, bool)>,
    wall: Duration,
    pace: Option<jodel_gpu::pace::Report>,
}

/// Each part as the window saw it.
type Parts = Arc<Mutex<[Part; PARTS.len()]>>;

/// `report` added to what `part` has (the share and the piece the later's).
fn add(part: &mut Part, report: jodel_gpu::pace::Report, wall: Duration) {
    part.wall += wall;
    part.pace = Some(match part.pace.take() {
        None => report,
        Some(p) => jodel_gpu::pace::Report {
            late: p.late + report.late,
            starved: p.starved + report.starved,
            rests: p.rests + report.rests,
            rested: p.rested + report.rested,
            waited: p.waited + report.waited,
            overlong: p.overlong + report.overlong,
            submissions: p.submissions + report.submissions,
            busy: p.busy + report.busy,
            longest: p.longest.max(report.longest),
            ..report
        },
    });
}

/// The window's thread: a frame at `mode`'s interval until `stop`, each
/// one's latency kept under the part `part` says, the pace told of each
/// as `mode` says, and how background work went in each part (the pace's
/// report taken as the part changes).
fn window(
    mode: Mode,
    part: Arc<AtomicU8>,
    stop: Arc<AtomicBool>,
) -> (std::thread::JoinHandle<()>, Parts) {
    let parts: Parts = Arc::default();
    let kept = Arc::clone(&parts);
    let thread = std::thread::spawn(move || {
        let window = Window::new();
        let mut next = Instant::now();
        let mut last = next;
        let _ = jodel_gpu::pace::report();
        let (mut was, mut began) = (0usize, Instant::now());
        loop {
            let at = usize::from(part.load(Ordering::Acquire));
            let stopping = stop.load(Ordering::Acquire);
            if at != was || stopping {
                let now = Instant::now();
                add(
                    &mut kept.lock().unwrap()[was],
                    jodel_gpu::pace::report(),
                    now - began,
                );
                (was, began) = (at, now);
            }
            if stopping {
                break;
            }
            let giving = jodel_gpu::pace::giving_way();
            let took = window.frame();
            let now = Instant::now();
            if mode.told || mode.moving {
                jodel_gpu::pace::tick(jodel_gpu::pace::Tick {
                    missed: mode.told && took > mode.every,
                    since: now - last,
                    moving: mode.moving,
                    strict: mode.strict,
                });
            }
            last = now;
            kept.lock().unwrap()[at].frames.push((took, giving));
            next += mode.every;
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else {
                next = now;
            }
        }
    });
    (thread, parts)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// A part's lines: its frames (a frame the GPU took longer than `every`
/// missed its refresh), and how background work went.
fn summary(part: &Part, every: Duration) -> String {
    if part.frames.is_empty() {
        return "no frames".into();
    }
    let giving = part.frames.iter().filter(|f| f.1).count();
    let mut frames: Vec<Duration> = part.frames.iter().map(|f| f.0).collect();
    frames.sort();
    let at = |q: f64| frames[((frames.len() - 1) as f64 * q).round() as usize];
    let late = frames.iter().filter(|&&d| d > every).count();
    // The most missed in a row, in the order they came, and the longest.
    let in_a_row = (part.frames.iter())
        .scan(0usize, |run, f| {
            *run = if f.0 > every { *run + 1 } else { 0 };
            Some(*run)
        })
        .max()
        .unwrap_or(0);
    let longest: Vec<String> = (frames.iter().rev().take(5))
        .map(|&d| format!("{:.1}", ms(d)))
        .collect();
    let mut line = format!(
        "{} frames: latency median {:.2} ms, 95 % {:.2} ms, 99 % {:.2} ms, longest {:.2} ms; \
         {} missed ({} in a row at most; the longest {} ms); background work giving way in {}",
        frames.len(),
        ms(at(0.5)),
        ms(at(0.95)),
        ms(at(0.99)),
        ms(frames[frames.len() - 1]),
        late,
        in_a_row,
        longest.join(", "),
        giving
    );
    if let Some(p) = part.pace.filter(|p| p.submissions > 0) {
        let wall = part.wall.as_secs_f64().max(1e-9);
        line += &format!(
            "\n    in {:.2} s: {} background submissions, {:.2} ms each on the GPU, the \
             longest {:.1} ms; on the GPU {:.0} % of the time; {} rests ({:.0} ms), {:.0} ms \
             behind the stems playing; {} missed while it ran ({} behind one far longer \
             than its piece), {} starved; share {:.0} %, piece {:.2} ms at the end",
            wall,
            p.submissions,
            ms(p.busy) / p.submissions as f64,
            ms(p.longest),
            100.0 * p.busy.as_secs_f64() / wall,
            p.rests,
            ms(p.rested),
            ms(p.waited),
            p.late,
            p.overlong,
            p.starved,
            p.duty * 100.0,
            ms(p.piece),
        );
    }
    line
}
/// `load` run, its time told in `lines` as `what`'s load.
fn timed<T>(lines: &mut Vec<String>, what: &str, load: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let made = load();
    lines.push(format!(
        "{what}: loaded in {:.2} s",
        started.elapsed().as_secs_f64()
    ));
    made
}

/// The rest after klein: Gemma writes after a long prompt (`tokens` of
/// its steps), then the scenes' depth and cut-out networks go up and are
/// let go; each part told through `part`, each time in `lines`.
fn the_rest(
    (root, models): (&Path, &Path),
    tokens: usize,
    part: &AtomicU8,
    lines: &mut Vec<String>,
) {
    part.store(6, Ordering::Release);
    let gemma = timed(lines, "gemma", || {
        Gemma::open(&models.join("gemma-4-E4B-it-Q4_K_M.gguf"), Precision::Fast).unwrap()
    });
    // A long prompt, as the story's are (its attention the longest
    // dispatches): some 3,000 tokens.
    let verse = "The keeper climbs the winding stair at dusk, the lamp is lit, the \
                 gulls go quiet, and far below the waves keep time against the rocks \
                 while ships pass by in the dark and nobody hears him sing. ";
    let prompt = gemma.tokens().chat(&format!(
        "Here is a song's text. Tell its story in about three hundred words.\n\n{}",
        verse.repeat(64)
    ));
    gemma.reserve(prompt.len() + tokens + 64).unwrap();
    part.store(10, Ordering::Release);
    gemma
        .generate(&prompt, 16, |_| std::ops::ControlFlow::Continue(()))
        .unwrap();
    part.store(2, Ordering::Release);
    // The steps from the first tokens read on.
    let made = gemma
        .generate(&prompt, tokens, |_| {
            part.store(3, Ordering::Release);
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    part.store(0, Ordering::Release);
    lines.push(format!(
        "gemma: a prompt of {} tokens in {:.3} s, then {} tokens at {:.1} a second",
        made.prompt_tokens,
        made.prompt_time.as_secs_f64(),
        made.tokens.len(),
        made.tokens.len() as f64 / made.step_time.as_secs_f64().max(1e-9)
    ));
    // The scenes' depth and cut-out: their weights up, then let go.
    let open = |name: &str| SafeTensors::open(&root.join(name)).unwrap();
    part.store(7, Ordering::Release);
    drop(timed(lines, "depth", || {
        GpuDepth::new(&open("da3-small.safetensors")).unwrap()
    }));
    part.store(8, Ordering::Release);
    drop(timed(lines, "cut-out", || {
        GpuMatte::new(&open("ben2-base.safetensors")).unwrap()
    }));
    part.store(0, Ordering::Release);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = Path::new(&args[0]);
    let models = root.join("story");
    let mode = Mode::of(&args);
    let tokens: usize = args
        .iter()
        .position(|a| a == "--tokens")
        .map_or(300, |i| args[i + 1].parse().expect("a number of tokens"));
    let klein_only = args.iter().any(|a| a == "--klein");
    jodel_gpu::pace::background();
    let part = Arc::new(AtomicU8::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (thread, parts) = window(mode, Arc::clone(&part), Arc::clone(&stop));
    std::thread::sleep(Duration::from_secs(2));
    let mut lines = Vec::new();
    {
        part.store(4, Ordering::Release);
        let mut encoder = timed(&mut lines, "text encoder", || {
            TextEncoder::load(&models.join("qwen3-4b-fp8"), Precision::Fast).unwrap()
        });
        part.store(0, Ordering::Release);
        let (embeds, _) = encoder
            .encode("A lighthouse on a cliff at dusk, its lamp lit, waves below")
            .unwrap();
        drop(encoder);
        part.store(5, Ordering::Release);
        let mut drawer = timed(&mut lines, "drawer", || {
            Drawer::load(
                &models.join("flux2-klein-4b-fp8"),
                &models.join("flux2-klein-4b"),
                Some(&models.join("felt-flux2-klein-4b.safetensors")),
                Precision::Fast,
            )
            .unwrap()
        });
        // A first picture sets the plans up.
        part.store(9, Ordering::Release);
        drawer.paint(&embeds, 1, (1344, 768)).unwrap();
        part.store(1, Ordering::Release);
        let started = Instant::now();
        drawer.paint(&embeds, 1, (1344, 768)).unwrap();
        lines.push(format!(
            "klein: a picture in {:.2} s",
            started.elapsed().as_secs_f64()
        ));
        part.store(0, Ordering::Release);
    }
    if !klein_only {
        the_rest((root, &models), tokens, &part, &mut lines);
    }
    std::thread::sleep(Duration::from_secs(1));
    stop.store(true, Ordering::Release);
    thread.join().unwrap();
    let all = std::mem::take(&mut *parts.lock().unwrap());
    println!(
        "{} ({})",
        jodel_gpu::gpu_name().unwrap_or_default(),
        mode.name()
    );
    for line in lines {
        println!("{line}");
    }
    for (name, part) in PARTS.iter().zip(&all) {
        println!("{name}: {}", summary(part, mode.every));
    }
}
