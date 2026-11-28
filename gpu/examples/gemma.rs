//! Gemma 4 E4B-it on the GPU ([`jodel_gpu::Gemma`]), from Unsloth's GGUF
//! (`gemma-4-E4B-it-Q4_K_M.gguf`): writes greedily after a prompt (one
//! user turn, the chat template's) and says how long it took and what it
//! held.
//!
//! ```text
//! cargo run --release -p jodel-gpu --example gemma -- run MODEL.gguf PROMPT.txt OUT.txt [MAX_TOKENS]
//! cargo run --release -p jodel-gpu --example gemma -- logits MODEL.gguf PROMPT.txt OUT.f32
//! cargo run --release -p jodel-gpu --example gemma -- look MODEL.gguf MMPROJ.gguf PICTURE.png PROMPT.txt OUT.txt [MAX_TOKENS]
//! ```
//!
//! `run` writes the text to `OUT.txt`, the prompt's and the answer's token
//! ids to `OUT.txt.ids` (a line each), and prints the load time, the
//! prompt's and the answer's tokens a second and the GPU memory held;
//! with `JODEL_GEMMA_PROFILE` set it writes again, profiled
//! ([`jodel_gpu::profile`]), and prints the kernels' GPU time. `logits`
//! writes the logits after the prompt (f32s). `look` writes after a prompt
//! with a picture before its words (the vision tower's soft tokens, from
//! the projector file `MMPROJ.gguf`), and says how long the tower took.
//! `JODEL_GEMMA_PRECISION=full` runs it in f32 throughout
//! (`Precision::Full`), else fast.

use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::{profile, Gemma, GemmaVision, Precision};
use jodel_tensors::gguf::Gguf;

fn write(path: &str, bytes: &[u8]) {
    durable::write_atomic(Path::new(path), bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
}

/// How it reckons: `JODEL_GEMMA_PRECISION=full` for f32 throughout, else
/// fast.
fn precision() -> Precision {
    match std::env::var("JODEL_GEMMA_PRECISION").as_deref() {
        Ok("full") => Precision::Full,
        _ => Precision::Fast,
    }
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

fn open(model: &str) -> Gemma {
    let started = Instant::now();
    let gemma = Gemma::open(Path::new(model), precision()).unwrap();
    println!(
        "loaded on {} in {:.2} s ({:?})",
        gemma.gpu_name(),
        started.elapsed().as_secs_f64(),
        gemma.precision()
    );
    gemma
}

fn prompt(gemma: &Gemma, file: &str) -> Vec<u32> {
    let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
    gemma.tokens().chat(&text)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("logits") => {
            let gemma = open(&args[1]);
            let ids = prompt(&gemma, &args[2]);
            gemma.reserve(ids.len() + 1).unwrap();
            let logits = gemma.logits(&ids).unwrap();
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            write(&args[3], &bytes);
            println!("{} prompt tokens, {} logits", ids.len(), logits.len());
        }
        Some("run") => {
            let most: usize = args.get(4).map_or(2500, |n| n.parse().unwrap());
            let gemma = open(&args[1]);
            let ids = prompt(&gemma, &args[2]);
            let context = ids.len() + most;
            let planned = Gemma::planned(Path::new(&args[1]), context).unwrap();
            gemma.reserve(context).unwrap();
            let held = gemma.held();
            println!(
                "a context of {context}: weights {:.0} MB, context {:.0} MB (planned {:.0} MB)",
                mb(held.resident),
                mb(held.working),
                mb(planned.working)
            );
            let mut written = 0;
            let answer = gemma
                .generate_text(&ids, most, |piece| {
                    written += piece.len();
                    eprint!("\r{written} bytes");
                })
                .unwrap();
            eprintln!();
            let out = answer.generated;
            assert_eq!(
                answer.text,
                gemma.tokens().decode(&out.tokens),
                "streamed whole"
            );
            let prompt_rate = out.prompt_tokens as f64 / out.prompt_time.as_secs_f64();
            let step_rate = out.tokens.len() as f64 / out.step_time.as_secs_f64();
            println!(
                "prompt: {} tokens in {:.3} s ({prompt_rate:.0} tokens a second)",
                out.prompt_tokens,
                out.prompt_time.as_secs_f64()
            );
            println!(
                "answer: {} tokens in {:.2} s ({step_rate:.1} tokens a second; {} steps; {})",
                out.tokens.len(),
                out.step_time.as_secs_f64(),
                out.steps,
                if out.stopped {
                    "stopped"
                } else {
                    "at the limit"
                }
            );
            println!("GPU memory held: {:.0} MB", mb(gemma.held().total()));
            write(&args[3], answer.text.as_bytes());
            let lines: Vec<String> = ids
                .iter()
                .chain(&out.tokens)
                .map(|t| t.to_string())
                .collect();
            write(&format!("{}.ids", args[3]), lines.join("\n").as_bytes());
            if std::env::var_os("JODEL_GEMMA_PROFILE").is_some() {
                profile::start(profile::Detail::Kernels);
                let again = gemma
                    .generate(&ids, most, |_| ControlFlow::Continue(()))
                    .unwrap();
                let p = profile::take();
                assert_eq!(again.tokens, out.tokens, "the same answer profiled");
                println!(
                    "profiled: GPU {:.2} s in {} dispatches",
                    p.kernels.iter().map(|k| k.gpu.as_secs_f64()).sum::<f64>(),
                    p.kernels.iter().map(|k| k.calls).sum::<u64>()
                );
                for k in p.kernels.iter().take(14) {
                    println!(
                        "  {:10} {:8} calls  {:8.3} s  (typical {:.3} s)",
                        k.kernel,
                        k.calls,
                        k.gpu.as_secs_f64(),
                        k.typical.as_secs_f64()
                    );
                }
            }
        }
        Some("look") => look(&args[1..]),
        _ => eprintln!(
            "gemma run MODEL.gguf PROMPT OUT [MAX] | logits MODEL.gguf PROMPT OUT \
             | look MODEL.gguf MMPROJ.gguf PICTURE.png PROMPT OUT [MAX]"
        ),
    }
}

/// `look`: a picture's soft tokens, then the answer after them and the
/// prompt's words.
fn look(args: &[String]) {
    let most: usize = args.get(5).map_or(1000, |n| n.parse().unwrap());
    let started = Instant::now();
    let tower = GemmaVision::new(&Gguf::open(Path::new(&args[1])).unwrap()).unwrap();
    println!(
        "vision tower set up in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let picture = image::open(&args[2]).unwrap().to_rgb8();
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    let picture = Rgb::new(w, h, picture.into_raw());
    let started = Instant::now();
    let soft = tower.look(&picture).unwrap();
    println!(
        "{} soft tokens in {:.1} ms",
        soft.tokens(),
        started.elapsed().as_secs_f64() * 1000.0
    );
    drop(tower);
    let gemma = open(&args[0]);
    let text = std::fs::read_to_string(&args[3]).unwrap();
    let (ids, at) = gemma.tokens().chat_seeing(&text, soft.tokens()).unwrap();
    gemma.reserve(ids.len() + most).unwrap();
    let out = gemma
        .look((&ids, at), &soft, most, |_| ControlFlow::Continue(()))
        .unwrap();
    println!(
        "prompt: {} tokens in {:.3} s; answer: {} tokens in {:.2} s",
        out.prompt_tokens,
        out.prompt_time.as_secs_f64(),
        out.tokens.len(),
        out.step_time.as_secs_f64()
    );
    let answer = gemma.tokens().decode(&out.tokens);
    println!("{answer}");
    write(&args[4], answer.as_bytes());
}
