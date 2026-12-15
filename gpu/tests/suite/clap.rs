//! CLAP2-S against its authors' implementation (OpenCLIP 4.2, PyTorch on
//! the processor in f32): the embeddings of two generated clips (10 s and
//! 4 s of tones, `clip`) and three captions' tokens and embeddings, kept in
//! `fixtures/clap2.txt`. The checkpoint is setup's (`JODEL_CLAP_MODEL`,
//! else the player's data folder's); skipped with a note where it or a
//! usable GPU is not there (`jodel_testkit::needs`: no GPU fails `make
//! test`). The tokenizer is checked where `JODEL_CLAP_TOKENIZER` names the
//! model's `tokenizer.json` (only the table's maker reads it: setup does not
//! get it).

use std::f64::consts::TAU;

use jodel_gpu::clap::{self, GpuClap};
use jodel_tensors::SafeTensors;
use jodel_testkit::needs;

/// The reference's outputs, line by line.
const REFERENCE: &str = include_str!("../fixtures/clap2.txt");

/// The values after `key ` on the reference's lines that start so, in
/// order.
fn lines<'a>(key: &'a str) -> impl Iterator<Item = &'a str> + 'a {
    REFERENCE
        .lines()
        .filter_map(move |l| l.strip_prefix(key)?.strip_prefix(' '))
}

fn numbers(line: &str) -> Vec<f32> {
    line.split(' ').map(|v| v.parse().unwrap()).collect()
}

/// The generated clip of `seconds` (32 kHz): three tones, one gliding up,
/// one trembling, as the reference made it.
fn clip(seconds: f64) -> Vec<f32> {
    let n = (seconds * 32_000.0) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / 32_000.0;
            let v = 0.3 * (TAU * 220.0 * t).sin()
                + 0.2 * (TAU * (440.0 + 200.0 * t) * t).sin()
                + 0.1 * (TAU * 3000.0 * t).sin() * (0.5 + 0.5 * (TAU * 2.0 * t).sin());
            v as f32
        })
        .collect()
}

fn checkpoint() -> Option<SafeTensors> {
    let file = needs::model("JODEL_CLAP_MODEL", clap::FILE)?;
    Some(SafeTensors::open(&file).unwrap())
}

#[test]
fn the_patches_are_the_references() {
    let audio: Vec<&str> = lines("audio").collect();
    let first: Vec<&str> = lines("patches0").collect();
    for (a, f) in audio.iter().zip(&first) {
        let (seconds, count) = a.split_once(' ').unwrap();
        let p = clap::patches(&clip(seconds.parse().unwrap()));
        assert_eq!(p.count(), count.parse::<usize>().unwrap());
        for (ours, theirs) in p.values.iter().zip(numbers(f)) {
            assert!((ours - theirs).abs() < 1e-3, "{ours} {theirs}");
        }
    }
}

#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn the_audio_embeddings_are_the_references() {
    let Some(t) = checkpoint() else {
        return;
    };
    let precision = jodel_gpu::vision::check::precision();
    let model = match GpuClap::new(&t, precision) {
        Ok(m) => m,
        Err(e) => {
            needs::no_gpu(e);
            return;
        }
    };
    let clips: Vec<clap::Patches> = lines("audio")
        .map(|a| clap::patches(&clip(a.split_once(' ').unwrap().0.parse().unwrap())))
        .collect();
    let ours = model.embed(&clips).unwrap();
    let theirs = REFERENCE
        .lines()
        .zip(REFERENCE.lines().skip(2))
        .filter(|(a, _)| a.starts_with("audio "))
        .map(|(_, e)| numbers(e.strip_prefix("embedding ").unwrap()));
    for (o, t) in ours.iter().zip(theirs) {
        let cos = clap::cosine(o, &t);
        eprintln!("{precision:?}: cosine {cos:.9}");
        // Measured 0.999 999 996 and 1.000 000 000 in f32, 0.999 999 98
        // on tensor cores (f16 weights), 2026-12-09.
        assert!(cos > 0.999_99, "{precision:?}: {cos}");
    }
}

#[cfg(feature = "dev-tools")]
#[test]
#[ignore = "requires JODEL_CLAP_TOKENIZER (table maker only)"]
fn the_tokens_are_the_references() {
    let Some(file) = std::env::var_os("JODEL_CLAP_TOKENIZER") else {
        needs::missing(
            "JODEL_CLAP_TOKENIZER",
            "set JODEL_CLAP_TOKENIZER to tokenizer.json",
        );
        return;
    };
    let tokenizer = clap::Tokenizer::open(file.as_ref()).unwrap();
    for (text, tokens) in lines("text").zip(lines("tokens")) {
        let theirs: Vec<u32> = tokens.split(' ').map(|v| v.parse().unwrap()).collect();
        assert_eq!(tokenizer.tokens(text), theirs, "{text}");
    }
}

#[cfg(feature = "dev-tools")]
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn the_text_embeddings_are_the_references() {
    let Some(t) = checkpoint() else {
        return;
    };
    let tower = clap::TextTower::new(&t).unwrap();
    let tokens: Vec<Vec<u32>> = lines("tokens")
        .map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect())
        .collect();
    let ours = tower.embed(&tokens).unwrap();
    let theirs = REFERENCE
        .lines()
        .zip(REFERENCE.lines().skip(2))
        .filter(|(a, _)| a.starts_with("text "))
        .map(|(_, e)| numbers(e.strip_prefix("embedding ").unwrap()));
    for (o, t) in ours.iter().zip(theirs) {
        let cos = clap::cosine(o, &t);
        eprintln!("text: cosine {cos:.9}");
        // Measured 1.000 000 000 for each (2026-12-09).
        assert!(cos > 0.999_999, "{cos}");
    }
}
