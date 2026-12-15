//! The recogniser's kernels: their source through naga's validation and
//! its Metal writer (on any machine); a small recogniser of random weights
//! at every format against the processor's; and, on the model when it
//! is here (`JODEL_ASR_MODEL`, else the data folder's, skipped with a note
//! where it or a usable GPU is not), the fused step against the unfused
//! one, a step's round trips, and a piece past the room of pieces heard
//! together heard again alone.

use super::*;

#[path = "../../tests/common/mod.rs"]
mod common;

/// The kernels parse and validate, and Metal's writer takes them (as wgpu
/// would, on a Mac), at the 0.6B's sizes and the 1.7B's.
#[test]
fn the_kernels_validate_and_write_for_metal() {
    // unpack2x16float (the scales and offsets); no f16 arithmetic, no
    // subgroups.
    let entries: Vec<&str> = Kernel::ALL.iter().map(|k| k.entry()).collect();
    // The sizes of the 0.6B and the 1.7B, as their configs give them.
    let sizes = |enc: [u32; 4], dec: [u32; 2]| {
        let [e, heads, ff, layers] = enc;
        let [dim, dec_ff] = dec;
        Dims::from_words(&[
            480, e, heads, ff, layers, dim, 16, 8, 128, dec_ff, 28, 151_936, 1_000_000, 1,
        ])
        .unwrap()
    };
    for d in [
        sizes([896, 14, 3584, 18], [1024, 3072]),
        sizes([1024, 16, 4096, 24], [2048, 6144]),
    ] {
        supported(&d).unwrap();
        crate::engine::check_source(
            &source(&d),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            &entries,
        );
    }
}

/// A fused step gives the unfused step's logits but for rounding (the
/// unfused attention is the prompt's, which sums otherwise), and the same
/// next token wherever the best logit is clear of the next.
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn a_fused_step_is_the_unfused_one() {
    let Some(asr) = common::recogniser() else {
        return;
    };
    let pieces = common::pieces(3, jodel_lyrics::glimpses::GLIMPSE);
    let all: Vec<&[f32]> = pieces.iter().map(|p| &p[..]).collect();
    let features = mel::features_of(&all);
    let frames = features[0].1;
    let all: Vec<&[f32]> = features.iter().map(|f| &f.0[..]).collect();
    let mut inner = asr.lock().unwrap();
    let shape = Shape::new(&inner.d, all.len(), frames);
    let mut logits = Vec::new();
    for fused in [true, false] {
        inner.prompted(&all, &shape).unwrap();
        let mut ops = Vec::new();
        for k in 0..3 {
            let pos = shape.rows + k;
            if fused {
                inner.fused_ops(&mut ops, &shape, pos);
            } else {
                inner.unfused_ops(&mut ops, &shape, pos, 1);
            }
            inner.next_ops(&mut ops, &shape, (0, 1), pos + 1);
        }
        logits.push(
            inner
                .run(
                    &ops,
                    Some((Buf::Logits, 0, shape.pieces * shape.d.vocab)),
                    crate::pace::Phase::Steps,
                )
                .unwrap(),
        );
    }
    let scale = logits[1].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = logits[0]
        .iter()
        .zip(&logits[1])
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("logits {scale:.2} at most, {worst:e} apart at most");
    assert!(worst <= 1e-4 * scale, "{worst} of {scale}");
    let vocab = inner.d.vocab;
    for (fused, unfused) in logits[0].chunks(vocab).zip(logits[1].chunks(vocab)) {
        let best = |v: &[f32]| {
            let mut order: Vec<usize> = (0..v.len()).collect();
            order.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            (order[0], v[order[0]] - v[order[1]])
        };
        let (a, margin) = best(unfused);
        if margin > 4.0 * worst {
            assert_eq!(best(fused).0, a);
        }
    }
}

/// A step of the decoder is never split between submissions: the steps
/// cost a submission each at most, for a piece alone and for pieces heard
/// together (split, the first submission, of one dispatch, would be a
/// part of a step).
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn a_step_costs_one_round_trip_at_most() {
    let Some(asr) = common::recogniser() else {
        return;
    };
    let pieces = common::pieces(3, jodel_lyrics::glimpses::GLIMPSE);
    let all: Vec<&[f32]> = pieces.iter().map(|p| &p[..]).collect();
    for heard in [&all[..1], &all[..]] {
        let before = asr.hearing().unwrap();
        asr.tokens_of(heard).unwrap();
        let h = asr.hearing().unwrap().since(&before);
        assert!(h.steps > 0, "{h}");
        assert!(h.step_gpu.submissions <= h.steps as u64, "{h}");
    }
}

/// With little room for pieces heard together, those that have not ended
/// in it are heard again alone, and every piece gets the tokens it gets
/// alone.
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn a_piece_past_the_room_together_is_heard_again_alone() {
    let Some(asr) = common::recogniser() else {
        return;
    };
    let mut pieces = common::pieces(5, jodel_lyrics::glimpses::GLIMPSE);
    pieces.push(pieces[3][..30_000].to_vec());
    pieces.push(pieces[1][..30_000].to_vec());
    let all: Vec<&[f32]> = pieces.iter().map(|p| &p[..]).collect();
    let alone: Vec<Vec<u32>> = pieces.iter().map(|p| asr.tokens(p).unwrap()).collect();
    let longest = alone.iter().map(Vec::len).max().unwrap();
    assert!(longest >= 3, "the pieces wrote {longest} tokens at most");
    // Room for none: a read of four steps at most, then again alone.
    asr.lock().unwrap().new_at_once = 0;
    let features = mel::features_of(&all);
    let frames = features[0].1;
    let first: Vec<&[f32]> = features[..5].iter().map(|f| &f.0[..]).collect();
    let heard = {
        let mut inner = asr.lock().unwrap();
        inner.hear(&first, frames).unwrap()
    };
    assert!(
        heard.iter().any(Option::is_none),
        "every piece ended in the room: {heard:?}"
    );
    let together = asr.tokens_of(&all).unwrap();
    assert_eq!(together, alone);
}

/// A recogniser's tensors made up, as a checkpoint's (f32), for the
/// kernels' checks against the processor.
struct MadeUp(HashMap<String, (Vec<usize>, Vec<u8>)>);

static F32: jodel_tensors::DType = jodel_tensors::DType::F32;

impl jodel_tensors::Tensors for MadeUp {
    fn raw(&self, name: &str) -> Result<(&jodel_tensors::DType, &[usize], &[u8]), String> {
        let (shape, bytes) = self.0.get(name).ok_or(format!("no tensor {name}"))?;
        Ok((&F32, shape, bytes))
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (have, bytes) = self.0.get(name).ok_or(format!("no tensor {name}"))?;
        if have != shape {
            return Err(format!("{name} is {have:?}, not {shape:?}"));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }
}

/// The tensors of a recogniser of sizes `d`, random: each matrix's values
/// spread as its inputs' count asks (its outputs neither growing nor
/// fading), norms near 1, biases near 0; the head the embeddings (tied).
fn made_up(d: &Dims) -> MadeUp {
    let mut state = 0x2545_f491u32;
    let mut next = move || (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0 - 0.5;
    let mut all = HashMap::new();
    for (name, shape) in jodel_lyrics::asr::checkpoint_shapes(d) {
        let count: usize = shape.iter().product();
        let fan_in: usize = shape[1..].iter().product::<usize>().max(1);
        let values: Vec<f32> = if name.contains("lm_head") {
            continue;
        } else if shape.len() == 1
            && (name.contains("norm") || name.contains("ln"))
            && name.ends_with("weight")
        {
            (0..count).map(|_| 1.0 + 0.2 * next()).collect()
        } else if shape.len() == 1 {
            (0..count).map(|_| 0.04 * next()).collect()
        } else {
            let spread = (12.0 / fan_in as f32).sqrt();
            (0..count).map(|_| spread * next()).collect()
        };
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        if name.ends_with("embed_tokens.weight") {
            all.insert(
                "thinker.lm_head.weight".to_owned(),
                (shape.clone(), bytes.clone()),
            );
        }
        all.insert(name, (shape, bytes));
    }
    MadeUp(all)
}

/// A small recogniser of random weights (the 1.7B's kinds of sizes: heads
/// of 64 in the encoder, of 128 in the decoder, two query heads on each key
/// and value head; a feed-forward wider than workgroup memory holds, cut
/// in an odd last group), its
/// matrices at 4, 5, 6 and 8 bits and as halves: the GPU's encoder output,
/// first logits and the next step's against the processor's with its
/// weights rounded the same way.
#[test]
fn every_format_is_the_processors_on_a_small_random_recogniser() {
    let d = Dims::from_words(&[
        32, 128, 2, 256, 2, 256, 2, 1, 128, 1056, 2, 151_705, 1_000_000, 1,
    ])
    .unwrap();
    let tensors = made_up(&d);
    let vocab = text::Vocab::parse(
        r#"{"a": 0, "b": 1}"#,
        r#"{"added_tokens_decoder": {"151704": {"content": "<asr_text>", "special": true}}}"#,
    )
    .unwrap();
    let voice = common::pieces(1, 2.0).remove(0);
    // Every format alike, then the player's recipe (each matrix at the
    // bits it gives, 0 for it: 5 bits, the head 4).
    for every in [4, 5, 6, 8, 16, 0] {
        let bits = |name: &str| match every {
            0 => jodel_lyrics::asr::quant::shipped_bits(name),
            all => all,
        };
        let packed =
            PackedModel::from_tensors(&tensors, d, vocab.clone(), bits, None, |_, _| {}).unwrap();
        assert!(
            packed.tensors.iter().all(|(n, _)| n != "embed"),
            "the tied embeddings kept once"
        );
        let asr = match GpuAsr::new(&packed) {
            Ok(asr) => asr,
            Err(e) => {
                jodel_testkit::needs::no_gpu(e);
                return;
            }
        };
        let mut cpu = jodel_lyrics::asr::Qwen3Asr::load(&tensors, d, vocab.clone()).unwrap();
        cpu.round_weights(bits, 32, false);
        let bits = every;
        let off = |got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len());
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            worst / scale
        };
        let (features, frames) = cpu.features(&voice);
        let audio = cpu.encode(&features, frames);
        let encoder = off(&asr.audio(&voice).unwrap(), &audio);
        // The processor's first two steps, the first token its best.
        let prompt = text::prompt(audio.len() / d.dim);
        let mut cache = cpu.cache();
        let first = cpu.decode(cpu.embed_prompt(&prompt, &audio), &mut cache);
        let token = jodel_lyrics::asr::argmax(&first);
        let second = cpu.decode(cpu.embed_prompt(&[token], &[]), &mut cache);
        let mut inner = asr.lock().unwrap();
        let shape = Shape::new(&d, 1, frames);
        let read = Some((Buf::Logits, 0, d.vocab));
        let ids = inner.prompted(&[&features], &shape).unwrap();
        assert_eq!(
            ids[shape.rows] as u32, token,
            "{bits} bits: the first token"
        );
        let gpu_first = inner.run(&[], read, crate::pace::Phase::Steps).unwrap();
        let mut ops = Vec::new();
        inner.step_ops(&mut ops, &shape, shape.rows);
        let gpu_second = inner.run(&ops, read, crate::pace::Phase::Steps).unwrap();
        let (a, b) = (off(&gpu_first, &first), off(&gpu_second, &second));
        eprintln!(
            "{bits} bits: encoder {encoder:.1e}, first logits {a:.1e}, the next {b:.1e} apart"
        );
        assert!(
            encoder < 1e-4 && a < 1e-4 && b < 1e-4,
            "{bits} bits: {encoder} {a} {b}"
        );
    }
}
