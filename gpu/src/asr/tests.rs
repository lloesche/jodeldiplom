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

/// Minimal test-only CPU reference for [`PackedModel`], reading the exact
/// dequantised weights that `GpuAsr` runs on so `every_format_is_the_processors_on_a_small_random_recogniser`
/// can verify every quantisation format without shipping CPU inference in `jodel-lyrics`.
struct PackedCpu<'a> {
    d: Dims,
    tensors: HashMap<&'a str, &'a jodel_lyrics::asr::packed::Tensor>,
}

impl<'a> PackedCpu<'a> {
    fn new(packed: &'a PackedModel) -> Self {
        let tensors = packed
            .tensors
            .iter()
            .map(|(n, t)| (n.as_str(), t))
            .collect();
        Self {
            d: packed.dims,
            tensors,
        }
    }

    fn val(&self, name: &str) -> Vec<f32> {
        use jodel_lyrics::asr::packed::Tensor;
        match self.tensors[name] {
            Tensor::Values(v) => v.clone(),
            Tensor::Matrix {
                format,
                rows,
                cols,
                data,
            } => {
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..*rows {
                    format.row(data, *cols, r, &mut out[r * cols..][..*cols]);
                }
                out
            }
        }
    }

    fn linear(
        &self,
        x: &[f32],
        weight: &str,
        bias: Option<&str>,
        outs: usize,
        ins: usize,
    ) -> Vec<f32> {
        let w = self.val(weight);
        let b = bias.map(|n| self.val(n));
        let rows = x.len() / ins;
        let mut out = vec![0.0f32; rows * outs];
        for r in 0..rows {
            let xr = &x[r * ins..][..ins];
            for o in 0..outs {
                let wr = &w[o * ins..][..ins];
                let mut sum: f32 = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
                if let Some(b) = &b {
                    sum += b[o];
                }
                out[r * outs + o] = sum;
            }
        }
        out
    }

    fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
        let dim = w.len();
        for row in x.chunks_exact_mut(dim) {
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
            let var = row
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / dim as f64;
            let k = 1.0 / (var + 1e-5).sqrt();
            for (d, v) in row.iter_mut().enumerate() {
                *v = ((f64::from(*v) - mean) * k) as f32 * w[d] + b[d];
            }
        }
    }

    fn rms_norm(x: &mut [f32], w: &[f32]) {
        let dim = w.len();
        for row in x.chunks_exact_mut(dim) {
            let mean = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / dim as f64;
            let k = (1.0 / (mean + 1e-6).sqrt()) as f32;
            for (v, g) in row.iter_mut().zip(w) {
                *v = *v * k * g;
            }
        }
    }

    fn gelu(values: &mut [f32]) {
        for v in values {
            let x = *v;
            let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
            let t = 1.0 / (1.0 + 0.327_591_1 * z);
            let poly = t
                * (0.254_829_6
                    + t * (-0.284_496_74 + t * (1.421_413_8 + t * (-1.453_152 + t * 1.061_405_4))));
            let erf = (1.0 - poly * (-z * z).exp()).copysign(x);
            *v = 0.5 * x * (1.0 + erf);
        }
    }

    fn conv_layer(
        &self,
        name: &str,
        x: &[f32],
        (images, bands, steps): (usize, usize, usize),
        inputs: usize,
        outputs: usize,
    ) -> (Vec<f32>, usize, usize) {
        let (ob, os) = (bands.div_ceil(2), steps.div_ceil(2));
        let width = 9 * inputs;
        let rows = images * ob * os;
        let mut patches = vec![0.0f32; rows * width];
        for r in 0..rows {
            let (img, rest) = (r / (ob * os), r % (ob * os));
            let (b, s) = (rest / os, rest % os);
            let row = &mut patches[r * width..][..width];
            for kb in 0..3 {
                for ks in 0..3 {
                    let (ib, is) = ((2 * b + kb) as i64 - 1, (2 * s + ks) as i64 - 1);
                    if ib < 0 || is < 0 || ib >= bands as i64 || is >= steps as i64 {
                        continue;
                    }
                    let from = ((img * bands + ib as usize) * steps + is as usize) * inputs;
                    let to = (kb * 3 + ks) * inputs;
                    row[to..to + inputs].copy_from_slice(&x[from..from + inputs]);
                }
            }
        }
        let mut out = self.linear(
            &patches,
            &format!("{name}.w"),
            Some(&format!("{name}.b")),
            outputs,
            width,
        );
        Self::gelu(&mut out);
        (out, ob, os)
    }

    fn attend(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        (q_heads, kv_heads, head): (usize, usize, usize),
        keys_of: impl Fn(usize) -> std::ops::Range<usize>,
    ) -> Vec<f32> {
        let (width, kv) = (q_heads * head, kv_heads * head);
        let group = q_heads / kv_heads;
        let rows = q.len() / width;
        let scale = 1.0 / (head as f32).sqrt();
        let mut out = vec![0.0f32; q.len()];
        for t in 0..rows {
            let keys = keys_of(t);
            let mut scores = vec![0.0f32; keys.len()];
            for h in 0..q_heads {
                let g = h / group;
                let qh = &q[t * width + h * head..][..head];
                let mut best = f32::MIN;
                for (u, s) in scores.iter_mut().enumerate() {
                    let kh = &k[(keys.start + u) * kv + g * head..][..head];
                    *s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    best = best.max(*s);
                }
                let mut total = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - best).exp();
                    total += *s;
                }
                let dst = &mut out[t * width + h * head..][..head];
                for (u, &s) in scores.iter().enumerate() {
                    let vh = &v[(keys.start + u) * kv + g * head..][..head];
                    let w = s / total;
                    for (o, x) in dst.iter_mut().zip(vh) {
                        *o += w * x;
                    }
                }
            }
        }
        out
    }

    fn rotate(x: &mut [f32], (heads, width): (usize, usize), base: f64, start: usize) {
        let half = width / 2;
        let rows = x.len() / (heads * width);
        for r in 0..rows {
            let p = (start + r) as f64;
            for i in 0..half {
                let a = p / base.powf(2.0 * i as f64 / width as f64);
                let (sin, cos) = (a.sin() as f32, a.cos() as f32);
                for h in 0..heads {
                    let v = &mut x[(r * heads + h) * width..][..width];
                    let (a0, a1) = (v[i], v[i + half]);
                    v[i] = a0 * cos - a1 * sin;
                    v[i + half] = a1 * cos + a0 * sin;
                }
            }
        }
    }

    fn encode(&self, features: &[f32], frames: usize) -> Vec<f32> {
        use jodel_lyrics::asr::{
            audio_steps, piece_steps, sinusoids, BANDS, MAX_POSITIONS, PIECE, WINDOW_PIECES,
        };
        let (conv, enc) = (self.d.conv, self.d.enc_dim);
        let pieces = frames.div_ceil(PIECE);
        let width = frames.min(PIECE);
        let positions = sinusoids(MAX_POSITIONS, enc);
        let mut h = Vec::with_capacity(audio_steps(frames) * enc);
        for p in 0..pieces {
            let start = p * PIECE;
            let len = (frames - start).min(width);
            let mut x = vec![0.0f32; mel::MELS * width];
            for b in 0..mel::MELS {
                for s in 0..len {
                    x[b * width + s] = features[b * frames + start + s];
                }
            }
            let (c1, b1, s1) = self.conv_layer("conv1", &x, (1, mel::MELS, width), 1, conv);
            let (c2, b2, s2) = self.conv_layer("conv2", &c1, (1, b1, s1), conv, conv);
            let (c3, b3, s3) = self.conv_layer("conv3", &c2, (1, b2, s2), conv, conv);
            let mut flat = vec![0.0f32; s3 * b3 * conv];
            for s in 0..s3 {
                for b in 0..b3 {
                    let from = (b * s3 + s) * conv;
                    let to = (s * b3 + b) * conv;
                    flat[to..to + conv].copy_from_slice(&c3[from..from + conv]);
                }
            }
            let mut e = self.linear(&flat, "conv_out.w", None, enc, BANDS * conv);
            let keep = piece_steps((frames - start).min(PIECE));
            for s in 0..keep {
                let row = &mut e[s * enc..][..enc];
                for (v, pos) in row.iter_mut().zip(&positions[s * enc..]) {
                    *v += pos;
                }
                h.extend_from_slice(row);
            }
        }
        let steps = h.len() / enc;
        let window = piece_steps(frames.min(PIECE)) * WINDOW_PIECES;
        for l in 0..self.d.enc_layers {
            let mut x = h.clone();
            Self::layer_norm(
                &mut x,
                &self.val(&format!("enc{l}.ln.w")),
                &self.val(&format!("enc{l}.ln.b")),
            );
            let qkv = self.linear(
                &x,
                &format!("enc{l}.qkv.w"),
                Some(&format!("enc{l}.qkv.b")),
                3 * enc,
                enc,
            );
            let (mut q, mut k, mut v) = (
                Vec::with_capacity(steps * enc),
                Vec::with_capacity(steps * enc),
                Vec::with_capacity(steps * enc),
            );
            for row in qkv.chunks_exact(3 * enc) {
                q.extend_from_slice(&row[..enc]);
                k.extend_from_slice(&row[enc..2 * enc]);
                v.extend_from_slice(&row[2 * enc..]);
            }
            let attended = Self::attend(
                &q,
                &k,
                &v,
                (self.d.enc_heads, self.d.enc_heads, self.d.enc_head()),
                |t| {
                    let from = t / window * window;
                    from..(from + window).min(steps)
                },
            );
            let o = self.linear(
                &attended,
                &format!("enc{l}.o.w"),
                Some(&format!("enc{l}.o.b")),
                enc,
                enc,
            );
            for (a, b) in h.iter_mut().zip(&o) {
                *a += b;
            }
            let mut x = h.clone();
            Self::layer_norm(
                &mut x,
                &self.val(&format!("enc{l}.fln.w")),
                &self.val(&format!("enc{l}.fln.b")),
            );
            let mut up = self.linear(
                &x,
                &format!("enc{l}.up.w"),
                Some(&format!("enc{l}.up.b")),
                self.d.enc_ff,
                enc,
            );
            Self::gelu(&mut up);
            let down = self.linear(
                &up,
                &format!("enc{l}.down.w"),
                Some(&format!("enc{l}.down.b")),
                enc,
                self.d.enc_ff,
            );
            for (a, b) in h.iter_mut().zip(&down) {
                *a += b;
            }
        }
        Self::layer_norm(&mut h, &self.val("post.w"), &self.val("post.b"));
        let mut h = self.linear(&h, "proj1.w", Some("proj1.b"), enc, enc);
        Self::gelu(&mut h);
        self.linear(&h, "proj2.w", Some("proj2.b"), self.d.dim, enc)
    }

    fn embed_prompt(&self, ids: &[u32], audio: &[f32]) -> Vec<f32> {
        let embed = self.val(if self.d.tied { "head" } else { "embed" });
        let dim = self.d.dim;
        let mut out = Vec::with_capacity(ids.len() * dim);
        let mut next = 0;
        for &id in ids {
            if id == text::AUDIO_PAD && (next + 1) * dim <= audio.len() {
                out.extend_from_slice(&audio[next * dim..(next + 1) * dim]);
                next += 1;
            } else {
                out.extend_from_slice(&embed[id as usize * dim..][..dim]);
            }
        }
        out
    }

    fn decode(
        &self,
        mut x: Vec<f32>,
        keys: &mut [Vec<f32>],
        values: &mut [Vec<f32>],
        len: &mut usize,
    ) -> Vec<f32> {
        let dim = self.d.dim;
        let rows = x.len() / dim;
        let q_dim = self.d.heads * self.d.head;
        let kv_dim = self.d.kv_heads * self.d.head;
        let base = self.d.rope_base();
        let start = *len;
        for l in 0..self.d.layers {
            let mut xn = x.clone();
            Self::rms_norm(&mut xn, &self.val(&format!("dec{l}.norm")));
            let qkv = self.linear(&xn, &format!("dec{l}.qkv.w"), None, q_dim + 2 * kv_dim, dim);
            let (mut q, mut k, mut v) = (
                Vec::with_capacity(rows * q_dim),
                Vec::with_capacity(rows * kv_dim),
                Vec::with_capacity(rows * kv_dim),
            );
            for row in qkv.chunks_exact(q_dim + 2 * kv_dim) {
                q.extend_from_slice(&row[..q_dim]);
                k.extend_from_slice(&row[q_dim..q_dim + kv_dim]);
                v.extend_from_slice(&row[q_dim + kv_dim..]);
            }
            Self::rms_norm(&mut q, &self.val(&format!("dec{l}.q_norm")));
            Self::rms_norm(&mut k, &self.val(&format!("dec{l}.k_norm")));
            Self::rotate(&mut q, (self.d.heads, self.d.head), base, start);
            Self::rotate(&mut k, (self.d.kv_heads, self.d.head), base, start);
            keys[l].extend_from_slice(&k);
            values[l].extend_from_slice(&v);
            let attended = Self::attend(
                &q,
                &keys[l],
                &values[l],
                (self.d.heads, self.d.kv_heads, self.d.head),
                |r| 0..start + r + 1,
            );
            let o = self.linear(&attended, &format!("dec{l}.o.w"), None, dim, q_dim);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += b;
            }
            let mut xn = x.clone();
            Self::rms_norm(&mut xn, &self.val(&format!("dec{l}.post_norm")));
            let gu = self.linear(&xn, &format!("dec{l}.gate_up.w"), None, 2 * self.d.ff, dim);
            let mut gated = Vec::with_capacity(rows * self.d.ff);
            for row in gu.chunks_exact(2 * self.d.ff) {
                for (&g, &u) in row[..self.d.ff].iter().zip(&row[self.d.ff..]) {
                    gated.push(g / (1.0 + (-g).exp()) * u);
                }
            }
            let down = self.linear(&gated, &format!("dec{l}.down.w"), None, dim, self.d.ff);
            for (a, b) in x.iter_mut().zip(&down) {
                *a += b;
            }
        }
        *len += rows;
        let mut last = x[(rows - 1) * dim..][..dim].to_vec();
        Self::rms_norm(&mut last, &self.val("norm"));
        self.linear(&last, "head", None, self.d.vocab, dim)
    }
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
        let cpu = PackedCpu::new(&packed);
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
        let (features, frames) = mel::features(&voice, 1);
        let audio = cpu.encode(&features, frames);
        let encoder = off(&asr.audio(&voice).unwrap(), &audio);
        // The processor's first two steps, the first token its best.
        let prompt = text::prompt(audio.len() / d.dim);
        let mut keys = vec![Vec::new(); d.layers];
        let mut values = vec![Vec::new(); d.layers];
        let mut cache_len = 0;
        let first = cpu.decode(
            cpu.embed_prompt(&prompt, &audio),
            &mut keys,
            &mut values,
            &mut cache_len,
        );
        let token = jodel_lyrics::asr::argmax(&first);
        let second = cpu.decode(
            cpu.embed_prompt(&[token], &[]),
            &mut keys,
            &mut values,
            &mut cache_len,
        );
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
