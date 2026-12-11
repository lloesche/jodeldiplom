//! The recogniser's weights: by name, read from its checkpoint as a GPU's
//! version takes them ([`checkpoint_tensors`]), and in the CPU's model in
//! place, rounded as a quantised copy would hold them
//! ([`Qwen3Asr::round_weights`]).

use std::path::Path;

use jodel_tensors::json::Json;
use jodel_tensors::{SafeTensors, Shards, Tensors};

use super::{band_major, quant, Dims, Qwen3Asr, BANDS};
use crate::nn::{tap_major, Linear};
use jodel_tensors::kernels::transposed;

/// The checkpoint's index, where it is in several files.
const INDEX: &str = "model.safetensors.index.json";

/// The checkpoint of a recogniser of sizes `d` in the folder `dir`: its
/// `model.safetensors`, or (the 1.7B's) the files its index
/// (`model.safetensors.index.json`) names, those holding the tensors the
/// recogniser takes opened.
pub fn checkpoint(dir: &Path, d: &Dims) -> Result<Box<dyn Tensors>, String> {
    if !dir.join(INDEX).is_file() {
        return Ok(Box::new(SafeTensors::open(&dir.join("model.safetensors"))?));
    }
    let at = dir.join(INDEX);
    let text = std::fs::read_to_string(&at).map_err(|e| format!("{}: {e}", at.display()))?;
    let Some(Json::Object(map)) = Json::parse(&text).and_then(|j| j.get("weight_map").cloned())
    else {
        return Err(format!("{}: no weight map", at.display()));
    };
    let mut files: Vec<&str> = map.iter().filter_map(|(_, f)| f.as_str()).collect();
    files.sort_unstable();
    files.dedup();
    let names: Vec<String> = checkpoint_tensors(d)
        .iter()
        .flat_map(|(_, read)| read.sources())
        .collect();
    Ok(Box::new(Shards::open(dir, INDEX, &names, &files)?))
}

/// How a tensor of [`checkpoint_tensors`] is read from the checkpoint.
pub(super) enum Read {
    /// These tensors' values one after another (a norm's weights, a layer's
    /// biases stacked), each of its length.
    Values(Vec<(String, usize)>),
    /// These matrices (`[rows][columns]` as the checkpoint has them, a row
    /// an output) stacked by rows, each with its rows; and their columns.
    Rows(Vec<(String, usize)>, usize),
    /// A 3×3 convolution's weight, with its inputs and outputs: its rows
    /// tap-major ([`tap_major`]).
    Taps(String, usize, usize),
    /// The projection of the encoder's flattened steps (its rows, its
    /// convolutions' channels): its rows band-major ([`band_major`]).
    Bands(String, usize, usize),
}

/// A tensor's values, and its shape when it is a matrix (`(rows, columns)`).
pub(super) type Shaped = (Vec<f32>, Option<(usize, usize)>);

impl Read {
    /// How many values the tensor has, and its shape when it is a matrix
    /// (`(rows, columns)`), as [`Read::from`] gives it.
    pub(super) fn shape(&self) -> (usize, Option<(usize, usize)>) {
        match self {
            Read::Values(parts) => (parts.iter().map(|(_, len)| len).sum(), None),
            Read::Rows(parts, columns) => {
                let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
                (rows * columns, Some((rows, *columns)))
            }
            Read::Taps(_, inputs, outputs) => (outputs * 9 * inputs, Some((*outputs, 9 * inputs))),
            Read::Bands(_, rows, conv) => (rows * conv * BANDS, Some((*rows, conv * BANDS))),
        }
    }

    /// The checkpoint's tensors it reads.
    pub(super) fn sources(&self) -> Vec<String> {
        self.source_shapes()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }

    /// The checkpoint's tensors it reads, each with its shape there.
    fn source_shapes(&self) -> Vec<(String, Vec<usize>)> {
        match self {
            Read::Values(parts) => parts
                .iter()
                .map(|(n, len)| (n.clone(), vec![*len]))
                .collect(),
            Read::Rows(parts, cols) => parts
                .iter()
                .map(|(n, rows)| (n.clone(), vec![*rows, *cols]))
                .collect(),
            Read::Taps(n, inputs, outputs) => vec![(n.clone(), vec![*outputs, *inputs, 3, 3])],
            Read::Bands(n, rows, conv) => vec![(n.clone(), vec![*rows, conv * BANDS])],
        }
    }

    /// The tensor from `t`.
    pub(super) fn from(&self, t: &dyn Tensors) -> Result<Shaped, String> {
        Ok(match self {
            Read::Values(parts) => {
                let mut values = Vec::new();
                for (name, len) in parts {
                    values.extend(t.get(name, &[*len])?);
                }
                (values, None)
            }
            Read::Rows(parts, columns) => {
                let mut values = Vec::new();
                for (name, rows) in parts {
                    values.extend(t.get(name, &[*rows, *columns])?);
                }
                let rows = values.len() / columns;
                (values, Some((rows, *columns)))
            }
            Read::Taps(name, inputs, outputs) => {
                let raw = t.get(name, &[*outputs, *inputs, 3, 3])?;
                (
                    tap_major(&raw, *inputs, *outputs),
                    Some((*outputs, 9 * inputs)),
                )
            }
            Read::Bands(name, rows, conv) => {
                let raw = t.get(name, &[*rows, conv * BANDS])?;
                (band_major(&raw, *conv), Some((*rows, conv * BANDS)))
            }
        })
    }
}

/// The tensors of a recogniser of sizes `d` by name, in order, as a GPU's
/// version takes them, and how each is read from the checkpoint. A matrix
/// is in rows, an output each, its inputs along it (the sizes as [`Dims`]
/// names them; the 1.7B's in brackets):
///
/// - `conv1.w` `[conv][9]` (3 bands × 3 steps), `conv1.b`;
/// - `conv2.w`, `conv3.w` `[conv][9·conv]` (tap-major inputs), their `.b`;
/// - `conv_out.w` `[enc_dim][16·conv]` (band-major inputs);
/// - per encoder layer `l`: `enc{l}.ln.w`, `.b`; `enc{l}.qkv.w`
///   `[3·enc_dim][enc_dim]` (queries, keys, values), `enc{l}.qkv.b`;
///   `enc{l}.o.w`, `.b`; `enc{l}.fln.w`, `.b`; `enc{l}.up.w`
///   `[enc_ff][enc_dim]`, `.b`; `enc{l}.down.w`, `.b`;
/// - `post.w`, `post.b`; `proj1.w`, `.b`; `proj2.w` `[dim][enc_dim]`, `.b`;
/// - `embed` (unless the head is tied to it) and `head` `[vocab][dim]`;
/// - per decoder layer `l`: `dec{l}.norm`; `dec{l}.qkv.w` `[qkv][dim]`
///   (queries, keys, values: [`Dims::qkv`]); `dec{l}.o.w`
///   `[dim][heads·head]`; `dec{l}.q_norm`, `dec{l}.k_norm` (head);
///   `dec{l}.post_norm`; `dec{l}.gate_up.w` `[2·ff][dim]` (gates, then
///   ups); `dec{l}.down.w`;
/// - `norm`.
pub(super) fn checkpoint_tensors(d: &Dims) -> Vec<(String, Read)> {
    let mut t = Table(Vec::new(), d.enc_dim);
    let a = "thinker.audio_tower";
    let (conv, enc) = (d.conv, d.enc_dim);
    for (name, from, inputs) in [
        ("conv1", "conv2d1", 1),
        ("conv2", "conv2d2", conv),
        ("conv3", "conv2d3", conv),
    ] {
        let from = format!("{a}.{from}");
        t.push(
            format!("{name}.w"),
            Read::Taps(format!("{from}.weight"), inputs, conv),
        );
        t.values(format!("{name}.b"), format!("{from}.bias"), conv);
    }
    t.push(
        "conv_out.w".into(),
        Read::Bands(format!("{a}.conv_out.weight"), enc, conv),
    );
    for l in 0..d.enc_layers {
        let n = format!("{a}.layers.{l}");
        let part = |p: &str, outputs| (format!("{n}.{p}"), outputs);
        let (q, k, v) = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj");
        let qkv = [part(q, enc), part(k, enc), part(v, enc)];
        t.norm(&format!("enc{l}.ln"), &format!("{n}.self_attn_layer_norm"));
        t.linear(&format!("enc{l}.qkv"), &qkv, enc, true);
        t.linear(
            &format!("enc{l}.o"),
            &[part("self_attn.out_proj", enc)],
            enc,
            true,
        );
        t.norm(&format!("enc{l}.fln"), &format!("{n}.final_layer_norm"));
        t.linear(&format!("enc{l}.up"), &[part("fc1", d.enc_ff)], enc, true);
        t.linear(&format!("enc{l}.down"), &[part("fc2", enc)], d.enc_ff, true);
    }
    t.norm("post", &format!("{a}.ln_post"));
    t.linear("proj1", &[(format!("{a}.proj1"), enc)], enc, true);
    t.linear("proj2", &[(format!("{a}.proj2"), d.dim)], enc, true);
    let m = "thinker.model";
    let dim = d.dim;
    let table = |name: String| Read::Rows(vec![(name, d.vocab)], dim);
    // Tied, one table: the head, read from the embeddings (the checkpoints
    // keep both, the same values).
    if !d.tied {
        t.push("embed".into(), table(format!("{m}.embed_tokens.weight")));
    }
    let head = if d.tied {
        format!("{m}.embed_tokens.weight")
    } else {
        "thinker.lm_head.weight".into()
    };
    t.push("head".into(), table(head));
    for l in 0..d.layers {
        let n = format!("{m}.layers.{l}");
        let part = |p: &str, outputs| (format!("{n}.{p}"), outputs);
        let weight = |p: &str| format!("{n}.{p}.weight");
        let (q, k, v) = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj");
        let qkv = [
            part(q, d.heads * d.head),
            part(k, d.kv_heads * d.head),
            part(v, d.kv_heads * d.head),
        ];
        let gate_up = [part("mlp.gate_proj", d.ff), part("mlp.up_proj", d.ff)];
        t.values(format!("dec{l}.norm"), weight("input_layernorm"), dim);
        t.linear(&format!("dec{l}.qkv"), &qkv, dim, false);
        t.linear(
            &format!("dec{l}.o"),
            &[part("self_attn.o_proj", dim)],
            d.heads * d.head,
            false,
        );
        t.values(format!("dec{l}.q_norm"), weight("self_attn.q_norm"), d.head);
        t.values(format!("dec{l}.k_norm"), weight("self_attn.k_norm"), d.head);
        t.values(
            format!("dec{l}.post_norm"),
            weight("post_attention_layernorm"),
            dim,
        );
        t.linear(&format!("dec{l}.gate_up"), &gate_up, dim, false);
        t.linear(
            &format!("dec{l}.down"),
            &[part("mlp.down_proj", dim)],
            d.ff,
            false,
        );
    }
    t.values("norm".into(), format!("{m}.norm.weight"), dim);
    t.0
}

/// The checkpoint's tensors a recogniser of sizes `d` reads, by their names
/// there, each with its shape (a checkpoint's check, or a made-up one's
/// making).
pub fn checkpoint_shapes(d: &Dims) -> Vec<(String, Vec<usize>)> {
    checkpoint_tensors(d)
        .iter()
        .flat_map(|(_, read)| read.source_shapes())
        .collect()
}

/// The tensors of [`checkpoint_tensors`] as they are listed, and the
/// encoder's width (its norms').
struct Table(Vec<(String, Read)>, usize);

impl Table {
    fn push(&mut self, name: String, read: Read) {
        self.0.push((name, read));
    }

    /// The tensor `from`'s values, `len` of them.
    fn values(&mut self, name: String, from: String, len: usize) {
        self.push(name, Read::Values(vec![(from, len)]));
    }

    /// A LayerNorm of the encoder's width: `{from}.weight` and `.bias`.
    fn norm(&mut self, name: &str, from: &str) {
        let width = self.1;
        self.values(format!("{name}.w"), format!("{from}.weight"), width);
        self.values(format!("{name}.b"), format!("{from}.bias"), width);
    }

    /// Linear layers of `inputs` stacked: each part's `{part}.weight` with
    /// its outputs, and its `{part}.bias` when `biased`.
    fn linear(&mut self, name: &str, parts: &[(String, usize)], inputs: usize, biased: bool) {
        let of = |what: &str| {
            parts
                .iter()
                .map(|(p, o)| (format!("{p}.{what}"), *o))
                .collect()
        };
        self.push(format!("{name}.w"), Read::Rows(of("weight"), inputs));
        if biased {
            self.push(format!("{name}.b"), Read::Values(of("bias")));
        }
    }
}

impl Qwen3Asr {
    /// Rounds the large weights (every linear layer, the convolutions after
    /// the first, the head, the embeddings) as a quantised copy would hold
    /// them ([`quant::round_groups`]): groups of `group` along each output's
    /// inputs, a scale a group, and a minimum too unless `symmetric`; each
    /// matrix at the bits `bits` gives it by its name in the packed file
    /// ([`super::packed::PackedModel`]: `enc3.qkv.w`, `head`, ...; tied
    /// embeddings are the head). For measuring what quantising costs, and
    /// the GPU's reference.
    pub fn round_weights(&mut self, bits: impl Fn(&str) -> u32, group: usize, symmetric: bool) {
        // A matrix of `[input][output]`, as the layers compute with them,
        // rounded along its outputs' rows.
        let round_input_major = |w: &mut [f32], inputs: usize, outputs: usize, bits: u32| {
            let mut rows = transposed(w, inputs, outputs);
            quant::round_groups(&mut rows, bits, group, symmetric);
            w.copy_from_slice(&transposed(&rows, outputs, inputs));
        };
        let mut linears: Vec<(String, &mut Linear)> = vec![
            ("conv_out.w".into(), &mut self.conv_out),
            ("proj1.w".into(), &mut self.proj1),
            ("proj2.w".into(), &mut self.proj2),
        ];
        for (n, l) in self.encoder.iter_mut().enumerate() {
            let name = |what: &str| format!("enc{n}.{what}.w");
            linears.extend([
                (name("qkv"), &mut l.q),
                (name("qkv"), &mut l.k),
                (name("qkv"), &mut l.v),
                (name("o"), &mut l.o),
                (name("up"), &mut l.up),
                (name("down"), &mut l.down),
            ]);
        }
        for (n, l) in self.decoder.iter_mut().enumerate() {
            let name = |what: &str| format!("dec{n}.{what}.w");
            linears.extend([
                (name("qkv"), &mut l.q),
                (name("qkv"), &mut l.k),
                (name("qkv"), &mut l.v),
                (name("o"), &mut l.o),
                (name("gate_up"), &mut l.gate),
                (name("gate_up"), &mut l.up),
                (name("down"), &mut l.down),
            ]);
        }
        for (name, l) in linears {
            round_input_major(&mut l.weight, l.inputs, l.outputs, bits(&name));
        }
        for (name, c) in [("conv2.w", &mut self.conv2), ("conv3.w", &mut self.conv3)] {
            round_input_major(&mut c.weight, 9 * c.inputs, c.outputs, bits(name));
        }
        // `[output][input]`: a row an output already. Tied, the embeddings
        // are the head.
        let (embed, head) = (&mut self.embed, self.head.as_mut());
        match head {
            Some(head) => {
                quant::round_groups(embed, bits("embed"), group, symmetric);
                quant::round_groups(head, bits("head"), group, symmetric);
            }
            None => quant::round_groups(embed, bits("head"), group, symmetric),
        }
    }
}
