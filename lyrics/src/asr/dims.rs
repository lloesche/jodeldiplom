//! The recogniser's sizes, as its checkpoint's `config.json` gives them:
//! every width, head and layer count of the encoder and the decoder
//! ([`Dims`]), so that one engine reads any Qwen3-ASR (the 0.6B, the 1.7B)
//! and the packed file carries them ([`Dims::to_words`]).
//!
//! What the engine does not take from the config is the same for every
//! Qwen3-ASR and checked there: 128 log-mels, pieces of a second
//! ([`super::PIECE`]: `n_window` 50, two frames a step) and attention
//! windows of [`super::WINDOW_PIECES`] of them (`n_window_infer` 800).

use std::path::Path;

use jodel_tensors::json::Json;

use super::{mel, PIECE, WINDOW_PIECES};

/// A Qwen3-ASR's sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Channels of the encoder's convolutions (`downsample_hidden_size`).
    pub conv: usize,
    /// Width of the encoder's steps (`d_model`).
    pub enc_dim: usize,
    /// The encoder's attention heads.
    pub enc_heads: usize,
    /// Width of the encoder's feed-forward.
    pub enc_ff: usize,
    /// The encoder's layers.
    pub enc_layers: usize,
    /// Width of the decoder's tokens (the encoder's `output_dim` too).
    pub dim: usize,
    /// The decoder's query heads.
    pub heads: usize,
    /// The decoder's key and value heads.
    pub kv_heads: usize,
    /// Width of a decoder head.
    pub head: usize,
    /// Width of the decoder's feed-forward.
    pub ff: usize,
    /// The decoder's layers.
    pub layers: usize,
    /// Tokens of the vocabulary.
    pub vocab: usize,
    /// The base of the decoder's rotary positions.
    pub rope_theta: usize,
    /// Whether the head is the embeddings (`tie_word_embeddings`): the
    /// recogniser then keeps one table, the head, the embeddings read from
    /// it.
    pub tied: bool,
}

/// How many words [`Dims::to_words`] writes.
pub const DIMS_WORDS: usize = 14;

impl Dims {
    /// Width of an encoder head.
    pub fn enc_head(&self) -> usize {
        self.enc_dim / self.enc_heads
    }

    /// The decoder's queries, keys and values side by side.
    pub fn qkv(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.head
    }

    /// A position's keys and values in the decoder's cache, a layer.
    pub fn kv(&self) -> usize {
        2 * self.kv_heads * self.head
    }

    /// The base of the rotary positions.
    pub fn rope_base(&self) -> f64 {
        self.rope_theta as f64
    }

    /// The sizes in the checkpoint folder `dir`'s `config.json`.
    pub fn open(dir: &Path) -> Result<Dims, String> {
        let at = dir.join("config.json");
        let text = std::fs::read_to_string(&at).map_err(|e| format!("{}: {e}", at.display()))?;
        Dims::from_config(&text).map_err(|e| format!("{}: {e}", at.display()))
    }

    /// The sizes a `config.json`'s text gives (`thinker_config`'s
    /// `audio_config` and `text_config`), checked ([`Dims::check`]) along
    /// with what every Qwen3-ASR shares.
    pub fn from_config(text: &str) -> Result<Dims, String> {
        let json = Json::parse(text).ok_or("not JSON")?;
        let thinker = json.get("thinker_config").ok_or("no thinker_config")?;
        let part = |name: &str| thinker.get(name).ok_or(format!("no {name}"));
        let (audio, text) = (part("audio_config")?, part("text_config")?);
        let number = |of: &Json, key: &str| -> Result<usize, String> {
            of.get(key)
                .and_then(Json::as_f64)
                .filter(|v| v.fract() == 0.0 && *v >= 0.0 && *v <= f64::from(u32::MAX))
                .map(|v| v as usize)
                .ok_or(format!("no whole number {key}"))
        };
        let (mels, window, window_infer) = (
            number(audio, "num_mel_bins")?,
            number(audio, "n_window")?,
            number(audio, "n_window_infer")?,
        );
        if mels != mel::MELS || 2 * window != PIECE || window_infer != PIECE * WINDOW_PIECES {
            return Err(format!(
                "{mels} log-mels, pieces of {} frames, windows of {window_infer}: not a \
                 Qwen3-ASR this engine reads",
                2 * window
            ));
        }
        let dim = number(text, "hidden_size")?;
        if number(audio, "output_dim")? != dim {
            return Err("the encoder's output is not the decoder's width".into());
        }
        let d = Dims {
            conv: number(audio, "downsample_hidden_size")?,
            enc_dim: number(audio, "d_model")?,
            enc_heads: number(audio, "encoder_attention_heads")?,
            enc_ff: number(audio, "encoder_ffn_dim")?,
            enc_layers: number(audio, "encoder_layers")?,
            dim,
            heads: number(text, "num_attention_heads")?,
            kv_heads: number(text, "num_key_value_heads")?,
            head: number(text, "head_dim")?,
            ff: number(text, "intermediate_size")?,
            layers: number(text, "num_hidden_layers")?,
            vocab: number(text, "vocab_size")?,
            rope_theta: number(text, "rope_theta")?,
            tied: text
                .get("tie_word_embeddings")
                .and_then(Json::as_bool)
                .ok_or("no tie_word_embeddings")?,
        };
        d.check()?;
        Ok(d)
    }

    /// Whether the sizes make a network: none zero, the heads dividing
    /// their widths, the key and value heads the query heads', and every
    /// matrix's inputs whole groups of the packed file
    /// ([`super::quant::GROUP`]).
    pub fn check(&self) -> Result<(), String> {
        let words = self.to_words();
        let sizes = &words[..DIMS_WORDS - 1];
        let group = super::quant::GROUP;
        let whole = [self.conv * 9, self.enc_dim, self.enc_ff, self.dim]
            .into_iter()
            .chain([self.heads * self.head, self.ff])
            .all(|k| k % group == 0);
        if sizes.contains(&0)
            || !self.enc_dim.is_multiple_of(self.enc_heads)
            || !self.heads.is_multiple_of(self.kv_heads)
            || !self.head.is_multiple_of(2)
            || !whole
        {
            return Err(format!("sizes that make no recogniser: {self:?}"));
        }
        Ok(())
    }

    /// As the packed file holds them: [`DIMS_WORDS`] u32s.
    pub fn to_words(&self) -> [u32; DIMS_WORDS] {
        [
            self.conv,
            self.enc_dim,
            self.enc_heads,
            self.enc_ff,
            self.enc_layers,
            self.dim,
            self.heads,
            self.kv_heads,
            self.head,
            self.ff,
            self.layers,
            self.vocab,
            self.rope_theta,
            usize::from(self.tied),
        ]
        .map(|v| v as u32)
    }

    /// From [`Dims::to_words`]'s, checked.
    pub fn from_words(w: &[u32]) -> Result<Dims, String> {
        let w: [u32; DIMS_WORDS] = w
            .try_into()
            .map_err(|_| format!("{} sizes, not {DIMS_WORDS}", w.len()))?;
        let w = w.map(|v| v as usize);
        let d = Dims {
            conv: w[0],
            enc_dim: w[1],
            enc_heads: w[2],
            enc_ff: w[3],
            enc_layers: w[4],
            dim: w[5],
            heads: w[6],
            kv_heads: w[7],
            head: w[8],
            ff: w[9],
            layers: w[10],
            vocab: w[11],
            rope_theta: w[12],
            tied: match w[13] {
                0 => false,
                1 => true,
                other => return Err(format!("{other} for whether the head is tied")),
            },
        };
        d.check()?;
        Ok(d)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A config as the checkpoints have it, with these sizes.
    pub(crate) fn config(enc: (usize, usize, usize, usize), dec: (usize, usize, usize)) -> String {
        let (d_model, heads, ffn, layers) = enc;
        let (hidden, inter, dec_layers) = dec;
        format!(
            r#"{{"thinker_config": {{
                "audio_config": {{"d_model": {d_model}, "encoder_attention_heads": {heads},
                    "encoder_ffn_dim": {ffn}, "encoder_layers": {layers}, "downsample_hidden_size": 480,
                    "num_mel_bins": 128, "n_window": 50, "n_window_infer": 800, "output_dim": {hidden}}},
                "text_config": {{"hidden_size": {hidden}, "intermediate_size": {inter},
                    "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
                    "num_hidden_layers": {dec_layers}, "vocab_size": 151936, "rope_theta": 1000000, "tie_word_embeddings": true}}
            }}}}"#
        )
    }

    /// The 0.6B's and the 1.7B's configs give their sizes, which read back
    /// from the packed file's words; sizes that make no network, or a
    /// network of other pieces or windows, are refused.
    #[test]
    fn the_sizes_come_from_the_config() {
        let small = Dims::from_config(&config((896, 14, 3584, 18), (1024, 3072, 28))).unwrap();
        assert_eq!(
            (small.enc_dim, small.enc_head(), small.dim),
            (896, 64, 1024)
        );
        assert_eq!((small.qkv(), small.kv(), small.ff), (4096, 2048, 3072));
        let large = Dims::from_config(&config((1024, 16, 4096, 24), (2048, 6144, 28))).unwrap();
        assert_eq!(
            (large.enc_layers, large.enc_head(), large.ff),
            (24, 64, 6144)
        );
        assert_eq!(large.rope_base(), 1e6);
        assert!(large.tied);
        for d in [small, large] {
            assert_eq!(Dims::from_words(&d.to_words()), Ok(d));
        }
        assert!(Dims::from_config(&config((896, 13, 3584, 18), (1024, 3072, 28))).is_err());
        assert!(Dims::from_config(&config((896, 14, 3584, 18), (1000, 3072, 28))).is_err());
        let other = config((896, 14, 3584, 18), (1024, 3072, 28))
            .replace("\"n_window\": 50", "\"n_window\": 25");
        assert!(Dims::from_config(&other).is_err());
        assert!(Dims::from_words(&small.to_words()[1..]).is_err());
        let mut zero = small.to_words();
        zero[4] = 0;
        assert!(Dims::from_words(&zero).is_err());
        let mut untied = small.to_words();
        untied[13] = 0;
        assert!(Dims::from_words(&untied).is_ok_and(|d| !d.tied));
        untied[13] = 2;
        assert!(Dims::from_words(&untied).is_err());
    }
}
