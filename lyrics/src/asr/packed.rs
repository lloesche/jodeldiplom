//! The recogniser as one file of our own: its large matrices already at 4
//! bits ([`super::quant`]), the rest as f32, and the vocabulary; about
//! 0.5 GB against the checkpoint's 1.9 GB, read in a moment. The GPU's
//! version runs from it ([`PackedModel`]); [`PackedModel::from_checkpoint`]
//! makes it from the checkpoint, a tensor at a time.
//!
//! The file: `JDLASR` and a version byte and a reserved one, then the
//! entries, each its name (u16 length, UTF-8), its kind (u8: 0 values, 1 a
//! 4-bit matrix, 2 an 8-bit one, 3 the vocabulary, 4 a matrix of halves), rows and columns (u32
//! each, 0 for values), the count of its 4-byte words or bytes (u64), and
//! those. Little-endian throughout. It ends with the FNV-1a hash (u64) of
//! all before it.
//!
//! The file is made here, not downloaded, so nothing pins its bytes: it is
//! checked in its own terms when it is read ([`PackedModel::open`]): its
//! magic, version and hash, every tensor the recogniser takes there at its
//! kind and shape ([`PackedModel::check`]), and its vocabulary.

use std::path::Path;

use jodel_dsp::fnv1a;
use jodel_tensors::SafeTensors;

use super::{quant, text, weights};

const MAGIC: &[u8; 6] = b"JDLASR";
/// The file's version: 2 since the player weights the 4-bit rounding by the
/// built-in calibration statistics ([`quant::Statistics::built_in`]), so a
/// file packed without them is packed again.
pub const VERSION: u8 = 2;

/// A tensor of the packed model.
#[derive(Clone, Debug, PartialEq)]
pub enum Tensor {
    /// f32 values (biases, norms, the first convolution).
    Values(Vec<f32>),
    /// A matrix at 4 bits (`rows × cols`, [`quant::quantize`]'s layout).
    Q4 {
        /// Rows (outputs).
        rows: usize,
        /// Columns (inputs).
        cols: usize,
        /// The groups.
        data: Vec<u32>,
    },
    /// A matrix at 8 bits ([`quant::quantize8`]'s layout).
    Q8 {
        /// Rows (outputs).
        rows: usize,
        /// Columns (inputs).
        cols: usize,
        /// The groups.
        data: Vec<u32>,
    },
    /// A matrix as halves ([`quant::to_halves`]'s layout): the checkpoint's
    /// values, for a reference.
    F16 {
        /// Rows (outputs).
        rows: usize,
        /// Columns (inputs).
        cols: usize,
        /// Two halves a word.
        data: Vec<u32>,
    },
}

/// What a tensor holds: `len` values, or a matrix of `rows × cols` (at
/// whichever bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// f32 values, this many.
    Values(usize),
    /// A matrix: rows, columns.
    Matrix(usize, usize),
}

impl Tensor {
    /// Its shape, where its words are as many as its kind holds for it.
    pub fn shape(&self) -> Option<Shape> {
        let (rows, cols, data, words_per_group) = match self {
            Tensor::Values(v) => return Some(Shape::Values(v.len())),
            Tensor::Q4 { rows, cols, data } => (*rows, *cols, data, quant::GROUP_WORDS),
            Tensor::Q8 { rows, cols, data } => (*rows, *cols, data, quant::GROUP_WORDS_8),
            Tensor::F16 { rows, cols, data } => (*rows, *cols, data, quant::GROUP_WORDS_16),
        };
        let words = (rows * cols / quant::GROUP).checked_mul(words_per_group)?;
        (cols % quant::GROUP == 0 && data.len() == words).then_some(Shape::Matrix(rows, cols))
    }
}

/// The recogniser's tensors as [`PackedModel::from_checkpoint`] gives them,
/// in order, each with its shape: the first convolution as values, every
/// other matrix as a matrix.
pub fn recogniser_shapes() -> Vec<(String, Shape)> {
    weights::checkpoint_tensors()
        .into_iter()
        .map(|(name, read)| {
            let shape = match read.shape() {
                (len, None) => Shape::Values(len),
                (len, Some(_)) if name == "conv1.w" => Shape::Values(len),
                (_, Some((rows, cols))) => Shape::Matrix(rows, cols),
            };
            (name, shape)
        })
        .collect()
}

/// The recogniser's tensors, named and in the order
/// [`PackedModel::from_checkpoint`] gives them, and its vocabulary. Without
/// a `head`, the head is the embeddings (the checkpoint ties them).
#[derive(Clone, Debug)]
pub struct PackedModel {
    /// The tensors, in order.
    pub tensors: Vec<(String, Tensor)>,
    /// The vocabulary.
    pub vocab: text::Vocab,
}

/// Matrix `name`'s columns' weights from `statistics`: their mean squares,
/// none under a thousandth of their mean (a column never heard still
/// counts a little). `None` when it has none for it.
fn importance(statistics: &quant::Statistics, name: &str, cols: usize) -> Option<Vec<f32>> {
    let ms = statistics.mean_squares(name).filter(|m| m.len() == cols)?;
    let mean = ms.iter().sum::<f32>() / cols as f32;
    (mean > 0.0).then(|| ms.iter().map(|&m| m.max(mean * 1e-3)).collect())
}

/// The tensor `name` of the packed model, from its `values` and its shape
/// when it is a matrix: a matrix quantised to the bits `bits` gives it (4,
/// 8 or 16; the first convolution stays f32), at 4 bits weighted by
/// `statistics` where it has them.
fn packed(
    name: &str,
    values: &[f32],
    shape: Option<(usize, usize)>,
    bits: &impl Fn(&str) -> u32,
    statistics: Option<&quant::Statistics>,
) -> Tensor {
    match shape {
        Some((rows, cols)) if name != "conv1.w" => match bits(name) {
            16 => Tensor::F16 {
                rows,
                cols,
                data: quant::to_halves(values, rows, cols),
            },
            8 => Tensor::Q8 {
                rows,
                cols,
                data: quant::quantize8(values, rows, cols),
            },
            _ => Tensor::Q4 {
                rows,
                cols,
                data: match statistics.and_then(|s| importance(s, name, cols)) {
                    Some(imp) => quant::quantize_weighted(values, rows, cols, &imp),
                    None => quant::quantize(values, rows, cols, false),
                },
            },
        },
        _ => Tensor::Values(values.to_vec()),
    }
}

impl PackedModel {
    /// The recogniser in the folder `dir` (`model.safetensors`,
    /// `vocab.json`, `tokenizer_config.json`), read from its checkpoint a
    /// tensor at a time: its matrices quantised to the bits `bits` gives
    /// each by name (4, 8 or 16; the first convolution stays f32), the
    /// 4-bit ones weighted by `statistics` where it has them
    /// ([`quant::quantize_weighted`]). It tells `progress` the tensors
    /// packed so far and in all after each.
    pub fn from_checkpoint(
        dir: &Path,
        bits: impl Fn(&str) -> u32,
        statistics: Option<&quant::Statistics>,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<PackedModel, String> {
        let t = SafeTensors::open(&dir.join("model.safetensors"))?;
        let vocab = text::Vocab::open(dir)?;
        let all = weights::checkpoint_tensors();
        let mut tensors = Vec::with_capacity(all.len());
        for (name, read) in &all {
            let (values, shape) = read.from(&t)?;
            tensors.push((
                name.clone(),
                packed(name, &values, shape, &bits, statistics),
            ));
            progress(tensors.len(), all.len());
        }
        // The checkpoint ties the head to the embeddings: one copy, while
        // they round alike (weighted, only the head has statistics: two).
        let find = |n: &str| tensors.iter().position(|(name, _)| name == n);
        if let (Some(e), Some(h)) = (find("embed"), find("head")) {
            if tensors[e].1 == tensors[h].1 {
                tensors.remove(h);
            }
        }
        Ok(PackedModel { tensors, vocab })
    }

    /// The file's bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&[VERSION, 0]);
        let mut entry =
            |name: &str, kind: u8, rows: usize, cols: usize, words: &[u8], count: usize| {
                out.extend_from_slice(&(name.len() as u16).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.push(kind);
                out.extend_from_slice(&(rows as u32).to_le_bytes());
                out.extend_from_slice(&(cols as u32).to_le_bytes());
                out.extend_from_slice(&(count as u64).to_le_bytes());
                out.extend_from_slice(words);
            };
        for (name, t) in &self.tensors {
            match t {
                Tensor::Values(v) => {
                    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    entry(name, 0, 0, 0, &b, v.len());
                }
                Tensor::Q4 { rows, cols, data }
                | Tensor::Q8 { rows, cols, data }
                | Tensor::F16 { rows, cols, data } => {
                    let kind = match t {
                        Tensor::Q4 { .. } => 1,
                        Tensor::Q8 { .. } => 2,
                        _ => 4,
                    };
                    let b: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                    entry(name, kind, *rows, *cols, &b, data.len());
                }
            }
        }
        let v = self.vocab.to_bytes();
        entry("vocab", 3, 0, 0, &v, v.len());
        let hash = fnv1a(&out);
        out.extend_from_slice(&hash.to_le_bytes());
        out
    }

    /// Writes the file.
    pub fn write(&self, path: &Path) -> Result<(), String> {
        // Whole or not at all, and durable.
        durable::write_atomic(path, &self.to_bytes())
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Whether the file at `path` is a packed recogniser of this version
    /// (from its first bytes only).
    pub fn is_current(path: &Path) -> bool {
        use std::io::Read;
        let mut head = [0u8; 8];
        std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut head))
            .is_ok()
            && &head[..6] == MAGIC
            && head[6] == VERSION
    }

    /// Reads the recogniser in the file at `path`, mapped while its tensors
    /// are copied out ([`jodel_tensors::Bytes::model`]: the file is replaced
    /// only whole): refused unless it is sound ([`PackedModel::from_bytes`],
    /// then [`PackedModel::check`]).
    pub fn open(path: &Path) -> Result<PackedModel, String> {
        let data =
            jodel_tensors::Bytes::model(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let model = PackedModel::from_bytes(&data)?;
        model.check()?;
        Ok(model)
    }

    /// Whether it holds the recogniser: [`PackedModel::check_shapes`]
    /// against [`recogniser_shapes`], and a vocabulary with the tokens it
    /// writes and ends on.
    pub fn check(&self) -> Result<(), String> {
        self.check_shapes(&recogniser_shapes())?;
        let needed = [text::END_OF_TEXT, text::IM_END, text::ASR_TEXT];
        if needed.iter().any(|&id| id as usize >= self.vocab.len()) {
            return Err(format!(
                "the packed recogniser's vocabulary has {} tokens",
                self.vocab.len()
            ));
        }
        Ok(())
    }

    /// Whether its tensors are `expected`'s, by name and in any order, each
    /// at its shape ([`Tensor::shape`]: its words as many as its kind holds
    /// for it), none more; a `head` may be left out (tied to the
    /// embeddings).
    pub fn check_shapes(&self, expected: &[(String, Shape)]) -> Result<(), String> {
        let mut found = 0;
        for (name, shape) in expected {
            let mut of = self.tensors.iter().filter(|(n, _)| n == name);
            match (of.next(), of.next()) {
                (None, _) if name == "head" => continue,
                (None, _) => return Err(format!("the packed recogniser has no {name}")),
                (Some(_), Some(_)) => return Err(format!("the packed recogniser has two {name}")),
                (Some((_, t)), None) if t.shape() != Some(*shape) => {
                    return Err(format!(
                        "the packed recogniser's {name} is {:?}, not {shape:?}",
                        t.shape()
                    ))
                }
                (Some(_), None) => found += 1,
            }
        }
        if found != self.tensors.len() {
            return Err(format!(
                "the packed recogniser has {} tensors it should not",
                self.tensors.len() - found
            ));
        }
        Ok(())
    }

    /// From the file's bytes: its magic, version and hash checked, each
    /// entry read whole and the vocabulary parsed; what the tensors are is
    /// [`PackedModel::check`]'s.
    pub fn from_bytes(data: &[u8]) -> Result<PackedModel, String> {
        let broken = || "not a packed recogniser, or a broken one".to_owned();
        if data.len() < 16 || &data[..6] != MAGIC {
            return Err(broken());
        }
        if data[6] != VERSION {
            return Err(format!("a packed recogniser of version {}", data[6]));
        }
        let (body, tail) = data.split_at(data.len() - 8);
        if fnv1a(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err("the packed recogniser is damaged".into());
        }
        let mut at = 8;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = body.get(at..at + n).ok_or_else(broken)?;
            at += n;
            Ok(s)
        };
        let mut tensors = Vec::new();
        let mut vocab = None;
        while let Ok(len) = take(2) {
            let len = usize::from(u16::from_le_bytes([len[0], len[1]]));
            let name = String::from_utf8(take(len)?.to_vec()).map_err(|_| broken())?;
            let kind = take(1)?[0];
            let rows = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let cols = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let count = u64::from_le_bytes(take(8)?.try_into().unwrap()) as usize;
            let words = |b: &[u8]| -> Vec<u32> {
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect()
            };
            let t = match kind {
                0 => Tensor::Values(
                    take(4 * count)?
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect(),
                ),
                1 => Tensor::Q4 {
                    rows,
                    cols,
                    data: words(take(4 * count)?),
                },
                2 => Tensor::Q8 {
                    rows,
                    cols,
                    data: words(take(4 * count)?),
                },
                3 => {
                    vocab = Some(text::Vocab::from_bytes(take(count)?)?);
                    continue;
                }
                4 => Tensor::F16 {
                    rows,
                    cols,
                    data: words(take(4 * count)?),
                },
                _ => return Err(broken()),
            };
            tensors.push((name, t));
        }
        Ok(PackedModel {
            tensors,
            vocab: vocab.ok_or("the packed recogniser has no vocabulary")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_reads_back_and_a_damaged_one_is_refused() {
        let vocab = text::Vocab::parse(
            r#"{"a": 0, "b": 1}"#,
            r#"{"added_tokens_decoder": {"2": {"content": "<x>", "special": true}}}"#,
        )
        .unwrap();
        let q = quant::quantize(&[0.5; 64], 2, 32, false);
        let model = PackedModel {
            tensors: vec![
                ("bias".into(), Tensor::Values(vec![1.0, -2.0])),
                (
                    "w".into(),
                    Tensor::Q4 {
                        rows: 2,
                        cols: 32,
                        data: q,
                    },
                ),
            ],
            vocab,
        };
        let bytes = model.to_bytes();
        let back = PackedModel::from_bytes(&bytes).unwrap();
        assert_eq!(back.tensors, model.tensors);
        assert_eq!(back.vocab.decode(&[0, 1, 2]), "ab");
        let mut bad = bytes.clone();
        bad[20] ^= 1;
        assert!(PackedModel::from_bytes(&bad).is_err());
        let mut older = bytes.clone();
        older[6] = VERSION - 1;
        assert!(PackedModel::from_bytes(&older)
            .is_err_and(|e| e.contains(&format!("version {}", VERSION - 1))));
    }

    /// A small checkpoint's tensors packed as the recogniser's are (values,
    /// a weighted and a plain 4-bit matrix, an 8-bit and a half one),
    /// written to a file and read back: the same tensors and vocabulary.
    #[test]
    fn a_packed_checkpoint_reads_back_from_its_file_as_packed() {
        let mut state = 0x9e37_79b9u32;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0 - 0.5)
                .collect()
        };
        let statistics = quant::Statistics {
            matrices: vec![("a.w".into(), 4, (0..64).map(|c| 1.0 + c as f32).collect())],
        };
        let bits = |name: &str| match name {
            "c.w" => 8,
            "d.w" => 16,
            _ => 4,
        };
        let shaped = [
            ("conv1.w", values(27), Some((3, 9))),
            ("a.b", values(3), None),
            ("a.w", values(8 * 64), Some((8, 64))),
            ("b.w", values(4 * 32), Some((4, 32))),
            ("c.w", values(2 * 64), Some((2, 64))),
            ("d.w", values(2 * 32), Some((2, 32))),
        ];
        let tensors: Vec<(String, Tensor)> = (shaped.iter())
            .map(|(name, v, shape)| {
                let t = packed(name, v, *shape, &bits, Some(&statistics));
                ((*name).to_owned(), t)
            })
            .collect();
        let kinds: Vec<Option<Shape>> = tensors.iter().map(|(_, t)| t.shape()).collect();
        assert_eq!(
            kinds,
            [
                Some(Shape::Values(27)),
                Some(Shape::Values(3)),
                Some(Shape::Matrix(8, 64)),
                Some(Shape::Matrix(4, 32)),
                Some(Shape::Matrix(2, 64)),
                Some(Shape::Matrix(2, 32)),
            ]
        );
        assert!(matches!(tensors[2].1, Tensor::Q4 { .. }));
        assert!(matches!(tensors[4].1, Tensor::Q8 { .. }));
        assert!(matches!(tensors[5].1, Tensor::F16 { .. }));
        // Weighted by its statistics: not the plain fit.
        let Tensor::Q4 { data, .. } = &tensors[2].1 else {
            unreachable!()
        };
        assert_ne!(data, &quant::quantize(&shaped[2].1, 8, 64, false));
        let vocab = text::Vocab::parse(
            r#"{"h": 0, "Ġi": 1}"#,
            r#"{"added_tokens_decoder": {"2": {"content": "<|im_end|>", "special": true}}}"#,
        )
        .unwrap();
        let model = PackedModel {
            tensors,
            vocab: vocab.clone(),
        };
        let dir = std::env::temp_dir().join(format!("jodel-packed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("small.jdlasr");
        model.write(&file).unwrap();
        let back = PackedModel::from_bytes(&std::fs::read(&file).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let back = back.unwrap();
        assert_eq!(back.tensors, model.tensors);
        assert_eq!(back.vocab, vocab);
        assert_eq!(back.vocab.decode(&[0, 1, 2]), "h i");
        let expected: Vec<(String, Shape)> = (shaped.iter())
            .zip(&kinds)
            .map(|((name, ..), k)| ((*name).to_owned(), k.unwrap()))
            .collect();
        assert_eq!(back.check_shapes(&expected), Ok(()));
    }

    /// What the recogniser's tensors must be: one missing, one more, one of
    /// another shape or with words missing are refused; a head left out
    /// (tied) is not. The real list is the recogniser's.
    #[test]
    fn tensors_not_the_recognisers_are_refused() {
        let q = |rows: usize| Tensor::Q4 {
            rows,
            cols: 32,
            data: vec![0; rows * quant::GROUP_WORDS],
        };
        let expected = vec![
            ("embed".to_owned(), Shape::Matrix(2, 32)),
            ("head".to_owned(), Shape::Matrix(2, 32)),
            ("norm".to_owned(), Shape::Values(4)),
        ];
        let model = |tensors: Vec<(&str, Tensor)>| PackedModel {
            tensors: tensors
                .into_iter()
                .map(|(n, t)| (n.to_owned(), t))
                .collect(),
            vocab: text::Vocab::from_bytes(&[]).unwrap(),
        };
        let norm = || Tensor::Values(vec![0.0; 4]);
        assert!(model(vec![("embed", q(2)), ("norm", norm())])
            .check_shapes(&expected)
            .is_ok());
        assert!(
            model(vec![("embed", q(2)), ("head", q(2)), ("norm", norm())])
                .check_shapes(&expected)
                .is_ok()
        );
        for bad in [
            vec![("embed", q(2))],
            vec![("embed", q(2)), ("norm", norm()), ("more", norm())],
            vec![("embed", q(3)), ("norm", norm())],
            vec![("embed", q(2)), ("norm", Tensor::Values(vec![0.0; 3]))],
            vec![
                (
                    "embed",
                    Tensor::Q4 {
                        rows: 2,
                        cols: 32,
                        data: vec![0; 9],
                    },
                ),
                ("norm", norm()),
            ],
            vec![("embed", q(2)), ("embed", q(2)), ("norm", norm())],
        ] {
            assert!(model(bad).check_shapes(&expected).is_err());
        }
        // Without the recogniser's tensors and vocabulary: not it.
        assert!(model(vec![("embed", q(2)), ("norm", norm())])
            .check()
            .is_err());
        let shapes = recogniser_shapes();
        assert_eq!(shapes.len(), weights::checkpoint_tensors().len());
        assert!(shapes.contains(&("conv1.w".to_owned(), Shape::Values(480 * 9))));
        assert!(shapes.contains(&("embed".to_owned(), Shape::Matrix(151_936, 1024))));
    }
}
