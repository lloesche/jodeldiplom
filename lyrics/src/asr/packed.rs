//! The recogniser as one file of our own: its sizes ([`Dims`]), its large
//! matrices already quantised ([`super::quant`]: 4, 5, 6 or 8 bits or
//! halves, each matrix as the packer chose), the rest as f32, and the
//! vocabulary; the 1.7B at 6 bits about 2 GB against the checkpoint's
//! 4.7 GB, read in a moment. The GPU's version runs from it
//! ([`PackedModel`]); [`PackedModel::from_checkpoint`] makes it from the
//! checkpoint, a tensor at a time.
//!
//! The file: `JDLASR` and a version byte and a reserved one, then the
//! entries, each its name (u16 length, UTF-8), its kind (u8: 0 values; a
//! matrix at 1: 4 bits, 6: 5 bits, 7: 6 bits, 2: 8 bits, 4: halves; 3 the
//! vocabulary; 5 the sizes, [`DIMS_WORDS`] u32s), rows and columns (u32
//! each, 0 but for a matrix), the count of its 4-byte words or bytes
//! (u64), and those. Little-endian throughout. It ends with the FNV-1a
//! hash (u64) of all before it.
//!
//! The file is made here, not downloaded, so nothing pins its bytes: it is
//! checked in its own terms when it is read ([`PackedModel::open`]): its
//! magic, version and hash, its sizes, every tensor a recogniser of those
//! sizes takes there at its kind and shape ([`PackedModel::check`]), and
//! its vocabulary.

use std::path::Path;

use jodel_dsp::fnv1a;

use super::quant::{self, Format};
use super::{checkpoint, text, weights, Dims, DIMS_WORDS};

const MAGIC: &[u8; 6] = b"JDLASR";
/// The file's version: 3 since it carries the recogniser's sizes (any
/// Qwen3-ASR, not the 0.6B's alone) and matrices at 5 and 6 bits; 2 when
/// the player weighted the 4-bit rounding by the built-in calibration
/// statistics ([`quant::Statistics::built_in`]). A file of another version
/// is packed again.
pub const VERSION: u8 = 3;

/// A tensor of the packed model.
#[derive(Clone, Debug, PartialEq)]
pub enum Tensor {
    /// f32 values (biases, norms, the first convolution).
    Values(Vec<f32>),
    /// A matrix (`rows × cols`, a row an output) held in `format`
    /// ([`Format::hold`]'s layout).
    Matrix {
        /// How its values are held.
        format: Format,
        /// Rows (outputs).
        rows: usize,
        /// Columns (inputs).
        cols: usize,
        /// The groups.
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
    /// Its shape, where its words are as many as its format holds for it.
    pub fn shape(&self) -> Option<Shape> {
        match self {
            Tensor::Values(v) => Some(Shape::Values(v.len())),
            Tensor::Matrix {
                format,
                rows,
                cols,
                data,
            } => {
                if !cols.is_multiple_of(quant::GROUP) {
                    return None;
                }
                let words = rows
                    .checked_mul(*cols / quant::GROUP)?
                    .checked_mul(format.group_words())?;
                (data.len() == words).then_some(Shape::Matrix(*rows, *cols))
            }
        }
    }
}

/// The file's kind of each format's matrices.
fn kind_of(format: Format) -> u8 {
    match format {
        Format::Q4 => 1,
        Format::Q8 => 2,
        Format::F16 => 4,
        Format::Q5 => 6,
        Format::Q6 => 7,
    }
}

/// The kind of the vocabulary's entry and of the sizes'.
const VOCAB_KIND: u8 = 3;
const DIMS_KIND: u8 = 5;

/// The tensors of a recogniser of sizes `d` as
/// [`PackedModel::from_checkpoint`] gives them, in order, each with its
/// shape: the first convolution as values, every other matrix as a matrix.
pub fn recogniser_shapes(d: &Dims) -> Vec<(String, Shape)> {
    weights::checkpoint_tensors(d)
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

/// The recogniser's sizes, its tensors, named and in the order
/// [`PackedModel::from_checkpoint`] gives them, and its vocabulary.
/// Where the sizes say the head is tied to the embeddings, it has no
/// `embed`: the embeddings are the head.
#[derive(Clone, Debug)]
pub struct PackedModel {
    /// The sizes.
    pub dims: Dims,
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
/// when it is a matrix: a matrix held at the bits `bits` gives it (4, 5, 6,
/// 8 or 16; the first convolution stays f32), at 4 to 6 bits weighted by
/// `statistics` where it has them.
fn packed(
    name: &str,
    values: &[f32],
    shape: Option<(usize, usize)>,
    bits: &impl Fn(&str) -> u32,
    statistics: Option<&quant::Statistics>,
) -> Result<Tensor, String> {
    let Some((rows, cols)) = shape.filter(|_| name != "conv1.w") else {
        return Ok(Tensor::Values(values.to_vec()));
    };
    let format = Format::of_bits(bits(name)).ok_or(format!("{name} at {} bits", bits(name)))?;
    let imp = statistics.and_then(|s| importance(s, name, cols));
    Ok(Tensor::Matrix {
        format,
        rows,
        cols,
        data: format.hold(values, (rows, cols), imp.as_deref()),
    })
}

impl PackedModel {
    /// The recogniser in the folder `dir` (its checkpoint: [`checkpoint`];
    /// `config.json`, `vocab.json`, `tokenizer_config.json`), read from
    /// its checkpoint a tensor at a time: its matrices held at the bits
    /// `bits` gives each by name (4, 5, 6, 8 or 16; the first convolution
    /// stays f32), those at 4 to 6 weighted by `statistics` where it has
    /// them ([`Format::hold`]). It tells `progress` the tensors
    /// packed so far and in all after each.
    pub fn from_checkpoint(
        dir: &Path,
        bits: impl Fn(&str) -> u32,
        statistics: Option<&quant::Statistics>,
        progress: impl FnMut(usize, usize),
    ) -> Result<PackedModel, String> {
        let dims = Dims::open(dir)?;
        let t = checkpoint(dir, &dims)?;
        let vocab = text::Vocab::open(dir)?;
        PackedModel::from_tensors(t.as_ref(), dims, vocab, bits, statistics, progress)
    }

    /// [`PackedModel::from_checkpoint`] from a recogniser's tensors `t` (by
    /// their names in the checkpoint), its sizes `dims` and its vocabulary.
    pub fn from_tensors(
        t: &dyn jodel_tensors::Tensors,
        dims: Dims,
        vocab: text::Vocab,
        bits: impl Fn(&str) -> u32,
        statistics: Option<&quant::Statistics>,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<PackedModel, String> {
        let all = weights::checkpoint_tensors(&dims);
        let mut tensors = Vec::with_capacity(all.len());
        for (name, read) in &all {
            let (values, shape) = read.from(t)?;
            tensors.push((
                name.clone(),
                packed(name, &values, shape, &bits, statistics)?,
            ));
            progress(tensors.len(), all.len());
        }
        Ok(PackedModel {
            dims,
            tensors,
            vocab,
        })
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
        let le =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|x| x.to_le_bytes()).collect() };
        entry(
            "dims",
            DIMS_KIND,
            0,
            0,
            &le(&self.dims.to_words()),
            DIMS_WORDS,
        );
        for (name, t) in &self.tensors {
            match t {
                Tensor::Values(v) => {
                    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    entry(name, 0, 0, 0, &b, v.len());
                }
                Tensor::Matrix {
                    format,
                    rows,
                    cols,
                    data,
                } => entry(name, kind_of(*format), *rows, *cols, &le(data), data.len()),
            }
        }
        let v = self.vocab.to_bytes();
        entry("vocab", VOCAB_KIND, 0, 0, &v, v.len());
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

    /// The sizes of the recogniser in the file at `path`, from its first
    /// bytes only (its sizes come first, [`PackedModel::to_bytes`]): for
    /// what it takes on a GPU before it is read. Its hash is not checked
    /// here; [`PackedModel::open`] checks it.
    pub fn dims_of(path: &Path) -> Result<Dims, String> {
        use std::io::Read;
        let not = || {
            format!(
                "{}: not a packed recogniser of this version",
                path.display()
            )
        };
        // The magic and version, the sizes' entry header (its name
        // "dims"), its words.
        let mut head = [0u8; 8 + Entry::FIXED + 4 + 4 * DIMS_WORDS];
        std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut head))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if &head[..6] != MAGIC || head[6] != VERSION {
            return Err(not());
        }
        let (entry, at) = Entry::read(&head[8..]).ok_or_else(not)?;
        if entry.name != "dims" || entry.kind != DIMS_KIND {
            return Err(not());
        }
        entry.check()?;
        Dims::from_words(&words(&head[8 + at..]))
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

    /// Whether it holds the recogniser of its sizes:
    /// [`PackedModel::check_shapes`] against [`recogniser_shapes`], and a
    /// vocabulary with the tokens it writes and ends on.
    pub fn check(&self) -> Result<(), String> {
        self.check_shapes(&recogniser_shapes(&self.dims))?;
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
    /// at its shape ([`Tensor::shape`]: its words as many as its format
    /// holds for it), none missing and none more.
    pub fn check_shapes(&self, expected: &[(String, Shape)]) -> Result<(), String> {
        let mut found = 0;
        for (name, shape) in expected {
            let mut of = self.tensors.iter().filter(|(n, _)| n == name);
            match (of.next(), of.next()) {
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
    /// entry read whole, the sizes checked and the vocabulary parsed; what
    /// the tensors are is [`PackedModel::check`]'s.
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
        let mut at = 8usize;
        let mut tensors = Vec::new();
        let (mut vocab, mut dims) = (None, None);
        while at < body.len() {
            let (entry, len) = Entry::read(&body[at..]).ok_or_else(broken)?;
            entry.check()?;
            let byte_len = entry.bytes().ok_or_else(broken)?;
            let start = at.checked_add(len).ok_or_else(broken)?;
            let end = start.checked_add(byte_len).ok_or_else(broken)?;
            let raw = body.get(start..end).ok_or_else(broken)?;
            at = end;
            let t = match entry.kind {
                0 => Tensor::Values(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| f32::from_le_bytes(*w))
                        .collect(),
                ),
                VOCAB_KIND => {
                    vocab = Some(text::Vocab::from_bytes(raw)?);
                    continue;
                }
                DIMS_KIND => {
                    dims = Some(Dims::from_words(&words(raw))?);
                    continue;
                }
                kind => Tensor::Matrix {
                    format: format_of(kind).ok_or_else(broken)?,
                    rows: entry.rows,
                    cols: entry.cols,
                    data: words(raw),
                },
            };
            tensors.push((entry.name, t));
        }
        Ok(PackedModel {
            dims: dims.ok_or("the packed recogniser has no sizes")?,
            tensors,
            vocab: vocab.ok_or("the packed recogniser has no vocabulary")?,
        })
    }
}

/// Little-endian u32s.
fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// The format of the file's matrix kind `kind`.
fn format_of(kind: u8) -> Option<Format> {
    Format::ALL.into_iter().find(|&f| kind_of(f) == kind)
}

/// An entry's header in the file: its name, kind, rows, columns and count
/// (of 4-byte words, or of bytes for the vocabulary).
struct Entry {
    name: String,
    kind: u8,
    rows: usize,
    cols: usize,
    count: usize,
}

impl Entry {
    /// The header's bytes but for its name.
    const FIXED: usize = 2 + 1 + 4 + 4 + 8;

    /// The header at the start of `data`, and its length; `None` where
    /// `data` is cut short in it or its name is not UTF-8.
    fn read(data: &[u8]) -> Option<(Entry, usize)> {
        let len = usize::from(u16::from_le_bytes(data.get(..2)?.try_into().ok()?));
        let name_end = 2usize.checked_add(len)?;
        let header_end = Entry::FIXED.checked_add(len)?;
        let name = std::str::from_utf8(data.get(2..name_end)?).ok()?.to_owned();
        let rest = data.get(name_end..header_end)?;
        let u32_at = |a: usize| u32::from_le_bytes(rest[a..a + 4].try_into().unwrap()) as usize;
        let count = u64::from_le_bytes(rest[9..17].try_into().unwrap());
        let entry = Entry {
            name,
            kind: rest[0],
            rows: u32_at(1),
            cols: u32_at(5),
            count: usize::try_from(count).ok()?,
        };
        Some((entry, header_end))
    }

    /// Its data's bytes, or `None` on overflow.
    fn bytes(&self) -> Option<usize> {
        if self.kind == VOCAB_KIND {
            Some(self.count)
        } else {
            self.count.checked_mul(4)
        }
    }

    /// Whether its count is what its kind holds: the sizes'
    /// [`DIMS_WORDS`], a matrix's its groups' words.
    fn check(&self) -> Result<(), String> {
        let want = match self.kind {
            DIMS_KIND => Some(DIMS_WORDS),
            0 | VOCAB_KIND => None,
            kind => format_of(kind).and_then(|f| {
                self.cols
                    .is_multiple_of(quant::GROUP)
                    .then(|| {
                        self.rows
                            .checked_mul(self.cols / quant::GROUP)?
                            .checked_mul(f.group_words())
                    })
                    .flatten()
            }),
        };
        match want {
            Some(n) if n != self.count => Err(format!(
                "the packed recogniser's {} has {} words, not {n}",
                self.name, self.count
            )),
            None if !matches!(self.kind, 0 | VOCAB_KIND) => Err(format!(
                "the packed recogniser's {} is of no kind it holds",
                self.name
            )),
            _ => Ok(()),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes of a tiny recogniser, for the file's tests.
    fn tiny() -> Dims {
        Dims::from_words(&[32, 64, 2, 64, 1, 64, 2, 1, 32, 64, 1, 4, 10_000, 1]).unwrap()
    }

    #[test]
    fn the_file_reads_back_and_a_damaged_one_is_refused() {
        let vocab = text::Vocab::parse(
            r#"{"a": 0, "b": 1}"#,
            r#"{"added_tokens_decoder": {"2": {"content": "<x>", "special": true}}}"#,
        )
        .unwrap();
        let model = PackedModel {
            dims: tiny(),
            tensors: vec![
                ("bias".into(), Tensor::Values(vec![1.0, -2.0])),
                (
                    "w".into(),
                    Tensor::Matrix {
                        format: Format::Q4,
                        rows: 2,
                        cols: 32,
                        data: Format::Q4.hold(&[0.5; 64], (2, 32), None),
                    },
                ),
            ],
            vocab,
        };
        let bytes = model.to_bytes();
        let back = PackedModel::from_bytes(&bytes).unwrap();
        assert_eq!(back.tensors, model.tensors);
        assert_eq!(back.dims, model.dims);
        assert_eq!(back.vocab.decode(&[0, 1, 2]), "ab");
        let mut bad = bytes.clone();
        bad[20] ^= 1;
        assert!(PackedModel::from_bytes(&bad).is_err());
        let mut older = bytes.clone();
        older[6] = VERSION - 1;
        assert!(PackedModel::from_bytes(&older)
            .is_err_and(|e| e.contains(&format!("version {}", VERSION - 1))));
        // An entry whose word count would overflow `count * 4` is refused
        // instead of panicking or wrapping.
        let mut overflow = Vec::new();
        overflow.extend_from_slice(MAGIC);
        overflow.extend_from_slice(&[VERSION, 0]);
        overflow.extend_from_slice(&1u16.to_le_bytes());
        overflow.push(b'x');
        overflow.push(0); // Values
        overflow.extend_from_slice(&0u32.to_le_bytes());
        overflow.extend_from_slice(&0u32.to_le_bytes());
        overflow.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
        let hash = fnv1a(&overflow);
        overflow.extend_from_slice(&hash.to_le_bytes());
        assert!(PackedModel::from_bytes(&overflow).is_err());
        // Trailing bytes inside the hashed body are refused.
        let mut trailing = bytes[..bytes.len() - 8].to_vec();
        trailing.push(0x99);
        let hash = fnv1a(&trailing);
        trailing.extend_from_slice(&hash.to_le_bytes());
        assert!(PackedModel::from_bytes(&trailing).is_err());
    }

    /// A small checkpoint's tensors packed as the recogniser's are (values,
    /// a weighted and a plain 4-bit matrix, weighted 5- and 6-bit ones, an
    /// 8-bit and a half one), written to a file and read back: the same
    /// sizes, tensors and vocabulary.
    #[test]
    fn a_packed_checkpoint_reads_back_from_its_file_as_packed() {
        let mut state = 0x9e37_79b9u32;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0 - 0.5)
                .collect()
        };
        let statistics = quant::Statistics {
            matrices: ["a.w", "e.w", "f.w"]
                .map(|n| (n.into(), 4, (0..64).map(|c| 1.0 + c as f32).collect()))
                .to_vec(),
        };
        let bits = |name: &str| match name {
            "c.w" => 8,
            "d.w" => 16,
            "e.w" => 5,
            "f.w" => 6,
            _ => 4,
        };
        let shaped = [
            ("conv1.w", values(27), Some((3, 9))),
            ("a.b", values(3), None),
            ("a.w", values(8 * 64), Some((8, 64))),
            ("b.w", values(4 * 32), Some((4, 32))),
            ("c.w", values(2 * 64), Some((2, 64))),
            ("d.w", values(2 * 32), Some((2, 32))),
            ("e.w", values(3 * 64), Some((3, 64))),
            ("f.w", values(3 * 64), Some((3, 64))),
        ];
        let tensors: Vec<(String, Tensor)> = (shaped.iter())
            .map(|(name, v, shape)| {
                let t = packed(name, v, *shape, &bits, Some(&statistics)).unwrap();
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
                Some(Shape::Matrix(3, 64)),
                Some(Shape::Matrix(3, 64)),
            ]
        );
        let format = |k: usize| match &tensors[k].1 {
            Tensor::Matrix { format, .. } => Some(*format),
            Tensor::Values(_) => None,
        };
        assert_eq!(
            (2..8).map(format).collect::<Vec<_>>(),
            [
                Format::Q4,
                Format::Q4,
                Format::Q8,
                Format::F16,
                Format::Q5,
                Format::Q6
            ]
            .map(Some)
        );
        // Weighted by its statistics: not the plain fit.
        let Tensor::Matrix { data, .. } = &tensors[2].1 else {
            unreachable!()
        };
        assert_ne!(data, &Format::Q4.hold(&shaped[2].1, (8, 64), None));
        assert!(packed("x.w", &shaped[3].1, Some((4, 32)), &|_| 7, None).is_err());
        let vocab = text::Vocab::parse(
            r#"{"h": 0, "Ġi": 1}"#,
            r#"{"added_tokens_decoder": {"2": {"content": "<|im_end|>", "special": true}}}"#,
        )
        .unwrap();
        let model = PackedModel {
            dims: tiny(),
            tensors,
            vocab: vocab.clone(),
        };
        let dir = std::env::temp_dir().join(format!("jodel-packed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("small.jdlasr");
        model.write(&file).unwrap();
        let back = PackedModel::from_bytes(&std::fs::read(&file).unwrap());
        let dims = PackedModel::dims_of(&file);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(dims, Ok(tiny()));
        let back = back.unwrap();
        assert_eq!(back.tensors, model.tensors);
        assert_eq!(back.dims, model.dims);
        assert_eq!(back.vocab, vocab);
        assert_eq!(back.vocab.decode(&[0, 1, 2]), "h i");
        let expected: Vec<(String, Shape)> = (shaped.iter())
            .zip(&kinds)
            .map(|((name, ..), k)| ((*name).to_owned(), k.unwrap()))
            .collect();
        assert_eq!(back.check_shapes(&expected), Ok(()));
    }

    /// What the recogniser's tensors must be: exactly the expected ones,
    /// one missing, one more, one of another shape or with words missing
    /// refused. The real list follows the sizes: the 0.6B's and the 1.7B's,
    /// tied: the head alone, untied: the embeddings too.
    #[test]
    fn tensors_not_the_recognisers_are_refused() {
        let q = |rows: usize| Tensor::Matrix {
            format: Format::Q6,
            rows,
            cols: 32,
            data: vec![0; rows * Format::Q6.group_words()],
        };
        let expected = vec![
            ("embed".to_owned(), Shape::Matrix(2, 32)),
            ("head".to_owned(), Shape::Matrix(2, 32)),
            ("norm".to_owned(), Shape::Values(4)),
        ];
        let model = |tensors: Vec<(&str, Tensor)>| PackedModel {
            dims: tiny(),
            tensors: tensors
                .into_iter()
                .map(|(n, t)| (n.to_owned(), t))
                .collect(),
            vocab: text::Vocab::from_bytes(&[]).unwrap(),
        };
        let norm = || Tensor::Values(vec![0.0; 4]);
        assert!(
            model(vec![("embed", q(2)), ("head", q(2)), ("norm", norm())])
                .check_shapes(&expected)
                .is_ok()
        );
        for bad in [
            vec![("embed", q(2)), ("norm", norm())],
            vec![("head", q(2)), ("norm", norm())],
            vec![("embed", q(2))],
            vec![("norm", norm())],
            vec![("embed", q(2)), ("norm", norm()), ("more", norm())],
            vec![("embed", q(3)), ("norm", norm())],
            vec![("embed", q(2)), ("norm", Tensor::Values(vec![0.0; 3]))],
            vec![
                (
                    "embed",
                    Tensor::Matrix {
                        format: Format::Q6,
                        rows: 2,
                        cols: 32,
                        data: vec![0; 2 * Format::Q4.group_words()],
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
        let config = super::super::dims::tests::config;
        let small = Dims::from_config(&config((896, 14, 3584, 18), (1024, 3072, 28))).unwrap();
        let large = Dims::from_config(&config((1024, 16, 4096, 24), (2048, 6144, 28))).unwrap();
        let shapes = recogniser_shapes(&small);
        assert_eq!(shapes.len(), weights::checkpoint_tensors(&small).len());
        assert!(shapes.contains(&("conv1.w".to_owned(), Shape::Values(480 * 9))));
        assert!(shapes.contains(&("head".to_owned(), Shape::Matrix(151_936, 1024))));
        assert!(
            !shapes.iter().any(|(n, _)| n == "embed"),
            "tied: the head alone"
        );
        let untied = Dims {
            tied: false,
            ..small
        };
        assert!(recogniser_shapes(&untied).iter().any(|(n, _)| n == "embed"));
        assert!(shapes.contains(&("conv_out.w".to_owned(), Shape::Matrix(896, 7680))));
        let shapes = recogniser_shapes(&large);
        assert!(shapes.contains(&("conv_out.w".to_owned(), Shape::Matrix(1024, 7680))));
        assert!(shapes.contains(&("enc23.up.w".to_owned(), Shape::Matrix(4096, 1024))));
        assert!(shapes.contains(&("dec27.gate_up.w".to_owned(), Shape::Matrix(12_288, 2048))));
        assert!(shapes.contains(&("head".to_owned(), Shape::Matrix(151_936, 2048))));
    }

    /// A made-up recogniser's tensors (f32), as a checkpoint's.
    struct MadeUp(Vec<(String, Vec<usize>, Vec<u8>)>);

    static F32: jodel_tensors::DType = jodel_tensors::DType::F32;

    impl jodel_tensors::Tensors for MadeUp {
        fn raw(&self, name: &str) -> Result<(&jodel_tensors::DType, &[usize], &[u8]), String> {
            let (_, shape, bytes) = self
                .0
                .iter()
                .find(|t| t.0 == name)
                .ok_or(format!("no {name}"))?;
            Ok((&F32, shape, bytes))
        }

        fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
            let (_, have, bytes) = self
                .0
                .iter()
                .find(|t| t.0 == name)
                .ok_or(format!("no {name}"))?;
            assert_eq!(have, shape, "{name}");
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        }
    }

    /// The player's recipe ([`quant::shipped_bits`]) on a small recogniser
    /// of random weights: each matrix packed at the bits it gives (the head
    /// at 4, the rest at 5; tied, the embeddings not kept), and the
    /// processor's weights rounded by the same recipe (the embeddings as
    /// the head) exactly the packed values.
    #[test]
    fn the_players_recipe_packs_and_rounds_alike() {
        let d = tiny();
        let mut state = 0x1234_5678u32;
        let mut next = move || (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0 - 0.5;
        let made = MadeUp(
            super::super::checkpoint_shapes(&d)
                .into_iter()
                .map(|(name, shape)| {
                    let n: usize = shape.iter().product();
                    let bytes = (0..n).flat_map(|_| next().to_le_bytes()).collect();
                    (name, shape, bytes)
                })
                .collect(),
        );
        let vocab = text::Vocab::from_bytes(&[]).unwrap();
        let bits = quant::shipped_bits;
        let packed =
            PackedModel::from_tensors(&made, d, vocab.clone(), bits, None, |_, _| {}).unwrap();
        assert!(packed.tensors.iter().all(|(name, _)| name != "embed"));
        let matrix = |want: &str| {
            packed.tensors.iter().find_map(|(name, t)| match t {
                Tensor::Matrix {
                    format,
                    rows,
                    cols,
                    data,
                } if name == want => {
                    let mut values = vec![0.0f32; rows * cols];
                    for r in 0..*rows {
                        format.row(data, *cols, r, &mut values[r * cols..][..*cols]);
                    }
                    Some((*format, values))
                }
                _ => None,
            })
        };
        for (name, t) in &packed.tensors {
            if let Tensor::Matrix { format, .. } = t {
                assert_eq!(*format, Format::of_bits(bits(name)).unwrap(), "{name}");
            }
        }
        use jodel_tensors::Tensors as _;
        let (head_format, head) = matrix("head").unwrap();
        assert_eq!(head_format, Format::Q4);
        let mut expected_head = made
            .get("thinker.model.embed_tokens.weight", &[d.vocab, d.dim])
            .unwrap();
        quant::round_groups(&mut expected_head, bits("head"), quant::GROUP, false);
        assert_eq!(expected_head, head);
        let (_, conv_out) = matrix("conv_out.w").unwrap();
        let raw_conv_out = made
            .get(
                "thinker.audio_tower.conv_out.weight",
                &[d.enc_dim, d.conv * super::super::BANDS],
            )
            .unwrap();
        let mut expected_conv_out = super::super::band_major(&raw_conv_out, d.conv);
        quant::round_groups(
            &mut expected_conv_out,
            bits("conv_out.w"),
            quant::GROUP,
            false,
        );
        assert_eq!(expected_conv_out, conv_out);
    }
}
