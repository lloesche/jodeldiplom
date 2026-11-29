//! A part's weights as they go to the GPU ([`Packing`]): matrices placed
//! in buffers of words (FP8 bytes as the checkpoint holds them, bf16 two a
//! word), with their scales, biases and other f32 tensors beside them; then
//! uploaded ([`Packing::upload`]). The same packing with no checkpoint
//! ([`Source::Shapes`]) places everything without reading anything: what a
//! part takes before it is loaded is what it takes once loaded.

use std::cell::OnceCell;
use std::ops::Range;
use std::rc::Rc;

use jodel_tensors::{DType, Tensors};

use super::gpu::{whole_vectors, Gpu, Loaded};
use super::plan::{Buf, Format, Mat};

/// The most bytes in one buffer of matrices.
const MOST: u64 = 1 << 30;

/// Where a part's tensors are read from: a checkpoint, or none (their
/// shapes alone: no bytes, and values of zeros).
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    Checkpoint(&'a dyn Tensors),
    Shapes,
}

impl<'a> Source<'a> {
    /// Tensor `name`'s bytes, its type and shape checked (none from shapes
    /// alone).
    pub(crate) fn bytes(
        self,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Option<&'a [u8]>, String> {
        let Source::Checkpoint(t) = self else {
            return Ok(None);
        };
        let (d, s, bytes) = t.raw(name)?;
        if *d != dtype || s != shape {
            return Err(format!("{name} is {d:?} {s:?}, not {dtype:?} {shape:?}"));
        }
        Ok(Some(bytes))
    }

    /// Tensor `name` (`len` values) as f32s (zeros from shapes alone).
    pub(crate) fn get(self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        match self {
            Source::Checkpoint(t) => t.get(name, &[len]),
            Source::Shapes => Ok(vec![0.0; len]),
        }
    }

    /// A one-value tensor `name` (zero from shapes alone).
    pub(crate) fn scalar(self, name: &str) -> Result<f32, String> {
        match self {
            Source::Checkpoint(t) => Ok(t.get(name, &[])?[0]),
            Source::Shapes => Ok(0.0),
        }
    }
}

/// Weights' bytes as they go up: borrowed from the checkpoint as read,
/// laid out anew on the processor, or rows of a matrix made only as it
/// goes up ([`Later`]).
pub(crate) enum Bytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
    Later(Rc<Later<'a>>, Range<usize>),
}

impl<'a> Bytes<'a> {
    /// How many bytes.
    pub(crate) fn len(&self) -> usize {
        match self {
            Bytes::Borrowed(b) => b.len(),
            Bytes::Owned(b) => b.len(),
            Bytes::Later(_, r) => r.len(),
        }
    }

    /// The bytes `range` of these: borrowed where they are, the same
    /// matrix's where it is made later, copied where they are their own.
    pub(crate) fn range(&self, range: Range<usize>) -> Bytes<'a> {
        match self {
            Bytes::Borrowed(b) => Bytes::Borrowed(&b[range]),
            Bytes::Owned(b) => Bytes::Owned(b[range].to_vec()),
            Bytes::Later(m, at) => {
                Bytes::Later(m.clone(), at.start + range.start..at.start + range.end)
            }
        }
    }

    /// `f` of the bytes (a matrix made later made now, where it is not yet).
    pub(crate) fn with<T>(&self, f: impl FnOnce(&[u8]) -> T) -> T {
        match self {
            Bytes::Borrowed(b) => f(b),
            Bytes::Owned(b) => f(b),
            Bytes::Later(m, r) => f(&m.bytes()[r.clone()]),
        }
    }
}

/// An FP8 matrix made only as it goes up (a house style's merge:
/// [`super::style::Style`]): made when the first of its pieces is written
/// ([`Packing::upload`]), its bytes let go once the last is, so the
/// processor holds one such matrix at a time, never all of them; its
/// scales (a few thousand) kept until the f32 tensors go up after the
/// matrices.
pub(crate) struct Later<'a> {
    /// Its bytes and its scale for each 64 rows and 128 values.
    make: Box<dyn Fn() -> (Vec<u8>, Vec<f32>) + 'a>,
    k: usize,
    bytes: OnceCell<Vec<u8>>,
    scales: Rc<OnceCell<Vec<f32>>>,
}

impl<'a> Later<'a> {
    /// The FP8 matrix `n × k` that `make` makes (its bytes and its scales)
    /// as it goes up: its scales none until then.
    pub(crate) fn fp8(
        (n, k): (usize, usize),
        make: impl Fn() -> (Vec<u8>, Vec<f32>) + 'a,
    ) -> Fp8<'a> {
        let later = Later {
            make: Box::new(make),
            k,
            bytes: OnceCell::new(),
            scales: Rc::new(OnceCell::new()),
        };
        Fp8 {
            bytes: Some(Bytes::Later(Rc::new(later), 0..n * k)),
            n,
            k,
            scales: vec![0.0; n / 64 * k.div_ceil(128)],
        }
    }

    /// Its bytes, made now where they are not yet (its scales with them).
    fn bytes(&self) -> &[u8] {
        self.bytes.get_or_init(|| {
            let (bytes, scales) = (self.make)();
            self.scales.get_or_init(|| scales);
            bytes
        })
    }

    /// Its bytes and scales, made now where they are not yet.
    #[cfg(test)]
    pub(crate) fn made(&self) -> (&[u8], &[f32]) {
        let bytes = self.bytes();
        (bytes, self.scales.get().expect("made with the bytes"))
    }
}

/// The scales of a placed matrix made later ([`Later`]): for each of its
/// pieces, its matrix's scales, its `k` and the piece's bytes in it; set
/// into the f32 tensors at their offset once the matrices are up.
type LaterScales = Vec<(Rc<OnceCell<Vec<f32>>>, usize, Range<usize>)>;

/// An FP8 matrix as the checkpoint holds it (its bytes borrowed), or as a
/// house style merges it (made as it goes up: [`super::style::Style`]): `n`
/// rows of `k` bytes (none from shapes alone), and a scale for each 64
/// rows and 128 values of a row (`n / 64 × ⌈k / 128⌉`).
pub(crate) struct Fp8<'a> {
    pub(crate) bytes: Option<Bytes<'a>>,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) scales: Vec<f32>,
}

impl<'a> Fp8<'a> {
    /// `name.weight` (`n × k`) with its one scale `name.weight_scale`
    /// (BFL's checkpoints).
    pub(crate) fn per_tensor(
        src: Source<'a>,
        name: &str,
        (n, k): (usize, usize),
    ) -> Result<Fp8<'a>, String> {
        let bytes = fp8_bytes(src, &format!("{name}.weight"), (n, k))?;
        let scale = src.scalar(&format!("{name}.weight_scale"))?;
        Ok(Fp8 {
            bytes,
            n,
            k,
            scales: vec![scale; n / 64 * k.div_ceil(128)],
        })
    }

    /// `name.weight` (`n × k`) with its scales per block of 128 × 128
    /// (`name.weight_scale_inv`: Qwen's FP8 checkpoints).
    pub(crate) fn per_block(
        src: Source<'a>,
        name: &str,
        (n, k): (usize, usize),
    ) -> Result<Fp8<'a>, String> {
        let bytes = fp8_bytes(src, &format!("{name}.weight"), (n, k))?;
        let kb = k.div_ceil(128);
        let blocks = match src {
            Source::Checkpoint(t) => {
                t.get(&format!("{name}.weight_scale_inv"), &[n.div_ceil(128), kb])?
            }
            Source::Shapes => vec![0.0; n.div_ceil(128) * kb],
        };
        let scales = (0..n / 64)
            .flat_map(|g| blocks[g / 2 * kb..(g / 2 + 1) * kb].iter().copied())
            .collect();
        Ok(Fp8 {
            bytes,
            n,
            k,
            scales,
        })
    }

    /// Rows `from..from + n` (multiples of 64), none copied.
    pub(crate) fn rows(&self, from: usize, n: usize) -> Fp8<'a> {
        let kb = self.k.div_ceil(128);
        Fp8 {
            bytes: (self.bytes.as_ref()).map(|b| b.range(from * self.k..(from + n) * self.k)),
            n,
            k: self.k,
            scales: self.scales[from / 64 * kb..(from + n) / 64 * kb].to_vec(),
        }
    }
}

fn fp8_bytes<'a>(
    src: Source<'a>,
    name: &str,
    (n, k): (usize, usize),
) -> Result<Option<Bytes<'a>>, String> {
    if !n.is_multiple_of(64) || !k.is_multiple_of(32) {
        return Err(format!(
            "{name}: {n} × {k} is not in rows of 64 and values of 32"
        ));
    }
    Ok(src
        .bytes(name, DType::F8E4M3, &[n, k])?
        .map(Bytes::Borrowed))
}

/// A buffer's pieces: each one's offset and bytes (none from
/// shapes alone). A matrix made of several tensors' rows (stacked, or
/// in pairs) is a piece for each run of rows, borrowed from its tensor
/// as read (or made as it goes up, as a house style merges it), not copied
/// into one.
type Pieces<'a> = Vec<(u64, Option<Bytes<'a>>)>;

/// A part's weights before they go up: the matrices' buffers (each its
/// length and its pieces at their offsets), the f32 tensors, and where in
/// them the scales of matrices made later go ([`LaterScales`]).
pub(crate) struct Packing<'a> {
    buffers: Vec<(u64, Pieces<'a>)>,
    pub(crate) small: Vec<f32>,
    later: Vec<(usize, LaterScales)>,
}

impl<'a> Packing<'a> {
    pub(crate) fn new() -> Packing<'a> {
        Packing {
            buffers: Vec::new(),
            small: Vec::new(),
            later: Vec::new(),
        }
    }

    /// `len` bytes (`parts`, where read: whole words each, one after
    /// another) placed in a buffer (16-byte aligned): its buffer and its
    /// first vector of four words.
    fn place(&mut self, len: usize, parts: Option<Vec<Bytes<'a>>>) -> (Buf, usize) {
        debug_assert!(parts
            .as_ref()
            .is_none_or(|p| p.iter().map(|d| d.len()).sum::<usize>() == len));
        let room = (len as u64).next_multiple_of(16);
        if self.buffers.last().is_none_or(|b| b.0 + room > MOST) {
            self.buffers.push((0, Vec::new()));
        }
        let i = self.buffers.len() - 1;
        let b = &mut self.buffers[i];
        let at = b.0;
        b.0 += room;
        match parts {
            Some(parts) => {
                let mut to = at;
                for part in parts {
                    // A part's last word is padded with zeros as it goes
                    // up (`Upload::write`): it would cover the next part.
                    assert!(part.len().is_multiple_of(4), "a part of a matrix");
                    let n = part.len() as u64;
                    b.1.push((to, Some(part)));
                    to += n;
                }
            }
            None => b.1.push((at, None)),
        }
        (Buf::W(i as u8), (at / 16) as usize)
    }

    /// f32s into `small` (from a multiple of 4): their offset.
    pub(crate) fn vector(&mut self, values: &[f32]) -> usize {
        let at = self.small.len().next_multiple_of(4);
        self.small.resize(at, 0.0);
        self.small.extend_from_slice(values);
        at
    }

    /// A bf16 tensor of `len` values into `small` as f32s.
    pub(crate) fn bf16_vector(
        &mut self,
        src: Source<'a>,
        name: &str,
        len: usize,
    ) -> Result<usize, String> {
        let v = src.get(name, len)?;
        Ok(self.vector(&v))
    }

    /// FP8 bytes (`n` rows of `k`, in parts one after another) with their
    /// scales, placed; those of parts made later ([`Later`]: all or none)
    /// their own matrices' rows', set as they go up.
    fn fp8_placed(
        &mut self,
        bytes: Option<Vec<Bytes<'a>>>,
        (n, k): (usize, usize),
        scales: &[f32],
    ) -> Mat {
        let scales = self.vector(scales);
        let later: LaterScales = (bytes.iter().flatten())
            .filter_map(|b| match b {
                Bytes::Later(m, rows) => Some((m.scales.clone(), m.k, rows.clone())),
                _ => None,
            })
            .collect();
        if !later.is_empty() {
            assert_eq!(
                later.len(),
                bytes.as_ref().map_or(0, Vec::len),
                "made later whole"
            );
            self.later.push((scales, later));
        }
        let (buf, at) = self.place(n * k, bytes);
        Mat {
            buf,
            at,
            n,
            k,
            ldw: k,
            format: Format::Fp8 {
                scales,
                per_row_group: k.div_ceil(128),
            },
            bias: None,
        }
    }

    /// An FP8 matrix as it is.
    pub(crate) fn fp8(&mut self, w: Fp8<'a>) -> Mat {
        let bytes = w.bytes.map(|b| vec![b]);
        self.fp8_placed(bytes, (w.n, w.k), &w.scales)
    }

    /// FP8 matrices of the same width, one under another.
    pub(crate) fn fp8_stack(&mut self, parts: Vec<Fp8<'a>>) -> Mat {
        let k = parts[0].k;
        assert!(parts.iter().all(|p| p.k == k));
        let n = parts.iter().map(|p| p.n).sum();
        let scales: Vec<f32> = parts
            .iter()
            .flat_map(|p| p.scales.iter().copied())
            .collect();
        let bytes = (parts.into_iter())
            .map(|p| p.bytes)
            .collect::<Option<Vec<_>>>();
        self.fp8_placed(bytes, (n, k), &scales)
    }

    /// Gates and their ups (two FP8 matrices of the same shape) as one, 64
    /// rows of gates then their 64 ups (SwiGLU's pairs: `Tail::SwiGlu`), a
    /// piece of each for each 64 rows.
    pub(crate) fn fp8_pairs(&mut self, gate: &Fp8<'a>, up: &Fp8<'a>) -> Mat {
        assert!(gate.n == up.n && gate.k == up.k);
        let (n, k) = (gate.n, gate.k);
        let kb = k.div_ceil(128);
        let mut scales = Vec::with_capacity(2 * gate.scales.len());
        for g in 0..n / 64 {
            for part in [gate, up] {
                scales.extend_from_slice(&part.scales[g * kb..(g + 1) * kb]);
            }
        }
        let bytes = (gate.bytes.as_ref())
            .zip(up.bytes.as_ref())
            .map(|(gate, up)| {
                (0..n / 64)
                    .flat_map(|g| [gate, up].map(|b| b.range(g * 64 * k..(g + 1) * 64 * k)))
                    .collect()
            });
        self.fp8_placed(bytes, (2 * n, k), &scales)
    }

    /// A bf16 matrix (`n × k`, k a multiple of 32) as it is.
    pub(crate) fn bf16(
        &mut self,
        src: Source<'a>,
        name: &str,
        (n, k): (usize, usize),
    ) -> Result<Mat, String> {
        assert_eq!(k % 32, 0);
        let bytes = src.bytes(name, DType::Bf16, &[n, k])?;
        let (buf, at) = self.place(n * k * 2, bytes.map(|b| vec![Bytes::Borrowed(b)]));
        Ok(Mat {
            buf,
            at,
            n,
            k,
            ldw: k,
            format: Format::Bf16,
            bias: None,
        })
    }

    /// A convolution's weight (`[cout][cin][size][size]`, bf16) as rows of
    /// taps, each tap's channels padded to `cin_pad`, the rows padded to a
    /// multiple of 32 (zeros); its bias (`name.bias`) into `small`.
    pub(crate) fn conv(
        &mut self,
        src: Source<'a>,
        name: &str,
        (cin, cout, size): (usize, usize, usize),
        cin_pad: usize,
    ) -> Result<Mat, String> {
        let raw = src.bytes(
            &format!("{name}.weight"),
            DType::Bf16,
            &[cout, cin, size, size],
        )?;
        let k = size * size * cin_pad;
        let ldw = k.next_multiple_of(32);
        let out = raw.map(|raw| {
            let mut out = vec![0u8; cout * ldw * 2];
            for o in 0..cout {
                for i in 0..cin {
                    for tap in 0..size * size {
                        let from = ((o * cin + i) * size * size + tap) * 2;
                        let to = (o * ldw + tap * cin_pad + i) * 2;
                        out[to..to + 2].copy_from_slice(&raw[from..from + 2]);
                    }
                }
            }
            vec![Bytes::Owned(out)]
        });
        let bias = self.bf16_vector(src, &format!("{name}.bias"), cout)?;
        let (buf, at) = self.place(cout * ldw * 2, out);
        Ok(Mat {
            buf,
            at,
            n: cout,
            k,
            ldw,
            format: Format::Bf16,
            bias: Some(bias),
        })
    }

    /// A linear layer (`name.weight` `[n][k]` bf16, `name.bias`) as a 1 × 1
    /// convolution.
    pub(crate) fn linear(
        &mut self,
        src: Source<'a>,
        name: &str,
        (k, n): (usize, usize),
    ) -> Result<Mat, String> {
        let mut m = self.bf16(src, &format!("{name}.weight"), (n, k))?;
        m.bias = Some(self.bf16_vector(src, &format!("{name}.bias"), n)?);
        Ok(m)
    }

    /// The bytes it takes on the GPU: its buffers of matrices and its f32
    /// tensors ([`Loaded::bytes`] once uploaded).
    pub(crate) fn bytes(&self) -> u64 {
        let whole = |floats: usize| (whole_vectors(floats).max(1) * 4) as u64;
        (self.buffers.iter())
            .map(|b| whole((b.0 / 4) as usize))
            .sum::<u64>()
            + whole(self.small.len())
    }

    /// Everything on the GPU (writes sent a few hundred MB at a time), each
    /// piece let go once written (a matrix made as it goes up, [`Later`],
    /// with its last piece); an error for a packing of shapes alone.
    pub(crate) fn upload(self, label: &str) -> Result<Loaded, String> {
        let gpu = Gpu::shared()?;
        let program = &gpu.program;
        let total = self.bytes();
        let Packing {
            buffers,
            small: mut values,
            later,
        } = self;
        let (matrices, small) = crate::engine::guarded(&program.device, || {
            let mut upload = program.upload(total);
            let mut matrices = Vec::new();
            for (i, (len, pieces)) in buffers.into_iter().enumerate() {
                let words = whole_vectors((len / 4) as usize);
                let b = upload.storage(&format!("{label} matrices {i}"), words, true)?;
                for (at, data) in pieces {
                    let data = data.ok_or("weights of shapes alone")?;
                    data.with(|d| upload.write(&b, at, d))?;
                }
                matrices.push(b);
            }
            set_later_scales(&mut values, &later);
            let words = whole_vectors(values.len().max(1));
            let small = upload.storage(&format!("{label} tensors"), words, true)?;
            upload.write(&small, 0, &crate::engine::bytes(&values))?;
            upload.finish()?;
            Ok((matrices, small))
        })?;
        Ok(Loaded {
            gpu,
            matrices,
            small,
        })
    }
}

/// The scales of the matrices made later ([`Later`], all made by now) set
/// into the f32 tensors `values`, each piece's its own rows'.
fn set_later_scales(values: &mut [f32], later: &[(usize, LaterScales)]) {
    for (at, pieces) in later {
        let mut to = *at;
        for (scales, k, bytes) in pieces {
            let scales = scales.get().expect("made as its bytes went up");
            let kb = k.div_ceil(128);
            let rows = bytes.start / k / 64 * kb..bytes.end / k / 64 * kb;
            values[to..to + rows.len()].copy_from_slice(&scales[rows.clone()]);
            to += rows.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use jodel_tensors::SafeTensors;

    use super::super::tests::safetensors;
    use super::*;

    /// The checkpoint's tensors as stored go up as pieces borrowed from it,
    /// each at its place: a matrix as it is, rows of two stacked one under
    /// the other, two in pairs of 64 rows, a bf16 linear layer; their
    /// scales and the bias, as f32s, beside them.
    #[test]
    fn a_parts_tensors_go_up_each_at_its_place() {
        let fp8 = |m: usize| (0..128 * 32).map(|i| (i % m) as u8).collect::<Vec<u8>>();
        let (g, u, l) = (fp8(113), fp8(97), (0..128).map(|i| i as u8).collect());
        let t = SafeTensors::parse(safetensors(&[
            ("g.weight", "F8_E4M3", &[128, 32], g.clone()),
            ("g.weight_scale", "F32", &[], 0.5f32.to_le_bytes().to_vec()),
            ("u.weight", "F8_E4M3", &[128, 32], u.clone()),
            ("u.weight_scale", "F32", &[], 0.25f32.to_le_bytes().to_vec()),
            ("l.weight", "BF16", &[2, 32], l),
            ("l.bias", "BF16", &[2], vec![0x80, 0x3f, 0x00, 0xc0]),
        ]))
        .unwrap();
        let src = Source::Checkpoint(&t);
        let mut p = Packing::new();
        let (gw, uw) = (
            Fp8::per_tensor(src, "g", (128, 32)).unwrap(),
            Fp8::per_tensor(src, "u", (128, 32)).unwrap(),
        );
        p.fp8(gw.rows(0, 128));
        p.fp8_stack(vec![gw.rows(64, 64), uw.rows(0, 64)]);
        p.fp8_pairs(&gw, &uw);
        p.linear(src, "l", (32, 2)).unwrap();
        let rows = |m: &[u8], from: usize| m[from * 32..(from + 64) * 32].to_vec();
        let want: Vec<(u64, Vec<u8>)> = vec![
            (0, g.clone()),
            (4096, rows(&g, 64)),
            (6144, rows(&u, 0)),
            (8192, rows(&g, 0)),
            (10240, rows(&u, 0)),
            (12288, rows(&g, 64)),
            (14336, rows(&u, 64)),
            (16384, t.raw("l.weight").unwrap().2.to_vec()),
        ];
        let [(len, pieces)] = &p.buffers[..] else {
            panic!("one buffer");
        };
        let got: Vec<(u64, Vec<u8>)> = (pieces.iter())
            .map(|(at, b)| (*at, b.as_ref().unwrap().with(<[u8]>::to_vec)))
            .collect();
        assert_eq!((*len, got), (16384 + 128, want));
        assert!(pieces
            .iter()
            .all(|(_, b)| matches!(b, Some(Bytes::Borrowed(_)))));
        let scales = [0.5, 0.5, 0.0, 0.0, 0.5, 0.25, 0.0, 0.0];
        let pairs = [0.5, 0.25, 0.5, 0.25];
        assert_eq!(p.small, [&scales[..], &pairs, &[1.0, -2.0]].concat());
    }

    /// A matrix made as it goes up ([`Later`]) is made once, when its first
    /// piece is written, however its rows are cut into pieces, each piece
    /// its own rows of it, and each placed matrix's scales its own rows'
    /// (gates and ups in pairs as their bytes); none is made while packed.
    #[test]
    fn a_matrix_made_later_is_made_once_and_cut_as_it_is() {
        let made = Cell::new(0);
        let whole: Vec<u8> = (0..256 * 128).map(|i| (i % 251) as u8).collect();
        let w = Later::fp8((256, 128), || {
            made.set(made.get() + 1);
            (whole.clone(), vec![1.0, 2.0, 3.0, 4.0])
        });
        let mut p = Packing::new();
        p.fp8(w.rows(0, 128));
        p.fp8_pairs(&w.rows(128, 64), &w.rows(192, 64));
        drop(w);
        assert_eq!(made.get(), 0, "made while packed");
        let [(_, pieces)] = &p.buffers[..] else {
            panic!("one buffer");
        };
        let got: Vec<u8> = (pieces.iter())
            .flat_map(|(_, b)| b.as_ref().unwrap().with(<[u8]>::to_vec))
            .collect();
        assert_eq!(got, whole);
        assert_eq!(made.get(), 1);
        let mut values = p.small.clone();
        set_later_scales(&mut values, &p.later);
        assert_eq!(values, [1.0, 2.0, 0.0, 0.0, 3.0, 4.0]);
    }
}
