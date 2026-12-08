//! An ONNX model's graph as its file holds it ([`OnnxFile`]): the nodes in
//! their order (each one's operator and the values it takes and gives) and
//! the initializers (the weights) by name. Nothing in the graph is run.
//!
//! The file is protocol buffers: each field a key (its number and wire
//! type, a varint), then a varint, eight or four bytes, or a length and
//! that many bytes (a string, packed numbers or a message inside). Only
//! the fields read here are looked into; the rest are passed over. The
//! messages read: the model (its graph, field 7), the graph (its nodes,
//! field 1, and initializers, field 5), a node (its inputs 1, outputs 2
//! and operator 4) and a tensor (its dimensions 1, type 2, floats 4,
//! 64-bit integers 7, name 8 and bytes 9). A graph inside an attribute
//! (a branch, a loop's body) is not read. Every length is checked against
//! the bytes left, so a cut or crafted file is an error, never a panic.

use std::collections::HashMap;
use std::path::Path;

use crate::half::{bf16_to_f32, f16_to_f32};
use crate::{DType, Tensors};

/// One node of the graph: its operator (`Conv`, `Relu`, ...) and the names
/// of the values it takes and gives, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// One initializer: its type, shape and values' bytes (little-endian).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Initializer {
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// An ONNX model's nodes and initializers.
pub struct OnnxFile {
    nodes: Vec<Node>,
    initializers: HashMap<String, Initializer>,
}

impl OnnxFile {
    /// The model at `path`.
    pub fn open(path: &Path) -> Result<OnnxFile, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        OnnxFile::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The model in `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<OnnxFile, String> {
        let mut graph = None;
        for field in Fields::new(bytes) {
            if let (7, Value::Bytes(b)) = field? {
                graph = Some(b);
            }
        }
        let graph = graph.ok_or("not an ONNX model: no graph")?;
        let mut nodes = Vec::new();
        let mut initializers = HashMap::new();
        for field in Fields::new(graph) {
            match field? {
                (1, Value::Bytes(b)) => nodes.push(node(b)?),
                (5, Value::Bytes(b)) => {
                    let (name, t) = tensor(b)?;
                    initializers.insert(name, t);
                }
                _ => {}
            }
        }
        Ok(OnnxFile {
            nodes,
            initializers,
        })
    }

    /// The graph's nodes, in the file's order (the order they run in).
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Whether it has an initializer `name`.
    pub fn has(&self, name: &str) -> bool {
        self.initializers.contains_key(name)
    }

    /// Initializer `name`'s shape.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.initializers.get(name).map(|t| t.shape.as_slice())
    }
}

impl Tensors for OnnxFile {
    fn raw(&self, name: &str) -> Result<(&DType, &[usize], &[u8]), String> {
        let t = (self.initializers.get(name)).ok_or(format!("no initializer {name}"))?;
        Ok((&t.dtype, &t.shape, &t.bytes))
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (dtype, have, raw) = self.raw(name)?;
        if have != shape {
            return Err(format!("{name} is {have:?}, not {shape:?}"));
        }
        fn bits(b: &[u8]) -> u16 {
            u16::from_le_bytes([b[0], b[1]])
        }
        let (size, value): (usize, fn(&[u8]) -> f32) = match dtype {
            DType::F32 => (4, |b| f32::from_le_bytes(b.try_into().unwrap())),
            DType::Bf16 => (2, |b| bf16_to_f32(bits(b))),
            DType::F16 => (2, |b| f16_to_f32(bits(b))),
            other => return Err(format!("{name} is {other:?}, not f32, bf16 or f16")),
        };
        let count = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if count.and_then(|n| n.checked_mul(size)) != Some(raw.len()) {
            return Err(format!(
                "{name} has the wrong length (its data outside the file?)"
            ));
        }
        Ok(raw.chunks_exact(size).map(value).collect())
    }
}

/// A node from its message.
fn node(b: &[u8]) -> Result<Node, String> {
    let mut n = Node {
        op: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    for field in Fields::new(b) {
        match field? {
            (1, Value::Bytes(s)) => n.inputs.push(text(s)?),
            (2, Value::Bytes(s)) => n.outputs.push(text(s)?),
            (4, Value::Bytes(s)) => n.op = text(s)?,
            _ => {}
        }
    }
    Ok(n)
}

/// A tensor's name and values from its message. Its values are its raw
/// bytes where it has them, else its floats or 64-bit integers.
fn tensor(b: &[u8]) -> Result<(String, Initializer), String> {
    let mut name = String::new();
    let mut shape = Vec::new();
    let mut kind = 0;
    let mut raw = None;
    let mut floats = Vec::new();
    let mut longs = Vec::new();
    let dim = |v: u64| usize::try_from(v).map_err(|_| "a dimension past what fits".to_owned());
    for field in Fields::new(b) {
        match field? {
            (1, Value::Int(v)) => shape.push(dim(v)?),
            (1, Value::Bytes(packed)) => {
                let mut at = 0;
                while at < packed.len() {
                    shape.push(dim(varint(packed, &mut at)?)?);
                }
            }
            (2, Value::Int(v)) => kind = v,
            (4, Value::Bytes(packed)) => {
                if packed.len() % 4 != 0 {
                    return Err("packed floats that are not whole".into());
                }
                floats.extend_from_slice(packed);
            }
            (4, Value::Fixed32(f)) => floats.extend_from_slice(&f),
            (7, Value::Int(v)) => longs.extend_from_slice(&v.to_le_bytes()),
            (7, Value::Bytes(packed)) => {
                let mut at = 0;
                while at < packed.len() {
                    longs.extend_from_slice(&varint(packed, &mut at)?.to_le_bytes());
                }
            }
            (8, Value::Bytes(s)) => name = text(s)?,
            (9, Value::Bytes(r)) => raw = Some(r.to_vec()),
            _ => {}
        }
    }
    let dtype = match kind {
        1 => DType::F32,
        10 => DType::F16,
        16 => DType::Bf16,
        6 => DType::Other("I32".into()),
        7 => DType::Other("I64".into()),
        11 => DType::Other("F64".into()),
        other => DType::Other(format!("ONNX type {other}")),
    };
    let bytes = raw.unwrap_or(if dtype == DType::F32 { floats } else { longs });
    Ok((
        name,
        Initializer {
            dtype,
            shape,
            bytes,
        },
    ))
}

fn text(b: &[u8]) -> Result<String, String> {
    String::from_utf8(b.to_vec()).map_err(|_| "a name that is not UTF-8".into())
}

/// A field's value as its wire type gives it.
enum Value<'a> {
    /// A varint.
    Int(u64),
    /// Eight bytes.
    Fixed64,
    /// Four bytes.
    Fixed32([u8; 4]),
    /// A length and that many bytes.
    Bytes(&'a [u8]),
}

/// The varint at `at` in `b`, `at` moved past it.
fn varint(b: &[u8], at: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let c = *b.get(*at).ok_or("a message cut short")?;
        *at += 1;
        v |= u64::from(c & 0x7f) << shift;
        if c < 0x80 {
            return Ok(v);
        }
    }
    Err("a varint longer than ten bytes".into())
}

/// A message's fields in order: each one's number and value.
struct Fields<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    fn new(b: &'a [u8]) -> Fields<'a> {
        Fields { b, at: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len());
        let s = &self.b[self.at..end.ok_or("a message cut short")?];
        self.at += n;
        Ok(s)
    }

    fn field(&mut self) -> Result<(u64, Value<'a>), String> {
        let key = varint(self.b, &mut self.at)?;
        let value = match key & 7 {
            0 => Value::Int(varint(self.b, &mut self.at)?),
            1 => {
                self.take(8)?;
                Value::Fixed64
            }
            2 => {
                let n = varint(self.b, &mut self.at)?;
                let n = usize::try_from(n).map_err(|_| "a length past what fits")?;
                Value::Bytes(self.take(n)?)
            }
            5 => Value::Fixed32(self.take(4)?.try_into().unwrap()),
            wire => return Err(format!("a field of wire type {wire}, not read here")),
        };
        Ok((key >> 3, value))
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>), String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.at >= self.b.len() {
            return None;
        }
        let field = self.field();
        if field.is_err() {
            // Nothing after a broken field is read.
            self.at = self.b.len();
        }
        Some(field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    /// Field `num` holding `body` (length-delimited).
    fn bytes_field(num: u64, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        put_varint(&mut out, num << 3 | 2);
        put_varint(&mut out, body.len() as u64);
        out.extend_from_slice(body);
        out
    }

    fn int_field(num: u64, v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        put_varint(&mut out, num << 3);
        put_varint(&mut out, v);
        out
    }

    /// A node's message (its fields; the graph holds it as field 1).
    fn node_message(op: &str, inputs: &[&str], output: &str) -> Vec<u8> {
        let mut n: Vec<u8> = inputs
            .iter()
            .flat_map(|i| bytes_field(1, i.as_bytes()))
            .collect();
        n.extend(bytes_field(2, output.as_bytes()));
        n.extend(bytes_field(3, b"a name"));
        n.extend(bytes_field(4, op.as_bytes()));
        n
    }

    /// A model of two nodes and three initializers: one as raw bytes, one
    /// as packed floats (its dimensions one by one), one of integers.
    fn model() -> Vec<u8> {
        let floats: Vec<u8> = [1.5f32, -2.0, 0.25, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut w = Vec::new();
        let mut dims = Vec::new();
        put_varint(&mut dims, 2);
        put_varint(&mut dims, 2);
        w.extend(bytes_field(1, &dims));
        w.extend(int_field(2, 1));
        w.extend(bytes_field(8, b"w"));
        w.extend(bytes_field(9, &floats));
        let mut b = int_field(1, 2);
        b.extend(int_field(2, 1));
        b.extend(bytes_field(4, &floats[..8]));
        b.extend(bytes_field(8, b"b"));
        let mut s = int_field(1, 1);
        s.extend(int_field(2, 7));
        s.extend(bytes_field(7, &[3]));
        s.extend(bytes_field(8, b"shape"));
        let mut graph = bytes_field(1, &node_message("Conv", &["x", "w", "b"], "y"));
        graph.extend(bytes_field(1, &node_message("Relu", &["y"], "z")));
        graph.extend(bytes_field(5, &w));
        graph.extend(bytes_field(5, &b));
        graph.extend(bytes_field(5, &s));
        graph.extend(bytes_field(2, b"graph name"));
        let mut m = int_field(1, 8); // the IR version
        m.extend(bytes_field(7, &graph));
        m
    }

    #[test]
    fn a_model_s_nodes_and_weights_are_read() {
        let m = OnnxFile::parse(&model()).unwrap();
        let ops: Vec<(&str, usize)> = (m.nodes().iter())
            .map(|n| (n.op.as_str(), n.inputs.len()))
            .collect();
        assert_eq!(ops, [("Conv", 3), ("Relu", 1)]);
        assert_eq!(m.nodes()[0].inputs, ["x", "w", "b"]);
        assert_eq!(m.nodes()[1].outputs, ["z"]);
        assert_eq!(m.get("w", &[2, 2]).unwrap(), [1.5, -2.0, 0.25, 4.0]);
        assert_eq!(m.get("b", &[2]).unwrap(), [1.5, -2.0]);
        assert_eq!(m.shape("shape"), Some(&[1][..]));
        let (dtype, _, bytes) = m.raw("shape").unwrap();
        assert_eq!(
            (dtype, bytes),
            (&DType::Other("I64".into()), &3u64.to_le_bytes()[..])
        );
        assert!(m.get("shape", &[1]).is_err());
        assert!(m.get("w", &[4]).is_err());
        assert!(!m.has("x"));
    }

    #[test]
    fn a_cut_or_broken_model_is_an_error() {
        let whole = model();
        for cut in [1, 5, whole.len() / 2, whole.len() - 1] {
            assert!(OnnxFile::parse(&whole[..cut]).is_err(), "{cut}");
        }
        assert!(OnnxFile::parse(&[]).is_err());
        // A length past the end, and a varint that never ends.
        assert!(OnnxFile::parse(&[0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f]).is_err());
        let mut endless = vec![0x08];
        endless.extend([0xff; 11]);
        assert!(OnnxFile::parse(&endless).is_err());
        // Nothing but a version: no graph.
        assert!(OnnxFile::parse(&[0x08, 0x08]).is_err());
        // A wire type that is not read.
        assert!(OnnxFile::parse(&[0x0b]).is_err());
    }
}
