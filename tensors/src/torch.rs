//! A PyTorch checkpoint as `torch.save` writes it ([`TorchFile`]): a ZIP
//! archive, its entries stored (not compressed), holding the pickled object
//! (`<archive>/data.pkl`) and each storage's bytes (`<archive>/data/<key>`).
//!
//! The pickle is read by a small machine that knows the opcodes such files
//! use and builds plain values: dictionaries, lists, tuples, numbers,
//! strings, and tensors (`torch._utils._rebuild_tensor_v2` on a storage
//! named by a persistent id). Nothing is called: the globals it may name
//! are a fixed table (`GLOBALS`), each building a plain value or nothing;
//! any other is an error. The object it builds is walked within a depth
//! and a count of values, so a crafted file is refused, not followed. Every tensor in the object is
//! named by the keys that lead to it, joined by `.` (a checkpoint's
//! `{"model": {"encoder.conv1.weight": ...}}` gives
//! `model.encoder.conv1.weight`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use crate::{Bytes, DType, Tensors};

/// One tensor: its type, shape and strides (in values), and where its
/// storage's bytes are in the file, from its first value.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    dtype: DType,
    shape: Vec<usize>,
    strides: Vec<usize>,
    /// The bytes from the tensor's first value to the end of its storage.
    bytes: std::ops::Range<usize>,
}

impl Entry {
    fn size(&self) -> Option<usize> {
        match self.dtype {
            DType::F32 => Some(4),
            DType::F16 | DType::Bf16 => Some(2),
            DType::F8E4M3 => Some(1),
            DType::Other(ref name) => match name.as_str() {
                "F64" | "I64" => Some(8),
                "I32" => Some(4),
                "I16" => Some(2),
                "U8" | "I8" | "BOOL" => Some(1),
                _ => None,
            },
        }
    }

    /// Number of elements in the tensor, or `None` on overflow.
    fn count(&self) -> Option<usize> {
        self.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
    }

    /// Whether its values lie one after another, in order.
    fn contiguous(&self) -> bool {
        if self.shape.len() != self.strides.len() {
            return false;
        }
        if self.shape.contains(&0) {
            return true;
        }
        let mut want = 1usize;
        for (&d, &s) in self.shape.iter().zip(&self.strides).rev() {
            if d != 1 && s != want {
                return false;
            }
            let Some(next) = want.checked_mul(d) else {
                return false;
            };
            want = next;
        }
        true
    }
}

/// A PyTorch checkpoint's tensors, borrowed from its bytes (mapped).
pub struct TorchFile {
    bytes: Bytes,
    entries: HashMap<String, Entry>,
    /// The tensors' names in the order the pickle holds them.
    order: Vec<String>,
}

impl TorchFile {
    /// The checkpoint at `path`, mapped while this lives.
    pub fn open(path: &Path) -> Result<TorchFile, String> {
        let bytes = Bytes::model(path).map_err(|e| format!("{}: {e}", path.display()))?;
        TorchFile::parse(bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The tensors in `bytes`, a checkpoint as `torch.save` writes it.
    pub fn parse(bytes: impl Into<Bytes>) -> Result<TorchFile, String> {
        let bytes = bytes.into();
        let zip = zip_entries(&bytes)?;
        let pickle_name = (zip.keys())
            .find(|n| n.ends_with("/data.pkl") || n.as_str() == "data.pkl")
            .ok_or("not a PyTorch checkpoint: no data.pkl")?
            .clone();
        let prefix = pickle_name.trim_end_matches("data.pkl").to_owned();
        if let Some(order) = zip.get(&format!("{prefix}byteorder")) {
            if &bytes[order.clone()] != b"little" {
                return Err("a big-endian checkpoint".into());
            }
        }
        let pickle = &bytes[zip[&pickle_name].clone()];
        let root = Machine::default().run(pickle)?;
        let mut found = Vec::new();
        let mut budget = pickle.len().max(1 << 16);
        walk(&root, String::new(), 0, &mut budget, &mut found)?;
        let mut entries = HashMap::new();
        let mut order = Vec::new();
        for (name, t) in found {
            let entry = place(&zip, &prefix, &name, &t)?;
            if entries.insert(name.clone(), entry).is_none() {
                order.push(name);
            }
        }
        Ok(TorchFile {
            bytes,
            entries,
            order,
        })
    }

    /// Whether it has a tensor `name`.
    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Its tensors' names, in the order the checkpoint holds them (a
    /// state dict's, as it was saved).
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.order.iter().map(String::as_str)
    }

    /// Tensor `name`'s shape.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }
}

impl Tensors for TorchFile {
    /// A tensor whose values lie one after another (any other is an error
    /// here: [`Tensors::get`] reads it).
    fn raw(&self, name: &str) -> Result<(&DType, &[usize], &[u8]), String> {
        let t = self.entries.get(name).ok_or(format!("no tensor {name}"))?;
        if !t.contiguous() {
            return Err(format!("{name}: its values are not in order"));
        }
        let size = t.size().ok_or(format!("{name} is {:?}", t.dtype))?;
        let len = t
            .count()
            .and_then(|n| n.checked_mul(size))
            .ok_or_else(|| format!("{name}: byte length overflows"))?;
        let end = t
            .bytes
            .start
            .checked_add(len)
            .filter(|&e| e <= t.bytes.end && e <= self.bytes.len())
            .ok_or_else(|| format!("{name}: it reaches past its storage"))?;
        Ok((&t.dtype, &t.shape, &self.bytes[t.bytes.start..end]))
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let t = self.entries.get(name).ok_or(format!("no tensor {name}"))?;
        if t.shape != shape {
            return Err(format!("{name} is {:?}, not {shape:?}", t.shape));
        }
        let (size, value) = crate::f32_decoder(name, &t.dtype)?;
        let raw = self
            .bytes
            .get(t.bytes.clone())
            .ok_or_else(|| format!("{name}: it reaches past its storage"))?;
        let count = t
            .count()
            .ok_or_else(|| format!("{name}: shape overflows"))?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = count
            .checked_mul(size)
            .ok_or_else(|| format!("{name}: byte length overflows"))?;
        if t.contiguous() {
            let slice = raw
                .get(..byte_len)
                .ok_or_else(|| format!("{name}: it reaches past its storage"))?;
            return crate::decode_f32(name, &t.dtype, shape, slice);
        }
        // Gathered value by value, the last dimension fastest.
        let mut out = Vec::with_capacity(count);
        let mut index = vec![0usize; shape.len()];
        for _ in 0..count {
            let cell = index
                .iter()
                .zip(&t.strides)
                .try_fold(0usize, |acc, (&i, &s)| acc.checked_add(i.checked_mul(s)?))
                .and_then(|idx| idx.checked_mul(size))
                .and_then(|off| off.checked_add(size).map(|end| off..end))
                .and_then(|range| raw.get(range))
                .ok_or_else(|| format!("{name}: it reaches past its storage"))?;
            out.push(value(cell));
            for d in (0..shape.len()).rev() {
                index[d] += 1;
                if index[d] < shape[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok(out)
    }
}

/// Where tensor `t` (named `name`) lies in the archive's `zip` entries
/// (the storages under `prefix`): checked to lie inside its storage.
fn place(
    zip: &HashMap<String, std::ops::Range<usize>>,
    prefix: &str,
    name: &str,
    t: &TensorRef,
) -> Result<Entry, String> {
    let data = zip
        .get(&format!("{prefix}data/{}", t.key))
        .ok_or_else(|| format!("{name}: no storage {}", t.key))?;
    let mut entry = Entry {
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        strides: t.strides.clone(),
        bytes: 0..0,
    };
    let size = entry
        .size()
        .ok_or_else(|| format!("{name}: a storage of {:?}", t.dtype))?;
    let from = t
        .offset
        .checked_mul(size)
        .and_then(|o| o.checked_add(data.start))
        .filter(|&o| o <= data.end)
        .ok_or_else(|| format!("{name}: its offset is past its storage"))?;
    entry.bytes = from..data.end;
    if entry.shape.len() != entry.strides.len() {
        return Err(format!("{name}: shape and strides differ in rank"));
    }
    let count = entry
        .count()
        .ok_or_else(|| format!("{name}: shape overflows"))?;
    let total_bytes = count
        .checked_mul(size)
        .ok_or_else(|| format!("{name}: byte length overflows"))?;
    // Reject zero-stride broadcast views on dimensions > 1 and overlapping
    // strided views whose logical element count exceeds the backing storage
    // (either could expand a tiny storage into an unbounded allocation), and
    // verify the last value reached lies in its storage.
    if count > 0 {
        if entry
            .shape
            .iter()
            .zip(&entry.strides)
            .any(|(&d, &s)| d > 1 && s == 0)
        {
            return Err(format!("{name}: zero stride on dimension > 1"));
        }
        let last = (entry.shape.iter().zip(&entry.strides))
            .try_fold(0usize, |a, (&d, &s)| a.checked_add((d - 1).checked_mul(s)?))
            .and_then(|l| l.checked_add(1)?.checked_mul(size));
        if last.is_none_or(|l| l > entry.bytes.len()) || total_bytes > entry.bytes.len() {
            return Err(format!("{name}: it reaches past its storage"));
        }
    }
    Ok(entry)
}

/// How deep a checkpoint's object may nest.
const DEEPEST: usize = 64;

/// Every tensor in `v` into `found`, named by the keys leading to it from
/// `name` (`depth` deep). Each value visited takes one of `budget`: a
/// pickle that shares its lists over and over (or holds one inside itself)
/// is refused, not walked for ever.
fn walk(
    v: &Value,
    name: String,
    depth: usize,
    budget: &mut usize,
    found: &mut Vec<(String, Rc<TensorRef>)>,
) -> Result<(), String> {
    if depth > DEEPEST {
        return Err("a pickle nested too deep".into());
    }
    *budget = budget
        .checked_sub(1)
        .ok_or("a pickle whose values are shared too often")?;
    let join = |key: &str| {
        if name.is_empty() {
            key.to_owned()
        } else {
            format!("{name}.{key}")
        }
    };
    match v {
        Value::Tensor(t) => found.push((name.clone(), Rc::clone(t))),
        Value::Dict(items) => {
            for (k, v) in items.borrow().iter() {
                let key = match k {
                    Value::Str(s) => s.clone(),
                    Value::Int(i) => i.to_string(),
                    _ => continue,
                };
                walk(v, join(&key), depth + 1, budget, found)?;
            }
        }
        Value::List(items) => {
            for (i, v) in items.borrow().iter().enumerate() {
                walk(v, join(&i.to_string()), depth + 1, budget, found)?;
            }
        }
        Value::Tuple(items) => {
            for (i, v) in items.iter().enumerate() {
                walk(v, join(&i.to_string()), depth + 1, budget, found)?;
            }
        }
        _ => {}
    }
    Ok(())
}
// ---- The ZIP archive.

/// The `n` bytes of `b` from `at`, where they are all there (offsets read
/// from the file never wrap).
fn span(b: &[u8], at: usize, n: usize) -> Option<&[u8]> {
    b.get(at..at.checked_add(n)?)
}

fn u16_at(b: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_le_bytes(span(b, at, 2)?.try_into().ok()?) as usize)
}

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(span(b, at, 4)?.try_into().ok()?) as usize)
}

fn u64_at(b: &[u8], at: usize) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(span(b, at, 8)?.try_into().ok()?)).ok()
}

/// `a + b`, an offset into the file: none where it would wrap.
fn plus(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| "a broken ZIP archive".to_owned())
}

/// The archive's entries: each one's name and its bytes in the file. Only
/// stored entries (as `torch.save` writes them); ZIP64 sizes and offsets
/// read where they stand in for the 32-bit ones.
fn zip_entries(b: &[u8]) -> Result<HashMap<String, std::ops::Range<usize>>, String> {
    const EOCD: &[u8] = b"PK\x05\x06";
    let broken = || "a broken ZIP archive".to_owned();
    let from = b.len().saturating_sub(22 + 65_535);
    let end = (from..b.len().saturating_sub(21))
        .rev()
        .find(|&i| &b[i..i + 4] == EOCD)
        .ok_or("not a ZIP archive (no end record)")?;
    let mut count = u16_at(b, end + 10).ok_or_else(broken)?;
    let mut dir = u32_at(b, end + 16).ok_or_else(broken)?;
    // The ZIP64 end record, through its locator just before.
    if end >= 20 && &b[end - 20..end - 16] == b"PK\x06\x07" {
        let at = u64_at(b, end - 12).ok_or_else(broken)?;
        if span(b, at, 4) != Some(b"PK\x06\x06") {
            return Err(broken());
        }
        count = u64_at(b, plus(at, 32)?).ok_or_else(broken)?;
        dir = u64_at(b, plus(at, 48)?).ok_or_else(broken)?;
    }
    let mut out = HashMap::new();
    let mut at = dir;
    for _ in 0..count {
        if span(b, at, 4) != Some(b"PK\x01\x02") {
            return Err(broken());
        }
        let field = |off: usize, width: usize| -> Result<usize, String> {
            let at = plus(at, off)?;
            match width {
                2 => u16_at(b, at),
                _ => u32_at(b, at),
            }
            .ok_or_else(broken)
        };
        let method = field(10, 2)?;
        let mut size = field(20, 4)?;
        let packed = field(24, 4)?;
        let name_len = field(28, 2)?;
        let extra_len = field(30, 2)?;
        let comment_len = field(32, 2)?;
        let mut local = field(42, 4)?;
        let name_at = plus(at, 46)?;
        let name = span(b, name_at, name_len).ok_or_else(broken)?;
        let name = String::from_utf8_lossy(name).into_owned();
        // ZIP64's extra field: the sizes and the offset that did not fit,
        // in this order.
        let mut extra = plus(name_at, name_len)?;
        let extra_end = plus(extra, extra_len)?;
        while plus(extra, 4)? <= extra_end {
            let id = u16_at(b, extra).ok_or_else(broken)?;
            let len = u16_at(b, extra + 2).ok_or_else(broken)?;
            if id == 1 {
                let mut f = extra + 4;
                if size == 0xFFFF_FFFF {
                    // The uncompressed size first, then the compressed.
                    f = plus(f, 8)?;
                    size = u64_at(b, f).ok_or_else(broken)?;
                    f = plus(f, 8)?;
                } else if packed == 0xFFFF_FFFF {
                    f = plus(f, 8)?;
                }
                if local == 0xFFFF_FFFF {
                    local = u64_at(b, f).ok_or_else(broken)?;
                }
            }
            extra = plus(extra, 4 + len)?;
        }
        if method != 0 {
            return Err(format!("{name}: compressed in the archive"));
        }
        if span(b, local, 4) != Some(b"PK\x03\x04") {
            return Err(broken());
        }
        let local_name = u16_at(b, plus(local, 26)?).ok_or_else(broken)?;
        let local_extra = u16_at(b, plus(local, 28)?).ok_or_else(broken)?;
        let start = plus(plus(local, 30)?, local_name + local_extra)?;
        let stop = start.checked_add(size).filter(|&s| s <= b.len());
        let stop = stop.ok_or_else(|| format!("{name}: past the archive's end"))?;
        out.insert(name, start..stop);
        at = plus(extra_end, comment_len)?;
    }
    Ok(out)
}

// ---- The pickle.

/// A tensor as the pickle names it: its storage's key and type, its first
/// value's offset in it, its shape and strides.
#[derive(Clone, Debug, PartialEq)]
struct TensorRef {
    key: String,
    dtype: DType,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

/// A value of the pickle.
#[derive(Clone, Debug)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    /// A float or bytes: not looked into.
    Float,
    Str(String),
    Bytes,
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Rc<Vec<Value>>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    /// A class or function by its module and name.
    Global(String, String),
    /// A storage named by a persistent id: its key and type.
    Storage(String, DType),
    Tensor(Rc<TensorRef>),
    /// Anything else built: not looked into.
    Opaque,
}

/// A value goes without recursion: what it alone holds is taken out level
/// by level onto a list, so a pickle nested a million deep (a few bytes a
/// level) is let go of as safely as it was refused. A list shared with a
/// value still held only loses one holder.
impl Drop for Value {
    fn drop(&mut self) {
        let mut held = Vec::new();
        self.give_up(&mut held);
        while let Some(mut v) = held.pop() {
            v.give_up(&mut held);
        }
    }
}

impl Value {
    /// What this value alone holds, moved onto `held`.
    fn give_up(&mut self, held: &mut Vec<Value>) {
        match self {
            Value::List(l) => {
                if let Some(items) = Rc::get_mut(l) {
                    held.append(items.get_mut());
                }
            }
            Value::Tuple(t) => {
                if let Some(items) = Rc::get_mut(t) {
                    held.append(items);
                }
            }
            Value::Dict(d) => {
                if let Some(items) = Rc::get_mut(d) {
                    for (k, v) in items.get_mut().drain(..) {
                        held.push(k);
                        held.push(v);
                    }
                }
            }
            _ => {}
        }
    }

    fn int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    fn sizes(&self) -> Option<Vec<usize>> {
        match self {
            Value::Tuple(t) => t.iter().map(|v| usize::try_from(v.int()?).ok()).collect(),
            Value::List(l) => l
                .borrow()
                .iter()
                .map(|v| usize::try_from(v.int()?).ok())
                .collect(),
            _ => None,
        }
    }
}

/// The type of a storage class's name (`FloatStorage`).
fn storage_type(name: &str) -> DType {
    match name {
        "FloatStorage" => DType::F32,
        "HalfStorage" => DType::F16,
        "BFloat16Storage" => DType::Bf16,
        "DoubleStorage" => DType::Other("F64".into()),
        "LongStorage" => DType::Other("I64".into()),
        "IntStorage" => DType::Other("I32".into()),
        "ShortStorage" => DType::Other("I16".into()),
        "CharStorage" => DType::Other("I8".into()),
        "ByteStorage" => DType::Other("U8".into()),
        "BoolStorage" => DType::Other("BOOL".into()),
        other => DType::Other(other.to_owned()),
    }
}

/// What a global of the pickle builds when called (or named): the only
/// globals read, [`GLOBALS`]; any other is an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Built {
    /// An empty dictionary, its items set after.
    Dict,
    /// A tensor on a storage (`_rebuild_tensor_v2`'s arguments).
    Tensor,
    /// A parameter: its tensor, its first argument.
    Parameter,
    /// Nothing looked into (a storage's class named in a persistent id, a
    /// checkpoint's own settings): never called.
    Inert,
}

/// Every global a checkpoint may name, by module and name, and what it
/// builds. `torch.*Storage` are inert too ([`storage_type`]).
const GLOBALS: &[(&str, &str, Built)] = &[
    ("collections", "OrderedDict", Built::Dict),
    ("builtins", "dict", Built::Dict),
    ("torch._utils", "_rebuild_tensor_v2", Built::Tensor),
    ("torch._utils", "_rebuild_tensor", Built::Tensor),
    ("torch._utils", "_rebuild_parameter", Built::Parameter),
    ("torch", "device", Built::Inert),
    ("torch", "Size", Built::Inert),
    ("argparse", "Namespace", Built::Inert),
    ("numpy.core.multiarray", "scalar", Built::Inert),
    ("numpy._core.multiarray", "scalar", Built::Inert),
    ("numpy", "dtype", Built::Inert),
    ("_codecs", "encode", Built::Inert),
];

/// What the global `module.name` builds; an error for one not in
/// [`GLOBALS`].
fn built(module: &str, name: &str) -> Result<Built, String> {
    if module == "torch" && name.ends_with("Storage") {
        return Ok(Built::Inert);
    }
    (GLOBALS.iter())
        .find(|g| g.0 == module && g.1 == name)
        .map(|g| g.2)
        .ok_or_else(|| format!("a pickle names {module}.{name}, which is not read here"))
}

/// The pickle machine: its stack, its marks and its memo.
#[derive(Default)]
struct Machine {
    stack: Vec<Value>,
    marks: Vec<usize>,
    memo: HashMap<usize, Value>,
}

impl Machine {
    fn pop(&mut self) -> Result<Value, String> {
        self.stack
            .pop()
            .ok_or_else(|| "the pickle's stack ran out".into())
    }

    /// The values since the last mark, the mark gone.
    fn pop_mark(&mut self) -> Result<Vec<Value>, String> {
        let at = self.marks.pop().ok_or("a pickle without its mark")?;
        if at > self.stack.len() {
            return Err("a pickle's mark past its stack".into());
        }
        Ok(self.stack.split_off(at))
    }

    fn top(&self) -> Result<&Value, String> {
        self.stack
            .last()
            .ok_or_else(|| "the pickle's stack ran out".into())
    }

    /// `items` (key, value, key, value...) into the dictionary on top.
    fn set_items(&mut self, items: Vec<Value>) -> Result<(), String> {
        match self.top()? {
            Value::Dict(d) => {
                let mut d = d.borrow_mut();
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    d.push((k, v));
                }
                Ok(())
            }
            // A dictionary-like object not looked into.
            Value::Opaque => Ok(()),
            _ => Err("a pickle sets items on what is not a dictionary".into()),
        }
    }

    fn append(&mut self, items: Vec<Value>) -> Result<(), String> {
        match self.top()? {
            Value::List(l) => {
                l.borrow_mut().extend(items);
                Ok(())
            }
            Value::Opaque => Ok(()),
            _ => Err("a pickle appends to what is not a list".into()),
        }
    }

    /// What calling `f` with `args` builds ([`Built`]): a dictionary, a
    /// tensor, or an inert value; never code run.
    fn call(&self, f: Value, args: Value) -> Result<Value, String> {
        let Value::Global(module, name) = &f else {
            return Ok(Value::Opaque);
        };
        let args: Vec<Value> = match &args {
            Value::Tuple(t) => t.as_ref().clone(),
            _ => Vec::new(),
        };
        Ok(match built(module, name)? {
            Built::Dict => Value::Dict(Rc::new(RefCell::new(Vec::new()))),
            Built::Tensor => {
                let bad = || "a tensor rebuilt from what is not (storage, offset, sizes, strides)";
                let Some(Value::Storage(key, dtype)) = args.first() else {
                    return Err(bad().into());
                };
                let offset = args.get(1).and_then(Value::int).ok_or_else(bad)?;
                let shape = args.get(2).and_then(Value::sizes).ok_or_else(bad)?;
                let strides = args.get(3).and_then(Value::sizes).ok_or_else(bad)?;
                if shape.len() != strides.len() {
                    return Err(bad().into());
                }
                Value::Tensor(Rc::new(TensorRef {
                    key: key.clone(),
                    dtype: dtype.clone(),
                    offset: usize::try_from(offset).map_err(|_| bad())?,
                    shape,
                    strides,
                }))
            }
            Built::Parameter => args.into_iter().next().unwrap_or(Value::None),
            Built::Inert => Value::Opaque,
        })
    }
    /// The object pickled in `p`.
    fn run(mut self, p: &[u8]) -> Result<Value, String> {
        let mut at = 0usize;
        let short = || "a pickle cut short".to_owned();
        let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
            let s = span(p, *at, n).ok_or_else(short)?;
            *at += n;
            Ok(s)
        };
        let line = |at: &mut usize| -> Result<String, String> {
            let len = p[*at..]
                .iter()
                .position(|&c| c == b'\n')
                .ok_or_else(short)?;
            let s = String::from_utf8_lossy(&p[*at..*at + len]).into_owned();
            *at += len + 1;
            Ok(s)
        };
        loop {
            let op = *p.get(at).ok_or_else(short)?;
            at += 1;
            match op {
                0x80 => {
                    take(&mut at, 1)?;
                }
                0x95 => {
                    take(&mut at, 8)?;
                }
                b'.' => return self.pop(),
                b'(' => self.marks.push(self.stack.len()),
                b'}' => self.stack.push(Value::Dict(Rc::default())),
                b']' => self.stack.push(Value::List(Rc::default())),
                b')' => self.stack.push(Value::Tuple(Rc::default())),
                b'N' => self.stack.push(Value::None),
                0x88 => self.stack.push(Value::Bool(true)),
                0x89 => self.stack.push(Value::Bool(false)),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Tuple(Rc::new(items)));
                }
                0x85..=0x87 => {
                    let n = (op - 0x84) as usize;
                    if self.stack.len() < n {
                        return Err(short());
                    }
                    let items = self.stack.split_off(self.stack.len() - n);
                    self.stack.push(Value::Tuple(Rc::new(items)));
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::List(Rc::new(RefCell::new(items))));
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Dict(Rc::default()));
                    self.set_items(items)?;
                }
                b'a' => {
                    let v = self.pop()?;
                    self.append(vec![v])?;
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    self.append(items)?;
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    self.set_items(vec![k, v])?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    self.set_items(items)?;
                }
                b'q' => {
                    let i = take(&mut at, 1)?[0] as usize;
                    self.memo.insert(i, self.top()?.clone());
                }
                b'r' => {
                    let i = u32_at(take(&mut at, 4)?, 0).ok_or_else(short)?;
                    self.memo.insert(i, self.top()?.clone());
                }
                0x94 => {
                    let i = self.memo.len();
                    self.memo.insert(i, self.top()?.clone());
                }
                b'h' | b'j' => {
                    let i = if op == b'h' {
                        take(&mut at, 1)?[0] as usize
                    } else {
                        u32_at(take(&mut at, 4)?, 0).ok_or_else(short)?
                    };
                    let v = self.memo.get(&i).ok_or("a pickle gets what it never put")?;
                    self.stack.push(v.clone());
                }
                b'X' | 0x8c | 0x8d | b'T' | b'U' => {
                    let n = match op {
                        0x8c | b'U' => take(&mut at, 1)?[0] as usize,
                        0x8d => u64_at(take(&mut at, 8)?, 0).ok_or_else(short)?,
                        _ => u32_at(take(&mut at, 4)?, 0).ok_or_else(short)?,
                    };
                    let s = String::from_utf8_lossy(take(&mut at, n)?).into_owned();
                    self.stack.push(Value::Str(s));
                }
                b'B' | b'C' | 0x8e => {
                    let n = match op {
                        b'C' => take(&mut at, 1)?[0] as usize,
                        0x8e => u64_at(take(&mut at, 8)?, 0).ok_or_else(short)?,
                        _ => u32_at(take(&mut at, 4)?, 0).ok_or_else(short)?,
                    };
                    take(&mut at, n)?;
                    self.stack.push(Value::Bytes);
                }
                b'J' => {
                    let v = i32::from_le_bytes(take(&mut at, 4)?.try_into().unwrap());
                    self.stack.push(Value::Int(i64::from(v)));
                }
                b'K' => self.stack.push(Value::Int(i64::from(take(&mut at, 1)?[0]))),
                b'M' => {
                    let v = u16_at(take(&mut at, 2)?, 0).ok_or_else(short)?;
                    self.stack.push(Value::Int(v as i64));
                }
                0x8a | 0x8b => {
                    let n = if op == 0x8a {
                        take(&mut at, 1)?[0] as usize
                    } else {
                        u32_at(take(&mut at, 4)?, 0).ok_or_else(short)?
                    };
                    let digits = take(&mut at, n)?;
                    // Little-endian two's complement; what does not fit an
                    // i64 is kept as its low bits (no checkpoint's sizes do).
                    let mut v: i64 = 0;
                    for (i, &d) in digits.iter().enumerate().take(8) {
                        v |= i64::from(d) << (8 * i);
                    }
                    if n > 0 && n < 8 && digits[n - 1] & 0x80 != 0 {
                        v -= 1i64 << (8 * n);
                    }
                    self.stack.push(Value::Int(v));
                }
                b'G' => {
                    take(&mut at, 8)?;
                    self.stack.push(Value::Float);
                }
                b'c' => {
                    let module = line(&mut at)?;
                    let name = line(&mut at)?;
                    built(&module, &name)?;
                    self.stack.push(Value::Global(module, name));
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    match (&module, &name) {
                        (Value::Str(m), Value::Str(n)) => {
                            built(m, n)?;
                            self.stack.push(Value::Global(m.clone(), n.clone()));
                        }
                        _ => return Err("a pickle's global named by what is not text".into()),
                    }
                }
                b'R' | 0x81 => {
                    let args = self.pop()?;
                    let f = self.pop()?;
                    let v = self.call(f, args)?;
                    self.stack.push(v);
                }
                b'b' => {
                    // The state set on the object below: nothing kept.
                    self.pop()?;
                }
                b'Q' => {
                    let id = self.pop()?;
                    let Value::Tuple(t) = &id else {
                        return Err("a persistent id that is not a tuple".into());
                    };
                    let storage = match (t.first(), t.get(1), t.get(2)) {
                        (Some(Value::Str(kind)), Some(Value::Global(_, class)), Some(key))
                            if kind == "storage" =>
                        {
                            let key = match key {
                                Value::Str(s) => s.clone(),
                                Value::Int(i) => i.to_string(),
                                _ => return Err("a storage's key that is not text".into()),
                            };
                            Value::Storage(key, storage_type(class))
                        }
                        _ => Value::Opaque,
                    };
                    self.stack.push(storage);
                }
                b'0' => {
                    self.pop()?;
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let v = self.top()?.clone();
                    self.stack.push(v);
                }
                other => {
                    return Err(format!(
                        "a pickle's opcode 0x{other:02x} (at {}) not read here",
                        at - 1
                    ))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored ZIP archive of `files` (name, bytes), as `torch.save`
    /// writes one (no ZIP64).
    pub(crate) fn zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut dir = Vec::new();
        for (name, data) in files {
            let local = out.len() as u32;
            let n = name.len() as u16;
            out.extend(b"PK\x03\x04");
            out.extend([20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            out.extend(0u32.to_le_bytes()); // crc (not checked)
            out.extend((data.len() as u32).to_le_bytes());
            out.extend((data.len() as u32).to_le_bytes());
            out.extend(n.to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(*data);
            dir.extend(b"PK\x01\x02");
            dir.extend([20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            dir.extend(0u32.to_le_bytes());
            dir.extend((data.len() as u32).to_le_bytes());
            dir.extend((data.len() as u32).to_le_bytes());
            dir.extend(n.to_le_bytes());
            dir.extend([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            dir.extend(local.to_le_bytes());
            dir.extend(name.as_bytes());
        }
        let at = out.len() as u32;
        let count = files.len() as u16;
        out.extend(&dir);
        out.extend(b"PK\x05\x06");
        out.extend([0, 0, 0, 0]);
        out.extend(count.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend((dir.len() as u32).to_le_bytes());
        out.extend(at.to_le_bytes());
        out.extend([0, 0]);
        out
    }

    /// Text as BINUNICODE.
    fn text(s: &str) -> Vec<u8> {
        let mut out = vec![b'X'];
        out.extend((s.len() as u32).to_le_bytes());
        out.extend(s.as_bytes());
        out
    }

    /// A tensor of `class` from storage `key` at `offset`, as
    /// `_rebuild_tensor_v2` with `sizes` and `strides`, memoised at `memo`.
    fn tensor(key: &str, class: &str, offset: u8, sizes: &[u8], strides: &[u8]) -> Vec<u8> {
        let mut p = b"ctorch._utils\n_rebuild_tensor_v2\n(".to_vec();
        // The persistent id: ('storage', class, key, 'cpu', numel).
        p.push(b'(');
        p.extend(text("storage"));
        p.extend(format!("ctorch\n{class}\n").as_bytes());
        p.extend(text(key));
        p.extend(text("cpu"));
        p.extend([b'K', 6, b't', b'Q']);
        p.extend([b'K', offset]);
        p.push(b'(');
        for &s in sizes {
            p.extend([b'K', s]);
        }
        p.push(b't');
        p.push(b'(');
        for &s in strides {
            p.extend([b'K', s]);
        }
        p.push(b't');
        p.push(0x89);
        p.extend(b"ccollections\nOrderedDict\n)R");
        p.extend(b"tR");
        p
    }

    /// A checkpoint as `torch.save({"model": {...}, "step": 7, ...})`
    /// writes it: an OrderedDict of three tensors (one a transposed view,
    /// one of half floats), beside a step and a float list.
    fn checkpoint() -> Vec<u8> {
        let mut p = vec![0x80, 2, b'}', b'q', 0, b'('];
        p.extend(text("model"));
        p.extend(b"ccollections\nOrderedDict\n)R");
        p.extend([b'q', 1, b'(']);
        p.extend(text("enc.weight"));
        p.extend(tensor("0", "FloatStorage", 0, &[2, 3], &[3, 1]));
        p.extend(text("enc.weight_t"));
        p.extend(tensor("0", "FloatStorage", 0, &[3, 2], &[1, 3]));
        p.extend(text("enc.bias"));
        p.extend(tensor("1", "HalfStorage", 1, &[2], &[1]));
        p.extend(*b"u}b"); // the state dict's metadata, ignored
        p.extend(text("step"));
        p.extend([b'J', 7, 0, 0, 0]);
        p.extend(text("lrs"));
        p.extend(*b"](G");
        p.extend(0.5f64.to_be_bytes());
        p.extend([b'N', b'h', 1, b'0', b'e', b'u', b'.']);
        let floats: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        // Half floats 9.0 (skipped), 1.5, -2.0.
        let halves: Vec<u8> = [0x4880u16, 0x3e00, 0xc000]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        zip(&[
            ("ck/data.pkl", &p),
            ("ck/byteorder", b"little"),
            ("ck/data/0", &floats),
            ("ck/data/1", &halves),
            ("ck/version", b"3\n"),
        ])
    }

    #[test]
    fn a_checkpoint_s_tensors_are_read_by_their_names() {
        let t = TorchFile::parse(checkpoint()).unwrap();
        // In the state dict's order.
        let names: Vec<&str> = t.names().collect();
        assert_eq!(
            names,
            ["model.enc.weight", "model.enc.weight_t", "model.enc.bias"]
        );
        assert_eq!(
            t.get("model.enc.weight", &[2, 3]).unwrap(),
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        // A view of it transposed: gathered.
        assert_eq!(
            t.get("model.enc.weight_t", &[3, 2]).unwrap(),
            [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
        assert!(t.raw("model.enc.weight_t").is_err());
        // From its storage's second value on, half floats.
        assert_eq!(t.get("model.enc.bias", &[2]).unwrap(), [1.5, -2.0]);
        let (dtype, shape, bytes) = t.raw("model.enc.bias").unwrap();
        assert_eq!((dtype, shape, bytes.len()), (&DType::F16, &[2][..], 4));
        assert!(t.get("model.enc.weight", &[6]).is_err());
        assert!(t.get("model.none", &[1]).is_err());
    }

    #[test]
    fn a_broken_checkpoint_is_an_error() {
        let whole = checkpoint();
        assert!(TorchFile::parse(whole[..whole.len() - 10].to_vec()).is_err());
        assert!(TorchFile::parse(b"PK not really".to_vec()).is_err());
        // A storage missing.
        let p = [vec![0x80, 2, b'}', b'('], text("w")]
            .concat()
            .into_iter()
            .chain(tensor("9", "FloatStorage", 0, &[1], &[1]))
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let err = TorchFile::parse(zip(&[("a/data.pkl", &p)])).err().unwrap();
        assert!(err.contains("no storage 9"), "{err}");
        // A tensor reaching past its storage.
        let p = [vec![0x80, 2, b'}', b'('], text("w")]
            .concat()
            .into_iter()
            .chain(tensor("0", "FloatStorage", 1, &[2], &[1]))
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let one = 1.0f32.to_le_bytes();
        let err = TorchFile::parse(zip(&[("a/data.pkl", &p), ("a/data/0", &one)]))
            .err()
            .unwrap();
        assert!(err.contains("past"), "{err}");
        // An opcode it does not read.
        let p = [0x80, 2, b'I', b'1', b'\n', b'.'];
        let err = TorchFile::parse(zip(&[("a/data.pkl", &p)])).err().unwrap();
        assert!(err.contains("opcode"), "{err}");
    }

    /// The error parsing a checkpoint whose pickle is `p` (no storages).
    fn refused(p: &[u8]) -> String {
        TorchFile::parse(zip(&[("a/data.pkl", p)]))
            .err()
            .expect("refused")
    }

    #[test]
    fn a_global_not_in_the_table_is_refused_and_nothing_is_called() {
        let err = refused(b"\x80\x02cos\nsystem\n(S'echo'\ntR.");
        assert!(err.contains("os.system"), "{err}");
        let err = refused(b"\x80\x02\x8c\x08builtins\x8c\x04eval\x93.");
        assert!(err.contains("builtins.eval"), "{err}");
        // A checkpoint's own settings: inert, the tensors still read.
        let p = [vec![0x80, 2, b'}', b'('], text("args")]
            .concat()
            .into_iter()
            .chain(*b"cargparse\nNamespace\n)R}b")
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let t = TorchFile::parse(zip(&[("a/data.pkl", &p)])).unwrap();
        assert_eq!(t.names().count(), 0);
    }

    #[test]
    fn a_list_inside_itself_is_refused() {
        // A list memoised, then appended to itself, under a key.
        let p = [
            vec![0x80, 2, b'}', b'('],
            text("w"),
            vec![b']', b'q', 0, b'h', 0, b'a', b'u', b'.'],
        ]
        .concat();
        let err = refused(&p);
        assert!(err.contains("nested too deep"), "{err}");
    }

    #[test]
    fn a_pickle_nested_a_million_deep_is_refused_and_let_go_of() {
        let n = 1_000_000;
        let mut p = vec![0x80, 2];
        p.extend(std::iter::repeat_n(b'(', n));
        p.extend(std::iter::repeat_n(b'l', n));
        p.push(b'.');
        let err = refused(&p);
        assert!(err.contains("nested too deep"), "{err}");
    }

    #[test]
    fn lists_shared_over_and_over_are_refused() {
        // L0 = [], then each L(k+1) = [Lk, Lk], 60 deep: few bytes, 2^60
        // paths.
        let mut p = vec![0x80, 2, b']', b'q', 0];
        for k in 0..60u8 {
            p.extend([b'(', b'h', k, b'h', k, b'l', b'q', k + 1]);
        }
        p.push(b'.');
        let err = refused(&p);
        assert!(err.contains("shared"), "{err}");
    }

    #[test]
    fn offsets_past_the_file_are_refused_without_wrapping() {
        let mut whole = checkpoint();
        let n = whole.len();
        // The end record's directory offset, as far as it goes.
        whole[n - 6..n - 2].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(TorchFile::parse(whole).is_err());
        assert_eq!(span(b"abc", usize::MAX, 2), None);
        assert_eq!(u64_at(b"abc", usize::MAX - 1), None);
        assert!(plus(usize::MAX, 1).is_err());
    }

    /// A tensor with 32-bit integer dimensions and strides (`BININT` `J`).
    fn tensor_i32(key: &str, class: &str, offset: u8, sizes: &[i32], strides: &[i32]) -> Vec<u8> {
        let mut p = b"ctorch._utils\n_rebuild_tensor_v2\n(".to_vec();
        p.push(b'(');
        p.extend(text("storage"));
        p.extend(format!("ctorch\n{class}\n").as_bytes());
        p.extend(text(key));
        p.extend(text("cpu"));
        p.extend([b'K', 1, b't', b'Q']);
        p.extend([b'K', offset]);
        p.push(b'(');
        for &s in sizes {
            p.push(b'J');
            p.extend(s.to_le_bytes());
        }
        p.push(b't');
        p.push(b'(');
        for &s in strides {
            p.push(b'J');
            p.extend(s.to_le_bytes());
        }
        p.push(b't');
        p.push(0x89);
        p.extend(b"ccollections\nOrderedDict\n)R");
        p.extend(b"tR");
        p
    }

    #[test]
    fn overflow_shape_zero_stride_and_zero_dim_are_handled_safely() {
        let one = 1.0f32.to_le_bytes();
        // Overflowing shape product: [2^30, 2^30, 2^30] with zero strides.
        let big = 1i32 << 30;
        let p = [vec![0x80, 2, b'}', b'('], text("w")]
            .concat()
            .into_iter()
            .chain(tensor_i32(
                "0",
                "FloatStorage",
                0,
                &[big, big, big],
                &[0, 0, 0],
            ))
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let err = TorchFile::parse(zip(&[("a/data.pkl", &p), ("a/data/0", &one)]))
            .err()
            .unwrap();
        assert!(err.contains("overflow"), "{err}");

        // Zero-stride broadcast on dim > 1 (could OOM from a 4-byte storage).
        let p = [vec![0x80, 2, b'}', b'('], text("w")]
            .concat()
            .into_iter()
            .chain(tensor_i32(
                "0",
                "FloatStorage",
                0,
                &[10_000, 10_000],
                &[0, 0],
            ))
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let err = TorchFile::parse(zip(&[("a/data.pkl", &p), ("a/data/0", &one)]))
            .err()
            .unwrap();
        assert!(err.contains("zero stride"), "{err}");

        // Overlapping non-zero strides that expand a small storage into a huge
        // logical tensor (shape [1000, 1000, 1000], strides [1, 1, 1] over 12 KiB).
        let small = vec![0u8; 12_000];
        let p = [vec![0x80, 2, b'}', b'('], text("w")]
            .concat()
            .into_iter()
            .chain(tensor_i32(
                "0",
                "FloatStorage",
                0,
                &[1000, 1000, 1000],
                &[1, 1, 1],
            ))
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let err = TorchFile::parse(zip(&[("a/data.pkl", &p), ("a/data/0", &small)]))
            .err()
            .unwrap();
        assert!(err.contains("past its storage"), "{err}");

        // Zero-sized dimension is valid and returns an empty slice / Vec.
        let p = [vec![0x80, 2, b'}', b'('], text("empty")]
            .concat()
            .into_iter()
            .chain(tensor("0", "FloatStorage", 0, &[0, 3], &[3, 1]))
            .chain(*b"u.")
            .collect::<Vec<u8>>();
        let t = TorchFile::parse(zip(&[("a/data.pkl", &p), ("a/data/0", &[])])).unwrap();
        assert_eq!(t.raw("empty").unwrap().2, &[]);
        assert_eq!(t.get("empty", &[0, 3]).unwrap(), Vec::<f32>::new());
    }
}
