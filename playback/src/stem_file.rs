//! A track's stems kept on disk, so they are separated once.
//!
//! Separating stems is by far the most work the player does: a 6 s chunk
//! is about half a second of a laptop GPU. A track's stems are separated
//! once, when it is got ready (with its analysis), and kept in a file of
//! this format; playing on stems, a jump, a transition or the Transition tab
//! read them back instead of separating again ([`StemStore`]).
//!
//! # The format
//!
//! The four stems in [`Stem::ALL`](crate::Stem::ALL) order, each stereo, at
//! [`RATE`] (the separator's rate), from the track's start, in blocks of
//! [`BLOCK`] frames that can be read on their own:
//!
//! - a header: [`MAGIC`], [`FORMAT`], the rate, the track file's own rate,
//!   the frames, and the separator's name;
//! - the blocks, each the eight channels (stem by stem, left then right),
//!   each channel as 16-bit values times a power of two of its own (from
//!   2^-16 to 2^4: a quiet stretch keeps its detail and a loud one never
//!   clips), coded losslessly: silent, constant, or a fixed predictor of
//!   order 0 to 3 and its residuals in a Rice code;
//! - an index of the blocks' offsets, and a footer pointing to it.
//!
//! The values are within half a step of 16 bits of each channel's block
//! peak (about 96 dB below it): far below what four stems summed again,
//! faded and resampled, can show. A file is written to a temporary name and
//! renamed once complete, so a file that is there is whole.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::stems::{PerStem, RATE, STEMS};

/// What a stems file starts with.
pub const MAGIC: &[u8; 8] = b"JDLSTEMS";
/// The format's version; another is not read.
pub const FORMAT: u32 = 1;
/// Frames in a block.
pub const BLOCK: usize = 4096;
/// The channels in a block: each stem's two.
const CHANNELS: usize = STEMS * 2;
/// What the footer ends with.
const END: &[u8; 8] = b"STEMSEND";
/// The largest value a sample takes (16 bits, symmetric).
const FULL: f32 = 32_767.0;
/// The exponents a channel's block may have.
const EXPONENTS: std::ops::RangeInclusive<i32> = -16..=4;
/// Rice quotients from this on are written as an escape and the value raw.
const ESCAPE: u32 = 32;
/// Bits of a raw value after an escape (enough for any residual).
const RAW_BITS: u32 = 24;
/// Minimum encoded size of one block (frame count + all channels silent).
const MIN_BLOCK_BYTES: u64 = (4 + CHANNELS) as u64;
/// Maximum encoded size of one channel (header + every sample escaped).
const MAX_CHANNEL_BYTES: usize = 8 + (BLOCK * (ESCAPE + RAW_BITS) as usize).div_ceil(8);
/// Maximum encoded size of one block (frame count + all channels at worst case).
const MAX_BLOCK_BYTES: u64 = (4 + CHANNELS * MAX_CHANNEL_BYTES) as u64;

/// The stems of a track: each stem's left and right channel.
pub type Stems = PerStem<[Vec<f32>; 2]>;

fn empty() -> Stems {
    PerStem::default()
}

/// Where the stems of tracks are kept: the engine asks it for a track's
/// file before it separates the track itself.
pub trait StemStore: Send + Sync {
    /// The stems of `path`, when they are kept (and whole).
    fn open(&self, path: &Path) -> Option<StemFile>;
}

impl std::fmt::Debug for dyn StemStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StemStore")
    }
}

/// Writes a stems file as the stems come, in order from the track's start.
pub struct StemWriter {
    /// Under a temporary name beside where it goes, until it is whole.
    file: Option<durable::AtomicFile>,
    /// Frames waiting for a whole block.
    pending: [Vec<f32>; CHANNELS],
    offsets: Vec<u64>,
    at: u64,
    frames: u64,
    frames_at: u64,
}

impl StemWriter {
    /// Starts the stems file for `target` (of a track at `source_rate`,
    /// separated by `separator`), under a temporary name beside it.
    pub fn create(target: &Path, source_rate: u32, separator: &str) -> io::Result<StemWriter> {
        let mut file = durable::AtomicFile::create(target)?;
        let name = separator.as_bytes();
        let mut header = Vec::new();
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&FORMAT.to_le_bytes());
        header.extend_from_slice(&RATE.to_le_bytes());
        header.extend_from_slice(&source_rate.to_le_bytes());
        // The frames, filled in at the end.
        let frames_at = header.len() as u64;
        header.extend_from_slice(&0u64.to_le_bytes());
        header.extend_from_slice(&(name.len().min(255) as u8).to_le_bytes());
        header.extend_from_slice(&name[..name.len().min(255)]);
        file.write_all(&header)?;
        Ok(StemWriter {
            file: Some(file),
            pending: std::array::from_fn(|_| Vec::with_capacity(BLOCK)),
            offsets: Vec::new(),
            at: header.len() as u64,
            frames: 0,
            frames_at,
        })
    }

    /// Adds the next frames: each stem's left and right channel, all the
    /// same length. Returns `InvalidInput` if any channel length differs.
    pub fn push(&mut self, stems: PerStem<[&[f32]; 2]>) -> io::Result<()> {
        let n = stems.0[0][0].len();
        if stems.0.iter().flatten().any(|ch| ch.len() != n) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "stem channels must have equal lengths",
            ));
        }
        let mut done = 0;
        while done < n {
            let room = BLOCK - self.pending[0].len();
            let take = room.min(n - done);
            for (c, pending) in self.pending.iter_mut().enumerate() {
                pending.extend_from_slice(&stems.0[c / 2][c % 2][done..done + take]);
            }
            done += take;
            if self.pending[0].len() == BLOCK {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    fn flush_block(&mut self) -> io::Result<()> {
        let frames = self.pending[0].len();
        if frames == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(frames * 2 * CHANNELS / 2);
        bytes.extend_from_slice(&(frames as u32).to_le_bytes());
        for channel in &self.pending {
            encode_channel(channel, &mut bytes);
        }
        let file = self.file.as_mut().ok_or_else(closed)?;
        file.write_all(&bytes)?;
        self.offsets.push(self.at);
        self.at += bytes.len() as u64;
        self.frames += frames as u64;
        for pending in &mut self.pending {
            pending.clear();
        }
        Ok(())
    }

    /// Writes what is left, the index and the footer, and gives the file
    /// its name.
    pub fn finish(mut self) -> io::Result<()> {
        self.flush_block()?;
        let mut file = self.file.take().ok_or_else(closed)?;
        let index_at = self.at;
        for offset in &self.offsets {
            file.write_all(&offset.to_le_bytes())?;
        }
        file.write_all(&(self.offsets.len() as u64).to_le_bytes())?;
        file.write_all(&index_at.to_le_bytes())?;
        file.write_all(END)?;
        file.seek(SeekFrom::Start(self.frames_at))?;
        file.write_all(&self.frames.to_le_bytes())?;
        // Its bytes, then its name, made durable. Dropped unfinished, the
        // temporary goes and nothing is left behind.
        file.commit()
    }
}

fn closed() -> io::Error {
    io::Error::other("the stems file is closed")
}

fn bad(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("not a stems file: {what}"),
    )
}

fn validate_offsets(offsets: &[u64], header_end: u64, index_at: u64) -> io::Result<()> {
    let Some(&first) = offsets.first() else {
        return Ok(());
    };
    if first < header_end {
        return Err(bad("its offsets"));
    }
    for (i, &start) in offsets.iter().enumerate() {
        let next = offsets.get(i + 1).copied().unwrap_or(index_at);
        let size = next.checked_sub(start).ok_or_else(|| bad("its offsets"))?;
        if !(MIN_BLOCK_BYTES..=MAX_BLOCK_BYTES).contains(&size) {
            return Err(bad("a block's size"));
        }
    }
    Ok(())
}

/// A stems file open for reading.
pub struct StemFile {
    file: File,
    source_rate: u32,
    frames: u64,
    separator: String,
    offsets: Vec<u64>,
    index_at: u64,
    /// The last block decoded.
    decoded: Option<(usize, [Vec<f32>; CHANNELS])>,
}

impl StemFile {
    /// Opens the stems file at `path`; an error if it is not one of this
    /// format, or not whole.
    pub fn open(path: &Path) -> io::Result<StemFile> {
        let mut file = File::open(path)?;
        let mut head = [0u8; 8 + 4 + 4 + 4 + 8 + 1];
        file.read_exact(&mut head)?;
        if &head[..8] != MAGIC {
            return Err(bad("its start"));
        }
        let u32_at =
            |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap_or_default());
        if u32_at(8) != FORMAT || u32_at(12) != RATE {
            return Err(bad("another version"));
        }
        let source_rate = u32_at(16);
        let frames = u64::from_le_bytes(head[20..28].try_into().unwrap_or_default());
        let mut name = vec![0u8; usize::from(head[28])];
        file.read_exact(&mut name)?;
        let separator = String::from_utf8_lossy(&name).into_owned();
        let header_end = (head.len() + name.len()) as u64;
        let end = file.seek(SeekFrom::End(-24))?;
        let mut foot = [0u8; 24];
        file.read_exact(&mut foot)?;
        if &foot[16..] != END {
            return Err(bad("its end"));
        }
        let count = u64::from_le_bytes(foot[..8].try_into().unwrap_or_default());
        let index_at = u64::from_le_bytes(foot[8..16].try_into().unwrap_or_default());
        if frames.div_ceil(BLOCK as u64) != count {
            return Err(bad("its length"));
        }
        let Some(index_bytes) = count.checked_mul(8) else {
            return Err(bad("its index"));
        };
        if index_at < header_end
            || index_at.checked_add(index_bytes) != Some(end)
            || count > (index_at - header_end) / MIN_BLOCK_BYTES
        {
            return Err(bad("its index"));
        }
        let index_len = usize::try_from(index_bytes).map_err(|_| bad("its index"))?;
        file.seek(SeekFrom::Start(index_at))?;
        let mut index = vec![0u8; index_len];
        file.read_exact(&mut index)?;
        let offsets: Vec<u64> = index
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| u64::from_le_bytes(b))
            .collect();
        validate_offsets(&offsets, header_end, index_at)?;
        Ok(StemFile {
            file,
            source_rate,
            frames,
            separator,
            offsets,
            index_at,
            decoded: None,
        })
    }

    /// Its frames at [`RATE`].
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// The rate of the track it was separated from.
    pub fn source_rate(&self) -> u32 {
        self.source_rate
    }

    /// The separator that made it.
    pub fn separator(&self) -> &str {
        &self.separator
    }

    /// Up to `len` frames from frame `from` (fewer at the end).
    pub fn read(&mut self, from: u64, len: usize) -> io::Result<Stems> {
        let mut out = empty();
        let end = from.saturating_add(len as u64).min(self.frames);
        let mut at = from;
        while at < end {
            let block = (at / BLOCK as u64) as usize;
            self.decode(block)?;
            let Some((_, channels)) = &self.decoded else {
                return Err(bad("a block"));
            };
            let first = (at - block as u64 * BLOCK as u64) as usize;
            let take = channels[0]
                .len()
                .saturating_sub(first)
                .min((end - at) as usize);
            if take == 0 {
                return Err(bad("a short block"));
            }
            for (c, channel) in channels.iter().enumerate() {
                out.0[c / 2][c % 2].extend_from_slice(&channel[first..first + take]);
            }
            at += take as u64;
        }
        Ok(out)
    }

    fn decode(&mut self, block: usize) -> io::Result<()> {
        if self.decoded.as_ref().is_some_and(|(b, _)| *b == block) {
            return Ok(());
        }
        let start = *self
            .offsets
            .get(block)
            .ok_or_else(|| bad("a block past its end"))?;
        let next = self
            .offsets
            .get(block + 1)
            .copied()
            .unwrap_or(self.index_at);
        let size = next
            .checked_sub(start)
            .filter(|&n| (MIN_BLOCK_BYTES..=MAX_BLOCK_BYTES).contains(&n))
            .ok_or_else(|| bad("a block's size"))?;
        self.file.seek(SeekFrom::Start(start))?;
        let mut bytes = vec![0u8; size as usize];
        self.file.read_exact(&mut bytes)?;
        let frames = u32::from_le_bytes(
            bytes
                .get(..4)
                .ok_or_else(|| bad("a block's length"))?
                .try_into()
                .unwrap_or_default(),
        ) as usize;
        if frames == 0 || frames > BLOCK {
            return Err(bad("a block's length"));
        }
        let mut at = 4;
        let mut channels: [Vec<f32>; CHANNELS] = std::array::from_fn(|_| Vec::new());
        for channel in &mut channels {
            *channel = decode_channel(&bytes, &mut at, frames).ok_or_else(|| bad("a channel"))?;
        }
        self.decoded = Some((block, channels));
        Ok(())
    }
}

/// Fixed predictor of order 0..=3 at sample `i`, computed in `i64` so
/// intermediate terms cannot overflow `i32`.
fn predict(q: &[i32], i: usize, order: usize) -> i64 {
    match order {
        0 => 0,
        1 => i64::from(q[i - 1]),
        2 => 2 * i64::from(q[i - 1]) - i64::from(q[i - 2]),
        _ => 3 * i64::from(q[i - 1]) - 3 * i64::from(q[i - 2]) + i64::from(q[i - 3]),
    }
}

/// The fixed predictors' residuals of `q` at `order` (from sample
/// `order` on).
fn residuals(q: &[i32], order: usize, out: &mut Vec<i32>) {
    out.clear();
    for i in order..q.len() {
        let r = i64::from(q[i]) - predict(q, i, order);
        out.push(r as i32);
    }
}

fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn unzigzag(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

/// The Rice parameter for values of mean `mean`.
fn rice_k(mean: f64) -> u32 {
    if mean < 1.0 {
        0
    } else {
        (mean.log2().floor() as u32).min(RAW_BITS - 1)
    }
}

/// Channel kinds.
const SILENT: u8 = 0;
const CONSTANT: u8 = 1;
const PREDICTED: u8 = 2;

/// One channel of a block, appended to `out`.
fn encode_channel(x: &[f32], out: &mut Vec<u8>) {
    let peak = x
        .iter()
        .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
        .fold(0.0f32, f32::max);
    if peak == 0.0 {
        out.push(SILENT);
        return;
    }
    let exponent = (peak.log2().ceil() as i32).clamp(*EXPONENTS.start(), *EXPONENTS.end());
    let scale = FULL / 2f32.powi(exponent);
    let q: Vec<i32> = x
        .iter()
        .map(|&v| {
            let v = if v.is_finite() { v } else { 0.0 };
            (v * scale).round().clamp(-FULL, FULL) as i32
        })
        .collect();
    if q.iter().all(|&v| v == q[0]) {
        out.push(CONSTANT);
        out.push(exponent as i8 as u8);
        out.extend_from_slice(&(q[0] as i16).to_le_bytes());
        return;
    }
    // The predictor leaving the least.
    let mut best = (u64::MAX, 0usize, Vec::new());
    let mut r = Vec::with_capacity(q.len());
    for order in 0..=3usize.min(q.len() - 1) {
        residuals(&q, order, &mut r);
        let cost: u64 = r.iter().map(|&v| u64::from(v.unsigned_abs())).sum();
        if cost < best.0 {
            best = (cost, order, r.clone());
        }
    }
    let (cost, order, r) = best;
    let k = rice_k(cost as f64 / r.len().max(1) as f64);
    out.push(PREDICTED);
    out.push(exponent as i8 as u8);
    out.push(order as u8);
    out.push(k as u8);
    for &w in &q[..order] {
        out.extend_from_slice(&(w as i16).to_le_bytes());
    }
    let mut bits = BitWriter::default();
    for &v in &r {
        let u = zigzag(v);
        let quotient = u >> k;
        if quotient < ESCAPE {
            bits.ones(quotient);
            bits.bit(false);
            bits.put(u & ((1 << k) - 1), k);
        } else {
            bits.ones(ESCAPE);
            bits.put(u, RAW_BITS);
        }
    }
    let bytes = bits.finish();
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&bytes);
}

/// One channel of a block of `frames` from `bytes` at `at`.
fn decode_channel(bytes: &[u8], at: &mut usize, frames: usize) -> Option<Vec<f32>> {
    let mut take = |n: usize| {
        let end = at.checked_add(n)?;
        let s = bytes.get(*at..end)?;
        *at = end;
        Some(s)
    };
    let kind = take(1)?[0];
    if kind == SILENT {
        return Some(vec![0.0; frames]);
    }
    let exponent = i32::from(take(1)?[0] as i8);
    if !EXPONENTS.contains(&exponent) {
        return None;
    }
    let unit = 2f32.powi(exponent) / FULL;
    if kind == CONSTANT {
        let v = i16::from_le_bytes(take(2)?.try_into().ok()?);
        return Some(vec![f32::from(v) * unit; frames]);
    }
    if kind != PREDICTED {
        return None;
    }
    let order = usize::from(take(1)?[0]);
    let k = u32::from(take(1)?[0]);
    if order > 3 || order >= frames || k >= RAW_BITS {
        return None;
    }
    let mut q: Vec<i32> = Vec::with_capacity(frames);
    for _ in 0..order {
        q.push(i32::from(i16::from_le_bytes(take(2)?.try_into().ok()?)));
    }
    let len = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    let mut bits = BitReader::new(take(len)?);
    while q.len() < frames {
        let quotient = bits.ones(ESCAPE)?;
        let u = if quotient < ESCAPE {
            (quotient << k) | bits.get(k)?
        } else {
            bits.get(RAW_BITS)?
        };
        let p = predict(&q, q.len(), order);
        let sample = i16::try_from(p + i64::from(unzigzag(u))).ok()?;
        q.push(i32::from(sample));
    }
    Some(q.into_iter().map(|v| v as f32 * unit).collect())
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    word: u64,
    used: u32,
}

impl BitWriter {
    fn put(&mut self, value: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        self.word = (self.word << bits) | u64::from(value & ((1u64 << bits) - 1) as u32);
        self.used += bits;
        while self.used >= 8 {
            self.used -= 8;
            self.bytes.push((self.word >> self.used) as u8);
        }
        self.word &= (1u64 << self.used) - 1;
    }

    fn bit(&mut self, one: bool) {
        self.put(u32::from(one), 1);
    }

    fn ones(&mut self, n: u32) {
        let mut left = n;
        while left > 0 {
            let take = left.min(24);
            self.put((1u32 << take) - 1, take);
            left -= take;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            let pad = 8 - self.used;
            self.put(0, pad);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> BitReader<'a> {
        BitReader { bytes, bit: 0 }
    }

    fn one(&mut self) -> Option<bool> {
        let byte = *self.bytes.get(self.bit / 8)?;
        let b = (byte >> (7 - self.bit % 8)) & 1 == 1;
        self.bit += 1;
        Some(b)
    }

    /// Ones up to a zero (taken) or `most` of them (no zero taken).
    fn ones(&mut self, most: u32) -> Option<u32> {
        let mut n = 0;
        while n < most {
            if !self.one()? {
                return Some(n);
            }
            n += 1;
        }
        Some(n)
    }

    fn get(&mut self, bits: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | u32::from(self.one()?);
        }
        Some(v)
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: stem files cut short or changed, to be refused"
)]
mod tests {
    use super::*;
    use std::fs;

    fn temp(name: &str) -> jodel_testkit::TempDir {
        jodel_testkit::TempDir::new(&format!("stem-file-{name}"))
    }

    /// Four stems of `frames`: a sine, noise-like, silence then a tone, and
    /// a loud one past full scale.
    fn stems(frames: usize) -> Stems {
        let mut s = empty();
        let mut seed = 1u32;
        for i in 0..frames {
            let t = i as f32 / RATE as f32;
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let values = [
                0.5 * (t * 2.0 * std::f32::consts::PI * 110.0).sin(),
                0.3 * noise,
                if i < frames / 2 {
                    0.0
                } else {
                    0.001 * (t * 6000.0).sin()
                },
                1.7 * (t * 900.0).sin(),
            ];
            for (stem, &v) in values.iter().enumerate() {
                s.0[stem][0].push(v);
                s.0[stem][1].push(-v * 0.5);
            }
        }
        s
    }

    fn write(path: &Path, s: &Stems, piece: usize) {
        let mut w = StemWriter::create(path, 96_000, "test").unwrap();
        let n = s.0[0][0].len();
        let mut at = 0;
        while at < n {
            let end = (at + piece).min(n);
            let part = PerStem(std::array::from_fn(|st| {
                [&s.0[st][0][at..end], &s.0[st][1][at..end]]
            }));
            w.push(part).unwrap();
            at = end;
        }
        w.finish().unwrap();
    }

    /// Written in odd pieces and read back at any frame, every value is
    /// within half a step of its channel's block scale; silence stays
    /// silent; the file is smaller than the values as 16 bits.
    #[test]
    fn stems_read_back_as_written_from_any_frame() {
        let dir = temp("round");
        let path = dir.join("track.stems");
        let frames = BLOCK * 5 + 1234;
        let s = stems(frames);
        write(&path, &s, 3000);
        let mut f = StemFile::open(&path).unwrap();
        assert_eq!(f.frames(), frames as u64);
        assert_eq!(f.source_rate(), 96_000);
        assert_eq!(f.separator(), "test");
        for &(from, len) in &[
            (0u64, frames),
            (4095, 10),
            (BLOCK as u64 * 3 + 7, 9000),
            (frames as u64 - 5, 100),
        ] {
            let back = f.read(from, len).unwrap();
            let n = back.0[0][0].len();
            assert_eq!(n as u64, (from + len as u64).min(frames as u64) - from);
            for stem in 0..STEMS {
                for ch in 0..2 {
                    for i in 0..n {
                        let want = s.0[stem][ch][from as usize + i];
                        let got = back.0[stem][ch][i];
                        // Half a step of the loudest stem's scale (2^1 for
                        // 1.7) at most.
                        assert!(
                            (want - got).abs() <= 2.0 / FULL,
                            "{stem} {ch} {i}: {want} {got}"
                        );
                    }
                }
            }
        }
        // The quiet half of the third stem: exact silence, then fine detail.
        let back = f.read(0, frames).unwrap();
        assert!(back.0[2][0][..frames / 2 - BLOCK].iter().all(|&v| v == 0.0));
        let quiet_error = (frames / 2 + BLOCK..frames)
            .map(|i| (s.0[2][0][i] - back.0[2][0][i]).abs())
            .fold(0.0f32, f32::max);
        assert!(quiet_error < 0.001 / 30_000.0, "{quiet_error}");
        let raw = frames as u64 * CHANNELS as u64 * 2;
        let size = fs::metadata(&path).unwrap().len();
        assert!(size < raw * 9 / 10, "{size} of {raw}");
    }

    /// A file not finished is not left behind; one cut short, or of another
    /// version, is not read.
    #[test]
    fn only_whole_files_are_read() {
        let dir = temp("whole");
        let path = dir.join("track.stems");
        {
            let mut w = StemWriter::create(&path, 44_100, "test").unwrap();
            let s = stems(BLOCK * 2);
            let part = PerStem(std::array::from_fn(|st| [&s.0[st][0][..], &s.0[st][1][..]]));
            w.push(part).unwrap();
            // Dropped without finish.
        }
        assert!(!path.exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "no temporary left");
        write(&path, &stems(BLOCK * 2 + 10), 5000);
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 30]).unwrap();
        assert!(StemFile::open(&path).is_err());
        let mut other = bytes.clone();
        other[8] = 9;
        fs::write(&path, &other).unwrap();
        assert!(StemFile::open(&path).is_err());
        fs::write(&path, &bytes).unwrap();
        assert!(StemFile::open(&path).is_ok());
        // Its end damaged, an index of more blocks than any file holds:
        // refused, not overflowed.
        let mut damaged = bytes.clone();
        let foot = damaged.len() - 24;
        damaged[foot..foot + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&path, &damaged).unwrap();
        assert!(StemFile::open(&path).is_err());
    }

    #[test]
    fn residuals_round_trip_through_the_rice_code() {
        for (i, x) in [
            vec![0.25f32; 100],
            (0..BLOCK)
                .map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0)
                .collect(),
        ]
        .iter()
        .enumerate()
        {
            let mut bytes = Vec::new();
            encode_channel(x, &mut bytes);
            let mut at = 0;
            let back = decode_channel(&bytes, &mut at, x.len()).unwrap();
            assert_eq!(at, bytes.len(), "case {i}");
            for (a, b) in x.iter().zip(&back) {
                assert!((a - b).abs() <= 1.0 / FULL, "case {i}: {a} {b}");
            }
        }
    }

    fn build_raw_file(frames: u64, blocks: &[Vec<u8>]) -> Vec<u8> {
        let name = b"test";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&RATE.to_le_bytes());
        bytes.extend_from_slice(&RATE.to_le_bytes());
        bytes.extend_from_slice(&frames.to_le_bytes());
        bytes.push(name.len() as u8);
        bytes.extend_from_slice(name);
        let mut offsets = Vec::with_capacity(blocks.len());
        for block in blocks {
            offsets.push(bytes.len() as u64);
            bytes.extend_from_slice(block);
        }
        let index_at = bytes.len() as u64;
        for offset in &offsets {
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        bytes.extend_from_slice(&(offsets.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&index_at.to_le_bytes());
        bytes.extend_from_slice(END);
        bytes
    }

    /// Encodes a valid `PREDICTED` channel with `order = 0, k = 0`, forcing
    /// Rice escapes for every sample with `zigzag(q) >= ESCAPE`.
    fn encode_escaped_channel(q: &[i16], out: &mut Vec<u8>) {
        out.push(PREDICTED);
        out.push(0u8); // exponent = 0
        out.push(0u8); // order = 0
        out.push(0u8); // k = 0
        let mut bits = BitWriter::default();
        for &v in q {
            let u = zigzag(i32::from(v));
            if u < ESCAPE {
                bits.ones(u);
                bits.bit(false);
            } else {
                bits.ones(ESCAPE);
                bits.put(u, RAW_BITS);
            }
        }
        let payload = bits.finish();
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
    }

    /// A valid incompressible final block whose Rice encoding exceeds the
    /// old 131,136-byte heuristic must decode completely without truncation.
    #[test]
    fn incompressible_final_block_over_legacy_cap_round_trips() {
        let dir = temp("big-final");
        let path = dir.join("track.stems");

        // Block 0: all silence (minimal valid block).
        let mut block0 = Vec::new();
        block0.extend_from_slice(&(BLOCK as u32).to_le_bytes());
        block0.resize(4 + CHANNELS, SILENT);

        // Block 1 (final): full-scale white noise across all 8 channels with
        // every sample escaped (~229 KiB > 131,136 bytes).
        let mut seed = 0x1234_5678u32;
        let mut want: [Vec<i16>; CHANNELS] = std::array::from_fn(|_| Vec::with_capacity(BLOCK));
        let mut block1 = Vec::new();
        block1.extend_from_slice(&(BLOCK as u32).to_le_bytes());
        for channel in &mut want {
            for _ in 0..BLOCK {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Full-scale non-small values so every sample hits ESCAPE.
                let mut v = ((seed >> 16) as i16).clamp(-32_767, 32_767);
                if v.abs() < 32 {
                    v = if v < 0 { -32_767 } else { 32_767 };
                }
                channel.push(v);
            }
            encode_escaped_channel(channel, &mut block1);
        }

        let legacy_cap = (BLOCK * CHANNELS * 4 + 64) as u64;
        assert!(
            block1.len() as u64 > legacy_cap,
            "final block {} must exceed legacy cap {legacy_cap}",
            block1.len()
        );
        assert!(
            block1.len() as u64 <= MAX_BLOCK_BYTES,
            "final block {} must fit within MAX_BLOCK_BYTES {MAX_BLOCK_BYTES}",
            block1.len()
        );

        let raw = build_raw_file((BLOCK * 2) as u64, &[block0, block1]);
        fs::write(&path, &raw).unwrap();

        let unit = 1.0 / FULL;
        let mut file = StemFile::open(&path).unwrap();
        let back = file.read(BLOCK as u64, BLOCK).unwrap();
        for (c, expected) in want.iter().enumerate() {
            let got = &back.0[c / 2][c % 2];
            assert_eq!(got.len(), BLOCK);
            for (i, (&q, &v)) in expected.iter().zip(got).enumerate() {
                assert_eq!(v, f32::from(q) * unit, "ch {c} frame {i}");
            }
        }
    }

    /// Full-scale white noise and alternating full-scale samples written
    /// through `StemWriter` round-trip cleanly through `StemFile`.
    #[test]
    fn full_scale_white_noise_round_trips_through_writer() {
        let dir = temp("white-noise");
        let path = dir.join("track.stems");
        let frames = BLOCK * 2;
        let mut s = empty();
        let mut seed = 0xDEAD_BEEFu32;
        for i in 0..frames {
            for (stem, pair) in s.0.iter_mut().enumerate() {
                for (ch, samples) in pair.iter_mut().enumerate() {
                    let v = if stem == 0 && ch == 0 {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    } else {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
                    };
                    samples.push(v);
                }
            }
        }
        write(&path, &s, BLOCK);
        let mut f = StemFile::open(&path).unwrap();
        let back = f.read(0, frames).unwrap();
        for stem in 0..STEMS {
            for ch in 0..2 {
                for i in 0..frames {
                    let want = s.0[stem][ch][i];
                    let got = back.0[stem][ch][i];
                    assert!(
                        (want - got).abs() <= 1.0 / FULL,
                        "{stem} {ch} {i}: {want} {got}"
                    );
                }
            }
        }
    }

    /// Corrupt block indices (inside header, non-monotonic, past `index_at`,
    /// or exceeding `MAX_BLOCK_BYTES`) are rejected on `open` without
    /// panicking or OOMing.
    #[test]
    fn corrupt_block_offsets_are_rejected() {
        let dir = temp("corrupt-offsets");
        let path = dir.join("track.stems");
        write(&path, &stems(BLOCK * 3), BLOCK);
        let good = fs::read(&path).unwrap();
        let foot = good.len() - 24;
        let count = u64::from_le_bytes(good[foot..foot + 8].try_into().unwrap()) as usize;
        let index_at = u64::from_le_bytes(good[foot + 8..foot + 16].try_into().unwrap());
        let header_end = (29 + usize::from(good[28])) as u64;
        assert_eq!(count, 3);

        let idx = index_at as usize;
        let write_offset = |buf: &mut [u8], i: usize, val: u64| {
            buf[idx + i * 8..idx + (i + 1) * 8].copy_from_slice(&val.to_le_bytes());
        };
        let read_offset = |buf: &[u8], i: usize| {
            u64::from_le_bytes(buf[idx + i * 8..idx + (i + 1) * 8].try_into().unwrap())
        };
        let o0 = read_offset(&good, 0);
        let o1 = read_offset(&good, 1);
        let o2 = read_offset(&good, 2);

        let assert_invalid = |label: &str, data: &[u8]| {
            fs::write(&path, data).unwrap();
            let err = StemFile::open(&path)
                .err()
                .unwrap_or_else(|| panic!("{label}: expected error"));
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{label}: {err}");
        };

        // 1. First offset inside the header.
        let mut inside_header = good.clone();
        write_offset(&mut inside_header, 0, header_end - 1);
        assert_invalid("offset inside header", &inside_header);

        let mut at_zero = good.clone();
        write_offset(&mut at_zero, 0, 0);
        assert_invalid("offset at zero", &at_zero);

        // 2. Non-monotonic offsets (block 1 > block 2).
        let mut swapped = good.clone();
        write_offset(&mut swapped, 1, o2);
        write_offset(&mut swapped, 2, o1);
        assert_invalid("non-monotonic offsets", &swapped);

        // 3. Duplicate offset (zero-length block).
        let mut dup = good.clone();
        write_offset(&mut dup, 1, o0);
        assert_invalid("duplicate offset", &dup);

        // 4. Offset equal to or past index_at.
        let mut at_index = good.clone();
        write_offset(&mut at_index, 2, index_at);
        assert_invalid("offset at index_at", &at_index);

        let mut past_index = good.clone();
        write_offset(&mut past_index, 2, index_at + 16);
        assert_invalid("offset past index_at", &past_index);

        // 5. Absurd block size (> MAX_BLOCK_BYTES).
        let oversized = vec![0u8; MAX_BLOCK_BYTES as usize + 1];
        let raw_oversized = build_raw_file(BLOCK as u64, &[oversized]);
        assert_invalid("block larger than MAX_BLOCK_BYTES", &raw_oversized);

        // 6. index_at pointing inside the header.
        let mut bad_index_at = good.clone();
        bad_index_at[foot + 8..foot + 16].copy_from_slice(&(header_end - 1).to_le_bytes());
        assert_invalid("index_at inside header", &bad_index_at);
    }

    /// Corrupt residuals that would overflow `i32` in order-2 / order-3 LPC
    /// reconstruction are rejected cleanly instead of panicking or wrapping.
    #[test]
    fn corrupt_lpc_residuals_that_overflow_are_rejected() {
        let dir = temp("corrupt-lpc");
        let path = dir.join("track.stems");

        for order in [2u8, 3u8] {
            // exponent = 0, k = 0
            let mut channel = vec![PREDICTED, 0u8, order, 0u8];
            for _ in 0..order {
                channel.extend_from_slice(&0i16.to_le_bytes());
            }
            let mut bits = BitWriter::default();
            let u = zigzag(10_000);
            for _ in usize::from(order)..BLOCK {
                bits.ones(ESCAPE);
                bits.put(u, RAW_BITS);
            }
            let payload = bits.finish();
            channel.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            channel.extend_from_slice(&payload);

            let mut at = 0;
            assert!(
                decode_channel(&channel, &mut at, BLOCK).is_none(),
                "order {order}: overflowing residuals must be rejected"
            );

            // Also verify end-to-end through StemFile::read.
            let mut block = Vec::new();
            block.extend_from_slice(&(BLOCK as u32).to_le_bytes());
            block.extend_from_slice(&channel);
            block.resize(block.len() + (CHANNELS - 1), SILENT);
            let raw = build_raw_file(BLOCK as u64, &[block]);
            fs::write(&path, &raw).unwrap();
            let mut file = StemFile::open(&path).unwrap();
            let err = file
                .read(0, BLOCK)
                .err()
                .unwrap_or_else(|| panic!("order {order}: expected read error"));
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn writer_rejects_mismatched_channel_lengths() {
        let dir = temp("mismatch-channels");
        let path = dir.join("track.stems");
        let mut writer = StemWriter::create(&path, RATE, "test").unwrap();
        let long = vec![0.0f32; 16];
        let short = vec![0.0f32; 8];
        let err = writer
            .push(PerStem([
                [&long, &short],
                [&long, &long],
                [&long, &long],
                [&long, &long],
            ]))
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}
