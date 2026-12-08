//! Writes the test fixtures in `tests/fixtures`: their source signals
//! (`tests/signals`, the formulas the tests recompute), encoded by FFmpeg.
//!
//! ```text
//! cargo run --release -p jodel-playback --example fixtures -- [formats] [pcm]
//! ```
//!
//! Both sets without an argument. FFmpeg must be on `PATH`, built with
//! libmp3lame and libvorbis (its own FLAC, ALAC, MP2 and AAC encoders);
//! the committed files are FFmpeg 9.0's, and that version gives them back
//! byte for byte. Without FFmpeg (`ffmpeg -version` does not run) it says
//! so and what to install, touches no fixture (the committed ones stay as
//! they are) and ends without an error; with FFmpeg, an encode that fails
//! is an error. The source WAV files, the cover and FFmpeg's outputs are
//! made in a temporary folder that goes; each fixture is then written
//! whole, through `durable`.
//!
//! - `formats`: the lossless signal as FLAC (the encoder's padding block
//!   dropped), ALAC in MP4 (tags and a 1×1 PNG cover) and in CAF; the
//!   lossy signal as MP3 (LAME 96 kbit/s, ID3v2.3 tags and the cover),
//!   Vorbis in Ogg (q0, the cover as a `METADATA_BLOCK_PICTURE` comment),
//!   its first 0.25 s mono as MP2, as AAC-LC in MP4 (no noise substitution,
//!   so seeks compare exactly), and two HE-AAC files that must be refused:
//!   copies of 0.1 s of mono AAC-LC whose header is changed (no SBR data is
//!   in them).
//! - `pcm`: the ramps at 44.1 kHz 16 bits and 48 kHz 24 bits as FLAC.

#[path = "../tests/signals/mod.rs"]
mod signals;

use std::path::{Path, PathBuf};
use std::process::Command;

use jodel_dsp::wav;
use jodel_testkit::TempDir;
use signals::*;

fn main() {
    let mut sets: Vec<String> = std::env::args().skip(1).collect();
    if sets.is_empty() {
        sets = vec!["formats".into(), "pcm".into()];
    }
    if let Some(set) = sets
        .iter()
        .find(|s| !["formats", "pcm"].contains(&s.as_str()))
    {
        eprintln!("no fixture set {set} (formats, pcm)");
        std::process::exit(1);
    }
    if !ffmpeg_runs() {
        println!(
            "FFmpeg is not on PATH (`ffmpeg -version` does not run): the committed \
             fixtures stay as they are, none is written. To make them, install FFmpeg \
             built with libmp3lame and libvorbis (the committed files are FFmpeg 9.0's) \
             and run this again."
        );
        return;
    }
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
    for set in sets {
        let result = match set.as_str() {
            "formats" => formats(&fixtures.join("formats")),
            "pcm" => pcm(&fixtures.join("pcm")),
            _ => Err(format!("no fixture set {set} (formats, pcm)")),
        };
        if let Err(e) = result {
            eprintln!("{set}: {e}");
            std::process::exit(1);
        }
    }
}

/// Whether FFmpeg runs at all (`ffmpeg -version`, quietly).
fn ffmpeg_runs() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// A folder to work in and the folder the fixtures go to.
struct Work {
    temp: TempDir,
    out: PathBuf,
}

impl Work {
    fn new(out: &Path) -> Work {
        Work {
            temp: TempDir::new("fixtures"),
            out: out.to_owned(),
        }
    }

    /// `bytes` as `name` in the work folder.
    fn put(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        durable::write_atomic(&self.temp.join(name), bytes).map_err(|e| format!("{name}: {e}"))
    }

    /// File `name` of the work folder.
    fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        std::fs::read(self.temp.join(name)).map_err(|e| format!("{name}: {e}"))
    }

    /// `bytes` as fixture `name`.
    fn keep(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        durable::write_atomic(&self.out.join(name), bytes).map_err(|e| format!("{name}: {e}"))?;
        println!("{name}: {} bytes", bytes.len());
        Ok(())
    }

    /// FFmpeg run in the work folder with `args` (quiet, overwriting).
    fn ffmpeg(&self, args: &[&str]) -> Result<(), String> {
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(args)
            .current_dir(self.temp.path())
            .status()
            .map_err(|e| format!("ffmpeg: {e} (is it on PATH?)"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("ffmpeg {args:?}: {status}"))
        }
    }
}

/// The stereo samples of `frames` frames of `sample`, interleaved.
fn interleaved<T>(frames: usize, sample: impl Fn(usize, usize) -> T) -> Vec<T> {
    (0..frames)
        .flat_map(|i| [sample(i, 0), sample(i, 1)])
        .collect()
}

fn formats(out: &Path) -> Result<(), String> {
    let w = Work::new(out);
    w.put(
        "lossless.wav",
        &wav::pcm24(RATE, 2, &interleaved(LOSSLESS_FRAMES, lossless)),
    )?;
    w.put(
        "lossy.wav",
        &wav::pcm16(RATE, 2, &interleaved(LOSSY_FRAMES, lossy16)),
    )?;
    let png = png_1x1();
    w.put("cover.png", &png)?;
    let tags = [
        "-metadata",
        "title=Format Test",
        "-metadata",
        "artist=Fixture Band",
        "-metadata",
        "album=Formats",
    ];
    let bare = [
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
    ];
    let cover = [
        "-i",
        "cover.png",
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:v",
        "copy",
        "-disposition:v",
        "attached_pic",
    ];
    let run = |parts: &[&[&str]]| w.ffmpeg(&parts.concat());
    let lossless_in: &[&str] = &["-i", "lossless.wav"];
    let lossy_in: &[&str] = &["-i", "lossy.wav"];

    run(&[lossless_in, &bare, &["-c:a", "flac", "lossless.flac"]])?;
    w.keep(
        "lossless.flac",
        &without_padding(&w.read("lossless.flac")?)?,
    )?;
    run(&[
        lossless_in,
        &cover,
        &bare,
        &tags,
        &["-c:a", "alac", "alac.m4a"],
    ])?;
    w.keep("alac.m4a", &w.read("alac.m4a")?)?;
    run(&[lossless_in, &bare, &["-c:a", "alac", "alac.caf"]])?;
    w.keep("alac.caf", &w.read("alac.caf")?)?;

    run(&[
        lossy_in,
        &cover,
        &bare,
        &tags,
        &["-id3v2_version", "3", "-c:a", "libmp3lame", "-b:a", "96k"],
        &["lossy.mp3"],
    ])?;
    w.keep("lossy.mp3", &w.read("lossy.mp3")?)?;
    let picture = format!("METADATA_BLOCK_PICTURE={}", base64(&flac_picture(&png)));
    run(&[
        lossy_in,
        &bare,
        &tags,
        &["-metadata", &picture],
        &["-c:a", "libvorbis", "-q:a", "0", "lossy.ogg"],
    ])?;
    w.keep("lossy.ogg", &w.read("lossy.ogg")?)?;
    run(&[
        lossy_in,
        &bare,
        &["-ac", "1", "-t", "0.25", "-c:a", "mp2", "-b:a", "64k"],
        &["lossy.mp2"],
    ])?;
    w.keep("lossy.mp2", &w.read("lossy.mp2")?)?;

    // AAC-LC with the encoder's edit list, without noise substitution.
    run(&[
        lossy_in,
        &cover,
        &bare,
        &tags,
        &["-c:a", "aac", "-b:a", "96k", "-aac_pns", "0", "aac.m4a"],
    ])?;
    w.keep("aac.m4a", &w.read("aac.m4a")?)?;
    run(&[
        lossy_in,
        &bare,
        &["-ac", "1", "-t", "0.1", "-c:a", "aac", "-b:a", "32k"],
        &["lc-mono.m4a"],
    ])?;
    let lc_mono = w.read("lc-mono.m4a")?;
    // The stream's AudioSpecificConfig: LC, 44.1 kHz, mono, then the sync
    // extension 0x2b7 for SBR, absent.
    let lc = [0x12, 0x08, 0x56, 0xe5, 0x00];
    // SBR present, at 88.2 kHz: HE-AAC signalled backward compatibly.
    let he = [0x12, 0x08, 0x56, 0xe5, 0x88];
    w.keep("he-aac.m4a", &replaced(&lc_mono, &lc, &he)?)?;
    // An LC core at 22.05 kHz in a 44.1 kHz track, SBR unsignalled.
    let implicit = [0x13, 0x88, 0x00, 0x00, 0x00];
    w.keep("he-aac-implicit.m4a", &replaced(&lc_mono, &lc, &implicit)?)
}

fn pcm(out: &Path) -> Result<(), String> {
    let w = Work::new(out);
    for (rate, bits) in [(44_100u32, 16u32), (48_000, 24)] {
        let name = format!("ramp-{rate}-{bits}bit");
        let samples = interleaved(PCM_FRAMES, |i, c| ramp(i, c, bits));
        let file = if bits == 16 {
            let samples: Vec<i16> = samples.iter().map(|&s| s as i16).collect();
            wav::pcm16(rate, 2, &samples)
        } else {
            wav::pcm24(rate, 2, &samples)
        };
        let (wav, flac) = (format!("{name}.wav"), format!("{name}.flac"));
        w.put(&wav, &file)?;
        w.ffmpeg(&[
            "-i",
            &wav,
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-c:a",
            "flac",
            &flac,
        ])?;
        w.keep(&flac, &w.read(&flac)?)?;
    }
    Ok(())
}

/// A FLAC file without the PADDING metadata blocks its encoder leaves.
fn without_padding(data: &[u8]) -> Result<Vec<u8>, String> {
    let broken = || "a broken FLAC file".to_owned();
    if data.get(..4) != Some(b"fLaC") {
        return Err(broken());
    }
    let mut at = 4;
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    loop {
        let head = data.get(at..at + 4).ok_or_else(broken)?;
        let last = head[0] & 0x80 != 0;
        let length = u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize;
        let block = data.get(at..at + 4 + length).ok_or_else(broken)?;
        if head[0] & 0x7f != 1 {
            blocks.push(block.to_vec());
        }
        at += 4 + length;
        if last {
            break;
        }
    }
    for block in &mut blocks {
        block[0] &= 0x7f;
    }
    blocks.last_mut().ok_or_else(broken)?[0] |= 0x80;
    Ok([b"fLaC".as_slice(), &blocks.concat(), &data[at..]].concat())
}

/// `data` with the one occurrence of `old` replaced by `new` (as long).
fn replaced(data: &[u8], old: &[u8], new: &[u8]) -> Result<Vec<u8>, String> {
    let at: Vec<usize> = (data.windows(old.len()).enumerate())
        .filter(|(_, w)| *w == old)
        .map(|(i, _)| i)
        .collect();
    let &[at] = at.as_slice() else {
        return Err(format!(
            "{old:02x?} is in the file {} times, not once",
            at.len()
        ));
    };
    let mut out = data.to_vec();
    out[at..at + new.len()].copy_from_slice(new);
    Ok(out)
}

/// A 1×1 PNG, 8-bit RGB, its one pixel (0xc0, 0x40, 0x20).
fn png_1x1() -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
        out.extend((body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend(kind);
        out.extend(body);
        let crc = crc32(&out[start..]);
        out.extend(crc.to_be_bytes());
    }
    let mut header = Vec::new();
    header.extend(1u32.to_be_bytes());
    header.extend(1u32.to_be_bytes());
    // 8 bits, RGB, deflate, no filter method beyond the standard, no
    // interlace.
    header.extend([8, 2, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut png, b"IHDR", &header);
    // The row: filter 0, then the pixel.
    chunk(&mut png, b"IDAT", &zlib(&[0x00, 0xc0, 0x40, 0x20]));
    chunk(&mut png, b"IEND", &[]);
    png
}

/// `data` as a zlib stream the way zlib's default level writes so few
/// bytes: one block of fixed Huffman codes, every byte a literal.
fn zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x9c];
    let (mut bits, mut count) = (0u32, 0u32);
    let mut put = |out: &mut Vec<u8>, value: u32, len: u32| {
        bits |= value << count;
        count += len;
        while count >= 8 {
            out.push(bits as u8);
            bits >>= 8;
            count -= 8;
        }
    };
    // The last block, of fixed codes.
    put(&mut out, 1, 1);
    put(&mut out, 1, 2);
    // A Huffman code goes most significant bit first.
    let code = |out: &mut Vec<u8>, put: &mut dyn FnMut(&mut Vec<u8>, u32, u32), c: u32, len| {
        let reversed = c.reverse_bits() >> (32 - len);
        put(out, reversed, len);
    };
    for &b in data {
        let (c, len) = if b < 144 {
            (0x30 + u32::from(b), 8)
        } else {
            (0x190 + u32::from(b) - 144, 9)
        };
        code(&mut out, &mut put, c, len);
    }
    // The end of the block, then the bits left to a whole byte.
    code(&mut out, &mut put, 0, 7);
    put(&mut out, 0, 7);
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend(((b << 16) | a).to_be_bytes());
    out
}

/// The CRC-32 of `data` (PNG's, zlib's).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A FLAC `METADATA_BLOCK_PICTURE` of `png` (front cover, 1×1, 24 bits).
fn flac_picture(png: &[u8]) -> Vec<u8> {
    let mime = b"image/png";
    let mut body = Vec::new();
    for v in [3, mime.len() as u32] {
        body.extend(v.to_be_bytes());
    }
    body.extend(mime);
    // No description, then width, height, depth, colours, length.
    for v in [0, 1, 1, 24, 0, png.len() as u32] {
        body.extend(v.to_be_bytes());
    }
    body.extend(png);
    body
}

/// `data` in standard base64, padded.
fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for group in data.chunks(3) {
        let n = group
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= group.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}
