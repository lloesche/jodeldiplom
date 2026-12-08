//! A story scene's picture as 3D Gaussians ([`Splats`]), kept beside the
//! picture like its parts, a file for each model that makes them
//! ([`Maker`]: `<picture>.sharp`, `<picture>.infinisplat`, each made by its
//! camera model, [`super::camera`]); the backdrop shows any, chosen in
//! turn.
//!
//! The camera the Gaussians are seen from is the picture's own: at the
//! origin, looking down +z, x to the right, y down (OpenCV's), the
//! picture's centre on the axis, distances in metres. They stop at the
//! picture's edges.
//!
//! To draw them at any size W × H: focal lengths `fx = W · focal_x`,
//! `fy = H · focal_y` in pixels, the principal point at the centre; the
//! means need nothing more. They are made to be drawn at about their grid
//! ([`Splats::grid`]): no gaps there.

use std::path::{Path, PathBuf};

use jodel_tensors::half::{f16_to_f32, f32_to_f16};

use crate::store::cache;
use crate::store::pieces::registry::{SCENE_INFINISPLAT, SCENE_SHARP};
use crate::store::pieces::PieceId;

/// The picture's horizontal field of view the camera is told, in degrees
/// (the picture taken as a 55° shot, its principal point at its centre).
pub const FOV_DEGREES: f32 = 55.0;

/// Which model made a picture's Gaussians: where they are kept beside it
/// and what made them ([`Maker::version`]: made again when it changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Maker {
    /// SHARP: `<picture>.sharp`.
    Sharp,
    /// InfiniSplat: `<picture>.infinisplat`.
    InfiniSplat,
}
impl Maker {
    /// Every maker, SHARP's first (the reference the other is held to):
    /// each one's Gaussians made, swept and purged always.
    pub const ALL: [Maker; 2] = [Maker::Sharp, Maker::InfiniSplat];

    /// The next maker in [`Maker::ALL`] (none after the last).
    pub fn next(self) -> Option<Maker> {
        let at = Maker::ALL.iter().position(|&m| m == self)?;
        Maker::ALL.get(at + 1).copied()
    }

    /// The ending of its Gaussians' files.
    pub fn extension(self) -> &'static str {
        super::camera::camera(self).extension
    }

    /// Whether its Gaussians of the picture at `picture` of `hash` are
    /// owed: none made from it as this player makes them (only their
    /// file's head read; one that cannot be read now is owed).
    pub fn owed(self, picture: &Path, hash: &str) -> bool {
        !matches!(self.made(picture, hash), Ok(true))
    }

    /// The song's piece its Gaussians are committed as.
    pub fn piece(self) -> PieceId {
        match self {
            Maker::Sharp => SCENE_SHARP,
            Maker::InfiniSplat => SCENE_INFINISPLAT,
        }
    }

    /// How it is named on screen and in the trace.
    pub fn label(self) -> &'static str {
        match self {
            Maker::Sharp => "SHARP",
            Maker::InfiniSplat => "InfiniSplat",
        }
    }

    /// Its Gaussians' file of the picture `picture`: beside it.
    pub fn file(self, picture: &Path) -> PathBuf {
        picture.with_extension(self.extension())
    }

    /// What makes its Gaussians as this player makes them.
    pub fn version(self) -> &'static str {
        super::camera::camera(self).version
    }

    /// Its Gaussians kept for the picture `picture` of `hash`, where made
    /// as this player makes them; an error where their file is there but
    /// cannot be read now.
    pub fn read(self, picture: &Path, hash: &str) -> std::io::Result<Option<Splats>> {
        let file = crate::store::mover::locate(&self.file(picture));
        let bytes = match std::fs::read(file) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let ours = |(made, s): (String, Splats)| {
            (made == self.version() && s.picture == hash).then_some(s)
        };
        Ok(from_bytes(&bytes).and_then(ours))
    }

    /// [`Maker::read`], none where it cannot be read now.
    pub fn kept(self, picture: &Path, hash: &str) -> Option<Splats> {
        self.read(picture, hash).ok().flatten()
    }

    /// Whether its Gaussians kept for the picture `picture` of `hash` were
    /// made as this player makes them from that picture: only their file's
    /// head is read (what made them and from what), never the Gaussians;
    /// an error where their file is there but cannot be read now.
    pub fn made(self, picture: &Path, hash: &str) -> std::io::Result<bool> {
        use std::io::Read;
        let file = crate::store::mover::locate(&self.file(picture));
        let mut file = match std::fs::File::open(file) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        let mut head = [0u8; 9];
        if file.read_exact(&mut head).is_err() {
            return Ok(false);
        }
        let Some(len) = cache::first_len(&head, MAGIC, &cache::SCENE_SPLATS) else {
            return Ok(false);
        };
        if len > MOST_META {
            return Ok(false);
        }
        let mut meta = vec![0u8; len];
        if file.read_exact(&mut meta).is_err() {
            return Ok(false);
        }
        Ok(Meta::of(&meta).is_some_and(|m| m.made == self.version() && m.picture == hash))
    }

    /// Keeps `splats`, its Gaussians of the picture `picture`, beside it;
    /// refused where their fields do not fit or a value is not a finite
    /// number (what is kept always reads back).
    pub fn keep(self, picture: &Path, splats: &Splats) -> Result<(), String> {
        if !splats.whole() {
            return Err("Gaussians whose fields do not fit".into());
        }
        if !splats.finite() {
            return Err("Gaussians with a value that is not a number".into());
        }
        let path = crate::store::mover::current(&self.file(picture));
        durable::write_atomic(&path, &to_bytes(self.version(), splats))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// A picture's Gaussians, in its camera's frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Splats {
    /// The picture's hash ([`super::picture_hash`]): made from that
    /// picture.
    pub picture: String,
    /// The horizontal focal length as a part of the picture's width.
    pub focal_x: f32,
    /// The vertical focal length as a part of the picture's height.
    pub focal_y: f32,
    /// The size they are made to be drawn at, pixels across and down (the
    /// picture's part of their grid): drawn at about it, none leaves a gap.
    pub grid: (u32, u32),
    /// How many of the first are the surface's (the rest fill behind).
    pub surface: usize,
    /// Each Gaussian's centre (metres).
    pub means: Vec<[f32; 3]>,
    /// Its opacity, 0..=1.
    pub opacity: Vec<f32>,
    /// Its scale along its own axes (standard deviations, metres).
    pub scales: Vec<[f32; 3]>,
    /// Its rotation, a unit quaternion (w, x, y, z).
    pub rotations: Vec<[f32; 4]>,
    /// Its colour as seen from the camera, sRGB-encoded as the picture is.
    pub colours: Vec<[u8; 3]>,
}

impl Splats {
    /// How many Gaussians.
    pub fn count(&self) -> usize {
        self.means.len()
    }

    /// Whether the fields fit each other (as read, and before keeping).
    pub(super) fn whole(&self) -> bool {
        let n = self.means.len();
        self.opacity.len() == n
            && self.scales.len() == n
            && self.rotations.len() == n
            && self.colours.len() == n
            && self.surface <= n
            && self.grid.0 > 0
            && self.grid.1 > 0
    }

    /// Whether every value is a finite number (as kept, and as read).
    fn finite(&self) -> bool {
        [self.focal_x, self.focal_y].iter().all(|v| v.is_finite())
            && (self.means.iter().flatten())
                .chain(&self.opacity)
                .chain(self.scales.iter().flatten())
                .chain(self.rotations.iter().flatten())
                .all(|v| v.is_finite())
    }
}

/// The most bytes the text at a Gaussians' file's head takes.
const MOST_META: usize = 4096;

const MAGIC: &[u8; 4] = b"JDLG";

/// A centre's place on the picture (x/z, y/z) is kept in steps of this,
/// up to ±2: the field of view stays well inside.
const PLACE_STEP: f32 = 1.0 / 16384.0;

/// The nearest a centre is kept (metres): nearer is clamped to it.
const LEAST_DEPTH: f32 = 1e-3;
/// The farthest (f16's largest finite value, metres): farther is clamped
/// to it.
const MOST_DEPTH: f32 = 65504.0;

/// Gaussians as kept ([`cache::frame`]d, `JDLG`), 20 bytes each: a text of
/// what made them, the picture, the focal lengths and the grid; then the
/// centres (each one's place on the picture, x/z and y/z, in
/// [`PLACE_STEP`]s as i16: a tenth of a pixel at 1344 wide; its depth z
/// as f16, 0.05 % apart), the opacities (a byte, 1/255 apart: below 1/255
/// nothing is drawn), the scales' logarithms
/// (f16: 0.05 % apart over the decades they span), the rotations (a
/// signed byte a component, normalised again on reading), the colours (a
/// byte a channel).
pub fn to_bytes(made: &str, s: &Splats) -> Vec<u8> {
    assert!(s.whole(), "Gaussians whose fields do not fit");
    let meta = format!(
        "made {made}\npicture {}\nfocal {} {}\ngrid {} {}\nsurface {}\n",
        s.picture, s.focal_x, s.focal_y, s.grid.0, s.grid.1, s.surface
    );
    let halves = |values: &mut dyn Iterator<Item = f32>| -> Vec<u8> {
        values.flat_map(|v| f32_to_f16(v).to_le_bytes()).collect()
    };
    let means: Vec<u8> = (s.means.iter())
        .flat_map(|&[x, y, z]| {
            let z = z.clamp(LEAST_DEPTH, MOST_DEPTH);
            let place = |v: f32| (v / z / PLACE_STEP).round().clamp(-32767.0, 32767.0) as i16;
            let [a, b] = place(x).to_le_bytes();
            let [c, d] = place(y).to_le_bytes();
            let [e, f] = f32_to_f16(z).to_le_bytes();
            [a, b, c, d, e, f]
        })
        .collect();
    let opacity: Vec<u8> = s
        .opacity
        .iter()
        .map(|o| (o.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let scales = halves(&mut s.scales.iter().flatten().map(|v| v.max(1e-30).ln()));
    let rotations: Vec<u8> = s
        .rotations
        .iter()
        .flat_map(|q| {
            let n = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            q.map(|v| ((v / n * 127.0).round() as i8) as u8)
        })
        .collect();
    let colours: Vec<u8> = s.colours.iter().flatten().copied().collect();
    cache::frame(
        MAGIC,
        &cache::SCENE_SPLATS,
        &[
            meta.as_bytes(),
            &means,
            &opacity,
            &scales,
            &rotations,
            &colours,
        ],
    )
}

/// What made Gaussians and the Gaussians, from [`to_bytes`]'s bytes; none
/// where they are not of this schema, do not fit together or hold a value
/// that is not a finite number.
pub fn from_bytes(bytes: &[u8]) -> Option<(String, Splats)> {
    let parts = cache::unframe(bytes, MAGIC, &cache::SCENE_SPLATS)?;
    let [meta, means, opacity, scales, rotations, colours] = parts[..] else {
        return None;
    };
    let Meta {
        made,
        picture,
        focal: (focal_x, focal_y),
        grid,
        surface,
    } = Meta::of(meta)?;
    let n = opacity.len();
    if means.len() != n * 6
        || scales.len() != n * 6
        || rotations.len() != n * 4
        || colours.len() != n * 3
    {
        return None;
    }
    let halves = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&w| f16_to_f32(u16::from_le_bytes(w)))
            .collect()
    };
    let splats = Splats {
        picture,
        focal_x,
        focal_y,
        grid,
        surface,
        means: (means.as_chunks::<6>().0.iter())
            .map(|m| {
                let z = f16_to_f32(u16::from_le_bytes([m[4], m[5]]));
                let place = |a, b| f32::from(i16::from_le_bytes([a, b])) * PLACE_STEP * z;
                [place(m[0], m[1]), place(m[2], m[3]), z]
            })
            .collect(),
        opacity: opacity.iter().map(|&o| f32::from(o) / 255.0).collect(),
        scales: halves(scales)
            .into_iter()
            .map(f32::exp)
            .collect::<Vec<_>>()
            .as_chunks::<3>()
            .0
            .to_vec(),
        rotations: rotations
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| {
                let q = q.map(|b| f32::from(b as i8) / 127.0);
                let n = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                q.map(|v| v / n)
            })
            .collect(),
        colours: colours.as_chunks::<3>().0.to_vec(),
    };
    (splats.finite() && splats.whole()).then_some((made, splats))
}

/// The text at a Gaussians' file's head ([`to_bytes`]).
struct Meta {
    made: String,
    picture: String,
    focal: (f32, f32),
    grid: (u32, u32),
    surface: usize,
}

impl Meta {
    /// It read from its bytes; none where a line is missing or not read.
    fn of(meta: &[u8]) -> Option<Meta> {
        let meta = std::str::from_utf8(meta).ok()?;
        let line = |key: &str| -> Option<Vec<&str>> {
            let rest = meta
                .lines()
                .find_map(|l| l.strip_prefix(key)?.strip_prefix(' '))?;
            Some(rest.split(' ').collect())
        };
        let focal: Vec<f32> = line("focal")?
            .iter()
            .map(|w| w.parse().ok())
            .collect::<Option<_>>()?;
        let [x, y] = focal[..] else {
            return None;
        };
        let [w, h] = line("grid")?[..] else {
            return None;
        };
        let grid = (w.parse().ok()?, h.parse().ok()?);
        Some(Meta {
            made: line("made")?.join(" "),
            picture: line("picture")?.first()?.to_string(),
            focal: (x, y),
            grid,
            surface: line("surface")?.first()?.parse().ok()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the samples are said to be made by.
    const MADE: &str = "a-maker";

    /// A few Gaussians.
    fn sample() -> Splats {
        let n = 24;
        let f = |i: usize, k: usize| ((i * 7 + k * 3) % 11) as f32 / 11.0;
        Splats {
            picture: "abc123".into(),
            focal_x: 0.96,
            focal_y: 1.68,
            grid: (640, 360),
            surface: 10,
            means: (0..n)
                .map(|i| [f(i, 0) - 0.5, f(i, 1) - 0.5, 1.0 + 3.0 * f(i, 2)])
                .collect(),
            opacity: (0..n).map(|i| f(i, 3)).collect(),
            scales: (0..n)
                .map(|i| [3e-4 + f(i, 4), 1e-3, 0.02 * f(i, 5) + 1e-5])
                .collect(),
            rotations: (0..n).map(|i| [0.5, -0.5, 0.5 * f(i, 6), 0.5]).collect(),
            colours: (0..n).map(|i| [i as u8, 255 - i as u8, 7]).collect(),
        }
    }

    #[test]
    fn gaussians_come_back_as_kept_within_their_precision() {
        let s = sample();
        let (made, back) = from_bytes(&to_bytes(MADE, &s)).expect("read back");
        assert_eq!(made, MADE);
        assert_eq!(back.picture, "abc123");
        assert_eq!((back.focal_x, back.focal_y, back.surface), (0.96, 1.68, 10));
        assert_eq!(back.grid, (640, 360));
        assert_eq!(back.colours, s.colours);
        for i in 0..s.count() {
            for k in 0..3 {
                // The depth's half a step, the place's on top.
                let (m, z) = (s.means[i][k], s.means[i][2]);
                let place = if k < 2 { 0.5 * PLACE_STEP * z } else { 0.0 };
                assert!((back.means[i][k] - m).abs() <= m.abs() * 4.9e-4 + place + 1e-7);
                let r = back.scales[i][k] / s.scales[i][k];
                assert!((r - 1.0).abs() < 5e-3, "{r}");
            }
            assert!((back.opacity[i] - s.opacity[i]).abs() <= 0.5 / 255.0 + 1e-6);
            let n = s.rotations[i].iter().map(|v| v * v).sum::<f32>().sqrt();
            for k in 0..4 {
                assert!((back.rotations[i][k] - s.rotations[i][k] / n).abs() < 0.01);
            }
        }
    }

    #[test]
    fn broken_or_other_files_are_not_read() {
        let bytes = to_bytes(MADE, &sample());
        assert!(from_bytes(&bytes[..bytes.len() - 1]).is_none());
        let mut other = bytes.clone();
        other[4] = 99;
        assert!(from_bytes(&other).is_none());
        assert!(from_bytes(b"JDLS").is_none());
    }

    #[test]
    fn values_that_are_not_numbers_are_not_read() {
        let mut s = sample();
        s.focal_x = f32::NAN;
        assert!(from_bytes(&to_bytes(MADE, &s)).is_none());
        let mut s = sample();
        s.scales[3][1] = f32::INFINITY;
        assert!(from_bytes(&to_bytes(MADE, &s)).is_none());
    }

    /// Kept beside their picture: read only for it, made as this player
    /// makes them from its file's head alone; a centre too far kept at the
    /// farthest; Gaussians with a value that is not a number refused.
    #[test]
    fn kept_gaussians_are_read_only_for_their_picture() {
        let dir = jodel_testkit::TempDir::new("splats");
        let picture = dir.join("scene-01.png");
        let maker = Maker::Sharp;
        assert_eq!(maker.file(&picture), dir.join("scene-01.sharp"));
        let mut s = sample();
        s.means[1][2] = 1e6;
        maker.keep(&picture, &s).unwrap();
        assert!(maker.made(&picture, "abc123").unwrap());
        assert!(!maker.made(&picture, "another").unwrap());
        assert!(!maker.made(&dir.join("scene-02.png"), "abc123").unwrap());
        let back = maker.kept(&picture, "abc123").expect("read back");
        assert_eq!(back.count(), s.count());
        assert_eq!(back.means[1][2], MOST_DEPTH);
        assert!(maker.kept(&picture, "another").is_none());
        let mut bad = s.clone();
        bad.opacity[0] = f32::NAN;
        assert!(maker.keep(&picture, &bad).is_err());
    }

    /// SHARP's Gaussians beside InfiniSplat's, each in a file of its own:
    /// each maker reads only its own (the same layout, another maker named),
    /// and one's file is never the other's.
    #[test]
    fn each_maker_keeps_and_reads_its_own_file() {
        let dir = jodel_testkit::TempDir::new("splats-makers");
        let picture = dir.join("07.png");
        assert_eq!(
            Maker::InfiniSplat.file(&picture),
            dir.join("07.infinisplat")
        );
        let mut sharp = sample();
        sharp.grid = (1344, 768);
        sharp.surface = sharp.count();
        Maker::Sharp.keep(&picture, &sharp).unwrap();
        assert!(Maker::Sharp.made(&picture, "abc123").unwrap());
        assert!(!Maker::InfiniSplat.made(&picture, "abc123").unwrap());
        assert!(Maker::InfiniSplat.kept(&picture, "abc123").is_none());
        let back = Maker::Sharp.kept(&picture, "abc123").expect("SHARP's read");
        assert_eq!((back.grid, back.surface), ((1344, 768), sharp.count()));
        Maker::InfiniSplat.keep(&picture, &sample()).unwrap();
        let infinisplat = Maker::InfiniSplat
            .kept(&picture, "abc123")
            .expect("InfiniSplat's read");
        assert_eq!(infinisplat.grid, (640, 360));
        // A file of one maker put where the other's goes is not the
        // other's: what made it is in it.
        let bytes = std::fs::read(Maker::Sharp.file(&picture)).unwrap();
        durable::write_atomic(&Maker::InfiniSplat.file(&picture), &bytes).unwrap();
        assert!(!Maker::InfiniSplat.made(&picture, "abc123").unwrap());
    }

    /// A file of the first layout (no grid) is not read, head and all.
    #[test]
    fn a_file_without_its_grid_is_not_read() {
        let bytes = to_bytes(Maker::Sharp.version(), &sample());
        let parts = cache::unframe(&bytes, MAGIC, &cache::SCENE_SPLATS).unwrap();
        let meta = std::str::from_utf8(parts[0]).unwrap();
        let first: String = meta
            .lines()
            .filter(|l| !l.starts_with("grid "))
            .map(|l| format!("{l}\n"))
            .collect();
        let mut rest: Vec<&[u8]> = vec![first.as_bytes()];
        rest.extend(&parts[1..]);
        let dir = jodel_testkit::TempDir::new("splats-no-grid");
        let picture = dir.join("01.png");
        for version in [1, cache::SCENE_SPLATS.version] {
            let schema = cache::Schema::cache(cache::SCENE_SPLATS.name, version);
            let without = cache::frame(MAGIC, &schema, &rest);
            assert!(from_bytes(&without).is_none(), "version {version}");
            durable::write_atomic(&Maker::Sharp.file(&picture), &without).unwrap();
            assert!(!Maker::Sharp.made(&picture, "abc123").unwrap());
        }
    }
}
