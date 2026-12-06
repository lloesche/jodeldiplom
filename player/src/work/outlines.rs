//! Each song's stems' rough outlines, for the queue's stems icon
//! ([`StemOutlines`]): made once, by the analysis's thread, when its stems
//! are kept and it has none (from the stems' levels its waveform keeps,
//! else from the stems themselves), and kept in the song's folder
//! ([`crate::store::song::OUTLINES`], [`STEM_OUTLINES`]), about 2.5 kB.
//! Nothing reads the audio for them again: what made them (their own
//! version, and the size of the stems file they are of) is in the file,
//! and ones of other stems are made again.

use std::path::Path;

use jodel_playback::stem_file::StemFile;
use jodel_rhythm::stems::Stem;
use jodel_rhythm::waveform::{Waveform, FLOOR_DB};

use crate::core::{StemOutlines, OUTLINE_POINTS};
use crate::store::cache::STEM_OUTLINES;
use crate::store::pieces::registry::{
    OUTLINES_FILE, STEM_OUTLINES as STEM_OUTLINES_PIECE, WAVEFORMS, WAVE_FILE,
};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{self, check, single};

/// How the outlines are made: another way raises it, and every song's are
/// made again.
pub const VERSION: u32 = 1;

/// `outlines` as the file holds them, made from stems of `stems` bytes,
/// its header in front: what made them, then a line a stem, its name and
/// its levels in hex.
pub fn to_text(outlines: &StemOutlines, stems: u64) -> String {
    let mut body = format!("made {VERSION} stems {stems}\n");
    for (stem, levels) in Stem::ALL.iter().zip(&outlines.levels) {
        let hex: String = levels.iter().map(|l| format!("{l:02x}")).collect();
        body += &format!("{} {hex}\n", stem.id());
    }
    STEM_OUTLINES.wrap(&body)
}

/// The outlines in a file's `text`, where they were made this way from
/// stems of `stems` bytes; none else.
pub fn from_text(text: &str, stems: u64) -> Option<StemOutlines> {
    let mut lines = STEM_OUTLINES.body(text)?.lines();
    if lines.next()? != format!("made {VERSION} stems {stems}") {
        return None;
    }
    let mut levels: [Vec<u8>; 4] = Default::default();
    for (stem, out) in Stem::ALL.iter().zip(&mut levels) {
        let hex = lines.next()?.strip_prefix(stem.id())?.strip_prefix(' ')?;
        if hex.len() != 2 * OUTLINE_POINTS {
            return None;
        }
        *out = (0..OUTLINE_POINTS)
            .map(|k| u8::from_str_radix(hex.get(2 * k..2 * k + 2)?, 16).ok())
            .collect::<Option<Vec<u8>>>()?;
    }
    Some(StemOutlines { levels })
}

/// The song's outlines in its folder `song` (whose stems are kept): read
/// where they are kept for these stems, else made and kept (none: its
/// stems not kept, or not read).
pub fn of(song: &Path) -> Option<StemOutlines> {
    let stems = crate::store::mover::locate(&crate::store::stems::file_in(song));
    let size = std::fs::metadata(&stems).ok()?.len();
    let piece = pieces::find(&pieces::PIECES, STEM_OUTLINES_PIECE)?;
    let outlines = crate::store::song::OUTLINES;
    // Not read now: not made again for that.
    let kept = single::read(song, STEM_OUTLINES_PIECE, &OUTLINES_FILE, outlines).ok()?;
    let digests = check::digests(piece, &SongWorld::of(song));
    // Kept: where they stand (made for these stems, of the waveforms as
    // they are now).
    let stand = |m: &Option<pieces::Manifest>| {
        m.as_ref()
            .is_none_or(|m| check::judge(piece, Some(m), &digests) == pieces::State::Current)
    };
    if let Some(kept) = kept.filter(|k| stand(&k.manifest)) {
        if let Some(found) = from_text(&String::from_utf8_lossy(&kept.bytes), size) {
            // Kept before manifests: taken over as they are.
            if kept.manifest.is_none() {
                let how = Some("stems.outlines.txt kept before manifests");
                let to = (outlines, how);
                if let Err(e) =
                    single::write(song, piece, &OUTLINES_FILE, &digests, &kept.bytes, to)
                {
                    crate::trace::note(format_args!("outlines: {}: {e}", song.display()));
                }
            }
            return Some(found);
        }
    }
    let wave = single::read(song, WAVEFORMS, &WAVE_FILE, crate::store::song::WAVE).ok()?;
    let from_wave = wave.and_then(|k| Waveform::from_bytes(&k.bytes));
    let made = match from_wave.as_ref().and_then(of_waveform) {
        Some(outlines) => outlines,
        None => of_stems(&mut StemFile::open(&stems).ok()?)?,
    };
    let bytes = to_text(&made, size);
    if let Err(e) = single::write(
        song,
        piece,
        &OUTLINES_FILE,
        &digests,
        bytes.as_bytes(),
        (outlines, None),
    ) {
        crate::trace::note(format_args!("outlines: {}: {e}", song.display()));
    }
    Some(made)
}

/// The outlines of the stems' levels `wave` keeps (none: it keeps none).
pub fn of_waveform(wave: &Waveform) -> Option<StemOutlines> {
    let stems = wave.stems.as_ref()?;
    let levels = std::array::from_fn(|k| squeeze(&stems[k].rms));
    Some(StemOutlines { levels })
}

/// `levels` frame by frame, as [`OUTLINE_POINTS`] points: each the mean of
/// its frames (0 where there are none).
fn squeeze(levels: &[u8]) -> Vec<u8> {
    (0..OUTLINE_POINTS)
        .map(|k| {
            let from = k * levels.len() / OUTLINE_POINTS;
            let to = ((k + 1) * levels.len() / OUTLINE_POINTS).max(from + 1);
            let part = levels.get(from..to.min(levels.len())).unwrap_or(&[]);
            let sum: usize = part.iter().map(|&l| usize::from(l)).sum();
            (sum / part.len().max(1)) as u8
        })
        .collect()
}

/// The outlines of the stems in `file`, read through once (none: not
/// read).
fn of_stems(file: &mut StemFile) -> Option<StemOutlines> {
    let frames = file.frames().max(1);
    let mut sums = [[0.0f64; OUTLINE_POINTS]; 4];
    let mut counts = [0u64; OUTLINE_POINTS];
    let mut at = 0u64;
    while at < file.frames() {
        let stems = file
            .read(at, jodel_playback::stems::RATE as usize * 10)
            .ok()?;
        let n = stems[Stem::Bass][0].len();
        if n == 0 {
            break;
        }
        for i in 0..n {
            let point = ((at + i as u64) * OUTLINE_POINTS as u64 / frames) as usize;
            let point = point.min(OUTLINE_POINTS - 1);
            counts[point] += 1;
            for (s, (_, sides)) in stems.iter().enumerate() {
                let x = f64::from(sides[0][i] + sides[1][i]) * 0.5;
                sums[s][point] += x * x;
            }
        }
        at += n as u64;
    }
    let levels = std::array::from_fn(|s| {
        (0..OUTLINE_POINTS)
            .map(|p| level((sums[s][p] / counts[p].max(1) as f64).sqrt()))
            .collect()
    });
    Some(StemOutlines { levels })
}

/// A magnitude (full scale 1) as a byte on the dB scale from [`FLOOR_DB`]
/// to full scale, as the waveform's levels are.
fn level(magnitude: f64) -> u8 {
    if magnitude <= 0.0 {
        return 0;
    }
    let db = 20.0 * magnitude.log10();
    ((db - FLOOR_DB) / -FLOOR_DB * 255.0)
        .clamp(0.0, 255.0)
        .round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use jodel_rhythm::waveform::Lane;

    fn wave() -> Waveform {
        let lane = |k: u8| Lane {
            peak: vec![k; 1000],
            rms: (0..1000).map(|i| (i % 250) as u8 / 2 + k).collect(),
        };
        Waveform {
            mix: lane(0),
            stems: Some([lane(1), lane(2), lane(3), lane(4)]),
            melody: None,
        }
    }

    /// Outlines read back from their file for the stems they were made of,
    /// and not for others.
    #[test]
    fn outlines_read_back_for_their_stems() {
        let outlines = of_waveform(&wave()).unwrap();
        assert!(outlines.levels.iter().all(|l| l.len() == OUTLINE_POINTS));
        let text = to_text(&outlines, 1234);
        assert!(text.len() < 3000, "{}", text.len());
        assert_eq!(from_text(&text, 1234), Some(outlines));
        assert_eq!(from_text(&text, 1235), None, "other stems");
    }

    /// A song's outlines are made once, from its waveform (its stems not
    /// read), kept in its folder and read back from there after: the
    /// waveform gone, still there.
    #[test]
    fn outlines_are_made_once_and_read_back() {
        let dir = jodel_testkit::TempDir::new("outlines");
        let song = dir.path().to_path_buf();
        durable::write_atomic(&crate::store::stems::file_in(&song), b"not read").unwrap();
        let wave_file = song.join(crate::store::song::WAVE);
        durable::write_atomic(&wave_file, &wave().to_bytes()).unwrap();
        let made = of(&song).unwrap();
        let committed = crate::store::pieces::commit::read(&song, STEM_OUTLINES_PIECE).unwrap();
        assert!(committed.is_some_and(|m| song.join(&m.outputs[0].name).is_file()));
        std::fs::remove_file(&wave_file).unwrap();
        assert_eq!(of(&song), Some(made), "read back, nothing made");
        // Other stems (another size): made again, here from nothing.
        durable::write_atomic(&crate::store::stems::file_in(&song), b"others").unwrap();
        assert_eq!(of(&song), None);
    }
}
