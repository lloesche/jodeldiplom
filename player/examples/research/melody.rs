//! The voice's pitch as the research tools keep it: `melody.tsv` in a
//! song's folder, rows of `SECONDS<TAB>MIDI<TAB>SURE` every 10 ms (the MIDI
//! note with its fraction, 0 where there is none; how sure, 0 to 1).

use std::fmt::Write as _;
use std::path::Path;

use jodel_lyrics::notes::Pitch;

/// The pitch of `voice` (16 kHz mono), kept in `dir`'s `melody.tsv`: read
/// from there where it is, else made as the player makes it and kept.
pub fn melody_in(dir: &Path, voice: &[f32]) -> Pitch {
    let kept = dir.join("melody.tsv");
    if let Some(pitch) = std::fs::read_to_string(&kept).ok().and_then(|t| parse(&t)) {
        return pitch;
    }
    let pitch = jodeldiplom::work::lyrics::timer::voice_pitch(voice);
    let mut text = String::new();
    for (i, (&c, &s)) in pitch.cents.iter().zip(&pitch.sure).enumerate() {
        let _ = writeln!(
            text,
            "{:.2}\t{:.2}\t{:.3}",
            i as f64 / jodel_lyrics::notes::PITCH_FPS,
            f64::from(c) / 100.0,
            f64::from(s) / 255.0
        );
    }
    if let Err(e) = durable::write_atomic(&kept, text.as_bytes()) {
        eprintln!("{}: not kept: {e}", kept.display());
    }
    pitch
}

/// The pitch in `text`, `melody.tsv`'s rows.
fn parse(text: &str) -> Option<Pitch> {
    let mut pitch = Pitch::default();
    for row in text.lines() {
        let mut cells = row.split('\t').skip(1);
        let midi: f64 = cells.next()?.trim().parse().ok()?;
        let sure: f64 = cells.next()?.trim().parse().ok()?;
        pitch.cents.push((midi * 100.0).round() as u16);
        pitch.sure.push((sure * 255.0).round() as u8);
    }
    Some(pitch)
}
