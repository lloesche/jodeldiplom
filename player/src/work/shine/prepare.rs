//! The original singer's phrases measured and kept as a song is prepared
//! (the lyrics' worker's thread for them: `crate::work::lyrics`), never as
//! it is sung: from the vocals of the song's kept stems, at their rate,
//! held to the notes its words make on its melody ([`keep`]). Nothing is separated for them: a song whose
//! stems or analysis are not kept yet waits for them.

use std::path::Path;

use jodel_lyrics::Lyrics;
use jodel_playback::stems::{Stem, RATE};
use jodel_rhythm::waveform::Waveform;

use crate::core::shine::reference::Original;
use crate::core::singing::Notes;
use crate::store::pieces::registry::{self, SHINE, SHINE_FILE};
use crate::store::pieces::single;
use crate::store::pieces::views::SongWorld;

/// What came of a song's phrases' preparation ([`keep`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    /// Measured now and kept.
    Measured,
    /// Kept already for its words as timed and its melody: nothing
    /// measured (one kept before manifests taken over as it is).
    Stood,
    /// Cut short (Karaoke mode took the card meanwhile): nothing kept,
    /// measured again once asked again.
    Cut,
}

/// The phrases of the song in its folder `song`, sung to `lyrics` (its
/// words as settled timed, or as the karaoke shows them) on a melody: the
/// one the karaoke `shown` with them where it asked, else the one its
/// analysis kept ([`crate::work::rhythm::waveform`], which must be kept
/// either way: what its stems are told by); measured from the vocals of
/// its kept stems and kept ([`super::store`]) where none are kept for
/// these ([`super::key`]: the karaoke's own, by construction); never the
/// words themselves, nor anything of its timing. `cut` is asked once the
/// vocals are read and before each hearing of them: true, nothing more is
/// done nor kept ([`Kept::Cut`]). Why not, where it cannot be now (its
/// analysis or stems not kept yet, a file not read now, or not kept).
pub fn keep(
    song: &Path,
    lyrics: &Lyrics,
    shown: Option<&Waveform>,
    cut: &dyn Fn() -> bool,
) -> Result<Kept, String> {
    let kept_waveform = crate::work::rhythm::waveform(song)
        .map_err(|e| format!("its analysis could not be read now ({e})"))?
        .ok_or("its analysis is not kept yet")?;
    let waveform = shown.unwrap_or(&kept_waveform);
    let melody = (waveform.melody.as_ref()).ok_or("its analysis heard no melody")?;
    let key = super::key(lyrics, waveform);
    if shown.is_some() && super::key(lyrics, &kept_waveform) != key {
        crate::trace::note(format_args!(
            "shine: {}: the melody shown is not the one kept; measured for the one shown",
            song.display()
        ));
    }
    let notes = Notes::new(lyrics, melody);
    let kept = super::kept(song, &key)
        .map_err(|e| format!("its yardstick could not be read now ({e})"))?;
    if let Some((reference, before)) = kept {
        if reference.fits(&notes) {
            if before {
                if let Err(e) = adopt(song, &key) {
                    crate::trace::note(format_args!(
                        "shine: {}: not taken over now: {e}",
                        song.display()
                    ));
                }
            }
            return Ok(Kept::Stood);
        }
    }
    let started = std::time::Instant::now();
    let voice = vocals(song)?;
    if cut() {
        return Ok(Kept::Cut);
    }
    let Some(reference) = Original::new(&notes, &voice, RATE).reference_unless(cut) else {
        return Ok(Kept::Cut);
    };
    super::store(song, &key, &reference).map_err(|e| format!("it could not be kept ({e})"))?;
    crate::trace::note(format_args!(
        "shine: {}: {} phrases to shine on, measured in {:.1} s",
        song.display(),
        reference.shining(),
        started.elapsed().as_secs_f64()
    ));
    Ok(Kept::Measured)
}

/// The vocals of the stems kept in the song's folder `song`, mono at their
/// rate ([`RATE`]): the two channels averaged. Nothing is separated.
fn vocals(song: &Path) -> Result<Vec<f32>, String> {
    let mut file = crate::store::stems::open(song).ok_or("its stems are not kept yet")?;
    let mut voice = Vec::with_capacity(usize::try_from(file.frames()).unwrap_or_default());
    crate::store::stems::read_through(&mut file, RATE as usize * 10, |_, stems| {
        let [l, r] = stems[Stem::Vocals];
        voice.extend(l.iter().zip(r).map(|(a, b)| (a + b) / 2.0));
        Ok(())
    })?;
    Ok(voice)
}

/// The reference kept before manifests in the song's folder `song`, as it
/// is, where it stands (measured for `key`: these words and this melody),
/// taken over.
pub(super) fn adopt(song: &Path, key: &str) -> std::io::Result<bool> {
    let file = (&SHINE_FILE, crate::store::song::SHINE);
    let stands = |b: &[u8]| super::from_text(key, &String::from_utf8_lossy(b)).is_some();
    let how = "shine.txt kept before manifests";
    single::adopt(
        song,
        registry::piece(SHINE),
        file,
        &SongWorld::of(song),
        stands,
        how,
    )
}
