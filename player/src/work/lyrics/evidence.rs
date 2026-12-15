//! The evidence of a song's voice its words are timed on ([`Capture`]):
//! the voice itself (mono at 16 kHz), its pitch, what the recogniser heard
//! in it, and the speech model's emissions; and its one binary format, in
//! two files:
//!
//! - a capture (`alignment capture 1`), the tools' and the benchmark's
//!   ([`Capture::load`], [`Capture::save`]): all of it, the voice too;
//! - a song's evidence (`voice evidence 1`), the piece
//!   `voice-evidence` ([`read`], [`save`]): whether the recogniser's passes
//!   both ran, the transcript's token ids, then a capture, its voice too
//!   (whole on its own: the kept stems may be pruned).
//!
//! Every sample and probability is kept at its full precision.

use std::io::{self, Read, Write};
use std::path::Path;

use jodel_lyrics::aligner::Recording;
use jodel_lyrics::asr::{Part, Transcript};
use jodel_lyrics::ctc::Emissions;
use jodel_lyrics::notes::Pitch;

use crate::store::pieces::check;
use crate::store::pieces::registry::{piece, EVIDENCE_FILE, VOICE_EVIDENCE};
use crate::store::pieces::single;
use crate::store::pieces::views::SongWorld;

/// What is kept of a song's voice: the voice itself (mono at 16 kHz), its
/// pitch, what the recogniser heard in it (the transcript and its glimpses
/// window by window), and the speech model's emissions for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Capture {
    /// The voice, mono at 16 kHz.
    pub voice: Vec<f32>,
    /// Its pitch.
    pub pitch: Pitch,
    /// What the recogniser heard in it.
    pub transcript: Transcript,
    /// What it heard window by window.
    pub glimpses: Vec<Part>,
    /// The speech model's emissions.
    pub emissions: Emissions,
}

/// The first line of a capture's file.
const CAPTURE: &[u8] = b"alignment capture 1\n";

/// The first line of a song's evidence.
const SONG: &[u8] = b"voice evidence 1\n";

/// The file a song's evidence was kept in before its manifest: taken over
/// where it stands by the rule it was kept by ([`adopt`]), then let go.
pub const BEFORE: &str = "alignment-evidence-v2.bin";

impl Capture {
    /// The evidence as the aligners read it.
    pub fn recording(&self) -> Recording<'_> {
        Recording {
            voice: &self.voice,
            pitch: &self.pitch,
            transcript: &self.transcript,
            glimpses: &self.glimpses,
            emissions: Some(&self.emissions),
        }
    }

    /// Its glimpses, but for the empty ones of windows nothing was sung in
    /// (early captures kept a placeholder for each window not heard).
    pub fn observed(&self) -> Vec<Part> {
        let sung = jodel_lyrics::spread::vocal_stretches(&self.voice);
        self.glimpses
            .iter()
            .filter(|g| !g.text.is_empty() || sung.iter().any(|&(a, b)| a < g.end && g.start < b))
            .cloned()
            .collect()
    }

    /// The capture in the file at `path`.
    pub fn load(path: &Path) -> io::Result<Capture> {
        Capture::decode_bytes(&std::fs::read(path)?)
    }

    /// Writes it to a capture's file at `path`, whole or not at all.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut file = durable::AtomicFile::create(path)?;
        self.encode(&mut file, &self.voice)?;
        file.commit()
    }

    /// The capture of a capture's file's bytes.
    pub fn decode_bytes(data: &[u8]) -> io::Result<Capture> {
        let mut r = data.strip_prefix(CAPTURE).ok_or_else(bad)?;
        let voice = floats(&mut r)?;
        let (cents, odd) = take(&mut r)?.as_chunks::<2>();
        let pitch = Pitch {
            cents: cents.iter().copied().map(u16::from_le_bytes).collect(),
            sure: take(&mut r)?.to_vec(),
        };
        if !odd.is_empty() || pitch.cents.len() != pitch.sure.len() {
            return Err(bad());
        }
        let transcript = Transcript {
            language: text(&mut r)?,
            text: text(&mut r)?,
            parts: parts(&mut r)?,
            ids: Vec::new(),
        };
        let glimpses = parts(&mut r)?;
        let emissions = Emissions {
            tokens: u64::from_le_bytes(eight(&mut r)?) as usize,
            frame_seconds: f64::from_le_bytes(eight(&mut r)?),
            logp: floats(&mut r)?,
        };
        if !r.is_empty()
            || emissions.tokens != 32
            || emissions.frame_seconds != 0.02
            || !emissions.logp.len().is_multiple_of(32)
        {
            return Err(bad());
        }
        Ok(Capture {
            voice,
            pitch,
            transcript,
            glimpses,
            emissions,
        })
    }

    /// Writes it as a capture's file, with `voice` for its voice.
    fn encode(&self, w: &mut impl Write, voice: &[f32]) -> io::Result<()> {
        w.write_all(CAPTURE)?;
        put_floats(w, voice)?;
        let cents: Vec<u8> = (self.pitch.cents.iter())
            .flat_map(|x| x.to_le_bytes())
            .collect();
        block(w, &cents)?;
        block(w, &self.pitch.sure)?;
        block(w, self.transcript.language.as_bytes())?;
        block(w, self.transcript.text.as_bytes())?;
        put_parts(w, &self.transcript.parts)?;
        put_parts(w, &self.glimpses)?;
        w.write_all(&(self.emissions.tokens as u64).to_le_bytes())?;
        w.write_all(&self.emissions.frame_seconds.to_le_bytes())?;
        put_floats(w, &self.emissions.logp)
    }
}

/// A song's evidence as kept ([`read`]).
#[derive(Clone, Debug, PartialEq)]
pub struct KeptEvidence {
    /// The evidence.
    pub capture: Capture,
    /// Whether both of the recogniser's passes ran (else they are run again
    /// when it is next wanted).
    pub complete: bool,
}

/// The bytes of a song's evidence: `capture`, `complete` or not.
pub fn to_bytes(capture: &Capture, complete: bool) -> Vec<u8> {
    let mut bytes = SONG.to_vec();
    bytes.push(u8::from(complete));
    let ids: Vec<u8> = (capture.transcript.ids.iter())
        .flat_map(|id| id.to_le_bytes())
        .collect();
    // Writing to a vector does not fail.
    let _ = block(&mut bytes, &ids).and_then(|()| capture.encode(&mut bytes, &capture.voice));
    bytes
}

/// The evidence in a song's evidence's bytes, and whether it is complete;
/// none where they are not of this format.
pub fn from_bytes(bytes: &[u8]) -> Option<(Capture, bool)> {
    let mut r = bytes.strip_prefix(SONG)?;
    let (&complete, rest) = r.split_first()?;
    r = rest;
    let (ids, odd) = take(&mut r).ok()?.as_chunks::<4>();
    if !odd.is_empty() || complete > 1 {
        return None;
    }
    let mut capture = Capture::decode_bytes(r).ok()?;
    capture.transcript.ids = ids.iter().copied().map(u32::from_le_bytes).collect();
    Some((capture, complete == 1))
}

/// The evidence kept of the song's folder `song`, where it stands (its
/// manifest's: made from this song, its kept stems, by these models); none
/// where there is none, or it cannot be read now. One kept before its
/// manifest is read once taken over ([`adopt`]).
pub fn read(song: &Path) -> Option<KeptEvidence> {
    let p = piece(VOICE_EVIDENCE);
    let kept =
        single::standing(song, p, &EVIDENCE_FILE, Some(BEFORE), &SongWorld::of(song)).ok()??;
    kept.manifest.as_ref()?;
    let (capture, complete) = from_bytes(&kept.bytes)?;
    Some(KeptEvidence { capture, complete })
}

/// The evidence in `bytes`, the file kept before its manifest
/// ([`BEFORE`]), where it stands by the rule it was kept by: whole (its
/// sum, the XXH3 of the rest), of the song of the folder `song` and by
/// these models (its key); then whether it was complete, the transcript's
/// token ids, a capture.
pub(super) fn before(song: &Path, bytes: &[u8]) -> Option<KeptEvidence> {
    use xxhash_rust::xxh3::xxh3_128;
    let (sum, body) = bytes.split_at_checked(16)?;
    if sum != xxh3_128(body).to_le_bytes() {
        return None;
    }
    let mut key = format!(
        "evidence 2/{}/{}/{}",
        song.file_name()?.to_string_lossy(),
        jodel_lyrics::speech::maker().to_text(),
        super::timer::asr_maker().to_text()
    );
    for model in ["separator", "speech", "recogniser"] {
        key += &format!("/{}", crate::store::pieces::views::weights(model)?);
    }
    let body = body.strip_prefix(&xxh3_128(key.as_bytes()).to_le_bytes())?;
    let (&complete, body) = body.split_first()?;
    let (count, body) = body.split_at_checked(8)?;
    let ids = usize::try_from(u64::from_le_bytes(count.try_into().ok()?)).ok()?;
    let (ids, capture) = body.split_at_checked(ids.checked_mul(4)?)?;
    let mut capture = Capture::decode_bytes(capture).ok()?;
    capture.transcript.ids = (ids.as_chunks::<4>().0.iter())
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    Some(KeptEvidence {
        capture,
        complete: complete == 1,
    })
}

/// Takes over the evidence the song's folder `song` kept before its
/// manifest ([`BEFORE`]), where it stands by the rule it was kept by
/// ([`before`]): kept in this format, the old file let go. Whether it was.
/// The lyrics worker's alone ([`super::store::adopt`]).
pub fn adopt(song: &Path) -> io::Result<bool> {
    let p = piece(VOICE_EVIDENCE);
    let made = |bytes: &[u8]| before(song, bytes).map(|k| to_bytes(&k.capture, k.complete));
    let how = format!("{BEFORE} kept before manifests");
    single::adopt_as(
        song,
        p,
        (&EVIDENCE_FILE, BEFORE),
        &SongWorld::of(song),
        made,
        &how,
    )
}

/// Where a song's kept evidence stands ([`standing`]): data only (the
/// inspector's words for it are [`super::tracks::NotPrepared`]'s).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Standing {
    /// Kept whole, by these models, both of the recogniser's passes run.
    Complete,
    /// Kept, but one of the recogniser's passes did not run.
    Incomplete,
    /// Kept, but made of something else than now (other models, other
    /// stems, an older format): what changed.
    Stale(Vec<check::Why>),
    /// None kept (or none whole).
    Missing,
    /// Not to be judged now: this input of it is not to be had.
    Waiting(String),
}

/// Where the evidence kept of the song's folder `song` stands: its
/// manifest read and judged against its inputs now (its file checked whole
/// by its length and hash, as every manifest's outputs are: read once a run
/// while it stays as it is), then the flag its first bytes keep. Nothing is
/// decoded. One kept before manifests counts as none until it is taken
/// over; a file gone or cut short meanwhile as none. An error where it
/// cannot be read now.
pub fn standing(song: &Path) -> io::Result<Standing> {
    use crate::store::pieces::{commit, State};
    let p = piece(VOICE_EVIDENCE);
    let Some(m) = commit::read(song, p.id)? else {
        return Ok(Standing::Missing);
    };
    match check::judge(p, Some(&m), &check::digests(p, &SongWorld::of(song))?) {
        State::Current => {}
        State::Missing => return Ok(Standing::Missing),
        State::Waiting(what) => return Ok(Standing::Waiting(what)),
        State::Stale(why) => return Ok(Standing::Stale(why)),
    }
    let Some(file) = m.outputs.iter().find(|o| EVIDENCE_FILE.names(&o.name)) else {
        return Ok(Standing::Missing);
    };
    let mut head = [0; SONG.len() + 1];
    let at = crate::store::mover::locate(&song.join(&file.name));
    match std::fs::File::open(at).and_then(|mut f| f.read_exact(&mut head)) {
        Ok(()) => {}
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::UnexpectedEof
            ) =>
        {
            return Ok(Standing::Missing)
        }
        Err(e) => return Err(e),
    }
    Ok(match (head.strip_prefix(SONG), head[SONG.len()]) {
        (Some(_), 1) => Standing::Complete,
        (Some(_), 0) => Standing::Incomplete,
        _ => Standing::Missing,
    })
}
/// Keeps `capture` as the song's folder `song`'s evidence, `complete` or
/// not. The file it was kept in before ([`BEFORE`]) goes once it is.
pub fn save(song: &Path, capture: &Capture, complete: bool) -> io::Result<()> {
    let p = piece(VOICE_EVIDENCE);
    let digests = check::digests(p, &SongWorld::of(song))?;
    let bytes = to_bytes(capture, complete);
    single::write(
        song,
        p,
        &EVIDENCE_FILE,
        &digests,
        &bytes,
        (Some(BEFORE), None),
    )
}
/// The error of bytes not of this format.
fn bad() -> io::Error {
    io::Error::from(io::ErrorKind::InvalidData)
}

/// The next eight bytes.
fn eight(r: &mut &[u8]) -> io::Result<[u8; 8]> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// The next block: its length, then its bytes.
fn take<'a>(r: &mut &'a [u8]) -> io::Result<&'a [u8]> {
    let n = usize::try_from(u64::from_le_bytes(eight(r)?)).map_err(|_| bad())?;
    r.split_off(..n).ok_or(io::ErrorKind::UnexpectedEof.into())
}

/// The next block, as floats.
fn floats(r: &mut &[u8]) -> io::Result<Vec<f32>> {
    let (whole, odd) = take(r)?.as_chunks::<4>();
    if !odd.is_empty() {
        return Err(bad());
    }
    Ok(whole.iter().copied().map(f32::from_le_bytes).collect())
}

/// The next block, as text.
fn text(r: &mut &[u8]) -> io::Result<String> {
    String::from_utf8(take(r)?.to_vec()).map_err(|_| bad())
}

/// The next parts: how many, then each one's start, end and text.
fn parts(r: &mut &[u8]) -> io::Result<Vec<Part>> {
    let n = u64::from_le_bytes(eight(r)?);
    if n > 100_000 {
        return Err(bad());
    }
    (0..n)
        .map(|_| {
            Ok(Part {
                start: f64::from_le_bytes(eight(r)?),
                end: f64::from_le_bytes(eight(r)?),
                text: text(r)?,
            })
        })
        .collect()
}

/// Writes `bytes` as a block: its length, then them.
fn block(w: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)
}

/// Writes `values` as a block.
fn put_floats(w: &mut impl Write, values: &[f32]) -> io::Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    block(w, &bytes)
}

/// Writes `parts`: how many, then each one's start, end and text.
fn put_parts(w: &mut impl Write, parts: &[Part]) -> io::Result<()> {
    w.write_all(&(parts.len() as u64).to_le_bytes())?;
    for p in parts {
        w.write_all(&p.start.to_le_bytes())?;
        w.write_all(&p.end.to_le_bytes())?;
        block(w, p.text.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work::lyrics::tracks::tests::capture;

    /// A song's evidence read back as it was kept, complete or not, its
    /// voice too, also once its stems are pruned; only bytes of its format,
    /// and only through its manifest.
    #[test]
    fn a_songs_evidence_reads_back_as_kept_whatever_its_stems() {
        let d = jodel_testkit::TempDir::new("voice-evidence");
        let song = crate::store::song::SongKey(7).folder(&d.join("songs"));
        let c = capture();
        assert!(read(&song).is_none());
        for complete in [false, true] {
            save(&song, &c, complete).unwrap();
            let kept = read(&song).unwrap();
            assert_eq!((kept.capture, kept.complete), (c.clone(), complete));
        }
        crate::store::stems::prune(&d.join("songs"), 0);
        assert_eq!(read(&song).unwrap().capture.voice, c.voice);
        let bytes = to_bytes(&c, true);
        assert_eq!(from_bytes(&bytes), Some((c.clone(), true)));
        assert!(from_bytes(&bytes[..bytes.len() - 1]).is_none());
        let mut flagged = bytes.clone();
        flagged[SONG.len()] = 2;
        assert!(from_bytes(&flagged).is_none());
        // A capture's file: the voice and all, the token ids not.
        let file = d.join("capture.bin");
        c.save(&file).unwrap();
        let loaded = Capture::load(&file).unwrap();
        assert_eq!(loaded.transcript.ids, Vec::<u32>::new());
        assert_eq!((loaded.voice, loaded.emissions), (c.voice, c.emissions));
    }

    /// The bytes of the file kept before manifests, as that player wrote
    /// them for `song`.
    fn kept_before(song: &Path, c: &Capture, complete: bool) -> Vec<u8> {
        use xxhash_rust::xxh3::xxh3_128;
        let mut key = format!(
            "evidence 2/{}/{}/{}",
            song.file_name().unwrap().to_string_lossy(),
            jodel_lyrics::speech::maker().to_text(),
            super::super::timer::asr_maker().to_text()
        );
        for model in ["separator", "speech", "recogniser"] {
            key += &format!("/{}", crate::store::pieces::views::weights(model).unwrap());
        }
        let mut bytes = vec![0; 16];
        bytes.extend(xxh3_128(key.as_bytes()).to_le_bytes());
        bytes.push(u8::from(complete));
        bytes.extend((c.transcript.ids.len() as u64).to_le_bytes());
        for id in &c.transcript.ids {
            bytes.extend(id.to_le_bytes());
        }
        c.encode(&mut bytes, &c.voice).unwrap();
        let sum = xxh3_128(&bytes[16..]).to_le_bytes();
        bytes[..16].copy_from_slice(&sum);
        bytes
    }

    /// The evidence kept before its manifest is taken over where it stands
    /// by the rule it was kept by (whole, of this song, by these models),
    /// its voice and all, the old file let go; never read before.
    #[test]
    fn the_evidence_kept_before_is_taken_over_where_it_stands() {
        let d = jodel_testkit::TempDir::new("voice-evidence-before");
        let song = d.join("0123456789abcdef0123456789abcdef");
        let other = d.join("fedcba9876543210fedcba9876543210");
        let c = capture();
        let bytes = kept_before(&song, &c, true);
        durable::write_atomic(&other.join(BEFORE), &bytes).unwrap();
        assert!(!adopt(&other).unwrap(), "another song's");
        let mut damaged = bytes.clone();
        *damaged.last_mut().unwrap() ^= 1;
        durable::write_atomic(&song.join(BEFORE), &damaged).unwrap();
        assert!(!adopt(&song).unwrap(), "not whole");
        durable::write_atomic(&song.join(BEFORE), &bytes).unwrap();
        assert!(read(&song).is_none(), "not read before it is taken over");
        assert!(adopt(&song).unwrap());
        assert!(!song.join(BEFORE).exists());
        let kept = read(&song).unwrap();
        assert_eq!((kept.capture, kept.complete), (c, true));
        assert!(!adopt(&song).unwrap(), "once");
    }
}
