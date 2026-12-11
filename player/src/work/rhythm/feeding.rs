//! The analysis's stems thread on the stems kept ([`Feeding::kept`]): the
//! stems file read through as the separator would have given it, no GPU;
//! their loudness measured on the way where it is owed.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use jodel_playback::stem_file::StemFile;
use jodel_rhythm::stems::PartsBuilder;

use super::{Feeding, Heard, Report, Separated, VoiceFeed};

/// How many frames of the stems kept are read at a time: a second.
const KEPT_CHUNK: usize = jodel_playback::stems::RATE as usize;

impl Feeding {
    /// The stems thread on the stems kept: `file` read through as the
    /// separator would have given it, for the parts and the voice's melody
    /// (each chunk told to `report` with the stems' waveforms so far), and
    /// for their loudness where the song's folder `song` owes it (kept
    /// there before the stems are told): no GPU, the stems never separated
    /// again. It is sent nothing.
    pub(super) fn kept(
        mut file: StemFile,
        song: Option<PathBuf>,
        (report, lane_frames): (Option<Report>, Option<usize>),
    ) -> Feeding {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let worker = thread::spawn(move || -> Separated {
            let began = Instant::now();
            let mut parts = PartsBuilder::new();
            let mut voice = VoiceFeed::new();
            let mut loudness = song.map(|song| (song, crate::work::loudness::Feed::new()));
            crate::store::stems::read_through(&mut file, KEPT_CHUNK, |at, stems| {
                if stopped.load(Ordering::Acquire) {
                    return Err("told to stop".into());
                }
                let block = jodel_rhythm::stems::StemBlock {
                    start: at as usize,
                    stems: jodel_playback::stems::PerStem(stems.0),
                };
                parts.take(&block);
                voice.take(&block);
                if let Some((_, feed)) = loudness.as_mut() {
                    feed.take(stems);
                }
                if let (Some(report), Some(frames)) = (&report, lane_frames) {
                    let so_far = crate::core::prep::Separating::of(parts.lanes(), frames);
                    report(Heard::Separating(Arc::new(so_far)));
                }
                Ok(())
            })?;
            if let Some((song, feed)) = loudness {
                feed.keep(&song);
            }
            if let Some(report) = &report {
                report(Heard::Stems);
            }
            Ok((parts.finish(), voice.melody(), began.elapsed()))
        });
        Feeding {
            tx: None,
            worker: Some(worker),
            stop,
        }
    }
}
