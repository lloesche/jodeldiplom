//! The analysis's stems thread on the stems kept ([`Feeding::kept`]): the
//! stems file read through as the separator would have given it, no GPU.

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
    /// (each chunk told to `report` with the stems' waveforms so far): no
    /// GPU, nothing kept anew, never separated again. It is sent nothing.
    pub(super) fn kept(
        mut file: StemFile,
        (report, lane_frames): (Option<Report>, Option<usize>),
    ) -> Feeding {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let worker = thread::spawn(move || -> Separated {
            let began = Instant::now();
            let mut parts = PartsBuilder::new();
            let mut voice = VoiceFeed::new();
            let mut at = 0u64;
            while at < file.frames() {
                if stopped.load(Ordering::Acquire) {
                    return Err("told to stop".into());
                }
                let stems = file
                    .read(at, KEPT_CHUNK)
                    .map_err(|e| format!("the stems kept: {e}"))?;
                let n = stems.0[0][0].len();
                if n == 0 {
                    return Err("the stems kept end early".into());
                }
                let block = jodel_rhythm::stems::StemBlock {
                    start: at as usize,
                    stems: jodel_playback::stems::PerStem(std::array::from_fn(|s| {
                        [stems.0[s][0].as_slice(), stems.0[s][1].as_slice()]
                    })),
                };
                parts.take(&block);
                voice.take(&block);
                if let (Some(report), Some(frames)) = (&report, lane_frames) {
                    let so_far = crate::core::prep::Separating::of(parts.lanes(), frames);
                    report(Heard::Separating(Arc::new(so_far)));
                }
                at += n as u64;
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
