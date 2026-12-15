//! The Beat This! beat network, small version (Foscarin, Schlüter and Widmer,
//! "Beat this! Accurate beat tracking without DBN postprocessing", ISMIR
//! 2024; code and weights under the MIT licence, see
//! `models/LICENSE-beat-this`).
//!
//! It reads its own spectrogram ([`NetFrontend`]) and gives, per frame at
//! 50 frames a second, a beat logit and a downbeat logit. The weights are
//! built into the crate ([`WEIGHTS`]); `convert beat-this` (`rhythm/tools`)
//! made them from the authors' `small0` checkpoint.
//!
//! A track is run in pieces of 30 s (1500 frames) that overlap by 12
//! frames; the 6 frames at each edge of a piece are dropped, and where
//! pieces overlap the earlier one counts, as in the authors' inference.
//!
//! Inference runs exclusively through a [`NetRunner`] (the GPU, see
//! `jodel-gpu`, which unpacks [`WEIGHTS`] directly): [`predict`] requires
//! one and propagates any runner error rather than falling back to the
//! processor.

pub mod mel;

pub use mel::{NetFrontend, NetMel};

/// The built-in Beat This! small weights (`BTW1`, single precision).
pub const WEIGHTS: &[u8] = include_bytes!("../../models/beat_this_small.bin");

/// The front end's channels after the stem.
pub const STEM: usize = 32;
/// The front end's blocks (each halving the bands, doubling the channels).
pub const BLOCKS: usize = 3;
/// The transformer's width.
pub const DIM: usize = 128;
/// The transformer's layers.
pub const LAYERS: usize = 6;

/// Frames dropped at each edge of a piece.
const BORDER: usize = 6;

/// The most frames of a piece (30 s).
pub const PIECE_FRAMES: usize = 1500;

/// Runs the network's layers on a piece (on the GPU), with the built-in
/// weights ([`WEIGHTS`]).
pub trait NetRunner: Send + Sync {
    /// What it runs on, for reports.
    fn name(&self) -> String;

    /// The beat and downbeat logits of `frames` spectrogram frames
    /// (frame-major, [`mel::BANDS`] each; at most [`PIECE_FRAMES`]).
    fn forward(&self, spect: &[f32], frames: usize) -> Result<(Vec<f32>, Vec<f32>), String>;

    /// Whether its work was stopped from outside (the job it ran for was
    /// cut): the pieces left are run nowhere, and [`predict`] returns an
    /// error immediately.
    fn stopped(&self) -> bool {
        false
    }
}

/// The network's output for a track.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Logits {
    /// Per frame: whether a beat is there (beats include downbeats).
    pub beat: Vec<f32>,
    /// Per frame: whether a downbeat is there.
    pub downbeat: Vec<f32>,
}

/// The logits for a whole track's spectrogram, each piece through `runner`.
///
/// Returns an error if `runner` fails, returns logits whose length does not
/// match the piece's frames, or was stopped ([`NetRunner::stopped`]).
pub fn predict(mel: &NetMel, runner: &dyn NetRunner) -> Result<Logits, String> {
    let n = mel.frames;
    let mut out = Logits {
        beat: vec![-1000.0; n],
        downbeat: vec![-1000.0; n],
    };
    if n == 0 {
        return Ok(out);
    }
    let step = PIECE_FRAMES - 2 * BORDER;
    let mut starts: Vec<isize> = (0..)
        .map(|i| i as isize * step as isize - BORDER as isize)
        .take_while(|&s| s < n as isize - BORDER as isize)
        .collect();
    if n > step {
        *starts.last_mut().unwrap() = n as isize - (PIECE_FRAMES - BORDER) as isize;
    }
    // The earlier piece wins where they overlap: write the last first.
    for &start in starts.iter().rev() {
        if runner.stopped() {
            return Err("stopped".into());
        }
        let from = start.max(0) as usize;
        let to = (start + PIECE_FRAMES as isize).min(n as isize) as usize;
        let left = (-start).max(0) as usize;
        let right = (start + PIECE_FRAMES as isize - n as isize).clamp(0, BORDER as isize) as usize;
        let frames = left + (to - from) + right;
        let mut spect = vec![0.0f32; frames * mel::BANDS];
        spect[left * mel::BANDS..][..(to - from) * mel::BANDS]
            .copy_from_slice(&mel.data[from * mel::BANDS..to * mel::BANDS]);
        let (beat, downbeat) = runner.forward(&spect, frames)?;
        if beat.len() != frames || downbeat.len() != frames {
            return Err(format!(
                "{} beat and {} downbeat logits for {frames} frames",
                beat.len(),
                downbeat.len()
            ));
        }
        for i in BORDER..frames.saturating_sub(BORDER) {
            let at = start + i as isize;
            if at >= 0 && (at as usize) < n {
                out.beat[at as usize] = beat[i];
                out.downbeat[at as usize] = downbeat[i];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::nn::weights::Weights;

    #[test]
    fn the_built_in_weights_stream_cleanly() {
        let mut tensors = 0usize;
        let mut floats = 0usize;
        Weights::stream(WEIGHTS, |_name, _shape, values| {
            tensors += 1;
            floats += values.len();
            Ok(())
        })
        .unwrap();
        assert!(tensors > 0);
        assert_eq!(floats, 2_099_944);
    }

    struct PieceTagger {
        calls: AtomicUsize,
    }

    impl NetRunner for PieceTagger {
        fn name(&self) -> String {
            "piece-tagger".into()
        }

        fn forward(&self, spect: &[f32], frames: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
            let call = self.calls.fetch_add(1, Ordering::Relaxed) as f32 + 1.0;
            // Encode the input's frame marker in beat and the call index in downbeat.
            let beat = (0..frames).map(|i| spect[i * mel::BANDS]).collect();
            let downbeat = vec![call; frames];
            Ok((beat, downbeat))
        }
    }

    #[test]
    fn pieces_overlap_with_earlier_winning() {
        // 2000 frames → two pieces: starts = [-6, 506].
        // Call 1 runs start = 506 (writes 512..2000); call 2 runs start = -6 (writes 0..1488).
        let frames = 2000;
        let mut data = vec![0.0f32; frames * mel::BANDS];
        for t in 0..frames {
            data[t * mel::BANDS] = t as f32;
        }
        let mel = NetMel { data, frames };
        let runner = PieceTagger {
            calls: AtomicUsize::new(0),
        };
        let logits = predict(&mel, &runner).unwrap();
        assert_eq!(runner.calls.load(Ordering::Relaxed), 2);
        assert_eq!(logits.beat.len(), frames);
        for (t, &beat) in logits.beat.iter().enumerate() {
            assert_eq!(beat, t as f32, "frame {t}");
        }
        // Earlier piece (call 2) overwrote the overlap [512..1488]; tail stays call 1.
        assert_eq!(logits.downbeat[0], 2.0);
        assert_eq!(logits.downbeat[1000], 2.0);
        assert_eq!(logits.downbeat[1487], 2.0);
        assert_eq!(logits.downbeat[1488], 1.0);
        assert_eq!(logits.downbeat[frames - 1], 1.0);
    }

    struct FailingRunner {
        stopped: AtomicBool,
        calls: AtomicUsize,
        wrong_len: bool,
    }

    impl NetRunner for FailingRunner {
        fn name(&self) -> String {
            "failing".into()
        }

        fn forward(&self, _spect: &[f32], frames: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.wrong_len {
                return Ok((vec![0.0; frames.saturating_sub(1)], vec![0.0; frames]));
            }
            Err("gpu boom".into())
        }

        fn stopped(&self) -> bool {
            self.stopped.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn runner_failure_wrong_length_and_stopped_return_err() {
        let mel = NetMel {
            data: vec![0.0; 100 * mel::BANDS],
            frames: 100,
        };
        let fail = FailingRunner {
            stopped: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            wrong_len: false,
        };
        assert_eq!(predict(&mel, &fail).unwrap_err(), "gpu boom");

        let wrong = FailingRunner {
            stopped: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            wrong_len: true,
        };
        assert!(predict(&mel, &wrong).unwrap_err().contains("logits for"));

        let stopped = FailingRunner {
            stopped: AtomicBool::new(true),
            calls: AtomicUsize::new(0),
            wrong_len: false,
        };
        assert!(predict(&mel, &stopped).is_err());
        assert_eq!(stopped.calls.load(Ordering::Relaxed), 0);
    }
}
