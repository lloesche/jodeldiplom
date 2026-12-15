//! Shared helper for examples that precompute a kept `StemFile` on the GPU
//! before exercising stem playback, bar jumps, or transitions.

use std::path::Path;

use jodel_gpu::GpuSeparator;
use jodel_playback::source::Source;
use jodel_playback::{StemWriter, StereoFeed};
use jodel_rhythm::stems::{Separator, Splitter, StemBlock};

/// Separates `path` into stems using `sep` and writes them to a `StemFile` at
/// `out`.
pub fn precompute_stems(path: &Path, sep: &'static GpuSeparator, out: &Path) -> Result<(), String> {
    let mut source = Source::open(path).map_err(|e| e.to_string())?;
    let channels = usize::from(source.info().channels).max(1);
    let mut feed = StereoFeed::new(source.info().rate);
    let mut writer = StemWriter::create(out, jodel_rhythm::stems::RATE, &sep.name())
        .map_err(|e| e.to_string())?;
    let mut splitter = Splitter::new(sep);
    let mut err: Option<String> = None;
    let mut sink = |b: &StemBlock| {
        if err.is_none() {
            if let Err(e) = writer.push(b.stems) {
                err = Some(e.to_string());
            }
        }
    };
    let mut block = Vec::new();
    let mut split_err: Option<String> = None;
    let mut put = |left: Vec<f32>, right: Vec<f32>| {
        if split_err.is_none() {
            if let Err(e) = splitter.push(&left, &right, &mut sink) {
                split_err = Some(e);
            }
        }
    };
    loop {
        block.clear();
        if source
            .read_unquantized(&mut block)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        feed.push(&block, channels, &mut put);
    }
    feed.finish(&mut put);
    if let Some(e) = split_err {
        return Err(e);
    }
    splitter.finish(&mut sink)?;
    if let Some(e) = err {
        return Err(e);
    }
    writer.finish().map_err(|e| e.to_string())
}
