//! Capture a separated song using only the installed GPU models.
use jodel_lyrics::speech::{self, Acoustic};
use jodeldiplom::work::lyrics::evidence::Capture;
use jodeldiplom::work::lyrics::timer::voice_pitch;
use std::path::Path;

pub(crate) fn record_voice(
    models: &Path,
    voice: Vec<f32>,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let asr = jodel_gpu::GpuAsr::new(&jodel_lyrics::asr::packed::PackedModel::open(
        &models.join("qwen3-asr-1.7b.jdlasr"),
    )?)?;
    let transcript = asr.transcribe(&voice)?;
    let glimpses = asr.glimpses(&voice)?;
    drop(asr);
    let pitch = voice_pitch(&voice);
    let gpu = jodel_gpu::GpuSpeech::new(&speech::Wav2Vec2::open(
        &models.join("wav2vec2-base-960h.safetensors"),
    )?)?;
    let emissions = gpu.emissions(&voice).ok_or("no GPU emissions")?;
    Capture {
        voice,
        pitch,
        transcript,
        glimpses,
        emissions,
    }
    .save(path)?;
    Ok(())
}
