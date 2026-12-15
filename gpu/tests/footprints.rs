//! Each network's footprint, worked out from its shapes before it is set
//! up, against what the card's budget says it took once set up: the
//! background separator and the beat network (their weights built in),
//! and the speech model, the speech recogniser and the cover's depth from
//! the player's data folder's models (`JODEL_MODELS` names another folder
//! of them). One test, so nothing else in the process holds or frees memory
//! meanwhile; skipped with a note where there is no usable GPU or a model
//! is not there (`jodel_testkit::needs`: no GPU fails `make test`), or where
//! no budget is told (a backend that does not tell it). The bounds are a
//! sanity check: at least most of the buffers worked out, at most them all
//! with the weights' upload (about two and a half times the weights, at
//! most), a device's own few dozen megabytes either way.

use std::path::Path;

use jodel_gpu::memory::budget;
use jodel_gpu::{Footprint, GpuAsr, GpuDepth, GpuNetwork, GpuSeparator, GpuSpeech};
use jodel_tensors::SafeTensors;
use jodel_testkit::needs;

const MB: u64 = 1 << 20;

/// What the card holds now.
fn used() -> u64 {
    budget().map_or(0, |b| b.usage)
}

/// `footprint` against what setting up by `set_up` took (what it set up
/// let go of after, in a turn); skipped where it does not set up (with a
/// note, or a failure: `needs::no_gpu`).
fn holds<T>(what: &str, footprint: Footprint, set_up: impl FnOnce() -> Result<T, String>) {
    let before = used();
    let made = match set_up() {
        Ok(made) => made,
        Err(e) => {
            needs::no_gpu(format!("{what} does not set up: {e}"));
            return;
        }
    };
    let took = used().saturating_sub(before);
    eprintln!(
        "{what}: worked out {} MB kept + {} MB working, took {} MB",
        footprint.resident / MB,
        footprint.working / MB,
        took / MB
    );
    assert!(
        took + 64 * MB >= footprint.resident * 3 / 4,
        "{what}: took {} MB, worked out {} MB",
        took / MB,
        footprint.resident / MB
    );
    assert!(
        took <= footprint.total() * 5 / 4 + 64 * MB,
        "{what}: took {} MB, worked out {} MB at most",
        took / MB,
        footprint.total() / MB
    );
    let _turn = jodel_gpu::setting_up();
    drop(made);
}

/// The bytes of `path`.
fn bytes(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn each_network_takes_about_what_its_shapes_say() {
    if let Err(e) = jodel_gpu::gpu_name() {
        needs::no_gpu(e);
        return;
    }
    if budget().is_none() {
        eprintln!("no budget told here: skipped");
        return;
    }
    // The background separator (the track playing's takes the allocator's
    // large blocks, and no scheduler plans it).
    holds(
        "separator",
        GpuSeparator::background_resident().footprint(),
        || {
            let separator = GpuSeparator::background().filter(|s| !s.plays());
            separator.ok_or_else(|| "no background separator".to_owned())
        },
    );
    holds(
        "beat network",
        GpuNetwork::shared_resident().footprint(),
        GpuNetwork::new,
    );
    let Some(models) = needs::models("JODEL_MODELS") else {
        return;
    };
    if let Some(speech) = needs::model_in(&models, "wav2vec2-base-960h.safetensors") {
        holds("speech model", GpuSpeech::footprint(bytes(&speech)), || {
            GpuSpeech::new(&jodel_lyrics::speech::Wav2Vec2::open(&speech)?)
        });
    }
    if let Some(asr) = needs::model_in(&models, "qwen3-asr-1.7b.jdlasr") {
        let dims = jodel_lyrics::asr::packed::PackedModel::dims_of(&asr).unwrap();
        holds(
            "speech recogniser",
            GpuAsr::footprint(bytes(&asr), &dims),
            || GpuAsr::new(&jodel_lyrics::asr::packed::PackedModel::open(&asr)?),
        );
    }
    if let Some(depth) = needs::model_in(&models, "da3-small.safetensors") {
        let d = SafeTensors::open(&depth).unwrap();
        holds(
            "the cover's depth",
            GpuDepth::footprint(&d).unwrap(),
            || GpuDepth::new(&d, jodel_gpu::vision::check::precision()),
        );
    }
}
