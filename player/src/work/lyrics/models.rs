//! The models that time the words: their files, where they are looked
//! for, and the checksums of what is downloaded.

use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The speech model's file name.
pub const MODEL_FILE: &str = "wav2vec2-base-960h.safetensors";
/// Where it is downloaded from (Apache 2.0, by Meta).
pub const MODEL_URL: &str =
    "https://huggingface.co/facebook/wav2vec2-base-960h/resolve/main/model.safetensors";
/// Its length in bytes.
pub const MODEL_BYTES: u64 = 377_607_901;
/// Its SHA-256.
pub const MODEL_SHA256: &str = "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a";

/// The speech model where it is (not checked: [`crate::setup`] checks it):
/// `models/` beside the executable, or in the app bundle's
/// `Contents/Resources/models/` (where one sent along with the player
/// sits); else `models/` in the data folder `data`, where setup puts it.
/// `None` when it is in none of them.
pub fn model_path(data: &Path) -> Option<PathBuf> {
    model_in(exe_dir().as_deref(), Some(data))
}

/// The executable's folder.
fn exe_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    exe.parent().map(Path::to_path_buf)
}

/// [`model_path`] for an executable in `exe_dir` and the data folder
/// `data_dir`.
pub fn model_in(exe_dir: Option<&Path>, data_dir: Option<&Path>) -> Option<PathBuf> {
    file_in(MODEL_FILE, exe_dir, data_dir)
}

/// The model file `name` in the places [`model_path`] looks.
fn file_in(name: &str, exe_dir: Option<&Path>, data_dir: Option<&Path>) -> Option<PathBuf> {
    let mut places = Vec::new();
    if let Some(dir) = exe_dir {
        places.push(dir.join(MODEL_DIR));
        places.push(dir.join("..").join("Resources").join(MODEL_DIR));
    }
    if let Some(dir) = data_dir {
        places.push(dir.join(MODEL_DIR));
    }
    places
        .into_iter()
        .map(|d| crate::store::mover::locate(&d.join(name)))
        .find(|p| p.is_file())
}

/// The speech recogniser's file: Qwen3-ASR-0.6B (Apache 2.0, by Alibaba's
/// Qwen team) packed at 4 bits ([`jodel_lyrics::asr::packed`]), about 0.5 GB.
pub const ASR_FILE: &str = "qwen3-asr-0.6b-q4.jdlasr";
/// About how long the packed file is, in bytes: for the setup screen and
/// the disk's room only. The file is made here, so no sum pins it: it is
/// checked sound in its own terms when it is read
/// ([`jodel_lyrics::asr::packed::PackedModel::open`]); its download is
/// what is checked against SHA-256s ([`ASR_PARTS`]).
pub const ASR_ABOUT: u64 = 589_000_000;

/// What setup's stamp records for a packed file found sound: its format's
/// version, so a file of another one is checked again (and packed afresh).
pub fn asr_mark() -> String {
    format!("jdlasr-v{}", jodel_lyrics::asr::packed::VERSION)
}
/// The checkpoint it is packed from, at a fixed revision.
pub(crate) const ASR_BASE: &str =
    "https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0";
/// The checkpoint's files: name, length, SHA-256.
pub(crate) const ASR_PARTS: [(&str, u64, &str); 3] = [
    (
        "model.safetensors",
        1_876_091_704,
        "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea",
    ),
    (
        "vocab.json",
        2_776_833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    ),
    (
        "tokenizer_config.json",
        12_487,
        "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    ),
];

/// The speech recogniser's file, where the build put it (as
/// [`model_path`]).
pub fn asr_model_path(data: &Path) -> Option<PathBuf> {
    asr_model_in(exe_dir().as_deref(), Some(data))
}

/// [`asr_model_path`] for an executable in `exe_dir` and the data folder
/// `data_dir`.
pub fn asr_model_in(exe_dir: Option<&Path>, data_dir: Option<&Path>) -> Option<PathBuf> {
    file_in(ASR_FILE, exe_dir, data_dir)
}

/// The folder the speech model sits in, where it is looked for.
pub const MODEL_DIR: &str = "models";

/// The speech model and the speech recogniser, as setup found them
/// ([`crate::setup`]): there and checked (a download against its built-in
/// checksum, the packed recogniser sound in its own terms).
/// Read through [`crate::store::mover::locate`]: while the data folder moves,
/// one not yet moved is read where it was.
pub struct Models {
    /// The speech model.
    pub speech: PathBuf,
    /// The speech recogniser.
    pub asr: PathBuf,
}

impl Models {
    /// The models at `speech` and `asr`.
    pub fn new(speech: PathBuf, asr: PathBuf) -> Arc<Models> {
        Arc::new(Models { speech, asr })
    }

    /// Where the speech model is to be read now.
    pub fn speech_now(&self) -> PathBuf {
        crate::store::mover::locate(&self.speech)
    }

    /// Where the speech recogniser is to be read now.
    pub fn asr_now(&self) -> PathBuf {
        crate::store::mover::locate(&self.asr)
    }

    /// Whether the speech recogniser is there.
    pub fn has_asr(&self) -> bool {
        jodel_lyrics::asr::packed::PackedModel::is_current(&self.asr_now())
    }
}
