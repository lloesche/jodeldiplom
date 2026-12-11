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

/// A speech recogniser setup can get, and how the songs name it: its packed
/// file, its checkpoint's files at a fixed revision (each with its length
/// and SHA-256), the bits each matrix is packed at, what the setup screen
/// says of it, and the name, format and sums every song heard and timed by
/// it records (a text heard by it, its maker: [`Recogniser::maker`]; a
/// song's word timing, the `recogniser` fingerprint made of the format and
/// the sums: [`crate::store::pieces`]).
#[derive(Clone, Copy, Debug)]
pub struct Recogniser {
    /// The packed file, in the store (and beside the executable).
    pub file: &'static str,
    /// Whose it is and its licence, as setup credits it.
    pub credit: &'static str,
    /// Why it is packed, as the setup screen says it.
    pub why: &'static str,
    /// About how long the packed file is, in bytes: for the setup screen
    /// and the disk's room only (the file is made here: checked sound in
    /// its own terms when read, [`jodel_lyrics::asr::packed::PackedModel::open`];
    /// its download is what is checked against SHA-256s).
    pub about: u64,
    /// Where its checkpoint is downloaded from, at a fixed revision.
    pub base: &'static str,
    /// Its checkpoint's files: name, length, SHA-256.
    pub parts: &'static [(&'static str, u64, &'static str)],
    /// The bits each matrix is packed at, by name.
    pub bits: fn(&str) -> u32,
    /// The name the songs record.
    pub name: &'static str,
    /// The generation the songs record with it (the packed format it was
    /// first shipped in, frozen: the file's format may move on without it).
    pub generation: u8,
    /// The SHA-256s the songs' fingerprint of it is made of.
    pub pins: &'static [&'static str],
}

impl Recogniser {
    /// The mark its songs' fingerprint records with its sums.
    pub fn song_mark(&self) -> String {
        format!("jdlasr-v{}", self.generation)
    }

    /// What made a text heard by it.
    pub fn maker(&self) -> jodel_lyrics::Maker {
        jodel_lyrics::Maker::new(self.name, u32::from(self.generation))
    }
}

/// The 0.6B's checkpoint's files.
const PARTS_06B: [(&str, u64, &str); 4] = [
    (
        "model.safetensors",
        1_876_091_704,
        "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea",
    ),
    (
        "config.json",
        6_193,
        "76d3ae4601ce939830b2517f4a6cadb86cc51316c3900af6b020b051c21a478c",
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

/// Qwen3-ASR-0.6B (Apache 2.0, by Alibaba's Qwen team) packed at 4 bits:
/// what every song so far was heard and timed with. It keeps the name,
/// generation (2) and sums (the checkpoint, its vocabulary) the songs
/// recorded, so shipping it again leaves their labels and times none of
/// them again. But setup packs it afresh in this player's format
/// ([`jodel_lyrics::asr::packed::VERSION`]), downloading its 1.9 GB
/// checkpoint (and its config) again, and what it hears differs slightly
/// from before: its embeddings are now read from the weighted 4-bit head.
pub const QWEN3_ASR_06B: Recogniser = Recogniser {
    file: "qwen3-asr-0.6b-q4.jdlasr",
    credit: "Qwen3-ASR 0.6B by Alibaba's Qwen team (Apache 2.0)",
    why: "Packed at 4 bits, with our calibration from 1,000 songs, it keeps its accuracy \
          in a third of the memory: 0.5 GB instead of 1.9 GB.",
    about: 492_000_000,
    base: "https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
    parts: &PARTS_06B,
    bits: |_| 4,
    name: "qwen3-asr-0.6b-q4",
    generation: 2,
    pins: &[PARTS_06B[0].2, PARTS_06B[2].2, PARTS_06B[3].2],
};

/// The 1.7B's checkpoint's files: its weights in two, put together by
/// their index.
const PARTS_17B: [(&str, u64, &str); 6] = [
    (
        "model-00001-of-00002.safetensors",
        4_220_320_824,
        "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
    ),
    (
        "model-00002-of-00002.safetensors",
        478_200_688,
        "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
    ),
    (
        "model.safetensors.index.json",
        64_821,
        "f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60",
    ),
    (
        "config.json",
        6_194,
        "2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f",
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

/// Qwen3-ASR-1.7B (Apache 2.0, by Alibaba's Qwen team), each matrix at the
/// bits [`jodel_lyrics::asr::quant::shipped_bits`] gives it: 1.49 GB.
pub const QWEN3_ASR_17B: Recogniser = Recogniser {
    file: "qwen3-asr-1.7b.jdlasr",
    credit: "Qwen3-ASR 1.7B by Alibaba's Qwen team (Apache 2.0)",
    why: "Packed at 5 bits, with our calibration from 63 songs, it keeps its accuracy in \
          a third of the memory: 1.5 GB instead of 4.7 GB.",
    about: 1_493_000_000,
    base: "https://huggingface.co/Qwen/Qwen3-ASR-1.7B/resolve/7278e1e70fe206f11671096ffdd38061171dd6e5",
    parts: &PARTS_17B,
    bits: jodel_lyrics::asr::quant::shipped_bits,
    name: "qwen3-asr-1.7b",
    generation: 3,
    pins: &[
        PARTS_17B[0].2,
        PARTS_17B[1].2,
        PARTS_17B[2].2,
        PARTS_17B[3].2,
        PARTS_17B[4].2,
        PARTS_17B[5].2,
    ],
};

/// Every recogniser a player got; those not [`SHIPPED`] are retired
/// ([`retired_recognisers`]).
pub const RECOGNISERS: [Recogniser; 2] = [QWEN3_ASR_06B, QWEN3_ASR_17B];

/// The recogniser setup gets, which hears every song and which the songs'
/// timings and heard texts name. The 1.7B: every song timed with the 0.6B
/// is timed again (the recogniser heard again on its kept stems and its
/// words placed again; never separated again), and setup downloads its
/// 4.7 GB checkpoint. `QWEN3_ASR_06B` here instead keeps the 0.6B.
pub const SHIPPED: Recogniser = QWEN3_ASR_17B;

/// The speech recogniser's file: [`SHIPPED`]'s.
pub const ASR_FILE: &str = SHIPPED.file;

/// The packed files of the recognisers not shipped, which setup removes
/// from the store.
pub fn retired_recognisers() -> impl Iterator<Item = &'static str> {
    (RECOGNISERS.iter())
        .map(|r| r.file)
        .filter(|&f| f != SHIPPED.file)
}

/// What setup's stamp records for a packed file found sound: its format's
/// version, so a file of another one is checked again (and packed afresh).
pub fn packed_stamp() -> String {
    format!("jdlasr-v{}", jodel_lyrics::asr::packed::VERSION)
}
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
