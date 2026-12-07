//! What setup gets: the models the player needs, each with where its files
//! come from (at a fixed revision), their lengths and SHA-256s
//! ([`manifest`]), and the models found, by what they are ([`Found`]).

use std::path::{Path, PathBuf};

use crate::work::lyrics::models;
use crate::work::story_models as story;

/// A file's length and SHA-256: what it is checked against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sum {
    /// Its length in bytes.
    pub bytes: u64,
    /// Its SHA-256, in lower-case hex.
    pub sha256: String,
}

/// What a file setup keeps is checked against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Check {
    /// A download from outside: its pinned length and SHA-256.
    Sum(Sum),
    /// A file made here (nothing outside pins its bytes): sound in its own
    /// terms ([`super::Work::sound`]). About `about` bytes long (for the
    /// screen and the disk's room, not checked); its stamp records `mark`,
    /// its format's version, so a file of an older format is checked
    /// again (and refused).
    Sound {
        /// About how long it is, in bytes.
        about: u64,
        /// What its stamp records.
        mark: String,
    },
}

impl Check {
    /// Its length in bytes, or about it.
    pub fn bytes(&self) -> u64 {
        match self {
            Check::Sum(sum) => sum.bytes,
            Check::Sound { about, .. } => *about,
        }
    }

    /// What a stamp records for a file that passed it: its SHA-256, or
    /// its mark.
    pub fn mark(&self) -> &str {
        match self {
            Check::Sum(sum) => &sum.sha256,
            Check::Sound { mark, .. } => mark,
        }
    }
}

/// A file downloaded as it is, checked against its [`Sum`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// Where it comes from.
    pub url: String,
    /// What it is checked against.
    pub sum: Sum,
}

/// How a needed model is got.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// One file, downloaded as it is.
    Download(Part),
    /// A model's folder: its files downloaded as they are, each at its
    /// path in the folder (`/` between folders, as in the model's own
    /// repository).
    Folder(Vec<(String, Part)>),
    /// One file made here from a checkpoint's files, downloaded as a
    /// folder beside it, then packed at [`super::PACK_BITS`] bits; checked
    /// sound ([`Check::Sound`]), not against a sum.
    Pack {
        /// About how long the packed file is, in bytes.
        about: u64,
        /// What a sound packed file's stamp records (its format's version).
        mark: String,
        /// The checkpoint's files, each at its path in its folder.
        parts: Vec<(String, Part)>,
        /// Why it is packed, as the screen says it.
        why: String,
    },
}

/// A model the player needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Need {
    /// Its path in the store (`/` between folders): its file, or its
    /// folder ([`Source::Folder`]).
    pub file: String,
    /// What it is, as the screen names it ("the word-timing model").
    pub title: String,
    /// Whose it is ("wav2vec2 by Meta"), said where it is downloaded.
    pub credit: String,
    /// What it is for, as the screen says it.
    pub why: String,
    /// How it is got.
    pub source: Source,
    /// Got while the player runs, not before it starts: the player is
    /// whole without it (setup takes it where it is found, and the repair
    /// gets it once the player asks for it: [`super::Unreadable::present`]).
    pub later: bool,
}

/// `name` (`/` between folders) under `dir`.
pub fn under(dir: &Path, name: &str) -> PathBuf {
    name.split('/').fold(dir.to_path_buf(), |p, c| p.join(c))
}

impl Need {
    /// It, got while the player runs ([`Need::later`]).
    fn got_later(self) -> Need {
        Need {
            later: true,
            ..self
        }
    }

    /// Where it is in the models folder `dir`.
    pub fn at(&self, dir: &Path) -> PathBuf {
        under(dir, &self.file)
    }

    /// The files it downloads, each with where it goes for the model's
    /// file or folder at `at` (for a packed file, the folder its
    /// checkpoint is downloaded into). Every path setup hands on is one
    /// of these, as setup puts it; setup's checks read each through
    /// [`crate::store::mover::locate`] (while the data folder moves, a
    /// file not yet moved is where it was), and so must a reader.
    pub fn files(&self, at: &Path) -> Vec<(PathBuf, &Part)> {
        match &self.source {
            Source::Download(part) => vec![(at.to_path_buf(), part)],
            Source::Folder(files) | Source::Pack { parts: files, .. } => files
                .iter()
                .map(|(name, part)| (under(at, name), part))
                .collect(),
        }
    }

    /// The files it keeps, with it at `at` (its file, or its folder), each
    /// with what it is checked against.
    pub fn expected(&self, at: &Path) -> Vec<(PathBuf, Check)> {
        match &self.source {
            Source::Pack { about, mark, .. } => vec![(
                at.to_path_buf(),
                Check::Sound {
                    about: *about,
                    mark: mark.clone(),
                },
            )],
            _ => self
                .files(at)
                .into_iter()
                .map(|(path, part)| (path, Check::Sum(part.sum.clone())))
                .collect(),
        }
    }

    /// What it keeps, in bytes.
    pub fn bytes(&self) -> u64 {
        self.expected(Path::new(""))
            .iter()
            .map(|(_, check)| check.bytes())
            .sum()
    }

    /// What it downloads, in bytes.
    pub fn downloaded_bytes(&self) -> u64 {
        self.files(Path::new(""))
            .iter()
            .map(|(_, part)| part.sum.bytes)
            .sum()
    }

    /// Where it is made here from what is downloaded: what a sound packed
    /// file's stamp records, and why it is packed.
    pub fn packed(&self) -> Option<(&str, &str)> {
        match &self.source {
            Source::Pack { mark, why, .. } => Some((mark, why)),
            Source::Download(_) | Source::Folder(_) => None,
        }
    }
}

/// The models the player needs beside its executable, with their
/// checksums: the speech models, and where this machine has a usable GPU
/// (they run nowhere else) karaoke story mode's models and its scenes';
/// in research mode ([`crate::research`]) its own after them.
pub fn manifest() -> Vec<Need> {
    manifest_with(jodel_gpu::gpu_name().is_ok(), crate::research::on())
}

/// The models the player has found, by what they are ([`Found::of`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// The word-timing model ([`models::MODEL_FILE`]).
    pub speech: PathBuf,
    /// The speech recogniser ([`models::ASR_FILE`]).
    pub asr: PathBuf,
    /// The story scenes' depth models, where the machine needs them.
    pub scenes: Option<crate::work::scenes::SceneModels>,
    /// Karaoke story mode's models, where the machine needs them.
    pub story: Option<story::StoryModels>,
}

impl Found {
    /// The models among `paths` (setup's, each with its model's path in the
    /// store); `None` without the speech models. A group (the scenes', the
    /// story's) is there whole or not at all.
    pub fn of(paths: &[(String, PathBuf)]) -> Option<Found> {
        let named = |file: &str| {
            paths
                .iter()
                .find(|(f, _)| f == file)
                .map(|(_, p)| p.clone())
        };
        let scenes = (|| {
            Some(crate::work::scenes::SceneModels {
                depth: named(crate::work::scenes::DEPTH_FILE)?,
                splats: (|| {
                    Some(crate::work::scenes::SplatModels {
                        unidepth: named(crate::work::scenes::UNIDEPTH_FILE)?,
                        flash3d: named(crate::work::scenes::FLASH3D_FILE)?,
                    })
                })(),
                // Only in research mode's manifest.
                sharp: named(crate::work::scenes::sharp::SHARP_FILE),
            })
        })();
        let story = (|| {
            Some(story::StoryModels {
                language: named(story::LANGUAGE_FILE)?,
                transformer: named(story::TRANSFORMER_DIR)?,
                style: named(story::STYLE_FILE)?,
                pipeline: named(story::PIPELINE_DIR)?,
                encoder: named(story::ENCODER_DIR)?,
            })
        })();
        Some(Found {
            speech: named(models::MODEL_FILE)?,
            asr: named(models::ASR_FILE)?,
            scenes,
            story,
        })
    }
}

/// A file's [`Sum`].
fn sum(bytes: u64, sha256: &str) -> Sum {
    Sum {
        bytes,
        sha256: sha256.to_owned(),
    }
}

/// The files in `table` (each one's path, length and SHA-256), each at its
/// path, downloaded from `base`.
fn parts(base: &str, table: &[(&str, u64, &str)]) -> Vec<(String, Part)> {
    table
        .iter()
        .map(|&(name, bytes, sha)| {
            let part = Part {
                url: format!("{base}/{name}"),
                sum: sum(bytes, sha),
            };
            (name.to_owned(), part)
        })
        .collect()
}

/// A model of one file, downloaded from `url`.
fn download(url: &str, bytes: u64, sha256: &str) -> Source {
    Source::Download(Part {
        url: url.to_owned(),
        sum: sum(bytes, sha256),
    })
}

/// [`manifest`] for a machine with a usable GPU (`gpu`) or without,
/// research mode off.
pub fn manifest_for(gpu: bool) -> Vec<Need> {
    manifest_with(gpu, false)
}

/// [`manifest`] for a machine with a usable GPU (`gpu`) or without, in
/// research mode (`research`) or not: research mode's models after all the
/// others, where there is a GPU, got while the player runs; off, not one
/// of them.
pub fn manifest_with(gpu: bool, research: bool) -> Vec<Need> {
    let mut needs = player_needs(gpu);
    if gpu && research {
        needs.extend(research_needs());
    }
    needs
}

/// Research mode's models alone ([`manifest_with`] adds them in research
/// mode): what of them is cut off is kept with it off too.
pub fn research_needs() -> Vec<Need> {
    vec![research_need()]
}

/// Research mode's model: Apple's SHARP, research use only.
fn research_need() -> Need {
    use crate::work::scenes::sharp;
    Need {
        file: sharp::SHARP_FILE.to_owned(),
        title: "the research 3D scene model".to_owned(),
        credit: format!("SHARP by Apple ({})", sharp::SHARP_LICENCE),
        why: "Research mode only: it turns each story scene into 3D Gaussians beside \
              Flash3D's, to compare the two in the game's background. It is got while the \
              player runs."
            .to_owned(),
        source: download(sharp::SHARP_URL, sharp::SHARP_BYTES, sharp::SHARP_SHA256),
        later: true,
    }
}

/// The player's own models (research mode's not among them).
fn player_needs(gpu: bool) -> Vec<Need> {
    let need = |file: &str, title: &str, credit: &str, why: &str, source| Need {
        file: file.to_owned(),
        title: title.to_owned(),
        credit: credit.to_owned(),
        why: why.to_owned(),
        source,
        later: false,
    };
    let mut needs = vec![
        need(
            models::MODEL_FILE,
            "the word-timing model",
            "wav2vec2 by Meta",
            "It hears where each sung word falls, so karaoke and the Transition tab's lyrics \
             light up word by word.",
            download(models::MODEL_URL, models::MODEL_BYTES, models::MODEL_SHA256),
        ),
        need(
            models::ASR_FILE,
            "the speech recogniser",
            "Qwen3-ASR 0.6B by Alibaba's Qwen team",
            "It listens to the singing to check that lyrics found online belong to the song.",
            Source::Pack {
                about: models::ASR_ABOUT,
                mark: models::asr_mark(),
                parts: parts(models::ASR_BASE, &models::ASR_PARTS),
                why: format!(
                    "Packed at {} bits, with our calibration from 1,000 songs, it keeps its \
                     accuracy in a third of the memory: 589 MB instead of 1.9 GB.",
                    super::PACK_BITS
                ),
            },
        ),
    ];
    if !gpu {
        return needs;
    }
    let folder = |base: &str, table: &[(&str, u64, &str)]| Source::Folder(parts(base, table));
    needs.extend([
        need(
            crate::work::scenes::DEPTH_FILE,
            "the depth model",
            "Depth Anything 3 Small by ByteDance Seed",
            "It sees how near each part of a story's scene is, so the game's background can \
             move it in depth.",
            download(
                crate::work::scenes::DEPTH_URL,
                crate::work::scenes::DEPTH_BYTES,
                crate::work::scenes::DEPTH_SHA256,
            ),
        ),
        need(
            crate::work::scenes::UNIDEPTH_FILE,
            "the camera depth model",
            "UniDepth v1 ViT-L/14 by Luigi Piccinelli et al. (CC BY-NC 4.0: non-commercial use only)",
            "It measures how far each part of a story's scene is, in metres, so the scene can \
             be rebuilt in 3D. It is got while the player runs; stories are made without it.",
            download(
                crate::work::scenes::UNIDEPTH_URL,
                crate::work::scenes::UNIDEPTH_BYTES,
                crate::work::scenes::UNIDEPTH_SHA256,
            ),
        )
        .got_later(),
        need(
            crate::work::scenes::FLASH3D_FILE,
            "the 3D scene model",
            "Flash3D by Stanislaw Szymanowicz et al.",
            "It turns each story scene into 3D Gaussians, so the game's background can be seen \
             from a moving camera. It is got while the player runs; stories are made without it.",
            download(
                crate::work::scenes::FLASH3D_URL,
                crate::work::scenes::FLASH3D_BYTES,
                crate::work::scenes::FLASH3D_SHA256,
            ),
        )
        .got_later(),
        need(
            story::LANGUAGE_FILE,
            "the story's language model",
            "Gemma 4 E4B by Google DeepMind, at 4 bits by Unsloth",
            "It reads a song's lyrics and writes karaoke's story mode: a scene for each verse, \
             and a picture's prompt for each scene.",
            download(
                story::LANGUAGE_URL,
                story::LANGUAGE_BYTES,
                story::LANGUAGE_SHA256,
            ),
        ),
        need(
            story::TRANSFORMER_DIR,
            "the image model",
            "FLUX.2 [klein] 4B by Black Forest Labs, at 8 bits",
            "It draws the story's scenes, karaoke's background in story mode.",
            folder(story::TRANSFORMER_BASE, &story::TRANSFORMER_FILES),
        ),
        need(
            story::STYLE_FILE,
            "the image model's house style",
            "Jodeldiplom, a felt-and-clay style trained on FLUX.2 [klein] 4B",
            "It draws every story's pictures as handmade felt and clay.",
            download(story::STYLE_URL, story::STYLE_BYTES, story::STYLE_SHA256),
        ),
        need(
            story::PIPELINE_DIR,
            "the image model's decoder and settings",
            "FLUX.2 [klein] 4B by Black Forest Labs",
            "It turns what the image model draws into the scene's pixels.",
            folder(story::PIPELINE_BASE, &story::PIPELINE_FILES),
        ),
        need(
            story::ENCODER_DIR,
            "the image model's text encoder",
            "Qwen3-4B by Alibaba's Qwen team, at 8 bits",
            "It reads each scene's description for the image model.",
            folder(story::ENCODER_BASE, &story::ENCODER_FILES),
        ),
    ]);
    needs
}
