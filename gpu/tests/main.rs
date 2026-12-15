#![allow(
    clippy::disallowed_methods,
    reason = "tests: temporary WAV fixtures written in gpu/tests/suite/playback.rs"
)]

use jodel_gpu::GpuAsr;

mod common;
mod seen;

#[path = "suite/asr.rs"]
mod asr;
#[path = "suite/clap.rs"]
mod clap;
#[path = "suite/infinisplat.rs"]
mod infinisplat;
#[path = "suite/klein_bands.rs"]
mod klein_bands;
#[path = "suite/long_context.rs"]
mod long_context;
#[path = "suite/network.rs"]
mod network;
#[path = "suite/playback.rs"]
mod playback;
#[path = "suite/sampling.rs"]
mod sampling;
#[path = "suite/separator.rs"]
mod separator;
#[path = "suite/setup.rs"]
mod setup;
#[path = "suite/sharp.rs"]
mod sharp;
#[path = "suite/vision.rs"]
mod vision;
