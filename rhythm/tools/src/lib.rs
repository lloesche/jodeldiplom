//! The tools behind `jodel-rhythm`'s built-in weights (`rhythm/models`),
//! kept out of the library the player builds:
//!
//! - [`convert`]: the authors' checkpoints turned into the weights files
//!   (`BTW1`), the beat, key and stem networks' built in as they are, the
//!   pitch network's at full precision for the packing; the `convert`
//!   binary runs them;
//! - [`pack`]: a packed weights file written, its matrices fitted to K
//!   blocks (by GPTQ for the built-in file), which `jodel_rhythm::nn`
//!   reads;
//! - `pitch_pack` (a binary): the network's full precision weights packed;
//! - `pitch_quant` (a binary): packed weights measured on voices, and the
//!   statistics the packing weighs its errors by gathered.

pub mod convert;
pub mod pack;
