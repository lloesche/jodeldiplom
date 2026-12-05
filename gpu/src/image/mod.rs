//! Pictures on the GPU: FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0)
//! from its prompt, as the karaoke
//! story's scenes. Two parts, each loaded and freed on its own (each a
//! [`crate::Resident`]):
//!
//! - the text encoder ([`TextEncoder`], `encoder.rs`): Qwen3-4B from
//!   Qwen's FP8 release, its prompt in the chat template of the model's
//!   tokenizer (`text.rs`), padded to 512 tokens; the hidden states after
//!   layers 9, 18 and 27 side by side are the prompt's embeddings
//!   ([`Embeds`]), so only those 27 layers are loaded;
//! - the transformer and the autoencoder's decoder ([`Drawer`],
//!   `transformer.rs`, `vae.rs`): BFL's FP8 transformer (5 double-stream
//!   and 20 single-stream blocks, 24 heads of 128) in four steps of the
//!   flow sampler (`sampling.rs`: the schedule's shift, the noise drawn as
//!   PyTorch draws it on the processor), and the latents decoded; with a house style (a LoRA, `style.rs`), its changes
//!   merged into the transformer's FP8 matrices as they load.
//!
//! The FP8 matrices stay FP8 on the GPU (four values a word), turned to
//! numbers inside the matrix multiply as it reads them, times the
//! checkpoint's scales (one per matrix, or one per 128 × 128 block; a
//! style's merged matrices one per 64 rows × 128 values); the bf16 ones
//! stay bf16. Activations are f32. Where the GPU has cooperative
//! matrices in f16 with f32 sums, of 16 × 16 × 16 (tensor cores: Vulkan on
//! NVIDIA, for one) or of 8 × 8 × 8 (Metal on Apple's GPUs), the large
//! matrix multiplies and the transformer's attention run on them
//! ([`crate::Precision::Fast`]), their inputs rounded to f16; else, and
//! with [`crate::Precision::Full`], on f32 multiply-adds. The tensor-core
//! attention is checked on the device first (`check.rs`: once a process, a
//! few milliseconds); where a driver computes it wrongly, the attention runs
//! on f32 multiply-adds and the multiplies stay on the tensor cores
//! ([`attention_fault`] says why).
//!
//! The kernels (the constants they share with the plan, `prelude.wgsl`,
//! `../common.wgsl`, then `tail.wgsl`, `gemm.wgsl`, `ops.wgsl`,
//! `attention.wgsl`, and on such a GPU `coop.wgsl`, its tiles' layer
//! `coop16.wgsl` or `coop8.wgsl`, `gemm_coop.wgsl`, and the attention on
//! those tiles, `attention_coop.wgsl` on 16 × 16, `matrix8.wgsl` and
//! `attention8.wgsl` on 8 × 8): the matrix multiply in tiles of 128 × 128 with
//! its tail fused (a bias, added to what is there, times a gate per column,
//! or SwiGLU's pairs), reading a convolution's patches where they lie (the
//! group norm and SiLU before it taken on the way); flash attention (an
//! online softmax over tiles of keys, the scores never stored); RMSNorm,
//! LayerNorm with the modulation, the heads' norm and rotary positions,
//! the group norm's statistics, the latents' patches, a softmax and a
//! transpose. A picture is one plan of dispatches (`plan.rs`) run in short
//! submissions that give way to the window ([`crate::pace`]); a pace cannot
//! cut inside a dispatch, so each multiply and attention is cut into
//! dispatches of a few milliseconds of the GPU it is for (`Plan::budget`:
//! rows of tiles, blocks of queries, the same work and the same values);
//! its buffers are kept for the next picture of the same size.

#[cfg(test)]
mod band_tests;
mod bands;
mod check;
mod drawer;
mod encoder;
mod gpu;
mod plan;
mod sampling;
mod style;
#[cfg(test)]
mod tests;
mod text;
mod transformer;
mod vae;
mod weights;

use crate::engine::{self, Access, After, Kernels};
use gpu::Tiles;

pub use check::attention_fault;
pub use drawer::{Drawer, Part, Picture, PIPELINE_FILES, STEPS, TRANSFORMER_FILES};
pub use encoder::{Embeds, TextEncoder, ENCODER_FILES};
pub use sampling::{noise, schedule};
pub use text::{Tokenizer, TOKENS};

/// The kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    Gemm,
    /// The matrix multiply on tensor cores (only where the GPU has them).
    GemmCoop,
    RmsNorm,
    LayerNormMod,
    QkPrep,
    Attention,
    /// Attention on tensor cores of 16 × 16 ([`Tiles::attention`]).
    AttentionCoop,
    /// Attention on Apple's 8 × 8 ([`Tiles::attention`]).
    Attention8,
    Euler,
    Act,
    Copy,
    Unpatchify,
    GnStats,
    GnReduce,
    Softmax,
    Transpose,
}

impl Kernels for Kernel {
    const ALL: &'static [Kernel] = &[
        Kernel::Gemm,
        Kernel::GemmCoop,
        Kernel::RmsNorm,
        Kernel::LayerNormMod,
        Kernel::QkPrep,
        Kernel::Attention,
        Kernel::AttentionCoop,
        Kernel::Attention8,
        Kernel::Euler,
        Kernel::Act,
        Kernel::Copy,
        Kernel::Unpatchify,
        Kernel::GnStats,
        Kernel::GnReduce,
        Kernel::Softmax,
        Kernel::Transpose,
    ];
    const PARAM_BYTES: u64 = 128;
    /// After the parameters: the f32 tensors, a second input.
    const EXTRA: &'static [Access] = &[Access::Read, Access::Read];

    fn entry(self) -> &'static str {
        match self {
            Kernel::Gemm => "gemm",
            Kernel::GemmCoop => "gemm_coop",
            Kernel::RmsNorm => "rmsnorm",
            Kernel::LayerNormMod => "layernorm_mod",
            Kernel::QkPrep => "qk_prep",
            Kernel::Attention => "attention",
            Kernel::AttentionCoop => "attention_coop",
            Kernel::Attention8 => "attention8",
            Kernel::Euler => "euler",
            Kernel::Act => "act",
            Kernel::Copy => "copy",
            Kernel::Unpatchify => "unpatchify",
            Kernel::GnStats => "gn_stats",
            Kernel::GnReduce => "gn_reduce",
            Kernel::Softmax => "softmax",
            Kernel::Transpose => "transpose",
        }
    }
}

impl Kernel {
    /// The kernels a device runs whose tensor-core kernels take `coop`'s
    /// tiles: the tensor-core multiply wherever there are tiles, and their
    /// attention ([`Tiles::attention`]).
    pub(crate) fn on(coop: Option<Tiles>) -> Vec<Kernel> {
        <Kernel as Kernels>::ALL
            .iter()
            .copied()
            .filter(|&k| match k {
                Kernel::GemmCoop => coop.is_some(),
                Kernel::AttentionCoop | Kernel::Attention8 => coop.map(Tiles::attention) == Some(k),
                _ => true,
            })
            .collect()
    }
}

/// The numbers the kernels share with the plan, declared for them: the
/// matrix multiply's flags (the engine's, how W is held, its own, the
/// group norm's) and its numbers by name (the engine's ten as `mm_m()`
/// and on, then the picture models' own).
fn constants() -> String {
    let mut out = engine::wgsl_consts(&[
        ("MM_BIAS", engine::BIAS),
        ("MM_ADD", After::Add.flag()),
        ("MM_SWIGLU", After::SwiGlu.flag()),
        ("MM_BF16", plan::MM_BF16),
        ("MM_F32", plan::MM_F32),
        ("MX_CONV", plan::MX_CONV),
        ("MX_GATED", plan::MX_GATED),
        ("GN_NORM", plan::GN_NORM),
        ("GN_SILU", plan::GN_SILU),
    ]);
    let engine_ten = (0..)
        .zip(engine::MUL_NUMBERS)
        .map(|(i, n)| (format!("mm_{n}"), i));
    out += &engine::wgsl_numbers("n", engine_ten);
    out += &engine::wgsl_numbers("n", plan::MM_NUMBERS);
    out
}

/// The kernels' source, with the tensor-core kernels on `coop`'s tiles
/// where the device has cooperative matrices and f16 ([`Kernel::on`]).
pub(crate) fn source(coop: Option<Tiles>) -> String {
    let mut parts = Vec::new();
    if coop.is_some() {
        parts.push("enable f16;\nenable wgpu_cooperative_matrix;\n".to_owned());
    }
    parts.extend(
        [
            include_str!("prelude.wgsl"),
            &constants(),
            include_str!("../common.wgsl"),
            include_str!("tail.wgsl"),
            include_str!("gemm.wgsl"),
            include_str!("ops.wgsl"),
            include_str!("attention.wgsl"),
        ]
        .map(str::to_owned),
    );
    if let Some(tiles) = coop {
        parts.push(include_str!("coop.wgsl").to_owned());
        parts.push(tiles.layer().to_owned());
        parts.push(tiles.kernel(include_str!("gemm_coop.wgsl")));
        match tiles {
            Tiles::Sixteen => parts.push(tiles.kernel(include_str!("attention_coop.wgsl"))),
            Tiles::Eight => {
                parts.push(include_str!("matrix8.wgsl").to_owned());
                parts.push(include_str!("attention8.wgsl").to_owned());
            }
        }
    }
    parts.join("\n")
}

impl Tiles {
    /// The attention on these tiles: on 16 × 16 the multiply's tiles'
    /// (`attention_coop.wgsl`); on Apple's 8 × 8 a kernel of their own
    /// (`attention8.wgsl`: the 16 × 16 one's shape there took 334 s of a
    /// 350 s picture on the M4 Max, and was wrong).
    pub(crate) fn attention(self) -> Kernel {
        match self {
            Tiles::Sixteen => Kernel::AttentionCoop,
            Tiles::Eight => Kernel::Attention8,
        }
    }

    /// The kernels' layer for these tiles.
    fn layer(self) -> &'static str {
        match self {
            Tiles::Sixteen => include_str!("coop16.wgsl"),
            Tiles::Eight => include_str!("coop8.wgsl"),
        }
    }

    /// A tensor-core kernel's source on these tiles: on 16 × 16 its
    /// products (`cm_mma`) are the cooperative matrices' own
    /// (`coopMultiplyAdd`, the same arguments), written in place.
    fn kernel(self, source: &str) -> String {
        match self {
            Tiles::Sixteen => source.replace("cm_mma(", "coopMultiplyAdd("),
            Tiles::Eight => source.to_owned(),
        }
    }
}
