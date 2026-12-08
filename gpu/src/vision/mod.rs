//! The pictures' vision network on the GPU (a karaoke story's scenes taken
//! apart): Depth Anything 3 Small (its depth, [`GpuDepth`], `depth.rs`);
//! UniDepth and Flash3D ([`GpuUniDepth`], [`GpuFlash3d`]), SHARP
//! ([`GpuSharp`]) and InfiniSplat ([`GpuInfiniSplat`]), each a picture as 3D
//! Gaussians (the last two share Depth Pro, `depth_pro`).
//!
//! It runs on one small set of kernels (`prelude.wgsl` and
//! `../common.wgsl`, then `tail.wgsl`, `ops.wgsl`, `attention.wgsl`,
//! `stats.wgsl`, and the shared matrix multiply and attention, `../gemm/`
//! and `../attention/`): a convolution as a matrix multiply that reads its
//! patches where they lie (a linear layer is a 1 × 1 one, a transposed one
//! with its stride as its size writes its pixels spread out), LayerNorm,
//! flash attention over heads of up to 128 (wider ones, and attention
//! across a token's heads, as two batched matrix multiplies around a
//! softmax), resizing as PyTorch's bilinear
//! interpolate with the corners aligned does, strided copies, 2-D rotary
//! positions, tables, sampling at points, blends, GELU (with the error
//! function, as PyTorch's), ReLU and the sigmoid, and statistics over
//! whole images (GroupNorm's, the largest value). Images lie as views ×
//! rows × columns × channels, in f32; the weights are f32 as the
//! checkpoint holds them, but for the matrices of the multiplies on tensor
//! cores, f16 (`net::packing`: they are rounded to f16 there anyway). With
//! [`crate::Precision::Fast`], where the GPU
//! has cooperative matrices, the multiplies and the attention run on them
//! (the picture models' tiles and kernels, [`crate::gemm`],
//! [`crate::attention`]; the attention only where the picture models'
//! check trusts it, `image::attention_fault`): their inputs rounded to
//! f16, their sums f32, as the reference runs Depth Pro (in f16) and DINOv3 (in
//! bf16); with [`crate::Precision::Full`], or where it has none, on f32
//! multiply-adds.
//!
//! A network is planned for its input's size ([`Plan`]: its buffers and
//! dispatches), made on the device ([`net::Net`], on the vision GPU,
//! [`net::Gpu`]) and run in short submissions that give way to the window
//! ([`crate::pace`]).

pub mod camera;
pub mod check;
mod depth;
mod depth_pro;
pub mod flash3d;
pub mod gaussians;
pub mod infinisplat;
mod net;
mod ops;
pub mod prep;
pub mod sharp;
pub mod splat;
#[cfg(test)]
mod tests;
pub mod unidepth;
mod vit;

use jodel_tensors::Tensors;

use crate::attention::Flash;
use crate::engine::{self, Access, Kernels};
use crate::gemm::Tiles;

pub use depth::{Depth, GpuDepth};
pub use flash3d::GpuFlash3d;
pub use gaussians::CameraGaussians;
pub use infinisplat::GpuInfiniSplat;
pub use sharp::GpuSharp;
pub use unidepth::GpuUniDepth;

pub(crate) use ops::Plan;

pub(crate) use crate::packer::{Named, Packer};

/// The kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    Gemm,
    GemmCoop,
    /// The tensor-core multiply holding its rows of A (`gemm_coop` with
    /// `CM_HELD` set): a convolution's.
    GemmCoopRows,
    /// The shared attention on f32, on 16 × 16 and on 8 × 8 ([`Flash`]).
    Attention,
    AttentionCoop,
    Attention8,
    LayerNorm,
    Resize,
    Copy,
    Rope,
    Table,
    Softmax,
    DwConv,
    MaxPool,
    Stats,
    Finish,
    GroupNorm,
    InverseDepth,
    Gather,
    Blend,
}

impl Kernels for Kernel {
    const ALL: &'static [Kernel] = &[
        Kernel::Gemm,
        Kernel::GemmCoop,
        Kernel::GemmCoopRows,
        Kernel::Attention,
        Kernel::AttentionCoop,
        Kernel::Attention8,
        Kernel::LayerNorm,
        Kernel::Resize,
        Kernel::Copy,
        Kernel::Rope,
        Kernel::Table,
        Kernel::Softmax,
        Kernel::DwConv,
        Kernel::MaxPool,
        Kernel::Stats,
        Kernel::Finish,
        Kernel::GroupNorm,
        Kernel::InverseDepth,
        Kernel::Gather,
        Kernel::Blend,
    ];
    const PARAM_BYTES: u64 = 96;
    /// After the parameters: the second buffer read.
    const EXTRA: &'static [Access] = &[Access::Read];

    fn entry(self) -> &'static str {
        match self {
            Kernel::Gemm => "gemm",
            Kernel::GemmCoop => "gemm_coop",
            Kernel::GemmCoopRows => "gemm_coop",
            Kernel::Attention => Flash::F32.entry(),
            Kernel::AttentionCoop => Flash::Sixteen.entry(),
            Kernel::Attention8 => Flash::Eight.entry(),
            Kernel::LayerNorm => "layernorm",
            Kernel::Resize => "resize",
            Kernel::Copy => "copy",
            Kernel::Rope => "rope",
            Kernel::Table => "table",
            Kernel::Softmax => "softmax",
            Kernel::DwConv => "dwconv",
            Kernel::MaxPool => "maxpool",
            Kernel::Stats => "stats",
            Kernel::Finish => "finish",
            Kernel::GroupNorm => "groupnorm",
            Kernel::InverseDepth => "inverse_depth",
            Kernel::Gather => "gather",
            Kernel::Blend => "blend",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kernel::GemmCoopRows => "gemm_coop_rows",
            k => k.entry(),
        }
    }

    fn constants(self) -> &'static [(&'static str, f64)] {
        match self {
            Kernel::GemmCoopRows => &[("CM_HELD", 1.0)],
            _ => &[],
        }
    }
}

impl Kernel {
    /// The kernels a device runs: the tensor-core multiply only where there
    /// are `coop` tiles, and the attention on them ([`Flash::on`]).
    pub(crate) fn on(coop: Option<Tiles>) -> Vec<Kernel> {
        (<Kernel as Kernels>::ALL.iter().copied())
            .filter(|&k| match k {
                Kernel::GemmCoop | Kernel::GemmCoopRows => coop.is_some(),
                Kernel::AttentionCoop | Kernel::Attention8 => {
                    Kernel::attention(Flash::on(coop)) == k
                }
                _ => true,
            })
            .collect()
    }

    /// The attention on `flash`'s kernel.
    pub(crate) fn attention(flash: Flash) -> Kernel {
        match flash {
            Flash::F32 => Kernel::Attention,
            Flash::Sixteen => Kernel::AttentionCoop,
            Flash::Eight => Kernel::Attention8,
        }
    }
}

/// The numbers the kernels share with the plan, declared for them: the
/// matrix multiply's flags (the engine's and the network's own) and its
/// numbers by name (the engine's ten as `mm_m()` and on, then the
/// network's, [`ops::MM_NUMBERS`]).
fn constants() -> String {
    let mut out = engine::wgsl_consts(&[
        ("MM_BIAS", engine::BIAS),
        ("MM_ADD", engine::After::Add.flag()),
        ("MM_SWIGLU", engine::After::SwiGlu.flag()),
        ("VX_CONV", ops::CONV as usize),
        ("VX_RELU_IN", ops::RELU_IN as usize),
        ("VX_GELU", ops::GELU as usize),
        ("VX_RELU", ops::RELU as usize),
        ("VX_REFLECT", ops::REFLECT as usize),
        ("VX_ELU", ops::ELU as usize),
        ("VX_SIGMOID", ops::SIGMOID as usize),
        ("VX_W_ROWS", ops::W_ROWS as usize),
        ("VX_W_INPUT", ops::W_INPUT as usize),
        ("VX_W_HALF", ops::W_HALF as usize),
    ]);
    let engine_ten = (0..)
        .zip(engine::MUL_NUMBERS)
        .map(|(i, n)| (format!("mm_{n}"), i));
    out += &engine::wgsl_numbers("f", engine_ten);
    out += &engine::wgsl_numbers("f", ops::MM_NUMBERS);
    out += &engine::wgsl_numbers("f", crate::attention::NUMBERS.iter().zip(0..));
    out
}

/// The kernels' source, the shared multiply's and attention's on `coop`'s
/// tiles too where the device has cooperative matrices and f16
/// ([`Kernel::on`]).
pub(crate) fn source(coop: Option<Tiles>) -> String {
    let mut parts = vec![crate::gemm::enables(coop).to_owned()];
    parts.extend(
        [
            include_str!("prelude.wgsl"),
            &constants(),
            include_str!("../common.wgsl"),
            include_str!("tail.wgsl"),
            include_str!("ops.wgsl"),
            include_str!("attention.wgsl"),
            include_str!("stats.wgsl"),
        ]
        .map(str::to_owned),
    );
    parts.extend(crate::gemm::kernels(coop));
    parts.extend(crate::attention::kernels(coop));
    parts.join("\n")
}

/// A checkpoint's tensors read into the packer by name, laid out as the
/// vision kernels read them.
impl Named {
    pub(crate) fn vector(&mut self, t: &dyn Tensors, name: &str, len: usize) -> Result<(), String> {
        let v = t.get(name, &[len])?;
        self.put(name, &v);
        Ok(())
    }

    /// A linear layer's weight (`[out][in]`) under `name`, as `[in][out]`.
    pub(crate) fn put_linear(&mut self, name: &str, w: &[f32], outs: usize, ins: usize) {
        let at = self.packer.linear(w, outs, ins);
        self.name(name, at);
    }

    /// A linear layer (`name.weight`, `name.bias` if `bias`), scaled by a
    /// layer scale (`scale`, folded into it).
    pub(crate) fn linear(
        &mut self,
        t: &dyn Tensors,
        name: &str,
        (ins, outs): (usize, usize),
        bias: bool,
        scale: Option<&[f32]>,
    ) -> Result<(), String> {
        let mut w = t.get(&format!("{name}.weight"), &[outs, ins])?;
        let mut b = if bias {
            t.get(&format!("{name}.bias"), &[outs])?
        } else {
            Vec::new()
        };
        if let Some(g) = scale {
            for o in 0..outs {
                if bias {
                    b[o] *= g[o];
                }
                for v in &mut w[o * ins..(o + 1) * ins] {
                    *v *= g[o];
                }
            }
        }
        self.put_linear(&format!("{name}.weight"), &w, outs, ins);
        if bias {
            self.put(&format!("{name}.bias"), &b);
        }
        Ok(())
    }

    /// A convolution (`name.weight` of `[outs][ins][k][k]`, its bias).
    pub(crate) fn conv(
        &mut self,
        t: &dyn Tensors,
        name: &str,
        (ins, outs, k): (usize, usize, usize),
        bias: bool,
    ) -> Result<(), String> {
        let w = t.get(&format!("{name}.weight"), &[outs, ins, k, k])?;
        self.put_conv(&format!("{name}.weight"), &w, outs, ins, k);
        if bias {
            self.vector(t, &format!("{name}.bias"), outs)?;
        }
        Ok(())
    }

    /// A transposed convolution, its stride its size `s`.
    pub(crate) fn deconv(
        &mut self,
        t: &dyn Tensors,
        name: &str,
        ch: usize,
        s: usize,
    ) -> Result<(), String> {
        let w = t.get(&format!("{name}.weight"), &[ch, ch, s, s])?;
        let at = self.packer.deconv(&w, ch, ch, s);
        self.name(&format!("{name}.weight"), at);
        self.vector(t, &format!("{name}.bias"), ch)
    }
}

/// A checkpoint's tensors as zeros, in the shapes it holds them: to count
/// what a network packs of it ([`Named::counting`]) without reading it. A
/// tensor asked for in another shape, or not there, is an error, as read.
pub(crate) struct Shapes<'a>(pub(crate) &'a jodel_tensors::TorchFile);

impl Tensors for Shapes<'_> {
    fn raw(&self, name: &str) -> Result<(&jodel_tensors::DType, &[usize], &[u8]), String> {
        Err(format!("{name}: not read"))
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        match self.0.shape(name) {
            Some(s) if s == shape => Ok(vec![0.0; shape.iter().product()]),
            Some(s) => Err(format!("{name} is {s:?}, not {shape:?}")),
            None => Err(format!("no tensor {name}")),
        }
    }
}

/// Where a plan finds its tensors by name: the weights read ([`Named`],
/// every name there or a panic), or, to size a plan without them,
/// [`Sizing`].
pub(crate) trait At {
    /// Where `name` is.
    fn at(&self, name: &str) -> usize;

    /// The convolution `name` (`cin`, `cout`, size), its stride and padding.
    fn cw(
        &self,
        name: &str,
        (cin, cout, k): (usize, usize, usize),
        stride: usize,
        pad: usize,
        bias: bool,
    ) -> ops::ConvW {
        ops::ConvW {
            at: self.at(&format!("{name}.weight")),
            bias: bias.then(|| self.at(&format!("{name}.bias"))),
            cin,
            cout,
            k,
            stride,
            pad,
            up: 1,
        }
    }
}

impl At for Named {
    fn at(&self, name: &str) -> usize {
        Named::at(self, name)
    }
}

/// A plan's tensors all at 0, each name asked for kept: to size a plan
/// without its weights, and to check that it asks only for what is read.
#[derive(Default)]
pub(crate) struct Sizing {
    asked: std::cell::RefCell<std::collections::BTreeSet<String>>,
}

impl Sizing {
    /// The names asked for.
    #[cfg(test)]
    pub(crate) fn asked(&self) -> Vec<String> {
        self.asked.borrow().iter().cloned().collect()
    }
}

impl At for Sizing {
    fn at(&self, name: &str) -> usize {
        self.asked.borrow_mut().insert(name.to_owned());
        0
    }
}
