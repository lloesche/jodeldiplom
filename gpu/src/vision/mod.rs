//! The pictures' vision network on the GPU (a karaoke story's scenes taken
//! apart): Depth Anything 3 Small (its depth, [`GpuDepth`], `depth.rs`);
//! UniDepth and Flash3D ([`GpuUniDepth`], [`GpuFlash3d`]), SHARP
//! ([`GpuSharp`]) and InfiniSplat ([`GpuInfiniSplat`]), each a picture as 3D
//! Gaussians (the last two share Depth Pro, `depth_pro`).
//!
//! It runs on one small set of kernels (`prelude.wgsl` and
//! `../common.wgsl`, then `conv.wgsl`, `ops.wgsl`, `attention.wgsl`,
//! `stats.wgsl`): a convolution as a matrix multiply that reads its
//! patches where they lie (a linear layer is a 1 × 1 one, a transposed one
//! with its stride as its size writes its pixels spread out), LayerNorm,
//! attention as two batched matrix multiplies around a softmax, resizing
//! as PyTorch's bilinear interpolate with the corners aligned does,
//! strided copies, 2-D rotary positions, tables, sampling at points,
//! blends, GELU (with the error function, as PyTorch's), ReLU and the
//! sigmoid, and statistics over whole images
//! (GroupNorm's, the largest value). Images lie as views × rows × columns
//! × channels; everything is f32, the weights as the checkpoint holds
//! them.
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

use crate::engine::{Access, Kernels};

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
    Conv,
    LayerNorm,
    Resize,
    Copy,
    Rope,
    Table,
    Bmm,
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
        Kernel::Conv,
        Kernel::LayerNorm,
        Kernel::Resize,
        Kernel::Copy,
        Kernel::Rope,
        Kernel::Table,
        Kernel::Bmm,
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
            Kernel::Conv => "conv",
            Kernel::LayerNorm => "layernorm",
            Kernel::Resize => "resize",
            Kernel::Copy => "copy",
            Kernel::Rope => "rope",
            Kernel::Table => "table",
            Kernel::Bmm => "bmm",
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
}

/// The kernels' source.
pub(crate) fn source() -> String {
    [
        include_str!("prelude.wgsl"),
        include_str!("../common.wgsl"),
        include_str!("conv.wgsl"),
        include_str!("ops.wgsl"),
        include_str!("attention.wgsl"),
        include_str!("stats.wgsl"),
    ]
    .join("\n")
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
