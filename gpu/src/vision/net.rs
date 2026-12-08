//! The vision network on the device: its GPU ([`Gpu`]: the device and the
//! program of the kernels, an `engine::SharedDevice` set up when first
//! needed and again once its device is lost), and the network's own part
//! ([`Net`]: its weights uploaded once, and the buffers, bind groups and
//! dispatches of its plan for one input size, made when it runs and let go
//! when asked), behind a lock with the size it is planned for
//! ([`SizedNet`]).
//!
//! A network's weight buffer ends in a tail kept for its size-dependent
//! constants (positions and their like), as large as the largest size
//! needs: planning another size rewrites the tail and makes the plan's
//! buffers again, nothing more (no new device, no weights uploaded again).

use std::sync::{Arc, Mutex, MutexGuard};

use super::{source, Kernel, Named, Packer, Plan};
use crate::attention::Flash;
use crate::engine::{bytes, guarded, Input, OnDevice, Output, Program, Recorded, SharedDevice};
use crate::gemm::Tiles;
use crate::{Precision, Turned};

/// The vision network's GPU.
pub(crate) struct Gpu {
    program: Program<Kernel>,
    /// The GPU's name.
    pub(crate) name: String,
    /// The tiles the matrix multiplies run on tensor cores with, where they
    /// do (the picture models' choice: [`crate::gemm::open`]).
    coop: Option<Tiles>,
}

/// The GPU while set up (never torn down once set up: it holds no
/// network's memory), until its device is lost.
static GPU: SharedDevice<Gpu> = SharedDevice::new(Gpu::open);

impl OnDevice for Gpu {
    fn lost(&self) -> bool {
        self.program.lost()
    }
}

impl Gpu {
    /// The vision network's GPU, set up when first asked for (and again
    /// once its device is lost: a network on the lost one says so,
    /// [`Net::lost`]); why not where it cannot be (a failed setup stands
    /// for a while).
    pub(crate) fn shared() -> Result<Arc<Turned<Gpu>>, String> {
        GPU.get()
    }

    /// The device, with tensor cores where the adapter has them, and the
    /// program of the kernels.
    fn open() -> Result<Gpu, String> {
        let (mut gpu, name) = crate::gemm::open("jodel-gpu vision", Gpu::on)?;
        gpu.name = name;
        Ok(gpu)
    }

    /// The program on `device`, its multiply on `coop`'s tiles too (the
    /// device has their features: it was asked for them).
    fn on(
        device: wgpu::Device,
        queue: wgpu::Queue,
        limits: &wgpu::Limits,
        coop: Option<Tiles>,
    ) -> Result<Gpu, String> {
        if limits.max_compute_workgroup_storage_size < 32 * 1024 {
            return Err(format!(
                "{} bytes of workgroup memory, 32 KB needed (the attention's 24 KB)",
                limits.max_compute_workgroup_storage_size
            ));
        }
        Ok(Gpu {
            program: Program::of(
                device,
                queue,
                limits,
                "jodel-gpu vision",
                &source(coop),
                &Kernel::on(coop),
            ),
            name: String::new(),
            coop,
        })
    }
}

/// A plan on the device: its buffers, its dispatches recorded, and the
/// buffer its result is read back through.
struct Planned {
    buffers: Vec<wgpu::Buffer>,
    staging: wgpu::Buffer,
    recorded: Recorded<Kernel, [usize; 3]>,
    bytes: u64,
}

/// Whether a network's matrices are packed in f16 for `precision`: where
/// its multiplies run on tensor cores ([`Precision::Fast`] on a GPU with
/// them, [`crate::gemm::chosen_tiles`]), which round them to f16 as they
/// read them anyway, so the products are the same to the bit in half the
/// memory ([`Packer::matrix`](super::Packer::matrix)).
pub(crate) fn halves(precision: Precision) -> bool {
    precision == Precision::Fast && crate::gemm::chosen_tiles().is_some()
}

/// What a network's weights are packed by for `precision` ([`halves`]).
pub(crate) fn packing(precision: Precision) -> Named {
    if halves(precision) {
        Named::halving()
    } else {
        Named::default()
    }
}

/// What counts a network's weights as [`packing`]'s packer packs them.
pub(crate) fn counting(precision: Precision) -> Named {
    if halves(precision) {
        Named::counting_halved()
    } else {
        Named::counting()
    }
}

/// The f32s of weights that go up at a time: what a network takes on the
/// GPU once more while it is set up.
pub(crate) const UPLOAD_PIECE: usize = 1 << 24;

/// One network's part on the GPU.
pub(crate) struct Net {
    gpu: Arc<Turned<Gpu>>,
    weights: wgpu::Buffer,
    /// The weights' f32s; the tail for constants follows them.
    base: usize,
    tail: usize,
    planned: Option<Planned>,
    /// Whether its matrix multiplies run on tensor cores
    /// ([`Precision::Fast`] on a GPU with them).
    coop: bool,
    /// Whether its weights' matrices are f16 ([`packing`]).
    half: bool,
    /// The attention's kernel: on the tensor cores where the multiplies
    /// are and the picture models' check trusts their attention there
    /// (the same kernels), else on f32.
    flash: Flash,
    /// The bytes the last plan's buffers took.
    plan_bytes: u64,
    pieces: crate::pace::Pieces,
}

impl Net {
    /// The network's weights (`base`, its matrices f16 where `half`: packed
    /// by [`packing`]'s packer) on the GPU, with room for `tail` f32s of
    /// constants after them; its matrix multiplies and attention on tensor
    /// cores where `precision` is fast and the GPU has them (the attention
    /// where they compute it right, [`crate::image::attention_fault`]).
    pub(crate) fn new(
        label: &'static str,
        (base, half): (&[f32], bool),
        tail: usize,
        precision: Precision,
    ) -> Result<Net, String> {
        let gpu = Gpu::shared()?;
        let program = &gpu.program;
        let weights = guarded(&program.device, || {
            let mut upload = program.upload((base.len() * 4) as u64);
            let w = upload.storage(label, base.len() + tail, true)?;
            // In pieces: a large network's bytes are not held twice.
            for (i, piece) in base.chunks(UPLOAD_PIECE).enumerate() {
                upload.write(&w, (i * UPLOAD_PIECE * 4) as u64, &bytes(piece))?;
            }
            upload.finish()?;
            Ok(w)
        })?;
        let coop = gpu.coop.filter(|_| precision == Precision::Fast);
        if half && coop.is_none() {
            return Err(format!("{label}: f16 weights off the tensor cores"));
        }
        let flash = match coop {
            Some(tiles) if crate::image::tensor_core_attention_right(tiles) => Flash::on(coop),
            _ => Flash::F32,
        };
        Ok(Net {
            coop: coop.is_some(),
            half,
            flash,
            gpu,
            weights,
            base: base.len(),
            tail,
            planned: None,
            plan_bytes: 0,
            pieces: crate::pace::Pieces::resting(),
        })
    }

    /// The GPU's name.
    pub(crate) fn gpu_name(&self) -> &str {
        &self.gpu.name
    }

    /// Whether its device was lost: it runs nothing again.
    pub(crate) fn lost(&self) -> bool {
        self.gpu.program.lost()
    }

    /// Where the tail starts (constants are packed from there).
    pub(crate) fn tail_origin(&self) -> usize {
        self.base
    }

    /// Whether a plan is made on the device.
    pub(crate) fn is_planned(&self) -> bool {
        self.planned.is_some()
    }

    /// The bytes the network holds on the GPU: its weights and its plan's
    /// buffers.
    pub(crate) fn bytes(&self) -> u64 {
        ((self.base + self.tail) * 4) as u64 + self.planned.as_ref().map_or(0, |p| p.bytes)
    }

    /// The weights' bytes and the last plan's (held while it runs).
    pub(crate) fn sizes(&self) -> (u64, u64) {
        (((self.base + self.tail) * 4) as u64, self.plan_bytes)
    }

    /// Lets the plan's buffers go (the weights stay).
    pub(crate) fn release(&mut self) {
        self.planned = None;
    }

    /// Makes `plan` on the device: `tail` written after the weights, the
    /// plan's buffers, bind groups and parameters; `read` f32s may be read
    /// back from a run. The last plan's buffers go first.
    pub(crate) fn plan(&mut self, plan: &Plan, tail: &[f32], read: usize) -> Result<(), String> {
        if tail.len() > self.tail {
            return Err(format!("{} constants, room for {}", tail.len(), self.tail));
        }
        self.planned = None;

        let gpu = Arc::clone(&self.gpu);
        let program = &gpu.program;
        let (weights, base, flash) = (&self.weights, self.base, self.flash);
        let (coop, half) = (self.coop, self.half);
        let planned = guarded(&program.device, || {
            let mut upload = program.upload((tail.len() * 4) as u64);
            upload.write(weights, (base * 4) as u64, &bytes(tail))?;
            upload.finish()?;
            // The plan's buffers made and zeroed, paced ([`Program::room`]).
            let sizes: Vec<(usize, usize)> = plan.sizes.iter().copied().enumerate().collect();
            let mut made = program.room(&sizes, &[])?;
            let buffers: Vec<wgpu::Buffer> = (0..sizes.len())
                .map(|i| made.remove(&i).expect("every buffer made"))
                .collect();
            let staging = program.staging(read);
            let ops = plan.on_device(coop, flash, half);
            // A kernel's buffers: src, the weights, dst, then src2.
            let recorded = program.record(&ops, |[src, src2, dst]: [usize; 3]| {
                vec![&buffers[src], weights, &buffers[dst], &buffers[src2]]
            })?;
            Ok(Planned {
                bytes: buffers.iter().map(wgpu::Buffer::size).sum(),
                buffers,
                staging,
                recorded,
            })
        })?;
        self.plan_bytes = planned.bytes;
        self.planned = Some(planned);
        Ok(())
    }

    /// Runs the plan: `input` written first, then `output` read back (the
    /// plan's buffers by index).
    pub(crate) fn run(
        &mut self,
        input: Input<usize>,
        output: Output<usize>,
    ) -> Result<Vec<f32>, String> {
        let p = self.planned.as_ref().ok_or("not planned")?;
        let buffer = |i: usize| &p.buffers[i];
        let (write, read) = (input.write(buffer), output.read(buffer, &p.staging));
        let program = &self.gpu.program;
        program.run(&mut self.pieces, &p.recorded, &[write], |_| {}, Some(read))
    }
}

/// Where a plan's input goes and its output comes from: their buffers,
/// and the output's f32s read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Io {
    pub(crate) input: usize,
    pub(crate) output: usize,
    pub(crate) count: usize,
}

/// A network's part on the GPU behind a lock, planned for one input (its
/// `K`: a size) at a time: planned again when another comes, run one use
/// at a time.
pub(crate) struct SizedNet<K> {
    /// What it is, as its errors say it.
    what: &'static str,
    on: Mutex<Sized<K>>,
}

/// A network and what it is planned for now.
struct Sized<K> {
    net: Net,
    planned: Option<(K, Io)>,
}

impl<K: Copy + PartialEq> SizedNet<K> {
    /// `net` (its weights on the GPU), not planned yet; `what` names it in
    /// its errors.
    pub(crate) fn new(what: &'static str, net: Net) -> SizedNet<K> {
        SizedNet {
            what,
            on: Mutex::new(Sized { net, planned: None }),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, Sized<K>>, String> {
        (self.on.lock()).map_err(|_| format!("the {} failed before", self.what))
    }

    /// The GPU's name.
    pub(crate) fn name(&self) -> String {
        (self.lock().map(|s| s.net.gpu_name().to_owned())).unwrap_or_default()
    }

    /// The bytes it keeps on the GPU now.
    pub(crate) fn bytes(&self) -> u64 {
        self.lock().map(|s| s.net.bytes()).unwrap_or(0)
    }

    /// The bytes its weights take on the GPU, and its working buffers while
    /// it runs (the last plan's).
    pub(crate) fn sizes(&self) -> (u64, u64) {
        self.lock().map(|s| s.net.sizes()).unwrap_or((0, 0))
    }

    /// Lets the plan's buffers go until it runs again (the weights stay).
    pub(crate) fn release(&self) {
        if let Ok(mut s) = self.lock() {
            s.net.release();
        }
    }

    /// Whether its device was lost (or a use panicked).
    pub(crate) fn lost(&self) -> bool {
        self.lock().map_or(true, |s| s.net.lost())
    }

    /// `input` through the network planned for `key`: planned first where it
    /// is not (or was let go), `plan` making the plan and its [`Io`] with its
    /// constants packed into the tail it is given; its output read back.
    pub(crate) fn run(
        &self,
        key: K,
        plan: impl FnOnce(&mut Packer) -> (Plan, Io),
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let mut on = self.lock()?;
        let io = match on.planned {
            Some((k, io)) if k == key && on.net.is_planned() => io,
            _ => {
                on.planned = None;
                let mut tail = Packer::at(on.net.tail_origin());
                let (p, io) = plan(&mut tail);
                on.net.plan(&p, &tail.data, io.count)?;
                on.planned = Some((key, io));
                io
            }
        };
        let input = Input {
            buf: io.input,
            at: 0,
            values: input,
        };
        let output = Output {
            buf: io.output,
            first: 0,
            count: io.count,
        };
        on.net.run(input, output)
    }
}
