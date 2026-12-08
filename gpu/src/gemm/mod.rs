//! The matrix multiply the picture models and the vision network share:
//! `gemm.wgsl` on f32 multiply-adds, and where the GPU has cooperative
//! matrices in f16 with f32 sums (tensor cores), `gemm_coop.wgsl` on them
//! (`coop.wgsl` and its tiles' layer, `coop16.wgsl` or `coop8.wgsl`), its
//! inputs rounded to f16. Both read and write through the program's own
//! tail (its buffers, its numbers, what becomes of the products: the
//! picture models' `image/tail.wgsl`, the vision network's
//! `vision/tail.wgsl`), so a program's source is its own kernels and tail,
//! then [`kernels`].
//!
//! The tiles are chosen once a device, from what the adapter offers
//! ([`Tiles`]): cooperative matrices of 16 × 16 × 16 (Vulkan on NVIDIA,
//! for one), else of 8 × 8 × 8 (Metal on Apple's GPUs), else none (the f32
//! multiply only). A program on them is made on a device [`open`] asks
//! them of.

#[cfg(test)]
pub(crate) mod tests;

/// The features the tensor-core kernels need.
pub(crate) const COOP: wgpu::Features =
    wgpu::Features::SHADER_F16.union(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

/// The cooperative matrices the tensor-core kernels are made of
/// (`coop.wgsl`): their tiles of 16 × 16 as one of 16 × 16 × 16 each, or
/// as four of 8 × 8 × 8 (all Metal offers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tiles {
    Sixteen,
    Eight,
}

impl Tiles {
    /// The side of its cooperative matrices.
    fn side(self) -> u32 {
        match self {
            Tiles::Sixteen => 16,
            Tiles::Eight => 8,
        }
    }

    /// The workgroup memory its kernels take at most (on 16 × 16 the
    /// picture models' attention's 46.5 KB, on 8 × 8 the multiply's 29 KB:
    /// `coop.wgsl`; the 8 × 8 attention takes 23 KB; each program's test
    /// sums its kernels' against it).
    pub(crate) fn memory(self) -> u32 {
        match self {
            Tiles::Sixteen => 47 * 1024,
            Tiles::Eight => 29 * 1024,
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
    pub(crate) fn kernel(self, source: &str) -> String {
        match self {
            Tiles::Sixteen => source.replace("cm_mma(", "coopMultiplyAdd("),
            Tiles::Eight => source.to_owned(),
        }
    }
}

/// The tiles the tensor-core kernels take on `adapter`, where it has what
/// they need: f16, cooperative matrices of 16 × 16 × 16 (else of 8 × 8 ×
/// 8) in f16 with f32 sums, subgroups of 32 (eight to a workgroup of 256)
/// and the workgroup memory the kernels take on those tiles
/// ([`Tiles::memory`]). Through Metal wgpu offers the same 8 × 8 matrices
/// on Apple's GPUs (family Apple7) and on the Intel and AMD GPUs of older
/// Macs (Mac2); only Apple's subgroups are known to be 32 wide
/// ([`crate::device::subgroups_of_32`]), and a simdgroup matrix is one of
/// them.
fn tiles(adapter: &wgpu::Adapter) -> Option<Tiles> {
    if !adapter.features().contains(COOP) || !crate::device::subgroups_of_32(&adapter.get_info()) {
        return None;
    }
    let memory = adapter.limits().max_compute_workgroup_storage_size;
    let properties = adapter.cooperative_matrix_properties();
    [Tiles::Sixteen, Tiles::Eight].into_iter().find(|t| {
        let n = t.side();
        memory >= t.memory()
            && properties.iter().any(|p| {
                (p.m_size, p.n_size, p.k_size) == (n, n, n)
                    && p.ab_type == wgpu::CooperativeScalarType::F16
                    && p.cr_type == wgpu::CooperativeScalarType::F32
            })
    })
}

/// The tiles the tensor-core kernels take on the process's GPU
/// ([`crate::chosen`]), where it has them: what a device [`open`] makes
/// there is given.
pub(crate) fn chosen_tiles() -> Option<Tiles> {
    crate::chosen().adapter.as_ref().ok().and_then(tiles)
}

/// A device of its own ([`crate::device::open_with`], labelled `label`)
/// with the cooperative matrices and f16 where the adapter has tiles for
/// them, and what `make` sets up on it, given those tiles; with the GPU's
/// name.
pub(crate) fn open<T>(
    label: &'static str,
    make: impl FnOnce(wgpu::Device, wgpu::Queue, &wgpu::Limits, Option<Tiles>) -> Result<T, String>,
) -> Result<(T, String), String> {
    crate::device::open_with(
        label,
        |adapter| {
            let coop = tiles(adapter);
            if coop.is_none() {
                return (
                    wgpu::Features::empty(),
                    wgpu::ExperimentalFeatures::disabled(),
                    None,
                );
            }
            // SAFETY: wgpu's cooperative matrices are experimental: its
            // checks of what a kernel does with them may be incomplete, so a
            // wrong kernel could misbehave on the device instead of failing
            // validation. That risk is accepted for the tensor-core kernels
            // (the multiply here, the picture models' attention), and only
            // on adapters that pass `tiles` (the matrices' shape and types,
            // the subgroup size and workgroup memory they are written for);
            // the tests hold them to the f32 kernels on such a GPU.
            (COOP, unsafe { wgpu::ExperimentalFeatures::enabled() }, coop)
        },
        make,
    )
}

/// What a program's source starts with for `coop`'s tiles: f16 and the
/// cooperative matrices enabled where there are tiles, else nothing.
pub(crate) fn enables(coop: Option<Tiles>) -> &'static str {
    match coop {
        Some(_) => "enable f16;\nenable wgpu_cooperative_matrix;\n",
        None => "",
    }
}

/// Where `gemm_coop.wgsl`'s part made twice starts: once as `gemm_coop`
/// (`CM_HELD` false), once as `gemm_coop_rows` (`CM_HELD` true).
const TWICE: &str = "// What follows is made twice";

/// The multiply's kernels for `coop`'s tiles: the f32 one (`gemm`), and
/// on tiles the tensor-core one (`gemm_coop`) with what it is made of
/// (`coop.wgsl` and the tiles' layer: the picture models' attention on
/// them shares those), and where `rows` the one holding its rows of A
/// (`gemm_coop_rows`). A program puts them after its tail, its source
/// started with [`enables`].
pub(crate) fn kernels(coop: Option<Tiles>, rows: bool) -> Vec<String> {
    let mut parts = vec![include_str!("gemm.wgsl").to_owned()];
    if let Some(tiles) = coop {
        parts.push(include_str!("coop.wgsl").to_owned());
        parts.push(tiles.layer().to_owned());
        let coop = tiles.kernel(include_str!("gemm_coop.wgsl"));
        let (shared, twice) = coop.split_at(
            coop.find(TWICE)
                .expect("gemm_coop.wgsl is made of two parts"),
        );
        parts.push(shared.to_owned());
        parts.push(twice.replace("CM_HELD", "false"));
        if rows {
            parts.push(
                (twice.replace("CM_HELD", "true")).replace("fn gemm_coop(", "fn gemm_coop_rows("),
            );
        }
    }
    parts
}
