//! The Gaussians' depth sort on the GPU (`sort.wgsl`): (key, value) pairs
//! sorted by their keys' low [`KEY_BITS`] bits, stably, eight bits a pass.
//! The pairs start in [`Sorting::start`] and end in [`Sorting::sorted`].

use super::super::gpu::{
    buffer, buffer_binding as entry, compute, storage_entry as storage, uniform_entry as uniform,
};

/// How many of a key's low bits the sort goes by.
pub const KEY_BITS: u32 = 24;
/// The sort's passes, eight bits each.
const PASSES: usize = (KEY_BITS / 8) as usize;
/// The pairs a workgroup counts and moves (`sort.wgsl`'s `BLOCK`).
const BLOCK: u32 = 4096;
/// The bytes of a pair.
pub const PAIR_BYTES: u64 = 8;

/// The sort's pipelines and each pass's numbers.
pub struct Sorter {
    count: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: Vec<wgpu::Buffer>,
}

/// What a sort of up to `capacity` pairs works in: the pairs, where they
/// move to and back, each block's counts, and what each pass reads.
pub struct Sorting {
    capacity: u32,
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    _counts: wgpu::Buffer,
    binds: Vec<wgpu::BindGroup>,
}

impl Sorting {
    /// Where the pairs to sort are written.
    pub fn start(&self) -> &wgpu::Buffer {
        &self.a
    }

    /// Where they are once sorted.
    pub fn sorted(&self) -> &wgpu::Buffer {
        if PASSES % 2 == 1 {
            &self.b
        } else {
            &self.a
        }
    }
}

impl Sorter {
    /// Its pipelines made on `device`.
    pub fn new(device: &wgpu::Device) -> Sorter {
        let c = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom splat sort"),
            entries: &[
                uniform(0, c),
                storage(1, true, c),
                storage(2, false, c),
                storage(3, false, c),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom splat sort"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom splat sort"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sort.wgsl").into()),
        });
        let made = (&pipeline_layout, &module);
        let uniforms = (0..PASSES)
            .map(|_| {
                buffer(
                    device,
                    "jodeldiplom splat sort",
                    16,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect();
        Sorter {
            count: compute(device, made, "count"),
            scan: compute(device, made, "scan"),
            scatter: compute(device, made, "scatter"),
            layout,
            uniforms,
        }
    }

    /// What a sort of up to `capacity` pairs works in.
    pub fn sorting(&self, device: &wgpu::Device, capacity: u32) -> Sorting {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let pairs = u64::from(capacity) * PAIR_BYTES;
        let a = buffer(device, "jodeldiplom splat pairs", pairs, usage);
        let b = buffer(device, "jodeldiplom splat pairs", pairs, usage);
        let blocks = u64::from(capacity.div_ceil(BLOCK).max(1));
        let counts = buffer(
            device,
            "jodeldiplom splat sort counts",
            256 * 4 * blocks,
            wgpu::BufferUsages::STORAGE,
        );
        let binds = (0..PASSES)
            .map(|pass| {
                let (src, dst) = if pass % 2 == 0 { (&a, &b) } else { (&b, &a) };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("jodeldiplom splat sort"),
                    layout: &self.layout,
                    entries: &[
                        entry(0, &self.uniforms[pass]),
                        entry(1, src),
                        entry(2, dst),
                        entry(3, &counts),
                    ],
                })
            })
            .collect();
        Sorting {
            capacity,
            a,
            b,
            _counts: counts,
            binds,
        }
    }

    /// The first `count` pairs of `sorting` sorted (their numbers written
    /// by `queue`, the passes in `encoder`).
    pub fn sort(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        sorting: &Sorting,
        count: u32,
    ) {
        let count = count.min(sorting.capacity);
        let blocks = count.div_ceil(BLOCK).max(1);
        for (pass, uniforms) in self.uniforms.iter().enumerate() {
            let numbers = [count, 8 * pass as u32, blocks, 0];
            queue.write_buffer(uniforms, 0, bytemuck::cast_slice(&numbers));
        }
        let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("jodeldiplom splat sort"),
            timestamp_writes: None,
        });
        for bind in &sorting.binds {
            c.set_bind_group(0, bind, &[]);
            c.set_pipeline(&self.count);
            c.dispatch_workgroups(blocks, 1, 1);
            c.set_pipeline(&self.scan);
            c.dispatch_workgroups(1, 1, 1);
            c.set_pipeline(&self.scatter);
            c.dispatch_workgroups(blocks, 1, 1);
        }
    }
}
