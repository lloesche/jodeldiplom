//! The Gaussians on the GPU ([`super`]): a scene's sent over once
//! ([`SplatScene`], a share a frame ahead of its cut, the rest at once
//! when it is drawn), and drawn by a frame's camera ([`SplatPass::render`]):
//! projected (`project.wgsl`), sorted by depth ([`super::sort`]) and laid
//! one under the other nearest first (`draw.wgsl`) into a texture of
//! their own, half floats, its colour premultiplied and its alpha what
//! they cover.

use std::sync::Arc;

use super::sort::{buffer, compute, entry, storage, uniform, Sorter, Sorting};
use super::SplatCamera;
use crate::work::scenes::cloud::{Cloud, GpuSplat};

/// The texture's format.
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The bytes of a Gaussian as sent over.
const SPLAT_BYTES: u64 = std::mem::size_of::<GpuSplat>() as u64;
/// The bytes of a projected Gaussian (`splats.wgsl`'s `Proj`).
const PROJ_BYTES: u64 = 32;
/// The most bytes of a scene sent over in a frame ahead of its cut.
pub const SHARE: usize = 16 << 20;

/// A scene's Gaussians on the GPU, sent over so far.
pub struct SplatScene {
    cloud: Arc<Cloud>,
    buffer: wgpu::Buffer,
    sent: usize,
}

impl SplatScene {
    /// A buffer for `cloud`, nothing sent yet.
    pub fn new(device: &wgpu::Device, cloud: Arc<Cloud>) -> SplatScene {
        let buffer = buffer(
            device,
            "jodeldiplom splats",
            cloud.splats.len() as u64 * SPLAT_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        SplatScene {
            cloud,
            buffer,
            sent: 0,
        }
    }

    /// Whether it is `cloud`'s.
    pub fn is(&self, cloud: &Arc<Cloud>) -> bool {
        Arc::ptr_eq(&self.cloud, cloud)
    }

    /// Up to `most` more bytes of it sent by `queue`; whether all are.
    pub fn send(&mut self, queue: &wgpu::Queue, most: usize) -> bool {
        let bytes: &[u8] = bytemuck::cast_slice(&self.cloud.splats);
        if self.sent < bytes.len() {
            let whole = SPLAT_BYTES as usize;
            let end = (self.sent + most.max(whole) / whole * whole).min(bytes.len());
            queue.write_buffer(&self.buffer, self.sent as u64, &bytes[self.sent..end]);
            self.sent = end;
        }
        self.ready()
    }

    /// Whether it is all sent over.
    pub fn ready(&self) -> bool {
        self.sent >= self.cloud.splats.len() * SPLAT_BYTES as usize
    }

    fn count(&self) -> u32 {
        self.cloud.splats.len() as u32
    }
}

/// What a frame works in for up to `capacity` Gaussians: each projected,
/// their depth sort's, what the draw reads.
struct Work {
    capacity: u32,
    proj: wgpu::Buffer,
    sorting: Sorting,
    draw: wgpu::BindGroup,
}

/// The texture the Gaussians are drawn into.
struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

/// The Gaussians' pipelines, what a frame works in and the texture.
pub struct SplatPass {
    project: wgpu::ComputePipeline,
    project_layout: wgpu::BindGroupLayout,
    sorter: Sorter,
    draw: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    view: wgpu::Buffer,
    work: Option<Work>,
    target: Option<Target>,
}

/// The types and the view the Gaussians' shaders share, then `source`.
fn with_types(source: &str) -> String {
    format!("{}{source}", include_str!("splats.wgsl"))
}

impl SplatPass {
    /// Its pipelines made on `device`.
    pub fn new(device: &wgpu::Device) -> SplatPass {
        let (c, v) = (wgpu::ShaderStages::COMPUTE, wgpu::ShaderStages::VERTEX);
        let project_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom splats project"),
            entries: &[
                uniform(0, c),
                storage(1, true, c),
                storage(2, false, c),
                storage(3, false, c),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom splats project"),
            source: wgpu::ShaderSource::Wgsl(with_types(include_str!("project.wgsl")).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom splats project"),
            bind_group_layouts: &[Some(&project_layout)],
            ..Default::default()
        });
        let project = compute(device, (&layout, &module), "project");
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom splats draw"),
            entries: &[uniform(0, v), storage(1, true, v), storage(2, true, v)],
        });
        let draw = draw_pipeline(device, &draw_layout);
        SplatPass {
            project,
            project_layout,
            sorter: Sorter::new(device),
            draw,
            draw_layout,
            view: buffer(
                device,
                "jodeldiplom splats view",
                std::mem::size_of::<SplatCamera>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: None,
            target: None,
        }
    }

    /// The texture last drawn into (none: none yet).
    pub fn target(&self) -> Option<&wgpu::TextureView> {
        self.target.as_ref().map(|t| &t.view)
    }

    /// The texture itself, for reading it back.
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.target.as_ref().map(|t| &t.texture)
    }

    /// `scene` (all sent over) drawn by `camera` into the texture (made
    /// anew at the camera's size where it is another), in `encoder`.
    pub fn render(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        encoder: &mut wgpu::CommandEncoder,
        scene: &SplatScene,
        camera: &SplatCamera,
    ) {
        let n = scene.count();
        let size = (camera.size[0].max(1), camera.size[1].max(1));
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            self.target = Some(target(device, size));
        }
        if self.work.as_ref().is_none_or(|w| w.capacity < n) {
            self.work = Some(self.work(device, n));
        }
        let (Some(work), Some(target)) = (&self.work, &self.target) else {
            return;
        };
        let mut cam = *camera;
        cam.size = [size.0, size.1, n, 0];
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&cam));
        if n > 0 {
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("jodeldiplom splats project"),
                layout: &self.project_layout,
                entries: &[
                    entry(0, &self.view),
                    entry(1, &scene.buffer),
                    entry(2, &work.proj),
                    entry(3, work.sorting.start()),
                ],
            });
            let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jodeldiplom splats project"),
                timestamp_writes: None,
            });
            c.set_pipeline(&self.project);
            c.set_bind_group(0, &bind, &[]);
            c.dispatch_workgroups(n.div_ceil(256), 1, 1);
            drop(c);
            self.sorter.sort(queue, encoder, &work.sorting, n);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("jodeldiplom splats"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if n > 0 {
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &work.draw, &[]);
            pass.draw(0..4, 0..n);
        }
    }

    /// What a frame works in for `n` Gaussians.
    fn work(&self, device: &wgpu::Device, n: u32) -> Work {
        let proj = buffer(
            device,
            "jodeldiplom splats projected",
            u64::from(n) * PROJ_BYTES,
            wgpu::BufferUsages::STORAGE,
        );
        let sorting = self.sorter.sorting(device, n);
        let draw = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom splats draw"),
            layout: &self.draw_layout,
            entries: &[
                entry(0, &self.view),
                entry(1, &proj),
                entry(2, sorting.sorted()),
            ],
        });
        Work {
            capacity: n,
            proj,
            sorting,
            draw,
        }
    }
}

/// The draw's pipeline: a quad a Gaussian, each laid under what is there
/// (the texture's colour premultiplied, its alpha what is covered).
fn draw_pipeline(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("jodeldiplom splats draw"),
        source: wgpu::ShaderSource::Wgsl(with_types(include_str!("draw.wgsl")).into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("jodeldiplom splats draw"),
        bind_group_layouts: &[Some(layout)],
        ..Default::default()
    });
    let under = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("jodeldiplom splats draw"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: FORMAT,
                blend: Some(wgpu::BlendState {
                    color: under,
                    alpha: under,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// A texture of `size` to draw the Gaussians into and read.
fn target(device: &wgpu::Device, size: (u32, u32)) -> Target {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom splats"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Target {
        texture,
        view,
        size,
    }
}
