//! The Gaussians on the GPU ([`super`]): a scene's sent over a share a
//! frame ([`SplatScene`]), refused where the device could not hold them;
//! and the stage that draws them ([`SplatStage`]): by a frame's camera,
//! projected (`project.wgsl`), sorted by depth ([`super::sort`]) and laid
//! one under the other nearest first (`draw.wgsl`) into a texture of
//! their own, half floats, its colour premultiplied and its alpha what
//! they cover; and, beside it, the depth of the surface they show
//! ([`SplatStage::depth_view`]: metres ahead of the camera along its view,
//! 0 where nothing is), for what is placed in the scene to tell what is in
//! front of it from what is behind ([`super::view`]), and read at a few
//! points on the processor ([`super::depth`]). What a frame works in is
//! made as a scene's Gaussians come (sized for the largest yet), never on
//! the frame it is first drawn; all of it let go with
//! [`SplatStage::clear`]. Without Gaussians drawn, the stage's textures
//! are one clear texel each, so the scenes' shader always reads one.
//!
//! The depth: as each Gaussian lays its colour under what is there, it
//! lays its depth times its alpha under a sum of its own, so the sum
//! weighs each depth by how much of that Gaussian shows; the sum over what
//! is covered is the depth seen (`depth.wgsl`). Over a surface that hides
//! what is behind it, that is the surface's depth; at an edge, where the
//! colour is part the near and part the far, so is the depth. It is made
//! by the same blend as the colour, in the same pass, on every GPU.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::super::gpu::{
    buffer, buffer_binding as entry, compute, storage_entry as storage, texture_entry,
    uniform_entry as uniform,
};
use super::depth::{DepthProbe, Depths};
use super::sort::{Sorter, Sorting};
use super::view::SceneCamera;
use super::SplatCamera;
use crate::work::scenes::cloud::{Cloud, GpuSplat};

/// The texture's format.
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The depth's sum's format: blended as the colour is (its alpha what is
/// covered).
const SUMS: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The depth's format, metres.
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// The bytes of a Gaussian as sent over.
const SPLAT_BYTES: u64 = std::mem::size_of::<GpuSplat>() as u64;
/// The bytes of a projected Gaussian (`splats.wgsl`'s `Proj`).
const PROJ_BYTES: u64 = 32;
/// The most bytes of a scene's Gaussians sent over in a frame.
pub const SHARE: usize = 16 << 20;
/// What a frame works in grows by whole steps of this many Gaussians.
const GROW: u32 = 1 << 18;
/// The projection's Gaussians a workgroup (`project.wgsl`).
const PER_GROUP: u64 = 256;

/// Tells scenes' Gaussians apart on the GPU.
static SCENES: AtomicU64 = AtomicU64::new(0);

/// A scene's Gaussians on the GPU, sent over so far.
pub struct SplatScene {
    id: u64,
    cloud: Arc<Cloud>,
    buffer: wgpu::Buffer,
    sent: usize,
}

impl SplatScene {
    /// A buffer for `cloud`, nothing sent yet; none where the device could
    /// not hold or draw so many (noted in the trace).
    fn new(device: &wgpu::Device, cloud: Arc<Cloud>) -> Option<SplatScene> {
        let n = cloud.splats.len() as u64;
        let limits = device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let reach = u64::from(limits.max_compute_workgroups_per_dimension) * PER_GROUP;
        if n * SPLAT_BYTES > most || n > reach {
            crate::trace::note(format_args!(
                "scenes: {n} Gaussians are more than the GPU holds: drawn as the picture"
            ));
            return None;
        }
        let buffer = buffer(
            device,
            "jodeldiplom splats",
            n * SPLAT_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        Some(SplatScene {
            id: SCENES.fetch_add(1, Ordering::Relaxed),
            cloud,
            buffer,
            sent: 0,
        })
    }

    /// Whether it is `cloud`'s.
    pub fn is(&self, cloud: &Arc<Cloud>) -> bool {
        Arc::ptr_eq(&self.cloud, cloud)
    }

    /// Up to [`SHARE`] more bytes of it sent by `queue`.
    pub fn send(&mut self, queue: &wgpu::Queue) {
        let bytes: &[u8] = bytemuck::cast_slice(&self.cloud.splats);
        if self.sent < bytes.len() {
            let whole = SPLAT_BYTES as usize;
            let end = (self.sent + SHARE / whole * whole).min(bytes.len());
            queue.write_buffer(&self.buffer, self.sent as u64, &bytes[self.sent..end]);
            self.sent = end;
        }
    }

    /// What tells it from other scenes' Gaussians on the GPU.
    pub fn id(&self) -> u64 {
        self.id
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
/// their depth sort's, what the draw reads, what the projection read last
/// (for which scene).
struct Work {
    capacity: u32,
    proj: wgpu::Buffer,
    sorting: Sorting,
    draw: wgpu::BindGroup,
    project: Option<(u64, wgpu::BindGroup)>,
}

/// The textures the Gaussians are drawn into, or the clear ones: their
/// colour, their depth's sum and their depth (and what makes the depth
/// from the sum).
struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    _sums: wgpu::Texture,
    sums_view: wgpu::TextureView,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    resolve: wgpu::BindGroup,
    size: (u32, u32),
}

/// The stage that draws scenes' Gaussians: its pipelines, the camera's
/// numbers, what a frame works in, the textures (and the clear ones), which
/// texture is read (changes as it is made anew), what was drawn last, and
/// what reads the depth back.
pub struct SplatStage {
    project: wgpu::ComputePipeline,
    project_layout: wgpu::BindGroupLayout,
    sorter: Sorter,
    draw: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    resolve: wgpu::RenderPipeline,
    resolve_layout: wgpu::BindGroupLayout,
    view: wgpu::Buffer,
    work: Option<Work>,
    target: Option<Target>,
    clear: Target,
    generation: u64,
    drawn: Option<(u64, SplatCamera)>,
    probe: DepthProbe,
}

/// The types and the view the Gaussians' shaders share, then `source`.
fn with_types(source: &str) -> String {
    format!(
        "{}{}{source}",
        include_str!("splats.wgsl"),
        super::quality::wgsl()
    )
}

impl SplatStage {
    /// Its pipelines made on `device`, its clear texel sent by `queue`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> SplatStage {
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
        let (resolve, resolve_layout) = resolve_pipeline(device);
        let clear = target(device, &resolve_layout, (1, 1));
        for (texture, bytes) in [(&clear.texture, 8), (&clear.depth, 4)] {
            queue.write_texture(
                texture.as_image_copy(),
                &[0; 8][..bytes as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes),
                    rows_per_image: Some(1),
                },
                texture.size(),
            );
        }
        SplatStage {
            project,
            project_layout,
            sorter: Sorter::new(device),
            draw,
            draw_layout,
            resolve,
            resolve_layout,
            view: buffer(
                device,
                "jodeldiplom splats view",
                std::mem::size_of::<SplatCamera>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: None,
            target: None,
            clear,
            generation: 0,
            drawn: None,
            probe: DepthProbe::default(),
        }
    }

    /// The scene's Gaussians on the GPU for `cloud`: `held` where it is
    /// `cloud`'s, else made anew (what a frame works in grown for it); none
    /// where the device refuses them.
    pub fn hold(
        &mut self,
        device: &wgpu::Device,
        held: Option<SplatScene>,
        cloud: &Arc<Cloud>,
    ) -> Option<SplatScene> {
        if let Some(held) = held.filter(|h| h.is(cloud)) {
            return Some(held);
        }
        let scene = SplatScene::new(device, Arc::clone(cloud))?;
        let n = scene.count();
        if self.work.as_ref().is_none_or(|w| w.capacity < n) {
            self.work = Some(self.work(device, n.div_ceil(GROW).max(1) * GROW));
        }
        Some(scene)
    }

    /// What the scenes' shader reads: the texture last drawn into, or the
    /// clear texel.
    pub fn view(&self) -> &wgpu::TextureView {
        self.target.as_ref().map_or(&self.clear.view, |t| &t.view)
    }

    /// The depth of what [`SplatStage::view`] shows, metres ahead of the
    /// camera along its view (0 where nothing is), at its resolution
    /// (`R32Float`: read with `textureLoad`, it is not filtered); changes
    /// with it.
    pub fn depth_view(&self) -> &wgpu::TextureView {
        self.target
            .as_ref()
            .map_or(&self.clear.depth_view, |t| &t.depth_view)
    }

    /// The sums beside what [`SplatStage::view`] shows: the depth's, how
    /// much of a sliver ([`super::quality`]: where the camera measures
    /// them), what they cover; changes with it.
    pub fn sums_view(&self) -> &wgpu::TextureView {
        self.target
            .as_ref()
            .map_or(&self.clear.sums_view, |t| &t.sums_view)
    }

    /// What a frame works in grown to draw `scene` (held by another
    /// stage: [`SplatStage::hold`] grows it for its own).
    pub fn fit(&mut self, device: &wgpu::Device, scene: &SplatScene) {
        let n = scene.count();
        if self.work.as_ref().is_none_or(|w| w.capacity < n) {
            self.work = Some(self.work(device, n.div_ceil(GROW).max(1) * GROW));
        }
    }

    /// Changes whenever [`SplatStage::view`] does.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The depth read back at the window's points `at` by `camera` (the
    /// frame's, none: no scene shows, what was read let go), sent by
    /// `queue` once there is a buffer free; what came back since read
    /// ([`DepthProbe::ask`]).
    pub fn probe(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        camera: Option<&SceneCamera>,
        at: &[[f32; 2]],
    ) {
        let depth = &self.target.as_ref().unwrap_or(&self.clear).depth;
        self.probe.ask(gpu, depth, camera, at);
    }

    /// The depths read back last ([`SplatStage::probe`]).
    pub fn depths(&mut self) -> Option<&Depths> {
        self.probe.depths()
    }

    /// Everything a frame works in and the texture let go.
    pub fn clear(&mut self) {
        self.work = None;
        self.target = None;
        self.drawn = None;
        self.generation += 1;
    }

    /// The texture drawn into, for reading it back.
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.target.as_ref().map(|t| &t.texture)
    }

    /// The depth drawn, for reading it back.
    pub fn depth_texture(&self) -> Option<&wgpu::Texture> {
        self.target.as_ref().map(|t| &t.depth)
    }

    /// The sums drawn, for reading them back.
    pub fn sums_texture(&self) -> Option<&wgpu::Texture> {
        self.target.as_ref().map(|t| &t._sums)
    }

    /// Whether it holds what a frame works in.
    #[cfg(test)]
    pub fn works(&self) -> bool {
        self.work.is_some()
    }

    /// `scene` (all sent over) drawn by `camera` into the texture (made
    /// anew at the camera's size where it is another), in `encoder`; not
    /// again for the scene and camera drawn last.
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
            self.target = Some(target(device, &self.resolve_layout, size));
            self.generation += 1;
            self.drawn = None;
        }
        if self.drawn == Some((scene.id, *camera)) {
            return;
        }
        // What it works in was made as the scene was held.
        let work = self.work.as_mut().filter(|w| w.capacity >= n);
        let (Some(work), Some(target)) = (work, self.target.as_ref()) else {
            return;
        };
        self.drawn = Some((scene.id, *camera));
        let mut cam = *camera;
        cam.size = [size.0, size.1, n, 0];
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&cam));
        if n > 0 {
            if work.project.as_ref().is_none_or(|(id, _)| *id != scene.id) {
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
                work.project = Some((scene.id, bind));
            }
            if let Some((_, bind)) = &work.project {
                let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("jodeldiplom splats project"),
                    timestamp_writes: None,
                });
                c.set_pipeline(&self.project);
                c.set_bind_group(0, bind, &[]);
                c.dispatch_workgroups(n.div_ceil(PER_GROUP as u32), 1, 1);
            }
            self.sorter.sort(queue, encoder, &work.sorting, n);
        }
        let mut pass = begin(encoder, &[&target.view, &target.sums_view]);
        if n > 0 {
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &work.draw, &[]);
            pass.draw(0..4, 0..n);
        }
        drop(pass);
        // The depth: the sum over what is covered.
        let mut pass = begin(encoder, &[&target.depth_view]);
        pass.set_pipeline(&self.resolve);
        pass.set_bind_group(0, &target.resolve, &[]);
        pass.draw(0..3, 0..1);
    }

    /// What a frame works in for up to `n` Gaussians.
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
            project: None,
        }
    }
}

/// A render pass into `views`, each cleared to nothing first.
fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    views: &[&wgpu::TextureView],
) -> wgpu::RenderPass<'e> {
    let attachments: Vec<_> = (views.iter())
        .map(|&view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("jodeldiplom splats"),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// The depth's pipeline (`depth.wgsl`): the depth's sum over what is
/// covered, into the depth; and the layout of what it reads.
fn resolve_pipeline(device: &wgpu::Device) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("jodeldiplom splats depth"),
        entries: &[texture_entry(0)],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("jodeldiplom splats depth"),
        source: wgpu::ShaderSource::Wgsl(include_str!("depth.wgsl").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("jodeldiplom splats depth"),
        bind_group_layouts: &[Some(&layout)],
        ..Default::default()
    });
    let pipeline = super::super::gpu::full_screen(
        device,
        (&pipeline_layout, &module),
        (DEPTH, "fs"),
        None,
        "jodeldiplom splats depth",
    );
    (pipeline, layout)
}

/// The draw's pipeline: a quad a Gaussian, each laid under what is there
/// (the texture's colour premultiplied, its alpha what is covered; the
/// depth's sum, the same way).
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
            targets: &[FORMAT, SUMS].map(|format| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: under,
                        alpha: under,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })
            }),
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The textures of `size` to draw the Gaussians into and read: their
/// colour, their depth's sum and their depth (made from the sum by what
/// `layout` lays out).
fn target(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, size: (u32, u32)) -> Target {
    let made = |format: wgpu::TextureFormat| {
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
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    };
    let (texture, view) = made(FORMAT);
    let (sums, sums_view) = made(SUMS);
    let (depth, depth_view) = made(DEPTH);
    let resolve = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("jodeldiplom splats depth"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&sums_view),
        }],
    });
    Target {
        texture,
        view,
        _sums: sums,
        sums_view,
        depth,
        depth_view,
        resolve,
        size,
    }
}
