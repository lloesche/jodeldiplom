//! The plates on iced's GPU: a widget's plates as one primitive
//! ([`Plates`]), every primitive of a frame gathered into one buffer of
//! instances as iced prepares them, each drawn by one instanced draw of
//! the one pipeline ([`Pipeline`], `plates.wgsl` over `shape.wgsl`), the
//! felt's and the clay's swatches bound with it.
//!
//! iced sets a primitive's viewport to its bounds and its scissor to them
//! within the window: the instances carry their primitive's viewport
//! (`frame`) to place themselves in it, and a widget hands its bounds over
//! already cut to what it may draw ([`super::primitive`]).

use std::sync::atomic::{AtomicU32, Ordering};

use iced::widget::shader::{self, Viewport};
use iced::{wgpu, Rectangle};

use super::Piece;

/// The swatches' side, in texels.
pub const SIDE: u32 = 1024;
/// The felt's swatch: [`SIDE`] square, a texel's height then its tone
/// (`assets/swatches.txt`).
static FELT: &[u8] = include_bytes!("../../../../assets/felt.rg8");
/// The clay's.
static CLAY: &[u8] = include_bytes!("../../../../assets/clay.rg8");

/// The shader: the shapes' maths, the material, then the pipeline's
/// entries.
pub fn source() -> String {
    format!(
        "{}\n{}\n{}",
        shape(),
        surface(),
        include_str!("plates.wgsl")
    )
}

/// The material, over the shapes' maths, reading the pipeline's
/// `felt_tex`, `clay_tex` and `tiled` (the stage's pieces read it too).
pub fn surface() -> &'static str {
    include_str!("surface.wgsl")
}

/// The shapes' maths alone (nothing bound): what the shader checks run.
pub fn shape() -> &'static str {
    include_str!("shape.wgsl")
}

/// One plate as the shader takes it, in the window's pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    rect: [f32; 4],
    frame: [f32; 4],
    shape: [f32; 4],
    fill: [f32; 4],
    thread: [f32; 4],
    glow: [f32; 4],
    shade: [f32; 4],
    fall: [f32; 4],
    hand: [f32; 4],
    extra: [f32; 4],
}

impl Instance {
    /// `piece` (in points, from `origin`) drawn in `frame` (pixels), at
    /// `scale` pixels a point, onto a frame that takes `linear` light.
    fn of(piece: &Piece, origin: iced::Point, frame: [f32; 4], scale: f32, linear: bool) -> Self {
        let px = |v: f32| v * scale;
        let b = piece.body;
        Instance {
            rect: [
                px(origin.x + b.x),
                px(origin.y + b.y),
                px(b.width),
                px(b.height),
            ],
            frame,
            shape: [
                px(piece.radius),
                f32::from(piece.kind as u8),
                piece.seed as f32,
                px(piece.height),
            ],
            fill: piece.fill.into_linear(),
            thread: piece.thread.into_linear(),
            glow: piece.glow.into_linear(),
            shade: piece.shade.into_linear(),
            fall: [px(piece.blur), px(piece.drop), scale, px(piece.margin())],
            hand: [
                px(piece.wobble),
                px(piece.roll),
                px(piece.dent),
                px(piece.inset),
            ],
            extra: [if linear { 1.0 } else { 0.0 }, piece.fuzz, piece.emit, 0.0],
        }
    }
}

/// A widget's plates, in points from the primitive's bounds' corner.
#[derive(Debug)]
pub struct Plates {
    pieces: Vec<Piece>,
    /// Where its instances lie in the frame's buffer: from, and how many
    /// (set as iced prepares it).
    at: [AtomicU32; 2],
}

impl Plates {
    /// `pieces` (in points from the primitive's bounds' corner), to draw.
    pub fn new(pieces: Vec<Piece>) -> Plates {
        Plates {
            pieces,
            at: [AtomicU32::new(0), AtomicU32::new(0)],
        }
    }
}

/// The pipeline, the swatches, and the frame's instances.
pub struct Pipeline {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    /// How many instances the buffer holds.
    room: usize,
    /// The frame's instances so far.
    frame: Vec<Instance>,
    /// The frame takes linear light (an sRGB or float format).
    linear: bool,
}

/// The bytes of an instance.
const STRIDE: usize = std::mem::size_of::<Instance>();

/// A buffer for `room` instances.
fn instances(device: &wgpu::Device, room: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jodeldiplom plates"),
        size: (room * STRIDE) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The felt's and the clay's swatches on the GPU and their sampler
/// (repeating, filtered): sent once for a pipeline (the menus' plates'),
/// once for the stage and its light ([`crate::gui::present::Painter`]).
#[derive(Clone, Debug)]
pub struct Swatches {
    /// The felt's.
    pub felt: wgpu::TextureView,
    /// The clay's.
    pub clay: wgpu::TextureView,
    /// Their sampler.
    pub tiled: wgpu::Sampler,
}

impl Swatches {
    /// Both swatches sent over by `queue`, and their sampler.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Swatches {
        Swatches {
            felt: swatch(device, queue, FELT),
            clay: swatch(device, queue, CLAY),
            tiled: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("jodeldiplom plates"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }
}
/// A swatch's texture, `side` square, empty.
fn swatch_texture(device: &wgpu::Device, side: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom plate swatch"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// A swatch on the GPU.
fn swatch(device: &wgpu::Device, queue: &wgpu::Queue, rg: &[u8]) -> wgpu::TextureView {
    let texture = swatch_texture(device, SIDE);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rg,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(SIDE * 2),
            rows_per_image: Some(SIDE),
        },
        wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Pipeline {
    /// The pipeline drawing onto frames of `format`, the swatches sent
    /// over.
    pub fn made(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom plates"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let Swatches { felt, clay, tiled } = Swatches::new(device, queue);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom plates"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&felt),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&clay),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&tiled),
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom plates"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom plates"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4,
            5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4
        ];
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("jodeldiplom plates"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &attributes,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: over,
                        alpha: over,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let room = 256;
        Pipeline {
            pipeline,
            bind,
            buffer: instances(device, room),
            room,
            frame: Vec::with_capacity(room),
            linear: crate::gui::stage::gpu::takes_linear(format),
        }
    }
}

/// A swatch's entry at `binding`.
fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl shader::Pipeline for Pipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Pipeline::made(device, queue, format)
    }

    /// The frame drawn: its instances are done with.
    fn trim(&mut self) {
        self.frame.clear();
    }
}

impl shader::Primitive for Plates {
    type Pipeline = Pipeline;

    /// Its instances after the frame's others, sent over (all of them,
    /// into a larger buffer, where the buffer is full).
    fn prepare(
        &self,
        pipeline: &mut Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let scale = viewport.scale_factor();
        let frame = [
            bounds.x * scale,
            bounds.y * scale,
            bounds.width * scale,
            bounds.height * scale,
        ];
        let from = pipeline.frame.len();
        let origin = bounds.position();
        pipeline.frame.extend(
            self.pieces
                .iter()
                .map(|p| Instance::of(p, origin, frame, scale, pipeline.linear)),
        );
        let to = pipeline.frame.len();
        self.at[0].store(from as u32, Ordering::Relaxed);
        self.at[1].store((to - from) as u32, Ordering::Relaxed);
        if to > pipeline.room {
            pipeline.room = to.next_power_of_two();
            pipeline.buffer = instances(device, pipeline.room);
            queue.write_buffer(&pipeline.buffer, 0, bytemuck::cast_slice(&pipeline.frame));
        } else if to > from {
            queue.write_buffer(
                &pipeline.buffer,
                (from * STRIDE) as u64,
                bytemuck::cast_slice(&pipeline.frame[from..to]),
            );
        }
    }

    fn draw(&self, pipeline: &Pipeline, pass: &mut wgpu::RenderPass<'_>) -> bool {
        let from = self.at[0].load(Ordering::Relaxed);
        let count = self.at[1].load(Ordering::Relaxed);
        if count > 0 {
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &pipeline.bind, &[]);
            pass.set_vertex_buffer(0, pipeline.buffer.slice(..));
            pass.draw(0..6, from..from + count);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The swatches are as large as the shader takes them, their height
    /// and tone both round the middle.
    #[test]
    fn the_swatches_are_whole_and_round_the_middle() {
        for rg in [FELT, CLAY] {
            assert_eq!(rg.len(), (SIDE * SIDE * 2) as usize);
            for c in 0..2 {
                let mean = rg
                    .iter()
                    .skip(c)
                    .step_by(2)
                    .map(|&v| f64::from(v))
                    .sum::<f64>()
                    / (rg.len() / 2) as f64;
                assert!((mean - 128.0).abs() < 4.0, "{mean}");
            }
        }
    }
}
