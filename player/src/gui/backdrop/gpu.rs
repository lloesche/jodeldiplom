//! The backdrop on the GPU ([`super`]): the ground (the blurred cover, or
//! the plain gradient, small; the Shader tab's sharp picture; the framed
//! cover at the window's size) in a texture of its own, sent over when it
//! or the window changes, and stretched smoothly over a texture the
//! window's size (drawn texel for texel where it is that size already);
//! or the story's scene showing drawn into it instead
//! ([`super::scenes::gpu`]: its pictures' textures sent over ahead of their
//! cuts, their smaller levels made here), the ground laid over it as much as
//! the loading screen still shows ([`BackdropFrame::cover`],
//! [`super::loading`]); the theme's shader over it in the
//! same pass ([`super::theme_shader`]). Drawn in a submission of its own
//! before the window's, and kept for the window's pass to read
//! ([`BackdropPass::under`]) pixel for pixel. A frame like the last one is
//! not drawn again.

use super::{BackdropFrame, Ground, Source};

/// The most levels a picture's textures have (a 1024 picture's down to 4).
const LEVELS: u32 = 9;

/// The pass that draws a texture stretched over its whole target, filtered
/// (after [`super::look`]'s maths and [`SMOOTH`]): a texture's smaller
/// levels (`fs`: each the one above, four texels averaged), and the ground
/// scaled up to the window (`fs_smooth`: smoothly, so its few texels show no
/// edge).
const STRETCH: &str = r"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    return textureSampleLevel(src, soft, o.uv, 0.0);
}

@fragment
fn fs_smooth(o: Out) -> @location(0) vec4<f32> {
    return smooth_at(src, o.uv, 0u);
}
";

/// A texture read smoothly (after [`super::look`]'s [`super::look::bspline`],
/// with the sampler `soft`): `t` at `uv`, a cubic B-spline over its level
/// `at` (its last where it has fewer) in four bilinear reads, so a level
/// much enlarged shows no texel's edge.
pub(crate) const SMOOTH: &str = r"
fn smooth_at(t: texture_2d<f32>, uv: vec2<f32>, at: u32) -> vec4<f32> {
    let level = min(at, textureNumLevels(t) - 1u);
    let size = vec2<f32>(textureDimensions(t, level));
    let p = uv * size - vec2<f32>(0.5);
    let i = floor(p);
    let f = p - i;
    let bx = bspline(f.x);
    let by = bspline(f.y);
    let x = (vec2<f32>(i.x + 0.5) + bx.zw) / size.x;
    let y = (vec2<f32>(i.y + 0.5) + by.zw) / size.y;
    let lv = f32(level);
    let top = bx.x * textureSampleLevel(t, soft, vec2<f32>(x.x, y.x), lv)
        + bx.y * textureSampleLevel(t, soft, vec2<f32>(x.y, y.x), lv);
    let bottom = bx.x * textureSampleLevel(t, soft, vec2<f32>(x.x, y.y), lv)
        + bx.y * textureSampleLevel(t, soft, vec2<f32>(x.y, y.y), lv);
    return by.x * top + by.y * bottom;
}
";

/// How many levels a texture of `size` has.
pub(super) fn levels((w, h): (u32, u32)) -> u32 {
    (32 - w.max(h).max(1).leading_zeros()).min(LEVELS)
}

/// The pipelines that make a texture's smaller levels, one for each
/// texture format, and what the ground's smooth stretch is made of.
pub(super) struct Stretch {
    layout: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl Stretch {
    fn new(device: &wgpu::Device) -> Stretch {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom backdrop stretch"),
            entries: &[texture_entry(0), sampler_entry(1)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom backdrop stretch"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom backdrop stretch"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}{}{SMOOTH}{STRETCH}",
                    super::look::BSPLINE,
                    super::look::SCREEN
                )
                .into(),
            ),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("jodeldiplom backdrop stretch"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Stretch {
            layout,
            module,
            pipeline_layout,
            sampler,
            pipelines: Vec::new(),
        }
    }

    /// The pipeline making levels of `format`, made the first time.
    fn pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) -> usize {
        if let Some(i) = self.pipelines.iter().position(|(f, _)| *f == format) {
            return i;
        }
        let pipeline = self.stretching(device, (format, "fs"), None);
        self.pipelines.push((format, pipeline));
        self.pipelines.len() - 1
    }

    /// A pipeline stretching a texture over a target of `format` by the
    /// fragment entry `fs`, blending as `blend` says.
    fn stretching(
        &self,
        device: &wgpu::Device,
        target: (wgpu::TextureFormat, &str),
        blend: Option<wgpu::BlendState>,
    ) -> wgpu::RenderPipeline {
        full_screen(
            device,
            (&self.pipeline_layout, &self.module),
            target,
            blend,
            "jodeldiplom backdrop stretch",
        )
    }

    /// What it reads to stretch `view`.
    fn bind(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom backdrop stretch"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// `texture`'s levels below the first, each from the one above.
    fn levels(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
    ) {
        let k = self.pipeline(device, texture.format());
        let view = |level: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        for level in 1..texture.mip_level_count() {
            let (src, dst) = (view(level - 1), view(level));
            let bind = self.bind(device, &src);
            let mut pass = begin(encoder, &dst);
            pass.set_pipeline(&self.pipelines[k].1);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// A fragment texture's place in a layout.
pub(super) fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

/// A fragment sampler's place in a layout.
pub(super) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// A storage buffer's place in a layout for `stages`, read only or not.
pub(super) fn storage_entry(
    binding: u32,
    read_only: bool,
    stages: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A uniform buffer's place in a layout for `stages`.
pub(super) fn uniform_entry(
    binding: u32,
    stages: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A whole buffer at `binding` of a bind group.
pub(super) fn buffer_binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// A buffer of `size` bytes (at least 16) used as `usage`.
pub(super) fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

/// The compute pipeline of `module`'s entry `entry` by `layout`.
pub(super) fn compute(
    device: &wgpu::Device,
    (layout, module): (&wgpu::PipelineLayout, &wgpu::ShaderModule),
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// A pipeline of one triangle over its target (`vs` and the fragment entry
/// `fs` of `module`), into `format`, blending as `blend` says.
pub(super) fn full_screen(
    device: &wgpu::Device,
    (layout, module): (&wgpu::PipelineLayout, &wgpu::ShaderModule),
    (format, fs): (wgpu::TextureFormat, &str),
    blend: Option<wgpu::BlendState>,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// A render pass into `view`, drawn whole (what was there not kept).
fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("jodeldiplom backdrop"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Texels for a texture: their format, the bytes a texel, the size, the
/// texels row by row.
pub(super) struct Upload<'a> {
    pub(super) format: wgpu::TextureFormat,
    pub(super) texel: u32,
    pub(super) size: (u32, u32),
    pub(super) bytes: &'a [u8],
}

/// A texture of `texels`, with `levels` levels (made by `stretch` in
/// `encoder` below the first).
pub(super) fn texture(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    (encoder, stretch): (&mut wgpu::CommandEncoder, &mut Stretch),
    texels: &Upload,
    levels: u32,
) -> wgpu::Texture {
    let (w, h) = (texels.size.0.max(1), texels.size.1.max(1));
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    if levels > 1 {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom backdrop"),
        size,
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: texels.format,
        usage,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        texels.bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * texels.texel),
            rows_per_image: Some(h),
        },
        size,
    );
    if levels > 1 {
        stretch.levels(device, encoder, &texture);
    }
    texture
}

/// The framed waiting-cover pass: renders the blurred shaded backdrop, soft
/// drop shadow, and sharp rounded-corner cover in a single GPU pass from the
/// mipmapped raw cover texture.
const FRAMED_WGSL: &str = r"
struct FramedUniform {
    rect: vec4<f32>,
    box_xy: vec4<f32>,
    style: vec4<f32>,
    bg_crop: vec4<f32>,
    params: vec4<f32>,
    blur_step: vec4<f32>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;
@group(0) @binding(2) var<uniform> u: FramedUniform;

fn rounded_box(p: vec2<f32>, half: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(radius);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

@fragment
fn fs_framed(o: Out) -> @location(0) vec4<f32> {
    let crop_min = u.bg_crop.xy;
    let crop_max = u.bg_crop.zw;
    let bg_uv = mix(crop_min, crop_max, o.uv);
    let step = u.blur_step.xy;
    let lv = u.params.y;
    let c0 = clamp(bg_uv + vec2<f32>(-step.x, -step.y), crop_min, crop_max);
    let c1 = clamp(bg_uv + vec2<f32>(    0.0, -step.y), crop_min, crop_max);
    let c2 = clamp(bg_uv + vec2<f32>( step.x, -step.y), crop_min, crop_max);
    let c3 = clamp(bg_uv + vec2<f32>(-step.x,     0.0), crop_min, crop_max);
    let c4 = clamp(bg_uv,                               crop_min, crop_max);
    let c5 = clamp(bg_uv + vec2<f32>( step.x,     0.0), crop_min, crop_max);
    let c6 = clamp(bg_uv + vec2<f32>(-step.x,  step.y), crop_min, crop_max);
    let c7 = clamp(bg_uv + vec2<f32>(    0.0,  step.y), crop_min, crop_max);
    let c8 = clamp(bg_uv + vec2<f32>( step.x,  step.y), crop_min, crop_max);
    let bg = (textureSampleLevel(src, soft, c0, lv)
        + 2.0 * textureSampleLevel(src, soft, c1, lv)
        + textureSampleLevel(src, soft, c2, lv)
        + 2.0 * textureSampleLevel(src, soft, c3, lv)
        + 4.0 * textureSampleLevel(src, soft, c4, lv)
        + 2.0 * textureSampleLevel(src, soft, c5, lv)
        + textureSampleLevel(src, soft, c6, lv)
        + 2.0 * textureSampleLevel(src, soft, c7, lv)
        + textureSampleLevel(src, soft, c8, lv)) * (1.0 / 16.0);

    let pos = o.pos.xy;
    let p = pos - u.box_xy.xy;
    let half = u.box_xy.zw;
    let radius = u.style.x;
    let shadow_d = rounded_box(p - vec2<f32>(0.0, u.style.w), half, radius);
    let shadow = 1.0 - clamp(shadow_d / u.style.z, 0.0, 1.0);
    let shade = u.style.y * shadow * shadow;
    let sh_factor = select(1.0 - shade, pow(max(1.0 - shade, 1e-6), 2.2), u.params.w > 0.5);
    let lit = bg.rgb * (u.params.x * sh_factor);

    let over = clamp(0.5 - rounded_box(p, half, radius), 0.0, 1.0);
    let cover_uv = clamp((pos - u.rect.xy) / u.rect.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let cover = textureSampleLevel(src, soft, cover_uv, u.params.z).rgb;
    return vec4<f32>(mix(lit, cover, over), 1.0);
}
";

/// Uniforms for [`FRAMED_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FramedUniform {
    rect: [f32; 4],
    box_xy: [f32; 4],
    style: [f32; 4],
    bg_crop: [f32; 4],
    params: [f32; 4],
    blur_step: [f32; 4],
}

impl FramedUniform {
    fn of(cover: (u32, u32), levels: u32, target: (u32, u32), linear: bool) -> FramedUniform {
        let layout = super::ground::framed_layout(cover, target);
        let (w, h) = (target.0.max(1) as f32, target.1.max(1) as f32);
        let (iw, ih) = (cover.0.max(1) as f32, cover.1.max(1) as f32);
        let max_lv = levels.saturating_sub(1) as f32;
        let u_scale = (layout.bg_crop[2] - layout.bg_crop[0]).max(1e-4);
        let v_scale = (layout.bg_crop[3] - layout.bg_crop[1]).max(1e-4);
        let crop_long = (iw * u_scale).max(ih * v_scale);
        let blur_level = (crop_long / 16.0).max(1.0).log2().clamp(0.0, max_lv);
        let ratio = (iw / layout.size[0]).max(ih / layout.size[1]);
        let cover_lod = if ratio > 1.0 {
            ratio.log2().clamp(0.0, max_lv)
        } else {
            0.0
        };
        let bg_shade = if linear {
            (1.0 - super::ground::SHADE).powf(2.2)
        } else {
            1.0 - super::ground::SHADE
        };
        let win_long = w.max(h);
        let du = 0.045 * (win_long / w) * u_scale;
        let dv = 0.045 * (win_long / h) * v_scale;
        FramedUniform {
            rect: [
                layout.origin[0],
                layout.origin[1],
                layout.size[0],
                layout.size[1],
            ],
            box_xy: [
                layout.centre[0],
                layout.centre[1],
                layout.half[0],
                layout.half[1],
            ],
            style: [
                layout.radius,
                layout.shadow[0],
                layout.shadow[1],
                layout.shadow[2],
            ],
            bg_crop: layout.bg_crop,
            params: [
                bg_shade,
                blur_level,
                cover_lod,
                if linear { 1.0 } else { 0.0 },
            ],
            blur_step: [du, dv, 0.0, 0.0],
        }
    }
}

/// GPU pipeline and uniform buffer for rendering [`Source::Framed`] covers.
struct FramedPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniforms: wgpu::Buffer,
}

impl FramedPass {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> FramedPass {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom backdrop framed"),
            entries: &[
                texture_entry(0),
                sampler_entry(1),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom backdrop framed"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom backdrop framed"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{FRAMED_WGSL}", super::look::SCREEN).into(),
            ),
        });
        let pipeline = full_screen(
            device,
            (&pipeline_layout, &module),
            (format, "fs_framed"),
            None,
            "jodeldiplom backdrop framed",
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("jodeldiplom backdrop framed"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let uniforms = buffer(
            device,
            "jodeldiplom backdrop framed uniforms",
            std::mem::size_of::<FramedUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        FramedPass {
            layout,
            pipeline,
            sampler,
            uniforms,
        }
    }

    fn bind(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom backdrop framed"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                buffer_binding(2, &self.uniforms),
            ],
        })
    }
}

/// The ground on the GPU: which it is, its texture and what reads it.
struct GroundTexture {
    of: (Source, (u32, u32)),
    /// Its texels.
    size: (u32, u32),
    /// Mip levels in the uploaded texture.
    levels: u32,
    _texture: wgpu::Texture,
    bind: wgpu::BindGroup,
    framed_bind: Option<wgpu::BindGroup>,
}

impl GroundTexture {
    fn matches(&self, ground: &Ground) -> bool {
        match (self.of.0, ground.of.0) {
            // Raw cover texture for Framed is window-independent: reuse across resizes.
            (Source::Framed(a), Source::Framed(b)) => a == b,
            _ => self.of == ground.of,
        }
    }
}

/// The texture the backdrop is drawn into, and its view.
struct Target {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

/// The story's scene a frame asked for (its story's id, its place in it),
/// and whether it was drawn from its Gaussians: what tells the loading
/// screen the scene is ready ([`super::loading`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneDrawn {
    /// Its story's id.
    pub story: u64,
    /// Its place in it.
    pub index: usize,
    /// Whether it was drawn from its Gaussians (all of them on the GPU).
    pub from_gaussians: bool,
}

/// How much of the ground a blend constant lays over the scene.
const VEIL: wgpu::BlendComponent = wgpu::BlendComponent {
    src_factor: wgpu::BlendFactor::Constant,
    dst_factor: wgpu::BlendFactor::OneMinusConstant,
    operation: wgpu::BlendOperation::Add,
};

/// What was drawn last (with the target's size: [`BackdropPass::drawn`]).
#[derive(Clone, Debug, PartialEq)]
enum Drawn {
    /// The story's scene, the ground laid over it as much as the loading
    /// screen still shows (0 to under 1), and which ground that is.
    Scene(Box<super::scenes::gpu::Drawn>, f32, (Source, (u32, u32))),
    /// The ground (which it is).
    Ground((Source, (u32, u32))),
}

/// The backdrop's passes, the ground and the scenes on the GPU and the
/// texture it is drawn into.
pub struct BackdropPass {
    stretch: Stretch,
    /// The ground stretched smoothly over the target, and laid over the
    /// scene as much as the blend constant says.
    smooth: wgpu::RenderPipeline,
    veil: wgpu::RenderPipeline,
    /// Renders [`Source::Framed`] waiting covers on the GPU.
    framed: FramedPass,
    ground: Option<GroundTexture>,
    /// The story's scenes.
    scenes: super::scenes::gpu::ScenePass,
    /// The themes' shaders over them.
    themes: super::theme_shader::ThemePass,
    target: Option<Target>,
    /// What the window reads while there is none: one black texel.
    _empty: wgpu::Texture,
    empty_view: wgpu::TextureView,
    /// The target's format (and the ground's).
    format: wgpu::TextureFormat,
    /// Changes whenever what [`BackdropPass::under`] gives does.
    generation: u64,
    /// What was drawn last, the theme's shader over it, and the target's
    /// size then.
    drawn: Option<(Drawn, Option<super::theme_shader::ThemeFrame>, (u32, u32))>,
    /// The story's scene the last frame asked for, and whether drawn from
    /// its Gaussians.
    scene_drawn: Option<SceneDrawn>,
}

impl BackdropPass {
    /// For a window whose pass reads its textures as linear light
    /// (`linear`: through sRGB views) or as they are.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, linear: bool) -> BackdropPass {
        // The ground's and the target's: what the window reads as it reads
        // the pixmap.
        let format = if linear {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let mut stretch = Stretch::new(device);
        let smooth = stretch.stretching(device, (format, "fs_smooth"), None);
        let veil = wgpu::BlendState {
            color: VEIL,
            alpha: VEIL,
        };
        let veil = stretch.stretching(device, (format, "fs_smooth"), Some(veil));
        let framed = FramedPass::new(device, format);
        let mut encoder = device.create_command_encoder(&Default::default());
        let black = Upload {
            format,
            texel: 4,
            size: (1, 1),
            bytes: &[0, 0, 0, 255],
        };
        let empty = texture((device, queue), (&mut encoder, &mut stretch), &black, 1);
        queue.submit([encoder.finish()]);
        let empty_view = empty.create_view(&wgpu::TextureViewDescriptor::default());
        BackdropPass {
            stretch,
            smooth,
            veil,
            framed,
            ground: None,
            scenes: super::scenes::gpu::ScenePass::new((device, queue), format, linear),
            themes: super::theme_shader::ThemePass::new(device, format, linear),
            target: None,
            _empty: empty,
            empty_view,
            format,
            generation: 0,
            drawn: None,
            scene_drawn: None,
        }
    }

    /// What the window's pass reads: the backdrop as last drawn, or one
    /// black texel where there is none.
    pub fn under(&self) -> &wgpu::TextureView {
        self.target.as_ref().map_or(&self.empty_view, |t| &t.view)
    }

    /// Changes whenever [`BackdropPass::under`] does.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether there is a backdrop to read ([`BackdropPass::under`]).
    pub fn shows(&self) -> bool {
        self.target.is_some()
    }

    /// Whether the frame drawn last was a story scene drawn from its
    /// Gaussians (else as its picture alone, or no scene).
    pub fn scene_from_gaussians(&self) -> bool {
        matches!(&self.drawn, Some((Drawn::Scene(s, _, _), _, _)) if s.is_from_gaussians())
    }

    /// The story's scene the last frame asked for, and whether it was
    /// drawn from its Gaussians (none: none asked for).
    pub fn scene_drawn(&self) -> Option<SceneDrawn> {
        self.scene_drawn
    }

    /// The depth of the story's scene the frame drawn last shows from its
    /// Gaussians, at their texture's resolution
    /// ([`super::splats::gpu::SplatStage::depth_view`]; to the window by
    /// the frame's [`super::splats::view::SceneCamera`]); none where it
    /// shows none.
    pub fn scene_depth(&self) -> Option<&wgpu::TextureView> {
        (self.scene_from_gaussians()).then(|| self.scenes.stage().depth_view())
    }

    /// The scene's depth read back at the window's points `at` by the
    /// frame's `camera`, where the frame drawn last shows the scene from
    /// its Gaussians (else what was read is let go): a frame or more late
    /// ([`BackdropPass::depths`]).
    pub fn probe(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        camera: Option<&super::splats::view::SceneCamera>,
        at: &[[f32; 2]],
    ) {
        let camera = camera.filter(|_| self.scene_from_gaussians());
        self.scenes.stage_mut().probe(gpu, camera, at);
    }

    /// What the Story tab's viewer `ask`s of a scene's Gaussians measured
    /// on the GPU, waiting for it, where they are all sent over (none: not
    /// yet): [`super::splats::quality`].
    pub fn measure(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        ask: &super::splats::quality::Ask,
    ) -> Option<super::splats::quality::Answer> {
        self.scenes.measure(gpu, ask)
    }

    /// The scene's depths read back last ([`BackdropPass::probe`]).
    pub fn depths(&mut self) -> Option<&super::splats::depth::Depths> {
        self.scenes.stage_mut().depths()
    }

    /// The stage that draws the Gaussians, for the tests to read it back.
    #[cfg(test)]
    pub(crate) fn splats(&self) -> &super::splats::gpu::SplatStage {
        self.scenes.stage()
    }

    /// The next frame's backdrop (`frame`; none: none, everything dropped)
    /// for a window of `size`: the ground and its scene's textures new to
    /// it sent over, the scenes gone dropped, and drawn (unless it is the
    /// frame drawn last): the scene where it is drawn and the loading
    /// screen does not cover it whole, the ground laid over it as much as
    /// that shows; else the ground.
    pub fn set(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        frame: Option<&BackdropFrame>,
        size: (u32, u32),
    ) {
        let Some(frame) = frame else {
            if self.target.is_some() {
                self.scenes.clear();
                self.ground = None;
                self.target = None;
                self.drawn = None;
                self.generation += 1;
            }
            self.scene_drawn = None;
            return;
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("jodeldiplom backdrop"),
        });
        let mut ground = match self.ground.take() {
            Some(g) if g.matches(&frame.ground) => g,
            _ => self.ground_texture((device, queue), &mut encoder, &frame.ground),
        };
        ground.of = frame.ground.of;
        let scene = self.scenes.set(
            (device, queue),
            (&mut encoder, &mut self.stretch),
            frame.scene.as_ref(),
        );
        let size = (size.0.max(1), size.1.max(1));
        let target = match self.target.take() {
            Some(t) if t.size == size => t,
            _ => {
                self.drawn = None;
                self.generation += 1;
                self.target(device, size)
            }
        };
        self.scene_drawn = (frame.scene.as_ref()).map(|s| SceneDrawn {
            story: s.story.id,
            index: s.drawn.0,
            from_gaussians: scene.as_ref().is_some_and(|d| d.is_from_gaussians()),
        });
        let cover = frame.cover.clamp(0.0, 1.0);
        let drawn = match scene {
            Some(scene) if cover < 1.0 => Drawn::Scene(Box::new(scene), cover, ground.of),
            _ => Drawn::Ground(ground.of),
        };
        let now = (drawn, frame.theme, size);
        if self.drawn.as_ref() != Some(&now) {
            let is_framed = matches!(now.0, Drawn::Ground((Source::Framed(_), _)));
            if is_framed {
                let uniform =
                    FramedUniform::of(ground.size, ground.levels, size, self.format.is_srgb());
                queue.write_buffer(&self.framed.uniforms, 0, bytemuck::bytes_of(&uniform));
            }
            // A ground made at the target's size is drawn texel for texel,
            // sharp; a small one stretched smoothly; a framed cover composited
            // by the GPU framed pass.
            let sharp = (!is_framed && ground.size == size)
                .then(|| self.stretch.pipeline(device, self.format));
            let theme = (now.1.as_ref()).map(|t| self.themes.set((device, queue), t, size));
            let mut pass = begin(&mut encoder, &target.view);
            match &now.0 {
                Drawn::Scene(scene, cover, _) => {
                    self.scenes.draw(&mut pass, scene);
                    if *cover > 0.0 {
                        let c = f64::from(*cover);
                        pass.set_pipeline(&self.veil);
                        pass.set_blend_constant(wgpu::Color {
                            r: c,
                            g: c,
                            b: c,
                            a: c,
                        });
                        pass.set_bind_group(0, &ground.bind, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
                Drawn::Ground(_) => {
                    if let (true, Some(bind)) = (is_framed, ground.framed_bind.as_ref()) {
                        pass.set_pipeline(&self.framed.pipeline);
                        pass.set_bind_group(0, bind, &[]);
                        pass.draw(0..3, 0..1);
                    } else {
                        pass.set_pipeline(
                            sharp.map_or(&self.smooth, |k| &self.stretch.pipelines[k].1),
                        );
                        pass.set_bind_group(0, &ground.bind, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
            }
            if let Some(k) = theme {
                self.themes.draw(&mut pass, k);
            }
            drop(pass);
            self.drawn = Some(now);
        }
        self.ground = Some(ground);
        self.target = Some(target);
        queue.submit([encoder.finish()]);
    }

    /// `ground` sent over.
    fn ground_texture(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        encoder: &mut wgpu::CommandEncoder,
        ground: &Ground,
    ) -> GroundTexture {
        let bytes = crate::work::picture::rgba(&ground.image);
        let dims = ground.image.dimensions();
        let is_framed = matches!(ground.of.0, Source::Framed(_));
        let mip_levels = if is_framed { levels(dims) } else { 1 };
        let texels = Upload {
            format: self.format,
            texel: 4,
            size: dims,
            bytes: &bytes,
        };
        let texture = texture(
            (device, queue),
            (encoder, &mut self.stretch),
            &texels,
            mip_levels,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let framed_bind = is_framed.then(|| self.framed.bind(device, &view));
        GroundTexture {
            of: ground.of,
            size: dims,
            levels: mip_levels,
            bind: self.stretch.bind(device, &view),
            framed_bind,
            _texture: texture,
        }
    }

    /// A target of `size` for the backdrop, the window's pass reading it.
    fn target(&self, device: &wgpu::Device, size: (u32, u32)) -> Target {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("jodeldiplom backdrop"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Target {
            _texture: texture,
            view,
            size,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_s_textures_have_their_levels_down_to_a_few_texels() {
        assert_eq!(levels((1024, 1024)), 9);
        assert_eq!(levels((300, 200)), 9);
        assert_eq!(levels((1, 1)), 1);
        assert_eq!(levels((40, 3)), 6);
    }
}
