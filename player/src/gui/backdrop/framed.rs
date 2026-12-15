//! The framed waiting-cover pass ([`FramedPass`]): renders the blurred shaded
//! backdrop, soft drop shadow, and sharp rounded-corner cover in a single GPU
//! pass from the mipmapped raw cover texture.

use super::gpu::{
    buffer, buffer_binding, full_screen, sampler_entry, texture_entry, uniform_entry,
};

/// The framed waiting-cover fragment shader (prepended with `super::look::SCREEN`
/// and a compile-time `const LINEAR: f32`).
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
    let hi_lv = min(u32(ceil(max(lv, 0.0))), textureNumLevels(src) - 1u);
    let mip_size = max(vec2<f32>(textureDimensions(src, hi_lv)), vec2<f32>(1.0));
    let half_texel = vec2<f32>(0.5) / mip_size;
    let inset = select(vec2<f32>(0.0), half_texel, (crop_max - crop_min) > 2.0 * half_texel);
    let clamp_min = crop_min + inset;
    let clamp_max = crop_max - inset;
    let c0 = clamp(bg_uv + vec2<f32>(-step.x, -step.y), clamp_min, clamp_max);
    let c1 = clamp(bg_uv + vec2<f32>(    0.0, -step.y), clamp_min, clamp_max);
    let c2 = clamp(bg_uv + vec2<f32>( step.x, -step.y), clamp_min, clamp_max);
    let c3 = clamp(bg_uv + vec2<f32>(-step.x,     0.0), clamp_min, clamp_max);
    let c4 = clamp(bg_uv,                               clamp_min, clamp_max);
    let c5 = clamp(bg_uv + vec2<f32>( step.x,     0.0), clamp_min, clamp_max);
    let c6 = clamp(bg_uv + vec2<f32>(-step.x,  step.y), clamp_min, clamp_max);
    let c7 = clamp(bg_uv + vec2<f32>(    0.0,  step.y), clamp_min, clamp_max);
    let c8 = clamp(bg_uv + vec2<f32>( step.x,  step.y), clamp_min, clamp_max);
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
    let sh_factor = select(1.0 - shade, pow(max(1.0 - shade, 1e-6), 2.2), LINEAR > 0.5);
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
pub(super) struct FramedUniform {
    rect: [f32; 4],
    box_xy: [f32; 4],
    style: [f32; 4],
    bg_crop: [f32; 4],
    params: [f32; 4],
    blur_step: [f32; 4],
}

impl FramedUniform {
    pub(super) fn of(
        cover: (u32, u32),
        levels: u32,
        target: (u32, u32),
        linear: bool,
    ) -> FramedUniform {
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
            params: [bg_shade, blur_level, cover_lod, 0.0],
            blur_step: [du, dv, 0.0, 0.0],
        }
    }
}

/// GPU pipeline and uniform buffer for rendering [`super::Source::Framed`] covers.
pub(super) struct FramedPass {
    layout: wgpu::BindGroupLayout,
    pub(super) pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    pub(super) uniforms: wgpu::Buffer,
}

impl FramedPass {
    pub(super) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> FramedPass {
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
        let linear = if format.is_srgb() { "1.0" } else { "0.0" };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom backdrop framed"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}const LINEAR: f32 = {linear};\n{FRAMED_WGSL}",
                    super::look::SCREEN
                )
                .into(),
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

    pub(super) fn bind(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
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
