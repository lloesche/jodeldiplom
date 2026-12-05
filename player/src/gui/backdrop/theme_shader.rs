//! A theme's own shader over Karaoke mode's backdrop
//! ([`crate::theme::Theme::shader`]: Classic's spotlights,
//! [`super::spotlights`]): drawn into the backdrop's texture in the same
//! pass as the ground or the story's scene, over it, before the song's
//! look reads it (so the look restyles it too), at the backdrop's share of
//! the window. It is one full triangle (the backdrop is a whole picture,
//! not the stage's screen passes, which draw only strips), its own
//! pipeline made the first time its theme draws, and nothing at all in a
//! theme without one.
//!
//! A shader is its WGSL ([`Shader::wgsl`]: `theme_shade`, its helpers
//! named after it) and the same maths on the processor ([`Shader::shade`]),
//! held to each other on the GPU at its samples
//! (`crate::gui::shader_check`). It is given the pixel, the target's size,
//! the song's time and the music ([`crate::gui::fx::Music`], as the
//! effects have it), and gives premultiplied colour and cover in the
//! stage's colours (an sRGB target takes them through `out_rgb`, as the
//! stage's shapes do): light alone is cover 0, added to what is there.
//! What of it is a thing, not light (snow, petals, leaves, the sun's disc),
//! it leaves to felt and clay on the stage ([`Shader::felt`]).

use crate::gui::fx::music::{self, Music};

/// A theme's shader over the backdrop.
#[derive(Debug)]
pub struct Shader {
    /// Its name (its pipeline's label; what `frame_cost` calls it).
    pub name: &'static str,
    /// Its WGSL: `fn theme_shade(px: vec2<f32>, size: vec2<f32>, time:
    /// f32, m: Music) -> vec4<f32>` and its helpers (given `Music` and the
    /// looks' helpers, [`jodel_looks::math::wgsl`]: `lk_vnoise` among
    /// them).
    pub wgsl: fn() -> String,
    /// Its maths on the processor: pixel `px` of a target `size`, at
    /// `time` seconds, with the music.
    pub shade: Shade,
    /// The pixels, sizes, times and music it is held to its WGSL at.
    pub samples: fn() -> Vec<Sample>,
    /// How near the GPU's must be (absolute, relative).
    pub near: (f32, f32),
    /// What of it is a thing rather than light, made in felt and clay on
    /// the stage, behind everything of it but over the backdrop (snow,
    /// petals, leaves, the sun's disc): into a kit, over a frame `size`
    /// pixels at `time` seconds (the song's); none where it is all light.
    pub felt: Option<Felt>,
}

/// What a shader leaves to felt and clay ([`Shader::felt`]): its things
/// made into a kit, over a frame of a size (pixels) at a time (seconds).
pub type Felt = fn(&mut crate::gui::fx::crafts::Kit<'_>, (f32, f32), f32);

/// A shader's maths on the processor ([`Shader::shade`]): pixel `px` of a
/// target `size`, at `time` seconds, with the music, to premultiplied
/// colour and cover.
pub type Shade = fn((f32, f32), (f32, f32), f32, &Music) -> [f32; 4];

impl PartialEq for Shader {
    /// Shaders are one by name.
    fn eq(&self, other: &Shader) -> bool {
        self.name == other.name
    }
}

/// A sample a shader is held to its WGSL at: a pixel, the target's size,
/// the time and the music.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    /// The pixel.
    pub px: (f32, f32),
    /// The target's size.
    pub size: (f32, f32),
    /// The time, seconds.
    pub time: f32,
    /// The music.
    pub music: Music,
}

/// The vec4s a sample begins with ([`Sample::ins`]): the pixel and the
/// size, the time.
const HEAD: usize = 2;
/// The vec4s of the music's uniform.
const MUSIC: usize = std::mem::size_of::<music::Uniform>() / 16;
/// The vec4s of a sample as the GPU takes it ([`Sample::ins`]).
pub const SAMPLE_IN: usize = HEAD + MUSIC;

impl Sample {
    /// As `crate::gui::shader_check` hands it to the GPU ([`SAMPLE_IN`]
    /// vec4s): the pixel and the size, the time, then the music's uniform.
    pub fn ins(&self) -> Vec<[f32; 4]> {
        let head: [[f32; 4]; HEAD] = [
            [self.px.0, self.px.1, self.size.0, self.size.1],
            [self.time, 0.0, 0.0, 0.0],
        ];
        head.into_iter().chain(self.music.uniform()).collect()
    }
}

/// The WGSL that works sample `i` out ([`Sample::ins`]) by `theme_shade`,
/// for `crate::gui::shader_check`.
pub fn sample_body() -> String {
    let at = |k: usize| format!("ins[i * {SAMPLE_IN}u + {k}u]");
    let music: Vec<String> = (HEAD..SAMPLE_IN).map(at).collect();
    format!(
        "
    let a = {};
    let m = Music({});
    outs[i] = theme_shade(a.xy, a.zw, {}.x, m);",
        at(0),
        music.join(", "),
        at(1)
    )
}

/// What a theme's pass is given each frame: its shader, the song's time
/// and the music; the frame drawn again where any of them changed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThemeFrame {
    /// The shader.
    pub shader: &'static Shader,
    /// The song's time, seconds.
    pub time: f32,
    /// The music, as the shaders take it.
    pub music: music::Uniform,
}

/// `shader`'s functions with what they are given (`Music`, the looks'
/// helpers): what its pass's module and its check are made of.
pub fn functions(shader: &Shader) -> String {
    format!(
        "{}{}{}",
        music::wgsl(),
        jodel_looks::math::wgsl(),
        (shader.wgsl)()
    )
}

/// The whole of `shader`'s pass's module: the backdrop's triangle, its
/// functions ([`functions`]) and the pass's own ([`PASS`]).
pub fn module(shader: &Shader) -> String {
    format!("{}{}{PASS}", super::look::SCREEN, functions(shader))
}

/// The pass's own WGSL over a shader's functions: the frame's numbers
/// (the target's size, the time, whether it takes linear light), the
/// music, and the fragment entry drawing the shader over the target.
const PASS: &str = r"
struct ThemeAt {
    // The target's width and height, the time, 1 where it takes linear
    // light.
    at: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: ThemeAt;
@group(0) @binding(1) var<uniform> music: Music;

fn out_rgb(c: vec3<f32>) -> vec3<f32> {
    if frame.at.w > 0.5 {
        return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
    }
    return c;
}

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let size = frame.at.xy;
    let c = theme_shade(o.uv * size, size, frame.at.z, music);
    return vec4<f32>(out_rgb(c.rgb), c.a);
}
";

/// How many bytes the frame's numbers are (`ThemeAt`).
const AT_BYTES: u64 = 16;

/// The themes' passes: what they read, and a pipeline a shader, made the
/// first time it draws.
pub(super) struct ThemePass {
    pipeline_layout: wgpu::PipelineLayout,
    at: wgpu::Buffer,
    music: wgpu::Buffer,
    bind: wgpu::BindGroup,
    format: wgpu::TextureFormat,
    linear: bool,
    pipelines: Vec<(&'static str, wgpu::RenderPipeline)>,
}

impl ThemePass {
    /// For a backdrop of `format`, taking linear light where `linear`.
    pub(super) fn new(device: &wgpu::Device, format: wgpu::TextureFormat, linear: bool) -> Self {
        use crate::gui::particles::{uniform_entry as entry, MUSIC_BYTES as music_bytes};
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom theme"),
            entries: &[entry(0, AT_BYTES), entry(1, music_bytes)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom theme"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let buffer = |size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("jodeldiplom theme"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (at, music) = (buffer(AT_BYTES), buffer(music_bytes));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom theme"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: at.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: music.as_entire_binding(),
                },
            ],
        });
        ThemePass {
            pipeline_layout,
            at,
            music,
            bind,
            format,
            linear,
            pipelines: Vec::new(),
        }
    }

    /// The pipeline drawing `shader`, made the first time.
    fn pipeline(&mut self, device: &wgpu::Device, shader: &'static Shader) -> usize {
        if let Some(i) = self.pipelines.iter().position(|(n, _)| *n == shader.name) {
            return i;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader.name),
            source: wgpu::ShaderSource::Wgsl(module(shader).into()),
        });
        let pipeline = super::gpu::full_screen(
            device,
            (&self.pipeline_layout, &module),
            (self.format, "fs"),
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            shader.name,
        );
        self.pipelines.push((shader.name, pipeline));
        self.pipelines.len() - 1
    }

    /// `frame` told the GPU for a target of `size`, its pipeline made where
    /// it is new: what [`ThemePass::draw`] draws.
    pub(super) fn set(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        frame: &ThemeFrame,
        size: (u32, u32),
    ) -> usize {
        let at = [
            size.0 as f32,
            size.1 as f32,
            frame.time,
            if self.linear { 1.0 } else { 0.0 },
        ];
        queue.write_buffer(&self.at, 0, bytemuck::cast_slice(&at));
        queue.write_buffer(&self.music, 0, bytemuck::cast_slice(&frame.music));
        self.pipeline(device, frame.shader)
    }

    /// The shader of pipeline `k` ([`ThemePass::set`]) over what `pass`
    /// drew.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, k: usize) {
        pass.set_pipeline(&self.pipelines[k].1);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}
