//! The stage's pass ([`StagePass`]): a pipeline a [`Group`], what they
//! read (the window's numbers, the text's atlas, the words' lines, the
//! effects' looks, the music, the diploma's sheet baked, how the theme
//! dresses the effects, the felt's and the clay's swatches, the words'
//! dough and their records), and a frame's shapes in runs of a group; the
//! words' dough worked before they are drawn ([`super::knead`]).

use super::bake::Bake;
use super::groups::{runs, Runs};
use super::knead::Kneader;
use super::{shader, Feed, Group, Instance, Screen, ATLAS, SCREEN_BYTES};
use crate::gui::fx::Fx;
use crate::gui::particles::{uniform_entry, MUSIC_BYTES};
use crate::gui::stage::shapes::dough::{DoughWord, WORD_BYTES};
use crate::gui::widgets::plate::gpu as plates;
use crate::theme::UNIFORM_BYTES as THEME_BYTES;

/// How many bytes the effects' looks are: a vec4 an effect.
const LOOKS_BYTES: u64 = 16 * Fx::COUNT as u64;
/// How a pass's shapes go onto what is drawn: over it (premultiplied,
/// covering it as much as they cover), or added to it (light).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Over it.
    Over,
    /// Added.
    Add,
}

impl Blend {
    /// Its blend, premultiplied.
    pub fn state(self) -> wgpu::BlendState {
        let c = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: match self {
                Blend::Over => wgpu::BlendFactor::OneMinusSrcAlpha,
                Blend::Add => wgpu::BlendFactor::One,
            },
            operation: wgpu::BlendOperation::Add,
        };
        wgpu::BlendState { color: c, alpha: c }
    }
}

/// Whether `format` takes linear light from the shaders: an sRGB one
/// (encoded as it is written) or a float one (light as it is).
pub fn takes_linear(format: wgpu::TextureFormat) -> bool {
    format.is_srgb()
        || matches!(
            format,
            wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float
        )
}

/// The stage's pipelines (one a [`Group`], by its code: those it was made
/// with, and any other the first frame that draws one) and what they read.
pub struct StagePass {
    pipelines: Vec<Option<wgpu::RenderPipeline>>,
    /// What a pipeline is made with: its layout, the frame's format and
    /// the blend.
    pipeline_layout: wgpu::PipelineLayout,
    target: (wgpu::TextureFormat, Blend),
    layout: wgpu::BindGroupLayout,
    bind: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    /// The effects' looks ([`crate::gui::fx::Spec::params`]), the music
    /// and the theme ([`crate::theme::Theme::uniform`]) this frame.
    looks: wgpu::Buffer,
    music: wgpu::Buffer,
    theme: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// The text's atlas, made with the first text put into it (a pass
    /// never given any has a texel of it), and its view.
    atlas: Option<wgpu::Texture>,
    atlas_view: wgpu::TextureView,
    /// The words' middle lines (a point at least).
    paths: wgpu::Buffer,
    instances: Option<wgpu::Buffer>,
    /// The instances in the buffer for the next frame, in runs of a
    /// group: the shapes, those over everything, the screen passes.
    runs: [Runs; 3],
    linear: bool,
    /// The diploma's felt sheet baked, where its pieces are drawn
    /// ([`Group::Made`]), and the bake's generation the bind group reads.
    bake: Option<Bake>,
    bound: u64,
    /// The felt's and the clay's swatches and their sampler (the stage's
    /// pieces of felt and clay, [`Group::Made`]).
    swatches: plates::Swatches,
    /// The words' dough, made with the first word drawn ([`Group::Dough`]),
    /// a placeholder for its strips until then, and the words' records.
    kneader: Option<Kneader>,
    no_dye: wgpu::Buffer,
    doughs: wgpu::Buffer,
}

impl StagePass {
    /// The words' strips and their bits' grids, as the shaders read them
    /// (a placeholder until the first word).
    fn dye(&self) -> &wgpu::Buffer {
        self.kneader.as_ref().map_or(&self.no_dye, Kneader::dye)
    }
}

/// What the stage's pipelines read, as their layout says it: the window's
/// numbers, the atlas and its sampler, the words' lines, the effects'
/// looks, the music, the diploma's sheet baked, the theme, the felt's and
/// the clay's swatches and their sampler, the words' dough (their strips
/// and their bits' grids, in one buffer) and their records; the last two
/// read in the vertex stage too (a label's glyph's dough, once a glyph).
fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let texture = |binding, filterable| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let sampler = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };
    let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: both,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(SCREEN_BYTES),
            },
            count: None,
        },
        texture(1, true),
        sampler(2),
        read_entry(3, 16, wgpu::ShaderStages::FRAGMENT),
        uniform_entry(4, LOOKS_BYTES),
        uniform_entry(5, MUSIC_BYTES),
        uniform_entry(7, THEME_BYTES),
        texture(6, false),
        texture(8, true),
        texture(9, true),
        sampler(10),
        read_entry(11, 4, both),
        read_entry(12, WORD_BYTES, both),
    ]
}

/// A texture of the atlas's format, `side` square, and its view.
fn atlas_texture(device: &wgpu::Device, side: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let atlas = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom stage atlas"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = atlas.create_view(&wgpu::TextureViewDescriptor::default());
    (atlas, view)
}

/// A buffer of the words' points, `size` bytes.
fn paths_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    storage_buffer(device, "jodeldiplom stage paths", size.max(16))
}

/// A storage buffer the stage's shaders read, `size` bytes.
fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A storage entry at `binding` read in the stages `visibility`, `least`
/// bytes at least.
fn read_entry(
    binding: u32,
    least: u64,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(least),
        },
        count: None,
    }
}

impl StagePass {
    /// For frames of `format`, its shapes going on as `blend` says: the
    /// pipelines of the groups the tiers' rows use made now
    /// ([`Group::used`]), any other the first time one is drawn.
    pub fn new(
        device: &wgpu::Device,
        swatches: &plates::Swatches,
        format: wgpu::TextureFormat,
        blend: Blend,
    ) -> StagePass {
        StagePass::with(device, swatches, (format, blend), &Group::used())
    }

    /// As [`StagePass::new`], with the pipelines of `groups` made now (the
    /// light's: [`Group::light`]).
    pub fn with(
        device: &wgpu::Device,
        swatches: &plates::Swatches,
        (format, blend): (wgpu::TextureFormat, Blend),
        groups: &[Group],
    ) -> StagePass {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom stage"),
            entries: &layout_entries(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom stage"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipelines = (0..Group::CODES)
            .map(|code| {
                let group = groups.iter().find(|g| g.code() as usize == code)?;
                Some(make(device, &pipeline_layout, (format, blend), *group))
            })
            .collect();
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jodeldiplom stage"),
            size: SCREEN_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("jodeldiplom stage"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (_, atlas_view) = atlas_texture(device, 1);
        let paths = paths_buffer(device, 16);
        let uniform = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let looks = uniform("jodeldiplom stage looks", LOOKS_BYTES);
        let music = uniform("jodeldiplom stage music", MUSIC_BYTES);
        let theme = uniform("jodeldiplom stage theme", THEME_BYTES);
        let bake = (groups.contains(&Group::Made)).then(|| Bake::new(device, &pipeline_layout));
        let swatches = swatches.clone();
        let no_dye = storage_buffer(device, "jodeldiplom dough", 4);
        let doughs = storage_buffer(device, "jodeldiplom doughs", WORD_BYTES);
        let reads = Reads {
            layout: &layout,
            looks: &looks,
            music: &music,
            theme: &theme,
            sampler: &sampler,
            atlas: &atlas_view,
            paths: &paths,
            swatches: &swatches,
            dye: &no_dye,
            doughs: &doughs,
        };
        let bind = reads.bind(device, &uniforms, None);
        let bound = bake.as_ref().map_or(0, Bake::generation);
        StagePass {
            pipelines,
            pipeline_layout,
            target: (format, blend),
            layout,
            bind,
            uniforms,
            looks,
            music,
            theme,
            sampler,
            atlas: None,
            atlas_view,
            paths,
            instances: None,
            runs: Default::default(),
            linear: takes_linear(format),
            bake,
            bound,
            swatches,
            kneader: None,
            no_dye,
            doughs,
        }
    }

    /// What it draws next (`None`: nothing, the sheet's bake let go), for a
    /// window of `size`: its numbers, the text put into its atlas, the
    /// diploma's sheet read from its bake where it holds still (strip by
    /// strip as it is baked: [`super::bake`]), its shapes sent over.
    pub fn set(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        feed: Option<Feed>,
        size: (u32, u32),
    ) {
        self.runs = Default::default();
        let Some(feed) = feed else {
            if let Some(bake) = &mut self.bake {
                bake.no_stage((device, queue));
            }
            self.rebind(device, false);
            return;
        };
        let mut grown = false;
        if self.atlas.is_none() && !feed.uploads.is_empty() {
            let (atlas, view) = atlas_texture(device, ATLAS);
            (self.atlas, self.atlas_view, grown) = (Some(atlas), view, true);
        }
        let paths: &[u8] = bytemuck::cast_slice(feed.paths);
        if self.paths.size() < paths.len() as u64 {
            self.paths = paths_buffer(device, (paths.len() as u64).next_power_of_two());
            grown = true;
        }
        if !paths.is_empty() {
            queue.write_buffer(&self.paths, 0, paths);
        }
        grown |= self.knead((device, queue), feed.doughs);
        let screen = Screen {
            size: [size.0 as f32, size.1 as f32],
            srgb: if self.linear { 1.0 } else { 0.0 },
            atlas: ATLAS as f32,
            time: feed.clock,
            shake: feed.shake,
            ..Screen::default()
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&screen));
        queue.write_buffer(&self.music, 0, bytemuck::cast_slice(&feed.music.uniform()));
        queue.write_buffer(&self.looks, 0, bytemuck::cast_slice(&feed.looks.0));
        let theme = feed.theme.uniform();
        queue.write_buffer(&self.theme, 0, bytemuck::bytes_of(&theme));
        // (Each field borrowed apart: the bake is worked as it reads them.)
        let dye = self.kneader.as_ref().map_or(&self.no_dye, Kneader::dye);
        let reads = Reads {
            layout: &self.layout,
            looks: &self.looks,
            music: &self.music,
            theme: &self.theme,
            sampler: &self.sampler,
            atlas: &self.atlas_view,
            paths: &self.paths,
            swatches: &self.swatches,
            dye,
            doughs: &self.doughs,
        };
        let baked = (self.bake.as_mut())
            .and_then(|bake| bake.frame((device, queue), (feed.instances, &screen, size), &reads));
        self.rebind(device, grown);
        for up in feed.uploads {
            let (x, y, w, h) = up.rect;
            let Some(atlas) = self.atlas.as_ref().filter(|_| w > 0 && h > 0) else {
                continue;
            };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: atlas,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &up.coverage,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        if feed.behind.is_empty()
            && feed.instances.is_empty()
            && feed.top.is_empty()
            && feed.screen.is_empty()
        {
            return;
        }
        // The sheet read from its bake in its place, what is not baked yet
        // of it drawn after.
        let mut shapes = std::borrow::Cow::Borrowed(feed.instances);
        if let Some(baked) = baked {
            let shapes = shapes.to_mut();
            shapes[baked.at] = baked.shape;
            if let Some(rest) = baked.rest {
                shapes.insert(baked.at + 1, rest);
            }
        }
        // What is behind the stage first, drawn in the stage's own step.
        let parts = [feed.behind, &shapes[..], feed.top, feed.screen];
        let bytes: Vec<u8> = (parts.iter())
            .flat_map(|p| bytemuck::cast_slice::<Instance, u8>(p))
            .copied()
            .collect();
        let fits = self
            .instances
            .as_ref()
            .is_some_and(|b| b.size() >= bytes.len() as u64);
        if !fits {
            self.instances = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("jodeldiplom stage"),
                size: (bytes.len() as u64).next_power_of_two().max(4096),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.instances {
            queue.write_buffer(buffer, 0, &bytes);
        }
        // The draw steps and the parts each draws: behind the stage and the
        // stage's shapes in its own step, then those over everything, then
        // the screen passes.
        let steps: [&[&[Instance]]; 3] = [&parts[..2], &parts[2..3], &parts[3..]];
        let mut from = 0;
        for (step, drawn) in steps.into_iter().enumerate() {
            self.runs[step].clear();
            for part in drawn {
                self.runs[step].extend(runs(part, from));
                from += part.len() as u32;
            }
        }
        let groups = self.runs.iter().flatten().map(|(g, _)| *g);
        for group in groups.collect::<Vec<_>>() {
            let slot = &mut self.pipelines[group.code() as usize];
            if slot.is_none() {
                *slot = Some(make(device, &self.pipeline_layout, self.target, group));
            }
        }
    }

    /// The words' dough `doughs` worked up to where each is sung (the
    /// kneader made with the first), their records filled in (their strip
    /// and its layer, the length it was stirred at) and sent over: whether
    /// what the pipelines read grew.
    fn knead(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        doughs: &[crate::gui::stage::shapes::dough::Piece],
    ) -> bool {
        if doughs.is_empty() {
            return false;
        }
        let kneader = self.kneader.get_or_insert_with(|| Kneader::new(device));
        let orders: Vec<(u64, crate::dough::push::Stir)> =
            doughs.iter().map(|d| (d.key, d.stir)).collect();
        let (worked, mut grown) = kneader.work((device, queue), &orders);
        let records: Vec<DoughWord> = (doughs.iter().zip(worked))
            .map(|(d, w)| {
                let mut word = d.word;
                word.worked(w, &d.stir);
                word
            })
            .collect();
        let bytes: &[u8] = bytemuck::cast_slice(&records);
        if self.doughs.size() < bytes.len() as u64 {
            let size = (bytes.len() as u64).next_power_of_two();
            self.doughs = storage_buffer(device, "jodeldiplom doughs", size);
            grown = true;
        }
        queue.write_buffer(&self.doughs, 0, bytes);
        grown
    }

    /// What the pipelines read but their numbers and the sheet's bake.
    fn reads(&self) -> Reads<'_> {
        Reads {
            layout: &self.layout,
            looks: &self.looks,
            music: &self.music,
            theme: &self.theme,
            sampler: &self.sampler,
            atlas: &self.atlas_view,
            paths: &self.paths,
            swatches: &self.swatches,
            dye: self.dye(),
            doughs: &self.doughs,
        }
    }

    /// What the pipelines read made again where the atlas, the words'
    /// lines or the dough `grown`, or the sheet's bake is another.
    fn rebind(&mut self, device: &wgpu::Device, grown: bool) {
        let generation = self.bake.as_ref().map_or(0, Bake::generation);
        if !grown && generation == self.bound {
            return;
        }
        let reads = self.reads();
        let baked = self.bake.as_ref().and_then(Bake::view);
        self.bind = reads.bind(device, &self.uniforms, baked);
        self.bound = generation;
    }

    /// Draws its shapes into `pass` (nothing without any).
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        self.draw_runs(pass, &self.runs[0]);
    }

    /// Draws its shapes over everything into `pass`.
    pub fn draw_top(&self, pass: &mut wgpu::RenderPass) {
        self.draw_runs(pass, &self.runs[1]);
    }

    /// Draws its screen passes into `pass` (nothing without any).
    pub fn draw_screen(&self, pass: &mut wgpu::RenderPass) {
        self.draw_runs(pass, &self.runs[2]);
    }

    fn draw_runs(&self, pass: &mut wgpu::RenderPass, runs: &Runs) {
        let Some(buffer) = self.instances.as_ref().filter(|_| !runs.is_empty()) else {
            return;
        };
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        for (group, range) in runs {
            let Some(pipeline) = &self.pipelines[group.code() as usize] else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.draw(0..4, range.clone());
        }
    }
}

/// What the stage's pipelines read but their numbers and the sheet's
/// bake: the atlas and the words' lines as they are now (made again as
/// they grow).
pub(super) struct Reads<'a> {
    layout: &'a wgpu::BindGroupLayout,
    looks: &'a wgpu::Buffer,
    music: &'a wgpu::Buffer,
    theme: &'a wgpu::Buffer,
    sampler: &'a wgpu::Sampler,
    atlas: &'a wgpu::TextureView,
    paths: &'a wgpu::Buffer,
    swatches: &'a plates::Swatches,
    dye: &'a wgpu::Buffer,
    doughs: &'a wgpu::Buffer,
}

impl Reads<'_> {
    /// The bind group of these with `uniforms` (the frame's numbers) and
    /// `baked` (the sheet's bake; none: the atlas stands for it).
    pub(super) fn bind(
        &self,
        device: &wgpu::Device,
        uniforms: &wgpu::Buffer,
        baked: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom stage"),
            layout: self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(self.atlas),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.paths.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.looks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.music.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(baked.unwrap_or(self.atlas)),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.theme.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.swatches.felt),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&self.swatches.clay),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.swatches.tiled),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.dye.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: self.doughs.as_entire_binding(),
                },
            ],
        })
    }
}

/// `group`'s pipeline: the stage's shader with only its group's code
/// ([`shader`]), into frames of `format` as `blend` says.
pub(super) fn make(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    (format, blend): (wgpu::TextureFormat, Blend),
    group: Group,
) -> wgpu::RenderPipeline {
    let attributes = wgpu::vertex_attr_array![
        0 => Float32x4, 1 => Float32x4, 2 => Float32x4,
        3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4
    ];
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("jodeldiplom stage"),
        source: wgpu::ShaderSource::Wgsl(shader(group).into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("jodeldiplom stage"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Instance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &attributes,
            })],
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
                format,
                blend: Some(blend.state()),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the stage's pipelines read stays within the least limits the
    /// player asks a device for (WebGPU's downlevel ones): no stage reads
    /// more storage buffers, uniform buffers, textures or samplers than
    /// they allow, the storage buffers with one to spare.
    #[test]
    fn the_stage_reads_within_the_least_limits() {
        let limits = wgpu::Limits::downlevel_defaults();
        for stage in [wgpu::ShaderStages::VERTEX, wgpu::ShaderStages::FRAGMENT] {
            let entries: Vec<_> = (layout_entries().into_iter())
                .filter(|e| e.visibility.contains(stage))
                .collect();
            let count = |f: &dyn Fn(&wgpu::BindingType) -> bool| {
                entries.iter().filter(|e| f(&e.ty)).count() as u32
            };
            let storage = count(&|t| {
                matches!(
                    t,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { .. },
                        ..
                    }
                )
            });
            let uniform = count(&|t| {
                matches!(
                    t,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        ..
                    }
                )
            });
            let textures = count(&|t| matches!(t, wgpu::BindingType::Texture { .. }));
            let samplers = count(&|t| matches!(t, wgpu::BindingType::Sampler(_)));
            assert!(
                storage < limits.max_storage_buffers_per_shader_stage,
                "{stage:?}: {storage}"
            );
            assert!(
                uniform <= limits.max_uniform_buffers_per_shader_stage,
                "{stage:?}"
            );
            assert!(
                textures <= limits.max_sampled_textures_per_shader_stage,
                "{stage:?}"
            );
            assert!(
                samplers <= limits.max_samplers_per_shader_stage,
                "{stage:?}"
            );
        }
    }
}
