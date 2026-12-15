//! The story scenes on the GPU ([`super`]): the scene drawn and the next
//! (sent over ahead of its cut), each its picture in a texture with its
//! smaller levels (read smaller where the window shows it so), made from
//! the texels the scenes' job made ([`crate::work::scenes::Ready`]); the
//! rest dropped. A scene's Gaussians are sent over too (a share a frame),
//! drawn by the frame's camera ([`super::super::splats::gpu`]) and read
//! by the shader's `fs_splats` over the picture (only where they leave a
//! hole), over the whole of the backdrop's texture, in the backdrop's own
//! pass (`scenes.wgsl`, its maths in [`super::look`]). Until they are all
//! sent over the scene is not drawn (the backdrop's loading screen shows,
//! [`super::super::loading`]); the Story tab's viewer draws its picture
//! alone meanwhile (`fs`, the Gaussians' texture its clear texel: one
//! layout for both).

use std::sync::Arc;

use super::super::gpu::{
    full_screen, levels, sampler_entry, texture, texture_entry, Stretch, Upload,
};
use super::super::splats::gpu::{SplatScene, SplatStage};
use super::super::splats::quality::{Answer, Ask, Measurer};
use super::super::splats::SplatCamera;
use super::{SceneFrame, SceneLook};
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::{Ready, Story};

/// The bytes of a scene's numbers.
const LOOK_BYTES: u64 = std::mem::size_of::<SceneLook>() as u64;

/// The scenes' shader for a target that takes linear light (`linear`) or
/// not: the backdrop's full-screen triangle, the scenes' maths and how
/// their picture is shown ([`super::look`]), and `scenes.wgsl`.
pub fn shader(linear: bool) -> String {
    format!(
        "const LINEAR: f32 = {};\nconst SKY_BLUR: f32 = {:?};\nconst SKY_TAPS: i32 = {};\nconst SKY_FROM: f32 = {:?};\nconst QUALITY_TINT: f32 = {:?};\n{}{}{}{}{}",
        if linear { "1.0" } else { "0.0" },
        super::super::skybox::BLUR,
        super::super::skybox::TAPS,
        super::super::skybox::FROM,
        super::super::splats::quality::TINT,
        super::super::look::SCREEN,
        super::look::wgsl(),
        super::look::FINISH,
        super::super::splats::quality::wgsl(),
        include_str!("scenes.wgsl")
    )
}

/// A scene on the GPU: which (its story's id, its place in it), its
/// picture's texture, its numbers and what its shader reads (once all are there,
/// with the Gaussians' texture of that [`SplatStage::generation`] and the
/// quality's marks of that [`Measurer::generation`]), its
/// Gaussians where it has them (and those the device refused), and whether
/// it is drawn from them (once all were sent over).
struct Held {
    story: u64,
    index: usize,
    picture: Option<wgpu::Texture>,
    uniforms: wgpu::Buffer,
    bind: Option<((u64, u64), wgpu::BindGroup)>,
    splats: Option<SplatScene>,
    refused: Option<Arc<Cloud>>,
    from_gaussians: bool,
}

impl Held {
    /// `story`'s scene `index`, none of its textures sent yet.
    fn new(device: &wgpu::Device, story: &Story, index: usize) -> Held {
        Held {
            story: story.id,
            index,
            picture: None,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("jodeldiplom scene look"),
                size: LOOK_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bind: None,
            splats: None,
            refused: None,
            from_gaussians: false,
        }
    }

    /// Whether it is `story`'s scene `index`.
    fn is(&self, story: &Story, index: usize) -> bool {
        self.story == story.id && self.index == index
    }

    /// Its Gaussians `cloud` held on `stage`, a share more of them sent by
    /// `queue` (none: let go); not tried again where the device refused
    /// them.
    fn preload(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        stage: &mut SplatStage,
        cloud: Option<&Arc<Cloud>>,
    ) {
        let Some(cloud) = cloud else {
            self.splats = None;
            return;
        };
        if self.refused.as_ref().is_some_and(|r| Arc::ptr_eq(r, cloud)) {
            return;
        }
        self.splats = stage.hold(device, self.splats.take(), cloud);
        match self.splats.as_mut() {
            Some(splats) => splats.send(queue),
            None => self.refused = Some(Arc::clone(cloud)),
        }
    }

    /// Whether it is drawn from its Gaussians, planned as `planned` (none:
    /// not): from the frame they are all sent over on (by its
    /// first where they came ahead of its cut; a scene planned so late,
    /// after a start or a seek, changes over to them then), on to its end.
    /// Where none are planned, what was sent is let go; where others are
    /// planned than those sent (the backdrop changed over), not until they
    /// are all sent.
    fn drawn_from_gaussians(&mut self, planned: Option<&Arc<Cloud>>) -> bool {
        let sent = (planned.zip(self.splats.as_ref())).is_some_and(|(c, s)| s.is(c));
        if !sent {
            self.from_gaussians = false;
        }
        let ready = sent && self.splats.as_ref().is_some_and(SplatScene::ready);
        self.from_gaussians |= ready;
        if planned.is_none() {
            self.splats = None;
            self.from_gaussians = false;
        }
        self.from_gaussians
    }
}

/// The scenes' pipelines (a scene drawn from its Gaussians, and as its
/// picture alone for the Story tab's viewer, both by one layout), the scenes on the GPU, the stage
/// that draws Gaussians, and what measures their quality for the Story
/// tab (made the first time it asks; its marks, or a clear texel).
pub struct ScenePass {
    pipeline: wgpu::RenderPipeline,
    splat_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    held: Vec<Held>,
    stage: SplatStage,
    measurer: Option<Measurer>,
    unmarked: wgpu::TextureView,
}

impl ScenePass {
    /// For a target of `format` whose pass reads its texture as linear
    /// light (`linear`) or as it is.
    pub fn new(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        format: wgpu::TextureFormat,
        linear: bool,
    ) -> ScenePass {
        let look = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(LOOK_BYTES),
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom scenes"),
            entries: &[
                look,
                texture_entry(1),
                sampler_entry(2),
                texture_entry(3),
                texture_entry(4),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom scenes"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom scenes"),
            source: wgpu::ShaderSource::Wgsl(shader(linear).into()),
        });
        let made = |fs: &str| {
            full_screen(
                device,
                (&pipeline_layout, &module),
                (format, fs),
                None,
                "jodeldiplom scenes",
            )
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("jodeldiplom scenes"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        ScenePass {
            pipeline: made("fs"),
            splat_pipeline: made("fs_splats"),
            layout,
            sampler,
            held: Vec::new(),
            stage: SplatStage::new(device, queue),
            measurer: None,
            unmarked: device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("jodeldiplom scenes unmarked"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }

    /// Every scene dropped, and all the Gaussians' stage works in (and
    /// what measured their quality).
    pub fn clear(&mut self) {
        self.held.clear();
        self.stage.clear();
        self.measurer = None;
    }

    /// What `ask` asks of its Gaussians measured, where a scene held has
    /// them all sent over (none: not yet).
    pub fn measure(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        ask: &Ask,
    ) -> Option<Answer> {
        let scene = (self.held.iter())
            .filter_map(|h| h.splats.as_ref())
            .find(|s| s.is(&ask.cloud) && s.ready())?;
        let measurer = (self.measurer).get_or_insert_with(|| Measurer::new(device, queue));
        Some(measurer.answer((device, queue), scene, ask))
    }

    /// The stage that draws the Gaussians (their depth, read back).
    pub fn stage(&self) -> &SplatStage {
        &self.stage
    }

    /// The stage that draws the Gaussians, to read their depth back.
    pub fn stage_mut(&mut self) -> &mut SplatStage {
        &mut self.stage
    }

    /// The next frame's scene (none: none, every scene dropped): the
    /// pictures of the one drawn and the next sent over where they are new
    /// (their smaller levels made in `encoder` by `stretch`), the next's
    /// Gaussians a share a frame (the one drawn's where they were planned
    /// after its cut); the rest dropped. The scene drawn from its Gaussians
    /// once they are all sent over, its numbers written; until then as its
    /// picture where the frame asks so ([`SceneFrame::as_picture`]), else
    /// not at all. The scene drawn, where it is drawn.
    pub(in crate::gui::backdrop) fn set(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (encoder, stretch): (&mut wgpu::CommandEncoder, &mut Stretch),
        frame: Option<&SceneFrame>,
    ) -> Option<Drawn> {
        let Some(frame) = frame else {
            self.clear();
            return None;
        };
        let story = &frame.story;
        let drawn = frame.drawn.0;
        let wanted: Vec<usize> = [Some(drawn), frame.next].into_iter().flatten().collect();
        self.held.retain(|h| wanted.iter().any(|&i| h.is(story, i)));
        for &index in &wanted {
            let at = match self.held.iter().position(|h| h.is(story, index)) {
                Some(at) => at,
                None => {
                    self.held.push(Held::new(device, story, index));
                    self.held.len() - 1
                }
            };
            let whole = index == drawn;
            let held = &mut self.held[at];
            if held.picture.is_none() {
                held.picture = Some(send(
                    (device, queue),
                    (encoder, &mut *stretch),
                    &story.scenes[index],
                ));
            }
            // The next scene's Gaussians are sent over ahead of its cut; the
            // scene drawn's only where they were planned after it was first
            // drawn (a start or a seek into it).
            if !whole {
                held.preload((device, queue), &mut self.stage, frame.next_cloud.as_ref());
            } else if let Some(late) = frame.splats.as_ref().filter(|_| !held.from_gaussians) {
                held.preload((device, queue), &mut self.stage, Some(&late.cloud));
            }
        }
        let held = (self.held.iter_mut()).find(|h| h.is(story, drawn))?;
        let from = held.drawn_from_gaussians(frame.splats.as_ref().map(|s| &s.cloud));
        if !from && !frame.as_picture {
            return None;
        }
        let splats = frame.splats.as_ref().filter(|_| from);
        if let (Some(s), Some(scene)) = (splats, held.splats.as_ref()) {
            self.stage
                .render((device, queue), encoder, scene, &s.camera);
        }
        let marked = self.measurer.as_ref();
        let generation = (
            self.stage.generation(),
            marked.map_or(0, |m| m.generation() + 1),
        );
        if held.bind.as_ref().is_none_or(|(g, _)| *g != generation) {
            let marks = marked.and_then(Measurer::marks).unwrap_or(&self.unmarked);
            let made = bind(
                device,
                (&self.layout, &self.sampler),
                held,
                (self.stage.view(), marks),
            );
            held.bind = made.map(|b| (generation, b));
        }
        held.bind.as_ref()?;
        let look = splats.map_or(frame.drawn.1, |s| s.look);
        queue.write_buffer(&held.uniforms, 0, bytemuck::bytes_of(&look));
        Some(Drawn {
            story: story.id,
            index: drawn,
            look,
            splats: splats.map(|s| s.camera),
        })
    }

    /// The scene `drawn` (as [`ScenePass::set`] gave it) drawn into
    /// `pass`.
    pub(in crate::gui::backdrop) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, drawn: &Drawn) {
        let held = (self.held.iter()).find(|h| h.story == drawn.story && h.index == drawn.index);
        if let Some((_, bind)) = held.and_then(|h| h.bind.as_ref()) {
            let pipeline = if drawn.splats.is_some() {
                &self.splat_pipeline
            } else {
                &self.pipeline
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// `scene`'s picture sent over, with its levels.
fn send(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    (encoder, stretch): (&mut wgpu::CommandEncoder, &mut Stretch),
    scene: &Ready,
) -> wgpu::Texture {
    let upload = Upload {
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        texel: 4,
        size: scene.size,
        bytes: &scene.picture,
    };
    let levels = levels(upload.size);
    texture((device, queue), (encoder, stretch), &upload, levels)
}

/// What `held`'s shader reads (by `layout`, with `sampler`): its numbers,
/// its picture, the Gaussians' texture `splats`, the quality's `marks`;
/// none until its picture is sent over.
fn bind(
    device: &wgpu::Device,
    (layout, sampler): (&wgpu::BindGroupLayout, &wgpu::Sampler),
    held: &Held,
    (splats, marks): (&wgpu::TextureView, &wgpu::TextureView),
) -> Option<wgpu::BindGroup> {
    let picture = (held.picture.as_ref()?).create_view(&wgpu::TextureViewDescriptor::default());
    fn entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        }
    }
    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("jodeldiplom scenes"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: held.uniforms.as_entire_binding(),
            },
            entry(1, &picture),
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            entry(3, splats),
            entry(4, marks),
        ],
    }))
}

/// Which scene a frame draws (its story's id, its place in it), its
/// numbers and its Gaussians' camera where it is drawn from them: what
/// tells one frame from the last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gui::backdrop) struct Drawn {
    story: u64,
    index: usize,
    look: SceneLook,
    splats: Option<SplatCamera>,
}

impl Drawn {
    /// Whether it is drawn from its Gaussians (else as its picture alone).
    pub(in crate::gui::backdrop) fn is_from_gaussians(&self) -> bool {
        self.splats.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scene drawn from its Gaussians whose next planned ones the device
    /// refused (none held, nothing sent) is not drawn from Gaussians that
    /// are not there.
    #[test]
    fn gaussians_the_device_refused_after_others_are_not_drawn() {
        let Some(gpu) = jodel_testkit::gpu::gpu() else {
            return;
        };
        let (device, _queue) = &*gpu;
        let story = Story::new(&[], Vec::new());
        let mut held = Held::new(device, &story, 0);
        let cloud = Arc::new(Cloud {
            focal: [1.0; 2],
            middle: 1.0,
            near: 1.0,
            made_at: [4, 4],
            splats: Vec::new(),
            ..Cloud::default()
        });
        // Drawn from the Gaussians before; the next refused: none held.
        held.from_gaussians = true;
        held.splats = None;
        held.refused = Some(Arc::clone(&cloud));
        assert!(!held.drawn_from_gaussians(Some(&cloud)));
        assert!(!held.drawn_from_gaussians(None));
    }
}
