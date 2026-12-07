//! The story scenes on the GPU ([`super`]): the scene drawn and the next
//! (sent over ahead of its cut, a texture a frame), each its picture and
//! shape in textures with their smaller levels (the picture read smaller
//! where the window shows it so, the nearness read blurred), made from
//! the texels the scenes' job made ([`crate::work::scenes::Ready`]); the
//! rest dropped. A frame's scene is drawn by its shader (`scenes.wgsl`, its
//! maths in [`super::look`]) over the whole of the backdrop's texture, in
//! the backdrop's own pass. A scene with Gaussians has them sent over too
//! (a share a frame), drawn by the frame's camera first
//! ([`super::super::splats::gpu`]) and read by the shader's `fs_splats`.
//! A scene without reads the stage's clear texel there instead: one layout
//! for both.

use std::sync::Arc;

use super::super::gpu::{
    full_screen, levels, sampler_entry, texture, texture_entry, Stretch, Upload,
};
use super::super::splats::gpu::{SplatScene, SplatStage};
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
        "const LINEAR: f32 = {};\n{}{}{}{}",
        if linear { "1.0" } else { "0.0" },
        super::super::look::SCREEN,
        super::look::wgsl(),
        super::look::FINISH,
        include_str!("scenes.wgsl")
    )
}

/// A scene's textures sent over so far.
#[derive(Default)]
struct Textures {
    picture: Option<wgpu::Texture>,
    shape: Option<wgpu::Texture>,
}

/// A scene on the GPU: which (its story's id, its place in it), its
/// textures, its numbers and what its shader reads (once all are there,
/// with the Gaussians' texture of that [`SplatStage::generation`]), its
/// Gaussians where it has them (and those the device refused), and whether
/// it is drawn from them (once all were sent over).
struct Held {
    story: u64,
    index: usize,
    textures: Textures,
    uniforms: wgpu::Buffer,
    bind: Option<(u64, wgpu::BindGroup)>,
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
            textures: Textures::default(),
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
    /// as its picture): from the frame they are all sent over on (by its
    /// first where they came ahead of its cut; a scene planned so late,
    /// after a start or a seek, changes over to them then), on to its end.
    /// Where none are planned, what was sent is let go; where others are
    /// planned than those sent (research mode's backdrop changed over), its
    /// picture until they are all sent.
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

/// The scenes' pipelines (a scene drawn as its picture, and drawn from its
/// Gaussians, both by one layout), the scenes on the GPU, and the stage
/// that draws Gaussians.
pub struct ScenePass {
    pipeline: wgpu::RenderPipeline,
    splat_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    held: Vec<Held>,
    stage: SplatStage,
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
                texture_entry(2),
                sampler_entry(3),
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
        }
    }

    /// Every scene dropped, and all the Gaussians' stage works in.
    pub fn clear(&mut self) {
        self.held.clear();
        self.stage.clear();
    }

    /// The next frame's scene (none: none, every scene dropped): the one
    /// drawn sent over whole where it is new, the next a texture a frame
    /// (their smaller levels made in `encoder` by `stretch`), its Gaussians
    /// a share a frame; the rest dropped. The scene drawn drawn from its
    /// Gaussians where it is planned so and they were all there when it was
    /// first drawn (else as its picture, all through it), its numbers
    /// written. The scene drawn, where it is there to draw.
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
            while held.textures.shape.is_none() {
                send(
                    (device, queue),
                    (encoder, &mut *stretch),
                    &mut held.textures,
                    &story.scenes[index],
                );
                if !whole {
                    break;
                }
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
        let splats = frame.splats.as_ref().filter(|_| from);
        if let (Some(s), Some(scene)) = (splats, held.splats.as_ref()) {
            self.stage
                .render((device, queue), encoder, scene, &s.camera);
        }
        let generation = self.stage.generation();
        if held.bind.as_ref().is_none_or(|(g, _)| *g != generation) {
            let made = bind(
                device,
                (&self.layout, &self.sampler),
                held,
                self.stage.view(),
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

/// `scene`'s next texture not yet sent over (`textures`): its picture, then
/// its shape; each with its levels.
fn send(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    (encoder, stretch): (&mut wgpu::CommandEncoder, &mut Stretch),
    textures: &mut Textures,
    scene: &Ready,
) {
    let (slot, upload) = if textures.picture.is_none() {
        let picture = Upload {
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            texel: 4,
            size: scene.size,
            bytes: &scene.picture,
        };
        (&mut textures.picture, picture)
    } else {
        let shape = Upload {
            format: wgpu::TextureFormat::Rgba8Unorm,
            texel: 4,
            size: scene.shape_size,
            bytes: &scene.shape,
        };
        (&mut textures.shape, shape)
    };
    let levels = levels(upload.size);
    *slot = Some(texture(
        (device, queue),
        (encoder, stretch),
        &upload,
        levels,
    ));
}

/// What `held`'s shader reads (by `layout`, with `sampler`): its numbers,
/// its picture, its shape, the Gaussians' texture `splats`; none until its
/// textures are sent over.
fn bind(
    device: &wgpu::Device,
    (layout, sampler): (&wgpu::BindGroupLayout, &wgpu::Sampler),
    held: &Held,
    splats: &wgpu::TextureView,
) -> Option<wgpu::BindGroup> {
    let t = &held.textures;
    let (picture, shape) = (t.picture.as_ref()?, t.shape.as_ref()?);
    let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
    let (picture, shape) = (view(picture), view(shape));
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
            entry(2, &shape),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            entry(4, splats),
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
    /// Whether it is drawn from its Gaussians (else as its picture).
    pub(in crate::gui::backdrop) fn is_from_gaussians(&self) -> bool {
        self.splats.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scene drawn from its Gaussians whose next planned ones the device
    /// refused (none held, nothing sent) is drawn as its picture, never from
    /// Gaussians that are not there; those sent and ready again draw.
    #[test]
    fn gaussians_the_device_refused_after_others_draw_the_picture() {
        let got = jodel_testkit::gpu::gpu();
        assert!(
            got.is_some() || std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
            "no GPU, and JODEL_REQUIRE_GPU=1 asks for one"
        );
        let Some((device, _queue)) = got else {
            return;
        };
        let story = Story::new(&[], Vec::new());
        let mut held = Held::new(&device, &story, 0);
        let cloud = Arc::new(Cloud {
            ring: [0.0; 2],
            focal: [1.0; 2],
            middle: 1.0,
            near: 1.0,
            made_at: [4, 4],
            splats: Vec::new(),
        });
        // Drawn from the Gaussians before; the next refused: none held.
        held.from_gaussians = true;
        held.splats = None;
        held.refused = Some(Arc::clone(&cloud));
        assert!(!held.drawn_from_gaussians(Some(&cloud)));
        assert!(!held.drawn_from_gaussians(None));
    }
}
