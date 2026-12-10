//! How good a scene's Gaussians look to a camera: the share of its frame
//! that is bad, weighed a little toward the frame's middle and the
//! scene's subjects ([`Measurer::score`]), and how far the Story tab's
//! camera may move each way before that share rises too far
//! ([`crate::core::story_limits::sweep`], [`Measurer::sweep`]).
//!
//! A pixel is bad as far as (`quality_bad`, at most wholly):
//!
//! - it is a hole: what the Gaussians over it add up to falls short of
//!   [`FULL_COVER`] (wholly a hole at [`HOLLOW`]), costing [`HOLE_WEIGHT`]
//!   as far as the blurred picture the backdrop shows there misses its
//!   detail (`quality_detail`: the picture against its blur over
//!   [`HOLE_BLUR`], from [`DETAIL_FROM`] to [`DETAIL_TO`]; smooth sky or
//!   mist costs only [`HOLE_FLOOR`] of it), more toward the frame's edge
//!   ([`EDGE_WEIGHT`] within [`EDGE_REACH`]: the scene running out);
//! - slivers draw it: Gaussians seen edge on are long and thin on the
//!   screen. A Gaussian's projected spread's long axis over its short (less
//!   the widening every Gaussian is drawn with, against that widening:
//!   [`super::LOW_PASS`] where they were made) makes it a sliver from
//!   [`SLIVER_FROM`] to [`SLIVER_TO`] (`sliver_of`); the share of what the
//!   pixel shows that slivers draw counts [`SLIVER_WEIGHT`];
//! - it shows what the picture never showed: the surface there, looked up
//!   in the picture's own camera's depth, was more than [`EXPOSED_DEPTH`]
//!   behind what it saw there. That counts [`EXPOSED_WEIGHT`] where its
//!   colour is like what the picture showed of that surface about it
//!   ([`GHOST_REACH`]), up to [`GHOST_WEIGHT`] where it is unlike it (the
//!   ghost of a subject the makers smear behind it);
//! - else its colour changed: [`CHANGE_FROM`] to [`CHANGE_TO`] from the
//!   nearest the picture showed of that surface, [`CHANGE_WEIGHT`];
//! - it is near and swept across: nearer than the middle depth the camera
//!   turns about, it moved [`PARALLAX_FROM`] to [`PARALLAX_TO`] of the
//!   frame's width from where the picture showed it, [`PARALLAX_WEIGHT`].
//!
//! The pixels' weights: one, [`MIDDLE_WEIGHT`] more at the frame's middle
//! (falling off over [`MIDDLE_SPREAD`]), [`SUBJECT_WEIGHT`] more at each of
//! the scene's subjects where the frame shows them ([`SUBJECT_SPREAD`]).
//!
//! The draw sums the slivers in its depth's sums' second channel only
//! where the camera asks for it ([`SplatCamera::widen`]'s second, set by
//! [`measuring`]): the game's frames never do and cost nothing more. The
//! [`Measurer`] draws into a stage of its own, the whole picture at zoom 1
//! at the resolution the Gaussians were made at (as the Story tab's viewer
//! frames it), adds the frame up on the GPU (`quality.wgsl`), reads back a
//! few numbers and keeps each pixel's bad share ([`Measurer::marks`]: the
//! Story tab tints by it).

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::super::gpu::{buffer, buffer_binding as entry, compute, storage_entry, uniform_entry};
use super::gpu::{SplatScene, SplatStage};
use super::{free_shot, subject_depth, Free, SplatCamera};
use crate::core::story_limits::{self, Limits};
use crate::core::story_tab::Orbit;
use crate::work::scenes::cloud::Cloud;

/// The cover a pixel needs to be whole: less is thin.
pub const FULL_COVER: f32 = 0.95;
/// The cover at and below which a pixel is wholly a hole (what is
/// behind shows through as much as they do).
pub const HOLLOW: f32 = 0.6;
/// A Gaussian's long axis over its short on the screen where it starts to
/// count as a sliver.
pub const SLIVER_FROM: f32 = 2.5;
/// Where it is all sliver.
pub const SLIVER_TO: f32 = 5.0;
/// How much further than what the picture's own camera saw about there a
/// surface must be to have been hidden from it, a share of that depth.
pub const EXPOSED_DEPTH: f32 = 0.05;
/// How much the share a pixel's slivers draw counts.
pub const SLIVER_WEIGHT: f32 = 1.0;
/// How much a pixel the picture never showed counts.
pub const EXPOSED_WEIGHT: f32 = 0.25;
/// How much a pixel the picture never showed counts where it is coloured
/// as what hid it from the picture (a ghost of it smeared behind).
pub const GHOST_WEIGHT: f32 = 1.0;
/// How far about a surface the picture never showed its colour is looked
/// for in what the picture did show of the surface around it, a share of
/// the picture's width.
pub const GHOST_REACH: f32 = 0.06;
/// How many taps that look reads.
const GHOST_TAPS: i32 = 24;
/// How far in from the frame's edge a hole counts more, a share of the
/// frame: holes growing in from the edges are the scene running out.
pub const EDGE_REACH: f32 = 0.1;
/// How much more a hole counts at the very edge.
pub const EDGE_WEIGHT: f32 = 1.0;
/// How far a pixel's colour must be from the nearest the picture's own
/// camera saw of that surface (any channel's, 0 to 1) to start to count as
/// changed.
pub const CHANGE_FROM: f32 = 0.08;
/// Where it is wholly changed.
pub const CHANGE_TO: f32 = 0.25;
/// How much a changed pixel counts.
pub const CHANGE_WEIGHT: f32 = 1.0;
/// How much a hole costs where the blurred picture behind it misses
/// nothing (smooth sky, mist): a share of [`HOLE_WEIGHT`].
pub const HOLE_FLOOR: f32 = 0.2;
/// How much a hole costs where the blurred picture misses the most.
pub const HOLE_WEIGHT: f32 = 3.0;
/// How far across the blur a hole is judged against reaches, a share of
/// the picture's width (as the backdrop's,
/// [`super::super::skybox::BLUR`]).
pub const HOLE_BLUR: f32 = super::super::skybox::BLUR;
/// How many taps that blur reads.
const HOLE_TAPS: i32 = 24;
/// How far the picture's colour about a hole must be from its blur (any
/// channel's) to start to count as detail the backdrop misses.
pub const DETAIL_FROM: f32 = 0.02;
/// Where a hole costs wholly [`HOLE_WEIGHT`].
pub const DETAIL_TO: f32 = 0.08;
/// How far the camera's move may shift a surface nearer than the middle
/// depth on the screen (a share of the frame's width) before it starts to
/// count: near things sweeping across show the scene is only a shell.
pub const PARALLAX_FROM: f32 = 0.12;
/// Where it counts wholly.
pub const PARALLAX_TO: f32 = 0.35;
/// How much a surface's parallax counts.
pub const PARALLAX_WEIGHT: f32 = 0.5;
/// How much more than the frame's edge its middle weighs.
pub const MIDDLE_WEIGHT: f32 = 0.5;
/// How far the middle's weight reaches, a share of the frame.
pub const MIDDLE_SPREAD: f32 = 0.25;
/// How much more a subject weighs (each, where it shows).
pub const SUBJECT_WEIGHT: f32 = 1.0;
/// How far a subject's weight reaches, a share of the frame.
pub const SUBJECT_SPREAD: f32 = 0.1;
/// How far the Story tab tints a wholly bad pixel orange.
pub const TINT: f32 = 0.75;
/// The most subjects weighed.
pub const SUBJECTS_MOST: usize = 4;
/// The pixels across and down a workgroup adds up (`quality.wgsl`).
const GROUP: u32 = 16;
/// The marks' format.
const MARKS: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The measure's maths as the shaders read them: its constants, how much
/// of a sliver a Gaussian is and how bad a pixel is.
pub fn wgsl() -> String {
    let consts = [
        ("FULL_COVER", FULL_COVER),
        ("HOLLOW", HOLLOW),
        ("SLIVER_FROM", SLIVER_FROM),
        ("SLIVER_TO", SLIVER_TO),
        ("EXPOSED_DEPTH", EXPOSED_DEPTH),
        ("SLIVER_WEIGHT", SLIVER_WEIGHT),
        ("EXPOSED_WEIGHT", EXPOSED_WEIGHT),
        ("CHANGE_FROM", CHANGE_FROM),
        ("CHANGE_TO", CHANGE_TO),
        ("CHANGE_WEIGHT", CHANGE_WEIGHT),
        ("EDGE_REACH", EDGE_REACH),
        ("EDGE_WEIGHT", EDGE_WEIGHT),
        ("GHOST_WEIGHT", GHOST_WEIGHT),
        ("GHOST_REACH", GHOST_REACH),
        ("HOLE_FLOOR", HOLE_FLOOR),
        ("HOLE_WEIGHT", HOLE_WEIGHT),
        ("PARALLAX_FROM", PARALLAX_FROM),
        ("PARALLAX_TO", PARALLAX_TO),
        ("PARALLAX_WEIGHT", PARALLAX_WEIGHT),
        ("HOLE_BLUR", HOLE_BLUR),
        ("DETAIL_FROM", DETAIL_FROM),
        ("DETAIL_TO", DETAIL_TO),
        ("MIDDLE_WEIGHT", MIDDLE_WEIGHT),
        ("MIDDLE_SPREAD", MIDDLE_SPREAD),
        ("SUBJECT_WEIGHT", SUBJECT_WEIGHT),
        ("SUBJECT_SPREAD", SUBJECT_SPREAD),
    ];
    let mut out: String = (consts.iter())
        .map(|(name, v)| format!("const {name}: f32 = {v:?};\n"))
        .collect();
    out.push_str(&format!(
        "const HOLE_TAPS: i32 = {HOLE_TAPS};\nconst GHOST_TAPS: i32 = {GHOST_TAPS};\n"
    ));
    out.push_str(MATHS);
    out
}

/// See [`wgsl`]: `sliver_of` from a Gaussian's conic (its projected
/// spread's inverse) and the widening it is drawn with; `quality_bad` from
/// a pixel's sums and whether it shows what the picture never did.
const MATHS: &str = r"
fn sliver_of(conic: vec3<f32>, widen: f32) -> f32 {
    let det = conic.x * conic.z - conic.y * conic.y;
    if det <= 0.0 {
        return 0.0;
    }
    let a = conic.z / det;
    let b = -conic.y / det;
    let c = conic.x / det;
    let m = 0.5 * (a + c);
    let d = sqrt(max(0.25 * (a - c) * (a - c) + b * b, 0.0));
    let floor = max(widen, 1e-6);
    let long = max(m + d - widen, 0.0) + floor;
    let short = max(m - d - widen, 0.0) + floor;
    return smoothstep(SLIVER_FROM, SLIVER_TO, sqrt(long / short));
}

fn quality_bad(s: vec4<f32>, seen: vec3<f32>, detail: f32, edge: f32) -> f32 {
    let cover = clamp(s.a, 0.0, 1.0);
    let thin = 1.0 - smoothstep(HOLLOW, FULL_COVER, cover);
    let sliver = clamp(s.y, 0.0, 1.0);
    let exposed = mix(EXPOSED_WEIGHT, GHOST_WEIGHT, seen.y) * seen.x;
    let shown = exposed + CHANGE_WEIGHT * seen.y * (1.0 - seen.x) + PARALLAX_WEIGHT * seen.z;
    let hole = HOLE_WEIGHT * edge * mix(HOLE_FLOOR, 1.0, detail);
    return clamp(hole * thin + SLIVER_WEIGHT * sliver + shown * cover, 0.0, 1.0);
}
";

/// A camera as `quality.wgsl` reads it (its `Lens`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Lens {
    rows: [[f32; 4]; 3],
    k: [f32; 4],
}

impl Lens {
    fn of(c: &SplatCamera) -> Lens {
        Lens {
            rows: c.rows,
            k: c.k,
        }
    }
}

/// What the frame is weighed by (`quality.wgsl`'s `Weigh`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Weigh {
    size: [u32; 4],
    subjects: [[f32; 4]; SUBJECTS_MOST],
    now: Lens,
    rest: Lens,
    flat: [f32; 4],
}

/// What the Story tab's viewer asks the GPU to measure of a scene's
/// Gaussians `cloud` with its `subjects`: answered once ([`Answer`], by
/// its `id`), where they are all sent over.
#[derive(Clone, Debug)]
pub struct Ask {
    /// Tells its answer.
    pub id: u64,
    /// The Gaussians.
    pub cloud: Arc<Cloud>,
    /// Their scene's subjects, the picture's shares.
    pub subjects: Vec<[f32; 2]>,
    /// What is measured.
    pub what: Asked,
}

/// What an [`Ask`] measures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Asked {
    /// The bad share at the camera ([`Measurer::score`]), each pixel's
    /// marked.
    Score(Orbit),
    /// The limits at the move in ([`Measurer::sweep`]).
    Sweep(f32),
}

/// What was measured for an [`Ask`] of `id`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    /// The ask's.
    pub id: u64,
    /// What was measured.
    pub measured: Measured,
}

/// What was measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Measured {
    /// The bad share.
    Score(f32),
    /// The limits, and how long they took.
    Limits(Limits, Duration),
}

/// `camera` measuring slivers as it draws.
pub fn measuring(mut camera: SplatCamera) -> SplatCamera {
    camera.widen[1] = 1.0;
    camera
}

/// The Story tab's camera `o` as the Gaussians' camera moved by hand.
pub fn free_of(o: Orbit) -> Free {
    Free {
        yaw: o.yaw.to_radians(),
        pitch: o.pitch.to_radians(),
        pan: o.pan,
        dolly: o.dolly,
    }
}

/// `cloud`'s camera at `o` as the measure draws it: the whole picture at
/// zoom 1 (as the Story tab's viewer frames it), into a texture at the
/// resolution the Gaussians were made at, measuring slivers.
pub fn camera(cloud: &Cloud, o: Orbit) -> SplatCamera {
    let extent = [1.0; 2];
    let made = (cloud.made_at).map(|v| v.max(1) as f32 / super::super::scenes::MARGIN);
    let window = (made[0].round() as u32, made[1].round() as u32);
    measuring(free_shot(cloud, free_of(o), (extent, window)))
}

/// Where `camera` shows `cloud`'s `subjects` (the picture's shares, at
/// their depth), its frame's shares, and whether it does (1, else 0).
fn subjects_seen(cloud: &Cloud, camera: &SplatCamera, subjects: &[[f32; 2]]) -> [[f32; 4]; 4] {
    let mut seen = [[0.0; 4]; SUBJECTS_MOST];
    for (k, s) in subjects.iter().take(SUBJECTS_MOST).enumerate() {
        let z = subject_depth(cloud, *s);
        let p = [0, 1].map(|i| (s[i] - 0.5) / cloud.focal[i].max(1e-6) * z);
        let p = [p[0], p[1], z];
        let r = camera.rows;
        let q = [0, 1, 2].map(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + r[i][3]);
        if q[2] > 1e-3 {
            let at = [0, 1].map(|i| {
                (camera.k[i] * q[i] / q[2] + camera.k[2 + i]) / camera.size[i].max(1) as f32
            });
            seen[k] = [at[0], at[1], 1.0, 0.0];
        }
    }
    seen
}

/// A texture of `size` in `format` used as `usage`, and its view.
fn texture(
    device: &wgpu::Device,
    (format, usage): (wgpu::TextureFormat, wgpu::TextureUsages),
    size: (u32, u32),
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom splats quality"),
        size: wgpu::Extent3d {
            width: size.0.max(1),
            height: size.1.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// What a frame of `size` is measured in: the picture's own camera's depth
/// (for which scene, and that camera), each pixel's bad share, the parts
/// added up and read back.
struct Frame {
    size: (u32, u32),
    rest: (wgpu::Texture, wgpu::TextureView),
    rest_colour: (wgpu::Texture, wgpu::TextureView),
    rested: Option<(u64, SplatCamera)>,
    marks: (wgpu::Texture, wgpu::TextureView),
    parts: wgpu::Buffer,
    back: wgpu::Buffer,
}

/// Measures a scene's Gaussians' quality on the GPU: a stage of its own,
/// what adds the frame up, the frame's weights, what a frame is measured
/// in (made anew for another size; how many times so far).
pub struct Measurer {
    stage: SplatStage,
    reduce: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    weigh: wgpu::Buffer,
    frame: Option<Frame>,
    generation: u64,
}

/// A compute texture's place in a layout (unfiltered).
fn read_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl Measurer {
    /// Its pipelines made on `device`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Measurer {
        let c = wgpu::ShaderStages::COMPUTE;
        let marks = wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: c,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: MARKS,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom splats quality"),
            entries: &[
                uniform_entry(0, c),
                read_entry(1),
                read_entry(2),
                read_entry(3),
                storage_entry(4, false, c),
                marks,
                read_entry(6),
                read_entry(7),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom splats quality"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{}", wgsl(), include_str!("quality.wgsl")).into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom splats quality"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        Measurer {
            stage: SplatStage::new(device, queue),
            reduce: compute(device, (&pipeline_layout, &module), "reduce"),
            layout,
            weigh: buffer(
                device,
                "jodeldiplom splats quality weights",
                std::mem::size_of::<Weigh>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            frame: None,
            generation: 0,
        }
    }

    /// Each pixel's bad share (red, 0 to 1) in the frame measured last, the
    /// whole picture at zoom 1 as the Story tab's viewer frames it (none:
    /// none measured yet).
    pub fn marks(&self) -> Option<&wgpu::TextureView> {
        self.frame.as_ref().map(|f| &f.marks.1)
    }

    /// The colour drawn last, its sums and the marks, for reading them
    /// back.
    pub fn drawn(&self) -> Option<[&wgpu::Texture; 3]> {
        Some([
            self.stage.texture()?,
            self.stage.sums_texture()?,
            &self.frame.as_ref()?.marks.0,
        ])
    }

    /// Changes whenever [`Measurer::marks`] does.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// What a frame of `size` is measured in, made anew for another size.
    fn frame(&mut self, device: &wgpu::Device, size: (u32, u32)) -> &mut Frame {
        if self.frame.as_ref().is_none_or(|f| f.size != size) {
            let groups = u64::from(size.0.div_ceil(GROUP)) * u64::from(size.1.div_ceil(GROUP));
            let read = wgpu::TextureUsages::TEXTURE_BINDING;
            self.frame = Some(Frame {
                size,
                rest: texture(
                    device,
                    (super::gpu::DEPTH, read | wgpu::TextureUsages::COPY_DST),
                    size,
                ),
                rest_colour: texture(
                    device,
                    (super::gpu::FORMAT, read | wgpu::TextureUsages::COPY_DST),
                    size,
                ),
                rested: None,
                marks: texture(
                    device,
                    (
                        MARKS,
                        read | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    ),
                    size,
                ),
                parts: buffer(
                    device,
                    "jodeldiplom splats quality parts",
                    groups * 8,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                ),
                back: buffer(
                    device,
                    "jodeldiplom splats quality back",
                    groups * 8,
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                ),
            });
            self.generation += 1;
        }
        self.frame.as_mut().expect("made")
    }

    /// The share of the frame that is bad (0 to 1, weighed) as the camera
    /// at `o` sees `scene` (all sent over), `cloud`'s Gaussians with its
    /// `subjects` (the picture's shares), each pixel's kept
    /// ([`Measurer::marks`]): drawn, added up and read back, waiting for
    /// the GPU. The picture's own camera is drawn first where it was not
    /// for this scene yet (what it shows is looked up in its depth).
    pub fn score(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, cloud): (&SplatScene, &Cloud),
        subjects: &[[f32; 2]],
        o: Orbit,
    ) -> f32 {
        let gpu = (device, queue);
        let now = camera(cloud, o);
        let rest = camera(cloud, Orbit::default());
        let size = (now.size[0].max(1), now.size[1].max(1));
        self.stage.fit(device, scene);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("jodeldiplom splats quality"),
        });
        let rested = Some((scene.id(), rest));
        if self.frame(device, size).rested != rested {
            self.stage.render(gpu, &mut encoder, scene, &rest);
            let (Some(depth), Some(colour), Some(frame)) = (
                self.stage.depth_texture(),
                self.stage.texture(),
                self.frame.as_mut(),
            ) else {
                return 0.0;
            };
            for (from, to) in [(depth, &frame.rest.0), (colour, &frame.rest_colour.0)] {
                encoder.copy_texture_to_texture(
                    from.as_image_copy(),
                    to.as_image_copy(),
                    from.size(),
                );
            }
            frame.rested = rested;
            // Drawn before the frame's camera is written over it.
            queue.submit([encoder.finish()]);
            encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("jodeldiplom splats quality"),
            });
        }
        self.stage.render(gpu, &mut encoder, scene, &now);
        let Some(frame) = self.frame.as_ref() else {
            return 0.0;
        };
        let depth = self.stage.depth_view();
        let weigh = Weigh {
            size: [size.0, size.1, subjects.len().min(SUBJECTS_MOST) as u32, 0],
            subjects: subjects_seen(cloud, &now, subjects),
            now: Lens::of(&now),
            rest: Lens::of(&rest),
            flat: {
                let flat = free_of(o).flat();
                [flat.centre[0], flat.centre[1], flat.zoom, cloud.middle]
            },
        };
        queue.write_buffer(&self.weigh, 0, bytemuck::bytes_of(&weigh));
        fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom splats quality"),
            layout: &self.layout,
            entries: &[
                entry(0, &self.weigh),
                view(1, self.stage.sums_view()),
                view(2, depth),
                view(3, &frame.rest.1),
                entry(4, &frame.parts),
                view(5, &frame.marks.1),
                view(6, self.stage.view()),
                view(7, &frame.rest_colour.1),
            ],
        });
        let groups = (size.0.div_ceil(GROUP), size.1.div_ceil(GROUP));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jodeldiplom splats quality"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        let bytes = u64::from(groups.0) * u64::from(groups.1) * 8;
        encoder.copy_buffer_to_buffer(&frame.parts, 0, &frame.back, 0, bytes);
        queue.submit([encoder.finish()]);
        let slice = frame.back.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| ());
        if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            return 0.0;
        }
        let (bad, all) = match slice.get_mapped_range() {
            Ok(mapped) => (mapped.as_chunks::<8>().0.iter()).fold((0.0, 0.0), |(b, a), p| {
                let v =
                    |k: usize| f64::from(f32::from_le_bytes([p[k], p[k + 1], p[k + 2], p[k + 3]]));
                (b + v(0), a + v(4))
            }),
            Err(_) => (0.0, 0.0),
        };
        frame.back.unmap();
        if all > 0.0 {
            (bad / all) as f32
        } else {
            0.0
        }
    }

    /// What `ask` asks of `scene` (its Gaussians, all sent over), measured.
    pub fn answer(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        scene: &SplatScene,
        ask: &Ask,
    ) -> Answer {
        let of = (scene, ask.cloud.as_ref());
        let measured = match ask.what {
            Asked::Score(o) => Measured::Score(self.score(gpu, of, &ask.subjects, o)),
            Asked::Sweep(dolly) => {
                let (limits, took) = self.sweep(gpu, of, &ask.subjects, dolly);
                Measured::Limits(limits, took)
            }
        };
        Answer {
            id: ask.id,
            measured,
        }
    }

    /// How far the Story tab's camera may move each way with `scene`
    /// (`cloud`'s Gaussians, all sent over; its `subjects`) moved in by
    /// `dolly`, and how long finding it took.
    pub fn sweep(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        (scene, cloud): (&SplatScene, &Cloud),
        subjects: &[[f32; 2]],
        dolly: f32,
    ) -> (Limits, Duration) {
        let started = Instant::now();
        let limits =
            story_limits::sweep(&mut |o| self.score(gpu, (scene, cloud), subjects, o), dolly);
        (limits, started.elapsed())
    }
}
