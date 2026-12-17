//! The queue's preview of a scene's Gaussians
//! ([`crate::core::prep::SplatPreview`]): the Story tab's viewer's frame
//! of them ([`super::viewer::drawn`]) at its preview camera
//! ([`PREVIEW_CAMERA`]: from above and aside, pulled back, the picture
//! behind them), drawn off screen ([`Offscreen`]: the window's passes) the
//! moment a maker has made them ([`draw`]), or, for a story made in an
//! earlier run, once as the queue is told of it
//! (`crate::work::scenes::fixed_preview`).
//!
//! It is drawn on the story worker's thread ([`SplatPreviews`]), from what
//! that holds in memory right after making them ([`Splatted`]: the
//! picture, the Gaussians), read from their files only for a story made
//! before; the window's backdrop draws only what it shows, and its own
//! Gaussians are read from those files. The worker's device is its own, opened on the
//! first preview and kept; its frame is small (twice a told picture's
//! width) and drawn between two pictures of a model's turn, while the
//! model waits (its working buffers let go), so the two never take the
//! card at once; what the frame sent over is let go once it is read back.

use std::sync::Arc;

use super::splats::gpu::SplatStage;
use super::splats::quality::Measurer;
use super::{BackdropFrame, Cue, Visualiser};
use crate::core::prep::SPLAT_PREVIEW_WIDTH;
use crate::core::story_limits::Limits;
use crate::core::story_tab::{StoryTab, PREVIEW_CAMERA};
use crate::gui::present::Offscreen;
use crate::work::scenes::limits::{self, Measuring};
use crate::work::scenes::{cloud, clouds, Ready, Splatted, Story};

/// The size a preview of a picture of `size` is drawn at: the picture's
/// shape, [`SPLAT_PREVIEW_WIDTH`] across.
pub fn size_of((w, h): (u32, u32)) -> (u32, u32) {
    let height = u64::from(SPLAT_PREVIEW_WIDTH) * u64::from(h) / u64::from(w.max(1));
    (SPLAT_PREVIEW_WIDTH, (height as u32).max(1))
}

/// The scene `made` as the Story tab's viewer draws it at
/// [`PREVIEW_CAMERA`], its holes not marked (the picture behind them), as
/// a frame of its own ([`size_of`] its picture); the frame read back. An
/// error where its Gaussians cannot be drawn (none in front of the
/// camera, or more than the device holds): no picture is passed off as
/// them. What it sent over is let go after.
pub fn draw(gpu: &mut Offscreen, made: &Splatted<'_>) -> Result<image::RgbaImage, String> {
    let window = size_of(made.picture.dimensions());
    let drawn = clouds::drawn_of(made.maker, made.splats);
    let cloud = Arc::new(cloud::cloud(&drawn).ok_or("no Gaussians in front of the camera")?);
    let ready = Ready::flat((0.0, 0.0), made.picture);
    let story = Arc::new(Story::new(
        std::slice::from_ref(&made.splats.picture),
        vec![ready],
    ));
    let tab = StoryTab {
        camera: PREVIEW_CAMERA,
        ..StoryTab::default()
    };
    let shown = (made.maker, Some(&cloud), None);
    let scene = super::viewer::scene_frame(&tab, (&story, 0), shown, window);
    let frame = BackdropFrame {
        scene: Some(scene),
        ..Visualiser::default().step(&Cue::default(), window, 0.0)
    };
    // The Gaussians go over a share a frame, drawn from once all are
    // there: frames enough for them, and one more.
    let shares = std::mem::size_of_val(&cloud.splats[..]) / super::splats::gpu::SHARE + 2;
    for _ in 0..shares {
        gpu.set_backdrop(Some(&frame), window.0, window.1);
    }
    let from_gaussians = gpu.scene_from_gaussians();
    let words = from_gaussians.then(|| gpu.show_frame(window.0, window.1));
    gpu.set_backdrop(None, window.0, window.1);
    let words = words.ok_or("more Gaussians than the device holds")??;
    let pixels = words
        .iter()
        .flat_map(|&p| [(p >> 16) as u8, (p >> 8) as u8, p as u8, 255])
        .collect();
    image::RgbaImage::from_raw(window.0, window.1, pixels).ok_or_else(|| "a short frame".into())
}

/// The story worker's previews of its scenes' Gaussians, and their limits
/// measured ([`SplatPreviews::measure`]): its own device, opened on the
/// first ([`Offscreen`]) and kept; where that fails, why, said once in the
/// trace and no preview drawn nor limits measured again this run.
#[derive(Default)]
pub struct SplatPreviews {
    gpu: Option<Result<Offscreen, String>>,
}

impl SplatPreviews {
    /// The device, opened the first time.
    fn gpu(&mut self) -> Result<&mut Offscreen, String> {
        let gpu = self.gpu.get_or_insert_with(|| {
            let opened = Offscreen::new(false);
            if let Err(why) = &opened {
                crate::trace::note(format_args!("story: no previews of the Gaussians: {why}"));
            }
            opened
        });
        gpu.as_mut().map_err(|why| why.clone())
    }

    /// `what`'s limits, measured on the device as the Story tab's Measure
    /// measures them ([`Measurer::sweep`]) with the camera at karaoke's
    /// move in ([`limits::DOLLY`]): its Gaussians as the backdrop
    /// draws them sent over, measured, and let go with what measured them
    /// (nothing is held on the card between two scenes, the model's turn
    /// going on beside it). An error where they cannot be (no device, none
    /// in front of the camera, more than the device holds).
    pub fn measure(&mut self, what: &Measuring<'_>) -> Result<Limits, String> {
        let (device, queue) = self.gpu()?.gpu();
        let drawn = clouds::drawn_of(what.maker, what.splats);
        let cloud = Arc::new(cloud::cloud(&drawn).ok_or("no Gaussians in front of the camera")?);
        let mut stage = SplatStage::new(device, queue);
        let mut held =
            (stage.hold(device, None, &cloud)).ok_or("more Gaussians than the device holds")?;
        while !held.ready() {
            held.send(queue);
        }
        let mut measurer = Measurer::new(device, queue);
        let (measured, _) = measurer.sweep(
            (device, queue),
            (&held, &cloud),
            what.subjects,
            limits::DOLLY,
        );
        drop((measurer, held, stage));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        Ok(measured)
    }

    /// `made`'s preview ([`draw`]); none where it cannot be drawn (why
    /// noted in the trace).
    pub fn preview(&mut self, made: &Splatted<'_>) -> Option<image::RgbaImage> {
        let gpu = self.gpu().ok()?;
        let drawn = draw(gpu, made);
        if let Err(why) = &drawn {
            let (who, n) = (made.maker.label(), made.index + 1);
            crate::trace::note(format_args!("story: {who}'s scene {n}: no preview: {why}"));
        }
        drawn.ok()
    }
}
