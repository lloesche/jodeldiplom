//! The depth of the scene the Gaussians show, read on the processor at a
//! few of the window's points ([`DepthProbe`]): where a ball placed in the
//! scene lands. Each frame that asks copies the depth's texels under its
//! points (a few bytes, never the whole texture) into a buffer of its own
//! and reads it once the GPU is done, a frame or two later, without
//! waiting ([`Depths`]); up to [`IN_FLIGHT`] asks at once, more skipped.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use super::view::SceneCamera;

/// The most points read at once.
pub const PROBES: usize = 64;
/// The most asks on their way back at once.
pub const IN_FLIGHT: usize = 3;

/// The bytes of a depth texel (`R32Float`).
const TEXEL: u64 = 4;

/// The depths read at some of the window's points.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Depths {
    /// The points asked for, the window's pixels.
    pub at: Vec<[f32; 2]>,
    /// How far ahead the surface seen at each is, metres along the
    /// camera's view (0: nothing there).
    pub depth: Vec<f32>,
}

/// Where an ask's buffer is: on its way, mapped, or not to be mapped.
const WAITING: u8 = 0;
const MAPPED: u8 = 1;
const FAILED: u8 = 2;

/// An ask on its way back: its buffer, the points asked, and where the
/// buffer's mapping is (set by wgpu's callback).
struct Asked {
    buffer: wgpu::Buffer,
    at: Vec<[f32; 2]>,
    state: Arc<AtomicU8>,
}

/// Reads the depth's texels at a few points a frame, a frame or more late.
#[derive(Default)]
pub struct DepthProbe {
    free: Vec<wgpu::Buffer>,
    asked: Vec<Asked>,
    last: Option<Depths>,
}

impl DepthProbe {
    /// The depths read last, the asks the GPU is done with read first
    /// (none: none read yet, or none since the scene went).
    pub fn depths(&mut self) -> Option<&Depths> {
        self.collect();
        self.last.as_ref()
    }

    /// The asks the GPU is done with read (the newest kept); then, where
    /// there is a `camera` (else what was read is let go) and a buffer
    /// free, the texels of `depth` under the window's points `at` (the
    /// first [`PROBES`] of them) copied and sent by `queue`, read once
    /// they are back.
    pub fn ask(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        depth: &wgpu::Texture,
        camera: Option<&SceneCamera>,
        at: &[[f32; 2]],
    ) {
        self.collect();
        let Some(camera) = camera else {
            self.last = None;
            return;
        };
        if at.is_empty() || self.asked.len() >= IN_FLIGHT {
            return;
        }
        let at = &at[..at.len().min(PROBES)];
        let buffer = self.free.pop().unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("jodeldiplom splat depths"),
                size: PROBES as u64 * TEXEL,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let (w, h) = (depth.width(), depth.height());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("jodeldiplom splat depths"),
        });
        for (i, &p) in at.iter().enumerate() {
            let t = camera.to_texture(p);
            let texel = |v: f32, side: u32| (v.max(0.0) as u32).min(side - 1);
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: depth,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: texel(t[0], w),
                        y: texel(t[1], h),
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * TEXEL,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit([encoder.finish()]);
        let state = Arc::new(AtomicU8::new(WAITING));
        let told = Arc::clone(&state);
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            told.store(if r.is_ok() { MAPPED } else { FAILED }, Ordering::Release);
        });
        self.asked.push(Asked {
            buffer,
            at: at.to_vec(),
            state,
        });
    }

    /// The asks whose buffers are mapped read, in the order asked (the
    /// newest read kept), their buffers free again.
    fn collect(&mut self) {
        let mut waiting = Vec::with_capacity(self.asked.len());
        for asked in std::mem::take(&mut self.asked) {
            match asked.state.load(Ordering::Acquire) {
                WAITING => waiting.push(asked),
                MAPPED => {
                    let n = asked.at.len();
                    let read = {
                        let slice = asked.buffer.slice(..);
                        let mapped = slice.get_mapped_range();
                        mapped.ok().map(|bytes| {
                            (bytes[..n * TEXEL as usize].as_chunks::<4>().0.iter())
                                .map(|&b| f32::from_le_bytes(b))
                                .collect()
                        })
                    };
                    asked.buffer.unmap();
                    if let Some(depth) = read {
                        self.last = Some(Depths {
                            at: asked.at,
                            depth,
                        });
                    }
                    self.free.push(asked.buffer);
                }
                _ => self.free.push(asked.buffer),
            }
        }
        self.asked = waiting;
    }
}
