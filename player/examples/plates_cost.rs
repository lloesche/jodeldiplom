//! What the menus' felt and clay cost the GPU a frame
//! ([`jodeldiplom::gui::widgets::plate`]): a dense screen of them, drawn
//! as the window draws them (a primitive a widget, [`plate::primitive`],
//! each its own draw of the one pipeline, in its own viewport), timed by
//! the GPU's timestamps round the pass. The screen, at the look's sizes
//! and with the widgets' own make: the felt ground over the window
//! ([`Sheet::Ground`]), the list's panel and the right column's
//! ([`Sheet::Panel`]) with two cards on it ([`Sheet::Card`]), the tabs'
//! felt track with the shown tab's stitched patch, a hovered tab, a screenful of rows (one selected with its bead, one
//! under the pointer), 12 muted clay chips and 6 clay buttons (accent and
//! muted; one under the pointer, one pressed), three tracks with their
//! fills and a thumb, and the bottom bar ([`Sheet::Bar`]); then the ground
//! alone, and the screen without it. Each the median, the 99th percentile
//! and the worst of its frames, at `W × H` pixels at `SCALE` pixels a
//! point.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example plates_cost -- [FRAMES] [--size W H SCALE]
//! ```
//!
//! 300 frames by default (the first 20 not counted), at 3024 × 1964 at
//! scale 2 (a 16-inch MacBook Pro's screen). The GPU must write timestamps
//! (Vulkan, Metal on Apple's chips).

use iced::widget::shader::{Pipeline as _, Primitive as _, Viewport};
use iced::{Color, Point, Rectangle, Size};
use jodeldiplom::gui::look::{self, height, radius, space};
use jodeldiplom::gui::metrics;
use jodeldiplom::gui::widgets::felt::Sheet;
use jodeldiplom::gui::widgets::plate::gpu::{Pipeline, Plates};
use jodeldiplom::gui::widgets::plate::{self, Clay, Felt, Piece};

/// A widget's plates: its pieces, in the window's points.
type Widget = Vec<Piece>;

/// A rectangle at `x`, `y`, `w` × `h` points.
fn rect(x: f32, y: f32, w: f32, h: f32) -> Rectangle {
    Rectangle::new(Point::new(x, y), Size::new(w, h))
}

/// A dense screen of the menus, `size` points, widget by widget.
fn screen(size: Size, ground: bool) -> Vec<Widget> {
    let mut widgets = Vec::new();
    if ground {
        widgets.push(vec![Sheet::Ground.piece(rect(
            0.0,
            0.0,
            size.width,
            size.height,
        ))]);
    }
    let edge = metrics::MARGIN;
    let top = metrics::header(size.height);
    let bar = metrics::band(size.height);
    let body = size.height - top - metrics::spectrum(size.height) - bar - edge;
    let pane = size.width * 0.62;
    let right = rect(
        edge + pane + metrics::GAP,
        top,
        size.width - pane - metrics::GAP - 2.0 * edge,
        body,
    );
    widgets.push(vec![Sheet::Panel.piece(rect(edge, top, pane, body))]);
    widgets.push(vec![Sheet::Panel.piece(right)]);
    for i in 0..2 {
        let y = right.y + space::L + i as f32 * 200.0;
        widgets.push(vec![Sheet::Card.piece(rect(
            right.x + space::L,
            y,
            right.width - 2.0 * space::L,
            180.0,
        ))]);
    }
    // The tabs: the felt track, the shown tab's stitched patch, a hovered
    // tab.
    let track = rect(edge, space::S, 640.0, metrics::tabs(size.height));
    let tab = |i: f32| {
        rect(
            track.x + 3.0 + i * 128.0,
            track.y + 3.0,
            122.0,
            track.height - 6.0,
        )
    };
    widgets.push(vec![
        Felt::new(track, radius::PANEL, look::panel())
            .height(0.5)
            .piece(),
        Felt::new(tab(2.0), radius::PANEL, look::alpha(look::raised(), 0.6)).piece(),
        Felt::new(tab(0.0), radius::PANEL, look::raised())
            .height(0.75)
            .stitch(look::accent())
            .piece(),
    ]);
    // The rows: as many as the list's panel shows.
    let rows = ((body - 2.0 * space::L) / height::ROW) as usize;
    for i in 0..rows {
        let r = rect(
            edge + space::L,
            top + space::L + i as f32 * height::ROW,
            pane - 2.0 * space::L,
            height::ROW,
        );
        match i {
            3 => widgets.push(vec![
                Felt::new(r, radius::CONTROL, look::selection())
                    .height(0.75)
                    .piece(),
                Felt::new(
                    rect(r.x + space::XS, r.center_y() - 5.0, 10.0, 10.0),
                    radius::PILL,
                    look::accent(),
                )
                .height(0.6)
                .piece(),
            ]),
            7 => widgets.push(vec![Felt::new(r, radius::CONTROL, look::raised()).piece()]),
            _ => {}
        }
    }
    // The chips and the buttons, in the cards.
    for i in 0..12 {
        let r = rect(
            right.x + 2.0 * space::L + (i % 4) as f32 * 110.0,
            right.y + 2.0 * space::L + (i / 4) as f32 * (height::CHIP + space::S),
            100.0,
            height::CHIP,
        );
        widgets.push(vec![Clay::new(r, radius::PILL, look::clay())
            .height(0.4)
            .hover(if i == 5 { 1.0 } else { 0.0 })
            .glow(look::glow(0.12))
            .piece()]);
    }
    for i in 0..6 {
        let r = rect(
            right.x + 2.0 * space::L + (i % 3) as f32 * 160.0,
            right.y + space::L + 220.0 + (i / 3) as f32 * (height::CONTROL + space::S),
            150.0,
            height::CONTROL,
        );
        let fill = if i % 3 == 0 {
            look::accent()
        } else {
            look::clay()
        };
        widgets.push(vec![Clay::new(r, radius::PILL, fill)
            .hover(if i == 1 { 1.0 } else { 0.0 })
            .press(if i == 4 { 1.0 } else { 0.0 })
            .glow(if i == 1 {
                look::glow(0.45)
            } else {
                Color::TRANSPARENT
            })
            .piece()]);
    }
    // The tracks.
    for i in 0..3 {
        let y = right.y + 480.0 + i as f32 * 2.0 * height::TRACK;
        let w = right.width - 4.0 * space::L;
        let line = rect(right.x + 2.0 * space::L, y, w, 6.0);
        let mut track = vec![
            Felt::new(line, radius::PILL, look::thread())
                .height(-0.5)
                .piece(),
            Felt::new(rect(line.x, y, w * 0.6, 6.0), radius::PILL, look::accent())
                .height(0.2)
                .piece(),
        ];
        if i == 0 {
            track.push(
                Clay::new(
                    rect(line.x + w * 0.6 - 9.0, y - 6.0, 18.0, 18.0),
                    radius::PILL,
                    look::thumb(),
                )
                .piece(),
            );
        }
        widgets.push(track);
    }
    // The bottom bar.
    widgets.push(vec![Sheet::Bar.piece(rect(
        0.0,
        size.height - bar,
        size.width,
        bar,
    ))]);
    widgets
}

/// The GPU's milliseconds for each of `frames` frames of `widgets`.
fn time(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    pipeline: &mut Pipeline,
    target: &wgpu::TextureView,
    (width, height, scale): (u32, u32, f32),
    widgets: &[Widget],
    frames: usize,
) -> Vec<f64> {
    let window = rect(0.0, 0.0, width as f32 / scale, height as f32 / scale);
    let viewport = Viewport::with_physical_size(
        Size::new(width, height),
        iced::advanced::renderer::Scale {
            window: scale,
            application: 1.0,
        },
    );
    let set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("plates cost"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("plates cost"),
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("plates cost"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let period = f64::from(queue.get_timestamp_period());
    let mut times = Vec::with_capacity(frames);
    for _ in 0..frames {
        let drawn: Vec<(Rectangle, Plates)> = widgets
            .iter()
            .filter_map(|w| plate::primitive(&window, w))
            .collect();
        for (bounds, plates) in &drawn {
            plates.prepare(pipeline, device, queue, bounds, &viewport);
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("plates cost"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                    query_set: &set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (bounds, plates) in &drawn {
                let b = *bounds * scale;
                pass.set_viewport(b.x, b.y, b.width, b.height, 0.0, 1.0);
                plates.draw(pipeline, &mut pass);
            }
        }
        encoder.resolve_query_set(&set, 0..2, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &back, 0, 16);
        queue.submit([encoder.finish()]);
        pipeline.trim();
        let slice = back.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| ());
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU done");
        {
            let mapped = slice.get_mapped_range().expect("the timestamps");
            let t: &[u64] = bytemuck::cast_slice(&mapped);
            times.push(t[1].saturating_sub(t[0]) as f64 * period / 1e6);
        }
        back.unmap();
    }
    times
}

/// The median, 99th percentile and worst of `times` past the first `skip`.
fn summary(times: &[f64], skip: usize) -> (f64, f64, f64) {
    let mut t = times[skip.min(times.len())..].to_vec();
    t.sort_by(f64::total_cmp);
    let at = |q: f64| t[((t.len() - 1) as f64 * q).round() as usize];
    (at(0.5), at(0.99), at(1.0))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let frames = args
        .first()
        .and_then(|a| a.parse().ok())
        .unwrap_or(300usize);
    let (width, height, scale) = match args.iter().position(|a| a == "--size") {
        Some(i) => (
            args[i + 1].parse().expect("W"),
            args[i + 2].parse().expect("H"),
            args[i + 3].parse().expect("SCALE"),
        ),
        None => (3024u32, 1964u32, 2.0f32),
    };
    let adapter = jodel_gpu::chosen().adapter.clone().expect("a GPU");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("plates cost"),
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .expect("a device that writes timestamps");
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let mut pipeline = Pipeline::made(&device, &queue, format);
    let target = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("plates cost"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    println!(
        "{} ({:?}), {width} x {height} at scale {scale}, {frames} frames",
        info.name, info.backend
    );
    let points = Size::new(width as f32 / scale, height as f32 / scale);
    let screen_all = screen(points, true);
    let pieces: usize = screen_all.iter().map(Vec::len).sum();
    for (name, widgets) in [
        ("screen", screen_all.clone()),
        ("ground alone", screen_all[..1].to_vec()),
        ("screen without the ground", screen(points, false)),
    ] {
        let times = time(
            (&device, &queue),
            &mut pipeline,
            &target,
            (width, height, scale),
            &widgets,
            frames,
        );
        let (median, p99, worst) = summary(&times, 20);
        println!(
            "{name:28} {:3} draws  median {median:.3} ms  p99 {p99:.3} ms  worst {worst:.3} ms",
            widgets.len()
        );
    }
    println!("({pieces} pieces in the screen)");
}
