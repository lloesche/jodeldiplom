//! The shaders held to their processor's references, on the GPU: the
//! particles' (every quad of every kind of burst, from its motion's
//! probes: where, how large, how turned, its colour and how much it shows,
//! as it moves: [`moved`]), the stage's liquid (its bulge and wobble, its overfilling,
//! the front's waves and slosh, the shimmer,
//! [`crate::gui::stage::shapes::liquid`]), a string's nearest point (how far,
//! where along, which side, [`crate::gui::stage::shapes::snake`]), every
//! effect's maths ([`super::fx::Spec::reference`]), a shout's pop
//! ([`crate::gui::stage::shapes::glory::label_pop`]), the rays behind
//! the diploma ([`crate::gui::stage::shapes::rays`]) and text turned, the
//! story scenes' maths
//! ([`super::backdrop::scenes::look`]), every theme's shader over the
//! backdrop ([`super::backdrop::theme_shader`]) and the backdrop's smooth
//! read of a texture (a cubic B-spline of its texels,
//! [`super::backdrop::look`]), the menus' plates (their outline, stitches,
//! profile, light, a lit bead's glow and the material's maths, in the
//! menus' shader and the stage's felt and clay's alike,
//! [`super::widgets::plate::shape`]),
//! each worked out by the shader's own functions in a
//! compute pass over the shader as the window composes it, at sample points,
//! against the processor's; and every pipeline the stage, its light and the
//! bursts make, made. Skipped (with a note) without a GPU.

use super::fx::Fx;
use super::particles::{self, moved, Spray, MOTIONS, QUADS};
use super::sparks::TAU;
use super::stage::shapes::{glory, liquid, rays};
use crate::gui::stage::gpu::{Blend, Group, StagePass};
use jodel_testkit::gpu::{gpu, near, run, run_reading};

/// Every pipeline made as the window makes them (the stage's, a group
/// each, over the frame and added into the light; the bursts' likewise)
/// without a fault.
#[test]
fn every_group_compiles() {
    let Some(gpu) = gpu() else {
        return;
    };
    let (device, queue) = &*gpu;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let swatches = super::widgets::plate::gpu::Swatches::new(device, queue);
    for (format, blend) in [
        (wgpu::TextureFormat::Bgra8Unorm, Blend::Over),
        (super::bloom::LIGHT, Blend::Add),
    ] {
        let _stage = StagePass::with(device, &swatches, (format, blend), &Group::all());
        let _bursts = particles::ParticlePass::new(device, format, blend);
    }
    let light = (super::bloom::LIGHT, Blend::Add);
    let _light = StagePass::with(device, &swatches, light, &Group::light());
    let fault = pollster::block_on(scope.pop());
    assert!(fault.is_none(), "{fault:?}");
    assert!(Group::all().len() > 5 + 3, "the effects' groups too");
}

/// Every effect's shader as its processor's ([`super::fx::Reference`]),
/// at its samples, in the stage's shader.
#[test]
fn every_effect_s_shader_is_its_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let source = crate::gui::stage::gpu::every_effect_shader();
    let mut held = 0;
    for fx in Fx::ALL {
        let Some(r) = fx.spec().reference else {
            continue;
        };
        held += 1;
        let ins = (r.samples)();
        let n = ins.len() / r.ins;
        let outs = run(&gpu, &source, r.body, &ins, (n, r.outs));
        let mut shown = 0;
        for k in 0..n {
            let sample = &ins[k * r.ins..(k + 1) * r.ins];
            let want = (r.cpu)(sample);
            let got = &outs[k * r.outs..(k + 1) * r.outs];
            for (g, w) in got.iter().zip(&want) {
                for c in 0..4 {
                    assert!(
                        near(g[c], w[c], r.near.0, r.near.1),
                        "{fx:?} sample {k} ({sample:?}): GPU {got:?}, processor {want:?}"
                    );
                }
            }
            shown += usize::from((r.shows)(&want));
        }
        assert!(shown >= r.least, "{fx:?}: {shown} of {n} show");
    }
    assert!(held >= 7, "{held}");
}

/// The music's uniform as the shaders read it, field by field by the
/// names the effects use (`music.beat.w` the bar's pulse, `music.tempo.y`
/// how sure the grid is, `music.count.x` the beats counted, a stem at its
/// `STEM_` place, ...): each the [`super::fx::Music`] field it says.
#[test]
fn the_music_s_uniform_reads_as_its_fields() {
    use super::fx::Music;
    use jodel_rhythm::stems::Stem;
    let Some(gpu) = gpu() else {
        return;
    };
    let m = Music {
        stems: [0.11, 0.22, 0.33, 0.44],
        level: 0.55,
        progress: 0.66,
        melody: 61.0,
        sung: 62.0,
        singing: 1.0,
        section: 0.77,
        ..Music::steady(13.375, 97.0, 3, 0.88, 0.0)
    };
    let ins = m.uniform().to_vec();
    let source = super::fx::music::wgsl();
    let body = "
    let m = Music(ins[0], ins[1], ins[2], ins[3], ins[4]);
    outs[0] = vec4<f32>(m.beat.x, m.beat.y, m.beat.z, m.beat.w);
    outs[1] = vec4<f32>(m.tempo.x, m.tempo.y, m.tempo.z, m.tempo.w);
    outs[2] = vec4<f32>(m.stems[STEM_BASS], m.stems[STEM_DRUMS], m.stems[STEM_OTHER], m.stems[STEM_VOCALS]);
    outs[3] = vec4<f32>(m.voice.x, m.voice.y, m.voice.z, m.voice.w);
    outs[4] = vec4<f32>(m.count.x, m.count.y, 0.0, 0.0);";
    let outs = run(&gpu, &source, body, &ins, (1, 5));
    let stem = |s: Stem| m.stems[s as usize];
    let want = [
        [m.beat_phase, m.bar_phase, m.beat, m.downbeat],
        [m.tempo, m.sure, m.level, m.progress],
        [Stem::Bass, Stem::Drums, Stem::Other, Stem::Vocals].map(stem),
        [m.melody, m.sung, m.singing, m.section],
        [m.beats, m.bar_beats, 0.0, 0.0],
    ];
    assert_eq!(outs, want);
    assert_eq!(Music::from_uniform(&m.uniform()).uniform(), m.uniform());
}

/// The word slam's taps of the atlas (`slam_cover`) as the processor's
/// ([`super::fx::slam::cover`]), in an atlas of their own: a word's texels
/// and another word's beside them, read in and round the word (between
/// texels, past its edge, inside its letters, its outline's reach).
#[test]
fn the_slam_s_taps_are_their_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let (device, queue) = &*gpu;
    const SIDE: u32 = 32;
    let byte = |x: u32, y: u32| -> u8 {
        if x >= 24 {
            200
        } else if (8..12).contains(&x) {
            255
        } else {
            ((x * 7 + y * 13) % 256) as u8
        }
    };
    let bytes: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| [byte(i % SIDE, i / SIDE), 0, 0, 255])
        .collect();
    let size = wgpu::Extent3d {
        width: SIDE,
        height: SIDE,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom shader check"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(SIDE * 4),
            rows_per_image: Some(SIDE),
        },
        size,
    );
    let view = texture.create_view(&Default::default());
    let rect = [0.0, 0.0, 24.0, 20.0];
    let samples: Vec<[f32; 4]> = (0..2000)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| (f * m).fract();
            [
                fr(0.613) * 30.0,
                fr(0.377) * 24.0,
                0.5 + fr(0.291) * 4.0,
                0.0,
            ]
        })
        .collect();
    let source = format!(
        "
@group(0) @binding(0) var atlas: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;
{}",
        super::fx::slam::cover_wgsl()
    );
    let body = format!(
        "
    let a = ins[i];
    outs[i] = vec4<f32>(slam_cover(a.xy, vec4<f32>({:?}, {:?}, {:?}, {:?}), a.z, {SIDE}.0), 0.0, 0.0);",
        rect[0], rect[1], rect[2], rect[3]
    );
    let outs = run_reading(
        &gpu,
        (&source, &body),
        &samples,
        (samples.len(), 1),
        Some(&view),
    );
    let texel = |x: i32, y: i32| {
        let (x, y) = (x.clamp(0, SIDE as i32 - 1), y.clamp(0, SIDE as i32 - 1));
        f32::from(byte(x as u32, y as u32)) / 255.0
    };
    let mut inside = 0;
    for (s, g) in samples.iter().zip(&outs) {
        let want = super::fx::slam::cover(&texel, (s[0], s[1]), rect, s[2]);
        for c in 0..2 {
            // A GPU's linear filter weighs in steps of 1/256.
            assert!(
                near(g[c], want[c], 6e-3, 0.0),
                "{s:?}: GPU {g:?}, processor {want:?}"
            );
        }
        inside += usize::from(want[0] >= 1.0);
    }
    assert!(inside > 20, "{inside}");
}

/// Every quad of every kind's probes ([`particles::Motion::probes`]: a
/// bubble's, small and large, drifting or not; a word scored's, a step
/// up's, the angels', a jackpot's, confetti, the coins'; a flight's also
/// showing each of its figures alone and all but each) at times through
/// their lives and past them: the shader's quads as they move as the
/// processor's ([`moved`]; the shader never dresses a quad, every dressed
/// look made in felt and clay).
#[test]
fn the_particles_shader_draws_what_sprite_says() {
    let Some(gpu) = gpu() else {
        return;
    };
    // Each probe whole and, where its kind has figures, showing each one
    // alone and all but each one.
    let sprays: Vec<Spray> = MOTIONS
        .iter()
        .flat_map(|m| {
            let of = m.figure_of.map(|(of, _)| of);
            let figures = (0..QUADS).filter_map(|q| of.and_then(|of| of(q))).max();
            let picks: Vec<u32> = (0..figures.map_or(0, |n| n + 1))
                .flat_map(|i| [1 << i, particles::ALL & !(1 << i)])
                .collect();
            m.probes.iter().flat_map(move |&p| {
                let picked = picks
                    .clone()
                    .into_iter()
                    .map(move |shows| Spray { shows, ..p });
                std::iter::once(p).chain(picked)
            })
        })
        .collect();
    let ages = [
        -0.01, 0.0, 0.02, 0.03, 0.05, 0.079, 0.081, 0.1, 0.12, 0.21, 0.25, 0.35, 0.4, 0.44, 0.49,
        0.59, 0.6, 0.8, 0.9, 1.1, 1.2, 1.45, 1.7, 2.0, 2.3, 2.5, 3.1, 3.39, 4.4, 5.9,
    ];
    let mut samples = Vec::new();
    for s in &sprays {
        for &age in &ages {
            for q in 0..QUADS {
                samples.push((*s, q, 10.0 + age));
            }
        }
    }
    let ins: Vec<[f32; 4]> = samples
        .iter()
        .flat_map(|(s, q, t)| {
            let p = s.packed();
            let raw: &[f32] = bytemuck::cast_slice(std::slice::from_ref(&p));
            let whole: &[u32] = &bytemuck::cast_slice(std::slice::from_ref(&p))[12..];
            let halves = |a: u32, b: u32| {
                let h = |v: u32| [(v & 0xFFFF) as f32, (v >> 16) as f32];
                let (a, b) = (h(a), h(b));
                [a[0], a[1], b[0], b[1]]
            };
            [
                [raw[0], raw[1], raw[2], raw[3]],
                [raw[4], raw[5], raw[6], raw[7]],
                [raw[8], raw[9], raw[10], raw[11]],
                // Its quad and the time; what of it shows and its figures lifted
                // (in halves: a float holds each exactly), as the instance's whole
                // numbers carry them.
                [*q as f32, *t, 0.0, 0.0],
                halves(whole[0], whole[1]),
                halves(whole[2], whole[3]),
            ]
        })
        .collect();
    let body = "
    let e = ins[i * 6u + 3u];
    let a = ins[i * 6u + 4u];
    let b = ins[i * 6u + 5u];
    let whole = vec4<u32>(
        u32(a.x) | (u32(a.y) << 16u),
        u32(a.z) | (u32(a.w) << 16u),
        u32(b.x) | (u32(b.y) << 16u),
        u32(b.z) | (u32(b.w) << 16u),
    );
    let sp = sprite_of(ins[i * 6u], ins[i * 6u + 1u], ins[i * 6u + 2u], whole, u32(e.x), e.y);
    outs[i * 3u] = vec4<f32>(sp.at, sp.half);
    outs[i * 3u + 1u] = vec4<f32>(sp.rgb, sp.alpha);
    outs[i * 3u + 2u] = vec4<f32>(f32(sp.look), sp.turn, f32(sp.shows), 0.0);";
    // In runs of at most a dispatch's workgroups.
    let source = particles::shader();
    let each = 32_768;
    let outs: Vec<[f32; 4]> = (ins.chunks(each * 6))
        .flat_map(|ins| run(&gpu, &source, body, ins, (ins.len() / 6, 3)))
        .collect();
    let mut shown = 0;
    for (k, (s, q, t)) in samples.iter().enumerate() {
        let (a, c, w) = (outs[k * 3], outs[k * 3 + 1], outs[k * 3 + 2]);
        let what = format!("{:?} quad {q} at {t}", s.kind);
        let cpu = moved(s, *q, *t);
        assert_eq!(cpu.is_some(), w[2] > 0.5, "{what}: shows");
        let Some(p) = cpu else { continue };
        shown += 1;
        let pos = |x: f32, y: f32| near(x, y, 0.05, 2e-4);
        assert!(
            pos(a[0], p.at.0) && pos(a[1], p.at.1),
            "{what}: at {a:?} {p:?}"
        );
        assert!(
            pos(a[2], p.half.0) && pos(a[3], p.half.1),
            "{what}: size {a:?} {p:?}"
        );
        for i in 0..3 {
            assert!(
                near(c[i], p.rgb[i], 2e-3, 0.0),
                "{what}: colour {c:?} {p:?}"
            );
        }
        assert!(near(c[3], p.alpha, 3e-3, 2e-3), "{what}: alpha {c:?} {p:?}");
        assert_eq!(Some(w[0] as u32), p.look.code(), "{what}: look");
        let (dt, ds) = ((w[1] - p.turn).cos(), (w[1] - p.turn).sin());
        assert!(
            dt > 0.0 && ds.abs() < 3e-3,
            "{what}: turn {} {}",
            w[1],
            p.turn
        );
    }
    assert!(shown > 500, "{shown}");
}

/// The liquid's maths, at points across their ranges: the shader's
/// [`liquid::bulge`], [`liquid::swell`], [`liquid::slosh`],
/// [`liquid::front`], [`liquid::shimmer`] and [`liquid::amplitude`] as the
/// processor's.
#[test]
fn the_stage_shader_s_liquid_is_its_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut samples = Vec::new();
    for k in 0..240 {
        let f = k as f32;
        let pressure = (f * 0.37).fract();
        let time = f * 0.113;
        let phase = (f * 0.71).fract() * TAU;
        let s = (f * 0.29).fract() * 1.2 - 0.1;
        let since = (f * 0.53).fract() * 0.8 - 0.1;
        let y = (f * 0.43).fract() * 2.4 - 1.2;
        let amp = 1.0 + (f * 0.17).fract() * 6.0;
        let jumped = time - since;
        let (x, y2, half) = (f * 3.7, (f * 1.9).fract() * 40.0, (f * 0.61).fract() * 30.0);
        samples.push([
            [pressure, time, phase, s],
            [since, y, amp, jumped],
            [x, y2, half, 0.0],
        ]);
    }
    let ins: Vec<[f32; 4]> = samples.iter().flatten().copied().collect();
    let body = "
    let a = ins[i * 3u];
    let b = ins[i * 3u + 1u];
    let c = ins[i * 3u + 2u];
    outs[i * 2u] = vec4<f32>(bulge(a.x, a.y, a.z), swell(a.w), slosh(b.x));
    outs[i * 2u + 1u] = vec4<f32>(front(b.y, a.y, b.z, b.w), shimmer(c.x, c.y, a.y), amplitude(c.z), 0.0);";
    let source = crate::gui::stage::gpu::shader(crate::gui::stage::gpu::Group::Plain);
    let outs = run(&gpu, &source, body, &ins, (samples.len(), 2));
    for (k, [a, b, c]) in samples.iter().enumerate() {
        let (g, h) = (outs[k * 2], outs[k * 2 + 1]);
        let what = format!("sample {k}: {a:?} {b:?} {c:?}");
        let (bx, by) = liquid::bulge(a[0], a[1], a[2]);
        assert!(
            near(g[0], bx, 1e-3, 0.0) && near(g[1], by, 1e-3, 0.0),
            "{what}: bulge {g:?}"
        );
        assert!(
            near(g[2], liquid::swell(a[3]), 1e-4, 0.0),
            "{what}: swell {g:?}"
        );
        assert!(
            near(g[3], liquid::slosh(b[0]), 1e-3, 1e-3),
            "{what}: slosh {g:?}"
        );
        let f = liquid::front(b[1], a[1], b[2], b[3]);
        assert!(near(h[0], f, 5e-3, 2e-3), "{what}: front {h:?} {f}");
        let s = liquid::shimmer(c[0], c[1], a[1]);
        assert!(near(h[1], s, 3e-3, 0.0), "{what}: shimmer {h:?} {s}");
        assert!(
            near(h[2], liquid::amplitude(c[2]), 1e-5, 0.0),
            "{what}: amplitude"
        );
    }
}

/// The light's tone map at brightnesses from none to far past white, into
/// a frame that takes linear light and one that does not: the shader's
/// [`super::bloom::TONE`] as the processor's [`super::bloom::tone`].
#[test]
fn the_bloom_s_tone_map_is_its_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let ins: Vec<[f32; 4]> = (0..64)
        .map(|k| {
            let x = k as f32 * 0.15 - 0.5;
            [x, x * 2.0, x * 0.3, f32::from(k % 2 == 0)]
        })
        .collect();
    let body = "
    let a = ins[i];
    outs[i] = vec4<f32>(tone(a.xyz, a.w), 0.0);";
    let outs = run(&gpu, super::bloom::TONE, body, &ins, (ins.len(), 1));
    for (a, g) in ins.iter().zip(&outs) {
        for c in 0..3 {
            let want = super::bloom::tone(a[c], a[3] > 0.5);
            assert!(near(g[c], want, 2e-3, 2e-3), "{a:?}: {g:?}");
        }
    }
}

/// A tier's shout (and any text popping) at points across its life: the
/// shader's [`glory::label_pop`] as the processor's.
#[test]
fn the_stage_shader_s_label_pop_is_its_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let ins: Vec<[f32; 4]> = (0..360)
        .map(|k| {
            let f = k as f32;
            [(f * 0.37).fract() * 2.4 - 0.3, 1.8, 0.0, 0.0]
        })
        .collect();
    let body = "
    let a = ins[i];
    outs[i] = vec4<f32>(label_pop(a.x, a.y), 0.0, 0.0);";
    let source = crate::gui::stage::gpu::shader(crate::gui::stage::gpu::Group::Plain);
    let outs = run(&gpu, &source, body, &ins, (ins.len(), 1));
    let mut shown = 0;
    for (k, a) in ins.iter().enumerate() {
        let label = glory::label_pop(a[0], a[1]);
        for (x, y) in outs[k][..2].iter().zip([label.0, label.1]) {
            assert!(
                near(*x, y, 3e-3, 3e-3),
                "sample {k}: {a:?} {:?} {label:?}",
                outs[k]
            );
        }
        shown += usize::from(label.1 > 0.0 && label.1 < 1.0);
    }
    assert!(shown > 10, "{shown}");
}
/// Text's split at points across a run, in plain text's pipeline and in a
/// shout's treatment's (the rainbow's): the shader's `text_rest` as the
/// processor's [`crate::gui::stage::text_rest`]. A split at +infinity (a
/// shout, all filled: the side its treatment goes on) leaves none of the
/// run to the plain rest, one at -infinity (the line coming) all of it,
/// on the GPU as on the processor: never the NaN an infinite seam gives.
#[test]
fn the_stage_shader_s_text_split_is_its_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let (left, right) = (100.0f32, 500.0f32);
    let splits = [f32::INFINITY, f32::NEG_INFINITY, 300.0, 300.4, 99.0, 501.0];
    let ins: Vec<[f32; 4]> = (splits.iter())
        .flat_map(|&s| (0..=200).map(move |k| [s, left, right, left + k as f32 * 2.0]))
        .collect();
    let body = "
    let a = ins[i];
    outs[i] = vec4<f32>(text_rest(a.x, a.y, a.z, a.w), 0.0, 0.0, 0.0);";
    for group in [Group::Plain, Group::Lyric(Fx::Rainbow)] {
        let source = crate::gui::stage::gpu::shader(group);
        let outs = run(&gpu, &source, body, &ins, (ins.len(), 1));
        for (k, a) in ins.iter().enumerate() {
            let rest = outs[k][0];
            let want = crate::gui::stage::text_rest(a[0], (a[1], a[2]), a[3]);
            assert!(near(rest, want, 1e-4, 0.0), "{group:?} {k}: {a:?} {rest}");
            if a[0] == f32::INFINITY {
                assert_eq!(rest, 0.0, "{group:?}: all filled");
            } else if a[0] == f32::NEG_INFINITY {
                assert_eq!(rest, 1.0, "{group:?}: all rest");
            }
        }
    }
}

/// The rays behind the diploma at points round them: the shader's
/// [`rays::rays_at`] as the processor's; and text turned round its quad's
/// middle (a slanted word): the shader's `turn_about` as the processor's.
#[test]
fn the_stage_shader_s_rays_and_turn_are_their_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let samples: Vec<[f32; 4]> = (0..600)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| (f * m).fract();
            [
                fr(0.613) * 2.6 - 1.3 + 0.001,
                fr(0.377) * 2.4 - 1.2 + 0.013,
                fr(0.291),
                fr(0.733) * 12.0,
            ]
        })
        .collect();
    let body = "
    let s = ins[i];
    outs[i * 2u] = vec4<f32>(rays_at(s.x * 200.0, s.y * 200.0, 150.0, 14.0, s.w), 0.0, 0.0, 0.0);
    outs[i * 2u + 1u] = vec4<f32>(turn_about(s.xy * 400.0, vec2<f32>(30.0, -20.0), s.z * 6.0), 0.0, 0.0);";
    let source = crate::gui::stage::gpu::shader(crate::gui::stage::gpu::Group::Plain);
    let outs = run(&gpu, &source, body, &samples, (samples.len(), 2));
    // `p` turned by `a` round `c`, as the text's vertices are.
    let turn_about = |p: (f32, f32), c: (f32, f32), a: f32| {
        let (s, co) = a.sin_cos();
        let (dx, dy) = (p.0 - c.0, p.1 - c.1);
        (c.0 + co * dx - s * dy, c.1 + s * dx + co * dy)
    };
    let mut lit = 0;
    for (k, s) in samples.iter().enumerate() {
        let g = &outs[k * 2..k * 2 + 2];
        let what = format!("sample {k}: {s:?}");
        let rays = rays::rays_at(s[0] * 200.0, s[1] * 200.0, 150.0, 14.0, s[3]);
        assert!(
            near(g[0][0], rays, 2e-3, 2e-3),
            "{what}: rays {} {rays}",
            g[0][0]
        );
        lit += usize::from(rays > 0.1);
        // A point turned is off by the sine's rounding times how far out it
        // is (on GitHub's Intel Mac, 0.008 of a pixel at 470 out).
        let p = (s[0] * 400.0, s[1] * 400.0);
        let (x, y) = turn_about(p, (30.0, -20.0), s[2] * 6.0);
        let out = (p.0 - 30.0).hypot(p.1 + 20.0);
        for (gv, want) in g[1][..2].iter().zip([x, y]) {
            assert!(
                (gv - want).abs() <= 3e-3 + 1e-4 * out,
                "{what}: turned: {:?} {:?}",
                &g[1][..2],
                [x, y]
            );
        }
    }
    assert!(lit > 30, "{lit}");
}
/// A string's nearest points at pixels round and along it, past its ends
/// and out of reach: the shader's `tube_near` as the processor's
/// [`crate::gui::stage::shapes::snake::nearest`] (how far, where along, which
/// side).
#[test]
fn the_stage_shader_s_nearest_point_is_its_reference() {
    let Some(gpu) = gpu() else {
        return;
    };
    let notes = [
        (100.0, 260.0, 300.0),
        (260.0, 300.0, 220.0),
        (300.0, 330.0, 260.0),
        (330.0, 520.0, 180.0),
    ];
    let snake = crate::gui::stage::shapes::snake::Snake::through(&notes, (100.0, 520.0), 22.0);
    let mut measured = Vec::new();
    snake.put(&mut measured);
    let points = measured.iter().copied();
    let n = snake.points.len();
    let samples: Vec<[f32; 4]> = (0..400)
        .map(|k| {
            let f = k as f32;
            let x = 60.0 + (f * 0.61).fract() * 500.0;
            let y = 140.0 + (f * 0.37).fract() * 220.0;
            [x, y, [30.0, 60.0, 8.0][k % 3], 0.0]
        })
        .collect();
    let ins: Vec<[f32; 4]> = points.chain(samples.iter().copied()).collect();
    let source = format!(
        "fn path_point(i: u32) -> vec4<f32> {{\n    return ins[i];\n}}\n{}",
        crate::gui::stage::shapes::snake::NEAR_WGSL
    );
    let body = format!(
        "
    let s = ins[{n}u + i];
    outs[i] = tube_near(s.xy, 0u, {n}u, s.z);"
    );
    let outs = run(&gpu, &source, &body, &ins, (samples.len(), 1));
    let mut close_by = 0;
    for (s, g) in samples.iter().zip(&outs) {
        let [d, along, side, arc] =
            crate::gui::stage::shapes::snake::nearest(&measured, (s[0], s[1]), s[2]);
        let what = format!("{s:?}: {g:?} against {:?}", (d, along, side, arc));
        if d > 1e8 {
            assert!(g[0] > 1e8, "{what}");
            continue;
        }
        close_by += usize::from(d < 40.0);
        assert!(near(g[0], d, 2e-3, 1e-4), "{what}: distance");
        assert!(near(g[1], along, 2e-3, 1e-4), "{what}: along");
        assert!(near(g[2], side, 2e-3, 1e-4), "{what}: side");
        assert!(near(g[3], arc, 2e-3, 1e-4), "{what}: arc");
    }
    assert!(close_by > 60, "{close_by}");
}

/// The stage's bits' outlines (a box, a star, a leaf, a teardrop) as the
/// stage's shader works them out (`bits.wgsl`'s `bit_outline`), as the
/// processor's ([`crate::gui::stage::shapes::bits::distance`]), round and
/// in pieces of every outline and a few sizes.
#[test]
fn the_stage_shader_s_bit_outlines_are_their_reference() {
    use crate::gui::stage::shapes::bits::{distance, Holes, Outline};
    let Some(gpu) = gpu() else {
        return;
    };
    let outlines = [
        (Outline::Box, 0.0, 6.0),
        (
            Outline::Star {
                points: 5,
                inner: 0.45,
            },
            1.0,
            5.45,
        ),
        (
            Outline::Star {
                points: 6,
                inner: 0.38,
            },
            1.0,
            6.38,
        ),
        (Outline::Leaf, 2.0, 0.0),
        (Outline::Drop, 3.0, 0.0),
        (Outline::Seal { shape: 5 }, 4.0, 5.0),
        (Outline::Seal { shape: 23 }, 4.0, 23.0),
        (Outline::Button { holes: Holes::Four }, 5.0, 4.0),
        (Outline::Ball { spin: 1.3 }, 6.0, 1.3),
    ];
    let halves = [(20.0, 30.0), (12.0, 12.0), (40.0, 18.0)];
    let mut cases = Vec::new();
    let mut ins = Vec::new();
    for k in 0..3000 {
        let f = k as f32;
        let (o, code, form) = outlines[k % outlines.len()];
        let half = halves[(k / 7) % halves.len()];
        let p = (
            ((f * 0.613).fract() - 0.5) * 100.0,
            ((f * 0.377).fract() - 0.5) * 100.0,
        );
        ins.push([p.0, p.1, half.0, half.1]);
        ins.push([code, form, 0.0, 0.0]);
        cases.push((p, half, o, form));
    }
    let body = "
    let a = ins[i * 2u];
    let b = ins[i * 2u + 1u];
    outs[i] = vec4<f32>(bit_outline(a.xy, a.zw, u32(b.x), b.y), 0.0, 0.0, 0.0);";
    let source = crate::gui::stage::gpu::every_effect_shader();
    let outs = run(&gpu, &source, body, &ins, (cases.len(), 1));
    let mut inside = 0;
    for ((p, half, o, form), g) in cases.iter().zip(&outs) {
        let want = distance(*p, *half, *o, *form);
        assert!(
            near(g[0], want, 2e-3, 1e-4),
            "{o:?} {p:?} {half:?}: {g:?} {want}"
        );
        inside += usize::from(want < 0.0);
    }
    assert!(inside > 300, "{inside}");
}

/// The relief pressed into the stage's seal and sewing button bits (the
/// seal's rim, its stamp's face, the ring and edelweiss sunk in it; the
/// button's rim, its dish and its holes) as the stage's shader works it
/// out (`bits.wgsl`'s `bit_relief`), as the processor's
/// ([`crate::gui::stage::shapes::bits::relief`]), over the whole of each
/// and a few sizes; each with some of its design sunk.
#[test]
fn the_stage_shader_s_bit_reliefs_are_their_reference() {
    use crate::gui::stage::shapes::bits::{relief, Holes, Outline};
    let Some(gpu) = gpu() else {
        return;
    };
    let kinds = [
        (Outline::Seal { shape: 5 }, 4.0, 5.0),
        (Outline::Button { holes: Holes::Four }, 5.0, 4.0),
        (Outline::Button { holes: Holes::Two }, 5.0, 2.0),
    ];
    let halves = [(60.0, 60.0), (25.0, 25.0), (14.0, 14.0)];
    let mut cases = Vec::new();
    let mut ins = Vec::new();
    for k in 0..3000 {
        let f = k as f32;
        let (o, code, form) = kinds[k % kinds.len()];
        let half = halves[(k / 7) % halves.len()];
        let p = (
            ((f * 0.613).fract() - 0.5) * 2.0 * half.0,
            ((f * 0.377).fract() - 0.5) * 2.0 * half.1,
        );
        ins.push([p.0, p.1, half.0, half.1]);
        ins.push([code, form, 0.0, 0.0]);
        cases.push((p, half, o));
    }
    let body = "
    let a = ins[i * 2u];
    let b = ins[i * 2u + 1u];
    let r = bit_relief(a.xy, a.zw, u32(b.x), b.y);
    outs[i] = vec4<f32>(r.h, r.deep, 0.0, 0.0);";
    let source = crate::gui::stage::gpu::every_effect_shader();
    let outs = run(&gpu, &source, body, &ins, (cases.len(), 1));
    let mut deep = [0; 3];
    for (n, ((p, half, o), g)) in cases.iter().zip(&outs).enumerate() {
        let (h, sunk) = relief(*p, *half, *o);
        let what = format!("{o:?} {p:?} {half:?}: {g:?} {:?}", (h, sunk));
        assert!(near(g[0], h, 2e-3, 1e-4), "{what}: height");
        assert!(near(g[1], sunk, 2e-3, 1e-4), "{what}: sunk");
        deep[n % 3] += usize::from(sunk > 0.5);
    }
    assert!(deep.iter().all(|&d| d > 10), "{deep:?}");
}

/// Where a pixel is on the stage's beach ball (how near the eye, which
/// gore, how far from a seam and from its valve's cap; where its clay's
/// prints are) as the stage's shader works it out (`bits.wgsl`'s
/// `bit_ball`, `bit_ball_print`), as the processor's
/// ([`crate::gui::stage::shapes::bits::ball`], `ball_print`), over the
/// whole ball and past its rim, at a few spins; which gore only away from
/// a seam, where either side's is right.
#[test]
fn the_stage_shader_s_beach_ball_is_its_reference() {
    use crate::gui::stage::shapes::bits::ball;
    let Some(gpu) = gpu() else {
        return;
    };
    let mut cases = Vec::new();
    let mut ins = Vec::new();
    for k in 0..3000 {
        let f = k as f32;
        let l = (
            ((f * 0.613).fract() - 0.5) * 2.4,
            ((f * 0.377).fract() - 0.5) * 2.4,
        );
        let spin = [0.0, 1.3, 4.1, 6.2][k % 4];
        ins.push([l.0, l.1, spin, 0.0]);
        cases.push((l, spin));
    }
    let body = "
    let a = ins[i];
    outs[i] = bit_ball(a.xy, a.z);";
    let source = crate::gui::stage::gpu::every_effect_shader();
    let outs = run(&gpu, &source, body, &ins, (cases.len(), 1));
    let mut gores = [0; 6];
    for ((l, spin), g) in cases.iter().zip(&outs) {
        let want = ball(*l, *spin);
        let what = format!("{l:?} {spin}: {g:?} {want:?}");
        assert!(near(g[0], want[0], 2e-3, 1e-4), "{what}: near the eye");
        assert!(near(g[3], want[3], 2e-3, 1e-4), "{what}: the cap");
        if want[2].abs() > 1e-3 {
            assert_eq!(g[1], want[1], "{what}: the gore");
            assert!(near(g[2], want[2], 2e-3, 1e-4), "{what}: the seam");
            gores[want[1] as usize] += 1;
        }
    }
    assert!(gores.iter().all(|&n| n > 100), "{gores:?}");
    // Where its clay's prints are, turning with it (`bit_ball_print`,
    // [`crate::gui::stage::shapes::bits::ball_print`]).
    let body = "
    let a = ins[i];
    outs[i] = vec4<f32>(bit_ball_print(a.xy, a.z), 0.0, 0.0);";
    let outs = run(&gpu, &source, body, &ins, (cases.len(), 1));
    for ((l, spin), g) in cases.iter().zip(&outs) {
        let want = crate::gui::stage::shapes::bits::ball_print(*l, *spin);
        let what = format!("{l:?} {spin}: {g:?} {want:?}");
        assert!(near(g[0], want.0, 2e-3, 1e-4), "{what}: across");
        assert!(near(g[1], want.1, 2e-3, 1e-4), "{what}: down");
    }
}

/// The story scenes' shader's maths, worked out by the shader as the
/// backdrop composes it (`scenes.wgsl` with it, so the whole shader is
/// made too): [`scenes::look::view`], [`scenes::look::within`],
/// [`scenes::look::vignette`], sRGB's encoding
/// both ways ([`scenes::look::encode`], [`scenes::look::decode`]), the
/// theme's grade ([`scenes::look::grade`], at every theme's) and the light
/// added ([`scenes::look::shine`]), as the processor's.
///
/// [`scenes::look::view`]: super::backdrop::scenes::look::view
/// [`scenes::look::within`]: super::backdrop::scenes::look::within
/// [`scenes::look::vignette`]: super::backdrop::scenes::look::vignette
/// [`scenes::look::encode`]: super::backdrop::scenes::look::encode
/// [`scenes::look::decode`]: super::backdrop::scenes::look::decode
/// [`scenes::look::grade`]: super::backdrop::scenes::look::grade
/// [`scenes::look::shine`]: super::backdrop::scenes::look::shine
#[test]
fn the_scene_shader_s_maths_is_its_reference() {
    use super::backdrop::scenes::look;
    let Some(gpu) = gpu() else {
        return;
    };
    let grades: Vec<[[f32; 4]; 2]> = (crate::theme::THEMES.iter())
        .map(|t| t.grade.uniform())
        .chain([[[1.3, 0.8, 0.7, 1.25], [1.2, 0.9, 0.0, 0.0]]])
        .collect();
    // A sample: a point and a third value (or a colour), its zoom; the
    // grade's two vec4s.
    let samples: Vec<[[f32; 4]; 3]> = (0..600)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| (f * m).fract();
            let [tint, curve] = grades[k % grades.len()];
            [
                [fr(0.613), fr(0.377), fr(0.291), 1.0 + fr(0.733) * 0.2],
                tint,
                curve,
            ]
        })
        .collect();
    let ins: Vec<[f32; 4]> = samples.iter().flatten().copied().collect();
    let body = "
    let s = ins[i * 3u];
    let tint = ins[i * 3u + 1u];
    let curve = ins[i * 3u + 2u];
    let v = scene_view(s.xy, vec2<f32>(0.8, 1.0), vec2<f32>(0.45, 0.55), s.w);
    outs[i * 4u] = vec4<f32>(v, 0.0, 0.0);
    outs[i * 4u + 1u] = vec4<f32>(vignette(s.x, s.y), vignette(s.z, s.w - 1.0), 0.0, 0.0);
    outs[i * 4u + 2u] = vec4<f32>(grade(s.xyz, tint, curve), shine(s.x, s.y * 0.5));
    outs[i * 4u + 3u] = vec4<f32>(encode(s.x), decode(s.y), encode(decode(s.z)), within(s.xy * 1.4 - vec2<f32>(0.2)));";
    let source = super::backdrop::scenes::gpu::shader(false);
    let outs = run(&gpu, &source, body, &ins, (samples.len(), 4));
    let close = |g: &[f32], c: &[f32], what: &str| {
        for (x, y) in g.iter().zip(c) {
            assert!(near(*x, *y, 1e-4, 1e-4), "{what}: {g:?} {c:?}");
        }
    };
    for (k, [s, tint, curve]) in samples.iter().enumerate() {
        let g = &outs[k * 4..k * 4 + 4];
        let what = format!("sample {k}: {s:?} {tint:?} {curve:?}");
        let v = look::view([s[0], s[1]], [0.8, 1.0], [0.45, 0.55], s[3]);
        close(&g[0][..2], &v, &format!("{what}: view"));
        let shade = [look::vignette(s[0], s[1]), look::vignette(s[2], s[3] - 1.0)];
        close(&g[1][..2], &shade, &format!("{what}: vignette"));
        let gr = look::grade([s[0], s[1], s[2]], *tint, *curve);
        let shone = [gr[0], gr[1], gr[2], look::shine(s[0], s[1] * 0.5)];
        close(&g[2], &shone, &format!("{what}: grade, shine"));
        let coded = [
            look::encode(s[0]),
            look::decode(s[1]),
            look::encode(look::decode(s[2])),
        ];
        close(&g[3][..3], &coded, &format!("{what}: the encoding"));
        let on = look::within([s[0] * 1.4 - 0.2, s[1] * 1.4 - 0.2]);
        close(&g[3][3..], &[on], &format!("{what}: on the picture"));
    }
}
/// Every theme's shader over the backdrop as its processor's
/// ([`super::backdrop::theme_shader::Shader::shade`]) at its samples, in
/// its functions as its pass composes them; and its pass's whole module
/// made without a fault.
#[test]
fn every_theme_s_shader_is_its_reference() {
    use super::backdrop::theme_shader::{functions, module, sample_body, Sample, SAMPLE_IN};
    let Some(gpu) = gpu() else {
        return;
    };
    let mut held = 0;
    for shader in crate::theme::THEMES.iter().filter_map(|t| t.shader) {
        held += 1;
        let (device, _) = &*gpu;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader.name),
            source: wgpu::ShaderSource::Wgsl(module(shader).into()),
        });
        let fault = pollster::block_on(scope.pop());
        assert!(fault.is_none(), "{}: {fault:?}", shader.name);
        let samples = (shader.samples)();
        let ins: Vec<[f32; 4]> = samples.iter().flat_map(Sample::ins).collect();
        assert_eq!(ins.len(), samples.len() * SAMPLE_IN);
        let outs = run(
            &gpu,
            &functions(shader),
            &sample_body(),
            &ins,
            (samples.len(), 1),
        );
        let mut shown = 0;
        for (k, (s, got)) in samples.iter().zip(&outs).enumerate() {
            let want = (shader.shade)(s.px, s.size, s.time, &s.music);
            for c in 0..4 {
                assert!(
                    near(got[c], want[c], shader.near.0, shader.near.1),
                    "{} sample {k} ({s:?}): GPU {got:?}, processor {want:?}",
                    shader.name
                );
            }
            shown += usize::from(want.iter().any(|v| *v > 0.01));
        }
        assert!(shown * 10 > samples.len(), "{}: {shown} show", shader.name);
    }
    assert!(held >= 1, "{held}");
}

/// The backdrop's smooth read ([`super::backdrop::gpu::SMOOTH`], the
/// ground's stretch) of a 4 × 4 texture at points across it and past its
/// edges: a cubic B-spline of its texels (the edge's held), worked out
/// texel by texel on the processor.
#[test]
fn the_backdrop_s_smooth_read_is_a_b_spline_of_its_texels() {
    let Some(gpu) = gpu() else {
        return;
    };
    let (device, queue) = &*gpu;
    // Each texel a fifteenth (exact in a byte).
    let values: Vec<f32> = (0..16).map(|i| ((i * 7) % 16) as f32 / 15.0).collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| [(v * 255.0).round() as u8, 0, 0, 255])
        .collect();
    let size = wgpu::Extent3d {
        width: 4,
        height: 4,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("jodeldiplom shader check"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        size,
    );
    let view = texture.create_view(&Default::default());
    let samples: Vec<[f32; 4]> = (0..400)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| (f * m).fract() * 1.4 - 0.2;
            [fr(0.613), fr(0.377), 0.0, 0.0]
        })
        .collect();
    let source = format!(
        "{}{}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;
",
        super::backdrop::look::BSPLINE,
        super::backdrop::gpu::SMOOTH
    );
    let body = "
    outs[i] = smooth_at(src, ins[i].xy, 0u);";
    let outs = run_reading(
        &gpu,
        (&source, body),
        &samples,
        (samples.len(), 1),
        Some(&view),
    );
    // The cubic B-spline's weight `t` texels off.
    let weight = |t: f32| {
        let t = t.abs();
        if t < 1.0 {
            (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0
        } else if t < 2.0 {
            (2.0 - t).powi(3) / 6.0
        } else {
            0.0
        }
    };
    for (s, g) in samples.iter().zip(&outs) {
        let (x, y) = (s[0] * 4.0 - 0.5, s[1] * 4.0 - 0.5);
        let mut want = 0.0;
        for j in -3..7i32 {
            for k in -3..7i32 {
                let texel = values[(k.clamp(0, 3) * 4 + j.clamp(0, 3)) as usize];
                want += weight(x - j as f32) * weight(y - k as f32) * texel;
            }
        }
        assert!(near(g[0], want, 1e-2, 0.0), "{s:?}: {} {want}", g[0]);
    }
}

/// The plates' material maths at points round and across a pill and a
/// soft square, felt and clay, raised and sunk, at scale 1 and 2: the
/// shader's `round_box`, `perimeter`, `wobble`, `profile`, `dent`,
/// `stitch`, `light`, `lamp`, `plate_body`, `plate_fuzzy`, `plate_cast`,
/// `plate_glowing`, `plate_shine` and `plate_encode` as the processor's
/// ([`super::widgets::plate::shape`]), in the menus' plates' shader and in
/// the stage's felt and clay's alike (both read the one material,
/// `surface.wgsl`); and both pipelines made without a fault.
#[test]
fn the_plates_material_is_its_reference_in_both_pipelines() {
    use super::widgets::plate::gpu as plates;
    let Some(gpu) = gpu() else {
        return;
    };
    let scope = gpu.0.push_error_scope(wgpu::ErrorFilter::Validation);
    let _made = plates::Pipeline::made(&gpu.0, &gpu.1, wgpu::TextureFormat::Bgra8UnormSrgb);
    let swatches = plates::Swatches::new(&gpu.0, &gpu.1);
    let target = (wgpu::TextureFormat::Bgra8Unorm, Blend::Over);
    let _stage = StagePass::with(&gpu.0, &swatches, target, &[Group::Made]);
    let fault = pollster::block_on(scope.pop());
    assert!(fault.is_none(), "{fault:?}");
    let samples = plate_samples();
    let stage = crate::gui::stage::gpu::shader(Group::Made);
    for (name, source) in [("plates", plates::source()), ("stage", stage)] {
        check_plate_maths(&gpu, name, &source, &samples);
    }
}

/// The samples the plates' maths are checked at: a point, a half size;
/// the corners, the wobble, the seed, the scale; the rolled edge, the
/// dent, the height, felt (1) or clay (0).
fn plate_samples() -> Vec<[[f32; 4]; 3]> {
    let mut samples = Vec::new();
    for k in 0..300 {
        let f = k as f32;
        let scale = if k % 2 == 0 { 1.0 } else { 2.0 };
        let (half, r) = if k % 3 == 0 {
            ([60.0 * scale, 17.0 * scale], 17.0 * scale)
        } else {
            ([80.0 * scale, 40.0 * scale], 10.0 * scale)
        };
        let p = [
            ((f * 0.377).fract() * 2.4 - 1.2) * half[0],
            ((f * 0.613).fract() * 2.4 - 1.2) * half[1],
        ];
        let felt = k % 5 < 2;
        let height = match k % 7 {
            0 => -2.8 * scale,
            _ if felt => 4.0 * scale,
            _ => 7.0 * scale,
        };
        let (roll, dent) = if felt {
            (0.0, 0.0)
        } else {
            (6.5 * scale, if k % 4 == 0 { 2.3 * scale } else { 0.0 })
        };
        samples.push([
            [p[0], p[1], half[0], half[1]],
            [r, (f * 0.29).fract() * 2.0 * scale, (k % 97) as f32, scale],
            [roll, dent, height, f32::from(felt)],
        ]);
    }
    // Where atan2 is undefined: a piece's very middle (its wobble) and the
    // middles of its stitches' corners (their arc length).
    for scale in [1.0f32, 2.0] {
        let (half, r) = ([60.0 * scale, 40.0 * scale], 17.0 * scale);
        let (hh, rr) = (
            [half[0] - 4.0 * scale, half[1] - 4.0 * scale],
            r - 4.0 * scale,
        );
        let a = [hh[0] - rr, hh[1] - rr];
        for p in [
            [0.0, 0.0],
            [a[0], -a[1]],
            [a[0], a[1]],
            [-a[0], a[1]],
            [-a[0], -a[1]],
        ] {
            samples.push([
                [p[0], p[1], half[0], half[1]],
                [r, 1.5 * scale, 7.0, scale],
                [6.5 * scale, 0.0, 7.0 * scale, 0.0],
            ]);
        }
    }
    samples
}

/// The plates' maths in `source` (`name`'s shader) at `samples`, as the
/// processor's.
fn check_plate_maths(
    gpu: &(wgpu::Device, wgpu::Queue),
    name: &str,
    source: &str,
    samples: &[[[f32; 4]; 3]],
) {
    use super::widgets::plate::shape;
    let ins: Vec<[f32; 4]> = samples.iter().flatten().copied().collect();
    let body = "
    let a = ins[i * 3u];
    let b = ins[i * 3u + 1u];
    let c = ins[i * 3u + 2u];
    let seed = u32(b.z);
    let d = round_box(a.xy, a.zw, b.x);
    let line = stitch_line(a.zw, b.x, 4.0 * b.w);
    let per = perimeter(a.xy, line.xy, line.z);
    let wob = wobble(a.xy / a.zw, seed, b.y);
    outs[i * 9u] = vec4<f32>(d, per.x, per.y, wob);
    outs[i * 9u + 1u] = vec4<f32>(profile(-d, 5.0 * b.w, 0.0), profile(-d, 0.0, 6.0 * b.w), dent(a.xy, a.zw, h4(vec2<i32>(i32(seed), 11), 2u), b.w), line.z);
    outs[i * 9u + 2u] = stitch(a.xy, line.xy, line.z, wob, b.w);
    let n = normalize(vec3<f32>(a.x * 0.01, a.y * 0.01, 1.0));
    outs[i * 9u + 3u] = vec4<f32>(light(n, 0.035, 5.0), 0.0, 0.0);
    let emit = fract(b.y * 0.37) * 1.2 - 0.1;
    outs[i * 9u + 4u] = vec4<f32>(lamp(vec3<f32>(0.3, fract(d * 0.01), 0.7), vec3<f32>(0.9, 0.5, fract(wob)), emit, -d * 0.05), 0.0);
    let hand = vec4<f32>(b.y, c.x, c.y, 4.0 * b.w);
    outs[i * 9u + 5u] = vec4<f32>(plate_body(a.xy, a.zw, b.x, seed, hand, c.z, c.w > 0.5, b.w), 0.0);
    let fz = plate_fuzzy(d, fract(d * 0.13), fract(d * 0.29), 0.2 + fract(b.y), b.w);
    let shade = plate_cast(a.xy, a.zw, b.x, 5.0 * b.w * fract(b.y), 3.5 * b.w, c.z, 0.5, b.w);
    outs[i * 9u + 6u] = vec4<f32>(fz, shade, plate_glowing(d, clamp(0.5 - d, 0.0, 1.0), b.w));
    outs[i * 9u + 7u] = vec4<f32>(plate_shine(vec3<f32>(0.3, fract(d * 0.01), 0.8), n, 0.035, 5.0, 0.3), 0.0);
    outs[i * 9u + 8u] = vec4<f32>(plate_encode(vec3<f32>(fract(d * 0.01), 0.002, 0.5)), 0.0);";
    let outs = run(gpu, source, body, &ins, (samples.len(), 9));
    let mut stitched = 0;
    for (k, [a, b, c]) in samples.iter().enumerate() {
        let what = format!("{name}, sample {k}: {a:?} {b:?} {c:?}");
        let (p, half, r, scale) = ([a[0], a[1]], [a[2], a[3]], b[0], b[3]);
        let seed = b[2] as u32;
        let g = &outs[k * 9..k * 9 + 9];
        assert!(g.iter().flatten().all(|v| v.is_finite()), "{what}: {g:?}");
        let near_all = |got: &[f32; 4], want: &[f32], tol: (f32, f32), part: &str| {
            for (i, w) in want.iter().enumerate() {
                assert!(
                    near(got[i], *w, tol.0, tol.1),
                    "{what}: {part} {got:?} {want:?}"
                );
            }
        };
        let d = shape::round_box(p, half, r);
        let inner = shape::stitch_line(half, r, 4.0 * scale);
        let per = shape::perimeter(p, inner.0, inner.1);
        let wob = shape::wobble([p[0] / half[0], p[1] / half[1]], seed, b[1]);
        near_all(&g[0], &[d, per[0], per[1], wob], (2e-3, 2e-4), "shape");
        let profiles = [
            shape::profile(-d, 5.0 * scale, 0.0),
            shape::profile(-d, 0.0, 6.0 * scale),
            shape::dent(p, half, shape::h4([seed as i32, 11], 2), scale),
            inner.1,
        ];
        near_all(&g[1], &profiles, (2e-3, 1e-3), "profile");
        let st = shape::stitch(p, inner.0, inner.1, wob, scale);
        near_all(&g[2], &st, (5e-3, 2e-3), "stitch");
        stitched += usize::from(st[0] > 0.5);
        let n = {
            let v = [p[0] * 0.01, p[1] * 0.01, 1.0];
            let l = (v[0] * v[0] + v[1] * v[1] + 1.0f32).sqrt();
            v.map(|c| c / l)
        };
        near_all(&g[3], &shape::light(n, 0.035, 5.0), (1e-4, 1e-4), "light");
        let emit = (b[1] * 0.37).fract() * 1.2 - 0.1;
        let lamp = shape::lamp(
            [0.3, (d * 0.01).rem_euclid(1.0), 0.7],
            [0.9, 0.5, wob.rem_euclid(1.0)],
            emit,
            -d * 0.05,
        );
        near_all(&g[4], &lamp, (1e-3, 1e-3), "lamp");
        let hand = [b[1], c[0], c[1], 4.0 * scale];
        let body = shape::body(p, half, r, seed, hand, c[2], c[3] > 0.5, scale);
        near_all(&g[5], &body, (3e-3, 2e-3), "body");
        let fuzzy = shape::fuzzy(
            d,
            (d * 0.13).rem_euclid(1.0),
            (d * 0.29).rem_euclid(1.0),
            0.2 + b[1].rem_euclid(1.0),
            scale,
        );
        let blur = 5.0 * scale * b[1].rem_euclid(1.0);
        let cast = shape::cast(p, half, r, blur, 3.5 * scale, c[2], 0.5, scale);
        let glow = shape::glowing(d, (0.5 - d).clamp(0.0, 1.0), scale);
        near_all(
            &g[6],
            &[fuzzy[0], fuzzy[1], cast, glow],
            (3e-3, 2e-3),
            "felt, shade, glow",
        );
        let shine = shape::shine([0.3, (d * 0.01).rem_euclid(1.0), 0.8], n, 0.035, 5.0, 0.3);
        near_all(&g[7], &shine, (1e-3, 1e-3), "shine");
        let encoded = shape::encode([(d * 0.01).rem_euclid(1.0), 0.002, 0.5]);
        near_all(&g[8], &encoded, (1e-3, 1e-3), "encode");
    }
    assert!(stitched > 3, "{name}: {stitched} samples on a stitch");
}
