//! The shared effects: the delay's echoes land on the beat and fade, and,
//! through the host, the hall, the delay and the chorus at wet 0 leave the
//! dry sound as it was (the hall itself is tested with the bus).

use crate::common;

use common::measure::peak;
use common::{left, on};
use jodel_synth::chorus::{Chorus, ChorusSettings};
use jodel_synth::delay::{Delay, DelaySettings};
use jodel_synth::dsp::Rate;
use jodel_synth::dynamics::{Compressor, Limiter};
use jodel_synth::engines::noise;
use jodel_synth::hall::{Hall, HallSettings};
use jodel_synth::patch::Adsr;
use jodel_synth::{Bank, Patch, Synth, BLOCK};

#[test]
fn the_delay_echoes_on_the_beat_and_fades() {
    let mut d = Delay::new(Rate::new(48_000));
    // A quarter beat at 120 a minute: 125 ms, 6000 samples.
    d.set(
        DelaySettings {
            beats: 0.25,
            feedback: 0.5,
            damp: 0.0,
            wet: 1.0,
            ping_pong: false,
        },
        120.0,
    );
    let mut out = Vec::new();
    for b in 0..1_000 {
        let mut send = [0.0; BLOCK];
        if b == 0 {
            send[0] = 1.0;
        }
        let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
        d.process([&send, &send], &mut l, &mut r);
        out.extend(l);
    }
    let echoes: Vec<usize> = (0..4)
        .map(|k| {
            let from = k * 6_000 + 3_000;
            from + out[from..from + 6_000]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0
        })
        .collect();
    assert_eq!(echoes, [6_000, 12_000, 18_000, 24_000]);
    for k in 1..4 {
        let ratio = out[echoes[k]] / out[echoes[k - 1]];
        assert!((ratio - 0.5).abs() < 0.01, "{ratio}");
    }
}

/// A burst of noise through the synth, its sends at `reverb` and `delay`,
/// the effects at `wet`.
fn burst(reverb: f32, delay: f32, wet: f32) -> Vec<f32> {
    let mut bank = Bank::new();
    let id = bank.add(Patch {
        adsr: Adsr {
            release: 0.02,
            ..Adsr::default()
        },
        gate: 0.05,
        reverb,
        delay,
        chorus: delay,
        ..Patch::new(noise::TICK.into())
    });
    let mut s = Synth::new(48_000, bank, 8);
    s.set_reverb(HallSettings {
        wet,
        ..HallSettings::default()
    });
    s.set_chorus(ChorusSettings {
        mix: wet,
        ..ChorusSettings::default()
    });
    s.set_delay(DelaySettings {
        wet,
        ..DelaySettings::default()
    });
    s.note(0, id, on(60.0, 4), None);
    let mut out = vec![0.0; 2 * 96_000];
    s.render_to(&mut out);
    out
}

#[test]
fn wet_zero_is_the_dry_sound() {
    let dry = burst(0.0, 0.0, 0.5);
    assert_eq!(burst(1.0, 1.0, 0.0), dry);
    // And with them on, the sound goes on past the dry one's end.
    let wet = left(&burst(1.0, 1.0, 0.5));
    assert!(peak(&wet[48_000..]) > 1e-3);
    assert_eq!(peak(&left(&dry)[48_000..]), 0.0);
}

#[test]
fn delay_glides_smoothly_per_sample_on_tempo_change() {
    let rate = Rate::new(48_000);
    let mut d = Delay::new(rate);
    d.set(
        DelaySettings {
            beats: 0.25,
            feedback: 0.4,
            damp: 0.2,
            wet: 1.0,
            ping_pong: false,
        },
        120.0,
    );
    // Fill the line with a smooth 100 Hz sine.
    let mut phase = 0.0f32;
    let inc = std::f32::consts::TAU * 100.0 / 48_000.0;
    let mut next_block = || {
        let mut send = [0.0f32; BLOCK];
        for s in &mut send {
            *s = jodel_synth::maths::sin(phase);
            phase += inc;
        }
        send
    };
    for _ in 0..300 {
        let send = next_block();
        let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
        d.process([&send, &send], &mut l, &mut r);
    }
    // Change tempo and verify block boundaries do not exhibit a zipper spike.
    d.retime(130.0);
    let mut out = Vec::new();
    for _ in 0..40 {
        let send = next_block();
        let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
        d.process([&send, &send], &mut l, &mut r);
        out.extend(l);
    }
    assert!(out.iter().all(|x| x.is_finite()));
    let mut boundary_max = 0.0f32;
    let mut interior_max = 0.0f32;
    for i in 1..out.len() {
        let diff = (out[i] - out[i - 1]).abs();
        if i % BLOCK == 0 {
            boundary_max = boundary_max.max(diff);
        } else {
            interior_max = interior_max.max(diff);
        }
    }
    assert!(
        boundary_max <= interior_max * 2.0 + 1e-4,
        "zipper jump at block boundary: {boundary_max} vs interior {interior_max}"
    );
}

#[test]
fn effects_and_limiter_recover_from_non_finite_samples() {
    let rate = Rate::new(48_000);
    let mut chorus = Chorus::new(rate);
    let mut hall = Hall::new(rate);
    let mut delay = Delay::new(rate);
    let mut comp = Compressor::new(rate);
    let mut lim = Limiter::new(rate);

    let bad = [f32::NAN; BLOCK];
    let inf = [f32::INFINITY; BLOCK];
    let (mut l, mut r) = (bad, inf);
    chorus.process(&mut l, &mut r);
    assert!(l.iter().chain(&r).all(|x| x.is_finite()));

    let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
    hall.process(&bad, &mut l, &mut r);
    hall.process(&inf, &mut l, &mut r);
    assert!(l.iter().chain(&r).all(|x| x.is_finite()));

    let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
    delay.process([&bad, &inf], &mut l, &mut r);
    assert!(l.iter().chain(&r).all(|x| x.is_finite()));

    let (mut l, mut r) = (bad, inf);
    comp.process(&mut l, &mut r);
    assert!(l.iter().chain(&r).all(|x| x.is_finite()));

    let (mut l, mut r) = (bad, inf);
    lim.process(&mut l, &mut r);
    assert!(l.iter().chain(&r).all(|x| x.is_finite()));

    // Subsequent clean audio remains finite and non-zero through the limiter.
    let mut saw_signal = false;
    for _ in 0..20 {
        let (mut l, mut r) = ([0.25; BLOCK], [-0.25; BLOCK]);
        chorus.process(&mut l, &mut r);
        hall.process(&[0.25; BLOCK], &mut l, &mut r);
        delay.process([&[0.25; BLOCK], &[0.25; BLOCK]], &mut l, &mut r);
        comp.process(&mut l, &mut r);
        lim.process(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|x| x.is_finite()));
        if l.iter().any(|x| x.abs() > 1e-3) {
            saw_signal = true;
        }
    }
    assert!(saw_signal);
}
