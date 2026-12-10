//! The shots' song being got ready ([`preparing`]): made-up results of
//! each step, told as the workers would tell them.

use std::path::PathBuf;
use std::sync::Arc;

use jodeldiplom::core::{Action, Side, State};

/// A made-up song being got ready, queued after `state`'s and selected
/// on the queue, its work at `step` (`stems`, `key`, `beat`, `words`,
/// `moods`, `plan`, `story`, `splats`), each result told as its worker
/// would.
pub fn preparing(state: &State, step: &str) -> State {
    use jodel_rhythm::key::Key;
    use jodel_rhythm::waveform::Lane;
    use jodeldiplom::core::prep::{BeatsFound, Preview, Separating, Story, Words};
    use jodeldiplom::core::{update, Facts, Heard, Job, LyricsFacts, RhythmFacts, SettledLyrics};
    let mut s = state.clone();
    s.preparing = vec![Job::Rhythm, Job::Lyrics, Job::Story];
    s.side = Side::Queue;
    let path = PathBuf::from("/music/Album/09 Getting Ready.flac");
    s.details.insert(
        path.clone(),
        jodeldiplom::browser::Details {
            chip: "FLAC 44.1".into(),
            title: Some("Getting Ready".into()),
            artist: Some("The Fixtures".into()),
            seconds: Some(214.0),
            error: None,
        },
    );
    s.queue.paths.push(path.clone());
    s.queue.cursor = s.queue.paths.len() - 1;
    let tell = |s: &mut State, part: Heard| {
        update(
            s,
            Action::Heard {
                path: path.clone(),
                part,
            },
        );
    };
    let done = |s: &mut State, job: Job, facts: Facts| {
        update(
            s,
            Action::Ready {
                path: path.clone(),
                job,
                facts: Some(facts),
            },
        );
    };
    let work = |s: &mut State, job: Job, on: bool| {
        update(
            s,
            Action::Working {
                path: path.clone(),
                job,
                on,
            },
        );
    };
    // A song's loudness, frame by frame (100 a second): verses and a
    // chorus, a beat in it.
    let frames = 21_400;
    let level = |k: usize, stem: usize| -> u8 {
        let t = k as f64 / 100.0;
        let section = if (60.0..100.0).contains(&t) || t > 150.0 {
            1.0
        } else {
            0.7
        };
        let beat = (1.0 - (t * 2.0).fract()).powi(3);
        let v = match stem {
            0 => 0.55 + 0.25 * (t * 0.7).sin().abs(),
            1 => 0.35 + 0.6 * beat,
            2 => 0.5 + 0.2 * (t * 0.31).sin(),
            _ => {
                if (t * 0.25).sin() > -0.3 {
                    0.6 + 0.3 * (t * 1.3).sin().abs()
                } else {
                    0.1
                }
            }
        };
        (255.0 * (v * section).clamp(0.0, 1.0)) as u8
    };
    let lane = |stem: usize, upto: usize| Lane {
        peak: (0..upto).map(|k| level(k, stem)).collect(),
        rms: (0..upto).map(|k| level(k, stem) / 2).collect(),
    };
    let separated = |share: f64| {
        let upto = (share * frames as f64) as usize;
        let lanes = [lane(0, upto), lane(1, upto), lane(2, upto), lane(3, upto)];
        Separating::of([&lanes[0], &lanes[1], &lanes[2], &lanes[3]], frames)
    };
    work(&mut s, Job::Rhythm, true);
    // The stems separated alongside the decoding, before the key is.
    if step == "stems" {
        tell(&mut s, Heard::Separating(Arc::new(separated(0.45))));
        return s;
    }
    tell(&mut s, Heard::Key(Some(Key::on(2, true))));
    if step == "key" {
        return s;
    }
    tell(&mut s, Heard::Separating(Arc::new(separated(1.0))));
    tell(&mut s, Heard::Stems);
    let beats: Vec<f64> = (0..428).map(|k| 0.5 * f64::from(k)).collect();
    let analysis = jodel_rhythm::Analysis {
        key: Some(Key::on(2, true)),
        duration: 214.0,
        downbeats: (0..428).step_by(4).collect(),
        local_bpm: vec![123.0; beats.len()],
        summary: Some(jodel_rhythm::Summary {
            bpm: 123.0,
            low: 122.0,
            high: 124.0,
            steady: true,
        }),
        beats,
        ..jodel_rhythm::Analysis::default()
    };
    let mix = lane(1, frames);
    tell(
        &mut s,
        Heard::Beats(Arc::new(BeatsFound::of(&analysis, &mix))),
    );
    work(&mut s, Job::Rhythm, false);
    let facts = RhythmFacts::of(&analysis);
    done(
        &mut s,
        Job::Rhythm,
        Facts::Rhythm(RhythmFacts {
            stems: true,
            ..facts
        }),
    );
    work(&mut s, Job::Lyrics, true);
    if step == "beat" {
        tell(&mut s, Heard::Lyrics(Words::Looking));
        return s;
    }
    tell(
        &mut s,
        Heard::Lyrics(Words::Found(jodeldiplom::core::prep::Origin::Lrclib)),
    );
    tell(&mut s, Heard::Lyrics(Words::Timing));
    let mut lyrics = jodel_lyrics::Lyrics::parse(
        "[00:41.00]Pack the bags and wake the band
[00:44.00]every song is close at hand
",
        jodel_lyrics::Source::Lrclib,
    );
    for (l, line) in lyrics.lines.iter_mut().enumerate() {
        for (k, word) in line.words.iter_mut().enumerate() {
            let start = 41.0 + 3.0 * l as f64 + 0.42 * k as f64;
            (word.start, word.end) = (Some(start), Some(start + 0.36));
        }
    }
    let preview = Preview::of(&lyrics).expect("timed");
    tell(&mut s, Heard::Lyrics(Words::Timed(Arc::new(preview))));
    work(&mut s, Job::Lyrics, false);
    done(
        &mut s,
        Job::Lyrics,
        Facts::Lyrics(SettledLyrics {
            how: LyricsFacts::Timed,
            print: 1,
            said: String::new(),
        }),
    );
    if step == "words" {
        return s;
    }
    work(&mut s, Job::Story, true);
    // Its moods heard, more than half of its windows, then all: the best
    // word found.
    let (energy, brightness) = made_up_moods();
    let heard = jodeldiplom::core::prep::MoodsSoFar {
        done: 24,
        of: energy.len(),
        energy: energy[..24].to_vec(),
        brightness: brightness[..24].to_vec(),
        top: [("dreamy", 0.041), ("romantic", 0.033), ("emotional", 0.029)]
            .map(|(w, l)| (w.to_owned(), l))
            .into(),
    };
    tell(&mut s, Heard::Story(Story::Moods(Arc::new(heard.clone()))));
    let all = jodeldiplom::core::prep::MoodsSoFar {
        done: heard.of,
        energy: energy.clone(),
        brightness: brightness.clone(),
        ..heard
    };
    tell(&mut s, Heard::Story(Story::Moods(Arc::new(all))));
    if step == "moods" {
        return s;
    }
    tell(&mut s, Heard::Story(Story::Planning));
    for words in [
        "The band packs up at dawn; ",
        "the van hums the first bars ",
        "of the song",
    ] {
        tell(&mut s, Heard::Story(Story::Words(words.into())));
    }
    if step == "plan" {
        return s;
    }
    tell(&mut s, Heard::Story(Story::Reading));
    let of = 12;
    for index in 0..5 {
        tell(&mut s, Heard::Story(Story::Drawing(index + 1, of)));
        let scene = image::RgbaImage::from_fn(96, 96, |x, y| {
            let shade = (40 * index) as u8;
            image::Rgba([60 + x as u8, 40 + y as u8, 160 - shade, 255])
        });
        tell(
            &mut s,
            Heard::Story(Story::Scene {
                index,
                of,
                picture: Arc::new(scene),
            }),
        );
    }
    if step == "story" {
        tell(&mut s, Heard::Story(Story::Drawing(6, of)));
        return s;
    }
    // Its scenes given their depth, SHARP's Gaussians of the third just
    // made: a frame of them as from above and aside (made up: three
    // slabs of the picture standing apart, black behind).
    tell(&mut s, Heard::Story(Story::Cutting));
    let (w, h) = (512, 292);
    let frame = image::RgbaImage::from_fn(w, h, |x, y| {
        let (x, y) = (x as f32, y as f32);
        let slab = |left: f32, top: f32, shade: u8| {
            let skew = left + 0.35 * (y - top);
            (x > skew && x < skew + 150.0 && y > top && y < top + 150.0).then_some(shade)
        };
        match slab(250.0, 70.0, 90)
            .or(slab(170.0, 95.0, 150))
            .or(slab(90.0, 120.0, 220))
        {
            Some(shade) => image::Rgba([shade, 120, 255 - shade, 255]),
            None => image::Rgba([0, 0, 0, 255]),
        }
    });
    use jodeldiplom::work::scenes::splats::Maker;
    let latest = jodeldiplom::core::prep::SplatPreview {
        maker: Maker::Sharp,
        index: 2,
        of,
        picture: Arc::new(frame),
    };
    let made = Maker::ALL.map(|m| (m.label(), if m == Maker::Sharp { 3 } else { 0 }));
    tell(
        &mut s,
        Heard::Gaussians(jodeldiplom::core::GaussiansTold {
            scenes: of,
            made: made.into(),
            limits: Vec::new(),
            latest: Some(latest),
        }),
    );
    s
}

/// A made-up song's energy and brightness, window by window (5 s apart,
/// 42 windows): a quiet verse, a chorus that lifts and brightens, a dark
/// bridge, the chorus again.
fn made_up_moods() -> (Vec<f32>, Vec<f32>) {
    let energy = (0..42)
        .map(|k| {
            let t = k as f32;
            let chorus = if (12..20).contains(&k) || k >= 30 {
                0.55
            } else {
                -0.45
            };
            chorus + 0.12 * (t * 0.9).sin()
        })
        .collect();
    let brightness = (0..42)
        .map(|k| {
            let t = k as f32;
            let bridge = if (22..30).contains(&k) { -0.7 } else { 0.15 };
            bridge + 0.2 * (t * 0.4).cos()
        })
        .collect();
    (energy, brightness)
}

/// The Story tab on the queue's song with a made-up song's moods and no
/// story made: its curves, its sections' words and its wheel.
pub fn moods_tab(state: &State) -> State {
    use jodeldiplom::work::moods::panel::{Panel, Section};
    let mut s = state.clone();
    s.side = Side::Story;
    let song = jodeldiplom::core::story_tab::song(&s)
        .expect("a song queued")
        .to_path_buf();
    let (energy, brightness) = made_up_moods();
    let points = (energy.iter().zip(&brightness).enumerate())
        .map(|(k, (&e, &b))| (5.0 * k as f32 + 5.0, e, b))
        .collect();
    let section = |from: f32, to: f32, e: f32, b: f32, top: [(&'static str, f32); 3]| Section {
        from,
        to,
        energy: e,
        brightness: b,
        top: top.into(),
    };
    let panel = Panel {
        seconds: 215.0,
        points,
        sections: vec![
            section(
                0.0,
                60.0,
                -0.48,
                0.21,
                [("calm", 0.038), ("dreamy", 0.034), ("soft", 0.031)],
            ),
            section(
                60.0,
                100.0,
                0.52,
                0.27,
                [("uplifting", 0.036), ("happy", 0.030), ("summer", 0.024)],
            ),
            section(
                100.0,
                150.0,
                -0.41,
                -0.63,
                [("melancholic", 0.044), ("dark", 0.039), ("sad", 0.031)],
            ),
            section(
                150.0,
                215.0,
                0.57,
                0.18,
                [("energetic", 0.033), ("positive", 0.029), ("party", 0.021)],
            ),
        ],
        song: (0.04, 0.02),
        wheel: [
            ("dreamy", 0.041),
            ("romantic", 0.033),
            ("emotional", 0.029),
            ("uplifting", 0.026),
            ("melancholic", 0.022),
            ("calm", 0.019),
            ("summer", 0.012),
            ("party", 0.008),
        ]
        .into(),
    };
    s.story_tab.asked = Some((song.clone(), jodeldiplom::core::story_tab::Along::default()));
    s.story_tab.read = Some((song.clone(), Err("no scenes drawn for it".into())));
    s.story_tab.moods_asked = Some((song.clone(), false));
    s.story_tab.moods = Some((song, Some(Arc::new(panel))));
    s
}
