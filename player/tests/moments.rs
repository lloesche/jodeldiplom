//! The game's moments sound as pinned, note for note and sample for
//! sample: every event the
//! conductor is told (every tier's rung, chime, phrase and streak lost,
//! a run of words up past the top, the payout, the jackpot, the rescue
//! shot and the word it saves, the
//! announcer's calls, the diploma's moments and a preparation's results)
//! and every sound of the Synth tab, in a few keys (and none), at a few
//! tempos and grids (one in three, one with sung lines in the way, the
//! free clock) and two rates, in Classic; and in every other theme at one
//! of each, in no key and one. What each sends the synth is digested
//! (every command, its numbers to the bit, each note's patch by what the
//! synth holds in its slot, not by the slot's place in the bank) and, for
//! a representative set of pieces in every theme, what the synth renders
//! from it (every sample, to the bit); the digests are pinned in
//! `tests/snapshots/moments.txt` (set `UPDATE_SNAPSHOTS=1` to rewrite
//! them after a change meant to be heard). With `MOMENTS_DUMP=<folder>` it writes what
//! each piece sends there instead, a command a line, so two builds can be
//! compared piece by piece.

use std::fmt::Write as _;
use std::path::PathBuf;

use jodel_rhythm::key::Key;
use jodel_rhythm::{Analysis, Region};
use jodel_synth::{Command, Cue, Synth};
use jodeldiplom::sfx::bench::{Bench, SOUNDS};
use jodeldiplom::sfx::conductor::{Called, Clock, Conductor, Diploma, Event, Sheet};
use jodeldiplom::theme::{Theme, CLASSIC, THEMES};
use jodeldiplom::tiers::Tier;
use xxhash_rust::xxh3::xxh3_64;

/// Where a piece starts: off the grid, so where it lands matters.
const AT: u64 = 37_123;

/// The keys: none, A minor, C major, A minor heard a fourth up, F sharp
/// major heard a semitone down.
fn keys() -> Vec<(&'static str, Option<(Key, i8)>)> {
    vec![
        ("nokey", None),
        ("aminor", Some((Key::on(9, true), 0))),
        ("cmajor", Some((Key::on(0, false), 0))),
        ("dminor", Some((Key::on(9, true), 5))),
        ("fmajor", Some((Key::on(6, false), -1))),
    ]
}

/// A song at `bpm` in bars of `bar` beats from 0 s, sure.
fn song(bpm: f64, bar: usize) -> Analysis {
    let gap = 60.0 / bpm;
    let beats: Vec<f64> = (0..600).map(|k| gap * f64::from(k)).collect();
    Analysis {
        downbeats: (0..600).step_by(bar).collect(),
        local_bpm: vec![bpm; beats.len()],
        regions: vec![Region {
            start: 0.0,
            end: 600.0,
            confidence: 0.9,
        }],
        beats,
        ..Analysis::default()
    }
}

/// The clocks: steady at 120 and at 97.3 (a bar's first beat off frame
/// 0), a song in three at 133.7 with sung lines about where the pieces
/// land, and the free clock.
fn clocks(rate: u32) -> Vec<(&'static str, Clock)> {
    let r = u64::from(rate);
    let lines = [
        Some((r / 2, r * 2)),
        Some((r * 3, r * 5)),
        Some((r * 7, r * 9)),
        None,
    ];
    vec![
        ("steady120", Clock::steady(rate, 120.0, 0)),
        ("steady97", Clock::steady(rate, 97.3, 12_345)),
        (
            "three134",
            Clock::from_analysis(&song(133.7, 3), 0.0, 0, f64::from(rate), lines),
        ),
        ("free", Clock::free(rate)),
    ]
}

/// A piece: what it is called and what it tells a conductor.
type Piece = (String, Tell);

/// What a piece tells a conductor, its commands sent where.
type Tell = Box<Play>;

/// The same, as it is called.
type Play = dyn Fn(&mut Conductor, &mut Vec<Command>);

/// Every piece the conductor is told.
fn pieces(rate: u32) -> Vec<Piece> {
    let mut p: Vec<Piece> = Vec::new();
    let second = u64::from(rate);
    let mut add = |name: String, f: Tell| {
        p.push((name, f));
    };
    // A run of words up past the top rung, lost at ×16 and built up
    // again, a rescue shot in it.
    add(
        "run".into(),
        Box::new(move |c, out| {
            let mut at = AT;
            let mut streak = 0;
            for k in 0..300u32 {
                streak += 1;
                if k == 90 {
                    c.event(out, at, Event::Lost(Tier::ALL[2]));
                    streak = 1;
                }
                if k == 60 {
                    c.event(out, at, Event::Zap { pan: 0.4 });
                }
                let pan = ((k % 7) as f32 - 3.0) / 3.5;
                let size = (k % 5) as f32 / 4.0;
                c.event(out, at, Event::Word { streak, pan, size });
                at += second * 27 / 100 + u64::from(k % 3) * 911;
            }
        }),
    );
    // Words a few apart, as sung slowly (no clinks thick), and a jump.
    add(
        "jumps".into(),
        Box::new(move |c, out| {
            let mut at = AT;
            for streak in [
                1, 2, 7, 8, 19, 39, 40, 41, 74, 75, 76, 119, 120, 121, 122, 250,
            ] {
                c.event(
                    out,
                    at,
                    Event::Word {
                        streak,
                        pan: -0.2,
                        size: 1.0,
                    },
                );
                at += second * 6 / 10;
            }
        }),
    );
    for t in Tier::ALL {
        let streak = t.spec().streak;
        add(
            format!("rung-{}", t.name()),
            Box::new(move |c, out| {
                c.event(
                    out,
                    AT - 5_000,
                    Event::Word {
                        streak: streak - 1,
                        pan: 0.0,
                        size: 0.5,
                    },
                );
                c.event(
                    out,
                    AT,
                    Event::Word {
                        streak,
                        pan: 0.1,
                        size: 0.5,
                    },
                );
                c.event(
                    out,
                    AT + second,
                    Event::Word {
                        streak: streak + 1,
                        pan: 0.0,
                        size: 0.0,
                    },
                );
            }),
        );
        add(
            format!("phrase-{}", t.name()),
            Box::new(move |c, out| {
                c.event(out, AT, Event::Phrase(t));
            }),
        );
        add(
            format!("lost-{}", t.name()),
            Box::new(move |c, out| {
                c.event(out, AT, Event::Lost(t));
            }),
        );
        add(
            format!("best-{}", t.name()),
            Box::new(move |c, out| {
                c.event(out, AT, Event::Diploma(Diploma::Rung(t)));
            }),
        );
        for called in [Called::Name(t), Called::Times(t)] {
            add(
                format!("call-{called:?}"),
                Box::new(move |c, out| {
                    c.announce(out, AT, AT + 2_000, called);
                }),
            );
        }
    }
    let tiers = std::iter::once(None).chain(Tier::ALL.map(Some));
    for tier in tiers {
        let name = tier.map_or("none", Tier::name);
        add(
            format!("points-{name}"),
            Box::new(move |c, out| {
                c.event(out, AT, Event::Diploma(Diploma::Points(tier)));
            }),
        );
        add(
            format!("gem-{name}"),
            Box::new(move |c, out| {
                c.event(out, AT, Event::Diploma(Diploma::Gem { tier, pan: -0.3 }));
            }),
        );
    }
    add(
        "jackpot".into(),
        Box::new(|c, out| {
            c.event(out, AT, Event::Jackpot);
        }),
    );
    add(
        "payout".into(),
        Box::new(|c, out| {
            c.payout(out, AT);
        }),
    );
    add(
        "zap".into(),
        Box::new(|c, out| {
            c.event(out, AT, Event::Zap { pan: -0.7 });
        }),
    );
    add(
        "saved".into(),
        Box::new(|c, out| {
            c.event(out, AT, Event::Saved);
        }),
    );
    add(
        "countup".into(),
        Box::new(move |c, out| {
            for k in 0..23 {
                let tick = Event::Diploma(Diploma::Tick { k, of: 23 });
                c.event(out, AT + u64::from(k) * second / 17, tick);
            }
        }),
    );
    add(
        "found".into(),
        Box::new(move |c, out| {
            for step in 0..7 {
                c.event(
                    out,
                    AT + u64::from(step) * second / 3,
                    Event::Found { step },
                );
            }
        }),
    );
    add(
        "sheet".into(),
        Box::new(move |c, out| {
            for (k, sound) in Sheet::ALL.into_iter().enumerate() {
                let at = AT + k as u64 * second * 3;
                let sheet = Diploma::Sheet {
                    sound,
                    gain: 0.8,
                    pan: 0.25,
                };
                c.event(out, at, Event::Diploma(sheet));
            }
        }),
    );
    // A streak lost while its payout and held sounds wait, and a seek.
    add(
        "lost-mid".into(),
        Box::new(move |c, out| {
            let top = Tier::TOP.spec().streak;
            for (k, streak) in (top - 3..top + 3).enumerate() {
                let at = AT + k as u64 * second / 4;
                c.event(
                    out,
                    at,
                    Event::Word {
                        streak,
                        pan: 0.0,
                        size: 0.2,
                    },
                );
            }
            c.event(out, AT + second * 2, Event::Lost(Tier::TOP));
            c.event(
                out,
                AT + second * 3,
                Event::Word {
                    streak: 1,
                    pan: 0.0,
                    size: 0.2,
                },
            );
            c.cancel(out, AT + second * 4);
        }),
    );
    p
}

/// What `piece` sends from a conductor at `rate` on `clock` in `key`, in
/// `theme`, and the synth it is for.
fn sent(
    (rate, theme): (u32, &Theme),
    clock: Clock,
    key: Option<(Key, i8)>,
    piece: &dyn Fn(&mut Conductor, &mut Vec<Command>),
) -> (Vec<Command>, Synth) {
    let (mut c, synth) = Conductor::new(rate, theme);
    c.time_by(clock);
    match key {
        Some((k, shift)) => c.set_key(Some(&k), shift),
        None => c.set_key(None, 0),
    }
    let mut out = Vec::new();
    piece(&mut c, &mut out);
    (out, synth)
}

/// A digest of `commands`, every number to the bit, each note's patch by
/// what `synth` has in its slot (not the slot's number: where a sound sits
/// in the bank is no part of how it sounds).
fn digest(commands: &[Command], synth: &Synth) -> String {
    let mut text = String::new();
    for c in commands {
        match c {
            Command::At {
                frame,
                tag,
                cue:
                    Cue::Note {
                        patch,
                        note,
                        length,
                    },
            } => {
                let held = format!("{:?}", synth.patch(*patch));
                let _ = writeln!(
                    text,
                    "{frame} {tag:?} {note:?} {length:?} {:016x}",
                    xxh3_64(held.as_bytes())
                );
            }
            other => {
                let _ = writeln!(text, "{other:?}");
            }
        }
    }
    format!("{:016x}", xxh3_64(text.as_bytes()))
}

/// A digest of what `synth` renders of `commands` over `seconds`, every
/// sample to the bit.
fn rendered(mut synth: Synth, commands: Vec<Command>, seconds: u32) -> String {
    for c in commands {
        synth.command(c);
    }
    let rate = synth.rate() as usize;
    let mut bytes = Vec::new();
    let mut block = vec![0.0f32; 2 * rate / 10];
    for _ in 0..seconds * 10 {
        synth.render_to(&mut block);
        bytes.extend(block.iter().flat_map(|s| s.to_bits().to_le_bytes()));
    }
    format!("{:016x}", xxh3_64(&bytes))
}

/// Every digest, a line each: every piece in Classic in every key, at
/// every clock and both rates, what it sends (and, for some, the samples);
/// then every other theme's at one rate and clock, in no key and one, its
/// samples too (a theme is the patches its pieces play on).
fn digests() -> String {
    let mut text = String::new();
    for theme in THEMES {
        let classic = theme.name == CLASSIC.name;
        for rate in [48_000, 44_100] {
            for (clock_name, clock) in clocks(rate) {
                for (key_name, key) in keys() {
                    let other = rate == 48_000
                        && clock_name == "steady97"
                        && matches!(key_name, "nokey" | "aminor");
                    if !classic && !other {
                        continue;
                    }
                    for (name, piece) in pieces(rate) {
                        let line = piece_line(
                            theme,
                            (rate, clock_name, clock),
                            (key_name, key),
                            (&name, &*piece),
                        );
                        if let Some(line) = line {
                            text += &line;
                            text.push('\n');
                        }
                    }
                }
            }
        }
    }
    // The Synth tab's sounds, each as its bench plays it.
    let (_, synth) = Conductor::new(48_000, &CLASSIC);
    for (key_name, key) in keys() {
        for bpm in [120.0, 88.8] {
            for (k, sound) in SOUNDS.iter().enumerate() {
                let mut bench = Bench::new(48_000);
                let mut out: Vec<Command> = Vec::new();
                let key = key.map(|(k, _)| k);
                bench.play(&mut out, 1_000, sound.what, (&CLASSIC, key.as_ref(), bpm));
                let atoms: Vec<&str> = sound.instruments.iter().map(String::as_str).collect();
                let _ = writeln!(
                    text,
                    "bench {key_name} {bpm} {k} {} {}",
                    digest(&out, &synth),
                    atoms.join(",")
                );
            }
        }
    }
    text
}

/// The line of the piece `name` in `theme` at `rate` on `clock` in `key`
/// (none: dumped, see the module).
fn piece_line(
    theme: &Theme,
    (rate, clock_name, clock): (u32, &str, Clock),
    (key_name, key): (&str, Option<(Key, i8)>),
    (name, piece): (&str, &Play),
) -> Option<String> {
    let (commands, synth) = sent((rate, theme), clock, key, piece);
    let classic = theme.name == CLASSIC.name;
    let theme_name = theme.name;
    if let Some(dir) = std::env::var_os("MOMENTS_DUMP") {
        // What each piece sends, a command a line, to compare two builds
        // by (nothing digested).
        let lines: String = commands.iter().map(|c| format!("{c:?}\n")).collect();
        let file = format!("{theme_name}-{rate}-{clock_name}-{key_name}-{name}.txt");
        let path = PathBuf::from(dir).join(file);
        durable::write_atomic(&path, lines.as_bytes()).unwrap();
        return None;
    }
    let mut line = format!(
        "{theme_name} {rate} {clock_name} {key_name} {name} {}",
        digest(&commands, &synth)
    );
    // The samples too: a representative slice in every theme (rung-Diva,
    // phrase-Diva, jackpot, lost-mid at 48 kHz steady97 in A minor), plus
    // Classic's run and sheet on the free clock — enough to pin every
    // theme's rendered synth output without rendering hours of audio.
    let sampled = rate == 48_000
        && ((clock_name == "steady97"
            && key_name == "aminor"
            && matches!(name, "rung-Diva" | "phrase-Diva" | "jackpot" | "lost-mid"))
            || (classic
                && clock_name == "free"
                && key_name == "nokey"
                && matches!(name, "run" | "sheet")));
    if sampled {
        let seconds = match name {
            "run" | "sheet" => 10,
            _ => 4,
        };
        let _ = write!(line, " {}", rendered(synth, commands, seconds));
    }
    Some(line)
}

#[test]
fn every_moment_sounds_as_it_did() {
    let text = digests();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots/moments.txt");
    if std::env::var_os("UPDATE_SNAPSHOTS").is_some() {
        durable::write_atomic(&path, text.as_bytes()).unwrap();
        return;
    }
    let pinned = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("no {}; run with UPDATE_SNAPSHOTS=1", path.display()))
        .replace("\r\n", "\n");
    let differ: Vec<String> = (pinned.lines().zip(text.lines()))
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("  was {a}\n  now {b}"))
        .collect();
    assert!(
        differ.is_empty() && pinned.lines().count() == text.lines().count(),
        "{} of {} differ:\n{}",
        differ.len(),
        text.lines().count(),
        differ.join("\n")
    );
}
