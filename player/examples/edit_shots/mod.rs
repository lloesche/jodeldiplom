//! Karaoke mode's Edit Mode for the shots ([`super`]): a made-up song to
//! edit ([`edit_song`]), its shots ([`edit_shots`]) and its labels in rows
//! ([`label_rows`]).

use std::sync::Arc;

use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::{Action, Screen, Side, State};
use jodeldiplom::theme::Theme;

use super::{common, generated};
/// A made-up song for Karaoke mode's Edit Mode on the Transition tab's
/// tracks: two lines sung from 62 s on the playing track, its voice's stem
/// and its melody made from them (each word's attack, its held note with a
/// little vibrato, its release, a tune up and down a scale), and the words
/// as the aligner timed them a little off the voice in places, the second
/// line's first two a backing vocal; Karaoke mode on it, the song paused in
/// the first line, Edit Mode on (slid in).
pub fn edit_song(theme: &'static Theme) -> (State, Vec<jodeldiplom::core::Effect>) {
    use jodel_lyrics::{Lyrics, Source};
    use jodel_rhythm::waveform::FPS;
    use jodeldiplom::core::{Rhythm, Rhythmed};
    let mut state = generated(theme);
    state.side = Side::Karaoke;
    let index = state.playing.track.as_ref().map_or(1, |t| t.index);
    let path = state.queue.paths[index].clone();
    let lines: [&[(&str, f64)]; 2] = [
        &[
            ("Mister", 0.55),
            ("rock", 0.35),
            ("and", 0.2),
            ("roll,", 0.7),
            ("take", 0.3),
            ("me", 0.25),
            ("home", 0.45),
            ("tonight", 0.95),
        ],
        &[
            ("(oh", 0.3),
            ("yeah)", 0.5),
            ("the", 0.2),
            ("lights", 0.45),
            ("are", 0.25),
            ("low", 0.6),
            ("along", 0.4),
            ("the", 0.2),
            ("river", 1.0),
        ],
    ];
    // Where each word is sung.
    let mut sung = Vec::new();
    let mut t = 62.0;
    for line in lines {
        for &(_, length) in line {
            sung.push((t, t + length));
            t += length + 0.09;
        }
        t += 1.1;
    }
    let text: String = lines
        .iter()
        .map(|l| l.iter().map(|w| w.0).collect::<Vec<_>>().join(" ") + "\n")
        .collect();
    let mut timed = Lyrics::parse_text(&text, Source::Lrclib);
    // The aligner a little off in places: "roll," early, "lights" short.
    let off = |k: usize| match k {
        3 => (-0.12, -0.18),
        11 => (0.0, -0.2),
        _ => (0.0, 0.0),
    };
    for (k, w) in timed
        .lines
        .iter_mut()
        .flat_map(|l| &mut l.words)
        .enumerate()
    {
        let (a, b) = sung[k];
        let (da, db) = off(k);
        (w.start, w.end, w.confidence) = (Some(a + da), Some(b + db), 0.8);
        w.raw = Some((a, b));
    }
    timed.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:shots", 1));
    timed.timing.detail = jodel_lyrics::Detail::Words;
    // The voice's stem and its melody from what is sung.
    let Some(Rhythm::Ready(r)) = state.rhythm.get(&path).cloned() else {
        panic!("the playing track is analysed");
    };
    let mut waveform = common::waveform(245.0, 128.0, 0.4, 1e9);
    let level = |t: f64| -> f64 {
        sung.iter()
            .map(|&(a, b)| {
                if t < a - 0.01 || t > b + 0.08 {
                    return 0.0;
                }
                let attack = ((t - a) / 0.03).clamp(0.0, 1.0);
                let release = (1.0 - (t - b) / 0.08).clamp(0.0, 1.0);
                let held =
                    0.82 + 0.1 * ((t - a) * 34.0).sin() - 0.25 * ((t - a) / (b - a)).min(1.0);
                attack * release * held.max(0.3)
            })
            .fold(0.0, f64::max)
    };
    if let Some(stems) = waveform.stems.as_mut() {
        let vocals = &mut stems[3];
        for (i, (peak, rms)) in vocals.peak.iter_mut().zip(&mut vocals.rms).enumerate() {
            let breath = 0.03 + 0.02 * ((i as f64) * 0.37).sin().abs();
            let v = level(i as f64 / FPS).max(breath);
            *peak = (v * 235.0) as u8;
            *rms = (v * 170.0) as u8;
        }
    }
    if let Some(melody) = waveform.melody.as_mut() {
        let tune = [0, 2, 4, 5, 7, 5, 4, 2, 0, 4, 7, 9, 7, 4, 2, 0, 2];
        for (i, (cents, sure)) in melody.cents.iter_mut().zip(&mut melody.sure).enumerate() {
            let t = i as f64 / FPS;
            let k = sung.iter().position(|&(a, b)| t >= a && t < b);
            (*cents, *sure) = match k {
                Some(k) => ((6000 + 100 * tune[k % tune.len()]) as u16, 255),
                None => (0, 0),
            };
        }
    }
    state.rhythm.insert(
        path.clone(),
        Rhythm::Ready(Arc::new(Rhythmed::new(
            (*r.analysis).clone(),
            Some(waveform),
        ))),
    );
    state.karaoke.lyrics.insert(
        path,
        jodeldiplom::core::karaoke::SongLyrics::Found {
            lyrics: Arc::new(Lyrics::parse_text(&text, Source::Lrclib)),
            shown: Arc::new(timed),
            found: None,
        },
    );
    state.screen = Screen::Karaoke;
    state.karaoke.lyrics_wanted = jodeldiplom::core::karaoke::lyrics_wanted(&state);
    state.playing.state = jodel_playback::PlayState::Paused;
    state.playing.position = 63.1;
    state.drawn_heard = Some(63.1);
    let effects = jodeldiplom::core::update(&mut state, Action::Op(Op::KaraokeEdit));
    let slid = state.now_ms + jodeldiplom::core::karaoke::edit::SLIDE_MS;
    jodeldiplom::core::update(&mut state, Action::Tick(slid));
    (state, effects)
}

/// The song's notes made from its lyrics as shown and its melody, as the
/// microphone's thread makes them each frame: the stage lays its words out
/// from them.
fn sung_notes(state: &mut State) {
    use jodeldiplom::core::karaoke::{lyrics_of, song_index, SongLyrics};
    let index = song_index(state).expect("a song");
    let path = state.queue.paths[index].clone();
    let Some(SongLyrics::Found { shown, .. }) = lyrics_of(state, index) else {
        return;
    };
    let shown = Arc::clone(shown);
    let waveform = match state.rhythm.get(&path) {
        Some(jodeldiplom::core::Rhythm::Ready(r)) => r.waveform.clone(),
        _ => None,
    };
    if let Some(waveform) = waveform {
        state.karaoke.singing.prepare(&path, &shown, &waveform);
    }
}

/// Edit Mode's shots: "home" moved a little later and "roll," sliding up a
/// fourth, "roll," selected (`karaoke-edit`); Inspect open on its rows
/// (`karaoke-edit-inspector`), its Tracks list open (`-tracks`), a row
/// hidden (`-hidden`), paged on (`-paged`), a label's end held (`-held`:
/// the guides down its panels), Edit Mode left (`-left`); "tonight" being written
/// (`karaoke-edit-word`); the second line being written
/// (`karaoke-edit-line`); leaving with the edits not saved
/// (`karaoke-edit-ask`); the song's versions listed (`karaoke-edit-versions`,
/// while the takes are read `-reading`), a take shown read only
/// (`karaoke-edit-take`) and the list open over it (`-take-versions`); a
/// stretch marked over the waveform and the rows (`-inspector-mark`, with
/// Inspect closed `karaoke-edit-mark`), carried onto the pill lane
/// (`-mark-carried`) and let go of there (`-mark-dropped`).
pub fn edit_shots(theme: &'static Theme) -> Vec<(&'static str, State)> {
    use jodeldiplom::core::karaoke::edit::stretch::StretchAct;
    use jodeldiplom::core::karaoke::edit::{EditAct, Showing};
    use jodeldiplom::core::lyric_edit::Part;
    let act = |s: &mut State, what: EditAct| {
        jodeldiplom::core::update(s, Action::KaraokeEdit(what));
    };
    // `up`: a share of the lane from its middle to its top, as the pointer
    // gives it.
    let drag = |s: &mut State, (line, word): (usize, usize), part, (secs, up): (f64, f64)| {
        act(s, EditAct::Hold { line, word, part });
        let across = secs != 0.0;
        act(s, EditAct::Drag { secs, up, across });
        act(s, EditAct::Drop);
        sung_notes(s);
    };
    let (mut base, effects) = edit_song(theme);
    sung_notes(&mut base);
    // Two takes of the same words, one deliberately late by over a second.
    let mut inspector = base.clone();
    for effect in effects {
        if let jodeldiplom::core::Effect::LyricVersions(path, id) = effect {
            let original = jodeldiplom::core::karaoke::edit::edit_mode(&inspector)
                .unwrap()
                .editor
                .lyrics
                .clone();
            let original_detected = original.clone();
            let mut late = original.clone();
            late.timing.origin =
                jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:shots", 2));
            for w in late.lines.iter_mut().flat_map(|l| &mut l.words) {
                w.start = w.start.map(|t| t + 1.1);
                w.end = w.end.map(|t| t + 1.1);
            }
            use jodeldiplom::core::karaoke::edit::labels::{Label, LabelKind};
            let label = |kind, start, end| Label { kind, start, end };
            let read = jodeldiplom::core::karaoke::edit::takes::Read {
                path,
                id,
                takes: Ok(vec![Arc::new(original), Arc::new(late)]),
                // Overlapping labels: the pill box stacks them in three rows.
                labels: Some(vec![
                    label(LabelKind::BackingVocals, 61.6, 64.9),
                    label(LabelKind::Breath, 62.55, 62.8),
                    label(LabelKind::Vocalise, 63.4, 64.3),
                    label(LabelKind::ShoutOrLaugh, 64.0, 64.6),
                    label(LabelKind::Unclear, 65.2, 66.0),
                ]),
                detected: Ok(Arc::new(original_detected.clone())),
            };
            jodeldiplom::core::update(&mut inspector, Action::EditRead(Box::new(read)));
        }
    }
    // The song's versions: their list open on the draft, a take shown
    // read only (Use this beside it), and the list open over it; and the
    // list while the takes are still read.
    let mut versions = inspector.clone();
    act(&mut versions, EditAct::Versions);
    let mut take = inspector.clone();
    act(&mut take, EditAct::Show(Showing::Take(0)));
    sung_notes(&mut take);
    let mut take_versions = take.clone();
    act(&mut take_versions, EditAct::Versions);
    let mut reading = base.clone();
    act(&mut reading, EditAct::Versions);
    act(&mut inspector, EditAct::Audit);
    use jodeldiplom::core::karaoke::edit::inspect::{Act, Evidence};
    // Inspect open on a song its preparation has not kept the vocal tracks
    // of: said so on its panel, nothing made meanwhile.
    let mut unprepared = None;
    let requests = jodeldiplom::core::update(
        &mut inspector,
        Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)),
    );
    for request in requests {
        if let jodeldiplom::core::Effect::InspectVoice(path, id) = request {
            let mut not_kept = inspector.clone();
            use jodeldiplom::work::lyrics::evidence::Standing;
            use jodeldiplom::work::lyrics::tracks::{NoTracks, NotPrepared};
            let why = NoTracks::NotPrepared {
                why: NotPrepared::Evidence(Standing::Missing),
                gave_up: None,
            };
            jodeldiplom::core::update(
                &mut not_kept,
                Action::InspectRead(path.clone(), id, Err(why)),
            );
            sung_notes(&mut not_kept);
            unprepared = Some(not_kept);
            let mut voice = vec![0.; 76 * 16000];
            for (k, (_, w)) in jodeldiplom::core::karaoke::edit::edit_mode(&inspector)
                .unwrap()
                .editor
                .lyrics
                .words()
                .enumerate()
            {
                let Some((a, b)) = w.raw.or(w.start.zip(w.end)) else {
                    continue;
                };
                for (i, sample) in voice
                    .iter_mut()
                    .enumerate()
                    .take((b * 16000.) as usize)
                    .skip((a * 16000.) as usize)
                {
                    let t = i as f64 / 16000. - a;
                    let phase = std::f64::consts::TAU * t * (160. + (k % 4) as f64 * 22.);
                    let signal: f64 = (1..=12).map(|h| (phase * h as f64).sin() / h as f64).sum();
                    *sample =
                        (0.15 * signal + 0.07 * (phase * 23.).sin() * (-t * 28.).exp()) as f32;
                }
            }
            let empty = jodel_lyrics::ctc::Emissions {
                tokens: 0,
                logp: vec![],
                frame_seconds: 0.02,
            };
            let heard = |start, end, text: &str| jodel_lyrics::asr::Part {
                start,
                end,
                text: text.into(),
            };
            let windows = [
                heard(60., 63., "Mister rock"),
                heard(
                    61.5,
                    64.5,
                    "Mister rock and roll, take me home tonight, let me hear you sing",
                ),
                heard(
                    63.,
                    66.,
                    "And roll, take me home tonight, take me home tonight",
                ),
                heard(64.5, 67.5, "Take me home tonight"),
                heard(66., 69., "Tonight"),
            ];
            let parts = [heard(45.,70.,"Mister rock and roll, take me home tonight. The scene goes quiet and the band comes back for one more song. The lights are low, the crowd sings along.")];

            let capture = jodeldiplom::work::lyrics::evidence::Capture {
                voice,
                pitch: Default::default(),
                transcript: jodel_lyrics::asr::Transcript {
                    parts: parts.to_vec(),
                    ..Default::default()
                },
                glimpses: windows.to_vec(),
                emissions: empty,
            };
            let tracks = jodeldiplom::work::lyrics::tracks::VocalTracks::of(&capture);
            let ev = Evidence::of(tracks);
            jodeldiplom::core::update(
                &mut inspector,
                Action::InspectRead(path, id, Ok(Arc::new(ev))),
            );
        }
    }
    // A label selected.
    {
        use jodeldiplom::core::karaoke::edit::labels::LabelAct;
        // The Vocalise label (third by start), by its body.
        let press = LabelAct::Press {
            time: 63.8,
            label: 2,
            part: Part::Middle,
        };
        act(&mut inspector, EditAct::Label(press));
        act(&mut inspector, EditAct::Drop);
    }
    sung_notes(&mut inspector);
    let mut tracks = inspector.clone();
    act(
        &mut tracks,
        EditAct::Inspect(jodeldiplom::core::karaoke::edit::inspect::Act::Tracks),
    );
    // Inspect's rows with the raw CTC's hidden; paged on to the rows that
    // did not fit; a label's end held and dragged later (the guides down
    // the panels); Edit Mode left (Karaoke mode as it is).
    let mut hidden = inspector.clone();
    act(
        &mut hidden,
        EditAct::Inspect(Act::Row(
            jodeldiplom::core::karaoke::edit::inspect::TrackKind::RawCtc,
        )),
    );
    let mut paged = inspector.clone();
    act(&mut paged, EditAct::Inspect(Act::Page(2)));
    let mut held = inspector.clone();
    {
        use jodeldiplom::core::karaoke::edit::labels::LabelAct;
        let press = LabelAct::Press {
            time: 64.3,
            label: 2,
            part: Part::End,
        };
        act(&mut held, EditAct::Label(press));
        act(&mut held, EditAct::Label(LabelAct::Drag(64.7)));
    }
    // A stretch marked over the waveform and the rows (the end of "roll,"
    // into "take"), carried down onto the pill lane (the word it places
    // shown there, "roll," and "take" trimmed back to its edges, the
    // guides down the rows), and let go of there (the word written at
    // once, its text selected); and marked with Inspect closed.
    let mark = |s: &State| {
        let mut s = s.clone();
        act(&mut s, EditAct::Stretch(StretchAct::Draw(63.7, 64.3)));
        s
    };
    let marked = mark(&inspector);
    let mut carried = marked.clone();
    act(&mut carried, EditAct::Stretch(StretchAct::Carry(true)));
    sung_notes(&mut carried);
    let mut dropped = carried.clone();
    act(&mut dropped, EditAct::Stretch(StretchAct::Let));
    sung_notes(&mut dropped);
    let mut left = inspector.clone();
    left.karaoke.edit = None;
    left.karaoke.edit_slide = None;
    drag(&mut base, (0, 6), Part::Middle, (0.08, 0.0));
    drag(&mut base, (0, 3), Part::End, (0.0, 0.6));
    let double = |s: &mut State, what: &dyn Fn(&mut State)| {
        what(s);
        what(s);
        sung_notes(s);
    };
    let mut word = base.clone();
    double(&mut word, &|s| {
        act(
            s,
            EditAct::Hold {
                line: 0,
                word: 7,
                part: Part::Middle,
            },
        );
        act(s, EditAct::Drop);
    });
    act(&mut word, EditAct::Draft("tonite".into()));
    let mut line = base.clone();
    double(&mut line, &|s| act(s, EditAct::PressLine(1)));
    act(
        &mut line,
        EditAct::Draft("(oh yeah) the lights are low along the river bend".into()),
    );
    let mut ask = base.clone();
    jodeldiplom::core::update(&mut ask, Action::Op(Op::KaraokeEdit));
    // The ruler zoomed all the way out and all the way in (Inspect's
    // zoom), and with the tempo off: times only, no bars.
    let zoomed = |by: f64| {
        let mut s = base.clone();
        act(&mut s, EditAct::Inspect(Act::Zoom(by)));
        s
    };
    let (ruler_out, ruler_in) = (zoomed(-64.0), zoomed(64.0));
    let mut no_tempo = base.clone();
    no_tempo.config.bpm = false;
    let marked_closed = mark(&base);
    vec![
        ("karaoke-edit-ruler-out", ruler_out),
        ("karaoke-edit-ruler-in", ruler_in),
        ("karaoke-edit-ruler-no-tempo", no_tempo),
        ("karaoke-edit", base),
        ("karaoke-edit-inspector", inspector),
        ("karaoke-edit-inspector-tracks", tracks),
        ("karaoke-edit-inspector-hidden", hidden),
        ("karaoke-edit-inspector-paged", paged),
        ("karaoke-edit-inspector-held", held),
        ("karaoke-edit-inspector-left", left),
        ("karaoke-edit-inspector-mark", marked),
        ("karaoke-edit-inspector-mark-carried", carried),
        ("karaoke-edit-inspector-mark-dropped", dropped),
        ("karaoke-edit-mark", marked_closed),
        (
            "karaoke-edit-inspector-unprepared",
            unprepared.expect("Inspect asked for the vocal tracks"),
        ),
        ("karaoke-edit-word", word),
        ("karaoke-edit-line", line),
        ("karaoke-edit-ask", ask),
        ("karaoke-edit-versions", versions),
        ("karaoke-edit-versions-reading", reading),
        ("karaoke-edit-take", take),
        ("karaoke-edit-take-versions", take_versions),
    ]
}

/// Edit Mode's labels in 1, 3, 5 and 8 rows (each overlapping every one
/// placed before it, so each lies under them all), Inspect open
/// (`karaoke-edit-labels-N`) and closed (`karaoke-edit-labels-N-closed`),
/// scrolled to the one placed last, and to the top (`-top`):
/// from `inspector`'s state, its own labels taken out first.
pub fn label_rows(inspector: &State) -> Vec<(String, State)> {
    use jodeldiplom::core::karaoke::edit::labels::{LabelAct, LabelKind, Seen};
    use jodeldiplom::core::karaoke::edit::{inspect::Act, view, EditAct};
    let act = |s: &mut State, what: EditAct| {
        jodeldiplom::core::update(s, Action::KaraokeEdit(what));
    };
    let seen = |s: &mut State, what: Seen| {
        jodeldiplom::core::update(s, Action::LabelsSeen(what));
    };
    let mut none = inspector.clone();
    while let Some(l) = view(&none).and_then(|e| e.labels.list.first().copied()) {
        let press = LabelAct::Press {
            time: l.start,
            label: 0,
            part: jodeldiplom::core::lyric_edit::Part::Middle,
        };
        act(&mut none, EditAct::Label(press));
        act(&mut none, EditAct::Drop);
        act(&mut none, EditAct::Delete);
    }
    // Each scrolled to the label placed last, and to the top (`-top`) where
    // they scroll at all.
    let cases = [1, 3, 5, 8].into_iter().flat_map(|n| {
        let tops: &[bool] = if n > 2 { &[false, true] } else { &[false] };
        tops.iter().map(move |&top| (n, top))
    });
    let mut out = Vec::new();
    for (n, top) in cases {
        let mut s = none.clone();
        for k in 0..n {
            let kind = LabelKind::ALL[k % LabelKind::ALL.len()];
            let start = 62.1 + 0.3 * k as f64;
            let over = Some((start, start + 1.6 + 0.2 * (k % 3) as f64));
            seen(&mut s, Seen::Carry { kind, over });
            act(&mut s, EditAct::Label(LabelAct::Place));
        }
        if top {
            let up = -i32::try_from(n).unwrap_or(i32::MAX);
            act(&mut s, EditAct::Label(LabelAct::Scroll(up)));
        }
        let mut shut = s.clone();
        act(&mut shut, EditAct::Inspect(Act::Toggle));
        let top = if top { "-top" } else { "" };
        out.push((format!("karaoke-edit-labels-{n}{top}"), s));
        out.push((format!("karaoke-edit-labels-{n}-closed{top}"), shut));
    }
    out
}
