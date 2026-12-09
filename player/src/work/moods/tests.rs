use super::*;

/// An embedding of length one, different for each `k`.
fn embedding(k: usize) -> Vec<f32> {
    let v: Vec<f32> = (0..words::DIM)
        .map(|i| ((i * 31 + k * 17) as f32 * 0.37).sin())
        .collect();
    clap::normalised(v)
}

fn moods(n: usize) -> Moods {
    let spans: Vec<(f32, f32)> = (0..n).map(|k| (5.0 * k as f32, 10.0)).collect();
    Moods::of(table(), &spans, (0..n).map(embedding).collect())
}

#[test]
fn windows_cover_the_song_and_end_where_it_does() {
    let rate = clap::RATE as usize;
    assert_eq!(windows(3 * rate), [(0, 3 * rate)]);
    assert_eq!(windows(10 * rate), [(0, 10 * rate)]);
    assert_eq!(
        windows(20 * rate),
        [
            (0, 10 * rate),
            (5 * rate, 10 * rate),
            (10 * rate, 10 * rate)
        ]
    );
    let w = windows(22 * rate);
    assert_eq!(w.last(), Some(&(12 * rate, 10 * rate)));
    assert_eq!(w.len(), 4);
    for len in [1, 9 * rate, 31 * rate + 7, 240 * rate] {
        let w = windows(len);
        assert_eq!(w[0].0, 0);
        let (s, n) = *w.last().unwrap();
        assert_eq!(s + n, len, "{len}");
    }
}

#[test]
fn moods_read_back_as_they_are_kept() {
    let m = moods(4);
    let back = Moods::from_text(&m.to_text()).unwrap();
    assert_eq!(back.table, m.table);
    assert_eq!(back.windows.len(), 4);
    for (a, b) in back.windows.iter().zip(&m.windows) {
        assert_eq!((a.start, a.seconds), (b.start, b.seconds));
        for (x, y) in a.scores.iter().zip(&b.scores) {
            assert!((x - y).abs() < 1e-5);
        }
        for (x, y) in a.embedding.iter().zip(&b.embedding) {
            assert!((x - y).abs() < 1e-3);
        }
    }
    // Cut short, or of another schema version: not read.
    let text = m.to_text();
    assert!(Moods::from_text(&text[..text.len() - 100]).is_none());
    let other = text.replacen("moods 1", "moods 99", 1);
    assert!(Moods::from_text(&other).is_none());
}

/// Moods scored by another table are scored again from their embeddings.
#[test]
fn moods_of_another_table_are_scored_again() {
    let m = moods(2);
    let mut stale = m.clone();
    stale.table ^= 1;
    for w in &mut stale.windows {
        w.scores.iter_mut().for_each(|s| *s = 0.0);
    }
    let back = Moods::from_text(&stale.to_text()).unwrap();
    assert_eq!(back.table, table().mark());
    for (a, b) in back.windows.iter().zip(&m.windows) {
        for (x, y) in a.scores.iter().zip(&b.scores) {
            assert!((x - y).abs() < 2e-3, "{x} {y}");
        }
    }
}

#[test]
fn a_stretch_weighs_its_windows_by_their_overlap() {
    let m = moods(3);
    let first = m.window(&m.windows[0]);
    let only = m.summary(0.0, 4.0).unwrap();
    assert!((only.energy - first.energy).abs() < 1e-6);
    assert_eq!(only.top(3), first.top(3));
    assert!(m.summary(100.0, 120.0).is_none());
    let song = m.song().unwrap();
    assert!(song.energy.abs() <= 1.0 && song.brightness.abs() <= 1.0);
    let top = song.top(5);
    assert_eq!(top.len(), 5);
    assert!(top.windows(2).all(|p| p[0].1 >= p[1].1));
}

/// Heard: a window a batch's worth at a time, each batch told.
#[test]
fn a_song_is_heard_window_by_window() {
    let audio = vec![0.0f32; 42 * clap::RATE as usize];
    let mut asked = Vec::new();
    let mut told = Vec::new();
    let heard = listen(
        &audio,
        &mut |clips| {
            asked.push(clips.len());
            Ok((0..clips.len()).map(embedding).collect())
        },
        &mut |done, of, said| told.push((done, of, said.len())),
    )
    .unwrap();
    assert_eq!(heard.windows.len(), 8);
    assert_eq!(asked, [8]);
    assert_eq!(told, [(8, 8, 8)]);
    let long = vec![0.0f32; 60 * clap::RATE as usize];
    let mut told = Vec::new();
    let heard = listen(
        &long,
        &mut |clips| Ok((0..clips.len()).map(embedding).collect()),
        &mut |done, of, _| told.push((done, of)),
    )
    .unwrap();
    assert_eq!(heard.windows.len(), 11);
    assert_eq!(told, [(8, 11), (11, 11)]);
}

/// Kept in a song's folder, read back; made by another maker's version, it
/// no longer stands (heard again).
#[test]
fn kept_moods_stand_only_for_this_version() {
    use crate::store::pieces::commit::manifest_path;
    let dir = jodel_testkit::TempDir::new("moods-kept");
    let song = dir.join("noise.wav");
    let samples: Vec<i16> = (0..48_000)
        .map(|i| ((i * 7919) % 2001 - 1000) as i16)
        .collect();
    durable::write_atomic(&song, &jodel_dsp::wav::pcm16(48_000, 1, &samples)).unwrap();
    let songs = crate::store::song::Songs::open(dir.join("songs"));
    let folder = songs.folder(&song).unwrap();
    let m = moods(3);
    store(&folder, &m).unwrap();
    assert_eq!(load(&folder).map(|k| k.windows.len()), Some(3));
    let file = manifest_path(&folder, MOODS);
    let text = std::fs::read_to_string(&file).unwrap();
    let mut other = crate::store::pieces::Manifest::from_text(&text).unwrap();
    other.maker.1 += 1;
    durable::write_atomic(&file, other.to_text().as_bytes()).unwrap();
    assert!(load(&folder).is_none(), "made by another version");
}

#[test]
fn the_log_names_the_model_and_each_window() {
    let text = log_text(&moods(2), "the stems", std::time::Duration::from_secs(1));
    assert!(text.contains("CLAP2-S") && text.contains("moods version 1"));
    assert_eq!(text.lines().filter(|l| l.contains("energy")).count(), 3);
}
