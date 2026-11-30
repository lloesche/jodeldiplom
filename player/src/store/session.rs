//! The session kept between runs (the queue, the track heard in it, and
//! where the browser was), saved a little after the app changes it
//! ([`SessionKeeper`]), and queues saved as playlists.
//!
//! Both are M3U8 files (UTF-8, one path a line), so other players read
//! them too: the session adds its state in comment lines of its own, and
//! a song hashed has its key ([`crate::store::song::SongKey`]) and its
//! file's quick fingerprint ([`crate::store::song::fingerprint`]) on a line
//! of its own before its path, `#JODEL:xxh3=<32 hex figures>,quick=<16 hex
//! figures>` (as `#EXTINF` goes before a path): read back, nothing is
//! looked at; the key holds while the file's fingerprint does, checked
//! when the song is first used ([`Songs::carry`]). A line without `quick`
//! (an older player's) is read; its song is read for its key when first
//! used. A line that does not read as one is passed over, as other players
//! pass over all of them.
//! They live beside `config.toml`: `session.m3u8`, and the saved queues
//! in `queues/`.

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::clock::AppClock;
use crate::core::State;
use crate::store::song::{SongKey, Songs};

/// The session kept between runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Session {
    /// The queue.
    pub queue: Vec<PathBuf>,
    /// The track heard in it.
    pub current: Option<usize>,
    /// The folder the browser showed.
    pub browser: Option<PathBuf>,
    /// The row selected there.
    pub selected: Option<PathBuf>,
}

const CURRENT: &str = "#JODELDIPLOM-CURRENT:";
const BROWSER: &str = "#JODELDIPLOM-BROWSER:";
const SELECTED: &str = "#JODELDIPLOM-SELECTED:";

impl Session {
    /// Writes it to `path` (whole or not at all), each song's key `songs`
    /// knows before its path.
    pub fn save(&self, path: &Path, songs: Option<&Songs>) -> io::Result<()> {
        let mut extra = Vec::new();
        if let Some(i) = self.current {
            extra.push(format!("{CURRENT}{i}"));
        }
        if let Some(dir) = &self.browser {
            extra.push(format!("{BROWSER}{}", dir.display()));
        }
        if let Some(selected) = &self.selected {
            extra.push(format!("{SELECTED}{}", selected.display()));
        }
        write_playlist(path, &self.queue, &extra, songs)
    }

    /// The session in `path`, if there is one, the keys its songs carry
    /// given to `songs`.
    pub fn load(path: &Path, songs: Option<&Songs>) -> Option<Session> {
        let text = fs::read(path).ok()?;
        let text = String::from_utf8_lossy(&text);
        let mut session = Session {
            queue: tracks(&text, path.parent(), songs),
            ..Session::default()
        };
        for line in text.lines() {
            if let Some(i) = line.strip_prefix(CURRENT) {
                session.current = i.trim().parse().ok();
            } else if let Some(dir) = line.strip_prefix(BROWSER) {
                session.browser = Some(PathBuf::from(dir.trim_end()));
            } else if let Some(selected) = line.strip_prefix(SELECTED) {
                session.selected = Some(PathBuf::from(selected.trim_end()));
            }
        }
        session.current = session.current.filter(|&i| i < session.queue.len());
        Some(session)
    }
}

/// What starts the line of a song's key, before its path, and what is
/// between its key and its fingerprint.
const KEY: &str = "#JODEL:xxh3=";
const QUICK: &str = ",quick=";

/// What a playlist's entry carries: a song's key, and its file's
/// fingerprint where the line has one.
pub type Carried = (SongKey, Option<u64>);

/// Writes `tracks` to `path` as an M3U8 playlist, with `extra` comment
/// lines after its header; through a file beside it, so a crash leaves
/// the old one; each song's key and fingerprint `songs` knows (nothing
/// looked at) before its path.
pub fn write_playlist(
    path: &Path,
    tracks: &[PathBuf],
    extra: &[String],
    songs: Option<&Songs>,
) -> io::Result<()> {
    let entries: Vec<(PathBuf, Option<Carried>)> = (tracks.iter())
        .map(|t| {
            let entry = songs.and_then(|s| s.entry(t));
            (t.clone(), entry.map(|(key, quick)| (key, Some(quick))))
        })
        .collect();
    durable::write_atomic(path, playlist_text(&entries, extra).as_bytes())
}

/// A playlist's text: its header, `extra` comment lines, then each entry,
/// its key's line (where it has one) before its path.
pub fn playlist_text(entries: &[(PathBuf, Option<Carried>)], extra: &[String]) -> String {
    let mut text = String::from("#EXTM3U\n");
    for line in extra {
        text.push_str(line);
        text.push('\n');
    }
    for (track, key) in entries {
        if let Some((key, quick)) = key {
            let quick = quick.map_or_else(String::new, |q| format!("{QUICK}{q:016x}"));
            text.push_str(&format!("{KEY}{}{quick}\n", key.hex()));
        }
        text.push_str(&track.display().to_string());
        text.push('\n');
    }
    text
}

/// The tracks of the playlist at `path` (M3U or M3U8), the keys they carry
/// given to `songs` ([`tracks`]).
pub fn read_playlist(path: &Path, songs: Option<&Songs>) -> io::Result<Vec<PathBuf>> {
    let bytes = fs::read(path)?;
    Ok(tracks(
        &String::from_utf8_lossy(&bytes),
        path.parent(),
        songs,
    ))
}

/// A playlist's tracks ([`entries`]), the key each carries given to
/// `songs` ([`Songs::carry`]).
fn tracks(text: &str, base: Option<&Path>, songs: Option<&Songs>) -> Vec<PathBuf> {
    (entries(text, base).into_iter())
        .map(|(path, key)| {
            if let (Some(songs), Some((key, quick))) = (songs, key) {
                songs.carry(&path, key, quick);
            }
            path
        })
        .collect()
}

/// A playlist's entries: every line that is not a comment, a relative one
/// from the playlist's folder, a `file://` one as its path; each with the
/// key and fingerprint a `#JODEL:xxh3=` line just before it gives (one
/// that does not read as one: none).
pub fn entries(text: &str, base: Option<&Path>) -> Vec<(PathBuf, Option<Carried>)> {
    let mut out = Vec::new();
    let mut key = None;
    for line in text
        .lines()
        .map(|l| l.trim_start_matches('\u{feff}').trim())
    {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix(KEY) {
            key = carried(rest);
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let path = if let Some(url) = line.strip_prefix("file://") {
            from_url(url)
        } else {
            // Relative ones from the playlist's folder (one with a root,
            // `\x` on Windows, stays as it is).
            let path = PathBuf::from(line);
            match base {
                Some(base) if path.is_relative() && !path.has_root() => base.join(path),
                _ => path,
            }
        };
        out.push((path, key.take()));
    }
    out
}
/// What a `#JODEL:xxh3=` line carries after its start: `KEY` or
/// `KEY,quick=QUICK`; none where it does not read so.
fn carried(rest: &str) -> Option<Carried> {
    let (hex, quick) = match rest.split_once(QUICK) {
        Some((hex, quick)) if quick.len() == 16 => {
            (hex, Some(u64::from_str_radix(quick, 16).ok()?))
        }
        Some(_) => return None,
        None => (rest, None),
    };
    (hex.len() == 32).then_some(())?;
    Some((SongKey(u128::from_str_radix(hex, 16).ok()?), quick))
}

/// The path of a `file://` URL's rest (`/C:/x` on Windows is `C:/x`),
/// its `%XX` escapes decoded.
fn from_url(url: &str) -> PathBuf {
    let bytes = url.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        match (
            bytes[i],
            bytes.get(i + 1).copied().and_then(hex),
            bytes.get(i + 2).copied().and_then(hex),
        ) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 3;
            }
            (b, _, _) => {
                out.push(b);
                i += 1;
            }
        }
    }
    let text = String::from_utf8_lossy(&out).into_owned();
    // A drive after the leading slash.
    let b = text.as_bytes();
    if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
        return PathBuf::from(&text[1..]);
    }
    PathBuf::from(text)
}

/// Whether `path` is a playlist (by its extension).
pub fn is_playlist(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("m3u8") || e.eq_ignore_ascii_case("m3u"))
}

/// The name a queue is saved under in `dir`: its first track's folder
/// (and how many other folders it has), and its length, made unique
/// there: `Evolve – 12 tracks.m3u8`, `Evolve and 2 more – 40 tracks 2.m3u8`.
pub fn queue_name(dir: &Path, tracks: &[PathBuf]) -> PathBuf {
    let folder = |p: &PathBuf| p.parent().map(Path::to_path_buf);
    let first = tracks
        .first()
        .and_then(folder)
        .and_then(|f| f.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "Queue".into());
    let folders: HashSet<PathBuf> = tracks.iter().filter_map(folder).collect();
    let more = match folders.len() {
        0 | 1 => String::new(),
        n => format!(" and {} more", n - 1),
    };
    let count = match tracks.len() {
        1 => "1 track".to_owned(),
        n => format!("{n} tracks"),
    };
    // Characters a file name cannot have on some system.
    let base: String = format!("{first}{more} – {count}")
        .chars()
        .map(|c| {
            if "<>:\"/\\|?*".contains(c) || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    (1..)
        .map(|k| match k {
            1 => dir.join(format!("{base}.m3u8")),
            k => dir.join(format!("{base} {k}.m3u8")),
        })
        .find(|p| !p.exists())
        .expect("a free name")
}

/// How long the session waits after a change before it is saved (a run of
/// moves in the queue is one write).
const SAVE_AFTER: Duration = Duration::from_secs(2);

/// Keeps the session as the app's state has it: noted when it went out of
/// date, saved a little after.
pub struct SessionKeeper {
    /// Where the session is kept (none: not kept), what was last saved
    /// there, and since when it has been out of date.
    path: Option<PathBuf>,
    saved: Option<Session>,
    stale: Option<Instant>,
    /// What knows the queue's songs' keys.
    songs: Option<Songs>,
}

impl SessionKeeper {
    /// Keeping the session in `path` (none: not kept), last saved as
    /// `saved`, its songs' keys as `songs` knows them.
    pub fn new(
        path: Option<PathBuf>,
        saved: Option<Session>,
        songs: Option<Songs>,
    ) -> SessionKeeper {
        SessionKeeper {
            path,
            saved,
            stale: None,
            songs,
        }
    }

    /// Notes at `now` when the session went out of date (it is saved a
    /// little after); compared in place, nothing copied.
    pub fn note(&mut self, state: &State, now: Instant) {
        if self.path.is_none() || self.stale.is_some() {
            return;
        }
        let same = self.saved.as_ref().is_some_and(|saved| {
            saved.queue == state.queue.paths
                && saved.browser.as_deref() == Some(state.browser.dir.as_path())
                && saved.current == current(state)
                && saved.selected.as_ref() == selected(state)
        });
        if !same {
            self.stale = Some(now);
        }
    }

    /// Saves the session once it has been out of date a while, by `clock`.
    pub fn save_when_due(&mut self, state: &State, clock: &AppClock) {
        if self
            .stale
            .is_some_and(|since| clock.since(since) >= SAVE_AFTER)
        {
            self.save(state);
        }
    }

    /// Saves the session where it is kept.
    pub fn save(&mut self, state: &State) {
        self.stale = None;
        let Some(path) = &self.path else {
            return;
        };
        let session = Session {
            queue: state.queue.paths.clone(),
            current: current(state),
            browser: Some(state.browser.dir.clone()),
            selected: selected(state).cloned(),
        };
        if self.saved.as_ref() == Some(&session) {
            return;
        }
        // Saved or not, it is not tried again until it changes.
        let _ = session.save(path, self.songs.as_ref());
        self.saved = Some(session);
    }
}

/// The session's track: the one heard, else the queue's row selected.
fn current(state: &State) -> Option<usize> {
    let q = &state.queue;
    q.current.or((!q.paths.is_empty()).then_some(q.cursor))
}

/// The browser row selected, for the session.
fn selected(state: &State) -> Option<&PathBuf> {
    crate::core::browser_rows(state)
        .get(state.browser.cursor)
        .and_then(|&r| crate::core::row_entry(state, r))
        .map(|e| &e.path)
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: session and playlist files as written by hand"
)]
mod tests {
    use super::*;

    fn temp(name: &str) -> jodel_testkit::TempDir {
        jodel_testkit::TempDir::new(&format!("session-{name}"))
    }

    #[test]
    fn a_session_comes_back_as_it_was_saved() {
        let dir = temp("round");
        let path = dir.join("session.m3u8");
        let session = Session {
            queue: vec!["/m/a/01.flac".into(), "/m/a/02 ä.flac".into()],
            current: Some(1),
            browser: Some("/m/a".into()),
            selected: Some("/m/a/02 ä.flac".into()),
        };
        session.save(&path, None).unwrap();
        assert_eq!(Session::load(&path, None), Some(session.clone()));
        // Another player sees the tracks only.
        assert_eq!(read_playlist(&path, None).unwrap(), session.queue);
        // A current track past the queue is none.
        fs::write(&path, "#EXTM3U\n#JODELDIPLOM-CURRENT:5\n/m/x.flac\n").unwrap();
        assert_eq!(Session::load(&path, None).unwrap().current, None);
        assert_eq!(Session::load(&dir.join("none.m3u8"), None), None);
    }

    /// A song's key and fingerprint go before its path and read back with
    /// it; a line without the fingerprint (an older player's) reads too; a
    /// playlist of another player (none) reads as before, and a key's line
    /// that does not read as one is passed over.
    #[test]
    fn keys_go_before_their_paths_and_read_back() {
        let key = SongKey(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);
        let entries = vec![
            (
                PathBuf::from("Z:\\music\\a.flac"),
                Some((key, Some(0xfeed))),
            ),
            (PathBuf::from("Z:\\music\\b.flac"), None),
            (PathBuf::from("Z:\\music\\c.flac"), Some((key, None))),
        ];
        let text = playlist_text(&entries, &["#JODELDIPLOM-CURRENT:1".into()]);
        assert_eq!(
            text,
            "#EXTM3U\n#JODELDIPLOM-CURRENT:1\n\
             #JODEL:xxh3=0123456789abcdef0123456789abcdef,quick=000000000000feed\n\
             Z:\\music\\a.flac\nZ:\\music\\b.flac\n\
             #JODEL:xxh3=0123456789abcdef0123456789abcdef\nZ:\\music\\c.flac\n"
        );
        assert_eq!(super::entries(&text, None), entries);
        // Another player's, with its own lines.
        let other = "#EXTM3U\n#EXTINF:200,Band - Song\n/m/a.mp3\n#EXTINF:-1,Other\n/m/b.mp3\n";
        let read = super::entries(other, None);
        assert_eq!(read, [("/m/a.mp3".into(), None), ("/m/b.mp3".into(), None)]);
        // Amiss (too short, not hex, a short fingerprint): passed over, the
        // path read keyless.
        for bad in [
            "#JODEL:xxh3=0123",
            "#JODEL:xxh3=zz23456789abcdef0123456789abcdef",
            "#JODEL:xxh3=0123456789abcdef0123456789abcdef,quick=12",
        ] {
            let read = super::entries(&format!("{bad}\n/m/a.flac\n"), None);
            assert_eq!(read, [("/m/a.flac".into(), None)]);
        }
        // A key's line is for the path just after it, never another.
        let read = super::entries(
            "#JODEL:xxh3=0123456789abcdef0123456789abcdef\n#EXTINF:1,x\n/m/a.flac\n/m/b.flac\n",
            None,
        );
        let a = ("/m/a.flac".into(), Some((key, None)));
        assert_eq!(read, [a, ("/m/b.flac".into(), None)]);
    }

    /// A queue read back carries its songs' keys, nothing looked at: a song
    /// whose file is as its fingerprint says is not read again; one
    /// replaced since gets a new key when first used, which the queue
    /// saved again carries.
    #[test]
    fn a_queue_read_back_finds_its_songs_by_the_keys_it_carries() {
        let dir = temp("carried");
        let path = dir.join("queue.m3u8");
        let song = dir.join("song.flac");
        durable::write_atomic(&song, b"as it was").unwrap();
        let (key, quick) = (SongKey(42), crate::store::song::fingerprint(&song).unwrap());
        let text = playlist_text(&[(song.clone(), Some((key, Some(quick))))], &[]);
        durable::write_atomic(&path, text.as_bytes()).unwrap();
        let songs = Songs::open(dir.join("songs"));
        let read = read_playlist(&path, Some(&songs)).unwrap();
        assert_eq!(read, std::slice::from_ref(&song));
        assert_eq!(songs.lookup(&song), Some(key), "as it was: trusted");
        // Replaced at the same path: another key on first use, saved.
        durable::write_atomic(&song, b"another song").unwrap();
        let songs = Songs::open(dir.join("songs-again"));
        read_playlist(&path, Some(&songs)).unwrap();
        let now = crate::store::song::SongKey::of(b"another song");
        assert_eq!(songs.find(&song), Some(now));
        write_playlist(&path, &read, &[], Some(&songs)).unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        assert!(
            saved.contains(&format!("#JODEL:xxh3={},quick=", now.hex())),
            "{saved}"
        );
        // A line of an older player (no fingerprint): read for its key.
        let old = playlist_text(&[(song.clone(), Some((key, None)))], &[]);
        durable::write_atomic(&path, old.as_bytes()).unwrap();
        let songs = Songs::open(dir.join("songs-old"));
        read_playlist(&path, Some(&songs)).unwrap();
        assert_eq!(songs.lookup(&song), None);
        assert_eq!(songs.find(&song), Some(now));
    }
    #[test]
    fn playlists_read_relative_and_url_lines() {
        let dir = temp("read");
        let path = dir.join("list.m3u");
        fs::write(
            &path,
            "\u{feff}#EXTM3U\n#EXTINF:123,Some song\nsub/01.flac\n\nfile:///abs/02%20two.flac\nfile:///C:/m/03.flac\n",
        )
        .unwrap();
        let got = read_playlist(&path, None).unwrap();
        assert_eq!(
            got,
            [
                dir.join("sub/01.flac"),
                PathBuf::from("/abs/02 two.flac"),
                PathBuf::from("C:/m/03.flac")
            ]
        );
        assert!(is_playlist(&path) && is_playlist(Path::new("x.M3U8")));
        assert!(!is_playlist(Path::new("x.flac")));
    }

    #[test]
    fn a_queue_is_named_by_its_folders_and_length() {
        let dir = temp("name");
        let one = vec![
            PathBuf::from("/m/Evolve/01.flac"),
            PathBuf::from("/m/Evolve/02.flac"),
        ];
        assert_eq!(queue_name(&dir, &one), dir.join("Evolve – 2 tracks.m3u8"));
        fs::write(dir.join("Evolve – 2 tracks.m3u8"), "").unwrap();
        assert_eq!(queue_name(&dir, &one), dir.join("Evolve – 2 tracks 2.m3u8"));
        let mixed = vec![
            PathBuf::from("/m/Evolve/01.flac"),
            PathBuf::from("/m/Other/01.flac"),
            PathBuf::from("/m/Third: Live/01.flac"),
        ];
        assert_eq!(
            queue_name(&dir, &mixed),
            dir.join("Evolve and 2 more – 3 tracks.m3u8")
        );
        assert_eq!(
            queue_name(&dir, &mixed[2..]),
            dir.join("Third_ Live – 1 track.m3u8")
        );
    }
}
