//! Freeze only the small inputs. Stems stay in the player's read-only store.
use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub(super) fn dirs(root: &Path) -> io::Result<Vec<PathBuf>> {
    let mut result = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let k = name.to_string_lossy();
        if matches!(k.len(), 2 | 32)
            && k.bytes().all(|c| c.is_ascii_hexdigit())
            && entry.file_type()?.is_dir()
        {
            result.push(entry.path());
        }
    }
    result.sort();
    Ok(result)
}

fn piece(folder: &Path, prefix: &str, ext: &str) -> io::Result<Option<PathBuf>> {
    let mut found = None;
    for file in fs::read_dir(folder)? {
        let file = file?;
        let name = file.file_name();
        let name = name.to_string_lossy();
        let Some(hash) = name.strip_prefix(prefix).and_then(|s| s.strip_suffix(ext)) else {
            continue;
        };
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        if found.is_some() {
            return Err(io::Error::other(format!(
                "ambiguous {prefix} in {}",
                folder.display()
            )));
        }
        found = Some(file.path());
    }
    Ok(found)
}

pub fn freeze(data: &Path, root: &Path) -> io::Result<()> {
    if root.exists() {
        return Err(io::Error::other("choose a new snapshot directory"));
    }
    let mut songs = Vec::new();
    for first in dirs(&data.join("songs"))? {
        for second in dirs(&first)? {
            for folder in dirs(&second)? {
                let Some(stem) = piece(&folder, "stems.", ".bin")? else {
                    continue;
                };
                let Some(text) = piece(&folder, "lyrics.", ".lrc")? else {
                    continue;
                };
                let Some(old) = piece(&folder, "lyrics.timed.", ".lrc")? else {
                    continue;
                };
                let id = folder.file_name().unwrap().to_string_lossy().to_string();
                if id.len() != 32 {
                    continue;
                }
                let dest = root.join("inputs").join(&id);
                durable::create_dir_all(&dest)?;
                for (src, name) in [
                    (text, "text.lrc"),
                    (old, "baseline.lrc"),
                    (folder.join("info.txt"), "info.txt"),
                ] {
                    durable::write_atomic(&dest.join(name), &fs::read(src)?)?;
                }
                if let Some(beats) = piece(&folder, "beats.", ".txt")? {
                    durable::write_atomic(&dest.join("beats.txt"), &fs::read(beats)?)?;
                }
                durable::write_atomic(
                    &dest.join("stem.txt"),
                    stem.as_os_str()
                        .to_str()
                        .ok_or_else(|| io::Error::other("non-UTF8 path"))?
                        .as_bytes(),
                )?;
                songs.push(id);
            }
        }
    }
    if songs.is_empty() {
        return Err(io::Error::other("no eligible recordings"));
    }
    println!("Frozen {} cached texts and timings", songs.len());
    durable::write_atomic(&root.join("songs.txt"), songs.join("\n").as_bytes())
}
