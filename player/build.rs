//! Three things for the player, `jodeldiplom`:
//!
//! - Its built-in themes, instruments and jingles: every file in `themes/`
//!   (the folders a theme is made of: `docs/themes.md`), `instruments/`
//!   and `jingles/` (the libraries' built-in items), embedded in
//!   `$OUT_DIR/<folder>.rs` with `include_bytes!`, which the library
//!   includes.
//! - Its fonts: Sarasa Fixed J, Noto Emoji, Atkinson Hyperlegible Next
//!   (for lyrics), and Karaoke mode's Nunito, Fredoka and M PLUS Rounded
//!   1c, from `fonts` (in the repository; or the folder
//!   `JODELDIPLOM_FONTS` names). `$OUT_DIR/fonts.rs` embeds them with
//!   `include_bytes!` as `EMBEDDED_FONTS`; the binary includes that file
//!   and hands the fonts to the library. Without them the window uses the
//!   embedded Cascadia Mono.
//! - Its icon on Windows: `assets/jodeldiplom.rc` compiled and linked into
//!   the executable, by `windres` on GNU and GNU-LLVM targets (`WINDRES`
//!   names another) and by the Windows SDK's `rc.exe` on MSVC (`RC` names
//!   another). No resource compiler is a build error, never an executable
//!   without its icon.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The fonts' files (see `fonts/README.md`), by their field in
/// `jodeldiplom::gui::fonts::BuiltIn`.
const FONTS: [(&str, &str); 6] = [
    ("main", "SarasaFixedJ-Regular.ttf"),
    ("emoji", "NotoEmoji.ttf"),
    ("lyrics", "AtkinsonHyperlegibleNext-SemiBold.ttf"),
    ("words", "Nunito.ttf"),
    ("display", "Fredoka.ttf"),
    ("rounded", "MPLUSRounded1c-ExtraBold.ttf"),
];

fn main() {
    embed_fonts();
    embed_folder("themes");
    embed_folder("instruments");
    embed_folder("jingles");
    windows_icon();
}

/// A folder of built-in files in the repository (`themes/<name>/…`, the
/// built-in themes; `instruments/…` and `jingles/…`, the libraries'
/// built-in items): `$OUT_DIR/<folder>.rs`
/// embeds every file in it with `include_bytes!` as `FILES`, each by its
/// path under the folder with forward slashes (`halloween/theme.toml`,
/// `Winter Chime.txt`), in that path's order; the library includes it
/// (`jodeldiplom::themes`, `jodeldiplom::instruments` and
/// `jodeldiplom::jingle`, their built-in layer).
#[expect(
    clippy::disallowed_methods,
    reason = "build output in cargo's OUT_DIR, which cargo owns and rewrites"
)]
fn embed_folder(folder: &str) {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let dir = manifest.join(folder);
    // A folder: cargo looks at every file under it. Relative, so cargo
    // reads it against this checkout's package root.
    println!("cargo:rerun-if-changed={folder}");
    let mut files = Vec::new();
    walk(&dir, "", &mut files);
    assert!(
        !files.is_empty(),
        "no built-in {folder} in {}",
        dir.display()
    );
    files.sort();
    let entries: String = (files.iter())
        .map(|(rel, path)| {
            format!(
                "    ({rel:?}, include_bytes!({})),\n",
                embedded(&manifest, path)
            )
        })
        .collect();
    let code = format!(
        "/// The built-in {folder}' files (build.rs), by their paths under `{folder}/`.\n\
         pub static FILES: &[(&str, &[u8])] = &[\n{entries}];\n"
    );
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join(format!("{folder}.rs"));
    std::fs::write(out, code).expect("write the embedded files");
}

/// Every file under `dir`, each with its path under the walk's start
/// (`prefix` the part walked so far, forward slashes); hidden ones (`.`
/// first) left out. A folder that cannot be read fails the build.
fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf)>) {
    let entries = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("the built-in files: {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("the built-in files: {}: {e}", dir.display()));
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let rel = format!("{prefix}{name}");
        let kind = entry.file_type();
        let kind = kind.unwrap_or_else(|e| panic!("the built-in files: {rel}: {e}"));
        if kind.is_dir() {
            walk(&entry.path(), &format!("{rel}/"), out);
        } else {
            out.push((rel, entry.path()));
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "build output in cargo's OUT_DIR, which cargo owns and rewrites"
)]
fn embed_fonts() {
    println!("cargo:rerun-if-env-changed=JODELDIPLOM_FONTS");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let dir = env::var_os("JODELDIPLOM_FONTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("fonts"));
    let field = |(name, file): &(&str, &str)| -> String {
        let path = dir.join(file);
        match path.strip_prefix(&manifest) {
            Ok(rel) => println!("cargo:rerun-if-changed={}", forward(rel)),
            Err(_) => println!("cargo:rerun-if-changed={}", path.display()),
        }
        if path.is_file() {
            format!(
                "    {name}: Some(include_bytes!({})),\n",
                embedded(&manifest, &path)
            )
        } else {
            format!("    {name}: None,\n")
        }
    };
    let fields: String = FONTS.iter().map(field).collect();
    let code = format!(
        "// The window player's fonts found at build time (build.rs).\n\
         const EMBEDDED_FONTS: jodeldiplom::gui::fonts::BuiltIn = jodeldiplom::gui::fonts::BuiltIn {{\n{fields}}};\n"
    );
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("fonts.rs");
    std::fs::write(out, code).expect("write fonts.rs");
}

/// The path for `include_bytes!` in the generated code. A file in the
/// package is named from `CARGO_MANIFEST_DIR` as the library sees it when it
/// compiles, never as an absolute path written down here. A target folder
/// shared by several checkouts (worktrees) reuses this script's output, and
/// an absolute path would point at whichever checkout ran it last, perhaps
/// one since deleted. A file outside the package (`JODELDIPLOM_FONTS`) keeps
/// its absolute path.
fn embedded(manifest: &Path, path: &Path) -> String {
    match path.strip_prefix(manifest) {
        Ok(rel) => format!(
            "concat!(env!(\"CARGO_MANIFEST_DIR\"), {:?})",
            format!("/{}", forward(rel))
        ),
        Err(_) => format!(
            "{:?}",
            std::path::absolute(path)
                .unwrap_or_else(|_| path.to_path_buf())
                .display()
                .to_string()
        ),
    }
}

/// A relative path with forward slashes.
fn forward(rel: &Path) -> String {
    (rel.components())
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn windows_icon() {
    println!("cargo:rerun-if-changed=assets/jodeldiplom.rc");
    println!("cargo:rerun-if-changed=assets/jodeldiplom.ico");
    println!("cargo:rerun-if-env-changed=WINDRES");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let rc = manifest.join("assets/jodeldiplom.rc");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        msvc_icon(&rc);
        return;
    }
    let windres = env::var("WINDRES").unwrap_or_else(|_| {
        let host = env::var("HOST").unwrap_or_default();
        let target = env::var("TARGET").unwrap_or_default();
        if host == target {
            "windres".into()
        } else {
            // Cross compilers name it after the target: x86_64-w64-mingw32-windres
            // (mingw-w64), aarch64-w64-mingw32-windres (llvm-mingw).
            let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
            format!("{arch}-w64-mingw32-windres")
        }
    });
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("jodeldiplom-icon.o");
    let status = Command::new(&windres)
        .arg("--input")
        .arg(&rc)
        .arg("--include-dir")
        .arg(manifest.join("assets"))
        .arg("--output-format=coff")
        .arg("--output")
        .arg(&out)
        .status();
    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-link-arg-bin=jodeldiplom={}", out.display());
        }
        Ok(s) => panic!("the icon: {windres} failed ({s})"),
        Err(e) => panic!(
            "the icon: {windres} not found ({e}); install mingw-w64's binutils or set WINDRES"
        ),
    }
}

/// The icon on an MSVC target: the Windows SDK's `rc.exe` (`RC` if set, else
/// the newest SDK's for the host) compiles the script into a `.res` the
/// linker takes as it is. No SDK is an error, never an exe without its icon.
fn msvc_icon(rc_file: &Path) {
    println!("cargo:rerun-if-env-changed=RC");
    let rc = env::var("RC")
        .map(PathBuf::from)
        .ok()
        .or_else(sdk_rc)
        .unwrap_or_else(|| {
            panic!(
                "the icon: no rc.exe; install the Windows SDK (Visual Studio Installer, \
             \"Windows 11 SDK\") or set RC to its rc.exe"
            )
        });
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("jodeldiplom-icon.res");
    let status = Command::new(&rc)
        .arg("/nologo")
        .arg("/fo")
        .arg(&out)
        .arg(rc_file)
        .current_dir(rc_file.parent().unwrap())
        .status();
    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-link-arg-bin=jodeldiplom={}", out.display());
        }
        Ok(s) => panic!("the icon: {} failed ({s})", rc.display()),
        Err(e) => panic!("the icon: {}: {e}", rc.display()),
    }
}

/// The newest Windows 10/11 SDK's `rc.exe` for this host, if one is installed.
fn sdk_rc() -> Option<PathBuf> {
    let root = env::var_os("ProgramFiles(x86)").map(PathBuf::from)?;
    let bin = root.join("Windows Kits").join("10").join("bin");
    let host = match env::var("HOST").unwrap_or_default().split('-').next() {
        Some("aarch64") => "arm64",
        Some("x86_64") => "x64",
        _ => "x86",
    };
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&bin)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join(host).join("rc.exe").is_file())
        .collect();
    versions.sort();
    versions.pop().map(|v| v.join(host).join("rc.exe"))
}
