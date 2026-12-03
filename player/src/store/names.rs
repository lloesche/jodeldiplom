//! The names the user's files are kept under: a theme's folder, a file in
//! it ([`plain`]), and a name the user gives (a sound's, a role's:
//! [`check`]), each a name every file system the player runs on holds.

/// Whether `name` may be a file's or a folder's name: not empty, no
/// folder in it, not hidden, no character a file system refuses.
pub fn plain(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        })
}

/// The longest name the user may give, in characters.
pub const MAX: usize = 64;

/// Whether `name` may be a name the user gives (a sound's, a role's):
/// [`plain`], not longer than [`MAX`], no space at either end, not a
/// remark (`#` first), no `.` last (Windows drops it), not a name Windows
/// keeps for its devices; else why not.
pub fn check(name: &str) -> Result<(), &'static str> {
    if name.is_empty() {
        return Err("it is empty");
    }
    if name.chars().count() > MAX {
        return Err("it is too long");
    }
    if name.trim() != name {
        return Err("it starts or ends with a space");
    }
    if name.starts_with(['.', '#']) || name.ends_with('.') {
        return Err("it starts with . or #, or ends with .");
    }
    if !plain(name) {
        return Err("a file's name cannot hold it");
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.ends_with(|c: char| c.is_ascii_digit()));
    if device {
        return Err("Windows keeps it for a device");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name the user gives: what a file system holds on every system, a
    /// remark's `#` and a device's name not.
    #[test]
    fn a_name_is_checked() {
        for good in [
            "Chime",
            "Winter Chime",
            "My pop 2",
            "Glöckchen",
            "a.b",
            "Console",
        ] {
            assert_eq!(check(good), Ok(()), "{good}");
        }
        let long = "x".repeat(MAX + 1);
        for bad in [
            "", " Pop", "Pop ", ".Pop", "#Pop", "Pop.", "a/b", "a\\b", "a:b", "a?b", "a*b", "a\"b",
            "a<b", "a|b", "a\nb", "con", "NUL", "com1", "LPT9.txt", &long,
        ] {
            assert!(check(bad).is_err(), "{bad:?}");
        }
        assert_eq!(check(&"x".repeat(MAX)), Ok(()));
        assert!(plain("x.toml") && !plain(".hidden") && !plain("a/b"));
    }
}
