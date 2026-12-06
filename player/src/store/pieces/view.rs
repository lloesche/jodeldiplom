//! A view's canonical bytes ([`ViewBytes`]) and the fingerprints kept of
//! them ([`struct@Hash`], [`Digest`]).
//!
//! The bytes of a view: the line `view <name> <version>`, then a field a
//! line, `<field> <value>`, in the order the view writes them. Text is
//! UTF-8 as it is, its `\` written `\\` and its line ends `\n`
//! ([`escape`]); times are whole milliseconds; numbers decimal; a list is
//! its count on the field's line, then an item a line, each `- <value>`.
//! The same value always gives the same bytes; a change to how a view
//! writes them raises its version (in the bytes, so its hash changes too).

use std::fmt;

use super::View;

/// An XXH3-128 hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Hash(pub u128);

impl Hash {
    /// The hash of `bytes`.
    pub fn of(bytes: &[u8]) -> Hash {
        Hash(xxhash_rust::xxh3::xxh3_128(bytes))
    }

    /// The hash of the file at `path` and its length, read through once in
    /// pieces (a stems file is some 100 MB).
    pub fn of_file(path: &std::path::Path) -> std::io::Result<(u64, Hash)> {
        use std::io::Read;
        const PIECE: usize = 1 << 20;
        let mut file = std::fs::File::open(path)?;
        let mut hasher = xxhash_rust::xxh3::Xxh3::new();
        let (mut buf, mut len) = (vec![0u8; PIECE], 0u64);
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                return Ok((len, Hash(hasher.digest128())));
            }
            hasher.update(&buf[..n]);
            len += n as u64;
        }
    }

    /// Read from its 32 hex figures.
    pub fn parse(hex: &str) -> Option<Hash> {
        (hex.len() == 32 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u128::from_str_radix(hex, 16).ok().map(Hash))
            .flatten()
    }

    /// Its first 16 hex figures: what an output's file is named by.
    pub fn short(&self) -> String {
        format!("{:016x}", (self.0 >> 64) as u64)
    }
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// An input's fingerprint as a manifest keeps it: the XXH3-128 of its
/// view's bytes, or a download's pinned SHA-256.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Digest {
    /// `xxh3=<32 hex>`.
    Xxh3(Hash),
    /// `sha256=<64 hex>`, lower case.
    Sha256(String),
}

impl Digest {
    /// A pinned SHA-256 (taken to lower case); none where it is not 64 hex
    /// figures.
    pub fn sha256(hex: &str) -> Option<Digest> {
        (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| Digest::Sha256(hex.to_ascii_lowercase()))
    }

    /// Read from its manifest form.
    pub fn parse(text: &str) -> Option<Digest> {
        match text.split_once('=')? {
            ("xxh3", hex) => Hash::parse(hex).map(Digest::Xxh3),
            ("sha256", hex) => Digest::sha256(hex),
            _ => None,
        }
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Digest::Xxh3(h) => write!(f, "xxh3={h}"),
            Digest::Sha256(hex) => write!(f, "sha256={hex}"),
        }
    }
}

/// `text` with its `\` written `\\` and its line ends `\n` (a carriage
/// return `\r`): one line, read back by [`unescape`].
pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

/// [`escape`]'s `text` as it was; none for an escape it does not write.
pub fn unescape(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        out.push(match chars.next()? {
            '\\' => '\\',
            'n' => '\n',
            'r' => '\r',
            _ => return None,
        });
    }
    Some(out)
}

/// A view's canonical bytes, written field by field.
#[derive(Clone, Debug)]
pub struct ViewBytes(String);

impl ViewBytes {
    /// The bytes of `view`, its line first.
    pub fn new(view: &View) -> ViewBytes {
        ViewBytes(format!("view {} {}\n", view.name, view.version))
    }

    /// A text field.
    pub fn text(mut self, field: &str, value: &str) -> ViewBytes {
        self.0 += &format!("{field} {}\n", escape(value));
        self
    }

    /// A whole number.
    pub fn number(mut self, field: &str, value: i64) -> ViewBytes {
        self.0 += &format!("{field} {value}\n");
        self
    }

    /// A time, `seconds`, as whole milliseconds.
    pub fn millis(self, field: &str, seconds: f64) -> ViewBytes {
        self.number(field, (seconds * 1000.0).round() as i64)
    }

    /// A list of texts: its count, then an item a line.
    pub fn texts<S: AsRef<str>>(mut self, field: &str, items: &[S]) -> ViewBytes {
        self.0 += &format!("{field} {}\n", items.len());
        for item in items {
            self.0 += &format!("- {}\n", escape(item.as_ref()));
        }
        self
    }

    /// The bytes.
    pub fn bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    /// Their fingerprint.
    pub fn digest(&self) -> Digest {
        Digest::Xxh3(Hash::of(self.bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINES: View = View {
        name: "sung-lines",
        version: 1,
        of: super::super::views::unbuilt,
    };

    /// The bytes are the view's line, then its fields in order, text
    /// escaped, times in whole milliseconds; the same value the same bytes,
    /// another version other bytes.
    #[test]
    fn view_bytes_are_canonical() {
        let make = |view: &View| {
            ViewBytes::new(view)
                .text("title", "A \\ B\nC")
                .millis("start", 1.2345)
                .texts("lines", &["one", "two\\"])
        };
        let bytes = make(&LINES);
        assert_eq!(
            std::str::from_utf8(bytes.bytes()).unwrap(),
            "view sung-lines 1\ntitle A \\\\ B\\nC\nstart 1235\nlines 2\n- one\n- two\\\\\n"
        );
        assert_eq!(make(&LINES).digest(), bytes.digest());
        let other = View {
            version: 2,
            ..LINES
        };
        assert_ne!(make(&other).digest(), bytes.digest());
        for text in ["", "a\\nb", "a\nb\r\\", "ü \\\\"] {
            assert_eq!(unescape(&escape(text)).as_deref(), Some(text));
            assert!(!escape(text).contains('\n'));
        }
        assert_eq!(unescape("a\\x"), None);
    }

    /// A digest reads back from what a manifest says of it.
    #[test]
    fn digests_read_back() {
        let h = Digest::Xxh3(Hash::of(b"x"));
        assert_eq!(Digest::parse(&h.to_string()), Some(h));
        let s = Digest::sha256(&"AB".repeat(32)).unwrap();
        assert_eq!(s.to_string(), format!("sha256={}", "ab".repeat(32)));
        assert_eq!(Digest::parse(&s.to_string()), Some(s));
        assert_eq!(Digest::parse("md5=00"), None);
        assert_eq!(Hash::of(b"x").short().len(), 16);
    }
}
