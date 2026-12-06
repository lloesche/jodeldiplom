//! A piece's manifest: what a song's piece was made by and from, and what
//! it holds. Kept in `<song>/pieces/<piece>.txt`, written last (the
//! commit: [`super::commit`]).
//!
//! The format, version 1, a line each, in this order:
//!
//! ```text
//! jodeldiplom-piece 1
//! piece story-plan
//! format story-plan 10
//! maker story 9 xxh3=<the maker's parameters' hash>
//! input song title-artist/1 xxh3=<32 hex>          (one per input)
//! input model:gemma weights/1 sha256=<64 hex>
//! output story.0123456789abcdef.txt xxh3=<32 hex> bytes=2817   (one per output)
//! side story.model.txt                               (none or more)
//! adopted <how>                                      (a piece taken over: once)
//! end xxh3=<the hash of every byte before this line>
//! ```
//!
//! Names have no spaces. A manifest of another version, with a line out of
//! place or unknown, or whose end does not match, is not read: the piece
//! is not there.

use super::view::{Digest, Hash};
use super::Piece;

/// The first word of a manifest.
pub const MARK: &str = "jodeldiplom-piece";

/// The manifests' format version.
pub const VERSION: u32 = 1;

/// The folder of the manifests, in a song's folder.
pub const DIR: &str = "pieces";

/// An input's view as it was when the piece was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputStamp {
    /// Where from ([`super::Source::label`]).
    pub from: String,
    /// The view ([`super::View::label`]).
    pub view: String,
    /// Its fingerprint.
    pub digest: Digest,
}

/// An output: its file's name in the song's folder, hash and length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputStamp {
    /// Its name, relative to the song's folder.
    pub name: String,
    /// The XXH3-128 of its bytes.
    pub hash: Hash,
    /// Its length.
    pub bytes: u64,
}

/// A piece's manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// The piece.
    pub piece: String,
    /// Its outputs' format and version.
    pub format: (String, u32),
    /// Its maker, version and parameters' hash.
    pub maker: (String, u32, Hash),
    /// Its inputs.
    pub inputs: Vec<InputStamp>,
    /// Its outputs.
    pub outputs: Vec<OutputStamp>,
    /// The files beside it that belong to it, unchecked.
    pub sides: Vec<String>,
    /// How it was taken over from the files kept before manifests, if it
    /// was.
    pub adopted: Option<String>,
}

/// Whether `text` is a manifest of a newer version than this player's (its
/// first line says so): kept as it is, never taken for a damaged one.
pub fn is_newer(text: &str) -> bool {
    let first = text.lines().next().unwrap_or("");
    (first.strip_prefix(MARK).and_then(|r| r.strip_prefix(' ')))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .is_some_and(|v| v > VERSION)
}

/// Whether `name` is a manifest's name: no spaces, no line ends, not empty.
fn plain(name: &str) -> bool {
    !name.is_empty() && !name.contains(char::is_whitespace)
}

impl Manifest {
    /// The manifest of `piece` made from its inputs' views `digests` (each
    /// input's, in its order; none: an optional one absent), holding
    /// `outputs`, taken over as `adopted` says if it was.
    pub fn of(
        piece: &Piece,
        digests: &[Option<Digest>],
        outputs: Vec<OutputStamp>,
        adopted: Option<String>,
    ) -> Manifest {
        assert_eq!(
            digests.len(),
            piece.inputs.len(),
            "{}: a fingerprint for each input",
            piece.id.0
        );
        let inputs = (piece.inputs.iter().zip(digests))
            .filter_map(|(input, digest)| {
                Some(InputStamp {
                    from: input.from.label(),
                    view: input.view.label(),
                    digest: digest.clone()?,
                })
            })
            .collect();
        Manifest {
            piece: piece.id.0.to_owned(),
            format: (piece.format.name.to_owned(), piece.format.version),
            maker: (
                piece.maker.name.to_owned(),
                piece.maker.version,
                piece.maker.params_hash(),
            ),
            inputs,
            outputs,
            sides: piece.sides.iter().map(|s| (*s).to_owned()).collect(),
            adopted,
        }
    }

    /// Its text, its end line last.
    pub fn to_text(&self) -> String {
        let mut s = format!("{MARK} {VERSION}\npiece {}\n", self.piece);
        s += &format!("format {} {}\n", self.format.0, self.format.1);
        let (name, version, params) = &self.maker;
        s += &format!("maker {name} {version} xxh3={params}\n");
        for i in &self.inputs {
            s += &format!("input {} {} {}\n", i.from, i.view, i.digest);
        }
        for o in &self.outputs {
            s += &format!("output {} xxh3={} bytes={}\n", o.name, o.hash, o.bytes);
        }
        for side in &self.sides {
            s += &format!("side {side}\n");
        }
        if let Some(how) = &self.adopted {
            s += &format!("adopted {}\n", super::view::escape(how));
        }
        let end = Hash::of(s.as_bytes());
        s + &format!("end xxh3={end}\n")
    }

    /// The manifest in `text`; none where it is not whole and in this
    /// version.
    pub fn from_text(text: &str) -> Option<Manifest> {
        let body_end = text.rfind("\nend xxh3=")? + 1;
        let (body, end) = text.split_at(body_end);
        let end = end.strip_prefix("end xxh3=")?.strip_suffix('\n')?;
        if Hash::parse(end)? != Hash::of(body.as_bytes()) {
            return None;
        }
        let mut lines = body.lines();
        let first = lines.next()?;
        if first != format!("{MARK} {VERSION}") {
            return None;
        }
        let piece = lines.next()?.strip_prefix("piece ")?.to_owned();
        let mut words = lines.next()?.strip_prefix("format ")?.split(' ');
        let format = (words.next()?.to_owned(), words.next()?.parse().ok()?);
        let mut words = lines.next()?.strip_prefix("maker ")?.split(' ');
        let maker = (
            words.next()?.to_owned(),
            words.next()?.parse().ok()?,
            Hash::parse(words.next()?.strip_prefix("xxh3=")?)?,
        );
        let mut m = Manifest {
            piece,
            format,
            maker,
            inputs: Vec::new(),
            outputs: Vec::new(),
            sides: Vec::new(),
            adopted: None,
        };
        // The kinds of line in their order: each after the ones before.
        let mut at = 0;
        for line in lines {
            let (kind, rest) = line.split_once(' ')?;
            let order = ["input", "output", "side", "adopted"]
                .iter()
                .position(|k| *k == kind)?;
            if order < at || (kind == "adopted" && m.adopted.is_some()) {
                return None;
            }
            at = order;
            match kind {
                "input" => {
                    let mut w = rest.split(' ');
                    m.inputs.push(InputStamp {
                        from: w.next()?.to_owned(),
                        view: w.next()?.to_owned(),
                        digest: Digest::parse(w.next()?)?,
                    });
                    w.next().is_none().then_some(())?;
                }
                "output" => {
                    let mut w = rest.split(' ');
                    m.outputs.push(OutputStamp {
                        name: w.next()?.to_owned(),
                        hash: Hash::parse(w.next()?.strip_prefix("xxh3=")?)?,
                        bytes: w.next()?.strip_prefix("bytes=")?.parse().ok()?,
                    });
                    w.next().is_none().then_some(())?;
                }
                "side" => m.sides.push(rest.to_owned()),
                _ => m.adopted = Some(super::view::unescape(rest)?),
            }
        }
        let plain_names = (m.outputs.iter().map(|o| o.name.as_str()))
            .chain(m.sides.iter().map(String::as_str))
            .chain([m.piece.as_str(), m.format.0.as_str(), m.maker.0.as_str()])
            .all(plain);
        plain_names.then_some(m)
    }

    /// Its input from `from` with the view `view`, if it has one.
    pub fn input(&self, from: &str, view: &str) -> Option<&Digest> {
        (self.inputs.iter())
            .find(|i| i.from == from && i.view == view)
            .map(|i| &i.digest)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A manifest with every kind of line.
    pub(crate) fn sample() -> Manifest {
        Manifest {
            piece: "story-plan".into(),
            format: ("story-plan".into(), 10),
            maker: ("story".into(), 9, Hash::of(b"params")),
            inputs: vec![
                InputStamp {
                    from: "song".into(),
                    view: "title-artist/1".into(),
                    digest: Digest::Xxh3(Hash::of(b"a")),
                },
                InputStamp {
                    from: "model:gemma".into(),
                    view: "weights/1".into(),
                    digest: Digest::sha256(&"0f".repeat(32)).unwrap(),
                },
            ],
            outputs: vec![OutputStamp {
                name: "story.0123456789abcdef.txt".into(),
                hash: Hash::of(b"plan"),
                bytes: 4,
            }],
            sides: vec!["story.model.txt".into()],
            adopted: Some("from story.txt, 2026-12-06".into()),
        }
    }

    #[test]
    fn manifest_reads_back_as_written() {
        let m = sample();
        let text = m.to_text();
        assert!(text.starts_with("jodeldiplom-piece 1\npiece story-plan\n"));
        assert!(text.contains("\ninput model:gemma weights/1 sha256=0f0f"));
        assert_eq!(Manifest::from_text(&text), Some(m.clone()));
        let bare = Manifest {
            sides: Vec::new(),
            adopted: None,
            ..m
        };
        assert_eq!(Manifest::from_text(&bare.to_text()), Some(bare));
    }

    /// Another version, a line changed (its end no longer matching), a
    /// line out of its place or of a kind not known: not read.
    #[test]
    fn manifest_of_another_version_is_not_read() {
        let text = sample().to_text();
        let other = text.replace("jodeldiplom-piece 1", "jodeldiplom-piece 2");
        assert_eq!(Manifest::from_text(&other), None);
        let tampered = text.replace("bytes=4", "bytes=5");
        assert_eq!(Manifest::from_text(&tampered), None);
        let cut = &text[..text.len() - 3];
        assert_eq!(Manifest::from_text(cut), None);
        for body in [
            // An output before an input.
            "jodeldiplom-piece 1\npiece p\nformat f 1\nmaker m 1 xxh3=00000000000000000000000000000000\n\
             output a.txt xxh3=00000000000000000000000000000000 bytes=1\n\
             input song v/1 xxh3=00000000000000000000000000000000\n",
            // A line of a kind not known.
            "jodeldiplom-piece 1\npiece p\nformat f 1\nmaker m 1 xxh3=00000000000000000000000000000000\n\
             colour blue\n",
        ] {
            let text = format!("{body}end xxh3={}\n", Hash::of(body.as_bytes()));
            assert_eq!(Manifest::from_text(&text), None, "{body}");
        }
    }
}
