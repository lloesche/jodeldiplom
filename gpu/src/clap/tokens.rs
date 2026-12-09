//! The text tower's tokens ([`Tokenizer`]): GPT-2's byte-level BPE
//! (`tokenizer.json`'s vocabulary and merges, OpenAI's `r50k_base`), the
//! text split as that encoding's pattern splits it ([`pieces`]), between
//! the tower's start and end tokens. Case is kept.

use std::collections::HashMap;
use std::path::Path;

use jodel_tensors::bpe::{byte_chars, Merges};
use jodel_tensors::json::Json;

/// The start token, the end token.
const START: u32 = 50_259;
const END: u32 = 50_257;
/// The tokens the tower takes at most (the start and end tokens among
/// them).
pub const CONTEXT: usize = 256;

/// GPT-2's tokenizer, as the text tower's.
pub struct Tokenizer {
    bytes: [u32; 256],
    merges: Merges,
}

impl Tokenizer {
    /// The tokenizer of `tokenizer.json` (a BPE model's `vocab` and
    /// `merges`).
    pub fn open(file: &Path) -> Result<Tokenizer, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let json = Json::parse(&text).ok_or("tokenizer.json does not parse")?;
        let model = json.get("model").ok_or("tokenizer.json has no model")?;
        let Some(Json::Object(vocab)) = model.get("vocab") else {
            return Err("tokenizer.json has no vocabulary".into());
        };
        let ids = vocab
            .iter()
            .map(|(k, v)| Some((k.as_bytes().to_vec(), v.as_f64()? as u32)))
            .collect::<Option<HashMap<_, _>>>()
            .ok_or("a token without an id")?;
        let mut pieces = vec![Vec::new(); ids.values().max().map_or(0, |&m| m as usize + 1)];
        for (piece, &id) in &ids {
            pieces[id as usize].clone_from(piece);
        }
        let id = |s: &str| {
            ids.get(s.as_bytes())
                .copied()
                .ok_or_else(|| format!("no token for {s:?}"))
        };
        let merges = model
            .get("merges")
            .and_then(Json::as_array)
            .ok_or("tokenizer.json has no merges")?;
        let pairs = merges
            .iter()
            .map(|m| {
                let (a, b) = match m {
                    Json::String(s) => s.split_once(' ').ok_or("a merge that is not a pair")?,
                    Json::Array(two) => match two.as_slice() {
                        [a, b] => (
                            a.as_str().ok_or("a merge's side is not text")?,
                            b.as_str().ok_or("a merge's side is not text")?,
                        ),
                        _ => return Err("a merge that is not a pair".to_owned()),
                    },
                    _ => return Err("a merge that is not a pair".to_owned()),
                };
                Ok((id(a)?, id(b)?))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let merges = Merges::new(&pieces, &ids, &pairs)?;
        let chars = byte_chars();
        let mut bytes = [0; 256];
        for (b, slot) in bytes.iter_mut().enumerate() {
            *slot = id(&chars[b].to_string())?;
        }
        Ok(Tokenizer { bytes, merges })
    }

    /// `text`'s tokens between the start and end tokens, cut to
    /// [`CONTEXT`] (the end token kept).
    pub fn tokens(&self, text: &str) -> Vec<u32> {
        let mut out = vec![START];
        for piece in pieces(text) {
            let ids = piece.bytes().map(|b| self.bytes[usize::from(b)]).collect();
            self.merges.word(ids, &mut out);
        }
        out.truncate(CONTEXT - 1);
        out.push(END);
        out
    }
}

/// `text` split as `r50k_base`'s pattern splits it (each alternative tried
/// in order at each place, possessively):
/// `'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s`.
pub(crate) fn pieces(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map(|&(_, c)| c);
    let byte = |i: usize| chars.get(i).map_or(text.len(), |&(b, _)| b);
    let letter = |c: char| c.is_alphabetic();
    let number = |c: char| c.is_numeric();
    let other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i].1;
        let end = (|| {
            if c == '\'' {
                for s in ["s", "d", "m", "t", "ll", "ve", "re"] {
                    if s.chars().enumerate().all(|(j, x)| at(i + 1 + j) == Some(x)) {
                        return i + 1 + s.len();
                    }
                }
            }
            for class in [&letter as &dyn Fn(char) -> bool, &number, &other] {
                let start = if c == ' ' && at(i + 1).is_some_and(class) {
                    i + 1
                } else {
                    i
                };
                if at(start).is_some_and(class) {
                    let mut j = start;
                    while at(j).is_some_and(class) {
                        j += 1;
                    }
                    return j;
                }
            }
            // Whitespace: all of it at the end; else all but its last
            // before something else; else one.
            let mut run = i;
            while at(run).is_some_and(char::is_whitespace) {
                run += 1;
            }
            if run == chars.len() || run - i == 1 {
                run
            } else {
                run - 1
            }
        })();
        out.push(&text[byte(i)..byte(end)]);
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::pieces;

    #[test]
    fn text_splits_as_r50k_splits_it() {
        assert_eq!(
            pieces("This song is calm."),
            ["This", " song", " is", " calm", "."]
        );
        assert_eq!(pieces("it's we'LL"), ["it", "'s", " we", "'", "LL"]);
        assert_eq!(pieces("123 4"), ["123", " 4"]);
        assert_eq!(pieces("  two  spaces"), [" ", " two", " ", " spaces"]);
        assert_eq!(pieces("end   "), ["end", "   "]);
        assert_eq!(pieces("a\n\nb"), ["a", "\n", "\n", "b"]);
        assert_eq!(pieces("café 東京"), ["café", " 東京"]);
    }
}
