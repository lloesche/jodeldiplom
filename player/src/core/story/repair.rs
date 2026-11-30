//! JSON read forgivingly ([`json`]): a small model's answer with slips of
//! its syntax, each slip mended and said; an answer cut off is not read at
//! all ([`Unreadable::CutOff`]).
//!
//! - It starts at the answer's first `{` (a model may fence it, or say
//!   something first) and ends with that value (anything after it is
//!   left).
//! - A trailing comma, or a comma too many, is passed over; a comma
//!   missing between two values is taken as there.
//! - A quote inside a string that does not end it (what follows it is no
//!   colon or bracket, no comma before a key or a value, no key on the
//!   same line) is taken as a quote; a backslash before a
//!   character that is no escape stands for that character; a line break
//!   inside a string stays.
//! - A key or a value written without quotes is taken as a string; a
//!   bracket that closes the wrong container closes the one open.
//! - An answer whose end comes before its value's (a bracket, a string, a
//!   number or a word left open) is cut off: nothing of it is taken.
//! - A field written twice keeps its first value.
//! - A container nested deeper than [`MOST_DEPTH`] is left out whole (as
//!   null), read past without going into it: a model caught in a loop of
//!   brackets cannot overflow the stack.

use serde_json::{Map, Number, Value};

/// The deepest a container is read (the story's answers are 3 deep).
pub const MOST_DEPTH: usize = 32;

/// Why a text has no object to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unreadable {
    /// It has no `{`.
    NoObject,
    /// It ends before its object does.
    CutOff,
}

/// The object `text` holds from its first `{`, read forgivingly (see the
/// module's doc), each mending said in `notes`; why there is none.
pub fn json(text: &str, notes: &mut Vec<String>) -> Result<Value, Unreadable> {
    let at = text.find('{').ok_or(Unreadable::NoObject)?;
    let mut reader = Reader {
        chars: text[at..].chars().collect(),
        at: 0,
        depth: 0,
        notes: Vec::new(),
    };
    let value = reader.value().map_err(|CutOff| Unreadable::CutOff)?;
    notes.append(&mut reader.notes);
    Ok(value)
}

/// The text ended before a value did.
struct CutOff;

/// The answer's characters, where the reader is, how deep in containers,
/// and what it mended.
struct Reader {
    chars: Vec<char>,
    at: usize,
    depth: usize,
    notes: Vec<String>,
}

impl Reader {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn skip_space(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.at += 1;
        }
    }

    /// The first character from `at` that is not a space.
    fn next_from(&self, mut at: usize) -> Option<(usize, char)> {
        while let Some(&c) = self.chars.get(at) {
            if !c.is_whitespace() {
                return Some((at, c));
            }
            at += 1;
        }
        None
    }

    fn note(&mut self, what: &str) {
        let note = format!("the JSON had {what}");
        if !self.notes.contains(&note) {
            self.notes.push(note);
        }
    }

    /// A value from here.
    fn value(&mut self) -> Result<Value, CutOff> {
        self.skip_space();
        match self.peek() {
            None => Err(CutOff),
            Some('{' | '[') if self.depth >= MOST_DEPTH => self.too_deep(),
            Some(c @ ('{' | '[')) => {
                self.depth += 1;
                let value = if c == '{' {
                    self.object()
                } else {
                    self.array()
                };
                self.depth -= 1;
                value
            }
            Some('"') => self.string().map(Value::String),
            Some(c) if c == '-' || c == '+' || c == '.' || c.is_ascii_digit() => self.number(),
            Some(_) => self.bare(),
        }
    }

    /// A container from its opening bracket, nested too deep: read past
    /// (to its closing bracket, strings stepped over) without going into
    /// it, and taken as null.
    fn too_deep(&mut self) -> Result<Value, CutOff> {
        self.note("containers nested too deep: left out");
        let mut open = 0usize;
        let mut in_string = false;
        while let Some(c) = self.peek() {
            self.at += 1;
            match c {
                '\\' if in_string => self.at += 1,
                '"' => in_string = !in_string,
                '{' | '[' if !in_string => open += 1,
                '}' | ']' if !in_string => {
                    open -= 1;
                    if open == 0 {
                        return Ok(Value::Null);
                    }
                }
                _ => {}
            }
        }
        Err(CutOff)
    }

    /// An object from its `{`.
    fn object(&mut self) -> Result<Value, CutOff> {
        self.at += 1;
        let mut map = Map::new();
        loop {
            self.skip_space();
            match self.peek() {
                None => return Err(CutOff),
                Some('}') => {
                    self.at += 1;
                    return Ok(Value::Object(map));
                }
                Some(']') => {
                    self.note("a bracket closing the wrong container");
                    self.at += 1;
                    return Ok(Value::Object(map));
                }
                Some(',') => {
                    self.note("a comma too many");
                    self.at += 1;
                    continue;
                }
                Some(_) => {}
            }
            let key = self.key()?;
            self.skip_space();
            if self.peek() == Some(':') {
                self.at += 1;
            } else {
                self.note("a colon missing");
            }
            let value = self.value()?;
            if map.contains_key(&key) {
                self.note(&format!("the field {key:?} twice (the first kept)"));
            } else {
                map.insert(key, value);
            }
            self.after_item('}');
        }
    }

    /// A list from its `[`.
    fn array(&mut self) -> Result<Value, CutOff> {
        self.at += 1;
        let mut items = Vec::new();
        loop {
            self.skip_space();
            match self.peek() {
                None => return Err(CutOff),
                Some(']') => {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                Some('}') => {
                    self.note("a bracket closing the wrong container");
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                Some(',') => {
                    self.note("a comma too many");
                    self.at += 1;
                    continue;
                }
                Some(_) => {}
            }
            items.push(self.value()?);
            self.after_item(']');
        }
    }

    /// After an object's field or a list's item: its comma passed (one
    /// before a closing bracket noted, a comma too many), or a comma
    /// missing before the next noted (the closing bracket `close` and the
    /// text's end are left for the container).
    fn after_item(&mut self, close: char) {
        self.skip_space();
        match self.peek() {
            Some(',') => {
                self.at += 1;
                if matches!(self.next_from(self.at), Some((_, '}' | ']'))) {
                    self.note("a comma too many");
                }
            }
            Some(c) if c == close || c == '}' || c == ']' => {}
            None => {}
            Some(_) => self.note("a comma missing"),
        }
    }

    /// A key: a string, or a word up to its colon.
    fn key(&mut self) -> Result<String, CutOff> {
        if self.peek() == Some('"') {
            return self.string();
        }
        self.note("a key without quotes");
        let start = self.at;
        while self
            .peek()
            .is_some_and(|c| c != ':' && c != '}' && c != ',')
        {
            self.at += 1;
        }
        if self.peek().is_none() {
            return Err(CutOff);
        }
        Ok(self.chars[start..self.at]
            .iter()
            .collect::<String>()
            .trim()
            .to_owned())
    }

    /// A string from its opening quote.
    fn string(&mut self) -> Result<String, CutOff> {
        self.at += 1;
        let mut s = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(CutOff);
            };
            self.at += 1;
            match c {
                '"' if self.ends_string() => return Ok(s),
                '"' => {
                    self.note("a quote inside a string");
                    s.push('"');
                }
                '\\' => {
                    let Some(e) = self.peek() else {
                        return Err(CutOff);
                    };
                    self.at += 1;
                    match e {
                        '"' | '\\' | '/' => s.push(e),
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        'r' => s.push('\r'),
                        'b' | 'f' => {}
                        'u' => s.push(self.unicode()?),
                        other => {
                            self.note("a backslash before no escape");
                            s.push(other);
                        }
                    }
                }
                c => s.push(c),
            }
        }
    }

    /// Whether the quote just read ends its string: what follows it is the
    /// text's end, a colon or a bracket; a comma and then what starts a
    /// key or a value (a quote, a bracket, a figure, a word of JSON, or a
    /// word before a colon: a key without quotes); or a quote on a line of
    /// its own, or one that opens a key (`"word":`, a comma missing).
    fn ends_string(&self) -> bool {
        match self.next_from(self.at) {
            None => true,
            Some((_, ':' | '}' | ']')) => true,
            Some((at, '"')) => self.chars[self.at..at].contains(&'\n') || self.key_at(at),
            Some((comma, ',')) => match self.next_from(comma + 1) {
                None => true,
                Some((at, c)) => {
                    let word = |w: &str| {
                        let ahead: String = self.chars[at..].iter().take(w.len()).collect();
                        ahead == w
                    };
                    matches!(c, '"' | '{' | '[' | '}' | ']' | ',' | '-')
                        || c.is_ascii_digit()
                        || word("true")
                        || word("false")
                        || word("null")
                        || self.bare_key_at(at)
                }
            },
            Some(_) => false,
        }
    }

    /// Whether a key in quotes starts at the quote at `at`: its string,
    /// on one line, then a colon.
    fn key_at(&self, at: usize) -> bool {
        let rest = &self.chars[at + 1..];
        let Some(end) = rest.iter().position(|&c| c == '"' || c == '\n') else {
            return false;
        };
        rest[end] == '"' && matches!(self.next_from(at + 2 + end), Some((_, ':')))
    }

    /// Whether a key without quotes starts at `at`: a word, then a colon.
    fn bare_key_at(&self, at: usize) -> bool {
        let rest = &self.chars[at..];
        let end = (rest.iter())
            .position(|c| !(c.is_alphanumeric() || *c == '_'))
            .unwrap_or(rest.len());
        end > 0 && matches!(self.next_from(at + end), Some((_, ':')))
    }

    /// The character of a `\u` escape's four hexadecimal figures (and its
    /// pair's, for half of one); U+FFFD for one that stands for none.
    fn unicode(&mut self) -> Result<char, CutOff> {
        let hex = |r: &mut Reader| -> Result<Option<u32>, CutOff> {
            if r.at + 4 > r.chars.len() {
                return Err(CutOff);
            }
            let digits: String = r.chars[r.at..r.at + 4].iter().collect();
            let value = u32::from_str_radix(&digits, 16).ok();
            if value.is_some() {
                r.at += 4;
            }
            Ok(value)
        };
        let Some(first) = hex(self)? else {
            return Ok(char::REPLACEMENT_CHARACTER);
        };
        if (0xD800..0xDC00).contains(&first) {
            let pair =
                self.chars.get(self.at) == Some(&'\\') && self.chars.get(self.at + 1) == Some(&'u');
            if pair {
                self.at += 2;
                if let Some(second) = hex(self)?.filter(|s| (0xDC00..0xE000).contains(s)) {
                    let c = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                    return Ok(char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER));
                }
            }
            return Ok(char::REPLACEMENT_CHARACTER);
        }
        Ok(char::from_u32(first).unwrap_or(char::REPLACEMENT_CHARACTER))
    }

    /// A number: its characters read whole (one that reads as none is
    /// `null`).
    fn number(&mut self) -> Result<Value, CutOff> {
        let start = self.at;
        while self
            .peek()
            .is_some_and(|c| c.is_ascii_digit() || "+-.eE".contains(c))
        {
            self.at += 1;
        }
        if self.peek().is_none() {
            return Err(CutOff);
        }
        let text: String = self.chars[start..self.at].iter().collect();
        let text = text.strip_prefix('+').unwrap_or(&text);
        if let Ok(n) = text.parse::<i64>() {
            return Ok(Value::Number(n.into()));
        }
        match text.parse::<f64>().ok().and_then(Number::from_f64) {
            Some(n) => Ok(Value::Number(n)),
            None => {
                self.note("a number that is none");
                Ok(Value::Null)
            }
        }
    }

    /// A word without quotes: `true`, `false`, `null` (in any case,
    /// `None` too), else a string up to the next comma or bracket.
    fn bare(&mut self) -> Result<Value, CutOff> {
        let start = self.at;
        while self.peek().is_some_and(|c| !",}]\n".contains(c)) {
            self.at += 1;
        }
        if self.peek().is_none() {
            return Err(CutOff);
        }
        let word: String = self.chars[start..self.at].iter().collect();
        let word = word.trim();
        Ok(match word.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" | "none" => Value::Null,
            _ => {
                self.note("a value without quotes");
                Value::String(word.to_owned())
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `text` read, and what was mended.
    fn read(text: &str) -> (Value, Vec<String>) {
        let mut notes = Vec::new();
        let value = json(text, &mut notes).expect("an object");
        (value, notes)
    }

    /// Good JSON reads as serde reads it, nothing mended; what comes
    /// before its first brace and after its end is left.
    #[test]
    fn good_json_reads_as_it_is() {
        let text =
            r#"{"a": [1, -2.5, "x\"y\né🚗"], "b": {"c": null, "d": true, "e": false}, "f": 1e3}"#;
        let want: Value = serde_json::from_str(text).unwrap();
        let (got, notes) = read(&format!("```json\n{text}\n```\nthat's all {{"));
        assert_eq!(got, want);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(
            json("no object", &mut Vec::new()),
            Err(Unreadable::NoObject)
        );
    }

    /// Each slip a small model makes, mended and said.
    #[test]
    fn slips_are_mended_and_said() {
        let cases: [(&str, Value, &str); 11] = [
            (
                r#"{"a": [1, 2,], "b": 3,}"#,
                json!({"a": [1, 2], "b": 3}),
                "a comma too many",
            ),
            (
                r#"{"a": 1 "b": 2}"#,
                json!({"a": 1, "b": 2}),
                "a comma missing",
            ),
            (
                r#"{"shows": "He says "go", and leaves", "n": 1}"#,
                json!({"shows": "He says \"go\", and leaves", "n": 1}),
                "a quote inside a string",
            ),
            (
                r#"{"s": "a\'b", "t": "line one
line two"}"#,
                json!({"s": "a'b", "t": "line one\nline two"}),
                "a backslash before no escape",
            ),
            (
                r#"{shot: wide, "n": True}"#,
                json!({"shot": "wide", "n": true}),
                "a key without quotes",
            ),
            (
                r#"{"a": [1, 2}, "b": 3]"#,
                json!({"a": [1, 2], "b": 3}),
                "a bracket closing the wrong container",
            ),
            (
                r#"{"a": 1, "a": 2}"#,
                json!({"a": 1}),
                "the field \"a\" twice (the first kept)",
            ),
            (
                r#"{"x": NaN-ish, "y": 2}"#,
                json!({"x": "NaN-ish", "y": 2}),
                "a value without quotes",
            ),
            (
                r#"{"x": 1.2.3, "y": 2}"#,
                json!({"x": null, "y": 2}),
                "a number that is none",
            ),
            (
                r#"{"a": "x", b: 1, "c": 2}"#,
                json!({"a": "x", "b": 1, "c": 2}),
                "a key without quotes",
            ),
            (
                r#"{"a": "x" "b": 2, "c": 3}"#,
                json!({"a": "x", "b": 2, "c": 3}),
                "a comma missing",
            ),
        ];
        for (text, want, said) in cases {
            let (got, notes) = read(text);
            assert_eq!(got, want, "{text}");
            assert!(
                notes.iter().any(|n| n.contains(said)),
                "{said:?} not in {notes:?}"
            );
        }
    }

    /// How deep `value`'s containers go.
    fn depth(value: &Value) -> usize {
        match value {
            Value::Array(items) => 1 + items.iter().map(depth).max().unwrap_or(0),
            Value::Object(fields) => 1 + fields.values().map(depth).max().unwrap_or(0),
            _ => 0,
        }
    }

    /// Containers nested past the most are left out whole, read past
    /// without going into them, closed or cut off.
    #[test]
    fn containers_nested_too_deep_are_left_out() {
        for (open, close) in [("[", "]"), ("{\"a\": ", "}")] {
            let deep = format!(
                "{{\"x\": {}1{}, \"y\": 2}}",
                open.repeat(100_000),
                close.repeat(100_000)
            );
            let (got, notes) = read(&deep);
            assert_eq!(got["y"], json!(2));
            assert!(depth(&got) <= MOST_DEPTH, "{} deep", depth(&got));
            assert!(
                notes.iter().any(|n| n.contains("nested too deep")),
                "{notes:?}"
            );
            let cut = format!("{{\"y\": 2, \"x\": {}", open.repeat(100_000));
            assert_eq!(json(&cut, &mut Vec::new()), Err(Unreadable::CutOff));
        }
    }

    /// An answer cut off anywhere (in a list, a field, a string, a number,
    /// a word, a key) is not read at all: nothing of it is taken.
    #[test]
    fn an_answer_cut_off_is_not_read() {
        for text in [
            r#"{"scenes": [{"first_line": 0}, {"first_line": 4}, {"first_li"#,
            r#"{"a": {"b": "c", "d": "9"#,
            r#"{"a": 12"#,
            r#"{"motifs": ["rain", "boats", "li"#,
            r#"{"a": tru"#,
            r#"{"a": "x\u00"#,
            "{",
        ] {
            assert_eq!(
                json(text, &mut Vec::new()),
                Err(Unreadable::CutOff),
                "{text}"
            );
        }
    }
}
