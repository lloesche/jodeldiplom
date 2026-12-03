//! A jingle as its file has it ([`super::Jingle::to_toml`]): what serde
//! makes of it (a [`toml::Value`], its keys in the model's order) laid
//! out as a person writes it: its own keys first, a `[[track]]` table a
//! track, a track's notes one inline table a line.

use std::fmt::Write as _;

use toml::Value;

/// `v` inline: a table as `{ k = v, … }`, an array as `[a, b]`.
fn inline(v: &Value) -> String {
    match v {
        Value::Table(t) if t.is_empty() => "{}".to_owned(),
        Value::Table(t) => {
            let fields: Vec<String> = (t.iter())
                .map(|(k, v)| format!("{k} = {}", inline(v)))
                .collect();
            format!("{{ {} }}", fields.join(", "))
        }
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(inline).collect();
            format!("[{}]", items.join(", "))
        }
        // A whole number as one (it reads back as the same float).
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", *f as i64),
        other => other.to_string(),
    }
}

/// `key = value` lines of `table`, an array of tables a line each.
fn lines(out: &mut String, table: &toml::Table) {
    for (k, v) in table {
        match v {
            Value::Array(a) if a.iter().any(Value::is_table) => {
                let _ = writeln!(out, "{k} = [");
                for item in a {
                    let _ = writeln!(out, "  {},", inline(item));
                }
                out.push_str("]\n");
            }
            v => {
                let _ = writeln!(out, "{k} = {}", inline(v));
            }
        }
    }
}

/// The document `top` is: its keys, then each table of `[[array]]`.
pub(super) fn document(top: &toml::Table, array: &str) -> String {
    let mut out = String::new();
    let own: toml::Table = (top.iter())
        .filter(|(k, _)| *k != array)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    lines(&mut out, &own);
    for table in (top
        .get(array)
        .and_then(Value::as_array)
        .into_iter()
        .flatten())
    .filter_map(Value::as_table)
    {
        let _ = write!(out, "\n[[{array}]]\n");
        lines(&mut out, table);
    }
    out
}
