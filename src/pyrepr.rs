//! `str(value)` and `repr(value)` as CPython gives them for what `json.loads`
//! returns, for a release that puts a caller's JSON into its prompt with an
//! f-string: `{'a': [1, None, True]}`, not JSON.

use crate::pyjson::number;
use regex::Regex;
use serde_json::Value;
use std::fmt::Write;
use std::sync::OnceLock;

/// `str(value)`: a string as it is, anything else as `repr`.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// `repr(value)`.
pub fn py_repr(v: &Value) -> String {
    let mut out = String::new();
    write_repr(&mut out, v);
    out
}

fn write_repr(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("None"),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        // json.dumps and repr differ only in how they write an infinity
        Value::Number(n) => out.push_str(match number(n).as_str() {
            "Infinity" => "inf",
            "-Infinity" => "-inf",
            other => other,
        }),
        Value::String(s) => repr_string(out, s),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_repr(out, x);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr_string(out, k);
                out.push_str(": ");
                write_repr(out, x);
            }
            out.push('}');
        }
    }
}

/// `str.isprintable` of one character: not a control, format, surrogate,
/// private-use, unassigned or separator character, the space excepted.
fn printable(c: char) -> bool {
    static OTHER: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    let other = OTHER.get_or_init(|| Regex::new(r"^[\p{C}\p{Z}]$").expect("a fixed pattern"));
    !other.is_match(c.encode_utf8(&mut [0; 4]))
}

fn repr_string(out: &mut String, s: &str) {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if printable(c) => out.push(c),
            c => {
                let n = c as u32;
                let _ = match n {
                    0..=0xff => write!(out, "\\x{n:02x}"),
                    0x100..=0xffff => write!(out, "\\u{n:04x}"),
                    _ => write!(out, "\\U{n:08x}"),
                };
            }
        }
    }
    out.push(quote);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_python_prints_what_json_loads_returns() {
        // each pair checked against CPython 3.12: str(json.loads(text))
        for (text, want) in [
            (r#""plain 'text'""#, "plain 'text'"),
            ("null", "None"),
            ("true", "True"),
            ("3", "3"),
            ("-0", "0"),
            ("1e2", "100.0"),
            ("1e400", "inf"),
            ("[-1e400]", "[-inf]"),
            ("123456789012345678901234567890", "123456789012345678901234567890"),
            ("[]", "[]"),
            ("{}", "{}"),
            (r#"{"a": 1, "b": [true, null, "x", 0.5], "c": {"d": {}}}"#, "{'a': 1, 'b': [True, None, 'x', 0.5], 'c': {'d': {}}}"),
            (r#"["it's", "\"q\"", "both ' and \"", "back\\slash"]"#, r#"["it's", '"q"', 'both \' and "', 'back\\slash']"#),
            (r#"["a\nb\tc\rd", "\u0001\u007f\u0080\u00a0\u00ad", "é日本😀", "\u200b\u2028\ufeff\ue000", "e\u0301", "\udb40\udc01"]"#,
             "['a\\nb\\tc\\rd', '\\x01\\x7f\\x80\\xa0\\xad', 'é日本😀', '\\u200b\\u2028\\ufeff\\ue000', 'e\u{301}', '\\U000e0001']"),
        ] {
            let v: Value = serde_json::from_str(text).unwrap();
            assert_eq!(py_str(&v), want, "{text}");
        }
    }
}
