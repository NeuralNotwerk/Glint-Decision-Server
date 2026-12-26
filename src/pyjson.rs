//! `json.dumps(value, ensure_ascii=False, indent=2)` as CPython writes it.
//!
//! The model was trained on states rendered by that call, so a state that is
//! not a string has to reach the tokenizer byte for byte as Python would have
//! written it: key order as given, `", "`-free item separators, Python's float
//! formatting (`1e-05`, `1e+16`, `1.0`), and only the escapes Python makes.

use serde_json::Value;
use std::fmt::Write;

pub fn dumps_indent2(v: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, v, 0);
    out
}

fn newline(out: &mut String, level: usize) {
    out.push('\n');
    for _ in 0..level {
        out.push_str("  ");
    }
}

fn write_value(out: &mut String, v: &Value, level: usize) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                let _ = write!(out, "{i}");
            } else if let Some(u) = n.as_u64() {
                let _ = write!(out, "{u}");
            } else {
                out.push_str(&float_repr(n.as_f64().unwrap_or(0.0)));
            }
        }
        Value::String(s) => write_string(out, s),
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                newline(out, level + 1);
                write_value(out, item, level + 1);
            }
            newline(out, level);
            out.push(']');
        }
        Value::Object(o) => {
            if o.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                newline(out, level + 1);
                write_string(out, k);
                out.push_str(": ");
                write_value(out, item, level + 1);
            }
            newline(out, level);
            out.push('}');
        }
    }
}

/// `json.dumps(value, ensure_ascii=False, separators=(item, key))` on one
/// line; Python's defaults are `", "` and `": "`.
pub fn dumps_line(v: &Value, item: &str, key: &str) -> String {
    let mut out = String::new();
    write_line(&mut out, v, item, key);
    out
}

fn write_line(out: &mut String, v: &Value, item: &str, key: &str) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                write_line(out, x, item, key);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                write_string(out, k);
                out.push_str(key);
                write_line(out, x, item, key);
            }
            out.push('}');
        }
        scalar => write_value(out, scalar, 0),
    }
}

/// Python's `ESCAPE` table with ensure_ascii off: quote, backslash and the
/// control characters below 0x20; everything else as it is.
fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `repr(float)`: the shortest digits that round-trip, fixed notation while
/// the decimal exponent is in [-4, 16), else `d.ddde+XX`.
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's `{:e}` gives the shortest round-trip digits: "-1.2345e-7".
    let sci = format!("{f:e}");
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent digits");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let mut out = String::from(sign);
    if (-4..16).contains(&exp) {
        if exp < 0 {
            out.push_str("0.");
            for _ in 0..(-exp - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let point = exp as usize + 1;
            if digits.len() <= point {
                out.push_str(&digits);
                for _ in digits.len()..point {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..point]);
                out.push('.');
                out.push_str(&digits[point..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    out
}

/// `str(value)` for the scalars a question's criteria may hold.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => s.clone(),
        Value::Number(n) => {
            if n.is_f64() {
                float_repr(n.as_f64().unwrap_or(0.0))
            } else {
                n.to_string()
            }
        }
        other => other.to_string(),
    }
}

/// `f"{value}"` of any JSON value as Python holds it: `str()` of a scalar,
/// and `repr()` of a list or a dict, whose inner strings are quoted.
pub fn py_format(v: &Value) -> String {
    match v {
        Value::Array(_) | Value::Object(_) => {
            let mut out = String::new();
            write_repr(&mut out, v);
            out
        }
        scalar => py_str(scalar),
    }
}

fn write_repr(out: &mut String, v: &Value) {
    match v {
        Value::String(s) => write_str_repr(out, s),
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
                write_str_repr(out, k);
                out.push_str(": ");
                write_repr(out, x);
            }
            out.push('}');
        }
        scalar => out.push_str(&py_str(scalar)),
    }
}

/// Assigned characters `str.isprintable` refuses (control, format, private
/// use and separators but the space). `repr` also escapes characters no
/// Unicode version has assigned yet; those are written as they are here.
const UNPRINTABLE: [(u32, u32); 28] = [
    (0x0, 0x1f),
    (0x7f, 0xa0),
    (0xad, 0xad),
    (0x600, 0x605),
    (0x61c, 0x61c),
    (0x6dd, 0x6dd),
    (0x70f, 0x70f),
    (0x890, 0x891),
    (0x8e2, 0x8e2),
    (0x1680, 0x1680),
    (0x180e, 0x180e),
    (0x2000, 0x200f),
    (0x2028, 0x202f),
    (0x205f, 0x2064),
    (0x2066, 0x206f),
    (0x3000, 0x3000),
    (0xe000, 0xf8ff),
    (0xfeff, 0xfeff),
    (0xfff9, 0xfffb),
    (0x110bd, 0x110bd),
    (0x110cd, 0x110cd),
    (0x13430, 0x1343f),
    (0x1bca0, 0x1bca3),
    (0x1d173, 0x1d17a),
    (0xe0001, 0xe0001),
    (0xe0020, 0xe007f),
    (0xf0000, 0xffffd),
    (0x100000, 0x10fffd),
];

/// `repr(str)`: single quotes unless the text has them and no double ones.
fn write_str_repr(out: &mut String, s: &str) {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for c in s.chars() {
        let n = c as u32;
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            c if !UNPRINTABLE.iter().any(|(a, b)| (*a..=*b).contains(&n)) => out.push(c),
            _ => {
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
    use serde_json::json;

    #[test]
    fn floats_as_python_writes_them() {
        // each pair checked against CPython's repr()
        for (f, want) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (100.0, "100.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123456789012345680.0, "1.2345678901234568e+17"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (0.000012345, "1.2345e-05"),
            (1e-7, "1e-07"),
            (1e100, "1e+100"),
            (1.2e-100, "1.2e-100"),
            (-2.5, "-2.5"),
            (-1e-5, "-1e-05"),
            (0.1, "0.1"),
            (3.5625, "3.5625"),
            (0.97, "0.97"),
            (2.0e-3, "0.002"),
            (9999999999999998.0, "9999999999999998.0"),
            (-0.0, "-0.0"),
        ] {
            assert_eq!(float_repr(f), want, "{f:e}");
        }
    }

    #[test]
    fn layout_matches_json_dumps_indent_2() {
        let v: Value = serde_json::from_str(r#"{"claim":"a \"b\"\nc","n":3,"x":1.50,"ok":true,"none":null,"list":[1,[],{}],"nested":{"k":["é","日本"]}}"#).unwrap();
        let want = "{\n  \"claim\": \"a \\\"b\\\"\\nc\",\n  \"n\": 3,\n  \"x\": 1.5,\n  \"ok\": true,\n  \"none\": null,\n  \"list\": [\n    1,\n    [],\n    {}\n  ],\n  \"nested\": {\n    \"k\": [\n      \"é\",\n      \"日本\"\n    ]\n  }\n}";
        assert_eq!(dumps_indent2(&v), want);
    }

    #[test]
    fn escapes_only_what_python_escapes() {
        let v = json!("tab\there \u{1} \u{7f} / \u{2028} \u{1f600}");
        assert_eq!(dumps_indent2(&v), "\"tab\\there \\u0001 \u{7f} / \u{2028} \u{1f600}\"");
    }

    #[test]
    fn key_order_is_the_request_order() {
        let v: Value = serde_json::from_str(r#"{"z":1,"a":2,"m":3}"#).unwrap();
        assert_eq!(dumps_indent2(&v), "{\n  \"z\": 1,\n  \"a\": 2,\n  \"m\": 3\n}");
    }

    #[test]
    fn scalars_as_str() {
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!("x")), "x");
        assert_eq!(py_str(&json!(3)), "3");
        assert_eq!(py_str(&json!(0.5)), "0.5");
    }
    #[test]
    fn one_line_and_repr_as_python_writes_them() {
        let v: Value = serde_json::from_str(r#"{"a":[1,2.0,null,true,"x\n\"é"],"b":{}}"#).unwrap();
        assert_eq!(dumps_line(&v, ",", ":"), r#"{"a":[1,2.0,null,true,"x\n\"é"],"b":{}}"#);
        assert_eq!(dumps_line(&v, ", ", ": "), r#"{"a": [1, 2.0, null, true, "x\n\"é"], "b": {}}"#);
        // each expectation is CPython's f"{value}"
        assert_eq!(py_format(&v), r#"{'a': [1, 2.0, None, True, 'x\n"é'], 'b': {}}"#);
        assert_eq!(py_format(&json!(["it's", "say \"x\"", "it's \"x\"", "\u{ad}\u{1f600}\u{2028}\u{e0001}\\"])), r#"["it's", 'say "x"', 'it\'s "x"', '\xad😀\u2028\U000e0001\\']"#);
        assert_eq!(py_format(&json!("plain")), "plain");
        assert_eq!(py_format(&json!(false)), "False");
    }
}
