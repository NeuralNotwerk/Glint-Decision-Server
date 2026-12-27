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

/// `json.dumps(value, ensure_ascii=False, separators=(",", ":"))` as CPython
/// writes it. SenseNova uses this compact form for structured content.
pub fn dumps_compact(v: &Value) -> String {
    let mut out = String::new();
    write_compact(&mut out, v);
    out
}

fn write_compact(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n)),
        Value::String(s) => write_string(out, s),
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_compact(out, item);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_string(out, k);
                out.push(':');
                write_compact(out, item);
            }
            out.push('}');
        }
    }
}

/// `json.dumps(value, ensure_ascii=False)` as CPython writes it, on one line
/// with its default separators `", "` and `": "`.
pub fn dumps(v: &Value) -> String {
    let mut out = String::new();
    write_spaced(&mut out, v);
    out
}

fn write_spaced(out: &mut String, v: &Value) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_spaced(out, item);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_string(out, k);
                out.push_str(": ");
                write_spaced(out, item);
            }
            out.push('}');
        }
        scalar => write_compact(out, scalar),
    }
}

/// A JSON number as Python reads and writes it back: `json.loads` makes an
/// `int` of digits alone, of any size (`-0` is the int 0), and a `float` of
/// anything with a fraction or an exponent (`1E2` is 100.0, `1e400` is inf).
pub fn number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    let text = n.to_string();
    if text.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
        return float_repr(text.parse::<f64>().unwrap_or(f64::NAN));
    }
    // an integer beyond 64 bits: its own digits, without a sign on zero
    let digits = text.trim_start_matches('-');
    if digits.bytes().all(|b| b == b'0') { "0".into() } else { text }
}

/// Whether a value holds a number too large for a 64-bit float (`1e400`),
/// which Python reads as an infinity. Some releases refuse such a request,
/// some write the infinity into the prompt; a family does what its own does.
pub fn holds_infinity(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.iter().any(holds_infinity),
        Value::Object(o) => o.values().any(holds_infinity),
        Value::Number(n) => is_non_finite(n),
        _ => false,
    }
}

/// Whether a JSON number is a float Python would read as inf (`1e400`).
pub fn is_non_finite(n: &serde_json::Number) -> bool {
    let text = n.to_string();
    text.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) && !text.parse::<f64>().is_ok_and(f64::is_finite)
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
        Value::Number(n) => out.push_str(&number(n)),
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
        // json.dumps writes `Infinity` where str() gives `inf`
        Value::Number(n) if is_non_finite(n) => if n.to_string().starts_with('-') { "-inf" } else { "inf" }.into(),
        Value::Number(n) => number(n),
        other => other.to_string(),
    }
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
    fn numbers_as_python_reads_and_writes_them() {
        // each pair checked against CPython: json.dumps(json.loads(text))
        for (text, want) in [
            ("123456789012345678901234567890", "123456789012345678901234567890"),
            ("-123456789012345678901234567890", "-123456789012345678901234567890"),
            ("18446744073709551615", "18446744073709551615"),
            ("18446744073709551616", "18446744073709551616"),
            ("-9223372036854775809", "-9223372036854775809"),
            ("-0", "0"),
            ("-0.0", "-0.0"),
            ("0", "0"),
            ("1E2", "100.0"),
            ("1e2", "100.0"),
            ("1.0", "1.0"),
            ("1.50", "1.5"),
            ("100000000000000000000.0", "1e+20"),
            ("0.1", "0.1"),
            ("1e400", "Infinity"),
            ("-1e400", "-Infinity"),
            ("9007199254740993", "9007199254740993"),
            ("3.141592653589793238462643383279", "3.141592653589793"),
        ] {
            let v: Value = serde_json::from_str(text).unwrap();
            assert_eq!(dumps_compact(&v), want, "{text}");
            assert_eq!(dumps_indent2(&v), want, "{text}");
            if want != "Infinity" && want != "-Infinity" {
                assert_eq!(py_str(&v), want, "str of {text}");
            }
            assert_eq!(is_non_finite(v.as_number().unwrap()), want.ends_with("Infinity"), "{text}");
        }
        // inside a state, where the release's json.dumps writes them
        let v: Value = serde_json::from_str(r#"{"id":123456789012345678901234567890,"z":-0,"f":-0.0}"#).unwrap();
        assert_eq!(dumps_compact(&v), r#"{"id":123456789012345678901234567890,"z":0,"f":-0.0}"#);
    }

    #[test]
    fn compact_json_matches_python() {
        let v = json!({"x": 1e16, "y": 1e-5, "z": 1.0, "s": "é", "t": true, "n": null});
        assert_eq!(dumps_compact(&v), "{\"x\":1e+16,\"y\":1e-05,\"z\":1.0,\"s\":\"é\",\"t\":true,\"n\":null}");
    }

    #[test]
    fn default_separators_match_python() {
        let v: Value = serde_json::from_str(r#"{"x":[1,2.50,[]],"d":{},"s":"é\"\n","n":null,"o":{"a":true,"b":-0}}"#).unwrap();
        assert_eq!(dumps(&v), "{\"x\": [1, 2.5, []], \"d\": {}, \"s\": \"é\\\"\\n\", \"n\": null, \"o\": {\"a\": true, \"b\": 0}}");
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
        for (text, want) in [("1e400", "inf"), ("-1e400", "-inf")] {
            assert_eq!(py_str(&serde_json::from_str(text).unwrap()), want);
        }
    }
}
