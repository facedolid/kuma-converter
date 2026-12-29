//! Decode ordinary literal tokens and emit checked interpolation segments.
use crate::{
    Diagnostic, Type,
    check::Effects,
    value::{Value, quote, unsupported},
};
use kuma_syntax::Value as Segment;
use std::fmt::Write;

fn invalid() -> Diagnostic {
    Diagnostic::new("文字列・文字リテラルのエスケープを確認してください")
}

fn hex_escape(chars: &mut impl Iterator<Item = char>, width: usize) -> Result<u32, Diagnostic> {
    let mut n = 0;
    for _ in 0..width {
        let digit = chars
            .next()
            .and_then(|c| c.to_digit(16))
            .ok_or_else(invalid)?;
        n = n * 16 + digit;
    }
    Ok(n)
}

fn encoding_error(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_INTERNAL")
}

// Python decodes the entire literal before attempting UTF-8 conversion.
// Save the first unencodable run while validating all later escapes.
// Never normalize adjacent escaped surrogates into a Unicode scalar.
struct Surrogates {
    first: u32,
    start: usize,
    bytes_before: usize,
    count: usize,
}
impl Surrogates {
    fn error(self) -> Diagnostic {
        let detail = if self.count == 1 {
            format!(
                "character '\\u{:04x}' in position {}",
                self.first, self.start
            )
        } else {
            format!(
                "characters in position {}-{}",
                self.start,
                self.start + self.count - 1
            )
        };
        encoding_error(format!(
            "'utf-8' codec can't encode {detail}: surrogates not allowed"
        ))
    }
}

/// Decode the source spelling, including both quotes, before checking char's
/// one-byte rule and emitting an owning string with its exact UTF-8 length.
pub fn quoted(raw: &str, character: bool) -> Result<Value, Diagnostic> {
    Value::text_literal(&decode(raw)?, character)
}

pub(crate) fn decode(raw: &str) -> Result<String, Diagnostic> {
    let mut token = raw.chars();
    let Some(delimiter @ ('"' | '\'')) = token.next() else {
        return Err(invalid());
    };
    if token.next_back() != Some(delimiter) || raw.contains('\0') {
        return Err(invalid());
    }
    let mut chars = token.peekable();
    let mut text = String::new();
    let mut run = None;
    while let Some(c) = chars.next() {
        if c == delimiter || matches!(c, '\n' | '\r') {
            return Err(invalid());
        }
        if c != '\\' {
            text.push(c);
            continue;
        }
        let escape = chars.next().ok_or_else(invalid)?;
        let decoded = match escape {
            '\\' | '\'' | '"' => escape,
            'a' => '\x07',
            'b' => '\x08',
            'f' => '\x0c',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'v' => '\x0b',
            '\n' => continue,
            '\r' => {
                chars.next_if_eq(&'\n');
                continue;
            }
            '0'..='7' => {
                let mut n = escape as u32 - '0' as u32;
                for _ in 0..2 {
                    let Some(digit) = chars.next_if(|c| matches!(c, '0'..='7')) else {
                        break;
                    };
                    n = n * 8 + (digit as u32 - '0' as u32);
                }
                char::from_u32(n).ok_or_else(invalid)?
            }
            'x' | 'u' | 'U' => {
                let width = match escape {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let n = hex_escape(&mut chars, width)?;
                if (0xd800..=0xdfff).contains(&n) {
                    let first = run.get_or_insert_with(|| Surrogates {
                        first: n,
                        start: text.chars().count(),
                        bytes_before: text.len(),
                        count: 0,
                    });
                    if first.bytes_before == text.len() {
                        first.count += 1;
                    }
                    continue;
                }
                char::from_u32(n).ok_or_else(invalid)?
            }
            'N' => {
                if chars.next() != Some('{')
                    || chars.peek() == Some(&'}')
                    || !chars.any(|c| c == '}')
                {
                    return Err(invalid());
                }
                return Err(unsupported("Unicode name escape (\\N{...})"));
            }
            _ => {
                // Python preserves unknown escapes, including the backslash.
                text.push('\\');
                escape
            }
        };
        text.push(decoded);
    }
    if let Some(run) = run {
        return Err(run.error());
    }
    Ok(text)
}

// Compatibility with syntax 8413fdbe271, whose parser produces Str only.
// From f41fc7b59 the inherent method takes precedence over this trait, so
// Tuple segments retain their original code points until UTF-8 emission.
#[allow(dead_code)]
trait LegacyInterpolationText {
    fn interpolation_text(&self) -> Result<&str, &'static str>;
}
impl LegacyInterpolationText for Segment {
    fn interpolation_text(&self) -> Result<&str, &'static str> {
        self.as_str().ok_or("invalid interpolated text segment")
    }
}

#[derive(Debug)]
pub struct Interpolation<'a> {
    pub(crate) texts: &'a [Segment],
    pub(crate) specs: &'a [Segment],
}

fn check_output(value: &Value) -> Result<(), Diagnostic> {
    fn contains(ty: &Type, name: &str) -> bool {
        ty.name == name || ty.args.iter().any(|arg| contains(arg, name))
    }
    value.ty.owned(false)?;
    if contains(&value.ty, "windows_view") || contains(&value.ty, "window_row") {
        return Err(Diagnostic::new(
            "windows の結果は直接出力できません。for や添字で要素を取り出してください",
        ));
    }
    if contains(&value.ty, "subsets_view") {
        return Err(
            Diagnostic::new("部分集合は for で1つずつ取り出して出力してください")
                .with_code("KUMA_API"),
        );
    }
    if matches!(
        value.ty.name.as_str(),
        "combination_indices_view" | "combinations_view"
    ) {
        return Err(
            Diagnostic::new("組合せは for で1行ずつ取り出して出力してください")
                .with_code("KUMA_API"),
        );
    }
    Ok(())
}

impl Interpolation<'_> {
    pub(crate) fn emit(
        &self,
        values: &[Value],
        effects: &mut Effects,
    ) -> Result<Value, Diagnostic> {
        if self.texts.len() != values.len() + 1 || self.specs.len() != values.len() {
            return Err(unsupported("interpolation arity"));
        }
        // Encoding may fail. The compiler validates every embedded expression
        // first, even one appearing after the offending text.
        for value in values {
            check_output(value)?;
        }
        let mut out = String::from("([&]() { std::ostringstream kuma_gen_out; ");
        for (i, segment) in self.texts.iter().enumerate() {
            let text = segment.interpolation_text().map_err(|error| {
                let message = error.to_string();
                if message.starts_with("'utf-8' codec can't encode ") {
                    encoding_error(message)
                } else {
                    unsupported(&message)
                }
            })?;
            if !text.is_empty() {
                write!(
                    out,
                    "kuma_gen_out << std::string({}, {}); ",
                    quote(text),
                    text.len()
                )
                .unwrap();
            }
            if let Some(value) = values.get(i) {
                match self.specs[i] {
                    Segment::Null => stream_item(&mut out, "kuma_gen_out", value, effects),
                    Segment::Int(_)
                        if !value.ty.is_numeric()
                            && !matches!(value.ty.name.as_str(), "char" | "bool") =>
                    {
                        return Err(Diagnostic::new("固定小数点の書式には数値を指定してください"));
                    }
                    Segment::Int(precision) => write!(
                        out,
                        "kuma_gen_out << std::fixed << std::setprecision({precision}) \
                         << static_cast<long double>({}) << std::defaultfloat << std::setprecision(6); ",
                        value.code
                    )
                    .unwrap(),
                    _ => return Err(unsupported("interpolation format")),
                }
            }
        }
        out.push_str("return kuma_gen_out.str(); }())");
        Ok(Value::new(out, Type::named("string")))
    }
}

// String interpolation and write both insert one value at a time. In
// particular, wide integers and containers have no native ostream overload.
fn stream_item(out: &mut String, target: &str, value: &Value, effects: &mut Effects) {
    if !matches!(
        value.ty.name.as_str(),
        "i32" | "i64" | "u32" | "u64" | "f64" | "ld" | "bool" | "char" | "string"
    ) {
        let mut stream = std::collections::BTreeSet::from(["stream:write".into()]);
        if crate::output::stream_type(&value.ty, &mut stream) {
            effects.print_kinds.extend(stream);
            write!(
                out,
                "kuma_gen_stream::ac_detail::output::write_item({target}, ({})); ",
                value.code
            )
            .unwrap();
            return;
        }
        effects.full_io = true;
    }
    write!(out, "{target} << ({}); ", value.code).unwrap();
}

pub(crate) fn write_stream(values: &[Value], effects: &mut Effects) -> Result<String, Diagnostic> {
    for value in values {
        check_output(value)?;
    }
    let mut out = String::from("{ ");
    for value in values {
        stream_item(&mut out, "std::cout", value, effects);
    }
    out.push('}');
    Ok(out)
}
