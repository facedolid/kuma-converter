//! Interpolated strings. Split and validate all the literal pieces before
//! parsing any placeholders, so the first reported error matches the parser.

use super::*;
use crate::mask::{is_alnum, is_space};

// Keep the common UTF-8 path as a single String. A surrogate escape starts
// a sequence of literal chunks and raw code points in this piece only.
#[derive(Default)]
struct Piece {
    utf8: String,
    parts: Vec<Value>,
}
impl Piece {
    fn flush(&mut self) {
        if !self.utf8.is_empty() {
            self.parts.push(Value::Str(std::mem::take(&mut self.utf8)));
        }
    }

    fn finish(mut self) -> Value {
        if self.parts.is_empty() {
            return Value::Str(self.utf8);
        }
        self.flush();
        Value::Tuple(self.parts)
    }
}

fn decode_piece(text: &[char], out: &mut Piece, token: &Token) -> Result<(), KumaError> {
    let invalid = || {
        KumaError::new(
            "文字列・文字リテラルのエスケープを確認してください",
            token.clone(),
        )
    };
    let mut chars = text.iter().copied().peekable();
    while let Some(c) = chars.next() {
        if c == '\0' {
            return Err(invalid());
        }
        if c != '\\' {
            out.utf8.push(c);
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
            '0'..='7' => {
                let mut value = escape as u32 - '0' as u32;
                for _ in 0..2 {
                    let Some(next) = chars.next_if(|c| matches!(c, '0'..='7')) else {
                        break;
                    };
                    value = value * 8 + (next as u32 - '0' as u32);
                }
                char::from_u32(value).ok_or_else(invalid)?
            }
            'x' | 'u' | 'U' => {
                let count = match escape {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let mut value = 0;
                for _ in 0..count {
                    value = (value << 4)
                        | chars
                            .next()
                            .and_then(|c| c.to_digit(16))
                            .ok_or_else(invalid)?;
                }
                if (0xd800..=0xdfff).contains(&value) {
                    out.flush();
                    out.parts.push(Value::Int(value as usize));
                    continue;
                }
                char::from_u32(value).ok_or_else(invalid)?
            }
            // A named escape cannot include its braces in this literal
            // piece because the placeholder splitter consumes them first.
            'N' | '\0' => return Err(invalid()),
            // Preserve unknown escapes as Python string literals do.
            other => {
                out.utf8.push('\\');
                other
            }
        };
        out.utf8.push(decoded);
    }
    Ok(())
}

fn closing_brace(raw: &[char], mut i: usize) -> Option<usize> {
    let mut depth = 0;
    let mut quote = None;
    while i < raw.len() - 1 {
        let c = raw[i];
        if c == '\\' {
            i += 2;
            continue;
        }
        if let Some(delimiter) = quote {
            if c == delimiter {
                quote = None;
            }
        } else {
            match c {
                '\'' if is_alnum(raw[i - 1]) && is_alnum(raw[i + 1]) => {}
                '\'' | '"' => quote = Some(c),
                '{' => depth += 1,
                '}' if depth == 0 => return Some(i),
                '}' => depth -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn precision(suffix: &str) -> Option<usize> {
    let digits = suffix.strip_prefix('.')?.strip_suffix('f')?;
    if !(1..=2).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

impl Parser {
    fn placeholder(
        &self,
        token: &Token,
        source: &str,
        offset: usize,
    ) -> Result<(Node, Option<usize>), KumaError> {
        let mut sub = Parser::new(
            source,
            ParseOptions {
                cpp: self.cpp,
                pure_v2: self.pure_v2,
                standard_headers: self.standard_headers.clone(),
                ..Default::default()
            },
        )?;
        sub.depth = self.depth;
        sub.allow_call_spread = self.allow_call_spread;
        sub.allow_array_spread = self.allow_array_spread;
        sub.allow_dict_spread = self.allow_dict_spread;
        for t in &mut sub.tokens {
            t.line = token.line;
            t.column += token.column + offset - 1;
            t.indent = token.indent;
        }
        sub.user_types.clone_from(&self.user_types);
        sub.bare_functions.clone_from(&self.bare_functions);
        let expr = sub.expression(0)?;
        let spec = if sub.text() == ":" {
            let start = sub.current().column - token.column - offset + 1;
            let suffix: String = source.chars().skip(start).collect();
            Some(precision(&suffix).ok_or_else(|| {
                KumaError::new(
                    "書式は現時点では .2f のような固定小数点のみ対応しています",
                    token.clone(),
                )
            })?)
        } else if !sub.at_end() {
            let message = if matches!(sub.text(), "!" | "=") {
                "ここでは !r / !s / !a・デバッグ用の = は未対応です"
            } else {
                "式の続きが解釈できません"
            };
            return Err(KumaError::new(message, token.clone()));
        } else {
            None
        };
        Ok((expr, spec))
    }

    pub(super) fn parse_interpolation(&self, token: Token) -> Result<Node, KumaError> {
        let raw: Vec<_> = token.text.chars().collect();
        if raw.len() < 2 || !matches!(raw[0], '"' | '\'') || raw.last() != raw.first() {
            return Err(KumaError::new("文字列リテラルが必要です", token));
        }
        let unbalanced = || KumaError::new("文字列内の { } が対応していません", token.clone());
        let mut texts = Vec::new();
        let mut fields = Vec::new();
        let mut literal = Piece::default();
        let mut start = 1;
        let mut i = 1;
        while i < raw.len() - 1 {
            let c = raw[i];
            if c == '\\' {
                i += 2;
                continue;
            }
            if !matches!(c, '{' | '}') {
                i += 1;
                continue;
            }
            if raw[i + 1] == c {
                decode_piece(&raw[start..i], &mut literal, &token)?;
                literal.utf8.push(c);
                i += 2;
            } else if c == '}' {
                return Err(unbalanced());
            } else {
                decode_piece(&raw[start..i], &mut literal, &token)?;
                texts.push(std::mem::take(&mut literal).finish());
                let close = closing_brace(&raw, i + 1).ok_or_else(unbalanced)?;
                let mut first = i + 1;
                while first < close && is_space(raw[first]) {
                    first += 1;
                }
                if first == close {
                    return Err(KumaError::new(
                        "文字列内の {} は式を指定してください",
                        token,
                    ));
                }
                fields.push(first..close);
                i = close + 1;
            }
            start = i;
        }
        decode_piece(&raw[start..raw.len() - 1], &mut literal, &token)?;
        texts.push(literal.finish());

        let mut expressions = Vec::with_capacity(fields.len());
        let mut specs = Vec::with_capacity(fields.len());
        for field in fields {
            let offset = field.start;
            let source: String = raw[field].iter().collect();
            let (expr, spec) = self
                .placeholder(&token, source.trim_end_matches(is_space), offset)
                .map_err(|error| match error.code {
                    "KUMA_ARRAY_SPREAD" | "KUMA_DICT_SPREAD" | "KUMA_CALL_SPREAD"
                    | "KUMA_V2_CPP" | "KUMA_SYNTAX_LIMIT" => error,
                    _ => KumaError::new(format!("文字列内の式: {}", error.message), token.clone())
                        .with_hint("プレースホルダ内は単一のKuma式にしてください。"),
                })?;
            expressions.push(expr);
            specs.push(spec);
        }
        Ok(Node::new("interpolated", token)
            .with_children(expressions)
            .with("texts", texts)
            .with("specs", specs))
    }
}
