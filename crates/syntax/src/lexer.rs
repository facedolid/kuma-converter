//! Tokenize Kuma, keeping physical newlines and one-based source locations.

use crate::mask::{is_alnum, number_len, raw_literal, RawLiteral};
use crate::{KumaError, Token};

const OPERATORS: &[&str] = &[
    "<<=", ">>=", "..=", ":=", "=>", "==", "!=", "<=", ">=", "**=", "**", "&&", "||", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--", "..", "::", "->",
];

fn operator<'a>(text: &'a str, cpp: bool, tokens: &[Token]) -> Option<&'a str> {
    if text.starts_with("...")
        && (!cpp
            || tokens
                .iter()
                .rev()
                .find(|t| t.kind != "NEWLINE")
                .is_some_and(|t| {
                    t.kind == "IDENT" || matches!(t.text.as_str(), ")" | "]" | "}" | ">" | ">>")
                }))
    {
        // In mixed mode the parser looks for prefix ".." followed by ".".
        // Postfix parameter packs must remain a single C++ token.
        return Some("...");
    }
    if let Some(op) = OPERATORS.iter().find(|&&op| text.starts_with(op)) {
        return Some(op);
    }
    "+-*/%<>=!~&|^?:.,;()[]{}"
        .as_bytes()
        .contains(&text.as_bytes()[0])
        .then(|| &text[..1])
}

fn directive_len(text: &str) -> usize {
    let mut start = 0;
    while let Some(pos) = text[start..].find('\n') {
        let end = start + pos;
        if !text[start..end]
            .trim_end_matches([' ', '\t'])
            .ends_with('\\')
        {
            return end;
        }
        start = end + 1;
    }
    text.len()
}

fn quoted_len(text: &str) -> Result<usize, (usize, &'static str)> {
    let bytes = text.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' => return Err((i, r"文字列・文字リテラルの改行には \n を使ってください")),
            b'\\' if matches!(bytes.get(i + 1), Some(b'\n') | None) => break,
            b'\\' => i += 2,
            quote if quote == bytes[0] => return Ok(i + 1),
            _ => i += 1,
        }
    }
    Err((i, "文字列・文字リテラルが閉じられていません"))
}

fn invalid_message(c: char) -> String {
    if c == '#' {
        return "プリプロセッサ指令や # コメントは M1 では未対応です。コメントには // を使ってください".into();
    }
    if is_alnum(c) && !c.is_numeric() {
        return "識別子は ASCII 英数字と _ を使ってください".into();
    }
    format!("未対応の文字です: {}", character_repr(c))
}

pub(crate) fn character_repr(c: char) -> String {
    match c {
        '\t' => return "'\\t'".into(),
        '\n' => return "'\\n'".into(),
        '\r' => return "'\\r'".into(),
        '\'' => return "\"'\"".into(),
        '"' => return "'\"'".into(),
        '\\' => return "'\\\\'".into(),
        _ => {}
    }
    // Non-initial combining marks remain printable. Python uses fixed-width
    // escapes for controls and characters unassigned in the reference version.
    let value = c as u32;
    if !crate::mask::is_unassigned(c) && format!("x{c}").escape_debug().count() == 2 {
        format!("'{c}'")
    } else if value < 256 {
        format!("'\\x{value:02x}'")
    } else if value < 0x10000 {
        format!("'\\u{value:04x}'")
    } else {
        format!("'\\U{value:08x}'")
    }
}

/// Return all tokens including NEWLINE and EOF. Tabs count as one character
/// here. The parser checks structural indentation separately from alignment.
pub fn lex(source: &str, cpp: bool) -> Result<Vec<Token>, KumaError> {
    tokenize(source, cpp, Identifiers::Ascii, |_, _| {})
}

/// Explicit native C++ text. The C++ compiler checks XID and NFC. The
/// ordinary Kuma lexer and the Mobile subset still require ASCII names.
pub fn lex_native(source: &str) -> Result<Vec<Token>, KumaError> {
    tokenize(source, true, Identifiers::Native, |_, _| {})
}

/// Keep half-open byte ranges in the unmodified source. Token spellings use
/// normalized newlines. Walking CRLF pairs in order avoids rescanning a long
/// source line for each token when converting to core::Span.
pub fn lex_spanned(
    source: &str,
    cpp: bool,
) -> Result<Vec<(Token, std::ops::Range<usize>)>, KumaError> {
    let (tokens, spans) = lex_ranges(source, cpp, false)?;
    Ok(tokens.into_iter().zip(spans).collect())
}

pub(crate) fn lex_ranges(
    source: &str,
    cpp: bool,
    native: bool,
) -> Result<(Vec<Token>, Vec<std::ops::Range<usize>>), KumaError> {
    let identifiers = if native {
        Identifiers::Native
    } else {
        Identifiers::Ascii
    };
    ranges(source, cpp, identifiers)
}

// The standalone C++ archive validates the spelling after phase 2, but
// slices the unmodified physical source when inlining an ACL header.
// Kuma's line-oriented parser and its ordinary token API stay unchanged.
pub(crate) fn archive_ranges(
    source: &str,
) -> Result<(Vec<Token>, Vec<std::ops::Range<usize>>), KumaError> {
    ranges(source, true, Identifiers::Archive)
}

#[derive(Clone, Copy, PartialEq)]
enum Identifiers {
    Ascii,
    Native,
    Archive,
}

fn ranges(
    source: &str,
    cpp: bool,
    identifiers: Identifiers,
) -> Result<(Vec<Token>, Vec<std::ops::Range<usize>>), KumaError> {
    let mut crlf = source.match_indices("\r\n").peekable();
    let mut extra = 0;
    let mut original = |offset: usize| {
        while crlf
            .peek()
            .is_some_and(|&(start, _)| start < offset + extra)
        {
            extra += 1;
            crlf.next();
        }
        offset + extra
    };
    let mut spans = Vec::new();
    let tokens = tokenize(source, cpp, identifiers, |start, end| {
        spans.push(original(start)..original(end))
    })?;
    debug_assert_eq!(tokens.len(), spans.len());
    Ok((tokens, spans))
}

fn tokenize(
    source: &str,
    cpp: bool,
    identifiers: Identifiers,
    mut span: impl FnMut(usize, usize),
) -> Result<Vec<Token>, KumaError> {
    let native = identifiers != Identifiers::Ascii;
    let normalized;
    let mut rest = if source.contains('\r') {
        normalized = source.replace("\r\n", "\n").replace('\r', "\n");
        normalized.as_str()
    } else {
        source
    };
    let size = rest.len();
    let mut tokens = Vec::new();
    let (mut line, mut column, mut indent) = (1, 1, 0);
    let mut line_start = true;
    let mut block = None;

    while !rest.is_empty() {
        if line_start {
            let code = rest.trim_start_matches([' ', '\t']);
            indent = rest.len() - code.len();
            column += indent;
            line_start = false;
            rest = code;
            if rest.is_empty() {
                break;
            }
        }
        let token = |kind: &str, text: &str| Token::new(kind, text, line, column, indent);
        let first = rest.as_bytes()[0];
        if first == b'\n' {
            span(size - rest.len(), size - rest.len() + 1);
            tokens.push(token("NEWLINE", "\n"));
            rest = &rest[1..];
            line += 1;
            column = 1;
            indent = 0;
            line_start = true;
            continue;
        }
        if block.is_some() {
            let bytes = rest.as_bytes();
            let mut end = 0;
            while end < bytes.len() && bytes[end] != b'\n' {
                if bytes[end..].starts_with(b"*/") {
                    block = None;
                    end += 2;
                    break;
                }
                end += 1;
            }
            column += rest[..end].chars().count();
            rest = &rest[end..];
            continue;
        }
        if matches!(first, b' ' | b'\t') {
            let code = rest.trim_start_matches([' ', '\t']);
            column += rest.len() - code.len();
            rest = code;
            continue;
        }
        if rest.starts_with("//") {
            let end = rest.find('\n').unwrap_or(rest.len());
            if cpp && rest[..end].trim_end_matches([' ', '\t']).ends_with('\\') {
                return Err(KumaError::new(
                    "行末バックスラッシュを持つC++コメントは未対応です",
                    token("COMMENT", "//"),
                )
                .with_code("KUMA_CPP"));
            }
            column += rest[..end].chars().count();
            rest = &rest[end..];
            continue;
        }
        if rest.starts_with("/*") {
            block = Some(token("COMMENT", "/*"));
            rest = &rest[2..];
            column += 2;
            continue;
        }

        // Consume C++ islands before looking for ordinary quoted strings.
        let (kind, len) = if cpp && first == b'#' && column == indent + 1 {
            ("CPP_DIRECTIVE", directive_len(rest))
        } else if cpp && rest.starts_with("\\\n") {
            return Err(
                KumaError::new("指令以外のC++行継続は未対応です", token("INVALID", "\\"))
                    .with_code("KUMA_CPP"),
            );
        } else if let Some(raw) = cpp.then(|| raw_literal(rest, false)).flatten() {
            match raw {
                RawLiteral::Closed(len) => ("CPP_LITERAL", len),
                RawLiteral::Unclosed => {
                    return Err(KumaError::new(
                        "C++ raw string が閉じられていません",
                        token("CPP_LITERAL", "R"),
                    ))
                }
            }
        } else if matches!(first, b'"' | b'\'') {
            let len = quoted_len(rest)
                .map_err(|(end, message)| KumaError::new(message, token("STRING", &rest[..end])))?;
            (if first == b'"' { "STRING" } else { "CHAR" }, len)
        } else if first.is_ascii_alphabetic()
            || first == b'_'
            || native && !first.is_ascii() && rest.starts_with(char::is_alphabetic)
        {
            let len = if native {
                rest.find(|c: char| c != '_' && !c.is_alphanumeric())
                    .unwrap_or(rest.len())
            } else {
                rest.bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    .count()
            };
            ("IDENT", len)
        } else {
            let number = number_len(rest);
            if number != 0 {
                ("NUMBER", number)
            } else if let Some(op) = operator(rest, cpp, &tokens) {
                (op, op.len())
            } else {
                let c = rest.chars().next().unwrap();
                return Err(KumaError::new(
                    invalid_message(c),
                    token("INVALID", &rest[..c.len_utf8()]),
                ));
            }
        };

        let mut len = len;
        if identifiers == Identifiers::Archive && kind == "IDENT" {
            // Only splice inside an identifier. Do not cross an operator,
            // start a literal or change how directives/comments are lexed.
            while let Some(tail) = rest[len..].strip_prefix('\\') {
                let Some(next) = tail.trim_start_matches([' ', '\t']).strip_prefix('\n') else {
                    break;
                };
                let part = next
                    .find(|c: char| c != '_' && !c.is_alphanumeric())
                    .unwrap_or(next.len());
                if part == 0 || next[part..].starts_with(['"', '\'']) {
                    break;
                }
                len = rest.len() - next.len() + part;
            }
        }
        let text = &rest[..len];
        span(size - rest.len(), size - rest.len() + len);
        let spliced = kind == "IDENT" && text.contains('\n');
        if spliced {
            tokens.push(token(kind, &crate::logical_cpp_directive(text)));
        } else {
            tokens.push(token(kind, text));
        }
        if spliced || matches!(kind, "CPP_LITERAL" | "CPP_DIRECTIVE") {
            for c in text.chars() {
                if c == '\n' {
                    line += 1;
                    column = 1;
                } else {
                    column += 1;
                }
            }
        } else if matches!(kind, "STRING" | "CHAR") || !text.is_ascii() {
            column += text.chars().count();
        } else {
            column += len;
        }
        rest = &rest[len..];
    }

    if let Some(start) = block {
        return Err(KumaError::new(
            "ブロックコメントが閉じられていません",
            start,
        ));
    }
    span(size, size);
    tokens.push(Token::new("EOF", "", line, column, 0));
    Ok(tokens)
}
