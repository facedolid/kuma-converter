//! Conservative formatting for pure Kuma and recognized mixed main blocks.

mod editor;
mod mixed;
pub use editor::{format_editor, FormatEdit};

use crate::{source_mode, KumaError, Mode, Node, ParseOptions, Parser, Token, Value};

const KEEP_HINT: &str = "元ソースは変更していません。--indent keep を使ってください。";

fn error(message: impl Into<String>, token: Option<Token>) -> KumaError {
    KumaError {
        code: "KUMA_FORMAT",
        message: message.into(),
        token,
        hint: None,
    }
}

// Node.token is provenance. Tokens stored in values are part of the syntax,
// but their coordinates may change. Keep every other field for equality.
fn clear_node_locations(node: &mut Node) {
    node.token = Token::new("", "", 0, 0, 0);
    clear_locations(&mut node.value);
    for child in &mut node.children {
        clear_node_locations(child);
    }
    for item in node.extra.values_mut() {
        clear_locations(item);
    }
}

fn clear_locations(value: &mut Value) {
    match value {
        Value::Token(t) => {
            t.line = 0;
            t.column = 0;
            t.indent = 0;
        }
        Value::Node(n) => clear_node_locations(n),
        Value::List(v) | Value::Tuple(v) => v.iter_mut().for_each(clear_locations),
        Value::Map(v) => v.values_mut().for_each(clear_locations),
        Value::Indices(v) => v.values_mut().for_each(clear_locations),
        Value::Null | Value::Bool(_) | Value::Int(_) | Value::Str(_) | Value::Cpp23(_) => {}
    }
}

fn inspect(
    source: &str,
    options: ParseOptions,
) -> Result<(Parser, Vec<Node>, Vec<Token>), KumaError> {
    let mut parser = Parser::new(source, options)?;
    // Snapshot before the parser can split a nested template's closing ">>".
    let tokens = parser.tokens().to_vec();
    let mut tree = parser.program()?;
    for node in &mut tree {
        clear_node_locations(node);
    }
    Ok((parser, tree, tokens))
}

fn code_tokens(tokens: &[Token]) -> impl Iterator<Item = &Token> {
    tokens
        .iter()
        .filter(|t| !matches!(t.kind.as_str(), "NEWLINE" | "EOF"))
}

struct Span {
    start: usize,
    end: usize,
    kind: &'static str,
}

// Comments can only occur in the gaps between lexical tokens. This leaves
// apostrophes in numbers and slashes in literals unambiguous.
fn scan_gap(
    source: &[char],
    mut start: usize,
    end: usize,
    spans: &mut Vec<Span>,
) -> Result<(), KumaError> {
    while start < end {
        let gap = &source[start..end];
        let (stop, kind) = match gap {
            [' ' | '\t' | '\n', ..] => {
                start += 1;
                continue;
            }
            ['/', '/', ..] => (
                gap.iter()
                    .position(|&c| c == '\n')
                    .map_or(end, |n| start + n),
                "line_comment",
            ),
            ['/', '*', rest @ ..] => {
                let pos = rest
                    .windows(2)
                    .position(|w| w == ['*', '/'])
                    .ok_or_else(|| {
                        error("コメント範囲を確認できないため整形を中止しました", None)
                    })?;
                (start + 4 + pos, "block_comment")
            }
            _ => {
                return Err(error(
                    "字句と元ソースの対応を確認できないため整形を中止しました",
                    None,
                ))
            }
        };
        spans.push(Span {
            start,
            end: stop,
            kind,
        });
        start = stop;
    }
    Ok(())
}

fn protected_spans(source: &[char], tokens: &[Token]) -> Result<Vec<Span>, KumaError> {
    let mut offsets = vec![0];
    offsets.extend(
        source
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c == '\n').then_some(i + 1)),
    );
    let mut spans = Vec::new();
    let mut cursor = 0;
    for token in code_tokens(tokens) {
        let bad_position = || {
            error(
                "字句の位置を確認できないため整形を中止しました",
                Some(token.clone()),
            )
        };
        let start = offsets
            .get(token.line.wrapping_sub(1))
            .ok_or_else(bad_position)?
            + token.column
            - 1;
        let end = start + token.text.chars().count();
        if start < cursor
            || !source
                .get(start..end)
                .is_some_and(|s| s.iter().copied().eq(token.text.chars()))
        {
            return Err(bad_position());
        }
        scan_gap(source, cursor, start, &mut spans)?;
        let kind = match token.kind.as_str() {
            "STRING" => Some("STRING"),
            "CHAR" => Some("CHAR"),
            _ => None,
        };
        if let Some(kind) = kind {
            spans.push(Span { start, end, kind });
        }
        cursor = end;
    }
    scan_gap(source, cursor, source.len(), &mut spans)?;
    Ok(spans)
}

fn protected(spans: &[Span], start: usize, end: usize) -> bool {
    let next = spans.partition_point(|span| span.end <= start);
    start < end && spans.get(next).is_some_and(|span| span.start < end)
}

#[derive(Clone, Copy)]
enum Indentation {
    Tabs,
    Spaces(usize),
}

fn indentation(parser: &Parser) -> Result<Option<Indentation>, KumaError> {
    match parser.indent_style {
        Some("tabs") => return Ok(Some(Indentation::Tabs)),
        None => return Ok(None),
        _ => {}
    }
    if let Some(width) = parser.indent_width {
        return Ok(Some(Indentation::Spaces(width)));
    }
    let Some(width) = parser
        .space_indents
        .iter()
        .map(|t| t.indent)
        .filter(|&n| n > 0)
        .min()
    else {
        return Ok(None);
    };
    for token in &parser.space_indents {
        if token.indent % width != 0 {
            return Err(error(
                "波括弧ブロックの字下げ幅を一意に決められません",
                Some(token.clone()),
            )
            .with_hint("--indent keep を使うか、元の字下げ幅を揃えてください。"));
        }
    }
    Ok(Some(Indentation::Spaces(width)))
}

fn convert_prefix(
    prefix: &[char],
    style: Indentation,
    unit: &str,
    line: usize,
) -> Result<String, KumaError> {
    let invalid = || {
        Some(Token::new(
            "INDENT",
            prefix.iter().collect::<String>(),
            line,
            1,
            0,
        ))
    };
    let (levels, aligned) = match style {
        Indentation::Spaces(width) => {
            if prefix.contains(&'\t') {
                return Err(
                    error("継続行のタブを安全に変換できません", invalid()).with_hint(
                        "--indent keep を使うか、継続行の字下げをスペースで揃えてください。",
                    ),
                );
            }
            (prefix.len() / width, prefix.len() % width)
        }
        Indentation::Tabs => {
            let levels = prefix.iter().take_while(|&&c| c == '\t').count();
            if prefix[levels..].contains(&'\t') {
                return Err(error("スペースの後のタブは安全に変換できません", invalid())
                    .with_hint(
                        "--indent keep を使うか、タブの後に整列用スペースを置いてください。",
                    ));
            }
            (levels, prefix.len() - levels)
        }
    };
    Ok(unit.repeat(levels) + &" ".repeat(aligned))
}

fn rewrite(
    original: &[char],
    spans: &[Span],
    style: Option<Indentation>,
    unit: &str,
) -> Result<String, KumaError> {
    let mut candidate = String::new();
    let mut offset = 0;
    for (i, line) in original.split(|&c| c == '\n').enumerate() {
        if i > 0 {
            candidate.push('\n');
        }
        let mut stop = line.len();
        while stop > 0
            && matches!(line[stop - 1], ' ' | '\t')
            && !protected(spans, offset + stop - 1, offset + stop)
        {
            stop -= 1;
        }
        let prefix = line[..stop]
            .iter()
            .take_while(|&&c| matches!(c, ' ' | '\t'))
            .count();
        let mut start = 0;
        if let Some(style) = style {
            if prefix > 0 && !protected(spans, offset, offset + prefix) {
                candidate.push_str(&convert_prefix(&line[..prefix], style, unit, i + 1)?);
                start = prefix;
            }
        }
        candidate.extend(&line[start..stop]);
        offset += line.len() + 1;
    }
    if !candidate.ends_with('\n') {
        candidate.push('\n');
    }
    Ok(candidate)
}

fn spellings(tokens: &[Token]) -> impl Iterator<Item = (&str, &str)> {
    code_tokens(tokens).map(|t| (t.kind.as_str(), t.text.as_str()))
}

fn contents<'a>(
    chars: &'a [char],
    spans: &'a [Span],
) -> impl Iterator<Item = (&'static str, &'a [char])> {
    spans.iter().map(|s| (s.kind, &chars[s.start..s.end]))
}

fn indent_unit(indent: &str) -> Result<&'static str, KumaError> {
    match indent {
        "keep" => Ok(""),
        "2" => Ok("  "),
        "4" => Ok("    "),
        "tab" => Ok("\t"),
        _ => Err(error("--indent は keep、2、4、tab のいずれかです", None)),
    }
}

/// Auto mode for editor clients. A source marker takes precedence over
/// the caller's native estimate, even when the file has a C++ main.
pub fn format_source(source: &str, indent: &str, native: bool) -> Result<String, KumaError> {
    format_with_mode(source, indent, Mode::Auto, native)
}

/// An explicit CLI/API override takes precedence over a first-line marker.
/// Only unmarked auto mode uses the caller's C++ probe result. Native text
/// remains opaque. Mixed edits require token and syntax-tree equivalence.
pub fn format_with_mode(
    source: &str,
    indent: &str,
    mode: Mode,
    native_probe: bool,
) -> Result<String, KumaError> {
    let unit = indent_unit(indent)?;
    let native = match source_mode(source, mode) {
        Mode::Mixed => false,
        Mode::Cpp => true,
        Mode::Auto => native_probe,
    };
    if native {
        if !unit.is_empty() {
            return Err(error(
                "C++混在コードの字下げ変換は未対応です。元ソースは変更しません",
                None,
            ));
        }
        return Ok(source.to_owned());
    }
    if crate::uses_cpp(source, false, false)? {
        return mixed::format_main(source, unit);
    }
    pure(source, unit, ParseOptions::default())
}

/// Normalize line endings, trim unprotected trailing spaces, and optionally
/// convert structural indentation. Accepts "keep", "2", "4", or "tab".
pub fn format_pure(source: &str, indent: &str) -> Result<String, KumaError> {
    pure(source, indent_unit(indent)?, ParseOptions::default())
}

/// Use the same grammar for both syntax-equivalence checks in v2 buffers.
pub fn format_pure_v2(source: &str, indent: &str) -> Result<String, KumaError> {
    let unit = indent_unit(indent)?;
    // An implicit C++ statement owns its original token gaps, comments and
    // literals. Like an explicit island, preserve that buffer byte-for-byte.
    if crate::cpp23::present(source) {
        return Ok(source.to_owned());
    }
    pure(source, unit, ParseOptions::v2())
}

fn pure(source: &str, unit: &str, options: ParseOptions) -> Result<String, KumaError> {
    let original = source.replace("\r\n", "\n").replace('\r', "\n");
    let (parser, tree, tokens) = inspect(&original, options.clone())?;
    let chars: Vec<_> = original.chars().collect();
    let spans = protected_spans(&chars, &tokens)?;
    let style = if unit.is_empty() {
        None
    } else {
        indentation(&parser)?
    };
    drop(parser);
    let candidate = rewrite(&chars, &spans, style, unit)?;
    let (_, checked_tree, checked_tokens) = inspect(&candidate, options).map_err(|failure| {
        let location = failure
            .token
            .and_then(|t| code_tokens(&tokens).find(|u| u.line == t.line).cloned());
        error(
            format!(
                "整形候補が構文を保てないため中止しました: {}",
                failure.message
            ),
            location,
        )
        .with_hint(KEEP_HINT)
    })?;
    if !spellings(&tokens).eq(spellings(&checked_tokens)) || tree != checked_tree {
        return Err(error("整形によって構文が変わるため中止しました", None).with_hint(KEEP_HINT));
    }
    let checked: Vec<_> = candidate.chars().collect();
    let checked_spans = protected_spans(&checked, &checked_tokens)?;
    if !contents(&chars, &spans).eq(contents(&checked, &checked_spans)) {
        return Err(error(
            "コメントまたは文字列の内容が変わるため整形を中止しました",
            None,
        ));
    }
    Ok(candidate)
}
