//! Restricted mixed formatter. Preserve the source unless its AST can be
//! verified, including across plausible tab stops for explicit tab repair.

use super::{clear_node_locations, code_tokens, convert_prefix, error, indentation, spellings};
use crate::{cpp_include_operand, lex, KumaError, Node, Parser, Token};
use std::collections::BTreeSet;

const SPACE: [char; 2] = [' ', '\t'];

fn header(line: &str) -> bool {
    let text = line.strip_suffix('\n').unwrap_or(line).trim_matches(SPACE);
    let Some(rest) = text.strip_prefix("int").and_then(|s| s.strip_prefix(SPACE)) else {
        return false;
    };
    rest.trim_start_matches(SPACE)
        .strip_prefix("main()")
        .is_some_and(|s| s.trim_start_matches(SPACE) == "{")
}

pub(super) fn format_main(source: &str, unit: &str) -> Result<String, KumaError> {
    let lines: Vec<_> = source.split_inclusive('\n').collect();
    let mut headers = lines
        .iter()
        .enumerate()
        .filter_map(|(i, line)| header(line).then_some(i));
    let start = headers.next().filter(|_| headers.next().is_none());
    let Some(start) = start else {
        if !unit.is_empty() {
            return Err(error(
                "このC++混在コードの字下げ変換は未対応です。元ソースは変更しません",
                None,
            ));
        }
        return Ok(source.to_owned());
    };
    Ok(checked_main(source, &lines, start, unit).unwrap_or_else(|| source.to_owned()))
}

// Parse the actual file, retaining C++ spellings, original header and
// preprocessing state. Only location metadata is omitted from the comparison.
fn parse_main(source: &str) -> Result<(Parser, Vec<Node>), KumaError> {
    let mut parser = Parser::new_mixed(source, BTreeSet::new())?;
    let mut tree = parser.program()?;
    for node in &mut tree {
        clear_node_locations(node);
    }
    Ok((parser, tree))
}

// Token columns count scalars; convert those boundaries to UTF-8 offsets once.
fn space_declarations(text: &str, tokens: &[&Token]) -> Option<String> {
    if !tokens.iter().any(|t| t.text == ":=") {
        return Some(text.to_owned());
    }
    let bytes: Vec<_> = text.char_indices().map(|(i, _)| i).collect();
    let mut output = String::new();
    let mut cursor = 0;
    for token in tokens.iter().filter(|t| t.text == ":=") {
        let start = *bytes.get(token.column - 1)?;
        output.push_str(text.get(cursor..start)?.trim_end_matches(SPACE));
        output.push_str(" := ");
        let right = text
            .get(start..)?
            .strip_prefix(":=")?
            .trim_start_matches(SPACE);
        cursor = text.len() - right.len();
    }
    output.push_str(&text[cursor..]);
    Some(output)
}

fn checked_main(source: &str, lines: &[&str], start: usize, unit: &str) -> Option<String> {
    if ["\\", "/*", "R\"", "\r", "\u{feff}"]
        .iter()
        .any(|marker| source.contains(marker))
    {
        return None;
    }
    let end = lines
        .iter()
        .rposition(|line| !line.trim_matches(crate::mask::is_space).is_empty())?;
    if end <= start || lines[end].trim_matches(crate::mask::is_space) != "}" {
        return None;
    }
    for line in &lines[..start] {
        let line = line.trim_matches(crate::mask::is_space);
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let literal = cpp_include_operand(line)?;
        if literal.is_empty() || literal[1..literal.len() - 1].contains(['>', '"']) {
            return None;
        }
    }
    // Snapshot tokens before parsing can split template closings. A
    // preserved native body stays byte-identical in the AST fingerprint.
    let original = lex(source, true).ok()?;
    match parse_main(source) {
        Ok(parsed) => render_main(&original, lines, start, end, unit, parsed),
        Err(e) if e.code == "KUMA_LAYOUT" && unit == "\t" => {
            repair_layout(&original, lines, start, end)
        }
        Err(_) => None,
    }
}

// Expand just the leading whitespace, advancing a tab to the next stop.
// A prefix such as "\t  \t" therefore occupies eight columns at width four.
fn visual_width(prefix: &str, tab: usize) -> usize {
    prefix.bytes().fold(0, |col, byte| {
        col + if byte == b'\t' { tab - col % tab } else { 1 }
    })
}

fn repair_layout(original: &[Token], lines: &[&str], start: usize, end: usize) -> Option<String> {
    let mut rows = Vec::with_capacity(lines.len());
    let (mut tabs, mut spaces) = (false, false);
    for &line in lines {
        let text = line.trim_start_matches(SPACE);
        let prefix = &line[..line.len() - text.len()];
        tabs |= prefix.contains('\t');
        spaces |= prefix.contains(' ');
        if !text.trim_matches(crate::mask::is_space).is_empty()
            && !text
                .trim_start_matches(crate::mask::is_space)
                .starts_with("//")
            && !visual_width(prefix, 4).is_multiple_of(4)
        {
            return None;
        }
        rows.push((prefix, text));
    }
    if !tabs || !spaces {
        return None;
    }
    let visual = |tab| {
        let mut output = String::new();
        for &(prefix, text) in &rows {
            output.extend(std::iter::repeat_n(' ', visual_width(prefix, tab)));
            output.push_str(text);
        }
        output
    };

    // The malformed original has no AST. Use width four as a reference only
    // when no other valid interpretation changes statement membership.
    let reference = visual(4);
    let expanded: Vec<_> = reference.split_inclusive('\n').collect();
    let parsed = parse_main(&reference).ok()?;
    for tab in [2, 8] {
        let other = visual(tab);
        if let Ok((_, tree)) = parse_main(&other) {
            if tree != parsed.1 {
                return None;
            }
        }
    }
    // Reuse all ordinary shape checks, compare against the original tokens
    // and reparse the tab result against the reference tree, without retries.
    let result = render_main(original, &expanded, start, end, "\t", parsed)?;
    (result != reference).then_some(result)
}

fn render_main(
    original: &[Token],
    lines: &[&str],
    start: usize,
    end: usize,
    unit: &str,
    (parser, tree): (Parser, Vec<Node>),
) -> Option<String> {
    let style = if unit.is_empty() {
        None
    } else {
        indentation(&parser).ok()?
    };
    let mut body = Vec::new();
    let mut depth: usize = 1;
    let mut layout = false;
    let mut prefixes = BTreeSet::new();
    for &line in &lines[start + 1..end] {
        if line
            .trim_start_matches(crate::mask::is_space)
            .starts_with('#')
        {
            return None;
        }
        let text = line.trim_start_matches(SPACE);
        let prefix = &line[..line.len() - text.len()];
        let all = lex(text, true).ok()?;
        let tokens: Vec<_> = code_tokens(&all).collect();
        let first = tokens.first().map(|t| t.text.as_str()).unwrap_or("");
        if !tokens.is_empty() {
            prefixes.insert(prefix);
        }
        let mut stack = Vec::new();
        let mut braces = Vec::new();
        for token in &tokens {
            match token.text.as_str() {
                "(" => stack.push(")"),
                "[" => stack.push("]"),
                ")" | "]" if stack.pop() != Some(token.text.as_str()) => return None,
                "{" | "}" => braces.push(token.text.as_str()),
                _ => {}
            }
        }
        if !stack.is_empty() {
            return None;
        }
        if braces.is_empty() {
            layout |= matches!(
                first,
                "if" | "else"
                    | "for"
                    | "while"
                    | "rep"
                    | "fn"
                    | "def"
                    | "try"
                    | "catch"
                    | "do"
                    | "switch"
            );
        } else if !matches!(first, "if" | "else" | "for" | "while" | "}")
            || !matches!(braces.as_slice(), ["{"] | ["}"] | ["}", "{"])
            || braces.last() == Some(&"{") && tokens.last()?.text != "{"
            || braces == ["}"] && tokens.len() != 1
        {
            return None;
        }
        if braces.first() == Some(&"}") {
            depth = depth.checked_sub(1)?;
        }
        if depth == 0 {
            return None;
        }
        body.push((line, prefix, space_declarations(text, &tokens)?, depth));
        if braces.last() == Some(&"{") {
            depth += 1;
        }
    }
    if depth != 1 {
        return None;
    }
    let block_unit = if !unit.is_empty() {
        unit
    } else if prefixes.len() == 1 && !prefixes.contains("") && body.iter().all(|item| item.3 == 1) {
        *prefixes.first()?
    } else {
        "    "
    };
    let mut result = lines[..start].concat();
    result.push_str(lines[start].trim_start_matches(SPACE));
    for (line, prefix, text, level) in body {
        if line.trim_matches(crate::mask::is_space).is_empty() {
            result.push_str(line);
            continue;
        }
        if !layout {
            result.push_str(&block_unit.repeat(level));
        } else if let Some(style) = style {
            let chars: Vec<_> = prefix.chars().collect();
            result.push_str(&convert_prefix(&chars, style, unit, 1).ok()?);
        } else {
            result.push_str(prefix);
        }
        result.push_str(&text);
    }
    result.push_str(lines[end].trim_start_matches(SPACE));
    result.extend(lines[end + 1..].iter().copied());
    let checked = lex(&result, true).ok()?;
    if !spellings(original).eq(spellings(&checked)) {
        return None;
    }
    let (_, candidate) = parse_main(&result).ok()?;
    (tree == candidate).then_some(result)
}
