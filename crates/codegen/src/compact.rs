//! Byte-saving transforms for verified providers and generated C++.
//! Preserve physical line numbers, quoted data and attribution.
pub(crate) mod refactor;

use crate::lex::{code_mask, non_code};
use crate::sha256;

fn splice(text: &str) -> Option<&str> {
    text.strip_suffix('\\').or_else(|| text.strip_suffix("??/"))
}

fn observes_layout(logical: &str) -> bool {
    let word = |c: char| c == '_' || c.is_alphanumeric();
    logical.split_inclusive(|c| !word(c)).any(|part| {
        let name = part.trim_end_matches(|c| !word(c));
        matches!(name, "source_location" | "__builtin_COLUMN" | "__COLUMN__")
            || (part.ends_with('"') && matches!(name, "R" | "uR" | "u8R" | "UR" | "LR"))
    })
}

/// Strip horizontal indentation, except after a line splice. Check the
/// logical lines first, since even a raw string opener can be split.
pub fn header_indent(source: &str) -> String {
    let mut logical = String::with_capacity(source.len());
    let mut stripped = String::with_capacity(source.len());
    let mut continued = false;
    let mut joined_delimiter = false;
    for line in source.split_inclusive('\n') {
        if continued {
            joined_delimiter |= logical.ends_with(['/', '*']) && line.starts_with(['/', '*']);
            stripped.push_str(line);
        } else {
            stripped.push_str(line.trim_start_matches([' ', '\t']));
        }
        let head = line
            .strip_suffix('\n')
            .and_then(|s| splice(s.trim_end_matches([' ', '\t', '\r'])));
        logical.push_str(head.unwrap_or(line));
        continued = head.is_some();
    }
    if observes_layout(&logical) {
        return source.to_owned();
    }
    // The physical comment scanner cannot see delimiters formed by splicing.
    if joined_delimiter {
        return stripped;
    }
    omit_comments(&stripped)
}

fn protected(comment: &str) -> bool {
    // The URL markers cover both plain and Markdown links to the library.
    let lower = comment.to_ascii_lowercase();
    [
        "http://",
        "https://",
        "copyright",
        "license",
        "licence",
        "spdx",
        "permission",
        "attribution",
        "warranty",
    ]
    .iter()
    .any(|word| lower.contains(word))
}

fn omit_comments(source: &str) -> String {
    let mut cuts = Vec::new();
    let mut group_start = 0;
    let mut next_line = None;
    let mut keep = false;
    non_code(source, |start, end| {
        let comment = &source[start..end];
        if !comment.starts_with("//") || splice(comment.trim_end()).is_some() {
            return;
        }
        let line = source[..start].rfind('\n').map_or(0, |i| i + 1);
        let previous = source[..line]
            .split_terminator('\n')
            .next_back()
            .unwrap_or("");
        if !source[line..start].trim().is_empty() || splice(previous.trim_end()).is_some() {
            return;
        }
        if next_line != Some(line) {
            group_start = cuts.len();
            keep = false;
        }
        next_line = Some(end + 1);
        // A reference anywhere in a contiguous block protects the entire group.
        if protected(comment) {
            cuts.truncate(group_start);
            keep = true;
        } else if !keep && comment.starts_with("// ") {
            cuts.push((start, end));
        }
    });
    let mut output = String::with_capacity(source.len());
    let mut cursor = 0;
    for (start, end) in cuts {
        output.push_str(&source[cursor..start]);
        cursor = end;
    }
    output.push_str(&source[cursor..]);
    output
}

fn line_directive(line: &str) -> Option<(&str, &str)> {
    let (number, name) = line.strip_prefix("#line ")?.split_once(' ')?;
    if number.is_empty()
        || !number.bytes().all(|b| b.is_ascii_digit())
        || name.len() < 2
        || !name.starts_with('"')
        || !name.ends_with('"')
    {
        return None;
    }
    Some((&line[..6 + number.len()], name))
}

// Match the checked C++ lexer's refusal to edit malformed or spliced literals.
fn valid_token(token: &str) -> bool {
    if token.starts_with("//") {
        return !token.trim_end_matches([' ', '\t']).ends_with('\\');
    }
    if token.starts_with("/*") {
        return token.len() >= 4 && token.ends_with("*/");
    }
    if token.starts_with(['"', '\'']) {
        let quote = token.as_bytes()[0];
        return token.len() >= 2
            && !token.contains(['\r', '\n'])
            && token.as_bytes().last() == Some(&quote)
            && token.as_bytes()[..token.len() - 1]
                .iter()
                .rev()
                .take_while(|&&b| b == b'\\')
                .count()
                % 2
                == 0;
    }
    token
        .split_once("R\"")
        .and_then(|(_, tail)| tail.split_once('('))
        .is_some_and(|(tag, body)| body.ends_with(&format!("){tag}\"")))
}

/// Only the exact, unindented '#line N "file"' form can inherit a name.
/// Other directives, notably #if/#else/#endif, reset the remembered filename.
pub fn line_names(source: &str) -> String {
    let mut valid = true;
    non_code(source, |start, end| {
        valid &= valid_token(&source[start..end]);
    });
    if !valid {
        return source.to_owned();
    }
    let mask = code_mask(source);
    let mut previous = None;
    let mut continued = false;
    let mut lines: Vec<_> = source.split('\n').collect();
    for (line, code) in lines.iter_mut().zip(mask.split('\n')) {
        let indented = line.trim_start_matches([' ', '\t']);
        if continued
            || (indented.starts_with('#') && code.trim_start_matches([' ', '\t']).starts_with('#'))
        {
            let directive = !continued;
            continued = line.trim_end_matches([' ', '\t', '\r']).ends_with('\\');
            if directive {
                if let Some((prefix, name)) = line_directive(line) {
                    if previous == Some(name) {
                        *line = prefix;
                    }
                    previous = Some(name);
                    continue;
                }
            }
            previous = None;
        } else if code
            .bytes()
            .any(|b| !b.is_ascii_alphanumeric() && !b"_ \t\r+-*/%<>=!~&|^?:.,;()[]{}".contains(&b))
        {
            return source.to_owned();
        }
    }
    lines.join("\n")
}

/// Compact only the two reviewed macros, preserving token columns and one
/// space immediately before each backslash-newline.
pub fn range_wrappers(source: &str) -> String {
    const DIGEST: &str = "8a14aa63eda591466d65013c25e67c837144c90f3af69bf34156898fb54cdbfe";
    let mut spans = Vec::new();
    let mut active = None;
    let mut offset = 0;
    for line in source.split('\n') {
        let end = offset + line.len();
        if end < source.len() && line.ends_with('\\') {
            if active.is_none()
                && (line.starts_with("#define AC_RANGE_ALGORITHM_WRAPPER_(name)")
                    || line.starts_with("#define AC_RANGE_EXTREMA_WRAPPER_(name)"))
            {
                active = Some(offset);
            }
        } else if let Some(start) = active.take() {
            spans.push((start, end));
        }
        offset = end + 1;
    }
    let wrappers: Vec<_> = spans
        .iter()
        .map(|&(start, end)| &source[start..end])
        .collect();
    if sha256(wrappers.join("\n").as_bytes()) != DIGEST {
        return source.to_owned();
    }
    let mut output = String::with_capacity(source.len());
    let mut cursor = 0;
    for (start, end) in spans {
        output.push_str(&source[cursor..start]);
        for line in source[start..end].split_inclusive("\\\n") {
            if let Some(before) = line.strip_suffix("  \\\n") {
                output.push_str(before.trim_end_matches(' '));
                output.push_str(" \\\n");
            } else {
                output.push_str(line);
            }
        }
        cursor = end;
    }
    output.push_str(&source[cursor..]);
    output
}
