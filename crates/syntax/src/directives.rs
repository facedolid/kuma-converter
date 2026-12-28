//! Inspect C++ preprocessing directives without expanding user macros.
//! Offsets exposed here count Unicode scalar values, including both halves of CRLF.

use crate::mask::{is_alnum, is_space};
use crate::{code_mask, MaskOptions, Token};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

fn splice_start(line: &str) -> Option<usize> {
    let body = line.strip_suffix('\n')?;
    let body = body.strip_suffix('\r').unwrap_or(body);
    Some(body.trim_end_matches([' ', '\t']).strip_suffix('\\')?.len())
}

pub fn logical_cpp_directive(directive: &str) -> String {
    directive
        .split_inclusive('\n')
        .map(|line| &line[..splice_start(line).unwrap_or(line.len())])
        .collect()
}

pub fn cpp_line_splices(directive: &str) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    let mut pos = 0;
    for line in directive.split_inclusive('\n') {
        pos += line.chars().count();
        if let Some(index) = splice_start(line) {
            // The splice itself contains only ASCII characters.
            result.push((pos - (line.len() - index), pos));
        }
    }
    result
}

/// Map a logical boundary to just after any splices at that boundary.
pub fn cpp_directive_physical_offset(mut offset: usize, splices: &[(usize, usize)]) -> usize {
    for &(start, end) in splices {
        if start > offset {
            break;
        }
        offset += end - start;
    }
    offset
}

fn directive_mask(logical: &str) -> String {
    code_mask(
        logical,
        MaskOptions {
            directive_mask: true,
            ..Default::default()
        },
    )
    .text
}

fn word(c: char) -> bool {
    c == '_' || is_alnum(c)
}

fn identifier(text: &str) -> Option<(&str, &str)> {
    if !text.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic()) {
        return None;
    }
    Some(text.split_at(text.find(|c| !word(c)).unwrap_or(text.len())))
}

fn directive_parts(masked: &str) -> Option<(&str, &str)> {
    identifier(masked.strip_prefix('#')?.trim_start_matches(is_space))
}

fn has_line_token(source: &str) -> bool {
    ["__LINE__", "__builtin_LINE"].iter().any(|name| {
        source.match_indices(name).any(|(i, token)| {
            !source[..i].ends_with(word) && !source[i + token.len()..].starts_with(word)
        })
    })
}

/// In #if and #elif a defined test does not use the value of a line number.
/// Return the portion after a complete test, or None on malformed parentheses.
fn after_defined(rest: &str) -> Option<&str> {
    let rest = rest.trim_start_matches(is_space);
    let paren = rest.strip_prefix('(');
    let (name, tail) = identifier(paren.unwrap_or(rest).trim_start_matches(is_space))?;
    if !matches!(name, "__LINE__" | "__builtin_LINE") {
        return None;
    }
    if paren.is_some() {
        tail.trim_start_matches(is_space).strip_prefix(')')
    } else {
        Some(tail)
    }
}

fn condition_uses_line_token(line: &str) -> bool {
    let mut remaining = line;
    for (index, matched) in line.match_indices("defined") {
        if line[..index].ends_with(word) {
            continue;
        }
        if let Some(tail) = after_defined(&line[index + matched.len()..]) {
            if has_line_token(&remaining[..remaining.len() - (line.len() - index)]) {
                return true;
            }
            remaining = tail;
        }
    }
    has_line_token(remaining)
}

pub fn uses_cpp_line_numbers(source: &str) -> bool {
    let logical = logical_cpp_directive(source);
    if !has_line_token(&logical) {
        return false;
    }
    directive_mask(&logical).split('\n').any(|line| {
        let keyword = line
            .trim_start_matches([' ', '\t'])
            .strip_prefix('#')
            .and_then(|text| identifier(text.trim_start_matches([' ', '\t'])));
        if matches!(keyword, Some(("if" | "elif", _))) {
            condition_uses_line_token(line)
        } else {
            has_line_token(line)
        }
    })
}

fn skip_include_space(mut rest: &str) -> Option<&str> {
    loop {
        rest = rest.trim_start_matches([' ', '\t']);
        let Some(open) = rest.strip_prefix("/*") else {
            return Some(rest);
        };
        let (comment, after) = open.split_once("*/")?;
        if comment.contains(['\r', '\n']) {
            return None;
        }
        rest = after;
    }
}

fn literal_header(args: &str) -> Option<&str> {
    let args = skip_include_space(args)?;
    let end = match args.chars().next()? {
        '<' => '>',
        '"' => '"',
        _ => return None,
    };
    let (path, tail) = args[1..].split_once(end)?;
    if path.is_empty() || path.contains(['\r', '\n']) {
        return None;
    }
    let tail = skip_include_space(tail)?;
    if !tail.is_empty() && !(tail.starts_with("//") && !tail.contains(['\r', '\n'])) {
        return None;
    }
    Some(&args[..path.len() + 2])
}

/// None means a different directive, Some("") an include with no literal operand.
/// A recognized literal retains its enclosing quotes or brackets.
pub fn cpp_include_operand(directive: &str) -> Option<String> {
    let logical = logical_cpp_directive(directive);
    let text = logical.trim_start_matches(is_space).strip_prefix('#')?;
    let ("include", args) = identifier(skip_include_space(text)?)? else {
        return None;
    };
    Some(literal_header(args).unwrap_or_default().to_owned())
}

type Bindings = BTreeMap<String, String>;

fn atom(text: &str) -> Option<&str> {
    let inner = text.trim_start_matches(|c| is_space(c) || c == '(');
    let (name, tail) = identifier(inner)?;
    let opens = text[..text.len() - inner.len()].matches('(').count();
    if tail.chars().all(|c| is_space(c) || c == ')') && opens == tail.matches(')').count() {
        Some(name)
    } else {
        None
    }
}

fn update_binding(bindings: &mut Bindings, keyword: &str, args: &str) -> Option<()> {
    let (name, body) = identifier(
        args.strip_prefix([' ', '\t'])?
            .trim_start_matches([' ', '\t']),
    )?;
    match keyword {
        "define" if body.is_empty() || body.starts_with([' ', '\t']) && !body.contains('\n') => {
            if let Some(replacement) = atom(body) {
                bindings.insert(name.to_owned(), replacement.to_owned());
            } else {
                bindings.remove(name);
            }
        }
        "undef" if body.trim_start_matches([' ', '\t']).is_empty() => {
            bindings.remove(name);
        }
        _ => return None,
    }
    Some(())
}

fn line_aliases(bindings: &Bindings) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for name in bindings.keys() {
        let mut replacement = name.as_str();
        let mut visited = BTreeSet::new();
        while let Some(next) = bindings.get(replacement) {
            if !visited.insert(replacement) {
                break;
            }
            replacement = next;
        }
        if replacement == "__LINE__" {
            names.insert(name.clone());
        }
    }
    names
}

struct Branch {
    entry: Bindings,
    common: Option<Bindings>,
    has_else: bool,
}

impl Branch {
    fn finish_arm(&mut self, bindings: Bindings) {
        match &mut self.common {
            None => self.common = Some(bindings),
            Some(common) => common.retain(|key, value| bindings.get(key) == Some(value)),
        }
    }
}

/// Only object-like chains provably ending at __LINE__ on every path qualify.
pub fn cpp_condition_line_aliases(tokens: &[Token]) -> BTreeMap<usize, BTreeSet<String>> {
    let mut bindings = Bindings::new();
    let mut branches: Vec<Branch> = Vec::new();
    let mut aliases = BTreeMap::new();
    for token in tokens {
        match token.kind.as_str() {
            "NEWLINE" => continue,
            "CPP_DIRECTIVE" => (),
            _ => {
                bindings.clear();
                continue;
            }
        }
        let masked = directive_mask(&logical_cpp_directive(&token.text));
        let Some((keyword, args)) = directive_parts(&masked) else {
            bindings.clear();
            continue;
        };
        if matches!(keyword, "if" | "elif") {
            let visible = if keyword == "elif" {
                branches.last().map_or(&bindings, |branch| &branch.entry)
            } else {
                &bindings
            };
            let names = line_aliases(visible);
            if !names.is_empty() {
                aliases.insert(token.line, names);
            }
        }
        match keyword {
            "if" | "ifdef" | "ifndef" => branches.push(Branch {
                entry: bindings.clone(),
                common: None,
                has_else: false,
            }),
            "elif" | "elifdef" | "elifndef" | "else" | "endif" => {
                let Some(branch) = branches.last_mut() else {
                    bindings.clear();
                    continue;
                };
                branch.finish_arm(bindings);
                if keyword == "endif" {
                    if !branch.has_else {
                        // An implicit empty else arm also reaches this point.
                        let fallback = std::mem::take(&mut branch.entry);
                        branch.finish_arm(fallback);
                    }
                    bindings = branch.common.take().unwrap_or_default();
                    branches.pop();
                } else {
                    branch.has_else |= keyword == "else";
                    bindings = branch.entry.clone();
                }
            }
            _ => {
                // Includes, pragmas and unfamiliar definitions may alter any alias.
                if update_binding(&mut bindings, keyword, args).is_none() {
                    bindings.clear();
                }
            }
        }
    }
    aliases
}

fn macro_invocation(previous: &str) -> bool {
    matches!(identifier(previous), Some((_, "")))
        && !matches!(
            previous,
            "and" | "or" | "not" | "bitand" | "bitor" | "xor" | "compl" | "not_eq"
        )
}

/// Resolve line values only where a macro cannot paste or stringify the operand.
/// Keep original splices, even those within a token, to preserve subsequent lines.
pub fn cpp_condition_line_numbers(
    directive: &str,
    first_line: usize,
    aliases: &BTreeSet<String>,
) -> String {
    let logical = logical_cpp_directive(directive);
    if aliases.is_empty() && !logical.contains("__LINE__") {
        return directive.to_owned();
    }
    let masked = directive_mask(&logical);
    let Some(("if" | "elif", mut rest)) = directive_parts(&masked) else {
        return directive.to_owned();
    };
    let mut offset = masked[..masked.len() - rest.len()].chars().count();
    let mut previous = "";
    let mut protected = Vec::new();
    let splices = cpp_line_splices(directive);
    let mut next_splice = 0;
    let mut removed = 0;
    let physical: Vec<char> = directive.chars().collect();
    let mut result = String::new();
    let mut cursor = 0;
    let mut line = first_line;
    let mut boundary = true;
    while let Some(c) = rest.chars().next() {
        let (token, tail) = if boundary { identifier(rest) } else { None }
            .unwrap_or_else(|| rest.split_at(c.len_utf8()));
        let start = offset;
        offset += token.chars().count();
        rest = tail;
        boundary = !word(c);
        if is_space(c) {
            continue;
        }
        let in_macro = protected.last().copied().unwrap_or(false);
        if token == "(" {
            protected.push(in_macro || macro_invocation(previous));
        } else if token == ")" && !protected.is_empty() {
            protected.pop();
        } else if (token == "__LINE__" || aliases.contains(token))
            && previous != "defined"
            && !in_macro
        {
            let start = cpp_directive_physical_offset(start + removed, &splices[next_splice..]);
            let end = cpp_directive_physical_offset(offset + removed, &splices[next_splice..]);
            for &ch in &physical[cursor..start] {
                result.push(ch);
                line += usize::from(ch == '\n');
            }
            write!(result, "{line}").unwrap();
            while let Some(&(a, b)) = splices.get(next_splice) {
                if b > end {
                    break;
                }
                if a >= start {
                    result.extend(&physical[a..b]);
                    line += 1;
                }
                removed += b - a;
                next_splice += 1;
            }
            cursor = end;
        }
        previous = token;
    }
    result.extend(&physical[cursor..]);
    result
}
