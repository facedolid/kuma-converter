//! Navigation-only recovery for syntactically complete v2 documents.
//! A probe keeps all original line numbers. It may restore name navigation,
//! never a new diagnostic, an expression type or executable statements.
use super::Inspection;
use crate::{Diagnostic, program::StatementKind};
use kuma_core::{LineIndex, Position};
use std::collections::HashSet;

#[derive(Debug)]
pub enum Row {
    Expression,
    Update,
    Inferred(String),
    Other,
}

impl From<&StatementKind<'_>> for Row {
    fn from(value: &StatementKind<'_>) -> Self {
        match value {
            StatementKind::Expression(_) => Self::Expression,
            StatementKind::Assign { op, .. } | StatementKind::AssignTarget { op, .. }
                if *op != "=" =>
            {
                Self::Update
            }
            StatementKind::Declare { names, .. } if names.len() == 1 => {
                Self::Inferred(names[0].to_owned())
            }
            _ => Self::Other,
        }
    }
}

/// The parser owns comment handling, statement recognition, and construction
/// of a new tree for the probe. Its inspection must not retry recursively.
pub trait NavigationSyntax {
    fn mask_keep_literals(&self, text: &str) -> String;
    fn classify(&self, statement: &str) -> Row;
    fn inspect(&mut self, source: &str, control: bool) -> Option<Inspection>;
}

fn word(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

fn identifier(name: &str) -> bool {
    name.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic()) && name.chars().all(word)
}

fn after_keyword<'a>(s: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(keyword)?;
    rest.starts_with([' ', '\t'])
        .then(|| rest.trim_start_matches([' ', '\t']))
}

fn comma_print(s: &str) -> bool {
    let Some(args) = after_keyword(s, "print") else {
        return false;
    };
    args.contains(',')
        && args.split(',').all(|a| {
            let arg = a.trim_matches([' ', '\t']);
            arg == "0" || identifier(arg)
        })
}

fn control_value(s: &str, token: &str, offset: usize) -> Option<&'static str> {
    let bare = s
        .strip_suffix(':')
        .unwrap_or(s)
        .trim_end_matches([' ', '\t']);
    if let Some(condition) = after_keyword(bare, "if").or_else(|| after_keyword(bare, "while")) {
        return (condition == token
            && identifier(condition)
            && bare.len() - condition.len() == offset)
            .then_some("true");
    }
    let binding = after_keyword(bare, "for")?;
    let i = binding.find([' ', '\t'])?;
    if !identifier(&binding[..i]) {
        return None;
    }
    let range = after_keyword(binding[i..].trim_start_matches([' ', '\t']), "in")?;
    let (start, end) = range.split_once("..")?;
    let start = start.trim_end_matches([' ', '\t']);
    let end = end
        .strip_prefix('=')
        .unwrap_or(end)
        .trim_start_matches([' ', '\t']);
    if [start, end]
        .iter()
        .any(|v| v.is_empty() || !v.chars().all(word))
    {
        return None;
    }
    ((start == token && offset == bare.len() - range.len())
        || (end == token && offset == bare.len() - end.len()))
    .then_some("0")
}

fn independent(syntax: &impl NavigationSyntax, earlier: &str, body: &str) -> bool {
    if body.contains(['{', '}', ';'])
        || body.contains("=>")
        || syntax
            .mask_keep_literals(earlier)
            .trim_end()
            .ends_with(['(', '[', ',', '=', '+', '-', '*', '/'])
    {
        return false;
    }
    match syntax.classify(body.trim()) {
        Row::Expression | Row::Update => true,
        Row::Inferred(name) => {
            body.contains(":=") && !earlier.split(|c| !word(c)).any(|s| s == name)
        }
        Row::Other => false,
    }
}

fn retry(
    syntax: &impl NavigationSyntax,
    source: &str,
    error: &Diagnostic,
    has_binding: bool,
) -> Option<(String, bool)> {
    if !matches!(error.code, "KUMA_NAME" | "KUMA_TYPE" | "KUMA_API") {
        return None;
    }
    let at = error.location?;
    let index = LineIndex::new(source);
    let byte = |column| {
        index.byte_at(Position {
            line: at.line,
            column,
        })
    };
    let (begin, start, end) = (byte(1)?, byte(at.column)?, byte(at.end_column)?);
    let stop = source[begin..]
        .find(['\r', '\n'])
        .map_or(source.len(), |n| begin + n);
    let row = &source[begin..stop];
    let spelling = source.get(start..end)?;
    if spelling.is_empty() || row.contains("kuma_gen_editor_cursor") {
        return None;
    }
    let masked = syntax.mask_keep_literals(row);
    let body = masked.trim_end_matches([' ', '\t']);
    let code = body.trim_start_matches([' ', '\t']);
    let indent = body.len() - code.len();
    let column = start.checked_sub(begin + indent)?;
    let replace = |text: &str| {
        let width = at.end_column - at.column;
        let mut result = source.to_owned();
        result.replace_range(start..end, &format!("{text:<width$}"));
        result
    };
    if error.code == "KUMA_NAME" && comma_print(code) {
        return Some((replace("0"), false));
    }
    if source[stop..].trim().is_empty() {
        return None;
    }
    if error.code == "KUMA_TYPE"
        && !(code.get(..column)?.trim_end().ends_with('.') && code.get(column..)? == spelling)
    {
        return None;
    }
    if independent(syntax, &source[..begin], body) {
        let mut result = source.to_owned();
        result.replace_range(begin + indent..stop, "0");
        return Some((result, false));
    }
    if has_binding && error.code == "KUMA_NAME" {
        return Some((replace(control_value(code, spelling, column)?), true));
    }
    None
}

impl Inspection {
    /// Follow only independent semantic failures. In a provisional control
    /// block keep references to previously established owners, never locals
    /// whose type would depend on a synthetic condition or range bound.
    pub fn recover_navigation(&mut self, source: &str, syntax: &mut impl NavigationSyntax) {
        if source.chars().take(12_001).count() > 12_000 {
            return;
        }
        let mut issue = self.error.clone();
        let mut draft = source.to_owned();
        let mut proven: Option<HashSet<_>> = None;
        for _ in 0..3 {
            let Some(error) = issue else { break };
            let Some((next, control)) = retry(syntax, &draft, &error, !self.occurrences.is_empty())
            else {
                break;
            };
            let Some(report) = syntax.inspect(&next, control) else {
                break;
            };
            if control && proven.is_none() {
                let Some(at) = error.location else { break };
                proven = Some(
                    self.occurrences
                        .iter()
                        .filter(|entry| entry.site == entry.definition && entry.site.line < at.line)
                        .map(|entry| entry.definition)
                        .collect(),
                );
            }
            self.occurrences
                .extend(report.occurrences.into_iter().filter(|item| {
                    proven
                        .as_ref()
                        .is_none_or(|owners| owners.contains(&item.definition))
                }));
            let mut seen = HashSet::new();
            self.occurrences.retain(|item| seen.insert(item.clone()));
            draft = next;
            issue = report.error;
        }
    }
}
