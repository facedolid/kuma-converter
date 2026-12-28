//! Macro and header assumptions used by the mixed C++ parser. These checks
//! observe directive spellings only. They do not expand or evaluate macros.

use crate::mask::{is_alnum, is_space};
use crate::{logical_cpp_directive, Token};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preprocessing {
    pub macro_names: BTreeSet<String>,
    pub object_macro_names: BTreeSet<String>,
    pub prefix_body_preprocessing_known: bool,
    pub stock_ac_header_line: Option<usize>,
    pub local_input_tracking_safe: bool,
    pub simple_input_binding_safe: bool,
}

fn identifier(text: &str) -> Option<(&str, &str)> {
    if !text.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic()) {
        return None;
    }
    let end = text
        .find(|c| c != '_' && !is_alnum(c))
        .unwrap_or(text.len());
    Some(text.split_at(end))
}

// Match the reference parser's whitespace or lazy /* ... */ repetition.
// On a failed match after a comment, a later closing marker can also end it.
fn after_space(text: &str, required: bool) -> impl Iterator<Item = &str> {
    let trimmed = text.trim_start_matches(is_space);
    let plain = (!required || text.len() != trimmed.len()).then_some(trimmed);
    let comment = trimmed.strip_prefix("/*").unwrap_or_default();
    plain.into_iter().chain(
        comment
            .match_indices("*/")
            .map(move |(i, _)| comment[i + 2..].trim_start_matches(is_space)),
    )
}

fn macro_headers(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.strip_prefix('#')
        .into_iter()
        .flat_map(|s| after_space(s, false))
        .filter_map(|s| s.strip_prefix("define"))
        .flat_map(|s| after_space(s, true))
        .filter_map(identifier)
}

/// Unlike logical_cpp_directive, these checks only splice immediate pairs.
fn splice_immediate(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains("\\\n") {
        text.replace("\\\n", "").into()
    } else {
        text.into()
    }
}

/// Whitespace or a comment before '(' makes the macro object-like.
fn function_macro_definition(text: &str) -> Option<(&str, &str, &str)> {
    macro_headers(text).find_map(|(name, tail)| {
        let (params, body) = tail.strip_prefix('(')?.split_once(')')?;
        Some((name, params, body))
    })
}

/// A physical object alias may forward to a stringifying macro. Its name
/// can differ from the logical name if a continuation has trailing spaces.
pub(crate) fn preserves_output_call(text: &str, name: &str) -> bool {
    let directive = splice_immediate(text);
    if let Some((id, _, body)) = function_macro_definition(&directive) {
        return id == name && body.contains('#');
    }
    let mut headers = macro_headers(&directive);
    headers.next().is_some_and(|(id, _)| id == name)
}

fn stock_flag(logical: &str) -> bool {
    let Some(rest) = logical
        .strip_prefix('#')
        .and_then(|s| s.trim_start_matches([' ', '\t']).strip_prefix("define"))
        .and_then(|s| s.strip_prefix([' ', '\t']))
    else {
        return false;
    };
    let flag = match rest.split_once("//") {
        Some((_, comment)) if comment.contains(['\r', '\n']) => return false,
        Some((flag, _)) => flag,
        None => rest,
    };
    matches!(
        flag.trim_matches([' ', '\t']),
        "LOCAL"
            | "AC_NO_ACL"
            | "AC_YES_UPPER"
            | "AC_YES_LOWER"
            | "AC_NO_PRINT_MACROS"
            | "AC_INTERACTIVE"
    )
}

impl Preprocessing {
    pub fn new(tokens: &[Token]) -> Self {
        let mut state = Self {
            macro_names: BTreeSet::new(),
            object_macro_names: BTreeSet::new(),
            prefix_body_preprocessing_known: true,
            stock_ac_header_line: None,
            local_input_tracking_safe: true,
            simple_input_binding_safe: true,
        };
        let mut stock_loop_preprocessing = true;
        for (index, token) in tokens.iter().enumerate() {
            if token.kind == "CPP_DIRECTIVE" {
                stock_loop_preprocessing &= state.directive(token);
            } else if token.text == "%"
                && (index == 0 || tokens[index - 1].kind == "NEWLINE")
                && tokens.get(index + 1).is_some_and(|next| {
                    next.text == ":" && next.line == token.line && next.column == token.column + 1
                })
            {
                // A leading %: can introduce a directive the lexer did not identify.
                state.prefix_body_preprocessing_known = false;
                stock_loop_preprocessing = false;
            }
        }
        if !stock_loop_preprocessing {
            state.stock_ac_header_line = None;
        }
        state.simple_input_binding_safe &= state.local_input_tracking_safe;
        state
    }

    fn check_input_bindings(&mut self, physical: &str) {
        // The input visibility checks operate directly on the physical token,
        // without treating comments as directive whitespace or joining lines.
        let Some((keyword, args)) = physical
            .strip_prefix('#')
            .and_then(|s| identifier(s.trim_start_matches(is_space)))
        else {
            return;
        };
        if keyword == "define" {
            self.simple_input_binding_safe = false;
        }
        if matches!(
            keyword,
            "if" | "ifdef" | "ifndef" | "elif" | "else" | "endif"
        ) || (matches!(keyword, "define" | "undef")
            && args.starts_with(is_space)
            && matches!(
                identifier(args.trim_start_matches(is_space)),
                Some(("input", _))
            ))
        {
            self.local_input_tracking_safe = false;
        }
    }

    /// Record a directive and report whether it preserves stock loop assumptions.
    fn directive(&mut self, token: &Token) -> bool {
        let physical = token.text.as_str();
        self.check_input_bindings(physical);
        let logical = logical_cpp_directive(physical);
        let (keyword, rest) = logical
            .strip_prefix('#')
            .and_then(|s| after_space(s, false).find_map(identifier))
            .unwrap_or_default();
        if let Some((name, _, _)) = function_macro_definition(&splice_immediate(physical)) {
            self.macro_names.insert(name.into());
        } else if keyword == "define" {
            if let Some((name, _)) = after_space(rest, true).find_map(identifier) {
                self.object_macro_names.insert(name.into());
            }
        }

        if keyword == "include" {
            // Only plain literal includes, with no comments or splices, count.
            let header = physical
                .strip_prefix('#')
                .and_then(|s| s.trim_start_matches([' ', '\t']).strip_prefix("include"))
                .map(|s| s.trim_matches([' ', '\t']))
                .unwrap_or_default();
            let prefix = matches!(
                header,
                "\"ac.hpp\""
                    | "\"ac_io.hpp\""
                    | "\"ac_graph.hpp\""
                    | "<bits/stdc++.h>"
                    | "<iostream>"
                    | "<vector>"
            );
            self.prefix_body_preprocessing_known &= prefix;
            if header == "\"ac.hpp\"" {
                self.stock_ac_header_line.get_or_insert(token.line);
            }
            return prefix
                || matches!(
                    header,
                    "\"ac_math.hpp\""
                        | "\"ac_algo.hpp\""
                        | "\"ac_geometry.hpp\""
                        | "\"ac_visual.hpp\""
                );
        }
        self.prefix_body_preprocessing_known &= matches!(
            keyword,
            "define" | "undef" | "if" | "ifdef" | "ifndef" | "else" | "elif" | "endif"
        );
        stock_flag(&logical)
    }
}
