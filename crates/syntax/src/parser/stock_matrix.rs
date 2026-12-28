//! Source-side checks for the stock runtime-modint matrix syntax.
//! The caller separately verifies header origins and compiler flags.
use super::*;
use crate::mask::{is_alnum, is_space};
use crate::{code_mask, MaskOptions};

fn entry_end(mask: &str) -> Option<usize> {
    let mut offset = 0;
    for line in mask.split_inclusive('\n') {
        offset += line.len();
        if let Some(rest) = line
            .trim_start_matches([' ', '\t'])
            .strip_prefix("main")
            .and_then(|s| s.trim_start_matches([' ', '\t']).strip_prefix(':'))
        {
            return Some(offset - rest.len());
        }
    }
    None
}

fn word(c: char) -> bool {
    c == '_' || is_alnum(c)
}

// Match whole words in the mask, including Unicode word boundaries, so that
// comments may separate template tokens but quoted text never supplies them.
fn sites<'a>(mask: &'a str, name: &'static str) -> impl Iterator<Item = (usize, &'a str)> {
    mask.match_indices(name).filter_map(move |(start, _)| {
        let tail = &mask[start + name.len()..];
        (!mask[..start].ends_with(word) && !tail.starts_with(word)).then_some((start, tail))
    })
}

fn angle(text: &str) -> Option<&str> {
    Some(
        text.trim_start_matches(is_space)
            .strip_prefix('<')?
            .trim_start_matches(is_space),
    )
}

// The reference checks spelling only, with no range or equality constraint
// on the signed decimal IDs. Even very long IDs need no numeric conversion.
fn after_id(text: &str) -> Option<&str> {
    let id = angle(text)?;
    let digits = id.strip_prefix('-').unwrap_or(id);
    let rest = digits.trim_start_matches(|c: char| c.is_ascii_digit());
    if digits.len() == rest.len() {
        return None;
    }
    rest.trim_start_matches(is_space).strip_prefix('>')
}

impl Parser {
    /// Source must be the LF-normalized input used to construct this parser.
    pub(super) fn stock_dynamic_matrix_syntax(&self, source: &str) -> bool {
        let Some(names) = self.native_names() else {
            return false;
        };
        let pp = &names.preprocessing;
        if source_mode(source, Mode::Auto) == Mode::Cpp
            || names.has_native_main
            || !source.contains("dynamic_modint")
            || !source.contains("matrix")
            || source.chars().count() > 12000
            || pp.stock_ac_header_line.is_none()
            || names.bare_functions.contains("set_mod")
            || ["set_mod", "dynamic_modint", "matrix"]
                .iter()
                .any(|&name| pp.macro_names.contains(name) || pp.object_macro_names.contains(name))
        {
            return false;
        }
        let mut math = false;
        for token in &self.tokens {
            if token.kind == "CPP_DIRECTIVE" {
                match token.text.trim_matches(is_space) {
                    "#include \"ac_math.hpp\"" => math = true,
                    "#include \"ac.hpp\""
                    | "#include \"ac_io.hpp\""
                    | "#include <bits/stdc++.h>" => (),
                    _ => return false,
                }
            } else if token.kind == "IDENT"
                && matches!(
                    token.text.as_str(),
                    "using"
                        | "namespace"
                        | "typedef"
                        | "template"
                        | "class"
                        | "struct"
                        | "union"
                        | "enum"
                        | "import"
                        | "module"
                        | "atcoder"
                        | "kuma_rt"
                        | "ac_detail"
                )
            {
                return false;
            }
        }
        if !math {
            return false;
        }
        let mask = code_mask(
            source,
            MaskOptions {
                directive_mask: true,
                ..Default::default()
            },
        )
        .text;
        let body = match entry_end(&mask) {
            Some(start) => start,
            None if self
                .native_layout()
                .is_some_and(|layout| !layout.functions.is_empty()) =>
            {
                return false
            }
            None => 0,
        };
        // A matrix site implies at least one dynamic_modint. All such names
        // in the file, even before main, must have a valid template suffix.
        if !sites(&mask[body..], "matrix").any(|(_, tail)| {
            angle(tail)
                .and_then(|s| s.strip_prefix("dynamic_modint"))
                .and_then(after_id)
                .is_some()
        }) || sites(&mask, "dynamic_modint").any(|(_, tail)| after_id(tail).is_none())
        {
            return false;
        }
        let mut calls = sites(&mask, "set_mod").peekable();
        calls.peek().is_some()
            && calls.all(|(start, tail)| {
                start >= body
                    && after_id(tail)
                        .is_some_and(|s| s.trim_start_matches(is_space).starts_with('('))
            })
    }
}
