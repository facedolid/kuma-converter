//! Free definitions visible to a v2 C++ region before runtime headers are added.
use crate::mask::{is_alnum, is_space};
use crate::native_bodies::NativeLayout;
use crate::projection::build_condition;
use crate::{code_mask, lex};
use std::collections::BTreeSet;

fn ends_condition(directive: &str) -> bool {
    directive
        .strip_prefix('#')
        .and_then(|tail| tail.trim_start_matches(is_space).strip_prefix("endif"))
        .is_some_and(|suffix| !suffix.starts_with(|ch| ch == '_' || is_alnum(ch)))
}

/// Lookup candidates from the original body of **one** local C++ region.
/// Union these sets before intersecting with the visible free definitions.
/// This mirrors View.save_lookup's unanchored [a-zA-Z_]\w* search. It is
/// deliberately different from whole-word matching for scoped macro replay.
pub fn native_lookup_names(body: &str) -> BTreeSet<String> {
    let masked = code_mask(body, Default::default());
    let mut names = BTreeSet::new();
    for word in masked.text.split(|c| c != '_' && !is_alnum(c)) {
        // A digit or Unicode letter can precede the first ASCII name
        // character, but once a match starts it consumes the entire word.
        if let Some(start) = word.find(|c: char| c == '_' || c.is_ascii_alphabetic()) {
            names.insert(word[start..].to_owned());
        }
    }
    names
}

/// Scan the joined text of verified local header fragments and cpp global
/// bodies. A file-scope using-namespace directive disables all imports to
/// avoid changing the overload set. Unlexable text yields no imports.
pub fn global_functions(text: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let Ok(tokens) = lex(text, true) else {
        return names;
    };
    let layout = NativeLayout::new(&tokens, &BTreeSet::new());
    let mut depth = 0isize;
    let mut conditional = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        if token.kind == "CPP_DIRECTIVE" {
            // Python masks comments for the opening condition but matches
            // #endif against the unmasked directive itself.
            let masked = code_mask(&token.text, Default::default()).text;
            if masked
                .trim_start_matches(is_space)
                .strip_prefix('#')
                .is_some_and(|line| build_condition(line.trim_matches(is_space)))
            {
                conditional += 1;
            } else if conditional != 0 && ends_condition(&token.text) {
                conditional -= 1;
            }
            continue;
        }
        match token.text.as_str() {
            "{" => depth += 1,
            "}" => depth -= 1,
            "using" if depth == 0 => {
                if tokens[i + 1..]
                    .iter()
                    .find(|t| t.kind != "NEWLINE")
                    .is_some_and(|t| t.text == "namespace")
                {
                    return BTreeSet::new();
                }
            }
            "(" if depth == 0 && conditional == 0 && layout.functions.contains_key(&i) => {
                let mut before = tokens[..i].iter().rev().filter(|t| t.kind != "NEWLINE");
                if let Some(name) = before.next().filter(|t| t.kind == "IDENT") {
                    if !before
                        .next()
                        .is_some_and(|t| matches!(t.text.as_str(), "::" | "operator"))
                    {
                        names.insert(name.text.clone());
                    }
                }
            }
            _ => {}
        }
    }
    names
}
