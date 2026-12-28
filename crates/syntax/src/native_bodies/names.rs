//! Syntactic discovery of C++ names that affect the mixed parser. Function
//! templates and overloads are still checked by C++, not resolved here.
use super::*;

#[derive(Debug)]
pub struct NativeNames {
    pub preprocessing: Preprocessing,
    pub input_parameter_bodies: BTreeSet<usize>,
    pub has_native_main: bool,
    pub bare_functions: BTreeSet<String>,
}

fn parameter_type(mut words: &[&str]) -> bool {
    let scalar = |s: &str| {
        matches!(
            s,
            "bool" | "char" | "short" | "int" | "long" | "float" | "double" | "signed" | "unsigned"
        )
    };
    let qualifier = |s: &str| matches!(s, "const" | "volatile");
    let pointer = |s: &str| matches!(s, "*" | "&" | "&&");
    if words.iter().any(|s| scalar(s))
        && words
            .iter()
            .all(|s| scalar(s) || qualifier(s) || pointer(s))
    {
        return true;
    }
    while words.first().is_some_and(|s| qualifier(s)) {
        words = &words[1..];
    }
    loop {
        if !words.first().is_some_and(|s| identifier(s)) {
            return false;
        }
        words = &words[1..];
        if words.first() != Some(&"::") {
            break;
        }
        words = &words[1..];
    }
    words.iter().all(|s| pointer(s))
}

// The lexer has already separated operators, literals and ASCII identifiers.
fn identifier(text: &str) -> bool {
    text.as_bytes()
        .first()
        .is_some_and(|&c| c == b'_' || c.is_ascii_alphabetic())
        && text.bytes().all(|c| c == b'_' || c.is_ascii_alphanumeric())
}

fn binds_input(params: &[Token]) -> bool {
    let mut found = false;
    for param in params.split(|t| t.text == ",") {
        let words: Vec<_> = param
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .map(|t| t.text.as_str())
            .collect();
        let Some((&name, ty)) = words.split_last() else {
            continue;
        };
        if !identifier(name) || !parameter_type(ty) {
            return false;
        }
        found |= name == "input";
    }
    found
}

impl NativeNames {
    pub(crate) fn collect(
        tokens: &[Token],
        layout: &NativeLayout,
        preprocessing: Preprocessing,
    ) -> Self {
        let mut bare_functions: BTreeSet<_> = ["YN", "fast_io", "println"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        bare_functions.extend(preprocessing.macro_names.iter().cloned());
        let classes: BTreeSet<_> = tokens
            .windows(2)
            .filter(|w| matches!(w[0].text.as_str(), "class" | "struct") && w[1].kind == "IDENT")
            .map(|w| w[1].text.as_str())
            .collect();
        let mut input_parameter_bodies = BTreeSet::new();
        let mut has_native_main = false;
        for (&open, &body) in &layout.functions {
            let mut before = tokens[..open].iter().rev().filter(|t| t.kind != "NEWLINE");
            if let Some(name) = before.next() {
                has_native_main |= name.text == "main";
                if name.kind == "IDENT"
                    && !classes.contains(name.text.as_str())
                    && !before.next().is_some_and(|t| t.text == "operator")
                {
                    bare_functions.insert(name.text.clone());
                }
            }
            if preprocessing.simple_input_binding_safe
                && binds_input(&tokens[open + 1..layout.pairs[&open]])
            {
                input_parameter_bodies.insert(body);
            }
        }
        Self {
            preprocessing,
            input_parameter_bodies,
            has_native_main,
            bare_functions,
        }
    }
}
