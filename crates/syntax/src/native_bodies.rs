//! Locate C++ callable bodies without parsing their retained expressions.
//! All indices refer to the original token stream, including physical newlines.

mod initializers;
pub use initializers::*;
mod layout;
mod names;
pub use names::NativeNames;
mod preprocessing;
pub use layout::NativeLayout;
pub(crate) use preprocessing::preserves_output_call;
pub use preprocessing::Preprocessing;

use crate::Token;
use std::collections::{BTreeMap, BTreeSet};

/// The native `main` check at the end of Kuma's C++ token dispatch.
pub fn has_native_main(tokens: &[Token]) -> bool {
    if !tokens.iter().any(|t| t.text == "main") {
        return false;
    }
    let bodies = NativeBodies::new(tokens, &BTreeSet::new());
    bodies.functions.keys().any(|&parameter| {
        let name = bodies.previous[parameter];
        bodies.text(name) == "main"
            && matches!(
                bodies.text(bodies.previous[name]),
                "int" | "signed" | "auto"
            )
    })
}

struct NativeBodies<'a> {
    tokens: &'a [Token],
    // The extra slot at tokens.len() represents a missing neighbor.
    following: Vec<usize>,
    previous: Vec<usize>,
    pairs: Vec<Option<usize>>,
    functions: BTreeMap<usize, usize>,
    lambdas: BTreeMap<usize, usize>,
    bodies: BTreeSet<usize>,
    requirements: BTreeSet<usize>,
    initializers: BTreeSet<usize>,
    initializer_arguments: BTreeMap<usize, usize>,
    opaque: Vec<bool>,
    macro_calls: BTreeMap<usize, usize>,
}

impl<'a> NativeBodies<'a> {
    fn new(tokens: &'a [Token], macros: &BTreeSet<String>) -> Self {
        let n = tokens.len();
        let mut result = Self {
            tokens,
            following: vec![n; n + 1],
            previous: vec![n; n + 1],
            pairs: vec![None; n + 1],
            functions: BTreeMap::new(),
            lambdas: BTreeMap::new(),
            bodies: BTreeSet::new(),
            requirements: BTreeSet::new(),
            initializers: BTreeSet::new(),
            initializer_arguments: BTreeMap::new(),
            opaque: vec![false; n],
            macro_calls: BTreeMap::new(),
        };
        let mut significant = Vec::new();
        let mut stack = Vec::new();
        for (i, token) in tokens.iter().enumerate() {
            if token.kind == "NEWLINE" {
                continue;
            }
            if let Some(&before) = significant.last() {
                result.previous[i] = before;
                result.following[before] = i;
            }
            significant.push(i);
            match token.text.as_str() {
                "(" | "[" | "{" => stack.push(i),
                ")" | "]" | "}" => {
                    let Some(open) = stack.pop() else { continue };
                    if matches!(
                        (result.text(open), token.text.as_str()),
                        ("(", ")") | ("[", "]") | ("{", "}")
                    ) {
                        result.pairs[open] = Some(i);
                        result.pairs[i] = Some(open);
                    } else {
                        // Incomplete editor buffers must not match across a broken pair.
                        stack.clear();
                    }
                }
                _ => {}
            }
        }
        result.mark_macros(&significant, macros);
        result.mark_requirements(&significant);
        result.find_bodies(&significant);
        result
    }

    fn text(&self, i: usize) -> &'a str {
        self.tokens.get(i).map_or("", |token| token.text.as_str())
    }

    fn mark_macros(&mut self, significant: &[usize], macros: &BTreeSet<String>) {
        let class_names: BTreeSet<_> = significant
            .iter()
            .copied()
            .filter(|&i| matches!(self.text(i), "class" | "struct" | "union"))
            .map(|i| self.text(self.following[i]))
            .collect();
        let mut covered = 0;
        for &i in significant {
            let token = &self.tokens[i];
            if token.kind != "IDENT" {
                continue;
            }
            let before = self.tokens.get(self.previous[i]);
            // The lexer emits only ASCII identifiers. Python isupper() also
            // requires at least one cased letter, so "_" alone is not a macro.
            let upper = token.text.bytes().any(|b| b.is_ascii_uppercase())
                && !token.text.bytes().any(|b| b.is_ascii_lowercase());
            let likely = upper
                && !class_names.contains(token.text.as_str())
                && !before.is_some_and(|t| {
                    t.kind == "IDENT" && !matches!(t.text.as_str(), "return" | "co_return")
                });
            if !likely && !macros.contains(&token.text) {
                continue;
            }
            let open = self.following[i];
            if self.text(open) == "(" {
                if let Some(close) = self.pairs[open] {
                    self.macro_calls.insert(i, close);
                    // Nested invocations share a range already hidden by the outer call.
                    if close > covered {
                        self.opaque[(open + 1).max(covered)..close].fill(true);
                        covered = close;
                    }
                }
            }
        }
    }

    fn mark_requirements(&mut self, significant: &[usize]) {
        for &i in significant {
            if self.opaque[i]
                || self.text(i) != "requires"
                || !matches!(
                    self.text(self.previous[i]),
                    "requires" | "=" | "(" | "&&" | "||" | "!" | "return" | ":=" | "," | ":" | "?"
                )
            {
                continue;
            }
            let mut j = self.following[i];
            if self.text(j) == "(" {
                if let Some(end) = self.pairs[j] {
                    j = self.following[end];
                }
            }
            if self.text(j) == "{" && self.pairs[j].is_some() {
                self.requirements.insert(j);
            }
        }
    }

    fn find_bodies(&mut self, significant: &[usize]) {
        let mut header_end = 0;
        for &i in significant {
            if self.opaque[i] {
                continue;
            }
            let Some(close) = self.pairs[i] else { continue };
            if self.text(i) == "[" && self.capture_start(i) {
                if let Some(body) = self.suffix(self.following[close], true) {
                    self.lambdas.insert(i, body);
                    self.bodies.insert(body);
                }
            } else if self.text(i) == "(" && i >= header_end && self.function_name(self.previous[i])
            {
                if let Some(body) = self.suffix(self.following[close], false) {
                    self.functions.insert(i, body);
                    self.bodies.insert(body);
                    header_end = body;
                }
            }
        }
        for body in self.functions.values().copied().collect::<Vec<_>>() {
            self.definition_end(body);
        }
    }

    fn function_name(&self, i: usize) -> bool {
        if self.macro_calls.contains_key(&i) {
            return false;
        }
        let text = self.text(i);
        let named = self.tokens.get(i).is_some_and(|t| t.kind == "IDENT")
            && !matches!(
                text,
                "if" | "for"
                    | "while"
                    | "switch"
                    | "catch"
                    | "requires"
                    | "noexcept"
                    | "decltype"
                    | "sizeof"
                    | "alignof"
                    | "static_assert"
                    | "explicit"
                    | "__attribute__"
                    | "__declspec"
            );
        let call = matches!(text, ")" | "]")
            && self.pairs[i].is_some_and(|open| self.text(self.previous[open]) == "operator");
        let symbolic = self.text(self.previous[i]) == "operator"
            && !matches!(text, "(" | "[" | "{" | ";" | "=");
        named || call || symbolic
    }

    fn capture_start(&self, i: usize) -> bool {
        if self.text(self.following[i]) == "[" {
            return false;
        }
        let Some(before) = self.tokens.get(self.previous[i]) else {
            return true;
        };
        matches!(before.text.as_str(), "return" | "co_return")
            || matches!(before.text.as_str(), "print" | "println")
                && before.line == self.tokens[i].line
                && before.column + before.text.len() < self.tokens[i].column
            || !(matches!(
                before.kind.as_str(),
                "IDENT" | "NUMBER" | "STRING" | "CPP_LITERAL"
            ) || matches!(before.text.as_str(), ")" | "]"))
    }

    fn angles(&self, mut i: usize) -> Option<usize> {
        let mut depth = 0usize;
        while i < self.tokens.len() {
            match self.text(i) {
                "<" => depth += 1,
                ">" | ">>" => {
                    depth = depth.checked_sub(self.text(i).len())?;
                    if depth == 0 {
                        return Some(self.following[i]);
                    }
                }
                "(" | "[" => i = self.pairs[i].unwrap_or(i),
                ";" | "{" | "}" | "" => return None,
                _ => {}
            }
            i = self.following[i];
        }
        None
    }

    fn ctor_initializers(&mut self, mut i: usize) -> Option<usize> {
        while i < self.tokens.len() {
            if matches!(self.text(i), "{" | "(" | "," | ";" | "}" | "") {
                return None;
            }
            while !matches!(self.text(i), "(" | "{") {
                i = match self.text(i) {
                    "<" => self.angles(i)?,
                    ";" | "}" | "=" | ":=" | "=>" | "" => return None,
                    _ => self.following[i],
                };
            }
            let close = self.pairs[i]?;
            self.initializer_arguments.insert(i, close);
            if self.text(i) == "{" {
                self.initializers.insert(i);
            }
            i = self.following[close];
            if self.text(i) == "..." {
                i = self.following[i];
            }
            if self.text(i) != "," {
                return (self.text(i) == "{" && self.pairs[i].is_some()).then_some(i);
            }
            i = self.following[i];
        }
        None
    }

    fn suffix(&mut self, mut i: usize, lambda: bool) -> Option<usize> {
        if lambda && self.text(i) == "<" {
            i = self.angles(i)?;
        }
        let mut expression = false;
        while i < self.tokens.len() {
            if matches!(self.tokens[i].kind.as_str(), "EOF" | "CPP_DIRECTIVE") {
                return None;
            }
            match self.text(i) {
                "{" if self.requirements.contains(&i) => i = self.pairs[i]?,
                "{" => return self.pairs[i].map(|_| i),
                ":" if !lambda => return self.ctor_initializers(self.following[i]),
                "=" | ":=" | "=>" | ";" | "}" | ")" | "]" | "" => return None,
                "requires" | "->" => expression = true,
                "noexcept" => {
                    i = self.following[i];
                    if self.text(i) == "(" {
                        i = self.following[self.pairs[i]?];
                    }
                    continue;
                }
                "(" if !lambda && !expression => return None,
                "(" | "[" => i = self.pairs[i]?,
                "<" if expression => {
                    i = self.angles(i)?;
                    continue;
                }
                "const" | "volatile" | "&" | "&&" | "override" | "final" | "mutable"
                | "constexpr" | "consteval" | "static" | "try" => {}
                _ if !expression => return None,
                _ => {}
            }
            i = self.following[i];
        }
        None
    }

    fn definition_end(&mut self, body: usize) -> usize {
        let Some(mut end) = self.pairs[body] else {
            return body;
        };
        while self.text(self.following[end]) == "catch" {
            let parameter = self.following[self.following[end]];
            if self.text(parameter) != "(" {
                break;
            }
            let Some(close) = self.pairs[parameter] else {
                break;
            };
            let handler = self.following[close];
            if self.text(handler) != "{" {
                break;
            }
            let Some(last) = self.pairs[handler] else {
                break;
            };
            self.bodies.insert(handler);
            end = last;
        }
        end + 1
    }
}
