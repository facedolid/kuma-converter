//! Decide whether the interior of a delimited C++ body needs Kuma lowering.
//! Keep physical newlines visible and ignore the contents of opaque macros.

use super::*;

fn statement_end(t: &Token) -> bool {
    matches!(t.kind.as_str(), "IDENT" | "NUMBER" | "STRING")
        || matches!(t.text.as_str(), ")" | "]" | "++" | "--")
}

fn continues_line(text: &str) -> bool {
    matches!(
        text,
        ";" | ","
            | "."
            | "->"
            | "::"
            | ":"
            | "="
            | "+="
            | "-="
            | "*="
            | "/="
            | "**="
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "&&"
            | "||"
            | "<<"
            | ">>"
            | "&"
            | "|"
            | "^"
            | "?"
    )
}

fn omitted_terminator(first: &str, last: &Token, next: &str, closed_initializer: bool) -> bool {
    let word = last.text.as_str();
    if continues_line(word)
        || matches!(
            word,
            "{" | "!" | "<" | ">" | "return" | "co_return" | "throw" | "else"
        )
        || continues_line(next)
        || matches!(next, "(" | "[" | "{")
    {
        return false;
    }
    // A standalone control header can be followed by its body on the next line.
    if matches!(first, "if" | "while" | "for" | "switch" | "catch" | "else")
        && matches!(word, ")" | "}")
    {
        return false;
    }
    statement_end(last) || last.kind == "CPP_LITERAL" || (word == "}" && closed_initializer)
}

impl Parser {
    /// Inspect [first, end) between the braces, leaving the parser cursor and
    /// speculative template splits untouched. Use Parser::new_mixed to retain
    /// native macro, callable, and delimiter information.
    pub fn native_body_needs_lowering(&mut self, first: usize, end: usize) -> bool {
        if first >= end || end > self.tokens.len() {
            return false;
        }
        let layout = self.native_layout();
        let visible: Vec<_> = (first..end)
            .filter(|i| !layout.is_some_and(|l| l.opaque.contains(i)))
            .collect();
        if visible
            .iter()
            .any(|&i| matches!(self.tokens[i].text.as_str(), ":=" | "=>" | ".." | "**="))
            || self.has_reference_loop(&visible)
        {
            return true;
        }
        let tokens: Vec<_> = visible.iter().map(|&i| &self.tokens[i]).collect();
        if self.ordering_call_needs_lowering(&tokens) {
            return true;
        }
        let mut square = 0isize;
        let mut previous: Option<&Token> = None;
        for (i, &token) in tokens.iter().enumerate() {
            let word = token.text.as_str();
            let next = tokens.get(i + 1);
            if is_bare_call(word) && next.is_some_and(|t| t.text != "(") {
                return true;
            }
            match word {
                "[" => square += 1,
                "]" => square -= 1,
                "for" if square != 0 => return true,
                "try" | "catch" if next.is_some_and(|t| t.kind == "NEWLINE") => return true,
                "map" | "filter" | "sum" | "sort" | "sorted" | "reverse" | "reversed"
                    if i != 0 && tokens[i - 1].text == "." =>
                {
                    return true
                }
                // Initializer braces such as T{1, 2} do not enclose statements.
                "}" if previous.is_some_and(statement_end)
                    && self.statement_body_end(visible[i]) =>
                {
                    return true
                }
                _ => {}
            }
            if token.kind != "NEWLINE" {
                previous = Some(token);
            }
        }
        if self.needs_native_shortcuts(&tokens) || tokens.last().is_some_and(|t| statement_end(t)) {
            return true;
        }
        // Keep ambiguous a**ptr and a**2_suffix in otherwise native C++.
        // A numeric exponent without a user-defined suffix selects Kuma.
        let mut significant = tokens;
        significant.retain(|t| t.kind != "NEWLINE");
        significant.windows(3).enumerate().any(|(i, w)| {
            w[1].text == "**"
                && w[2].kind == "NUMBER"
                && (matches!(w[0].kind.as_str(), "IDENT" | "NUMBER")
                    || matches!(w[0].text.as_str(), ")" | "]"))
                && !significant.get(i + 3).is_some_and(|t| t.kind == "IDENT")
        })
    }

    fn statement_body_end(&self, closing: usize) -> bool {
        let Some(layout) = self.native_layout() else {
            return false;
        };
        let Some(&open) = layout.pairs.get(&closing) else {
            return false;
        };
        if layout.bodies.contains(&open) {
            return true;
        }
        let before = |i: usize| self.tokens[..i].iter().rposition(|t| t.kind != "NEWLINE");
        let Some(prior) = before(open) else {
            return false;
        };
        match self.tokens[prior].text.as_str() {
            "else" | "do" | "try" => true,
            ")" => layout
                .pairs
                .get(&prior)
                .and_then(|&p| before(p))
                .is_some_and(|head| {
                    matches!(
                        self.tokens[head].text.as_str(),
                        "if" | "while" | "for" | "switch" | "catch"
                    )
                }),
            _ => false,
        }
    }

    pub(super) fn has_reference_loop(&mut self, visible: &[usize]) -> bool {
        for &pos in visible {
            if self.tokens[pos].text != "for" {
                continue;
            }
            let saved = self.mark();
            self.position = pos + 1;
            let parens = self.accept("(");
            if parens {
                self.group_depth += 1;
                self.soft_newlines();
            }
            // A lone variable named ref must not redirect a native loop.
            // The actual Kuma parser emits any binding diagnostics later.
            let terms: &[&str] = if parens { &[":", ")"] } else { &["in"] };
            let matched = matches!(self.reference_pattern(terms), Ok(Some(_)))
                && (self.text() != ")" || self.next(1) == "in");
            self.restore(saved);
            if matched {
                return true;
            }
        }
        false
    }

    /// Native statements only recognize the original C++ names. Kuma functions
    /// added later to bare_functions remain available in expressions.
    pub(super) fn native_bare_name(&self, text: &str) -> bool {
        self.native_names()
            .is_some_and(|names| names.bare_functions.contains(text))
    }

    pub(super) fn ordering_call_needs_lowering(&self, tokens: &[&Token]) -> bool {
        // Track each argument list separately: commas and named arguments in
        // nested calls, subscripts and braced initializers do not count here.
        // Some(true) means an unqualified ordering call with no top-level
        // comma and no already-known native function of the same name.
        let mut groups: Vec<Option<bool>> = Vec::new();
        for (i, token) in tokens.iter().enumerate() {
            match token.text.as_str() {
                "(" | "[" | "{" => {
                    let order = token.text == "("
                        && i > 0
                        && matches!(
                            tokens[i - 1].text.as_str(),
                            "sort" | "sorted" | "reverse" | "reversed"
                        )
                        && (i < 2 || !matches!(tokens[i - 2].text.as_str(), "." | "->" | "::"));
                    groups.push(order.then(|| !self.native_bare_name(&tokens[i - 1].text)));
                }
                ")" | "]" | "}" => {
                    if groups.pop() == Some(Some(true)) {
                        return true;
                    }
                }
                "," => {
                    if let Some(Some(single)) = groups.last_mut() {
                        *single = false;
                    }
                }
                "start" | "end" | "compare"
                    if matches!(groups.last(), Some(Some(_)))
                        && tokens.get(i + 1).is_some_and(|next| next.text == "=") =>
                {
                    return true
                }
                _ => {}
            }
        }
        // Incomplete buffers may have unfinished argument lists.
        groups.contains(&Some(true))
    }

    pub(super) fn needs_native_shortcuts(&self, content: &[&Token]) -> bool {
        let mut stack: Vec<(&str, bool)> = Vec::new();
        let mut blocking = 0usize;
        let mut first: Option<&Token> = None;
        let mut previous_closer_was_init = false;
        for (i, token) in content.iter().enumerate() {
            let word = token.text.as_str();
            let following = || {
                content[i + 1..]
                    .iter()
                    .find(|t| t.kind != "NEWLINE")
                    .map_or("", |t| t.text.as_str())
            };
            if token.kind == "NEWLINE" {
                if let Some(begin) = first {
                    if blocking == 0
                        && omitted_terminator(
                            &begin.text,
                            content[i - 1],
                            following(),
                            previous_closer_was_init,
                        )
                    {
                        return true;
                    }
                }
                first = None;
                previous_closer_was_init = false;
                continue;
            }
            if token.kind == "CPP_DIRECTIVE" {
                first = None;
                continue;
            }
            // YN 1; still needs call parentheses despite the semicolon.
            if blocking == 0
                && (i == 0
                    || content[i - 1].kind == "NEWLINE"
                    || matches!(content[i - 1].text.as_str(), "{" | ";" | "}"))
                && content.get(i + 1).is_some_and(|t| {
                    matches!(t.kind.as_str(), "IDENT" | "NUMBER" | "STRING" | "CHAR")
                })
                && self.native_bare_name(word)
            {
                return true;
            }
            if matches!(word, "if" | "while" | "for")
                && matches!(stack.last(), None | Some(("{", _)))
                && !matches!(following(), "(" | "constexpr")
            {
                return true;
            }
            match word {
                "(" | "[" | "{" => {
                    let initializer = word == "{"
                        && first.is_some_and(|begin| {
                            !matches!(
                                begin.text.as_str(),
                                "if" | "for" | "while" | "else" | "switch" | "catch" | "do" | "try"
                            ) && !matches!(content[i - 1].text.as_str(), ")" | "{" | "}" | ";")
                                && matches!(content[i - 1].kind.as_str(), "IDENT" | "NUMBER")
                        });
                    if word != "{" || initializer {
                        blocking += 1;
                    }
                    stack.push((word, initializer));
                }
                ")" | "]" | "}" => {
                    if let Some((opening, initializer)) = stack.pop() {
                        if opening != "{" || initializer {
                            blocking -= 1;
                        }
                        if word == "}" && opening == "{" {
                            previous_closer_was_init = initializer;
                        }
                    }
                }
                _ => {}
            }
            first.get_or_insert(token);
        }
        false
    }
}
